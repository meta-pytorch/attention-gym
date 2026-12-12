"""Multi-token Inkling 2 Mini visit launch with native Blackwell block-scaled ``tcgen05``
routed experts (``InklingMultiTcVisitKernel``). ``megakernel.InklingVisitMegakernel`` uses
this path on supported SM100-family targets with eligible geometry and weight scales
(``native_expert_scales_fit``), selecting ``dynamic_moe.InklingDynamicTcVisitKernel`` at T=8
for NVFP4. Otherwise it uses ``multi_kernel.InklingMultiQuantVisitKernel``.

Attention, message gates, router and post-MLP reduction stay on ``InklingMultiVisitKernel``'s
warps 0-7 (``compute``) and warp 8 (``load``) via the ``w`` ring. Routed experts (``GATEUP``
and ``DOWN``) use warp 9 (``mma``, occupying an already-padded warpgroup-2 slot at 40
registers so ``compute`` keeps its 232 registers) and native block-scaled ``tcgen05`` MMAs
(``M=128, N=8``, ``CtaGroup.ONE``):

- NVFP4 (layers 0-19): ``MmaMXF4NVF4Op`` (``kind::mxf4nvf4.block_scale.block16``, ``K=64``),
  128 x 256 weight stages (16 KB ``SW128``) + 2 KB CUTLASS ``128x4`` weight scales per stage.
- MXFP8 (layers 20-23): ``MmaMXF8F6F4Op`` (``kind::mxf8f6f4.block_scale.block32``, ``K=32``),
  128 x 128 weight stages (16 KB ``SW128``) + 512 B CUTLASS ``128x4`` weight scales per stage.

Both formats share one unified ``Uint8`` ``(128, 128)`` ``SW128`` weight TMA atom and load
weights + scales together on the ``ew`` ring (``sEA`` overlapping the drained ``w`` ring,
``sESFA`` in its own 128B-aligned buffer). Activations ``B`` and ``SFB`` live in ``EX``
(overlapping ``X``, 1024B-aligned):

- ``GATEUP``: the row owners quantize each token's MLP input once in ``xin``. Each CTA stages
  those native codes and scales in ``sEB_w13`` / ``sESFB_w13`` for all its ``GATEUP`` items,
  copying ``tSFB_w13`` SMEM->TMEM only on its first active item.
- ``GATEUP`` writes packed bf16 SwiGLU outputs to ``p.act``. MXFP8 also quantizes its
  two 32-column blocks inline; the last GATEUP tile publishes the slot's ``act_ready``.
  NVFP4 needs a whole row's amax: GATEUP publishes pairs of bf16s in epoch-tagged words.
  The static schedule assigns (slot, token-row) pairs after each CTA's last GATEUP row;
  ``dynamic_moe`` assigns one ticket per routed row. In both cases its owner polls the pairs,
  quantizes the row and publishes its ``act_ready`` tag. DOWN acquires every participating row
  before staging the slot's activations.
- ``DOWN``: 18 128-row tiles per slot; ``compute`` runs a 1-item software-pipelined loop
  over double-buffered ``down_b`` (SMEM + TMEM ``tSFB_down``) and ``acc`` (TMEM), overlapping
  item ``k``'s ``down_b`` fill with item ``k - 1``'s MMA and epilogue.
"""

from dataclasses import dataclass

import cutlass
import cutlass.utils.blackwell_helpers as sm100_utils
import cutlass.utils.blockscaled_layout as blockscaled_utils
from cutlass import (
    BFloat16,
    Float4E2M1FN,
    Float8E4M3FN,
    Float8E8M0FNU,
    Float32,
    Int32,
    Int64,
    Uint8,
    cute,
)
from cutlass._mlir.dialects import llvm
from cutlass.cute.nvgpu import OperandMajorMode, cpasync, tcgen05
from cutlass.cutlass_dsl import dsl_user_op

from attn_gym.warpdrive import (
    Consumer,
    Local,
    Producer,
    Ring,
    StageView,
    Tma,
    Tmem,
    TmemPlan,
    Umma,
    Warps,
    WorkCursor,
    role,
)
from attn_gym.warpdrive.cache import make_fake_compact_tensor
from attn_gym.warpdrive.compat import Arch, trace_arch
from attn_gym.warpdrive.examples.inkling_megakernel.mlp_half import (
    AMAX_RED,
    DOWN,
    GATEUP,
)
from attn_gym.warpdrive.examples.inkling_megakernel.multi_kernel import (
    UNION_EXPERTS,
    InklingMultiVisitKernel,
    pick,
)
from attn_gym.warpdrive.examples.inkling_megakernel.visit_kernel import (
    COMPUTE_REGS,
    LOAD_REGS,
    VisitParams,
)
from attn_gym.warpdrive.examples.megakernel.act_quant import (
    block_max,
    cta_max,
    f32_op,
    mxfp8_block,
    nvfp4_block,
    nvfp4_globals,
    pack_bf16x2,
)
from attn_gym.warpdrive.examples.megakernel.constants import (
    BACKOFF_NS,
    COMPUTE_THREADS,
    COMPUTE_WARPS,
    EVICT_FIRST,
    STAGE_BYTES,
)
from attn_gym.warpdrive.examples.megakernel.formats import BLOCK_COLUMNS, MXFP8, NVFP4, WEIGHT_BITS
from attn_gym.warpdrive.examples.megakernel.regmath import (
    as_float,
    bf16_round,
    bf16x8_to_f32,
    load_tile,
)
from attn_gym.warpdrive.examples.megakernel.tagged import (
    fetch,
    nanosleep,
    pack_tagged,
    publish,
)

TC_M = 128
TC_N = 8
TC_ROW_BYTES = 128  # one SW128 operand row per K stage, in either format
B_STAGE_BYTES = TC_N * TC_ROW_BYTES
# Maximum EW ring stages (bounds sESFA SMEM and tSFA TMEM).
NVFP4_MAX_EW_STAGES = 4
MXFP8_MAX_EW_STAGES = 6
# 128-byte cache-line stride per union slot avoids L2 false sharing across CTAs on act_done /
# act_ready / act_amax.
SLOT_LINE_I64 = 16
SLOT_LINE_I32 = 32
COMPUTE_TMEM_DRAINED = (
    "compute issues no tcgen05.st and completes every acc load inside acc.consume()"
)
MMA_TMEM_DRAINED = "mma issues no tcgen05.ld or tcgen05.st"


def tc_tile_k(fmt: str) -> int:
    """Expert K columns in one SW128 row (two NVFP4 codes or one MXFP8 code per byte)."""
    return 8 * TC_ROW_BYTES // WEIGHT_BITS[fmt]


@dsl_user_op
def issue_expert_stage(mma, a, b, acc, sfa, sfb, accumulate, *, loc=None, ip=None):
    """SM100a: issue the four K instructions of a 128x8 stage from one elected lane.

    A and B advance by 32 bytes (two descriptor units) per instruction. NVFP4 uses
    another four TMEM scale columns each time; MXFP8 selects another byte of the same
    scale word. This is a measured specialization, not an ISA requirement: at T=8 on
    GB200 grouping the issues took a 200-token-context Inkling 2 Mini verify replay from
    4.983 to 4.966 ms (Dec 2026). Other widths and targets keep CuTe's issue sequence.
    """
    op = mma.op
    nvfp4 = isinstance(op, tcgen05.MmaMXF4NVF4Op)
    kind = "mxf4nvf4.block_scale.block16" if nvfp4 else "mxf8f6f4.block_scale.block32"
    dtype = Float4E2M1FN if nvfp4 else Float8E4M3FN
    scale_dtype = Float8E4M3FN if nvfp4 else Float8E8M0FNU
    m, n, k = op.shape_mnk
    if not (
        (nvfp4 or isinstance(op, tcgen05.MmaMXF8F6F4Op))
        and op.a_dtype is op.b_dtype is dtype and op.sf_dtype is scale_dtype
        and op.a_major_mode == op.b_major_mode == OperandMajorMode.K
        and op.cta_group == tcgen05.CtaGroup.ONE and op.a_src == tcgen05.OperandSource.SMEM
        and (m, n, k) == (128, 8, 64 if nvfp4 else 32)
    ):  # fmt: skip
        raise ValueError(f"unsupported MMA atom for a four-instruction expert stage: {op}")
    # PTX block-scale instruction descriptor: M, N, scale format and the two operand formats.
    ab_format = int(nvfp4)  # E2M1 in mxf4nvf4: 1; E4M3 in mxf8f6f4: 0
    desc = ((m >> 7) << 27) | ((n >> 3) << 17) | (int(not nvfp4) << 23)
    desc |= (ab_format << 7) | (ab_format << 10)
    asm = [
        ".reg .pred leader, add; .reg .b64 a, b; .reg .b32 sa, sb, desc;",
        "elect.sync _|leader, -1; setp.ne.u32 add, $5, 0;",
    ]
    for d in range(4):
        col = 4 * d if nvfp4 else 0
        selector = 0 if nvfp4 else (d << 29) | (d << 4)  # SFA_ID, SFB_ID
        asm.extend(
            (
                f"add.u64 a, $0, {2 * d}; add.u64 b, $1, {2 * d};",
                f"add.u32 sa, $3, {col}; add.u32 sb, $4, {col}; mov.b32 desc, {desc | selector};",
                f"@leader tcgen05.mma.cta_group::1.kind::{kind} [$2], a, b, desc, [sa], [sb], add;",
                "mov.pred add, 1;",
            )
        )
    args = (a, b, acc, sfa, sfb, Int32(accumulate))
    llvm.inline_asm(
        None,
        [v.ir_value(loc=loc, ip=ip) for v in args],
        "{\n" + "\n".join(asm) + "\n}",
        "l,l,r,r,r,r",
        has_side_effects=True,
        is_align_stack=False,
        loc=loc,
        ip=ip,
    )


def packed_nvfp4_block(x, amax) -> tuple[Int32, Int32, Int32]:
    """Two little-endian code words and one scale byte for a native NVFP4 block."""
    _, codes, scale = nvfp4_block(x, nvfp4_globals(amax))
    words = [
        codes[i] | (codes[i + 1] << 8) | (codes[i + 2] << 16) | (codes[i + 3] << 24)
        for i in (0, 4)
    ]
    return words[0], words[1], scale


def mxfp8_code_word(pairs, j: int) -> Int32:
    """Four consecutive e4m3 code bytes, from two little-endian pairs."""
    return (pairs[2 * j] & 0xFFFF) | ((pairs[2 * j + 1] & 0xFFFF) << 16)


def activation_word_coordinates(idx) -> tuple[Int32, Int32, Int32, Int32]:
    """Logical (K stage, token, word) and physical SW128 word at a linear B offset."""
    stage_words, row_words = B_STAGE_BYTES // 4, TC_ROW_BYTES // 4
    ks = idx // stage_words
    rem = idx - ks * stage_words
    row = rem // row_words
    word = rem - row * row_words
    chunk = word // 4
    j = word - chunk * 4
    return ks, row, word, ks * stage_words + row * row_words + (chunk ^ row) * 4 + j


@cute.jit
def copy_scales_s2t(source: cute.Tensor, destination: cute.Tensor, sf_dtype):
    """Copy one K-stage of native CUTLASS block-scaled factors from SMEM to TMEM."""
    atom = cute.make_copy_atom(tcgen05.Cp4x32x128bOp(tcgen05.CtaGroup.ONE), sf_dtype)
    dest = cute.filter_zeros(destination)
    tiled_copy = tcgen05.make_s2t_copy(atom, dest)
    thread = tiled_copy.get_slice(0)
    source_desc = tcgen05.get_s2t_smem_desc_tensor(
        tiled_copy, thread.partition_S(cute.filter_zeros(source))
    )
    cute.copy(tiled_copy, source_desc, thread.partition_D(dest))


@dataclass(frozen=True)
class TcVisitParams(VisitParams):
    tiled_mma: cute.TiledMma = None
    sEA: StageView | None = None
    sESFA: StageView | None = None
    sEA_mma: cute.Tensor | None = None
    sESFA_mma: cute.Tensor | None = None
    sEB_w13: cute.Tensor | None = None
    sESFB_w13: cute.Tensor | None = None
    sEB_down: cute.Tensor | None = None
    sESFB_down: cute.Tensor | None = None
    acc_layout: cute.Layout | None = None
    acc_fake: cute.Tensor | None = None
    # DOWN activation codes, scales and publication state.
    act_q: cute.Tensor | None = None
    act_s: cute.Tensor | None = None
    act_amax: cute.Tensor | None = None
    act_done: cute.Tensor | None = None
    act_ready: cute.Tensor | None = None


class InklingMultiTcVisitKernel(InklingMultiVisitKernel):
    """``InklingMultiVisitKernel`` with native SM100 block-scaled ``tcgen05`` experts."""

    quantized_roles = True
    uses_meta_ring = False
    union_reader_warps = 2  # load, MMA
    x_align = 1024

    def __init__(self, *, tokens: int, **kwargs):
        experts_format = kwargs.get("experts_format")
        activation_format = kwargs.get("activation_format", NVFP4)
        if experts_format not in (NVFP4, MXFP8):
            raise ValueError(f"tcgen05 experts require NVFP4 or MXFP8, got {experts_format!r}")
        if activation_format != experts_format:
            raise ValueError(
                f"tcgen05 experts require matching activation format, got "
                f"experts={experts_format!r}, activation={activation_format!r}"
            )
        self.is_nvfp4 = experts_format == NVFP4
        self.tc_tile_k = tc_tile_k(experts_format)
        self.sf_vec = BLOCK_COLUMNS[experts_format]
        self.sf_atoms = self.tc_tile_k // (4 * self.sf_vec)
        self.sfa_stage_bytes = self.sf_atoms * 512
        self.sf_cols = self.sf_atoms * 4
        self.a_dt = Float4E2M1FN if self.is_nvfp4 else Float8E4M3FN
        self.sf_dt = Float8E4M3FN if self.is_nvfp4 else Float8E8M0FNU
        self.max_ew_stages = NVFP4_MAX_EW_STAGES if self.is_nvfp4 else MXFP8_MAX_EW_STAGES

        hidden = kwargs["hidden"]
        width = kwargs["width"]
        if hidden % TC_M or (2 * width) % TC_M:
            raise ValueError(
                f"tcgen05 experts need hidden ({hidden}) and 2*width ({2 * width}) "
                f"divisible by {TC_M}"
            )
        if hidden % self.tc_tile_k:
            raise ValueError(
                f"tcgen05 experts need hidden ({hidden}) divisible by {self.tc_tile_k}"
            )
        if width % 128:
            raise ValueError(f"tcgen05 experts need width ({width}) divisible by 128")
        self.w13_k_stages = hidden // self.tc_tile_k
        self.w2_k_stages = -(-width // self.tc_tile_k)
        # EX holds one W13 tile or two (double-buffered) W2 tiles, never both.
        self.ex_bytes = max(self.w13_k_stages, 2 * self.w2_k_stages) * (
            B_STAGE_BYTES + self.sfa_stage_bytes
        )
        # Width is a multiple of 128: both the codes and scales fill whole Int32 words.
        self.act_s_words = width // (4 * self.sf_vec)
        self.act_q_words = width * self.a_dt.width // 32

        super().__init__(tokens=tokens, **kwargs)
        # Only the experts use TC_M rows per tile; OPROJ and the MLP prologue keep row_tiles.
        self.gate_tiles = (2 * self.width) // TC_M
        self.down_items_per_slot = self.hidden // TC_M
        self.split_reduce = self.tokens in (4, 8) and self.top_k % 2 == 0
        self.ew_stages = min(self.stages, self.max_ew_stages)

        # Expert weight + scale ring (sEA overlaps drained W; sESFA is its own 128B buffer).
        sEA = self.smem_plan.buffer("EA", self.a_dt, align=1024, overlaps="W")
        sESFA = self.smem_plan.buffer("ESFA", self.sf_dt, align=128)
        self.ew = Ring(
            self.ew_stages,
            Tma(STAGE_BYTES + self.sfa_stage_bytes),
            Umma,
            buffer={"EA": sEA, "ESFA": sESFA},
        )
        self.down_b = Ring(2, Warps, Umma, commit_fence="smem_async")
        self.acc = Ring(2, Umma, Warps, release_fence="tmem_load")
        self.tmem_plan = (
            TmemPlan()
            .region("acc", TC_N, 2)
            .region("sfa", self.sf_cols, self.ew_stages)
            .region("sfb_w13", self.sf_cols, self.w13_k_stages)
            .region("sfb_down", self.sf_cols, 2 * self.w2_k_stages)
        )

    # ------------------------------------------------------------------ sizes

    @property
    def expert_spans(self) -> bool:
        # Static NVFP4 assigns its row quantizers after the last explicit GATEUP tile per CTA.
        return self.tokens >= 8 and not self.is_nvfp4

    @property
    def x_rows(self) -> int:
        base = super().x_rows
        row_bytes = 2 * (self.hidden + self.x_pad)
        need = -(-self.ex_bytes // row_bytes)
        return max(base, need)

    @property
    def extra_smem_bytes(self) -> int:
        # Reserve UNI + sESFA (aligned to 128) + alignment slack for 1024B-aligned X.
        return super().extra_smem_bytes + self.max_ew_stages * self.sfa_stage_bytes + 1024

    def extra_buffers(self):
        super().extra_buffers()
        self.smem_plan.buffer("EX", Int32, align=1024, overlaps="X")

    def extra_layouts(self) -> dict:
        return super().extra_layouts() | {"EX": cute.make_layout((self.ex_bytes // 4,))}

    def get_name(self) -> str:
        return super().get_name() + "_tc"

    def mlp_scratch_shapes(self) -> dict[str, int]:
        t, k = self.tokens, self.top_k
        slots = self.slots
        return {
            "logits": t * self.experts,
            "union": self.union_words,
            # Two bf16s + epoch per NVFP4 word; four untagged bf16s for MXFP8.
            "act": slots * t * self.width // (2 if self.is_nvfp4 else 4),
            "down": t * k * self.hidden,
            "act_q": -(-(slots * t * self.act_q_words) // 2),
            "act_s": -(-(slots * t * self.act_s_words) // 2),
            "act_amax": slots * SLOT_LINE_I64 if self.is_nvfp4 else 1,
            **({} if self.is_nvfp4 else {"act_done": slots * SLOT_LINE_I64}),
            "act_ready": slots * SLOT_LINE_I64,
        }

    # ------------------------------------------------------------ TMA helpers

    def mlp_targets(self) -> list[tuple[str, tuple[int, ...]]]:
        return (
            [self.weight_target()]
            + [("EA", (TC_M, TC_ROW_BYTES))] * 2
            + [("ESFA", (1, self.sf_atoms, 128))] * 2
        )

    def target_atom(self, name: str, src, box: tuple[int, ...]) -> tuple:
        if name != "EA":
            return super().target_atom(name, src, box)
        layout = cute.make_composed_layout(
            cute.make_swizzle(3, 4, 3), 0, cute.make_ordered_layout(box, order=(1, 0))
        )
        return cpasync.make_tiled_tma_atom(cpasync.CopyBulkTensorTileG2SOp(), src, layout, box)

    def tma_buffer(self, name: str, box: tuple[int, ...]) -> cute.Tensor:
        """TMA loads EA as bytes and ESFA as packed int32 words; MMA reads native types."""
        buf = self.buffer(name)
        if name == "EA":
            ptr = cute.recast_ptr(buf.iterator, cute.make_swizzle(3, 4, 3), dtype=Uint8)
        elif name == "ESFA":
            ptr = cute.recast_ptr(buf.iterator, dtype=Int32)
        else:
            return buf
        rank = len(box)
        layout = cute.make_ordered_layout(
            (*box, self.ew_stages), order=(*reversed(range(rank)), rank)
        )
        return cute.make_tensor(ptr, layout)

    # ------------------------------------------------------------------ roles

    @role(warps=COMPUTE_WARPS, regs=LOAD_REGS)
    @cute.jit
    def load(self, p: TcVisitParams, *, w: Producer, ew: Producer, work: WorkCursor):
        return self.load_rows(p, w, ew, work)

    def expert_load_views(self, p, w, ew):
        return w, ew.views(EA=p.sEA, ESFA=p.sESFA)

    def expert_rows(self, op):
        return cutlass.select_(
            op == GATEUP, Int32(self.gate_tiles), Int32(self.down_items_per_slot)
        )

    @cute.jit
    def load_expert_item(self, p, w, ew, op, a, expert):
        if cutlass.const_expr(self.expert_spans):
            rows = self.expert_rows(op)
            stop = Int32(p.uni[0]) * rows
            flat = a
            while flat < stop:
                slot, tile = flat // rows, flat % rows
                expert_id = Int32(p.uni[UNION_EXPERTS + slot])
                ew = self.load_expert_tile(p, ew, op, tile, expert_id)
                flat += cute.arch.grid_dim()[0]
        else:
            ew = self.load_expert_tile(p, ew, op, a, expert)
        return w, ew

    @cute.jit
    def load_expert_tile(self, p, ew, op, a, expert):
        if op == GATEUP:
            row_tile = expert * self.gate_tiles + a
            ew = self.load_tc_tile(
                ew, p.tma_mlp[1], p.gmem_mlp[1], p.tma_mlp[3], p.gmem_mlp[3],
                row_tile, self.w13_k_stages,
            )  # fmt: skip
        else:
            row_tile = expert * self.down_items_per_slot + a
            ew = self.load_tc_tile(
                ew, p.tma_mlp[2], p.gmem_mlp[2], p.tma_mlp[4], p.gmem_mlp[4],
                row_tile, self.w2_k_stages,
            )  # fmt: skip
        return ew

    @cute.jit
    def load_tc_tile(
        self, ew, tma_w, gmem_w, tma_s, gmem_s, row_tile, k_stages: cutlass.Constexpr
    ):
        """Stream one 128-row expert tile (``k_stages`` x 16 KB weights + scales) onto ``ew``."""
        sfa_base = row_tile * k_stages
        for ks in cutlass.range(k_stages, unroll=1):
            with ew.produce() as h:
                cute.copy(
                    tma_w,
                    gmem_w[None, row_tile, ks],
                    h.view("EA", write=True, by="tma"),
                    tma_bar_ptr=h.barrier,
                    cache_policy=Int64(EVICT_FIRST),
                )
                cute.copy(
                    tma_s,
                    gmem_s[None, sfa_base + ks, 0, 0],
                    h.view("ESFA", write=True, by="tma"),
                    tma_bar_ptr=h.barrier,
                    cache_policy=Int64(EVICT_FIRST),
                )
        return ew

    def mma_operands(self, p, ew, tmem):
        tmem.skip_teardown_drain("both", reason=MMA_TMEM_DRAINED)
        tiled_mma = p.tiled_mma
        t_acc = cute.make_tensor(tmem.ptr("acc"), p.acc_layout)
        frag_a = tiled_mma.make_fragment_A(p.sEA_mma)
        frag_b_w13 = tiled_mma.make_fragment_B(p.sEB_w13)
        frag_b_down = tiled_mma.make_fragment_B(p.sEB_down)
        ew = ew.views(EA=StageView(frag_a, axis=3), ESFA=StageView(p.sESFA_mma, axis=3))
        mma_tile = (TC_M, TC_N, self.tc_tile_k)
        tSFA_layout = blockscaled_utils.make_tmem_layout_sfa(
            tiled_mma, mma_tile, self.sf_vec, p.sESFA_mma[(None, None, None, 0)].layout
        )
        tSFB_layout = blockscaled_utils.make_tmem_layout_sfb(
            tiled_mma, mma_tile, self.sf_vec, p.sESFB_w13[(None, None, None, 0)].layout
        )
        sfa_base = tmem.ptr("sfa")
        sfb_w13_base = tmem.ptr("sfb_w13")
        sfb_down_base = tmem.ptr("sfb_down")
        operands = (
            tiled_mma,
            t_acc,
            frag_b_w13,
            frag_b_down,
            sfa_base,
            tSFA_layout,
            sfb_w13_base,
            sfb_down_base,
            tSFB_layout,
        )
        return ew, operands

    @role(warps=COMPUTE_WARPS + 1, regs=LOAD_REGS)
    @cute.jit
    def mma(
        self,
        p: TcVisitParams,
        *,
        ew: Consumer,
        down_b: Consumer,
        acc: Producer,
        work: WorkCursor,
        tmem: Tmem,
    ):
        ew, operands = self.mma_operands(p, ew, tmem)
        union = Int32(-1)
        w13_sfb_loaded = Int32(0)
        while work.valid:
            op, a, b, _row = work.item
            if (op == GATEUP) | (op == DOWN):
                if union < 0:
                    self.union_built.sync()
                    union = Int32(p.uni[0])
                if cutlass.const_expr(self.expert_spans):
                    stop = union * self.expert_rows(op)
                    for _ in cutlass.range(a, stop, cute.arch.grid_dim()[0], unroll=1):
                        ew, down_b, acc, w13_sfb_loaded = self.mma_tile(
                            p, operands, op, ew, down_b, acc, w13_sfb_loaded
                        )
                else:
                    # Direct items must not generate a loop over the ring cursors.
                    if b < union:
                        ew, down_b, acc, w13_sfb_loaded = self.mma_tile(
                            p, operands, op, ew, down_b, acc, w13_sfb_loaded
                        )
            work.advance()
        return ew, down_b, acc, work

    @cute.jit
    def mma_tile(self, p, operands, op, ew, down_b, acc, w13_sfb_loaded):
        (mma, t_acc, b_w13, b_down, sfa, sfa_layout, sfb_w13, sfb_down, sfb_layout) = operands
        if op == GATEUP:
            with acc.produce() as ah:
                ew = self.mma_k_loop(
                    mma,
                    ew,
                    b_w13,
                    Int32(0),
                    p.sESFB_w13,
                    w13_sfb_loaded == 0,
                    sfa,
                    sfa_layout,
                    sfb_w13,
                    sfb_layout,
                    t_acc[(None, None, None, ah.index)],
                    self.w13_k_stages,
                )
                w13_sfb_loaded = Int32(1)
        else:
            with down_b.consume() as bh:  # noqa: SIM117
                with acc.produce() as ah:
                    offset = bh.index * self.w2_k_stages
                    ew = self.mma_k_loop(
                        mma,
                        ew,
                        b_down,
                        offset,
                        p.sESFB_down,
                        Int32(1),
                        sfa,
                        sfa_layout,
                        sfb_down + offset * self.sf_cols,
                        sfb_layout,
                        t_acc[(None, None, None, ah.index)],
                        self.w2_k_stages,
                    )
        return ew, down_b, acc, w13_sfb_loaded

    @cute.jit
    def mma_k_loop(
        self,
        tiled_mma,
        ew,
        frag_b,
        b_stage0,
        sESFB,
        copy_sfb,
        sfa_base,
        tSFA_layout,
        sfb_base,
        tSFB_layout,
        dest,
        k_stages: cutlass.Constexpr,
    ):
        for ks in cutlass.range(k_stages, unroll=1):
            tSFB = cute.make_tensor(
                cute.recast_ptr(sfb_base + ks * self.sf_cols, dtype=self.sf_dt),
                tSFB_layout,
            )
            if copy_sfb != 0:
                copy_scales_s2t(sESFB[(None, None, None, b_stage0 + ks)], tSFB, self.sf_dt)
            with ew.consume() as h:
                tSFA = cute.make_tensor(
                    cute.recast_ptr(sfa_base + h.index * self.sf_cols, dtype=self.sf_dt),
                    tSFA_layout,
                )
                copy_scales_s2t(h.view("ESFA", read=True, by="umma"), tSFA, self.sf_dt)
                if cutlass.const_expr(self.tokens == TC_N and trace_arch() == Arch.sm_100a):
                    a = h.view("EA", None, None, 0, read=True, by="umma")
                    b = frag_b[(None, None, 0, b_stage0 + ks)]
                    issue_expert_stage(
                        tiled_mma,
                        tcgen05.smem_descriptor_to_int(a.iterator),
                        tcgen05.smem_descriptor_to_int(b.iterator),
                        dest.iterator.toint(),
                        tSFA.iterator.toint(),
                        tSFB.iterator.toint(),
                        ks != 0,
                    )
                else:
                    for d in cutlass.range_constexpr(4):
                        issue = tiled_mma.with_()
                        issue.set(tcgen05.Field.ACCUMULATE, (ks != 0) | (d != 0))
                        issue.set(tcgen05.Field.SFA, tSFA[(None, None, d)].iterator)
                        issue.set(tcgen05.Field.SFB, tSFB[(None, None, d)].iterator)
                        cute.gemm(
                            issue,
                            dest,
                            h.view("EA", None, None, d, read=True, by="umma"),
                            frag_b[(None, None, d, b_stage0 + ks)],
                            dest,
                        )
        return ew

    def expert_compute_state(self, p, down_b, acc, tmem):
        tmem.skip_teardown_drain("both", reason=COMPUTE_TMEM_DRAINED)
        t_acc = cute.make_tensor(tmem.ptr("acc"), p.acc_layout)
        # A negative pending slot means no DOWN epilogue is in flight.
        return down_b, acc, t_acc, Int32(0), Int32(-1)

    @role(warps=range(COMPUTE_WARPS), regs=COMPUTE_REGS)
    @cute.jit
    def compute(
        self,
        p: TcVisitParams,
        *,
        w: Consumer,
        down_b: Producer,
        acc: Consumer,
        work: WorkCursor,
        me: Local,
        tmem: Tmem,
    ):
        experts = self.expert_compute_state(p, down_b, acc, tmem)
        w, experts, work = self.compute_rows(p, w, experts, work, me)
        return w, experts[0], experts[1], work

    @cute.jit
    def mlp_row_tokens(self, p, w, experts, op, a, b, union, pos, epoch, tid, warp, lane, item):
        w, experts, union = InklingMultiVisitKernel.mlp_row_tokens(
            self, p, w, experts, op, a, b, union, pos, epoch, tid, warp, lane, item
        )
        if cutlass.const_expr(self.is_nvfp4):
            if op == GATEUP:
                grid = cute.arch.grid_dim()[0]
                if b * self.gate_tiles + a + grid >= self.slots * self.gate_tiles:
                    # Every local W13 tile has published; this owner cannot stall another
                    # quantizer's W13 producer. Prefer CTAs with one fewer active W13 tile.
                    pivot = (union * self.gate_tiles) % grid
                    first = cute.arch.block_idx()[0] - pivot
                    task = cutlass.select_(first < 0, first + grid, first)
                    while task < union * self.tokens:
                        i, slot = task // union, task % union
                        count = Int32(p.uni[UNION_EXPERTS + self.slot_words + slot])
                        if i < count:
                            self.publish_nvfp4_row(p, slot, i, epoch, tid, warp, lane)
                        task += grid
        return w, experts, union

    @cute.jit
    def expert_row(self, p, w, experts, op, a, slot, epoch, tid, warp, lane):
        if cutlass.const_expr(self.expert_spans):
            rows = self.expert_rows(op)
            stop = Int32(p.uni[0]) * rows
            flat = a
            while flat < stop:
                experts = self.expert_tile(
                    p, experts, op, flat % rows, flat // rows, epoch, tid, warp, lane
                )
                flat += cute.arch.grid_dim()[0]
        else:
            experts = self.expert_tile(p, experts, op, a, slot, epoch, tid, warp, lane)
        return w, experts

    @cute.jit
    def expert_tile(self, p, experts, op, a, slot, epoch, tid, warp, lane):
        down_b, acc, t_acc, prev_a, prev_slot = experts
        if op == GATEUP:
            acc = self.gateup_tc(p, acc, t_acc, a, slot, epoch, tid, warp, lane)
        else:
            down_b = self.prepare_down_b(p, down_b, slot, epoch, tid)
            if prev_slot >= 0:
                acc = self.down_epilogue(p, acc, t_acc, prev_a, prev_slot, epoch, warp, lane)
            prev_a, prev_slot = a, slot
        return down_b, acc, t_acc, prev_a, prev_slot

    @cute.jit
    def drain_down(self, p, experts, epoch, warp, lane):
        down_b, acc, t_acc, a, slot = experts
        if slot >= 0:
            acc = self.down_epilogue(p, acc, t_acc, a, slot, epoch, warp, lane)
        return down_b, acc, t_acc, a, Int32(-1)

    # ---------------------------------------- W13 native input quantization

    @cute.jit
    def share_expert_input(self, p, t, first_row: cutlass.Constexpr, tid, warp, lane):
        """Quantize ``p.xs[t, :hidden]`` into native codes + scales in token ``t``'s slice of
        ``p.xin`` (byte stride ``2 * hidden`` per token: codes first, scales after)."""
        h = self.hidden
        n = self.sf_vec
        per_row = h // n
        code_bytes = self.w13_k_stages * TC_ROW_BYTES
        row_byte0 = (first_row + t) * (2 * h)
        xin_i32 = cute.make_tensor(
            cute.recast_ptr(p.xin.iterator, dtype=Int32),
            cute.make_layout((p.xin.shape[0] * 2,)),
        )
        xin_u8 = cute.make_tensor(
            cute.recast_ptr(p.xin.iterator, dtype=Uint8),
            cute.make_layout((p.xin.shape[0] * 8,)),
        )
        x = cute.make_rmem_tensor((n,), Float32)
        x.fill(0.0)
        if tid < per_row:
            raw = load_tile(p.xs[t, None], tid, n)
            for k in cutlass.range_constexpr(n // 8):
                part = bf16x8_to_f32(cute.local_tile(raw, (8,), (k,)))
                for e in cutlass.range_constexpr(8):
                    x[8 * k + e] = part[e]
        amax = Float32(0.0)
        if cutlass.const_expr(self.is_nvfp4):
            m = cutlass.select_(tid < per_row, block_max(x, n), Float32(0.0))
            amax = cta_max(p.red, self.csync, [m], AMAX_RED, warp, lane)[0]
        if tid < per_row:
            if cutlass.const_expr(self.is_nvfp4):
                w0, w1, scale_byte = packed_nvfp4_block(x, amax)
                base_w = row_byte0 // 4 + 2 * tid
                xin_i32[base_w] = w0
                xin_i32[base_w + 1] = w1
                xin_u8[row_byte0 + code_bytes + tid] = Uint8(scale_byte)
            else:
                _, codes, exponent = mxfp8_block(x)
                base_w = row_byte0 // 4 + 8 * tid
                for j in cutlass.range_constexpr(8):
                    xin_i32[base_w + j] = mxfp8_code_word(codes, j)
                xin_u8[row_byte0 + code_bytes + tid] = Uint8(exponent)
        return amax

    @cute.jit
    def stage_activation_codes(
        self, b, stage, k_stages: cutlass.Constexpr, src, stride: cutlass.Constexpr, rows, tid,
        slot=None,
    ):  # fmt: skip
        """Fill B from strided input rows (codes then scales) or a slot of packed DOWN codes."""
        total = k_stages * (B_STAGE_BYTES // 4)
        dst = cute.make_tensor(
            cute.recast_ptr(b.iterator, dtype=Int32),
            cute.make_layout((b.shape[-1] * (B_STAGE_BYTES // 4),)),
        )
        for rnd in cutlass.range_constexpr(-(-total // COMPUTE_THREADS)):
            idx = rnd * COMPUTE_THREADS + tid
            if idx < total:
                ks, row, word, physical = activation_word_coordinates(idx)
                value = Int32(0)
                if cutlass.const_expr(slot is None):
                    if row < rows:
                        value = cute.arch.load(
                            src + row * stride + ks * 32 + word, Int32, sem="relaxed", scope="gpu"
                        )
                else:
                    col = ks * 32 + word
                    if (row < rows) & (col < stride):
                        value = cute.arch.load(
                            src + (slot * self.tokens + row) * stride + col,
                            Int32,
                            sem="relaxed",
                            scope="gpu",
                        )
                dst[stage * total + physical] = value

    @cute.jit
    def stage_activation_scales(
        self, sfb, stage, atoms: cutlass.Constexpr, src, row_stride: cutlass.Constexpr,
        rows, real_atoms: cutlass.Constexpr, tid,
    ):  # fmt: skip
        """Fill a stage of BlockScaledBasicChunk atoms for tcgen05.cp.32x128b.warpx4.

        The copy reads all 32 rows of four words per atom, even though this N=8 MMA uses
        only word 0 of the first eight rows. Initialize padding in the same store as the data.
        """
        dst = cute.make_tensor(
            cute.recast_ptr(sfb.iterator, dtype=Int32) + stage * atoms * 128,
            cute.make_layout((atoms * 128,)),
        )
        pad = Int32(0) if self.is_nvfp4 else Int32(0x7F7F7F7F)
        for rnd in cutlass.range_constexpr(-(-(atoms * 32) // COMPUTE_THREADS)):
            idx = rnd * COMPUTE_THREADS + tid
            if idx < atoms * 32:
                atom, row = idx // 32, idx % 32
                words = cute.make_rmem_tensor((4,), Int32)
                words.fill(pad)
                if (row < rows) & (atom < real_atoms):
                    words[0] = cute.arch.load(
                        src + row * row_stride + atom, Int32, sem="relaxed", scope="gpu"
                    )
                cute.autovec_copy(words, cute.local_tile(dst, (4,), (idx,)))

    @cute.jit
    def copy_expert_inputs(self, p, first_row: cutlass.Constexpr, tid):
        """Copy native input codes and scales into tcgen05's SW128 and BlockScaledBasicChunk
        operands. ``union_built`` orders these generic writes before the MMA warp reads."""
        nt, h = self.tokens, self.hidden
        xin_i32_ptr = cute.recast_ptr(p.xin.iterator, dtype=Int32)
        row_stride_w = h // 2  # 2 * h bytes / 4 = h // 2 Int32 words per xin row
        first_w = first_row * row_stride_w
        self.stage_activation_codes(
            p.sEB_w13, 0, self.w13_k_stages, xin_i32_ptr + first_w, row_stride_w, nt, tid
        )
        code_w = self.w13_k_stages * (TC_ROW_BYTES // 4)
        atoms = self.w13_k_stages * self.sf_atoms
        self.stage_activation_scales(
            p.sESFB_w13, 0, atoms, xin_i32_ptr + first_w + code_w, row_stride_w, nt, atoms, tid
        )
        cute.arch.fence_view_async_shared()

    @cute.jit
    def load_accumulator(self, p: TcVisitParams, acc, t_acc, row, read):
        """Consume a 128-row accumulator stage; each reading warpgroup loads its token columns."""
        loaded = cute.make_rmem_tensor((TC_N,), Float32)
        loaded.fill(0.0)
        with acc.consume() as h:
            if read:
                t2r = tcgen05.make_tmem_copy(
                    cute.make_copy_atom(tcgen05.Ld32x32bOp(tcgen05.Repetition(TC_N)), Float32),
                    p.acc_fake,
                ).get_slice(row)
                src = t2r.partition_S(t_acc[(None, None, None, h.index)])
                dst = cute.make_rmem_tensor(t2r.partition_D(p.acc_fake).shape, Float32)
                cute.copy(t2r, src, dst)
                for c in cutlass.range_constexpr(TC_N):
                    loaded[c] = dst[c]
        return acc, [loaded[c] for c in range(self.tokens)]

    # ------------------------------------------ GATEUP epilogue + row quantization

    def down_activation_views(self, p: TcVisitParams) -> tuple[cute.Tensor, cute.Tensor]:
        """Native code words and scale bytes in GMEM, one row per (union slot, token)."""

        def rows(buf, dtype, columns):
            return cute.make_tensor(
                cute.recast_ptr(buf.iterator, dtype=dtype),
                cute.make_layout((self.slots * self.tokens, columns), stride=(columns, 1)),
            )

        return rows(p.act_q, Int32, self.act_q_words), rows(p.act_s, Uint8, 4 * self.act_s_words)

    @cute.jit
    def gateup_tc(self, p: TcVisitParams, acc, t_acc, a, slot, epoch, tid, warp, lane):
        """Publish a 128-row tile's packed bf16 SwiGLU outputs. MXFP8 also quantizes the
        tile's two blocks inline; its last tile publishes the whole slot."""
        nt, k = self.tokens, self.top_k
        count = Int32(p.uni[UNION_EXPERTS + self.slot_words + slot])
        first = UNION_EXPERTS + 2 * self.slot_words + slot * self.entry_stride
        expert = Int32(p.uni[UNION_EXPERTS + slot])
        row = 32 * (cute.arch.warp_idx() % 4) + lane
        # Both warpgroups read the same TMEM rows and handle disjoint slot entries.
        acc, vals = self.load_accumulator(p, acc, t_acc, row, True)
        mates = [cute.arch.shuffle_sync_bfly(vals[c], offset=1) for c in range(nt)]
        # For MXFP8, stage the 64 SwiGLU columns per slot-token in ATT (free during MLP).
        att_stage = cute.make_tensor(p.att.iterator, cute.make_layout((nt, 64), stride=(64, 1)))
        if cutlass.const_expr(not self.is_nvfp4):
            self.csync.sync()
        pair_col = row // 2  # 0..63
        out_pair = a * 32 + row // 4
        # A warpgroup covers two entries: adjacent lanes own the same column but
        # different tokens. Exchange their gate/up rows before selecting the token.
        for first_i in cutlass.range(2 * (warp // 4), count, 4, unroll=1):
            i = first_i + lane % 2
            entry = Int32(p.uni[first + cutlass.min(i, count - 1)])
            token = entry // k
            own = pick(vals, token)
            mate = pick(mates, token)
            even = lane % 2 == 0
            g = self.scaled(p, 0, expert, p.amax[token], cutlass.select_(even, own, mate))
            u = self.scaled(p, 0, expert, p.amax[token], cutlass.select_(even, mate, own))
            weight = p.route[token, k + entry - token * k]
            act = bf16_round(self.swiglu(bf16_round(g), bf16_round(u)) * weight)
            act_hi = cute.arch.shuffle_sync_down(act, offset=2)
            if i < count:
                if cutlass.const_expr(not self.is_nvfp4):
                    att_stage[i, pair_col] = act
                if lane % 4 < 2:
                    pair = pack_bf16x2(act, act_hi)
                    index = (slot * nt + i) * (self.width // 2) + out_pair
                    if cutlass.const_expr(self.is_nvfp4):
                        publish(p.act, index, as_float(pair), epoch)
                    else:
                        cute.recast_tensor(p.act, Int32)[index] = pair
        if cutlass.const_expr(not self.is_nvfp4):
            self.csync.sync()
            # Fuse MXFP8 quantization of the tile's two 32-col blocks per active token.
            if tid < 2 * count:
                i = tid // 2
                b2 = tid - 2 * i
                x32 = cute.make_rmem_tensor((32,), Float32)
                for e in cutlass.range_constexpr(32):
                    x32[e] = att_stage[i, b2 * 32 + e]
                _, codes, exponent = mxfp8_block(x32)
                act_q_i32, act_s_u8 = self.down_activation_views(p)
                row_idx = slot * nt + i
                blk = 2 * a + b2
                for j in cutlass.range_constexpr(8):
                    act_q_i32[row_idx, blk * 8 + j] = mxfp8_code_word(codes, j)
                act_s_u8[row_idx, blk] = Uint8(exponent)
            # All compute warps' stores precede thread 0's counter increment.
            self.csync.sync()
            if tid == 0:
                done_ptr = cute.recast_ptr(p.act_done.iterator, dtype=Int32)
                old = cute.arch.atomic_add(
                    done_ptr + slot * SLOT_LINE_I32, Int32(1), sem="acq_rel", scope="gpu"
                )
                if old == self.gate_tiles - 1:
                    cute.arch.atomic_add(
                        done_ptr + slot * SLOT_LINE_I32,
                        Int32(-self.gate_tiles),
                        sem="relaxed",
                        scope="gpu",
                    )
                    cute.arch.fence_acq_rel_gpu()
                    publish(p.act_ready, slot * SLOT_LINE_I64, Float32(1.0), epoch)
        return acc

    @cute.jit
    def publish_nvfp4_row(self, p, slot, i, epoch, tid, warp, lane):
        # row.poll_quant includes the nested row.wait ranges for its tagged BF16 pairs.
        with self.trace_region("row.poll_quant"):
            self.quantize_row_nvfp4(p, slot, i, epoch, tid, warp, lane)
        self.csync.sync()
        if tid == 0:
            cute.arch.fence_acq_rel_gpu()
            publish(p.act_ready, slot * SLOT_LINE_I64 + i, Float32(1.0), epoch)

    @cute.jit
    def quantize_row_nvfp4(self, p: TcVisitParams, slot, i, epoch, tid, warp, lane):
        """Quantize one routed row with a shared CTA amax."""
        nt = self.tokens
        blocks_per_row = self.width // 16
        rounds = -(-blocks_per_row // COMPUTE_THREADS)
        x = cute.make_rmem_tensor((rounds, 16), Float32)
        x.fill(0.0)
        partial = Float32(0.0)
        row_idx = slot * nt + i
        for r in cutlass.range_constexpr(rounds):
            blk = r * COMPUTE_THREADS + tid
            # Poll with whole warps; excess lanes in the tail repeat the last valid block.
            warp_first_block = blk - lane  # r * COMPUTE_THREADS + 32 * warp
            if warp_first_block < blocks_per_row:
                start = row_idx * (self.width // 2) + 8 * cutlass.min(blk, blocks_per_row - 1)
                pairs = cute.make_rmem_tensor((8,), Float32)
                with self.trace_region("row.wait"):
                    fetch([(p.act, start, 8)], pairs, epoch, uniform=True, backoff=BACKOFF_NS)
                raw_bf16 = cute.recast_tensor(pairs, BFloat16)
                for k in cutlass.range_constexpr(2):
                    part = bf16x8_to_f32(cute.local_tile(raw_bf16, (8,), (k,)))
                    for e in cutlass.range_constexpr(8):
                        x[r, 8 * k + e] = part[e]
                partial = f32_op("max", partial, block_max(x[r, None], 16))
        amax = cta_max(p.red, self.csync, [partial], AMAX_RED, warp, lane)[0]
        amax_f32 = cute.make_tensor(
            cute.recast_ptr(p.act_amax.iterator, dtype=Float32),
            cute.make_layout((self.slots * SLOT_LINE_I32,)),
        )
        if tid == 0:
            amax_f32[slot * SLOT_LINE_I32 + i] = amax
        act_q_i32, act_s_u8 = self.down_activation_views(p)
        for r in cutlass.range_constexpr(rounds):
            blk = r * COMPUTE_THREADS + tid
            if blk < blocks_per_row:
                w0, w1, scale_byte = packed_nvfp4_block(x[r, None], amax)
                act_q_i32[row_idx, 2 * blk] = w0
                act_q_i32[row_idx, 2 * blk + 1] = w1
                act_s_u8[row_idx, blk] = Uint8(scale_byte)

    # ------------------------------------------ DOWN B staging + epilogue

    @cute.jit
    def prepare_down_b(self, p: TcVisitParams, down_b, slot, epoch, tid):
        """Acquire every active row and load ``slot``'s quantized activations into the
        next ``down_b`` stage (``sEB_down`` SW128 + ``sESFB_down`` ``BlockScaledBasicChunk``),
        zero-filling unused rows and NVFP4 W2 tail columns."""
        nt = self.tokens
        count = Int32(p.uni[UNION_EXPERTS + self.slot_words + slot])
        with self.trace_region("down.act"):
            if tid < 32:
                if cutlass.const_expr(self.is_nvfp4):
                    # The publisher's release fence covers its separate code, scale and amax stores.
                    row = cutlass.min(tid, count - 1)
                    flag = p.act_ready.iterator + slot * SLOT_LINE_I64 + row
                    # Unlike tagged.fetch, this measured acquire loop compares the whole word;
                    # publish_nvfp4_row must keep its payload fixed at 1.0.
                    expected = pack_tagged(Float32(1.0), epoch)
                    ready = Int32(0)
                    while ready == 0:
                        word = cute.arch.load(flag, Int64, sem="acquire", scope="gpu")
                        ready = Int32(cute.arch.vote_all_sync(word == expected))
                        if ready == 0:
                            nanosleep(BACKOFF_NS)
                else:
                    seen = cute.make_rmem_tensor((1,), Float32)
                    fetch(
                        [(p.act_ready, slot * SLOT_LINE_I64, 1)],
                        seen,
                        epoch,
                        uniform=True,
                        backoff=BACKOFF_NS,
                    )
                    cute.arch.fence_acq_rel_gpu()
            self.csync.sync()
        with down_b.produce() as bh:
            act_q_ptr = cute.recast_ptr(p.act_q.iterator, dtype=Int32)
            act_s_ptr = cute.recast_ptr(p.act_s.iterator, dtype=Int32)
            self.stage_activation_codes(
                p.sEB_down,
                bh.index,
                self.w2_k_stages,
                act_q_ptr,
                self.act_q_words,
                count,
                tid,
                slot,
            )
            self.stage_activation_scales(
                p.sESFB_down, bh.index, self.w2_k_stages * self.sf_atoms,
                act_s_ptr + slot * nt * self.act_s_words, self.act_s_words, count,
                self.act_s_words, tid,
            )  # fmt: skip
        return down_b

    @cute.jit
    def down_epilogue(self, p: TcVisitParams, acc, t_acc, a, slot, epoch, warp, lane):
        """Consume one 128-row DOWN accumulator tile, apply NVFP4 row scale, and publish bf16
        results to ``p.down``."""
        nt = self.tokens
        count = Int32(p.uni[UNION_EXPERTS + self.slot_words + slot])
        first = UNION_EXPERTS + 2 * self.slot_words + slot * self.entry_stride
        entries = [Int32(p.uni[first + i]) for i in range(nt)]
        expert = Int32(p.uni[UNION_EXPERTS + slot])
        row = 32 * (cute.arch.warp_idx() % 4) + lane
        acc, vals = self.load_accumulator(p, acc, t_acc, row, warp < 4)
        if warp < 4:
            lane_amax = Float32(0.0)
            if cutlass.const_expr(self.is_nvfp4):
                # Each warp gathers all active row scales in one coalesced load.
                amax_ptr = cute.recast_ptr(p.act_amax.iterator, dtype=Float32)
                lane_amax = cute.arch.load(
                    amax_ptr + slot * SLOT_LINE_I32 + cutlass.min(lane, count - 1),
                    Float32,
                    sem="relaxed",
                    scope="gpu",
                )
            out_row = a * TC_M + row
            for i in cutlass.range(count, unroll=1):
                row_amax = Float32(0.0)
                if cutlass.const_expr(self.is_nvfp4):
                    row_amax = cute.arch.shuffle_sync(lane_amax, offset=i)
                y = self.scaled(p, 1, expert, row_amax, pick(vals, i))
                index = pick(entries, i) * self.hidden + out_row
                publish(p.down, index, bf16_round(y), epoch)
        return acc

    @cute.jit
    def reduce_tokens(self, p, a, pos, epoch, tid, lane):
        """Each half-warp loads half the experts of its token's 16 output columns."""
        if cutlass.const_expr(not self.split_reduce):
            return InklingMultiVisitKernel.reduce_tokens(self, p, a, pos, epoch, tid, lane)
        nt, k = self.tokens, self.top_k
        active = tid // 32 < nt
        t = cutlass.min(tid // 32, Int32(nt - 1))
        col = a * 16 + lane % 16
        half = lane // 16
        half_k = k // 2
        vals = cute.make_rmem_tensor((half_k + 1,), Float32)
        segments = [
            (p.down, (t * k + half * half_k + r) * self.hidden + col, 1) for r in range(half_k)
        ]
        segments.append((p.resid, t * self.hidden + col, 1))
        fetch(segments, vals, epoch, uniform=True)
        acc = Float32(0.0)
        for r in cutlass.range_constexpr(half_k):
            acc = acc + vals[r]
        # The upper half continues the lower half's fp32 sum in ascending rank order.
        acc = cute.arch.shuffle_sync_bfly(acc, offset=16)
        for r in cutlass.range_constexpr(half_k):
            acc = acc + vals[r]
        own = active & (half == 1)
        z = self.block_conv(p.ring_mlp, p.mlp_conv, col, pos, t, own, bf16_round(acc))
        if own:
            p.out[t * self.hidden + col] = BFloat16(vals[half_k] + z)

    # ----------------------------------------------------------------- kernel

    params_type = TcVisitParams

    def begin_visit(self, bound, layouts: dict) -> dict:
        if self.is_nvfp4:
            mma_op = tcgen05.MmaMXF4NVF4Op(
                Float8E4M3FN, (TC_M, TC_N, 64), tcgen05.CtaGroup.ONE, tcgen05.OperandSource.SMEM
            )
        else:
            mma_op = tcgen05.MmaMXF8F6F4Op(
                Float8E4M3FN,
                Float8E4M3FN,
                (TC_M, TC_N, 32),
                tcgen05.CtaGroup.ONE,
                tcgen05.OperandSource.SMEM,
                OperandMajorMode.K,
                OperandMajorMode.K,
            )
        tiled_mma = cute.make_tiled_mma(mma_op)
        mma_tile = (TC_M, TC_N, self.tc_tile_k)
        layouts["EA"] = sm100_utils.make_smem_layout_a(
            tiled_mma, mma_tile, self.a_dt, self.ew_stages
        )
        layouts["ESFA"] = blockscaled_utils.make_smem_layout_sfa(
            tiled_mma, mma_tile, self.sf_vec, self.ew_stages
        )
        self.begin_roles(work=bound, layouts=layouts)
        ex_u8 = cute.recast_ptr(self.buffer("EX").iterator, dtype=Uint8)

        def activation_views(stages: int) -> tuple[cute.Tensor, cute.Tensor]:
            # W13 and double-buffered W2 reuse EX; each puts its scales after its B stages.
            b = sm100_utils.make_smem_layout_b(tiled_mma, mma_tile, self.a_dt, stages)
            sfb = blockscaled_utils.make_smem_layout_sfb(tiled_mma, mma_tile, self.sf_vec, stages)
            return (
                cute.make_tensor(cute.recast_ptr(ex_u8, b.inner, dtype=self.a_dt), b.outer),
                cute.make_tensor(
                    cute.recast_ptr(ex_u8 + stages * B_STAGE_BYTES, dtype=self.sf_dt), sfb
                ),
            )

        b_w13, sfb_w13 = activation_views(self.w13_k_stages)
        b_down, sfb_down = activation_views(2 * self.w2_k_stages)
        acc_shape = tiled_mma.partition_shape_C((TC_M, TC_N))
        return {
            "tiled_mma": tiled_mma,
            "sEA_mma": self.buffer("EA"),
            "sESFA_mma": self.buffer("ESFA"),
            "sEB_w13": b_w13,
            "sESFB_w13": sfb_w13,
            "sEB_down": b_down,
            "sESFB_down": sfb_down,
            "acc_layout": tiled_mma.make_fragment_C(cute.append(acc_shape, 2)).layout,
            "acc_fake": tiled_mma.make_fragment_C(acc_shape),
        }

    def fake_expert_args(self) -> list:
        """Uint8 expert weights and CUTLASS-repacked Int32 scales for native TMA."""
        e = self.experts
        w13_bytes = self.w13_k_stages * TC_ROW_BYTES
        w2_bytes = 4 * self.act_q_words
        return [
            make_fake_compact_tensor(Uint8, (e * 2 * self.width, w13_bytes)),
            make_fake_compact_tensor(Uint8, (e * self.hidden, w2_bytes)),
            make_fake_compact_tensor(
                Int32, (e * self.gate_tiles * self.w13_k_stages, self.sf_atoms, 128)
            ),
            make_fake_compact_tensor(
                Int32, (e * self.down_items_per_slot * self.w2_k_stages, self.sf_atoms, 128)
            ),
        ]
