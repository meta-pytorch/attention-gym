"""One Inkling 2 Mini visit over ``tokens`` consecutive tokens of one sequence (2 to 8; 8 is
the DSpark verify block) as one persistent warpdrive launch (``InklingMultiVisitKernel``):
``visit_kernel``'s launch with a token block in place of the token, as a subclass that
overrides its rows.

Token t sits at position ``pos + t``. The launch implements ``ref.attention_block`` and
``ref.mlp_block`` on ``(tokens, hidden)`` inputs (``start=None``), causal inside the block::

    CTA (q,t)   one query's block residual and RMSNorm for token t, published;
                without messages every CTA copies all tokens' rows into xs
    [messages]  MSGDOWN, GATEMIX over the block's tokens; one owner per (stream, token)
                normalizes the gated row, and a QKV CTA copies only its projection's stream
    QKV         32-row tiles x hidden x all tokens   -> bf16 projections per token (tagged)
    ATTN        kv head x KV split, all tokens: splits with keys score the group's q heads
                against cached keys on tensor cores (``attention_group``). Only the newest
                split convolves the block's K/V, updates their rings, and scores its new keys
                with the causal mask. Static owners merge flash partials per (q head, token)
                and publish the gated o_proj inputs; when ATTN items outnumber CTAs, only the
                head's last finisher merges, so it cannot wait on work queued behind itself
    OPROJ       row tile x half (up to 4 tokens, if a half's inputs fit a row of xs; else
                quarter) of the q heads, all tokens (inputs fetched merged into ``OIN``, a
                view of xs with rows of the split's width); the last split's item reduces
                all tokens: the post-attention convolution runs over the block through the
                ring
    ROUTER CTAs token t's router input (its MLP prologue, or with messages its gathered MLP
                stream) on each of the 4 CTAs holding a router tile of token t, the residual
                polled after everything else of the prologue
    [messages]  MSGDOWN, GATEMIX of the MLP gate over the MLP prologue (the last tokens CTAs
                each compute and share one token's row)
    ROUTER      32 router rows x one token (on the CTA's own row); without messages the
                tile-0 CTA quantizes and shares its token's row after publishing the logits
    union       every CTA, before its first expert row: routes every token (a warp each)
                from the published logits and builds the union of their experts, in
                ascending order, as slots with token lists and weights (CTA 0 publishes it);
                stages the quantized inputs before releasing the expert roles
    GATEUP      union slot u x tile: the expert's 16 gate + 16 up rows x its tokens
    DOWN        DOWN_TILES row tiles x slot u: 32 down rows each x its tokens' activations
                (fetched once per item)
    REDUCE      row tile: each token's top-k down outputs in ascending expert order,
                post-MLP convolution over the block, residual -> output

GEMVs stream each weight tile once for the whole block, on tensor cores with the tokens as the
MMA's N (``examples.megakernel.multi_gemv``); quantized experts give the bf16-dequantized experts'
results bit for bit. A slot past the union's size is skipped by both roles alike (the load warp
reads the size and the slots' experts once). Each OPROJ row tile 0 item publishes its O partial
(and the residual on the last split), then acquires the TMA reads of the KV block holding ``pos``
(``acquire_pos_block``) before storing its heads' K/V rows. ``pos + tokens <= max_len`` is the
caller's contract and rows at or past ``max_len`` are not stored. The rings must hold the block
plus the convolution history (``tokens + conv_kernel - 1 <= RING``).

xs (``x_rows`` rows, padded for ``examples.megakernel.multi_gemv``) also holds, during ATTN rows,
the items' bf16 head vectors and fp32 scores (``qkvs_view``, ``scores_view``);
OPROJ inputs alternate between rows ``0 .. tokens`` and ``tokens .. 2 tokens`` of its view
``OIN``; the MLP reads its inputs from rows ``0 .. tokens`` and one expert's activations from
rows ``tokens .. 2 tokens``.
"""

import math

import cutlass
from cutlass import BFloat16, Float32, Int32, Int64, cute

from attn_gym.warpdrive import NamedBarrier
from attn_gym.warpdrive.examples.inkling_megakernel.attn_half import (
    ATTN,
    GATE,
    KDYN,
    O_SPLITS,
    QKV,
    REL,
    SINK,
    VDYN,
    AttentionHalf,
    K,
    Q,
    V,
    clip_factor,
)
from attn_gym.warpdrive.examples.inkling_megakernel.block_message import block_message_row
from attn_gym.warpdrive.examples.inkling_megakernel.common import (
    GATE_RANK,
    GATE_SPLITS,
    GATE_TILES,
    GATEMIX,
    GATES,
    MAX_BLOCKS,
    MIX_STAGES,
    MLP_GATE,
    MSGDOWN,
    RING,
    STATES,
    state_probabilities,
)
from attn_gym.warpdrive.examples.inkling_megakernel.mlp_half import (
    AMAX_RED,
    DOWN,
    GATEUP,
    ROUTER,
    MlpHalf,
)
from attn_gym.warpdrive.examples.inkling_megakernel.visit_kernel import (
    InklingQuantVisitKernel,
    InklingVisitKernel,
)
from attn_gym.warpdrive.examples.megakernel.act_quant import (
    block_max,
    cta_max,
    f32_op,
    pack_bf16x2,
    quantize_chunk,
    quantize_rows,
)
from attn_gym.warpdrive.examples.megakernel.constants import (
    BACKOFF_NS,
    BLOCK,
    BOX,
    COMPUTE_THREADS,
    COMPUTE_WARPS,
    DBUF_FLOATS,
    EVICT_FIRST,
    HEAD_DIM,
    LOG2E,
    MMA_N,
    QBOX,
    RED_VALUES,
    ROWS,
    TILE_K,
    X_PAD,
)
from attn_gym.warpdrive.examples.megakernel.formats import BF16, NVFP4
from attn_gym.warpdrive.examples.megakernel.multi_gemv import (
    finish,
    gemv_bf16,
    gemv_quant,
    ldmatrix_x4,
    mma_bf16,
    mma_unit,
)
from attn_gym.warpdrive.examples.megakernel.regmath import (
    as_bits,
    as_float,
    bf16_round,
    cta_sum,
    fast_tanh,
    fp32,
    fp32_reciprocal,
    group_reduce,
    group_sum,
    load_frag,
    load_words16,
    rcp_approx,
)
from attn_gym.warpdrive.examples.megakernel.ring import (
    box_layout,
    load_boxes,
    load_tiles,
    swizzled_atom,
)
from attn_gym.warpdrive.examples.megakernel.tagged import (
    fetch,
    load_vector,
    publish,
)

REDUCE = 9  # after the message-gate ops
MAX_TOKENS = 8
UNION_EXPERTS = 4  # union words: the size at 0, slot experts from here, then counts, entries
DOWN_TILES = 6  # down row tiles per DOWN item: one activation fetch and quantization serve them
# Shared input row and ready-flag kinds.
ATTN_PROLOGUE, MLP_PROLOGUE, ATTN_GATHER, MLP_GATHER, MSG_PROLOGUE = range(5)
SCORE_STRIDE = BLOCK + 8  # floats per token row of SCORES (padded: rows in distinct banks)
LAST_FLAG = 383  # RED word of an ATTN item's last-split flag (``merge_if_last``)
CHOSEN_WORD = 128  # RED word of ``route``'s first chosen-expert word (``chosen_words``)


def ordered_key(x):
    """An Int32 that orders as the fp32 ``x`` does (``x`` not NaN; -0 below +0)."""
    word = as_bits(x)
    return word ^ ((word >> 31) & Int32(0x7FFFFFFF))


def group_max(v, width: int):
    return group_reduce(cutlass.max, v, width)


def pick(values: list, i):
    """``values[i]`` for a dynamic ``i`` < ``len(values)`` (a select chain)."""
    out = values[0]
    for j in range(1, len(values)):
        out = cutlass.select_(i == j, values[j], out)
    return out


class InklingMultiVisitKernel(InklingVisitKernel):
    """A visit over ``tokens`` consecutive tokens (see the module docstring); the other
    constructor arguments are ``InklingVisitKernel``'s."""

    union_reader_warps = 1  # load

    def __init__(self, *, tokens: int, **kwargs):
        if not 2 <= tokens <= MAX_TOKENS:
            raise ValueError(f"tokens must be in [2, {MAX_TOKENS}], got {tokens}")
        self.tokens = tokens
        super().__init__(**kwargs)
        # o_proj split-K: halves of the q heads up to 4 tokens (one OPROJ item per CTA; with 8
        # the fetched inputs would not fit the registers) if a half's inputs fit a row of xs
        # (``OIN``), else quarters (whose geometry ``init_attention`` checked).
        halves = tokens <= 4 and self.q_heads // 2 * HEAD_DIM <= self.hidden
        self.o_splits = 2 if halves else O_SPLITS
        self.heads_per_split = self.q_heads // self.o_splits
        self.oproj_k_tiles = self.heads_per_split * HEAD_DIM // TILE_K
        # Compute warps arrive after building the union; each reader warp waits once.
        self.union_built = NamedBarrier(threads=COMPUTE_THREADS + 32 * self.union_reader_warps)
        if tokens + self.conv_kernel - 1 > RING:
            raise ValueError("the rings must hold the block and the convolution history")
        if self.conv_kernel != 4:
            raise ValueError("a lane loads a convolution's 4 taps of its 4 channels as vectors")
        if (self.hidden // ROWS) % DOWN_TILES:
            raise ValueError(f"DOWN items take {DOWN_TILES} row tiles of the hidden size")
        if self.queries * tokens > self.x_rows:
            raise ValueError("the prologue's inputs exceed xs")
        if self.d_rel % 16:
            raise ValueError("the relative bias runs on m16n8k16 MMAs: d_rel must be 16k")
        if self.extent < tokens or (not self.full and self.window < tokens):
            raise ValueError(
                "the block's new keys are scored at every distance below tokens: need a "
                f"window and relative-bias extent of at least {tokens}"
            )
        if self.experts > COMPUTE_THREADS:
            raise ValueError(
                f"the union counts one expert per compute thread and a lane's chosen experts "
                f"in 8 bits: need at most {COMPUTE_THREADS} experts"
            )
        stride = self.hidden + self.x_pad
        if self.tokens * self.group_words + 4 * self.score_floats > self.x_rows * stride:
            raise ValueError("the ATTN items' head vectors and scores exceed xs")

    # ------------------------------------------------------------------ sizes

    @property
    def x_rows(self) -> int:
        return max(self.streams * self.tokens, 2 * self.tokens)

    mix_floats = 4  # unused: multi-token GATEMIX reads prologues' fp32 outputs from xraw

    qkvs_floats = 4  # unused: the items' head vectors live in xs (``qkvs_view``)

    @property
    def route_rows(self) -> int:
        return self.tokens

    @property
    def amax_floats(self) -> int:
        """AMAX: each token's quantized MLP input's (a DOWN item keeps its rows' in registers:
        the next item may rewrite them before every thread finished reading)."""
        return self.tokens

    @property
    def slots(self) -> int:
        """Union slots: at most every token's top k distinct experts."""
        return min(self.experts, self.tokens * self.top_k)

    @property
    def slot_words(self) -> int:
        """Union words of the slots' experts and of their counts: slots padded to lanes."""
        return -(-self.slots // 32) * 32

    @property
    def entry_stride(self) -> int:
        """Union words of a slot's token entries (4-word aligned)."""
        return 4 if self.tokens <= 4 else 8

    @property
    def union_words(self) -> int:
        return UNION_EXPERTS + 2 * self.slot_words + self.slots * self.entry_stride

    @property
    def extra_smem_bytes(self) -> int:
        return 4 * self.union_words

    x_pad = X_PAD  # (``examples.megakernel.multi_gemv``)

    def extra_buffers(self):
        self.smem_plan.buffer("UNI", Float32, align=16)
        self.smem_plan.buffer("OIN", BFloat16, align=16, overlaps="X")

    def extra_stage_buffers(self, w) -> dict:
        """Swizzled views of the weight stages for the GEMVs' TMA boxes
        (``examples.megakernel.multi_gemv``)."""
        views = {"WS": self.smem_plan.buffer("WS", BFloat16, align=1024, overlaps=w)}
        if self.uses_meta_ring:
            views["QWS"] = self.smem_plan.buffer("QWS", Int32, align=1024, overlaps=w)
        return views

    def extra_layouts(self) -> dict:
        width = self.heads_per_split * HEAD_DIM
        layouts = {
            "UNI": cute.make_layout((self.union_words,)),
            # Two buffers of the OPROJ inputs, ``tokens`` rows each (``fetch_o_inputs``).
            "OIN": cute.make_layout((2 * self.tokens, width), stride=(width + self.x_pad, 1)),
            "WS": box_layout(BFloat16, self.stages),
        }
        if self.uses_meta_ring:
            layouts["QWS"] = box_layout(Int32, self.stages)
        return layouts

    def weight_target(self) -> tuple:
        return "WS", (ROWS, BOX)

    def weight_atom(self, src):
        return swizzled_atom(src, BFloat16)

    def mlp_targets(self) -> list:
        targets = [("WS", (ROWS, BOX))]
        if not self.quantized:
            return targets * 3
        targets += [("QWS", (ROWS, QBOX))] * 2
        return targets + [("S", (1, self.meta_subtiles, self.scale_words))] * 2

    def target_atom(self, name: str, src, box: tuple[int, ...]) -> tuple:
        if name in ("WS", "QWS"):
            return swizzled_atom(src, BFloat16 if name == "WS" else Int32)
        return MlpHalf.target_atom(self, name, src, box)

    def get_name(self) -> str:
        return (
            super()
            .get_name()
            .replace("warpdrive_inkling_visit_", f"warpdrive_inkling_t{self.tokens}_")
        )

    def attention_rows(self) -> list[list[int]]:
        return self._attention_rows(self.kv_heads, self.o_splits)

    def gate_rows(self, gates: range) -> list[list[int]]:
        """Multi-token message items: x-half MSGDOWN (splits ``0 .. GATE_SPLITS - 1``) of
        ``gates``, plus on the attention half (``0 in gates``) all ``GATES``' folded m-half
        MSGDOWN (splits ``GATE_SPLITS .. 2 * GATE_SPLITS - 1``, hidden behind ATTN_PROLOGUE),
        then GATEMIX of ``gates``."""
        if not self.messages:
            return []
        tiles = [s * GATE_TILES + i for s in gates for i in range(GATE_TILES)]
        rows = [[MSGDOWN, t, k] for t in tiles for k in range(GATE_SPLITS)]
        if 0 in gates:
            m_tiles = range(GATES * GATE_TILES)
            rows += [[MSGDOWN, t, GATE_SPLITS + k] for t in m_tiles for k in range(GATE_SPLITS)]
        mix_tiles = self.hidden // (MIX_STAGES * ROWS)
        return rows + [[GATEMIX, t, s] for s in gates for t in range(mix_tiles)]

    def attention_scratch_shapes(self) -> dict[str, int]:
        shapes = {k: self.tokens * size for k, size in super().attention_scratch_shapes().items()}
        # The merged o_proj inputs and each q head's count of finished ATTN items.
        nt, h = self.tokens, self.hidden
        return shapes | {
            "o_in": nt * self.q_heads * (HEAD_DIM // 2),  # bf16 pairs in tagged words
            "count": self.q_heads,
            # Shared attention and MLP input rows (bf16, 4 per word) and their ready flags.
            "xin": self.shared_layout(MLP_GATHER + 1)[0] * h // 4,
            "flags": self.flag_layout(MSG_PROLOGUE + 1)[0],
        }

    def mlp_scratch_shapes(self) -> dict[str, int]:
        t, k = self.tokens, self.top_k
        return {
            "logits": t * self.experts,
            "union": self.union_words,
            "act": self.slots * t * self.width,
            "down": t * k * self.hidden,
        }

    def gate_scratch_shapes(self) -> dict[str, int]:
        if not self.messages:
            return {}
        nt, h = self.tokens, self.hidden
        return {
            "h_part": nt * 2 * GATE_SPLITS * GATES * GATE_RANK,
            "gated": nt * GATES * h,
            # Unnormalized fp32 block residuals from ATTN_PROLOGUE (queries) and MLP_PROLOGUE (1),
            # plus folded messages (fp32 msg_raw) and their bf16 norms (msg_xin), hot in L2.
            "xraw": (self.queries + 1) * nt * h // 2,
            "msg_raw": GATES * nt * h // 2,
            "msg_xin": GATES * nt * h // 4,
        }

    # ------------------------------------------------------------------ roles

    def expert_load_views(self, p, w, meta):
        if self.quantized:
            w = w.views(QWS=p.sQWS)
            meta = meta.views(S=p.sS)
        return w, meta

    @cute.jit
    def load_expert_item(self, p, w, meta, op, a, expert):
        if op == GATEUP:
            w, meta = self.load_expert(p, w, meta, op, a, expert)
        else:
            for i in cutlass.range_constexpr(DOWN_TILES):
                w, meta = self.load_expert(p, w, meta, op, a * DOWN_TILES + i, expert)
        return w, meta

    def handles_expert_row(self, op, slot, union):
        return slot < union

    @cute.jit
    def load_rows(self, p, w, meta, work):
        w, meta = self.expert_load_views(p, w.views(KV=p.sKV, WS=p.sWS), meta)
        pos = Int32(p.pos[0])
        lane = cute.arch.lane_idx()
        union = Int32(-1)  # the union's size once polled
        slot_experts = cute.make_rmem_tensor((self.slot_words // 32,), Int32)
        slot_experts.fill(0)
        while work.valid:
            op, a, b, _row = work.item
            if op < ROUTER:
                w = self.load_attention(p, w, op, a, b, pos)
            elif op == ROUTER:
                w = self.load_stages(
                    w, p.tma_mlp[0], p.gmem_mlp[0], a, 0, self.hidden_k_tiles, "W"
                )
            elif (op == GATEUP) | (op == DOWN):
                if union < 0:
                    with self.trace_region("route"):
                        union = self.read_union(p, slot_experts, lane)
                if self.handles_expert_row(op, b, union):
                    expert = self.slot_value(slot_experts, b)
                    w, meta = self.load_expert_item(p, w, meta, op, a, expert)
            if cutlass.const_expr(self.messages):
                if (op == MSGDOWN) | (op == GATEMIX):
                    w = self.load_gate_item(p, w, op, a, b)
            work.advance()
        return w, meta, work

    @cute.jit
    def load_stages(self, w, atom, tiles, row, k0, count: cutlass.Constexpr,
                    buffer: cutlass.Constexpr, *, pad_k: cutlass.Constexpr = False):  # fmt: skip
        """GEMV weight stages as swizzled boxes into ``buffer``'s swizzled view (``W`` -> ``WS``,
        ``QW`` -> ``QWS``; ``examples.megakernel.ring.load_boxes``)."""
        return load_boxes(w, atom, tiles, row, k0, count, {"W": "WS", "QW": "QWS"}[buffer],
                          pad_k=pad_k)  # fmt: skip

    @cute.jit
    def load_gate_item(self, p, w, op, a, b):
        """MSGDOWN: ``GATE_SPLITS`` stages of ``down``. GATEMIX: one 16 KB ``WS`` stage holding
        four swizzled ``(ROWS, BOX)`` bf16 boxes — F and G for ``MIX_STAGES`` (= 2) consecutive
        32-row tiles (64 rows total) of gate ``b``."""
        g = p.gate
        if op == MSGDOWN:
            per = self.hidden // TILE_K // GATE_SPLITS
            w = self.load_stages(w, g.tma[0], g.gmem[0], a, b * per, per, "W")
        else:
            r0 = b * (self.hidden // ROWS) + a * MIX_STAGES
            with w.produce() as h:
                stage = h.view("WS")
                for st in cutlass.range_constexpr(MIX_STAGES):
                    for fg in cutlass.range_constexpr(2):
                        cute.copy(
                            g.tma[1],
                            g.gmem[1][None, r0 + st, fg],
                            stage[None, 2 * st + fg],
                            tma_bar_ptr=h.barrier,
                            cache_policy=Int64(EVICT_FIRST),
                        )
        return w

    @cute.jit
    def compute_rows(self, p, w, experts, work, me):
        # Both engines walk the same schedule. Only expert items advance engine-specific state:
        # the scale consumer for warp MMA, or the accumulator pipeline for native tcgen05.
        tid, warp, lane = me.tid, me.warp, me.lane
        cta = cute.arch.block_idx()[0]
        grid = cute.arch.grid_dim()[0]
        epoch = self.retire_cta_epoch(p, tid)
        pos = Int32(p.pos[0])
        with self.trace_region("normalize"):
            n_rows = self.queries * self.tokens
            idx = cta
            while idx < n_rows:
                with self.trace_region("rows.own"):
                    self.attn_prologue_row(p, idx, epoch, tid, warp, lane)
                idx = idx + grid
            if cutlass.const_expr(self.messages):
                # Use the remaining CTAs for folded messages when the grid has room.
                n_msg = GATES * self.tokens
                if grid > n_rows:
                    if cta >= n_rows:
                        idx = cta - n_rows
                        while idx < n_msg:
                            self.msg_prologue_row(
                                p, idx // self.tokens, idx % self.tokens, epoch, tid, warp, lane
                            )
                            idx = idx + (grid - n_rows)
                else:
                    idx = cta
                    while idx < n_msg:
                        self.msg_prologue_row(
                            p, idx // self.tokens, idx % self.tokens, epoch, tid, warp, lane
                        )
                        idx = idx + grid
            else:
                self.copy_rows(p, epoch, tid, ATTN_PROLOGUE)
        self.stage_scales(p, tid)
        obuf = Int32(self.tokens)
        union = Int32(-1)
        mlp = Int32(0)
        gathered = Int32(0)
        # Which rows xs holds: a prologue (0 or 1), folded message (10+s) or QKV input (20+s).
        xs_src = Int32(-1)
        attn_f = Int32(0)
        mlp_f = Int32(0)
        msg_f = Int32(0)
        while work.valid:
            op, a, b, item = work.item
            if cutlass.const_expr(self.messages):
                if (mlp == 0) & self.is_mlp_row(op, a, b):
                    # The last ``tokens`` CTAs carry fewer OPROJ items, so they finish attention
                    # early and precompute MLP_PROLOGUE while the rest finish OPROJ.
                    if cta >= grid - self.tokens:
                        with self.trace_region("mlp.prologue", payload=item):
                            self.own_rows(p, grid - 1 - cta, epoch, tid, warp, lane, MLP_PROLOGUE)
                    mlp = Int32(1)
                w, gathered, xs_src, attn_f, mlp_f, msg_f = self.message_row(
                    p, w, op, a, b, gathered, xs_src, attn_f, mlp_f, msg_f,
                    epoch, tid, warp, lane, item,
                )  # fmt: skip
            if op < ROUTER:
                w, obuf = self.attention_row(
                    p, w, op, a, b, item, obuf, pos, epoch, tid, warp, lane
                )
            elif (op < MSGDOWN) | (op == REDUCE):
                w, experts, union = self.mlp_row_tokens(
                    p, w, experts, op, a, b, union, pos, epoch, tid, warp, lane, item
                )
            work.advance()
        experts = self.drain_down(p, experts, epoch, warp, lane)
        return w, experts, work

    @cute.jit
    def is_mlp_row(self, op, a, b):
        mlp = ((op >= ROUTER) & (op < MSGDOWN)) | (op == REDUCE)
        if cutlass.const_expr(self.messages):
            # Folded m-half MSGDOWN of MLP_GATE (b >= GATE_SPLITS) runs in the attention half.
            mlp = mlp | ((op == MSGDOWN) & (a >= MLP_GATE * GATE_TILES) & (b < GATE_SPLITS))
            mlp = mlp | ((op == GATEMIX) & (b == MLP_GATE))
        return mlp

    @cute.jit
    def message_row(
        self, p, w, op, a, b, gathered, xs_src, attn_f, mlp_f, msg_f, epoch, tid, warp, lane, item
    ):
        """``InklingVisitKernel.message_row`` with lazy prologue copies, folded m-half MSGDOWN,
        and parallelized ``ATTN_GATHER``."""
        if op == MSGDOWN:
            if b < GATE_SPLITS:
                if a < MLP_GATE * GATE_TILES:
                    if xs_src != 0:
                        self.copy_rows(p, epoch, tid, ATTN_PROLOGUE)
                        xs_src = Int32(0)
                        attn_f = Int32(1)
                else:
                    if xs_src != 1:
                        self.copy_rows(p, epoch, tid, MLP_PROLOGUE)
                        xs_src = Int32(1)
                        mlp_f = Int32(1)
            else:
                s = a // GATE_TILES
                if xs_src != Int32(10) + s:
                    self.copy_stream(p, s, epoch, tid, MSG_PROLOGUE)
                    xs_src = Int32(10) + s
            w = self.msgdown(p, w, a, b, epoch, warp, lane)
        elif op == GATEMIX:
            if b < MLP_GATE:
                if attn_f == 0:
                    self.wait_flags(p, epoch, tid, ATTN_PROLOGUE)
                    attn_f = Int32(1)
            else:
                if mlp_f == 0:
                    self.wait_flags(p, epoch, tid, MLP_PROLOGUE)
                    mlp_f = Int32(1)
            if msg_f == 0:
                self.wait_flags(p, epoch, tid, MSG_PROLOGUE)
                msg_f = Int32(1)
            w = self.gatemix(p, w, a, b, epoch, warp, lane)
        elif op < ROUTER:
            with self.trace_region("gather", payload=item):
                if gathered == 0:
                    self.attn_gather_shared(p, epoch, tid, warp, lane)
                    gathered = Int32(1)
                if op == QKV:
                    stream = self.stream_of(b)
                    if xs_src != 20 + stream:
                        self.copy_stream(p, stream, epoch, tid, ATTN_GATHER)
                        xs_src = 20 + stream
        elif (op >= ROUTER) & (gathered < 2):
            cta = cute.arch.block_idx()[0]
            if cta < self.tokens:
                with self.trace_region("gather", payload=item):
                    self.own_rows(p, cta, epoch, tid, warp, lane, MLP_GATHER)
            gathered = Int32(2)
        return w, gathered, xs_src, attn_f, mlp_f, msg_f

    # ------------------------------------------------------------ prologues

    def shared_layout(self, kind: int) -> tuple[int, int]:
        """``(first row in xin, rows per token)`` of a shared input: the attention
        prologue's rows, the MLP prologue's, the attention gather's, the MLP gather's (kind 4:
        ``(all rows, 0)``)."""
        rows = (self.queries, 1, self.streams if self.messages else 0, 1 if self.messages else 0)
        return self.tokens * sum(rows[:kind]), (rows + (0,))[kind]

    def flag_layout(self, kind: int) -> tuple[int, int]:
        """``(first flag, flag count)`` in ``flags`` for ``kind`` (each count <= 32, so one warp
        polls all flags of a kind in one ``fetch``)."""
        nt = self.tokens
        counts = (
            self.queries * nt,
            nt,
            (self.streams if self.messages else 0) * nt,
            (1 if self.messages else 0) * nt,
            (GATES if self.messages else 0) * nt,
        )
        return sum(counts[:kind]), (counts + (0,))[kind]

    @property
    def router_kind(self) -> int:
        """The kind of the router's input rows: the MLP gather's with message
        gates, else the MLP prologue's. Router CTAs compute their token's rows of this kind
        themselves; every CTA copies the quantized rows for the expert GEMVs."""
        return MLP_GATHER if self.messages else MLP_PROLOGUE

    @cute.jit
    def wait_flags(self, p, epoch, tid, kind: cutlass.Constexpr, stream=None):
        """Warp 0 acquires all flags of this kind, or one stream's token flags (at most 32)."""
        first, count = self.flag_layout(kind)
        if tid < 32:
            seen = cute.make_rmem_tensor((1,), Float32)
            if cutlass.const_expr(stream is not None):
                count = self.tokens
                first = first + stream * count
            fetch(
                [(p.flags, first + cutlass.min(tid, count - 1), 1)],
                seen, epoch, uniform=True, backoff=BACKOFF_NS,
            )  # fmt: skip
            cute.arch.fence_acq_rel_gpu()
            if cutlass.const_expr(kind == self.router_kind and self.activation_format == NVFP4):
                if tid < count:
                    p.amax[tid] = seen[0]
        self.csync.sync()

    @cute.jit
    def own_rows(self, p, t, epoch, tid, warp, lane, kind: cutlass.Constexpr):
        """Produce token t's rows, then make them available to every consuming CTA."""
        with self.trace_region("rows.own"):
            self.token_rows(p, t, epoch, tid, warp, lane, kind)
            self.publish_rows(p, t, epoch, tid, warp, lane, kind)

    @cute.jit
    def publish_rows(self, p, t, epoch, tid, warp, lane, kind: cutlass.Constexpr):
        """Share xs through xin. For quantized expert inputs the flag also carries the row amax."""
        first, nq = self.shared_layout(kind)
        flag0, _ = self.flag_layout(kind)
        if cutlass.const_expr(kind == self.router_kind):
            value = self.share_expert_input(p, t, first, tid, warp, lane)
        else:
            self.store_xs_rows(p, t, t, first, nq, tid)
            value = Float32(1.0)
        self.csync.sync()
        if tid == 0:
            cute.arch.fence_acq_rel_gpu()
            publish(p.flags, flag0 + t, value, epoch)

    @cute.jit
    def share_expert_input(self, p, t, first_row: cutlass.Constexpr, tid, warp, lane):
        source = self.tokens + t
        amax = quantize_rows(
            self.activation_format, p.xs, t, source, 1, 1, self.hidden, p.red, AMAX_RED,
            self.csync, tid, warp, lane,
        )[0]  # fmt: skip
        self.csync.sync()
        self.store_xs_rows(p, t, source, first_row, 1, tid)
        return amax

    @cute.jit
    def store_xs_rows(
        self, p, t, source, first_row: cutlass.Constexpr, nq: cutlass.Constexpr, tid
    ):
        nt, chunks = self.tokens, self.hidden // 16
        for i in cutlass.range_constexpr(-(-nq * chunks // COMPUTE_THREADS)):
            c = i * COMPUTE_THREADS + tid
            if c < nq * chunks:
                q = c // chunks
                chunk = c - q * chunks
                row = cute.recast_tensor(p.xs[q * nt + source, None], Int64)
                index = (first_row + q * nt + t) * chunks + chunk
                for k in cutlass.range_constexpr(4):
                    p.xin[4 * index + k] = row[4 * chunk + k]

    @cute.jit
    def copy_rows(self, p, epoch, tid, kind: cutlass.Constexpr):
        """Once warp 0 saw every flag of ``kind`` (and fenced: an acquire), every CTA copies
        the published rows into its own xs rows (row ``q * tokens + t``) with 32-byte gpu-scope
        loads, and the router input's amax per token into AMAX."""
        first_row, nq = self.shared_layout(kind)
        self.wait_flags(p, epoch, tid, kind)
        if cutlass.const_expr(kind == self.router_kind):
            self.copy_expert_inputs(p, first_row, tid)
        else:
            self.copy_xs_rows(p, p.xin, first_row, nq, tid)
        self.csync.sync()

    @cute.jit
    def copy_expert_inputs(self, p, first_row: cutlass.Constexpr, tid):
        self.copy_xs_rows(p, p.xin, first_row, 1, tid)

    @cute.jit
    def copy_xs_rows(self, p, source, first_row, nq: cutlass.Constexpr, tid):
        chunks = self.hidden // 16  # 32-byte chunks of a bf16 row: 4 int64 words
        total = self.tokens * nq * chunks
        for i in cutlass.range_constexpr(-(-total // COMPUTE_THREADS)):
            c = i * COMPUTE_THREADS + tid
            if c < total:
                xrow = c // chunks
                words = load_vector(source.iterator + 4 * (first_row * chunks + c), 4)
                row = cute.recast_tensor(p.xs[xrow, None], Int64)
                for k in cutlass.range_constexpr(4):
                    row[4 * (c - xrow * chunks) + k] = words[k]

    @cute.jit
    def msg_prologue_row(self, p, s, t, epoch, tid, warp, lane):
        """Folded pass message for one ``(gate s, token t)``: ``ref.block_residual`` of
        ``p.gate.messages[s]`` (message query ``s``) over ``msg_block`` and ``msg_partial``,
        written to ``msg_raw`` (fp32) and RMS-normalized to ``msg_xin`` (bf16), then flagged."""
        nt, h = self.tokens, self.hidden
        base = (s * nt + t) * h
        block_message_row(
            p.gate.msg_block, p.gate.msg_partial, p.gate.messages[s, None], t,
            cute.recast_tensor(p.msg_raw, Float32), base, True,
            cute.recast_tensor(p.msg_xin, BFloat16), base,
            h, self.rms_eps, p.red, self.csync, tid, warp, lane,
        )  # fmt: skip
        self.csync.sync()
        flag0, _ = self.flag_layout(MSG_PROLOGUE)
        if tid == 0:
            cute.arch.fence_acq_rel_gpu()
            publish(p.flags, flag0 + s * nt + t, Float32(1.0), epoch)

    @cute.jit
    def copy_stream(self, p, stream, epoch, tid, kind: cutlass.Constexpr):
        """Copy just this stream's token rows to xs before MSGDOWN or QKV consumes them."""
        self.wait_flags(p, epoch, tid, kind, stream)
        if cutlass.const_expr(kind == MSG_PROLOGUE):
            source, first = p.msg_xin, 0
        else:
            source = p.xin
            first, _ = self.shared_layout(ATTN_GATHER)
        self.copy_xs_rows(p, source, first + stream * self.tokens, 1, tid)
        self.csync.sync()

    @cute.jit
    def attn_gather_shared(self, p, epoch, tid, warp, lane):
        """Parallelized ``ATTN_GATHER``: ``streams * tokens`` CTAs each gather and RMS-normalize
        one ``(stream s, token t)`` gated row into ``xin`` in parallel. A QKV CTA then copies
        only the stream its current projection consumes."""
        nt, h = self.tokens, self.hidden
        per = h // COMPUTE_THREADS
        chunks = h // 16
        first_row, _ = self.shared_layout(ATTN_GATHER)
        flag0, n_owners = self.flag_layout(ATTN_GATHER)
        cta = cute.arch.block_idx()[0]
        grid = cute.arch.grid_dim()[0]
        idx = cta
        while idx < n_owners:
            with self.trace_region("rows.own"):
                s = idx // nt
                t = idx - s * nt
                vals = cute.make_rmem_tensor((per,), Float32)
                weights = cute.make_rmem_tensor((per,), BFloat16)
                for r in cutlass.range_constexpr(per):
                    weights[r] = p.attn_norms[s, r * COMPUTE_THREADS + tid]
                segments = [
                    (p.gate.gated, (t * GATES + s) * h + r * COMPUTE_THREADS + tid, 1)
                    for r in range(per)
                ]
                fetch(segments, vals, epoch, uniform=True, backoff=BACKOFF_NS)
                ss = Float32(0.0)
                for r in cutlass.range_constexpr(per):
                    ss = ss + vals[r] * vals[r]
                ss = cta_sum(p.red, self.csync, [ss], 2, warp, lane)[0]
                rinv = cute.math.rsqrt(ss * fp32_reciprocal(h) + Float32(self.rms_eps))
                for r in cutlass.range_constexpr(per):
                    k = r * COMPUTE_THREADS + tid
                    p.xs[0, k] = BFloat16(Float32(weights[r]) * (vals[r] * rinv))
                self.csync.sync()
                row = cute.recast_tensor(p.xs[0, None], Int64)
                for i in cutlass.range_constexpr(-(-chunks // COMPUTE_THREADS)):
                    c = i * COMPUTE_THREADS + tid
                    if c < chunks:
                        index = (first_row + idx) * chunks + c
                        for k in cutlass.range_constexpr(4):
                            p.xin[4 * index + k] = row[4 * c + k]
                self.csync.sync()
                if tid == 0:
                    cute.arch.fence_acq_rel_gpu()
                    publish(p.flags, flag0 + idx, Float32(1.0), epoch)
            idx = idx + grid

    @cute.jit
    def state_sums(self, p, values, slot: cutlass.Constexpr, warp, lane):
        """Each lane finishes a different state's sum in ``cta_sum``'s warp order."""
        if cutlass.const_expr(not 1 <= len(values) <= min(RED_VALUES, 32)):
            raise ValueError("state_sums needs one RED entry and one warp lane per value")
        for n in cutlass.range_constexpr(len(values)):
            part = group_sum(values[n], 32)
            if lane == 0:
                p.red[slot, warp, n] = part
        self.csync.sync()
        n = cutlass.min(lane, len(values) - 1)
        total = Float32(0.0)
        for w in cutlass.range_constexpr(COMPUTE_WARPS):
            total = total + p.red[slot, w, n]
        return [cute.arch.shuffle_sync(total, offset=i) for i in range(len(values))]

    @cute.jit
    def attn_prologue_row(self, p, row, epoch, tid, warp, lane):
        """One CTA owns one complete (query, token) row, including its ordered RMS reductions."""
        h, per = self.hidden, self.hidden // COMPUTE_THREADS
        q, t = row // self.tokens, row % self.tokens
        x = cute.make_rmem_tensor((STATES, per), Float32)
        x.fill(0.0)
        if p.embed_input != 0:
            self.embed_token(p, x, MAX_BLOCKS, False, tid, warp, lane, token=t)
            if q == 0:
                for r in cutlass.range_constexpr(per):
                    p.h[t * h + r * COMPUTE_THREADS + tid] = BFloat16(x[MAX_BLOCKS, r])
        else:
            # All block pointers are valid (the launch pads with h). Issue the loads together
            # rather than serialize their latencies behind the live-block predicates.
            for r in cutlass.range_constexpr(per):
                k = t * h + r * COMPUTE_THREADS + tid
                for n in cutlass.range_constexpr(MAX_BLOCKS):
                    v = Float32(p.blocks[n][k])
                    x[n, r] = cutlass.select_(n < p.num_blocks, v, Float32(0.0))
                x[MAX_BLOCKS, r] = Float32(p.h[k])
        xraw = cute.recast_tensor(p.xraw, Float32) if self.messages else None
        self.normalize_states(
            p, x, p.num_blocks, cute.local_tile(p.attn_query, (1, h), (q, 0)),
            cute.local_tile(p.attn_norms, (1, h), (q, 0)), 1, p.queries, tid,
            warp, lane, token=row, xraw=xraw,
        )  # fmt: skip
        first_row, _ = self.shared_layout(ATTN_PROLOGUE)
        flag0, _ = self.flag_layout(ATTN_PROLOGUE)
        self.store_xs_rows(p, row, row, first_row, 1, tid)
        self.csync.sync()
        if tid == 0:
            cute.arch.fence_acq_rel_gpu()
            publish(p.flags, flag0 + row, Float32(1.0), epoch)

    @cute.jit
    def token_rows(self, p, t, epoch, tid, warp, lane, kind: cutlass.Constexpr):
        """Token t's MLP input row, from its gated streams or its block residual."""
        if cutlass.const_expr(kind == MLP_GATHER):
            self.gather(p, epoch, tid, warp, lane, mlp=True, token=t, backoff=BACKOFF_NS)
        elif cutlass.const_expr(kind == MLP_PROLOGUE):
            self.mlp_token_rows(p, t, epoch, tid, warp, lane)
        else:
            raise ValueError(f"token_rows expects an MLP row kind, got {kind}")

    @cute.jit
    def mlp_token_rows(self, p, t, epoch, tid, warp, lane):
        """Token ``t``'s MLP prologue (``normalize_states`` of the MLP query over the MLP's
        blocks and the polled residual) into xs row t (and ``xraw`` with messages), with
        everything that does not need the residual done before polling it: the blocks' loads
        (at layer 0 the recomputed embedding), norms and query dots, the query and norm
        weights. After the residual arrives one reduction gives its square sum and its raw
        query dot (scaled by its inverse norm afterwards, which rounds differently from dotting
        the normalized state), then the block residual and its RMSNorm."""
        h = self.hidden
        per = h // COMPUTE_THREADS
        inv_h = fp32_reciprocal(h)
        weighted = not self.messages
        num_blocks = p.num_blocks + p.boundary
        x = self.load_states(p, num_blocks - p.embed_input, None, tid, token=t)
        if p.embed_input != 0:
            self.embed_token(p, x, 0, False, tid, warp, lane, token=t)
        qv = cute.make_rmem_tensor((per,), Float32)
        weights = cute.make_rmem_tensor((per,), BFloat16)
        for r in cutlass.range_constexpr(per):
            qv[r] = p.mlp_query[0, r * COMPUTE_THREADS + tid]
            if cutlass.const_expr(weighted):
                weights[r] = p.post_norm[0, r * COMPUTE_THREADS + tid]
        squares = []
        for n in cutlass.range_constexpr(MAX_BLOCKS):
            ss = Float32(0.0)
            for r in cutlass.range_constexpr(per):
                ss = ss + x[n, r] * x[n, r]
            squares.append(ss)
        squares = cta_sum(p.red, self.csync, squares, 0, warp, lane)
        dots = []
        for n in cutlass.range_constexpr(MAX_BLOCKS):
            rinv = cute.math.rsqrt(squares[n] * inv_h + Float32(1e-6))
            dot = Float32(0.0)
            for r in cutlass.range_constexpr(per):
                x[n, r] = x[n, r] * rinv
                dot = dot + qv[r] * x[n, r]
            dots.append(dot)
        dots = cta_sum(p.red, self.csync, dots, 1, warp, lane)
        resid = cute.make_rmem_tensor((per,), Float32)
        segments = [(p.resid, t * h + r * COMPUTE_THREADS + tid, 1) for r in range(per)]
        fetch(segments, resid, epoch, uniform=True, backoff=BACKOFF_NS)
        ss = Float32(0.0)
        raw = Float32(0.0)
        for r in cutlass.range_constexpr(per):
            ss = ss + resid[r] * resid[r]
            raw = raw + qv[r] * resid[r]
        ss, raw = cta_sum(p.red, self.csync, [ss, raw], 2, warp, lane)
        resid_rinv = cute.math.rsqrt(ss * inv_h + Float32(1e-6))
        for r in cutlass.range_constexpr(per):
            x[MAX_BLOCKS, r] = resid[r] * resid_rinv
        dots.append(raw * resid_rinv)
        scale = fp32(h**-0.5)
        probs = state_probabilities(dots, num_blocks, scale)
        y = cute.make_rmem_tensor((per,), Float32)
        ss = Float32(0.0)
        for r in cutlass.range_constexpr(per):
            acc = Float32(0.0)
            for n in cutlass.range_constexpr(STATES):
                acc = acc + probs[n] * x[n, r]
            y[r] = acc
            ss = ss + acc * acc
        if cutlass.const_expr(self.messages):
            xraw = cute.recast_tensor(p.xraw, Float32)
            base = (self.queries * self.tokens + t) * h
            for r in cutlass.range_constexpr(per):
                xraw[base + r * COMPUTE_THREADS + tid] = y[r]
        # (RED slot 0's readers passed slot 2's barrier.)
        ss = cta_sum(p.red, self.csync, [ss], 0, warp, lane)[0]
        rinv = cute.math.rsqrt(ss * inv_h + Float32(self.rms_eps))
        for r in cutlass.range_constexpr(per):
            k = r * COMPUTE_THREADS + tid
            if cutlass.const_expr(weighted):
                p.xs[t, k] = BFloat16(Float32(weights[r]) * (y[r] * rinv))
            else:
                p.xs[t, k] = BFloat16(y[r] * rinv)
        self.csync.sync()

    # --------------------------------------------------------------- attention

    @property
    def group_rows(self) -> int:
        """An ATTN item's query rows: its kv head's q heads for every token, row ``j * tokens
        + t`` for q head ``j`` of the group and token ``t``."""
        return self.group * self.tokens

    @property
    def m_tiles(self) -> int:
        """The ATTN items' 16-row MMA tiles of query rows."""
        return -(-self.group_rows // 16)

    @property
    def group_words(self) -> int:
        """An ATTN item's head vectors of one token (bf16 elements, ``group_offsets``): the
        group's q heads, k, v (HEAD_DIM each), and the group's relative states (d_rel each)."""
        return (self.group + 2) * HEAD_DIM + self.group * self.d_rel

    def group_offsets(self) -> tuple[int, int, int]:
        """The offsets of k, v and the relative states in ``group_words``."""
        g, d = self.group, HEAD_DIM
        return g * d, (g + 1) * d, (g + 2) * d

    def qkvs_view(self, p):
        """BF16 head vectors, one ``group_words`` row per token, at the start of xs."""
        return cute.make_tensor(p.xs.iterator, cute.make_layout((self.tokens * self.group_words,)))

    def rows_of(self, first):
        """The MMA's input rows of the tokens' consecutive xs rows from ``first`` (the last
        token's repeated past the block)."""
        return [first + min(t, self.tokens - 1) for t in range(MMA_N)]

    def dbuf(self, p):
        """``examples.megakernel.multi_gemv.finish``'s partial tiles, in ATT (free between ATTN
        items)."""
        return cute.make_tensor(p.att.iterator, cute.make_layout(DBUF_FLOATS))

    @cute.jit
    def gemv(self, p, w, xs, rows, col0, k_tiles: cutlass.Constexpr, warp, lane, tid):
        """``(value, w)``: thread ``tid``'s value (``examples.megakernel.multi_gemv.finish``) of
        a bf16 weight tile against the xs ``rows`` (``gemv_bf16``)."""
        acc, w = gemv_bf16(w, xs, rows, col0, k_tiles, warp, lane)
        return finish(acc, self.dbuf(p), self.csync, warp, lane, tid), w

    @cute.jit
    def attention_row(self, p, w, op, a, b, item, obuf, pos, epoch, tid, warp, lane):
        nt = self.tokens
        row, t = tid // MMA_N, tid % MMA_N
        if op == QKV:
            rows = self.rows_of(Int32(0) if self.messages else self.stream_of(b) * nt)
            v, w = self.gemv(p, w, p.xs, rows, 0, self.hidden_k_tiles, warp, lane, tid)
            if t < nt:
                index = t * self.proj_size + self.proj_offset(b) + a * ROWS + row
                publish(p.proj, index, bf16_round(v), epoch)
        elif op == ATTN:
            blk0, blk1, newest = self.split_blocks(pos, b)
            if (blk0 < blk1) | (b == newest):
                w = self.attention_group(p, w, a, b, pos, epoch, tid, warp, lane, item)
            with self.trace_region("merge", payload=item):
                self.merge_if_last(p, a, b, newest, epoch, tid, warp, lane)
        else:
            obuf = nt - obuf
            with self.trace_region("o.fetch", payload=item):
                self.fetch_o_inputs(p, b, obuf, epoch, tid)
                self.csync.sync()
            v, w = self.gemv(p, w, self.buffer("OIN"), self.rows_of(obuf), 0, self.oproj_k_tiles,
                             warp, lane, tid)  # fmt: skip
            if t < nt:
                index = (t * self.o_splits + b) * self.hidden + a * ROWS + row
                publish(p.o_part, index, v, epoch)
            if b == self.o_splits - 1:
                with self.trace_region("reduce", payload=item):
                    self.reduce_attention_tokens(p, a, pos, epoch, tid, lane)
            if a == 0:
                # This visit attends to the new rows in qkvs, not the cache. Only a later,
                # stream-ordered step needs the commit, so publish both O results first.
                self.acquire_pos_block(p, b, pos, epoch, tid)
                self.csync.sync()
                self.store_kv_tokens(p, b, pos, epoch, tid)
        return w, obuf

    @cute.jit
    def load_attention(self, p, w, op, a, b, pos):
        """``AttentionHalf.load_attention`` with an ATTN item per kv head ``a``."""
        if op == ATTN:
            max_len = p.k_cache.shape[0] // self.kv_heads
            blk0, blk1, _newest = self.split_blocks(pos, b)
            row0 = a * (max_len // BLOCK)
            for blk in cutlass.range(blk0, blk1, unroll=1):
                w = load_tiles(w, p.tma_kv[0], p.gmem_kv[0], row0 + blk, 0, 1, "KV")
                w = load_tiles(w, p.tma_kv[1], p.gmem_kv[1], row0 + blk, 0, 1, "KV")
        else:
            w = AttentionHalf.load_attention(self, p, w, op, a, b, pos)
        return w

    @cute.jit
    def split_blocks(self, pos, split):
        """``AttentionHalf.split_blocks``, except that when a split is left without cached
        blocks, the first such one scores the new keys (and writes them) alone, in parallel
        with the splits reading the cache."""
        blk0, blk1, _newest = AttentionHalf.split_blocks(self, pos, split)
        _first, n, per = self.split_span(pos)
        newest = cutlass.min((n + per - 1) // per, Int32(self.splits - 1))
        return blk0, blk1, newest

    @cute.jit
    def split_span(self, pos):
        """``(first, n, per)`` of ``examples.megakernel.attention.split_blocks``: the first KV
        block of the cached keys, their block count and the blocks per split."""
        lo = Int32(0)
        if cutlass.const_expr(not self.full):
            lo = cutlass.max(pos - (self.window - 1), Int32(0))
        first = lo // BLOCK
        n = (pos + BLOCK - 1) // BLOCK - first
        return first, n, cutlass.max((n + self.splits - 1) // self.splits, Int32(1))

    @cute.jit
    def attn_item(self, t, hq, split):
        """Index of token t's partial of q head ``hq`` over KV split ``split``."""
        return (t * self.q_heads + hq) * self.splits + split

    @cute.jit
    def lane_row(self, mt: cutlass.Constexpr, h: cutlass.Constexpr, g):
        """``(row, active, j, t)`` of MMA row ``16 mt + 8 h + g`` of an ATTN item: the query
        row (the last one past the rows), whether it is one, its q head in the group and its
        token."""
        r = 16 * mt + 8 * h + g
        rr = cutlass.min(r, Int32(self.group_rows - 1))
        j, t = self.head_token(rr)
        return rr, r < self.group_rows, j, t

    def head_token(self, r):
        """``(j, t)`` of query row ``r = j * tokens + t`` (``group_rows``)."""
        j = r // self.tokens
        return j, r - j * self.tokens

    @cute.jit
    def group_score(self, dot, bias):
        """``score`` of a whole fp32 dot product and its bf16 relative bias."""
        s = bf16_round(bf16_round(dot) * fp32(HEAD_DIM**-0.5))
        return bf16_round(s + bias) * LOG2E

    @property
    def row_pitch(self) -> int:
        """The query rows the ATTN items' MMA tiles span (per-warp maxima per buffer)."""
        return 16 * self.m_tiles

    @property
    def score_floats(self) -> int:
        """One SCORES buffer: the query rows' block scores (rows of ``SCORE_STRIDE``) and each
        warp's per-row maxima."""
        return self.group_rows * SCORE_STRIDE + COMPUTE_WARPS * self.row_pitch

    def scores_view(self, p):
        """``attention_group``'s two SCORES buffers, in xs after the head vectors."""
        ptr = cute.recast_ptr(p.xs.iterator, dtype=Float32) + self.tokens * self.group_words // 2
        return cute.make_tensor(ptr, cute.make_layout((2 * self.score_floats,)))

    @cute.jit
    def rel_words(self, p, words, first, lane, count: cutlass.Constexpr):
        """Into ``words`` (``(count, d_rel // 16, 2)`` Int32): the lane's B words of
        ``bias_tiles`` for the distances ``first + n`` (``n < 8 count``, clamped to the
        extent), ``rel_proj`` rows as bf16 pairs; loaded ahead of their MMAs."""
        g, c = lane // 4, lane % 4
        rel = cute.recast_tensor(p.rel_proj, Int32)
        for i in cutlass.range_constexpr(count):
            d = cutlass.min(cutlass.max(first + 8 * i + g, Int32(0)), Int32(self.extent - 1))
            for s in cutlass.range_constexpr(self.d_rel // 16):
                for k in cutlass.range_constexpr(2):
                    words[i, s, k] = rel[d, 8 * s + c + 4 * k]

    @cute.jit
    def bias_tiles(self, sa, words, count: cutlass.Constexpr) -> list:
        """The relative-bias logits of the lane's query rows at ``rel_words``' distances
        (``ref``'s ``rel @ rel_proj`` on tensor cores: A the rows' relative states ``sa``, B
        ``words``): per 8-distance tile, per m tile the MMA's C fragment."""
        tiles = []
        for i in cutlass.range_constexpr(count):
            per_tile = []
            for mt in cutlass.range_constexpr(self.m_tiles):
                acc = [Float32(0.0)] * 4
                for s in cutlass.range_constexpr(self.d_rel // 16):
                    acc = mma_bf16(acc, [sa[mt, s, k] for k in range(4)],
                                   (words[i, s, 0], words[i, s, 1]))  # fmt: skip
                per_tile.append(acc)
            tiles.append(per_tile)
        return tiles

    @cute.jit
    def pick_bias(self, tiles, mt: cutlass.Constexpr, h: cutlass.Constexpr, column, odd, lane):
        """The bf16 bias of the lane's MMA row ``16 mt + 8 h + g`` at ``column`` of
        ``bias_tiles``' distances (in range; ``odd``: its parity): the C element sits in lane
        ``(g, column % 8 // 2)`` of the lane's group, register ``2 h + column % 2`` of tile
        ``column // 8``. Every lane must call it; the lanes of a group pass the same parity, so
        the source lane selects the register."""
        src = 4 * (lane // 4) + (column % 8) // 2
        value = Float32(0.0)
        for i in cutlass.range_constexpr(len(tiles)):
            v = cutlass.select_(odd, tiles[i][mt][2 * h + 1], tiles[i][mt][2 * h])
            v = cute.arch.shuffle_sync(v, offset=src)
            value = cutlass.select_(column // 8 == i, v, value)
        return bf16_round(value)

    @cute.jit
    def prepare_group(self, p, qkvs, kvh, pos, writer, epoch, warp, lane):
        """Prepare one token per warp. Cached splits consume only query and relative vectors;
        the newest split also convolves the new K/V vectors and advances the two rings."""
        self.csync.sync()  # the last GEMV can still be reading xs, which overlaps qkvs
        if warp < self.tokens:
            self.prepare_queries(p, qkvs, kvh, pos, epoch, warp, lane)
        if writer:
            for rnd in cutlass.range_constexpr(-(-2 * self.tokens // COMPUTE_WARPS)):
                u = rnd * COMPUTE_WARPS + warp
                if u < 2 * self.tokens:
                    if u % 2 == 0:
                        self.prepare_conv(p, qkvs, kvh, pos, epoch, u // 2, lane, True)
                    else:
                        self.prepare_conv(p, qkvs, kvh, pos, epoch, u // 2, lane, False)
        self.csync.sync()

    @cute.jit
    def prepare_queries(self, p, qkvs, kvh, pos, epoch, t, lane):
        """One warp normalizes all Q and relative heads of this token and KV group."""
        group, r = self.group, self.d_rel
        qhead = kvh * group
        rlane = cutlass.min(lane, r - 1)
        segments = []
        qs = []
        rs = []
        for j in cutlass.range_constexpr(group):
            head = qhead + j
            qs.append(load_frag(p.q_scale[head, None], 4 * lane, 4))
            rs.append(Float32(p.rel_scale[head, rlane]))
            base = t * self.proj_size
            segments.append((p.proj, base + self.proj_offsets[Q] + head * HEAD_DIM + 4 * lane, 4))
            segments.append((p.proj, base + self.proj_offsets[REL] + head * r + rlane, 1))
        raw = cute.make_rmem_tensor((5 * group,), Float32)
        fetch(segments, raw, epoch, uniform=True)
        _, _, rel_word = self.group_offsets()
        for j in cutlass.range_constexpr(group):
            ss = Float32(0.0)
            for e in cutlass.range_constexpr(4):
                raw[5 * j + e] = raw[5 * j + e] * Float32(qs[j][e])
                ss = ss + raw[5 * j + e] * raw[5 * j + e]
            factor = clip_factor(group_sum(ss, 32), self.qk_clip)
            for e in cutlass.range_constexpr(4):
                v = bf16_round(raw[5 * j + e] * factor)
                if cutlass.const_expr(self.full):
                    v = bf16_round(v * self.log_scale(pos + t))
                qkvs[t * self.group_words + j * HEAD_DIM + 4 * lane + e] = BFloat16(v)
            x = cutlass.select_(lane < r, raw[5 * j + 4] * rs[j], Float32(0.0))
            factor = clip_factor(group_sum(x * x, 32), self.rel_clip)
            v = bf16_round(x * factor)
            if cutlass.const_expr(self.full):
                v = bf16_round(v * self.log_scale(pos + t))
            if lane < r:
                qkvs[t * self.group_words + rel_word + j * r + lane] = BFloat16(v)

    @cute.jit
    def prepare_conv(self, p, qkvs, kvh, pos, epoch, t, lane, is_key: cutlass.Constexpr):
        """Convolve one new K or V vector using current-block projections and older ring
        rows. The ring holds both ranges without overlap even at wraparound."""
        taps_n = self.conv_kernel
        proj = self.proj_offsets[K if is_key else V] + kvh * HEAD_DIM + 4 * lane
        ring = p.ring_k if is_key else p.ring_v
        taps = p.k_taps if is_key else p.v_taps
        k_word, v_word, _ = self.group_offsets()
        word = k_word if is_key else v_word
        tap = cute.make_rmem_tensor((4, taps_n), taps.element_type)
        past = cute.make_rmem_tensor((4, taps_n - 1), BFloat16)
        self.load_conv_vectors(ring, taps, kvh, pos, lane, tap, past)
        # Earlier tokens in this block come straight from the tagged projection. Pre-block
        # history is in the ring; clamp its unused projection loads to the first token.
        segments = [
            (p.proj, cutlass.max(t - i, 0) * self.proj_size + proj, 4) for i in range(taps_n)
        ]
        if cutlass.const_expr(self.full):
            dyn = self.proj_offsets[KDYN if is_key else VDYN] + kvh * taps_n
            segments.append((p.proj, t * self.proj_size + dyn, taps_n))
        raw = cute.make_rmem_tensor((4 * taps_n + (taps_n if self.full else 0),), Float32)
        fetch(segments, raw, epoch, uniform=True)
        ss = Float32(0.0)
        out = cute.make_rmem_tensor((4,), Float32)
        for e in cutlass.range_constexpr(4):
            y = raw[e]
            hist = [y]
            for i in cutlass.range_constexpr(1, taps_n):
                prior = Float32(0.0)
                for k in cutlass.range_constexpr(taps_n - 1):
                    prior = cutlass.select_(i - t - 1 == k, Float32(past[e, k]), prior)
                prior = cutlass.select_(pos + t >= i, prior, Float32(0.0))
                hist.append(cutlass.select_(t >= i, raw[4 * i + e], prior))
            conv = Float32(0.0)
            if cutlass.const_expr(self.full):
                for k in cutlass.range_constexpr(taps_n):
                    conv = conv + hist[k] * (Float32(tap[e, k]) + raw[4 * taps_n + k])
                z = bf16_round((conv + y) * fp32_reciprocal(math.sqrt(2 * taps_n + 1)))
            else:
                for k in cutlass.range_constexpr(taps_n):
                    conv = conv + tap[e, k] * hist[taps_n - 1 - k]
                z = bf16_round((conv + y) * fp32_reciprocal(math.sqrt(taps_n + 1)))
            ring[(pos + t) % RING, kvh * HEAD_DIM + 4 * lane + e] = BFloat16(y)
            ss = ss + z * z
            out[e] = z
        ss = group_sum(ss, 32)
        if cutlass.const_expr(is_key):
            factor = clip_factor(ss, self.qk_clip)
        else:
            factor = cute.math.rsqrt(ss * fp32_reciprocal(HEAD_DIM) + Float32(self.rms_eps))
        for e in cutlass.range_constexpr(4):
            qkvs[t * self.group_words + word + 4 * lane + e] = BFloat16(out[e] * factor)

    @cute.jit
    def load_conv_vectors(self, ring, taps, kvh, pos, lane, tap, past):
        """``load_conv`` in vector loads (every head unit loads its taps: scalar loads would
        flood L2 with requests)."""
        kernel = self.conv_kernel
        c0 = kvh * HEAD_DIM + 4 * lane
        for t in cutlass.range_constexpr(kernel):
            # Full: (kernel, kv_dim), tap t's 4 channels; sliding: (kv_dim, kernel), channel t.
            if cutlass.const_expr(self.full):
                v = load_frag(taps[t, None], c0, 4)
            else:
                v = load_frag(taps[c0 + t, None], 0, 4)
            for e in cutlass.range_constexpr(4):
                if cutlass.const_expr(self.full):
                    tap[e, t] = v[e]
                else:
                    tap[t, e] = v[e]
        for t in cutlass.range_constexpr(kernel - 1):
            row = (pos - 1 - t + RING) % RING
            v = load_frag(ring[row, None], c0, 4)
            for e in cutlass.range_constexpr(4):
                past[e, t] = v[e]

    @cute.jit
    def attention_group(self, p, w, kvh, split, pos, epoch, tid, warp, lane, item):
        """Flash-decoding partials of kv head ``kvh``'s q heads over KV split ``split`` for
        every token, on tensor cores (``mma.sync.m16n8k16``, the query rows ``group_rows``
        as the MMA's M rows in ``m_tiles`` tiles; rows past them are zero): the group's K/V
        blocks are read and its convolutions run once for its q heads.

        Per 64-key block, warp w scores keys ``8 w ..`` against every query row (its K rows
        through ``ldmatrix``; the relative bias from ``bias_tiles`` over the distances its
        keys have from the block's tokens) and writes the scores and their per-row maximum to
        SCORES; after a barrier every warp reads the block's scores, updates the online
        softmax (the same running max and sum in every warp) and accumulates P V for its 16
        dims ``16 w ..`` (V through ``ldmatrix.trans``; P rounds to bf16 as the oracle's
        probabilities do). The scores alternate between two buffers, so one barrier per block
        suffices. In the newest split every warp also scores the block's new keys from
        ``qkvs`` (causal). Each warp publishes its dims of every row's partial; warp 0 the
        running max and sum."""
        nt, words, rows = self.tokens, self.group_words, self.group_rows
        mts, pitch, sc_stride = self.m_tiles, self.row_pitch, SCORE_STRIDE
        k_word, _, rel_word = self.group_offsets()
        g, c = lane // 4, lane % 4
        blk0, blk1, newest = self.split_blocks(pos, split)
        is_newest = split == newest
        qkvs = self.qkvs_view(p)
        scores = self.scores_view(p)
        key0 = 8 * warp
        ksteps = self.d_rel // 16
        # The bias's B words of the first block and the new keys, loaded before the waits.
        block_words = cute.make_rmem_tensor((2, ksteps, 2), Int32)
        new_words = cute.make_rmem_tensor((1, ksteps, 2), Int32)
        self.rel_words(p, block_words, pos - blk0 * BLOCK - key0 - 7, lane, 2)
        self.rel_words(p, new_words, Int32(0), lane, 1)
        with self.trace_region("attn.prepare", payload=item):
            self.prepare_group(p, qkvs, kvh, pos, is_newest, epoch, warp, lane)
        zero = Int32(0)
        qa = cute.make_rmem_tensor((mts, HEAD_DIM // 16, 4), Int32)  # A words of the q rows
        sa = cute.make_rmem_tensor((mts, ksteps, 4), Int32)  # and of their relative states
        for mt in cutlass.range_constexpr(mts):
            for h in cutlass.range_constexpr(2):
                _rr, active, j, t = self.lane_row(mt, h, g)
                first = t * words + 2 * c
                self.a_words(qkvs, qa, mt, h, first + j * HEAD_DIM, active)
                self.a_words(qkvs, sa, mt, h, first + rel_word + j * self.d_rel, active)
        m = cute.make_rmem_tensor((mts, 2), Float32)  # per lane row: running max and sum
        lsum = cute.make_rmem_tensor((mts, 2), Float32)
        m.fill(-1e30)
        lsum.fill(0.0)
        o = cute.make_rmem_tensor((mts, 2, 4), Float32)  # dims 16 w + 8 n .. of rows g, g + 8
        o.fill(0.0)
        maxes = rows * sc_stride  # the per-warp maxima after the scores
        with self.trace_region("attn.blocks", payload=item):
            for blk in cutlass.range(blk0, blk1, unroll=1):
                buf = ((blk - blk0) % 2) * self.score_floats
                kb = blk * BLOCK + key0
                # Distances pos + t - key of the warp's keys: column t + 7 - (key - kb).
                tiles = self.bias_tiles(sa, block_words, 2)
                self.rel_words(p, block_words, pos - kb - BLOCK - 7, lane, 2)  # the next block's
                with w.consume() as h:
                    keys = h.view("KV")[key0 + lane % 8, None]
                    acc = [[Float32(0.0)] * 4 for _ in range(mts)]
                    for kk in cutlass.range_constexpr(HEAD_DIM // 32):
                        b = ldmatrix_x4(cute.local_tile(keys, (8,), (4 * kk + lane // 8,)), False)
                        for mt in cutlass.range_constexpr(mts):
                            for i in cutlass.range_constexpr(2):
                                a = [qa[mt, 2 * kk + i, k] for k in range(4)]
                                acc[mt] = mma_bf16(acc[mt], a, (b[2 * i], b[2 * i + 1]))
                    for mt in cutlass.range_constexpr(mts):
                        for hh in cutlass.range_constexpr(2):
                            rr, active, _j, t = self.lane_row(mt, hh, g)
                            lo = Int32(0)
                            if cutlass.const_expr(not self.full):
                                lo = pos + t - (self.window - 1)
                            mx = -Float32.inf
                            for e in cutlass.range_constexpr(2):
                                kp = kb + 2 * c + e
                                column = t + 7 - 2 * c - e
                                bias = self.pick_bias(tiles, mt, hh, column, (column % 2) == 1,
                                                      lane)  # fmt: skip
                                bias = cutlass.select_(
                                    pos + t - kp < self.extent, bias, Float32(0.0)
                                )
                                sc = self.group_score(acc[mt][2 * hh + e], bias)
                                sc = cutlass.select_((kp < pos) & (kp >= lo) & active, sc,
                                                     -Float32.inf)  # fmt: skip
                                mx = cutlass.max(mx, sc)
                                if active:
                                    scores[buf + rr * sc_stride + key0 + 2 * c + e] = sc
                            mx = group_max(mx, 4)
                            if active & (c == 0):
                                scores[buf + maxes + warp * pitch + rr] = mx
                self.csync.sync()
                pa = cute.make_rmem_tensor((mts, BLOCK // 16, 4), Int32)
                for mt in cutlass.range_constexpr(mts):
                    for hh in cutlass.range_constexpr(2):
                        rr, active, _j, _t = self.lane_row(mt, hh, g)
                        bm = -Float32.inf
                        for i in cutlass.range_constexpr(COMPUTE_WARPS):
                            bm = cutlass.max(bm, scores[buf + maxes + i * pitch + rr])
                        m_new = cutlass.max(m[mt, hh], bm)
                        part = Float32(0.0)
                        for ks in cutlass.range_constexpr(BLOCK // 16):
                            for half in cutlass.range_constexpr(2):
                                k = buf + rr * sc_stride + 16 * ks + 8 * half + 2 * c
                                p0 = cute.math.exp2(scores[k] - m_new)
                                p1 = cute.math.exp2(scores[k + 1] - m_new)
                                part = part + p0 + p1
                                pa[mt, ks, 2 * half + hh] = cutlass.select_(
                                    active, pack_bf16x2(p0, p1), zero
                                )
                        self.rescale(m, lsum, o, mt, hh, m_new, group_sum(part, 4))
                # Rows from pos are stale, and in sliding layers rows before the first
                # token's window are outside every token's, maybe NaN, and 0 * NaN is NaN:
                # their zero probabilities take V from the block's nearest visible row.
                first_row = Int32(0)
                if cutlass.const_expr(not self.full):
                    first_row = cutlass.max(pos - (self.window - 1) - blk * BLOCK, Int32(0))
                last_row = pos - 1 - blk * BLOCK
                with w.consume() as h:
                    values = h.view("KV")
                    for ks in cutlass.range_constexpr(BLOCK // 16):
                        row = 16 * ks + lane % 8 + 8 * ((lane // 8) % 2)
                        row = cutlass.min(cutlass.max(row, first_row), last_row)
                        dims = cute.local_tile(values[row, None], (8,), (2 * warp + lane // 16,))
                        b = ldmatrix_x4(dims, True)
                        for mt in cutlass.range_constexpr(mts):
                            a = [pa[mt, ks, k] for k in range(4)]
                            for n in cutlass.range_constexpr(2):
                                out = mma_bf16([o[mt, n, e] for e in range(4)], a,
                                               (b[2 * n], b[2 * n + 1]))  # fmt: skip
                                for e in cutlass.range_constexpr(4):
                                    o[mt, n, e] = out[e]
            if is_newest:
                self.attend_new_keys(qkvs, qa, sa, new_words, o, m, lsum, warp, lane)
        if is_newest:  # the writer: one item per kv head
            for k in cutlass.range_constexpr(-(-nt * 2 * HEAD_DIM // COMPUTE_THREADS)):
                e = k * COMPUTE_THREADS + tid
                t = e // (2 * HEAD_DIM)
                rest = e - t * 2 * HEAD_DIM
                kind = rest // HEAD_DIM
                d = rest - kind * HEAD_DIM
                if t < nt:
                    value = Float32(qkvs[t * words + k_word + kind * HEAD_DIM + d])
                    index = t * 2 * self.kv_dim + kind * self.kv_dim + kvh * HEAD_DIM + d
                    publish(p.kv_new, index, value, epoch)
        for mt in cutlass.range_constexpr(mts):
            for hh in cutlass.range_constexpr(2):
                _rr, active, j, t = self.lane_row(mt, hh, g)
                if active:
                    item_t = self.attn_item(t, kvh * self.group + j, split)
                    for n in cutlass.range_constexpr(2):
                        for e in cutlass.range_constexpr(2):
                            d = 16 * warp + 8 * n + 2 * c + e
                            publish(p.attn_o, item_t * HEAD_DIM + d, o[mt, n, 2 * hh + e], epoch)
                    if (warp == 0) & (c == 0):
                        # Release the TMA reads of the block of pos (rows pos .. are stored
                        # after the merges, ``attn_half``).
                        if (blk0 * BLOCK <= pos) & (pos < blk1 * BLOCK):
                            cute.arch.fence_proxy("async.global")
                            cute.arch.fence_acq_rel_gpu()
                        publish(p.attn_ml, 2 * item_t, m[mt, hh], epoch)
                        publish(p.attn_ml, 2 * item_t + 1, lsum[mt, hh], epoch)
        # The next attention row rewrites the scores and the head vectors.
        self.csync.sync()
        return w

    @cute.jit
    def attend_new_keys(self, qkvs, qa, sa, rel, o, m, lsum, warp, lane):
        """The newest split's block keys (``attention_group``'s layout): every warp scores
        the block's new keys (B words from ``qkvs``, key g's in lane group g) against every
        query row, causally (the bias at distances 0 .. 7 from ``bias_tiles``), folds them
        into its online softmax and accumulates their values for its dims (``o``, ``m`` and
        ``lsum`` update in place). ``rel``: ``rel_words`` of distances 0 .. 7."""
        nt, words = self.tokens, self.group_words
        k_word, v_word, _ = self.group_offsets()
        g, c = lane // 4, lane % 4
        zero = Int32(0)
        key = cutlass.min(g, Int32(nt - 1)) * words + k_word
        kb = []
        pairs = cute.recast_tensor(qkvs, Int32)
        for ks in cutlass.range_constexpr(HEAD_DIM // 16):
            pair = key // 2 + 8 * ks + c
            kb.append((pairs[pair], pairs[pair + 4]))
        vb = []
        for n in cutlass.range_constexpr(2):
            d = v_word + 16 * warp + 8 * n + g
            v0 = qkvs[cutlass.min(2 * c, Int32(nt - 1)) * words + d]
            v1 = qkvs[cutlass.min(2 * c + 1, Int32(nt - 1)) * words + d]
            vb.append((pack_bf16x2(v0, v1), zero))
        tiles = self.bias_tiles(sa, rel, 1)
        for mt in cutlass.range_constexpr(self.m_tiles):
            acc = [Float32(0.0)] * 4
            for ks in cutlass.range_constexpr(HEAD_DIM // 16):
                acc = mma_bf16(acc, [qa[mt, ks, k] for k in range(4)], kb[ks])
            pw = [zero, zero]  # P words of rows g, g + 8
            for hh in cutlass.range_constexpr(2):
                _rr, active, _j, t = self.lane_row(mt, hh, g)
                sc = []
                mx = -Float32.inf
                for e in cutlass.range_constexpr(2):
                    key_t = 2 * c + e
                    distance = t - key_t
                    bias = self.pick_bias(tiles, mt, hh, cutlass.max(distance, Int32(0)),
                                          ((t + e) % 2) == 1, lane)  # fmt: skip
                    s = self.group_score(acc[2 * hh + e], bias)
                    sc.append(cutlass.select_((key_t <= t) & active, s, -Float32.inf))
                    mx = cutlass.max(mx, sc[e])
                m_new = cutlass.max(m[mt, hh], group_max(mx, 4))
                p0 = cute.math.exp2(sc[0] - m_new)
                p1 = cute.math.exp2(sc[1] - m_new)
                pw[hh] = pack_bf16x2(p0, p1)
                self.rescale(m, lsum, o, mt, hh, m_new, group_sum(p0 + p1, 4))
            a = (pw[0], pw[1], zero, zero)
            for n in cutlass.range_constexpr(2):
                out = mma_bf16([o[mt, n, e] for e in range(4)], a, vb[n])
                for e in cutlass.range_constexpr(4):
                    o[mt, n, e] = out[e]

    @cute.jit
    def a_words(self, qkvs, words, mt: cutlass.Constexpr, h: cutlass.Constexpr, first, active):
        """``words[mt, s, 2 half + h]`` for every k step s of ``words``: the lane's MMA A
        words (bf16 pairs) of ``attention_group``'s row ``16 mt + 8 h + g``, from the bf16
        vector at ``qkvs`` element ``first`` (the lane's column ``2 c`` included); zero when the
        row is not ``active``."""
        for s in cutlass.range_constexpr(cute.size(words, mode=[1])):
            for half in cutlass.range_constexpr(2):
                col = first + 16 * s + 8 * half
                word = cute.recast_tensor(qkvs, Int32)[col // 2]
                words[mt, s, 2 * half + h] = cutlass.select_(active, word, Int32(0))

    @cute.jit
    def rescale(self, m, lsum, o, mt: cutlass.Constexpr, hh: cutlass.Constexpr, m_new, part):
        """The online softmax of the lane's MMA row ``16 mt + 8 hh + g``: its running max
        becomes ``m_new``, its sum and P V scale by ``exp2(m - m_new)`` and the sum adds
        ``part`` (the new keys' probabilities against ``m_new``)."""
        alpha = cute.math.exp2(m[mt, hh] - m_new)
        m[mt, hh] = m_new
        lsum[mt, hh] = lsum[mt, hh] * alpha + part
        for n in cutlass.range_constexpr(2):
            for e in cutlass.range_constexpr(2):
                o[mt, n, 2 * hh + e] = o[mt, n, 2 * hh + e] * alpha

    @property
    def mergers(self) -> int:
        """CTAs per kv head sharing the merge when each ATTN item has a distinct CTA."""
        return min(self.splits, self.group_rows)

    @cute.jit
    def merge_if_last(self, p, kvh, split, newest, epoch, tid, warp, lane):
        """Distribute the head's query rows across its split CTAs; merge warps poll only splits
        with keys. Four warps share a row, one output column per lane. If several ATTN items
        share a CTA, merging early could wait for an item queued on that same CTA. In that
        case only the head's last finisher merges; its count at epoch e is ``e * splits - 1``."""
        rows = self.group_rows
        items = self.kv_heads * self.splits
        rank, mergers = split, Int32(self.mergers)
        if cute.arch.grid_dim()[0] < items:
            # More than one ATTN item can be queued on a CTA. Only its head's last
            # finisher can safely poll the other splits' outputs in this case. This smaller-grid
            # path is unmeasured on GB200: its 152-CTA checkpoint grid fits all 144 ATTN items.
            mergers = Int32(1)
            flag = cute.make_tensor(p.red.iterator, cute.make_layout((cute.size(p.red),)))
            self.csync.sync()
            if tid == 0:
                count = cute.recast_ptr(p.count.iterator, dtype=Int32)
                old = cute.arch.atomic_add(count + 2 * kvh, Int32(1), sem="acq_rel", scope="gpu")
                flag[LAST_FLAG] = Float32(old - (epoch * self.splits - 1))
            self.csync.sync()
            rank = Int32(flag[LAST_FLAG])
        elif split >= mergers:
            rank = Int32(-1)
        stripes = HEAD_DIM // 32
        if rank >= 0:
            for r in cutlass.range(
                rank + mergers * (warp // stripes), rows,
                mergers * (COMPUTE_WARPS // stripes), unroll=1,
            ):  # fmt: skip
                j, t = self.head_token(r)
                self.merge_head_token(
                    p, kvh * self.group + j, t, newest, epoch, lane, tid % HEAD_DIM
                )
        self.csync.sync()  # (RED's flag is rewritten by the next item)

    @cute.jit
    def fetch_o_inputs(self, p, split, obuf, epoch, tid):
        """OPROJ split ``split``'s inputs: the merged gated outputs of its q heads for every
        token (``o_in``), into OIN rows ``obuf + t``."""
        nt, width = self.tokens, self.heads_per_split * HEAD_DIM
        groups = nt * width // 8  # four packed words per vector load
        rounds = -(-groups // COMPUTE_THREADS)
        vals = cute.make_rmem_tensor((4 * rounds,), Float32)
        segments, cells = [], []
        for r in cutlass.range_constexpr(rounds):
            # Threads past the groups refetch the last one.
            g = cutlass.min(r * COMPUTE_THREADS + tid, groups - 1)
            t = g // (width // 8)
            col = (g - t * (width // 8)) * 4
            index = (t * self.q_heads + split * self.heads_per_split) * (HEAD_DIM // 2) + col
            segments.append((p.o_in, index, 4))
            cells.append((t, col))
        fetch(segments, vals, epoch, uniform=True)
        oin = self.buffer("OIN")
        words = cute.recast_tensor(vals, Int32)
        for r in cutlass.range_constexpr(rounds):
            if r * COMPUTE_THREADS + tid < groups:
                t, col = cells[r]
                row = cute.recast_tensor(oin[obuf + t, None], Int32)
                for e in cutlass.range_constexpr(4):
                    row[col + e] = words[4 * r + e]

    @cute.jit
    def merge_head_token(self, p, hq, t, newest, epoch, lane, d):
        """Poll the stats, gate, sink and all split partials together. Each lane needs just
        one column per split; inactive splits repeat the last valid address (zero weight)."""
        proj0 = t * self.proj_size
        mine = lane <= newest
        item = self.attn_item(t, hq, cutlass.min(lane, newest))
        segments = [
            (p.attn_ml, 2 * item, 2),
            (p.proj, proj0 + self.proj_offsets[GATE] + hq * HEAD_DIM + d, 1),
            (p.proj, proj0 + self.proj_offsets[SINK] + hq, 1),
        ]
        for sp in cutlass.range_constexpr(self.splits):
            index = self.attn_item(t, hq, cutlass.min(sp, newest)) * HEAD_DIM + d
            segments.append((p.attn_o, index, 1))
        vals = cute.make_rmem_tensor((4 + self.splits,), Float32)
        fetch(segments, vals, epoch, uniform=True)
        sink = vals[3] * LOG2E
        split_max = cutlass.select_(mine, vals[0], -Float32.inf)
        m = cutlass.max(group_max(split_max, 32), sink)
        weight = cute.math.exp2(split_max - m)
        den = group_sum(cutlass.select_(mine, vals[1], Float32(0.0)) * weight, 32)
        inv_den = rcp_approx(den + cute.math.exp2(sink - m))
        acc = Float32(0.0)
        for base in cutlass.range_constexpr(0, self.splits, 4):
            if base <= newest:
                for i in cutlass.range_constexpr(4):
                    w_sp = cute.arch.shuffle_sync(weight, offset=base + i)
                    acc = acc + vals[4 + min(base + i, self.splits - 1)] * w_sp
        sig = Float32(1.0) / (Float32(1.0) + cute.math.exp(-vals[2]))
        y = bf16_round(acc * inv_den) * sig
        mate = cute.arch.shuffle_sync_bfly(y, offset=1)
        if lane % 2 == 0:
            index = (t * self.q_heads + hq) * (HEAD_DIM // 2) + d // 2
            publish(p.o_in, index, as_float(pack_bf16x2(y, mate)), epoch)

    @cute.jit
    def acquire_pos_block(self, p, split, pos, epoch, tid):
        """OPROJ split ``split``'s row tile 0 item, before ``store_kv_tokens``: acquire the TMA
        reads of the KV block holding ``pos`` (its rows from ``pos`` are stored over), which
        the ATTN items that read it released before publishing their running max."""
        heads = self.heads_per_split // self.group
        if pos % BLOCK != 0:
            first, _n, per = self.split_span(pos)
            reader = (pos // BLOCK - first) // per
            if tid < heads:
                hq = (split * heads + tid) * self.group
                seen = cute.make_rmem_tensor((1,), Float32)
                fetch([(p.attn_ml, 2 * self.attn_item(0, hq, reader), 1)], seen, epoch)
                cute.arch.fence_acq_rel_gpu()

    @cute.jit
    def store_kv_tokens(self, p, split, pos, epoch, tid):
        """``store_kv_rows`` for every token of the block (rows ``pos + t``; rows at or past
        ``max_len`` are not stored)."""
        heads = self.heads_per_split // self.group
        max_len = p.k_cache.shape[0] // self.kv_heads
        per_token = heads * HEAD_DIM
        total = self.tokens * per_token
        rounds = -(-total // COMPUTE_THREADS)
        vals = cute.make_rmem_tensor((2 * rounds,), Float32)
        segments = []
        for i in cutlass.range_constexpr(rounds):
            index = cutlass.min(i * COMPUTE_THREADS + tid, total - 1)
            t = index // per_token
            column = t * 2 * self.kv_dim + split * per_token + index % per_token
            segments.extend([(p.kv_new, column, 1), (p.kv_new, column + self.kv_dim, 1)])
        fetch(segments, vals, epoch, uniform=True)
        for i in cutlass.range_constexpr(rounds):
            index = i * COMPUTE_THREADS + tid
            t = index // per_token
            if (index < total) & (pos + t < max_len):
                kvh = split * heads + index % per_token // HEAD_DIM
                row = kvh * max_len + pos + t
                p.k_cache[row, index % HEAD_DIM] = BFloat16(vals[2 * i])
                p.v_cache[row, index % HEAD_DIM] = BFloat16(vals[2 * i + 1])

    @cute.jit
    def block_conv(self, ring, taps, col, pos, t, active, y):
        """``post_conv`` over the block: the ``active`` warps write their token's bf16 ``y``
        to the ring row of position ``pos + t`` of column ``col``, then after a barrier each
        warp's bf16 ``(conv + y) / sqrt(kernel + 1)`` at that position, every earlier input
        read from the ring."""
        if active:
            ring[(pos + t) % RING, col] = BFloat16(y)
        self.csync.sync()
        kernel = self.conv_kernel
        q = pos + t
        conv = Float32(0.0)
        for j in cutlass.range_constexpr(kernel - 1):
            src = q - (kernel - 1) + j
            past = Float32(ring[(src + RING) % RING, col])
            conv = conv + taps[col, j] * cutlass.select_(src >= 0, past, Float32(0.0))
        conv = conv + taps[col, kernel - 1] * y
        return bf16_round((conv + y) * fp32_reciprocal(math.sqrt(kernel + 1)))

    @cute.jit
    def reduce_attention_tokens(self, p, a, pos, epoch, tid, lane):
        """``reduce_attention`` of row tile ``a`` for every token: warp t on token t's 32
        columns writes the bf16 o_proj output to the ring, then after a barrier convolves
        over the block."""
        nt = self.tokens
        t = tid // 32
        active = t < nt
        t = cutlass.min(t, Int32(nt - 1))
        col = a * ROWS + lane
        h = Float32(0.0)
        if p.boundary == 0:
            h = Float32(p.h[t * self.hidden + col])
        splits = self.o_splits
        vals = cute.make_rmem_tensor((splits,), Float32)
        segments = [(p.o_part, (t * splits + s) * self.hidden + col, 1) for s in range(splits)]
        fetch(segments, vals, epoch)
        acc = vals[0]
        for s in cutlass.range_constexpr(1, splits):
            acc = acc + vals[s]
        z = self.block_conv(p.ring_attn, p.attn_conv, col, pos, t, active, bf16_round(acc))
        if active:
            publish(
                p.resid, t * self.hidden + col, cutlass.select_(p.boundary != 0, z, h + z), epoch
            )

    # --------------------------------------------------------------------- MLP

    @cute.jit
    def mlp_row_tokens(self, p, w, experts, op, a, b, union, pos, epoch, tid, warp, lane, item):
        """The compute warps' part of MLP row ``(op, a, b)``; ``union`` is -1 until built."""
        if op == ROUTER:
            region = "gather" if self.messages else "mlp.prologue"
            with self.trace_region(region, payload=item):  # noqa: SIM117
                with self.trace_region("rows.own"):
                    self.token_rows(p, b, epoch, tid, warp, lane, self.router_kind)
            v, w = self.gemv(p, w, p.xs, [b] * MMA_N, 0, self.hidden_k_tiles, warp, lane, tid)
            if tid % MMA_N == 0:
                publish(p.logits, b * self.experts + a * ROWS + tid // MMA_N, v, epoch)
            if cutlass.const_expr(not self.messages):
                if a == 0:
                    self.publish_rows(p, b, epoch, tid, warp, lane, self.router_kind)
        elif op == REDUCE:
            experts = self.drain_down(p, experts, epoch, warp, lane)
            self.reduce_tokens(p, a, pos, epoch, tid, lane)
        else:
            if union < 0:
                with self.trace_region("union", payload=item):
                    union = self.build_union(p, epoch, tid, warp, lane)
            if self.handles_expert_row(op, b, union):
                w, experts = self.expert_row(p, w, experts, op, a, b, epoch, tid, warp, lane)
        return w, experts, union

    def drain_down(self, p, experts, epoch, warp, lane):
        # Warp MMA publishes each DOWN tile inline; tcgen05 can have an epilogue in flight.
        return experts

    @cute.jit
    def read_union(self, p, slot_experts, lane):
        """The load warp, once the compute warps built the union (``union_built``): its size
        and its slots' experts (lane l holds slot ``32 i + l``'s in ``slot_experts[i]``)."""
        self.union_built.sync()
        for i in cutlass.range_constexpr(self.slot_words // 32):
            slot_experts[i] = Int32(p.uni[UNION_EXPERTS + 32 * i + lane])
        return Int32(p.uni[0])

    @cute.jit
    def slot_value(self, values, slot):
        """Broadcast slot's value from registers striped across the warp (all lanes call)."""
        lanes = [cute.arch.shuffle_sync(values[i], offset=slot % 32)
                 for i in range(self.slot_words // 32)]  # fmt: skip
        return pick(lanes, slot // 32)

    def chosen_words(self, p):
        """``route``'s chosen experts as Int32 words in RED (free outside ATTN items and
        reductions), lane l of token t's warp at word ``t * 32 + l``: bit i set if expert
        ``(experts // 32) l + i`` is chosen, its first slot from bit 8."""
        ptr = cute.recast_ptr(p.red.iterator + CHOSEN_WORD, dtype=Int32)
        return cute.make_tensor(ptr, cute.make_layout((self.tokens * 32,)))

    @cute.jit
    def route(self, p, lane, epoch, token):
        """``MlpHalf.route``'s routing weights of ``token`` into ROUTE row ``token`` (the
        experts go to ``chosen_words`` instead), each of its top-k rounds one warp maximum
        (``redux.sync`` on keys as ordered integers) and a ballot for the lowest lane holding
        it, whose own keys put the lowest expert first among equal keys (as ``route``'s ties
        to the lower index)."""
        n = self.experts // 32  # lane l holds experts n*l .. n*l + n - 1
        k = self.top_k
        logits = cute.make_rmem_tensor((n,), Float32)
        fetch([(p.logits, token * self.experts + n * lane, n)], logits, epoch, uniform=True, backoff=BACKOFF_NS)  # fmt: skip
        keys = cute.make_rmem_tensor((n,), Int32)
        scores = cute.make_rmem_tensor((n,), Float32)
        for i in cutlass.range_constexpr(n):
            scores[i] = Float32(1.0) / (Float32(1.0) + cute.math.exp(-logits[i]))
            keys[i] = ordered_key(scores[i] + p.router_bias[n * lane + i])
        taken = Int32(0)  # bit i: expert n*lane + i is in the top k
        gone = Int32(-(2**31))  # below every key
        for _ in cutlass.range_constexpr(k):
            best, index = keys[0], Int32(0)
            for i in cutlass.range_constexpr(1, n):
                better = keys[i] > best
                best = cutlass.select_(better, keys[i], best)
                index = cutlass.select_(better, Int32(i), index)
            top = cute.arch.warp_redux_sync(best, "max")
            holders = cute.arch.vote_ballot_sync(best == top)
            mine = (best == top) & ((holders & cute.arch.lanemask_lt()) == 0)
            for i in cutlass.range_constexpr(n):
                hit = mine & (index == i)
                taken = taken | (Int32(hit) << i)
                keys[i] = cutlass.select_(hit, gone, keys[i])
        self.store_routing(p, token, lane, taken, scores, self.chosen_words(p))

    @cute.jit
    def build_union(self, p, epoch, tid, warp, lane):
        """Route token t in warp t, then build the same sorted expert union in every CTA.

        For ``n = experts // 32``, lane l holds n adjacent experts' bits. Warp j writes the
        slot for expert ``n*l + j``. Its rank counts the bits in all lower lanes and the lower
        bits of this lane; neither count needs another warp. Slot entries are ``t*top_k + rank``
        in token order. CTA 0 also publishes the union for diagnostics.
        """
        nt, k = self.tokens, self.top_k
        uni = p.uni
        words = self.union_words
        for i in cutlass.range_constexpr(-(-words // COMPUTE_THREADS)):
            index = i * COMPUTE_THREADS + tid
            if index < words:
                uni[index] = Float32(0.0)
        if warp < nt:
            self.route(p, lane, epoch, warp)
        self.csync.sync()
        # Each lane has its n consecutive experts; warp j writes expert n*lane+j.
        n = self.experts // 32
        bit = warp
        picks = self.chosen_words(p)
        mine = [picks[t * 32 + lane] for t in range(nt)]
        live = Int32(0)
        count = Int32(0)
        for t in cutlass.range_constexpr(nt):
            live = live | mine[t]
            count = count + ((mine[t] >> bit) & 1)
        live = live & ((1 << n) - 1)  # discard the packed per-token rank above bit 7
        slot = cute.arch.popc(live & ((Int32(1) << bit) - 1))
        size = Int32(0)
        for i in cutlass.range_constexpr(n):
            ballot = cute.arch.vote_ballot_sync(((live >> i) & 1) != 0)
            size = size + cute.arch.popc(ballot)
            slot = slot + cute.arch.popc(ballot & cute.arch.lanemask_lt())
        if (warp < n) & (count > 0):
            uni[UNION_EXPERTS + slot] = Float32(n * lane + bit)
            uni[UNION_EXPERTS + self.slot_words + slot] = Float32(count)
            entries = UNION_EXPERTS + 2 * self.slot_words + slot * self.entry_stride
            i = Int32(0)
            for t in cutlass.range_constexpr(nt):
                if (mine[t] >> bit) & 1:  # rank: the token's chosen experts below e
                    rank = (mine[t] >> 8) + cute.arch.popc(mine[t] & ((1 << bit) - 1))
                    uni[entries + i] = Float32(t * k + rank)
                    i = i + 1
        if tid == 0:
            uni[0] = Float32(size)
        # Routing can overlap publication of native W13 inputs. Its final handoff
        # orders both the union and the staged inputs before the MMA warp reads them.
        self.copy_rows(p, epoch, tid, self.router_kind)
        self.union_built.arrive()
        if cute.arch.block_idx()[0] == 0:
            for i in cutlass.range_constexpr(-(-words // COMPUTE_THREADS)):
                index = i * COMPUTE_THREADS + tid
                if index < words:
                    publish(p.union, index, uni[index], epoch)
        return size

    @cute.jit
    def expert_row(self, p, w, meta, op, a, slot, epoch, tid, warp, lane):
        """GATEUP tile ``a`` or DOWN row tiles ``a * DOWN_TILES ..`` (one activation fetch) of
        union slot ``slot`` over its tokens."""
        nt, k = self.tokens, self.top_k
        count = Int32(p.uni[UNION_EXPERTS + self.slot_words + slot])
        first = UNION_EXPERTS + 2 * self.slot_words + slot * self.entry_stride
        entries = [Int32(p.uni[first + i]) for i in range(nt)]
        row, t = tid // MMA_N, tid % MMA_N
        expert = Int32(p.uni[UNION_EXPERTS + slot])
        entry = pick(entries, t)  # thread tid's token entry (``t * top_k + rank``)
        if op == GATEUP:
            rows = [entries[min(i, nt - 1)] // k for i in range(MMA_N)]
            v, w, meta = self.expert_gemv(p, w, meta, 0, rows, warp, lane, tid)
            up = cute.arch.shuffle_sync_down(v, offset=MMA_N)  # tile rows alternate gate, up
            if (row % 2 == 0) & (t < count):
                token = entry // k
                g = self.scaled(p, 0, expert, p.amax[token], v)
                u = self.scaled(p, 0, expert, p.amax[token], up)
                weight = p.route[token, k + entry - token * k]  # (``build_union``'s routing)
                act = self.swiglu(bf16_round(g), bf16_round(u)) * weight
                col = (slot * nt + t) * self.width + a * (ROWS // 2) + row // 2
                publish(p.act, col, bf16_round(act), epoch)
        else:
            # The last DOWN row's reads of the activation rows ended before its ``finish``. Each
            # DOWN item quantizes its slot's rows itself, in registers as they are fetched: one
            # item quantizing them once for the others made theirs wait for it (1.3-1.4x
            # slower block steps). The rows' amax stay in registers (thread tid's row t's).
            with self.trace_region("down.act"):
                amax = self.fetch_act_tokens(p, slot, count, epoch, tid, warp, lane)
                row_amax = pick(amax, t)
                self.csync.sync()
            for i in cutlass.range_constexpr(DOWN_TILES):
                v, w, meta = self.expert_gemv(p, w, meta, 1, self.rows_of(nt), warp, lane, tid)
                if t < count:
                    y = self.scaled(p, 1, expert, row_amax, v)
                    index = entry * self.hidden + (a * DOWN_TILES + i) * ROWS + row
                    publish(p.down, index, bf16_round(y), epoch)
        return w, meta

    @cute.jit
    def expert_gemv(self, p, w, meta, kind: cutlass.Constexpr, rows, warp, lane, tid):
        """``(value, w, meta)``: thread ``tid``'s value (``examples.megakernel.multi_gemv.finish``)
        of an expert row tile of ``kind`` (GATEUP 0, DOWN 1) against the xs ``rows``, in the
        experts' format."""
        if cutlass.const_expr(self.quantized):
            with meta.consume() as h:
                acc, w = gemv_quant(
                    self.experts_format, w, h, p.xs, rows, self.expert_stages[kind],
                    self.expert_subtiles[kind], self.stage_subtiles, warp, lane,
                )  # fmt: skip
        else:
            acc, w = gemv_bf16(w, p.xs, rows, 0, self.expert_subtiles[kind], warp, lane)
        v = finish(acc, self.dbuf(p), self.csync, warp, lane, tid, self.experts_format)
        return v, w, meta

    @cute.jit
    def fetch_act_tokens(self, p, slot, count, epoch, tid, warp, lane):
        """Slot ``slot``'s activations of its ``count`` tokens, in one poll, each row quantized
        in registers with its own amax (``act_quant.quantize_chunk``; NVFP4 after the CTA
        maxima of the threads' ``|x|`` per row) into xs rows ``tokens + i`` as block values,
        zeros in the padding the last down stage reads. Returns the rows' amax (every thread;
        zeros for MXFP8); the caller's barrier orders the rows before the GEMVs."""
        nt = self.tokens
        chunks = self.width // 8
        per = (self.down_k_tiles * 256) // 8  # (whole warps)
        total = nt * per
        rounds = -(-total // COMPUTE_THREADS)
        vals = cute.make_rmem_tensor((8 * rounds,), Float32)
        # Per round: the thread's chunk cc of row i, and whether it holds activations (rows i <
        # count <= tokens); the others fetch chunk 0 and read zeros.
        segments, cells = [], []
        for r in cutlass.range_constexpr(rounds):
            c = r * COMPUTE_THREADS + tid
            i = c // per
            cc = c - i * per
            real = (i < count) & (cc < chunks)
            cells.append((i, cc, real))
            index = (slot * nt + cutlass.select_(real, i, Int32(0))) * self.width
            segments.append((p.act, index + cutlass.select_(real, cc, Int32(0)) * 8, 8))
        fetch(segments, vals, epoch)
        partial = [Float32(0.0)] * nt  # the thread's maximum |x| per row
        for r in cutlass.range_constexpr(rounds):
            i, _cc, real = cells[r]
            for e in cutlass.range_constexpr(8):
                vals[8 * r + e] = cutlass.select_(real, vals[8 * r + e], Float32(0.0))
            if cutlass.const_expr(self.activation_format == NVFP4):
                m = block_max([vals[8 * r + e] for e in range(8)], 8)
                for j in cutlass.range_constexpr(nt):
                    partial[j] = f32_op(
                        "max", partial[j], cutlass.select_(i == j, m, Float32(0.0))
                    )
        amax = [Float32(0.0)] * nt
        if cutlass.const_expr(self.activation_format == NVFP4):
            amax = cta_max(p.red, self.csync, partial, AMAX_RED, warp, lane)
        for r in cutlass.range_constexpr(rounds):
            if r * COMPUTE_THREADS + warp * 32 < count * per:  # (the warp's first chunk)
                i, cc, _real = cells[r]
                x = [vals[8 * r + e] for e in range(8)]
                values = quantize_chunk(self.activation_format, x, pick(amax, i))
                if i < count:
                    words = cute.make_rmem_tensor((4,), Int32)
                    for j in cutlass.range_constexpr(4):
                        words[j] = values[j]
                    cute.autovec_copy(
                        cute.recast_tensor(words, BFloat16),
                        cute.local_tile(p.xs[nt + i, None], (8,), (cc,)),
                    )
        return amax

    @cute.jit
    def reduce_tokens(self, p, a, pos, epoch, tid, lane):
        """REDUCE row tile ``a``: warp t on token t's 32 columns: the fp32 sum of its top-k
        bf16 down outputs (the routing weights are in the activations) in ascending expert
        order (``reduce_experts``), written to the ring, then after a barrier the post-MLP
        convolution over the block plus the residual."""
        nt, k = self.tokens, self.top_k
        t = tid // 32
        active = t < nt
        t = cutlass.min(t, Int32(nt - 1))
        col = a * ROWS + lane
        vals = cute.make_rmem_tensor((k + 1,), Float32)
        segments = [(p.down, (t * k + r) * self.hidden + col, 1) for r in range(k)]
        segments.append((p.resid, t * self.hidden + col, 1))
        fetch(segments, vals, epoch)
        acc = Float32(0.0)
        for r in cutlass.range_constexpr(k):
            acc = acc + vals[r]
        z = self.block_conv(p.ring_mlp, p.mlp_conv, col, pos, t, active, bf16_round(acc))
        if active:
            p.out[t * self.hidden + col] = BFloat16(vals[k] + z)

    # ------------------------------------------------------------ message gates

    @cute.jit
    def msgdown(self, p, w, a, split, epoch, warp, lane):
        nt = self.tokens
        tid = warp * 32 + lane
        per = self.hidden // TILE_K // GATE_SPLITS
        is_m = split >= GATE_SPLITS
        col_split = cutlass.select_(is_m, split - GATE_SPLITS, split)
        xrow0 = cutlass.select_(is_m, Int32(0), self.gate_input(a // GATE_TILES) * nt)
        rows = self.rows_of(xrow0)
        v, w = self.gemv(p, w, p.xs, rows, col_split * per * TILE_K, per, warp, lane, tid)
        row, t = tid // MMA_N, tid % MMA_N
        if t < nt:
            index = (split * GATES * GATE_TILES + a) * ROWS + row
            publish(p.gate.h_part, t * (2 * GATE_SPLITS) * GATES * GATE_RANK + index, v, epoch)
        return w

    @cute.jit
    def gatemix(self, p, w, tile, s, epoch, warp, lane):
        """``common``'s GATEMIX for every token on tensor cores (``multi_gemv.mma_unit``): one
        16 KB ``WS`` stage holds four swizzled ``(32, 64)`` bf16 boxes — F and G for 64 rows
        (two 32-row halves). Each of the 8 compute warps takes one 16 x 64 sub-tile of F or G
        and runs 4 ``m16n8k16`` MMAs against the bf16 ``h`` in ATT (summed from the x-half and
        folded m-half MSGDOWN splits, padded by ``X_PAD`` for bank-conflict-free loads);
        partner F/G warps exchange half their outputs through ATT so every thread finishes 2
        ``(row, token)`` elements with ``fast_tanh`` and publishes."""
        nt = self.tokens
        g = p.gate
        tid = warp * 32 + lane
        half = warp // 4
        is_g = (warp // 2) % 2
        sub = warp % 2
        box_idx = 2 * half + is_g
        slot = 2 * half + sub
        g_lane = lane // 4
        c = lane % 4
        r0 = 16 * sub + g_lane
        r1 = r0 + 8
        i0 = tile * (MIX_STAGES * ROWS) + 32 * half
        my_row = i0 + cutlass.select_(is_g == 0, r0, r1)
        # Preload this thread's 2 (x, m) pairs from L2-hot xraw/msg_raw while waiting on h_part.
        x_slot = cutlass.select_(s == MLP_GATE, Int32(self.queries), self.gate_input(s))
        xraw = cute.recast_tensor(p.xraw, Float32)
        msg_raw = cute.recast_tensor(p.msg_raw, Float32)
        x_reg = cute.make_rmem_tensor((2,), Float32)
        m_reg = cute.make_rmem_tensor((2,), Float32)
        for k in cutlass.range_constexpr(2):
            t = 2 * c + k
            if t < nt:
                x_reg[k] = cute.arch.load(
                    xraw.iterator + (x_slot * nt + t) * self.hidden + my_row,
                    Float32,
                    sem="relaxed",
                    scope="gpu",
                )
                m_reg[k] = cute.arch.load(
                    msg_raw.iterator + (s * nt + t) * self.hidden + my_row,
                    Float32,
                    sem="relaxed",
                    scope="gpu",
                )
        per = -(-nt * GATE_RANK // COMPUTE_THREADS)
        splits = 2 * GATE_SPLITS
        stride = GATES * GATE_RANK
        hv = cute.make_rmem_tensor((per * splits,), Float32)
        segments, cells = [], []
        for v in cutlass.range_constexpr(per):
            index = cutlass.min(v * COMPUTE_THREADS + tid, nt * GATE_RANK - 1)
            t = index // GATE_RANK
            col = index - t * GATE_RANK
            cells.append((t, col))
            base = t * splits * stride + s * GATE_RANK + col
            segments += [(g.h_part, base + k * stride, 1) for k in range(splits)]
        fetch(segments, hv, epoch, uniform=True)
        # ATT[0..287]: bf16 h (nt x 64, stride 72); ATT[288..799]: F/G partner swap (512 floats).
        h_stride = GATE_RANK + X_PAD
        hsm = cute.make_tensor(
            cute.recast_ptr(p.att.iterator, dtype=BFloat16),
            cute.make_layout((nt, GATE_RANK), stride=(h_stride, 1)),
        )
        swap = cute.make_tensor(
            p.att.iterator + MMA_N * h_stride // 2,
            cute.make_layout((2, 4, 2, 32), stride=(256, 64, 32, 1)),
        )
        self.csync.sync()  # ATT's last readers (a GEMV's ``finish`` or prior gatemix) are done
        for v in cutlass.range_constexpr(per):
            if v * COMPUTE_THREADS + tid < nt * GATE_RANK:
                t, col = cells[v]
                x_acc = hv[splits * v]
                for k in cutlass.range_constexpr(1, GATE_SPLITS):
                    x_acc = x_acc + hv[splits * v + k]
                m_acc = hv[splits * v + GATE_SPLITS]
                for k in cutlass.range_constexpr(1, GATE_SPLITS):
                    m_acc = m_acc + hv[splits * v + GATE_SPLITS + k]
                hsm[t, col] = BFloat16(x_acc + m_acc)
        self.csync.sync()
        h_tok = cutlass.min(g_lane, Int32(nt - 1))
        acc = [Float32(0.0)] * 4
        with w.consume() as h:
            boxes = h.view("WS")  # (ROWS, BOX, 4): [F0, G0, F1, G1]
            for u in cutlass.range_constexpr(2):
                unit = 2 * c + u
                a0 = load_words16(boxes[r0, None, box_idx], unit * 8)
                a1 = load_words16(boxes[r1, None, box_idx], unit * 8)
                b = load_words16(hsm[h_tok, None], unit * 8)
                acc = mma_unit(acc, a0, a1, b)
        if is_g == 0:
            swap[0, slot, 0, lane] = acc[2]
            swap[0, slot, 1, lane] = acc[3]
        else:
            swap[1, slot, 0, lane] = acc[0]
            swap[1, slot, 1, lane] = acc[1]
        self.csync.sync()
        for k in cutlass.range_constexpr(2):
            t = 2 * c + k
            if t < nt:
                f = acc[k]
                gn = acc[2 + k]
                if is_g == 0:
                    gn = swap[1, slot, k, lane]
                else:
                    f = swap[0, slot, k, lane]
                out = (Float32(1.0) - fast_tanh(f)) * x_reg[k] + fast_tanh(gn) * m_reg[k]
                publish(g.gated, (t * GATES + s) * self.hidden + my_row, out, epoch)
        return w


class InklingMultiQuantVisitKernel(InklingMultiVisitKernel, InklingQuantVisitKernel):
    """``InklingMultiVisitKernel`` with quantized experts (roles of
    ``InklingQuantVisitKernel``)."""


def multi_visit_kernel_class(experts_format: str) -> type[InklingMultiVisitKernel]:
    """The multi-token visit kernel class of experts in ``experts_format``."""
    return InklingMultiVisitKernel if experts_format == BF16 else InklingMultiQuantVisitKernel
