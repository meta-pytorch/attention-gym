"""The final block residual, RMSNorm and softcapped LM head of an Inkling 2 Mini decode step.

One-token decode fuses normalization into the projection. A verify block instead normalizes
its tokens in parallel, one CTA per token, into the bf16 DSpark features the caller already
needs. The persistent projection CTAs read those features instead of each computing the block
residual and norm serially for every token. Both launches run on the caller's stream.

The projection streams one LM-head weight tile for all tokens: warp 8 loads 32 x 256 bf16
stages while warps 0-7 compute the row dots. TMA zero-fills rows past the unpadded vocabulary;
their logits are not stored. The full logits are fp32 ``tanh(projected / cap) * cap``: the fp32
dot when the checkpoint declares an fp32 LM-head output, else the dot rounded to bf16 first.
"""

from dataclasses import dataclass
from functools import cached_property

import cutlass
from cuda.bindings import driver as cuda
from cutlass import BFloat16, Float32, Int32, cute

from attn_gym.warpdrive import Consumer, Local, NamedBarrier, SmemPlan, StageView, WorkCursor, role
from attn_gym.warpdrive.cache import compile_tvm_ffi, jit_cache, make_fake_compact_tensor
from attn_gym.warpdrive.examples.inkling_megakernel.common import (
    MAX_BLOCKS,
    REDUCTIONS,
    WORDS,
    InklingKernel,
    MatrixRowsKernel,
)
from attn_gym.warpdrive.examples.megakernel.constants import (
    COMPUTE_THREADS,
    COMPUTE_WARPS,
    MMA_N,
    ROWS,
    SMEM_BYTES,
)
from attn_gym.warpdrive.examples.megakernel.gemv import gemv_tile, owns_row
from attn_gym.warpdrive.examples.megakernel.multi_gemv import finish, gemv_bf16
from attn_gym.warpdrive.examples.megakernel.regmath import bf16_round, fp32_reciprocal, red_layout

LMHEAD = 0


@dataclass(frozen=True)
class NormParams:
    xs: cute.Tensor  # (tokens, hidden) bf16: final states in SMEM or exported to GMEM
    red: cute.Tensor  # (REDUCTIONS, COMPUTE_WARPS, RED_VALUES) fp32 prologue reductions
    blocks: tuple  # MAX_BLOCKS token-major bf16 completed blocks; the first num_blocks are read
    num_blocks: Int32
    h: cute.Tensor  # (tokens * hidden,) bf16 last visit's output (the partial block)
    query: cute.Tensor  # (1, hidden) fp32 final block-residual query
    norms: cute.Tensor  # (1, hidden) bf16 final RMSNorm weight


@dataclass(frozen=True)
class HeadParams(NormParams):
    tma: tuple  # TMA atom of the LM head
    gmem: tuple  # its tile partition: (TMA, row tiles, k tiles)
    sW: StageView
    logits: cute.Tensor  # (vocab,) fp32 output ((tokens, vocab) multi-token)
    normed: cute.Tensor  # (tokens * hidden,) bf16 features from the multi-token normalization
    # multi-token: ``examples.megakernel.multi_gemv.finish``'s buffer
    dbuf: cute.Tensor | None = None


@cute.jit
def normalize_token(op, p: NormParams, t, me: Local):
    x = op.load_states(p, p.num_blocks, p.h, me.tid, token=t)
    op.normalize_states(
        p, x, p.num_blocks, p.query, p.norms, 1, Int32(1), me.tid, me.warp, me.lane, token=t
    )


class HeadNormKernel(InklingKernel):
    """Each CTA reduces one token's final residual and writes its normalized features."""

    def __init__(self, hidden: int, rms_eps: float, tokens: int):
        self.init_hidden(hidden, rms_eps)
        self.tokens = tokens
        self.smem_plan = SmemPlan()
        self.smem_plan.buffer("RED", Float32, align=16)
        self.csync = NamedBarrier(threads=COMPUTE_THREADS)

    @role(warps=range(COMPUTE_WARPS))
    @cute.jit
    def normalize(self, p: NormParams, *, me: Local):
        normalize_token(self, p, cute.arch.block_idx()[0], me)

    @cute.kernel
    def kernel(self, h, blocks, num_blocks, query, norms, normed):
        self.begin_roles(layouts={"RED": red_layout(REDUCTIONS)})
        xs = cute.make_tensor(
            normed.iterator, cute.make_layout((self.tokens, self.hidden), stride=(self.hidden, 1))
        )
        p = NormParams(xs, self.buffer("RED"), blocks, num_blocks, h, query, norms)
        self.run_roles(p, entry_sync=False)


class InklingHeadKernel(MatrixRowsKernel):
    """The final block residual, norm, LM head and logit softcap (see the module docstring).
    Constructor arguments are the model sizes and constants the kernel reads; ``stages``:
    weight ring depth in 16 KB stages."""

    def __init__(
        self,
        hidden: int,
        vocab: int,
        rms_eps: float,
        softcap: float,
        stages: int | None = None,
        tokens: int = 1,
        smem_bytes: int = SMEM_BYTES,
        fp32_lm_head: bool = False,
    ):
        if not 1 <= tokens <= MMA_N:  # an LM-head MMA's tokens
            raise ValueError(f"tokens must be in [1, {MMA_N}], got {tokens}")
        # Depth 6 is tuned for Mini's GB200 verify head at T=4/8, not a general depth cap.
        # T=2 and other hidden sizes/SMEM budgets were not tuned: use the usual SMEM fit.
        if stages is None and tokens in (4, 8) and hidden == 2304 and smem_bytes == SMEM_BYTES:
            stages = 6
        self.init_matrix_rows(hidden, rms_eps, stages, tokens, smem_bytes)
        self.vocab, self.softcap = vocab, softcap
        self.fp32_lm_head = fp32_lm_head
        self.row_tiles = -(-vocab // ROWS)

    @cached_property
    def final_norm(self) -> HeadNormKernel | None:
        if self.tokens == 1:
            return None
        return HeadNormKernel(self.hidden, self.rms_eps, self.tokens, checked=self.checked)

    def get_name(self) -> str:
        tokens = f"_t{self.tokens}" if self.tokens > 1 else ""
        return (
            f"warpdrive_inkling_head_h{self.hidden}_v{self.vocab}{tokens}_s{self.stages}"
            f"{self.trace_key()}"
        )

    @role(warps=range(COMPUTE_WARPS))
    @cute.jit
    def compute(self, p: HeadParams, *, w: Consumer, work: WorkCursor, me: Local):
        tid, warp, lane = me.tid, me.warp, me.lane
        cap = self.softcap
        nt = self.tokens
        if cutlass.const_expr(nt == 1):
            normalize_token(self, p, 0, me)
        else:
            for r in cutlass.range_constexpr(self.hidden // COMPUTE_THREADS):
                k = r * COMPUTE_THREADS + tid
                for t in cutlass.range_constexpr(nt):
                    p.xs[t, k] = p.normed[t * self.hidden + k]
            self.csync.sync()
        while work.valid:
            _op, tile, _b, _row = work.item
            # v: the dot product of token t with LM-head row index, valid on its owner.
            if cutlass.const_expr(nt == 1):
                v, row, w = gemv_tile(w, p.xs, 0, self.hidden_k_tiles, warp, lane)
                t, index, owner = 0, tile * ROWS + row, owns_row(lane)
            else:
                rows = [min(t, nt - 1) for t in range(MMA_N)]
                acc, w = gemv_bf16(w, p.xs, rows, 0, self.hidden_k_tiles, warp, lane)
                v = finish(acc, p.dbuf, self.csync, warp, lane, tid)
                t, index = tid % MMA_N, tile * ROWS + tid // MMA_N
                owner = t < nt
            if owner & (index < self.vocab):
                if cutlass.const_expr(not self.fp32_lm_head):
                    v = bf16_round(v)
                logit = v * fp32_reciprocal(cap)
                p.logits[t * self.vocab + index] = cute.math.tanh(logit) * cap
            work.advance()
        return w, work

    @cute.kernel
    def kernel(self, tma, gtensor, tensors, blocks, bound, num_blocks):
        self.begin_roles(work=bound, layouts=self.matrix_layouts())
        # Materialize the argument tensors in converged code: a first use inside one role's
        # branch would not dominate the other roles' uses.
        h, query, norms, logits, normed = (cute.make_tensor(t.iterator, t.layout) for t in tensors)
        blocks = tuple(cute.make_tensor(t.iterator, t.layout) for t in blocks)
        params = HeadParams(
            **self.matrix_params(tma, gtensor),
            blocks=blocks,
            num_blocks=num_blocks,
            h=h,
            query=query,
            norms=norms,
            logits=logits,
            normed=normed,
        )
        self.run_roles(params)

    @cute.jit
    def __call__(
        self,
        lm_head: cute.Tensor,
        query: cute.Tensor,
        norms: cute.Tensor,
        h: cute.Tensor,
        block0: cute.Tensor,
        block1: cute.Tensor,
        block2: cute.Tensor,
        block3: cute.Tensor,
        num_blocks: Int32,
        logits: cute.Tensor,
        normed: cute.Tensor,
        table: cute.Tensor,
        workspace: cute.Tensor,
        max_ctas: Int32,
        norm: cutlass.Constexpr,
        stream: cuda.CUstream,
    ):
        blocks = (block0, block1, block2, block3)
        if cutlass.const_expr(norm is not None):
            norm.kernel.set_name_prefix(
                f"warpdrive_inkling_final_norm_h{self.hidden}_t{self.tokens}"
            )
            norm.kernel(h, blocks, num_blocks, query, norms, normed).launch(
                **norm.launch_config(grid=(self.tokens, 1, 1)), stream=stream
            )
        atom, gtensor = self.matrix_atom(lm_head)
        bound = self.work.bind(table, workspace, max_ctas)
        self.kernel.set_name_prefix(self.get_name())
        self.kernel(
            atom,
            gtensor,
            (h, query, norms, logits, normed),
            blocks,
            bound,
            num_blocks,
        ).launch(**self.launch_config(bound), stream=stream)


@jit_cache
def compile_head_kernel(op: InklingHeadKernel, gpu_arch: str, norm: HeadNormKernel | None):
    """One compile serves every step: the LM head, final query and norm, states and logits are
    arguments; the block count is read at run time. Pass both traced kernels explicitly
    so a disk cache hit restores both of their diagnostics."""
    bf16, f32 = BFloat16, Float32
    h, nt = op.hidden, op.tokens
    vector = [
        make_fake_compact_tensor(bf16, (nt * h,), assumed_align=2) for _ in range(MAX_BLOCKS)
    ]
    return compile_tvm_ffi(
        op,
        make_fake_compact_tensor(bf16, (op.vocab, h)),
        make_fake_compact_tensor(f32, (1, h), assumed_align=4),
        make_fake_compact_tensor(bf16, (1, h), assumed_align=2),
        make_fake_compact_tensor(bf16, (nt * h,), assumed_align=2),  # h (token-major)
        *vector,
        Int32(1),
        make_fake_compact_tensor(f32, (nt * op.vocab,), assumed_align=4),
        make_fake_compact_tensor(bf16, (nt * h,), assumed_align=2),  # final states (multi-token)
        make_fake_compact_tensor(Int32, (cute.sym_int(), WORDS)),
        make_fake_compact_tensor(Int32, (cute.sym_int(),)),
        Int32(1),
        norm,
        gpu_arch=gpu_arch,
        name=op.get_name(),
    )
