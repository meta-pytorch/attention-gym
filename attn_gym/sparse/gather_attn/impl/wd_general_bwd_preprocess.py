"""Row-dot and sink-gradient preprocessing for general gather attention backward."""

from __future__ import annotations

from dataclasses import dataclass

import cutlass
from cuda.bindings import driver as cuda
from cutlass import Float32, cute
from cutlass.cute.arch import inline_ptx

from attn_gym.sparse._warpdrive_common import LOG2_E
from attn_gym.warpdrive import Local, OneShot, WarpSpecialized, WorkCursor, WorkStream, role
from attn_gym.warpdrive.cache import compile_tvm_ffi, get_compile_target, jit_cache, make_fake_strided_tensor


@dataclass(frozen=True)
class PreprocessRows:
    """Device tensor ABI for backward row-dot and optional sink-gradient preprocessing."""

    out: cute.Tensor
    dout: cute.Tensor
    stats: cute.Tensor | tuple[cute.Tensor, cute.Tensor, Float32]  # LSE or (raw max, inverse sum, scale)
    delta: cute.Tensor
    sink: cute.Tensor | None
    dsink: cute.Tensor | None
    cuq: cute.Tensor


class SparseBwdPreprocessKernel(WarpSpecialized):
    """Uniform-role preprocessing for general gather attention backward.

    Partitioning across a 1-D ``OneShot`` grid of 4-warp CTAs:
      - Each CTA covers one ``(batch, head, 4-token tile)``; warp ``me.warp`` owns query
        token ``tile * 4 + me.warp``.
      - All 32 lanes stride across ``width`` in FP32 to reduce ``delta = sum(O * dO)``,
        and lane 0 writes ``delta`` and optional per-row ``dSink`` (zeroing packed tail
        rows beyond ``cuq[-1]``).
    """

    def __init__(self, width: int, sink_dtype: type | None = None, has_bwd_stats: bool = False):
        self.width = width
        self.sink_dtype = sink_dtype
        self.has_bwd_stats = has_bwd_stats
        self.work = WorkStream(schedule=OneShot(grid="1d"))

    @cute.jit
    def _sink_grad(self, p: PreprocessRows, b, h, t, delta):
        sink = Float32(p.sink[h])
        dsink = Float32(0)
        if cutlass.const_expr(self.has_bwd_stats):
            bwd_max, bwd_inv_sum, scale = p.stats
            raw_max = bwd_max[b, h, t]
            if raw_max > -Float32.inf and raw_max < Float32.inf and sink > -Float32.inf and sink < Float32.inf:
                # Match the rounded forward center: contraction into FFMA breaks exact sink ties.
                center = inline_ptx(
                    "mul.rn.f32 $0, $1, $2;", write_only_types=[Float32], read_only_args=[raw_max, scale]
                )
                gap = sink - center
                # exp(60) dominates even 2**32 keys at FP32 precision. Avoid overflow beyond it.
                prob = Float32(1)
                if gap < Float32(60):
                    prob = cute.math.exp2(gap * LOG2_E, fastmath=True) * bwd_inv_sum[b, h, t]
                dsink = -delta * prob
        else:
            lse = p.stats[b, h, t]
            if lse > -Float32.inf and lse < Float32.inf:
                dsink = -delta * cute.math.exp2(cutlass.min((sink - lse) * LOG2_E, Float32(0.0)), fastmath=True)
        return dsink

    @role(range(4))
    @cute.jit
    def preprocess(self, p: PreprocessRows, work: WorkCursor, me: Local):
        """Reduce ``sum(O * dO)`` per warp and write ``delta`` and optional per-row ``dSink``."""
        valid_tokens = p.out.shape[2]
        if p.cuq.shape[0] > 1:
            valid_tokens = cutlass.min(valid_tokens, p.cuq[p.cuq.shape[0] - 1])
        t_tiles = cute.ceil_div(p.out.shape[2], 4)
        num_heads = p.out.shape[1]
        while work.valid:
            linear = work.item[0]
            tile = linear % t_tiles
            rem = linear // t_tiles
            h = rem % num_heads
            b = rem // num_heads
            t = tile * 4 + me.warp
            if t < valid_tokens:
                total = Float32(0)
                for i in cutlass.range_constexpr((self.width + 31) // 32):
                    d = me.lane + i * 32
                    if d < self.width:
                        total += Float32(p.out[b, h, t, d]) * Float32(p.dout[b, h, t, d])
                total = cute.arch.warp_reduction_sum(total)
                if me.lane == 0:
                    p.delta[b, h, t] = total
                    if cutlass.const_expr(p.sink is not None):
                        p.dsink[b, h, t] = self._sink_grad(p, b, h, t, total)
            elif t < p.out.shape[2] and me.lane == 0:
                # Capacity beyond the last packed document can contain arbitrary forward/dO bits.
                p.delta[b, h, t] = Float32(0)
                if cutlass.const_expr(p.dsink is not None):
                    p.dsink[b, h, t] = Float32(0)
            work.advance()
        return work

    @cute.jit
    def __call__(self, out, dout, stats, delta, sink, dsink, cuq, stream: cuda.CUstream):
        """Bind the 1-D tile grid and launch the preprocessing kernel on ``stream``."""
        b, h, t, _ = out.shape
        bound = self.work.bind((cute.ceil_div(t, 4) * h * b, 1, 1))
        self.kernel.set_name_prefix("wd_sparse_bwd_preprocess")
        self.kernel(PreprocessRows(out, dout, stats, delta, sink, dsink, cuq), bound).launch(
            **self.launch_config(bound), stream=stream
        )

    @cute.kernel
    def kernel(self, p: PreprocessRows, bound):
        """Enter the 4-warp uniform role without an initial CTA barrier."""
        self.begin_roles(work=bound)
        self.run_roles(p, entry_sync=False)


@jit_cache
def compile_sparse_bwd_preprocess(op: SparseBwdPreprocessKernel):
    """Compile for the value width, sink dtype and saved normalization format."""
    b, h, t = (cute.sym_int() for _ in range(3))

    def x():
        return make_fake_strided_tensor(cutlass.BFloat16, (b, h, t, op.width), contiguous_dim=None)

    def row():
        return make_fake_strided_tensor(Float32, (b, h, t), contiguous_dim=None)

    sink = make_fake_strided_tensor(op.sink_dtype, (h,), contiguous_dim=None) if op.sink_dtype is not None else None
    cuq = make_fake_strided_tensor(cutlass.Int32, (cute.sym_int(),))
    return compile_tvm_ffi(
        op,
        x(),
        x(),
        (row(), row(), Float32(1)) if op.has_bwd_stats else row(),
        row(),
        sink,
        row() if sink is not None else None,
        cuq,
        name="wd_sparse_bwd_preprocess",
        gpu_arch=get_compile_target().gpu_arch,
    )
