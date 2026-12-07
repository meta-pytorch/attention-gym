"""One-token GatedDeltaNet projections, short convolution, and gated output norm.

Front: four row GEMVs write BF16 QKV, Z, A and B. A lane then owns one QKV channel:
append its raw input to the convolution ring and replace it with SiLU of the rounded
four-tap convolution. Back: one warp normalizes each value head and applies its Z gate;
a row GEMV projects the concatenated heads. The stages communicate by stream order only.
"""

from dataclasses import dataclass
from importlib import import_module

import cutlass
import torch
from cuda.bindings import driver as cuda
from cutlass import BFloat16, Float32, Int32, cute

from attn_gym.warpdrive import Local, OneShot, WarpSpecialized, WorkCursor, WorkStream, role
from attn_gym.warpdrive.cache import compile_tvm_ffi, jit_cache, make_fake_compact_tensor
from attn_gym.warpdrive.examples.megakernel.constants import ROWS
from attn_gym.warpdrive.examples.megakernel.regmath import group_sum


@cute.jit
def convolve_channel(ring, weights, now, channel, current):
    acc = Float32(0.0)
    for tap in cutlass.range_constexpr(3):
        past = now - (3 - tap)
        if past >= 0:
            source = Float32(ring[past % ring.shape[0], channel])
            acc += source * Float32(weights[channel, tap])
    ring[now % ring.shape[0], channel] = current
    return conv_finish(acc, current, Float32(weights[channel, 3]))


@cute.jit
def conv_finish(acc, current, last):
    """SiLU of the convolution: the causal taps' sum ``acc`` plus the current row's tap,
    rounded to bf16 first (HF's conv output dtype)."""
    conv = Float32(BFloat16(acc + Float32(current) * last))
    return BFloat16(conv / (1.0 + cute.math.exp(-conv)))


@dataclass(frozen=True)
class ConvParams:
    qkv: cute.Tensor
    weights: cute.Tensor
    ring: cute.Tensor
    pos: cute.Tensor


class GdnConvKernel(WarpSpecialized):
    def __init__(self):
        self.work = WorkStream(schedule=OneShot(grid="3d"))

    def get_name(self) -> str:
        return f"warpdrive_qwen4_gdn_conv{self.trace_key()}"

    @role(warps=0)
    @cute.jit
    def convolve(self, p: ConvParams, *, work: WorkCursor, me: Local):
        while work.valid:
            tile, _, _ = work.item
            channel = tile * 32 + me.lane
            p.qkv[channel] = convolve_channel(p.ring, p.weights, p.pos[0], channel, p.qkv[channel])
            work.advance()
        return work

    @cute.kernel
    def kernel(self, qkv, weights, ring, pos, bound):
        self.begin_roles(work=bound)
        self.run_roles(ConvParams(qkv, weights, ring, pos))

    @cute.jit
    def __call__(self, qkv, weights, ring, pos, stream: cuda.CUstream):
        bound = self.work.bind((qkv.shape[0] // 32, 1, 1))
        self.kernel.set_name_prefix(self.get_name())
        self.kernel(qkv, weights, ring, pos, bound).launch(
            **self.launch_config(bound), stream=stream
        )


@jit_cache
def compile_gdn_conv(op: GdnConvKernel):
    channels = cute.sym_int(divisibility=32)
    return compile_tvm_ffi(
        op,
        make_fake_compact_tensor(BFloat16, (channels,), assumed_align=2),
        make_fake_compact_tensor(BFloat16, (channels, 4), assumed_align=2),
        make_fake_compact_tensor(BFloat16, (32, channels), assumed_align=2),
        make_fake_compact_tensor(Int32, (1,), assumed_align=4),
    )


@cute.jit
def gated_head(values, z, weight, lane, eps: cutlass.Constexpr):
    """One warp normalizes a head; each lane's four values are spaced 32 columns apart."""
    squares = Float32(0.0)
    for r in cutlass.range_constexpr(4):
        squares += values[r] * values[r]
    inv_rms = cute.math.rsqrt(group_sum(squares, 32) * (1.0 / 128) + eps)
    result = cute.make_rmem_tensor((4,), BFloat16)
    for r in cutlass.range_constexpr(4):
        normalized = BFloat16(values[r] * inv_rms)
        weighted = BFloat16(Float32(weight[r * 32 + lane]) * Float32(normalized))
        gate = 1.0 / (1.0 + cute.math.exp(-Float32(z[r])))
        result[r] = BFloat16(Float32(weighted) * gate)
    return result


@dataclass(frozen=True)
class NormParams:
    y: cute.Tensor
    z: cute.Tensor
    weight: cute.Tensor
    normed: cute.Tensor


class GdnNormKernel(WarpSpecialized):
    """One warp per 128-wide head; no shared storage or inter-warp handoff."""

    def __init__(self, eps: float):
        self.eps = eps
        self.work = WorkStream(schedule=OneShot(grid="3d"))

    def get_name(self) -> str:
        return f"warpdrive_qwen4_gdn_norm{self.trace_key()}"

    @role(warps=0)
    @cute.jit
    def normalize(self, p: NormParams, *, work: WorkCursor, me: Local):
        while work.valid:
            head, _, _ = work.item
            values = cute.make_rmem_tensor((4,), Float32)
            z = cute.make_rmem_tensor((4,), BFloat16)
            for r in cutlass.range_constexpr(4):
                i = head * 128 + r * 32 + me.lane
                values[r], z[r] = Float32(p.y[i]), p.z[i]
            result = gated_head(values, z, p.weight, me.lane, self.eps)
            for r in cutlass.range_constexpr(4):
                p.normed[head * 128 + r * 32 + me.lane] = result[r]
            work.advance()
        return work

    @cute.kernel
    def kernel(self, y, z, weight, normed, bound):
        self.begin_roles(work=bound)
        self.run_roles(NormParams(y, z, weight, normed))

    @cute.jit
    def __call__(self, y, z, weight, normed, stream: cuda.CUstream):
        bound = self.work.bind((y.shape[0] // 128, 1, 1))
        self.kernel.set_name_prefix(self.get_name())
        self.kernel(y, z, weight, normed, bound).launch(**self.launch_config(bound), stream=stream)


@jit_cache
def compile_gdn_norm(op: GdnNormKernel):
    vector = make_fake_compact_tensor(BFloat16, (cute.sym_int(divisibility=128),), assumed_align=2)
    return compile_tvm_ffi(
        op, vector, vector, make_fake_compact_tensor(BFloat16, (128,), assumed_align=2), vector
    )


class GdnFront:
    """Project a mixed input and update one layer's convolution ring at device position ``pos``."""

    def __init__(self, config, *, device, checked: bool = False):
        rows = (
            config.linear_conv_dim,
            config.linear_v_dim * config.linear_v_heads,
            config.linear_v_heads,
        )
        if config.linear_conv != 4 or any(r <= 0 or r % ROWS for r in rows):
            raise ValueError("GdnFront needs a four-tap convolution and whole 32-row projections")
        self.project = import_module(".head_kernel", __package__).RowGemv(
            config.hidden_size, device=device, checked=checked
        )
        self.conv = GdnConvKernel.get_or_build(checked=checked)

    def kernels(self) -> list[tuple]:
        return [*self.project.kernels(), (compile_gdn_conv, self.conv)]

    def __call__(self, w, x, conv_ring, pos, qkv, z, a, b) -> None:
        for weight, out in ((w.qkv, qkv), (w.z, z), (w.a, a), (w.b, b)):
            self.project(weight, x, out)
        compile_gdn_conv(self.conv)(qkv, w.conv, conv_ring, pos)


class GdnBack:
    """Normalize the state readout with its per-channel scale and sigmoid Z gate, then project."""

    def __init__(self, config, *, device, checked: bool = False):
        if config.linear_v_dim != 128 or config.output_gate != "sigmoid":
            raise ValueError("GdnBack needs 128-wide heads and sigmoid output gates")
        if config.hidden_size <= 0 or config.hidden_size % ROWS:
            raise ValueError("GdnBack needs whole 32-row output projection tiles")
        width = config.linear_v_heads * config.linear_v_dim
        self.project = import_module(".head_kernel", __package__).RowGemv(
            width, device=device, checked=checked
        )
        self.norm = GdnNormKernel.get_or_build(config.rms_eps, checked=checked)
        self.normed = torch.empty(width, device=device, dtype=torch.bfloat16)

    def kernels(self) -> list[tuple]:
        return [(compile_gdn_norm, self.norm), *self.project.kernels()]

    def __call__(self, w, y, z, out) -> None:
        compile_gdn_norm(self.norm)(y, z, w.norm, self.normed)
        self.project(w.out, self.normed, out)
