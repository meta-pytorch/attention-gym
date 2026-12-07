"""One token's Qwen4 gated delta rule, on the oracle's rollback ring of fp32 [head, K, V].

A warp owns eight adjacent V columns of one head across all 128 K rows. It loads its state
once, keeps the decay, delta and readout in registers, and writes the new slot directly.
The warps share neither state nor scratch: stream order publishes a completed token's slot.
"""

from dataclasses import dataclass

import cutlass
from cuda.bindings import driver as cuda
from cutlass import BFloat16, Float32, Int32, cute

from attn_gym.warpdrive import Local, OneShot, WarpSpecialized, WorkStream, role
from attn_gym.warpdrive.cache import compile_tvm_ffi, jit_cache, make_fake_compact_tensor
from attn_gym.warpdrive.examples.megakernel.regmath import (
    fp32_reciprocal,
    group_sum,
    load_tile,
    store_vec,
    warp_transpose_reduce,
)

K_HEADS, V_HEADS, DIM = 16, 32, 128
STRIPE = 8
WARPS = 2


@cute.jit
def softplus(x):
    # F.softplus uses identity above 20. Correct log(1 + u) for the rounding in the
    # addition, important when a tiny softplus is multiplied by a large exp(A_log).
    result = x
    if x <= 20.0:
        u = cute.math.exp(x)
        s = 1.0 + u
        result = cute.math.log(s) - ((s - 1.0) - u) / s
    return result


@cute.jit
def update_stripe(ring, token, head, stripe, lane, q, k, v, a, b, a_log, dt_bias):
    """Advance all K rows of eight V columns. Each lane supplies four Q/K dims and its V."""
    rows = DIM // 32
    qss, kss = Float32(0), Float32(0)
    for r in cutlass.range_constexpr(rows):
        qss += q[r] * q[r]
        kss += k[r] * k[r]
    qnorm = cute.math.rsqrt(group_sum(qss, 32) + 1e-6)
    knorm = cute.math.rsqrt(group_sum(kss, 32) + 1e-6)
    q.store((q.load() * qnorm) * fp32_reciprocal(DIM**0.5))
    k.store(k.load() * knorm)

    state = cute.make_rmem_tensor((STRIPE, rows), Float32)
    state.fill(0.0)
    slots = ring.shape[0]
    if token > 0:
        gate = Float32(a) + Float32(dt_bias[head])
        decay = cute.math.exp(-cute.math.exp(Float32(a_log[head])) * softplus(gate))
        for r in cutlass.range_constexpr(rows):
            row = ring[(token - 1) % slots, head, r * 32 + lane, None]
            state[None, r].store(load_tile(row, stripe, STRIPE).load() * decay)

    dot = cute.make_rmem_tensor((STRIPE,), Float32)
    dot.fill(0.0)
    for r in cutlass.range_constexpr(rows):
        dot.store(dot.load() + state[None, r].load() * k[r])
    mem = warp_transpose_reduce(dot, lane, STRIPE)
    beta = Float32(BFloat16(1.0 / (1.0 + cute.math.exp(-Float32(b)))))
    delta = (Float32(v) - mem) * beta
    deltas = cute.make_rmem_tensor((STRIPE,), Float32)
    for j in cutlass.range_constexpr(STRIPE):
        deltas[j] = cute.arch.shuffle_sync(delta, j * (32 // STRIPE))

    dot.fill(0.0)
    for r in cutlass.range_constexpr(rows):
        updated = cute.make_rmem_tensor((STRIPE,), Float32)
        # Match the production ring's two rounding points even when bounds checking
        # changes ptxas contraction. Do not let instrumentation change the next token.
        for j in cutlass.range_constexpr(0, STRIPE, 2):
            product = cute.arch.mul_packed_f32x2(
                (deltas[j], deltas[j + 1]), (k[r], k[r]), rnd="rn"
            )
            updated[j], updated[j + 1] = cute.arch.add_packed_f32x2(
                (state[j, r], state[j + 1, r]), product, rnd="rn"
            )
        row = ring[token % slots, head, r * 32 + lane, None]
        store_vec(row, stripe * STRIPE, updated, STRIPE)
        dot.store(dot.load() + updated.load() * q[r])
    return BFloat16(warp_transpose_reduce(dot, lane, STRIPE))


@dataclass(frozen=True)
class StateParams:
    a_log: cute.Tensor
    dt_bias: cute.Tensor
    qkv: cute.Tensor
    a: cute.Tensor
    b: cute.Tensor
    ring: cute.Tensor
    pos: cute.Tensor
    y: cute.Tensor


class GdnStateKernel(WarpSpecialized):
    def __init__(self):
        self.work = WorkStream(schedule=OneShot(grid="3d"))

    def get_name(self) -> str:
        return f"warpdrive_qwen4_gdn_state{self.trace_key()}"

    @role(warps=range(WARPS), raw=True)
    @cute.jit
    def update(self, p: StateParams, me: Local):
        _, (tile, head, _) = self.work.single_item()
        stripe = tile * WARPS + me.warp
        lane = me.lane
        qbase = (head // (V_HEADS // K_HEADS)) * DIM
        vbase = 2 * K_HEADS * DIM + head * DIM + stripe * STRIPE
        rows = DIM // 32
        q = cute.make_rmem_tensor((rows,), Float32)
        k = cute.make_rmem_tensor((rows,), Float32)
        for r in cutlass.range_constexpr(rows):
            q[r] = Float32(p.qkv[qbase + r * 32 + lane])
            k[r] = Float32(p.qkv[K_HEADS * DIM + qbase + r * 32 + lane])
        col = lane // (32 // STRIPE)  # warp_transpose_reduce publishes column col here
        readout = update_stripe(
            p.ring,
            p.pos[0],
            head,
            stripe,
            lane,
            q,
            k,
            p.qkv[vbase + col],
            p.a[head],
            p.b[head],
            p.a_log,
            p.dt_bias,
        )
        if lane % (32 // STRIPE) == 0:
            p.y[head * DIM + stripe * STRIPE + col] = readout

    @cute.kernel
    def kernel(self, args, bound):
        self.begin_roles(work=bound)
        self.run_roles(StateParams(*args))

    @cute.jit
    def __call__(self, a_log, dt_bias, qkv, a, b, ring, pos, y, stream: cuda.CUstream):
        bound = self.work.bind((DIM // (WARPS * STRIPE), V_HEADS, 1))
        self.kernel.set_name_prefix(self.get_name())
        self.kernel((a_log, dt_bias, qkv, a, b, ring, pos, y), bound).launch(
            **self.launch_config(bound), stream=stream
        )


@jit_cache
def compile_state_kernel(op: GdnStateKernel):
    vec = make_fake_compact_tensor
    gates = vec(BFloat16, (V_HEADS,), assumed_align=2)
    return compile_tvm_ffi(
        op,
        gates,
        gates,
        vec(BFloat16, ((2 * K_HEADS + V_HEADS) * DIM,), assumed_align=2),
        gates,
        gates,
        vec(Float32, (cute.sym_int(), V_HEADS, DIM, DIM)),
        vec(Int32, (1,), assumed_align=4),
        vec(BFloat16, (V_HEADS * DIM,), assumed_align=2),
    )


class GdnState:
    """HF-layout one-token GDN update. Buffers are compact, and the ring has ≥2 slots."""

    def __init__(self, config, *, device, checked: bool = False):
        dims = (
            config.linear_k_heads,
            config.linear_v_heads,
            config.linear_k_dim,
            config.linear_v_dim,
        )
        if dims != (K_HEADS, V_HEADS, DIM, DIM):
            raise ValueError(
                f"GdnState requires 16 Q/K and 32 V heads of dimension 128, got {dims}"
            )
        self.op = GdnStateKernel.get_or_build(checked=checked)

    def kernels(self) -> list[tuple]:
        return [(compile_state_kernel, self.op)]

    def __call__(self, w, qkv, a, b, state_ring, pos, y) -> None:
        if state_ring.shape[0] < 2:
            raise ValueError("GdnState needs distinct previous and destination slots")
        compile_state_kernel(self.op)(w.A_log, w.dt_bias, qkv, a, b, state_ring, pos, y)
