"""One Qwen4 GDN layer's attention half in a cooperative, persistent launch.

After the attention mixer, the load warp streams QKV/Z/A/B and output weights through the
same ring as the mixer. Compute warps hand off epoch-tagged FP32 words containing BF16-exact
values: a QKV row tile publishes the SiLU-convolved values (only its owner writes the raw
value to the conv ring); one CTA updates a whole head's FP32 state and normalizes its
BF16 readout directly from shared memory for the output GEMV. That GEMV's row owners
inject their projected values directly into the residual. No CTA reads another CTA's ordinary
cache stores in this launch: conv and state history are in different slots, made visible by
stream order between tokens.
"""

import cutlass
from cutlass import BFloat16, Float32, Int32, cute

from attn_gym.warpdrive.cache import jit_cache, make_fake_compact_tensor
from attn_gym.warpdrive.examples.megakernel.constants import (
    BACKOFF_NS,
    COMPUTE_WARPS,
    ROWS,
    ROWS_PER_WARP,
    TILE_K,
)
from attn_gym.warpdrive.examples.megakernel.gemv import gemv_tile, owns_row
from attn_gym.warpdrive.examples.megakernel.regmath import (
    fp32_reciprocal,
    group_sum,
    load_tile,
    store_vec,
    warp_transpose_reduce,
)
from attn_gym.warpdrive.examples.megakernel.ring import load_tiles
from attn_gym.warpdrive.examples.megakernel.tagged import fetch, publish
from attn_gym.warpdrive.examples.qwen4_megakernel import common
from attn_gym.warpdrive.examples.qwen4_megakernel.gdn_kernel import conv_finish, gated_head
from attn_gym.warpdrive.examples.qwen4_megakernel.gdn_state_kernel import (
    DIM,
    K_HEADS,
    V_HEADS,
    softplus,
)

PROJ, STATE, OUT = 16, 17, 19
QKV, Z, A, B = range(4)
CHANNELS = (2 * K_HEADS + V_HEADS) * DIM
VALUES = V_HEADS * DIM
PROJ_ROWS = (CHANNELS, VALUES, V_HEADS, V_HEADS)
# state_row's tiling: a warp owns STATE_COLS V columns of a head, and a lane holds VEC
# adjacent ones for GROUPS of every 32 K rows.
STATE_COLS, VEC, GROUPS = 16, 4, 4
OUT_ROWS = 16
OUT_CHUNKS = ROWS // OUT_ROWS
OUT_PER_WARP = OUT_ROWS // COMPUTE_WARPS


def output_matrix(w):
    """A 32×256 TMA box covers 16 rows × two adjacent 256-column chunks per row."""
    m, k = w.shape
    span = OUT_CHUNKS * TILE_K
    return cute.make_tensor(
        w.iterator,
        cute.make_layout(((OUT_CHUNKS, m), (TILE_K, k // span)), stride=((TILE_K, k), (1, span))),
    )


@cute.jit
def rounded_madd(acc, vector, scalar):
    # The oracle lowers this as separate scalar FMUL then FADD2. Force both
    # rounding points: an unqualified vector expression contracts into FFMA2.
    result = cute.make_rmem_tensor((VEC,), Float32)
    for j in cutlass.range_constexpr(0, VEC, 2):
        product = cute.arch.mul_packed_f32x2(
            (vector[j], vector[j + 1]), (scalar, scalar), rnd="rn"
        )
        result[j], result[j + 1] = cute.arch.add_packed_f32x2(
            (acc[j], acc[j + 1]), product, rnd="rn"
        )
    return result


@cute.jit
def column_sums(partial):
    """Reconstruct the staged K butterfly: high K groups locally, low K lanes by shuffle."""
    totals = cute.make_rmem_tensor((VEC,), Float32)
    for j in cutlass.range_constexpr(VEC):
        parts = [partial[j, g] for g in range(GROUPS)]
        for bit in cutlass.range_constexpr(GROUPS.bit_length() - 1):
            half = GROUPS >> (bit + 1)
            parts = [parts[i] + parts[i + half] for i in range(half)]
        value = parts[0]
        for bit in cutlass.range_constexpr((32 // GROUPS).bit_length() - 1):
            value += cute.arch.shuffle_sync_bfly(value, offset=16 >> bit)
        totals[j] = value
    return totals


@cute.jit
def conv_taps(p, now, channel, lane):
    """Fetch the four taps of a projection row across its eight-lane subgroup."""
    tap = lane % 4
    weight = Float32(p.conv_weights[channel, tap])
    x = Float32(0)
    past = now - 3 + tap
    if (tap < 3) & (past >= 0):
        x = Float32(p.conv_ring[past % p.conv_ring.shape[0], channel])
    return x, weight


@cute.jit
def conv_sum(now, x, weight, lane):
    """Combine valid history in causal order before adding the rounded current row."""
    acc = Float32(0)
    owner = lane // 8 * 8
    for j in cutlass.range_constexpr(3):
        v = cute.arch.shuffle_sync(x, owner + j)
        w = cute.arch.shuffle_sync(weight, owner + j)
        if now >= 3 - j:
            acc += v * w
    return acc, cute.arch.shuffle_sync(weight, owner + 3)


class GdnRows:
    """The GDN body of either an attention-half launch or a whole layer visit."""

    body_injects = True
    body_names = (
        "wqkv", "wz", "wa", "wb", "wo", "conv_weights", "a_log", "dt_bias", "norm_weight",
        "conv_ring", "state_ring", "pos",
    )  # fmt: skip

    def init_gdn(self) -> None:
        if common.STREAMS * self.hidden < VALUES:
            raise ValueError(f"GDN needs at least {VALUES} elements in the GEMV input buffer")

    def fake_body_args(self) -> tuple:
        fake = make_fake_compact_tensor
        bf16 = BFloat16
        return (
            *(fake(bf16, (rows, self.hidden)) for rows in PROJ_ROWS),
            fake(bf16, (self.hidden, VALUES)),
            fake(bf16, (CHANNELS, 4), assumed_align=2),
            fake(bf16, (V_HEADS,), assumed_align=2),
            fake(bf16, (V_HEADS,), assumed_align=2),
            fake(bf16, (DIM,), assumed_align=2),
            fake(bf16, (32, CHANNELS), assumed_align=2),
            fake(Float32, (16, V_HEADS, DIM, DIM)),
            fake(Int32, (1,), assumed_align=4),
        )

    def body_matrices(self, body):
        return (*body[:4], output_matrix(body[4]))

    def body_scratch(self) -> dict[str, int]:
        return {"qkv": CHANNELS, "z": VALUES, "a": V_HEADS, "b": V_HEADS, "gated": VALUES}

    def body_rows(self) -> list[list[int]]:
        # The state rows can start as soon as their Q/K head, V stripe and two gates land.
        # QKV then Z must stay one contiguous run, dealt round-robin over the whole grid:
        # compute_body gathers the mixed input only on a CTA's first row of that run.
        rows = [[PROJ, tile, m] for m in (A, B, QKV, Z) for tile in range(PROJ_ROWS[m] // ROWS)]
        rows += [
            [STATE, tile, head]
            for head in range(V_HEADS)
            for tile in range(DIM // (COMPUTE_WARPS * STATE_COLS))
        ]
        return rows + [[OUT, tile, 0] for tile in range(self.hidden // OUT_ROWS)]

    @cute.jit
    def release_dot(self, w, xs, src, size: cutlass.Constexpr, epoch, me):
        """Release each group of four weight tiles before using it; gather gates after the
        first group."""
        acc = cute.make_rmem_tensor((OUT_PER_WARP, 2), Float32)
        acc.fill(0.0)
        stages = 4
        chunks = stages * OUT_CHUNKS
        for group in cutlass.range(size // (TILE_K * chunks), unroll_full=True):
            weights, w = common.drain_weights(w, stages, me)
            if group == 0:
                self.gather_row(src, size, epoch, me)
            common.accumulate_weights(acc, weights, xs[0, None], group * chunks, me.lane)
        for r in cutlass.range_constexpr(OUT_PER_WARP):
            acc[r, 0] += acc[r, 1]
        v = warp_transpose_reduce(acc[None, 0], me.lane, OUT_PER_WARP)
        row = me.warp * OUT_PER_WARP + me.lane // (32 // OUT_PER_WARP)
        return v, row, w

    @cute.jit
    def load_body(self, p, w, op, a, b, epoch, me):
        if op == PROJ:
            for m in cutlass.range_constexpr(4):
                if b == m:
                    w = load_tiles(w, p.atoms[m], p.tiles[m], a, 0, self.hidden // TILE_K, "W")
        elif op == OUT:
            w = load_tiles(w, p.atoms[4], p.tiles[4], a, 0, VALUES // (TILE_K * OUT_CHUNKS), "W")
        return w

    @cute.jit
    def compute_body(self, p, w, op, a, b, epoch, me):
        if op == PROJ:
            now = p.pos[0]
            channel = a * ROWS + me.warp * ROWS_PER_WARP + me.lane // 8
            x, weight = Float32(0), Float32(0)
            if b == QKV:
                x, weight = conv_taps(p, now, channel, me.lane)
            # QKV and Z are one contiguous run of rows dealt round-robin. After
            # its first row each CTA still holds the same mixed vector in xs.
            ordinal = cutlass.select_(b == Z, a + CHANNELS // ROWS, a)
            if ordinal < cute.arch.grid_dim()[0]:
                self.gather_row(p.mixed, self.hidden, epoch, me)
            value, row, w = gemv_tile(w, p.xs, 0, self.hidden // TILE_K, me.warp, me.lane)
            acc, last = Float32(0), Float32(0)
            if b == QKV:
                acc, last = conv_sum(now, x, weight, me.lane)
            if owns_row(me.lane):
                i = a * ROWS + row
                v = BFloat16(value)
                if b == QKV:
                    p.conv_ring[now % p.conv_ring.shape[0], i] = v
                    v = conv_finish(acc, v, last)
                    publish(p.qkv, i, v, epoch)
                elif b == Z:
                    publish(p.z, i, v, epoch)
                elif b == A:
                    publish(p.a, i, v, epoch)
                else:
                    publish(p.b, i, v, epoch)
        elif op == STATE:
            self.csync.sync()
            # xs now holds the entire 128-column readout of this CTA's head.
            self.state_row(p, b, me.warp, epoch, me.lane)
            self.csync.sync()
            if me.warp == 0:
                self.norm_row(p, b, epoch, me.lane)
        elif op == OUT:
            value, row, w = self.release_dot(w, p.xs, p.gated, VALUES, epoch, me)
            self.inject_column(
                p,
                a * OUT_ROWS + row,
                Float32(BFloat16(value)),
                epoch,
                store=me.lane % (32 // OUT_PER_WARP) == 0,
            )
        return w

    @cute.jit
    def state_row(self, p, head, stripe, epoch, lane):
        width = DIM // 32
        # Lanes are (K lane, V group); each lane owns four adjacent V columns.
        k_lanes = 32 // GROUPS
        k_lane = lane // GROUPS
        col = stripe * STATE_COLS + lane % GROUPS * VEC
        head_k = head // (V_HEADS // K_HEADS) * DIM
        head_v = head * DIM
        token = p.pos[0]
        slots = p.state_ring.shape[0]
        values = cute.make_rmem_tensor((2 * width + VEC + 2,), Float32)
        qk = [
            (p.qkv, h + head_k + r * 32 + lane, 1)
            for h in (0, K_HEADS * DIM)
            for r in range(width)
        ]
        dep = qk + [(p.qkv, 2 * K_HEADS * DIM + head_v + col, VEC), (p.a, head, 1), (p.b, head, 1)]
        fetch(dep, values, epoch, uniform=True, backoff=BACKOFF_NS)
        qss, kss = Float32(0), Float32(0)
        for r in cutlass.range_constexpr(width):
            qss += values[r] * values[r]
            kss += values[width + r] * values[width + r]
        qn = cute.math.rsqrt(group_sum(qss, 32) + 1e-6)
        kn = cute.math.rsqrt(group_sum(kss, 32) + 1e-6)
        q = cute.make_rmem_tensor((width, GROUPS), Float32)
        k = cute.make_rmem_tensor((width, GROUPS), Float32)
        for r in cutlass.range_constexpr(width):
            qr = (values[r] * qn) * fp32_reciprocal(DIM**0.5)
            kr = values[width + r] * kn
            for g in cutlass.range_constexpr(GROUPS):
                q[r, g] = cute.arch.shuffle_sync(qr, g * k_lanes + k_lane)
                k[r, g] = cute.arch.shuffle_sync(kr, g * k_lanes + k_lane)

        state = cute.make_rmem_tensor((VEC, width, GROUPS), Float32)
        state.fill(0.0)
        if token > 0:
            gate = values[2 * width + VEC] + Float32(p.dt_bias[head])
            decay = cute.math.exp(-cute.math.exp(Float32(p.a_log[head])) * softplus(gate))
            for g in cutlass.range_constexpr(GROUPS):
                for r in cutlass.range_constexpr(width):
                    ki = r * 32 + g * k_lanes + k_lane
                    row = p.state_ring[(token - 1) % slots, head, ki, None]
                    state[None, r, g].store(load_tile(row, col // VEC, VEC).load() * decay)

        dot = cute.make_rmem_tensor((VEC, GROUPS), Float32)
        dot.fill(0.0)
        for g in cutlass.range_constexpr(GROUPS):
            for r in cutlass.range_constexpr(width):
                dot[None, g].store(rounded_madd(dot[None, g], state[None, r, g], k[r, g]).load())
        mem = column_sums(dot)
        beta = Float32(BFloat16(1.0 / (1.0 + cute.math.exp(-values[2 * width + VEC + 1]))))
        delta = cute.make_rmem_tensor((VEC,), Float32)
        for j in cutlass.range_constexpr(VEC):
            delta[j] = (values[2 * width + j] - mem[j]) * beta

        dot.fill(0.0)
        for g in cutlass.range_constexpr(GROUPS):
            for r in cutlass.range_constexpr(width):
                ki = r * 32 + g * k_lanes + k_lane
                row = p.state_ring[token % slots, head, ki, None]
                updated = rounded_madd(state[None, r, g], delta, k[r, g])
                store_vec(row, col, updated, VEC)
                dot[None, g].store(rounded_madd(dot[None, g], updated, q[r, g]).load())
        result = column_sums(dot)
        if k_lane == 0:
            for j in cutlass.range_constexpr(VEC):
                p.xs[0, col + j] = BFloat16(result[j])

    @cute.jit
    def norm_row(self, p, head, epoch, lane):
        width = DIM // 32
        vals = cute.make_rmem_tensor((width, 2), Float32)
        for r in cutlass.range_constexpr(width):
            vals[r, 0] = Float32(p.xs[0, r * 32 + lane])
        fetch(
            [(p.z, head * DIM + r * 32 + lane, 1) for r in range(width)],
            vals[None, 1],
            epoch,
            uniform=True,
        )
        out = gated_head(vals[None, 0], vals[None, 1], p.norm_weight, lane, self.eps)
        for r in cutlass.range_constexpr(width):
            publish(p.gated, head * DIM + r * 32 + lane, out[r], epoch)


class GdnKernel(GdnRows, common.HalfKernel):
    def __init__(self, hidden: int, rank: int, eps: float, stages: int = 4):
        super().__init__(hidden, rank, eps, stages)
        self.init_gdn()

    def get_name(self):
        return f"warpdrive_qwen4_gdn_half_h{self.hidden}_s{self.w.n}{self.trace_key()}"


def body_args(w, conv_ring, state_ring, pos):
    return (
        w.qkv,
        w.z,
        w.a,
        w.b,
        w.out,
        w.conv,
        w.A_log,
        w.dt_bias,
        w.norm,
        conv_ring,
        state_ring,
        pos,
    )


@jit_cache
def compile_gdn_half(op: GdnKernel):
    return common.compile_halves(op)


class GdnHalf:
    """Use disjoint residual buffers; calls sharing one runner must be stream ordered."""

    def __init__(self, config, *, device="cuda", checked=False):
        dims = (
            config.linear_k_heads,
            config.linear_v_heads,
            config.linear_k_dim,
            config.linear_v_dim,
        )
        if dims != (K_HEADS, V_HEADS, DIM, DIM) or config.linear_conv != 4:
            raise ValueError("GdnHalf requires four conv taps, 16 Q/K and 32 V heads of width 128")
        if config.output_gate != "sigmoid" or config.hc_count != 4:
            raise ValueError("GdnHalf requires four streams and sigmoid output gates")
        op = GdnKernel.get_or_build(
            config.hidden_size,
            config.hc_lowrank,
            config.rms_eps,
            stages=8,
            checked=checked,
            alias_check="strict",
        )
        self.launch = common.launch_of(
            op, lambda ctas: common.half_rows(op, op.body_rows()), device
        )

    def kernels(self) -> list[tuple]:
        return [(compile_gdn_half, self.launch.op)]

    def __call__(self, attn_hc, w, conv_ring, state_ring, h, pos, h_out, *, generation_slot=None):
        body = body_args(w, conv_ring, state_ring, pos)
        common.run_halves(
            compile_gdn_half,
            self.launch,
            (attn_hc,),
            (body,),
            h,
            h_out,
            generation_slot=generation_slot,
        )
