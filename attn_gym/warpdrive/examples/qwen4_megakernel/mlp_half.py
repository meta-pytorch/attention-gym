"""One cooperative launch for Qwen4's MLP half, including both ends of its stream mixer.

After the mixer rows, the load warp streams 32 x 256 tiles through the weight ring to the
8 compute warps. Router tiles publish bf16 logits; one warp routes on device and publishes
ascending IDs and weights. The shared expert's weights do not depend on routing. Each routed
gate/up tile reads 16 pairs from its selected expert, interleaved by the TMA descriptor, not
by a checkpoint copy. The down rows share one tagged input per slot and publish rounded,
weighted columns. The inject rows sum those columns in ascending slot order, so waiting for
routed columns cannot stall the shared expert's next tile. Every polled payload carries its epoch.
"""

import cutlass
from cutlass import BFloat16, Float32, Int32, cute

from attn_gym.warpdrive.cache import jit_cache, make_fake_compact_tensor
from attn_gym.warpdrive.examples.megakernel.constants import BACKOFF_NS, ROWS, TILE_K
from attn_gym.warpdrive.examples.megakernel.gemv import gemv_tile, owns_pair, owns_row, pair_value
from attn_gym.warpdrive.examples.megakernel.regmath import bf16_round, bf16x8_to_f32, load_tile
from attn_gym.warpdrive.examples.megakernel.ring import load_tiles, ring_stages
from attn_gym.warpdrive.examples.megakernel.tagged import fetch, publish
from attn_gym.warpdrive.examples.qwen4_megakernel import common
from attn_gym.warpdrive.examples.qwen4_megakernel.moe_kernel import (
    route_slot,
    shared_gate_weight,
    swiglu,
)

ROUTER, ROUTE, GATEUP, DOWN = range(16, 20)
DOWN_TILES = 4  # one activation gather for 128 output rows of the same expert


class MlpRows:
    """The MLP body of either an MLP-only launch or a whole layer visit."""

    body_names = (
        "w_router", "w_gate_up", "w_down", "w_shared_gate", "w_shared_up", "w_shared_down",
        "w_shared_scalar",
    )  # fmt: skip

    def init_mlp(self, width: int, experts: int, top_k: int):
        if width <= 0 or width % TILE_K or width > 4 * self.hidden:
            raise ValueError("expert intermediate width must fit the mixer input and tile by 256")
        if not 1 <= top_k <= min(experts, 32) or experts > 256:
            raise ValueError("expected top-k <= 32 over at most 256 experts")
        if 2 * experts * width * self.hidden >= 2**31:
            raise ValueError("per-layer expert offsets must fit in int32")
        self.width, self.experts, self.top_k = width, experts, top_k
        parts = self.hidden // TILE_K
        self.router_rows = max(4, ROWS // parts) if parts in (4, 8, 16, 32) else ROWS
        self.router_tiles = (experts + self.router_rows - 1) // self.router_rows

    def fake_body_args(self) -> tuple:
        h, i, e = self.hidden, self.width, self.experts
        shapes = [(e, h), (e, 2 * i, h), (e, h, i), (i, h), (i, h), (h, i), (1, h)]
        return tuple(make_fake_compact_tensor(BFloat16, shape) for shape in shapes)

    def body_scratch(self) -> dict[str, int]:
        return {
            "y": self.hidden,
            "router_logits": self.experts,
            "expert_ids": self.top_k,
            "route_weights": self.top_k + 1,
            "activations": (self.top_k + 1) * self.width,
            "weighted_down": (self.top_k + 1) * self.hidden,
        }

    def body_rows(self) -> list[list[int]]:
        h, i, k = self.hidden, self.width, self.top_k
        rows = [[ROUTER, t, 0] for t in range(self.router_tiles)]
        # The shared slot can start before routing finishes; routed gate/up slots follow it.
        rows.extend([GATEUP, t, k] for t in range(i // ROWS))
        rows.extend([GATEUP, t, s] for s in range(k) for t in range(2 * i // ROWS))
        rows.extend([DOWN, t, s] for s in range(k + 1) for t in range(0, h // ROWS, DOWN_TILES))
        return rows

    def body_matrices(self, body) -> tuple:
        router, gu, down, shared_gate, shared_up, shared_down, _ = body
        i, h, e = self.width, self.hidden, self.experts
        # Row 2*j+f of expert e is physical row f*I+j of the (E,2I,H) gate/up tensor.
        pairs = cute.make_layout(((2, i, e), h), stride=((i * h, h, 2 * i * h), 1))
        if cutlass.const_expr(self.router_rows != ROWS):
            router = cute.make_tensor(
                router.iterator, cute.make_layout((e * h // TILE_K, TILE_K), stride=(TILE_K, 1))
            )
        flat = cute.make_layout((e * h, i), stride=(i, 1))
        return (
            router, cute.make_tensor(gu.iterator, pairs), cute.make_tensor(down.iterator, flat),
            shared_gate, shared_up, shared_down,
        )  # fmt: skip

    @cute.jit
    def load_body(self, p, w, op, a, b, epoch, me):
        h_tiles = self.hidden // TILE_K
        if op == ROUTER:
            if cutlass.const_expr(self.router_rows != ROWS):
                stages = self.router_rows * h_tiles // ROWS
                for t in cutlass.range_constexpr(stages):
                    tile = a * stages + t
                    if cutlass.const_expr(self.experts % self.router_rows):
                        # A wholly padded stage still needs a matching produce/consume.
                        tile = cutlass.min(tile, (self.experts * h_tiles - 1) // ROWS)
                    w = load_tiles(w, p.atoms[0], p.tiles[0], tile, 0, 1, "W")
            else:
                w = load_tiles(w, p.atoms[0], p.tiles[0], a, 0, h_tiles, "W")
        elif op >= GATEUP:
            expert = Int32(0)
            if b < self.top_k:
                held = cute.make_rmem_tensor((1,), Float32)
                fetch([(p.expert_ids, b, 1)], held, epoch, uniform=True, backoff=BACKOFF_NS)
                expert = Int32(held[0])
            if op == GATEUP:
                if b < self.top_k:
                    tile = expert * (2 * self.width // ROWS) + a
                    w = load_tiles(w, p.atoms[1], p.tiles[1], tile, 0, h_tiles, "W")
                else:
                    w = load_tiles(w, p.atoms[3], p.tiles[3], a, 0, h_tiles, "W")
                    w = load_tiles(w, p.atoms[4], p.tiles[4], a, 0, h_tiles, "W")
            else:
                n = self.width // TILE_K
                for t in cutlass.range_constexpr(DOWN_TILES):
                    if b < self.top_k:
                        tile = expert * (self.hidden // ROWS) + a + t
                        w = load_tiles(w, p.atoms[2], p.tiles[2], tile, 0, n, "W")
                    else:
                        w = load_tiles(w, p.atoms[5], p.tiles[5], a + t, 0, n, "W")
        return w

    @cute.jit
    def select(self, p, epoch, lane):
        n = (self.experts + 31) // 32
        scores = cute.make_rmem_tensor((n,), Float32)
        top = -Float32.inf
        # One warp-uniform poll, including the test model's ragged final router tile.
        segments = [
            (p.router_logits, cutlass.min(i * 32 + lane, self.experts - 1), 1) for i in range(n)
        ]
        fetch(segments, scores, epoch, uniform=True, backoff=BACKOFF_NS)
        for i in cutlass.range_constexpr(n):
            scores[i] = cutlass.select_(i * 32 + lane < self.experts, scores[i], -Float32.inf)
            top = cutlass.max(top, scores[i])
        slot, mine, prob, kept = route_slot(scores, top, self.experts, self.top_k, lane)
        if lane < self.top_k:
            publish(p.expert_ids, slot, Float32(mine), epoch)
            publish(p.route_weights, slot, bf16_round(prob / kept), epoch)

    @cute.jit
    def body_output(self, p, col, epoch):
        vals = cute.make_rmem_tensor((self.top_k + 1,), Float32)
        segments = [(p.weighted_down, s * self.hidden + col, 1) for s in range(self.top_k + 1)]
        fetch(segments, vals, epoch, uniform=True, backoff=BACKOFF_NS)
        total = Float32(0)
        for s in cutlass.range_constexpr(self.top_k + 1):
            total = bf16_round(total + vals[s])
        publish(p.y, col, total, epoch)
        return total

    @cute.jit
    def project_router(self, p, w, tile, epoch, me):
        # A 16 KiB TMA stage covers complete rows when the hidden size tiles it.
        # Keep the wide generic GEMV for other shapes. Both use the staged GEMV's
        # even/odd FMA chains and descending warp butterfly before rounding.
        parts = self.hidden // TILE_K
        if cutlass.const_expr(self.router_rows != ROWS):
            per_stage = ROWS // parts
            for t in cutlass.range_constexpr(self.router_rows // per_stage):
                with w.consume() as slot:
                    stage = slot.view("W")
                    if (me.warp >= t * per_stage) & (me.warp < (t + 1) * per_stage):
                        lo, hi = Float32(0), Float32(0)
                        for k in cutlass.range_constexpr(self.hidden // TILE_K):
                            row = (me.warp % per_stage) * parts + k
                            weight = bf16x8_to_f32(load_tile(stage[row, None], me.lane, 8))
                            x = bf16x8_to_f32(load_tile(p.xs[0, None], k * 32 + me.lane, 8))
                            for j in cutlass.range_constexpr(0, 8, 2):
                                lo, hi = cute.arch.fma_packed_f32x2(
                                    (weight[j], weight[j + 1]), (x[j], x[j + 1]), (lo, hi)
                                )
                        value = lo + hi
                        for k in cutlass.range_constexpr(5):
                            value += cute.arch.shuffle_sync_bfly(value, offset=16 >> k)
                        expert = tile * self.router_rows + me.warp
                        if (me.lane == 0) & (expert < self.experts):
                            publish(p.router_logits, expert, bf16_round(value), epoch)
        else:
            value, row, w = gemv_tile(w, p.xs, 0, self.hidden // TILE_K, me.warp, me.lane)
            expert = tile * ROWS + row
            if owns_row(me.lane) & (expert < self.experts):
                publish(p.router_logits, expert, bf16_round(value), epoch)
        return w

    @cute.jit
    def compute_body(self, p, w, op, a, b, epoch, me):
        if op == ROUTER:
            self.gather_row(p.mixed, self.hidden, epoch, me)
            w = self.project_router(p, w, a, epoch, me)
            # Only the last tile can poll all logits without waiting on a later tile
            # dealt to its own CTA. The shared scalar depends only on the mixed input.
            if (a == self.router_tiles - 1) & (me.warp == 7):
                self.select(p, epoch, me.lane)
            if (a == 0) & (me.warp == 0):
                scalar = shared_gate_weight(p.xs[0, None], p.w_shared_scalar, self.hidden,
                                            me.lane)  # fmt: skip
                if me.lane == 0:
                    publish(p.route_weights, self.top_k, Float32(scalar), epoch)
        elif op == DOWN:
            src = cute.make_tensor(p.activations.iterator + b * self.width,
                                   cute.make_layout((self.width,)))  # fmt: skip
            self.gather_row(src, self.width, epoch, me)
            weight = cute.make_rmem_tensor((1,), Float32)
            fetch([(p.route_weights, b, 1)], weight, epoch, uniform=True)
            for t in cutlass.range_constexpr(DOWN_TILES):
                v, row, w = gemv_tile(w, p.xs, 0, self.width // TILE_K, me.warp, me.lane)
                if owns_row(me.lane):
                    col = (a + t) * ROWS + row
                    term = bf16_round(bf16_round(v) * weight[0])
                    publish(p.weighted_down, b * self.hidden + col, term, epoch)
        else:
            self.gather_row(p.mixed, self.hidden, epoch, me)
            v, row, w = gemv_tile(w, p.xs, 0, self.hidden // TILE_K, me.warp, me.lane)
            if b < self.top_k:
                up = pair_value(v)
                if owns_pair(me.lane):
                    col = b * self.width + (a * ROWS + row) // 2
                    publish(p.activations, col, Float32(swiglu(v, up)), epoch)
            else:
                up, row, w = gemv_tile(w, p.xs, 0, self.hidden // TILE_K, me.warp, me.lane)
                if owns_row(me.lane):
                    col = b * self.width + a * ROWS + row
                    publish(p.activations, col, Float32(swiglu(v, up)), epoch)
        return w


class MlpKernel(MlpRows, common.HalfKernel):
    def __init__(
        self, hidden: int, rank: int, eps: float, width: int, experts: int, top_k: int, stages: int
    ):
        super().__init__(hidden, rank, eps, stages)
        self.init_mlp(width, experts, top_k)

    def get_name(self) -> str:
        return f"qwen4_mlp_half_h{self.hidden}_r{self.rank}_i{self.width}_e{self.experts}k{self.top_k}"


def body_args(w) -> tuple:
    return (
        w.router,
        w.gate_up,
        w.down,
        w.shared_gate,
        w.shared_up,
        w.shared_down,
        w.shared_expert_gate,
    )


@jit_cache
def compile_mlp_half(op: MlpKernel):
    return common.compile_halves(op)


class MlpHalf:
    """MLP mixer, routed and shared experts, and stream injection in one resident grid.

    Calls on the same instance must be stream ordered. ``h`` and ``h_out`` are disjoint
    contiguous bf16 stream vectors of ``hc_size``; weights are in checkpoint layout.
    """

    def __init__(self, config, *, device="cuda", checked=False):
        if config.hc_count != 4 or not config.norm_topk_prob:
            raise ValueError("MLP half requires four streams and renormalized routing")
        if config.moe_intermediate_size != config.shared_intermediate_size:
            raise ValueError("shared and routed experts must have equal widths")
        # A whole router or routed gate/up tile can be prefetched without waiting for ring reuse.
        fixed = common.mixer_smem_bytes(config.hidden_size, config.hc_lowrank)
        smem_bytes = common.host_launch().device_smem_bytes(device)
        fit = ring_stages(fixed, None, smem_bytes=smem_bytes, min_stages=1)
        op = MlpKernel.get_or_build(
            config.hidden_size,
            config.hc_lowrank,
            config.rms_eps,
            config.moe_intermediate_size,
            config.num_experts,
            config.experts_per_token,
            min(config.hidden_size // TILE_K, fit),
            checked=checked,
            alias_check="strict",
        )
        self.launch = common.launch_of(
            op, lambda ctas: common.half_rows(op, op.body_rows()), device
        )

    def kernels(self) -> list[tuple]:
        return [(compile_mlp_half, self.launch.op)]

    def __call__(self, hc, moe, h, h_out, *, generation_slot=None) -> None:
        common.run_halves(
            compile_mlp_half,
            self.launch,
            (hc,),
            (body_args(moe),),
            h,
            h_out,
            generation_slot=generation_slot,
        )
