"""Qwen4's one-token MoE in five stream-ordered launches, using the checkpoint weight layout.

The router and shared scalar gate project the same input. Routing writes ascending expert IDs
and their bf16 weights. Each expert CTA owns an independent output tile: warp 8 TMA-loads a
32 x 256 tile per epoch, warps 0..7 consume it with ``gemv_tile``. The shared expert follows
the routed slots in each grid. Only the final launch weights and sums their bf16 down outputs;
there are no cross-CTA waits, even when the expert grids take several waves.
"""

from dataclasses import dataclass
from importlib import import_module

import cutlass
import torch
from cuda.bindings import driver as cuda
from cutlass import BFloat16, Float32, Int32, cute

from attn_gym.warpdrive import (
    Consumer,
    Local,
    Producer,
    Ring,
    SmemPlan,
    StageView,
    Tma,
    Warps,
    WarpSpecialized,
    WorkCursor,
    WorkStream,
    role,
)
from attn_gym.warpdrive.cache import compile_tvm_ffi, jit_cache, make_fake_compact_tensor
from attn_gym.warpdrive.examples.megakernel.constants import (
    COMPUTE_WARPS,
    ROWS,
    STAGE_BYTES,
    TILE_K,
)
from attn_gym.warpdrive.examples.megakernel.gemv import gemv_tile, owns_pair, owns_row, pair_value
from attn_gym.warpdrive.examples.megakernel.regmath import (
    as_bits,
    as_float,
    bf16_round,
    group_sum,
    load_vec,
)
from attn_gym.warpdrive.examples.megakernel.ring import (
    load_tiles,
    ring_stages,
    tma_atom,
    tma_partition,
    weight_stages,
)
from attn_gym.warpdrive.examples.qwen4_megakernel.head_kernel import RowGemv, input_row


@dataclass(frozen=True)
class RouteParams:
    logits: cute.Tensor
    gate: cute.Tensor
    x: cute.Tensor
    ids: cute.Tensor
    weights: cute.Tensor


@cute.jit
def shared_gate_weight(x, gate, hidden: cutlass.Constexpr, lane):
    """One warp's scalar shared-expert projection: round before and after sigmoid."""
    dot = Float32(0)
    for j in cutlass.range_constexpr(hidden // TILE_K):
        xv = load_vec(x, j * TILE_K + lane * 8, 8)
        wv = load_vec(gate[0, None], j * TILE_K + lane * 8, 8)
        for i in cutlass.range_constexpr(8):
            dot += xv[i] * wv[i]
    return BFloat16(Float32(1) / (Float32(1) + cute.math.exp(-bf16_round(group_sum(dot, 32)))))


@cute.jit
def route_slot(scores, top, experts: cutlass.Constexpr, k: cutlass.Constexpr, lane):
    """Lane r < k's ascending-ID slot, expert ID, probability and the top-k probability sum.

    Lane l holds logits l, l + 32, ... (-inf past the last expert), and their local max.
    """
    n = (experts + 31) // 32
    top = cute.arch.warp_redux_sync(top, "fmax")
    total = Float32(0)
    for i in cutlass.range_constexpr(n):
        scores[i] = cute.math.exp(scores[i] - top)
        total += scores[i]
    total = group_sum(total, 32)
    for i in cutlass.range_constexpr(n):
        scores[i] = cutlass.select_(32 * i + lane < experts, scores[i] / total, -Float32.inf)

    mine, prob = Int32(experts), Float32(0)
    # A 24-bit distance from the greatest positive FP32 probability leaves eight
    # low bits for the tie-breaking ID. Pack only when the window contains the
    # entire top-k; otherwise reduce the probability and tie-breaking ID separately.
    ceiling = as_bits(Float32(1) / total)
    keys = cute.make_rmem_tensor((n,), Int32)
    count = Int32(0)
    for i in cutlass.range_constexpr(n):
        idx = 32 * i + lane
        gap = ceiling - as_bits(scores[i])
        valid = (idx < experts) & (gap >= 0) & (gap < 0xFFFFFF)
        count += Int32(valid)
        keys[i] = cutlass.select_(valid, ((0x7FFFFF - gap) << 8) | (255 - idx), Int32(-(2**31)))
    if cute.arch.warp_redux_sync(count, "add") >= k:
        for rank in cutlass.range_constexpr(k):
            best = keys[0]
            for i in cutlass.range_constexpr(1, n):
                best = cutlass.max(best, keys[i])
            best = cute.arch.warp_redux_sync(best, "max")
            if lane == rank:
                mine = 255 - (best & 255)
                prob = as_float(ceiling - (0x7FFFFF - (best >> 8)))
            for i in cutlass.range_constexpr(n):
                keys[i] = cutlass.select_(keys[i] == best, Int32(-(2**31)), keys[i])
    else:
        for rank in cutlass.range_constexpr(k):
            best = scores[0]
            for i in cutlass.range_constexpr(1, n):
                best = cutlass.max(best, scores[i])
            best = cute.arch.warp_redux_sync(best, "fmax")
            winner = Int32(experts)
            for i in cutlass.range_constexpr(n):
                winner = cutlass.min(
                    winner, cutlass.select_(scores[i] == best, 32 * i + lane, experts)
                )
            winner = cute.arch.warp_redux_sync(winner, "min")
            for i in cutlass.range_constexpr(n):
                scores[i] = cutlass.select_(32 * i + lane == winner, -Float32.inf, scores[i])
            if rank == lane:
                mine, prob = winner, best
    kept = group_sum(prob, 32)
    slot = Int32(0)
    for rank in cutlass.range_constexpr(k):
        slot += Int32(cute.arch.shuffle_sync(mine, rank) < mine)
    return slot, mine, prob, kept


class Route(WarpSpecialized):
    """A warp selects by fp32 softmax probability, breaking ties toward the lower ID.

    PyTorch does not specify torch.topk's tie order. At an exact cutoff tie the selected set
    can therefore differ from eager. The output slots are sorted by expert ID, not rank.
    """

    def __init__(self, hidden: int, experts: int, k: int):
        self.hidden, self.experts, self.k = hidden, experts, k
        self.work = WorkStream()

    def get_name(self):
        return f"qwen4_route_h{self.hidden}_e{self.experts}_k{self.k}"

    @role(warps=0, raw=True)
    @cute.jit
    def select_experts(self, p: RouteParams, *, me: Local):
        logits, gate, x, ids, weights = p.logits, p.gate, p.x, p.ids, p.weights
        lane = me.lane
        # The shared expert's gate has one row, not a padded 32-row TMA tile.
        sigmoid = shared_gate_weight(x, gate, self.hidden, lane)
        if lane == 0:
            weights[self.k] = sigmoid

        n = (self.experts + 31) // 32
        scores = cute.make_rmem_tensor((n,), Float32)
        top = -Float32.inf
        for i in cutlass.range_constexpr(n):
            expert = 32 * i + lane
            scores[i] = -Float32.inf
            if expert < self.experts:
                scores[i] = Float32(logits[expert])
            top = cutlass.max(top, scores[i])
        slot, mine, prob, kept = route_slot(scores, top, self.experts, self.k, lane)
        if lane < self.k:
            ids[slot] = mine
            weights[slot] = BFloat16(prob / kept)

    @cute.kernel
    def kernel(self, p, bound):
        self.begin_roles(work=bound)
        self.run_roles(RouteParams(*p))

    @cute.jit
    def __call__(
        self,
        logits: cute.Tensor,
        gate: cute.Tensor,
        x: cute.Tensor,
        ids: cute.Tensor,
        weights: cute.Tensor,
        stream: cuda.CUstream,
    ):
        bound = self.work.bind((1, 1, 1))
        self.kernel.set_name_prefix(self.get_name())
        self.kernel((logits, gate, x, ids, weights), bound).launch(
            **self.launch_config(bound), stream=stream
        )


@jit_cache
def compile_route(op: Route):
    fake = make_fake_compact_tensor
    return compile_tvm_ffi(
        op,
        fake(BFloat16, (op.experts,)),
        fake(BFloat16, (1, op.hidden)),
        fake(BFloat16, (op.hidden,)),
        fake(Int32, (op.k,)),
        fake(BFloat16, (op.k + 1,)),
    )


@dataclass(frozen=True)
class ExpertParams:
    atoms: tuple
    tiles: tuple
    dest: StageView
    ids: cute.Tensor
    xs: cute.Tensor
    out: cute.Tensor


@cute.jit
def swiglu(gate, up):
    gate = bf16_round(gate)
    silu = bf16_round(gate / (Float32(1) + cute.math.exp(-gate)))
    return BFloat16(silu * bf16_round(up))


class ExpertRows(WarpSpecialized):
    """One output tile per CTA, grouped by expert slot with the shared expert last."""

    def __init__(self, hidden: int, width: int, k: int, gate_up: bool, stages: int):
        self.hidden, self.width, self.k = hidden, width, k
        self.gate_up = gate_up
        self.cols = hidden if gate_up else width
        self.tiles = (2 * width if gate_up else hidden) // ROWS
        self.shared_tiles = self.tiles // 2 if gate_up else self.tiles
        self.smem_plan = SmemPlan()
        buf = self.smem_plan.buffer("W", BFloat16, align=1024)
        self.w = Ring(stages, Tma(STAGE_BYTES), Warps, buffer={"W": buf})
        self.work = WorkStream()

    def get_name(self):
        kind = "gateup" if self.gate_up else "down"
        return f"qwen4_expert_{kind}_h{self.hidden}_i{self.width}_k{self.k}_s{self.w.n}"

    @role(warps=COMPUTE_WARPS)
    @cute.jit
    def load(self, p: ExpertParams, *, w: Producer, work: WorkCursor):
        w = w.views(W=p.dest)
        while work.valid:
            index, _, _ = work.item
            slot, tile = index // self.tiles, index % self.tiles
            count = self.cols // TILE_K
            if slot < self.k:
                row = p.ids[slot] * self.tiles + tile
                w = load_tiles(w, p.atoms[0], p.tiles[0], row, 0, count, "W")
            else:
                # Shared gate/up are two distinct allocations, not a fused matrix. Stream
                # each complete 32-row tile, reusing the same ring and the same input.
                w = load_tiles(w, p.atoms[1], p.tiles[1], tile, 0, count, "W")
                if cutlass.const_expr(self.gate_up):
                    w = load_tiles(w, p.atoms[2], p.tiles[2], tile, 0, count, "W")
            work.advance()
        return w, work

    @role(warps=range(COMPUTE_WARPS))
    @cute.jit
    def compute(self, p: ExpertParams, *, w: Consumer, work: WorkCursor, me: Local):
        while work.valid:
            index, _, _ = work.item
            slot, tile = index // self.tiles, index % self.tiles
            xrow = 0 if self.gate_up else slot
            count = self.cols // TILE_K
            v, row, w = gemv_tile(w, p.xs, xrow, count, me.warp, me.lane)
            if cutlass.const_expr(self.gate_up):
                if slot < self.k:
                    up = pair_value(v)
                    if owns_pair(me.lane):
                        p.out[slot, (tile * ROWS + row) // 2] = swiglu(v, up)
                else:
                    up, row, w = gemv_tile(w, p.xs, 0, count, me.warp, me.lane)
                    if owns_row(me.lane):
                        p.out[slot, tile * ROWS + row] = swiglu(v, up)
            elif owns_row(me.lane):
                p.out[slot, tile * ROWS + row] = BFloat16(v)
            work.advance()
        return w, work

    @cute.kernel
    def kernel(self, atoms, sources, ids, x, out, bound):
        self.begin_roles(work=bound, layouts={"W": weight_stages(self.w.n)})
        parts = [
            tma_partition(atom, self.buffer("W"), src, (ROWS, TILE_K))
            for atom, src in zip(atoms, sources)
        ]
        stage = parts[0][0]
        self.run_roles(
            ExpertParams(
                atoms,
                tuple(p[1] for p in parts),
                StageView(stage, axis=cute.rank(stage) - 1),
                ids,
                x,
                out,
            )
        )

    @cute.jit
    def __call__(
        self,
        routed: cute.Tensor,
        shared: cute.Tensor,
        shared_up: cute.Tensor | None,
        ids: cute.Tensor,
        x: cute.Tensor,
        out: cute.Tensor,
        stream: cuda.CUstream,
    ):
        h, i, e = self.hidden, self.width, routed.shape[0]
        if cutlass.const_expr(self.gate_up):
            # Logical row 2*j + f of expert e reads physical row f*I + j. A TMA tile
            # interleaves 16 gate/up pairs in SMEM without repacking the checkpoint.
            layout = cute.make_layout(((2, i, e), h), stride=((i * h, h, 2 * i * h), 1))
            matrices = (cute.make_tensor(routed.iterator, layout), shared, shared_up)
            xs = input_row(x)
        else:
            layout = cute.make_layout((e * h, i), stride=(i, 1))
            matrices = (cute.make_tensor(routed.iterator, layout), shared)
            xs = x
        pairs = [tma_atom(src, (ROWS, TILE_K)) for src in matrices]
        bound = self.work.bind((self.k * self.tiles + self.shared_tiles, 1, 1))
        self.kernel.set_name_prefix(self.get_name())
        self.kernel(
            tuple(p[0] for p in pairs), tuple(p[1] for p in pairs), ids, xs, out, bound
        ).launch(**self.launch_config(bound), stream=stream)


@jit_cache
def compile_experts(op: ExpertRows):
    fake = make_fake_compact_tensor
    e, k, h, i = cute.sym_int(), op.k, op.hidden, op.width
    if op.gate_up:
        dims, shared, shared_up, x, y = (e, 2 * i, h), (i, h), fake(BFloat16, (i, h)), (h,), i
    else:
        dims, shared, shared_up, x, y = (e, h, i), (h, i), None, (k + 1, i), h
    return compile_tvm_ffi(
        op,
        fake(BFloat16, dims),
        fake(BFloat16, shared),
        shared_up,
        fake(Int32, (k,)),
        fake(BFloat16, x),
        fake(BFloat16, (k + 1, y)),
    )


@dataclass(frozen=True)
class ReduceParams:
    down: cute.Tensor
    weights: cute.Tensor
    out: cute.Tensor


class Reduce(WarpSpecialized):
    def __init__(self, k: int):
        self.k = k
        self.work = WorkStream()

    def get_name(self):
        return f"qwen4_expert_reduce_k{self.k}"

    @role(warps=range(4), raw=True)
    @cute.jit
    def reduce(self, p: ReduceParams, *, me: Local):
        down, weights, out = p.down, p.weights, p.out
        _, (block, _, _) = self.work.single_item()
        col = block * 128 + me.tid
        total = Float32(0)
        # Qwen4 eager index_add_: round the weighted down projection and each add to bf16,
        # including the final addition of the separately gated shared expert.
        for slot in cutlass.range_constexpr(self.k + 1):
            weighted = bf16_round(Float32(down[slot, col]) * Float32(weights[slot]))
            total = bf16_round(total + weighted)
        out[col] = BFloat16(total)

    @cute.kernel
    def kernel(self, p, bound):
        self.begin_roles(work=bound)
        self.run_roles(ReduceParams(*p))

    @cute.jit
    def __call__(
        self, down: cute.Tensor, weights: cute.Tensor, out: cute.Tensor, stream: cuda.CUstream
    ):
        bound = self.work.bind((out.shape[0] // 128, 1, 1))
        self.kernel.set_name_prefix(self.get_name())
        self.kernel((down, weights, out), bound).launch(**self.launch_config(bound), stream=stream)


@jit_cache
def compile_reduce(op: Reduce):
    h = cute.sym_int(divisibility=128)
    fake = make_fake_compact_tensor
    return compile_tvm_ffi(
        op, fake(BFloat16, (op.k + 1, h)), fake(BFloat16, (op.k + 1,)), fake(BFloat16, (h,))
    )


class Moe:
    """A one-token MoE stage. Scratch is private to this decoder, reused across layers."""

    def __init__(self, config, *, device="cuda", checked=False):
        h, i = config.hidden_size, config.moe_intermediate_size
        k, e = config.experts_per_token, config.num_experts
        if h <= 0 or i <= 0 or h % TILE_K or i % TILE_K or 2 * e * i * h >= 2**31:
            raise ValueError("MoE requires whole 256-column tiles and int32 per-layer offsets")
        if not (1 <= k <= min(e, 32) and e <= 256 and config.norm_topk_prob):
            raise ValueError("MoE requires renormalized top-k (k <= 32) over <= 256 experts")
        if config.shared_intermediate_size != i:
            raise ValueError("shared and routed intermediate sizes must match")
        self.router = RowGemv(h, device=device, checked=checked)
        self.route = Route.get_or_build(h, e, k, checked=checked)
        self.reduce = Reduce.get_or_build(k, checked=checked)
        launch = import_module(".launch", "attn_gym.warpdrive.examples.megakernel")
        stages = ring_stages(0, 2, smem_bytes=launch.device_smem_bytes(device))
        self.gate_up, self.down = (
            ExpertRows.get_or_build(h, i, k, gate, stages, checked=checked, alias_check="strict")
            for gate in (True, False)
        )
        self.logits = torch.empty(e, device=device, dtype=torch.bfloat16)
        self.ids = torch.empty(k, device=device, dtype=torch.int32)
        self.weights = torch.empty(k + 1, device=device, dtype=torch.bfloat16)
        self.act = torch.empty(k + 1, i, device=device, dtype=torch.bfloat16)
        self.projected = torch.empty(k + 1, h, device=device, dtype=torch.bfloat16)

    def kernels(self):
        return self.router.kernels() + [
            (compile_route, self.route),
            (compile_experts, self.gate_up),
            (compile_experts, self.down),
            (compile_reduce, self.reduce),
        ]

    def __call__(self, w, x: torch.Tensor, out: torch.Tensor) -> None:
        self.router(w.router, x, self.logits)
        compile_route(self.route)(self.logits, w.shared_expert_gate, x, self.ids, self.weights)
        compile_experts(self.gate_up)(w.gate_up, w.shared_gate, w.shared_up, self.ids, x, self.act)
        compile_experts(self.down)(w.down, w.shared_down, None, self.ids, self.act, self.projected)
        compile_reduce(self.reduce)(self.projected, self.weights, out)
