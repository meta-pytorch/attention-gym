"""The cooperative Qwen4 layer launch and its four-stream residual mixers.

Warp 8 streams the matrix rows in each CTA's instruction list through the weight ring;
warps 0–7 run the same rows, exchanging bf16-rounded values as (value, epoch) words.
Each CTA normalizes the residual into private SMEM while the load warp prefetches weights.
Four down rows share a CTA. Each up item projects and mixes two tiles of eight features from
an immutable CTA-local rank vector. No CTA publishes the intermediate 8192 up logits.
The body consumes ``mixed``. The inject row gets its result from ``body_output``: a tagged
projection, or the MLP's reduction of independent expert projections. A visit concatenates
two halves' rows; its attention inject publishes the residual the MLP's RMS reads.
Neither an early CTA nor the load warp waits for work later in its own list. Cooperative
admission ensures that the producers on other CTAs can run. Launches on a runner's scratch
are stream ordered. In a standalone half or visit, the last CTA advances the epoch. In the
all-halves step, each half instead reads its own generation slot, advanced by Embed before
any half runs; distinct slots keep stale words from matching when halves reuse scratch.
"""

from importlib import import_module

import cutlass
import torch
from cuda.bindings import driver as cuda
from cutlass import BFloat16, Float32, Int32, Int64, cute

from attn_gym.warpdrive import (
    Consumer,
    Local,
    NamedBarrier,
    Producer,
    Ring,
    SmemPlan,
    StageView,
    StaticPersistent,
    Tma,
    Warps,
    WarpSpecialized,
    WorkCursor,
    WorkStream,
    role,
)
from attn_gym.warpdrive.cache import compile_tvm_ffi, make_fake_compact_tensor
from attn_gym.warpdrive.examples.megakernel.constants import (
    BACKOFF_NS,
    COMPUTE_THREADS,
    COMPUTE_WARPS,
    EVICT_FIRST,
    RED_VALUES,
    ROWS,
    ROWS_PER_WARP,
    STAGE_BYTES,
    TILE_K,
)
from attn_gym.warpdrive.examples.megakernel.gemv import reduce_tile
from attn_gym.warpdrive.examples.megakernel.regmath import (
    bf16_round,
    bf16x8_to_f32,
    cta_sum,
    group_sum,
    load_tile,
    red_layout,
)
from attn_gym.warpdrive.examples.megakernel.ring import (
    tma_atom,
    tma_partition,
    weight_stages,
)
from attn_gym.warpdrive.examples.megakernel.table import InstructionTable
from attn_gym.warpdrive.examples.megakernel.tagged import (
    advance_epoch,
    fetch,
    publish,
    scratch_offsets,
    tagged_views,
)
from attn_gym.warpdrive.kernel import RoleContext

STREAMS = 4
WORDS = 4
DOWN, SCALE, UP, INJECT = 1, 2, 3, 5  # Keep row IDs comparable in the per-half traces.
DOWN_ROWS = 4
DOWN_K_TILES = ROWS // DOWN_ROWS
DOWN_BOX = (DOWN_ROWS, DOWN_K_TILES, TILE_K)
UP_TILES = 2  # fewer work items leave the body's load warps free to prefetch earlier
UP_BOX = (STREAMS, COMPUTE_WARPS, TILE_K)
BODY = 16
HALF_STRIDE = 256  # the second half's opcode range in a visit table


def mixer_smem_bytes(hidden: int, rank: int) -> int:
    """Two BF16 stream vectors, the BF16 rank vector, and the FP32 CTA reduction slot."""
    return (2 * STREAMS * hidden + rank) * 2 + COMPUTE_WARPS * RED_VALUES * 4


def half_rows(op, body_rows, *, half: int = 0) -> list[list[int]]:
    h = op.hidden
    rows = (
        [[DOWN, a, 0] for a in range(op.rank // DOWN_ROWS)]
        + [[SCALE, s, 0] for s in range(STREAMS)]
        + [[UP, a, 0] for a in range(h // (COMPUTE_WARPS * UP_TILES))]
        + list(body_rows)
    )
    if not op.half_kinds[half].body_injects:
        rows.extend([INJECT, a, 0] for a in range(h // COMPUTE_THREADS))
    return rows


def host_launch():
    """``megakernel.launch``, imported at call time to keep host code out of compile keys."""
    return import_module(".launch", "attn_gym.warpdrive.examples.megakernel")


def launch_of(op, rows, device):
    """A one-launch chain for ``op``: its table deals ``rows(ctas)``, in dependency order."""
    launch = host_launch()
    return launch.Launch(
        op, lambda _, ctas: launch.table_of(launch.deal(rows(ctas), ctas), WORDS), device
    )


@cute.jit
def drain_weights(w, count: cutlass.Constexpr, me):
    """Retain this lane's weight fragments and release their ring slots before an input wait."""
    weights = cute.make_rmem_tensor((8, ROWS_PER_WARP, count), BFloat16)
    for k in cutlass.range_constexpr(count):
        with w.consume() as slot:
            tile = slot.view("W")
            for r in cutlass.range_constexpr(ROWS_PER_WARP):
                row = tile[me.warp * ROWS_PER_WARP + r, None]
                weights[None, r, k].store(load_tile(row, me.lane, 8).load())
    return weights, w


@cute.jit
def accumulate_weights(acc, weights, x, k0, lane):
    """Fold drained weight fragments into each row's even/odd FMA chains in K order."""
    rows = acc.shape[0]
    chunks = ROWS_PER_WARP // rows
    for k in cutlass.range_constexpr(weights.shape[2]):
        for q in cutlass.range_constexpr(chunks):
            xv = bf16x8_to_f32(load_tile(x, (k0 + k * chunks + q) * 32 + lane, 8))
            for r in cutlass.range_constexpr(rows):
                v = bf16x8_to_f32(weights[None, r * chunks + q, k])
                lo, hi = acc[r, 0], acc[r, 1]
                for e in cutlass.range_constexpr(0, 8, 2):
                    lo, hi = cute.arch.fma_packed_f32x2(
                        (v[e], v[e + 1]), (xv[e], xv[e + 1]), (lo, hi)
                    )
                acc[r, 0], acc[r, 1] = lo, hi


@cute.jit
def tagged_value(buf, index, epoch):
    result = cute.make_rmem_tensor((1,), Float32)
    fetch([(buf, index, 1)], result, epoch, uniform=True, backoff=BACKOFF_NS)
    return result[0]


def half_shapes(op, kind) -> dict[str, int]:
    h = op.hidden
    return {
        "hc_down": op.rank,
        "inject": STREAMS,
        "mixed": h,
    } | kind.body_scratch(op)


class HalfKernel(WarpSpecialized):
    """Common load/compute roles. A body's row methods receive its own named arguments,
    tagged scratch and TMA matrices plus the shared GEMV input ``p.xs``. In a two-half
    visit the body methods bind to the same kernel (one weight ring and compute barrier).

    A body is a mixin (``GdnRows``, ``MlpRows``, ``IndexedRows``) that provides:

    - ``body_names``: the names of its launch arguments, in order (its rows read
      ``p.<name>``), and ``fake_body_args()``: their compile-time signature;
    - ``body_matrices(body)``: its matrices streamed through the weight ring, in the order
      of ``p.atoms`` and ``p.tiles``;
    - ``body_scratch()``: its tagged buffers, and optionally ``body_layouts()``: its SMEM;
    - ``load_body`` and ``compute_body``: one row (op >= ``BODY``) in each role;
    - ``body_output``: a column of its result for the inject rows, or
      ``body_injects = True`` when its own rows write the residual (no inject rows).

    The kernel calls these through ``half_kinds``, never ``self``: a visit inherits two
    bodies.
    """

    body_injects = False

    def __init__(self, hidden: int, rank: int, eps: float, stages: int = 4):
        if not 0 < rank <= STREAMS * hidden or hidden % COMPUTE_THREADS or rank % TILE_K:
            raise ValueError("the mixer needs whole hidden and rank tiles of 256")
        self.hidden, self.rank, self.eps = hidden, rank, eps
        self.smem_plan = SmemPlan()
        weights = self.smem_plan.buffer("W", BFloat16, align=1024)
        self.smem_plan.buffer("xs", BFloat16, align=16)
        self.smem_plan.buffer("normed", BFloat16, align=16)
        self.smem_plan.buffer("up_x", BFloat16, align=16)
        self.smem_plan.buffer("hc_red", Float32, align=16)
        self.w = Ring(stages, Tma(STAGE_BYTES), Warps, buffer={"W": weights})
        self.csync = NamedBarrier(threads=COMPUTE_THREADS)
        self.work = WorkStream(mapping=InstructionTable(WORDS), schedule=StaticPersistent())

    @property
    def half_kinds(self) -> tuple[type, ...]:
        return (type(self),)

    def body_layouts(self) -> dict:
        return {}

    @property
    def scratch_shapes(self) -> dict[str, int]:
        kinds = self.half_kinds
        shapes = half_shapes(self, kinds[0])
        if len(kinds) == 2:
            shapes |= {"mlp_" + k: v for k, v in half_shapes(self, kinds[1]).items()}
            shapes["residual"] = STREAMS * self.hidden
        return shapes

    @cute.jit
    def gather_row(self, src, size: cutlass.Constexpr, epoch, me):
        """Poll one tagged vector into the CTA's bf16 X row. Reuse only after all previous
        readers finish, and expose the new X only once all compute warps have stored it."""
        self.csync.sync()
        per_thread = size // COMPUTE_THREADS
        width = 4 if per_thread % 4 == 0 else 2 if per_thread % 2 == 0 else 1
        rounds = size // (COMPUTE_THREADS * width)
        values = cute.make_rmem_tensor((rounds * width,), Float32)
        segments = [(src, (r * COMPUTE_THREADS + me.tid) * width, width) for r in range(rounds)]
        fetch(segments, values, epoch, uniform=True, backoff=BACKOFF_NS)
        xs = self.buffer("xs")
        for r in cutlass.range_constexpr(rounds):
            for j in cutlass.range_constexpr(width):
                xs[0, (r * COMPUTE_THREADS + me.tid) * width + j] = BFloat16(values[r * width + j])
        self.csync.sync()

    @cute.jit
    def normalize_streams(self, p, epoch, me):
        """Each thread holds one pair of the original RMS lanes for each of two streams.

        Keep the BF16 input and norm weights across the reduction. The first butterfly
        adds the two members of a pair; the remaining 16 pairs and eight warp partials
        are folded in the exact order used by the staged 256-thread RMS. In a visit the
        input is a tagged residual: acquire its two adjacent words in one instruction.
        """
        rounds = self.hidden // COMPUTE_THREADS
        pairs = COMPUTE_THREADS // 2
        first = 2 * (me.tid % pairs)
        stream_pair = me.tid // pairs
        values = cute.make_rmem_tensor((2, rounds, STREAMS // 2), BFloat16)
        weights = cute.make_rmem_tensor((2, rounds, STREAMS // 2), BFloat16)
        if cutlass.const_expr(len(self.half_kinds) == 2):
            self.csync.sync()  # all readers of the previous half's reduction slot are done
        for g in cutlass.range_constexpr(STREAMS // 2):
            stream = 2 * g + stream_pair
            base = stream * self.hidden + first
            if cutlass.const_expr(p.h.element_type == Int64):
                tagged = cute.make_rmem_tensor((2 * rounds,), Float32)
                segments = [(p.h, base + r * COMPUTE_THREADS, 2) for r in range(rounds)]
                fetch(segments, tagged, epoch, uniform=True, backoff=BACKOFF_NS)
                for r in cutlass.range_constexpr(rounds):
                    for j in cutlass.range_constexpr(2):
                        values[j, r, g] = BFloat16(tagged[2 * r + j])
            else:
                for r in cutlass.range_constexpr(rounds):
                    tile = (base + r * COMPUTE_THREADS) // 2
                    values[None, r, g].store(load_tile(p.h, tile, 2).load())
            sums = cute.make_rmem_tensor((2,), Float32)
            sums.fill(0.0)
            for r in cutlass.range_constexpr(rounds):
                tile = (base + r * COMPUTE_THREADS) // 2
                weights[None, r, g].store(load_tile(p.hc_weight, tile, 2).load())
                for j in cutlass.range_constexpr(2):
                    x = Float32(values[j, r, g])
                    sums[j] += x * x
            partial = group_sum(sums[0] + sums[1], 16)
            if first % 32 == 0:
                p.hc_red[0, first // 32, stream] = partial
        self.csync.sync()
        for g in cutlass.range_constexpr(STREAMS // 2):
            stream = 2 * g + stream_pair
            total = Float32(0.0)
            for w in cutlass.range_constexpr(COMPUTE_WARPS):
                total += p.hc_red[0, w, stream]
            inv = cute.math.rsqrt(total / self.hidden + self.eps)
            for r in cutlass.range_constexpr(rounds):
                pair = cute.make_rmem_tensor((2,), BFloat16)
                for j in cutlass.range_constexpr(2):
                    x = Float32(values[j, r, g])
                    pair[j] = BFloat16((x * inv) * (1.0 + Float32(weights[j, r, g])))
                col = stream * self.hidden + first + r * COMPUTE_THREADS
                cute.autovec_copy(pair, cute.local_tile(p.normed, (2,), (col // 2,)))
        self.csync.sync()

    @cute.jit
    def project_down(self, p, w, warp, lane):
        # Pack four rows × eight consecutive 256-column chunks into the existing 16-KiB
        # weight stage. All compute warps consume each stage, even the four without a row.
        # The per-lane FMA pairs and descending butterfly match gemv_tile exactly.
        lo, hi = Float32(0), Float32(0)
        k_tiles = STREAMS * self.hidden // TILE_K
        for tile in cutlass.range_constexpr((k_tiles + DOWN_K_TILES - 1) // DOWN_K_TILES):
            with w.consume() as slot:
                rows = slot.view("W")
                if warp < DOWN_ROWS:
                    for k in cutlass.range_constexpr(
                        min(DOWN_K_TILES, k_tiles - tile * DOWN_K_TILES)
                    ):
                        wk = bf16x8_to_f32(load_tile(rows[warp * DOWN_K_TILES + k, None], lane, 8))
                        index = (tile * DOWN_K_TILES + k) * 32 + lane
                        x = bf16x8_to_f32(load_tile(p.normed, index, 8))
                        for j in cutlass.range_constexpr(0, 8, 2):
                            lo, hi = cute.arch.fma_packed_f32x2(
                                (wk[j], wk[j + 1]), (x[j], x[j + 1]), (lo, hi)
                            )
        value = lo + hi
        if warp < DOWN_ROWS:
            for k in cutlass.range_constexpr(5):
                value += cute.arch.shuffle_sync_bfly(value, offset=16 >> k)
        return value, w

    @cute.jit
    def mixer_load(self, p, w, op, tile):
        if op == DOWN:
            # The loader can issue DOWN before the compute role finishes grouped RMS.
            w = w.views(W=p.down_dest)
            for k in cutlass.range_constexpr(
                cute.ceil_div(STREAMS * self.hidden, DOWN_K_TILES * TILE_K)
            ):
                with w.produce() as slot:
                    cute.copy(
                        p.down_atom,
                        p.down_tiles[None, tile, k, 0],
                        slot.view("W"),
                        tma_bar_ptr=slot.barrier,
                        cache_policy=Int64(EVICT_FIRST),
                    )
            w = w.views(W=p.body_dest)
        elif op == UP:
            for j in cutlass.range_constexpr(UP_TILES):
                for k in cutlass.range_constexpr(self.rank // TILE_K):
                    with w.produce() as slot:
                        cute.copy(
                            p.up_atom,
                            p.up_tiles[None, 0, tile * UP_TILES + j, k],
                            slot.view("W"),
                            tma_bar_ptr=slot.barrier,
                            cache_policy=Int64(EVICT_FIRST),
                        )
        return w

    @cute.jit
    def project_up(self, p, w, warp, lane):
        """Four stream rows for one feature, in gemv_tile's FP32 accumulation order.

        Release the ring stage as soon as its weights are in registers. The loader
        can then issue the next tile without waiting for the sigmoid and mix.
        """
        acc = cute.make_rmem_tensor((STREAMS, 2), Float32)
        acc.fill(0.0)
        for kt in cutlass.range_constexpr(self.rank // TILE_K):
            with w.consume() as slot:
                stage = slot.view("W")
                weights = [
                    load_tile(stage[warp * STREAMS + s, None], lane, 8) for s in range(STREAMS)
                ]
            x = bf16x8_to_f32(load_tile(p.up_x, kt * 32 + lane, 8))
            for s in cutlass.range_constexpr(STREAMS):
                weight = bf16x8_to_f32(weights[s])
                lo, hi = acc[s, 0], acc[s, 1]
                for j in cutlass.range_constexpr(0, 8, 2):
                    lo, hi = cute.arch.fma_packed_f32x2(
                        (weight[j], weight[j + 1]), (x[j], x[j + 1]), (lo, hi)
                    )
                acc[s, 0], acc[s, 1] = lo, hi
        value, row = reduce_tile(acc, warp, lane)
        return value, row, w

    @cute.jit
    def mixer_compute(self, p, w, op, tile, epoch, me):
        tid, warp, lane = me.tid, me.warp, me.lane
        if op == DOWN:
            v, w = self.project_down(p, w, warp, lane)
            if warp < DOWN_ROWS:
                row = tile * DOWN_ROWS + warp
                if lane == 0:
                    z = bf16_round(bf16_round(v) / STREAMS)
                    publish(p.hc_down, row, bf16_round(z / (1.0 + cute.math.exp(-z))), epoch)
        elif op == SCALE:
            total = Float32(0)
            for r in cutlass.range_constexpr(STREAMS * self.hidden // COMPUTE_THREADS):
                i = r * COMPUTE_THREADS + tid
                total += Float32(p.normed[i]) * Float32(p.hc_scale_weight[tile, i])
            total = cta_sum(p.hc_red, self.csync, (total,), 0, warp, lane)[0]
            if tid == 0:
                z = bf16_round(total) / STREAMS
                publish(p.inject, tile, 2.0 * bf16_round(1.0 / (1.0 + cute.math.exp(-z))), epoch)
        elif op == UP:
            # The UP rows of each half are consecutive and dealt round-robin (including
            # in a visit). Tile IDs < gridDim.x are precisely each participating CTA's
            # first UP: gather once for this half, never overwrite a still-live rank row.
            if tile < cute.arch.grid_dim()[0]:
                for kt in cutlass.range_constexpr(self.rank // TILE_K):
                    i = kt * TILE_K + tid
                    p.up_x[i] = BFloat16(tagged_value(p.hc_down, i, epoch))
                self.csync.sync()
            w = w.views(W=p.up_rows)
            for j in cutlass.range_constexpr(UP_TILES):
                v, row, w = self.project_up(p, w, warp, lane)
                col = (tile * UP_TILES + j) * COMPUTE_WARPS + warp
                sigmoid = bf16_round(1.0 / (1.0 + cute.math.exp(-bf16_round(v))))
                stream = row % STREAMS
                weighted = bf16_round(sigmoid * Float32(p.normed[stream * self.hidden + col]))
                total = Float32(0)
                for s in cutlass.range_constexpr(STREAMS):
                    total += cute.arch.shuffle_sync(weighted, s * (32 // STREAMS))
                if lane == 0:
                    publish(p.mixed, col, bf16_round(total / STREAMS), epoch)
            w = w.views(W=p.body_rows)
        return w

    @cute.jit
    def inject_column(self, p, col, y, epoch, store=True):
        # Projection owners may be only some lanes, but every lane participates in tagged polls.
        scales = cute.make_rmem_tensor((STREAMS,), Float32)
        fetch([(p.inject, 0, STREAMS)], scales, epoch, uniform=True, backoff=BACKOFF_NS)
        for s in cutlass.range_constexpr(STREAMS):
            i = s * self.hidden + col
            if cutlass.const_expr(p.h.element_type == Int64):
                x = tagged_value(p.h, i, epoch)
            else:
                x = Float32(0)
                if store:
                    x = Float32(p.h[i])
            if store:
                value = BFloat16(x + bf16_round(y * scales[s]))
                if cutlass.const_expr(p.h_out.element_type == Int64):
                    publish(p.h_out, i, Float32(value), epoch)
                else:
                    p.h_out[i] = value

    @cute.jit
    def load_one(self, idx: cutlass.Constexpr, p, w, op, a, b, epoch, me):
        if op < BODY:
            w = self.mixer_load(p, w, op, a)
        else:
            w = self.half_kinds[idx].load_body(self, p, w, op, a, b, epoch, me)
        return w

    @cute.jit
    def compute_one(self, idx: cutlass.Constexpr, p, w, op, a, b, epoch, me):
        if op == INJECT:
            if cutlass.const_expr(not self.half_kinds[idx].body_injects):
                col = a * COMPUTE_THREADS + me.tid
                y = self.half_kinds[idx].body_output(self, p, col, epoch)
                self.inject_column(p, col, y, epoch)
        elif op < BODY:
            w = self.mixer_compute(p, w, op, a, epoch, me)
        else:
            w = self.half_kinds[idx].compute_body(self, p, w, op, a, b, epoch, me)
        return w

    @role(warps=COMPUTE_WARPS)
    @cute.jit
    def load(self, p, *, w: Producer, work: WorkCursor, me: Local):
        w = w.views(W=p.dest)
        while work.valid:
            op, a, b, _row = work.item
            if cutlass.const_expr(len(self.half_kinds) == 1):
                w = self.load_one(0, p.halves[0], w, op, a, b, p.epoch, me)
            else:
                if op < HALF_STRIDE:
                    w = self.load_one(0, p.halves[0], w, op, a, b, p.epoch, me)
                else:
                    w = self.load_one(1, p.halves[1], w, op - HALF_STRIDE, a, b, p.epoch, me)
            work.advance()
        return w, work

    @role(warps=range(COMPUTE_WARPS))
    @cute.jit
    def compute(self, p, *, w: Consumer, work: WorkCursor, me: Local):
        self.normalize_streams(p.halves[0], p.epoch, me)
        mlp_started = Int32(0)
        while work.valid:
            op, a, b, _row = work.item
            if cutlass.const_expr(len(self.half_kinds) == 1):
                w = self.compute_one(0, p.halves[0], w, op, a, b, p.epoch, me)
            else:
                if op < HALF_STRIDE:
                    w = self.compute_one(0, p.halves[0], w, op, a, b, p.epoch, me)
                else:
                    if mlp_started == 0:
                        self.normalize_streams(p.halves[1], p.epoch, me)
                        mlp_started = 1
                    w = self.compute_one(1, p.halves[1], w, op - HALF_STRIDE, a, b, p.epoch, me)
            work.advance()
        # Only a standalone half/visit owns a finished-CTA counter. A leased half's
        # single generation word is read-only until the next step's Embed.
        if p.state.shape[0] == 2:
            advance_epoch(p.state, p.epoch, me.tid)
        return w, work

    @cute.kernel
    def kernel(self, atoms, sources, tensors, h, h_out, scratch, state, bound):
        layouts = {
            "W": weight_stages(self.w.n),
            "xs": cute.make_layout((1, STREAMS * self.hidden), stride=(0, 1)),
            "normed": cute.make_layout((STREAMS * self.hidden,)),
            "up_x": cute.make_layout((self.rank,)),
            "hc_red": red_layout(1),
        }
        for kind in self.half_kinds:
            layouts.update(kind.body_layouts(self))
        self.begin_roles(work=bound, layouts=layouts)
        tagged = tagged_views(scratch, self.scratch_shapes)
        halves = []
        weights = self.buffer("W")
        # TMA stores (stream, feature, k) contiguously; gemv_tile's four rows per warp
        # are all four streams of one feature. Reindex SMEM rather than packing weights.
        up_stages = cute.make_tensor(
            weights.iterator, cute.make_ordered_layout((*UP_BOX, self.w.n), order=(2, 1, 0, 3))
        )
        up_rows = cute.make_tensor(
            weights.iterator,
            cute.make_layout(
                ((STREAMS, COMPUTE_WARPS), TILE_K, self.w.n),
                stride=((COMPUTE_WARPS * TILE_K, TILE_K), 1, ROWS * TILE_K),
            ),
        )
        down_stages = cute.make_tensor(
            weights.iterator, cute.make_ordered_layout((*DOWN_BOX, self.w.n), order=(2, 1, 0, 3))
        )
        for idx, kind in enumerate(self.half_kinds):
            down_stage, down_tiles = tma_partition(
                atoms[idx][1], down_stages, sources[idx][1], DOWN_BOX
            )
            _, up_tiles = tma_partition(atoms[idx][0], up_stages, sources[idx][0], UP_BOX)
            parts = [
                tma_partition(atom, weights, src, (ROWS, TILE_K))
                for atom, src in zip(atoms[idx][2:], sources[idx][2:])
            ]
            hc, body = tensors[idx]
            # Materialize dynamic layouts before either role branches on the row type.
            fields = {
                k: cute.make_tensor(t.iterator, t.layout) for k, t in zip(kind.body_names, body)
            }
            prefix = "mlp_" if idx else ""
            fields.update({k: tagged[prefix + k] for k in half_shapes(self, kind)})
            halves.append(
                RoleContext(
                    **fields,
                    xs=self.buffer("xs"),
                    hc_red=self.buffer("hc_red"),
                    normed=self.buffer("normed"),
                    up_x=self.buffer("up_x"),
                    hc_weight=hc[0],
                    hc_scale_weight=hc[1],
                    down_atom=atoms[idx][1],
                    down_tiles=down_tiles,
                    down_dest=StageView(down_stage, axis=cute.rank(down_stage) - 1),
                    body_dest=StageView(parts[0][0], axis=cute.rank(parts[0][0]) - 1),
                    up_atom=atoms[idx][0],
                    up_tiles=up_tiles,
                    up_rows=StageView(up_rows, axis=2),
                    body_rows=StageView(weights, axis=2),
                    atoms=atoms[idx][2:],
                    tiles=tuple(part[1] for part in parts),
                    h=h if idx == 0 else tagged["residual"],
                    h_out=h_out if idx == len(self.half_kinds) - 1 else tagged["residual"],
                )
            )
        self.run_roles(
            RoleContext(
                halves=tuple(halves), dest=halves[-1].body_dest, state=state, epoch=state[0] + 1
            )
        )

    @cute.jit
    def __call__(
        self,
        mixers: tuple,
        bodies: tuple,
        h: cute.Tensor,
        h_out: cute.Tensor,
        scratch: cute.Tensor,
        state: cute.Tensor,
        table: cute.Tensor,
        workspace: cute.Tensor,
        max_ctas: Int32,
        stream: cuda.CUstream,
    ):
        atoms, sources, tensors = [], [], []
        for idx, kind in enumerate(self.half_kinds):
            norm, down, up, inject = mixers[idx]
            body = bodies[idx]
            up = cute.make_tensor(
                up.iterator,
                cute.make_ordered_layout((STREAMS, self.hidden, self.rank), order=(2, 1, 0)),
            )
            down = cute.make_tensor(
                down.iterator,
                cute.make_ordered_layout(
                    (self.rank, STREAMS * self.hidden // TILE_K, TILE_K), order=(2, 1, 0)
                ),
            )
            pairs = [tma_atom(up, UP_BOX), tma_atom(down, DOWN_BOX)] + [
                tma_atom(t, (ROWS, TILE_K)) for t in kind.body_matrices(self, body)
            ]
            atoms.append(tuple(p[0] for p in pairs))
            sources.append(tuple(p[1] for p in pairs))
            tensors.append(((norm, inject), body))
        bound = self.work.bind(table, workspace, max_ctas)
        self.kernel.set_name_prefix(self.get_name())
        self.kernel(
            tuple(atoms), tuple(sources), tuple(tensors), h, h_out, scratch, state, bound
        ).launch(**self.launch_config(bound), cooperative=True, stream=stream)


def compile_halves(op):
    fake = make_fake_compact_tensor
    bodies = tuple(kind.fake_body_args(op) for kind in op.half_kinds)
    hc = STREAMS * op.hidden

    def mixer():
        return (
            fake(BFloat16, (hc,), assumed_align=2),
            fake(BFloat16, (op.rank, hc)),
            fake(BFloat16, (hc, op.rank)),
            fake(BFloat16, (STREAMS, hc), assumed_align=2),
        )

    return compile_tvm_ffi(
        op,
        tuple(mixer() for _ in bodies),
        bodies,
        fake(BFloat16, (hc,), assumed_align=2),
        fake(BFloat16, (hc,), assumed_align=2),
        fake(Int64, (scratch_offsets(op.scratch_shapes)[1],)),
        fake(Int32, (cute.sym_int(),), assumed_align=4),
        fake(Int32, (cute.sym_int(), WORDS)),
        fake(Int32, (cute.sym_int(),)),
        Int32(1),
    )


def run_halves(compile_fn, launch, hcs, bodies, h, h_out, *, generation_slot=None):
    """Launch one half per hyper-connection of ``hcs`` and argument tuple of ``bodies``.
    ``generation_slot``: the step-owned int32 slot of shape ``(1,)`` that replaces the launch's
    ``[epoch, finished CTAs]`` state; the step's Embed must refresh it first."""
    if generation_slot is None:
        state = launch.state
    elif generation_slot.shape == (1,) and generation_slot.dtype == torch.int32:
        state = generation_slot
    else:  # a longer bank would select the counter protocol and overwrite its neighbour
        raise ValueError(f"generation_slot must be one int32 word, got {generation_slot.shape}")
    compile_fn(launch.op)(
        tuple((hc.norm, hc.down, hc.up, hc.inject) for hc in hcs),
        bodies,
        h,
        h_out,
        launch.scratch,
        state,
        launch.table,
        launch.workspace,
        launch.max_ctas,
    )
