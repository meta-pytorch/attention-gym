"""Qwen4 indexed attention, including its two hyper-connection boundaries, in one launch.

The front table overlaps group scoring/selection with the main projections on sparse steps
and emits prefix IDs on dense steps. The eight GQA queries are the columns of each
selected-keys × queries MMA; PV uses the same globally normalized bf16 probabilities in
both the resident and separated schedules. Two fp32 O slabs per output row merge at inject.
The eight compute warps exchange the mixer's activations and O results as tagged words.
Larger, compact intermediates (including K/V) have an epoch flag per producer tile: the
writers join a named barrier before one thread releases the flag; consumers acquire their
producers' flags and join the same local barrier before loading. Only immutable weights are
read by TMA. Unlike a TMA load of a containing KV block, a guarded generic vector load never
touches a masked row and needs no cross-proxy fence. In particular, the new cache row is
stored *before* its QK/PV readers, not written concurrently with an async reader of the
block containing it.

The launch is cooperative and owns one epoch and scratch per decoder. A coupled QK/PV cohort
reserves a distinct CTA for each split and each softmax. Small grids use separate,
topologically dealt QK and PV rows. Replays reuse the same table and refresh every live
producer's flag.
"""

import math
from importlib import import_module

import cutlass
import torch
from cutlass import BFloat16, Float32, Int32, Int64, cute

from attn_gym.warpdrive.cache import jit_cache, make_fake_compact_tensor
from attn_gym.warpdrive.examples.megakernel.constants import (
    BACKOFF_NS,
    COMPUTE_THREADS,
    COMPUTE_WARPS,
    ROWS,
    ROWS_PER_WARP,
    TILE_K,
)
from attn_gym.warpdrive.examples.megakernel.gemv import gemv_tile, owns_row, reduce_tile
from attn_gym.warpdrive.examples.megakernel.multi_gemv import finish, mma_bf16, mma_unit
from attn_gym.warpdrive.examples.megakernel.regmath import (
    cta_reduce,
    group_sum,
    load_frag,
    load_words16,
)
from attn_gym.warpdrive.examples.megakernel.ring import load_tiles
from attn_gym.warpdrive.examples.megakernel.tagged import fetch, nanosleep, publish
from attn_gym.warpdrive.examples.qwen4_megakernel import common
from attn_gym.warpdrive.examples.qwen4_megakernel.indexed_attn_kernel import (
    BUDGET,
    DIM,
    GQA,
    GROUP,
    HEADS,
    KV_HEADS,
    SLOTS,
    SPLIT,
    SPLITS,
    physical_group,
    selected_rows,
)
from attn_gym.warpdrive.examples.qwen4_megakernel.indexer_kernel import (
    INDEX_DIM,
    INDEX_HEADS,
    PROJ_WIDTHS,
    AppendHeads,
    AppendParams,
    group_score,
)
from attn_gym.warpdrive.examples.qwen4_megakernel.select_kernel import (
    EMPTY,
    ID_MASK,
    _score_key,
    select_top,
)

PROJ, APPEND, QSA, SELECT, QK, SOFTMAX, PV, GATE, OPROJ = range(16, 25)
QK_PV, CONDITIONAL_FRONT = OPROJ + 1, OPROJ + 2
PROJ_OFFSETS = tuple(sum(PROJ_WIDTHS[:i]) for i in range(4))
APPEND_HEADS = HEADS + KV_HEADS + INDEX_HEADS + 1
O_PARTS = 2
GATE_COLS = 128  # one published stripe: 16 output columns per compute warp
QK_CHUNK = GROUP * COMPUTE_WARPS
assert QK_CHUNK == SPLIT, "QK_PV uses the same split index for QK, PV and their flags"
QK_CHUNKS = math.ceil(SLOTS / QK_CHUNK)
# Flags for one producer's ordinary stores, in dependency order. Node and QSA-stripe flags
# have runtime counts and use their own tensors.
F_PROJ = 0
F_APPEND = sum(PROJ_WIDTHS) // ROWS
F_SELECT = F_APPEND + APPEND_HEADS
F_QK = F_SELECT + 1
F_SOFTMAX = F_QK + KV_HEADS * QK_CHUNKS
F_PV = F_SOFTMAX + HEADS
F_GATE = F_PV + KV_HEADS * SPLITS
N_FLAGS = F_GATE + HEADS * (DIM // GATE_COLS)
ATTN_ROUNDS = math.ceil(SLOTS / COMPUTE_THREADS)  # softmax stripes in the reduction buffer


def selection_shape(max_len: int) -> tuple[int, int]:
    groups = max_len // GROUP
    return 1 << (math.ceil(groups / BUDGET) - 1).bit_length(), min(
        64, math.ceil(groups / COMPUTE_WARPS)
    )


def indexed_rows(max_len: int, ctas: int = 0) -> list[list[int]]:
    leaves, stripes = selection_shape(max_len)
    rows = [[PROJ, tile, 0] for tile in range(F_APPEND)]
    rows += [[APPEND, head, 0] for head in range(APPEND_HEADS)]
    rows += [[QSA, stripe, 0] for stripe in range(stripes)]
    # b is groups per subtree, a its ordinal at this level. A tile can finish early when
    # its span covers all live groups; subsequent levels then skip it.
    for level in range(leaves.bit_length()):
        rows += [[SELECT, tile, BUDGET << level] for tile in range(leaves >> level)]
    if max_len // GROUP <= 2048:
        rows = [r for r in rows if r[0] != SELECT or r[1:] == [0, BUDGET]]
    capacity = min(max_len, SLOTS)
    chunks = math.ceil(capacity / QK_CHUNK)
    cohort = chunks + GQA
    if ctas >= KV_HEADS * cohort:
        rows += [[QK_PV, i, h] for i in range(chunks) for h in range(KV_HEADS)]
        rows += [[SOFTMAX, h, 0] for h in range(HEADS)]
    elif ctas >= cohort:
        for h in range(KV_HEADS):
            rows += [[QK_PV, i, h] for i in range(chunks)]
            rows += [[SOFTMAX, h * GQA + i, 0] for i in range(GQA)]
    else:
        rows += [[QK, i, h] for i in range(chunks) for h in range(KV_HEADS)]
        rows += [[SOFTMAX, h, 0] for h in range(HEADS)]
        rows += [[PV, i, h] for i in range(chunks) for h in range(KV_HEADS)]
    rows += [[GATE, h, stripe] for h in range(HEADS) for stripe in range(DIM // GATE_COLS)]
    rows += [[OPROJ, tile, part] for part in range(O_PARTS) for tile in range(2048 // ROWS)]
    # Both paths put every producer ahead of its consumers, except for the resident
    # cohorts above. Sparse decoding starts the independent index projections early.
    front_end = next(i for i, row in enumerate(rows) if row[0] in (QK, QK_PV))
    front = rows[:front_end]
    main_proj = [r for r in front if r[0] == PROJ and r[1] < PROJ_OFFSETS[3] // ROWS]
    index_proj = [r for r in front if r[0] == PROJ and r[1] >= PROJ_OFFSETS[3] // ROWS]
    main_append = [r for r in front if r[0] == APPEND and r[1] < HEADS + KV_HEADS]
    index_append = [r for r in front if r[0] == APPEND and r[1] >= HEADS + KV_HEADS]
    select = [r for r in front if r[0] in (QSA, SELECT)]
    sparse = index_proj + index_append + select + main_proj + main_append
    if ctas and max_len // GROUP <= 32768:
        # Each conditional instruction holds two front rows (op, tile, subtree span)
        # in the operand words. The GPU position chooses one; no host dispatch on replay.
        def encode(row):
            code, tile, span = row
            assert PROJ <= code <= SELECT and 0 <= tile < 4096 and 0 <= span < 65536
            return (code - PROJ) << 28 | tile << 16 | span

        front = [
            dense if dense == over else [CONDITIONAL_FRONT, encode(dense), encode(over)]
            for dense, over in zip(front, sparse, strict=True)
        ]
    else:
        # A longer-context subtree span need not fit in a packed instruction.
        front = sparse
    return front + rows[front_end:]


class IndexedRows:
    """The indexed-attention body of either an attention-half launch or a whole layer visit."""

    body_names = (
        "iwq", "iwk", "iwv", "iwi", "iwo", "iqnorm", "iknorm", "iiqnorm", "iiknorm",
        "ikcache", "ivcache", "iraw", "ipool", "ipos",
        # IndexedWorkspace.buffers:
        "ifreq", "irows", "iq", "igate", "iiq", "iscores", "igroups", "itree", "inodes",
        "istripes", "iflags", "iprob", "ipartial", "igated",
    )  # fmt: skip

    def init_indexed(self):
        self.smem_plan.buffer("iselect", Int64, align=8)

    def fake_body_args(self) -> tuple:
        length = cute.sym_int(divisibility=GROUP)
        capacity, nodes, budget = cute.sym_int(), cute.sym_int(), cute.sym_int()

        def bf(*shape):
            return make_fake_compact_tensor(BFloat16, shape)

        def buf(dtype, *shape):
            return make_fake_compact_tensor(dtype, shape, assumed_align=dtype.width // 8)

        return (
            *(bf(n, self.hidden) for n in PROJ_WIDTHS),
            bf(self.hidden, HEADS * DIM),
            bf(DIM),
            bf(DIM),
            bf(INDEX_DIM),
            bf(INDEX_DIM),
            bf(KV_HEADS, length, DIM),
            bf(KV_HEADS, length, DIM),
            bf(length, INDEX_DIM),
            bf(capacity, INDEX_DIM),
            buf(Int32, 1),
            buf(Float32, 32),
            bf(sum(PROJ_WIDTHS)),
            bf(HEADS, DIM),
            bf(HEADS * DIM),
            bf(INDEX_HEADS, INDEX_DIM),
            buf(Float32, capacity),
            buf(Int32, BUDGET),
            buf(Int64, nodes, budget),
            buf(Int32, nodes),
            buf(Int32, cute.sym_int()),
            buf(Int32, N_FLAGS),
            bf(HEADS, SLOTS),
            buf(Float32, HEADS, SPLITS, DIM),
            bf(HEADS * DIM),
        )

    def body_layouts(self):
        # The sorting network, QK reduction and softmax reuse the same storage. Every
        # new reduction starts after its input-acquire barrier.
        words = max(2 * BUDGET, ATTN_ROUNDS * COMPUTE_THREADS // 2)
        return {"iselect": cute.make_layout(words)}

    def body_scratch(self):
        return {"iout_partial": self.hidden * O_PARTS}

    def body_matrices(self, body):
        return body[:5]

    @cute.jit
    def body_output(self, p, col, epoch):
        vals = cute.make_rmem_tensor((O_PARTS,), Float32)
        fetch(
            [(p.iout_partial, part * self.hidden + col, 1) for part in range(O_PARTS)],
            vals,
            epoch,
            uniform=True,
            backoff=BACKOFF_NS,
        )
        return Float32(BFloat16(vals[0] + vals[1]))

    @cute.jit
    def front_row(self, p, op, a, b):
        if op == CONDITIONAL_FRONT:
            packed = cutlass.select_((p.ipos[0] + 1) // GROUP <= p.itree.shape[1], a, b)
            op, a, b = PROJ + (packed >> 28), (packed >> 16) & 4095, packed & 65535
        return op, a, b

    @cute.jit
    def load_body(self, p, w, op, a, b, epoch, me):
        op, a, b = self.front_row(p, op, a, b)
        if op == PROJ:
            for m in cutlass.range_constexpr(4):
                first = PROJ_OFFSETS[m] // ROWS
                if (a >= first) & (a < first + PROJ_WIDTHS[m] // ROWS):
                    w = load_tiles(
                        w, p.atoms[m], p.tiles[m], a - first, 0, self.hidden // TILE_K, "W"
                    )
        elif op == OPROJ:
            w = load_tiles(
                w,
                p.atoms[4],
                p.tiles[4],
                a,
                b * (HEADS * DIM // (TILE_K * O_PARTS)),
                HEADS * DIM // (TILE_K * O_PARTS),
                "W",
            )
        return w

    @cute.jit
    def ready(self, flags, index, epoch, me):
        self.csync.sync()
        if me.tid == 0:
            cute.arch.store(flags.iterator + index, epoch, sem="release", scope="gpu")

    @cute.jit
    def wait_for(self, flags, first, count, epoch, me):
        if me.warp * 32 < count:
            done = Int32(0)
            while done == 0:
                tag = epoch
                if me.tid < count:
                    tag = cute.arch.load(
                        flags.iterator + first + me.tid, Int32, sem="acquire", scope="gpu"
                    )
                done = Int32(cute.arch.vote_all_sync(tag == epoch))
                if done == 0:
                    nanosleep(BACKOFF_NS)
        self.csync.sync()

    @cute.jit
    def append_indexed(self, p, head, epoch, me):
        if head < HEADS:
            self.wait_for(p.iflags, head * 2 * DIM // ROWS, 2 * DIM // ROWS, epoch, me)
        elif head < HEADS + KV_HEADS:
            for m in cutlass.range_constexpr(1, 3):
                start = (PROJ_OFFSETS[m] + (head - HEADS) * DIM) // ROWS
                self.wait_for(p.iflags, start, DIM // ROWS, epoch, me)
        else:
            start = (PROJ_OFFSETS[3] + (head - HEADS - KV_HEADS) * INDEX_DIM) // ROWS
            self.wait_for(p.iflags, start, INDEX_DIM // ROWS, epoch, me)
        if me.warp == 0:
            rows = tuple(
                cute.make_tensor(p.irows.iterator + off, cute.make_layout(width))
                for off, width in zip(PROJ_OFFSETS, PROJ_WIDTHS)
            )
            args = AppendParams(
                rows,
                (p.iqnorm, p.iknorm, p.iiqnorm, p.iiknorm),
                (p.ikcache, p.ivcache, p.iraw, p.ipool),
                (p.iq, p.igate, p.iiq),
                p.ifreq,
                p.ipos,
            )
            AppendHeads.append_head(self, args, head, me.lane)
        self.ready(p.iflags, F_APPEND + head, epoch, me)

    @cute.jit
    def score_stripe(self, p, stripe, count, epoch, me):
        if (count > p.itree.shape[1]) & (stripe * COMPUTE_WARPS < count):
            self.wait_for(p.iflags, F_APPEND + HEADS + KV_HEADS, INDEX_HEADS + 1, epoch, me)
            for g in cutlass.range(
                stripe * COMPUTE_WARPS + me.warp,
                count,
                p.istripes.shape[0] * COMPUTE_WARPS,
                unroll=1,
            ):
                score = group_score(p.iiq, p.ipool, g, me.lane)
                if me.lane == 0:
                    p.iscores[g] = score
            self.ready(p.istripes, stripe, epoch, me)

    @cute.jit
    def bitonic(self, keys, tid, width, n: cutlass.Constexpr):
        """select_kernel's comparator network, with two pairs/thread for the 1024-key merge.

        Only compute warps participate in the network; a CTA-wide barrier would wait for
        the TMA warp. Each pass finishes before another warp can read or overwrite its pair.
        """
        self.csync.sync()
        while width <= n:
            stride = width >> 1
            while stride > 0:
                for chunk in cutlass.range_constexpr(n // (2 * COMPUTE_THREADS)):
                    i = tid + chunk * COMPUTE_THREADS
                    lo = i + (i & -stride)
                    hi = lo + stride
                    left, right = keys[lo], keys[hi]
                    if (left < right) != ((lo & width) != 0):
                        keys[lo], keys[hi] = right, left
                self.csync.sync()
                stride >>= 1
            width <<= 1

    @cute.jit
    def select_node(self, p, tile, span, count, epoch, me):
        budget, base = p.itree.shape[1], tile * span
        node = p.itree.shape[0] * (BUDGET // 2) // span + tile
        tid, keys = me.tid, self.buffer("iselect")
        if count <= budget:
            if (tile == 0) & (span == BUDGET):
                for j in cutlass.range_constexpr(BUDGET // COMPUTE_THREADS):
                    i = tid + j * COMPUTE_THREADS
                    p.igroups[i] = cutlass.select_(i < count, i, Int32(-1))
                self.ready(p.iflags, F_SELECT, epoch, me)
        elif count <= 2048:
            if (tile == 0) & (span == BUDGET):
                stripes = cutlass.min(cute.ceil_div(count, COMPUTE_WARPS), p.istripes.shape[0])
                self.wait_for(p.istripes, 0, stripes, epoch, me)
                select_top(
                    p.iscores,
                    count,
                    budget,
                    p.igroups,
                    cute.recast_tensor(keys, Int32),
                    self.csync,
                    tid,
                    COMPUTE_THREADS,
                    2048,
                )
                self.ready(p.iflags, F_SELECT, epoch, me)
        elif (base < count) & ((span == BUDGET) | (count > span // 2)):
            if span == BUDGET:
                stripes = cutlass.min(cute.ceil_div(count, COMPUTE_WARPS), p.istripes.shape[0])
                self.wait_for(p.istripes, 0, stripes, epoch, me)
                for j in cutlass.range_constexpr(BUDGET // COMPUTE_THREADS):
                    i = tid + j * COMPUTE_THREADS
                    keys[i] = _score_key(p.iscores, base + i, count)
                self.bitonic(keys, tid, Int32(2), BUDGET)
            else:
                right = base + span // 2 < count
                self.wait_for(p.inodes, 2 * node, 1 + Int32(right), epoch, me)
                for j in cutlass.range_constexpr(BUDGET // COMPUTE_THREADS):
                    i = tid + j * COMPUTE_THREADS
                    left_key, right_key = Int64(EMPTY), Int64(EMPTY)
                    if i < budget:
                        left_key = p.itree[2 * node, i]
                        if right:
                            right_key = p.itree[2 * node + 1, i]
                    keys[i], keys[2 * BUDGET - 1 - i] = left_key, right_key
                self.bitonic(keys, tid, Int32(2 * BUDGET), 2 * BUDGET)
            if count <= span:
                for j in cutlass.range_constexpr(BUDGET // COMPUTE_THREADS):
                    i = tid + j * COMPUTE_THREADS
                    keys[i] = cutlass.select_(i < budget, keys[i] & ID_MASK, Int64(EMPTY))
                self.bitonic(keys, tid, Int32(2), BUDGET)
                for j in cutlass.range_constexpr(BUDGET // COMPUTE_THREADS):
                    i = tid + j * COMPUTE_THREADS
                    p.igroups[i] = cutlass.select_(i < budget, ID_MASK - Int32(keys[i]), Int32(-1))
                self.ready(p.iflags, F_SELECT, epoch, me)
            else:
                for j in cutlass.range_constexpr(BUDGET // COMPUTE_THREADS):
                    i = tid + j * COMPUTE_THREADS
                    if i < budget:
                        p.itree[node, i] = keys[i]
                self.ready(p.inodes, node, epoch, me)

    @cute.jit
    def normalize_scores(self, p, head, n, me):
        """The staged softmax tree, tiled so DRAM does not serve three dependent warp scans."""
        scores = cute.make_rmem_tensor((ATTN_ROUNDS,), Float32)
        maximum = Float32(-Float32.inf)
        for r in cutlass.range_constexpr(ATTN_ROUNDS):
            i = r * COMPUTE_THREADS + me.tid
            x = Float32(-Float32.inf)
            if i < n:
                x = Float32(p.iprob[head, i])
            scores[r] = x
            maximum = cutlass.max(maximum, x)
        maximum = cta_reduce(cutlass.max, p.hc_red, self.csync, (maximum,), 0, me.warp, me.lane)[0]
        if maximum != -Float32.inf:
            terms = cute.recast_tensor(self.buffer("iselect"), Float32)
            for r in cutlass.range_constexpr(ATTN_ROUNDS):
                x = cute.math.exp(scores[r] - maximum)
                scores[r] = x
                terms[r * COMPUTE_THREADS + me.tid] = x
            self.csync.sync()
            if me.warp == 0:
                total = Float32(0.0)
                for r in cutlass.range_constexpr(SPLITS):
                    total += terms[r * 32 + me.lane]
                total = group_sum(total, 32)
                if me.lane == 0:
                    terms[0] = total
            self.csync.sync()
            denom = terms[0]
            for r in cutlass.range_constexpr(ATTN_ROUNDS):
                i = r * COMPUTE_THREADS + me.tid
                if i < n:
                    p.iprob[head, i] = BFloat16(scores[r] / denom)

    @cute.jit
    def group_for_tile(self, p, row0, n, count):
        gid = Int32(-1)
        if row0 < n:
            gid = row0 // GROUP
            if count > p.itree.shape[1]:
                gid = physical_group(p.igroups, row0 // GROUP, p.ipos[0] + 1)
        return gid

    @cute.jit
    def score_tile(self, p, split, kvh, n, count, epoch, me, coupled: cutlass.Constexpr):
        start = split * QK_CHUNK
        row0 = start + me.warp * GROUP
        if count > p.itree.shape[1]:
            self.wait_for(p.iflags, F_SELECT, 1, epoch, me)
        newest = cutlass.select_(
            (p.ipos[0] + 1) % GROUP == 0, cutlass.min(count, p.itree.shape[1]) * GROUP - 1, n - 1
        )
        if split == newest // QK_CHUNK:
            self.wait_for(p.iflags, F_APPEND + HEADS + kvh, 1, epoch, me)
        self.csync.sync()
        gid = self.group_for_tile(p, row0, n, count)
        tile = cute.make_tensor(p.xs.iterator, cute.make_layout((QK_CHUNK, DIM), stride=(DIM, 1)))
        vals = cute.make_rmem_tensor((8, GROUP), BFloat16)
        vals.fill(0)
        for j in cutlass.range_constexpr(GROUP):
            frag = cute.make_rmem_tensor((8,), BFloat16)
            frag.fill(0)
            if (gid >= 0) & (row0 + j < n):
                frag = load_frag(p.ikcache[kvh, gid * GROUP + j, None], me.lane * 8, 8)
                if cutlass.const_expr(coupled):
                    vals[None, j].store(
                        load_frag(p.ivcache[kvh, gid * GROUP + j, None], me.lane * 8, 8).load()
                    )
            cute.autovec_copy(
                frag, cute.local_tile(tile[me.warp * GROUP + j, None], (8,), (me.lane,))
            )
        if me.lane == 0:
            p.hc_red[0, me.warp, 0] = Float32(gid)
        self.wait_for(p.iflags, F_APPEND + kvh * GQA, GQA, epoch, me)
        g, c = me.lane // 4, me.lane % 4
        r = 16 * (me.warp % 2) + g
        acc = [Float32(0.0)] * 4
        for i in cutlass.range_constexpr(2):
            col = (me.warp // 2) * 64 + c * 16 + i * 8
            a0 = load_words16(tile[r, None], col)
            a1 = load_words16(tile[r + 8, None], col)
            q = load_words16(p.iq[kvh * GQA + g, None], col)
            acc = mma_unit(acc, a0, a1, q)
        v = finish(
            acc,
            cute.recast_tensor(self.buffer("iselect"), Float32),
            self.csync,
            me.warp,
            me.lane,
            me.tid,
        )
        token = start + me.tid // 8
        qh = kvh * GQA + me.tid % 8
        if token < n:
            score = BFloat16(Float32(BFloat16(v)) / 16.0)
            if p.hc_red[0, (me.tid // 8) // GROUP, 0] < 0:
                score = BFloat16(-Float32.inf)
            p.iprob[qh, token] = score

        self.ready(p.iflags, F_QK + kvh * QK_CHUNKS + split, epoch, me)
        if cutlass.const_expr(coupled):
            for j in cutlass.range_constexpr(GROUP):
                cute.autovec_copy(
                    vals[None, j],
                    cute.local_tile(tile[me.warp * GROUP + j, None], (8,), (me.lane,)),
                )
            self.wait_for(p.iflags, F_SOFTMAX + kvh * GQA, GQA, epoch, me)
            self.value_mma(p, tile, split, kvh, n, me)

    @cute.jit
    def value_mma(self, p, tile, split, kvh, n, me):
        """Two m16n8k16s reduce 32 selected bf16 probabilities against each V stripe."""
        start = split * SPLIT
        g, c = me.lane // 4, me.lane % 4
        qh = kvh * GQA + g
        probs = []
        for k in cutlass.range_constexpr(2):
            words = []
            for j in cutlass.range_constexpr(2):
                pair = cute.make_rmem_tensor((2,), BFloat16)
                for e in cutlass.range_constexpr(2):
                    token = start + k * 16 + j * 8 + 2 * c + e
                    v = BFloat16(0)
                    if token < n:
                        v = p.iprob[qh, token]
                    pair[e] = v
                words.append(cute.recast_tensor(pair, Int32)[0])
            probs.append(words)
        for h in cutlass.range_constexpr(2):
            d0 = (h * COMPUTE_WARPS + me.warp) * 16 + g
            acc = [Float32(0.0)] * 4
            for k in cutlass.range_constexpr(2):
                words = []
                for j in cutlass.range_constexpr(2):
                    for m in cutlass.range_constexpr(2):
                        pair = cute.make_rmem_tensor((2,), BFloat16)
                        for e in cutlass.range_constexpr(2):
                            pair[e] = tile[k * 16 + j * 8 + 2 * c + e, d0 + m * 8]
                        words.append(cute.recast_tensor(pair, Int32)[0])
                acc = mma_bf16(acc, words, probs[k])
            for m in cutlass.range_constexpr(2):
                for j in cutlass.range_constexpr(2):
                    p.ipartial[kvh * GQA + 2 * c + j, split, d0 + 8 * m] = acc[2 * m + j]

    @cute.jit
    def gate_stripe(self, p, head, stripe, n, me):
        """Two lanes fetch alternate splits of each column, then sum in ascending split order."""
        cols = GATE_COLS // COMPUTE_WARPS
        groups = 32 // cols
        col = me.warp * cols + me.lane % cols
        d = stripe * GATE_COLS + col
        parts = cute.make_rmem_tensor((cute.ceil_div(SPLITS, groups),), Float32)
        for r in cutlass.range_constexpr(cute.ceil_div(SPLITS, groups)):
            s = r * groups + me.lane // cols
            v = Float32(0)
            if s * SPLIT < n:
                v = p.ipartial[head, s, d]
            parts[r] = v
        total = Float32(0)
        for s in cutlass.range_constexpr(SPLITS):
            total += cute.arch.shuffle_sync(
                parts[s // groups], (s % groups) * cols + me.lane % cols
            )
        if me.lane < cols:
            i = head * DIM + d
            sig = BFloat16(1.0 / (1.0 + cute.math.exp(-Float32(p.igate[i]))))
            p.igated[i] = BFloat16(Float32(BFloat16(total)) * Float32(sig))

    @cute.jit
    def output_projection(self, p, w, part, epoch, me):
        # Keep the immutable O weights in registers and release the entire slab's ring
        # slots before waiting for the gate producers.
        slab = HEADS * DIM // O_PARTS
        stages = slab // TILE_K
        weights, w = common.drain_weights(w, stages, me)
        self.wait_for(p.iflags, F_GATE + part * (slab // GATE_COLS), slab // GATE_COLS, epoch, me)
        acc = cute.make_rmem_tensor((ROWS_PER_WARP, 2), Float32)
        acc.fill(0.0)
        common.accumulate_weights(acc, weights, p.igated, part * stages, me.lane)
        value, row = reduce_tile(acc, me.warp, me.lane)
        return value, row, w

    @cute.jit
    def compute_body(self, p, w, op, a, b, epoch, me):
        op, a, b = self.front_row(p, op, a, b)
        count = (p.ipos[0] + 1) // GROUP
        n = selected_rows(p.ipos[0] + 1)
        if op == PROJ:
            self.gather_row(p.mixed, self.hidden, epoch, me)
            value, row, w = gemv_tile(w, p.xs, 0, self.hidden // TILE_K, me.warp, me.lane)
            if owns_row(me.lane):
                p.irows[a * ROWS + row] = BFloat16(value)
            self.ready(p.iflags, a, epoch, me)
        elif op == APPEND:
            self.append_indexed(p, a, epoch, me)
        elif op == QSA:
            self.score_stripe(p, a, count, epoch, me)
        elif op == SELECT:
            self.select_node(p, a, b, count, epoch, me)
        elif op == QK:
            if a * QK_CHUNK < n:
                self.score_tile(p, a, b, n, count, epoch, me, False)
        elif op == QK_PV:
            if a * QK_CHUNK < n:
                self.score_tile(p, a, b, n, count, epoch, me, True)
                self.ready(p.iflags, F_PV + b * SPLITS + a, epoch, me)
        elif op == SOFTMAX:
            self.wait_for(
                p.iflags, F_QK + (a // GQA) * QK_CHUNKS, cute.ceil_div(n, QK_CHUNK), epoch, me
            )
            self.normalize_scores(p, a, n, me)
            self.ready(p.iflags, F_SOFTMAX + a, epoch, me)
        elif op == PV:
            if a * SPLIT < n:
                self.wait_for(p.iflags, F_SOFTMAX + b * GQA, GQA, epoch, me)
                # Acquiring softmax transitively orders selection and the live KV append.
                # With no resident V tile, gather only the selected rows again.
                row0 = a * SPLIT + me.warp * GROUP
                gid = self.group_for_tile(p, row0, n, count)
                tile = cute.make_tensor(
                    p.xs.iterator, cute.make_layout((SPLIT, DIM), stride=(DIM, 1))
                )
                for j in cutlass.range_constexpr(GROUP):
                    frag = cute.make_rmem_tensor((8,), BFloat16)
                    frag.fill(0)
                    if (gid >= 0) & (row0 + j < n):
                        frag = load_frag(p.ivcache[b, gid * GROUP + j, None], me.lane * 8, 8)
                    cute.autovec_copy(
                        frag, cute.local_tile(tile[me.warp * GROUP + j, None], (8,), (me.lane,))
                    )
                self.csync.sync()
                self.value_mma(p, tile, a, b, n, me)
                self.ready(p.iflags, F_PV + b * SPLITS + a, epoch, me)
        elif op == GATE:
            self.wait_for(p.iflags, F_PV + (a // GQA) * SPLITS, cute.ceil_div(n, SPLIT), epoch, me)
            self.gate_stripe(p, a, b, n, me)
            self.ready(p.iflags, F_GATE + a * (DIM // GATE_COLS) + b, epoch, me)
        elif op == OPROJ:
            value, row, w = self.output_projection(p, w, b, epoch, me)
            if owns_row(me.lane):
                publish(p.iout_partial, b * self.hidden + a * ROWS + row, value, epoch)
        return w


class IndexedKernel(IndexedRows, common.HalfKernel):
    def __init__(self, hidden: int, rank: int, eps: float):
        super().__init__(hidden, rank, eps, stages=10)
        self.init_indexed()

    def get_name(self):
        return f"warpdrive_qwen4_indexed_half_h{self.hidden}_r{self.rank}{self.trace_key()}"


@jit_cache
def compile_indexed_half(op: IndexedKernel):
    return common.compile_halves(op)


class IndexedWorkspace:
    """The indexed body's per-decoder buffers (``buffers``, by ``body_names``) and launch
    arguments. Only the group scores, the selection tree and its node and stripe flags scale
    with ``max_len``."""

    def __init__(self, config, *, max_len: int, device):
        if (
            config.hidden_size,
            config.num_q_heads,
            config.num_kv_heads,
            config.head_dim,
            config.index_heads,
            config.index_head_dim,
            config.index_group,
            config.rotary_dim,
        ) != (2048, HEADS, KV_HEADS, DIM, INDEX_HEADS, INDEX_DIM, GROUP, 64):
            raise ValueError(
                "indexed half requires Qwen4 16:2x256 GQA, 4:1x128 QSA and 64-wide RoPE"
            )
        import_module(".geometry", __package__).check_capacity(max_len, GROUP)
        if not 0 < config.index_budget <= BUDGET * GROUP or config.index_budget % GROUP:
            raise ValueError("index_budget must be a positive multiple of 4 and at most 2048")
        budget = config.index_budget // GROUP
        leaves, stripes = selection_shape(max_len)

        def empty(*shape, dtype=torch.bfloat16):
            return torch.empty(shape, dtype=dtype, device=device)

        def flags(size):
            return torch.zeros(size, dtype=torch.int32, device=device)

        inv_freq = import_module(".ref", __package__).inverse_frequencies(
            config.rope_theta, config.rotary_dim, device
        )
        self.buffers = {
            "ifreq": inv_freq,
            "irows": empty(sum(PROJ_WIDTHS)),
            "iq": empty(HEADS, DIM),
            "igate": empty(HEADS * DIM),
            "iiq": empty(INDEX_HEADS, INDEX_DIM),
            "iscores": empty(max_len // GROUP, dtype=torch.float32),
            "igroups": empty(BUDGET, dtype=torch.int32),
            "itree": empty(2 * leaves, budget, dtype=torch.int64),
            "inodes": flags(2 * leaves),
            "istripes": flags(stripes),
            "iflags": flags(N_FLAGS),
            "iprob": empty(HEADS, SLOTS),
            "ipartial": empty(HEADS, SPLITS, DIM, dtype=torch.float32),
            "igated": empty(HEADS * DIM),
        }

    def args(self, w, k_cache, v_cache, index_k, index_groups, pos) -> tuple:
        return (
            w.q,
            w.k,
            w.v,
            w.index_qk,
            w.o,
            w.q_norm,
            w.k_norm,
            w.index_q_norm,
            w.index_k_norm,
            k_cache,
            v_cache,
            index_k,
            index_groups,
            pos,
            *self.buffers.values(),
        )


class IndexedHalf:
    """One persistent launch for a layer's indexed-attention half. Reuse on one stream."""

    def __init__(self, config, *, max_len: int, device="cuda", checked: bool = False):
        self.workspace = IndexedWorkspace(config, max_len=max_len, device=device)
        op = IndexedKernel.get_or_build(
            config.hidden_size,
            config.hc_lowrank,
            config.rms_eps,
            checked=checked,
            alias_check="strict",
        )
        self.launch = common.launch_of(
            op, lambda ctas: common.half_rows(op, indexed_rows(max_len, ctas)), device
        )

    def kernels(self) -> list[tuple]:
        return [(compile_indexed_half, self.launch.op)]

    def __call__(
        self,
        attn_hc,
        w,
        k_cache,
        v_cache,
        index_k,
        index_groups,
        h,
        pos,
        h_out,
        *,
        generation_slot=None,
    ) -> None:
        body = self.workspace.args(w, k_cache, v_cache, index_k, index_groups, pos)
        common.run_halves(
            compile_indexed_half,
            self.launch,
            (attn_hc,),
            (body,),
            h,
            h_out,
            generation_slot=generation_slot,
        )
