"""Exact, device-positioned QSA group selection for one Qwen4 decode token.

One CTA sorts 1024 scores or merges two sorted top-budget lists. A launch boundary
publishes each level to the next. Only CTAs covering complete groups participate; the
first level covering all of them writes the result in physical (ascending group ID) order.

``select_top`` selects from a few thousand scores in one CTA without sorting: a radix
select finds the budget-th key, then one scan places the winners in ID order.
"""

import math
from dataclasses import dataclass
from importlib import import_module

import cutlass
import torch
from cuda.bindings import driver as cuda
from cutlass import Float32, Int32, Int64, cute

from attn_gym.warpdrive import Local, OneShot, SmemPlan, WarpSpecialized, WorkStream, role
from attn_gym.warpdrive.cache import compile_tvm_ffi, jit_cache, make_fake_compact_tensor
from attn_gym.warpdrive.examples.megakernel.regmath import as_bits

GROUP = 4
TILE = 1024
THREADS = TILE // 2
ID_MASK = (1 << 31) - 1
EMPTY = -(1 << 63)
BINS = 256  # one 8-bit radix digit
FULL_MASK = 0xFFFFFFFF


@cute.jit
def _score_rank(scores, group):
    """Signed integer ordered like the score. IEEE sign-magnitude -> signed ascending order;
    both zeros tie and NaNs rank last."""
    bits = as_bits(scores[group])
    magnitude = bits & ID_MASK
    rank = bits ^ ((bits >> 31) & ID_MASK)
    rank = cutlass.select_(magnitude == 0, Int32(0), rank)
    return cutlass.select_(magnitude > 0x7F800000, Int32(-(1 << 31)), rank)


@cute.jit
def _score_key(scores, group, count):
    """Signed integer ordered by (score, -group); even a live -inf beats padding."""
    key = Int64(EMPTY)
    if group < count:
        key = (Int64(_score_rank(scores, group)) << 32) | Int64(ID_MASK - group)
    return key


def _barrier(sync):
    """``sync.sync()`` outside the DSL's view: a method call inside a dynamic loop would carry
    the barrier object, whose name is a string, through the loop."""
    sync.sync()


@cute.jit
def _cta_scan(value, totals, sync: cutlass.Constexpr, tid, threads: cutlass.Constexpr):
    """Inclusive sum of ``value`` over threads ``0 .. tid``, with one barrier. ``totals``
    (``threads // 32`` words) must not be read by an earlier scan past this barrier."""
    lane, warp = tid % 32, tid // 32
    x = value
    for step in cutlass.range_constexpr(5):
        y = cute.arch.shuffle_sync_up(x, offset=1 << step)
        x += cutlass.select_(lane >= (1 << step), y, Int32(0))
    if lane == 31:
        totals[warp] = x
    _barrier(sync)
    for w in cutlass.range_constexpr(threads // 32):
        x += cutlass.select_(w < warp, totals[w], Int32(0))
    return x


@cute.jit
def select_top(scores, count, budget, groups, scratch, sync: cutlass.Constexpr, tid,
               threads: cutlass.Constexpr, capacity: cutlass.Constexpr):  # fmt: skip
    """Write the ``min(count, budget)`` best of ``scores[:count]`` to ``groups`` in ascending
    ID order, -1 padded to ``groups.shape[0]``. Order and ties match ``_score_key``:
    higher score first, lowest ID among equal scores.

    Called by all ``threads`` threads of ``sync`` (``tid`` their index) with ``count <=
    capacity`` and ``1 <= budget <= groups.shape[0]``. The Int32 scratch holds two
    ``BINS``-word histograms, ``threads // 32`` warp totals and three result words.
    Barriers must separate this use from any earlier or later use of scratch by the CTA.
    The caller publishes the per-thread ``groups`` stores.

    Thread ``t`` keeps the ranks of groups ``t * items ..`` in registers. MSB-first 8-bit
    passes narrow the prefix holding the budget-th rank, stopping early once its whole bin is
    taken; one scan of packed (above, equal) counts then gives each winner its position.
    """
    if count <= budget:
        for i in cutlass.range(tid, groups.shape[0], threads, unroll=1):
            groups[i] = cutlass.select_(i < count, i, Int32(-1))
    else:
        _select_over_budget(scores, count, budget, groups, scratch, sync, tid, threads, capacity)


@cute.jit
def _select_over_budget(scores, count, budget, groups, scratch, sync: cutlass.Constexpr, tid,
                        threads: cutlass.Constexpr, capacity: cutlass.Constexpr):  # fmt: skip
    items = (capacity + threads - 1) // threads
    assert threads % 32 == 0 and threads >= BINS and items * threads < 1 << 16
    totals = cute.make_tensor(scratch.iterator + 2 * BINS, cute.make_layout(threads // 32))
    result = cute.make_tensor(totals.iterator + threads // 32, cute.make_layout(3))
    first = tid * items
    ranks = cute.make_rmem_tensor((items,), Int32)
    for j in cutlass.range_constexpr(items):
        ranks[j] = Int32(0)
        if first + j < count:
            ranks[j] = _score_rank(scores, first + j)
    if tid < BINS:
        scratch[tid] = Int32(0)
    _barrier(sync)
    # Find the rank prefix, at bit ``level``, of the budget-th group: ``need`` of the
    # ``ties`` groups with that prefix win, after every group with a higher prefix.
    shift, level, prefix, need, ties = Int32(24), Int32(24), Int32(0), Int32(budget), count
    while (shift >= 0) & (need < ties):
        hist = ((24 - shift) & 8) << 5  # alternate the two histograms
        top = shift == 24
        # The top pass matches every live group (and must not shift by 32).
        above_shift = cutlass.min(shift + 8, Int32(31))
        for j in cutlass.range_constexpr(items):
            live = (first + j < count) & (top | ((ranks[j] >> above_shift) == prefix))
            digit = ((ranks[j] >> shift) & 0xFF) ^ cutlass.select_(top, Int32(0x80), Int32(0))
            # One atomic per distinct digit of the warp.
            key = cutlass.select_(live, digit, Int32(-1))
            peers = cute.arch.match_sync(FULL_MASK, key)
            if live & ((peers & cute.arch.lanemask_lt()) == 0):
                cute.arch.atomic_add(scratch.iterator + hist + digit, Int32(cute.arch.popc(peers)))
        _barrier(sync)
        # Clear the other histogram for the next pass; its last reads precede the barrier.
        if tid < BINS:
            scratch[(BINS - hist) + tid] = Int32(0)
        # Thread t counts digit 255 - t: its inclusive scan is the count at or above it.
        bin_count = Int32(0)
        if tid < BINS:
            bin_count = scratch[hist + BINS - 1 - tid]
        at_or_above = _cta_scan(bin_count, totals, sync, tid, threads)
        above = at_or_above - bin_count
        if (tid < BINS) & (above < need) & (need <= at_or_above):
            result[0], result[1], result[2] = BINS - 1 - tid, need - above, bin_count
        _barrier(sync)
        digit = result[0]
        prefix = cutlass.select_(top, digit - 0x80, (prefix << 8) | digit)
        need, ties, level = result[1], result[2], shift
        shift -= 8
    # Pack (above, equal) counts; the scan's barrier follows every read of ``result``.
    packed = Int32(0)
    for j in cutlass.range_constexpr(items):
        live = first + j < count
        high = ranks[j] >> level
        packed += cutlass.select_(live & (high > prefix), Int32(1 << 16), Int32(0))
        packed += cutlass.select_(live & (high == prefix), Int32(1), Int32(0))
    before = _cta_scan(packed, totals, sync, tid, threads) - packed
    above, equal = before >> 16, before & 0xFFFF
    for j in cutlass.range_constexpr(items):
        live = first + j < count
        high = ranks[j] >> level
        if live & ((high > prefix) | ((high == prefix) & (equal < need))):
            groups[above + cutlass.min(equal, need)] = first + j
        above += Int32(live & (high > prefix))
        equal += Int32(live & (high == prefix))
    for i in cutlass.range(budget + tid, groups.shape[0], threads, unroll=1):
        groups[i] = Int32(-1)


@cute.jit
def _bitonic(keys, tid, width, n: cutlass.Constexpr):
    """Sort n keys descending, starting at the bitonic merge of the given width."""
    cute.arch.barrier()
    while width <= n:
        stride = width >> 1
        while stride > 0:
            if tid < n // 2:
                # Insert a zero at the stride bit: one thread owns both ends of each pair.
                lo = tid + (tid & -stride)
                hi = lo + stride
                a, b = keys[lo], keys[hi]
                if (a < b) != ((lo & width) != 0):
                    keys[lo], keys[hi] = b, a
            # Every thread joins before the next pass changes pair ownership.
            cute.arch.barrier()
            stride >>= 1
        width <<= 1


@dataclass(frozen=True)
class SelectParams:
    scores: cute.Tensor
    pos: cute.Tensor
    groups: cute.Tensor
    src: cute.Tensor
    dst: cute.Tensor
    span: Int32
    keys: cute.Tensor


class SelectGroups(WarpSpecialized):
    """One uniform role; the only shared storage is the barrier-ordered sorting network."""

    def __init__(self):
        self.smem_plan = SmemPlan()
        self.smem_plan.buffer("keys", Int64, align=8)
        self.work = WorkStream(schedule=OneShot(grid="3d"))

    def get_name(self) -> str:
        return f"warpdrive_qwen4_select_groups{self.trace_key()}"

    @role(warps=range(THREADS // 32), raw=True)
    @cute.jit
    def select(self, p: SelectParams, *, me: Local):
        span, keys = p.span, p.keys
        _, (tile, _, _) = self.work.single_item()
        tid, budget = me.tid, p.groups.shape[0]
        count = (p.pos[0] + 1) // GROUP
        base = tile * span
        if count <= budget:
            if (span == TILE) & (tile == 0) & (tid < budget):
                p.groups[tid] = cutlass.select_(tid < count, tid, Int32(-1))
        elif (base < count) & ((span == TILE) | (count > span // 2)):
            if span == TILE:
                keys[tid] = _score_key(p.scores, base + tid, count)
                keys[THREADS + tid] = _score_key(p.scores, base + THREADS + tid, count)
            else:
                # Descending left + reversed descending right is already bitonic.
                left, right = Int64(EMPTY), Int64(EMPTY)
                if tid < budget:
                    left = p.src[2 * tile, tid]
                    if base + span // 2 < count:
                        right = p.src[2 * tile + 1, tid]
                keys[tid], keys[TILE - 1 - tid] = left, right
            _bitonic(keys, tid, cutlass.select_(span == TILE, Int32(2), Int32(TILE)), TILE)
            if count <= span:
                # Keep only the winners' reverse IDs: descending order now gives ID order.
                keys[tid] = cutlass.select_(tid < budget, keys[tid] & ID_MASK, Int64(EMPTY))
                _bitonic(keys, tid, Int32(2), THREADS)
                if tid < budget:
                    p.groups[tid] = ID_MASK - Int32(keys[tid])
            elif tid < budget:
                p.dst[tile, tid] = keys[tid]

    @cute.kernel
    def kernel(self, scores, pos, groups, src, dst, span, bound):
        self.begin_roles(work=bound, layouts={"keys": cute.make_layout(TILE)})
        self.run_roles(SelectParams(scores, pos, groups, src, dst, span, self.buffer("keys")))

    @cute.jit
    def __call__(self, scores, pos, groups, src, dst, span: Int32, stream: cuda.CUstream):
        bound = self.work.bind((cute.ceil_div(scores.shape[0], span), 1, 1))
        self.kernel.set_name_prefix(self.get_name())
        self.kernel(scores, pos, groups, src, dst, span, bound).launch(
            **self.launch_config(bound), stream=stream
        )


@jit_cache
def compile_select(op: SelectGroups):
    make = make_fake_compact_tensor
    budget = cute.sym_int()
    return compile_tvm_ffi(
        op,
        make(Float32, (cute.sym_int(),), assumed_align=4),
        make(Int32, (1,), assumed_align=4),
        make(Int32, (budget,), assumed_align=4),
        make(Int64, (cute.sym_int(), budget), assumed_align=8),
        make(Int64, (cute.sym_int(), budget), assumed_align=8),
        Int32(TILE),
    )


class GroupSelector:
    """Select up to ``budget`` complete groups, lowest ID first on ties, -1 padded.

    Scores, position and output are compact, disjoint device vectors. A selector owns its
    merge workspace; use distinct instances for concurrent decoders on different streams.
    """

    def __init__(self, budget: int, *, max_len: int, device, checked: bool = False):
        if type(budget) is not int or not 1 <= budget <= THREADS:
            raise ValueError(f"group budget must be an integer in [1, {THREADS}]")
        import_module(".geometry", __package__).check_capacity(max_len, GROUP)
        self.budget, self.capacity = budget, max_len // GROUP
        self.op = SelectGroups.get_or_build(checked=checked)
        tiles = math.ceil(self.capacity / TILE)
        dst = torch.empty((tiles, budget), dtype=torch.int64, device=device)
        src = torch.empty((math.ceil(tiles / 2), budget), dtype=torch.int64, device=device)
        self.levels = []
        for i in range((tiles - 1).bit_length() + 1):
            self.levels.append((src, dst, TILE << i))
            src, dst = dst, src

    def kernels(self) -> list[tuple]:
        return [(compile_select, self.op)]

    def __call__(self, scores: torch.Tensor, pos: torch.Tensor, groups: torch.Tensor) -> None:
        if scores.shape != (self.capacity,) or groups.shape != (self.budget,):
            raise ValueError("scores and groups must match the selector's capacity and budget")
        select = compile_select(self.op)
        for src, dst, span in self.levels:
            select(scores, pos, groups, src, dst, span)
