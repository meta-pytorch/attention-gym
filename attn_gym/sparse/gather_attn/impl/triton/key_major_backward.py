"""Key-major sparse dK/dV for the grouped gather-attention schedule.

Query-major sparse gradients scatter one top-k-by-dimension tile per query and KV head
with FP32 atomics. Here the selections are inverted instead: each program owns a tile of
``TILE`` consecutive sparse-pool keys and walks the (query, key mask) pairs that selected any
key in the tile, accumulating dK and dV like a FlashAttention dK/dV pass over a sparse
query list. Every program exclusively owns its output rows, so the result is deterministic.
"""

import torch
import triton
import triton.language as tl

from attn_gym._backends.triton.tune import TritonTuner, tuning_key
from attn_gym._backends.triton.utils import launch_addressed, offset_strides, ptr_offset

from ..routing import query_map_offset_dtype
from .primitives import SELECTION_BLOCK, get_device_properties


@triton.jit
def _tile_map_keys(
    rows_ptr,
    counts_ptr,
    offsets_ptr,
    keys_ptr,
    entries,
    S,
    QUERY_BITS,
    TOPK: tl.constexpr,
    TILE: tl.constexpr,
    BLOCK: tl.constexpr,
):
    """Encode one query's selections as (key tile, query, key within tile) at its offset.

    ``offsets`` packs each batch row's selections query by query; queries with a zero count
    (dense tiles) write nothing, and the caller fills the unused tail with the sentinel.
    """
    row = tl.program_id(0).to(tl.int64)
    batch = row // S
    query_position = row % S
    count = tl.load(counts_ptr + row)
    offset = tl.load(offsets_ptr + row).to(tl.int64)
    for start in range(0, count, BLOCK):
        slots = start + tl.arange(0, BLOCK)
        valid = slots < count
        key = tl.load(rows_ptr + row * TOPK + slots, mask=valid, other=0).to(tl.int64)
        # Fields (key tile | query | key within tile); the query field is QUERY_BITS wide so
        # decoding needs only shifts.
        encoded = (
            ((key // TILE) << (QUERY_BITS + TILE.bit_length() - 1))
            | (query_position << (TILE.bit_length() - 1))
            | (key % TILE)
        )
        tl.store(
            keys_ptr + batch * entries + offset + slots,
            encoded.to(keys_ptr.dtype.element_ty),
            mask=valid,
        )


@triton.jit
def _tile_map_starts(
    sorted_keys_ptr,
    starts_ptr,
    N,
    TILE: tl.constexpr,
    SENTINEL: tl.constexpr,
    BLOCK: tl.constexpr,
):
    """Flag the sorted selections that start a pair.

    A pair is one query's selections within one key tile. Equal keys sort next to each
    other, so starting a pair at every repeated selection keeps each key once per pair mask.
    """
    batch = tl.program_id(1).to(tl.int64)
    entries = tl.program_id(0).to(tl.int64) * BLOCK + tl.arange(0, BLOCK)
    keys_ptr = sorted_keys_ptr + batch * N
    in_bounds = entries < N
    key = tl.load(keys_ptr + entries, mask=in_bounds, other=SENTINEL)
    previous = tl.load(keys_ptr + entries - 1, mask=in_bounds & (entries >= 1), other=0)
    repeated = (entries >= 1) & (key == previous)
    starts = (key != SENTINEL) & ((entries == 0) | (key // TILE != previous // TILE) | repeated)
    tl.store(starts_ptr + batch * N + entries, starts.to(tl.int32), mask=in_bounds)


@triton.jit
def _or_within_pairs(start_a, bits_a, start_b, bits_b):
    """Segmented OR: restart at every pair start."""
    return start_a | start_b, tl.where(start_b, bits_b, bits_a | bits_b)


@triton.jit
def _tile_map_pairs(
    sorted_keys_ptr,
    pair_ends_ptr,
    pair_queries_ptr,
    pair_masks_ptr,
    pair_tiles_ptr,
    N,
    QUERY_BITS,
    TILE: tl.constexpr,
    SENTINEL: tl.constexpr,
    BLOCK: tl.constexpr,
):
    """Write each pair's query, tile, and key mask.

    Masks are ORed within the block by a segmented scan; only pairs that cross a block
    boundary combine their parts with atomics (order-independent, so still deterministic).
    """
    batch = tl.program_id(1).to(tl.int64)
    entries = tl.program_id(0).to(tl.int64) * BLOCK + tl.arange(0, BLOCK)
    in_bounds = entries < N
    keys_ptr = sorted_keys_ptr + batch * N
    ends_ptr = pair_ends_ptr + batch * N
    key = tl.load(keys_ptr + entries, mask=in_bounds, other=SENTINEL)
    valid = in_bounds & (key != SENTINEL)
    # Inclusive pair counts over all batch rows: an entry belongs to pair count - 1 (rebased to
    # its row) and starts it if the count differs from its predecessor's.
    row_base = tl.load(pair_ends_ptr + batch * N - 1, mask=batch > 0, other=0)
    pair_end = tl.load(ends_ptr + entries, mask=in_bounds, other=0)
    previous_end = tl.load(ends_ptr + entries - 1, mask=in_bounds & (entries >= 1), other=0)
    next_in_bounds = entries + 1 < N
    next_end = tl.load(ends_ptr + entries + 1, mask=next_in_bounds, other=0)
    next_key = tl.load(keys_ptr + entries + 1, mask=next_in_bounds, other=SENTINEL)
    pair = batch * N + pair_end - row_base - 1
    starts = valid & (pair_end != previous_end)
    ends = valid & ((next_end != pair_end) | (next_key == SENTINEL) | ~next_in_bounds)

    query_tile = key >> (TILE.bit_length() - 1)
    tl.store(
        pair_queries_ptr + pair,
        query_tile & ((1 << QUERY_BITS) - 1),
        mask=starts,
    )
    tl.store(
        pair_tiles_ptr + pair,
        (query_tile >> QUERY_BITS).to(pair_tiles_ptr.dtype.element_ty),
        mask=starts,
    )
    bits = tl.where(
        valid,
        tl.full(key.shape, 1, pair_masks_ptr.dtype.element_ty) << (key % TILE).to(pair_masks_ptr.dtype.element_ty),
        0,
    )
    started_here, bits = tl.associative_scan((starts, bits), 0, _or_within_pairs)
    last = tl.arange(0, BLOCK) == BLOCK - 1
    tl.store(pair_masks_ptr + pair, bits, mask=ends & started_here)
    tl.atomic_or(pair_masks_ptr + pair, bits, mask=valid & ((ends & ~started_here) | (last & ~ends)))


# The largest input torch.cumsum's CUDA scan handles in one piece; see _flat_cumsum.
_SCAN_SLICE = 2**30


def _flat_cumsum(values: torch.Tensor, dtype: torch.dtype, dim: int = 0) -> torch.Tensor:
    """Inclusive prefix sum along ``dim``, with flat scans cut into ``_SCAN_SLICE`` slices.

    ``torch.cumsum`` scans flat when ``dim`` holds every element: a 1-D tensor, or one batch
    row. Past 2**30 elements it splits that CUDA scan, and the tail pieces read the element
    after the input's last: an illegal address when the input ends its mapping
    (pytorch/pytorch#208126). Slices stay on the unsplit path; each one after the first adds
    the total before it. Other shapes take torch's row-wise kernels, which do not split.
    """
    if values.numel() <= _SCAN_SLICE or values.numel() != values.shape[dim]:
        return torch.cumsum(values, dim=dim, dtype=dtype)
    flat = values.reshape(-1)
    result = torch.empty(flat.shape, device=flat.device, dtype=dtype)
    for start in range(0, flat.numel(), _SCAN_SLICE):
        piece = result[start : start + _SCAN_SLICE]
        torch.cumsum(flat[start : start + _SCAN_SLICE], dim=0, dtype=dtype, out=piece)
        if start:
            piece += result[start - 1]
    return result.view(values.shape)


def _build_sorted_tile_query_map(
    selected_rows: torch.Tensor,
    counts: torch.Tensor,
    sparse_seq_len: int,
    tile: int,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """Invert query-major selections into key-tile-major (query, key mask) pairs.

    ``selected_rows`` holds each query's compacted global pool rows (see
    ``resolve_selected_rows``), and ``counts`` [B, S] how many of each row to cover. Returns
    ``pair_queries`` and ``pair_masks``, both ``(batch, entries)`` with only the leading pairs
    used, and ``tile_offsets`` ``(batch, num_tiles + 1)``: tile ``t`` of batch ``b`` owns pairs
    ``tile_offsets[b, t]:tile_offsets[b, t + 1]``, ordered by query. Bit ``j`` of a pair's
    mask selects key ``t * tile + j``, and a key selected ``n`` times by one query appears in
    ``n`` pairs.

    Capacity is derived from the input shapes: building the map reads nothing back to the
    host, including during CUDA graph capture. For packed sort keys the capacity is padded
    to a nonzero multiple of 16. Unused slots carry a sentinel and sort after every tile.
    """
    # Pair masks hold one bit per key of a tile (int32 up to 32 keys, int64 for 64 keys),
    # and the sort keys pack the key's position in its tile into log2(tile) bits.
    assert tile <= 64 and tile & (tile - 1) == 0, tile
    batch, seq_len, topk = selected_rows.shape
    device = selected_rows.device
    # Triton specializes integer arguments that are 1 or divisible by 16; a nonzero multiple of
    # 16 keeps every shape on the same compiled map kernels.
    entries = max(1, triton.cdiv(seq_len * topk, 16)) * 16
    num_tiles = triton.cdiv(sparse_seq_len, tile)
    query_bits = max(1, (seq_len - 1).bit_length())
    offset_dtype = query_map_offset_dtype(seq_len, topk)
    # int64 as torch promotes: the map kernels stay on one offsets type.
    offsets = _flat_cumsum(counts, torch.int64, dim=1) - counts
    # int32 encoded keys halve the sort when they fit.
    narrow = (num_tiles * tile) << query_bits < 2**31 - 1
    sentinel = 2**31 - 1 if narrow else 2**63 - 1
    keys = torch.full((batch, entries), sentinel, device=device, dtype=torch.int32 if narrow else torch.int64)
    _tile_map_keys[(batch * seq_len,)](
        selected_rows,
        counts,
        offsets,
        keys,
        entries,
        seq_len,
        query_bits,
        TOPK=topk,
        TILE=tile,
        BLOCK=SELECTION_BLOCK,
    )
    grid = (triton.cdiv(entries, 1024), batch)
    sorted_keys = torch.sort(keys, dim=-1).values
    del keys
    starts = torch.empty((batch, entries), device=device, dtype=torch.int32)
    _tile_map_starts[grid](sorted_keys, starts, entries, TILE=tile, SENTINEL=sentinel, BLOCK=1024)
    # One flat scan: a batched last-dim cumsum takes a much slower row-wise kernel.
    pair_ends_dtype = torch.int32 if batch * seq_len * topk < 2**31 else torch.int64
    pair_ends = _flat_cumsum(starts.view(-1), pair_ends_dtype)
    del starts
    pair_queries = torch.empty((batch, entries), device=device, dtype=torch.int32)
    mask_dtype = torch.int64 if tile > 32 else torch.int32
    pair_masks = torch.zeros((batch, entries), device=device, dtype=mask_dtype)
    # Unused slots sort after every tile.
    pair_tiles = torch.full((batch, entries), num_tiles, device=device, dtype=torch.int32)
    _tile_map_pairs[grid](
        sorted_keys,
        pair_ends,
        pair_queries,
        pair_masks,
        pair_tiles,
        entries,
        query_bits,
        TILE=tile,
        SENTINEL=sentinel,
        BLOCK=1024,
    )
    boundaries = torch.arange(num_tiles + 1, device=device, dtype=torch.int32)
    tile_offsets = torch.searchsorted(pair_tiles, boundaries.expand(batch, -1).contiguous())
    return pair_queries, pair_masks, tile_offsets.to(offset_dtype)


@triton.jit
def _query_pair_starts(keys, slots, TILE: tl.constexpr):
    previous = tl.gather(keys, tl.maximum(slots - 1, 0), axis=0)
    valid = keys != 2**31 - 1
    new_tile = (slots == 0) | (keys // TILE != previous // TILE)
    return valid & (new_tile | (keys == previous)), new_tile


@triton.jit(do_not_specialize=["S", "NUM_TILES", "TOPK"])
def _query_tile_counts(
    rows_ptr,
    counts_ptr,
    total_ptr,
    sorted_rows_ptr,
    query_offsets_ptr,
    S,
    NUM_TILES,
    TOPK,
    TILE: tl.constexpr,
    BLOCK_K: tl.constexpr,
    HIST_BINS: tl.constexpr,
):
    """Sort within each live query, and count its pairs per key tile.

    The total is a device scalar. With no gather queries, even the temporary sort rows and
    histogram matrix remain untouched; later kernels only publish zero tile offsets.
    """
    # Widen before forming the runtime [batch, tile, query] strides.
    S = S.to(tl.int64)
    if tl.load(total_ptr) > 0:
        row = tl.program_id(0).to(tl.int64)
        batch, query = row // S, row % S
        count = tl.load(counts_ptr + row)
        histogram = tl.full((HIST_BINS,), 0, tl.int32)
        if count > 0:
            slots = tl.arange(0, BLOCK_K)
            row_offsets = ptr_offset((row, slots), (TOPK, 1))
            keys = tl.load(rows_ptr + row_offsets, mask=slots < count, other=2**31 - 1).to(tl.int32)
            keys = tl.sort(keys, descending=False)
            tl.store(sorted_rows_ptr + row_offsets, keys, mask=slots < TOPK)
            starts, _ = _query_pair_starts(keys, slots, TILE)
            histogram = tl.histogram(keys // TILE, HIST_BINS, mask=starts)
        tiles = tl.arange(0, HIST_BINS)
        offset = ptr_offset((batch, tiles, query), (NUM_TILES * S, S, 1))
        tl.store(query_offsets_ptr + offset, histogram, mask=tiles < NUM_TILES)


@triton.jit(do_not_specialize=["S"])
def _query_tile_prefix(
    query_offsets_ptr,
    total_ptr,
    tile_totals_ptr,
    S,
    USE_INT64_OFFSETS: tl.constexpr,
    BLOCK: tl.constexpr,
):
    """Exclusive query offsets within each key tile, ordered without a global sort."""
    if USE_INT64_OFFSETS:
        S = S.to(tl.int64)
    tile_row = tl.program_id(0).to(tl.int64)
    total = tl.full((), 0, query_offsets_ptr.dtype.element_ty)
    if tl.load(total_ptr) > 0:
        for start in range(0, S, BLOCK):
            queries = start + tl.arange(0, BLOCK)
            offsets = tile_row * S + queries
            counts = tl.load(query_offsets_ptr + offsets, mask=queries < S, other=0)
            prefix = tl.cumsum(counts)
            tl.store(query_offsets_ptr + offsets, total + prefix - counts, mask=queries < S)
            total += tl.sum(counts, axis=0)
    tl.store(tile_totals_ptr + tile_row, total)


@triton.jit(do_not_specialize=["NUM_TILES"])
def _query_tile_offsets(tile_totals_ptr, tile_offsets_ptr, NUM_TILES, BLOCK: tl.constexpr):
    batch = tl.program_id(0).to(tl.int64)
    tiles = tl.arange(0, BLOCK)
    totals = tl.load(tile_totals_ptr + batch * NUM_TILES + tiles, mask=tiles < NUM_TILES, other=0)
    prefix = tl.cumsum(totals)
    tl.store(tile_offsets_ptr + batch * (NUM_TILES + 1), 0)
    tl.store(
        tile_offsets_ptr + batch * (NUM_TILES + 1) + tiles + 1,
        prefix,
        mask=tiles < NUM_TILES,
    )


@triton.jit(do_not_specialize=["S", "NUM_TILES", "ENTRIES", "TOPK"])
def _query_tile_pairs(
    sorted_rows_ptr,
    counts_ptr,
    total_ptr,
    query_offsets_ptr,
    tile_offsets_ptr,
    pair_queries_ptr,
    pair_masks_ptr,
    S,
    NUM_TILES,
    ENTRIES,
    TOPK,
    TILE: tl.constexpr,
    BLOCK_K: tl.constexpr,
):
    """Scatter complete pair masks to disjoint, query-ordered positions; no atomics."""
    # Widen before forming the runtime [batch, tile, query] strides.
    S = S.to(tl.int64)
    if tl.load(total_ptr) > 0:
        row = tl.program_id(0).to(tl.int64)
        count = tl.load(counts_ptr + row)
        if count > 0:
            batch, query = row // S, row % S
            slots = tl.arange(0, BLOCK_K)
            keys = tl.load(
                sorted_rows_ptr + ptr_offset((row, slots), (TOPK, 1)),
                mask=slots < count,
                other=2**31 - 1,
            )
            starts, new_tile = _query_pair_starts(keys, slots, TILE)
            pair = tl.cumsum(starts.to(tl.int32))
            first_pair = tl.associative_scan(tl.where(new_tile, pair, 0), 0, _maximum)
            next_start = tl.gather(starts, tl.minimum(slots + 1, BLOCK_K - 1), axis=0)
            ends = (slots < count) & (next_start | (slots == count - 1))
            mask_uint: tl.constexpr = tl.uint64 if TILE > 32 else tl.uint32
            bits = tl.full((BLOCK_K,), 1, mask_uint) << (keys % TILE).to(mask_uint)
            _, bits = tl.associative_scan((starts, bits), 0, _or_within_pairs)
            tiles = keys // TILE
            tile_start = tl.load(
                tile_offsets_ptr + ptr_offset((batch, tiles), (NUM_TILES + 1, 1)),
                mask=ends,
                other=0,
            )
            query_start = tl.load(
                query_offsets_ptr + ptr_offset((batch, tiles, query), (NUM_TILES * S, S, 1)),
                mask=ends,
                other=0,
            )
            destination = ptr_offset((batch, tile_start.to(tl.int64) + query_start + pair - first_pair), (ENTRIES, 1))
            tl.store(pair_queries_ptr + destination, query, mask=ends)
            tl.store(pair_masks_ptr + destination, bits.to(pair_masks_ptr.dtype.element_ty), mask=ends)


@triton.jit
def _maximum(a, b):
    return tl.maximum(a, b)


def _build_prefix_tile_query_map(selected_rows, counts, sparse_seq_len, tile):
    """Invert bounded key-tile ranges using per-query sorts and per-tile prefix sums.

    Repeated keys start another pair, exactly as in the global-sort implementation. Prefix
    sums assign each query a disjoint destination range, preserving deterministic query order.
    Unlike sorting the full selection capacity, every substantial kernel can bypass its work
    using a device scalar when dense-span kernels already own all the selections.
    """
    batch, seq_len, topk = selected_rows.shape
    device = selected_rows.device
    num_tiles = triton.cdiv(sparse_seq_len, tile)
    entries = max(1, triton.cdiv(seq_len * topk, 16)) * 16
    offset_dtype = query_map_offset_dtype(seq_len, topk)
    total = counts.sum()
    sorted_rows = torch.empty(selected_rows.shape, device=device, dtype=torch.int32)
    query_offsets = torch.empty((batch, num_tiles, seq_len), device=device, dtype=offset_dtype)
    tile_totals = torch.empty((batch, num_tiles), device=device, dtype=offset_dtype)
    tile_offsets = torch.empty((batch, num_tiles + 1), device=device, dtype=offset_dtype)
    pair_queries = torch.empty((batch, entries), device=device, dtype=torch.int32)
    mask_dtype = torch.int64 if tile > 32 else torch.int32
    pair_masks = torch.empty((batch, entries), device=device, dtype=mask_dtype)
    block_k = triton.next_power_of_2(topk)
    bins = triton.next_power_of_2(num_tiles)
    _query_tile_counts[(batch * seq_len,)](
        selected_rows,
        counts,
        total,
        sorted_rows,
        query_offsets,
        seq_len,
        num_tiles,
        TOPK=topk,
        TILE=tile,
        BLOCK_K=block_k,
        HIST_BINS=bins,
        num_warps=4,
    )
    block = 1024
    launch_addressed(
        _query_tile_prefix[(batch * num_tiles,)],
        query_offsets,
        total,
        tile_totals,
        seq_len,
        int64_offsets=seq_len + block - 1 >= 2**31,
        BLOCK=block,
        num_warps=4,
    )
    _query_tile_offsets[(batch,)](tile_totals, tile_offsets, num_tiles, BLOCK=bins, num_warps=4)
    _query_tile_pairs[(batch * seq_len,)](
        sorted_rows,
        counts,
        total,
        query_offsets,
        tile_offsets,
        pair_queries,
        pair_masks,
        seq_len,
        num_tiles,
        entries,
        TOPK=topk,
        TILE=tile,
        BLOCK_K=block_k,
        num_warps=4,
    )
    return pair_queries, pair_masks, tile_offsets


def build_tile_query_map(
    selected_rows: torch.Tensor,
    counts: torch.Tensor,
    sparse_seq_len: int,
    tile: int,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """Build deterministic key-major pairs, avoiding a full-capacity sort for bounded pools."""
    assert tile <= 64 and tile & (tile - 1) == 0, tile
    topk = selected_rows.shape[-1]
    num_tiles = triton.cdiv(sparse_seq_len, tile)
    # Bound the histogram and ensure its matrix is no larger than the selection capacity.
    # Larger pools favor the global sort: with 32K keys and top-k 2051, the query-prefix
    # matrix and local sorts cost more than sorting the packed selections.
    if 0 < num_tiles <= min(topk, 256) and topk <= 4096:
        return _build_prefix_tile_query_map(selected_rows, counts, sparse_seq_len, tile)
    return _build_sorted_tile_query_map(selected_rows, counts, sparse_seq_len, tile)


@triton.jit(do_not_specialize=["S", "SPARSE_SEQ_LEN"])
def _gather_attn_bwd_dsparse_kv_grouped(
    query_rows,
    sparse_kv_ptr,
    sparse_v_ptr,
    grad_output_rows,
    lse_ptr,
    delta_ptr,
    pair_queries_ptr,
    pair_masks_ptr,
    tile_offsets_ptr,
    grad_sparse_kv_ptr,
    grad_sparse_v_ptr,
    SPARSE_KV_STRIDES,
    SPARSE_V_STRIDES,
    LSE_STRIDES,
    PAIR_STRIDES,
    TILE_OFFSETS_STRIDES,
    GRAD_SPARSE_KV_STRIDES,
    GRAD_SPARSE_V_STRIDES,
    H: tl.constexpr,
    KV_HEADS: tl.constexpr,
    V_IS_K: tl.constexpr,
    S,
    D: tl.constexpr,
    SPARSE_SEQ_LEN,
    SCALE: tl.constexpr,
    USE_INT64_OFFSETS: tl.constexpr,
    TILE: tl.constexpr,
    BLOCK_M: tl.constexpr,
    BLOCK_D: tl.constexpr,
    grad_dense_kv_ptr=None,
    grad_dense_v_ptr=None,
    GRAD_DENSE_STRIDES=None,
    ADD_DENSE: tl.constexpr = False,
    query_rope_rows=None,
    sparse_rope_ptr=None,
    grad_sparse_rope_ptr=None,
    SPARSE_ROPE_STRIDES=None,
    GRAD_SPARSE_ROPE_STRIDES=None,
    ROPE_DIM: tl.constexpr = 0,
):
    """Accumulate one key tile's dK and dV over the (query, head) rows that selected it.

    Rows enumerate (pair, query head of this KV head's group); their query and output-gradient
    rows are TMA-gathered from (batch * heads * seq_len, D) views. dK and dV are accumulated
    transposed, (D, TILE), so all four products run as head-dimension-major MMAs. With V_IS_K
    a single accumulator sums both key and value gradients into one dKV. With ROPE_DIM,
    separate key-only query and sparse RoPE operands join the scores and accumulate dK_rope.
    ADD_DENSE adds the dense tiles' FP32 contributions before rounding.
    """
    tl.static_assert(not ROPE_DIM or (KV_HEADS == 1 and V_IS_K))
    SPARSE_KV_STRIDES = offset_strides(SPARSE_KV_STRIDES, USE_INT64_OFFSETS)
    LSE_STRIDES = offset_strides(LSE_STRIDES, USE_INT64_OFFSETS)
    PAIR_STRIDES = offset_strides(PAIR_STRIDES, USE_INT64_OFFSETS)
    TILE_OFFSETS_STRIDES = offset_strides(TILE_OFFSETS_STRIDES, USE_INT64_OFFSETS)
    GRAD_SPARSE_KV_STRIDES = offset_strides(GRAD_SPARSE_KV_STRIDES, USE_INT64_OFFSETS)
    if not V_IS_K:
        SPARSE_V_STRIDES = offset_strides(SPARSE_V_STRIDES, USE_INT64_OFFSETS)
        GRAD_SPARSE_V_STRIDES = offset_strides(GRAD_SPARSE_V_STRIDES, USE_INT64_OFFSETS)
    if ROPE_DIM:
        SPARSE_ROPE_STRIDES = offset_strides(SPARSE_ROPE_STRIDES, USE_INT64_OFFSETS)
        GRAD_SPARSE_ROPE_STRIDES = offset_strides(GRAD_SPARSE_ROPE_STRIDES, USE_INT64_OFFSETS)

    tile = tl.program_id(0)
    kv_head = tl.program_id(1)
    batch = tl.program_id(2)
    if USE_INT64_OFFSETS:
        # Program ids are int32: widen them before they scale into keys, heads, and rows.
        tile = tile.to(tl.int64)
        kv_head = kv_head.to(tl.int64)
        batch = batch.to(tl.int64)
    GROUP: tl.constexpr = H // KV_HEADS

    offsets_n = tl.arange(0, TILE)
    keys = tile * TILE + offsets_n
    offsets_d = tl.arange(0, BLOCK_D)
    dimension_mask = offsets_d < D
    key_mask = (keys < SPARSE_SEQ_LEN)[:, None] & dimension_mask[None, :]
    key_offsets = (batch, kv_head, keys[:, None], offsets_d[None, :])
    sparse_keys = tl.load(sparse_kv_ptr + ptr_offset(key_offsets, SPARSE_KV_STRIDES), mask=key_mask, other=0.0)
    if V_IS_K:
        sparse_v = sparse_keys
    else:
        sparse_v = tl.load(sparse_v_ptr + ptr_offset(key_offsets, SPARSE_V_STRIDES), mask=key_mask, other=0.0)
    if ROPE_DIM:
        offsets_rope = tl.arange(0, ROPE_DIM)
        sparse_rope = tl.load(
            sparse_rope_ptr + ptr_offset((batch, 0, keys[:, None], offsets_rope[None, :]), SPARSE_ROPE_STRIDES),
            mask=(keys < SPARSE_SEQ_LEN)[:, None],
            other=0.0,
        )
        grad_rope = tl.zeros((ROPE_DIM, TILE), tl.float32)

    pair_start = tl.load(tile_offsets_ptr + ptr_offset((batch, tile), TILE_OFFSETS_STRIDES))
    pair_end = tl.load(tile_offsets_ptr + ptr_offset((batch, tile + 1), TILE_OFFSETS_STRIDES))
    if USE_INT64_OFFSETS:
        pair_start = pair_start.to(tl.int64)
        pair_end = pair_end.to(tl.int64)
    row_end = pair_end * GROUP
    grad_key = tl.zeros((BLOCK_D, TILE), tl.float32)
    if not V_IS_K:
        grad_value = tl.zeros((BLOCK_D, TILE), tl.float32)
    LOG2E: tl.constexpr = 1.4426950408889634
    SCALE_LOG2: tl.constexpr = SCALE * LOG2E
    offsets_m = tl.arange(0, BLOCK_M)
    shift_n = offsets_n.to(tl.uint64) if TILE > 32 else offsets_n
    for row_start in tl.range(pair_start * GROUP, row_end, BLOCK_M):
        rows = row_start + offsets_m
        row_mask = rows < row_end
        pair = rows // GROUP
        head = kv_head * GROUP + rows % GROUP
        pair_offsets = ptr_offset((batch, pair), PAIR_STRIDES)
        query_position = tl.load(pair_queries_ptr + pair_offsets, mask=row_mask, other=0)
        key_bits = tl.load(pair_masks_ptr + pair_offsets, mask=row_mask, other=0)
        if TILE > 32:
            key_bits = key_bits.to(tl.uint64)
        selected = ((key_bits[:, None] >> shift_n[None, :]) & 1) != 0

        flat_rows = (batch * H + head) * S + query_position
        # Masked rows gather past the last row, which TMA zero-fills.
        gather_rows = tl.where(row_mask, flat_rows.to(tl.int32), 2**31 - 1)
        query = query_rows.gather(gather_rows, 0)
        grad_output = grad_output_rows.gather(gather_rows, 0)
        statistic_offsets = ptr_offset((batch, head, query_position), LSE_STRIDES)
        lse_log2 = tl.load(lse_ptr + statistic_offsets, mask=row_mask, other=0.0) * LOG2E
        delta = tl.load(delta_ptr + statistic_offsets, mask=row_mask, other=0.0)

        scores = tl.dot(query, tl.trans(sparse_keys))
        if ROPE_DIM:
            query_rope = query_rope_rows.gather(gather_rows, 0)
            scores = tl.dot(query_rope, tl.trans(sparse_rope), acc=scores)
        scores *= SCALE_LOG2
        probabilities = tl.where(selected, tl.math.exp2(scores - lse_log2[:, None]), 0.0)
        grad_probabilities = tl.dot(grad_output, tl.trans(sparse_v))
        # Mask unselected keys too: a NaN value or a nonfinite delta must not reach them.
        grad_scores = tl.where(selected, probabilities * (grad_probabilities - delta[:, None]), 0.0)
        if V_IS_K:
            grad_key = tl.dot(tl.trans(grad_output), probabilities.to(grad_output.dtype), acc=grad_key)
            grad_key = tl.dot(tl.trans(query), (grad_scores * SCALE).to(query.dtype), acc=grad_key)
        else:
            grad_value = tl.dot(tl.trans(grad_output), probabilities.to(grad_output.dtype), acc=grad_value)
            grad_key = tl.dot(tl.trans(query), grad_scores.to(query.dtype), acc=grad_key)
        if ROPE_DIM:
            grad_rope = tl.dot(tl.trans(query_rope), grad_scores.to(query_rope.dtype), acc=grad_rope)

    store_mask = dimension_mask[:, None] & (keys < SPARSE_SEQ_LEN)[None, :]
    store_offsets = (batch, kv_head, keys[None, :], offsets_d[:, None])
    if not V_IS_K:
        grad_key *= SCALE
    if ADD_DENSE:
        GRAD_DENSE_STRIDES = offset_strides(GRAD_DENSE_STRIDES, USE_INT64_OFFSETS)
        dense_offsets = ptr_offset(store_offsets, GRAD_DENSE_STRIDES)
        grad_key += tl.load(grad_dense_kv_ptr + dense_offsets, mask=store_mask, other=0.0)
        if not V_IS_K:
            grad_value += tl.load(grad_dense_v_ptr + dense_offsets, mask=store_mask, other=0.0)
    tl.store(
        grad_sparse_kv_ptr + ptr_offset(store_offsets, GRAD_SPARSE_KV_STRIDES),
        grad_key,
        mask=store_mask,
    )
    if not V_IS_K:
        tl.store(
            grad_sparse_v_ptr + ptr_offset(store_offsets, GRAD_SPARSE_V_STRIDES),
            grad_value,
            mask=store_mask,
        )
    if ROPE_DIM:
        tl.store(
            grad_sparse_rope_ptr
            + ptr_offset((batch, 0, keys[None, :], offsets_rope[:, None]), GRAD_SPARSE_ROPE_STRIDES),
            grad_rope * SCALE,
            mask=(keys < SPARSE_SEQ_LEN)[None, :],
        )


def _prune_key_major_configs(configs, args):
    """Put the low-spill default first for each head dimension and fit device SMEM."""
    head_dim = args["D"]
    tile = args["TILE"]
    sparse_kv = args.get("sparse_kv_ptr")
    shared_budget = (
        get_device_properties(sparse_kv.device).shared_memory_per_block_optin if sparse_kv is not None else 0
    )
    if head_dim > 256:
        return [c for c in configs if c.kwargs["BLOCK_M"] == 64 and c.num_warps == 4 and c.num_stages == 1]
    if head_dim > 128:
        max_bm = 128 if shared_budget >= 163840 else 64
        return [c for c in configs if c.num_stages == 1 and c.kwargs["BLOCK_M"] <= max_bm]
    allow_stages2 = tile <= 32 and shared_budget >= 232000
    ordered = [c for c in configs if c.num_stages == 1 or allow_stages2]
    # For D <= 128, BLOCK_M=128 num_warps=4 num_stages=1 is the strongest pinned default on SM90+.
    ordered.sort(key=lambda c: (c.kwargs["BLOCK_M"] != 128, c.num_stages != 1, c.num_warps != 4))
    return ordered


_key_major_base_key = tuning_key("sparse_kv_ptr", "H", "KV_HEADS", "V_IS_K", "D", "TILE")


def _key_major_tuning_key(args):
    sparse_kv = args["sparse_kv_ptr"]
    shared_budget = get_device_properties(sparse_kv.device).shared_memory_per_block_optin
    return (*_key_major_base_key(args), args.get("ROPE_DIM", 0), shared_budget)


BWD_DSPARSE_KV_GROUPED = TritonTuner(
    _gather_attn_bwd_dsparse_kv_grouped,
    [
        triton.Config({"BLOCK_M": block_m}, num_warps=num_warps, num_stages=num_stages)
        for block_m, num_warps, num_stages in (
            (64, 4, 1),
            (128, 4, 1),
            (128, 8, 2),
            (128, 8, 1),
            (64, 8, 1),
        )
    ],
    key=_key_major_tuning_key,
    prune=_prune_key_major_configs,
)
