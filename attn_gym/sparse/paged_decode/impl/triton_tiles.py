"""Query tiles that share K/V loads across consecutive rows of packed prefill requests.

One program serves a tile of consecutive packed rows and one KV head. It serves the rows of the
tile's first request and walks that request's logical entries ``0..p_last`` in ``BLOCK_N``
chunks, loading each K/V chunk once for all its rows. A tile row sees every entry up to its
position ``p`` (and below the logical capacity) that lies at or after a per-row start, or in a
block of its bitmap. A pre-pass checks each tile row's selection and writes that start:

- **Zero (dense rows):** the selection holds every block before the aligned window exactly
  once (vacuously when there is none), so the row sees its whole causal prefix.
- **The aligned window start (sparse rows):** the selection holds each of its blocks before
  the window at most once; the pre-pass writes those blocks as a bitmap.
- **Negative (per-row rows):** a block before the window is selected twice, or the row has
  more blocks before its window than the bitmap holds. A tile cannot repeat an entry.

Nothing is assumed about the indices: padding, ids at or after the window, and duplicates
of such ids are ignored exactly as per-row programs ignore them. A sparse row's tile work grows
with its position while a per-row program reads only its selected entries, so tiles serve only
rows before ``tile_position_limit``; see ``tile_row``. The launch returns per-row flags, and
per-row programs serve every row a tile did not: rows of short or later requests, rows at or
after the limit, rows with a negative start, and every row of a tile whose accumulator became
nonfinite (a masked nonfinite value poisons rows that cannot see it). Chunk boundaries are
fixed multiples of ``BLOCK_N`` from entry zero, and a chunk that a row cannot see leaves its
softmax state unchanged, so a tile row's result does not depend on which rows share its tile,
unless a nonfinite value reroutes the tile. Split launches do not use tiles.
"""

from __future__ import annotations

import functools

import torch
import triton
import triton.language as tl
from torch import Tensor
from triton.language.extra import libdevice

from attn_gym._backends.triton.utils import (
    _document_ids,
    launch_addressed,
    offset_strides,
    ptr_offset,
)

from ._triton_common import finish_attention, natural_lse, selection_budget, window_start

# Requests with at most this many queries (decode, speculative suffixes) keep per-row programs
# with split selection: a tile would leave most of its rows idle (PR #979, GB300).
SHORT_QUERIES = 4
# Sparse tile rows visit every entry before their position under a bitmap mask, while per-row
# programs read only their topk * index_block_size selected entries. On GB300 QSA prefill
# (512 x 4 selected entries), limits of 2048-8192 positions measured best at 8192 for 2 x 4096
# prompts and within 2% of the best (6144) for an 8192-token prompt (PR #979).
_TILE_POSITION_FACTOR = 4
# Each tile row's bitmap covers the blocks below the tile limit; 8192 blocks bound the
# workspace at 1 KiB per row (QSA's 512-block budget needs 2048). Each row's start is one more
# int32 word in front of its bitmap.
_MAX_BITMAP_BLOCKS = 8192
_BITMAP_BLOCK_K = 128
# 128 lanes x 64 entries on 8 warps with 2 stages measured fastest on GB300 QSA prefill
# (head dim 256) among 64/128 lanes, 32/64/128 entries, 4/8 warps and 1-3 stages (PR #979).
_BLOCK_M = 128
_BLOCK_N = 64
_NUM_WARPS = 8
_NUM_STAGES = 2
_INT32_MAX = 2**31 - 1
# The pre-pass classifies each block id, so tiles need enough K/V work per id. On GB300 the
# pre-pass cost more than it saved at 256 one-token blocks (2 x 1024, D128); 256 four-token
# blocks won at D256. Keep per-row attention for token or small selections.
_MIN_SPARSE_ENTRIES = 1024


@triton.jit
def tile_row(query_count, position, tile_limit, SHORT_QUERIES: tl.constexpr):
    """Whether a query tile, rather than a per-row program, may serve a row."""
    return (query_count > SHORT_QUERIES) & (position < tile_limit)


def tile_position_limit(topk: int, index_block_size: int) -> int:
    """Return the first position whose rows use per-row programs instead of tiles."""
    blocks = min(_TILE_POSITION_FACTOR * max(topk, 1), _MAX_BITMAP_BLOCKS)
    return min(blocks * index_block_size, _INT32_MAX)


@triton.jit
def _bitwise_or(a, b):
    return a | b


@triton.jit(do_not_specialize=["num_sequences", "stride_indices", "num_words", "topk", "tile_limit"])
def _selection_bitmap_kernel(
    Indices,
    TopkLength,
    CuQ,
    SeqUsed,
    Bitmap,
    num_sequences,
    stride_indices,
    num_words,
    topk,
    tile_limit,
    INDEX_BLOCK: tl.constexpr,
    WINDOW: tl.constexpr,
    HAS_TOPK_LENGTH: tl.constexpr,
    SHORT_QUERIES: tl.constexpr,
    BLOCK_K: tl.constexpr,
    BLOCK_W: tl.constexpr,
    USE_INT64_OFFSETS: tl.constexpr,
):
    """Write each tile row's start word and the bitmap words it needs; see the module doc.

    Other rows, and the words past a row's blocks before its window, stay unwritten; the tile
    reads neither.
    """
    row = tl.program_id(0)
    sequence = _document_ids(CuQ, row, num_sequences, USE_INT64_OFFSETS)
    if sequence >= num_sequences:
        return
    query_end = tl.load(CuQ + sequence + 1)
    position = tl.load(SeqUsed + sequence) - (query_end - row)
    query_count = query_end - tl.load(CuQ + sequence)
    if not tile_row(query_count, position, tile_limit, SHORT_QUERIES):
        return
    budget = selection_budget(TopkLength + row, topk, True, HAS_TOPK_LENGTH)
    # Per-row programs take blocks 0..old_blocks - 1 from the selection and the aligned
    # window from the rest; negative positions have none of either.
    old_blocks = window_start(position, WINDOW) // INDEX_BLOCK
    start_row = Bitmap + row.to(tl.int64) * (num_words + 1)
    if old_blocks > num_words * 32:
        tl.store(start_row, -1)
        return
    written = tl.cdiv(old_blocks, 32)
    indices_row = Indices + row.to(tl.int64) * stride_indices
    selections = 0
    distinct = 0
    for first_word in range(0, written, BLOCK_W):
        words = first_word + tl.arange(0, BLOCK_W)
        group_end = tl.minimum(old_blocks, (first_word + BLOCK_W) * 32)
        bits = tl.zeros((BLOCK_W,), tl.int32)
        for first_column in range(0, budget, BLOCK_K):
            columns = first_column + tl.arange(0, BLOCK_K)
            block = tl.load(indices_row + columns, mask=columns < budget, other=-1)
            # Each block id lies in one word group, so per-group counts sum to the total.
            in_group = (block >= first_word * 32) & (block < group_end)
            selections += tl.sum(in_group.to(tl.int32), 0)
            hit = in_group[:, None] & (block[:, None] // 32 == words[None, :])
            bit = tl.where(hit, tl.full((1, 1), 1, tl.int32) << (block[:, None] % 32), 0)
            bits |= tl.reduce(bit, 0, _bitwise_or)
        distinct += tl.sum(libdevice.popc(bits), 0)
        tl.store(start_row + 1 + words, bits, mask=words < written)
    start = tl.where(distinct == old_blocks, 0, old_blocks * INDEX_BLOCK)
    tl.store(start_row, tl.where(selections == distinct, start, -1))


@triton.jit
def _attend_entries(
    q,
    k_head,
    v_head,
    k_strides,
    v_strides,
    table_row,
    bitmap_rows,
    positions,
    window_start,
    num_entries,
    num_pages,
    qk_scale,
    INDEX_BLOCK: tl.constexpr,
    PAGE_SIZE: tl.constexpr,
    HEAD_DIM_V: tl.constexpr,
    BLOCK_N: tl.constexpr,
):
    """Attend entries ``0..num_entries - 1`` for every lane that sees them.

    Lanes see entries up to their position that lie at or after their window start or in a
    selected block. Masked probabilities are exactly zero, but zero times a nonfinite value is
    NaN, so a nonfinite value poisons lanes that cannot see it; the caller detects that.
    """
    BLOCK_M: tl.constexpr = q.shape[0]
    columns = tl.arange(0, BLOCK_N)
    dims = tl.arange(0, q.shape[1])
    dims_v = tl.arange(0, HEAD_DIM_V)
    m_i = tl.full((BLOCK_M,), float("-inf"), tl.float32)
    l_i = tl.zeros((BLOCK_M,), tl.float32)
    acc = tl.zeros((BLOCK_M, HEAD_DIM_V), tl.float32)
    for start in range(0, num_entries, BLOCK_N):
        entry = start + columns
        valid = entry < num_entries
        page = tl.load(table_row + entry // PAGE_SIZE, mask=valid, other=0)
        # Unselected blocks may hold unmapped page ids; never dereference ids outside the pool.
        loadable = valid & (page >= 0) & (page < num_pages)
        page = page.to(tl.int64)
        offset = entry % PAGE_SIZE
        k = tl.load(
            k_head + ptr_offset((page[:, None], offset[:, None]), k_strides) + dims[None, :],
            mask=loadable[:, None],
            other=0.0,
        )
        v = tl.load(
            v_head + ptr_offset((page[:, None], offset[:, None]), v_strides) + dims_v[None, :],
            mask=loadable[:, None],
            other=0.0,
        )
        scores = tl.dot(q, tl.trans(k)) * qk_scale
        visible = valid[None, :] & (entry[None, :] <= positions[:, None])
        # Bitmap words are read only below a row's start, which the pre-pass wrote.
        outside_window = entry[None, :] < window_start[:, None]
        if (32 * INDEX_BLOCK) % BLOCK_N == 0:
            # The chunk lies within one 32-block word of each row's bitmap.
            word = tl.load(bitmap_rows + start // (32 * INDEX_BLOCK), mask=start < window_start, other=0)
            bit = (entry // INDEX_BLOCK) % 32
            selected = ((word[:, None] >> bit[None, :]) & 1) != 0
        else:
            word = tl.load(
                bitmap_rows[:, None] + (entry // (32 * INDEX_BLOCK))[None, :],
                mask=outside_window & visible,
                other=0,
            )
            selected = ((word >> ((entry // INDEX_BLOCK) % 32)[None, :]) & 1) != 0
        visible &= ~outside_window | selected
        scores = tl.where(visible, scores, float("-inf"))
        m_chunk = tl.max(scores, axis=1)
        # A common scale cancels in acc / l_i. In exact arithmetic, eight base-2 logit units
        # of slack bound the weights by 256 before the BF16 value dot.
        grow = m_chunk > m_i + 8.0
        if tl.max(grow.to(tl.int32), 0) > 0:
            alpha = tl.where(grow, tl.math.exp2(m_i - m_chunk), 1.0)
            acc = acc * alpha[:, None]
            l_i = l_i * alpha
            m_i = tl.where(grow, m_chunk, m_i)
        # A row with no visible entry yet keeps m = -inf; subtract zero to avoid NaN.
        m_safe = tl.where(m_i == float("-inf"), 0.0, m_i)
        p = tl.math.exp2(scores - m_safe[:, None])
        l_i += tl.sum(p, axis=1)
        acc = tl.dot(p.to(v.dtype), v, acc=acc)
    return acc, m_i, l_i


@triton.jit(
    do_not_specialize=[
        "num_rows",
        "num_sequences",
        "stride_table",
        "table_width",
        "num_pages",
        "num_words",
        "tile_limit",
    ]
)
def _query_tile_kernel(
    Q,
    K,
    V,
    BlockTable,
    CuQ,
    SeqUsed,
    Bitmap,
    Sink,
    Out,
    Lse,
    Handled,
    num_rows,
    num_sequences,
    stride_q_row,
    stride_q_head,
    stride_k_page,
    stride_k_token,
    stride_k_head,
    stride_v_page,
    stride_v_token,
    stride_v_head,
    stride_table,
    table_width,
    num_pages,
    stride_out_row,
    stride_out_head,
    num_words,
    qk_scale,
    tile_limit,
    INDEX_BLOCK: tl.constexpr,
    PAGE_SIZE: tl.constexpr,
    HAS_SINK: tl.constexpr,
    RETURN_LSE: tl.constexpr,
    GROUP: tl.constexpr,
    HEAD_DIM: tl.constexpr,
    HEAD_DIM_V: tl.constexpr,
    NUM_HEADS: tl.constexpr,
    KV_HEADS: tl.constexpr,
    SHORT_QUERIES: tl.constexpr,
    BLOCK_M: tl.constexpr,
    BLOCK_N: tl.constexpr,
    USE_INT64_OFFSETS: tl.constexpr,
):
    QUERY_ROWS: tl.constexpr = BLOCK_M // GROUP
    # Later tiles hold longer rows; start them first so short tiles fill the tail.
    tile = tl.num_programs(0) - 1 - tl.program_id(0)
    if USE_INT64_OFFSETS:
        tile = tile.to(tl.int64)
        table_width = table_width.to(tl.int64)
    first_row = tile * QUERY_ROWS
    kv_head = tl.program_id(1)
    if USE_INT64_OFFSETS:
        kv_head = kv_head.to(tl.int64)
    lanes = tl.arange(0, BLOCK_M)
    lane_rows = first_row + lanes // GROUP
    lane_mask = (lanes < QUERY_ROWS * GROUP) & (lane_rows < num_rows)
    rows_offset = lane_rows.to(tl.int64)
    # Q, output and LSE offsets are prologue/epilogue work, so they stay int64.
    heads = (kv_head * GROUP + lanes % GROUP).to(tl.int64)

    # A tile serves only its first row's request; per-row programs serve the tile's rows of
    # later requests. Looping over every request in the tile spilled registers and measured
    # 1.2x slower on 2 x 4096 prompts.
    sequence = _document_ids(CuQ, first_row, num_sequences, USE_INT64_OFFSETS)
    has_sequence = sequence < num_sequences
    query_start = tl.load(CuQ + sequence, mask=has_sequence, other=0)
    query_end = tl.load(CuQ + sequence + 1, mask=has_sequence, other=0)
    num_keys = tl.load(SeqUsed + sequence, mask=has_sequence, other=0)
    # Clamp other requests' rows before subtracting so their positions cannot overflow.
    positions = num_keys - tl.maximum(query_end - lane_rows, 1)
    owned = (
        lane_mask
        & has_sequence
        & (lane_rows < query_end)
        & tile_row(query_end - query_start, positions, tile_limit, SHORT_QUERIES)
    )
    handled = tl.zeros((BLOCK_M,), tl.int1)
    bitmap_rows = Bitmap + rows_offset * (num_words + 1)
    window_start = tl.load(bitmap_rows, mask=owned, other=-1)
    owned &= window_start >= 0
    if tl.max(owned.to(tl.int32), 0) > 0:
        # Lanes outside this request's tile rows see no entries and store nothing.
        positions = tl.where(owned, positions, -1)
        num_entries = tl.minimum(tl.max(positions, 0) + 1, table_width * PAGE_SIZE)
        dims = tl.arange(0, HEAD_DIM)
        dims_v = tl.arange(0, HEAD_DIM_V)
        q = tl.load(
            Q + rows_offset[:, None] * stride_q_row + heads[:, None] * stride_q_head + dims[None, :],
            mask=owned[:, None],
            other=0.0,
        )
        acc, m_i, l_i = _attend_entries(
            q,
            K + kv_head.to(tl.int64) * stride_k_head,
            V + kv_head.to(tl.int64) * stride_v_head,
            offset_strides((stride_k_page, stride_k_token), USE_INT64_OFFSETS),
            offset_strides((stride_v_page, stride_v_token), USE_INT64_OFFSETS),
            BlockTable + sequence.to(tl.int64) * stride_table,
            bitmap_rows + 1,
            positions,
            window_start,
            num_entries,
            num_pages,
            qk_scale,
            INDEX_BLOCK,
            PAGE_SIZE,
            HEAD_DIM_V,
            BLOCK_N,
        )
        # Nonfinite values are rare, and a masked one poisons lanes that cannot see it, so
        # per-row programs redo every row of such a tile exactly.
        nonfinite = owned[:, None] & ~(tl.abs(acc) < float("inf"))
        if tl.max(tl.max(nonfinite.to(tl.int32), axis=1), axis=0) == 0:
            handled = owned
            out, m_i, l_i = finish_attention(acc, m_i, l_i, Sink + heads, owned, HAS_SINK)
            tl.store(
                Out + rows_offset[:, None] * stride_out_row + heads[:, None] * stride_out_head + dims_v[None, :],
                out.to(Out.dtype.element_ty),
                mask=owned[:, None],
            )
            if RETURN_LSE:
                lse = natural_lse(m_i, l_i)
                tl.store(Lse + rows_offset * NUM_HEADS + heads, lse, mask=owned)
    # Every row of this program's tile gets its flag for this KV head, served or not.
    tl.store(
        Handled + rows_offset * KV_HEADS + kv_head,
        handled.to(tl.int8),
        mask=lane_mask & (lanes % GROUP == 0),
    )


@functools.cache
def _device_supports_tiles(device_index: int, smem: int) -> bool:
    # Keep the ordinary schedule outside the SM100 family, where these tiles were not tuned.
    props = torch.cuda.get_device_properties(device_index)
    return props.major == 10 and smem <= props.shared_memory_per_block_optin


def supported(
    query: Tensor,
    value_cache: Tensor,
    block_table: Tensor,
    shared_window: bool,
    indices: Tensor,
    index_block_size: int,
) -> bool:
    """Whether to launch query tiles before the per-row programs, from static shapes only.

    Tiles cover the window and the selected blocks in one pass over the prefix only when the
    window shares the sparse source, and need enough selected entries (``_MIN_SPARSE_ENTRIES``).
    Two launches are worthwhile for prefill-heavy batches, not short or lightly filled mixed
    steps: on GB300, 64 decodes + 8 x 210 prompts in 128 request
    slots favored per-row programs, and the same layout with 1000-token prompts favored tiles.
    Fill uses request capacity, never device-resident counts. The tile must hold at least one
    row's query heads, and its Q plus two K/V stages must fit in shared memory. Padded
    per-request counts and entries per bitmap word must fit in int32. Value accumulators
    must fit in tensor memory on Blackwell. Tiles round attention weights to BF16 for the
    value dot, as tuned.
    """
    # The selection bitmap stores one list per row, not one per KV head.
    if indices.ndim != 2:
        return False
    topk = indices.shape[-1]
    num_rows, num_heads, head_dim = query.shape
    _, page_size, kv_heads, head_dim_v = value_cache.shape
    num_sequences, table_width = block_table.shape
    smem = query.element_size() * (_BLOCK_M * head_dim + _NUM_STAGES * _BLOCK_N * (head_dim + head_dim_v))
    return (
        shared_window
        and query.dtype == torch.bfloat16
        and index_block_size > 1
        and topk * index_block_size >= _MIN_SPARSE_ENTRIES
        and num_rows >= 16 * num_sequences
        and SHORT_QUERIES < num_rows
        and table_width * page_size <= 2**31 - _BLOCK_N
        and topk <= 2**31 - _BITMAP_BLOCK_K
        and 32 * index_block_size <= _INT32_MAX
        and max(head_dim, head_dim_v) <= 256
        and num_heads // kv_heads <= _BLOCK_M
        and _device_supports_tiles(query.device.index, smem)
    )


def _selection_bitmap(
    indices: Tensor,
    cu_seqlens_q: Tensor,
    seqused_k: Tensor,
    topk_length: Tensor | None,
    num_words: int,
    tile_limit: int,
    index_block_size: int,
    window_size: int,
) -> Tensor:
    """Return ``[rows, 1 + num_words]`` int32 start words and bitmaps, written for tile rows."""
    num_rows, topk = indices.shape[0], indices.shape[-1]
    # TODO: Revisit a trusted-indexer flag only if skipping this check matters in end-to-end
    # serving.
    bitmap = torch.empty(num_rows, 1 + num_words, dtype=torch.int32, device=indices.device)
    launch_addressed(
        _selection_bitmap_kernel[(num_rows,)],
        indices,
        topk_length if topk_length is not None else indices,
        cu_seqlens_q,
        seqused_k,
        bitmap,
        seqused_k.shape[0],
        indices.stride(0),
        num_words,
        topk,
        tile_limit,
        INDEX_BLOCK=index_block_size,
        WINDOW=window_size,
        HAS_TOPK_LENGTH=topk_length is not None,
        SHORT_QUERIES=SHORT_QUERIES,
        BLOCK_K=_BITMAP_BLOCK_K,
        BLOCK_W=32,
        num_warps=4,
    )
    return bitmap


def launch(
    query: Tensor,
    key_cache: Tensor,
    value_cache: Tensor,
    block_table: Tensor,
    indices: Tensor,
    cu_seqlens_q: Tensor,
    seqused_k: Tensor,
    topk_length: Tensor | None,
    sink_arg: Tensor,
    out: Tensor,
    lse_arg: Tensor,
    *,
    index_block_size: int,
    window_size: int,
    scale: float,
    has_sink: bool,
    return_lse: bool,
) -> Tensor:
    """Attend the rows that ``tile_row`` assigns to tiles.

    Returns int8 flags ``[rows, kv_heads]``, written for every row: one where the tile wrote
    the row's output (and LSE) for that KV head. Per-row programs must serve the other rows,
    including tile rows whose pass met a nonfinite value.
    """
    num_rows, num_heads, head_dim = query.shape
    kv_heads = key_cache.shape[2]
    group = num_heads // kv_heads
    query_rows = _BLOCK_M // group
    page_size = key_cache.shape[1]
    tile_limit = tile_position_limit(indices.shape[-1], index_block_size)
    # Tile rows sit below tile_limit and read entries below the capacity, so their bitmaps
    # cover the blocks below both; rows with more blocks before their window use per-row
    # programs.
    capacity = block_table.shape[1] * page_size
    num_words = triton.cdiv(triton.cdiv(min(tile_limit, capacity), index_block_size), 32)
    bitmap = _selection_bitmap(
        indices,
        cu_seqlens_q,
        seqused_k,
        topk_length,
        num_words,
        tile_limit,
        index_block_size,
        window_size,
    )
    handled = torch.empty(num_rows, kv_heads, dtype=torch.int8, device=query.device)
    launch_addressed(
        _query_tile_kernel[(triton.cdiv(num_rows, query_rows), kv_heads)],
        query,
        key_cache,
        value_cache,
        block_table,
        cu_seqlens_q,
        seqused_k,
        bitmap,
        sink_arg,
        out,
        lse_arg,
        handled,
        num_rows,
        seqused_k.shape[0],
        *query.stride()[:2],
        *key_cache.stride()[:3],
        *value_cache.stride()[:3],
        block_table.stride(0),
        block_table.shape[1],
        min(key_cache.shape[0], value_cache.shape[0]),
        *out.stride()[:2],
        num_words,
        scale * 1.4426950408889634,
        tile_limit,
        INDEX_BLOCK=index_block_size,
        PAGE_SIZE=page_size,
        HAS_SINK=has_sink,
        RETURN_LSE=return_lse,
        GROUP=group,
        HEAD_DIM=head_dim,
        HEAD_DIM_V=value_cache.shape[-1],
        NUM_HEADS=num_heads,
        KV_HEADS=kv_heads,
        SHORT_QUERIES=SHORT_QUERIES,
        BLOCK_M=_BLOCK_M,
        BLOCK_N=_BLOCK_N,
        num_warps=_NUM_WARPS,
        num_stages=_NUM_STAGES,
    )
    return handled
