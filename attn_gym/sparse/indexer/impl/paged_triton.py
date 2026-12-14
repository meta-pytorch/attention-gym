"""Paged scoring parallel across candidates, followed by exact radix selection.

Triton covers general layouts on SM80+. The SM100-family route can use a Warpdrive
scorer for decode inputs with TMA-addressable queries and keys. Both scorers write the
same bounded FP32 slab; the selector returns sequence-local IDs without a dense KV pool.
"""

import torch
import triton
import triton.language as tl

from attn_gym._backends.arch import SM100_KERNELS_REQUIREMENT, runs_sm100_kernels
from attn_gym._backends.triton.utils import (
    _document_ids,
    can_use_tma,
    launch_addressed,
    offset_strides,
    ptr_offset,
)


@triton.jit
def paged_candidate_bounds(
    CuQ,
    Lengths,
    Positions,
    row,
    sequences,
    RATIO: tl.constexpr,
    EXPLICIT: tl.constexpr,
    USE_INT64_OFFSETS: tl.constexpr,
    Bounds=None,
    CAUSAL: tl.constexpr = True,
    TILE_AXIS: tl.constexpr = 1,
):
    """Find the query's sequence and completed prefix; optionally record it for selection."""
    sequence = _document_ids(CuQ, row, sequences, USE_INT64_OFFSETS)
    if USE_INT64_OFFSETS:
        sequence = sequence.to(tl.int64)
    active = sequence < sequences
    length = tl.load(Lengths + sequence, active, 0)
    visible = length // RATIO
    if CAUSAL:
        if EXPLICIT:
            # Clamp before adding one, even for an explicit INT32_MAX position.
            position = tl.minimum(tl.load(Positions + row), length - 1)
        else:
            end = tl.load(CuQ + sequence + 1, active, 0)
            position = length - end + row
        visible = tl.minimum(tl.maximum((position + 1) // RATIO, 0), visible)
    visible = tl.where(active, visible, 0)
    if Bounds is not None:  # noqa: SIM102 — discard None pointer arithmetic at compile time
        if tl.program_id(TILE_AXIS) == 0:
            tl.store(Bounds + ptr_offset((row, 0), (2, 1)), 0)
            tl.store(Bounds + ptr_offset((row, 1), (2, 1)), visible)
    return sequence, visible


@triton.jit
def weighted_relu_scores(keys, query, weights, H: tl.constexpr, D: tl.constexpr):
    """Reduce the per-head ReLU dot products to one scaled score per candidate."""
    dots = tl.dot(keys, tl.trans(query))
    return tl.sum(tl.maximum(dots, 0.0) * weights[None, :], 1) * (H * D) ** -0.5


# Triton 3.9 specializes tuple members even when the tuple is in do_not_specialize.
# Unpack caller stride tuples only at the JIT boundary; regroup them for all address math.
@triton.jit(
    do_not_specialize=[
        "sequences",
        "capacity",
        "row_start",
        "seq_len",
        "stride_q_batch",
        "stride_q_token",
        "stride_q_head",
        "stride_q_dim",
        "stride_k_page",
        "stride_k_slot",
        "stride_k_dim",
        "stride_w_batch",
        "stride_w_token",
        "stride_w_head",
        "stride_table_seq",
        "stride_table_page",
    ]
)
def paged_score_kernel(
    Q,
    K,
    W,
    Table,
    CuQ,
    Lengths,
    Positions,
    Scores,
    Bounds,
    sequences,
    capacity,
    row_start,
    seq_len,
    stride_q_batch,
    stride_q_token,
    stride_q_head,
    stride_q_dim,
    stride_k_page,
    stride_k_slot,
    stride_k_dim,
    stride_w_batch,
    stride_w_token,
    stride_w_head,
    stride_table_seq,
    stride_table_page,
    H: tl.constexpr,
    D: tl.constexpr,
    PAGE: tl.constexpr,
    TOPK: tl.constexpr,
    RATIO: tl.constexpr,
    EXPLICIT: tl.constexpr,
    BN: tl.constexpr,
    BH: tl.constexpr,
    BD: tl.constexpr,
    Q_UNIT_D: tl.constexpr,
    K_UNIT_D: tl.constexpr,
    Q_ALIGNED_16B: tl.constexpr,
    K_ALIGNED_16B: tl.constexpr,
    USE_INT64_OFFSETS: tl.constexpr,
    KeyOffsets=None,
    CAUSAL: tl.constexpr = True,
    TILE_AXIS: tl.constexpr = 1,
):
    """Gather a tile of candidate keys from arbitrary strided pages and score it."""
    offset_type: tl.constexpr = tl.int64 if USE_INT64_OFFSETS else tl.int32
    local = tl.program_id(1 - TILE_AXIS).to(offset_type)
    tile = tl.program_id(TILE_AXIS).to(offset_type)
    row = row_start + local
    sequence, visible = paged_candidate_bounds(
        CuQ,
        Lengths,
        Positions,
        row,
        sequences,
        RATIO,
        EXPLICIT,
        USE_INT64_OFFSETS,
        Bounds,
        CAUSAL,
        TILE_AXIS,
    )
    if visible <= TOPK or tile * BN >= visible:
        return
    candidates = tile * BN + tl.arange(0, BN)
    dims = tl.arange(0, BD)
    heads = tl.arange(0, BH)
    if Table is None:
        page = sequence if KeyOffsets is None else 0
        key_start = 0 if KeyOffsets is None else tl.load(KeyOffsets + sequence)
        slots = candidates + key_start
    else:
        table_strides = offset_strides((stride_table_seq, stride_table_page), USE_INT64_OFFSETS)
        pages = tl.load(
            Table + ptr_offset((sequence, candidates // PAGE), table_strides),
            candidates < visible,
            0,
        )
        page = pages[:, None]
        slots = candidates % PAGE
    k_strides = offset_strides((stride_k_page, stride_k_slot, 1 if K_UNIT_D else stride_k_dim), USE_INT64_OFFSETS)
    q_strides = offset_strides((stride_q_token, stride_q_head, 1 if Q_UNIT_D else stride_q_dim), USE_INT64_OFFSETS)
    w_strides = offset_strides((stride_w_token, stride_w_head), USE_INT64_OFFSETS)
    if Table is None and KeyOffsets is None:
        # Unpacked [B, T] queries keep their batch and token strides (a head-major batch cannot
        # flatten without a copy). Each batch is one sequence of seq_len rows.
        token = row - sequence * seq_len
        batch_strides = offset_strides((stride_q_batch, stride_w_batch), USE_INT64_OFFSETS)
        q_row_off = sequence * batch_strides[0] + token * q_strides[0]
        w_row = W + sequence * batch_strides[1] + token * w_strides[0]
    else:
        q_row_off = row * q_strides[0]
        w_row = W + row * w_strides[0]
    if K_UNIT_D:
        k_base = ptr_offset((page, slots[:, None]), k_strides[:2])
        if K_ALIGNED_16B:
            k_base = tl.multiple_of(k_base, (1, 8))
        k_ptrs = K + k_base + dims[None, :]
    else:
        k_ptrs = K + ptr_offset((page, slots[:, None], dims[None, :]), k_strides)
    keys = tl.load(
        k_ptrs,
        (candidates[:, None] < visible) & (dims[None, :] < D),
        0,
    )
    if Q_UNIT_D:
        q_base = q_row_off + heads[:, None] * q_strides[1]
        if Q_ALIGNED_16B:
            q_base = tl.multiple_of(q_base, (1, 8))
        q_ptrs = Q + q_base + dims[None, :]
    else:
        q_ptrs = Q + q_row_off + ptr_offset((heads[:, None], dims[None, :]), q_strides[1:])
    query = tl.load(
        q_ptrs,
        (heads[:, None] < H) & (dims[None, :] < D),
        0,
    )
    weights = tl.load(w_row + heads * w_strides[1], heads < H, 0).to(tl.float32)
    scores = weighted_relu_scores(keys, query, weights, H, D)
    tl.store(Scores + ptr_offset((local, candidates), (capacity, 1)), scores, candidates < visible)


@triton.jit(
    do_not_specialize=[
        "sequences",
        "capacity",
        "row_start",
        "stride_w_token",
        "stride_w_head",
        "stride_table_seq",
        "stride_table_page",
    ]
)
def paged_score_tma_kernel(
    Q,
    K,
    W,
    Table,
    CuQ,
    Lengths,
    Positions,
    Scores,
    Bounds,
    sequences,
    capacity,
    row_start,
    stride_w_token,
    stride_w_head,
    stride_table_seq,
    stride_table_page,
    H: tl.constexpr,
    D: tl.constexpr,
    PAGE: tl.constexpr,
    TOPK: tl.constexpr,
    RATIO: tl.constexpr,
    EXPLICIT: tl.constexpr,
    BN: tl.constexpr,
    BH: tl.constexpr,
    BD: tl.constexpr,
    TILES: tl.constexpr,
    USE_INT64_OFFSETS: tl.constexpr,
):
    """Score page-aligned TMA tiles, reusing the query across tiles in this CTA."""
    offset_type: tl.constexpr = tl.int64 if USE_INT64_OFFSETS else tl.int32
    local = tl.program_id(0).to(offset_type)
    row = row_start + local
    sequence, visible = paged_candidate_bounds(
        CuQ, Lengths, Positions, row, sequences, RATIO, EXPLICIT, USE_INT64_OFFSETS, Bounds
    )
    start = tl.program_id(1).to(offset_type) * BN * TILES
    if visible <= TOPK or start >= visible:
        return
    heads = tl.arange(0, BH)
    w_strides = offset_strides((stride_w_token, stride_w_head), USE_INT64_OFFSETS)
    table_strides = offset_strides((stride_table_seq, stride_table_page), USE_INT64_OFFSETS)
    # Descriptor coordinates are int32; Q and K retain their full byte strides in the descriptors.
    query = Q.load([row.to(tl.int32), 0, 0]).reshape(BH, BD)
    weights = tl.load(W + ptr_offset((row, heads), w_strides), heads < H, 0).to(tl.float32)
    for begin in tl.range(start, tl.minimum(start + BN * TILES, visible), BN):
        page = tl.load(Table + ptr_offset((sequence, begin // PAGE), table_strides))
        keys = K.load([page, (begin % PAGE).to(tl.int32), 0]).reshape(BN, BD)
        scores = weighted_relu_scores(keys, query, weights, H, D)
        candidates = begin + tl.arange(0, BN)
        tl.store(Scores + ptr_offset((local, candidates), (capacity, 1)), scores, candidates < visible)


@triton.jit
def float_radix_keys(scores):
    """Map FP32 scores to unsigned keys in score order, treating both zeros as equal."""
    bits = tl.where(scores == 0.0, 0.0, scores).to(tl.uint32, bitcast=True)
    return bits ^ tl.where((bits >> 31) != 0, 0xFFFFFFFF, 0x80000000).to(tl.uint32)


@triton.jit(do_not_specialize=["sequences", "capacity", "row_start"])
def paged_radix_topk_kernel(
    Scores,
    Out,
    CuQ,
    Lengths,
    Positions,
    sequences,
    capacity,
    row_start,
    TOPK: tl.constexpr,
    RATIO: tl.constexpr,
    EXPLICIT: tl.constexpr,
    BLOCK: tl.constexpr,
    USE_INT64_OFFSETS: tl.constexpr,
    CAUSAL: tl.constexpr = True,
):
    """Select one row's Top-K IDs by radix threshold, keeping lower IDs at the boundary."""
    local = tl.program_id(0).to(tl.int64 if USE_INT64_OFFSETS else tl.int32)
    row = row_start + local
    _, visible = paged_candidate_bounds(
        CuQ, Lengths, Positions, row, sequences, RATIO, EXPLICIT, USE_INT64_OFFSETS, CAUSAL=CAUSAL
    )
    offsets = tl.arange(0, BLOCK)
    # Slab scores and the output are allocated contiguous, unlike caller-owned inputs.
    row_scores = Scores + ptr_offset((local, offsets), (capacity, 1))
    row_out = Out + row * TOPK
    if visible <= TOPK:
        for start in range(0, TOPK, BLOCK):
            rank = start + offsets
            tl.store(row_out + rank, tl.where(rank < visible, rank, -1), rank < TOPK)
        return
    prefix = tl.full((), 0, tl.uint32)
    need = tl.full((), TOPK, tl.int32)
    bins = tl.arange(0, 256)
    # 4-pass 8-bit MSB radix via tl.histogram: 5 global score passes instead of 34.
    for shift in tl.static_range(24, -1, -8):
        hist = tl.zeros((256,), tl.int32)
        mask_hi = tl.full((), (0xFFFFFFFF << (shift + 8)) & 0xFFFFFFFF if shift < 24 else 0, tl.uint32)
        for start in range(0, visible, BLOCK):
            indices = start + offsets
            scores = tl.load(row_scores + start, indices < visible, 0)
            keys = float_radix_keys(scores)
            in_bucket = (indices < visible) & ((keys & mask_hi) == prefix)
            digit = ((keys >> shift) & 0xFF).to(tl.int32)
            hist += tl.histogram(digit, 256, mask=in_bucket)
        total = tl.sum(hist, 0)
        inclusive_ge = total - tl.cumsum(hist) + hist
        d_thresh = tl.sum((inclusive_ge >= need).to(tl.int32), 0) - 1
        strict_above = tl.sum(tl.where(bins > d_thresh, hist, 0), 0)
        need -= strict_above
        prefix |= d_thresh.to(tl.uint32) << shift
    # need is the number of equal boundary scores to retain. Prefix scans break
    # those ties toward lower IDs, and write selected IDs in sequence order.
    written = tl.full((), 0, tl.int32)
    ties_seen = tl.full((), 0, tl.int32)
    for start in range(0, visible, BLOCK):
        indices = start + offsets
        scores = tl.load(row_scores + start, indices < visible, 0)
        keys = float_radix_keys(scores)
        ties = (indices < visible) & (keys == prefix)
        tie_rank = tl.cumsum(ties.to(tl.int32))
        selected = (indices < visible) & ((keys > prefix) | (ties & (ties_seen + tie_rank <= need)))
        rank = written + tl.cumsum(selected.to(tl.int32)) - 1
        tl.store(row_out + rank, indices.to(tl.int32), selected & (rank < TOPK))
        written += tl.sum(selected.to(tl.int32), 0)
        ties_seen += tl.sum(ties.to(tl.int32), 0)


def can_use_warpdrive_score(
    query: torch.Tensor,
    key_cache: torch.Tensor,
    block_table: torch.Tensor,
    gpu_arch: str,
) -> bool:
    """Select the small-head scorer when its MMA is available and its CTAs can be filled."""
    from cutlass.cute.nvgpu import tcgen05

    from attn_gym.warpdrive.compat import Arch

    tokens, heads, dim = query.shape
    return (
        (heads == 4 or (heads in (8, 12, 16) and tokens >= 16))
        and dim == 128
        and key_cache.shape[1] == 64
        # Below this grid size, the Triton register dot avoids TMEM/pipeline setup.
        and tokens * block_table.shape[1] * 64 > 32768
        and can_use_tma(query)
        and can_use_tma(key_cache)
        and Arch.from_string(gpu_arch) in tcgen05.MmaF16BF16Op.admissible_archs
    )


def compact_mxfp8_layout(
    query: torch.Tensor,
    key_cache: torch.Tensor,
    weights: torch.Tensor,
    block_table: torch.Tensor,
    seqused_k: torch.Tensor,
    query_positions: torch.Tensor | None,
) -> bool:
    """Compact H4/D128/P64 payload ABI of the native block-scaled scorer."""
    _, heads, dim = query.shape
    return (
        heads == 4
        and dim == 128
        and key_cache.shape[1] == 64
        # TVM-FFI checks even the stride of a singleton dimension. is_contiguous()
        # alone would admit an unrepresentable stride for a one-query decode.
        and query.stride() == (heads * dim, dim, 1)
        and key_cache.stride() == (64 * dim, dim, 1)
        and weights.stride() == (heads, 1)
        # Both table strides are symbolic int32; score_wide covers reachable offsets.
        and max(block_table.stride()) < 2**31
        and seqused_k.stride(0) == 1
        and (query_positions is None or query_positions.stride(0) == 1)
        and query.data_ptr() % 16 == 0
        and key_cache.data_ptr() % 16 == 0
    )


def _is_16b_aligned_fp16(tensor: torch.Tensor) -> bool:
    """Whether every row of a unit-last-stride 16-bit tensor starts on a 16-byte boundary."""
    return (
        tensor.stride(-1) == 1
        and tensor.element_size() == 2
        and tensor.data_ptr() % 16 == 0
        and all(s % 8 == 0 for s in tensor.stride()[:-1])
    )


def launch(
    query,
    key_cache,
    weights,
    block_table,
    cu_seqlens_q,
    seqused_k,
    topk,
    compress_ratio,
    query_positions,
    backend,
    q_scale=None,
    k_scale=None,
    *,
    batch_invariant=False,
    key_offsets=None,
    causal=True,
):
    """Score paged keys in slabs and return sequence-local Top-K IDs with -1 padding."""
    capability = torch.cuda.get_device_capability(query.device)
    if torch.version.hip or capability[0] < 8:
        raise ValueError("paged_lightning_indexer requires an SM80+ NVIDIA GPU.")
    mxfp8 = q_scale is not None or k_scale is not None
    if mxfp8:
        from ..validation import validate_precision

        validate_precision(
            query,
            key_cache,
            weights,
            q_scale,
            k_scale,
            paged=True,
            batch_invariant=batch_invariant,
        )
        if backend != "cute" or not runs_sm100_kernels(capability):
            raise ValueError(f"fused paged MXFP8 scoring requires the CuTe backend on {SM100_KERNELS_REQUIREMENT}.")
        if not compact_mxfp8_layout(query, key_cache, weights, block_table, seqused_k, query_positions):
            raise ValueError("fused paged MXFP8 requires compact H4/D128 inputs, aligned Q/K, and 64-candidate pages.")
        if (
            q_scale.stride() != (16, 4, 1)
            or k_scale.stride() != (256, 4, 1)
            or (q_scale.data_ptr() | k_scale.data_ptr()) % 4
        ):
            raise ValueError("fused paged MXFP8 requires compact, four-byte-aligned E8M0 scales.")
    elif query.dtype == torch.float8_e4m3fn:
        raise ValueError("fused E4M3FN scoring requires both q_scale and k_scale.")
    elif query.dtype not in (torch.float16, torch.bfloat16):
        raise TypeError("the fused paged indexer requires FP16, BF16 or explicit-scale MXFP8 inputs.")
    if block_table is None:
        batch, seq_len, heads, dim = query.shape
        tokens = batch * seq_len
    else:
        tokens, heads, dim = query.shape
    if heads > 128 or dim > 256:
        raise ValueError("the fused paged indexer requires heads <= 128 and head_dim <= 256.")
    page_count = 1 if block_table is None else block_table.shape[1]
    capacity = page_count * key_cache.shape[1]
    block = min(4096, max(256, triton.next_power_of_2(capacity)))
    if topk > 2**31 - block:
        raise ValueError("The paged indexer's block-rounded topk must fit in int32.")
    output = query.new_empty((tokens, topk), dtype=torch.int32)
    if topk == 0 or tokens == 0:
        return output
    if capacity == 0 or seqused_k.numel() == 0 or key_cache.shape[0] == 0:
        return output.fill_(-1)
    if capacity > 2**22:
        raise ValueError("candidate capacity must be <= 2**22 (bounded score workspace).")
    # Raw lengths are int32: a larger ratio can never form even one completed block.
    if compress_ratio > 2**31 - 1:
        return output.fill_(-1)
    # Pair-shaped scratch shares the existing cached CuTe radix kernel's ABI.
    pairs = min(triton.cdiv(tokens, 2), (32 * 1024 * 1024) // (8 * capacity))
    slab = 2 * pairs
    scores = query.new_empty((pairs, 2, capacity) if capacity > topk else (0,), dtype=torch.float32)
    use_cute = backend == "cute" and capacity > topk
    bounds = query.new_empty((tokens, 2), dtype=torch.int32) if use_cute else None
    warpdrive_score = None
    if use_cute:
        import cutlass

        from attn_gym._backends.cute.utils import requires_int64_abi
        from attn_gym.warpdrive.cache.target import compile_target_scope, detect_compile_target

        from .cute import _compile_topk

        if not runs_sm100_kernels(capability):
            raise ValueError("the CuTe paged selector requires an SM100-family GPU.")
        cute_output = output.unsqueeze(0)
        select_wide = requires_int64_abi(scores, cute_output, bounds)
        target = detect_compile_target(query.device.index)
        if mxfp8 and target.configured_arch is not None:
            from cutlass.cute.nvgpu import tcgen05

            from attn_gym.warpdrive.compat import Arch

            if Arch.from_string(target.gpu_arch) not in tcgen05.MmaMXF8F6F4Op.admissible_archs:
                raise ValueError(
                    f"CUTE_DSL_ARCH={target.gpu_arch} does not support paged MXFP8 scoring; "
                    "unset the override to use the query device's native target."
                )
        with compile_target_scope(target):
            topk_kernel = _compile_topk(
                topk,
                False,
                1,
                select_wide,
                batch_invariant or torch.are_deterministic_algorithms_enabled(),
                True,
                paged=True,
            )
            if mxfp8 or (
                not batch_invariant and can_use_warpdrive_score(query, key_cache, block_table, target.gpu_arch)
            ):
                if mxfp8:
                    from .paged_score_mxfp8 import get_paged_mxfp8_score_runner as prepare_score

                    if cu_seqlens_q.numel() >= 2**31 or requires_int64_abi(
                        query,
                        key_cache,
                        weights,
                        block_table,
                        cu_seqlens_q,
                        seqused_k,
                        query_positions,
                        scores,
                        bounds,
                        q_scale,
                        k_scale,
                    ):
                        raise ValueError("fused paged MXFP8 scoring requires int32 input offsets.")
                    scales = (q_scale, k_scale)
                else:
                    from .paged_score_warpdrive import get_paged_score_runner as prepare_score

                    scales = ()
                warpdrive_score = prepare_score(
                    query,
                    key_cache,
                    weights,
                    block_table,
                    cu_seqlens_q,
                    seqused_k,
                    query_positions,
                    scores,
                    bounds,
                    topk,
                    compress_ratio,
                    *scales,
                )
        integer = cutlass.Int64 if select_wide else cutlass.Int32
    tma = (
        not batch_invariant
        and warpdrive_score is None
        and capacity > topk
        and key_cache.shape[1] % 32 == 0
        and can_use_tma(query)
        and can_use_tma(key_cache)
    )
    if tma:
        from triton.tools.tensor_descriptor import TensorDescriptor

        # Measured on B200: split short pools to fill the GPU; amortize page
        # routing and Q loads over 4/8 tiles once there are enough work items.
        work = tokens * capacity
        bn = 32 if work <= 32768 or key_cache.shape[1] % 64 else 64
        tiles = 1 if work <= 32768 else 4 if work <= 262144 else 8
        bh, bd = max(16, triton.next_power_of_2(heads)), max(16, triton.next_power_of_2(dim))
        query_desc = TensorDescriptor.from_tensor(query, [1, bh, bd])
        key_desc = TensorDescriptor.from_tensor(key_cache, [1, bn, bd])
    with torch.cuda.device(query.device):
        for start in range(0, tokens, slab):
            rows = min(slab, tokens - start)
            if warpdrive_score is not None:
                warpdrive_score(start, rows)
            elif tma:
                launch_addressed(
                    paged_score_tma_kernel[(rows, triton.cdiv(capacity, bn * tiles))],
                    query_desc,
                    key_desc,
                    weights,
                    block_table,
                    cu_seqlens_q,
                    seqused_k,
                    query_positions,
                    scores,
                    bounds,
                    seqused_k.numel(),
                    capacity,
                    start,
                    *weights.stride(),
                    *block_table.stride(),
                    heads,
                    dim,
                    key_cache.shape[1],
                    topk,
                    compress_ratio,
                    query_positions is not None,
                    bn,
                    bh,
                    bd,
                    tiles,
                    num_warps=4,
                    num_stages=2,
                )
            elif capacity > topk:
                bn = 32 if batch_invariant else 128
                fixed = (
                    {
                        "KeyOffsets": key_offsets,
                        "CAUSAL": causal,
                        "enable_fp_fusion": False,
                    }
                    if batch_invariant
                    else {}
                )
                tiles_per_row = triton.cdiv(capacity, bn)
                # A slab holds at most 32 MiB: where tile count exceeds grid Y, its row count fits.
                large_pool = tiles_per_row > 65535
                grid = (tiles_per_row, rows) if large_pool else (rows, tiles_per_row)
                q_unit_d = query.stride(-1) == 1
                k_unit_d = key_cache.stride(-1) == 1
                launch_addressed(
                    paged_score_kernel[grid],
                    query,
                    key_cache,
                    weights,
                    block_table,
                    cu_seqlens_q,
                    seqused_k,
                    query_positions,
                    scores,
                    bounds,
                    seqused_k.numel(),
                    capacity,
                    start,
                    query.shape[1] if block_table is None else 0,
                    query.stride(0) if block_table is None else 0,
                    *query.stride()[-3:],
                    *key_cache.stride(),
                    weights.stride(0) if block_table is None else 0,
                    *weights.stride()[-2:],
                    *((0, 0) if block_table is None else block_table.stride()),
                    heads,
                    dim,
                    1 if block_table is None else key_cache.shape[1],
                    topk,
                    compress_ratio,
                    query_positions is not None,
                    bn,
                    max(16, triton.next_power_of_2(heads)),
                    max(16, triton.next_power_of_2(dim)),
                    q_unit_d,
                    k_unit_d,
                    _is_16b_aligned_fp16(query),
                    _is_16b_aligned_fp16(key_cache),
                    # The slab's absolute row is not a storage offset on broadcast inputs.
                    int64_offsets=tokens >= 2**31,
                    num_warps=4,
                    TILE_AXIS=0 if large_pool else 1,
                    **fixed,
                )
            if use_cute:
                topk_kernel(
                    scores[: triton.cdiv(rows, 2)],
                    cute_output,
                    integer(start // 2),
                    bounds,
                )
            else:
                launch_addressed(
                    paged_radix_topk_kernel[(rows,)],
                    scores,
                    output,
                    cu_seqlens_q,
                    seqused_k,
                    query_positions,
                    seqused_k.numel(),
                    capacity,
                    start,
                    topk,
                    compress_ratio,
                    query_positions is not None,
                    block,
                    CAUSAL=causal,
                    num_warps=8 if block >= 1024 else 4,
                )
    return output
