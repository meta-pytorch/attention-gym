"""Bounded-workspace indexer for SM100-family scoring followed by radix Top-K.

A slab contains at most 1024 query rows and a bounded FP32 score workspace
(max(32 MiB, min(512 MiB, 2 MiB per SM, total_memory // 256))), independent of
batch size and sequence length. Consecutive launches reuse
that per-call allocation on the current stream; the only retained result is the INT32 index
array. Slabs contain whole query pairs, including a masked second row for odd T.
The registered operator calls this launcher; there is no backend fallback.
"""

import importlib
import math
from collections.abc import Callable

import torch

from attn_gym._backends.arch import (
    SM100_KERNELS_REQUIREMENT,
    device_runs_sm100_kernels,
    get_device_properties,
)
from attn_gym._backends.cute import (
    TMA_ALIGNMENT_BYTES,
    tensor_supports_contiguous_dim,
)
from attn_gym._backends.cute.utils import cute_dtype, requires_int64_abi, untracked
from attn_gym._backends.device import initialized_cuda_device
from attn_gym.utils import cdiv
from attn_gym.warpdrive.cache import (
    compile_tvm_ffi,
    get_compile_target,
    jit_cache,
)
from attn_gym.warpdrive.cache.target import compile_target_scope, detect_compile_target

_HEAD_DIM_GRANULARITY = 16
_MAX_SEQUENCE = 1 << 20
# Limit both the row count (linear storage as T grows) and absolute scratch bytes.
_MAX_SCORE_PAIRS = 512
_MAX_CANDIDATES = 1 << 22
# One query pair at the candidate limit: 2 rows * 4 bytes * 2**22.
_MIN_SCORE_WORKSPACE_BYTES = 32 * 1024 * 1024
_MAX_SCORE_WORKSPACE_BYTES = 512 * 1024 * 1024
# Two pairs per SM at 131,072 candidates, keeping long uncompressed sequences at >=2 SM waves.
_SCORE_WORKSPACE_BYTES_PER_SM = 2 * 1024 * 1024


def score_workspace_budget_bytes(*, sm_count: int, total_memory_bytes: int | None = None) -> int:
    """Transient FP32 score-slab budget, bounded by SM count, hard cap, and device VRAM."""
    budget = min(_MAX_SCORE_WORKSPACE_BYTES, max(_MIN_SCORE_WORKSPACE_BYTES, sm_count * _SCORE_WORKSPACE_BYTES_PER_SM))
    if total_memory_bytes is not None:
        budget = max(_MIN_SCORE_WORKSPACE_BYTES, min(budget, total_memory_bytes // 256))
    return budget


def score_workspace_pairs(
    batch: int,
    tokens: int,
    candidates: int,
    *,
    sm_count: int,
    total_memory_bytes: int | None = None,
) -> int:
    """Size a slab for positive B/T and ``candidates <= 2**22``.

    When the work spans several slabs, a slab larger than ``sm_count`` pairs is rounded down
    to a multiple of it. This assumes the dense score kernel launches one CTA per pair with one
    CTA resident per SM, so no score launch but the last ends in a partial wave; revisit it if
    that kernel's grid or occupancy changes.
    """
    total = batch * cdiv(tokens, 2)
    # The byte budget grows with SM count / VRAM, never with batch or sequence length.
    budget = score_workspace_budget_bytes(sm_count=sm_count, total_memory_bytes=total_memory_bytes)
    pairs = min(_MAX_SCORE_PAIRS, total, budget // (8 * candidates))
    if pairs > sm_count and total > pairs:
        pairs = (pairs // sm_count) * sm_count
    return pairs


def slab_needs_scores(
    start: int,
    count: int,
    *,
    tokens: int,
    candidates: int,
    topk: int,
    causal: bool,
    compress_ratio: int,
    packed: bool,
) -> bool:
    """Whether any query row in slab ``[start, start + count)`` has ``visible > topk``.

    ``IndexerTopKKernel`` emits ``0 .. seg_len - 1`` plus ``-1`` padding without reading
    ``scores`` whenever ``seg_len <= topk``, so slabs whose rows are all trivially selected
    can skip the scoring launch using host shape metadata alone.
    """
    if packed:
        return True
    if not causal:
        return candidates > topk
    pairs_per_batch = cdiv(tokens, 2)
    last = start + count - 1
    if start // pairs_per_batch != last // pairs_per_batch:
        max_q = tokens - 1
    else:
        max_q = min(2 * (last % pairs_per_batch) + 1, tokens - 1)
    return (max_q + 1) // compress_ratio > topk


@jit_cache
def _compile_scores(
    dtype: torch.dtype,
    heads: int,
    head_dim: int,
    causal: bool,
    compress_ratio: int,
    use_int64_offsets: bool,
    contiguous_weight_heads: bool,
    has_candidate_bounds: bool,
) -> Callable[..., None]:
    """Compile symbolic B/T/S/strides, specializing only an available unit weight-head stride.

    With ``has_candidate_bounds``, score only each query's packed ``candidate_bounds`` interval;
    otherwise the compiled kernel takes None for ``candidate_bounds``.
    """
    import cutlass

    from .cute_score import IndexerScoreKernel
    from .cute_score_generic import IndexerGenericScoreKernel
    from .cute_score_inputs import fake_score_operands

    io_dtype = cute_dtype(dtype).cute_type
    operation = (IndexerScoreKernel if heads in (32, 64) and head_dim == 128 else IndexerGenericScoreKernel)(
        heads,
        head_dim,
        causal,
        use_int64_offsets,
        compress_ratio=compress_ratio,
        contiguous_weight_heads=contiguous_weight_heads,
        dtype=io_dtype,
    )
    integer = cutlass.Int64 if use_int64_offsets else cutlass.Int32
    q, k, weights, scores = fake_score_operands(
        io_dtype, io_dtype, heads, head_dim, use_int64_offsets, contiguous_weight_heads
    )
    return compile_tvm_ffi(
        operation,
        q,
        k,
        weights,
        scores,
        integer(0),
        cutlass.Float32(1.0),
        _fake_candidate_bounds(has_candidate_bounds, q.shape[1], use_int64_offsets),
        gpu_arch=get_compile_target().gpu_arch,
        name=operation.get_name() + ("_packed" if has_candidate_bounds else ""),
    )


def _fake_candidate_bounds(enabled: bool, tokens, use_int64_offsets: bool):
    """Fake contiguous INT32 [T, 2] packed candidate intervals, or None for a dense kernel."""
    if not enabled:
        return None
    import cutlass
    from cutlass import cute

    return cute.runtime.make_fake_compact_tensor(
        cutlass.Int32,
        (tokens, 2),
        stride_order=(1, 0),
        assumed_align=4,
        use_32bit_stride=not use_int64_offsets,
    )


def _compile_topk(
    topk: int,
    causal: bool,
    compress_ratio: int,
    use_int64_offsets: bool,
    deterministic: bool,
    has_candidate_bounds: bool,
    paged: bool = False,
) -> Callable[..., None]:
    from .cute_topk import IndexerTopKKernel

    operation = IndexerTopKKernel.get_or_build(
        topk,
        causal,
        use_int64_offsets,
        compress_ratio=compress_ratio,
        deterministic=deterministic,
        paged=paged,
    )
    return _compile_topk_kernel(operation, has_candidate_bounds)


@jit_cache
def _compile_topk_kernel(operation, has_candidate_bounds: bool) -> Callable[..., None]:
    """Compile the constructor-keyed selector with symbolic B, T, S and slab capacity."""
    import cutlass
    from cutlass import cute

    use_int64_offsets = operation.use_int64_offsets
    sym = cute.sym_int64 if use_int64_offsets else cute.sym_int
    integer = cutlass.Int64 if use_int64_offsets else cutlass.Int32
    batch, tokens, candidates, pairs = sym(), sym(), sym(), sym()
    scores = cute.runtime.make_fake_compact_tensor(
        cutlass.Float32,
        (pairs, 2, candidates),
        stride_order=(2, 1, 0),
        assumed_align=TMA_ALIGNMENT_BYTES,
        use_32bit_stride=not use_int64_offsets,
    )
    output = cute.runtime.make_fake_compact_tensor(
        cutlass.Int32,
        (batch, tokens, operation.topk),
        stride_order=(2, 1, 0),
        assumed_align=TMA_ALIGNMENT_BYTES,
        use_32bit_stride=not use_int64_offsets,
    )
    return compile_tvm_ffi(
        operation,
        scores,
        output,
        integer(0),
        _fake_candidate_bounds(has_candidate_bounds, tokens, use_int64_offsets),
        gpu_arch=get_compile_target().gpu_arch,
        name=operation.get_name() + ("_packed" if has_candidate_bounds else ""),
    )


def _tma_aligned_ignoring_singletons(tensor: torch.Tensor) -> bool:
    """Unit last stride, aligned base, and aligned strides on every non-singleton outer mode.

    Singleton strides address no other slice; TVM-FFI normalizes them for TMA.
    """
    element_size = tensor.element_size()
    return (
        tensor.stride(-1) == 1
        and tensor.data_ptr() % TMA_ALIGNMENT_BYTES == 0
        and all(
            size == 1 or stride * element_size % TMA_ALIGNMENT_BYTES == 0
            for size, stride in zip(tensor.shape[:-1], tensor.stride()[:-1])
        )
    )


def _validate(q: torch.Tensor, k: torch.Tensor) -> None:
    """Validate SM100-family kernel limits and Q/K base alignment.

    Ranks, positive shapes and their agreement, devices, and dtype agreement are checked by
    the operator's ``check_indexer``.
    """
    _, queries, heads, head_dim = q.shape
    if queries > _MAX_SEQUENCE:
        raise ValueError(f"sequence length must be in [1, {_MAX_SEQUENCE}], got {queries}")
    if heads % 2:
        raise ValueError(f"number of heads must be a positive multiple of 2, got {heads}")
    if head_dim % _HEAD_DIM_GRANULARITY:
        raise ValueError(f"head dimension must be positive and divisible by {_HEAD_DIM_GRANULARITY}, got {head_dim}")
    scaled = q.dtype == torch.float8_e4m3fn
    if scaled and (heads not in (32, 64) or head_dim != 128):
        raise ValueError("MXFP8 CuTe indexing requires H in {32, 64} and D=128")
    if q.dtype not in (torch.float16, torch.bfloat16, torch.float8_e4m3fn):
        raise TypeError(f"q must be float16, bfloat16 or float8_e4m3fn, got {q.dtype}")
    if any(tensor.numel() and not _tma_aligned_ignoring_singletons(tensor) for tensor in (q, k)):
        raise ValueError(
            f"q and k require unit last strides and {TMA_ALIGNMENT_BYTES}-byte aligned "
            "bases and non-singleton outer strides"
        )
    if not device_runs_sm100_kernels(q.device):
        raise RuntimeError(f"this tcgen05 kernel requires {SM100_KERNELS_REQUIREMENT}")


def launch(
    q: torch.Tensor,
    k: torch.Tensor,
    weights: torch.Tensor,
    topk: int,
    causal: bool = False,
    compress_ratio: int = 1,
    deterministic: bool = False,
    candidate_bounds: torch.Tensor | None = None,
    q_scale: torch.Tensor | None = None,
    k_scale: torch.Tensor | None = None,
) -> torch.Tensor:
    """Compute weighted-ReLU Top-K with bounded per-call score storage.

    ``deterministic`` returns ascending indices with exact ties resolved to the
    lowest indices; otherwise order and tie choice depend on thread timing.
    Packed ``candidate_bounds[T, 2]`` gives each query's valid global interval; both
    kernels read it in their prologues, scoring and selecting only that interval, and
    returned indices are relative to its start. Bounds must describe complete documents
    with per-document floor compression, not arbitrary cached queries. The registered op
    validates precision and excludes MXFP8 with packed bounds before calling this launcher.
    """
    import cutlass

    scaled = q_scale is not None
    if q.dtype == torch.float8_e4m3fn and not scaled:
        raise ValueError("fused E4M3FN scoring requires both q_scale and k_scale.")
    packed = candidate_bounds is not None
    _validate(q, k)
    batch, tokens, heads, head_dim = q.shape
    candidates = k.shape[1]
    output = torch.empty((batch, tokens, topk), dtype=torch.int32, device=q.device)
    if topk == 0:
        return output
    if candidates == 0:
        return output.fill_(-1)

    if candidates > _MAX_CANDIDATES:
        raise ValueError("CuTe candidate capacity must be <= 2**22 so one query pair fits a 32 MiB score workspace")
    properties = get_device_properties(q.device)
    pairs = score_workspace_pairs(
        batch,
        tokens,
        candidates,
        sm_count=properties.multi_processor_count,
        total_memory_bytes=getattr(properties, "total_memory", None),
    )
    scores = torch.empty((pairs, 2, candidates), dtype=torch.float32, device=q.device)
    use_int64_offsets = requires_int64_abi(q, k, weights, scores, output, candidate_bounds, q_scale, k_scale)
    integer = cutlass.Int64 if use_int64_offsets else cutlass.Int32
    total_pairs = batch * cdiv(tokens, 2)
    any_scores = packed or (tokens // compress_ratio > topk if causal else candidates > topk)
    with compile_target_scope(detect_compile_target(q.device.index)):
        # Packed bounds already contain both mask decisions; neither kernel reads these flags.
        if packed:
            causal, compress_ratio = False, 1
        score_kernel = None
        if any_scores:
            score_args = (
                weights.dtype,
                heads,
                head_dim,
                causal,
                compress_ratio,
                use_int64_offsets,
            )
            if scaled:
                assert q_scale is not None and k_scale is not None
                # Host dispatch only: the ordinary score and selector compiles never trace MX.
                mx = importlib.import_module(".cute_score_mxfp8", __package__)
                score_kernel = mx._compile_mxfp8_scores(
                    *score_args,
                    tensor_supports_contiguous_dim(q_scale, alignment_bytes=4),
                    tensor_supports_contiguous_dim(k_scale, alignment_bytes=4),
                )
            else:
                # A unit head stride avoids the generic reducer's measured strided-load overhead.
                score_kernel = _compile_scores(*score_args, weights.stride(-1) == 1, packed)
        topk_kernel = _compile_topk(topk, causal, compress_ratio, use_int64_offsets, deterministic, packed)

    q, k, weights = untracked(q), untracked(k), untracked(weights)
    scale = cutlass.Float32(1.0 / math.sqrt(heads * head_dim))
    operands = (q, k, weights, q_scale, k_scale) if scaled else (q, k, weights)
    bounds = () if scaled else (candidate_bounds,)
    with initialized_cuda_device(q):
        for start in range(0, total_pairs, pairs):
            count = min(pairs, total_pairs - start)
            active_scores = scores[:count]
            if score_kernel is not None and slab_needs_scores(
                start,
                count,
                tokens=tokens,
                candidates=candidates,
                topk=topk,
                causal=causal,
                compress_ratio=compress_ratio,
                packed=packed,
            ):
                score_kernel(*operands, active_scores, integer(start), scale, *bounds)
            topk_kernel(active_scores, output, integer(start), candidate_bounds)
    return output


__all__ = ["launch"]
