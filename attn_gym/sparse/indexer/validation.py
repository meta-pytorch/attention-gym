"""The indexer operations' shape, dtype and device checks, one owner per invariant.

``check_indexer`` and ``check_paged_indexer`` read only tensor metadata. The public APIs run
them before the reference; the registered operators' CUDA implementations and fakes run them
for the fused path, so public calls, raw ``torch.ops`` callers and traced graphs get the same
errors. Python argument types are the public APIs' concern, since the operator schemas fix them
for raw callers. Limits that depend on data pointers or the device stay in the launchers.
"""

import torch
from torch import Tensor

from attn_gym._cu_seqlens import validate_cu_seqlens_pair, validate_paged_metadata

BACKENDS = ("auto", "cute", "triton")


def validate_dense_candidate_count(tokens: int, candidates: int, compress_ratio: int) -> None:
    expected = tokens // compress_ratio
    if candidates != expected:
        raise ValueError(
            f"k must hold S = T // compress_ratio = {expected} candidates, "
            f"got S={candidates} (T={tokens}, compress_ratio={compress_ratio})."
        )


def unpack_block_scales(
    scales: tuple[Tensor, Tensor] | None,
) -> tuple[Tensor | None, Tensor | None]:
    if scales is None:
        return None, None
    if not (isinstance(scales, tuple) and len(scales) == 2 and all(isinstance(s, Tensor) for s in scales)):
        raise TypeError("scales must be a (q_scale, k_scale) tuple of tensors.")
    return scales


def validate_precision(
    q: Tensor,
    k: Tensor,
    weights: Tensor,
    q_scale: Tensor | None,
    k_scale: Tensor | None,
    *,
    batch_invariant: bool = False,
    paged: bool = False,
) -> None:
    """Check storage/scaling contracts without reading device-resident values."""
    q_name, k_name = ("query", "key_cache") if paged else ("q", "k")
    if not q.is_floating_point():
        raise TypeError(f"{q_name} must have a floating-point dtype, got {q.dtype}.")
    unscaled = q_scale is None and k_scale is None
    if k.dtype != q.dtype or (unscaled and weights.dtype != q.dtype):
        name, dtype = (k_name, k.dtype) if k.dtype != q.dtype else ("weights", weights.dtype)
        error = TypeError if paged and unscaled else ValueError
        raise error(f"{name} must have the same dtype as {q_name}, but got {dtype} and {q.dtype}.")
    if unscaled:
        if batch_invariant and q.dtype not in (torch.float16, torch.bfloat16):
            raise TypeError("Fused batch-invariant indexing requires FP16 or BF16 inputs.")
        return

    if q.dtype != torch.float8_e4m3fn:
        raise ValueError("q_scale and k_scale are only supported for MXFP8 E4M3FN Q/K.")
    if batch_invariant:
        raise ValueError(
            "Fused MXFP8 scoring requires batch_invariant=False; use FP16/BF16 inputs for batch-invariant indexing."
        )
    if weights.dtype not in (torch.bfloat16, torch.float32):
        raise TypeError("MXFP8 Q/K require BF16 or FP32 weights.")
    if q.shape[-1] % 32:
        raise ValueError("MXFP8 requires a head dimension divisible by 32.")
    if q_scale is None or k_scale is None:
        raise ValueError("MXFP8 Q/K require both q_scale and k_scale.")
    groups = q.shape[-1] // 32
    for name, scale, shape in (
        ("q_scale", q_scale, (*q.shape[:-1], groups)),
        ("k_scale", k_scale, (*k.shape[:-1], groups)),
    ):
        if scale.dtype != torch.float8_e8m0fnu:
            raise TypeError(f"{name} must have dtype float8_e8m0fnu, got {scale.dtype}.")
        if tuple(scale.shape) != tuple(shape):
            raise ValueError(f"{name} must have shape {tuple(shape)}, got {tuple(scale.shape)}.")
        if scale.device != q.device:
            raise ValueError(f"{name} must be on the same device as {q_name}.")


def _check_backend(backend: str) -> None:
    if backend not in BACKENDS:
        raise ValueError(f"unknown indexer backend {backend!r}")


def validate_seqused_k(seqused_k: Tensor | None, cu_seqlens: Tensor | None, device: torch.device) -> None:
    if seqused_k is None:
        return
    if cu_seqlens is None:
        raise ValueError("seqused_k requires packed cu_seqlens and cu_seqlens_k.")
    expected = cu_seqlens.shape[0] - 1
    if seqused_k.ndim != 1 or seqused_k.shape[0] != expected:
        raise ValueError(f"seqused_k must have shape [{expected}], got {list(seqused_k.shape)}.")
    if seqused_k.dtype != torch.int32:
        raise TypeError(f"seqused_k must have dtype int32, got {seqused_k.dtype}.")
    if not seqused_k.is_contiguous() or seqused_k.device != device:
        raise ValueError("seqused_k must be contiguous and on q.device.")


def _check_int_option(name: str, value: object, minimum: int) -> None:
    if type(value) is not int:
        raise TypeError(f"{name} must be a Python int, got {type(value).__name__}.")
    if value < minimum:
        raise ValueError(f"{name} must be {'positive' if minimum else 'non-negative'}, got {value}.")


def validate_candidate_config(candidate_topk_blocks: int | None, index_block_size: int) -> None:
    _check_int_option("index_block_size", index_block_size, 1)
    if candidate_topk_blocks is not None:
        _check_int_option("candidate_topk_blocks", candidate_topk_blocks, 0)


def _check_operands(
    q: Tensor,
    k: Tensor,
    weights: Tensor,
    topk: int,
    *,
    q_scale: Tensor | None = None,
    k_scale: Tensor | None = None,
    batch_invariant: bool = False,
) -> tuple[int, int]:
    """Check dense q/k/weights metadata shared by both indexer validation entries."""
    if q.ndim != 4:
        raise ValueError(f"q must have shape [B, T, H, D], got {list(q.shape)}.")
    if k.ndim != 3:
        raise ValueError(f"k must have shape [B, S, D], got {list(k.shape)}.")
    if weights.ndim != 3:
        raise ValueError(f"weights must have shape [B, T, H], got {list(weights.shape)}.")
    batch, queries, heads, head_dim = q.shape
    if min(batch, queries, heads, head_dim) <= 0:
        raise ValueError("All q dimensions must be positive.")
    if k.shape[0] != batch or k.shape[2] != head_dim:
        raise ValueError(f"k must have shape [B={batch}, S, D={head_dim}], got {list(k.shape)}.")
    if weights.shape != (batch, queries, heads):
        raise ValueError(f"weights must have shape {[batch, queries, heads]}, got {list(weights.shape)}.")
    validate_precision(q, k, weights, q_scale, k_scale, batch_invariant=batch_invariant)
    device = q.device
    if k.device != device:
        raise ValueError(f"k must be on the same device as q, but got {k.device} and {device}.")
    if weights.device != device:
        raise ValueError(f"weights must be on the same device as q, but got {weights.device} and {device}.")
    if topk < 0:
        raise ValueError(f"topk must be non-negative, got {topk}.")
    return batch, queries


def check_indexer(
    q: Tensor,
    k: Tensor,
    weights: Tensor,
    topk: int,
    causal: bool,
    compress_ratio: int,
    backend: str,
    cu_seqlens: Tensor | None = None,
    cu_seqlens_k: Tensor | None = None,
    q_scale: Tensor | None = None,
    k_scale: Tensor | None = None,
    *,
    fused: bool,
    batch_invariant: bool = False,
) -> None:
    """Check ``lightning_indexer`` metadata without synchronizing or reading tensor values.

    ``fused`` adds the fused kernels' limits for a call that will run one.
    """
    _check_backend(backend)
    if compress_ratio < 1:
        raise ValueError(f"compress_ratio must be positive, got {compress_ratio}.")
    if compress_ratio != 1 and not causal:
        raise ValueError("compress_ratio != 1 requires causal selection; pass causal=True.")
    batch, queries = _check_operands(
        q, k, weights, topk, q_scale=q_scale, k_scale=k_scale, batch_invariant=batch_invariant
    )
    device = q.device
    # Fused kernels take no packed E4M3FN inputs; the reference takes them unscaled.
    packed = cu_seqlens is not None or cu_seqlens_k is not None
    if packed and (q_scale is not None or fused and q.dtype == torch.float8_e4m3fn):
        raise ValueError("MXFP8 indexing does not support packed cu_seqlens.")
    validate_cu_seqlens_pair(cu_seqlens, cu_seqlens_k, batch=batch, device=device)
    # Packed pools contain the sum of independently floored document lengths.
    # Their device-resident offsets and per-document counts are caller invariants.
    if cu_seqlens is None:
        validate_dense_candidate_count(queries, k.shape[1], compress_ratio)


def check_paged_indexer(
    query: Tensor,
    key_cache: Tensor,
    weights: Tensor,
    block_table: Tensor,
    cu_seqlens_q: Tensor,
    seqused_k: Tensor,
    topk: int,
    compress_ratio: int,
    query_positions: Tensor | None,
    backend: str,
    q_scale: Tensor | None = None,
    k_scale: Tensor | None = None,
    *,
    batch_invariant: bool = False,
) -> None:
    """Check ``paged_lightning_indexer`` metadata without reading lengths, offsets or page IDs."""
    _check_backend(backend)
    if topk < 0 or compress_ratio < 1:
        raise ValueError("topk must be nonnegative and compress_ratio must be positive.")
    if query.ndim != 3 or min(query.shape[1:]) <= 0:
        raise ValueError("query must have shape [tokens, heads > 0, head_dim > 0].")
    tokens, heads, dim = query.shape
    if key_cache.ndim != 3 or key_cache.shape[1] < 1 or key_cache.shape[2] != dim:
        raise ValueError("key_cache must have shape [pages, candidate_page_size > 0, head_dim].")
    if weights.shape != (tokens, heads):
        raise ValueError("weights must have shape [tokens, heads].")
    validate_precision(query, key_cache, weights, q_scale, k_scale, batch_invariant=batch_invariant, paged=True)
    device = query.device
    validate_paged_metadata(
        cu_seqlens_q, seqused_k, ("block_table", block_table), device=device, reference_name="query"
    )
    if key_cache.device != device:
        raise ValueError("key_cache must be on query.device.")
    if weights.device != device:
        raise ValueError("weights must be on query.device.")
    if query_positions is not None:
        if query_positions.shape != (tokens,):
            raise ValueError("query_positions must have shape [tokens].")
        if query_positions.dtype != torch.int32:
            raise TypeError("query_positions must have dtype int32.")
        if not query_positions.is_contiguous():
            raise ValueError("query_positions must be contiguous.")
        if query_positions.device != device:
            raise ValueError("query_positions must be on query.device.")


def validate_candidate_indices(candidate_indices: Tensor, q: Tensor) -> None:
    if not isinstance(candidate_indices, Tensor):
        raise TypeError(f"candidate_indices must be a torch.Tensor, got {type(candidate_indices).__name__}.")
    if candidate_indices.ndim != 3 or candidate_indices.shape[:2] != q.shape[:2]:
        raise ValueError(
            f"candidate_indices must have shape [B={q.shape[0]}, T={q.shape[1]}, C], got {list(candidate_indices.shape)}."
        )
    if candidate_indices.dtype not in (torch.int32, torch.int64):
        raise TypeError(f"candidate_indices must be an int32 or int64 tensor, got {candidate_indices.dtype}.")
    if candidate_indices.device != q.device:
        raise ValueError(f"candidate_indices must be on {q.device}, got {candidate_indices.device}.")


def check_candidate_indexer(
    q: Tensor,
    k: Tensor,
    weights: Tensor,
    candidate_indices: Tensor,
    topk: int,
    cu_seqlens: Tensor | None = None,
    cu_seqlens_k: Tensor | None = None,
) -> None:
    """Check the candidate-restricted consumer's metadata without reading values."""
    for name, tensor in {"q": q, "k": k, "weights": weights}.items():
        if not isinstance(tensor, Tensor):
            raise TypeError(f"{name} must be a torch.Tensor, got {type(tensor).__name__}.")
    if not isinstance(topk, int) or isinstance(topk, bool):
        raise TypeError(f"topk must be a Python int, got {type(topk).__name__}.")
    batch, _ = _check_operands(q, k, weights, topk)
    validate_cu_seqlens_pair(cu_seqlens, cu_seqlens_k, batch=batch, device=q.device)
    validate_candidate_indices(candidate_indices, q)
