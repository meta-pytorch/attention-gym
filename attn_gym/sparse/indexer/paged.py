"""Causal selection from persistent, paged pools of completed indexer keys."""

from typing import Literal, TypedDict

import torch
from torch import Tensor

from attn_gym._cu_seqlens import validate_paged_metadata
from attn_gym.types import Impl, KernelOptionSpec, resolve_impl, validate_kernel_options

from .ops import _paged_indexer_op
from .validation import unpack_block_scales, validate_precision


class PagedIndexerKernelOptions(TypedDict, total=False):
    """Implementation choices for :func:`paged_lightning_indexer`."""

    backend: Literal["cute", "triton"]

    batch_invariant: bool
    """Use fixed FP16/BF16 scoring and deterministic selection shared with the whole-document API."""


PAGED_KERNEL_OPTION_SPEC: KernelOptionSpec = {
    "backend": (("cute", "triton"), None),
    "batch_invariant": (bool, False),
}


def paged_lightning_indexer(
    query: Tensor,
    key_cache: Tensor,
    weights: Tensor,
    block_table: Tensor,
    cu_seqlens_q: Tensor,
    seqused_k: Tensor,
    *,
    topk: int,
    compress_ratio: int = 4,
    query_positions: Tensor | None = None,
    scales: tuple[Tensor, Tensor] | None = None,
    impl: Impl | str = Impl.FUSED,
    kernel_options: PagedIndexerKernelOptions | None = None,
) -> Tensor:
    """Select completed blocks from cached candidates for each new query.

    Scores are ``sum_h(weights[t, h] * relu(query[t, h] @ key)) / sqrt(H * D)``,
    as in :func:`lightning_indexer`. Returns contiguous int32 ``[tokens, topk]``
    **sequence-local block IDs**, with -1 padding after the valid IDs. Order and
    tie-breaking are unspecified. Deterministic algorithms mode makes selection
    repeatable, with ties resolved toward lower IDs. Selection is nondifferentiable.
    Every new query requires selection even when the indexer weights are frozen.

    Args:
        query: Floating-point ``[tokens, heads, head_dim]`` new queries.
        key_cache: ``[pages, candidate_page_size, head_dim]`` pooled keys, shared
            across heads, in the query dtype. Logical candidate ``b`` is at
            ``key_cache[block_table[s, b // candidate_page_size],
            b % candidate_page_size]``. Pages count *candidates*, not raw tokens.
        weights: ``[tokens, heads]`` per-query weights, in the query dtype (BF16 or
            FP32 for MXFP8). Negative weights are supported.
        block_table: int32 ``[num_sequences, max_candidate_pages]`` page mapping.
            Referenced pages must be valid; unused entries may contain -1.
        cu_seqlens_q: Contiguous int32 ``[num_sequences + 1]`` packed query
            offsets, starting at zero, nondecreasing, ending at or before tokens.
            Empty sequences are supported. Capacity-tail rows return only -1.
        seqused_k: Contiguous int32 ``[num_sequences]`` counts of **raw tokens**,
            including the current queries. Query i of n appended queries has
            zero-based sequence position ``seqused_k[s] - n + i``. Only the
            first ``(position + 1) // compress_ratio`` candidates are visible,
            capped by ``seqused_k[s] // compress_ratio``.
        topk: Nonnegative output width; may exceed the number of visible blocks. The fused
            selector's block-rounded width must fit in int32.
        compress_ratio: Positive raw-token count per completed block.
        query_positions: Optional contiguous int32 ``[tokens]`` absolute,
            zero-based sequence positions, replacing the appended-query rule.
            Negative positions select nothing.
        scales: Optional ``(q_scale, k_scale)`` tuple or :class:`BlockScales` for MXFP8.
            The E8M0 scales have shapes ``[tokens, heads, head_dim // 32]`` for queries and
            ``[pages, candidate_page_size, head_dim // 32]`` for cached keys, in the same
            physical pages and slots as the FP8 data. Each pair scales its 32-channel dot
            before per-head ReLU. No implicit quantization.
        impl: ``"reference"`` runs eager PyTorch on CPU or CUDA; ``"fused"``
            runs on NVIDIA CUDA devices (SM80+), supporting FP16/BF16,
            heads <= 128 and head_dim <= 256. Arbitrary nonnegative strides
            are supported for FP16/BF16. The native MXFP8 scorer requires an SM100-family GPU (SM107 needs a Rubin-capable CuTeDSL toolchain),
            compact H in 4..64 (multiple of 4), D=128 inputs and 64-candidate pages. Its selector uses FP32 scores.
        kernel_options: ``backend="cute"`` (default on SM100-family GPUs) uses the
            Warpdrive radix selector, with Warpdrive scoring for eligible decode
            inputs and Triton scoring otherwise. ``"triton"`` uses Triton for both
            stages (default on other GPUs). ``batch_invariant=True`` fixes the FP16/BF16
            Triton scoring tiles and uses deterministic radix selection, independently of
            global deterministic mode. This matches batch-invariant whole-document indexing
            for identical query, weight and transformed key values on one GPU/software stack.
            Fused MXFP8 scoring does not support this mode. Reference validates and ignores
            these options.

    Offset values, nonnegative sequence lengths, cache capacity for completed
    blocks, and referenced page IDs are caller invariants, never read on the host
    by the fused path. It supports ``torch.compile(fullgraph=True)`` and CUDA
    Graph replay with changing metadata values.

    The caller owns cache updates: apply the model's pooling and transforms, then
    store one finished key per completed block before selection. Never expose a
    partial block as complete. Selection neither changes nor repools this cache.

    Feed these IDs directly to ``paged_sparse_decode`` with
    ``index_block_size=compress_ratio`` for raw-token KV, or 1 for pooled KV.
    A shared raw-token KV source supplies the incomplete causal tail even with
    ``window_size=0``. With pooled sparse KV and raw lengths, pass a separate raw
    ``window_kv`` and request the desired tail via ``window_size``. The KV page
    table is independent of this candidate page table.
    ``paged_sparse_decode`` infers suffix positions from its own metadata; the
    caller must ensure they match the positions used here. ``query_positions``
    overrides this indexer only.
    """
    selected_impl = resolve_impl(impl)
    options = validate_kernel_options(kernel_options, PAGED_KERNEL_OPTION_SPEC, op_name="paged_lightning_indexer")
    for name, tensor in (
        ("query", query),
        ("key_cache", key_cache),
        ("weights", weights),
        ("block_table", block_table),
        ("cu_seqlens_q", cu_seqlens_q),
        ("seqused_k", seqused_k),
    ):
        if not isinstance(tensor, Tensor):
            raise TypeError(f"{name} must be a torch.Tensor.")
    for name, value in (("topk", topk), ("compress_ratio", compress_ratio)):
        if not isinstance(value, int) or isinstance(value, bool):
            raise TypeError(f"{name} must be a Python int.")
    if topk < 0 or compress_ratio < 1:
        raise ValueError("topk must be nonnegative and compress_ratio must be positive.")
    if query.ndim != 3 or min(query.shape[1:]) <= 0:
        raise ValueError("query must have shape [tokens, heads > 0, head_dim > 0].")
    tokens, heads, dim = query.shape
    if key_cache.ndim != 3 or key_cache.shape[1] < 1 or key_cache.shape[2] != dim:
        raise ValueError("key_cache must have shape [pages, candidate_page_size > 0, head_dim].")
    if weights.shape != (tokens, heads):
        raise ValueError("weights must have shape [tokens, heads].")
    q_scale, k_scale = unpack_block_scales(scales)
    validate_precision(query, key_cache, weights, q_scale, k_scale, paged=True)
    device = query.device
    validate_paged_metadata(
        cu_seqlens_q,
        seqused_k,
        ("block_table", block_table),
        device=device,
        reference_name="query",
    )
    if key_cache.device != device:
        raise ValueError("key_cache must be on query.device.")
    if weights.device != device:
        raise ValueError("weights must be on query.device.")
    if query_positions is not None:
        if not isinstance(query_positions, Tensor):
            raise TypeError("query_positions must be a torch.Tensor.")
        if query_positions.shape != (tokens,):
            raise ValueError("query_positions must have shape [tokens].")
        if query_positions.dtype != torch.int32:
            raise TypeError("query_positions must have dtype int32.")
        if not query_positions.is_contiguous():
            raise ValueError("query_positions must be contiguous.")
        if query_positions.device != device:
            raise ValueError("query_positions must be on query.device.")
    if selected_impl == Impl.REFERENCE:
        from .impl.paged_reference import launch

        return launch(
            query,
            key_cache,
            weights,
            block_table,
            cu_seqlens_q,
            seqused_k,
            topk,
            compress_ratio,
            query_positions,
            scales,
        )
    if not query.is_cuda:
        raise ValueError("the fused paged_lightning_indexer requires CUDA tensors.")
    return _paged_indexer_op(
        query,
        key_cache,
        weights,
        block_table,
        cu_seqlens_q,
        seqused_k,
        topk,
        compress_ratio,
        query_positions,
        options["backend"] or "auto",
        q_scale,
        k_scale,
        batch_invariant=options["batch_invariant"],
    )
