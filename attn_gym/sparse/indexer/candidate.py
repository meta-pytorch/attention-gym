"""Candidate-restricted weighted-ReLU Top-K selection."""

from torch import Tensor

from attn_gym.types import Impl, resolve_impl

from .validation import check_candidate_indexer


def sparse_lightning_indexer(
    q: Tensor,
    k: Tensor,
    weights: Tensor,
    candidate_indices: Tensor,
    topk: int,
    *,
    cu_seqlens: Tensor | None = None,
    cu_seqlens_k: Tensor | None = None,
    impl: Impl | str = Impl.FUSED,
) -> Tensor:
    """Rescore an explicit candidate subset and return its best ``topk`` positions.

    Candidate indices must be valid for each query and form a set: duplicates collapse
    and negative or out-of-range entries are ignored. ``q``, ``k``, and ``weights`` must
    share a floating-point dtype; MXFP8 ``scales`` are not accepted.

    Args:
        q, k, weights: Query ``[B, T, H, D]``, candidate pool ``[B, S, D]``, and
            per-head weights ``[B, T, H]``.
        candidate_indices: ``int32`` or ``int64`` ``[B, T, C]`` zero-based positions,
            ``-1`` padded; document-local when packed.
        topk: Non-negative output width.
        cu_seqlens, cu_seqlens_k: Optional packed offsets matching the producer.
        impl: ``Impl.FUSED`` (default) raises ``NotImplementedError``; pass ``"reference"``.

    Returns:
        Contiguous ``[B, T, topk]`` INT32 positions (document-local when packed), with
        ``-1`` padding; valid reference indices are ascending. Selection is nondifferentiable.
    """
    selected_impl = resolve_impl(impl)
    check_candidate_indexer(q, k, weights, candidate_indices, topk, cu_seqlens, cu_seqlens_k)
    if selected_impl is not Impl.REFERENCE:
        raise NotImplementedError("sparse_lightning_indexer currently implements only impl='reference'.")
    from .impl import candidate_reference

    return candidate_reference.launch(q, k, weights, candidate_indices, topk, cu_seqlens, cu_seqlens_k)
