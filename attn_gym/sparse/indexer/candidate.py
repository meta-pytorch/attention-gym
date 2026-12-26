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
    """Return the best ``topk`` positions from ``candidate_indices``.
    Indices are a set (duplicates collapse; out-of-range ignored), document-local when packed.
    Only ``impl="reference"`` is implemented; selection is nondifferentiable."""
    from .impl import candidate_reference

    selected_impl = resolve_impl(impl)
    check_candidate_indexer(q, k, weights, candidate_indices, topk, cu_seqlens, cu_seqlens_k)
    if selected_impl is not Impl.REFERENCE:
        raise NotImplementedError("sparse_lightning_indexer currently implements only impl='reference'.")
    return candidate_reference.launch(q, k, weights, candidate_indices, topk, cu_seqlens, cu_seqlens_k)
