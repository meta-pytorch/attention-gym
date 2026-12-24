"""Private PyTorch launcher for :func:`attn_gym.sparse.sparse_lightning_indexer`."""

from torch import Tensor


def launch(
    q: Tensor,
    k: Tensor,
    weights: Tensor,
    candidate_indices: Tensor,
    topk: int,
    cu_seqlens: Tensor | None,
    cu_seqlens_k: Tensor | None,
) -> Tensor:
    raise NotImplementedError(
        "reference candidate-restricted selection is implemented in the next commit"
    )
