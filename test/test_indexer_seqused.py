"""Tests for packed query chunks with ``seqused_k``."""

import pytest
import torch

from attn_gym.sparse import lightning_indexer


@pytest.mark.parametrize(
    "causal,ratio,seqused,counts",
    [(True, 2, 6, [1, 2, 2, 3]), (False, 1, 3, [3, 3, 3, 3]), (True, 4, 10, [1, 2, 2, 2])],
)
def test_packed_seqused_visibility(causal, ratio, seqused, counts):
    tokens, span = 4, 8
    q = torch.ones(1, tokens, 1, 1, dtype=torch.float64)
    w = torch.ones(1, tokens, 1, dtype=torch.float64)
    k = torch.arange(1, span + 1, dtype=torch.float64).view(1, span, 1)
    actual = lightning_indexer(
        q,
        k,
        w,
        4,
        causal=causal,
        compress_ratio=ratio,
        cu_seqlens=torch.tensor([0, tokens], dtype=torch.int32),
        cu_seqlens_k=torch.tensor([0, span], dtype=torch.int32),
        seqused_k=torch.tensor([seqused], dtype=torch.int32),
        impl="reference",
    )
    for row, count in zip(actual[0], counts):
        assert int((row >= 0).sum()) == count
        assert row[row >= 0].sort().values.tolist() == list(range(count))


def test_seqused_k_validation():
    q, k, w = torch.ones(1, 8, 2, 8), torch.ones(1, 8, 8), torch.ones(1, 8, 2)
    cu = torch.tensor([0, 4, 8], dtype=torch.int32)
    with pytest.raises(ValueError, match="requires packed"):
        lightning_indexer(q, k, w, 2, seqused_k=torch.zeros(2, dtype=torch.int32), impl="reference")
    with pytest.raises(NotImplementedError):
        lightning_indexer(
            q, k, w, 2, cu_seqlens=cu, cu_seqlens_k=cu, seqused_k=torch.zeros(2, dtype=torch.int32), impl="fused"
        )
