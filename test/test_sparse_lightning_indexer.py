"""Tests for the reference sparse_lightning_indexer implementation."""

import pytest
import torch

from attn_gym.sparse import sparse_lightning_indexer
from attn_gym.testing.indexer import indexer_reference_scores


def _inputs(tokens=6, batch=2, seed=7):
    g = torch.Generator().manual_seed(seed)
    q = torch.randn(batch, tokens, 3, 8, generator=g, dtype=torch.float64).abs() + 0.05
    k = torch.randn(batch, tokens, 8, generator=g, dtype=torch.float64).abs() + 0.05
    w = torch.randn(batch, tokens, 3, generator=g, dtype=torch.float64)
    return q, k, w


def _oracle(q, k, w, candidates, topk):
    scores = indexer_reference_scores(q, k, w)
    c = scores.shape[-1]
    ids = torch.where((candidates >= 0) & (candidates < c), candidates, c)
    eligible = torch.zeros(*scores.shape[:-1], c + 1, dtype=torch.bool).scatter_(-1, ids, True)[..., :c]
    idx = scores.masked_fill(~eligible, float("-inf")).topk(min(topk, c), dim=-1).indices
    keep = eligible.gather(-1, idx)
    return [sorted(idx[b, t][keep[b, t]].tolist()) for b in range(scores.shape[0]) for t in range(scores.shape[1])]


def _assert_padded(actual, topk):
    assert actual.dtype == torch.int32
    for row in actual.reshape(-1, topk):
        count = int((row >= 0).sum())
        assert (row[:count] >= 0).all() and (row[count:] == -1).all() and (row[:count][1:] > row[:count][:-1]).all()


def test_dense_candidates_match_oracle():
    q, k, w = _inputs()
    candidates = torch.tensor(
        [
            [[0, 1, 3, -1], [2, 4, -1, -1], [0, 2, 4, 5], [1, 3, 5, -1], [3, 4, -1, -1], [0, 5, 2, -1]],
            [[5, 4, 3, 2], [0, 2, -1, -1], [1, 3, 3, 9], [4, 5, -1, -1], [0, 1, 2, 3], [-1, -1, -1, -1]],
        ],
        dtype=torch.int32,
    )
    actual = sparse_lightning_indexer(q, k, w, candidates, 3)
    expected = _oracle(q, k, w, candidates, 3)
    assert actual.reshape(-1, 3).tolist() == [row + [-1] * (3 - len(row)) for row in expected]
    torch.testing.assert_close(sparse_lightning_indexer(q, k, w, candidates.long(), 3), actual, rtol=0, atol=0)
    _assert_padded(actual, 3)


def test_packed_candidates_match_document_loop():
    lengths = [3, 0, 4]
    q, k, w = _inputs(tokens=sum(lengths) + 2, batch=1, seed=13)
    q_offsets, k_offsets = [0, 3, 3, 7], [0, 4, 4, 7]
    cu_q, cu_k = torch.tensor(q_offsets, dtype=torch.int32), torch.tensor(k_offsets, dtype=torch.int32)
    candidates = torch.full((1, q.shape[1], 4), -1, dtype=torch.int32)
    candidates[0, 0:3] = torch.tensor([[0, 1, 2, -1], [1, 2, -1, -1], [0, 2, 1, -1]], dtype=torch.int32)
    candidates[0, 3:7] = torch.tensor([[0, 1, 2, 3], [1, 3, -1, -1], [0, 2, 3, -1], [3, 1, 0, -1]], dtype=torch.int32)
    actual = sparse_lightning_indexer(q, k, w, candidates, 3, cu_seqlens=cu_q, cu_seqlens_k=cu_k)
    expected = []
    for qs, qe, ks, ke in zip(q_offsets, q_offsets[1:], k_offsets, k_offsets[1:]):
        if qs == qe:
            continue
        doc_actual = sparse_lightning_indexer(q[:, qs:qe], k[:, ks:ke], w[:, qs:qe], candidates[:, qs:qe], 3)
        expected.extend(doc_actual[0].tolist())
    assert actual[0, : q_offsets[-1]].tolist() == expected
    assert torch.all(actual[0, q_offsets[-1] :] == -1)
    _assert_padded(actual, 3)


def test_empty_candidates_and_zero_topk():
    q, k, w = _inputs(tokens=8)
    empty = torch.full((2, 8, 3), -1, dtype=torch.int32)
    assert torch.all(sparse_lightning_indexer(q, k, w, empty, 3) == -1)
    no_capacity = torch.empty(2, 8, 0, dtype=torch.int32)
    assert torch.all(sparse_lightning_indexer(q, k, w, no_capacity, 3) == -1)
    assert sparse_lightning_indexer(q, k, w, empty, 0).shape == (2, 8, 0)


def test_argument_validation():
    q, k, w = _inputs(tokens=8)
    candidates = torch.zeros(2, 8, 4, dtype=torch.int32)
    with pytest.raises(TypeError, match="torch.Tensor"):
        sparse_lightning_indexer(q, k, w, [[0]], 2)
    with pytest.raises(ValueError, match="shape"):
        sparse_lightning_indexer(q, k, w, candidates[..., None], 2)
    with pytest.raises(TypeError, match="int32 or int64"):
        sparse_lightning_indexer(q, k, w, candidates.float(), 2)
    with pytest.raises(ValueError, match="non-negative"):
        sparse_lightning_indexer(q, k, w, candidates, -1)
    with pytest.raises(NotImplementedError):
        sparse_lightning_indexer(q, k, w, candidates, 2, impl="fused")
