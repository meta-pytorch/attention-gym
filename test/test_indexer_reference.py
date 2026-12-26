"""Tests for the indexer reference implementations."""

from functools import partial

import pytest
import torch

from attn_gym.sparse import lightning_indexer, sparse_lightning_indexer
from attn_gym.testing.indexer import assert_indexer_selection, make_indexer_test_inputs


@pytest.mark.parametrize("dtype", [torch.float32, torch.float8_e4m3fn])
@pytest.mark.parametrize("packed", [False, True])
def test_basic_correctness(dtype, packed):
    """Tiny case with hardcoded expected winner.

    q[0,0,0,:] = [1, 0], one head, two candidates:
      k[0,0,:] = [1, 0]  -> dot = 1 -> relu = 1
      k[0,1,:] = [0, 1]  -> dot = 0 -> relu = 0
    score = w * relu(dot) / sqrt(H*D) -> candidate 0 wins.
    """
    q = torch.tensor([[[[1.0, 0.0]], [[0.0, 1.0]]]])  # [1,2,1,2]
    k = torch.tensor([[[1.0, 0.0], [0.0, 1.0]]])  # [1,2,2]
    w = torch.tensor([[[1.0], [1.0]]])  # [1,2,1]

    offsets = torch.tensor([0, 2], dtype=torch.int32)
    metadata = {"cu_seqlens": offsets, "cu_seqlens_k": offsets} if packed else {}
    actual = lightning_indexer(q.to(dtype), k.to(dtype), w.to(dtype), 1, impl="reference", **metadata)

    assert actual.shape == (1, 2, 1)
    # t=0: dot with k0=1, k1=0 -> winner is 0
    assert actual[0, 0, 0].item() == 0
    # t=1: dot with k0=0, k1=1 -> winner is 1
    assert actual[0, 1, 0].item() == 1


@pytest.mark.parametrize(
    "batch,tokens,heads,dim,topk,causal,ratio,dtype",
    [
        pytest.param(1, 4, 2, 3, 3, True, 1, torch.float32, id="causal-prefix"),
        pytest.param(2, 6, 4, 8, 3, False, 1, torch.float32, id="dense-batch"),
        # Only two complete windows: tokens 8 and 9 form no new candidate.
        pytest.param(1, 10, 2, 8, 2, True, 4, torch.float64, id="incomplete-window"),
    ],
)
def test_reference_selection(batch, tokens, heads, dim, topk, causal, ratio, dtype):
    inputs = make_indexer_test_inputs(tokens, heads, dim, dtype, batch=batch, compress_ratio=ratio, device="cpu")
    actual = lightning_indexer(*inputs, topk, causal=causal, compress_ratio=ratio, impl="reference")
    assert_indexer_selection(actual, *inputs, topk, causal, ratio)


def test_compressed_candidates_rank_within_visible_prefix():
    """Selection ranks by score among the visible candidates, not merely masks them."""
    torch.manual_seed(1)
    T, ratio = 13, 4
    q = torch.randn(1, T, 2, 8, dtype=torch.float64)
    k = torch.randn(1, T // ratio, 8, dtype=torch.float64)
    w = torch.randn(1, T, 2, dtype=torch.float64).abs() + 0.25
    scores = (torch.einsum("bthd,bsd->bths", q, k).relu() * w.unsqueeze(-1)).sum(2)[0]

    actual = lightning_indexer(q, k, w, 1, causal=True, compress_ratio=ratio, impl="reference")

    assert actual[0, 7, 0] == scores[7, :2].argmax()
    assert actual[0, 11, 0] == scores[11, :3].argmax()
    assert actual[0, 12, 0] == scores[12, :3].argmax()


@pytest.mark.parametrize(
    "kwargs,candidates,error,message",
    [
        ({"causal": True, "compress_ratio": 4}, 3, ValueError, "S = T // compress_ratio"),
        ({"causal": True, "compress_ratio": 3}, 2, ValueError, "S = T // compress_ratio"),
        ({"compress_ratio": 4}, 2, ValueError, "pass causal=True"),
        ({"causal": True, "compress_ratio": 0}, 2, ValueError, "must be positive"),
        ({"causal": True, "compress_ratio": 4.0}, 2, TypeError, "Python int"),
        ({"causal": True}, 2, ValueError, "S = T // compress_ratio"),
    ],
    ids=["too_many", "not_ratio", "noncausal", "zero", "float", "square_required"],
)
def test_compress_ratio_validation(kwargs, candidates, error, message):
    """Reject mismatched candidate counts, noncausal ratios, and non-int ratios."""
    q = torch.randn(1, 10, 2, 8)
    k = torch.randn(1, candidates, 8)
    w = torch.randn(1, 10, 2)
    with pytest.raises(error, match=message):
        lightning_indexer(q, k, w, 1, impl="reference", **kwargs)


@pytest.mark.parametrize(
    "k_shape,w_shape,message",
    [((2, 10, 8), (1, 10, 2), "k must have shape"), ((1, 10, 8), (1, 10, 3), "weights must have shape")],
    ids=["k_batch", "weights_heads"],
)
def test_operand_shapes_must_agree(k_shape, w_shape, message):
    with pytest.raises(ValueError, match=message):
        lightning_indexer(torch.randn(1, 10, 2, 8), torch.randn(k_shape), torch.randn(w_shape), 1, impl="reference")


@pytest.mark.parametrize("name", ["cu_seqlens", "cu_seqlens_k"])
@pytest.mark.parametrize("impl", ["reference", "fused"])
def test_non_tensor_offsets_are_named(name, impl):
    """The fused operator's schema would reject a non-tensor offset without naming it."""
    q, k, weights = torch.zeros(1, 4, 2, 16), torch.zeros(1, 4, 16), torch.ones(1, 4, 2)
    offsets = {key: torch.tensor([0, 4], dtype=torch.int32) for key in ("cu_seqlens", "cu_seqlens_k")}
    offsets[name] = [0, 4]
    with pytest.raises(TypeError, match=f"{name} must be a torch.Tensor"):
        lightning_indexer(q, k, weights, 2, **offsets, impl=impl)


def _inputs(tokens=10, *, batch=2, ratio=1, seed=0):
    return make_indexer_test_inputs(
        tokens, 3, 8, torch.float64, batch=batch, compress_ratio=ratio, device="cpu", seed=seed
    )


_source = partial(lightning_indexer, impl="reference")
_sparse = partial(sparse_lightning_indexer, impl="reference")


def test_candidate_blocks_pin_and_unrestricted_indices():
    q = torch.ones(1, 8, 1, 1, dtype=torch.float64)
    w = torch.ones(1, 8, 1, dtype=torch.float64)
    k = torch.tensor([10.0, 1.0, 5.0, 1.0, 4.0, 1.0, 3.0, 1.0], dtype=torch.float64).view(1, 8, 1)
    out = _source(q, k, w, 2, candidate_topk_blocks=1, index_block_size=2, causal=True)
    assert out[1][0, 5].tolist() == [4, 5] and out[1][0, 7].tolist() == [6, 7] and out[0][0, 7].tolist() == [0, 2]
    assert _source(q, k, w, 2, candidate_topk_blocks=1, index_block_size=2, causal=False)[1][0, 7].tolist() == [0, 1]
    out = _source(q, k, w, 2, candidate_topk_blocks=2, index_block_size=2, causal=True)
    assert out[1][0, 4].tolist() == [0, 1, 4, -1] and out[1][0, 5].tolist() == [0, 1, 4, 5]


@pytest.mark.parametrize("causal,ratio,seqused,counts", [(True, 2, 6, [1, 2, 2, 3]), (False, 1, 3, [3, 3, 3, 3])])
def test_packed_seqused_visibility(causal, ratio, seqused, counts):
    tokens, span = 4, 8
    q = torch.ones(1, tokens, 1, 1, dtype=torch.float64)
    w = torch.ones(1, tokens, 1, dtype=torch.float64)
    k = torch.arange(1, span + 1, dtype=torch.float64).view(1, span, 1)
    kw = dict(candidate_topk_blocks=4, index_block_size=2, causal=causal, compress_ratio=ratio)
    cu, ck = torch.tensor([0, tokens], dtype=torch.int32), torch.tensor([0, span], dtype=torch.int32)
    _, cand = _source(
        q, k, w, 4, cu_seqlens=cu, cu_seqlens_k=ck, seqused_k=torch.tensor([seqused], dtype=torch.int32), **kw
    )
    for row, count in zip(cand[0], counts):
        assert row[:count].tolist() == list(range(count)) and torch.all(row[count:] == -1)


def test_sparse_lightning_indexer_dense_and_packed():
    q = torch.ones(1, 4, 1, 1, dtype=torch.float64)
    w = torch.ones(1, 4, 1, dtype=torch.float64)
    k = torch.tensor([10.0, 1.0, 5.0, 1.0, 4.0, 1.0, 3.0, 1.0], dtype=torch.float64).view(1, 8, 1)
    c = torch.tensor([[[0, 2, -1, -1], [1, 3, 3, 9], [0, 4, 2, -1], [-1, -1, -1, -1]]], dtype=torch.int32)
    expected = [[[0, 2], [1, 3], [0, 2], [-1, -1]]]
    assert _sparse(q, k, w, c, 2).tolist() == expected
    cu_q, cu_k = torch.tensor([0, 2, 4], dtype=torch.int32), torch.tensor([0, 4, 8], dtype=torch.int32)
    assert _sparse(q, k, w, c, 2, cu_seqlens=cu_q, cu_seqlens_k=cu_k).tolist() == expected
    assert torch.all(_sparse(q, k, w, torch.full((1, 4, 1), -1, dtype=torch.int32), 2) == -1)
    assert _sparse(q, k, w, c, 0).shape == (1, 4, 0)


def test_new_indexer_validation():
    q, k, w = _inputs(tokens=8, batch=1)
    cu = torch.tensor([0, 4, 8], dtype=torch.int32)
    with pytest.raises(ValueError, match="non-negative"):
        lightning_indexer(q, k, w, 2, cu_seqlens=cu, cu_seqlens_k=cu, impl="reference", candidate_topk_blocks=-1)
    with pytest.raises(ValueError, match="requires packed"):
        lightning_indexer(q, k, w, 2, seqused_k=torch.full((2,), 8, dtype=torch.int32), impl="reference")
    with pytest.raises(NotImplementedError):
        lightning_indexer(q, k, w, 2, candidate_topk_blocks=2, causal=True, impl="fused")
    with pytest.raises(NotImplementedError):
        sparse_lightning_indexer(q, k, w, torch.zeros(1, 8, 4, dtype=torch.int32), 2)
