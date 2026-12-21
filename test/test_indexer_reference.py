"""Tests for the indexer reference implementation."""

import pytest
import torch

from attn_gym.sparse.indexer import lightning_indexer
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
