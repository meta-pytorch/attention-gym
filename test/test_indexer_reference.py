"""Tests for the indexer reference implementations."""

from functools import partial

import pytest
import torch
import torch.nn.functional as F

from attn_gym.sparse import IndexerAuxRequest, IndexerAux, lightning_indexer, sparse_lightning_indexer
from attn_gym.testing.indexer import assert_indexer_selection, indexer_reference_scores, make_indexer_test_inputs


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


def _candidates(*args, **kwargs):
    indices, aux = lightning_indexer(
        *args, impl="reference", return_aux=IndexerAuxRequest(candidate_indices=True), **kwargs
    )
    return indices, aux.candidate_indices


def _expected_candidates(q, k, w, capacity, block_size, causal, ratio):
    """Vectorized oracle for lightning_indexer candidate positions."""
    scores = indexer_reference_scores(q, k, w)
    b, t, s = scores.shape
    counts = ((torch.arange(1, t + 1) // ratio).clamp_max(s) if causal else torch.full((t,), s)).expand(b, -1)
    width = capacity * block_size
    if s == 0:
        return torch.full((b, t, width), -1, dtype=torch.int32)
    visible = torch.arange(s)[None, None, :] < counts[:, :, None]
    masked = scores.masked_fill(~visible, -float("inf"))
    nb = -(-s // block_size)
    block = F.pad(masked, (0, -s % block_size), value=-float("inf")).reshape(b, t, nb, block_size).amax(-1)
    if causal:
        last = ((counts - 1).clamp_min(0) // block_size).clamp(max=nb - 1)
        pin = torch.zeros(b, t, nb, dtype=torch.bool).scatter_(2, last[:, :, None], counts[:, :, None] > 0)
        block = block.masked_fill(pin, float("inf"))
    top = block.topk(min(capacity, nb), dim=-1)
    keep = torch.zeros_like(block, dtype=torch.bool).scatter_(2, top.indices, top.values > -float("inf"))
    pos = keep.repeat_interleave(block_size, -1)[:, :, :s] & visible
    order = torch.where(pos, torch.arange(s)[None, None, :], s).sort(-1).values
    order = F.pad(order, (0, max(0, width - s)), value=s) if width > s else order[..., :width]
    return torch.where(order < s, order, -1).int()


def _oracle(q, k, w, candidates, topk):
    scores = indexer_reference_scores(q, k, w)
    c = scores.shape[-1]
    ids = torch.where((candidates >= 0) & (candidates < c), candidates, c)
    eligible = torch.zeros(*scores.shape[:-1], c + 1, dtype=torch.bool).scatter_(-1, ids, True)[..., :c]
    idx = scores.masked_fill(~eligible, -float("inf")).topk(min(topk, c), dim=-1).indices
    keep = eligible.gather(-1, idx)
    return [sorted(idx[b, t][keep[b, t]].tolist()) for b in range(scores.shape[0]) for t in range(scores.shape[1])]


def _assert_padded(actual, topk):
    assert actual.dtype == torch.int32
    for row in actual.reshape(-1, topk):
        n = int((row >= 0).sum())
        assert (row[:n] >= 0).all() and (row[n:] == -1).all() and (row[:n][1:] > row[:n][:-1]).all()


@pytest.mark.parametrize(
    "tokens,ratio,causal,capacity,block_size,topk",
    [(8, 1, True, 2, 2, 3), (13, 4, True, 2, 3, 4), (10, 1, False, 3, 2, 4)],
    ids=["causal", "compressed", "noncausal"],
)
def test_candidate_indices_match_expected(tokens, ratio, causal, capacity, block_size, topk):
    q, k, w = _inputs(tokens=tokens, ratio=ratio, seed=1)
    out = _candidates(
        q, k, w, topk, candidate_topk_blocks=capacity, index_block_size=block_size, causal=causal, compress_ratio=ratio
    )
    assert torch.equal(out[1], _expected_candidates(q, k, w, capacity, block_size, causal, ratio))
    flat = lightning_indexer(q, k, w, topk, causal=causal, compress_ratio=ratio, impl="reference")
    torch.testing.assert_close(out[0].sort(-1).values, flat.sort(-1).values, rtol=0, atol=0)


def test_pinned_partial_block_and_unrestricted_indices():
    q = torch.ones(1, 8, 1, 1, dtype=torch.float64)
    w = torch.ones(1, 8, 1, dtype=torch.float64)
    k = torch.tensor([100.0, 1.0, 1.0, 1.0, 99.0, 98.0, 97.0, 96.0], dtype=torch.float64).view(1, 8, 1)
    source = _candidates(q, k, w, 3, candidate_topk_blocks=1, index_block_size=4, causal=True)
    assert source[1][0, 1].tolist() == [0, 1, -1, -1] and source[1][0, 7].tolist() == [4, 5, 6, 7]
    assert source[0][0, 7].tolist() == [0, 4, 5]
    noncausal = _candidates(q, k, w, 3, candidate_topk_blocks=1, index_block_size=4, causal=False)
    assert noncausal[1][0, 7].tolist() == [0, 1, 2, 3]


def test_packed_seqused_candidate_output():
    lengths_q, seqused_lens, spans = [2, 0, 3], [6, 4, 9], [6, 4, 9]
    capacity, block_size, topk = 2, 2, 4
    g = torch.Generator().manual_seed(11)
    q = torch.randn(1, sum(lengths_q) + 2, 3, 8, generator=g, dtype=torch.float64).abs() + 0.05
    w = torch.randn(1, q.shape[1], 3, generator=g, dtype=torch.float64)
    q_offsets = [0, *torch.tensor(lengths_q).cumsum(0).tolist()]
    k_offsets = [0, *torch.tensor(spans).cumsum(0).tolist()]
    k = torch.randn(1, k_offsets[-1] + 2, 8, generator=g, dtype=torch.float64).abs() + 0.05
    k[:, k_offsets[-1] :] = float("nan")
    cu_q, cu_k = torch.tensor(q_offsets, dtype=torch.int32), torch.tensor(k_offsets, dtype=torch.int32)
    seqused_k = torch.tensor(seqused_lens, dtype=torch.int32)
    opts = dict(candidate_topk_blocks=capacity, index_block_size=block_size, causal=True)
    source = _candidates(q, k, w, topk, cu_seqlens=cu_q, cu_seqlens_k=cu_k, seqused_k=seqused_k, **opts)
    expected = ([], [])
    for i, n in enumerate(lengths_q):
        if n == 0:
            continue
        qs, ks = q_offsets[i], k_offsets[i]
        doc = _candidates(
            q[:, qs : qs + n],
            k[:, ks : k_offsets[i + 1]],
            w[:, qs : qs + n],
            topk,
            cu_seqlens=torch.tensor([0, n], dtype=torch.int32),
            cu_seqlens_k=torch.tensor([0, k_offsets[i + 1] - ks], dtype=torch.int32),
            seqused_k=seqused_k[i : i + 1],
            **opts,
        )
        for target, got in zip(expected, doc):
            target.extend(got[0].tolist())
    end = q_offsets[-1]
    assert source[0][0, :end].tolist() == expected[0] and source[1][0, :end].tolist() == expected[1]
    assert torch.all(source[0][0, end:] == -1) and torch.all(source[1][0, end:] == -1)


@pytest.mark.parametrize("causal,ratio,seqused,counts", [(True, 2, 6, [1, 2, 2, 3]), (False, 1, 3, [3, 3, 3, 3])])
def test_packed_seqused_compression_cap(causal, ratio, seqused, counts):
    tokens, span = 4, 8
    q = torch.ones(1, tokens, 1, 1, dtype=torch.float64)
    w = torch.ones(1, tokens, 1, dtype=torch.float64)
    k = torch.arange(1, span + 1, dtype=torch.float64).view(1, span, 1)
    _, candidates = _candidates(
        q,
        k,
        w,
        4,
        candidate_topk_blocks=4,
        index_block_size=2,
        causal=causal,
        compress_ratio=ratio,
        cu_seqlens=torch.tensor([0, tokens], dtype=torch.int32),
        cu_seqlens_k=torch.tensor([0, span], dtype=torch.int32),
        seqused_k=torch.tensor([seqused], dtype=torch.int32),
    )
    for row, count in zip(candidates[0], counts):
        assert row[:count].tolist() == list(range(count)) and torch.all(row[count:] == -1)


def test_candidate_output_shape_and_default_return():
    q, k, w = _inputs(tokens=8, seed=12)
    assert isinstance(lightning_indexer(q, k, w, 3, causal=True, impl="reference"), torch.Tensor)
    request = IndexerAuxRequest(candidate_indices=True)
    indices, aux = _source(q, k, w, 3, candidate_topk_blocks=2, index_block_size=2, causal=True, return_aux=request)
    assert isinstance(aux, IndexerAux)
    assert indices.shape == (2, 8, 3) and aux.candidate_indices.shape == (2, 8, 4)
    assert indices.dtype == aux.candidate_indices.dtype == torch.int32
    _, no_candidates = _source(q, k, w, 3, causal=True, return_aux=IndexerAuxRequest())
    assert no_candidates.candidate_indices is None
    zero = _candidates(q, k, w, 0, candidate_topk_blocks=2, index_block_size=2, causal=True)
    none = _candidates(q, k, w, 3, candidate_topk_blocks=0, index_block_size=2, causal=True)
    assert zero[0].shape == (2, 8, 0) and zero[1].shape == (2, 8, 4)
    assert none[0].shape == (2, 8, 3) and none[1].shape == (2, 8, 0)
    with pytest.raises(ValueError, match="requires return_aux"):
        _source(q, k, w, 3, candidate_topk_blocks=2, index_block_size=2, causal=True)


def test_candidate_and_seqused_validation():
    q, k, w = _inputs(tokens=8, batch=1)
    q2, k2, w2 = _inputs(tokens=8)
    cu = torch.tensor([0, 4, 8], dtype=torch.int32)

    def check(exc, match, **kwargs):
        with pytest.raises(exc, match=match):
            lightning_indexer(q, k, w, 2, cu_seqlens=cu, cu_seqlens_k=cu, impl="reference", **kwargs)

    check(ValueError, "non-negative", candidate_topk_blocks=-1)
    check(ValueError, "positive", candidate_topk_blocks=2, index_block_size=0)
    with pytest.raises(ValueError, match="requires packed"):
        lightning_indexer(q2, k2, w2, 2, seqused_k=torch.full((2,), 8, dtype=torch.int32), impl="reference")
    check(ValueError, r"shape \[2\]", seqused_k=torch.full((3,), 8, dtype=torch.int32))
    check(TypeError, "dtype int32", seqused_k=torch.full((2,), 8, dtype=torch.int64))
    check(ValueError, "contiguous", seqused_k=torch.arange(4, dtype=torch.int32)[::2])
    check(TypeError, "causal must be a bool", causal=None)
    check(TypeError, "compress_ratio must be a Python int", compress_ratio=None)
    for kwargs in (
        dict(candidate_topk_blocks=2, causal=True, return_aux=IndexerAuxRequest(candidate_indices=True)),
        dict(seqused_k=torch.full((2,), 8, dtype=torch.int32)),
    ):
        with pytest.raises(NotImplementedError):
            lightning_indexer(q, k, w, 2, cu_seqlens=cu, cu_seqlens_k=cu, impl="fused", **kwargs)


def test_dense_candidates_match_oracle():
    q, k, w = _inputs(tokens=6, seed=7)
    candidates = torch.tensor(
        [
            [[0, 1, 3, -1], [2, 4, -1, -1], [0, 2, 4, 5], [1, 3, 5, -1], [3, 4, -1, -1], [0, 5, 2, -1]],
            [[5, 4, 3, 2], [0, 2, -1, -1], [1, 3, 3, 9], [4, 5, -1, -1], [0, 1, 2, 3], [-1, -1, -1, -1]],
        ],
        dtype=torch.int32,
    )
    actual = _sparse(q, k, w, candidates, 3)
    expected = _oracle(q, k, w, candidates, 3)
    assert actual.reshape(-1, 3).tolist() == [row + [-1] * (3 - len(row)) for row in expected]
    torch.testing.assert_close(_sparse(q, k, w, candidates.long(), 3), actual, rtol=0, atol=0)
    _assert_padded(actual, 3)


def test_packed_candidates_match_document_loop():
    lengths = [3, 0, 4]
    q, k, w = _inputs(tokens=sum(lengths) + 2, batch=1, seed=13)
    q_offsets, k_offsets = [0, 3, 3, 7], [0, 4, 4, 7]
    cu_q, cu_k = torch.tensor(q_offsets, dtype=torch.int32), torch.tensor(k_offsets, dtype=torch.int32)
    candidates = torch.full((1, q.shape[1], 4), -1, dtype=torch.int32)
    candidates[0, 0:3] = torch.tensor([[0, 1, 2, -1], [1, 2, -1, -1], [0, 2, 1, -1]], dtype=torch.int32)
    candidates[0, 3:7] = torch.tensor([[0, 1, 2, 3], [1, 3, -1, -1], [0, 2, 3, -1], [3, 1, 0, -1]], dtype=torch.int32)
    actual = _sparse(q, k, w, candidates, 3, cu_seqlens=cu_q, cu_seqlens_k=cu_k)
    expected = []
    for qs, qe, ks, ke in zip(q_offsets, q_offsets[1:], k_offsets, k_offsets[1:]):
        if qs != qe:
            expected.extend(_sparse(q[:, qs:qe], k[:, ks:ke], w[:, qs:qe], candidates[:, qs:qe], 3)[0].tolist())
    assert actual[0, : q_offsets[-1]].tolist() == expected and torch.all(actual[0, q_offsets[-1] :] == -1)
    _assert_padded(actual, 3)


def test_empty_candidates_and_zero_topk():
    q, k, w = _inputs(tokens=8, seed=7)
    empty = torch.full((2, 8, 3), -1, dtype=torch.int32)
    assert torch.all(_sparse(q, k, w, empty, 3) == -1) and torch.all(
        _sparse(q, k, w, empty.new_empty(2, 8, 0), 3) == -1
    )
    assert _sparse(q, k, w, empty, 0).shape == (2, 8, 0)


def test_candidate_output_matches_consumer_oracle():
    q, k, w = _inputs(tokens=8, batch=1, seed=17)
    _, candidates = _candidates(q, k, w, 3, causal=True, candidate_topk_blocks=2, index_block_size=2)
    actual = _sparse(q, k, w, candidates, 3)
    expected = _oracle(q, k, w, candidates, 3)
    assert actual.reshape(-1, 3).tolist() == [row + [-1] * (3 - len(row)) for row in expected]


def test_packed_seqused_candidate_handoff():
    lengths, seqused = [3, 0, 4], [5, 2, 6]
    q, k, w = _inputs(tokens=sum(lengths) + 2, batch=1, seed=19)
    q_offsets, k_offsets = [0, 3, 3, 7], [0, 2, 2, 6]
    cu_q, cu_k = torch.tensor(q_offsets, dtype=torch.int32), torch.tensor(k_offsets, dtype=torch.int32)
    _, candidates = _candidates(
        q,
        k,
        w,
        3,
        causal=True,
        candidate_topk_blocks=1,
        index_block_size=2,
        cu_seqlens=cu_q,
        cu_seqlens_k=cu_k,
        seqused_k=torch.tensor(seqused, dtype=torch.int32),
    )
    actual = _sparse(q, k, w, candidates, 3, cu_seqlens=cu_q, cu_seqlens_k=cu_k)
    expected = []
    for qs, qe, ks, ke in zip(q_offsets, q_offsets[1:], k_offsets, k_offsets[1:]):
        if qs != qe:
            expected.extend(
                row + [-1] * (3 - len(row))
                for row in _oracle(q[:, qs:qe], k[:, ks:ke], w[:, qs:qe], candidates[:, qs:qe], 3)
            )
    assert actual[0, : q_offsets[-1]].tolist() == expected and torch.all(actual[0, q_offsets[-1] :] == -1)


def test_argument_validation():
    q, k, w = _inputs(tokens=8, seed=7)
    candidates = torch.zeros(2, 8, 4, dtype=torch.int32)
    with pytest.raises(TypeError, match="torch.Tensor"):
        sparse_lightning_indexer(q, k, w, [[0]], 2)
    with pytest.raises(ValueError, match="shape"):
        sparse_lightning_indexer(q, k, w, candidates[..., None], 2)
    with pytest.raises(TypeError, match="int32 or int64"):
        sparse_lightning_indexer(q, k, w, candidates.float(), 2)
    with pytest.raises(ValueError, match="non-negative"):
        sparse_lightning_indexer(q, k, w, candidates, -1)
    assert sparse_lightning_indexer(q, k, w, candidates, 2).shape == (2, 8, 2)
    with pytest.raises(NotImplementedError):
        sparse_lightning_indexer(q, k, w, candidates, 2, impl="fused")
