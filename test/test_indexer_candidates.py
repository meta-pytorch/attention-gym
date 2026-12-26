"""Tests for lightning_indexer seqused_k and candidate-index support."""

import pytest
import torch
import torch.nn.functional as F

from attn_gym.sparse import lightning_indexer
from attn_gym.testing.indexer import indexer_reference_scores


def _source(q, k, w, topk, **kwargs):
    out = lightning_indexer(q, k, w, topk, impl="reference", **kwargs)
    assert type(out) is tuple
    return out


def _dense_inputs(batch=2, tokens=10, candidates=None, *, seed=0, heads=3, dim=8):
    g = torch.Generator().manual_seed(seed)
    candidates = tokens if candidates is None else candidates
    q = torch.randn(batch, tokens, heads, dim, generator=g, dtype=torch.float64).abs() + 0.05
    k = torch.randn(batch, candidates, dim, generator=g, dtype=torch.float64).abs() + 0.05
    w = torch.randn(batch, tokens, heads, generator=g, dtype=torch.float64)
    return q, k, w


def _expected_candidates(q, k, w, capacity, block_size, causal, ratio):
    """Vectorized oracle for the candidate positions returned by lightning_indexer."""
    scores = indexer_reference_scores(q, k, w)
    batch, tokens, candidates = scores.shape
    counts = (
        (torch.arange(1, tokens + 1) // ratio).clamp_max(candidates) if causal else torch.full((tokens,), candidates)
    ).expand(batch, -1)
    width = capacity * block_size
    if candidates == 0:
        return torch.full((batch, tokens, width), -1, dtype=torch.int32)
    visible = torch.arange(candidates)[None, None, :] < counts[:, :, None]
    masked = scores.masked_fill(~visible, float("-inf"))
    num_blocks = (candidates + block_size - 1) // block_size
    padding = (-candidates) % block_size
    padded = F.pad(masked, (0, padding), value=float("-inf")) if padding else masked
    block_scores = padded.reshape(batch, tokens, num_blocks, block_size).amax(-1)
    if causal:
        last = ((counts - 1).clamp_min(0) // block_size).clamp(max=num_blocks - 1)
        pinned = torch.zeros(batch, tokens, num_blocks, dtype=torch.bool).scatter_(
            2, last[:, :, None], (counts > 0)[:, :, None]
        )
        block_scores = block_scores.masked_fill(pinned, float("inf"))
    top = block_scores.topk(min(capacity, num_blocks), dim=-1)
    selected = torch.zeros(batch, tokens, num_blocks, dtype=torch.bool).scatter_(
        2, top.indices, top.values > float("-inf")
    )
    positions = selected.repeat_interleave(block_size, -1)[:, :, :candidates] & visible
    ordered = torch.where(positions, torch.arange(candidates)[None, None, :], candidates).sort(-1).values
    output = ordered[:, :, :width] if width <= candidates else F.pad(ordered, (0, width - candidates), value=candidates)
    return torch.where(output < candidates, output, -1).int()


@pytest.mark.parametrize(
    "tokens,ratio,causal,capacity,block_size,topk",
    [(8, 1, True, 2, 2, 3), (13, 4, True, 2, 3, 4), (10, 1, False, 3, 2, 4)],
    ids=["causal", "compressed", "noncausal"],
)
def test_candidate_indices_match_expected(tokens, ratio, causal, capacity, block_size, topk):
    q, k, w = _dense_inputs(tokens=tokens, candidates=tokens // ratio, seed=1)
    out = _source(
        q,
        k,
        w,
        topk,
        candidate_topk_blocks=capacity,
        index_block_size=block_size,
        causal=causal,
        compress_ratio=ratio,
    )
    assert torch.equal(out[1], _expected_candidates(q, k, w, capacity, block_size, causal, ratio))
    flat = lightning_indexer(q, k, w, topk, causal=causal, compress_ratio=ratio, impl="reference")
    torch.testing.assert_close(out[0].sort(-1).values, flat.sort(-1).values, rtol=0, atol=0)


def test_pinned_partial_block_and_unrestricted_indices():
    q = torch.ones(1, 8, 1, 1, dtype=torch.float64)
    w = torch.ones(1, 8, 1, dtype=torch.float64)
    k = torch.tensor([100.0, 1.0, 1.0, 1.0, 99.0, 98.0, 97.0, 96.0], dtype=torch.float64).view(1, 8, 1)
    source = _source(q, k, w, 3, candidate_topk_blocks=1, index_block_size=4, causal=True)
    assert source[1][0, 1].tolist() == [0, 1, -1, -1]
    assert source[1][0, 7].tolist() == [4, 5, 6, 7]
    assert source[0][0, 7].tolist() == [0, 4, 5]
    noncausal = _source(q, k, w, 3, candidate_topk_blocks=1, index_block_size=4, causal=False)
    assert noncausal[1][0, 7].tolist() == [0, 1, 2, 3]


def test_packed_seqused_candidate_output():
    lengths_q, seqused_lens, spans = [2, 0, 3], [6, 4, 9], [6, 4, 9]
    capacity, block_size, topk = 2, 2, 4
    tokens = sum(lengths_q) + 2
    g = torch.Generator().manual_seed(11)
    heads, dim = 3, 8
    q = torch.randn(1, tokens, heads, dim, generator=g, dtype=torch.float64).abs() + 0.05
    w = torch.randn(1, tokens, heads, generator=g, dtype=torch.float64)
    q_offsets = [0, *torch.tensor(lengths_q).cumsum(0).tolist()]
    k_offsets = [0, *torch.tensor(spans).cumsum(0).tolist()]
    k = torch.randn(1, k_offsets[-1] + 2, dim, generator=g, dtype=torch.float64).abs() + 0.05
    k[:, k_offsets[-1] :] = float("nan")
    cu_q, cu_k = torch.tensor(q_offsets, dtype=torch.int32), torch.tensor(k_offsets, dtype=torch.int32)
    seqused_k = torch.tensor(seqused_lens, dtype=torch.int32)
    source = _source(
        q,
        k,
        w,
        topk,
        candidate_topk_blocks=capacity,
        index_block_size=block_size,
        causal=True,
        cu_seqlens=cu_q,
        cu_seqlens_k=cu_k,
        seqused_k=seqused_k,
    )
    expected_indices, expected_candidates = [], []
    for doc, length_q in enumerate(lengths_q):
        qs, qe = q_offsets[doc], q_offsets[doc + 1]
        ks, ke = k_offsets[doc], k_offsets[doc + 1]
        if qs == qe:
            continue
        doc_out = _source(
            q[:, qs:qe],
            k[:, ks:ke],
            w[:, qs:qe],
            topk,
            candidate_topk_blocks=capacity,
            index_block_size=block_size,
            causal=True,
            cu_seqlens=torch.tensor([0, qe - qs], dtype=torch.int32),
            cu_seqlens_k=torch.tensor([0, ke - ks], dtype=torch.int32),
            seqused_k=seqused_k[doc : doc + 1],
        )
        expected_indices.extend(doc_out[0][0].tolist())
        expected_candidates.extend(doc_out[1][0].tolist())
    endpoint = q_offsets[-1]
    assert source[0][0, :endpoint].tolist() == expected_indices
    assert source[1][0, :endpoint].tolist() == expected_candidates
    assert torch.all(source[0][0, endpoint:] == -1) and torch.all(source[1][0, endpoint:] == -1)


@pytest.mark.parametrize(
    "causal,ratio,seqused,counts",
    [(True, 2, 6, [1, 2, 2, 3]), (False, 1, 3, [3, 3, 3, 3])],
)
def test_packed_seqused_compression_cap(causal, ratio, seqused, counts):
    tokens, span = 4, 8
    q = torch.ones(1, tokens, 1, 1, dtype=torch.float64)
    k = torch.arange(1, span + 1, dtype=torch.float64).view(1, span, 1)
    w = torch.ones(1, tokens, 1, dtype=torch.float64)
    _, candidates = _source(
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
    q, k, w = _dense_inputs(tokens=8, seed=12)
    out = _source(q, k, w, 3, candidate_topk_blocks=2, index_block_size=2, causal=True)
    assert out[0].shape == (2, 8, 3) and out[1].shape == (2, 8, 4)
    assert out[0].dtype == out[1].dtype == torch.int32
    assert isinstance(lightning_indexer(q, k, w, 3, causal=True, impl="reference"), torch.Tensor)
    zero_topk = _source(q, k, w, 0, candidate_topk_blocks=2, index_block_size=2, causal=True)
    assert zero_topk[0].shape == (2, 8, 0) and zero_topk[1].shape == (2, 8, 4)
    no_candidates = _source(q, k, w, 3, candidate_topk_blocks=0, index_block_size=2, causal=True)
    assert no_candidates[0].shape == (2, 8, 3) and no_candidates[1].shape == (2, 8, 0)


def test_candidate_and_seqused_validation():
    q, k, w = _dense_inputs(tokens=8, batch=1)
    q2, k2, w2 = _dense_inputs(tokens=8)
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
    with pytest.raises(NotImplementedError):
        lightning_indexer(q, k, w, 2, candidate_topk_blocks=2, causal=True, impl="fused")
    with pytest.raises(NotImplementedError):
        lightning_indexer(
            q,
            k,
            w,
            2,
            seqused_k=torch.full((2,), 8, dtype=torch.int32),
            cu_seqlens=cu,
            cu_seqlens_k=cu,
            impl="fused",
        )
