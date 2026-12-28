"""Tests for packed query chunks with ``seqused_k``."""

import pytest
import torch

from attn_gym.sparse import lightning_indexer
from attn_gym.testing.indexer import make_indexer_test_inputs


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
        assert row[row >= 0].sort().values.tolist() == list(range(count))
        assert int((row >= 0).sum()) == count


def test_packed_seqused_matches_document_loop():
    lengths_q, seqused_lens, spans = [2, 0, 3], [6, 4, 9], [6, 4, 9]
    g = torch.Generator().manual_seed(11)
    q = torch.randn(1, sum(lengths_q) + 2, 3, 8, generator=g, dtype=torch.float64).abs() + 0.05
    w = torch.randn(1, q.shape[1], 3, generator=g, dtype=torch.float64)
    q_offsets = [0, *torch.tensor(lengths_q).cumsum(0).tolist()]
    k_offsets = [0, *torch.tensor(spans).cumsum(0).tolist()]
    k = torch.randn(1, k_offsets[-1] + 2, 8, generator=g, dtype=torch.float64).abs() + 0.05
    k[:, k_offsets[-1] :] = float("nan")
    cu_q, cu_k = torch.tensor(q_offsets, dtype=torch.int32), torch.tensor(k_offsets, dtype=torch.int32)
    seqused_k = torch.tensor(seqused_lens, dtype=torch.int32)
    actual = lightning_indexer(
        q,
        k,
        w,
        4,
        causal=True,
        cu_seqlens=cu_q,
        cu_seqlens_k=cu_k,
        seqused_k=seqused_k,
        impl="reference",
    )
    expected = []
    for i, n in enumerate(lengths_q):
        if n == 0:
            continue
        qs, ks = q_offsets[i], k_offsets[i]
        span = k_offsets[i + 1] - ks
        doc = lightning_indexer(
            q[:, qs : qs + n],
            k[:, ks : k_offsets[i + 1]],
            w[:, qs : qs + n],
            4,
            causal=True,
            cu_seqlens=torch.tensor([0, n], dtype=torch.int32),
            cu_seqlens_k=torch.tensor([0, span], dtype=torch.int32),
            seqused_k=seqused_k[i : i + 1],
            impl="reference",
        )
        expected.extend(doc[0].tolist())
    end = q_offsets[-1]
    assert actual[0, :end].tolist() == expected and torch.all(actual[0, end:] == -1)


def test_seqused_k_validation():
    q, k, w = make_indexer_test_inputs(8, 3, 8, torch.float64, batch=1, device="cpu")
    cu = torch.tensor([0, 4, 8], dtype=torch.int32)

    with pytest.raises(ValueError, match="requires packed"):
        lightning_indexer(q, k, w, 2, seqused_k=torch.full((2,), 8, dtype=torch.int32), impl="reference")

    def check(exc, match, seqused):
        with pytest.raises(exc, match=match):
            lightning_indexer(q, k, w, 2, cu_seqlens=cu, cu_seqlens_k=cu, seqused_k=seqused, impl="reference")

    check(ValueError, r"shape \[2\]", torch.full((3,), 8, dtype=torch.int32))
    check(TypeError, "dtype int32", torch.full((2,), 8, dtype=torch.int64))
    check(ValueError, "contiguous", torch.arange(4, dtype=torch.int32)[::2])
    with pytest.raises(NotImplementedError):
        lightning_indexer(
            q,
            k,
            w,
            2,
            cu_seqlens=cu,
            cu_seqlens_k=cu,
            seqused_k=torch.full((2,), 8, dtype=torch.int32),
            impl="fused",
        )
