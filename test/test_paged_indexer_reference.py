"""Cached-pool selection on CPU and CUDA, and reference scoring semantics."""

import pytest
import torch

from attn_gym.sparse import lightning_indexer, paged_lightning_indexer
from attn_gym.testing.indexer import (
    assert_paged_indexer_selection,
    make_paged_indexer_test_inputs,
)

paged_routes = pytest.mark.parametrize(
    "impl,device",
    [
        pytest.param("reference", "cpu", id="reference"),
        pytest.param(
            "fused",
            "cuda",
            id="fused",
            marks=pytest.mark.skipif(
                not torch.cuda.is_available() or torch.cuda.get_device_capability()[0] < 8,
                reason="SM80+ required",
            ),
        ),
    ],
)


@paged_routes
@pytest.mark.parametrize("dtype", [torch.float16, torch.bfloat16])
@pytest.mark.parametrize("ratio,topk", [(1, 0), (1, 7), (4, 17), (7, 1024)])
def test_paged_selection(impl, device, dtype, ratio, topk):
    args = make_paged_indexer_test_inputs(
        compress_ratio=ratio,
        page_size=13,
        dtype=dtype,
        device=device,
        tail=2,
    )
    actual = paged_lightning_indexer(*args, topk=topk, compress_ratio=ratio, impl=impl)
    assert_paged_indexer_selection(args, actual, topk, ratio)


@pytest.mark.parametrize("permuted", [False, True])
@pytest.mark.parametrize("tile_queries", [None, 2])
def test_positions_layouts_and_nondifferentiability(permuted, tile_queries, monkeypatch):
    if tile_queries is not None:
        from attn_gym.sparse.indexer.impl import paged_reference

        monkeypatch.setattr(paged_reference, "score_tile_size", lambda *args, **kwargs: tile_queries)

    args = make_paged_indexer_test_inputs(device="cpu", permuted=permuted)
    for tensor in args[:3]:
        tensor.requires_grad_(True)
    positions = torch.tensor([2**31 - 1, -1, 3, 35, 23, 511], dtype=torch.int32)
    actual = paged_lightning_indexer(*args, topk=3, query_positions=positions, impl="reference")
    assert_paged_indexer_selection(args, actual, 3, positions=positions)


@pytest.mark.parametrize("paged", [True, False], ids=["paged", "dense"])
@pytest.mark.parametrize(
    "device,dtype",
    [
        ("cpu", torch.bfloat16),
        pytest.param(
            "cuda",
            torch.float16,
            marks=pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA required"),
        ),
    ],
)
def test_autocast_preserves_strict_winner(paged, device, dtype):
    q = torch.tensor([[[1, 1], [0, 1]]], dtype=dtype, device=device)
    keys = q.new_tensor([[0.25, 1024], [0.125, 1]])
    w = q.new_tensor([[1, -1]])
    # In FP32 the first key wins by 0.25 to 0.125 (before scaling). A low-precision
    # dot loses the 0.25 before the heads subtract, incorrectly selecting key 1.
    if paged:
        table = torch.tensor([[0]], dtype=torch.int32, device=device)
        cu, lengths = table.new_tensor([0, 1]), table.new_tensor([2])
        fn = paged_lightning_indexer
        args = q, keys[None], w, table, cu, lengths
    else:
        fn = lightning_indexer
        args = q.expand(2, -1, -1)[None], keys[None], w.expand(2, -1)[None]
    for enabled in (False, True):
        with torch.autocast(device, dtype=dtype, enabled=enabled):
            ids = fn(*args, topk=1, compress_ratio=1, impl="reference")
        assert (ids == 0).all()


def test_deterministic_selection_prefers_lower_ties_and_orders_ids(deterministic_algorithms):
    args = make_paged_indexer_test_inputs((1,), (8,), heads=1, head_dim=1, page_size=8, compress_ratio=1, device="cpu")
    query, cache, weights = args[:3]
    query.fill_(1)
    weights.fill_(1)
    cache.zero_()
    cache[0, 7] = 1
    selected = paged_lightning_indexer(*args, topk=3, compress_ratio=1, impl="reference")
    assert selected.tolist() == [[0, 1, 7]]


def test_completed_block_boundaries():
    args = make_paged_indexer_test_inputs((3,), (10,), device="cpu")
    for length, expected_counts in [(9, [1, 2, 2]), (10, [2, 2, 2])]:
        args[-1].fill_(length)
        selected = paged_lightning_indexer(*args, topk=4, impl="reference")
        assert (selected >= 0).sum(1).tolist() == expected_counts
        assert_paged_indexer_selection(args, selected, 4)


def test_validation_and_empty_cpu():
    args = make_paged_indexer_test_inputs((0,), (0,), device="cpu")
    assert paged_lightning_indexer(*args, topk=4, impl="reference").shape == (0, 4)
    for kwargs, error in [
        ({"topk": True}, TypeError),
        ({"topk": -1}, ValueError),
        ({"topk": 1, "compress_ratio": 0}, ValueError),
    ]:
        with pytest.raises(error):
            paged_lightning_indexer(*args, impl="reference", **kwargs)


def test_metadata_layout_and_operand_types():
    args = list(make_paged_indexer_test_inputs(device="cpu"))
    cu = args[4]
    args[4] = cu.to(torch.int64)
    with pytest.raises(TypeError, match="cu_seqlens_q must have dtype int32"):
        paged_lightning_indexer(*args, topk=3, impl="reference")
    args[4] = torch.stack((cu, cu), dim=1)[:, 0]
    with pytest.raises(ValueError, match="cu_seqlens_q must be contiguous"):
        paged_lightning_indexer(*args, topk=3, impl="reference")
    args[4] = cu
    positions = torch.zeros(args[0].shape[0], dtype=torch.int64)
    with pytest.raises(TypeError, match="query_positions must have dtype int32"):
        paged_lightning_indexer(*args, topk=3, query_positions=positions, impl="reference")


@pytest.mark.parametrize("operand,name", [(1, "key_cache"), (2, "weights")])
def test_unscaled_dtype_must_match_query(operand, name):
    args = list(make_paged_indexer_test_inputs(device="cpu"))
    args[operand] = args[operand].float()
    with pytest.raises(TypeError, match=f"{name} must have the same dtype as query"):
        paged_lightning_indexer(*args, topk=3, impl="reference")


@paged_routes
def test_zero_sequences_and_capacity_tail(impl, device):
    q, k, w, table, cu, lengths = make_paged_indexer_test_inputs((0,), (0,), tail=2, device=device)
    actual = paged_lightning_indexer(q, k, w, table[:0], cu[:1], lengths[:0], topk=3, impl=impl)
    assert actual.shape == (2, 3) and (actual == -1).all()
