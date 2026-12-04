"""Paged QSA cache mutation, including ring wrap during a packed append."""

import pytest
import torch

from attn_gym.sparse import paged_indexer_key_update
from attn_gym.testing.kda import cumulative_sequence_offsets

requires_cuda = pytest.mark.skipif(not torch.cuda.is_available(), reason="requires CUDA")


def _inputs(
    counts, lengths, *, ratio=4, slots=3, dim=32, rotary=16, dtype=torch.bfloat16, device="cuda"
):
    generator = torch.Generator(device=device).manual_seed(27)
    tokens = sum(counts) + 2  # inactive capacity
    n = len(counts)
    columns = (max(lengths) // ratio + slots - 1) // slots

    def rand(*shape, dt=dtype):
        return torch.randn(shape, device=device, dtype=dt, generator=generator)

    return (
        rand(tokens, 2 * dim)[:, ::2],
        rand(n * columns, dim, slots).transpose(1, 2).fill_(float("nan")),
        rand(n, dim, ratio + 2).transpose(1, 2),
        torch.randperm(n * columns, device=device, generator=generator).int().view(n, columns),
        torch.randperm(n, device=device, generator=generator).int().view(n, 1),
        cumulative_sequence_offsets(counts, device=device),
        torch.tensor(lengths, device=device, dtype=torch.int32),
        rand(2 * dim, dt=torch.float32)[::2],
        rand(max(lengths), 4 * rotary, dt=torch.float32)[:, ::2],
    )


def _expected(args, **kwargs):
    caches = tuple(t.clone() for t in args[1:3])
    paged_indexer_key_update(args[0], *caches, *args[3:], impl="reference", **kwargs)
    return caches


def _check_caches(actual, expected):
    pooled, ring = actual
    # Unwritten slots keep their NaNs; FP32 pooling/RMS reductions may round a
    # written coordinate differently before the low-precision RoPE operations.
    eps = torch.finfo(pooled.dtype).eps
    torch.testing.assert_close(pooled, expected[0], atol=eps, rtol=2 * eps, equal_nan=True)
    torch.testing.assert_close(ring, expected[1], atol=0, rtol=0)


@pytest.mark.parametrize(
    "device,impl", [("cpu", "reference"), pytest.param("cuda", "fused", marks=requires_cuda)]
)
def test_completed_block_and_raw_tail(device, impl):
    # The first pooled coordinate is halfway between BF16 values. Skipping that
    # round gives 2.515625 instead of 2.5; rounding only after RoPE changes coordinate 0.
    args = _inputs([3], [5], dim=4, rotary=2, device=device)
    keys, cache, ring, *_, weight, rope = args
    keys[:2] = torch.tensor([1.0078125, 1, 2, 1])
    ring[0, :2] = torch.tensor([1, 1, 0, 1])
    weight[:] = torch.tensor([1, 1, 0, 0])
    rope[0] = torch.tensor([0.6, 0.6, 0.8, 0.8])
    tail = ring.clone()
    tail[0, 4] = keys[2]
    paged_indexer_key_update(*args, eps=0.25, impl=impl)
    assert cache[0, 0].tolist() == [-0.3515625, 2.5, 0.89453125, 0.89453125]
    torch.testing.assert_close(ring, tail, atol=0, rtol=0)


@requires_cuda
@pytest.mark.parametrize("ratio,dtype,rotary", [(4, torch.bfloat16, 16), (7, torch.float16, 0)])
def test_packed_append_updates_only_live_slots(ratio, dtype, rotary):
    # First append wraps the ring while pooling old history; the others exercise
    # empty requests, tail-only appends and an exactly completed final block.
    args = _inputs(
        [3 * ratio + 1, 0, 1, 1],
        [5 * ratio + 2, 0, 2, ratio],
        ratio=ratio,
        dim=33,
        dtype=dtype,
        rotary=rotary,
    )
    expected = _expected(args, compress_ratio=ratio)
    paged_indexer_key_update(*args, compress_ratio=ratio)
    _check_caches(args[1:3], expected)


@requires_cuda
def test_fullgraph_reuses_update_across_request_counts(triton_compiles):
    update = torch.compile(paged_indexer_key_update, fullgraph=True, dynamic=True)
    for n in (1, 16, 3):
        args = _inputs([1] * n, [8] * n, slots=n)
        expected = _expected(args)
        update(*args)
        _check_caches(args[1:3], expected)
    assert sum(triton_compiles.values()) == 1


@requires_cuda
def test_replay_honors_packed_offsets_and_page_tables():
    args = _inputs([1, 7, 0], [8, 9, 0])
    caches = tuple(t.clone() for t in args[1:3])
    paged_indexer_key_update(*args)
    graph = torch.cuda.CUDAGraph()
    with torch.cuda.graph(graph):
        paged_indexer_key_update(*args)
    args[5].copy_(cumulative_sequence_offsets([2, 0, 4]))
    args[6].copy_(torch.tensor([6, 0, 8], device="cuda"))
    for table in args[3:5]:
        table.copy_(table.flip([0]))
    for cache, before in zip(args[1:3], caches, strict=True):
        cache.copy_(before)
    expected = _expected(args)
    graph.replay()
    _check_caches(args[1:3], expected)


@requires_cuda
def test_mutation_schema():
    args = _inputs([3], [5])
    # opcheck compares mutation outputs exactly; initialize its unused slots to finite values.
    args[1].zero_()
    torch.library.opcheck(torch.ops.attn_gym._paged_indexer_key_update.default, (*args, 4, 1e-6))


@requires_cuda
def test_update_invalidates_saved_caches():
    args = _inputs([5], [5])
    scale = torch.ones((), device="cuda", requires_grad=True)
    losses = [(scale * cache).sum() for cache in args[1:3]]
    with torch.no_grad():
        paged_indexer_key_update(*args)
    for loss in losses:
        with pytest.raises(RuntimeError, match="modified by an inplace operation"):
            loss.backward()
