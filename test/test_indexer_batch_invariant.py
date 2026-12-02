"""Batch-invariant selection across whole-document and paged indexer calls."""

import pytest
import torch

from attn_gym.sparse import lightning_indexer, paged_lightning_indexer
from attn_gym.testing import cumulative_sequence_offsets
from attn_gym.testing.indexer import assert_paged_indexer_selection, make_paged_indexer_test_inputs

OPTIONS = {"batch_invariant": True}
CUDA = torch.cuda.is_available() and torch.cuda.get_device_capability()[0] >= 8
gpu = pytest.mark.skipif(not CUDA, reason="NVIDIA SM80+ required")


@gpu
@pytest.mark.parametrize("backend", ["triton", "cute"])
@pytest.mark.parametrize("zero_weights", [False, True])
def test_indexer_batch_and_paged_whole_bits(backend, zero_weights):
    if backend == "cute" and torch.cuda.get_device_capability()[0] != 10:
        pytest.skip("CuTe selector requires SM100")
    args = make_paged_indexer_test_inputs(
        (1,), (4096,), heads=4, head_dim=128, page_size=64, tail=0
    )
    q, cache, weights, table, _cu_q, used = args
    if zero_weights:
        weights.zero_()
    options = {**OPTIONS, "backend": backend}
    expected = paged_lightning_indexer(*args, topk=512, kernel_options=options)
    assert_paged_indexer_selection(args, expected, 512)
    for batch in (16, 33, 64):
        actual = paged_lightning_indexer(
            q.repeat(batch, 1, 1),
            cache,
            weights.repeat(batch, 1),
            table.repeat(batch, 1),
            cumulative_sequence_offsets([1] * batch, device="cuda"),
            used.repeat(batch),
            topk=512,
            kernel_options=options,
        )
        assert torch.equal(actual, expected.expand_as(actual))
    ids = torch.arange(1024, device="cuda")
    keys = cache[table[0, ids // 64].long(), ids % 64]
    whole = lightning_indexer(
        q[None].repeat(1, 4096, 1, 1),
        keys[None],
        weights[None].repeat(1, 4096, 1),
        512,
        compress_ratio=4,
        causal=True,
        cu_seqlens=torch.tensor([0, 4096], device="cuda", dtype=torch.int32),
        cu_seqlens_k=torch.tensor([0, 1024], device="cuda", dtype=torch.int32),
        kernel_options=options,
    )
    assert torch.equal(whole[0, -1], expected[0])


@gpu
def test_indexer_invariant_auto_uses_lower_ids_on_nonzero_ties():
    q = torch.ones(1, 67, 4, 32, device="cuda", dtype=torch.float16)
    k = torch.ones_like(q[:, :, 0]).contiguous()
    w = torch.ones_like(q[..., 0]).contiguous()
    actual = lightning_indexer(q, k, w, 5, kernel_options=OPTIONS)
    expected = torch.arange(5, device=q.device, dtype=torch.int32).expand_as(actual)
    assert torch.equal(actual, expected)


@pytest.mark.parametrize("dtype", [torch.float32, torch.float8_e4m3fn])
def test_empty_invariant_output_checks_fused_precision(dtype):
    from attn_gym.sparse.indexer.ops import _indexer_cuda

    q = torch.zeros(1, 2, 1, 16).to(dtype)
    with pytest.raises(TypeError, match="requires FP16 or BF16"):
        _indexer_cuda(q, q[:, :, 0], q[..., 0], 0, False, 1, "triton", batch_invariant=True)


def test_dense_indexer_query_offsets_cover_final_sequence():
    from attn_gym.sparse.indexer.impl.batch_invariant import _dense_query_offsets

    batch, tokens = 4096, 2**19
    offsets = _dense_query_offsets(batch, tokens, torch.device("cpu"))
    assert offsets[-2:].tolist() == [(batch - 1) * tokens, batch * tokens]


def test_dense_indexer_rejects_document_length_above_int32():
    from attn_gym.sparse.indexer.impl.batch_invariant import launch

    tokens, ratio = 2**31, 1024
    row = torch.empty(1, 1, 1, 16, dtype=torch.float16)
    q = row.expand(1, tokens, 1, 16)
    k = row[:, :, 0].expand(1, tokens // ratio, 16)
    with pytest.raises(ValueError, match="document length must fit in int32"):
        launch(q, k, q[..., 0], 1, True, ratio, None, None, backend="triton")


@gpu
@pytest.mark.parametrize("topk", [2, 8])
def test_noncausal_whole_document_includes_future_keys(topk):
    q = torch.ones(1, 8, 1, 16, device="cuda", dtype=torch.float16)
    k = torch.arange(8, device=q.device, dtype=q.dtype)[None, :, None].expand(1, 8, 16)
    w = torch.ones_like(q[..., 0])
    actual = lightning_indexer(q, k, w, topk, kernel_options={**OPTIONS, "backend": "triton"})
    expected = torch.arange(8 - topk, 8, device=q.device, dtype=torch.int32)
    assert torch.equal(actual, expected.expand_as(actual))


@gpu
@pytest.mark.parametrize("ratio", [129, 64, 4], ids=["empty-pool", "all-keys-fit", "scored"])
def test_dense_strided_inputs_skip_copies(ratio):
    batch, tokens, heads, dim, topk = 4, 128, 128, 16, 3
    q = torch.randn(batch, heads, tokens, dim, device="cuda", dtype=torch.bfloat16).transpose(1, 2)
    weights = torch.randn(tokens, batch, heads, device="cuda", dtype=q.dtype).transpose(0, 1)
    keys = torch.randn(batch, tokens // ratio, dim, device="cuda", dtype=q.dtype)
    torch.cuda.reset_peak_memory_stats()
    before = torch.cuda.memory_allocated()
    ids = lightning_indexer(
        q, keys, weights, topk, causal=True, compress_ratio=ratio, kernel_options=OPTIONS
    )
    extra = torch.cuda.max_memory_allocated() - before
    # Allow the output, score slab and offsets, but not even a copy of the smaller operand.
    assert extra < weights.nbytes
    if keys.shape[1] <= topk:
        ranks = torch.arange(topk, device=q.device, dtype=torch.int32)
        visible = torch.arange(1, tokens + 1, device=q.device)[:, None] // ratio
        expected = torch.where(ranks < visible, ranks, -1).expand_as(ids)
    else:
        expected = lightning_indexer(
            q.contiguous(),
            keys,
            weights.contiguous(),
            topk,
            causal=True,
            compress_ratio=ratio,
            kernel_options=OPTIONS,
        )
    assert torch.equal(ids, expected)
    assert ids.is_contiguous()


@gpu
def test_indexer_packed_document_offsets():
    # The same query/key values retain the same local IDs when the candidate pool moves.
    q = torch.randn(1, 132, 4, 128, device="cuda", dtype=torch.bfloat16)
    k = torch.randn(1, 33, 128, device="cuda", dtype=q.dtype)
    w = torch.ones(q.shape[:-1], device="cuda", dtype=q.dtype)
    expected = lightning_indexer(q, k, w, 7, compress_ratio=4, causal=True, kernel_options=OPTIONS)
    prefix = 12
    actual = lightning_indexer(
        torch.cat((q[:, :prefix], q), 1),
        torch.cat((k[:, :3], k), 1),
        torch.cat((w[:, :prefix], w), 1),
        7,
        compress_ratio=4,
        causal=True,
        cu_seqlens=cumulative_sequence_offsets([prefix, 132], device="cuda"),
        cu_seqlens_k=cumulative_sequence_offsets([3, 33], device="cuda"),
        kernel_options=OPTIONS,
    )
    assert torch.equal(actual[:, prefix:], expected)


@gpu
def test_indexer_compile_graph_and_kernel_reuse(triton_compiles):
    fn = torch.compile(paged_lightning_indexer, fullgraph=True, dynamic=True)
    options = {**OPTIONS, "backend": "triton"}
    for batch in (1, 16, 17):
        args = make_paged_indexer_test_inputs((1,) * batch, (4096,) * batch)
        actual = fn(*args, topk=7, kernel_options=options)
        assert torch.equal(actual, paged_lightning_indexer(*args, topk=7, kernel_options=options))
    assert triton_compiles["paged_score_kernel"] == 1
    graph = torch.cuda.CUDAGraph()
    with torch.cuda.graph(graph):
        output = paged_lightning_indexer(*args, topk=7, kernel_options=options)
    args[-1].sub_(1024)
    graph.replay()
    assert torch.equal(output, paged_lightning_indexer(*args, topk=7, kernel_options=options))


@gpu
@pytest.mark.parametrize("layout", ["dense", "packed", "head-major"])
def test_whole_indexer_pool_length_reuses_kernel(layout, triton_compiles):
    packed = layout == "packed"
    batch = 2 if layout == "head-major" else 1
    q = torch.randn(batch, 140, 4, 32, device="cuda", dtype=torch.bfloat16)
    k = torch.randn(batch, 35, 32, device="cuda", dtype=q.dtype)
    weights = torch.randn(q.shape[:-1], device="cuda", dtype=q.dtype)
    if layout == "head-major":
        q = q.transpose(1, 2).contiguous().transpose(1, 2)
        weights = weights.transpose(1, 2).contiguous().transpose(1, 2)
    baseline = None
    for tokens in (132, 136, 140):
        offsets = {}
        if packed:
            offsets = {
                "cu_seqlens": cumulative_sequence_offsets([tokens], device="cuda"),
                "cu_seqlens_k": cumulative_sequence_offsets([tokens // 4], device="cuda"),
            }
        actual = lightning_indexer(
            q[:, :tokens],
            k[:, : tokens // 4],
            weights[:, :tokens],
            7,
            causal=True,
            compress_ratio=4,
            **offsets,
            kernel_options={**OPTIONS, "backend": "triton"},
        )
        if baseline is None:
            baseline = actual
        else:
            assert torch.equal(actual[:, :132], baseline)
    assert triton_compiles["paged_score_kernel"] == 1


@gpu
@pytest.mark.parametrize("permuted", [False, True])
def test_indexer_opcheck_and_noncausal(permuted):
    from attn_gym.sparse.indexer.ops import _indexer_op, _paged_indexer_op

    args = list(make_paged_indexer_test_inputs(heads=4, head_dim=16))
    if permuted:
        for i in range(4):
            args[i] = args[i].transpose(0, -1).contiguous().transpose(0, -1)
    torch.library.opcheck(
        _paged_indexer_op, (*args, 7, 4, None, "triton"), {"batch_invariant": True}
    )
    q = torch.randn(2, 17, 4, 16, device="cuda", dtype=torch.bfloat16)
    k = torch.randn(2, 17, 16, device="cuda", dtype=q.dtype)
    w = torch.ones(q.shape[:-1], device="cuda", dtype=q.dtype)
    torch.library.opcheck(_indexer_op, (q, k, w, 7, False, 1, "triton"), {"batch_invariant": True})
    options = {**OPTIONS, "backend": "triton"}
    actual = lightning_indexer(q, k, w, 7, kernel_options=options)
    for batch in range(2):
        expected = lightning_indexer(
            q[batch : batch + 1],
            k[batch : batch + 1],
            w[batch : batch + 1],
            7,
            kernel_options=options,
        )
        assert torch.equal(actual[batch : batch + 1], expected)


@pytest.mark.parametrize("value", [1, "yes", None])
def test_batch_invariant_validation(value):
    q = torch.randn(1, 2, 4, 16)
    options = {"batch_invariant": value}
    args = make_paged_indexer_test_inputs(device="cpu")
    with pytest.raises(TypeError, match="batch_invariant"):
        paged_lightning_indexer(*args, topk=1, impl="reference", kernel_options=options)
    with pytest.raises(TypeError, match="batch_invariant"):
        lightning_indexer(q, q[:, :, 0], q[..., 0], 1, impl="reference", kernel_options=options)


@gpu
@pytest.mark.parametrize("backend", ["triton", "cute"])
def test_invariant_large_reservation(backend):
    if backend == "cute" and torch.cuda.get_device_capability()[0] != 10:
        pytest.skip("CuTe selector requires SM100")
    args = list(
        make_paged_indexer_test_inputs((1, 1), (2, 2), heads=1, head_dim=16, compress_ratio=1)
    )
    args[0].fill_(1)
    args[1].zero_()
    args[1][args[3][0, 0], 1] = 1
    args[1][args[3][1, 0], 0] = 1
    args[2].fill_(1)
    # 65,536 score tiles do not fit on CUDA grid Y; only the first page of each row is live.
    args[3] = torch.nn.functional.pad(args[3], (0, 32768 - args[3].size(1)), value=-1)
    ids = paged_lightning_indexer(
        *args, topk=1, compress_ratio=1, kernel_options={**OPTIONS, "backend": backend}
    )
    assert ids.tolist() == [[1], [0]]
