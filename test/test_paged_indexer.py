"""Decode semantics, cached history, registration, and dynamic metadata reuse."""

import os

import pytest
import torch

from attn_gym._backends.arch import cuda_runs_sm100_kernels
from attn_gym.sparse import PagedKV, paged_lightning_indexer, paged_sparse_decode
from attn_gym.sparse.indexer.ops import _paged_indexer_op
from attn_gym.testing.indexer import (
    assert_paged_indexer_selection,
    make_paged_indexer_test_inputs,
)

CUDA = torch.cuda.is_available() and torch.cuda.get_device_capability()[0] >= 8
pytestmark = pytest.mark.skipif(not CUDA, reason="SM80+ required")


@pytest.fixture(params=["triton", "cute"])
def backend(request):
    if request.param == "cute":
        if not cuda_runs_sm100_kernels():
            pytest.skip("SM100-family GPU required")
        pytest.importorskip("cutlass.cute")
    return request.param


def test_select_all_blocks_for_one_request(deterministic_algorithms):
    args = make_paged_indexer_test_inputs((1,), (8,), page_size=2)
    assert paged_lightning_indexer(*args, topk=2).tolist() == [[0, 1]]


@pytest.mark.parametrize("heads,dim", [(1, 7), (4, 128), (17, 48)])
@pytest.mark.parametrize("wide", [False, True])
def test_positions_layouts_and_wide_offsets(monkeypatch, heads, dim, wide):
    from attn_gym._backends.triton import utils

    if wide:
        monkeypatch.setattr(utils, "force_int64_offsets", True)
    args = make_paged_indexer_test_inputs(heads=heads, head_dim=dim, permuted=True)
    positions = torch.tensor([2**31 - 1, -1, 3, 11, 23, 511], device="cuda", dtype=torch.int32)
    actual = paged_lightning_indexer(*args, topk=3, query_positions=positions)
    assert_paged_indexer_selection(args, actual, 3, positions=positions)


@pytest.mark.parametrize("permuted", [False, True])
@pytest.mark.parametrize("topk,candidates", [(7, 16), (512, 8192)])
@pytest.mark.usefixtures("fresh_compile_cache")
def test_opcheck_and_public_compile(backend, permuted, topk, candidates, deterministic_algorithms):
    compiled = torch.compile(paged_lightning_indexer, fullgraph=True, dynamic=True)
    kwargs = {"topk": topk, "kernel_options": {"backend": backend}}
    for step, length in enumerate((candidates, candidates + 1, candidates * 4)):
        args = make_paged_indexer_test_inputs(
            (step + 1, step + 2),
            (4 * length + 3, 4 * length + 25),
            heads=3,
            head_dim=16,
            permuted=permuted,
        )
        for tensor in args[:3]:
            tensor.requires_grad_(True)
        if step == 0:
            torch.library.opcheck(_paged_indexer_op, (*args, topk, 4, None, backend))
        actual = compiled(*args, **kwargs)
        assert_paged_indexer_selection(args, actual, topk)
        torch.testing.assert_close(actual, paged_lightning_indexer(*args, **kwargs))


@pytest.mark.parametrize("wide", [False, True])
@pytest.mark.parametrize("page_size", [13, 64])
def test_graph_replay_observes_metadata(backend, wide, page_size, monkeypatch, deterministic_algorithms):
    from attn_gym._backends.cute import utils as cute_utils
    from attn_gym._backends.triton import utils

    if wide:
        if backend == "cute":
            monkeypatch.setattr(cute_utils, "requires_int64_abi", lambda *args: True)
        else:
            monkeypatch.setattr(utils, "force_int64_offsets", True)
    args = list(make_paged_indexer_test_inputs((2, 1), (4 * 33024, 4 * 32768), tail=1, page_size=page_size))
    if page_size == 13:
        args[0] = args[0].transpose(1, 2).contiguous().transpose(1, 2)
    positions = (
        torch.tensor([4 * 32768 - 1, 4 * 33024 - 1, 17, -1], device="cuda", dtype=torch.int32)
        if page_size == 64
        else None
    )

    def call():
        return paged_lightning_indexer(*args, topk=512, query_positions=positions, kernel_options={"backend": backend})

    stream = torch.cuda.Stream()
    stream.wait_stream(torch.cuda.current_stream())
    with torch.cuda.stream(stream):
        for _ in range(3):
            call()
    torch.cuda.current_stream().wait_stream(stream)
    graph = torch.cuda.CUDAGraph()
    with torch.cuda.graph(graph):
        output = call()
    for visible, split, end in ((100, 1, 3), (8193, 2, 2), (32768, 0, 3), (33024, 2, 3)):
        args[4][1] = split
        args[4][2] = end
        args[-1][0] = 4 * visible
        if positions is not None:
            positions[0] = 4 * visible - 1
        args[2][1].zero_()
        args[3][:, :2] = args[3][:, :2].flip(1)
        graph.replay()
        assert_paged_indexer_selection(args, output, 512, positions=positions)
        torch.testing.assert_close(output, call())


def test_raw_kv_decode_integration():
    # Complete candidate blocks select raw-token blocks; decode includes the
    # incomplete causal tail. No index conversion or candidate page IDs escape.
    args = make_paged_indexer_test_inputs((1, 2), (71, 42), head_dim=16)
    indices = paged_lightning_indexer(*args, topk=7)
    query = args[0]
    k = torch.randn(12, 16, 1, 16, device="cuda", dtype=query.dtype)
    v = torch.randn_like(k)
    table = torch.randperm(12, device="cuda").int().reshape(2, 6)
    kv = PagedKV(k, v, table)
    kwargs = {"index_block_size": 4}
    actual = paged_sparse_decode(query, kv, indices, args[4], args[5], **kwargs)
    reference = paged_sparse_decode(query, kv, indices, args[4], args[5], impl="reference", **kwargs)
    torch.testing.assert_close(actual, reference, rtol=0.02, atol=0.02)


def test_completed_blocks_and_raw_tail_at_decode_boundary():
    args = make_paged_indexer_test_inputs((3,), (9,), heads=1, head_dim=16)
    q, cache, weights, _, cu, lengths = args
    q.fill_(1)
    cache.zero_()
    cache[:, 1].fill_(1)  # Prefer block 1 as soon as it is complete.
    weights.fill_(1)
    ids = paged_lightning_indexer(*args, topk=1)
    assert ids.tolist() == [[0], [1], [1]]

    # Uniform attention; each value is its raw token position. At positions
    # 6, 7, 8 the selected block plus incomplete tail is 0..6, 4..7, 4..8.
    keys = q.new_zeros((1, 16, 1, 16))
    values = torch.arange(16, device=q.device, dtype=q.dtype).view(1, 16, 1, 1).expand_as(keys)
    table = cu.new_zeros((1, 1))
    result = paged_sparse_decode(
        q,
        PagedKV(keys, values.contiguous(), table),
        ids,
        cu,
        lengths,
        index_block_size=4,
        window_size=0,
    )
    expected = q.new_tensor([3.0, 5.5, 6.0]).view(3, 1, 1).expand_as(result)
    torch.testing.assert_close(result, expected)


@pytest.mark.parametrize("permuted", [False, True])
def test_shape_specialization_reuse(backend, permuted, triton_compiles, native_paged_indexer_target):
    from attn_gym.sparse.indexer.impl.cute import _compile_topk_kernel

    warpdrive_scoring = backend == "cute" and not permuted
    if backend == "cute":
        _compile_topk_kernel.cache_clear()
        if warpdrive_scoring:
            from attn_gym.sparse.indexer.impl.paged_score_warpdrive import compile_paged_score

            compile_paged_score.cache_clear()
    # Cross ==1, multiple-of-16 and odd classes for batch, queries, and page
    # table capacity. Keep the portable selector's clamped BLOCK bucket fixed.
    first_capacity = 32832 if warpdrive_scoring else 4160
    for batch, extra in [(1, 0), (16, 64), (17, 128)]:
        candidates = first_capacity + extra
        args = list(make_paged_indexer_test_inputs((1,) * batch, (4 * candidates,) * batch, permuted=permuted))
        if warpdrive_scoring and batch == 16:
            table = args[3]
            padded = table.new_full((batch, 2 * table.shape[1] + 1), -1)
            args[3] = padded[:, :-1:2].copy_(table)
        elif warpdrive_scoring and batch == 17:
            args[3] = args[3][:1].expand_as(args[3])
        output = paged_lightning_indexer(*args, topk=512, kernel_options={"backend": backend})
        assert_paged_indexer_selection(args, output, 512)
    if warpdrive_scoring:
        info = compile_paged_score.cache_info()
        assert info.currsize == 1 and info.hits + info.misses == 3
    elif not permuted and torch.cuda.get_device_capability()[0] >= 9:
        # One low-fill and one medium-fill TMA schedule; runtime sizes within
        # each schedule, including divisible/odd classes, do not specialize.
        assert triton_compiles["paged_score_tma_kernel"] == 2
    else:
        assert triton_compiles["paged_score_kernel"] == 1
    if backend == "triton":
        assert triton_compiles["paged_radix_topk_kernel"] == 1
    else:
        info = _compile_topk_kernel.cache_info()
        assert info.currsize == 1 and info.hits + info.misses == 3


@pytest.mark.parametrize("topk", [7, 512])
def test_zero_weights_and_pool_growth(backend, topk, deterministic_algorithms, native_paged_indexer_target):
    if backend == "cute":
        from attn_gym.sparse.indexer.impl.paged_score_warpdrive import compile_paged_score

        compile_paged_score.cache_clear()
    capacity = 4 * 32769 + 1
    args = make_paged_indexer_test_inputs((1,), (capacity,))
    args[2].zero_()
    ids = torch.arange(topk, device="cuda", dtype=torch.int32)[None]
    for length in (3, 4, 5, 7, 8, 17, 4096, capacity):
        args[-1].fill_(length)
        selected = paged_lightning_indexer(*args, topk=topk, kernel_options={"backend": backend})
        torch.testing.assert_close(selected, torch.where(ids < length // 4, ids, -1))
    if backend == "cute":
        assert compile_paged_score.cache_info().currsize == 1


@pytest.mark.parametrize("page_size", [32, 96, 128])
@pytest.mark.parametrize("misaligned", [False, True])
def test_page_tiles_and_alignment(page_size, misaligned):
    args = list(make_paged_indexer_test_inputs(page_size=page_size))
    if misaligned:
        for i in (0, 1):
            copy = args[i].new_empty(args[i].numel() + 1)[1:].view(args[i].shape)
            copy.copy_(args[i])
            args[i] = copy
    actual = paged_lightning_indexer(*args, topk=7)
    assert_paged_indexer_selection(args, actual, 7)


def test_workspace_reused_across_slabs():
    # Large reserved capacity, few live candidates. A pair is exactly the
    # 32 MiB score budget; the third query must reuse that scratch correctly.
    args = list(make_paged_indexer_test_inputs((1, 1, 1), (65, 129, 257)))
    table = torch.full((3, 2**22 // 64), -1, device="cuda", dtype=torch.int32)
    table[:, : args[3].shape[1]] = args[3]
    args[3] = table
    actual = paged_lightning_indexer(*args, topk=7)
    assert_paged_indexer_selection(args, actual, 7)


@pytest.mark.parametrize(
    "candidates,topk,mode",
    [(300, 17, "neg_boundary"), (5000, 131, "zero_boundary"), (600, 23, "low_mantissa_and_signed_zero")],
)
def test_triton_radix_topk_boundary_ties_and_signs(candidates, topk, mode):
    """8-bit MSB radix matches exact tie-breaking across all 4 bytes, signs, and signed zeros."""
    args = list(make_paged_indexer_test_inputs((1,), (4 * candidates,), heads=2, head_dim=16, page_size=64))
    q, k_cache, w, table, _, _ = args
    q.zero_()
    q[0, 0, 0] = 1.0  # head 0 reads dim 0 (negative weight -> negative scores)
    q[0, 1, 1] = 1.0  # head 1 reads dim 1 (positive weight -> positive scores)
    w[0, 0] = -1.0
    w[0, 1] = 1.0
    k_cache.zero_()
    flat_ids = torch.arange(candidates, device="cuda")
    pages = table[0, flat_ids // 64].long()
    slots = flat_ids % 64
    if mode == "neg_boundary":
        # 5 positive (+2), 5 zero (0), many tied at -1 (boundary), rest at -2.
        k_cache[pages, slots, 1] = torch.where(flat_ids % 60 == 0, 2.0, 0.0).to(k_cache.dtype)
        k_cache[pages, slots, 0] = torch.where(
            (flat_ids % 60 == 0) | (flat_ids % 60 == 1),
            0.0,
            torch.where(flat_ids % 2 == 0, 1.0, 2.0),
        ).to(k_cache.dtype)
        strict = [i for i in range(candidates) if i % 60 in (0, 1)]
        boundary = [i for i in range(candidates) if i % 60 not in (0, 1) and i % 2 == 0]
    elif mode == "zero_boundary":
        # 100 positive (+2), many tied at 0 (boundary), rest negative (-1).
        k_cache[pages, slots, 1] = torch.where(flat_ids % 50 == 0, 2.0, 0.0).to(k_cache.dtype)
        k_cache[pages, slots, 0] = torch.where((flat_ids % 50 != 0) & (flat_ids % 3 == 0), 1.0, 0.0).to(k_cache.dtype)
        strict = [i for i in range(candidates) if i % 50 == 0]
        boundary = [i for i in range(candidates) if i % 50 != 0 and i % 3 != 0]
    else:
        # Exercise low-byte splits (same exponent byte, differing only in low mantissa bits)
        # alongside mixed +0.0 / -0.0 keys.
        q[0, 1, 1] = 1.0
        q[0, 1, 2] = 1.0
        w[0, 0] = -1.0
        w[0, 1] = 1.0
        # 10 candidates at 1.0 + 2^-6, 30 tied at 1.0 + 2^-7 (boundary), rest at 1.0 or +/-0.0.
        k_cache[pages, slots, 1] = torch.where(flat_ids % 10 == 0, 1.0, 0.0).to(k_cache.dtype)
        k_cache[pages, slots, 2] = torch.where(
            flat_ids % 60 == 0,
            2.0**-6,
            torch.where(flat_ids % 20 == 0, 2.0**-7, 0.0),
        ).to(k_cache.dtype)
        # Flip sign of zero on odd non-multiple-of-10 ids via negative-zero weights/keys.
        k_cache[pages, slots, 0] = torch.where((flat_ids % 10 != 0) & (flat_ids % 2 == 1), -0.0, 0.0).to(k_cache.dtype)
        strict = [i for i in range(candidates) if i % 60 == 0]
        boundary = [i for i in range(candidates) if i % 60 != 0 and i % 20 == 0]
    expected = torch.tensor([sorted(strict + boundary[: topk - len(strict)])], device="cuda", dtype=torch.int32)
    actual = paged_lightning_indexer(*args, topk=topk, kernel_options={"backend": "triton"})
    assert torch.equal(actual, expected)


def test_aligned_triton_paged_score_reuses_compile(triton_compiles):
    """Non-TMA aligned paged_score_kernel (page_size=13) reuses one compile across batch sizes."""
    for batch, extra in [(1, 0), (16, 13), (17, 26)]:
        candidates = 260 + extra
        args = make_paged_indexer_test_inputs((1,) * batch, (4 * candidates,) * batch, page_size=13)
        out = paged_lightning_indexer(*args, topk=7, kernel_options={"backend": "triton"})
        assert_paged_indexer_selection(args, out, 7)
    assert triton_compiles["paged_score_kernel"] == 1
    assert triton_compiles["paged_radix_topk_kernel"] == 1


@pytest.mark.skipif(
    os.environ.get("ATTN_GYM_RUN_LARGE_INDEXER_TESTS") != "1",
    reason="set ATTN_GYM_RUN_LARGE_INDEXER_TESTS=1 for the 4 GiB active-offset test",
)
@pytest.mark.parametrize("page_size", [13, 64])
def test_active_cache_address_above_int32(backend, page_size, deterministic_algorithms, triton_compiles):
    from attn_gym._backends.triton.utils import requires_int64_offsets
    from attn_gym.sparse.indexer.impl.cute import _compile_topk_kernel

    args = list(
        make_paged_indexer_test_inputs(
            (1, 1),
            (4 * page_size,) * 2,
            page_size=page_size,
            head_dim=16,
        )
    )
    stride = 2**31 + 64
    size = stride + page_size * 16
    if torch.cuda.mem_get_info()[0] < size * 2 + 2**30:
        pytest.skip("requires 4 GiB free for an active wide cache-page offset")
    storage = args[1].new_empty(size)
    wide_cache = storage.as_strided((2, page_size, 16), (stride, 16, 1))
    wide_cache.copy_(args[1])
    assert not requires_int64_offsets(args[1]) and requires_int64_offsets(wide_cache)
    if backend == "cute":
        _compile_topk_kernel.cache_clear()
    options = {"backend": backend}
    compact = paged_lightning_indexer(*args, topk=7, kernel_options=options)
    args[1] = wide_cache
    actual = paged_lightning_indexer(*args, topk=7, kernel_options=options)
    torch.testing.assert_close(actual, compact)
    assert_paged_indexer_selection(args, actual, 7)
    # Only the scorer addresses the wide page; the selector sees identical layouts.
    if backend == "cute":
        info = _compile_topk_kernel.cache_info()
        assert info.currsize == 1 and info.hits + info.misses == 2
    else:
        assert triton_compiles["paged_radix_topk_kernel"] == 1


@pytest.mark.skipif(
    os.environ.get("ATTN_GYM_RUN_LARGE_INDEXER_TESTS") != "1",
    reason="set ATTN_GYM_RUN_LARGE_INDEXER_TESTS=1 for the 8 GiB output ABI test",
)
def test_cute_output_batch_stride_above_int32(requires_blackwell):
    """The final output offset fits int32, but the TVM-FFI singleton batch stride does not."""
    pytest.importorskip("cutlass.cute")
    if torch.cuda.mem_get_info()[0] < 10 * 2**30:
        pytest.skip("10 GiB free device memory required")
    tokens, topk = 2**15, 2**16
    args = list(make_paged_indexer_test_inputs((1,), (4,), heads=1, head_dim=16, tail=tokens - 1))
    args[3] = args[3].expand(1, topk // args[1].shape[1] + 1)
    actual = paged_lightning_indexer(*args, topk=topk, kernel_options={"backend": "cute"})
    assert actual[0, 0].item() == 0
    low, high = actual.flatten()[1:].aminmax()
    assert low.item() == high.item() == -1
