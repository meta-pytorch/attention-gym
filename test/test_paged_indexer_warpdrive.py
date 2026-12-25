"""Public paged scorer dispatch and replay on the SM100 family."""

import os

import pytest
import torch

from attn_gym.sparse import paged_lightning_indexer
from attn_gym.testing.indexer import assert_paged_indexer_selection, make_paged_indexer_test_inputs


def test_paged_score_dtype_names():
    cutlass = pytest.importorskip("cutlass")
    from attn_gym.sparse.indexer.impl.paged_score_mxfp8 import PagedMXFP8Score
    from attn_gym.sparse.indexer.impl.paged_score_warpdrive import PagedWarpdriveScore

    for dtype in (torch.bfloat16, "bfloat16", "bf16", cutlass.BFloat16):
        assert PagedWarpdriveScore(dtype, 128, 64, False, False).dtype is cutlass.BFloat16
        assert PagedMXFP8Score(dtype, 4, 128, 64, False).weight_dtype is cutlass.BFloat16
    with pytest.raises(ValueError, match="BF16 or FP32"):
        PagedMXFP8Score("fp16", 4, 128, 64, False)
    with pytest.raises(ValueError, match="BF16 or FP16"):
        PagedWarpdriveScore("float32", 128, 64, False, False)
    with pytest.raises(TypeError, match="no CuTeDSL storage type"):
        PagedWarpdriveScore("not-a-dtype", 128, 64, False, False)
    for head_tile in (16, 32, 64):
        assert PagedWarpdriveScore("bf16", 128, 64, False, False, head_tile).head_tile == head_tile
    with pytest.raises(ValueError, match="head_tile"):
        PagedWarpdriveScore("bf16", 128, 64, False, False, 24)
    for heads, expected_tile in ((4, 16), (20, 32), (32, 32), (64, 64)):
        assert PagedMXFP8Score("bf16", heads, 128, 64, False).head_tile == expected_tile
    with pytest.raises(ValueError, match="H in 4..64"):
        PagedMXFP8Score("bf16", 68, 128, 64, False)


def test_paged_score_handoffs(requires_blackwell, tmp_path):
    pytest.importorskip("cutlass.cute")
    from attn_gym.sparse.indexer.impl.paged_score_warpdrive import PagedWarpdriveScore, compile_paged_score
    from attn_gym.warpdrive.cache.target import compile_target_scope, detect_compile_target
    from attn_gym.warpdrive.named import TMEM_TEARDOWN_BARRIER_ID
    from attn_gym.warpdrive.ptx_check import (
        capture_ptx,
        check_bulk_copies,
        check_tcgen05_sync,
        check_tmem_handoffs,
        read_ptx,
    )

    op = PagedWarpdriveScore("bfloat16", 128, 64, False, False)
    with compile_target_scope(detect_compile_target()), capture_ptx(tmp_path) as out:
        compile_paged_score.__wrapped__(op)
    (path,) = out.glob("*.ptx")
    ptx = read_ptx(path)
    findings = check_tcgen05_sync(ptx, teardown_barrier=TMEM_TEARDOWN_BARRIER_ID)
    findings += check_bulk_copies(ptx) + check_tmem_handoffs(ptx)
    assert not findings, "\n".join(f.describe() for f in findings)


@pytest.fixture
def score_cache(requires_blackwell, native_paged_indexer_target):
    pytest.importorskip("cutlass.cute")
    from attn_gym.sparse.indexer.impl.paged_score_warpdrive import compile_paged_score

    compile_paged_score.cache_clear()
    return compile_paged_score


def make_inputs(dtype=torch.bfloat16, heads=4, dim=128, *, reserved=8256):
    # Sequence 0 has one live slot in page 14 and a -1 entry for page 15.
    args = make_paged_indexer_test_inputs(
        (2, 0, 1),
        (4 * 897, 4 * 1023 + 1, 4 * 17 + 1),
        tail=1,
        dtype=dtype,
        heads=heads,
        head_dim=dim,
    )
    weights = args[2]
    weights[:, 0] = 1
    weights[:, 1] = -2
    # Four query rows × 8256 slots is one candidate page beyond the routing threshold.
    table = args[3].new_full((args[3].shape[0], reserved // 64), -1)
    table[:, : args[3].shape[1]] = args[3]
    return (*args[:3], table, *args[4:])


@pytest.mark.parametrize("explicit", [False, True], ids=["suffix", "positions"])
def test_score_replay_after_repacking_queries(explicit, score_cache, triton_compiles):
    args = make_inputs(dtype=torch.float16 if explicit else torch.bfloat16)
    _, _, _, table, cu, lengths = args
    positions = cu.new_tensor([2**31 - 1, -1, 65, 0]) if explicit else None
    options = {"backend": "cute"} if explicit else None

    def select():
        return paged_lightning_indexer(*args, topk=512, query_positions=positions, kernel_options=options)

    stream = torch.cuda.Stream()
    stream.wait_stream(torch.cuda.current_stream())
    with torch.cuda.stream(stream):
        warm = select()
    torch.cuda.current_stream().wait_stream(stream)
    assert_paged_indexer_selection(args, warm, 512, positions=positions)
    assert score_cache.cache_info().currsize > 0
    assert triton_compiles["paged_score_tma_kernel"] == triton_compiles["paged_score_kernel"] == 0

    graph = torch.cuda.CUDAGraph()
    with torch.cuda.graph(graph):
        selected = select()

    # Row 0 moves to sequence 1; row 2 leaves the live query prefix. The replay
    # also sees new physical page IDs and a different number of completed blocks.
    cu.copy_(cu.new_tensor([0, 0, 1, 2]))
    # 833 visible candidates span 13 full pages and one slot of the 14th.
    lengths[1] = 4 * 833 + 1
    table[1, :14] = table[1, :14].flip(0)
    table[1, 14:] = -1
    if explicit:
        positions[:2] = cu.new_tensor([4 * 587 - 1, 2**31 - 1])
    graph.replay()
    assert_paged_indexer_selection(args, selected, 512, positions=positions)


@pytest.mark.usefixtures("fresh_compile_cache")
def test_compiled_score_finds_last_sequence_after_empty_sequences(score_cache):
    # For B=34 the first search probes odd sequence IDs. The last live sequence is
    # just beyond the final probe (32), so its length and end must be loaded separately.
    empty = (0,) * 32
    args = make_paged_indexer_test_inputs((1, *empty, 2), (15, *empty, 4 * 8193), tail=1)
    select = torch.compile(paged_lightning_indexer, fullgraph=True, dynamic=True)
    output = select(*args, topk=512)
    assert_paged_indexer_selection(args, output, 512)
    assert score_cache.cache_info().currsize == 1


@pytest.mark.parametrize("dtype", [torch.float16, torch.bfloat16])
@pytest.mark.usefixtures("fresh_compile_cache")
def test_compiled_heads_share_one_scorer_and_select_partial_page(dtype, score_cache):
    select = torch.compile(paged_lightning_indexer, fullgraph=True, dynamic=True)
    for heads in (4, 8, 12, 16):
        args = make_paged_indexer_test_inputs((1,) * 15 + (0,), (4 * 8193,) * 16, heads=heads, dtype=dtype, tail=1)
        q, cache, weights, table, _, _ = args
        q.zero_()
        weights.zero_()
        q[:, -1, 0] = 1
        weights[:, -1] = 1
        cache.zero_()
        # Only the last head and the single live key on the partial page can win.
        cache[table[:, -1].long(), 0, 0] = 1
        output = select(*args, topk=1)
        assert output.tolist() == [[8192]] * 15 + [[-1]]
    info = score_cache.cache_info()
    assert info.currsize == 1 and info.hits + info.misses == 4


def test_checked_score_slab_with_partial_last_page(requires_blackwell, native_paged_indexer_target):
    """Exercise zero, one and 18 K-ring epochs; untouched score slots must remain NaN."""
    pytest.importorskip("cutlass.cute")
    from attn_gym.sparse.indexer.impl.paged_score_warpdrive import get_paged_score_runner
    from attn_gym.warpdrive.cache.target import compile_target_scope, detect_compile_target

    # More rows than resident CTAs forces each active CTA to process its row's entire tile
    # stream, including a second batch of shuffled page IDs after the first 16 tiles.
    q, keys, w, table, cu, lengths = make_paged_indexer_test_inputs(
        (1, 1, 1), (1, 33, 2241), compress_ratio=1, tail=1021
    )
    q.zero_()
    q[:, 0, 0] = 1
    w.fill_(-1)
    capacity = (table.shape[1] + 1) * 64
    table = torch.nn.functional.pad(table, (0, 1), value=-1)
    scores = torch.full((512, 2, capacity), torch.nan, device=q.device)
    bounds = cu.new_full((len(q), 2), -1)
    with compile_target_scope(detect_compile_target(q.device.index)):
        run = get_paged_score_runner(q, keys, w, table, cu, lengths, None, scores, bounds, 32, 1, checked=True)
    run(0, len(q))
    expected_bounds = torch.zeros_like(bounds)
    expected_bounds[:3, 1] = lengths
    torch.testing.assert_close(bounds, expected_bounds)
    expected = torch.full_like(scores, torch.nan).view(-1, capacity)
    for row, count in [(1, 33), (2, 2241)]:
        ids = torch.arange(count, device=q.device)
        logical_keys = keys[table[row, ids // 64].long(), ids % 64, 0].float()
        expected[row, :count] = -logical_keys.relu() * (4 * 128) ** -0.5
    torch.testing.assert_close(scores.view_as(expected), expected, equal_nan=True)


def test_strided_score_reuses_each_address_width(score_cache):
    args = list(make_inputs())
    # Two queries and two capacity rows with just one sequence.
    args[3], args[4], args[5] = args[3][:1], args[4][:2], args[5][:1]
    for calls, layout in enumerate(("compact", "permuted", "broadcast", "wide"), 1):
        if layout == "permuted":
            for i in range(3):
                args[i] = args[i].transpose(0, 1).contiguous().transpose(0, 1)
        elif layout == "broadcast":
            args[0] = args[0][:, :1].expand_as(args[0])
            args[1] = args[1][:1].expand_as(args[1])
            args[2] = args[2][:1].expand_as(args[2])
        elif layout == "wide":
            # Singleton strides are unreachable but visible to TVM-FFI.
            args[3] = args[3].as_strided(args[3].shape, (2**31, 1))
            args[5] = args[5].as_strided((1,), (2**31 + 1,))
        output = paged_lightning_indexer(*args, topk=32)
        assert_paged_indexer_selection(args, output, 32)
        info = score_cache.cache_info()
        assert info.currsize == (2 if layout == "wide" else 1)
        assert info.hits + info.misses == calls


@pytest.mark.skipif(
    os.environ.get("ATTN_GYM_RUN_LARGE_INDEXER_TESTS") != "1",
    reason="set ATTN_GYM_RUN_LARGE_INDEXER_TESTS=1 for a 4 GiB active-offset test",
)
def test_strided_score_above_int32(score_cache, deterministic_algorithms):
    args = list(make_paged_indexer_test_inputs((1, 1, 1), (256,) * 3))
    args[3] = torch.nn.functional.pad(args[3], (0, 171), value=-1)
    compact = paged_lightning_indexer(*args, topk=7)
    assert_paged_indexer_selection(args, compact, 7)
    # Both page 2 (TMA) and weight row 2 (ordinary loads) start above INT32_MAX
    # in elements. Each stride itself still fits in int32.
    _, k, w, *_ = args
    stride = 2**30 + 16384
    if torch.cuda.mem_get_info()[0] < 6 * 2**30:
        pytest.skip("requires 6 GiB free device memory")
    storage = k.new_empty(2 * stride + 64 * 128 + 4)
    args[1] = storage.as_strided(k.shape, (stride, 128, 1)).copy_(k)
    args[2] = storage[64 * 128 :].as_strided(w.shape, (stride, 1)).copy_(w)
    output = paged_lightning_indexer(*args, topk=7)
    torch.testing.assert_close(output, compact)
    assert score_cache.cache_info().currsize == 2


@pytest.mark.skipif(
    os.environ.get("ATTN_GYM_RUN_LARGE_INDEXER_TESTS") != "1",
    reason="set ATTN_GYM_RUN_LARGE_INDEXER_TESTS=1 for the 8 GiB sequence-search test",
)
@pytest.mark.parametrize("generic_target", [False, True], ids=["native", "generic"])
def test_score_search_at_int32_limit(generic_target, score_cache, deterministic_algorithms, monkeypatch):
    if generic_target:
        monkeypatch.setenv("CUTE_DSL_ARCH", "sm_100")
    if torch.cuda.mem_get_info()[0] < 10 * 2**30:
        pytest.skip("requires 10 GiB free device memory")
    q, k, w, table, cu, lengths = make_paged_indexer_test_inputs((1,), (256,), tail=1)
    table = torch.nn.functional.pad(table, (0, 512), value=-1)
    expected = paged_lightning_indexer(q, k, w, table, cu, lengths, topk=7)
    assert_paged_indexer_selection((q, k, w, table, cu, lengths), expected, 7)

    # One backing supplies offsets ending in [..., 0, 1] and lengths ending in [..., 256].
    # Including the next entry of both views appends an empty request after the live one.
    backing = cu.new_zeros(2**31 + 4)
    backing[-4:] = cu.new_tensor([1, 1, 256, 0])
    for calls, (sequences, empty_tail) in enumerate([(2**31 - 2, False), (2**31 - 1, True), (2**31, False)], start=2):
        offsets = backing[:-2] if empty_tail else backing[:-3]
        lengths = backing if empty_tail else backing[:-1]
        actual = paged_lightning_indexer(
            q,
            k,
            w,
            table.expand(sequences, -1),
            offsets[-(sequences + 1) :],
            lengths[-sequences:],
            topk=7,
        )
        torch.testing.assert_close(actual, expected)
        info = score_cache.cache_info()
        if generic_target:
            assert info.currsize == 0
        else:
            assert info.currsize == (2 if sequences + 1 >= 2**31 else 1)
            assert info.hits + info.misses == calls


@pytest.mark.skipif(
    os.environ.get("ATTN_GYM_RUN_LARGE_INDEXER_TESTS") != "1",
    reason="set ATTN_GYM_RUN_LARGE_INDEXER_TESTS=1 for the 8 GiB bounds-offset test",
)
def test_score_final_slab_above_int32(requires_blackwell, native_paged_indexer_target):
    pytest.importorskip("cutlass.cute")
    from attn_gym.sparse.indexer.impl.paged_score_warpdrive import get_paged_score_runner
    from attn_gym.warpdrive.cache.target import compile_target_scope, detect_compile_target

    if torch.cuda.mem_get_info()[0] < 10 * 2**30:
        pytest.skip("requires 10 GiB free device memory")
    q, k, w, table, cu, lengths = make_paged_indexer_test_inputs((1,), (256,))
    # Launch just the last (inactive) capacity row. Only the bounds address,
    # 2 * start, needs 64 bits; the TMA row coordinate itself fits int32.
    start = 2**30
    q, w = q.expand(start + 1, -1, -1), w.expand(start + 1, -1)
    scores = q.new_empty((1, 2, 64), dtype=torch.float32)
    bounds = cu.new_empty((start + 1, 2))
    bounds[-1].fill_(-1)
    with compile_target_scope(detect_compile_target(q.device.index)):
        run = get_paged_score_runner(q, k, w, table, cu, lengths, None, scores, bounds, 7, 4)
    run(start, 1)
    assert bounds[-1].tolist() == [0, 0]


def test_compression_ratio_above_int32_yields_no_blocks(requires_blackwell):
    # Above the scorer threshold, narrowing this ratio to int32 would select as if it were 1.
    args = make_inputs()
    args[-1].clamp_max_(7)
    output = paged_lightning_indexer(*args, topk=512, compress_ratio=2**32 + 1)
    torch.testing.assert_close(output, torch.full_like(output, -1))


@pytest.mark.parametrize(
    "route",
    [
        "explicit-triton",
        "other-shape",
        "short-batch-large-heads",
        "misaligned-query",
        "small-grid",
        "illegal-tma-stride",
        "oversized-pages",
        "strided-feature",
    ],
)
def test_triton_scoring_remains_available(route, score_cache, triton_compiles):
    heads, dim = (3, 16) if route == "other-shape" else (4, 128)
    if route == "short-batch-large-heads":
        heads = 16
    args = list(make_inputs(heads=heads, dim=dim, reserved=8192 if route == "small-grid" else 8256))
    if route == "misaligned-query":
        q = args[0]
        args[0] = q.new_empty(q.numel() + 1)[1:].view_as(q).copy_(q)
    elif route == "illegal-tma-stride":
        # Too large for cuTensorMapEncodeTiled even though the page mode is a singleton.
        k = args[1][:1]
        args[1] = k.as_strided(k.shape, (2**39, *k.stride()[1:]))
        args[3].zero_()
    elif route == "oversized-pages":
        args[1] = args[1][:1].expand(2**32 + 1, -1, -1)
    elif route == "strided-feature":
        q = args[0]
        args[0] = q.transpose(1, 2).contiguous().transpose(1, 2)
    backend = "triton" if route == "explicit-triton" else "cute"
    actual = paged_lightning_indexer(*args, topk=512, kernel_options={"backend": backend})
    assert_paged_indexer_selection(args, actual, 512)
    assert score_cache.cache_info().currsize == 0
    assert triton_compiles["paged_score_tma_kernel"] + triton_compiles["paged_score_kernel"] > 0


@pytest.mark.parametrize(
    "heads,dtype", [(20, torch.float16), (32, torch.bfloat16), (48, torch.bfloat16), (64, torch.bfloat16)]
)
def test_warpdrive_large_head_counts(heads, dtype, score_cache, triton_compiles):
    args = make_paged_indexer_test_inputs((16,), (4096,), compress_ratio=1, dtype=dtype, heads=heads, head_dim=128)
    # Isolate the last live head in a padded tile (e.g. head 19 of N32, head 47 of N64).
    weights = args[2]
    weights[:, :-1] = 0
    weights[:, -1] = 1
    actual = paged_lightning_indexer(*args, topk=128, compress_ratio=1, kernel_options={"backend": "cute"})
    assert_paged_indexer_selection(args, actual, 128, ratio=1)
    assert score_cache.cache_info().currsize == 1
    assert triton_compiles["paged_score_tma_kernel"] == triton_compiles["paged_score_kernel"] == 0
