"""Explicit-scale MXFP8 selection from physically paged completed-block keys."""

import pytest
import torch

from attn_gym.sparse import BlockScales, paged_lightning_indexer
from attn_gym.testing.indexer import (
    assert_mxfp8_score_row,
    assert_paged_indexer_selection,
    check_scale_rewrite_fences,
    make_paged_indexer_test_inputs,
    random_block_scales,
    require_mxfp8_cuda,
    scale_fence_mutants,
)

pytestmark = pytest.mark.usefixtures("native_paged_indexer_target")


@pytest.fixture(params=["reference", "fused"])
def route(request):
    if request.param == "reference":
        return "cpu", "reference"
    require_mxfp8_cuda()
    return "cuda", "fused"


def paged_inputs(weight_dtype=torch.bfloat16, device="cpu") -> dict[str, torch.Tensor | BlockScales]:
    q = torch.zeros(4, 4, 128, device=device)
    q[:, 0, 0] = q[:, 0, 32] = q[:, 1, 64] = 1
    weights = torch.zeros(4, 4, dtype=weight_dtype, device=device)
    weights[:, 0], weights[:, 1] = 1, -1
    keys = torch.zeros(3, 64, 128, device=device)
    # Sequence 1's first logical page is physical page 2. Candidate 4 would win
    # without its negative head weight. Its last page has only one completed key.
    keys[2, 3, 0] = 2
    keys[2, 4, 0], keys[2, 4, 64] = 4, 32
    keys[0, 0, 32] = 1
    keys[0, 1:] = torch.nan
    qs = torch.ones(4, 4, 4, device=device)
    ks = torch.ones(3, 64, 4, device=device)
    qs[2, 0, 0] = 4
    ks[0, 0, 1] = 4
    ks[0, 1:] = torch.nan
    table = torch.tensor([[1, -1], [2, 0]], dtype=torch.int32, device=device)
    return {
        "query": q.to(torch.float8_e4m3fn),
        "key_cache": keys.to(torch.float8_e4m3fn),
        "weights": weights,
        "block_table": table,
        "cu_seqlens_q": table.new_tensor([0, 1, 3]),
        "seqused_k": table.new_tensor([2, 131]),
        "scales": BlockScales(qs.to(torch.float8_e8m0fnu), ks.to(torch.float8_e8m0fnu)),
    }


def test_scales_follow_physical_pages_and_packed_queries(route):
    device, impl = route
    operands = paged_inputs(device=device)
    actual = paged_lightning_indexer(**operands, topk=1, compress_ratio=2, impl=impl)
    # For row 1 key 64 beats key 3 by 4 to 2. Row 2's Q scale reverses this, 4 to 8.
    assert actual.tolist() == [[0], [64], [3], [-1]]


def test_fused_graph_replay_observes_scale_pages_and_query_offsets():
    require_mxfp8_cuda()
    operands = paged_inputs(device="cuda")

    def select():
        return paged_lightning_indexer(**operands, topk=1, compress_ratio=2)

    stream = torch.cuda.Stream()
    stream.wait_stream(torch.cuda.current_stream())
    with torch.cuda.stream(stream):
        warm = select()
    torch.cuda.current_stream().wait_stream(stream)
    assert warm.flatten().tolist() == [0, 64, 3, -1]
    graph = torch.cuda.CUDAGraph()
    with torch.cuda.graph(graph):
        selected = select()

    qs, ks = operands["scales"]
    qs[1, 0, 0], qs[2, 0, 0] = 4, 1
    graph.replay()
    assert selected.flatten().tolist() == [0, 3, 64, -1]
    ks[0, 0, 1] = 1
    graph.replay()
    assert selected.flatten().tolist() == [0, 3, 3, -1]
    # Repack: sequence 0 empties, and sequence 1 acquires a different first page.
    operands["cu_seqlens_q"].copy_(operands["cu_seqlens_q"].new_tensor([0, 0, 2]))
    operands["block_table"][1, 0] = 1
    graph.replay()
    assert selected.flatten().tolist() == [64, 64, -1, -1]


def test_mxfp8_batch_invariant_is_reference_only(route):
    device, impl = route
    operands = paged_inputs(device=device)
    kwargs = {
        "topk": 1,
        "compress_ratio": 2,
        "impl": impl,
        "kernel_options": {"batch_invariant": True},
    }
    if impl == "reference":
        assert paged_lightning_indexer(**operands, **kwargs).tolist() == [[0], [64], [3], [-1]]
    else:
        with pytest.raises(ValueError, match="MXFP8.*batch_invariant=False"):
            paged_lightning_indexer(**operands, **kwargs)


@pytest.mark.parametrize(
    "options,arch,message",
    [({"backend": "triton"}, None, "CuTe backend"), ({}, "sm_100", "CUTE_DSL_ARCH=sm_100")],
)
def test_fused_rejects_unsupported_mxfp8_scorer(options, arch, message, monkeypatch):
    require_mxfp8_cuda()
    if arch:
        monkeypatch.setenv("CUTE_DSL_ARCH", arch)
    with pytest.raises(ValueError, match=message):
        paged_lightning_indexer(**paged_inputs(device="cuda"), topk=1, kernel_options=options)


@pytest.mark.parametrize("index", [0, 1], ids=["query", "key"])
def test_strided_scales_are_reference_only(route, index):
    device, impl = route
    operands = paged_inputs(device=device)
    scales = list(operands["scales"])
    scales[index] = scales[index].transpose(1, 2).contiguous().transpose(1, 2)
    operands["scales"] = tuple(scales)
    if impl == "fused":
        with pytest.raises(ValueError, match="compact.*scales"):
            paged_lightning_indexer(**operands, topk=1, compress_ratio=2)
    else:
        actual = paged_lightning_indexer(**operands, topk=1, compress_ratio=2, impl=impl)
        assert actual.flatten().tolist() == [0, 64, 3, -1]


def test_unscaled_e4m3_reference_selects_raw_winner():
    operands = paged_inputs()
    del operands["scales"]
    for name in ("query", "key_cache", "weights"):
        operands[name] = operands[name].to(torch.float8_e4m3fn)
    actual = paged_lightning_indexer(**operands, topk=1, compress_ratio=2, impl="reference")
    assert actual.tolist() == [[0], [3], [3], [-1]]


def test_fused_unscaled_e4m3_rejected_before_empty_output():
    require_mxfp8_cuda()
    operands = paged_inputs(device="cuda")
    del operands["scales"]
    operands["weights"] = operands["weights"].to(operands["query"].dtype)
    with pytest.raises(ValueError, match="requires both q_scale and k_scale"):
        paged_lightning_indexer(**operands, topk=0)


def test_fp32_weights_preserve_winner_after_head_cancellation(route):
    device, impl = route
    q = torch.zeros(1, 4, 128, device=device)
    q[0, :2, 0] = q[0, 2, 1] = 1
    keys = torch.zeros(1, 64, 128, device=device)
    keys[0, 0, 0] = keys[0, 1, 1] = 1
    table = torch.zeros(1, 1, dtype=torch.int32, device=device)
    actual = paged_lightning_indexer(
        q.to(torch.float8_e4m3fn),
        keys.to(torch.float8_e4m3fn),
        torch.tensor([[1 + 2**-11, -1, 2**-12, 0]], device=device, dtype=torch.float32),
        table,
        table.new_tensor([0, 1]),
        table.new_tensor([2]),
        topk=1,
        compress_ratio=1,
        scales=(
            torch.ones(1, 4, 4, device=device).to(torch.float8_e8m0fnu),
            torch.ones(1, 64, 4, device=device).to(torch.float8_e8m0fnu),
        ),
        impl=impl,
    )
    # Key 0 scores 2^-11 versus key 1's 2^-12. BF16-rounded weights reverse them.
    assert actual.item() == 0


def test_opposite_scale_exponents_and_cancellation(route):
    device, impl = route
    q = torch.zeros(1, 4, 128, device=device)
    q[0, 0, 0] = q[0, 0, 32] = 448
    keys = torch.zeros(1, 64, 128, device=device)
    keys[0, 0, 0], keys[0, 0, 32] = 2, -2
    keys[0, 1, 0] = 1
    qs = torch.ones(1, 4, 4, device=device)
    ks = torch.ones(1, 64, 4, device=device)
    qs[..., 0], ks[..., 0] = 2.0**120, 2.0**-120
    table = torch.zeros(1, 1, dtype=torch.int32, device=device)
    actual = paged_lightning_indexer(
        q.to(torch.float8_e4m3fn),
        keys.to(torch.float8_e4m3fn),
        torch.ones(1, 4, device=device),
        table,
        table.new_tensor([0, 1]),
        table.new_tensor([2]),
        topk=1,
        compress_ratio=1,
        scales=(qs.to(torch.float8_e8m0fnu), ks.to(torch.float8_e8m0fnu)),
        impl=impl,
    )
    # Dequantizing Q first overflows FP32. With combined factors the unnormalized
    # scores are 896 - 896 and 448; applying ReLU per 32-channel group also fails.
    assert actual.item() == 1


def test_cuda_op_rejects_scales_for_bf16_before_empty_output(requires_blackwell):
    from attn_gym.sparse.indexer.ops import _paged_indexer_op

    x = paged_inputs(device="cuda")
    with pytest.raises(ValueError, match="only supported for MXFP8"):
        _paged_indexer_op(
            x["query"].bfloat16(),
            x["key_cache"].bfloat16(),
            x["weights"],
            x["block_table"],
            x["cu_seqlens_q"],
            x["seqused_k"],
            0,
            2,
            None,
            "cute",
            *x["scales"],
        )


def test_empty_candidate_table_returns_padding(route):
    device, impl = route
    x = paged_inputs(device=device)
    x["block_table"] = x["block_table"].new_empty((2, 0))
    x["seqused_k"].zero_()
    result = paged_lightning_indexer(**x, topk=1, impl=impl)
    assert result.tolist() == [[-1], [-1], [-1], [-1]]


def test_reference_multiquery_suffix_uses_per_query_scales():
    # Cross the reference's query-tile boundary. Scaling group 0 breaks the tie
    # between the two keys; swapping the group scales must swap the selected ID.
    n = 131
    q = torch.ones(n, 1, 64).to(torch.float8_e4m3fn)
    k = torch.zeros(1, 2, 64)
    k[0, 0, 0] = k[0, 1, 32] = 1
    qs = torch.ones(n, 1, 2)
    qs[::2, :, 0] = qs[1::2, :, 1] = 2
    cu = torch.tensor([0, n], dtype=torch.int32)
    ids = paged_lightning_indexer(
        q,
        k.to(q.dtype),
        torch.ones(n, 1),
        cu.new_tensor([[0]]),
        cu,
        cu.new_tensor([n * 2]),
        topk=1,
        compress_ratio=n,
        query_positions=cu.new_full((n,), n * 2 - 1),
        scales=(qs.to(torch.float8_e8m0fnu), torch.ones(1, 2, 2).to(torch.float8_e8m0fnu)),
        impl="reference",
    )
    assert ids[:, 0].tolist() == [i % 2 for i in range(n)]


def test_checked_paged_mxfp8_score_ring_wrap(monkeypatch):
    require_mxfp8_cuda()
    from attn_gym.sparse.indexer.impl.paged_score_mxfp8 import (
        PagedMXFP8Score,
        get_paged_mxfp8_score_runner,
    )
    from attn_gym.warpdrive.cache.target import compile_target_scope, detect_compile_target

    # One CTA per row: the long row wraps the K/scale/acc rings and fetches a second
    # batch of shuffled physical page IDs on its final, ragged M128 tile.
    monkeypatch.setattr(PagedMXFP8Score, "resident_ctas", lambda self, device: 1)
    counts = (0, 33, 16 * 128 + 1)
    q, keys, w, table, cu, lengths = make_paged_indexer_test_inputs((1, 1, 1), counts, compress_ratio=1)
    q, keys = q.to(torch.float8_e4m3fn), keys.to(torch.float8_e4m3fn)
    rng = torch.Generator(device=q.device).manual_seed(91)
    qs, ks = random_block_scales(q, rng), random_block_scales(keys, rng)
    page_size = keys.shape[1]
    for row, count in enumerate(counts):
        if count:
            page = table[row, (count - 1) // page_size].long()
            keys.view(torch.uint8)[page, count % page_size :] = 127  # E4M3FN NaN
            ks.view(torch.uint8)[page, count % page_size :] = 255  # E8M0 NaN
    scores = torch.full((len(q), table.shape[1] * page_size), torch.inf, device=q.device)
    bounds = cu.new_full((len(q), 2), -1)
    with compile_target_scope(detect_compile_target(q.device.index)):
        run = get_paged_mxfp8_score_runner(
            q, keys, w, table, cu, lengths, None, scores, bounds, 7, 1, qs, ks, checked=True
        )
        run(0, len(q))

    torch.testing.assert_close(bounds, torch.stack((torch.zeros_like(lengths), lengths), dim=1))
    for row, count in enumerate(counts):
        assert scores[row, count:].isposinf().all(), "wrote a masked paged score"
        if count:
            ids = torch.arange(count, device=q.device)
            physical = table[row, ids // page_size].long()
            slots = ids % page_size
            assert_mxfp8_score_row(
                scores[row, :count],
                q[row],
                keys.view(torch.uint8)[physical, slots].view(keys.dtype),
                w[row],
                qs[row],
                ks.view(torch.uint8)[physical, slots].view(ks.dtype),
            )


def test_paged_mxfp8_score_handoffs(tmp_path, sm100_target):
    pytest.importorskip("cutlass.cute.nvgpu.tcgen05", reason="CuTeDSL 4.7+ required")
    from attn_gym.sparse.indexer.impl.paged_score_mxfp8 import (
        PagedMXFP8Score,
        compile_paged_mxfp8_score,
    )
    from attn_gym.testing.warpdrive import code_without_line_info
    from attn_gym.warpdrive.named import TMEM_TEARDOWN_BARRIER_ID
    from attn_gym.warpdrive.ptx_check import (
        capture_ptx,
        check_bulk_copies,
        check_tcgen05_sync,
        check_tmem_handoffs,
        read_ptx,
    )

    op = PagedMXFP8Score("bfloat16", 4, 128, 64, False)

    def compile_ptx(directory, lineinfo):
        with capture_ptx(directory, lineinfo=lineinfo) as out:
            compile_paged_mxfp8_score.__wrapped__(op)
        (ptx_file,) = out.glob("*.ptx")
        return read_ptx(ptx_file)

    ptx, lined = compile_ptx(tmp_path / "production", False), compile_ptx(tmp_path / "lineinfo", True)
    # Only line information marks the scale copy that unchecked("copy-drain") audits.
    assert code_without_line_info(lined) == code_without_line_info(ptx)
    findings = [f for f in check_tcgen05_sync(ptx, teardown_barrier=TMEM_TEARDOWN_BARRIER_ID) if f.rule != "copy-drain"]
    findings += [
        f for f in check_tcgen05_sync(lined, teardown_barrier=TMEM_TEARDOWN_BARRIER_ID) if f.rule == "copy-drain"
    ]
    findings += check_bulk_copies(ptx) + check_tmem_handoffs(ptx)
    assert not findings, "\n".join(f.describe() for f in findings)
    checks = op.checks()
    assert checks.channels["q"].tma == checks.channels["k"].tma == "verified", op.describe()
    check_scale_rewrite_fences(ptx, op)
    for mutant in scale_fence_mutants(ptx, op).values():
        with pytest.raises(AssertionError):
            check_scale_rewrite_fences(mutant, op)


def test_fp64_dequantized_oracle(route):
    device, impl = route
    args = make_paged_indexer_test_inputs((2, 1), (280, 771), tail=1, device=device)
    q, keys, weights, table, cu, lengths = args
    q, keys = q.to(torch.float8_e4m3fn), keys.to(torch.float8_e4m3fn)
    rng = torch.Generator(device=device).manual_seed(91)

    qs, ks = random_block_scales(q, rng), random_block_scales(keys, rng)
    positions = cu.new_tensor([267, -1, 767, -1])
    actual = paged_lightning_indexer(
        q,
        keys,
        weights,
        table,
        cu,
        lengths,
        topk=7,
        query_positions=positions,
        impl=impl,
        scales=(qs, ks),
    )
    # Independently dequantize operands in FP64 before the oracle gathers logical keys.
    q64 = q.double() * qs.double().repeat_interleave(32, dim=-1)
    k64 = keys.double() * ks.double().repeat_interleave(32, dim=-1)
    assert_paged_indexer_selection((q64, k64, weights, table, cu, lengths), actual, 7, positions=positions)


def test_key_scales_follow_physical_cache_shape():
    operands = paged_inputs()
    qs, ks = operands["scales"]
    operands["scales"] = (qs, ks[:1])
    with pytest.raises(ValueError, match="k_scale must have shape"):
        paged_lightning_indexer(**operands, topk=1, impl="reference")


@pytest.mark.usefixtures("fresh_compile_cache")
def test_fullgraph_reuses_mxfp8_scorer_across_shapes():
    require_mxfp8_cuda()
    from attn_gym.sparse.indexer.impl.paged_score_mxfp8 import compile_paged_mxfp8_score

    compile_paged_mxfp8_score.cache_clear()
    select = torch.compile(paged_lightning_indexer, fullgraph=True, dynamic=True)
    # Native pages have 64 candidates: cross singleton, aligned and odd classes in
    # table width, not candidate capacity (which is necessarily a multiple of 64).
    for batch, pages, tail in [(1, 1, 0), (16, 16, 0), (3, 5, 2)]:
        capacity = 64 * pages
        q, keys, w, table, cu, lengths = make_paged_indexer_test_inputs(
            (1,) * batch, (capacity,) * batch, compress_ratio=1, tail=tail
        )
        # Put each sequence's unique winner on its last shuffled physical page.
        slot = torch.arange(1, batch + 1, device=q.device)
        q.fill_(1)
        w.fill_(1)
        keys.zero_()
        keys[table[:, -1].long(), slot, 0] = 1
        ids = select(
            q.to(torch.float8_e4m3fn),
            keys.to(torch.float8_e4m3fn),
            w,
            table,
            cu,
            lengths,
            scales=(
                torch.ones(*q.shape[:-1], 4, device=q.device).to(torch.float8_e8m0fnu),
                torch.ones(*keys.shape[:-1], 4, device=q.device).to(torch.float8_e8m0fnu),
            ),
            topk=1,
            compress_ratio=1,
        )
        expected = torch.cat(((capacity - 64 + slot).int(), cu.new_full((tail,), -1)))
        torch.testing.assert_close(ids[:, 0], expected)
    info = compile_paged_mxfp8_score.cache_info()
    assert info.currsize == 1 and info.hits + info.misses == 3
