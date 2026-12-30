"""Reference and slab-boundary checks for the bounded-workspace CuTe indexer."""

import os
from types import SimpleNamespace
from unittest.mock import Mock

import pytest
import torch

from attn_gym._backends.arch import cuda_runs_sm100_kernels
from attn_gym._backends.cute.utils import requires_int64_abi
from attn_gym.sparse.indexer import lightning_indexer, paged_lightning_indexer
from attn_gym.sparse.indexer.impl import cute as impl
from attn_gym.testing.indexer import (
    assert_indexer_selection,
    make_indexer_test_inputs,
    make_paged_indexer_test_inputs,
)

CUTE_SUPPORTED = cuda_runs_sm100_kernels()


@pytest.mark.parametrize("sm_count", [1, 148, 1024])
@pytest.mark.parametrize("batch", [1, 3, 64])
@pytest.mark.parametrize("tokens", [1, 65, 1023, 1024, 1025, 4096, 65537, 2**20, 2**22])
def test_score_workspace_bound(sm_count, batch, tokens):
    """Score scratch has a row cap and a bounded byte cap independent of B and T."""
    pairs = impl.score_workspace_pairs(batch, tokens, tokens, sm_count=sm_count)
    budget = impl.score_workspace_budget_bytes(sm_count=sm_count)
    assert 1 <= pairs <= min(512, batch * ((tokens + 1) // 2))
    assert pairs * 2 * tokens * 4 <= budget
    # Compressed candidates shrink each row, so more pairs fit in the same bytes.
    assert impl.score_workspace_pairs(batch, tokens, max(1, tokens // 4), sm_count=sm_count) >= pairs


def test_score_workspace_pairs_fill_sms():
    """Multi-slab launches fill whole SM waves up to 2 MiB/SM, bounded by VRAM and the 512 MiB cap."""
    # 152 SMs, 284 GiB (GB300): 304 MiB -> 304 pairs (2 waves) at 128K, 456 pairs (3 waves) at 64K.
    gb300_mem = 284 * 1024**3
    assert impl.score_workspace_pairs(1, 131072, 131072, sm_count=152, total_memory_bytes=gb300_mem) == 304
    assert impl.score_workspace_pairs(1, 65536, 65536, sm_count=152, total_memory_bytes=gb300_mem) == 456
    # 148 SMs, 180 GiB (B200): 296 MiB -> 296 pairs (2 waves) at 128K, 444 pairs (3 waves) at 64K.
    b200_mem = 180 * 1024**3
    assert impl.score_workspace_pairs(1, 131072, 131072, sm_count=148, total_memory_bytes=b200_mem) == 296
    assert impl.score_workspace_pairs(1, 65536, 65536, sm_count=148, total_memory_bytes=b200_mem) == 444
    # Smaller-VRAM GPUs clamp to total_memory // 256 (16 GiB -> 64 MiB -> 256 pairs at 32K, 128 at 64K).
    assert impl.score_workspace_pairs(1, 131072, 32768, sm_count=64, total_memory_bytes=16 * 1024**3) == 256
    assert impl.score_workspace_pairs(1, 131072, 65536, sm_count=64, total_memory_bytes=16 * 1024**3) == 128
    # Huge SM count still respects the 512 MiB hard ceiling.
    assert impl.score_workspace_budget_bytes(sm_count=1024, total_memory_bytes=1024 * 1024**3) == 512 * 1024 * 1024
    # Single-slab work keeps all pairs without splitting into an extra launch.
    assert impl.score_workspace_pairs(1, 512, 128, sm_count=148, total_memory_bytes=b200_mem) == 256


def test_slab_needs_scores_skips_only_all_visible_slabs():
    """Only dense slabs where every row has visible <= topk may skip scoring."""
    # Causal C=1, K=2048, T=4096: pairs 0..1023 cover queries 0..2047 (max visible = 2048 <= 2048).
    assert not impl.slab_needs_scores(
        0, 456, tokens=4096, candidates=4096, topk=2048, causal=True, compress_ratio=1, packed=False
    )
    assert not impl.slab_needs_scores(
        568, 456, tokens=4096, candidates=4096, topk=2048, causal=True, compress_ratio=1, packed=False
    )
    # Pair 1024 covers queries 2048..2049 (visible = 2049..2050 > 2048).
    assert impl.slab_needs_scores(
        1024, 456, tokens=4096, candidates=4096, topk=2048, causal=True, compress_ratio=1, packed=False
    )
    # Straddling batch boundary includes batch 0's final pair (q = tokens - 1) -> must score.
    assert impl.slab_needs_scores(
        2040, 16, tokens=4096, candidates=4096, topk=2048, causal=True, compress_ratio=1, packed=False
    )
    # Batch 1 prefix pairs 2048..2503 reset local queries to 0..911 -> skip again.
    assert not impl.slab_needs_scores(
        2048, 456, tokens=4096, candidates=4096, topk=2048, causal=True, compress_ratio=1, packed=False
    )
    # Compressed C=4, K=1024: queries 0..4095 have visible <= 1024 (pairs 0..2047).
    assert not impl.slab_needs_scores(
        0, 456, tokens=16384, candidates=4096, topk=1024, causal=True, compress_ratio=4, packed=False
    )
    assert impl.slab_needs_scores(
        2048, 456, tokens=16384, candidates=4096, topk=1024, causal=True, compress_ratio=4, packed=False
    )
    # Odd T=4097, K=2048, batch=2: pairs_per_batch=2049, batch 1 starts at pair 2049.
    assert not impl.slab_needs_scores(
        2049, 100, tokens=4097, candidates=4097, topk=2048, causal=True, compress_ratio=1, packed=False
    )
    # Noncausal skips iff candidates <= topk; packed never skips from host shapes.
    assert not impl.slab_needs_scores(
        0, 32, tokens=64, candidates=128, topk=128, causal=False, compress_ratio=1, packed=False
    )
    assert impl.slab_needs_scores(
        0, 32, tokens=64, candidates=129, topk=128, causal=False, compress_ratio=1, packed=False
    )
    assert impl.slab_needs_scores(0, 32, tokens=64, candidates=16, topk=128, causal=True, compress_ratio=1, packed=True)


@pytest.fixture
def radix_impl():
    """Load the optional backend only on compatible hardware."""
    if not CUTE_SUPPORTED:
        pytest.skip("SM100-family GPU required for the CuTe radix port")
    pytest.importorskip("cutlass.cute")
    return impl


@pytest.mark.parametrize("dtype", [torch.float16, torch.bfloat16])
@pytest.mark.parametrize("causal", [False, True])
@pytest.mark.parametrize("heads", [32, 64])
@pytest.mark.parametrize("tokens,topk", [(1, 1), (65, 0), (129, 37), (257, 128)])
def test_radix_selection(radix_impl, dtype, causal, heads, tokens, topk):
    """Both precisions and masks preserve indices and FP64 selection-regret bounds."""
    q, k, weights = make_indexer_test_inputs(tokens, heads, 128, dtype)
    actual = lightning_indexer(q, k, weights, topk, causal=causal, kernel_options={"backend": "cute"})
    assert_indexer_selection(actual, q, k, weights, topk, causal)


@pytest.mark.parametrize("dtype", [torch.float16, torch.bfloat16])
@pytest.mark.parametrize("causal", [False, True])
@pytest.mark.parametrize("heads,head_dim", [(2, 16), (66, 48), (128, 128), (130, 96), (258, 384)])
def test_radix_generic_scores(radix_impl, dtype, causal, heads, head_dim):
    """Tiled score generation covers head/reduction tails without shape-sized SMEM."""
    inputs = make_indexer_test_inputs(65, heads, head_dim, dtype)
    actual = lightning_indexer(*inputs, 16, causal=causal, kernel_options={"backend": "cute"})
    assert_indexer_selection(actual, *inputs, 16, causal)


@pytest.mark.parametrize("causal", [False, True])
@pytest.mark.parametrize("heads,dim", [(32, 128), (66, 48)])
def test_radix_reuses_slab_across_batches(radix_impl, monkeypatch, causal, heads, dim):
    """Odd batch tails and a partial final slab never alias other score rows."""
    monkeypatch.setattr(radix_impl, "_MAX_SCORE_PAIRS", 4)
    inputs = make_indexer_test_inputs(17, heads, dim, torch.bfloat16, batch=3)
    actual = lightning_indexer(*inputs, 7, causal=causal, kernel_options={"backend": "cute"})
    assert_indexer_selection(actual, *inputs, 7, causal)


@pytest.mark.parametrize(
    "batch,tokens,capacity,sm_count,expected",
    [
        (1, 1025, 512, 1024, [512, 1]),
        (3, 17, 4, 1024, [4] * 6 + [3]),
        # A capacity above one wave rounds down to whole waves.
        (3, 17, 4, 3, [3] * 9),
    ],
)
def test_radix_launches_only_active_pairs(radix_impl, monkeypatch, batch, tokens, capacity, sm_count, expected):
    """Both launch grids use the final slab's live extent, not its allocation capacity."""
    monkeypatch.setattr(radix_impl, "_MAX_SCORE_PAIRS", capacity)
    real_properties = radix_impl.get_device_properties
    monkeypatch.setattr(
        radix_impl,
        "get_device_properties",
        lambda device: SimpleNamespace(
            major=real_properties(device).major, minor=real_properties(device).minor, multi_processor_count=sm_count
        ),
    )
    score_kernel, topk_kernel = Mock(), Mock()
    monkeypatch.setattr(radix_impl, "_compile_scores", lambda *args: score_kernel)
    monkeypatch.setattr(radix_impl, "_compile_topk", lambda *args: topk_kernel)
    q, k, weights = make_indexer_test_inputs(tokens, 32, 128, torch.bfloat16, batch=batch)
    inputs = (
        q.transpose(1, 2).contiguous().transpose(1, 2),
        k.transpose(0, 1).contiguous().transpose(0, 1),
        weights.transpose(1, 2).contiguous().transpose(1, 2),
    )
    lightning_indexer(*inputs, 7, causal=True, kernel_options={"backend": "cute"})
    assert [call.args[0].shape[0] for call in topk_kernel.call_args_list] == expected
    topk_by_start = {int(call.args[2]): call.args[0] for call in topk_kernel.call_args_list}
    expected_score_slabs = [
        count
        for start, count in zip(
            [sum(expected[:i]) for i in range(len(expected))],
            expected,
            strict=True,
        )
        if radix_impl.slab_needs_scores(
            start,
            count,
            tokens=tokens,
            candidates=tokens,
            topk=7,
            causal=True,
            compress_ratio=1,
            packed=False,
        )
    ]
    assert [call.args[3].shape[0] for call in score_kernel.call_args_list] == expected_score_slabs
    for call in score_kernel.call_args_list:
        for actual, original in zip(call.args[:3], inputs):
            assert actual.data_ptr() == original.data_ptr()
            assert actual.stride() == original.stride()
        assert call.args[3] is topk_by_start[int(call.args[4])]


def test_radix_rejects_multi_cta_cluster(radix_impl):
    from attn_gym.sparse.indexer.impl.cute_topk import IndexerTopKKernel
    from attn_gym.warpdrive import Cluster

    op = IndexerTopKKernel(17, False, cluster=Cluster(2, 1))
    with pytest.raises(ValueError, match="one CTA per row"):
        radix_impl._compile_topk_kernel.__wrapped__(op, False)


@pytest.mark.parametrize("use_int64_offsets", [False, True])
@pytest.mark.parametrize("contiguous_weight_heads", [False, True])
def test_radix_fake_tensor_abi(monkeypatch, use_int64_offsets, contiguous_weight_heads):
    """Only Q/K's D stride and an available unit weight-head stride are static."""
    pytest.importorskip("cutlass.cute")
    monkeypatch.setattr(impl, "compile_tvm_ffi", lambda operation, *args, **kwargs: args)
    q, k, weights, scores, *_ = impl._compile_scores.__wrapped__(
        torch.bfloat16, 32, 128, True, 1, use_int64_offsets, contiguous_weight_heads, False
    )
    from attn_gym.sparse.indexer.impl.cute_topk import IndexerTopKKernel

    operation = IndexerTopKKernel(37, True, use_int64_offsets)
    topk_scores, output, *_ = impl._compile_topk_kernel.__wrapped__(operation, False)
    width = 64 if use_int64_offsets else 32
    assert q._assumed_align == k._assumed_align == 16
    assert weights._assumed_align == 2
    for tensor in (q, k):
        assert tensor.stride[-1] == 1
        assert all(stride.width == width and stride.divisibility == 8 for stride in tensor.stride[:-1])
    if contiguous_weight_heads:
        assert weights.stride[-1] == 1
    dynamic_weight_strides = weights.stride[:-1] if contiguous_weight_heads else weights.stride
    assert all(stride.width == width and stride.divisibility == 1 for stride in dynamic_weight_strides)
    for tensor in (scores, topk_scores, output):
        assert tensor.stride[-1] == 1
        assert tensor.stride[0].width == width


@pytest.mark.parametrize("operand", [0, 1, 2], ids=["q", "k", "weights"])
@pytest.mark.parametrize("heads,dim", [(32, 128), (66, 48)])
@pytest.mark.parametrize("dtype", [torch.float16, torch.bfloat16])
def test_radix_input_alignment(radix_impl, operand, heads, dim, dtype):
    """Only TMA operands require 16-byte bases; contiguous weights may start at any element."""
    inputs = list(make_indexer_test_inputs(65, heads, dim, dtype))
    tensor = inputs[operand]
    shifted = torch.empty(tensor.numel() + 1, device=tensor.device, dtype=dtype)[1:]
    inputs[operand] = shifted.view_as(tensor).copy_(tensor)
    assert inputs[operand].is_contiguous() and inputs[operand].data_ptr() % 16 == 2
    if operand < 2:
        with pytest.raises(ValueError, match="16-byte aligned"):
            lightning_indexer(*inputs, 16, causal=True, kernel_options={"backend": "cute"})
    else:
        actual = lightning_indexer(*inputs, 16, causal=True, kernel_options={"backend": "cute"})
        assert_indexer_selection(actual, *inputs, 16, True)


@pytest.mark.parametrize("layout", ["permuted", "padded", "broadcast"])
@pytest.mark.parametrize("heads,dim", [(32, 128), (64, 128), (66, 96)])
@pytest.mark.parametrize("dtype", [torch.float16, torch.bfloat16])
@pytest.mark.parametrize("causal", [False, True])
def test_radix_strided_inputs(radix_impl, monkeypatch, layout, heads, dim, dtype, causal):
    """Packed and generic scorers preserve independent outer strides without input copies."""
    batch, tokens = 3, 257
    monkeypatch.setattr(radix_impl, "_MAX_SCORE_PAIRS", 5)
    q, k, weights = make_indexer_test_inputs(tokens, heads, dim, dtype, batch=batch)
    match layout:
        case "permuted":
            q = q.permute(2, 0, 1, 3).contiguous().permute(1, 2, 0, 3)
            k = k.transpose(0, 1).contiguous().transpose(0, 1)
            weights = weights.permute(2, 1, 0).contiguous().permute(2, 1, 0)
        case "padded":
            q = torch.full((batch, tokens + 1, heads + 2, dim + 16), torch.nan, device="cuda", dtype=dtype)[
                :, :tokens, :heads, :dim
            ].copy_(q)
            k = torch.full((batch, tokens + 1, dim + 16), torch.nan, device="cuda", dtype=dtype)[
                :, :tokens, :dim
            ].copy_(k)
            weights = torch.full((batch, tokens + 1, heads + 1), torch.nan, device="cuda", dtype=dtype)[
                :, :tokens, :heads
            ].copy_(weights)
        case "broadcast":
            q = q[:, :, :1, :].expand_as(q)
            k = k[:1].expand_as(k)
            weights = weights[:, :1, :1].expand_as(weights)
    assert not q.is_contiguous() and not k.is_contiguous() and not weights.is_contiguous()
    actual = lightning_indexer(q, k, weights, 37, causal=causal, kernel_options={"backend": "cute"})
    assert_indexer_selection(actual, q, k, weights, 37, causal)


@pytest.mark.parametrize("operand", [0, 1], ids=["q", "k"])
@pytest.mark.parametrize("layout", ["strided_reduction", "unaligned_rows"])
def test_radix_rejects_non_tma_layout(radix_impl, operand, layout):
    """Reject only the last-stride/alignment requirements needed by TMA."""
    inputs = list(make_indexer_test_inputs(65, 32, 128, torch.bfloat16))
    tensor = inputs[operand]
    if layout == "strided_reduction":
        inputs[operand] = tensor.transpose(-1, -2).contiguous().transpose(-1, -2)
    else:
        inputs[operand] = torch.empty((*tensor.shape[:-1], tensor.shape[-1] + 1), device="cuda", dtype=tensor.dtype)[
            ..., :-1
        ].copy_(tensor)
    with pytest.raises(ValueError, match="unit last strides and 16-byte aligned"):
        lightning_indexer(*inputs, 16, kernel_options={"backend": "cute"})


def _lowest_index_topk(rows: torch.Tensor, topk: int, paged: bool = False) -> torch.Tensor:
    """Exact CuTe selection contract: highest ordered FP32 keys, lowest index on ties."""
    if paged:
        rows = rows + 0.0  # The paged selector's key ranks -0.0 with +0.0.
    bits = rows.view(torch.int32).long()
    # The document selector's monotonic key, under which -0.0 ranks below +0.0.
    keys = torch.where(bits < 0, ~bits & 0xFFFFFFFF, bits + 2**31)
    ranked = keys.sort(dim=-1, descending=True, stable=True).indices
    return ranked[:, :topk].sort(-1).values


@pytest.mark.parametrize(
    "distribution",
    [
        "random",
        "ties",
        "few_values",
        "clustered",
        "signed_zero",
        "near_ties",
        "whole_bucket",
        "tail_ties",
        "needed_ties",
        "late_winner",
    ],
)
@pytest.mark.parametrize("topk", [1, 37, 512, 1024, 4096])
@pytest.mark.parametrize("tokens", [4097, 65536 + 97])
@pytest.mark.parametrize("deterministic", [False, True])
@pytest.mark.parametrize("paged", [False, True], ids=["document", "paged"])
def test_radix_threshold_and_overflow(radix_impl, distribution, topk, tokens, deterministic, paged):
    """Selection is exact across ties and shrink overflow; deterministic mode is repeatable.

    The deterministic kernel must return the ascending lowest-index selection on every
    call; the fast kernel must return some valid Top-K set. ``few_values`` leaves
    ambiguous ties inside the shrink buffer; ``ties`` and ``clustered`` overflow it.
    Rows above 65536 candidates take the multi-window sort. Homogeneous or fully needed
    boundary buckets finish without refinement, so ``clustered`` (and long ``few_values``
    rows) cover the full-row refinement fallback; ``near_ties`` shares a coarse bin without
    being homogeneous. The paged decode selector also reads row bounds.
    """
    import cutlass

    from attn_gym.warpdrive.cache.target import compile_target_scope, detect_compile_target

    generator = torch.Generator(device="cuda").manual_seed(32)
    scores = torch.randn(2, 2, tokens, device="cuda", generator=generator)
    ids = torch.arange(tokens, device="cuda")
    ones = torch.ones_like(scores)
    match distribution:
        case "ties":
            scores.fill_(-1)
        case "few_values":
            scores = torch.randint(0, 16, scores.shape, device="cuda", generator=generator).float()
        case "clustered":
            # Every candidate lands in bin0, overflowing the 2048-entry shrink slab;
            # tiny spacings also force refinement through the low ten key bits.
            scores = 1 + scores.abs() * 1e-5
        case "signed_zero":
            scores = torch.copysign(torch.zeros_like(scores), scores)
        case "near_ties":
            scores = torch.where(ids < tokens // 2, ones, torch.nextafter(ones, 2 * ones))
        case "whole_bucket":
            # The whole boundary bucket is needed, although it is not homogeneous.
            scores = torch.where(
                ids < topk // 2,
                torch.nextafter(2 * ones, 3 * ones),
                torch.where(ids < topk, 2 * ones, -ones),
            )
        case "tail_ties":
            # The tie budget isn't met until the tail, potentially in the next bitmap window.
            scores = torch.where(ids >= tokens - topk - 1, ones, -ones)
        case "needed_ties":
            # Exactly K tied candidates, so the homogeneous boundary bin is wholly needed.
            scores = torch.where(ids >= tokens - topk, ones, -ones)
        case "late_winner":
            # Satisfying the tie budget early must not lose a later strict winner.
            scores = torch.where(ids == tokens - 1, 2 * ones, torch.where(ids <= topk, 1, -1))
    # Four query rows rank all candidates; only the score slab needs the long dimension.
    rows = scores.view(4, tokens)
    output = torch.empty((1, rows.size(0), topk), device="cuda", dtype=torch.int32)
    visible = torch.full((rows.size(0),), tokens, device="cuda", dtype=torch.int32)
    bounds = None
    with compile_target_scope(detect_compile_target()):
        if paged:
            visible[1] -= 1  # Unaligned visible tail; every row keeps at least K candidates.
            bounds = torch.stack([torch.zeros_like(visible), visible], 1)
            kernel = radix_impl._compile_topk(topk, False, 1, False, deterministic, True, paged=True)
        else:
            kernel = radix_impl._compile_topk(topk, False, 1, False, deterministic, False)
    valid = rows.masked_fill(ids >= visible[:, None], -torch.inf)
    expected = _lowest_index_topk(valid, topk, paged)
    for _ in range(3 if deterministic else 1):
        # The deterministic kernel may overwrite its score slab, so use fresh scores.
        kernel(scores.clone(), output, cutlass.Int32(0), bounds)
        actual = output[0].long()
        if deterministic:
            torch.testing.assert_close(actual, expected, rtol=0, atol=0)
        else:
            ordered = actual.sort(-1).values
            assert ((ordered >= 0) & (ordered < visible[:, None])).all()
            assert not (ordered[:, 1:] == ordered[:, :-1]).any()
            torch.testing.assert_close(
                rows.gather(1, ordered).sort(-1).values,
                rows.gather(1, expected).sort(-1).values,
                rtol=0,
                atol=0,
            )


@pytest.mark.parametrize("page_size", [13, 64])
def test_paged_signed_zero_ties(radix_impl, deterministic_algorithms, page_size):
    """Underflow in the paged scorer must not break ties between -0 and +0."""
    q, k, w, table, cu, lengths = make_paged_indexer_test_inputs(
        (1,), (page_size,), page_size=page_size, compress_ratio=1, heads=16, head_dim=16
    )
    q.zero_()
    k.zero_()
    w.zero_()
    q[0, 0, 0] = q[0, 1, 1] = 1
    # Even IDs score -2**-149 / 16, rounding to -0; odd IDs score +0.
    w[0, 0], k[0, ::2, 0] = -(2**-75), 2**-74
    w[0, 1] = k[0, -1, 1] = 1  # Last ID is the one strict winner.
    actual = paged_lightning_indexer(
        q, k, w, table, cu, lengths, topk=4, compress_ratio=1, kernel_options={"backend": "cute"}
    )
    torch.testing.assert_close(actual, actual.new_tensor([[0, 1, 2, page_size - 1]]))


@pytest.mark.parametrize("distribution", ["ties", "few_values"])
@pytest.mark.parametrize("compress_ratio,topk", [(1, 37), (1, 512), (4, 37)])
@pytest.mark.parametrize("use_int64_offsets", [False, True])
def test_radix_deterministic_causal_window_boundary(radix_impl, distribution, compress_ratio, topk, use_int64_offsets):
    """Causal rows whose visible candidates straddle one 65536-bit bitmap window."""
    import cutlass

    from attn_gym.warpdrive.cache.target import compile_target_scope, detect_compile_target

    candidates = 65538
    tokens = candidates * compress_ratio
    # Four query pairs whose visible candidate counts cross 65536, the last within S.
    first_query = candidates - 8 if compress_ratio == 1 else 65537 * compress_ratio - 6
    first_pair = first_query // 2
    generator = torch.Generator(device="cuda").manual_seed(1)
    if distribution == "ties":
        scores = torch.full((4, 2, candidates), -1.0, device="cuda")
    else:
        scores = torch.randint(0, 16, (4, 2, candidates), device="cuda", generator=generator).float()
    output = torch.empty((1, tokens, topk), device="cuda", dtype=torch.int32)
    with compile_target_scope(detect_compile_target()):
        kernel = radix_impl._compile_topk(topk, True, compress_ratio, use_int64_offsets, True, False)
    integer = cutlass.Int64 if use_int64_offsets else cutlass.Int32
    kernel(scores.clone(), output, integer(first_pair), None)
    visible = []
    for pair in range(4):
        for qi in range(2):
            query = (first_pair + pair) * 2 + qi
            seg_len = (query + 1) // compress_ratio
            visible.append(seg_len)
            expected = _lowest_index_topk(scores[pair, qi, :seg_len][None], topk)[0]
            torch.testing.assert_close(output[0, query].long(), expected, rtol=0, atol=0)
    assert min(visible) <= 65536 < max(visible)


@pytest.mark.parametrize("causal", [False, True])
def test_radix_deterministic_algorithms_mode(radix_impl, causal, deterministic_algorithms):
    """``torch.use_deterministic_algorithms`` makes eager and compiled CuTe calls repeatable."""
    inputs = make_indexer_test_inputs(1024, 64, 128, torch.bfloat16)

    def select(q, k, weights):
        return lightning_indexer(q, k, weights, 64, causal=causal, kernel_options={"backend": "cute"})

    outputs = [select(*inputs) for _ in range(3)]
    outputs.append(torch.compile(select, fullgraph=True)(*inputs))
    assert all(torch.equal(output, outputs[0]) for output in outputs)
    valid = outputs[0][..., 1:] >= 0
    assert (outputs[0][..., 1:] > outputs[0][..., :-1])[valid].all()
    assert_indexer_selection(outputs[0], *inputs, 64, causal)


@pytest.mark.parametrize("compress_ratio", [1, 4])
@pytest.mark.parametrize("heads,head_dim", [(64, 128), (66, 48)])
def test_radix_forced_int64(radix_impl, monkeypatch, heads, head_dim, compress_ratio):
    """The wide ABI agrees with the ordinary address path on real data."""
    inputs = make_indexer_test_inputs(65, heads, head_dim, torch.float16, compress_ratio=compress_ratio)
    assert not requires_int64_abi(*inputs)
    expected = radix_impl.launch(*inputs, 16, True, compress_ratio)
    monkeypatch.setattr(radix_impl, "requires_int64_abi", lambda *args: True)
    actual = radix_impl.launch(*inputs, 16, True, compress_ratio)
    assert_indexer_selection(actual, *inputs, 16, True, compress_ratio)
    torch.testing.assert_close(actual.sort(-1).values, expected.sort(-1).values)


@pytest.mark.parametrize(
    "tokens,heads,dim,unused_stride",
    [
        (65, 32, 128, 2**31 + 16),
        (65, 32, 128, 1),
        (1, 32, 128, 2**31 + 3),
        (65, 32, 128, 1 << 40),
        (65, 2, 16, 1),
        (65, 2, 16, 1 << 40),
    ],
)
def test_radix_singleton_stride(radix_impl, tokens, heads, dim, unused_stride):
    """Contiguous singleton modes may carry unaligned or unrepresentable unused strides."""
    inputs = make_indexer_test_inputs(tokens, heads, dim, torch.bfloat16, batch=1)
    views = tuple(
        x.as_strided(
            x.shape,
            (unused_stride, unused_stride if tokens == 1 else x.stride(1), *x.stride()[2:]),
        )
        for x in inputs
    )
    assert all(x.is_contiguous() for x in views)
    assert requires_int64_abi(*views) == (unused_stride > 2**31 - 1)
    topk = min(16, tokens)
    actual = radix_impl.launch(*views, topk, False)
    assert_indexer_selection(actual, *inputs, topk, False)


@pytest.mark.skipif(
    os.environ.get("ATTN_GYM_RUN_LARGE_INDEXER_TESTS") != "1",
    reason="set ATTN_GYM_RUN_LARGE_INDEXER_TESTS=1 for the 4 GiB active-offset test",
)
def test_radix_active_int64_offset(radix_impl):
    """Read meaningful Q values beyond signed-int32 element offsets, not just wide strides."""
    if torch.cuda.mem_get_info()[0] < 8 * 2**30:
        pytest.skip("8 GiB free device memory required")
    batch, tokens, heads, dim = 65, 2, 1024, 16384
    q = torch.zeros((batch, tokens, heads, dim), device="cuda", dtype=torch.float16)
    k = torch.zeros((batch, tokens, dim), device="cuda", dtype=q.dtype)
    weights = torch.zeros((batch, tokens, heads), device="cuda", dtype=q.dtype)
    signal = torch.where(torch.arange(batch * tokens, device="cuda") % 3 == 0, -1, 1)
    q[:, :, -1, -1] = signal.reshape(batch, tokens)
    k[:, 0, -1], k[:, 1, -1] = -1, 1
    weights[:, :, -1] = 1
    assert q.numel() > 2**31 and requires_int64_abi(q, k, weights)
    actual = lightning_indexer(q, k, weights, 1, kernel_options={"backend": "cute"})
    expected = (signal > 0).to(torch.int32).reshape(batch, tokens, 1)
    torch.testing.assert_close(actual, expected, rtol=0, atol=0)


@pytest.mark.parametrize("strided", [False, True])
def test_radix_graph_replay(radix_impl, monkeypatch, strided):
    """Captured partial-slab reuse reads updated operands, including independent outer strides."""
    monkeypatch.setattr(radix_impl, "_MAX_SCORE_PAIRS", 4)
    inputs = make_indexer_test_inputs(17, 64, 128, torch.bfloat16, batch=2)
    if strided:
        q, k, weights = inputs
        inputs = (
            q.transpose(1, 2).contiguous().transpose(1, 2),
            k.transpose(0, 1).contiguous().transpose(0, 1),
            weights.transpose(1, 2).contiguous().transpose(1, 2),
        )
    stream = torch.cuda.Stream()
    stream.wait_stream(torch.cuda.current_stream())
    with torch.cuda.stream(stream):
        radix_impl.launch(*inputs, 7, True)
    torch.cuda.current_stream().wait_stream(stream)
    graph = torch.cuda.CUDAGraph()
    with torch.cuda.graph(graph):
        actual = radix_impl.launch(*inputs, 7, True)
    for seed in (81, 82):
        updated = make_indexer_test_inputs(17, 64, 128, torch.bfloat16, batch=2, seed=seed)
        for target, source in zip(inputs, updated):
            target.copy_(source)
        graph.replay()
        assert_indexer_selection(actual, *inputs, 7, True)
