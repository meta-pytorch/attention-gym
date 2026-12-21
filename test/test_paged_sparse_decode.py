"""Key-set semantics, fused numerical accuracy, and kernel reuse for paged sparse decode."""

import dataclasses
import os
import sys

import pytest
import torch
from torch._subclasses.fake_tensor import FakeTensorMode

from attn_gym.sparse import AuxRequest, PagedKV, paged_sparse_decode
from attn_gym.sparse.paged_decode.ops import decode_op, decode_with_lse_op
from attn_gym.testing.kda import assert_relative_rms_within, cumulative_sequence_offsets
from attn_gym.testing.paged_decode import make_paged_sparse_decode_inputs, paged_decode_op_args

CUDA = torch.cuda.is_available() and not torch.version.hip
requires_cuda = pytest.mark.skipif(not CUDA, reason="NVIDIA CUDA required")


def _fp64_reference(inputs):
    """Use float64 as the oracle for both fused and low-precision reference error."""

    def widen(value):
        if isinstance(value, PagedKV):
            return PagedKV(value.key_cache.double(), value.value_cache.double(), value.block_table)
        if isinstance(value, torch.Tensor) and value.is_floating_point():
            return value.double()
        return value

    widened = {name: widen(value) for name, value in inputs.items()}
    return paged_sparse_decode(**widened, impl="reference", return_aux=AuxRequest(lse=True))


def _assert_matches_reference(inputs):
    out, aux = paged_sparse_decode(**inputs, return_aux=AuxRequest(lse=True))
    _assert_reference_result(inputs, out, aux.lse)


def _assert_reference_result(
    inputs: dict, out: torch.Tensor, lse: torch.Tensor, *, live_rows: int | None = None
) -> None:
    expected, expected_aux = _fp64_reference(inputs)
    low, _ = paged_sparse_decode(**inputs, impl="reference", return_aux=AuxRequest(lse=True))
    assert out.shape == expected.shape and out.dtype == inputs["query"].dtype
    assert lse.shape == expected_aux.lse.shape and lse.dtype == torch.float32
    out, expected, low = out[:live_rows], expected[:live_rows], low[:live_rows]
    lse, expected_lse = lse[:live_rows], expected_aux.lse[:live_rows]
    # Allow twice the sum of the reference error and a BF16-sized rounding allowance.
    error = (out.double() - expected).abs().max().item()
    budget = 2 * ((low.double() - expected).abs().max().item() + 2**-8 * expected.abs().max().item())
    assert error <= budget, f"max error {error:.3e} exceeds {budget:.3e}"
    assert_relative_rms_within(out, expected, "output", max_eps=2.0)
    empty = torch.isneginf(expected_lse)
    assert torch.equal(torch.isneginf(lse), empty)
    torch.testing.assert_close(out[empty], expected[empty].to(out.dtype), atol=0, rtol=0)
    torch.testing.assert_close(lse[~empty], expected_lse[~empty], atol=1e-4, rtol=1e-5)


def test_reference_matches_explicit_key_sets():
    """Shared sources remove sparse/window overlap, not repeated sparse selections."""
    torch.manual_seed(0)
    page_size, block, heads, dim = 2, 2, 2, 4
    keys = torch.randn(6, page_size, 1, dim, dtype=torch.float64)
    values = torch.randn(6, page_size, 1, dim, dtype=torch.float64)
    block_table = torch.tensor([[4, 1, 5, 0, 3]], dtype=torch.int32)
    query = torch.randn(1, heads, dim, dtype=torch.float64)
    sink = torch.tensor([0.3, -1.0], dtype=torch.float64)
    # At position 8, a size-2 window aligns from 7 down to 6 and includes entries 6..8.
    # Block id 3 overlaps that window and must be skipped; block id 0 must contribute twice.
    indices = torch.tensor([[1, 3, 0, -1, 0]], dtype=torch.int32)
    out, aux = paged_sparse_decode(
        query,
        PagedKV(keys, values, block_table),
        indices,
        torch.tensor([0, 1], dtype=torch.int32),
        torch.tensor([9], dtype=torch.int32),
        index_block_size=block,
        window_size=2,
        attention_sink=sink,
        scale=0.5,
        impl="reference",
        return_aux=AuxRequest(lse=True),
    )
    positions = torch.tensor([2, 3, 0, 1, 0, 1, 6, 7, 8])
    pages = block_table[0, positions // page_size].long()
    key_rows = keys[pages, positions % page_size, 0]
    value_rows = values[pages, positions % page_size, 0]
    logits = torch.cat((query[0] @ key_rows.T * 0.5, sink[:, None]), dim=1)
    expected_lse = logits.logsumexp(dim=1)
    expected = torch.softmax(logits, dim=1)[:, :-1] @ value_rows
    torch.testing.assert_close(out[0], expected)
    torch.testing.assert_close(aux.lse[0], expected_lse.float())


def test_reference_separate_window_source():
    """Separate sources retain overlapping logical positions and use independent page tables."""
    torch.manual_seed(1)
    sparse = PagedKV(
        *(torch.randn(3, 4, 1, 8, dtype=torch.float64) for _ in range(2)),
        torch.tensor([[2, 0]], dtype=torch.int32),
    )
    window = PagedKV(
        *(torch.randn(5, 2, 1, 8, dtype=torch.float64) for _ in range(2)),
        torch.tensor([[4, 3, 1, 0]], dtype=torch.int32),
    )
    query = torch.randn(1, 2, 8, dtype=torch.float64)
    out = paged_sparse_decode(
        query,
        sparse,
        torch.tensor([[5, 1]], dtype=torch.int32),
        torch.tensor([0, 1], dtype=torch.int32),
        torch.tensor([7], dtype=torch.int32),
        window_size=3,
        window_kv=window,
        impl="reference",
    )
    sparse_rows = [(sparse.block_table[0, e // 4], e % 4) for e in (5, 1)]
    window_rows = [(window.block_table[0, p // 2], p % 2) for p in (4, 5, 6)]
    keys = torch.stack(
        [sparse.key_cache[p, s, 0] for p, s in sparse_rows] + [window.key_cache[p, s, 0] for p, s in window_rows]
    )
    values = torch.stack(
        [sparse.value_cache[p, s, 0] for p, s in sparse_rows] + [window.value_cache[p, s, 0] for p, s in window_rows]
    )
    expected = torch.softmax(query[0] @ keys.T / 8**0.5, dim=1) @ values
    torch.testing.assert_close(out[0], expected)


SCENARIOS = {
    "qsa_tp1": {"seqlens": [5000, 37, 4102, 9], "query_lens": [1, 1, 1, 1]},
    "qsa_tp4": {"seqlens": [3001, 100], "query_lens": [1, 1], "heads": 6, "kv_heads": 1},
    "qsa_mtp": {"seqlens": [3000, 901, 10], "query_lens": [3, 3, 3]},
    "qsa_scattered_padding": {"seqlens": [3000, 100], "query_lens": [1, 2], "topk_length": False},
    "qsa_page_not_block_multiple": {"seqlens": [700, 64], "query_lens": [1, 1], "page_size": 6},
    "shared_window_sink": {
        "seqlens": [3000, 50],
        "query_lens": [2, 1],
        "window_size": 100,
        "attention_sink": True,
    },
    "dsa_token_topk": {
        "seqlens": [3000, 50],
        "query_lens": [1, 1],
        "index_block_size": 1,
        "topk": 256,
        "heads": 16,
        "kv_heads": 1,
        "head_dim": 128,
    },
    "dsv4_compressed_plus_window": {
        "seqlens": [3000, 50, 700],
        "query_lens": [1, 1, 2],
        "index_block_size": 1,
        "topk": 128,
        "compress_ratio": 4,
        "window_size": 128,
        "window_page_size": 32,
        "attention_sink": True,
        "heads": 16,
        "kv_heads": 1,
        "head_dim": 128,
        "latent_values": True,
    },
    "dsv4_tp8_head_dim_512": {
        "seqlens": [5000, 300, 64000],
        "query_lens": [1, 1, 2],
        "index_block_size": 1,
        "topk": 512,
        "compress_ratio": 4,
        "window_size": 128,
        "attention_sink": True,
        "heads": 8,
        "kv_heads": 1,
        "head_dim": 512,
        "latent_values": True,
    },
    "latent_value_prefix": {
        "seqlens": [1000, 50],
        "query_lens": [1, 1],
        "index_block_size": 1,
        "topk": 128,
        "heads": 16,
        "kv_heads": 1,
        "head_dim": 128,
        "head_dim_v": 64,
        "latent_values": True,
    },
    "fp16": {"seqlens": [2000, 30], "query_lens": [1, 1], "dtype": torch.float16},
    "more_queries_than_keys": {
        "seqlens": [2, 1000],
        "query_lens": [3, 1],
        "index_block_size": 1,
        "topk": 64,
        "attention_sink": True,
    },
    # Small grids exercise one-tile and looped splits, empty rows, and row-major K loads.
    "small_batch_qsa_mtp": {"seqlens": [3000], "query_lens": [3], "heads": 6, "kv_heads": 1},
    "small_batch_partial_block": {
        "seqlens": [3003],
        "query_lens": [1],
        "heads": 6,
        "kv_heads": 1,
    },
    "small_batch_empty_row": {
        "seqlens": [0],
        "query_lens": [1],
        "heads": 6,
        "kv_heads": 1,
        "attention_sink": True,
    },
    "small_batch_large_budget": {
        "seqlens": [10003],
        "query_lens": [1],
        "heads": 6,
        "kv_heads": 1,
        "topk": 2048,
    },
    "small_batch_looped_budget": {
        "seqlens": [40003],
        "query_lens": [1],
        "heads": 6,
        "kv_heads": 1,
        "head_dim": 32,
        "topk": 8192,
    },
    "small_batch_shared_window_sink": {
        "seqlens": [3000],
        "query_lens": [1],
        "window_size": 100,
        "attention_sink": True,
    },
    "small_batch_dsv4_head_dim_512": {
        "seqlens": [64000],
        "query_lens": [1],
        "index_block_size": 1,
        "topk": 512,
        "compress_ratio": 4,
        "window_size": 128,
        "attention_sink": True,
        "heads": 8,
        "kv_heads": 1,
        "head_dim": 512,
        "latent_values": True,
    },
    "wide_fp16": {
        "seqlens": [600, 200],
        "query_lens": [2, 2],
        "heads": 8,
        "kv_heads": 1,
        "head_dim": 512,
        "topk": 128,
        "dtype": torch.float16,
    },
    "large_head_group": {
        "seqlens": [600, 200],
        "query_lens": [2, 2],
        "heads": 48,
        "kv_heads": 1,
        "topk": 128,
    },
}


@pytest.fixture
def triton_backend(monkeypatch: pytest.MonkeyPatch) -> None:
    """Route eligible inputs to Triton for tests of Triton-specific schedules and compiles."""
    from attn_gym.sparse.paged_decode.impl import routing

    monkeypatch.setattr(routing, "warpdrive_unsupported_reason", lambda *args: "pinned to Triton by the test")


@requires_cuda
def test_fused_runs_triton_without_cutedsl(monkeypatch):
    """Without CuTeDSL, automatic selection runs Triton and FP16 never imports the CuTe module."""
    from attn_gym._backends.arch import cuda_runs_sm100_kernels

    module = "attn_gym.sparse.paged_decode.impl.warpdrive"
    monkeypatch.setitem(sys.modules, "cutlass", None)
    monkeypatch.delitem(sys.modules, module, raising=False)
    fp16 = make_paged_sparse_decode_inputs([300, 40], [1, 2], heads=8, kv_heads=1, head_dim=128, dtype=torch.float16)
    _assert_matches_reference(fp16)
    assert module not in sys.modules
    # BF16 MLA D512 meeting the auto-routing threshold (rows * keys >= MIN_D512_WORK) selects
    # warpdrive when CuTeDSL is importable and must fall back to Triton when it is absent.
    from attn_gym.sparse.paged_decode.impl import routing

    mla = {"kv_heads": 1, "latent_values": True, "index_block_size": 1, "topk": 256}
    bf16 = make_paged_sparse_decode_inputs([300, 40], [16, 16], heads=16, head_dim=512, **mla)
    assert routing.auto_selects_warpdrive(
        bf16["query"],
        (bf16["kv"].key_cache, bf16["kv"].value_cache, bf16["kv"].block_table),
        bf16["indices"],
        bf16["index_block_size"],
        bf16["window_size"],
        True,
    )
    _assert_matches_reference(bf16)
    assert module not in sys.modules
    if cuda_runs_sm100_kernels():
        with pytest.raises(ValueError, match="needs CuTeDSL"):
            paged_sparse_decode(**bf16, kernel_options={"backend": "cute"})


@requires_cuda
@pytest.mark.parametrize("name", SCENARIOS)
def test_fused_matches_reference(name):
    _assert_matches_reference(make_paged_sparse_decode_inputs(**SCENARIOS[name]))


@requires_cuda
@pytest.mark.parametrize("batch_invariant", [False, True])
def test_explicit_window_can_alias_sparse_source(batch_invariant):
    inputs = make_paged_sparse_decode_inputs(
        [4], [1], heads=1, kv_heads=1, head_dim=16, topk=1, window_size=2, index_block_size=1
    )
    # Entry 3 occurs in both the selection and window. Explicit sources keep both occurrences,
    # even if the caller supplies the very same PagedKV object for both.
    inputs["indices"].fill_(3)
    inputs["window_kv"] = inputs["kv"]
    expected = paged_sparse_decode(**inputs, impl="reference")
    shared = paged_sparse_decode(**{**inputs, "window_kv": None}, impl="reference")
    assert not torch.allclose(expected, shared)
    actual = paged_sparse_decode(**inputs, kernel_options={"batch_invariant": batch_invariant})
    torch.testing.assert_close(actual, expected, atol=2e-2, rtol=2e-2)


@requires_cuda
@pytest.mark.usefixtures("triton_backend")
@pytest.mark.parametrize("splits", [1, 2, 7, 64])
def test_split_counts_agree(splits, monkeypatch):
    """Changing the split count preserves attention; empty splits contribute nothing."""
    from attn_gym.sparse.paged_decode.impl import triton

    inputs = make_paged_sparse_decode_inputs([3000, 300], [1, 2], attention_sink=True)
    monkeypatch.setattr(triton, "_choose_splits", lambda *args: splits)
    _assert_matches_reference(inputs)


@pytest.fixture
def compact_single_split(monkeypatch: pytest.MonkeyPatch, triton_backend: None) -> None:
    """Exercise selection and tiling with compact inputs below the profitable budget."""
    from attn_gym.sparse.paged_decode.impl import triton, triton_tiles

    if torch.cuda.get_device_capability()[0] != 10:
        pytest.skip("Query tiling is enabled on the SM100 family")
    monkeypatch.setattr(triton, "_choose_splits", lambda *args: 1)
    monkeypatch.setattr(triton_tiles, "_MIN_SPARSE_ENTRIES", 0)


@requires_cuda
@pytest.mark.usefixtures("triton_backend")
def test_query_tiles_use_default_budget_threshold(triton_compiles):
    # Many row/head pairs make it profitable to run without splitting even at the large budget.
    inputs = make_paged_sparse_decode_inputs([768], [768], heads=4, kv_heads=4, head_dim=16, topk=256)
    small = {**inputs, "indices": inputs["indices"][:, :16].contiguous()}
    _assert_matches_reference(small)
    assert triton_compiles["_query_tile_kernel"] == 0
    assert triton_compiles["_selection_bitmap_kernel"] == 0

    _assert_matches_reference(inputs)
    expected = int(torch.cuda.get_device_capability()[0] == 10)
    assert triton_compiles["_query_tile_kernel"] == expected
    assert triton_compiles["_selection_bitmap_kernel"] == expected


@requires_cuda
@pytest.mark.usefixtures("fresh_compile_cache", "compact_single_split")
def test_query_tiles_reuse_kernels_and_reclassify_selections_on_replay(triton_compiles, monkeypatch):
    from attn_gym.sparse.paged_decode.impl import triton_tiles

    request = AuxRequest(lse=True)
    decode = torch.compile(paged_sparse_decode, fullgraph=True, dynamic=True)
    for lengths, counts, topk in (
        ([133], [137], 7),
        ([533] + [0] * 14 + [309], [10] + [0] * 14 + [297], 16),
    ):
        # The first prompt starts before position zero, covers the dense prefix, then has
        # holes in the sparse selection and finishes past the query-tile scan limit.
        inputs = make_paged_sparse_decode_inputs(lengths, counts, topk=topk, head_dim=64, attention_sink=True)
        # Select complete blocks before adding the window, so some selections overlap it.
        inputs["window_size"] = 5
        out, aux = decode(**inputs, return_aux=request)
        _assert_reference_result(inputs, out, aux.lse)

    launch = triton_tiles.launch
    handled_tensors = []

    def record_handled(*args, **kwargs) -> torch.Tensor:
        handled = launch(*args, **kwargs)
        handled_tensors.append(handled)
        return handled

    with monkeypatch.context() as capture_patch:
        capture_patch.setattr(triton_tiles, "launch", record_handled)
        with torch.cuda.graph(graph := torch.cuda.CUDAGraph()):
            out, aux = paged_sparse_decode(**inputs, return_aux=request)
    (handled,) = handled_tensors
    indices, budgets = inputs["indices"], inputs["topk_length"]
    rows = slice(counts[0], counts[0] + 7)
    # The first request fills a tile, leaving the next tile to serve these rows. Positions
    # 12..15 all align the window to entry 8. Replay the same pointers with full, hole,
    # repeated old, and repeated window-block selections. Only the old duplicate contributes twice.
    graph.replay()
    assert handled[rows].bool().all()
    indices[rows].fill_(-1)
    indices[rows, :5] = indices.new_tensor(
        [
            [1, 0, -1, -1, -1],
            [1, -1, -1, -1, -1],
            [1, 1, -1, -1, -1],
            [1, 0, 3, 3, 2],
            [0, 1, 2, -1, -1],
            [2, 0, 2**31 - 1, -(2**31), -1],
            [2, 0, 1, 1, -1],
        ]
    )
    # Empty when clamped to zero, full when clamped to width, and ignore a duplicate
    # beyond the effective budget. The last column matters in the over-width case.
    indices[counts[0] + 5, -1] = 1
    budgets[rows] = budgets.new_tensor([2, 2, 2, 5, -3, topk + 100, 3])
    graph.replay()
    _assert_reference_result(inputs, out, aux.lse)
    # Unique and holey selections stay tiled; only the repeated old block uses the row kernel.
    expected_handled = handled.new_tensor([1, 1, 0, 1, 1, 1, 1])[:, None]
    torch.testing.assert_close(handled[rows], expected_handled.expand_as(handled[rows]))

    # Reassign the shortened suffix to a formerly empty request: same positions, different
    # physical pages. Vary its effective selections without changing the graph.
    live_rows = sum(counts) - 3
    inputs["cu_seqlens_q"][-2:] = live_rows
    inputs["seqused_k"][-2] = lengths[-1] - 3
    budgets[::3] = -2
    budgets[1::3] = topk + 100
    budgets[2::3] = 1
    graph.replay()
    _assert_reference_result(inputs, out, aux.lse, live_rows=live_rows)
    assert triton_compiles["_query_tile_kernel"] == 1
    assert triton_compiles["_selection_bitmap_kernel"] == 1


@requires_cuda
@pytest.mark.usefixtures("compact_single_split")
def test_query_tiles_only_visible_nonfinite_values_propagate(triton_compiles):
    rows, topk = 80, 16
    inputs = make_paged_sparse_decode_inputs([rows], [rows], topk=topk, head_dim=64, topk_length=False)
    # Select the most recent complete blocks, including window overlap. Row 72 selects the
    # first block instead of its oldest selection; neighboring sparse rows skip that block.
    complete = (torch.arange(rows, device="cuda", dtype=torch.int32) + 1) // 4
    columns = torch.arange(topk, device="cuda", dtype=torch.int32)
    inputs["indices"] = (complete[:, None] - 1 - columns).clamp_min(-1)
    inputs["indices"][72, -1] = 0
    inputs["window_size"] = 5
    inputs["query"].zero_()  # Uniform weights: every finite output component is exactly one.
    kv = inputs["kv"]
    kv.value_cache.fill_(1)
    poison = kv.value_cache.new_tensor([float("nan"), float("inf")])
    for position, kv_head in ((0, 0), (75, 1)):
        page, slot = divmod(position, kv.value_cache.shape[1])
        kv.value_cache[kv.block_table[0, page], slot, kv_head, :2] = poison

    out, aux = paged_sparse_decode(**inputs, return_aux=AuxRequest(lse=True))
    expected, expected_aux = _fp64_reference(inputs)
    assert torch.isfinite(out[73:75]).all()  # Neither the unselected past nor the future.
    assert torch.isnan(out[72, :12, 0]).all() and torch.isposinf(out[75, 12:, 1]).all()
    torch.testing.assert_close(out, expected.to(out.dtype), atol=0, rtol=0, equal_nan=True)
    assert aux.lse.dtype == torch.float32
    torch.testing.assert_close(aux.lse, expected_aux.lse, atol=1e-4, rtol=1e-5)
    assert triton_compiles["_query_tile_kernel"] == 1


@requires_cuda
@pytest.mark.usefixtures("compact_single_split")
def test_query_tiles_sparse_rows_skip_unmapped_pages(triton_compiles, monkeypatch):
    from attn_gym._backends.triton import utils

    for keys in (3064, 3104):
        inputs = make_paged_sparse_decode_inputs(
            [keys],
            [48],
            heads=2,
            kv_heads=1,
            head_dim=32,
            page_size=8,
            topk=272,
            index_block_size=3,
        )
        # One block stays in bitmap word 31. The newest complete block crosses into word 32,
        # which needs a second pass. No query selects either unmapped page.
        complete = torch.arange(keys - 47, keys + 1, device="cuda", dtype=torch.int32) // 3
        inputs["indices"][:, 0] = 1000
        inputs["indices"][:, 1] = complete - 1
        inputs["topk_length"].fill_(2)
        kv = inputs["kv"]
        kv.block_table[0, 0] = -1
        kv.block_table[0, 1] = kv.key_cache.shape[0]
        _assert_matches_reference(inputs)
    assert triton_compiles["_selection_bitmap_kernel"] == 1

    monkeypatch.setattr(utils, "force_int64_offsets", False)
    narrow = paged_sparse_decode(**inputs)
    monkeypatch.setattr(utils, "force_int64_offsets", True)
    assert torch.equal(paged_sparse_decode(**inputs), narrow)


@requires_cuda
@pytest.mark.usefixtures("compact_single_split")
def test_decode_preserves_fp16_probability_range(triton_compiles):
    inputs = make_paged_sparse_decode_inputs([20], [20], topk=1, head_dim=32, dtype=torch.float16)
    kv = inputs["kv"]
    page = kv.block_table[0, 0]
    inputs["query"].zero_()[..., 0] = 1
    inputs["scale"] = 1.0
    kv.key_cache.zero_()
    kv.value_cache.zero_()
    # For row 5 the row kernel processes block 0 before the incomplete window [4, 5].
    # Regrouping them can round a visible FP16 probability to zero before multiplying V.
    kv.key_cache[page, 4, :, 0] = kv.key_cache.new_tensor([18, 32])
    kv.value_cache[page, 0, :, 0] = kv.value_cache.new_tensor([65504, float("inf")])
    out = paged_sparse_decode(**inputs)
    expected, _ = _fp64_reference(inputs)
    torch.testing.assert_close(out[5], expected[5].to(out.dtype), atol=0, rtol=2 * torch.finfo(out.dtype).eps)
    assert triton_compiles["_query_tile_kernel"] == 0


@requires_cuda
@pytest.mark.parametrize("head_dim", [64, 256])
@pytest.mark.usefixtures("compact_single_split")
def test_query_tiles_rescale_bf16_softmax_across_chunks(triton_compiles, head_dim):
    """Tile rows keep their FP32 numerator and denominator in step as the maximum grows."""
    smem = torch.cuda.get_device_properties(torch.cuda.current_device()).shared_memory_per_block_optin
    if head_dim == 256 and smem < 192 * 1024:
        pytest.skip("The D256 query tile needs 192 KiB of shared memory")
    # Every row has at most 64 complete blocks, so all 128 rows are dense tile rows.
    keys, chunk = 256, 64
    inputs = make_paged_sparse_decode_inputs([keys], [128], heads=2, kv_heads=1, head_dim=head_dim, topk=64)
    # Logits in log2 units: about 0 in the first chunk, a small rise to about 3 in the next,
    # then sparse peaks above 13 in the last. Rows past the first peak still give the 3-unit
    # entries about 2^-10 relative weight each, roughly a sixth of their total mass.
    logits = torch.rand(keys, generator=torch.Generator().manual_seed(0))
    logits[chunk:] += 3
    logits[3 * chunk + 8 :: 8] += 10
    inputs["query"].zero_()[..., 0] = 1
    inputs["scale"] = 1.0
    kv = inputs["kv"]
    entries = torch.arange(keys, device="cuda")
    pages = kv.block_table[0, entries // kv.key_cache.shape[1]].long()
    kv.key_cache[pages, entries % kv.key_cache.shape[1], 0, 0] = (logits * 0.6931471805599453).to(
        device="cuda", dtype=kv.key_cache.dtype
    )
    out, aux = paged_sparse_decode(**inputs, return_aux=AuxRequest(lse=True))
    _assert_reference_result(inputs, out, aux.lse)
    assert torch.equal(paged_sparse_decode(**inputs), out)
    assert triton_compiles["_query_tile_kernel"] == 2


@requires_cuda
def test_empty_batches_and_selections():
    inputs = make_paged_sparse_decode_inputs([100], [1])
    empty = {
        **inputs,
        "query": inputs["query"][:0],
        "indices": inputs["indices"][:0],
        "cu_seqlens_q": torch.zeros(2, dtype=torch.int32, device="cuda"),
        "topk_length": inputs["topk_length"][:0],
    }
    assert paged_sparse_decode(**empty).shape == (0, 24, 256)
    # At 100 keys the final 4-entry block is complete, so no window entries fill the empty set.
    no_topk = {**inputs, "indices": inputs["indices"][:, :0], "topk_length": None}
    _assert_matches_reference(no_topk)


@requires_cuda
@pytest.mark.parametrize("small", [False, True])
def test_cuda_graph_replay_tracks_new_inputs(small):
    kwargs = {"heads": 6, "kv_heads": 1} if small else {}
    inputs = make_paged_sparse_decode_inputs([3003, 900, 64], [1, 1, 1], seed=3, **kwargs)
    fresh = make_paged_sparse_decode_inputs([3003, 900, 64], [1, 1, 1], seed=4, **kwargs)
    paged_sparse_decode(**inputs)
    graph = torch.cuda.CUDAGraph()
    with torch.cuda.graph(graph):
        out = paged_sparse_decode(**inputs)
    for name in ("query", "indices", "topk_length"):
        inputs[name].copy_(fresh[name])
    inputs["kv"].key_cache.copy_(fresh["kv"].key_cache)
    inputs["kv"].value_cache.copy_(fresh["kv"].value_cache)
    graph.replay()
    expected = paged_sparse_decode(**inputs, impl="reference")
    assert_relative_rms_within(out, expected.double(), "graph replay", max_eps=2.0)


@requires_cuda
@pytest.mark.parametrize("splits", [1, 3], ids=["no-split", "split"])
def test_cuda_graph_replay_reassigns_packed_rows(splits: int, monkeypatch: pytest.MonkeyPatch):
    from attn_gym.sparse.paged_decode.impl import triton

    inputs = make_paged_sparse_decode_inputs(
        [260, 0, 197, 3],
        [4, 0, 0, 5],
        heads=6,
        kv_heads=2,
        head_dim=32,
        topk=193,
        index_block_size=1,
        window_size=3,
    )
    monkeypatch.setattr(triton, "_choose_splits", lambda *args: splits)
    # Keep the same block IDs as rows move; their logical pages depend on the current owner.
    topk = inputs["indices"].shape[-1]
    inputs["indices"].copy_(torch.arange(topk, device="cuda", dtype=torch.int32))
    inputs["topk_length"].fill_(topk)
    offsets = inputs["cu_seqlens_q"]
    query = inputs["query"]
    original_query = query.clone()
    offsets.copy_(cumulative_sequence_offsets([1, 1, 1, 1], device=offsets.device))
    request = AuxRequest(lse=True)
    stream = torch.cuda.Stream()
    stream.wait_stream(torch.cuda.current_stream())
    with torch.cuda.stream(stream):
        paged_sparse_decode(**inputs, return_aux=request)
    torch.cuda.current_stream().wait_stream(stream)
    graph = torch.cuda.CUDAGraph()
    with torch.cuda.graph(graph):
        out, aux = paged_sparse_decode(**inputs, return_aux=request)

    # A poisoned capacity tail must not affect live rows, and new owners can activate it again.
    for lengths in ([0, 5, 2, 0], [0, 0, 0, 0], [4, 0, 0, 5], [0, 0, 7, 1]):
        live_rows = sum(lengths)
        offsets.copy_(cumulative_sequence_offsets(lengths, device=offsets.device))
        query.copy_(original_query)
        query[live_rows:].fill_(float("nan"))
        graph.replay()
        # Tail output is undefined, so an all-empty replay only needs to complete safely.
        if live_rows:
            _assert_reference_result(inputs, out, aux.lse, live_rows=live_rows)
        else:
            torch.cuda.synchronize()


@requires_cuda
@pytest.mark.parametrize("sequences", [1, 2, 65])
def test_small_split_decode_replay_skips_empty_requests(sequences):
    # Two rows, one KV head: one tile per split. Reassign both rows without recapture.
    inputs = make_paged_sparse_decode_inputs(
        [4] * sequences,
        [2] + [0] * (sequences - 1),
        heads=1,
        kv_heads=1,
        head_dim=16,
        topk=33,
        index_block_size=1,
    )
    inputs["indices"].fill_(-1)
    inputs["indices"][:, 0] = 0
    inputs["topk_length"].fill_(1)
    offsets = inputs["cu_seqlens_q"]
    request = AuxRequest(lse=True)
    paged_sparse_decode(**inputs, return_aux=request)
    graph = torch.cuda.CUDAGraph()
    with torch.cuda.graph(graph):
        out, aux = paged_sparse_decode(**inputs, return_aux=request)
    for owners in ([sequences - 1], [0, sequences - 1], [sequences - 1] * 2):
        lengths = [owners.count(i) for i in range(sequences)]
        offsets.copy_(cumulative_sequence_offsets(lengths, device=offsets.device))
        graph.replay()
        _assert_reference_result(inputs, out, aux.lse, live_rows=len(owners))


@requires_cuda
@pytest.mark.parametrize("topk", [512, 1024, 2048])
@pytest.mark.usefixtures("fresh_compile_cache", "triton_backend")
def test_compiled_calls_reuse_kernels(triton_compiles, topk):
    """Changing runtime sizes must reuse producer kernels within each tile configuration."""
    compiled = torch.compile(paged_sparse_decode, fullgraph=True, dynamic=True)
    # Vary row capacity and request count independently across Triton's specialization classes.
    for rows, sequences in ((1, 16), (2, 2), (3, 3), (4, 4), (16, 17), (17, 1), (48, 16), (5, 5)):
        base, extra = divmod(rows, sequences)
        inputs = make_paged_sparse_decode_inputs(
            [2100 + 7 * i for i in range(sequences)],
            [base + (i < extra) for i in range(sequences)],
            heads=6,
            kv_heads=1,
            topk=topk,
        )
        out, aux = compiled(**inputs, return_aux=AuxRequest(lse=True))
        _assert_reference_result(inputs, out, aux.lse)
    # For these large budgets, one/two pairs use 8 warps and three pairs use 4; larger grids
    # share a 2-warp kernel. The 512-block budget needs only two configurations.
    assert triton_compiles["_paged_sparse_decode_kernel"] == (2 if topk == 512 else 3)
    # With these fixed head dimensions, merge variants depend on split buckets, not exact counts.
    assert triton_compiles["_merge_splits_kernel"] <= 4


@requires_cuda
@pytest.mark.parametrize("rows", [1, 4])
@pytest.mark.parametrize("topk_length", [False, True])
@pytest.mark.parametrize("separate_window", [False, True])
@pytest.mark.usefixtures("fresh_compile_cache")
def test_capacity_changes_reuse_kernels(triton_compiles, topk_length, separate_window, rows):
    """Changing sparse/table capacities must not specialize the fixed producer tile shape."""
    compiled = torch.compile(paged_sparse_decode, fullgraph=True, dynamic=True)
    # Cross sparse-tile counts and table widths without changing the 16-entry (rows=1) or
    # 64-entry (rows=4) producer tile. Split-count buckets may still change.
    for topk, context in ((1, 1), (16, 960), (17, 1024), (65, 1088), (66, 2048), (68, 2112)):
        inputs = make_paged_sparse_decode_inputs(
            [context] * rows,
            [1] * rows,
            heads=2,
            kv_heads=1,
            head_dim=32,
            topk=topk,
            topk_length=topk_length,
            index_block_size=1,
            window_size=8,
            compress_ratio=4 if separate_window else 1,
        )
        # Remove spare pages to exercise Triton's usual size-one specialization boundary.
        if context == 1:
            for name in ("kv", "window_kv"):
                source = inputs[name]
                if source is not None:
                    inputs[name] = dataclasses.replace(source, block_table=source.block_table[:, :1].contiguous())
        expected = paged_sparse_decode(**inputs, impl="reference")
        actual = compiled(**inputs)
        torch.testing.assert_close(actual, expected, atol=2e-2, rtol=2e-2)
        assert_relative_rms_within(actual, expected.double(), "dynamic capacity", max_eps=2.0)
    assert triton_compiles["_paged_sparse_decode_kernel"] == 1
    assert triton_compiles["_merge_splits_kernel"] <= (3 if rows == 1 else 2)


def test_int64_logical_entry_offsets():
    pytest.importorskip("triton")
    from attn_gym.sparse.paged_decode.impl.triton import _requires_int64_entry_offsets

    # Neither a table's extent nor a cache's extent bounds the logical entry capacity.
    limit = 2**31 - 1
    bounds = {
        "num_tiles": limit // 64,
        "block_n": 64,
        "sparse_capacity": limit - 2,
        "index_block_size": 3,
        "window_capacity": limit,
    }
    assert not _requires_int64_entry_offsets(**bounds)
    for name in ("num_tiles", "sparse_capacity", "window_capacity"):
        assert _requires_int64_entry_offsets(**{**bounds, name: bounds[name] + 1}), name


@requires_cuda
@pytest.mark.usefixtures("triton_backend")
@pytest.mark.parametrize("name", ["qsa_tp1", "small_batch_qsa_mtp", "dsv4_compressed_plus_window"])
def test_forced_int64_matches_default(name, monkeypatch):
    from attn_gym._backends.triton import utils

    inputs = make_paged_sparse_decode_inputs(**SCENARIOS[name])
    monkeypatch.setattr(utils, "force_int64_offsets", False)
    expected, expected_aux = paged_sparse_decode(**inputs, return_aux=AuxRequest(lse=True))
    monkeypatch.setattr(utils, "force_int64_offsets", True)
    actual, aux = paged_sparse_decode(**inputs, return_aux=AuxRequest(lse=True))
    torch.testing.assert_close(actual, expected, atol=0, rtol=0)
    torch.testing.assert_close(aux.lse, expected_aux.lse, atol=0, rtol=0)


@requires_cuda
def test_unused_window_reuses_narrow_decode(triton_compiles, monkeypatch):
    from attn_gym._backends.triton import utils
    from attn_gym.sparse.paged_decode.ops import decode
    from attn_gym.testing.triton_budget import compile_only_for_target

    inputs = make_paged_sparse_decode_inputs(
        [4], [1], heads=1, kv_heads=1, head_dim=16, topk=1, compress_ratio=2, device="meta"
    )
    window = inputs["window_kv"]
    monkeypatch.setattr(utils, "force_int64_offsets", False)
    props = torch.cuda.get_device_properties()
    with compile_only_for_target((props.major, props.minor), props.shared_memory_per_block_optin):
        for pages in (1, 2**21):
            # Only the disabled window changes: its large cache would require wide addressing.
            cache = window.key_cache.new_empty((pages, 64, 1, 16))
            inputs["window_kv"] = PagedKV(cache, cache, window.block_table)
            decode(*paged_decode_op_args(inputs), return_lse=False)
    assert triton_compiles["_paged_sparse_decode_kernel"] == 1


@requires_cuda
def test_compile_with_int64_sequence_count():
    from attn_gym.sparse.paged_decode.ops import decode
    from attn_gym.testing.triton_budget import compile_only_for_target

    # Meta tensors give the real launcher a wide request count without allocating the offsets.
    offsets = torch.empty(2**31 + 1, device="meta", dtype=torch.int32)
    used = offsets[1:]
    query = torch.empty((1, 1, 16), device="meta", dtype=torch.bfloat16)
    cache = query.unsqueeze(0)
    props = torch.cuda.get_device_properties()
    with compile_only_for_target((props.major, props.minor), props.shared_memory_per_block_optin) as launches:
        decode(
            query,
            cache,
            cache,
            used[:, None],
            used[:1, None],
            offsets,
            used,
            None,
            None,
            None,
            None,
            None,
            1,
            0,
            1.0,
            return_lse=False,
        )
    assert launches


@requires_cuda
@pytest.mark.skipif(
    os.environ.get("ATTN_GYM_RUN_LARGE_DECODE_TESTS") != "1",
    reason="set ATTN_GYM_RUN_LARGE_DECODE_TESTS=1 for the 8 GiB request-offset test",
)
@pytest.mark.parametrize("batch_invariant", [False, True])
def test_last_request_across_int32_sequence_bound(batch_invariant):
    if torch.cuda.mem_get_info()[0] < 10 * 2**30:
        pytest.skip("wide request-offset test needs 8 GiB plus headroom")
    offsets = torch.zeros(2**31 + 2, device="cuda", dtype=torch.int32)
    offsets[-1] = 1
    query = torch.zeros((2, 1, 16), device="cuda", dtype=torch.bfloat16)
    cache = torch.ones_like(query).unsqueeze(1)
    cache[0] = -1
    indices = offsets.new_zeros((2, 1))
    for sequences in (2**31 - 1, 2**31, 2**31 + 1):
        cu_q = offsets[-(sequences + 1) :]
        # Only the last request owns a query, has a key, and maps to physical page 1.
        used = cu_q[1:]
        kv = PagedKV(cache, cache, used[:, None])
        out = paged_sparse_decode(query, kv, indices, cu_q, used, kernel_options={"batch_invariant": batch_invariant})
        # Row 1 is the inactive capacity tail; its output is unspecified.
        torch.testing.assert_close(out[0], cache[1, 0], rtol=0, atol=0)


@requires_cuda
def test_cache_offsets_beyond_int32():
    """Keep correct and wrapped addresses allocated, with a sentinel to expose int32 overflow."""
    if torch.cuda.mem_get_info()[0] < 10 * 2**30:
        pytest.skip("wide-stride regression needs 8 GiB of free device storage")
    origin, stride = 2**31, 2**30
    storage = torch.empty(origin + 2 * stride + 16, device="cuda", dtype=torch.bfloat16)
    storage[:16].fill_(42)
    cache = storage.as_strided((1, 3, 1, 16), (3 * stride, stride, 16, 1), origin)
    cache.copy_(torch.ones_like(cache))
    inputs = make_paged_sparse_decode_inputs([3], [1], heads=1, kv_heads=1, head_dim=16, topk=1, index_block_size=1)
    inputs["kv"] = PagedKV(cache, cache, torch.zeros((1, 1), device="cuda", dtype=torch.int32))
    inputs["indices"].fill_(2)
    expected = paged_sparse_decode(**inputs, impl="reference")
    actual = paged_sparse_decode(**inputs)
    torch.testing.assert_close(actual, expected, atol=0, rtol=0)


@requires_cuda
def test_shared_window_start_near_int32_max():
    """A valid int32 window start can overflow the block-bound ceiling division's addition."""
    page_size, index_block_size, head_dim = 64, 3, 16
    # 2**31 - 2 is divisible by 3: alignment leaves it unchanged, but cdiv's addition of
    # INDEX_BLOCK - 1 exceeds INT32_MAX before dividing by 3.
    seqused = 2**31 - 2
    torch.manual_seed(0)
    key = torch.randn(1, page_size, 1, head_dim, device="cuda", dtype=torch.bfloat16)
    value = torch.randn_like(key)
    query = torch.randn(1, 1, head_dim, device="cuda", dtype=torch.bfloat16)
    # Alias every logical page to physical page 0 to test large positions with a one-page cache.
    pages = -(-seqused // page_size)
    table = torch.zeros((1, pages), device="cuda", dtype=torch.int32)
    inputs = {
        "query": query,
        "kv": PagedKV(key, value, table),
        "indices": torch.zeros((1, 1), device="cuda", dtype=torch.int32),
        "cu_seqlens_q": torch.tensor([0, 1], device="cuda", dtype=torch.int32),
        "seqused_k": torch.tensor([seqused], device="cuda", dtype=torch.int32),
        "index_block_size": index_block_size,
    }
    # The aligned, size-zero window contributes nothing, so block id 0 supplies all three keys.
    expected = paged_sparse_decode(**inputs, impl="reference")
    assert expected.abs().amax() > 0
    torch.testing.assert_close(paged_sparse_decode(**inputs), expected, atol=0, rtol=0)


@requires_cuda
def test_oversized_window_covers_the_prefix():
    inputs = make_paged_sparse_decode_inputs([31], [1], heads=1, kv_heads=1, head_dim=16, topk=1)
    inputs["topk_length"].zero_()
    out, aux = paged_sparse_decode(**{**inputs, "window_size": 2**31 + 1}, return_aux=AuxRequest(lse=True))
    _assert_reference_result({**inputs, "window_size": 31}, out, aux.lse)


@requires_cuda
@pytest.mark.parametrize("separate_window", [False, True])
def test_oversized_block_ids_are_ignored(separate_window):
    inputs = make_paged_sparse_decode_inputs(
        [32],
        [1],
        heads=1,
        kv_heads=1,
        head_dim=16,
        topk=1,
        compress_ratio=4 if separate_window else 1,
    )
    inputs["indices"].fill_(2**30)
    inputs["topk_length"].fill_(1)
    actual, aux = paged_sparse_decode(**inputs, return_aux=AuxRequest(lse=True))
    expected, expected_aux = paged_sparse_decode(**inputs, impl="reference", return_aux=AuxRequest(lse=True))
    torch.testing.assert_close(actual, expected, atol=0, rtol=0)
    torch.testing.assert_close(aux.lse, expected_aux.lse, atol=0, rtol=0)


@requires_cuda
@pytest.mark.parametrize("dtype", [torch.float16, torch.bfloat16])
@pytest.mark.parametrize("permuted", [False, True])
@pytest.mark.parametrize("return_lse", [False, True])
def test_opcheck(dtype, permuted, return_lse):
    inputs = make_paged_sparse_decode_inputs([40, 23], [1, 2], heads=6, kv_heads=1, head_dim=32, topk=16, dtype=dtype)
    kv = inputs["kv"]
    query, key, value = inputs["query"], kv.key_cache.contiguous(), kv.value_cache.contiguous()
    if permuted:
        query, key, value = (tensor.transpose(0, 1).contiguous().transpose(0, 1) for tensor in (query, key, value))
    inputs.update(query=query, kv=PagedKV(key, value, kv.block_table))
    torch.library.opcheck(decode_with_lse_op if return_lse else decode_op, paged_decode_op_args(inputs))


@pytest.mark.parametrize(
    ("update", "error", "match"),
    [
        (lambda i: {"indices": i["indices"].long()}, TypeError, "indices must be int32"),
        (lambda i: {"query": i["query"][..., :-1]}, ValueError, "head_dim must match"),
        (lambda i: {"cu_seqlens_q": i["cu_seqlens_q"][:-1]}, ValueError, "cu_seqlens_q"),
        (lambda i: {"index_block_size": 0}, ValueError, "index_block_size"),
        (lambda i: {"window_size": -1}, ValueError, "window_size"),
        (lambda i: {"attention_sink": torch.zeros(3)}, ValueError, "attention_sink"),
        (lambda i: {"topk_length": i["topk_length"][:1]}, ValueError, "topk_length"),
        (lambda i: {"query": i["query"].requires_grad_()}, ValueError, "forward-only"),
        (
            lambda i: {"attention_sink": torch.zeros(i["query"].shape[1], requires_grad=True)},
            ValueError,
            "forward-only",
        ),
        (
            lambda i: {"kv": dataclasses.replace(i["kv"], block_table=i["kv"].block_table[:1])},
            ValueError,
            "block_table",
        ),
        (
            lambda i: {"window_kv": dataclasses.replace(i["kv"], block_table=i["kv"].block_table[:1])},
            ValueError,
            r"window_kv\.block_table must have shape .*got \[1,",
        ),
    ],
)
def test_rejects_invalid_inputs(update, error, match):
    inputs = make_paged_sparse_decode_inputs([40, 9], [1, 2], device="cpu", dtype=torch.float32)
    with pytest.raises(error, match=match):
        paged_sparse_decode(**{**inputs, **update(inputs)}, impl="reference")


@requires_cuda
def test_operator_rejects_strided_block_table():
    """The default kernel reads tables with a unit inner stride; raw operator calls are checked too."""
    inputs = make_paged_sparse_decode_inputs([40, 9], [1, 2], head_dim=32)
    kv = inputs["kv"]
    inputs["kv"] = PagedKV(kv.key_cache, kv.value_cache, kv.block_table.T.contiguous().T)
    with pytest.raises(ValueError, match="kv.block_table must have a contiguous last dimension"):
        decode_op(*paged_decode_op_args(inputs))
    with pytest.raises(ValueError, match="kv.block_table must have a contiguous last dimension"):
        paged_sparse_decode(**inputs)


@requires_cuda
def test_fused_rejects_unsupported_head_dims():
    inputs = make_paged_sparse_decode_inputs([100], [1], heads=2, kv_heads=1, head_dim=96)
    with pytest.raises(ValueError, match="power of two"):
        paged_sparse_decode(**inputs)


@requires_cuda
@pytest.mark.parametrize(
    ("update", "match"),
    [
        (lambda i: {"window_size": True}, "window_size must be a non-negative Python int"),
        (lambda i: {"index_block_size": torch.tensor(1)}, "index_block_size must be a positive Python int"),
        (lambda i: {"window_kv": PagedKV(None, None, None)}, "window_kv must hold key_cache"),
    ],
)
def test_compiled_calls_check_arguments_the_schema_converts(update, match):
    """The operator schema turns bools and scalar tensors into ints and drops PagedKV, so the
    public operation checks them before dispatch."""
    inputs = make_paged_sparse_decode_inputs([40, 9], [1, 2], head_dim=32, topk=16)
    inputs.update(update(inputs))
    with pytest.raises(ValueError, match=match):
        torch.compile(paged_sparse_decode, backend="eager")(**inputs)


@pytest.mark.parametrize("query", [torch.empty(3, 2, 0), torch.empty(())], ids=["zero-width", "scalar"])
def test_default_scale_leaves_malformed_queries_to_the_shape_check(query):
    inputs = make_paged_sparse_decode_inputs([40, 9], [1, 2], device="cpu", dtype=torch.float32)
    with pytest.raises(ValueError, match="query must have shape"):
        paged_sparse_decode(**inputs | {"query": query}, impl="reference")


def test_missing_block_table_is_rejected():
    """validate_paged_metadata skips a missing table because the window's is optional; the KV
    source's is required."""
    inputs = make_paged_sparse_decode_inputs([40, 9], [1, 2], device="cpu", dtype=torch.float32)
    inputs["kv"] = dataclasses.replace(inputs["kv"], block_table=None)
    with pytest.raises(ValueError, match="kv.block_table must be a tensor"):
        paged_sparse_decode(**inputs, impl="reference")


@requires_cuda
def test_scalar_checks_do_not_read_cuda_tensors():
    from attn_gym.mla.ops import check_bound_types
    from attn_gym.sparse.paged_decode.ops import check_scalar_types

    value = torch.tensor(1, device="cuda")
    previous = torch.cuda.get_sync_debug_mode()
    torch.cuda.set_sync_debug_mode("error")
    try:
        with pytest.raises(ValueError, match="got Tensor"):
            check_scalar_types(value, 0)
        with pytest.raises(ValueError, match="got Tensor"):
            check_bound_types(value, None)
    finally:
        torch.cuda.set_sync_debug_mode(previous)


@requires_cuda
@pytest.mark.parametrize("seqlens,kv_heads", [([256], 1), ([64] * 8, 4)], ids=["split-merge", "single-split"])
def test_posinf_sink_takes_all_the_weight(seqlens, kv_heads):
    inputs = make_paged_sparse_decode_inputs(
        seqlens, [1] * len(seqlens), heads=4, kv_heads=kv_heads, topk=32, head_dim=64, index_block_size=1
    )
    inputs["attention_sink"] = torch.tensor([0.5, torch.inf, -torch.inf, torch.inf], device="cuda")
    request = AuxRequest(lse=True)
    out, aux = paged_sparse_decode(**inputs, return_aux=request)
    assert (out[:, 1::2] == 0).all()
    assert torch.isposinf(aux.lse[:, 1::2]).all()
    _assert_reference_result(inputs, out, aux.lse)


@requires_cuda
@pytest.mark.parametrize(
    "kv_heads,batch_invariant", [(1, False), (4, False), (4, True)], ids=["merge", "single", "invariant"]
)
def test_posinf_sink_dominates_overflowing_value_sum(kv_heads, batch_invariant):
    inputs = make_paged_sparse_decode_inputs(
        [64], [1], heads=4, kv_heads=kv_heads, topk=32, head_dim=64, index_block_size=1, attention_sink=True
    )
    # Two equal-weight finite values overflow the FP32 numerator before the sink is merged.
    inputs["query"].zero_()
    inputs["topk_length"].fill_(2)
    inputs["indices"][0, :2] = 0
    inputs["kv"].value_cache.fill_(torch.finfo(torch.bfloat16).max)
    inputs["attention_sink"].fill_(torch.inf)
    out, aux = paged_sparse_decode(
        **inputs, kernel_options={"batch_invariant": batch_invariant}, return_aux=AuxRequest(lse=True)
    )
    assert (out == 0).all()
    assert torch.isposinf(aux.lse).all()


@requires_cuda
@pytest.mark.parametrize("batch_invariant,heads,kv_heads", [(False, 65536, 65536), (True, 65536 * 16, 32768)])
@pytest.mark.parametrize("op", [decode_op, decode_with_lse_op], ids=["output", "lse"])
def test_rejects_head_counts_past_the_cuda_grid(batch_invariant, heads, kv_heads, op):
    """The public and raw operators reject an oversized grid Y or Z during fake tracing."""
    with FakeTensorMode():
        query = torch.empty(1, heads, 16, device="cuda", dtype=torch.bfloat16)
        cache = torch.empty(1, 16, kv_heads, 16, device="cuda", dtype=torch.bfloat16)
        table, ids = (torch.empty(1, n, device="cuda", dtype=torch.int32) for n in (1, 4))
        cu, used = (torch.empty(n, device="cuda", dtype=torch.int32) for n in (2, 1))
        args = (query, cache, cache, table, ids, cu, used, None, None, None, None, None, 1, 0, 0.25)
        # The same head counts require no grid for an empty batch.
        source = PagedKV(cache, cache, table)
        options = {"batch_invariant": batch_invariant}
        assert paged_sparse_decode(query[:0], source, ids[:0], cu, used, kernel_options=options).shape == (0, heads, 16)
        with pytest.raises(ValueError, match="65535"):
            op(*args, batch_invariant=batch_invariant)
        with pytest.raises(ValueError, match="65535"):
            paged_sparse_decode(query, source, ids, cu, used, kernel_options=options)


@requires_cuda
def test_more_query_heads_than_the_merge_grid():
    """The split merge has one program per query head on CUDA grid Y, so this shape must not split."""
    inputs = make_paged_sparse_decode_inputs(
        [4096], [1], heads=66560, kv_heads=130, topk=512, head_dim=16, page_size=64
    )
    # Split planning uses capacity; the oracle need only materialize one block per head.
    inputs["topk_length"].fill_(1)
    _assert_matches_reference(inputs)
