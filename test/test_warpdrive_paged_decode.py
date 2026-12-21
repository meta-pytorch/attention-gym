"""Warpdrive (CuTe) paged sparse decode: numerical parity, routing, splits, reuse and capture."""

import math
import os

import pytest
import torch

from attn_gym._backends.arch import cuda_runs_sm100_kernels
from attn_gym.sparse import AuxRequest, PagedKV, paged_sparse_decode
from attn_gym.sparse.paged_decode.ops import decode_op, decode_with_lse_op
from attn_gym.testing.kda import assert_relative_rms_within, cumulative_sequence_offsets
from attn_gym.testing.paged_decode import make_paged_sparse_decode_inputs, paged_decode_op_args

pytestmark = pytest.mark.skipif(not cuda_runs_sm100_kernels(), reason="warpdrive paged decode needs SM100-family")

CUTE = {"backend": "cute"}


def _wd():
    from attn_gym.sparse.paged_decode.impl import warpdrive

    return warpdrive


@pytest.fixture
def splits(monkeypatch: pytest.MonkeyPatch, request: pytest.FixtureRequest) -> int:
    """Force the warpdrive split count (indirect parametrization)."""
    count = request.param
    monkeypatch.setattr(_wd(), "_choose_splits", lambda *args: count)
    return count


def _assert_close_to_reference(inputs: dict, out: torch.Tensor, lse: torch.Tensor, live_rows: int | None = None):
    """Error budget: twice the BF16 reference's error against float64 plus BF16 rounding."""

    def widen(value):
        if isinstance(value, PagedKV):
            return PagedKV(value.key_cache.double(), value.value_cache.double(), value.block_table)
        if isinstance(value, torch.Tensor) and value.is_floating_point():
            return value.double()
        return value

    reference_inputs = {name: value for name, value in inputs.items() if name != "kernel_options"}
    expected, aux = paged_sparse_decode(
        **{n: widen(v) for n, v in reference_inputs.items()}, impl="reference", return_aux=AuxRequest(lse=True)
    )
    low, _ = paged_sparse_decode(**reference_inputs, impl="reference", return_aux=AuxRequest(lse=True))
    assert out.shape == expected.shape and out.dtype == inputs["query"].dtype
    assert lse.shape == aux.lse.shape and lse.dtype == torch.float32
    out, lse, expected, low = out[:live_rows], lse[:live_rows], expected[:live_rows], low[:live_rows]
    expected_lse = aux.lse[:live_rows]
    error = (out.double() - expected).abs().max().item()
    budget = 2 * ((low.double() - expected).abs().max().item() + 2**-8 * expected.abs().max().item())
    assert error <= budget, f"max error {error:.3e} exceeds {budget:.3e}"
    assert_relative_rms_within(out, expected, "output", max_eps=2.0)
    empty = torch.isneginf(expected_lse)
    assert torch.equal(torch.isneginf(lse), empty)
    torch.testing.assert_close(out[empty], expected[empty].to(out.dtype), atol=0, rtol=0)
    torch.testing.assert_close(lse[~empty], expected_lse[~empty], atol=1e-4, rtol=1e-5)


def _check(inputs: dict, **options) -> tuple[torch.Tensor, torch.Tensor]:
    out, aux = paged_sparse_decode(**inputs, kernel_options={**CUTE, **options}, return_aux=AuxRequest(lse=True))
    _assert_close_to_reference(inputs, out, aux.lse)
    return out, aux.lse


MLA = {"kv_heads": 1, "latent_values": True, "index_block_size": 1}
SCENARIOS = {
    "qsa_d128": {"seqlens": [3000, 50, 700], "query_lens": [1, 1, 1], "heads": 24, "kv_heads": 2, "head_dim": 128},
    "qsa_d256": {"seqlens": [5000, 37, 4102, 9], "query_lens": [1, 1, 1, 1]},
    "gqa_d128": {"seqlens": [3000, 50], "query_lens": [1, 2], "heads": 32, "kv_heads": 4, "head_dim": 128},
    "gqa_d256": {"seqlens": [3000, 50], "query_lens": [1, 2], "heads": 64, "kv_heads": 8, "head_dim": 256},
    "mla_d512": {
        **MLA,
        "seqlens": [5000, 300, 64000],
        "query_lens": [1, 1, 2],
        "heads": 8,
        "head_dim": 512,
        "topk": 512,
        "compress_ratio": 4,
        "window_size": 128,
        "attention_sink": True,
    },
    "mla_d576_dv512": {
        **MLA,
        "seqlens": [5000, 300],
        "query_lens": [1, 2],
        "heads": 64,
        "head_dim": 576,
        "head_dim_v": 512,
        "topk": 512,
    },
    "mla_d576_dv512_g32": {
        **MLA,
        "seqlens": [5000, 300],
        "query_lens": [1, 2],
        "heads": 32,
        "head_dim": 576,
        "head_dim_v": 512,
        "topk": 512,
    },
    "mla_d576_dv512_separate_values": {
        "kv_heads": 1,
        "latent_values": False,
        "index_block_size": 1,
        "seqlens": [2000, 300],
        "query_lens": [1, 2],
        "heads": 32,
        "head_dim": 576,
        "head_dim_v": 512,
        "topk": 256,
    },
    "mla_h128_two_head_tiles": {
        **MLA,
        "seqlens": [600, 200],
        "query_lens": [2, 2],
        "heads": 128,
        "head_dim": 512,
        "topk": 128,
    },
    "separate_values": {"seqlens": [2000, 30], "query_lens": [1, 1], "heads": 24, "kv_heads": 2, "head_dim": 256},
    "head_dim_64": {"seqlens": [600, 200], "query_lens": [1, 2], "heads": 8, "kv_heads": 1, "head_dim": 64},
    "value_dim_64": {
        **MLA,
        "seqlens": [1000, 50],
        "query_lens": [1, 1],
        "heads": 16,
        "head_dim": 128,
        "head_dim_v": 64,
    },
    "head_group_48": {"seqlens": [600, 200], "query_lens": [2, 2], "heads": 48, "kv_heads": 1, "head_dim": 128},
    "shared_window_sink": {
        "seqlens": [3000, 50],
        "query_lens": [2, 1],
        "window_size": 100,
        "attention_sink": True,
        "head_dim": 128,
    },
    "separate_window_pages": {
        **MLA,
        "seqlens": [3000, 50, 700],
        "query_lens": [1, 1, 2],
        "heads": 16,
        "head_dim": 128,
        "topk": 128,
        "compress_ratio": 4,
        "window_size": 128,
        "window_page_size": 32,
        "attention_sink": True,
    },
    "page_not_block_multiple": {"seqlens": [700, 64], "query_lens": [1, 1], "page_size": 6, "head_dim": 128},
    "scattered_padding": {"seqlens": [3000, 100], "query_lens": [1, 2], "topk_length": False, "head_dim": 128},
    "chunked_prefill": {
        "seqlens": [3000, 900],
        "query_lens": [64, 64],
        "heads": 24,
        "kv_heads": 2,
        "head_dim": 128,
        "window_size": 64,
        "attention_sink": True,
    },
    "empty_row_sink": {"seqlens": [0, 5], "query_lens": [1, 1], "heads": 6, "kv_heads": 1, "attention_sink": True},
    "more_queries_than_keys": {
        "seqlens": [2, 1000],
        "query_lens": [3, 1],
        "index_block_size": 1,
        "topk": 64,
        "attention_sink": True,
        "head_dim": 128,
    },
}


@pytest.mark.parametrize("splits", [1, 3], indirect=True, ids=["unsplit", "split3"])
@pytest.mark.parametrize("name", SCENARIOS)
def test_matches_reference(name, splits):
    _check(make_paged_sparse_decode_inputs(**SCENARIOS[name]))


@pytest.mark.parametrize("splits", [1, 4], indirect=True, ids=["unsplit", "split4"])
@pytest.mark.parametrize("index_block_size", [1, 32, 64])
@pytest.mark.parametrize("page_size", [16, 64, 128])
def test_page_and_block_sizes(page_size, index_block_size, splits):
    inputs = make_paged_sparse_decode_inputs(
        [5000, 70, 1300],
        [1, 1, 1],
        heads=24,
        kv_heads=2,
        head_dim=128,
        page_size=page_size,
        index_block_size=index_block_size,
        topk=max(1, 2048 // index_block_size),
        window_size=100,
    )
    _check(inputs)


def _launch(inputs: dict, *, num_splits: int, checked: bool):
    kv, window = inputs["kv"], inputs["window_kv"]
    source = kv if window is None else window
    query = inputs["query"]
    tables = (kv.key_cache, kv.value_cache, kv.block_table)
    return _wd().paged_sparse_decode_warpdrive(
        query,
        tables,
        inputs["indices"],
        inputs["cu_seqlens_q"],
        inputs["seqused_k"],
        inputs["topk_length"],
        (source.key_cache, source.value_cache, source.block_table),
        inputs["attention_sink"],
        inputs["index_block_size"],
        inputs["window_size"],
        query.shape[-1] ** -0.5,
        shared_window=window is None,
        return_lse=True,
        num_splits=num_splits,
        checked=checked,
    )


# Zero blocks (empty rows), one block, enough blocks to wrap every ring (D=512 has 8 K and
# 8 V subtiles per block), and ragged tails in both the sparse and window sets.
CHECKED = {
    "zero_and_one_block": {"seqlens": [0, 100], "query_lens": [1, 1], "heads": 6, "kv_heads": 1, "topk": 8},
    "wrap_rings_d512": {**SCENARIOS["mla_d512"], "seqlens": [5000, 300], "query_lens": [1, 1]},
    "mla_d576_g32": {**SCENARIOS["mla_d576_dv512_g32"], "seqlens": [600, 200], "query_lens": [1, 1], "topk": 256},
    "mla_d576_g64": {**SCENARIOS["mla_d576_dv512"], "seqlens": [600, 200], "query_lens": [1, 1], "topk": 256},
    "ragged_separate_window": SCENARIOS["separate_window_pages"],
    "prefill_d128": SCENARIOS["chunked_prefill"],
}


@pytest.mark.parametrize("num_splits", [1, 3])
@pytest.mark.parametrize("name", CHECKED)
def test_checked_build_matches_reference(name, num_splits):
    inputs = make_paged_sparse_decode_inputs(**CHECKED[name])
    out, lse = _launch(inputs, num_splits=num_splits, checked=True)
    _assert_close_to_reference(inputs, out, lse)


@pytest.mark.parametrize(
    "case,build_args,expect_vk_clean",
    [
        ("wrap_rings_d512", (8, 512, 512, False, True, True, "fp32", True, True), True),
        ("mla_d576_g32", (32, 576, 512, False, False, True, None, True, True), True),
        ("mla_d576_g64", (64, 576, 512, False, False, True, None, True, True), True),
        ("prefill_d128", (12, 128, 128, False, False, True, "fp32", True, False), False),
    ],
    ids=["shkv_d512", "shkv_g32_d576_ovpr", "shkv_g64_d576_ovpr", "sepkv_d128"],
)
def test_checked_build_reports_no_protocol_findings(case, build_args, expect_vk_clean):
    from attn_gym.warpdrive.alias import HAZARD
    from attn_gym.warpdrive.fences import MISSING

    inputs = make_paged_sparse_decode_inputs(**CHECKED[case])
    _launch(inputs, num_splits=1, checked=True)
    wd = _wd()
    op = wd.PagedSparseDecodeKernel.get_or_build(*build_args, checked=True)
    checks = op.checks()
    # The cp.async fills and dynamic block counts are outside the static proofs ("unverified");
    # what must not appear is a finding.
    assert checks.liveness not in ("error", "possible deadlock"), checks
    assert HAZARD not in checks.aliases.values(), checks
    if expect_vk_clean:
        assert checks.aliases.get(("V", "K")) == "no hazard found", checks
        pairs = {r.names: r.pairs for r in op._ws_results.alias.results}
        assert pairs["V", "K"] > 0
        if op.overlap_p_rope:
            # Cross-ring ordering is unverified, but the diagnostic must examine the overlap.
            assert pairs["P", "R"] > 0
    assert checks.fences and MISSING not in checks.fences.values(), checks


@pytest.mark.parametrize("group,resident_ctas", [(16, 2), (32, 2), (64, 1)])
def test_shared_kv_residency_when_half_smem_fits(group, resident_ctas):
    from attn_gym.sparse._warpdrive_fwd import shared_kv_stage_plan

    assert shared_kv_stage_plan(group, 128, 128)[-1] == resident_ctas


def test_shared_kv_plan_alias_detection_and_split_heuristic():
    from attn_gym.sparse._warpdrive_fwd import is_prefix_alias, shared_kv_stage_plan

    base = torch.empty(2, 4, 1, 576, device="cuda", dtype=torch.bfloat16)
    assert is_prefix_alias(base, base[..., :512])
    assert is_prefix_alias(base, base)
    assert not is_prefix_alias(base, base[..., :512].clone())
    assert not is_prefix_alias(base, base[..., 64:576])
    assert not is_prefix_alias(base, base[:, :1, :, :512].expand(-1, 4, -1, -1))
    offset_key = base[:, 1:]
    assert is_prefix_alias(offset_key, offset_key[..., :512])

    # G32 and G64 D576/Dv512 enable disjoint-lifetime P/R overlap; G16 D576/Dv512 does not need it.
    assert shared_kv_stage_plan(16, 576, 512) == (5, 2, 2, False, 1)
    assert shared_kv_stage_plan(32, 576, 512) == (5, 1, 1, True, 1)
    assert shared_kv_stage_plan(64, 576, 512) == (4, 1, 1, True, 1)
    assert shared_kv_stage_plan(64, 512, 512) == (4, 0, 1, False, 1)
    assert shared_kv_stage_plan(64, 576, 512, addr_arrays=2) == (4, 1, 1, True, 1)
    assert shared_kv_stage_plan(64, 640, 512, addr_arrays=2) is None

    choose = _wd()._choose_splits
    # Programs > slots // 2 stay unsplit rather than spilling into a second wave + combine.
    assert choose(128, 16, 152, 1) == 1
    assert choose(77, 16, 152, 1) == 1
    assert choose(76, 16, 152, 1) == 2
    assert choose(16, 16, 152, 2) == 16


@pytest.mark.parametrize("splits", [1, 2], indirect=True, ids=["unsplit", "split"])
def test_sink_special_values_empty_and_nonempty(splits):
    inputs = make_paged_sparse_decode_inputs(
        [300, 40], [1, 1], heads=8, kv_heads=1, head_dim=128, topk=256, window_size=0, index_block_size=1
    )
    sink = torch.tensor([-0.0, -torch.inf, torch.inf, 1.25], device="cuda", dtype=torch.float32).repeat(2)
    inputs["attention_sink"] = sink
    inputs["indices"][0].fill_(-1)  # empty row: zero out, preserve exact sink bits (-0.0, +/-inf)
    out, aux = paged_sparse_decode(**inputs, kernel_options=CUTE, return_aux=AuxRequest(lse=True))
    assert torch.count_nonzero(out[0]) == 0
    assert torch.equal(aux.lse[0].view(torch.int32), sink.view(torch.int32))
    # Nonempty row with +inf sink: zero out and +inf LSE (no inf - inf -> NaN).
    posinf = torch.isposinf(sink)
    assert torch.count_nonzero(out[1, posinf]) == 0
    assert torch.isposinf(aux.lse[1, posinf]).all()


@pytest.mark.parametrize("bad_splits", [0, -1, 65])
def test_invalid_num_splits_override_rejected(bad_splits):
    inputs = make_paged_sparse_decode_inputs([256], [1], heads=16, kv_heads=1, head_dim=128, topk=64)
    args = paged_decode_op_args(inputs)
    with pytest.raises(ValueError, match="num_splits must be in"):
        _wd().paged_sparse_decode_warpdrive(
            args[0],
            (args[1], args[2], args[3]),
            args[4],
            args[5],
            args[6],
            args[7],
            (args[1], args[2], args[3]),
            args[11],
            args[12],
            args[13],
            args[14],
            shared_window=True,
            return_lse=False,
            num_splits=bad_splits,
        )


def test_sentinel_and_oversized_selections():
    inputs = make_paged_sparse_decode_inputs([3000, 400], [3, 2], head_dim=128, topk=64, window_size=5)
    indices, lengths = inputs["indices"], inputs["topk_length"]
    indices[0, :6] = indices.new_tensor([2**31 - 1, -(2**31), -1, 3, 3, 2**30])
    lengths.copy_(lengths.new_tensor([6, -3, 64 + 100, 0, 1]))
    _check(inputs)


def _uniform_inputs(head_dim: int, query: float, key: float, value: float, **options) -> dict:
    """One-row inputs whose query, key and value entries all equal one constant each."""
    inputs = make_paged_sparse_decode_inputs([300], [1], heads=8, kv_heads=1, head_dim=head_dim, **options)
    inputs["query"].fill_(query)
    inputs["kv"].key_cache.fill_(key)
    inputs["kv"].value_cache.fill_(value)
    return inputs


@pytest.mark.parametrize("splits", [1, 3], indirect=True, ids=["unsplit", "split3"])
def test_sink_ties_a_score_exactly(splits):
    """A sink equal to the only score halves the output: logits are compared before log2(e).

    q.k = 64 * 16000**2 and the scaled score 1.75 * q.k = 28_672_000_000 are exact in FP32.
    """
    inputs = _uniform_inputs(64, 16000.0, 16000.0, 16000.0, topk=1, index_block_size=1)
    inputs["seqused_k"].fill_(1)
    inputs["indices"].fill_(0)
    inputs["topk_length"].fill_(1)
    inputs["attention_sink"] = torch.full((8,), 28_672_000_000.0, device="cuda")
    out, aux = paged_sparse_decode(**inputs, scale=1.75, kernel_options=CUTE, return_aux=AuxRequest(lse=True))
    assert torch.equal(out, torch.full_like(out, 8000.0))
    torch.testing.assert_close(aux.lse, torch.full_like(aux.lse, 28_672_000_000 + math.log(2)), rtol=1e-6, atol=0)


@pytest.mark.parametrize("splits", [1, 3], indirect=True, ids=["unsplit", "split3"])
def test_scores_near_fp32_max_stay_finite(splits):
    """Scaled scores of 1.5 * 2**127 would overflow if multiplied by log2(e) before centering."""
    inputs = _uniform_inputs(128, 2.0**60, 2.0**60, 16000.0, topk=8, window_size=16)
    out, aux = paged_sparse_decode(**inputs, scale=1.5, kernel_options=CUTE, return_aux=AuxRequest(lse=True))
    assert torch.equal(out, torch.full_like(out, 16000.0))
    assert torch.isfinite(aux.lse).all()
    torch.testing.assert_close(aux.lse, torch.full_like(aux.lse, 1.5 * 2.0**127), rtol=1e-6, atol=0)


EMPTY_ROW_DIMS = {
    64: {"head_dim": 64},
    128: {"head_dim": 128},
    256: {"head_dim": 256},
    512: {**MLA, "head_dim": 512},
    576: {**MLA, "head_dim": 576, "head_dim_v": 512},
}


@pytest.mark.parametrize("splits", [1, 3], indirect=True, ids=["unsplit", "split3"])
@pytest.mark.parametrize("head_dim", EMPTY_ROW_DIMS)
def test_masked_block_with_finite_negative_sink(head_dim, splits):
    """A row whose only block is fully masked returns zeros and LSE equal to the sink logit."""
    options = {"kv_heads": 1, "index_block_size": 1, **EMPTY_ROW_DIMS[head_dim]}
    inputs = make_paged_sparse_decode_inputs([300], [1], heads=8, topk=8, **options)
    inputs["indices"].fill_(-1)  # topk_length stays 8: one block of invalid entries
    inputs["attention_sink"] = torch.full((8,), -1000.0, device="cuda")
    out, aux = paged_sparse_decode(**inputs, kernel_options=CUTE, return_aux=AuxRequest(lse=True))
    assert torch.equal(out, torch.zeros_like(out))
    torch.testing.assert_close(aux.lse, torch.full_like(aux.lse, -1000.0), rtol=0, atol=1e-4)


def test_window_near_int32_capacity():
    """2**31 - 2 window entries (one aliased cache row) count blocks without wrapping int32."""
    entries = 2**31 - 2
    key = torch.zeros(64, device="cuda", dtype=torch.bfloat16).as_strided((1, entries, 1, 64), (64, 0, 64, 1))
    value = torch.ones(64, device="cuda", dtype=torch.bfloat16).as_strided((1, entries, 1, 64), (64, 0, 64, 1))
    inputs = make_paged_sparse_decode_inputs([1], [1], heads=8, kv_heads=1, head_dim=64, topk=1, index_block_size=1)
    inputs["kv"] = PagedKV(key, value, torch.zeros((1, 1), device="cuda", dtype=torch.int32))
    inputs["seqused_k"].fill_(entries)
    inputs["topk_length"].zero_()
    inputs["window_size"] = 2**31 - 1
    out, aux = paged_sparse_decode(**inputs, kernel_options=CUTE, return_aux=AuxRequest(lse=True))
    torch.testing.assert_close(out, torch.ones_like(out), rtol=0, atol=2**-8)
    torch.testing.assert_close(aux.lse, torch.full_like(aux.lse, math.log(entries)), rtol=1e-6, atol=0)


def test_empty_batches_and_selections():
    inputs = make_paged_sparse_decode_inputs([100], [1], head_dim=128)
    empty = {
        **inputs,
        "query": inputs["query"][:0],
        "indices": inputs["indices"][:, :0][:0],
        "cu_seqlens_q": torch.zeros(2, dtype=torch.int32, device="cuda"),
        "topk_length": inputs["topk_length"][:0],
    }
    assert paged_sparse_decode(**empty, kernel_options=CUTE).shape == (0, 24, 128)
    _check({**inputs, "indices": inputs["indices"][:, :0], "topk_length": None})


MLA_ROUTE = {**MLA, "heads": 16, "head_dim": 512}
ONE_KEY = {"topk": 1, "index_block_size": 1}
AUTO_ROUTES = {
    # Triton cannot run head dims that are not powers of two or a 64-head group at D512,
    # whatever the work.
    "d576_single_row_one_key": ({**MLA_ROUTE, **ONE_KEY, "head_dim": 576, "head_dim_v": 512}, [300], [1], True),
    "h64_kv1_d512_single_row_one_key": ({**MLA_ROUTE, **ONE_KEY, "heads": 64}, [300], [1], True),
    # D512 needs more than one row, 64 keys per row and 8192 row-keys.
    "d512_8192_row_keys": ({**MLA_ROUTE, "topk": 4096}, [5000], [2], True),
    "d512_4096_row_keys": ({**MLA_ROUTE, "topk": 2048}, [5000], [2], False),
    "d512_single_row": ({**MLA_ROUTE, "topk": 8192}, [9000], [1], False),
    "d512_64_keys": ({**MLA_ROUTE, "topk": 64}, [100] * 128, [1] * 128, True),
    "d512_63_keys": ({**MLA_ROUTE, "topk": 63}, [100] * 256, [1] * 256, False),
    "d512_one_key": ({**MLA_ROUTE, **ONE_KEY}, [300], [16], False),
    # D128 runs warpdrive where Triton would launch query tiles over at least 2048 entries.
    "d128_prefill_tiles_2048_entries": ({"head_dim": 128}, [600, 300], [128, 128], True),
    "d128_prefill_tiles_1024_entries": ({"head_dim": 128, "topk": 256}, [600, 300], [128, 128], False),
    "d128_prefill_block_size_1": ({"head_dim": 128, "topk": 2048, "index_block_size": 1}, [2200], [256], False),
    "d128_prefill_one_key": ({"head_dim": 128, **ONE_KEY}, [600, 300], [128, 128], False),
    "d128_prefill_separate_window": ({"head_dim": 128, "compress_ratio": 4}, [9000, 9000], [128, 128], False),
    "d128_decode_256_rows": ({"head_dim": 128, "topk": 8}, [100] * 256, [1] * 256, False),
    "d256_prefill": ({"head_dim": 256}, [600, 300], [128, 128], False),
}


@pytest.mark.parametrize("name", AUTO_ROUTES)
def test_auto_routing_boundaries(monkeypatch, name):
    """Automatic selection uses warpdrive only where Triton cannot run or warpdrive measured faster."""
    wd = _wd()
    calls = []
    launch = wd.paged_sparse_decode_warpdrive
    monkeypatch.setattr(wd, "paged_sparse_decode_warpdrive", lambda *a, **k: calls.append(1) or launch(*a, **k))
    options, seqlens, query_lens, expected = AUTO_ROUTES[name]
    inputs = make_paged_sparse_decode_inputs(seqlens, query_lens, **options)
    out, aux = paged_sparse_decode(**inputs, return_aux=AuxRequest(lse=True))
    assert calls == ([1] if expected else [])
    _assert_close_to_reference(inputs, out, aux.lse)
    # An explicit request runs the warpdrive kernel on every eligible shape.
    paged_sparse_decode(**inputs, kernel_options=CUTE)
    assert len(calls) == 1 + expected


def test_explicit_backends_and_ineligible_inputs(monkeypatch):
    wd = _wd()
    calls = []
    launch = wd.paged_sparse_decode_warpdrive
    monkeypatch.setattr(wd, "paged_sparse_decode_warpdrive", lambda *a, **k: calls.append(1) or launch(*a, **k))
    inputs = make_paged_sparse_decode_inputs([600, 300], [128, 128], head_dim=128)
    paged_sparse_decode(**inputs, kernel_options={"backend": "triton"})
    paged_sparse_decode(**inputs, kernel_options={"batch_invariant": True})
    # Ineligible inputs fall back unless the caller asked for the warpdrive kernel.
    fp16 = make_paged_sparse_decode_inputs([300], [1], head_dim=128, dtype=torch.float16)
    paged_sparse_decode(**fp16)
    assert calls == []
    with pytest.raises(ValueError, match="bfloat16"):
        paged_sparse_decode(**fp16, kernel_options=CUTE)
    with pytest.raises(ValueError, match="bfloat16"):
        paged_sparse_decode(**fp16, kernel_options={**CUTE, "batch_invariant": True})
    with pytest.raises(ValueError, match="multiple of 64"):
        paged_sparse_decode(**make_paged_sparse_decode_inputs([100], [1], head_dim=96), kernel_options=CUTE)


def _routed_inputs(tokens: int, width: int, *, separate: bool = False) -> dict:
    inputs = make_paged_sparse_decode_inputs(
        [721, 53],
        [tokens, 2],
        heads=6,
        kv_heads=2,
        head_dim=192,
        head_dim_v=128,
        page_size=13,
        topk=width,
        index_block_size=4,
        window_size=5,
        attention_sink=True,
        compress_ratio=2 if separate else 1,
        window_page_size=7,
    )
    # Permuted physical pages and a dense, non-contiguous [N, J, K] view.
    ids = inputs["indices"]
    routes = torch.stack((ids, ids.flip(-1))).transpose(0, 1)
    routes[:, 0, 1] = -1
    routes[:, 0, 2] = routes[:, 0, 0]
    routes[:, 1, :4] = ids.new_tensor([1, 1, 2**31 - 1, 2])
    inputs["indices"] = routes
    lengths = inputs["topk_length"]
    budgets = torch.stack((lengths, lengths // 2), dim=1)
    budgets[:2, 1] = ids.new_tensor([-1, width + 1])
    inputs["topk_length"] = budgets
    return inputs


@pytest.mark.parametrize("splits", [1, 3], indirect=True)
@pytest.mark.parametrize("source, budget", [("shared", "row"), ("separate", "route"), ("alias", "none")])
def test_routed_paged_decode(splits, source, budget):
    inputs = _routed_inputs(3, 139, separate=source == "separate")
    if source == "alias":
        inputs["window_kv"] = inputs["kv"]
    if budget == "row":
        inputs["topk_length"] = inputs["topk_length"][:, 0].contiguous()
    elif budget == "none":
        inputs["topk_length"] = None
    _check(inputs)
    if budget == "route":
        out, lse = _launch(inputs, num_splits=splits, checked=True)
        _assert_close_to_reference(inputs, out, lse)


@pytest.mark.parametrize("permuted", [False, True])
def test_routed_paged_opcheck(permuted):
    inputs = _routed_inputs(3, 17)
    kv = inputs["kv"]

    def layout(x: torch.Tensor) -> torch.Tensor:
        return x.transpose(0, 1).contiguous().transpose(0, 1) if permuted else x.contiguous()

    inputs["query"] = layout(inputs["query"])
    inputs["kv"] = PagedKV(layout(kv.key_cache), layout(kv.value_cache), kv.block_table)
    inputs["indices"] = layout(inputs["indices"])
    for op in (decode_op, decode_with_lse_op):
        torch.library.opcheck(op, paged_decode_op_args(inputs), CUTE)


@pytest.mark.usefixtures("fresh_compile_cache")
@pytest.mark.parametrize("batch_invariant", [False, True])
def test_routed_paged_compile_and_replay(monkeypatch, batch_invariant):
    from attn_gym.sparse import _warpdrive_batch_invariant as wbi

    monkeypatch.setattr(_wd(), "_choose_splits", lambda *args: 3)
    compiler = wbi.compile_batch_invariant_attn if batch_invariant else _wd().compile_paged_decode
    compiler.cache_clear()
    compiled = torch.compile(paged_sparse_decode, fullgraph=True, dynamic=True)
    options = {"batch_invariant": batch_invariant}
    for tokens, width in ((1, 7), (16, 16), (5, 139)):
        inputs = _routed_inputs(tokens, width)
        out, aux = compiled(**inputs, kernel_options=options, return_aux=AuxRequest(lse=True))
        _assert_close_to_reference(inputs, out, aux.lse)
    assert compiler.cache_info().currsize == 1

    graph = torch.cuda.CUDAGraph()
    with torch.cuda.graph(graph):
        out, aux = paged_sparse_decode(**inputs, kernel_options=options, return_aux=AuxRequest(lse=True))
    inputs["indices"].copy_(inputs["indices"].flip(1))
    inputs["topk_length"].copy_(inputs["topk_length"].flip(1))
    inputs["kv"].block_table.copy_(inputs["kv"].block_table.flip(1))
    graph.replay()
    _assert_close_to_reference(inputs, out, aux.lse)


@pytest.mark.parametrize("return_lse", [False, True])
@pytest.mark.parametrize("splits", [1, 2], indirect=True, ids=["unsplit", "split2"])
def test_opcheck(return_lse, splits):
    inputs = make_paged_sparse_decode_inputs([400, 23], [1, 2], heads=8, kv_heads=1, head_dim=128, topk=16)
    op = decode_with_lse_op if return_lse else decode_op
    torch.library.opcheck(op, paged_decode_op_args(inputs), {"backend": "cute"})


@pytest.mark.usefixtures("fresh_compile_cache")
def test_compiled_calls_reuse_one_kernel(monkeypatch):
    """Batch, query length, page size, block size and topk never recompile the kernel."""
    wd = _wd()
    compiled = torch.compile(paged_sparse_decode, fullgraph=True, dynamic=True)
    for split_count in (1, 3):
        monkeypatch.setattr(wd, "_choose_splits", lambda *args, n=split_count: n)
        wd.compile_paged_decode.cache_clear()
        wd.compile_split_combine.cache_clear()
        shapes = ((1, 1, 16, 1, 1), (16, 1, 64, 32, 64), (17, 3, 128, 4, 300), (2, 16, 6, 64, 17), (5, 2, 1, 1, 2048))
        for batch, query_len, page_size, index_block_size, topk in shapes:
            inputs = make_paged_sparse_decode_inputs(
                [2100 + 7 * i for i in range(batch)],
                [query_len] * batch,
                heads=16,
                kv_heads=2,
                head_dim=128,
                page_size=page_size,
                index_block_size=index_block_size,
                topk=topk,
                window_size=33,
                attention_sink=True,
            )
            out, aux = compiled(**inputs, kernel_options=CUTE, return_aux=AuxRequest(lse=True))
            _assert_close_to_reference(inputs, out, aux.lse)
        info = wd.compile_paged_decode.cache_info()
        assert (info.currsize, info.hits + info.misses) == (1, len(shapes))
        assert wd.compile_split_combine.cache_info().currsize == int(split_count > 1)


@pytest.mark.parametrize("splits", [1, 3], indirect=True, ids=["unsplit", "split3"])
def test_cuda_graph_replay_tracks_new_inputs(splits):
    """Replays read new queries, selections, lengths, tables and packed-row owners."""
    inputs = make_paged_sparse_decode_inputs(
        [3003, 900, 64, 0], [1, 2, 1, 0], head_dim=128, attention_sink=True, seed=3
    )
    fresh = make_paged_sparse_decode_inputs([3003, 900, 64, 0], [1, 2, 1, 0], head_dim=128, attention_sink=True, seed=4)
    request = AuxRequest(lse=True)
    paged_sparse_decode(**inputs, kernel_options=CUTE, return_aux=request)
    graph = torch.cuda.CUDAGraph()
    with torch.cuda.graph(graph):
        out, aux = paged_sparse_decode(**inputs, kernel_options=CUTE, return_aux=request)
    for name in ("query", "indices", "topk_length"):
        inputs[name].copy_(fresh[name])
    inputs["kv"].key_cache.copy_(fresh["kv"].key_cache)
    inputs["kv"].value_cache.copy_(fresh["kv"].value_cache)
    inputs["kv"].block_table.copy_(inputs["kv"].block_table.flip(1))
    graph.replay()
    _assert_close_to_reference(inputs, out, aux.lse)
    # Move the rows to other requests and shorten one sequence without recapture.
    inputs["cu_seqlens_q"].copy_(cumulative_sequence_offsets([0, 1, 1, 2], device="cuda"))
    inputs["seqused_k"].copy_(inputs["seqused_k"].new_tensor([3003, 450, 64, 2000]))
    graph.replay()
    _assert_close_to_reference(inputs, out, aux.lse)


def test_explicit_window_can_alias_sparse_source():
    inputs = make_paged_sparse_decode_inputs(
        [300], [1], heads=8, kv_heads=1, head_dim=128, topk=1, window_size=2, index_block_size=1
    )
    inputs["indices"].fill_(299)
    inputs["window_kv"] = inputs["kv"]
    expected = paged_sparse_decode(**inputs, impl="reference")
    shared = paged_sparse_decode(**{**inputs, "window_kv": None}, impl="reference")
    assert not torch.allclose(expected, shared)
    actual = paged_sparse_decode(**inputs, kernel_options=CUTE)
    torch.testing.assert_close(actual, expected, atol=2e-2, rtol=2e-2)


def test_unused_separate_window_keeps_separate_semantics():
    inputs = make_paged_sparse_decode_inputs([3000, 50], [1, 1], head_dim=128, compress_ratio=4, window_size=0)
    _check(inputs)


@pytest.mark.skipif(
    os.environ.get("ATTN_GYM_RUN_LARGE_DECODE_TESTS") != "1",
    reason="set ATTN_GYM_RUN_LARGE_DECODE_TESTS=1 for the 8 GiB cache-offset test",
)
def test_cache_offsets_beyond_int32():
    """A slot 2**31 elements past the cache base, with a sentinel where int32 wrap would land."""
    if torch.cuda.mem_get_info()[0] < 10 * 2**30:
        pytest.skip("wide-offset regression needs 8 GiB of free device storage")
    origin, stride = 2**31, 2**30
    storage = torch.empty(origin + 2 * stride + 128, device="cuda", dtype=torch.bfloat16)
    storage[:128].fill_(42)
    cache = storage.as_strided((1, 3, 1, 128), (3 * stride, stride, 128, 1), origin)
    cache.copy_(torch.randn_like(cache))
    inputs = make_paged_sparse_decode_inputs([3], [1], heads=8, kv_heads=1, head_dim=128, topk=1, index_block_size=1)
    inputs["kv"] = PagedKV(cache, cache, torch.zeros((1, 1), device="cuda", dtype=torch.int32))
    # Slot 2 sits 2 * 2**30 = 2**31 elements past the cache base; int32 wraps it to the sentinel.
    inputs["indices"].fill_(2)
    expected = paged_sparse_decode(**inputs, impl="reference")
    actual = paged_sparse_decode(**inputs, kernel_options=CUTE)
    torch.testing.assert_close(actual, expected, atol=2e-2, rtol=2e-2)


# One build per synchronization protocol: separate-KV and shared-KV (including overlap_p_rope=True
# at G32/G64 D576/Dv512), unsplit and split epilogues, odd Dv=64, and shared/separate windows.
PTX_BUILDS = {
    "qsa_d128_unsplit_sepkv": (12, 128, 128, False, False, True, "fp32", True, False),
    "qsa_d128_split_separate_sepkv": (12, 128, 128, True, True, False, None, False, False),
    "mla_d576_split_sepkv": (64, 576, 512, True, False, True, None, False, False),
    "mla_d576_g32_unsplit_shkv_ovpr": (32, 576, 512, False, False, True, None, True, True),
    "mla_d576_g64_split_shkv_ovpr": (64, 576, 512, True, False, True, None, False, True),
    "mla_d512_g16_unsplit_shkv": (16, 512, 512, False, False, True, "fp32", True, True),
    "mla_dv64_shkv": (16, 128, 64, False, True, True, None, True, True),
}


@pytest.mark.parametrize("name", PTX_BUILDS)
def test_production_ptx_passes_tcgen05_checks(name, tmp_path, monkeypatch):
    from cutlass import cute

    from attn_gym.warpdrive import compat
    from attn_gym.warpdrive.cache.target import compile_target_scope, detect_compile_target
    from attn_gym.warpdrive.named import TMEM_TEARDOWN_BARRIER_ID
    from attn_gym.warpdrive.ptx_check import capture_ptx, check_bulk_copies, check_tcgen05_sync, read_ptx

    wd = _wd()
    monkeypatch.setattr(compat, "COMPILE_OPTIONS", (*compat.COMPILE_OPTIONS, cute.GenerateLineInfo(True)))
    op = wd.PagedSparseDecodeKernel.get_or_build(*PTX_BUILDS[name])
    with compile_target_scope(detect_compile_target(torch.cuda.current_device())), capture_ptx(tmp_path) as out:
        wd.compile_paged_decode.__wrapped__(op)
    (ptx_file,) = out.glob("*.ptx")
    ptx = read_ptx(ptx_file)
    findings = check_tcgen05_sync(ptx, teardown_barrier=TMEM_TEARDOWN_BARRIER_ID) + check_bulk_copies(ptx)
    assert not findings, "\n".join(f.describe() for f in findings)
