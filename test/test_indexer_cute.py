"""Tests for the CuTeDSL (SM100 family) indexer backend.

Validates that the cute backend's ranked Top-K scores match the FP32 and FP64
references rank by rank within reduction tolerance (index sets may differ only at
ties), and that the backend runs and matches eager output under torch.compile.
"""

import math

import pytest
import torch
from torch._dynamo.testing import CompileCounterWithBackend

from attn_gym.sparse.indexer import lightning_indexer
from attn_gym.sparse.indexer.ops import _indexer_op
from attn_gym.testing.indexer import (
    assert_indexer_indices,
    assert_indexer_selection,
    indexer_reference_scores,
    make_indexer_test_inputs,
)

pytestmark = pytest.mark.usefixtures("requires_blackwell")


def _check_ranked_scores(
    inputs: tuple[torch.Tensor, torch.Tensor, torch.Tensor],
    topk: int,
    causal: bool,
    score_dtype: torch.dtype,
    rtol: float,
) -> None:
    q, k, _ = inputs
    actual = lightning_indexer(*inputs, topk, causal=causal, impl="fused")
    valid, visible = assert_indexer_indices(actual, q, k, topk, causal)
    if not topk:
        return
    scores = indexer_reference_scores(*(x.to(score_dtype) for x in inputs))
    if causal:
        scores.masked_fill_(torch.arange(k.shape[1], device=k.device) >= visible, -torch.inf)
    best = scores.topk(topk).values
    chosen = scores.gather(-1, actual.long().clamp_min(0)).masked_fill(~valid, -torch.inf)
    # Compare *all* ranked scores: a correct cutoff alone can miss an omitted strict winner.
    gaps = (best - chosen.sort(descending=True).values).masked_fill(best.isneginf(), 0)
    # A short causal prefix contains every valid ID and therefore has zero regret. Rank i's
    # rounding error scales with the larger of its own reference score and the cutoff.
    magnitude = best.masked_fill(best.isneginf(), 0).abs()
    scale = torch.maximum(magnitude, magnitude[..., -1:]).clamp_min(1)
    excess = gaps / scale
    assert (excess <= rtol).all(), f"ranked score gap {excess.max().item():.6g} exceeds {rtol:.6g}"


@pytest.mark.parametrize("causal", [False, True], ids=["noncausal", "causal"])
@pytest.mark.parametrize(
    "batch,queries,heads,head_dim,topk",
    [
        (2, 128, 64, 128, 32),
        (2, 128, 128, 128, 128),
        (2, 64, 66, 128, 37),
        (1, 256, 128, 128, 64),
    ],
    ids=[
        "base",
        "topk_eq_seq",
        "odd_heads_odd_topk",
        "long_seq",
    ],
)
@pytest.mark.filterwarnings("error:cutlass\\.utils\\..*deprecated:DeprecationWarning")
def test_cute_matches_eager(batch, queries, heads, head_dim, topk, causal):
    """Cute backend index set matches eager, up to boundary ties."""
    inputs = make_indexer_test_inputs(queries, heads, head_dim, torch.bfloat16, batch=batch, seed=2026)
    _check_ranked_scores(inputs, topk, causal, torch.float32, 5.0e-4)


@pytest.mark.parametrize("causal", [False, True], ids=["noncausal", "causal"])
@pytest.mark.parametrize("dtype", [torch.bfloat16, torch.float16], ids=["bf16", "fp16"])
@pytest.mark.parametrize(
    "batch,queries,heads,head_dim,topk",
    [
        (2, 128, 64, 128, 32),
        (2, 128, 128, 128, 128),
        (2, 64, 66, 128, 37),
        (2, 65, 64, 128, 16),
        (2, 127, 64, 128, 16),
        (2, 129, 64, 128, 16),
        (2, 128, 64, 16, 32),
        (2, 128, 64, 32, 32),
        (2, 128, 64, 48, 32),
        (2, 128, 64, 64, 32),
        (2, 128, 64, 96, 32),
        (2, 128, 64, 128, 0),
        (2, 128, 64, 128, 1),
        (2, 128, 64, 128, 127),
        (2, 256, 64, 128, 129),
        (2, 512, 64, 128, 512),
        (2, 1024, 64, 128, 512),
        (2, 4096, 64, 128, 128),
    ],
    ids=[
        "base",
        "topk_eq_seq",
        "odd_heads_odd_topk",
        "candidates_65",
        "candidates_127",
        "candidates_129",
        "head_dim_16",
        "head_dim_32",
        "head_dim_48",
        "head_dim_64",
        "head_dim_96",
        "topk_0",
        "topk_1",
        "topk_127",
        "topk_129",
        "topk_512",
        "candidates_1024",
        "candidates_4096",
    ],
)
def test_cute_topk_scores_vs_fp64(batch, queries, heads, head_dim, topk, causal, dtype):
    """Every ranked kernel-selected score matches the FP64 Top-K score at that rank.

    Inputs are generated in the tested low-precision dtype then promoted to
    FP64, so all paths see the same quantized values and the FP64 baseline
    isolates arithmetic error only. The tolerance accounts for the reduction
    chain: D (dot product) and H (weighted head sum).
    """
    inputs = make_indexer_test_inputs(queries, heads, head_dim, dtype, batch=batch)
    accumulation_eps = (math.sqrt(head_dim) + math.sqrt(heads)) * torch.finfo(torch.float32).eps
    _check_ranked_scores(inputs, topk, causal, torch.float64, accumulation_eps)


def _partial_acceptance_inputs(
    device: torch.device,
    dtype: torch.dtype,
    batch: int,
    queries: int,
    heads: int,
    head_dim: int,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    candidates = 512
    idx = torch.arange(candidates, device=device)
    tile = idx // 128
    local = idx % 128

    value = (tile + 1).to(torch.float32) * 100.0 + local.to(torch.float32)
    reject = (tile == 2) & (local >= 96)
    value = torch.where(reject, -(local.to(torch.float32) - 95.0), value)

    k_row = (value / head_dim).to(dtype)
    k = k_row.view(1, candidates, 1).expand(batch, candidates, head_dim).contiguous()
    q = torch.ones(batch, queries, heads, head_dim, device=device, dtype=dtype)
    w = torch.ones(batch, queries, heads, device=device, dtype=dtype)
    return q, k, w


@pytest.mark.parametrize("dtype", [torch.bfloat16, torch.float16], ids=["bf16", "fp16"])
def test_cute_partial_acceptance_across_tiles(dtype):
    device = torch.device("cuda")
    batch, queries, heads, head_dim, topk = 64, 512, 2, 128, 128

    q, k, w = _partial_acceptance_inputs(device, dtype, batch, queries, heads, head_dim)
    expected = lightning_indexer(q, k, w, topk, causal=False, impl="reference")
    actual = lightning_indexer(q, k, w, topk, causal=False, impl="fused")

    torch.testing.assert_close(
        actual.sort(dim=-1).values,
        expected.sort(dim=-1).values,
        rtol=0,
        atol=0,
    )


@pytest.mark.parametrize("causal", [False, True], ids=["noncausal", "causal"])
@pytest.mark.parametrize("dtype", [torch.bfloat16, torch.float16], ids=["bf16", "fp16"])
@pytest.mark.parametrize("topk", [0, 32])
def test_cute_backend_under_torch_compile(causal, dtype, topk):
    """Capture the public API as one graph and match uncompiled CuTe output."""
    q, k, w = make_indexer_test_inputs(128, 64, 128, dtype, seed=2026)

    def run(q, k, w):
        return lightning_indexer(q, k, w, topk, causal=causal, impl="fused")

    eager_out = run(q, k, w)

    compiled_run = torch.compile(run, fullgraph=True)
    compiled_out = compiled_run(q, k, w)

    # Selection order and exact boundary ties are not part of the API contract.
    assert_indexer_selection(eager_out, q, k, w, topk, causal)
    assert_indexer_selection(compiled_out, q, k, w, topk, causal)


@pytest.mark.parametrize("causal", [False, True])
@pytest.mark.parametrize("dtype", [torch.bfloat16, torch.float16])
@pytest.mark.parametrize("topk", [0, 65])
@pytest.mark.parametrize("requires_grad", [False, True])
def test_cute_op_registration(causal, dtype, topk, requires_grad):
    """Check registration, including partial tiles and nondifferentiable indices."""
    q, k, w = make_indexer_test_inputs(65, 64, 128, dtype)
    for tensor in (q, k, w):
        tensor.requires_grad_(requires_grad)
    # AOT opcheck compares integer outputs exactly. Full selection has a stable
    # output order; selective rows are checked semantically in the compile tests.
    torch.library.opcheck(_indexer_op, (q, k, w, topk, causal, 1, "cute"))
    result = lightning_indexer(q, k, w, topk, causal=causal, impl="fused")
    assert not result.requires_grad
    assert result.grad_fn is None


def test_cute_artifact_reused_across_batch_and_tokens(monkeypatch, tmp_path):
    """Reuse both score and selection artifacts, including after a persistent reload."""
    from attn_gym.sparse.indexer.impl import cute as impl

    monkeypatch.setenv("WARPDRIVE_CACHE_DIR", str(tmp_path / "cache"))
    monkeypatch.delenv("CUTE_DSL_NO_CACHE", raising=False)
    compilers = (impl._compile_scores, impl._compile_topk_kernel)
    for compiler in compilers:
        compiler.cache_clear()
    try:
        for batch, tokens in ((2, 65), (3, 65), (3, 129), (1, 257)):
            q, k, w = make_indexer_test_inputs(tokens, 64, 128, torch.bfloat16, batch=batch, seed=2026)
            if batch == 3:
                q = q.transpose(1, 2).contiguous().transpose(1, 2)
                k = k.transpose(0, 1).contiguous().transpose(0, 1)
                w = torch.empty(batch, tokens, 65, device="cuda", dtype=w.dtype)[..., :64].copy_(w)
            actual = lightning_indexer(q, k, w, 16, causal=True, impl="fused")
            assert_indexer_selection(actual, q, k, w, 16, True)
            for compiler in compilers:
                assert compiler.cache_info().misses == 1
                assert compiler.cache_info().currsize == 1
        assert impl._compile_scores.is_cached(torch.bfloat16, 64, 128, True, 1, False, True, False)
        for compiler in compilers:
            assert compiler.cache_info().hits == 3
            compiler.cache_clear()
        actual = lightning_indexer(q, k, w, 16, causal=True, impl="fused")
        assert_indexer_selection(actual, q, k, w, 16, True)
        for compiler in compilers:
            assert compiler.cache_info().hits == 1
            assert compiler.cache_info().misses == 0
            assert compiler.cache_info().currsize == 1
    finally:
        for compiler in compilers:
            compiler.cache_clear()


@pytest.mark.parametrize("strided", [False, True])
@pytest.mark.parametrize("heads,dim", [(64, 128), (66, 96)])
@pytest.mark.usefixtures("fresh_compile_cache")
def test_cute_dynamic_fullgraph(strided, heads, dim):
    """Reuse a symbolic public graph across sequence lengths and independent input strides."""
    counter = CompileCounterWithBackend("inductor")
    compiled = torch.compile(lightning_indexer, fullgraph=True, dynamic=True, backend=counter)
    for tokens in (65, 129):
        q, k, w = make_indexer_test_inputs(tokens, heads, dim, torch.bfloat16)
        if strided:
            q = q.transpose(1, 2).contiguous().transpose(1, 2)
            k = k.transpose(0, 1).contiguous().transpose(0, 1)
            w = w.transpose(1, 2).contiguous().transpose(1, 2)
        actual = compiled(q, k, w, 16, causal=True, impl="fused")
        expected = lightning_indexer(q, k, w, 16, causal=True, impl="fused")
        assert_indexer_selection(expected, q, k, w, 16, True)
        assert_indexer_selection(actual, q, k, w, 16, True)
    assert counter.frame_count == 1


@pytest.mark.parametrize("heads,dim", [(64, 128), (66, 96)], ids=["packed_heads", "generic"])
@pytest.mark.parametrize("packed", [False, True], ids=["dense", "varlen"])
def test_cute_score_compiles_once_across_shapes(heads, dim, packed):
    """One score kernel per static tuple serves every batch, token, pair and candidate count."""
    from attn_gym.sparse.indexer.impl import cute as impl

    impl._compile_scores.cache_clear()
    # T = 1, multiples of 16, odd T, and both sides of the 512-pair slab edge at T = 1024.
    shapes = ((1, 1), (2, 16), (3, 17), (2, 32), (1, 1023), (1, 1024), (1, 1025))
    try:
        for batch, tokens in shapes:
            batch = 1 if packed else batch
            q, k, w = make_indexer_test_inputs(tokens, heads, dim, torch.bfloat16, batch=batch)
            kwargs = {}
            if packed:
                offsets = torch.tensor([0, tokens // 3, tokens], device="cuda").int()
                kwargs = {"cu_seqlens": offsets, "cu_seqlens_k": offsets}
            actual = lightning_indexer(q, k, w, 16, causal=True, impl="fused", **kwargs)
            assert actual.shape == (batch, tokens, 16)
            if not packed:
                assert_indexer_selection(actual, q, k, w, 16, True)
        info = impl._compile_scores.cache_info()
        assert info.currsize == 1
        expected_calls = len(shapes) if packed else sum(tokens > 16 for _, tokens in shapes)
        assert info.hits + info.misses == expected_calls
    finally:
        impl._compile_scores.cache_clear()


@pytest.mark.parametrize("heads,dim,packed", [(64, 128, False), (32, 128, True), (66, 96, False), (130, 96, True)])
def test_cute_score_kernels_verify_tma(monkeypatch, tmp_path, heads, dim, packed):
    """Tracing verifies every TMA ring's copies against its armed bytes and completion scope,
    and every thread signal follows the completion of the thread's TMEM loads and stores."""
    from attn_gym.sparse.indexer.impl import cute as impl
    from attn_gym.warpdrive.cache.target import compile_target_scope, detect_compile_target
    from attn_gym.warpdrive.ptx_check import capture_ptx, check_tmem_handoffs, read_ptx

    entries = []
    compile_tvm_ffi = impl.compile_tvm_ffi

    def compile_and_keep(entry, *args, **kwargs):
        entries.append(entry)
        return compile_tvm_ffi(entry, *args, **kwargs)

    monkeypatch.setattr(impl, "compile_tvm_ffi", compile_and_keep)
    with compile_target_scope(detect_compile_target()), capture_ptx(tmp_path) as out:
        impl._compile_scores.__wrapped__(torch.bfloat16, heads, dim, True, 1, False, True, packed)
    (path,) = out.glob("*.ptx")
    findings = check_tmem_handoffs(read_ptx(path))
    assert not findings, "\n".join(f.describe() for f in findings)
    (entry,) = entries
    op = getattr(entry, "__self__", entry)
    tma = [c.tma for c in op.checks().channels.values() if c.tma is not None]
    rings = 2 if heads in (32, 64) and dim == 128 else 1  # q and k, or the combined ab
    assert tma == ["verified"] * rings, op.describe()


@pytest.mark.parametrize("heads", [2, 16, 20, 48])
@pytest.mark.parametrize("causal", [False, True], ids=["noncausal", "causal"])
def test_cute_generic_scores_match_zero_padded_head_tile(heads, causal):
    """Fewer than 64 heads score bitwise like the same heads padded to a full 64-head tile with
    zero queries and weights, also when K holds inf and NaN (whose padded logits are NaN) and
    when every weighted logit underflows to -0 (which the padded heads' +0 additions clear)."""
    import cutlass

    from attn_gym.sparse.indexer.impl import cute as impl

    batch, tokens, dim = 2, 300, 64
    gen = torch.Generator(device="cuda").manual_seed(5)
    q = torch.randn(batch, tokens, heads, dim, device="cuda", generator=gen).bfloat16()
    k = torch.randn(batch, tokens, dim, device="cuda", generator=gen).bfloat16()
    w = torch.randn(batch, tokens, heads, device="cuda", generator=gen).bfloat16()
    k[0, 7, 3], k[1, 200, 0] = float("inf"), float("nan")
    # Logits 64 * 2**-80 against weight -2**-80: each product, -2**-154, underflows to -0.
    k[1, :64], q[1, 50], w[1, 50] = 2.0**-40, 2.0**-40, -(2.0**-80)
    padded = [torch.zeros(*x.shape[:2], 64, *x.shape[3:], dtype=x.dtype, device="cuda") for x in (q, w)]
    padded[0][:, :, :heads], padded[1][:, :, :heads] = q, w
    scale = cutlass.Float32(1.0 / math.sqrt(heads * dim))
    scores = []
    for h, (qq, ww) in ((heads, (q, w)), (64, padded)):
        out = torch.zeros(batch * tokens // 2, 2, tokens, device="cuda")
        compiled = impl._compile_scores(torch.bfloat16, h, dim, causal, 1, False, True, False)
        compiled(qq, k, ww, out, cutlass.Int32(0), scale, None)
        scores.append(out)
    assert scores[0].isnan().any() and scores[0].isfinite().any()
    underflow = scores[1][(tokens + 50) // 2, 0, :51]
    assert torch.equal(underflow.view(torch.int32), torch.zeros_like(underflow).view(torch.int32))
    assert torch.equal(scores[0].view(torch.int32), scores[1].view(torch.int32))
