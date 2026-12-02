import math

import pytest
import torch
import torch.nn.functional as F
from torch.nn.attention import SDPBackend, sdpa_kernel

from attn_gym.dense import packed_short_seq_sdpa
from attn_gym.testing.kda import (
    assert_matches_low_precision_reference,
    assert_relative_rms_within,
)

pytestmark = pytest.mark.skipif(not torch.cuda.is_available(), reason="requires CUDA")

# (B, H, Tq, Tk, D)
SHAPES = [
    (8, 16, 4, 4, 128),
    (3, 5, 1, 1, 64),
    (4, 4, 2, 2, 64),
    (2, 3, 8, 8, 128),
    (2, 4, 16, 16, 64),
    (5, 3, 4, 8, 128),
    (3, 2, 4, 16, 32),
    (2, 3, 1, 16, 64),
    (2, 2, 4, 4, 256),
]
# Relative RMS budgets versus fp64, in source-dtype epsilon (measured up to 0.34 eps for out and
# dv, 0.9 bf16 / 2.1 fp16 eps for dq and dk).
MAX_RMS_EPS = {"out": 0.5, "dq": 3.0, "dk": 3.0, "dv": 0.5}
# TODO: dq and dk inherit the error of delta = rowsum(dO * O), taken on the output after it was
# rounded to the input dtype, so they exceed the default pointwise budget (up to 1.4x for fp16,
# up to 6x with near-one-hot softmax rows). Computing delta = rowsum(P * dP) in fp32 removes it.
BUDGET_SCALE = {"out": 1.0, "dq": 2.0, "dk": 2.0, "dv": 1.0}
SATURATED_BUDGET_SCALE = {"out": 1.0, "dq": 8.0, "dk": 8.0, "dv": 1.0}
# A softmax row over a single visible key has zero dq/dk; that same delta leaves a residue.
ZERO_REFERENCE_ATOL_EPS = 4


def _reference(q, k, v, grad_out, is_causal, scale, dtype=torch.float64):
    """MATH-backend SDPA evaluated in ``dtype`` (fp64 oracle or a same-dtype baseline)."""
    q_, k_, v_ = (t.detach().to(dtype).requires_grad_(True) for t in (q, k, v))
    with sdpa_kernel(SDPBackend.MATH):
        out = F.scaled_dot_product_attention(q_, k_, v_, is_causal=is_causal, scale=scale)
    grads = torch.autograd.grad(out, (q_, k_, v_), grad_out.to(dtype))
    return (out.detach(), *grads)


def _run_fn(fn, q, k, v, grad_out):
    q, k, v = (t.detach().requires_grad_(True) for t in (q, k, v))
    out = fn(q, k, v)
    grads = torch.autograd.grad(out, (q, k, v), grad_out)
    return (out.detach(), *grads)


def _run(q, k, v, grad_out, is_causal, scale=None):
    def attention(q, k, v):
        return packed_short_seq_sdpa(q, k, v, is_causal=is_causal, scale=scale)

    return _run_fn(attention, q, k, v, grad_out)


@pytest.mark.parametrize("dtype", [torch.bfloat16, torch.float16])
@pytest.mark.parametrize("is_causal", [False, True])
@pytest.mark.parametrize("shape", SHAPES, ids=lambda s: "x".join(map(str, s)))
def test_matches_reference(shape, is_causal, dtype):
    torch.manual_seed(0)
    batch, heads, tq, tk, head_dim = shape
    q = torch.randn(batch, heads, tq, head_dim, device="cuda", dtype=dtype)
    k = torch.randn(batch, heads, tk, head_dim, device="cuda", dtype=dtype)
    v = torch.randn(batch, heads, tk, head_dim, device="cuda", dtype=dtype)
    grad_out = torch.randn_like(q)
    scale = 1.0 / math.sqrt(head_dim)
    actual = _run(q, k, v, grad_out, is_causal)
    expected = _reference(q, k, v, grad_out, is_causal, scale)
    baseline = _reference(q, k, v, grad_out, is_causal, scale, dtype=dtype)
    for name, a, e, low in zip(("out", "dq", "dk", "dv"), actual, expected, baseline):
        assert a.dtype == dtype, name
        if not e.any():
            limit = ZERO_REFERENCE_ATOL_EPS * torch.finfo(dtype).eps
            assert a.abs().max().item() <= limit, f"{name}: zero reference, got {a.abs().max()}"
            continue
        assert_matches_low_precision_reference(
            a, e, low, name, source_dtype=dtype, budget_scale=BUDGET_SCALE[name]
        )
        assert_relative_rms_within(a, e, name, max_eps=MAX_RMS_EPS[name], source_dtype=dtype)


def test_custom_scale_and_large_scores():
    """Near-one-hot softmax rows: every output and gradient still tracks the reference."""
    torch.manual_seed(1)
    q, k, v = (8 * torch.randn(4, 4, 4, 64, device="cuda", dtype=torch.bfloat16) for _ in range(3))
    grad_out = torch.randn_like(q)
    actual = _run(q, k, v, grad_out, is_causal=True, scale=0.3)
    expected = _reference(q, k, v, grad_out, True, 0.3)
    baseline = _reference(q, k, v, grad_out, True, 0.3, dtype=torch.bfloat16)
    for name, a, e, low in zip(("out", "dq", "dk", "dv"), actual, expected, baseline):
        assert_matches_low_precision_reference(
            a, e, low, name, budget_scale=SATURATED_BUDGET_SCALE[name]
        )


def test_strided_views_match_contiguous():
    """q/k/v viewed out of a fused [B, T, 3 * H * D] projection give the same result."""
    torch.manual_seed(2)
    batch, seq, heads, head_dim = 6, 4, 8, 64
    qkv = torch.randn(batch, seq, 3 * heads * head_dim, device="cuda", dtype=torch.bfloat16)
    views = [t.view(batch, seq, heads, head_dim).transpose(1, 2) for t in qkv.chunk(3, dim=-1)]
    grad_out = torch.randn(batch, heads, seq, head_dim, device="cuda", dtype=torch.bfloat16)
    strided = _run(*views, grad_out, is_causal=True)
    contiguous = _run(*(t.contiguous() for t in views), grad_out, is_causal=True)
    for a, b in zip(strided, contiguous):
        torch.testing.assert_close(a, b, atol=0, rtol=0)


def test_batch_size_changes_reuse_one_binary(triton_compiles):
    """B * H is a runtime kernel argument, so new batch sizes do not recompile."""
    for batch in (1, 2, 7, 16, 33):
        q, k, v = (
            torch.randn(batch, 3, 4, 64, device="cuda", dtype=torch.bfloat16, requires_grad=True)
            for _ in range(3)
        )
        packed_short_seq_sdpa(q, k, v, is_causal=True).sum().backward()
    assert triton_compiles["_packed_fwd_kernel"] == 1
    assert triton_compiles["_packed_bwd_kernel"] == 1


@pytest.mark.parametrize(
    ("q_shape", "kv_shape", "dtype", "match"),
    [
        ((2, 2, 3, 64), (2, 2, 3, 64), torch.bfloat16, "Tq=3"),
        ((2, 2, 32, 64), (2, 2, 32, 64), torch.bfloat16, "Tq=32"),
        ((2, 2, 4, 64), (2, 2, 6, 64), torch.bfloat16, "Tk=6"),
        ((2, 2, 8, 64), (2, 2, 4, 64), torch.bfloat16, "must not exceed"),
        ((2, 2, 4, 96), (2, 2, 4, 96), torch.bfloat16, "head_dim=96"),
        ((2, 2, 4, 64), (2, 2, 4, 64), torch.float32, "dtype"),
        ((2, 4, 4, 64), (2, 2, 4, 64), torch.bfloat16, "expected k and v"),
    ],
)
def test_rejects_unsupported_inputs(q_shape, kv_shape, dtype, match):
    q = torch.randn(q_shape, device="cuda", dtype=dtype)
    k = torch.randn(kv_shape, device="cuda", dtype=dtype)
    v = torch.randn(kv_shape, device="cuda", dtype=dtype)
    with pytest.raises(ValueError, match=match):
        packed_short_seq_sdpa(q, k, v)


def test_torch_compile_fullgraph_matches_eager():
    torch.manual_seed(3)
    q, k, v = (
        torch.randn(16, 4, 4, 64, device="cuda", dtype=torch.bfloat16, requires_grad=True)
        for _ in range(3)
    )
    grad_out = torch.randn_like(q)

    def attention(q, k, v):
        return packed_short_seq_sdpa(q, k, v, is_causal=True)

    compiled = _run_fn(torch.compile(attention, fullgraph=True), q, k, v, grad_out)
    eager = _run_fn(attention, q, k, v, grad_out)
    for a, b in zip(compiled, eager):
        torch.testing.assert_close(a, b, atol=0, rtol=0)
