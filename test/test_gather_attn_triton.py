"""
To check reference bf16 vs triton bf16 diffs, run:
python -m pytest test/test_gather_attn_triton.py::test_precision_vs_fp64 -v -s

Inputs are generated in the target dtype first, then promoted to FP64 via .double()
so that eager, Triton, and FP64 all see the same quantized values. This isolates
arithmetic error from input-quantization noise.
"""

import math

import pytest
import torch

from attn_gym.sparse.gather_attn import AuxRequest, Impl, gather_attn
from attn_gym.testing.gather_attn import (
    assert_matches_low_precision_eager,
    assert_sink_gradient_fp32,
)
from attn_gym.testing.kda import assert_relative_rms_within

ATOL_FWD = 1e-2
RTOL_FWD = 1e-2
ATOL_BWD = 1e-2
RTOL_BWD = 1e-2

pytestmark = pytest.mark.usefixtures("gather_attn_single_config")


def _skip_no_cuda():
    if not torch.cuda.is_available():
        pytest.skip("CUDA required for triton backend")


def _forward_and_grads(inputs: dict, grad_output: torch.Tensor, **options) -> tuple[torch.Tensor, ...]:
    out = gather_attn(**inputs, **options)
    leaves = tuple(inputs[name] for name in ("query", "local_kv", "sparse_kv", "attention_sink"))
    return out.detach(), *torch.autograd.grad(out, leaves, grad_output.to(out.dtype))


def _assert_backward_matches_reference(inputs: dict, *, grad_seed: int, scale: float | None = None) -> None:
    query = inputs["query"]
    generator = torch.Generator(device=query.device).manual_seed(grad_seed)
    grad = torch.randn(query.shape, device=query.device, dtype=query.dtype, generator=generator)
    expected = _forward_and_grads(inputs, grad, scale=scale, impl=Impl.REFERENCE)
    actual = _forward_and_grads(inputs, grad, scale=scale, kernel_options={"backend": "triton"})
    for name, got, ref in zip(("output", "dQ", "dLocalKV", "dSparseKV", "dSink"), actual, expected, strict=True):
        torch.testing.assert_close(got, ref, atol=ATOL_BWD, rtol=RTOL_BWD)
        # Express the 1e-2 relative RMS limit in epsilons so zero references are checked exactly.
        assert_relative_rms_within(
            got, ref, name, source_dtype=got.dtype, max_eps=RTOL_BWD / torch.finfo(got.dtype).eps
        )


def _make_inputs(
    batch: int = 2,
    heads: int = 4,
    seq_len: int = 32,
    head_dim: int = 64,
    sparse_seq_len: int = 16,
    num_topk: int = 3,
    sliding_window_size: int = 8,
    share_kv: bool = True,
    cu_seqlens: torch.Tensor | None = None,
    cu_seqlens_k: torch.Tensor | None = None,
    dtype: torch.dtype = torch.float32,
    requires_grad: bool = False,
    seed: int = 42,
):
    device = torch.device("cuda")
    generator = torch.Generator(device=device).manual_seed(seed)
    kv_heads = 1 if share_kv else heads

    def randn(*shape):
        return torch.randn(*shape, device=device, dtype=dtype, generator=generator, requires_grad=requires_grad)

    query = randn(batch, heads, seq_len, head_dim)
    local_kv = randn(batch, kv_heads, seq_len, head_dim)
    sparse_kv = randn(batch, kv_heads, sparse_seq_len, head_dim)

    if num_topk > 0:
        scores = torch.randn(batch, seq_len, sparse_seq_len, device=device, generator=generator)
        _, kv_indices = torch.topk(scores, k=min(num_topk, sparse_seq_len), dim=-1)
    else:
        kv_indices = torch.zeros(batch, seq_len, 0, dtype=torch.long, device=device)

    attention_sink = torch.randn(heads, device=device, dtype=dtype, generator=generator, requires_grad=requires_grad)

    if cu_seqlens is not None:
        for doc in range(cu_seqlens.numel() - 1):
            start, end = cu_seqlens[doc : doc + 2].tolist()
            pool_length = int(cu_seqlens_k[doc + 1] - cu_seqlens_k[doc])
            scores = torch.randn(1, end - start, pool_length, device=device, generator=generator)
            kv_indices[:, start:end] = scores.topk(num_topk, dim=-1).indices
        cu_seqlens = cu_seqlens.to(device)
        cu_seqlens_k = cu_seqlens_k.to(device)

    return {
        "query": query,
        "local_kv": local_kv,
        "sparse_kv": sparse_kv,
        "kv_indices": kv_indices,
        "attention_sink": attention_sink,
        "cu_seqlens": cu_seqlens,
        "cu_seqlens_k": cu_seqlens_k,
        "sliding_window_size": sliding_window_size,
    }


@pytest.mark.parametrize(
    "share_kv,num_topk,head_dim,scale",
    [(shared, topk, dim, None) for shared in (False, True) for topk in (0, 1, 4) for dim in (32, 64, 128)]
    + [(False, 1, 32, 0.125), (True, 4, 128, 0.25)],
)
def test_triton_forward_matches_reference(share_kv, num_topk, head_dim, scale):
    """Triton forward matches the eager reference implementation."""
    _skip_no_cuda()
    inputs = _make_inputs(share_kv=share_kv, num_topk=num_topk, head_dim=head_dim, dtype=torch.float32)

    with torch.inference_mode():
        expected = gather_attn(**inputs, impl=Impl.REFERENCE, scale=scale)
        actual = gather_attn(**inputs, kernel_options={"backend": "triton"}, scale=scale)

    torch.testing.assert_close(actual, expected, atol=ATOL_FWD, rtol=RTOL_FWD)


@pytest.mark.parametrize("share_kv", [False, True])
@pytest.mark.parametrize("num_topk", [0, 2])
def test_triton_forward_with_cu_seqlens(share_kv, num_topk):
    """Triton forward with packed offsets matches the eager reference."""
    _skip_no_cuda()
    seq_len = 32
    cu_seqlens = torch.tensor([0, seq_len // 2, seq_len], dtype=torch.int32)
    cu_seqlens_k = torch.tensor([0, 8, 16], dtype=torch.int32)

    inputs = _make_inputs(
        batch=1,
        share_kv=share_kv,
        num_topk=num_topk,
        seq_len=seq_len,
        cu_seqlens=cu_seqlens,
        cu_seqlens_k=cu_seqlens_k,
    )

    with torch.inference_mode():
        expected = gather_attn(**inputs, impl=Impl.REFERENCE)
        actual = gather_attn(**inputs, kernel_options={"backend": "triton"})

    torch.testing.assert_close(actual, expected, atol=ATOL_FWD, rtol=RTOL_FWD)


@pytest.mark.parametrize(
    "share_kv,num_topk,sliding_window_size,scale",
    [(shared, topk, window, None) for shared in (False, True) for topk in (0, 1, 2, 3) for window in (0, 8)]
    + [(shared, 2, 0, 0.125) for shared in (False, True)]
    + [(shared, 3, 8, 0.25) for shared in (False, True)],
)
def test_triton_backward(share_kv, num_topk, sliding_window_size, scale):
    """Triton backward produces correct gradients for all differentiable inputs."""
    _skip_no_cuda()

    inputs = _make_inputs(
        share_kv=share_kv,
        num_topk=num_topk,
        sliding_window_size=sliding_window_size,
        requires_grad=True,
    )
    _assert_backward_matches_reference(inputs, scale=scale, grad_seed=7777)


@pytest.mark.parametrize("num_topk", [0, 2])
def test_triton_backward_with_cu_seqlens(num_topk):
    """Triton backward with packed offsets matches the reference."""
    _skip_no_cuda()
    seq_len = 32
    cu_seqlens = torch.tensor([0, seq_len // 2, seq_len], dtype=torch.int32)
    cu_seqlens_k = torch.tensor([0, 8, 16], dtype=torch.int32)

    inputs = _make_inputs(
        batch=1,
        num_topk=num_topk,
        seq_len=seq_len,
        cu_seqlens=cu_seqlens,
        cu_seqlens_k=cu_seqlens_k,
        requires_grad=True,
        seed=999,
    )
    _assert_backward_matches_reference(inputs, grad_seed=4444)


@pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA required for triton")
@pytest.mark.parametrize("sliding_window_size", [0, 4])
def test_empty_sliding_window(sliding_window_size):
    """Repeated indices should produce identical results in eager and triton."""
    device = torch.device("cuda")
    dtype = torch.float32
    b, h, s, d = 1, 2, 8, 16
    sparse_seq_len = 6

    torch.manual_seed(0)
    query = torch.randn(b, h, s, d, device=device, dtype=dtype)
    local_kv = torch.randn(b, h, s, d, device=device, dtype=dtype)
    sparse_kv = torch.randn(b, h, sparse_seq_len, d, device=device, dtype=dtype)
    sink = torch.randn(h, device=device, dtype=dtype)

    # All slots repeat position 2
    kv_indices = torch.full((b, s, 1), 2, dtype=torch.long, device=device)

    out_eager = gather_attn(
        query,
        local_kv,
        sparse_kv,
        kv_indices,
        sink,
        sliding_window_size=sliding_window_size,
        impl=Impl.REFERENCE,
    )
    out_triton = gather_attn(
        query,
        local_kv,
        sparse_kv,
        kv_indices,
        sink,
        sliding_window_size=sliding_window_size,
        kernel_options={"backend": "triton"},
    )

    torch.testing.assert_close(out_eager, out_triton, atol=1e-4, rtol=1e-4)


@pytest.mark.parametrize("dtype", [torch.float16, torch.bfloat16])
def test_triton_forward_half_precision(dtype):
    """Triton works with half-precision types."""
    _skip_no_cuda()
    inputs = _make_inputs(dtype=dtype, num_topk=2)

    with torch.inference_mode():
        expected = gather_attn(**inputs, impl=Impl.REFERENCE)
        actual = gather_attn(**inputs, kernel_options={"backend": "triton"})

    # Wider tolerance for half precision
    torch.testing.assert_close(actual, expected, atol=5e-2, rtol=5e-2)


def test_triton_rejects_unlaunchable_head_count():
    from torch._subclasses.fake_tensor import FakeTensorMode

    with FakeTensorMode():
        query = torch.empty(1, 65536, 1, 16, device="cuda", dtype=torch.float16)
        kv = torch.empty_like(query[:, :1])
        ids = torch.zeros(1, 1, 1, device="cuda", dtype=torch.int32)
        with pytest.raises(ValueError, match="at most 65535 query heads"):
            gather_attn(query, None, kv, ids, sliding_window_size=0, kernel_options={"backend": "triton"})


@pytest.mark.parametrize("local", [False, True])
def test_triton_sink_preserves_fp16_score_gradients(local):
    _skip_no_cuda()
    # The last query scores both signed keys at zero. Their values cancel exactly, so
    # dS is +/-8P and underflows FP16, but dS*K and dS*Q are representable.
    q = torch.zeros(1, 1, 2, 16, device="cuda", dtype=torch.float16)
    q[0, 0, 1, 0] = 8
    kv = torch.zeros_like(q)
    kv[0, 0, :, 1] = torch.tensor([8, -8], device=q.device, dtype=q.dtype)
    q.requires_grad_()
    kv.requires_grad_()
    ids = torch.tensor([[[-1, -1], [0, 1]]], device=q.device, dtype=torch.int32)
    sink = torch.tensor([20.0], device=q.device, requires_grad=True)
    out = gather_attn(
        q,
        kv if local else None,
        kv,
        ids[..., :0] if local else ids,
        sink,
        sliding_window_size=2 if local else 0,
        scale=1,
        kernel_options={"backend": "triton", "autotune": False},
    )
    grad = torch.zeros_like(out)
    grad[0, 0, 1, 1] = 1
    dq, dkv, dsink = torch.autograd.grad(out, (q, kv, sink), grad)
    p = 1 / (math.exp(20) + 2)
    expected_dq = torch.zeros_like(q)
    expected_dq[0, 0, 1, 1] = 128 * p
    expected_dkv = torch.zeros_like(kv)
    expected_dkv[0, 0, :, 0] = torch.tensor([64 * p, -64 * p], device=q.device, dtype=q.dtype)
    assert torch.equal(dq, expected_dq)
    assert torch.equal(dkv, expected_dkv)
    assert torch.count_nonzero(dsink) == 0


@pytest.mark.parametrize("local", [False, True])
def test_triton_shared_fp16_kv_rounds_after_heads(local):
    _skip_no_cuda()
    q = torch.zeros(1, 2, 1, 16, device="cuda", dtype=torch.float16)
    kv = torch.zeros_like(q[:, :1], requires_grad=True)
    ids = torch.zeros(1, 1, 0 if local else 1, device=q.device, dtype=torch.int32)
    sink = torch.full((2,), 20.0, device=q.device)
    out = gather_attn(
        q,
        kv if local else None,
        kv,
        ids,
        sink,
        sliding_window_size=int(local),
        kernel_options={"backend": "triton", "autotune": False},
    )
    (dkv,) = torch.autograd.grad(out, kv, torch.full_like(out, 12))
    # Each head's 12P rounds to zero. Their sum rounds to the smallest FP16 subnormal.
    assert torch.equal(dkv, torch.full_like(kv, 24 / (math.exp(20) + 1)))


def test_triton_larger_sequence():
    """Triton handles larger sequence lengths correctly."""
    _skip_no_cuda()
    inputs = _make_inputs(
        batch=1,
        heads=2,
        seq_len=256,
        head_dim=64,
        sparse_seq_len=64,
        num_topk=4,
        sliding_window_size=32,
    )

    with torch.inference_mode():
        expected = gather_attn(**inputs, impl=Impl.REFERENCE)
        actual = gather_attn(**inputs, kernel_options={"backend": "triton"})

    torch.testing.assert_close(actual, expected, atol=ATOL_FWD, rtol=RTOL_FWD)


@pytest.mark.parametrize(
    "scale,dtype,num_topk,share_kv",
    [
        (None, dtype, topk, shared)
        for dtype in (torch.bfloat16, torch.float32, torch.float16)
        for topk in (0, 2, 4)
        for shared in (False, True)
    ]
    + [
        pytest.param(0.25, torch.bfloat16, 2, False, id="0.25-dtype0-2-False"),
        (0.25, torch.float32, 4, True),
        (0.25, torch.float16, 0, False),
        (0.025, torch.bfloat16, 4, True),
        (0.025, torch.float32, 0, False),
        (0.025, torch.float16, 2, True),
    ],
)
def test_precision_vs_fp64(share_kv, num_topk, dtype, scale):
    """Report max forward/backward diffs between a lower-precision dtype and fp64.

    This characterizes the numerical error introduced by the given precision so that
    tolerance thresholds for kernel tests can be set with confidence.

    Inputs are generated in the low-precision dtype first, then promoted to FP64 via
    .double(). This ensures eager, Triton, and FP64 all see the same quantized values
    so that the FP64 baseline isolates arithmetic error without input-quantization noise.
    """
    _skip_no_cuda()
    batch, heads, seq_len, head_dim = 2, 4, 32, 64
    sparse_seq_len = 16
    sliding_window_size = 8
    kv_heads = 1 if share_kv else heads
    seed = 77
    device = torch.device("cuda")
    dtype_name = str(dtype).removeprefix("torch.")

    # Draw the selection scores in the source dtype too: the BF16 sink regression uses this seed.
    gen = torch.Generator(device=device).manual_seed(seed)

    def randn_lp(*shape):
        return torch.randn(*shape, dtype=dtype, device=device, generator=gen)

    quantized = {
        "query": randn_lp(batch, heads, seq_len, head_dim),
        "local_kv": randn_lp(batch, kv_heads, seq_len, head_dim),
        "sparse_kv": randn_lp(batch, kv_heads, sparse_seq_len, head_dim),
    }
    scores = randn_lp(batch, seq_len, sparse_seq_len)
    indices = scores.topk(num_topk, dim=-1).indices
    quantized["attention_sink"] = randn_lp(heads)
    grad_gen = torch.Generator(device=device).manual_seed(1234)
    grad = torch.randn(quantized["query"].shape, dtype=dtype, device=device, generator=grad_gen)

    def run(compute_dtype, **options):
        inputs = {name: x.detach().to(compute_dtype).requires_grad_() for name, x in quantized.items()}
        return _forward_and_grads(
            inputs,
            grad,
            kv_indices=indices,
            sliding_window_size=sliding_window_size,
            scale=scale,
            **options,
        )

    high = run(torch.float64, impl=Impl.REFERENCE)
    low = run(dtype, impl=Impl.REFERENCE)
    actual = run(dtype, kernel_options={"backend": "triton"})

    # Report every component, even if an early assertion fails (visible with pytest -s).
    names = ("output", "dQ", "dLocalKV", "dSparseKV", "dSink")
    errors = torch.stack(
        [
            torch.stack([(value - ref).abs().max() for value, ref in zip(results, high, strict=True)])
            for results in (low, actual)
        ]
    ).tolist()
    print(f"\n[{dtype_name}, share_kv={share_kv}, topk={num_topk}] max errors against FP64")
    for name, eager_error, triton_error in zip(names, *errors, strict=True):
        ratio = triton_error / eager_error if eager_error else (float("inf") if triton_error else 1.0)
        print(f"{name}: eager={eager_error:.4e}, triton={triton_error:.4e}, triton/eager={ratio:.2f}x")

    # The reduction dimension for QK is head_dim; for the softmax/PV step it is
    # sliding_window_size + num_topk (local window tokens + selected sparse tokens).
    keys = sliding_window_size + num_topk
    forward = (head_dim, keys, keys)
    reductions = (
        forward,
        # dQ reduces over head_dim, the selected and local keys, and batch.
        forward + (head_dim, keys, batch),
        # dLocalKV charges head_dim, two window reductions (probs @ grad, grad @ query), and batch.
        forward + (head_dim, sliding_window_size, sliding_window_size, batch),
        forward + (num_topk, batch),
        forward + (head_dim, seq_len, batch),  # delta and the sum over query positions
    )
    for name, value, low_ref, high_ref, sizes in zip(names, actual, low, high, reductions, strict=True):
        assert_matches_low_precision_eager(
            value,
            low_ref,
            high_ref,
            sizes,
            max_output_roundings=len(sizes),
            # See NOTE [Sink Gradient Delta Rounding] in attn_gym/testing/gather_attn.py.
            quantized_intermediates=2 if name == "dSink" else 0,
        )


@pytest.mark.parametrize(
    "heads,head_dim,share_kv",
    [(4, 63, False), (4, 64, False), (16, 64, True)],
    ids=["portable", "tma", "shared"],
)
def test_triton_fp32_row_reductions(heads, head_dim, share_kv):
    """Sparse logits and sink delta retain FP32 arithmetic for BF16 inputs."""
    _skip_no_cuda()
    if share_kv and torch.cuda.get_device_capability()[0] < 8:
        pytest.skip("Ampere or newer required for the shared-KV schedule")
    inputs = _make_inputs(
        heads=heads,
        head_dim=head_dim,
        share_kv=share_kv,
        num_topk=2,
        dtype=torch.bfloat16,
        requires_grad=True,
        seed=77,
    )
    # An FP32 sink exposes delta error without a final BF16 gradient cast hiding it.
    inputs["attention_sink"] = inputs["attention_sink"].detach().float().requires_grad_()
    reference_inputs = {
        name: value.detach().double() if isinstance(value, torch.Tensor) and value.is_floating_point() else value
        for name, value in inputs.items()
    }
    _, reference_aux = gather_attn(**reference_inputs, impl=Impl.REFERENCE, scale=0.25, return_aux=AuxRequest(lse=True))
    output, aux = gather_attn(
        **inputs, kernel_options={"backend": "triton"}, scale=0.25, return_aux=AuxRequest(lse=True)
    )
    # FP32 dot/reduction/exp/log error, with no BF16 intermediate in the LSE path.
    fp32_eps = torch.finfo(torch.float32).eps
    torch.testing.assert_close(aux.lse.double(), reference_aux.lse, atol=16 * fp32_eps, rtol=16 * fp32_eps)
    generator = torch.Generator(device="cuda").manual_seed(1234)
    grad_output = torch.randn(output.shape, dtype=output.dtype, device=output.device, generator=generator)
    output.backward(grad_output)
    assert_sink_gradient_fp32(inputs["attention_sink"], aux.lse, output, grad_output, inputs["attention_sink"].grad)


@pytest.mark.parametrize("batch_invariant", [False, True])
def test_triton_gather_large_batch(batch_invariant):
    _skip_no_cuda()
    batch = 65536
    query = torch.zeros(batch, 1, 1, 16, device="cuda", dtype=torch.float16)
    kv = torch.ones_like(query, requires_grad=True)
    indices = torch.zeros(batch, 1, 1, device="cuda", dtype=torch.int32)
    sink = query.new_zeros(1, requires_grad=True)
    actual, aux = gather_attn(
        query,
        None,
        kv,
        indices,
        sink,
        sliding_window_size=0,
        kernel_options={
            "backend": "triton",
            "autotune": False,
            "batch_invariant": batch_invariant,
        },
        return_aux=AuxRequest(lse=True),
    )
    assert torch.equal(actual, 0.5 * kv)
    # Batch slabs concatenate into the same contiguous LSE as one launch: one zero logit and a zero sink.
    assert aux.lse.shape == (batch, 1, 1) and aux.lse.is_contiguous()
    torch.testing.assert_close(aux.lse, torch.full_like(aux.lse, math.log(2)))
    if batch_invariant:
        with pytest.raises(RuntimeError, match="gather_attn backward.*batch_invariant"):
            actual.sum().backward()
        return
    # dSink = -0.25 * sum_d(dO) per row: the two slab partials (-65535, +65536)
    # overflow FP16 individually but cancel to exactly one.
    grad = torch.full_like(actual, 0.25)
    grad[-1].fill_(-16384)
    dkv, dsink = torch.autograd.grad(actual, (kv, sink), grad)
    assert torch.equal(dkv, 0.5 * grad)
    assert dsink.item() == 1


@pytest.mark.parametrize("pool", ["sparse", "local", "strided-local"])
def test_triton_dominant_sink_preserves_fp16_gradient(pool):
    _skip_no_cuda()
    local = pool != "sparse"
    query = torch.zeros(1, 1, 1, 16, device="cuda", dtype=torch.float16, requires_grad=True)
    stride = 2 if pool == "strided-local" else 1
    kv = query.new_zeros(1, 1, 1, 16 * stride)[..., ::stride].requires_grad_()
    ids = torch.zeros(1, 1, 0 if local else 1, device=query.device, dtype=torch.int32)
    sink = torch.tensor([20.0], device=query.device, requires_grad=True)
    actual = gather_attn(
        query,
        kv if local else None,
        kv,
        ids,
        sink,
        sliding_window_size=int(local),
        kernel_options={"backend": "triton", "autotune": False},
    )
    dq, dkv, dsink = torch.autograd.grad(actual, (query, kv, sink), torch.full_like(actual, 65504))
    # The key probability underflows FP16, but its product with dO is representable.
    expected = (65504 * torch.sigmoid(-sink.detach().double())).half()
    assert torch.equal(dkv, expected.expand_as(dkv))
    assert torch.count_nonzero(dq) == 0
    assert torch.count_nonzero(dsink) == 0


@pytest.mark.parametrize("same_pool", [True, False], ids=["one-leaf", "distinct-leaves"])
def test_triton_fp16_same_pool_combines_local_and_sparse_gradients(same_pool):
    _skip_no_cuda()
    query = torch.zeros(1, 1, 5, 16, device="cuda", dtype=torch.float16)
    kv = torch.zeros_like(query, requires_grad=True)
    local = kv if same_pool else kv.detach().requires_grad_()
    indices = torch.full((1, 5, 2), -1, device=query.device, dtype=torch.int32)
    indices[:, 2:] = 0
    out = gather_attn(
        query,
        local,
        kv,
        indices,
        sliding_window_size=2,
        kernel_options={"backend": "triton", "autotune": False},
    )
    grad = torch.full_like(out, 65504)
    grad[:, :, 2:] *= -1
    # Row 0 gets +65504 * (1 + 1/2) locally and -65504 * (3 * 2/4) sparsely.
    if same_pool:
        (dkv,) = torch.autograd.grad(out, kv, grad)
        expected = kv.new_tensor([0, 16376, -32752, -32752, -16376]).view(1, 1, 5, 1)
        torch.testing.assert_close(dkv, expected.expand_as(dkv), rtol=0, atol=0)
    else:
        dl, ds = torch.autograd.grad(out, (local, kv), grad)
        assert dl[:, :, 0].isposinf().all() and ds[:, :, 0].isneginf().all()


@pytest.mark.parametrize(
    "heads,kv_heads,dim,tokens,width",
    [(128, 1, 512, 1, 131072), (256, 2, 64, 1, 65536), (16, 1, 16, 65537, 1)],
    ids=["wide-shared", "wide-grouped", "long-query"],
)
def test_triton_atomic_sparse_gradient_large_grid(heads, kv_heads, dim, tokens, width):
    _skip_no_cuda()
    major = torch.cuda.get_device_capability()[0]
    if major < 8 or (kv_heads != 1 and major != 10):
        pytest.skip("requires the shared or SM100-family grouped BF16 backward")
    query = torch.zeros(1, heads, tokens, dim, device="cuda", dtype=torch.bfloat16)
    kv = query.new_ones(1, kv_heads, 1, dim, requires_grad=True)
    indices = torch.full((1, tokens, width), -1, device=query.device, dtype=torch.int32)
    indices[:, -1, -1] = 0
    out = gather_attn(
        query,
        None,
        kv,
        indices,
        sliding_window_size=0,
        kernel_options={"backend": "triton", "autotune": False},
    )
    (dkv,) = torch.autograd.grad(out, kv, torch.ones_like(out))
    # Only the last query's last selection tile contains a key. Each head owes it one.
    torch.testing.assert_close(dkv, torch.full_like(kv, heads // kv_heads), rtol=0, atol=0)


def test_triton_deterministic_sink_gradient():
    """Deterministic mode gives bitwise-repeatable sink gradients for non-512 head dims.

    Batch 2 with several query blocks per head reliably exposed the old cross-block
    atomic_add sink reduction within five repeats.
    """
    _skip_no_cuda()
    inputs = _make_inputs(
        batch=2,
        heads=4,
        seq_len=256,
        head_dim=64,
        share_kv=False,
        dtype=torch.bfloat16,
        requires_grad=True,
        seed=5,
    )
    inputs["attention_sink"] = inputs["attention_sink"].detach().float().requires_grad_()
    differentiable = [inputs[name] for name in ("query", "local_kv", "sparse_kv", "attention_sink")]
    grad_output = torch.randn_like(inputs["query"])
    was_enabled = torch.are_deterministic_algorithms_enabled()
    was_warn_only = torch.is_deterministic_algorithms_warn_only_enabled()
    torch.use_deterministic_algorithms(True)
    try:
        grads = []
        for _ in range(5):
            output = gather_attn(**inputs, kernel_options={"backend": "triton"})
            grads.append(torch.autograd.grad(output, differentiable, grad_output))
    finally:
        torch.use_deterministic_algorithms(was_enabled, warn_only=was_warn_only)

    for repeated in grads[1:]:
        for actual, first in zip(repeated, grads[0], strict=True):
            torch.testing.assert_close(actual, first, atol=0, rtol=0)


def test_triton_reduce_overhead_without_sink_matches_eager():
    """Sink-less calls under CUDA-graph trees replay eager's outputs."""
    _skip_no_cuda()
    inputs = _make_inputs(dtype=torch.bfloat16)
    inputs["attention_sink"] = None
    options = {"backend": "triton"}
    with torch.inference_mode():
        expected = gather_attn(**inputs, kernel_options=options)
    compiled = torch.compile(gather_attn, fullgraph=True, mode="reduce-overhead")
    for _ in range(3):
        torch.compiler.cudagraph_mark_step_begin()
        with torch.inference_mode():
            actual = compiled(**inputs, kernel_options=options).clone()
        torch.testing.assert_close(actual, expected, atol=0, rtol=0)


def test_triton_eager_without_sink_replays_under_manual_cuda_graph_capture():
    """Eager sink-less calls skip the dispatcher and allocate nothing for the sink, so a manually
    captured graph replays them exactly, on fresh inputs too."""
    _skip_no_cuda()
    inputs = _make_inputs(dtype=torch.bfloat16)
    inputs["attention_sink"] = None
    options = {"backend": "triton", "autotune": False}
    with torch.inference_mode():
        expected = gather_attn(**inputs, kernel_options=options)
        stream = torch.cuda.Stream()
        stream.wait_stream(torch.cuda.current_stream())
        with torch.cuda.stream(stream):
            gather_attn(**inputs, kernel_options=options)
        torch.cuda.current_stream().wait_stream(stream)
        graph = torch.cuda.CUDAGraph()
        with torch.cuda.graph(graph):
            captured = gather_attn(**inputs, kernel_options=options)
        graph.replay()
        torch.testing.assert_close(captured, expected, atol=0, rtol=0)
        inputs["query"].copy_(inputs["query"].flip(2))
        expected = gather_attn(**inputs, kernel_options=options)
        graph.replay()
        torch.testing.assert_close(captured, expected, atol=0, rtol=0)


def test_triton_default_device_calls_dispatch_like_direct_calls():
    """``torch.set_default_device`` installs a torch-function mode, so calls under it dispatch the
    operator instead of running it directly; sink-less outputs, LSE and gradients still match."""
    _skip_no_cuda()
    from attn_gym._backends.dispatch import runs_eagerly

    def run():
        inputs = _make_inputs(dtype=torch.bfloat16)
        inputs["attention_sink"] = None
        query = inputs["query"].requires_grad_()
        output, aux = gather_attn(**inputs, kernel_options={"backend": "triton"}, return_aux=AuxRequest(lse=True))
        (grad_query,) = torch.autograd.grad(output, query, torch.ones_like(output))
        return output, aux.lse, grad_query

    expected = run()
    assert runs_eagerly()
    torch.set_default_device("cuda")
    try:
        assert not runs_eagerly()
        actual = run()
    finally:
        # Restoring "cpu" would leave a device mode installed; None removes it.
        torch.set_default_device(None)
    assert runs_eagerly()
    for got, want in zip(actual, expected, strict=True):
        torch.testing.assert_close(got, want, atol=0, rtol=0)
