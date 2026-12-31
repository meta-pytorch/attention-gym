"""
Tests for the native warpdrive CuTe DSL (SM100 family) backend of gather attention.

Validates forward and backward precision against an FP64 eager baseline.
CuTe constraints: head_dim=512, 1 <= nheads <= 128, share_kv=True, dtype=bfloat16, SM100 family.

Additional compiled training and CUDA graph replay cases live in test_gather_attn_cute_compile.py.
"""

import pytest
import torch

from attn_gym._backends.arch import cuda_runs_sm100_kernels
from attn_gym.sparse.gather_attn import AuxRequest, Impl, gather_attn
from attn_gym.testing.gather_attn import (
    as_fp64,
    assert_matches_low_precision_eager,
    assert_numerics,
    latent,
    make_inputs,
)
from attn_gym.testing.kda import assert_relative_rms_within


def _skip_no_sm100():
    if not torch.cuda.is_available():
        pytest.skip("CUDA required for CuTe backend")
    if not cuda_runs_sm100_kernels():
        pytest.skip("SM100-family GPU required for CuTe backend")
    pytest.importorskip("cutlass.cute", reason="gather-attention CuTe tests require CuTeDSL")


# ---------------------------------------------------------------------------
# Precision vs FP64 (measuring-stick test)
# ---------------------------------------------------------------------------


def check_cute_precision(
    *,
    batch: int,
    num_topk: int,
    packed: bool,
    seq_len: int,
    sparse_seq_len: int,
    sliding_window_size: int,
    sink_dtype: torch.dtype | None,
    scale: float | None,
    kernel_options: dict[str, str | bool] | None,
    heads: int = 128,
) -> None:
    """CuTe bf16 error bounded by low-precision eager error vs FP64.

    Inputs are generated in bf16 first, then promoted to FP64 via .double().
    This ensures eager, CuTe, and FP64 all see the same quantized values
    so that the FP64 baseline isolates arithmetic error without input-quantization noise.
    """
    head_dim = 512
    seed = 77
    device = torch.device("cuda")
    dtype = torch.bfloat16

    cu_seqlens = cu_seqlens_k = None
    if packed:
        assert batch == 1
        cu_seqlens = torch.tensor([0, seq_len // 2, seq_len], dtype=torch.int32, device=device)
        cu_seqlens_k = torch.tensor([0, sparse_seq_len // 2, sparse_seq_len], dtype=torch.int32, device=device)

    # --- Generate inputs in bf16 (the "quantized" source) ---
    gen = torch.Generator(device=device).manual_seed(seed)

    def randn_lp(*shape):
        return torch.randn(*shape, dtype=dtype, device=device, generator=gen)

    query_lp = randn_lp(batch, heads, seq_len, head_dim)
    local_kv_lp = randn_lp(batch, 1, seq_len, head_dim)
    sparse_kv_lp = randn_lp(batch, 1, sparse_seq_len, head_dim)

    kv_indices = torch.full((batch, seq_len, num_topk), -1, dtype=torch.int64, device=device)
    segments = (
        [
            (0, seq_len // 2, sparse_seq_len // 2),
            (seq_len // 2, seq_len, sparse_seq_len - sparse_seq_len // 2),
        ]
        if packed
        else [(0, seq_len, sparse_seq_len)]
    )
    for start, end, pool_length in segments:
        scores = torch.randn(batch, end - start, pool_length, dtype=dtype, device=device, generator=gen)
        selected = scores.topk(min(num_topk, pool_length), dim=-1).indices
        kv_indices[:, start:end, : selected.shape[-1]] = selected

    sink = torch.linspace(-2, 8, heads * 2, device=device, dtype=sink_dtype)[::2] if sink_dtype is not None else None

    grad_gen = torch.Generator(device=device).manual_seed(1234)
    grad_lp = torch.randn(query_lp.shape, dtype=dtype, device=device, generator=grad_gen)

    def run(*, fp64=False, **options):
        def leaf(tensor):
            return (tensor.double() if fp64 else tensor.detach()).requires_grad_()

        query, local_kv, sparse_kv = map(leaf, (query_lp, local_kv_lp, sparse_kv_lp))
        attention_sink = None if sink is None else leaf(sink)
        operands = (query, local_kv, sparse_kv)
        if attention_sink is not None:
            operands += (attention_sink,)
        out = gather_attn(
            query,
            local_kv,
            sparse_kv,
            kv_indices,
            attention_sink,
            cu_seqlens=cu_seqlens,
            cu_seqlens_k=cu_seqlens_k,
            sliding_window_size=sliding_window_size,
            scale=scale,
            **options,
        )
        grads = torch.autograd.grad(out, operands, grad_lp.to(out.dtype))
        return out.detach(), *grads

    high = run(fp64=True, impl=Impl.REFERENCE)
    low = run(impl=Impl.REFERENCE)
    actual = run(kernel_options=kernel_options)

    # --- Reduction sizes ---
    effective_topk = min(num_topk, sparse_seq_len) if num_topk > 0 else 0
    num_keys = sliding_window_size + effective_topk
    fwd_reduction_sizes = (head_dim, num_keys, num_keys)
    dq_reduction_sizes = fwd_reduction_sizes + (head_dim,) + (num_keys,) + (batch,)
    dkv_reduction_sizes = fwd_reduction_sizes + (head_dim,) + (sliding_window_size, sliding_window_size) + (batch,)
    dsparse_kv_reduction_sizes = fwd_reduction_sizes + (effective_topk,) + (batch,)

    names = ("output", "query", "local_kv", "sparse_kv")
    reductions = (
        fwd_reduction_sizes,
        dq_reduction_sizes,
        dkv_reduction_sizes,
        dsparse_kv_reduction_sizes,
    )
    if sink is not None:
        assert actual[-1].dtype == sink_dtype
        names += ("sink",)
        reductions += (fwd_reduction_sizes + (head_dim, batch * seq_len),)
    for name, got, low_ref, high_ref, reduction in zip(names, actual, low, high, reductions, strict=True):
        if name == "sparse_kv" and effective_topk == 0:
            continue
        # Sink arithmetic uses BF16 output/dout even for an FP32 sink parameter.
        rounding_dtype = dtype if name == "sink" else got.dtype
        assert_matches_low_precision_eager(
            got,
            low_ref,
            high_ref,
            reduction,
            max_output_roundings=len(reduction),
            output_dtype=rounding_dtype,
        )
        # The pointwise budgets catch outliers; two source-dtype eps bound aggregate drift.
        assert_relative_rms_within(got, high_ref, "gather_attn", max_eps=2, source_dtype=rounding_dtype)


@pytest.mark.parametrize(
    "heads,kernel_options,sink_dtype",
    [pytest.param(128, {"backend": "cute"}, torch.float32, id="forced-sink")]
    + [
        pytest.param(heads, None, sink_dtype, id=f"auto-{heads}-{'sink' if sink_dtype else 'no-sink'}")
        for heads in (1, 24, 64, 128)
        for sink_dtype in (None, torch.float32)
    ],
)
def test_cute_dependency_smoke(heads, kernel_options, sink_dtype):
    """Exercise auto dispatch through the native warpdrive forward and backward."""
    from attn_gym.sparse.gather_attn.api import _select_backend

    _skip_no_sm100()
    query = torch.empty(1, heads, 8, 512, device="cuda", dtype=torch.bfloat16)
    sink = torch.empty(heads * 2, device="cuda", dtype=sink_dtype)[::2] if sink_dtype is not None else None
    assert _select_backend(query, sink, True, num_keys=6) == "cute"
    check_cute_precision(
        batch=1,
        num_topk=2,
        packed=True,
        seq_len=8,
        sparse_seq_len=8,
        sliding_window_size=4,
        sink_dtype=sink_dtype,
        scale=0.025,
        kernel_options=kernel_options,
        heads=heads,
    )


@pytest.mark.parametrize("kernel_options", [None, {"backend": "cute"}], ids=["auto", "forced"])
@pytest.mark.parametrize("warn_only", [False, True], ids=["strict", "warn-only"])
def test_cute_determinism_enabled_after_forward(kernel_options, warn_only):
    """Enabling deterministic mode after forward runs bitwise-deterministic CuTe backward."""
    from attn_gym.sparse.gather_attn.api import _select_backend

    _skip_no_sm100()
    query = torch.randn(1, 128, 8, 512, device="cuda", dtype=torch.bfloat16, requires_grad=True)
    kv = torch.randn(1, 1, 8, 512, device="cuda", dtype=torch.bfloat16, requires_grad=True)
    indices = torch.zeros(1, 8, 2, device="cuda", dtype=torch.int32)
    was_enabled = torch.are_deterministic_algorithms_enabled()
    was_warn_only = torch.is_deterministic_algorithms_warn_only_enabled()
    try:
        torch.use_deterministic_algorithms(False)
        assert _select_backend(query, None, True, num_keys=6) == "cute"
        out, aux = gather_attn(
            query,
            kv,
            kv,
            indices,
            sliding_window_size=4,
            kernel_options=kernel_options,
            return_aux=AuxRequest(lse=True),
        )
        assert not aux.lse.requires_grad
        with pytest.raises(RuntimeError, match="does not require grad"):
            aux.lse.sum().backward()
        torch.use_deterministic_algorithms(True, warn_only=warn_only)
        g1 = torch.autograd.grad(out.sum(), (query, kv), retain_graph=True)
        g2 = torch.autograd.grad(out.sum(), (query, kv))
        for a, b in zip(g1, g2, strict=True):
            assert torch.equal(a, b)
    finally:
        torch.use_deterministic_algorithms(was_enabled, warn_only=was_warn_only)


# Keep every original shape/top-k pair, crossed only with window and doc masking (64 cases).
# Every sink/scale combination occurs, and every shape and top-k sees all three sink/scale
# values. Sinks are strided here; the LSE cases below exercise contiguous sinks.
@pytest.mark.parametrize(
    "seq_len,sparse_seq_len,num_topk,sink_dtype,scale",
    [
        pytest.param(128, 128, 16, None, None, id="s128-sp128-k16-no-sink-default"),
        pytest.param(128, 128, 32, torch.bfloat16, 0.025, id="s128-sp128-k32-bf16-small"),
        pytest.param(128, 128, 64, torch.float32, 0.125, id="s128-sp128-k64-fp32-large"),
        pytest.param(128, 128, 128, None, None, id="s128-sp128-k128-no-sink-default"),
        pytest.param(256, 128, 16, torch.bfloat16, 0.125, id="s256-sp128-k16-bf16-large"),
        pytest.param(256, 128, 32, torch.float32, None, id="s256-sp128-k32-fp32-default"),
        pytest.param(256, 128, 64, None, 0.025, id="s256-sp128-k64-no-sink-small"),
        pytest.param(256, 128, 128, torch.float32, 0.025, id="s256-sp128-k128-fp32-small"),
        pytest.param(256, 256, 16, torch.float32, 0.025, id="s256-sp256-k16-fp32-small"),
        pytest.param(256, 256, 32, None, 0.125, id="s256-sp256-k32-no-sink-large"),
        pytest.param(256, 256, 64, torch.bfloat16, None, id="s256-sp256-k64-bf16-default"),
        pytest.param(256, 256, 128, torch.bfloat16, 0.025, id="s256-sp256-k128-bf16-small"),
        pytest.param(128, 256, 16, None, 0.025, id="s128-sp256-k16-no-sink-small"),
        pytest.param(128, 256, 32, torch.bfloat16, None, id="s128-sp256-k32-bf16-default"),
        pytest.param(128, 256, 64, torch.float32, None, id="s128-sp256-k64-fp32-default"),
        pytest.param(128, 256, 128, None, 0.125, id="s128-sp256-k128-no-sink-large"),
    ],
)
@pytest.mark.parametrize("packed", [False, True], ids=["dense", "packed"])
@pytest.mark.parametrize("sliding_window_size", [64, 128])
def test_cute_precision_vs_fp64(num_topk, packed, seq_len, sparse_seq_len, sliding_window_size, sink_dtype, scale):
    """Cover the original shape grid with representative sink/scale forward and gradients."""
    _skip_no_sm100()
    check_cute_precision(
        batch=1 if packed else 2,
        num_topk=num_topk,
        packed=packed,
        seq_len=seq_len,
        sparse_seq_len=sparse_seq_len,
        sliding_window_size=sliding_window_size,
        sink_dtype=sink_dtype,
        scale=scale,
        kernel_options={"backend": "cute"},
    )


def _recompute_p_inputs(heads):
    torch.manual_seed(5)
    query = torch.randn(1, heads, 256, 512, device="cuda", dtype=torch.bfloat16)
    local_kv = torch.randn(1, 1, 256, 512, device="cuda", dtype=torch.bfloat16)
    sparse_kv = torch.randn(1, 1, 128, 512, device="cuda", dtype=torch.bfloat16)
    indices = torch.randint(0, 128, (1, 256, 128), device="cuda", dtype=torch.int32)
    sink = torch.randn(heads, device="cuda", dtype=torch.float32)
    return [t.requires_grad_() for t in (query, local_kv, sparse_kv)] + [indices, sink]


def _bytes_saved_for_backward(heads, kernel_options):
    query, local_kv, sparse_kv, indices, sink = _recompute_p_inputs(heads)
    saved = []

    def pack(tensor):
        saved.append(tensor.untyped_storage().nbytes())
        return tensor

    with torch.autograd.graph.saved_tensors_hooks(pack, lambda tensor: tensor):
        gather_attn(
            query,
            local_kv,
            sparse_kv,
            indices,
            sink.requires_grad_(),
            sliding_window_size=128,
            kernel_options=kernel_options,
        )
    return sum(saved)


@pytest.mark.parametrize("heads", [24, 64, 128])
def test_cute_recompute_p_default_saves_no_probabilities(heads):
    """By default the backward recomputes the probabilities instead of saving them."""
    _skip_no_sm100()
    saved_p = _bytes_saved_for_backward(heads, {"backend": "cute", "bwd_recompute_p": False})
    default = _bytes_saved_for_backward(heads, {"backend": "cute"})
    # bf16 probabilities: heads x tokens x (window + top-k) padded to a multiple of 128.
    probabilities = heads * 256 * 256 * 2
    assert saved_p - default >= probabilities


@pytest.mark.parametrize("bwd_recompute_p", [None, False], ids=["default", "saved-p"])
@pytest.mark.parametrize("heads", [24, 64, 128])
@pytest.mark.parametrize("packed", [False, True], ids=["dense", "packed"])
def test_cute_recompute_p_precision_vs_fp64(heads, bwd_recompute_p, packed):
    _skip_no_sm100()
    options = {"backend": "cute"}
    if bwd_recompute_p is not None:
        options["bwd_recompute_p"] = bwd_recompute_p
    check_cute_precision(
        batch=1,
        num_topk=128,
        packed=packed,
        seq_len=256,
        sparse_seq_len=256,
        sliding_window_size=128,
        sink_dtype=torch.float32,
        scale=None,
        kernel_options=options,
        heads=heads,
    )


@pytest.mark.parametrize("heads", [65, 128])
@pytest.mark.parametrize("rope_dim", [0, 64])
@pytest.mark.parametrize("packed", [False, True], ids=["dense", "packed"])
@pytest.mark.usefixtures("fresh_compile_cache")
def test_cute_gather4_saved_p_training(heads, rope_dim, packed):
    """The saved tape must survive fullgraph training and refresh on changed-input CUDA graph replay."""
    _skip_no_sm100()
    from attn_gym.sparse.gather_attn.impl.warpdrive_mla_fwd_gather4 import (
        GATHER4_AVAILABLE,
        compile_sparse_mla_fwd_gather4,
    )

    if not GATHER4_AVAILABLE:
        pytest.skip("gather4 requires CuTeDSL 4.8+")
    inputs = make_inputs(heads=heads, rope_dim=rope_dim, with_docs=packed, batch=1 if packed else 2, local=False)
    grad = torch.randn_like(latent(inputs.query))
    options = {"backend": "cute", "bwd_recompute_p": False}

    def step(fn, data, **kwargs):
        out = fn(**data.kwargs(), sliding_window_size=0, scale=(512 + rope_dim) ** -0.5, **kwargs)
        return out.detach(), *torch.autograd.grad(out, data.differentiable(), grad.to(out.dtype))

    ref = step(gather_attn, as_fp64(inputs), impl=Impl.REFERENCE)
    compile_sparse_mla_fwd_gather4.cache_clear()
    compiled = step(torch.compile(gather_attn, fullgraph=True), inputs, kernel_options=options)
    assert compile_sparse_mla_fwd_gather4.cache_info().currsize == 1
    for i, (got, expected) in enumerate(zip(compiled, ref, strict=True)):
        assert_numerics(got, expected, f"gather4 training result {i}")

    stream = torch.cuda.Stream()
    stream.wait_stream(torch.cuda.current_stream())
    with torch.cuda.stream(stream):
        step(gather_attn, inputs, kernel_options=options)
    torch.cuda.current_stream().wait_stream(stream)
    graph = torch.cuda.CUDAGraph()
    with torch.cuda.graph(graph, stream=stream):
        captured = step(gather_attn, inputs, kernel_options=options)
    inputs.kv_indices.fill_(0)
    eager = step(gather_attn, inputs, kernel_options=options)
    for tensor in captured:
        tensor.fill_(torch.nan)
    graph.replay()
    for got, expected in zip(captured, eager, strict=True):
        torch.testing.assert_close(got, expected)


# ---------------------------------------------------------------------------
# LSE correctness
# ---------------------------------------------------------------------------


# Default plus one custom scale per sink; the precision matrix covers all nine pairs.
@pytest.mark.parametrize(
    "sink_dtype,scale",
    [
        pytest.param(None, None, id="no-sink-default"),
        pytest.param(None, 0.025, id="no-sink-small"),
        pytest.param(torch.bfloat16, None, id="bf16-default"),
        pytest.param(torch.bfloat16, 0.125, id="bf16-large"),
        pytest.param(torch.float32, None, id="fp32-default"),
        pytest.param(torch.float32, 0.025, id="fp32-small"),
    ],
)
def test_cute_lse_matches_manual_computation(sink_dtype, scale):
    """Returned LSE from CuTe backend matches manual logsumexp over all logits."""
    _skip_no_sm100()
    device = torch.device("cuda")
    dtype = torch.bfloat16
    batch, heads, seq_len, head_dim = 1, 128, 64, 512
    sparse_seq_len = 32
    num_topk = 16
    window = 32

    torch.manual_seed(99)
    query = torch.randn(batch, heads, seq_len, head_dim, device=device, dtype=dtype)
    local_kv = torch.randn(batch, 1, seq_len, head_dim, device=device, dtype=dtype)
    sparse_kv = torch.randn(batch, 1, sparse_seq_len, head_dim, device=device, dtype=dtype)
    kv_indices = torch.randint(0, sparse_seq_len, (batch, seq_len, num_topk), device=device)
    sink = torch.linspace(-2, 8, heads, device=device, dtype=sink_dtype) if sink_dtype is not None else None

    _, aux_cute = gather_attn(
        query,
        local_kv,
        sparse_kv,
        kv_indices,
        sink,
        sliding_window_size=window,
        kernel_options={"backend": "cute"},
        scale=scale,
        return_aux=AuxRequest(lse=True),
    )
    lse_cute = aux_cute.lse

    # Use the eager backend on the same inputs (promoted to fp64) as ground truth.
    _, aux_eager = gather_attn(
        query.double(),
        local_kv.double(),
        sparse_kv.double(),
        kv_indices,
        sink.double() if sink is not None else None,
        sliding_window_size=window,
        impl=Impl.REFERENCE,
        scale=scale,
        return_aux=AuxRequest(lse=True),
    )
    lse_eager = aux_eager.lse

    assert lse_cute.shape == (batch, heads, seq_len)
    # The operator keeps FA4's token-major LSE for backward; the public result is contiguous.
    assert lse_cute.is_contiguous()
    assert lse_eager.shape == (batch, heads, seq_len)
    # CuTe operates in bf16/fp32 so allow tolerance comparable to the forward output.
    torch.testing.assert_close(lse_cute.double(), lse_eager, atol=0.05, rtol=0.02)


# ---------------------------------------------------------------------------
# Extreme tied logits (LSE ULP > ln(K)) backward regressions
# ---------------------------------------------------------------------------


@pytest.mark.parametrize("heads", [1, 64, 128])
@pytest.mark.parametrize("bwd_recompute_p", [True, False], ids=["recompute-p", "saved-p"])
@pytest.mark.parametrize("det", [False, True], ids=["nondet", "det"])
def test_cute_extreme_tied_logits_mozi_repro(heads, bwd_recompute_p, det):
    """Tied extreme logits (Q=KV=16000, scale=1.75, K=128) must produce dKV == H, not 128*H."""
    _skip_no_sm100()
    device = torch.device("cuda")
    was_det = torch.are_deterministic_algorithms_enabled()
    was_warn_only = torch.is_deterministic_algorithms_warn_only_enabled()
    try:
        torch.use_deterministic_algorithms(det)
        q = torch.full((1, heads, 1, 512), 16000.0, dtype=torch.bfloat16, device=device, requires_grad=True)
        kv = torch.full((1, 1, 1, 512), 16000.0, dtype=torch.bfloat16, device=device, requires_grad=True)
        idx = torch.zeros((1, 1, 128), dtype=torch.int32, device=device)
        out = gather_attn(
            q,
            None,
            kv,
            idx,
            None,
            sliding_window_size=0,
            scale=1.75,
            kernel_options={"backend": "cute", "bwd_recompute_p": bwd_recompute_p},
        )
        dq, dkv = torch.autograd.grad(out, (q, kv), torch.ones_like(out))
        torch.testing.assert_close(
            dkv.float(), torch.full_like(dkv, float(heads), dtype=torch.float32), atol=1e-2, rtol=1e-2
        )
        torch.testing.assert_close(dq.float(), torch.zeros_like(dq, dtype=torch.float32), atol=1e-2, rtol=1e-2)
    finally:
        torch.use_deterministic_algorithms(was_det, warn_only=was_warn_only)


@pytest.mark.parametrize("heads", [1, 64, 128])
@pytest.mark.parametrize("bwd_recompute_p", [True, False], ids=["recompute-p", "saved-p"])
def test_cute_extreme_tied_logits_sagan_repro(heads, bwd_recompute_p):
    """Two identical KV rows at 4096^2 (FP32 ULP > ln(2)) must yield dKV[..., 1] == 0.5 * H."""
    _skip_no_sm100()
    device = torch.device("cuda")
    q = torch.zeros((1, heads, 1, 512), dtype=torch.bfloat16, device=device)
    q[..., 0] = 4096.0
    q.requires_grad_()
    kv = torch.zeros((1, 1, 2, 512), dtype=torch.bfloat16, device=device)
    kv[:, :, :, 0] = 4096.0
    kv[:, :, :, 1] = 1.0
    kv.requires_grad_()
    idx = torch.tensor([[[0, 1]]], dtype=torch.int32, device=device)
    out = gather_attn(
        q,
        None,
        kv,
        idx,
        None,
        sliding_window_size=0,
        scale=1.0,
        kernel_options={"backend": "cute", "bwd_recompute_p": bwd_recompute_p},
    )
    dout = torch.zeros_like(out)
    dout[..., 1] = 1.0
    (dkv,) = torch.autograd.grad(out, (kv,), dout)
    expected = torch.full((2,), 0.5 * heads, dtype=torch.float32, device=device)
    torch.testing.assert_close(dkv[0, 0, :, 1].float(), expected, atol=1e-3, rtol=1e-3)


@pytest.mark.parametrize("heads", [1, 64, 128])
@pytest.mark.parametrize("bwd_recompute_p", [True, False], ids=["recompute-p", "saved-p"])
def test_cute_extreme_tied_sink_matches_fp64(heads, bwd_recompute_p):
    """Tied extreme attention_sink == raw_max * scale must match FP64 oracle for dKV and dSink."""
    _skip_no_sm100()
    device = torch.device("cuda")
    scale = 1.75
    sink_val = 16000.0 * 16000.0 * 512.0 * scale
    q_lp = torch.full((1, heads, 1, 512), 16000.0, dtype=torch.bfloat16, device=device)
    kv_lp = torch.full((1, 1, 1, 512), 16000.0, dtype=torch.bfloat16, device=device)
    sink_lp = torch.full((heads,), sink_val, dtype=torch.float32, device=device)
    idx = torch.zeros((1, 1, 128), dtype=torch.int32, device=device)

    q = q_lp.clone().requires_grad_()
    kv = kv_lp.clone().requires_grad_()
    sink = sink_lp.clone().requires_grad_()
    out = gather_attn(
        q,
        None,
        kv,
        idx,
        sink,
        sliding_window_size=0,
        scale=scale,
        kernel_options={"backend": "cute", "bwd_recompute_p": bwd_recompute_p},
    )
    dkv, dsink = torch.autograd.grad(out, (kv, sink), torch.ones_like(out))

    q64 = q_lp.double().requires_grad_()
    kv64 = kv_lp.double().requires_grad_()
    sink64 = sink_lp.double().requires_grad_()
    out64 = gather_attn(
        q64,
        None,
        kv64,
        idx,
        sink64,
        sliding_window_size=0,
        scale=scale,
        impl=Impl.REFERENCE,
    )
    dkv64, dsink64 = torch.autograd.grad(out64, (kv64, sink64), torch.ones_like(out64))
    torch.testing.assert_close(dkv.double(), dkv64, atol=0.0, rtol=2e-2)
    torch.testing.assert_close(dsink.double(), dsink64, atol=0.0, rtol=2e-2)
