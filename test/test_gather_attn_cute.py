"""
Tests for the native warpdrive CuTe DSL (SM100 family) backend of gather attention.

Validates forward and backward precision against an FP64 eager baseline.
CuTe constraints: head_dim=512, 1 <= nheads <= 128, share_kv=True, dtype=bfloat16, SM100 family.

Additional compiled training and CUDA graph replay cases live in test_gather_attn_cute_compile.py.
"""

import pytest
import torch

from attn_gym._backends.arch import cuda_runs_sm100_kernels
from attn_gym.sparse.gather_attn import AuxRequest, Impl, RopePair, gather_attn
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


@pytest.mark.parametrize("topk", [1, 32, 64, 65, 128])
@pytest.mark.parametrize("idx_dtype", [torch.int32, torch.int64], ids=["int32", "int64"])
@pytest.mark.parametrize("packed", [False, True], ids=["unpacked", "packed"])
def test_cute_raw_indices_no_window_matches_reference(topk, idx_dtype, packed):
    """No-window CuTe reads raw kv_indices across top-k widths, dtypes, duplicates, -1 and OOB."""
    _skip_no_sm100()
    torch.manual_seed(topk * 17 + (1 if idx_dtype == torch.int64 else 0) + (3 if packed else 0))
    device = torch.device("cuda")
    heads = 65 if topk in (32, 65) else 16
    batch = 1 if packed else 2
    sq, sk = (9, 13) if packed else (5, 11)
    cu_q = torch.tensor([0, 4, 9], device=device, dtype=torch.int32) if packed else None
    cu_k = torch.tensor([0, 6, 13], device=device, dtype=torch.int32) if packed else None
    q = torch.randn((batch, heads, sq, 512), device=device, dtype=torch.bfloat16) * 0.25
    qr = torch.randn((batch, heads, sq, 64), device=device, dtype=torch.bfloat16) * 0.25
    kv = torch.randn((batch, 1, sk, 512), device=device, dtype=torch.bfloat16) * 0.25
    kr = torch.randn((batch, 1, sk, 64), device=device, dtype=torch.bfloat16) * 0.25
    sink = torch.randn((heads,), device=device, dtype=torch.float32) * 0.5
    # Populate valid keys, duplicates, -1, positive OOB (past doc KV len), and int64-only OOB.
    ids = torch.randint(-2, sk + 4, (batch, sq, topk), device=device, dtype=idx_dtype)
    if topk >= 2:
        ids[..., 0] = 1
        ids[..., 1] = 1  # duplicate
    if topk >= 4:
        ids[..., 2] = -1
        ids[..., 3] = (1 << 32) + 1 if idx_dtype == torch.int64 else sk + 7
    if topk >= 5 and idx_dtype == torch.int64:
        ids[..., 4] = -(1 << 33)
    ids[:, -1, :] = -1  # all-invalid row
    scale = (512 + 64) ** -0.5

    q64, qr64, kv64, kr64, s64 = [t.double().requires_grad_(True) for t in (q, qr, kv, kr, sink)]
    ref_out, ref_aux = gather_attn(
        RopePair(q64, qr64),
        None,
        RopePair(kv64, kr64),
        ids,
        s64,
        sliding_window_size=0,
        cu_seqlens=cu_q,
        cu_seqlens_k=cu_k,
        scale=scale,
        impl=Impl.REFERENCE,
        return_aux=AuxRequest(lse=True),
    )
    grad = torch.randn_like(q)
    ref_grads = torch.autograd.grad(ref_out, (q64, qr64, kv64, kr64, s64), grad.double())

    for recompute in (True, False):
        q_t, qr_t, kv_t, kr_t, s_t = [t.clone().requires_grad_(True) for t in (q, qr, kv, kr, sink)]
        out, aux = gather_attn(
            RopePair(q_t, qr_t),
            None,
            RopePair(kv_t, kr_t),
            ids,
            s_t,
            sliding_window_size=0,
            cu_seqlens=cu_q,
            cu_seqlens_k=cu_k,
            scale=scale,
            kernel_options={"backend": "cute", "bwd_recompute_p": recompute},
            return_aux=AuxRequest(lse=True),
        )
        assert_numerics(out, ref_out, f"out k={topk} {idx_dtype} packed={packed} recompute={recompute}")
        torch.testing.assert_close(aux.lse.double(), ref_aux.lse, atol=2e-3, rtol=2e-3)
        grads = torch.autograd.grad(out, (q_t, qr_t, kv_t, kr_t, s_t), grad)
        for name, got, want in zip(("dQ", "dQr", "dKV", "dKr", "dSink"), grads, ref_grads, strict=True):
            assert_numerics(got, want, f"{name} k={topk} {idx_dtype} packed={packed} recompute={recompute}")


def test_cute_raw_indices_strided_packed_tail_and_opcheck():
    """Honor strided kv_indices, isolate NaN packed capacity tails, and satisfy opcheck."""
    from attn_gym.sparse.gather_attn.impl.ops import _gather_attn_bwd_op, _gather_attn_fwd_op

    _skip_no_sm100()
    torch.manual_seed(404)
    device = torch.device("cuda")
    # 1. Strided kv_indices: non-contiguous outer strides, non-unit inner stride, and singleton K=1 stride 2.
    q = torch.randn((2, 16, 4, 512), device=device, dtype=torch.bfloat16) * 0.25
    kv = torch.randn((2, 1, 10, 512), device=device, dtype=torch.bfloat16) * 0.25
    base_outer = torch.randint(-1, 12, (4, 2, 33), device=device, dtype=torch.int32).transpose(0, 1)
    base_inner = torch.randint(-1, 12, (2, 4, 66), device=device, dtype=torch.int64)[:, :, ::2]
    base_singleton = torch.randint(-1, 12, (2, 4, 1), device=device, dtype=torch.int32)[..., ::2]
    assert not base_outer.is_contiguous() and base_outer.stride(-1) == 1
    assert base_inner.stride(-1) == 2
    assert base_singleton.is_contiguous() and base_singleton.stride(-1) == 2
    grad = torch.randn_like(q)
    sink = torch.randn((16,), device=device, dtype=torch.float32) * 0.5
    for label, ids in (
        ("outer_strided", base_outer),
        ("inner_strided", base_inner),
        ("singleton_strided", base_singleton),
    ):
        q64, kv64, s64 = (
            q.double().requires_grad_(True),
            kv.double().requires_grad_(True),
            sink.double().requires_grad_(True),
        )
        ref = gather_attn(q64, None, kv64, ids, s64, sliding_window_size=0, impl=Impl.REFERENCE)
        ref_dq, ref_dkv, ref_ds = torch.autograd.grad(ref, (q64, kv64, s64), grad.double())
        q_t, kv_t, s_t = (
            q.clone().requires_grad_(True),
            kv.clone().requires_grad_(True),
            sink.clone().requires_grad_(True),
        )
        out = gather_attn(q_t, None, kv_t, ids, s_t, sliding_window_size=0, kernel_options={"backend": "cute"})
        dq, dkv, ds = torch.autograd.grad(out, (q_t, kv_t, s_t), grad)
        assert_numerics(out, ref, f"{label} out")
        assert_numerics(dq, ref_dq, f"{label} dQ")
        assert_numerics(dkv, ref_dkv, f"{label} dKV")
        assert_numerics(ds, ref_ds, f"{label} dSink")

    # 2. Packed inactive capacity tail filled with NaN must never contaminate live docs or dSink.
    qp = torch.randn((1, 16, 8, 512), device=device, dtype=torch.bfloat16) * 0.25
    kvp = torch.randn((1, 1, 12, 512), device=device, dtype=torch.bfloat16) * 0.25
    qp[:, :, 6:] = float("nan")
    kvp[:, :, 9:] = float("nan")
    sinkp = torch.randn((16,), device=device, dtype=torch.float32) * 0.5
    cu_q = torch.tensor([0, 3, 6], device=device, dtype=torch.int32)
    cu_k = torch.tensor([0, 4, 9], device=device, dtype=torch.int32)
    idsp = torch.randint(-1, 10, (1, 8, 65), device=device, dtype=torch.int64)
    idsp[:, 6:, :] = 0  # would read NaN tail if dummy trailing doc were appended
    qp64, kvp64, sp64 = [t.double().requires_grad_(True) for t in (qp, kvp, sinkp)]
    ref_p, ref_aux_p = gather_attn(
        qp64,
        None,
        kvp64,
        idsp,
        sp64,
        sliding_window_size=0,
        cu_seqlens=cu_q,
        cu_seqlens_k=cu_k,
        impl=Impl.REFERENCE,
        return_aux=AuxRequest(lse=True),
    )
    gp = torch.randn_like(qp[:, :, :6])
    ref_p_grads = torch.autograd.grad(ref_p[:, :, :6], (qp64, kvp64, sp64), gp.double())
    qpt, kvpt, spt = [t.clone().requires_grad_(True) for t in (qp, kvp, sinkp)]
    out_p, aux_p = gather_attn(
        qpt,
        None,
        kvpt,
        idsp,
        spt,
        sliding_window_size=0,
        cu_seqlens=cu_q,
        cu_seqlens_k=cu_k,
        kernel_options={"backend": "cute"},
        return_aux=AuxRequest(lse=True),
    )
    p_grads = torch.autograd.grad(out_p[:, :, :6], (qpt, kvpt, spt), gp)
    assert_numerics(out_p[:, :, :6], ref_p[:, :, :6], "packed tail out")
    torch.testing.assert_close(aux_p.lse[:, :, :6].double(), ref_aux_p.lse[:, :, :6], atol=2e-3, rtol=2e-3)
    assert_numerics(p_grads[0][:, :, :6], ref_p_grads[0][:, :, :6], "packed tail dQ")
    assert_numerics(p_grads[1][:, :, :9], ref_p_grads[1][:, :, :9], "packed tail dKV")
    assert_numerics(p_grads[2], ref_p_grads[2], "packed tail dSink")

    # 3. opcheck for no-window CuTe with non-128 top-k and int64 indices (dense + packed, recompute + saved-P).
    qp_clean = torch.randn((1, 16, 6, 512), device=device, dtype=torch.bfloat16) * 0.25
    kvp_clean = torch.randn((1, 1, 9, 512), device=device, dtype=torch.bfloat16) * 0.25
    idsp_clean = torch.randint(-1, 6, (1, 6, 65), device=device, dtype=torch.int64)
    for packed_flag in (False, True):
        cq = cu_q if packed_flag else None
        ck = cu_k if packed_flag else None
        for recompute in (True, False):
            args = (qp_clean, kvp_clean, None, idsp_clean, sinkp, cq, ck, 0, True, 512**-0.5)
            torch.library.opcheck(_gather_attn_fwd_op, (*args, False, "cute", recompute), {"autotune": False})
            torch.library.opcheck(_gather_attn_fwd_op, (*args, True, "cute", recompute), {"autotune": False})
            o_op, l_op, st_op = _gather_attn_fwd_op(*args, True, "cute", recompute, autotune=False)
            assert st_op[1] is None and st_op[2] is None and st_op[3] is None
            torch.library.opcheck(
                _gather_attn_bwd_op,
                (
                    qp_clean,
                    kvp_clean,
                    None,
                    idsp_clean,
                    st_op,
                    sinkp,
                    cq,
                    ck,
                    o_op,
                    l_op,
                    torch.randn_like(o_op),
                    0,
                    True,
                    512**-0.5,
                    "cute",
                    recompute,
                ),
                {"autotune": False},
            )


def test_cute_no_window_skips_triton_index_kernel(monkeypatch):
    """No-window CuTe calls read kv_indices directly without launching build_gather_indices."""
    _skip_no_sm100()
    from torch.profiler import ProfilerActivity, profile

    from attn_gym.sparse.gather_attn.impl import indices as indices_mod

    device = torch.device("cuda")

    def _forbid(*args, **kwargs):
        raise AssertionError("No-window CuTe gather_attn must not invoke the Triton index builder")

    monkeypatch.setattr(indices_mod, "build_gather_indices", _forbid)
    monkeypatch.setattr(indices_mod, "_build_gather_indices_kernel", _forbid)

    for heads in (16, 65):
        for topk in (32, 65):
            for idx_dtype in (torch.int32, torch.int64):
                for packed in (False, True):
                    batch = 1 if packed else 2
                    sq = 6 if packed else 2
                    cu_q = torch.tensor([0, 3, 6], device=device, dtype=torch.int32) if packed else None
                    cu_k = torch.tensor([0, 4, 8], device=device, dtype=torch.int32) if packed else None
                    q = torch.randn((batch, heads, sq, 512), device=device, dtype=torch.bfloat16, requires_grad=True)
                    kv = torch.randn((batch, 1, 8, 512), device=device, dtype=torch.bfloat16, requires_grad=True)
                    ids = torch.randint(-1, 6, (batch, sq, topk), device=device, dtype=idx_dtype)
                    for recompute in (True, False):
                        out = gather_attn(
                            q,
                            None,
                            kv,
                            ids,
                            sliding_window_size=0,
                            cu_seqlens=cu_q,
                            cu_seqlens_k=cu_k,
                            kernel_options={"backend": "cute", "bwd_recompute_p": recompute},
                        )
                        torch.autograd.grad(out, (q, kv), torch.ones_like(out))

    # Confirm via CUDA profiler that inference launches only the MLA kernel and no Triton index kernel.
    with torch.inference_mode():
        q_inf = torch.randn((4, 16, 1, 512), device=device, dtype=torch.bfloat16)
        kv_inf = torch.randn((4, 1, 128, 512), device=device, dtype=torch.bfloat16)
        ids_inf = torch.arange(32, device=device, dtype=torch.int32).expand(4, 1, 32).contiguous()
        for _ in range(5):
            gather_attn(q_inf, None, kv_inf, ids_inf, sliding_window_size=0, kernel_options={"backend": "cute"})
        torch.cuda.synchronize()
        with profile(activities=[ProfilerActivity.CUDA]) as prof:
            got_inf = gather_attn(
                q_inf, None, kv_inf, ids_inf, sliding_window_size=0, kernel_options={"backend": "cute"}
            )
            torch.cuda.synchronize()
        ref_inf = gather_attn(
            q_inf.double(), None, kv_inf.double(), ids_inf, sliding_window_size=0, impl=Impl.REFERENCE
        )
        assert_numerics(got_inf, ref_inf, "profiler inference out")
        kernels = [
            e.name for e in prof.events() if e.device_type.name == "CUDA" and not e.name.lower().startswith("mem")
        ]
        assert not any("build_gather_indices" in name for name in kernels), kernels
        assert len(kernels) == 1, kernels


@torch.inference_mode()
@pytest.mark.parametrize("heads", [16, 65])
@pytest.mark.parametrize("topk", [1, 32, 65, 129])
@pytest.mark.parametrize("idx_dtype", [torch.int32, torch.int64], ids=["int32", "int64"])
def test_cute_no_window_inference_odd_and_single_blocks(heads, topk, idx_dtype):
    """Inference exercises 1-block and odd-block 1-CTA and gather4 schedules for int32 and int64."""
    _skip_no_sm100()
    torch.manual_seed(heads * 31 + topk)
    device = torch.device("cuda")
    q = torch.randn((2, heads, 3, 512), device=device, dtype=torch.bfloat16) * 0.25
    kv = torch.randn((2, 1, 19, 512), device=device, dtype=torch.bfloat16) * 0.25
    ids = torch.randint(-2, 23, (2, 3, topk), device=device, dtype=idx_dtype)
    if idx_dtype == torch.int64:
        ids[:, 0, 0] = (1 << 32) + 1
    ref, ref_aux = gather_attn(
        q.double(), None, kv.double(), ids, sliding_window_size=0, impl=Impl.REFERENCE, return_aux=AuxRequest(lse=True)
    )
    got, got_aux = gather_attn(
        q, None, kv, ids, sliding_window_size=0, kernel_options={"backend": "cute"}, return_aux=AuxRequest(lse=True)
    )
    assert_numerics(got, ref, f"inf H={heads} K={topk} {idx_dtype}")
    torch.testing.assert_close(got_aux.lse.double(), ref_aux.lse, atol=2e-3, rtol=2e-3)


def test_cute_deterministic_occurrence_partial_topk_and_int64(monkeypatch):
    """Per-occurrence deterministic backward stays active for partial top-k and int64 indices."""
    _skip_no_sm100()
    from attn_gym.sparse.gather_attn.impl import warpdrive_mla_bwd as bwd_mod

    torch.manual_seed(505)
    device = torch.device("cuda")
    calls = []
    orig_reduce = bwd_mod.reduce_occurrences

    def _spy_reduce(*args, **kwargs):
        calls.append(True)
        return orig_reduce(*args, **kwargs)

    monkeypatch.setattr(bwd_mod, "reduce_occurrences", _spy_reduce)
    was_det = torch.are_deterministic_algorithms_enabled()
    was_warn = torch.is_deterministic_algorithms_warn_only_enabled()
    torch.use_deterministic_algorithms(True, warn_only=False)
    try:
        q = torch.randn((1, 64, 2, 512), device=device, dtype=torch.bfloat16) * 0.2
        qr = torch.randn((1, 64, 2, 64), device=device, dtype=torch.bfloat16) * 0.2
        kv = torch.randn((1, 1, 8192, 512), device=device, dtype=torch.bfloat16) * 0.2
        kr = torch.randn((1, 1, 8192, 64), device=device, dtype=torch.bfloat16) * 0.2
        ids = torch.randint(-1, 8200, (1, 2, 32), device=device, dtype=torch.int64)
        ids[0, 0, 0] = 7
        ids[0, 0, 1] = 7
        ids[0, 0, 2] = (1 << 32) + 7
        scale = 576**-0.5
        q64, qr64, kv64, kr64 = [t.double().requires_grad_(True) for t in (q, qr, kv, kr)]
        ref = gather_attn(
            RopePair(q64, qr64),
            None,
            RopePair(kv64, kr64),
            ids,
            sliding_window_size=0,
            scale=scale,
            impl=Impl.REFERENCE,
        )
        grad = torch.randn_like(q)
        ref_grads = torch.autograd.grad(ref, (q64, qr64, kv64, kr64), grad.double())
        qt, qrt, kvt, krt = [t.clone().requires_grad_(True) for t in (q, qr, kv, kr)]
        out = gather_attn(
            RopePair(qt, qrt),
            None,
            RopePair(kvt, krt),
            ids,
            sliding_window_size=0,
            scale=scale,
            kernel_options={"backend": "cute"},
        )
        grads = torch.autograd.grad(out, (qt, qrt, kvt, krt), grad)
        assert len(calls) == 2  # dV and dK occurrence reductions
        for name, got, want in zip(("dQ", "dQr", "dKV", "dKr"), grads, ref_grads, strict=True):
            assert_numerics(got, want, f"occurrence {name}")
    finally:
        torch.use_deterministic_algorithms(was_det, warn_only=was_warn)
