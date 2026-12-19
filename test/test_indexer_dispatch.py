"""Public selection policy and nondifferentiable output contracts."""

import sys
from types import SimpleNamespace
from unittest.mock import Mock, call

import pytest
import torch
from torch._dynamo.testing import CompileCounterWithBackend

from attn_gym._backends import arch
from attn_gym._backends.arch import runs_sm100_kernels
from attn_gym.sparse import Impl, paged_lightning_indexer
from attn_gym.sparse.indexer import lightning_indexer, ops
from attn_gym.testing.indexer import (
    assert_indexer_selection,
    make_indexer_mxfp8_test_inputs,
    make_indexer_test_inputs,
    make_paged_indexer_test_inputs,
)


def require_backend(backend: str | None = None) -> str:
    """Gate only the dependencies and hardware used by this test's selected route."""
    if torch.version.hip or not torch.cuda.is_available():
        pytest.skip("NVIDIA CUDA required")
    capability = torch.cuda.get_device_capability()
    selected = backend or ("cute" if runs_sm100_kernels(capability) else "triton")
    if selected == "cute":
        if not runs_sm100_kernels(capability):
            pytest.skip("SM100-family GPU required for CuTe")
        pytest.importorskip("cutlass.cute")
    else:
        if capability[0] < 9:
            pytest.skip("Hopper or newer required for Triton")
        pytest.importorskip("triton.tools.tensor_descriptor")
    return selected


@pytest.mark.parametrize(
    "capability,backend,expected",
    [
        ((9, 0), "auto", "triton"),
        ((10, 0), "auto", "cute"),
        ((10, 3), "auto", "cute"),
        ((10, 7), "auto", "cute"),
        ((12, 0), "auto", "triton"),
        ((10, 0), "triton", "triton"),
        ((10, 3), "triton", "triton"),
        ((9, 0), "cute", "cute"),
    ],
)
@pytest.mark.parametrize("deterministic", [False, True])
def test_backend_dispatch_uses_input_device(monkeypatch, capability, backend, expected, deterministic):
    """Dispatch once on the input device and propagate launch errors without retrying.

    CuTe receives the run-time deterministic-algorithms setting; Triton is always
    deterministic and takes no flag.
    """
    q = torch.empty(1, 2, 2, 16)
    k = torch.empty(1, 2, 16)
    weights = torch.empty(1, 2, 2)
    launch = Mock(return_value=torch.empty(1, 2, 1, dtype=torch.int32))
    other = Mock(side_effect=AssertionError("the nonselected backend ran"))
    monkeypatch.setattr(arch, "cutedsl_targets_rubin", lambda: True)
    device_capability = Mock(side_effect=lambda device: runs_sm100_kernels(capability))
    monkeypatch.setattr(ops, "device_runs_sm100_kernels", device_capability)
    monkeypatch.setattr(torch, "are_deterministic_algorithms_enabled", lambda: deterministic)
    for name in ("cute", "triton"):
        monkeypatch.setitem(
            sys.modules,
            f"attn_gym.sparse.indexer.impl.{name}",
            SimpleNamespace(launch=launch if name == expected else other),
        )
    args = q, k, weights, 1, True, 1
    assert ops._indexer_cuda(*args, backend) is launch.return_value
    metadata = (deterministic, None, None, None) if expected == "cute" else (None, None)
    launch.assert_called_once_with(*args, *metadata)
    if backend == "auto":
        device_capability.assert_called_once_with(q.device)
    else:
        device_capability.assert_not_called()

    # Once selected, a launch error propagates unchanged; neither backend is retried.
    launch.side_effect = failure = RuntimeError("selected backend failed")
    with pytest.raises(RuntimeError) as exc:
        ops._indexer_cuda(*args, backend)
    assert exc.value is failure
    assert launch.call_args_list == [call(*args, *metadata)] * 2
    assert device_capability.call_args_list == [call(q.device)] * (2 if backend == "auto" else 0)
    other.assert_not_called()


@pytest.mark.parametrize("backend", ["auto", "triton"])
def test_mxfp8_dispatch_rejects_triton_before_launch(monkeypatch, backend):
    monkeypatch.setattr(ops, "device_runs_sm100_kernels", lambda device: False)
    q, k, w, qs, ks = make_indexer_mxfp8_test_inputs(1, 32, 128, torch.bfloat16, device="cpu")
    with pytest.raises(ValueError, match="Triton does not support MXFP8"):
        ops._indexer_cuda(q, k, w, 1, False, 1, backend, q_scale=qs, k_scale=ks)


@pytest.mark.parametrize("backend", ["triton", "cute"])
def test_private_dispatch_rejects_scales_on_bf16_without_backend(monkeypatch, backend):
    monkeypatch.setitem(sys.modules, f"attn_gym.sparse.indexer.impl.{backend}", None)
    q, k, w = make_indexer_test_inputs(1, 32, 128, torch.bfloat16, device="cpu")
    with pytest.raises(ValueError, match="q_scale and k_scale are only supported for MXFP8"):
        ops._indexer_cuda(q, k, w, 0, False, 1, backend, q_scale=torch.ones(1))


def test_fake_operators_check_metadata():
    """Traced graphs reject malformed operands when the raw operators are traced, not at launch."""
    q, k = torch.empty(1, 4, 2, 16, device="meta"), torch.empty(1, 4, 16, device="meta")
    with pytest.raises(ValueError, match="weights must have shape"):
        ops._indexer_op(q, k, torch.empty(1, 4, 3, device="meta"), 1, False, 1, "triton")
    query, key_cache = torch.empty(3, 4, 128, device="meta"), torch.empty(2, 64, 128, device="meta")
    table, cu_seqlens_q, seqused_k = (
        torch.empty(shape, dtype=torch.int32, device="meta") for shape in ((1, 2), (2,), (1,))
    )
    with pytest.raises(ValueError, match="weights must have shape"):
        ops._paged_indexer_op(
            query, key_cache, torch.empty(3, 5, device="meta"), table, cu_seqlens_q, seqused_k, 1, 4, None, "triton"
        )


@pytest.mark.parametrize(
    ("options", "message"),
    [
        ({"backend": "auto"}, "'backend'. must be 'cute' or 'triton'"),
        ({"backend": None}, "'backend'. must be 'cute' or 'triton'"),
        ({"other": "triton"}, "unsupported {op} kernel options: other"),
        (
            {"backend": "triton", "other": "x"},
            "unsupported {op} kernel options: other",
        ),
        ({"autotune": False}, "unsupported {op} kernel options: autotune"),
    ],
)
@pytest.mark.parametrize("operation", [lightning_indexer, paged_lightning_indexer])
@pytest.mark.parametrize("impl", ["fused", "reference"])
def test_invalid_backend_options(options, message, operation, impl):
    """Reject unknown options before launching a backend."""
    args = (
        make_paged_indexer_test_inputs((0,), (0,), device="cpu")
        if operation is paged_lightning_indexer
        else (torch.zeros(1, 2, 2, 16), torch.zeros(1, 2, 16), torch.zeros(1, 2, 2))
    )
    with pytest.raises(ValueError, match=message.format(op=operation.__name__)):
        operation(*args, topk=1, impl=impl, kernel_options=options)


def test_fused_cpu_rejected():
    """CPU callers receive a clear error rather than a dispatcher implementation dump."""
    with pytest.raises(ValueError, match="requires CUDA tensors"):
        lightning_indexer(torch.zeros(1, 2, 2, 16), torch.zeros(1, 2, 16), torch.zeros(1, 2, 2), 1)


@pytest.mark.parametrize(
    "impl",
    ["reference", "fused", Impl.REFERENCE, Impl.FUSED],
    ids=["reference-string", "fused-string", "reference-enum", "fused-enum"],
)
def test_selection_does_not_train_scoring_weights(impl):
    """Gathered values train, but no gradient flows through integer selection."""
    if impl == "fused":
        require_backend()
    device = "cuda" if impl == "fused" else "cpu"
    q = torch.randn(1, 16, 2, 16, device=device, dtype=torch.bfloat16, requires_grad=True)
    k = torch.randn(1, 16, 16, device=device, dtype=torch.bfloat16, requires_grad=True)
    weights = torch.randn(1, 16, 2, device=device, dtype=torch.bfloat16, requires_grad=True)
    indices = lightning_indexer(q, k, weights, 4, impl=impl)
    assert indices.dtype == torch.int32
    assert not indices.requires_grad and indices.grad_fn is None
    values = torch.randn(1, 16, device=device, requires_grad=True)
    selected = values[:, None, :].expand(-1, 16, -1).gather(-1, indices.long())
    gradients = torch.autograd.grad(selected.sum(), (values, q, k, weights), allow_unused=True)
    assert gradients[0] is not None
    assert gradients[0].sum() == indices.numel()
    assert gradients[1:] == (None, None, None)


@pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA required")
@pytest.mark.usefixtures("fresh_compile_cache")
def test_auto_fullgraph_uses_device_backend():
    """One dynamic public graph matches the explicitly selected device backend."""
    expected_backend = require_backend()
    counter = CompileCounterWithBackend("inductor")
    compiled = torch.compile(lightning_indexer, fullgraph=True, dynamic=True, backend=counter)
    # Distinct initial dimensions avoid Dynamo's incidental batch == heads duck-shape guard.
    for batch, tokens in ((3, 17), (4, 33), (5, 65)):
        q = torch.randn(batch, tokens, 2, 16, device="cuda", dtype=torch.bfloat16)
        k = torch.randn(batch, tokens, 16, device="cuda", dtype=torch.bfloat16)
        weights = torch.randn(batch, tokens, 2, device="cuda", dtype=torch.bfloat16)
        expected = lightning_indexer(q, k, weights, 4, causal=True, kernel_options={"backend": expected_backend})
        actual = compiled(q, k, weights, 4, causal=True)
        assert_indexer_selection(expected, q, k, weights, 4, True)
        assert_indexer_selection(actual, q, k, weights, 4, True)
    assert counter.frame_count == 1


@pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA required")
@pytest.mark.parametrize(
    "backend,dtype,tokens,heads,dim,topk",
    [
        (None, torch.bfloat16, 65, 2, 16, 16),
        ("cute", torch.bfloat16, 65, 2, 16, 16),
        ("triton", torch.bfloat16, 65, 2, 16, 16),
        ("triton", torch.float16, 129, 3, 48, 37),
    ],
)
@pytest.mark.parametrize("causal", [False, True])
def test_backend_cuda_graph_replay(backend, dtype, tokens, heads, dim, topk, causal):
    """All public fused routes replay after static inputs change."""
    require_backend(backend)
    inputs = make_indexer_test_inputs(tokens, heads, dim, dtype)
    options = {"backend": backend} if backend else None

    def run():
        return lightning_indexer(*inputs, topk, causal=causal, kernel_options=options)

    stream = torch.cuda.Stream()
    stream.wait_stream(torch.cuda.current_stream())
    with torch.cuda.stream(stream):
        for _ in range(3):
            run()
    torch.cuda.current_stream().wait_stream(stream)
    graph = torch.cuda.CUDAGraph()
    with torch.cuda.graph(graph, stream=stream):
        actual = run()
    for _ in range(3):
        for tensor in inputs:
            tensor.normal_()
        graph.replay()
        assert_indexer_selection(actual, *inputs, topk, causal)
        assert_indexer_selection(run(), *inputs, topk, causal)


@pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA required")
@pytest.mark.parametrize("backend", ["cute", "triton"])
@pytest.mark.parametrize(
    "tokens,heads,dim,topk,compress_ratio",
    [
        (10, 32, 128, 2, 4),
        (1027, 64, 128, 16, 4),
        (1027, 66, 96, 37, 4),
        (1027, 32, 128, 37, 3),
        (4099, 64, 128, 1024, 4),
        (2048, 32, 128, 1024, 1),
        (8200, 32, 128, 2048, 1),
        (3, 2, 16, 1, 3),
    ],
    ids=[
        "zero_tile_rows",
        "packed",
        "generic",
        "odd_ratio",
        "topk_1024_all_candidates",
        "topk_1024",
        "topk_2048",
        "one_candidate",
    ],
)
def test_compressed_candidates(backend, tokens, heads, dim, topk, compress_ratio):
    """Both fused backends score T queries against T // compress_ratio candidates.

    Rows before the first completed window select nothing, the last window is
    dropped when T is not a multiple of the ratio, and any topk <= S is accepted.
    """
    require_backend(backend)
    inputs = make_indexer_test_inputs(tokens, heads, dim, torch.bfloat16, compress_ratio=compress_ratio)
    actual = lightning_indexer(
        *inputs,
        topk,
        causal=True,
        compress_ratio=compress_ratio,
        kernel_options={"backend": backend},
    )
    assert_indexer_selection(actual, *inputs, topk, True, compress_ratio)


@pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA required")
@pytest.mark.usefixtures("fresh_compile_cache")
def test_compressed_candidates_fullgraph_and_graph_replay():
    """The public compressed route reuses one dynamic graph and replays under CUDA Graphs."""
    require_backend()
    counter = CompileCounterWithBackend("inductor")
    compiled = torch.compile(lightning_indexer, fullgraph=True, dynamic=True, backend=counter)
    # S must differ from B, H and D on the first call to avoid Dynamo's duck-shape guard.
    for tokens in (65, 131):
        inputs = make_indexer_test_inputs(tokens, 2, 32, torch.bfloat16, compress_ratio=4)
        actual = compiled(*inputs, 7, causal=True, compress_ratio=4)
        assert_indexer_selection(actual, *inputs, 7, True, 4)
    assert counter.frame_count == 1

    def run():
        return lightning_indexer(*inputs, 7, causal=True, compress_ratio=4)

    stream = torch.cuda.Stream()
    stream.wait_stream(torch.cuda.current_stream())
    with torch.cuda.stream(stream):
        run()
    torch.cuda.current_stream().wait_stream(stream)
    graph = torch.cuda.CUDAGraph()
    with torch.cuda.graph(graph, stream=stream):
        replayed = run()
    for tensor in inputs:
        tensor.normal_()
    graph.replay()
    assert_indexer_selection(replayed, *inputs, 7, True, 4)


@pytest.mark.parametrize("backend", ["triton", "cute"])
def test_private_dispatch_rejects_packed_unscaled_e4m3fn_before_launch(monkeypatch, backend):
    for name in ("triton", "cute"):
        monkeypatch.setitem(sys.modules, f"attn_gym.sparse.indexer.impl.{name}", None)
    q, k, w = make_indexer_test_inputs(32, 4, 128, torch.bfloat16, batch=1, device="cpu")
    q, k, w = (tensor.to(torch.float8_e4m3fn) for tensor in (q, k, w))
    offsets = torch.tensor([0, 32], dtype=torch.int32)
    with pytest.raises(ValueError, match="MXFP8 indexing does not support packed cu_seqlens"):
        ops._indexer_cuda(q, k, w, 1, False, 1, backend, offsets, offsets)


def test_fake_rejects_packed_unscaled_e4m3fn():
    q, k, w = (
        torch.empty(shape, device="meta", dtype=torch.float8_e4m3fn)
        for shape in ((1, 32, 4, 128), (1, 32, 128), (1, 32, 4))
    )
    offsets = torch.empty(2, device="meta", dtype=torch.int32)
    with pytest.raises(ValueError, match="MXFP8 indexing does not support packed cu_seqlens"):
        ops._indexer_op(q, k, w, 1, False, 1, "cute", offsets, offsets)
