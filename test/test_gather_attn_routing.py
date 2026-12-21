"""CPU-only dispatch coverage using CUDA fake tensors, without launching kernels."""

import sys
from unittest.mock import Mock

import pytest
import torch
from torch._subclasses.fake_tensor import FakeTensorMode

from attn_gym._backends import arch
from attn_gym.sparse import _warpdrive_routing
from attn_gym.sparse.gather_attn import Impl, RopePair, api, gather_attn
from attn_gym.sparse.gather_attn.api import _select_backend
from attn_gym.sparse.gather_attn.impl import cute


@pytest.fixture(autouse=True)
def clear_cutedsl_probe():
    probe = cute._cutedsl_available
    probe.cache_clear()
    yield
    probe.cache_clear()


@pytest.fixture
def cuda_inputs():
    with FakeTensorMode():
        yield {
            "query": torch.empty(1, 128, 8, 512, device="cuda", dtype=torch.bfloat16),
            "local_kv": torch.empty(1, 1, 8, 512, device="cuda", dtype=torch.bfloat16),
            "sparse_kv": torch.empty(1, 1, 4, 512, device="cuda", dtype=torch.bfloat16),
            "kv_indices": torch.empty(1, 8, 2, device="cuda", dtype=torch.int32),
            "attention_sink": torch.empty(128, device="cuda", dtype=torch.float32),
        }


@pytest.fixture(params=[(10, 0), (10, 3), (10, 7)], ids=["sm100", "sm103", "sm107"])
def cutedsl_available(monkeypatch, request):
    monkeypatch.setattr(cute, "device_runs_sm100_kernels", lambda device: arch.runs_sm100_kernels(request.param))
    monkeypatch.setattr(arch, "cutedsl_targets_rubin", lambda: True)
    monkeypatch.setattr(
        _warpdrive_routing,
        "device_runs_sm100_kernels",
        lambda device: arch.runs_sm100_kernels(request.param),
    )
    available = Mock(return_value=True)
    monkeypatch.setattr(cute, "_cutedsl_available", available)
    return available


@pytest.mark.parametrize("rope_dim", [0, 64], ids=["bare", "paired"])
@pytest.mark.parametrize("heads", [1, 24, 64, 96, 127, 128])
def test_default_prefers_cute(cuda_inputs, cutedsl_available, heads, rope_dim):
    query = cuda_inputs["query"][:, :heads]
    sink = cuda_inputs["attention_sink"][:heads]
    rope = query[..., :rope_dim] if rope_dim else None
    assert _select_backend(query, sink, True, num_keys=6, query_rope=rope) == "cute"
    cutedsl_available.assert_called_once_with()


@pytest.mark.parametrize("rope_dim", [0, 64], ids=["bare", "paired"])
def test_deterministic_mode_keeps_cute(cuda_inputs, cutedsl_available, monkeypatch, rope_dim):
    monkeypatch.setattr(torch, "are_deterministic_algorithms_enabled", lambda: True)
    query = cuda_inputs["query"]
    rope = query[..., :rope_dim] if rope_dim else None
    assert _select_backend(query, cuda_inputs["attention_sink"], True, num_keys=6, query_rope=rope) == "cute"


@pytest.mark.parametrize(
    "heads,head_dim,dtype,kv_heads,capability",
    [
        (129, 512, torch.bfloat16, 1, (10, 0)),
        (128, 256, torch.bfloat16, 1, (10, 0)),
        (128, 512, torch.float16, 1, (10, 0)),
        (128, 512, torch.float32, 1, (10, 0)),
        (128, 512, torch.bfloat16, 128, (10, 0)),
        (128, 512, torch.bfloat16, 1, (9, 0)),
        (128, 512, torch.bfloat16, 1, (12, 0)),
        (128, 512, torch.bfloat16, 1, (10, 7)),  # with a CuTeDSL that cannot target SM107
    ],
)
def test_unsupported_metadata_uses_triton(monkeypatch, cutedsl_available, heads, head_dim, dtype, kv_heads, capability):
    monkeypatch.setattr(cute, "device_runs_sm100_kernels", lambda device: arch.runs_sm100_kernels(capability))
    monkeypatch.setattr(arch, "cutedsl_targets_rubin", lambda: False)
    with FakeTensorMode():
        query = torch.empty(1, heads, 8, head_dim, device="cuda", dtype=dtype)
    assert _select_backend(query, None, kv_heads == 1, num_keys=6) == "triton"
    cutedsl_available.assert_not_called()


def test_compiled_fallback_keeps_unsupported_head_counts_dynamic(cuda_inputs):
    query = cuda_inputs["query"].new_empty((1, 129, 8, 512))
    torch._dynamo.mark_dynamic(query, 1, min=129, max=256)
    compiled = torch.compile(gather_attn, backend="eager", fullgraph=True, dynamic=True)
    out = compiled(query, None, cuda_inputs["sparse_kv"], cuda_inputs["kv_indices"], sliding_window_size=0)
    assert out.shape == query.shape


@pytest.mark.parametrize("rope_dim", [0, 64], ids=["bare", "paired"])
@pytest.mark.parametrize("constraint", ["missing_cutedsl", "empty_keys"])
def test_auto_fallback_selects_triton(cuda_inputs, cutedsl_available, constraint, rope_dim):
    if constraint == "missing_cutedsl":
        cutedsl_available.return_value = False
    num_keys = 0 if constraint == "empty_keys" else 6
    query = cuda_inputs["query"]
    rope = query[..., :rope_dim] if rope_dim else None
    assert _select_backend(query, cuda_inputs["attention_sink"], True, num_keys=num_keys, query_rope=rope) == "triton"
    if constraint != "missing_cutedsl":
        cutedsl_available.assert_not_called()


@pytest.mark.parametrize("rope_dim", [0, 64], ids=["bare", "paired"])
@pytest.mark.parametrize("backend", [None, "triton", "cute"])
def test_fused_fake_outputs_have_no_cpu_bookkeeping(cuda_inputs, cutedsl_available, backend, rope_dim):
    """Common output metadata is CUDA-only, so Inductor can capture the opaque boundary."""
    options = None if backend is None else {"backend": backend}
    inputs = cuda_inputs.copy()
    if rope_dim:
        for name in ("query", "local_kv", "sparse_kv"):
            tensor = inputs[name]
            inputs[name] = RopePair(tensor, torch.empty_like(tensor[..., :rope_dim]))
    kwargs = {"scale": 0.0625} if rope_dim else {}
    result = gather_attn(**inputs, **kwargs, kernel_options=options)
    assert result.shape == cuda_inputs["query"].shape
    assert result.device == cuda_inputs["query"].device


@pytest.mark.parametrize("backend", [None, "cute", "triton"])
def test_backend_request_is_forwarded(cuda_inputs, monkeypatch, backend):
    query = cuda_inputs["query"]
    launch = Mock(return_value=(query, None))
    select = Mock(return_value="cute")
    monkeypatch.setattr(api, "_select_backend", select)
    monkeypatch.setattr(api, "fused_gather_attn", launch)
    options = None if backend is None else {"backend": backend}
    assert gather_attn(**cuda_inputs, kernel_options=options) is query
    assert launch.call_args.kwargs["backend"] == (backend or "cute")
    assert select.call_count == (1 if backend is None else 0)


@pytest.mark.parametrize("recompute", [True, False])
def test_auto_fallback_reserves_only_triton_tape(monkeypatch, recompute):
    """A Triton fallback must not retain the GB-sized CuTe tape it will never consume."""
    monkeypatch.setattr(cute, "_environment_supported", lambda *args: False)
    saved = []

    def save(tensor):
        saved.append(tensor)
        return tensor

    with FakeTensorMode(), torch.autograd.graph.saved_tensors_hooks(save, lambda x: x):
        q = torch.empty(1, 128, 8192, 512, device="cuda", dtype=torch.bfloat16, requires_grad=True)
        kv = torch.empty(1, 1, 8192, 512, device="cuda", dtype=torch.bfloat16)
        indices = torch.empty(1, 8192, 32, device="cuda", dtype=torch.int32)
        gather_attn(
            q,
            kv,
            kv,
            indices,
            sliding_window_size=512,
            kernel_options={"bwd_recompute_p": recompute},
        )
    maps = [t for t in saved if t.dtype == torch.int32 and t.ndim == 2]
    assert len(maps) == 2
    assert all(t.device.type == "cuda" for t in saved)
    assert sum(t.numel() * t.element_size() for t in maps) == (8192 * 32 + 8192 + 1) * 4
    # Q, local KV, sparse KV, output only: no additional BF16 CuTe KV/residual/P buffers.
    assert sum(t.dtype == torch.bfloat16 for t in saved) == 4


@pytest.mark.parametrize("tokens,offset_dtype", [(2**30 - 1, torch.int32), (2**30, torch.int64)])
def test_reverse_map_tape_widths(tokens, offset_dtype):
    from attn_gym.sparse.gather_attn.impl.ops import _gather_attn_fwd_op

    with FakeTensorMode():
        q = torch.empty(1, 1, tokens, 16, device="cuda")
        kv = torch.empty(1, 1, 7, 16, device="cuda")
        indices = torch.empty(1, tokens, 2, dtype=torch.int32, device="cuda")
        _, _, (queries, offsets) = _gather_attn_fwd_op(
            q, kv, None, indices, None, None, None, 0, True, 1.0, True, "triton", autotune=False
        )
    assert (queries.dtype, offsets.dtype) == (torch.int32, offset_dtype)


def test_reference_implementation_is_honored(cuda_inputs, cutedsl_available, monkeypatch):
    from attn_gym.sparse.gather_attn.impl import reference

    query = cuda_inputs["query"]
    launch = Mock(return_value=(query, None))
    monkeypatch.setattr(reference, "gather_attn", launch)
    assert gather_attn(**cuda_inputs, impl=Impl.REFERENCE) is query
    launch.assert_called_once()
    cutedsl_available.assert_not_called()


def test_invalid_inputs_are_not_hidden(cuda_inputs, cutedsl_available):
    """Backend selection reads metadata before the forward operator checks it, so a malformed
    call may probe CuTeDSL; whichever backend it picks, the operator still reports the input."""
    with pytest.raises(ValueError, match="sliding_window_size must be non-negative"):
        gather_attn(**cuda_inputs, sliding_window_size=-1)


def test_missing_cutedsl_import(monkeypatch):
    monkeypatch.setitem(sys.modules, "cutlass.cute", None)
    assert not cute._cutedsl_available()


def test_singleton_strided_sink_supported_by_cute(cuda_inputs, cutedsl_available):
    query = cuda_inputs["query"][:, :1]
    sink = cuda_inputs["attention_sink"][::2][:1]
    assert sink.is_contiguous() and sink.stride(0) == 2
    assert _select_backend(query, sink, True, num_keys=6) == "cute"


def test_reference_does_not_require_kernel_dependencies():
    """Importing the shared schemas must not import Triton, CuTeDSL, or flash_attn for CPU users."""
    import subprocess

    subprocess.run(
        [
            sys.executable,
            "-c",
            """
import sys
import torch
sys.modules['triton'] = None
sys.modules['cutlass'] = None
sys.modules['flash_attn'] = None
from attn_gym.sparse import gather_attn
q = torch.ones(1, 1, 1, 2)
indices = torch.zeros(1, 1, 1, dtype=torch.int32)
actual = gather_attn(q, q, q, indices, sliding_window_size=0, impl='reference')
torch.testing.assert_close(actual, q)
""",
        ],
        check=True,
        capture_output=True,
        text=True,
        timeout=30,
    )


@pytest.mark.parametrize(
    "heads,head_dim", [(32, 192), (64, 256), (65536, 64)], ids=["mqa_d192", "mqa_d256", "mqa_h65536"]
)
def test_auto_promotes_bare_shared_mqa_triton_fallbacks_to_cute(cutedsl_available, monkeypatch, heads, head_dim):
    """Bare BF16 shared-KV MQA at D in {192, 256} or H > 65535 auto-routes to CuTe on SM100/103/107."""
    with FakeTensorMode():
        q = torch.empty(1, heads, 8, head_dim, device="cuda", dtype=torch.bfloat16)
        k = torch.empty(1, 1, 16, head_dim, device="cuda", dtype=torch.bfloat16)
        idx = torch.empty(1, 8, 4, device="cuda", dtype=torch.int32)
        launch = Mock(return_value=(q, None))
        monkeypatch.setattr(api, "fused_gather_attn", launch)
        assert gather_attn(q, None, k, idx, sliding_window_size=0) is q
        assert launch.call_args.kwargs["backend"] == "cute"


def test_bare_shared_mqa_d256_bwd_recompute_p_false_keeps_triton_auto(cutedsl_available, monkeypatch):
    """Auto-promotion does not break callers passing bwd_recompute_p=False on bare MQA D=256."""
    with FakeTensorMode():
        q = torch.empty(1, 64, 8, 256, device="cuda", dtype=torch.bfloat16)
        k = torch.empty(1, 1, 16, 256, device="cuda", dtype=torch.bfloat16)
        idx = torch.empty(1, 8, 4, device="cuda", dtype=torch.int32)
        launch = Mock(return_value=(q, None))
        monkeypatch.setattr(api, "fused_gather_attn", launch)
        gather_attn(q, None, k, idx, sliding_window_size=0, kernel_options={"bwd_recompute_p": False})
        assert launch.call_args.kwargs["backend"] == "triton"


def test_h_gt_65535_grouped_auto_promotes_to_cute(cutedsl_available, monkeypatch):
    """H > 65535 auto-promotes to CuTe general even for GQA / separate-value inputs."""
    with FakeTensorMode():
        q = torch.empty(1, 65536, 1, 64, device="cuda", dtype=torch.bfloat16)
        k = torch.empty(1, 16, 4, 64, device="cuda", dtype=torch.bfloat16)
        v = torch.empty(1, 16, 4, 64, device="cuda", dtype=torch.bfloat16)
        idx = torch.empty(1, 1, 2, device="cuda", dtype=torch.int32)
        launch = Mock(return_value=(q, None))
        monkeypatch.setattr(api, "fused_gather_attn", launch)
        gather_attn(q, None, k, idx, sliding_window_size=0, sparse_v=v)
        assert launch.call_args.kwargs["backend"] == "cute"
