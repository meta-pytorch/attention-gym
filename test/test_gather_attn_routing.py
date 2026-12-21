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


def test_compiled_graph_keeps_the_environment_probe_constant(monkeypatch):
    """torch.compile runs the probes once while tracing instead of tracing into them."""
    from attn_gym.sparse import _warpdrive_routing

    cute_probe = Mock(return_value=False)
    routing_probe = Mock(return_value=False)
    monkeypatch.setattr(cute, "device_runs_sm100_kernels", cute_probe)
    monkeypatch.setattr(_warpdrive_routing, "device_runs_sm100_kernels", routing_probe)

    @torch.compile(backend="eager", fullgraph=True)
    def branch(x):
        if cute._environment_supported(x.device) or _warpdrive_routing._device_runs_sm100(x.device):
            return x + 1
        return x - 1

    x = torch.zeros(2)
    for _ in range(2):
        torch.testing.assert_close(branch(x), x - 1)
    cute_probe.assert_called_once()
    routing_probe.assert_called_once()


@pytest.mark.parametrize("recorded", [True, False], ids=["train", "no-grad"])
@pytest.mark.parametrize("route", ["explicit", "unsupported-arch", "grouped"])
def test_triton_rejects_saved_probabilities_when_autograd_records(cuda_inputs, monkeypatch, route, recorded):
    """Triton has no saved-P backward. A call without a tape saves nothing, so it still runs."""
    options = {"bwd_recompute_p": False}
    if route == "explicit":
        options["backend"] = "triton"
    elif route == "unsupported-arch":
        monkeypatch.setattr(cute, "_environment_supported", lambda *args: False)
    else:
        # Separate values run on the grouped schedule, which takes narrower heads.
        narrow = {name: x[..., :256] for name, x in cuda_inputs.items() if name in ("query", "local_kv", "sparse_kv")}
        values = {"local_v": narrow["local_kv"].clone(), "sparse_v": narrow["sparse_kv"].clone()}
        cuda_inputs = {**cuda_inputs, **narrow, **values}
    query = cuda_inputs["query"].requires_grad_()
    with torch.set_grad_enabled(recorded):
        if recorded:
            with pytest.raises(ValueError, match=r"'triton' backend.*kernel_options\['bwd_recompute_p'\]=False"):
                gather_attn(**cuda_inputs, kernel_options=options)
        else:
            assert gather_attn(**cuda_inputs, kernel_options=options).shape == query.shape


def test_auto_fallback_reserves_only_triton_tape(monkeypatch):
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


def test_gather_attn_backward_ignores_post_forward_option_mutation(cuda_inputs, monkeypatch):
    """Mutating caller's kernel_options after forward must not alter backward's policy."""
    import importlib

    gather_impl = importlib.import_module("attn_gym.sparse.gather_attn.impl")
    ops = importlib.import_module("attn_gym.sparse.gather_attn.impl.ops")

    seen = []
    real_bwd = ops._gather_attn_bwd_op

    def spy_bwd(*args, **kwargs):
        # args[14] is backend, args[15] is bwd_recompute_p
        seen.append((args[14], args[15]))
        return real_bwd(*args, **kwargs)

    monkeypatch.setattr(ops, "_gather_attn_bwd_op", spy_bwd)
    monkeypatch.setattr(gather_impl, "_gather_attn_bwd_op", spy_bwd)
    options = {"backend": "triton", "bwd_recompute_p": True}
    query = cuda_inputs["query"].detach().requires_grad_()
    out = gather_attn(
        query, cuda_inputs["local_kv"], cuda_inputs["sparse_kv"], cuda_inputs["kv_indices"], kernel_options=options
    )
    options["backend"] = "cute"
    options["bwd_recompute_p"] = False
    out.sum().backward()
    assert seen == [("triton", True)]


def test_gather_attn_fake_clamps_sliding_window_to_tokens():
    """Fake metadata clamps sliding_window_size to query tokens, matching CuTe's forward tape."""
    from attn_gym.sparse.gather_attn.impl import ops

    batch, heads, tokens, dim = 1, 16, 4, 512
    q = torch.randn(batch, heads, tokens, dim, device="meta", dtype=torch.bfloat16)
    kv = torch.randn(batch, 1, tokens, dim, device="meta", dtype=torch.bfloat16)
    idx = torch.zeros(batch, tokens, 1, device="meta", dtype=torch.int32)
    _, _, state = ops._gather_attn_fwd_metadata(
        q,
        kv,
        kv,
        idx,
        None,
        None,
        None,
        sliding_window_size=256,
        share_kv=True,
        scale=1.0,
        needs_backward=True,
        backend="cute",
        bwd_recompute_p=False,
        autotune=False,
    )
    # state[1] is saved indices (*prefix, width); state[4] is saved P (*prefix, heads, width).
    # Clamped window min(256, 4) + 1 = 5 pads to width=128, not (256+1)->384.
    assert state[1].shape == (batch, tokens, 128)
    assert state[4].shape == (batch, tokens, heads, 128)


@pytest.mark.parametrize("threshold", [0.0, 6.0])
@pytest.mark.parametrize("route", ["explicit", "unsupported-arch", "grouped", "batch-invariant"])
def test_triton_rejects_explicit_rescale_threshold(cuda_inputs, monkeypatch, route, threshold):
    """Triton has no delayed rescaling, so any explicit rescale_threshold raises while omitted runs."""
    options = {"rescale_threshold": threshold}
    if route == "explicit":
        options["backend"] = "triton"
    elif route == "unsupported-arch":
        monkeypatch.setattr(cute, "_environment_supported", lambda *args: False)
    elif route == "batch-invariant":
        options["batch_invariant"] = True
    else:
        narrow = {name: x[..., :256] for name, x in cuda_inputs.items() if name in ("query", "local_kv", "sparse_kv")}
        values = {"local_v": narrow["local_kv"].clone(), "sparse_v": narrow["sparse_kv"].clone()}
        cuda_inputs = {**cuda_inputs, **narrow, **values}
    with torch.no_grad():
        with pytest.raises(ValueError, match=r"'triton' backend.*kernel_options\['rescale_threshold'\]"):
            gather_attn(**cuda_inputs, kernel_options=options)
        omitted = {k: v for k, v in options.items() if k != "rescale_threshold"}
        assert gather_attn(**cuda_inputs, kernel_options=omitted).shape == cuda_inputs["query"].shape


def test_cute_rejects_positive_rescale_threshold_when_ineligible(cuda_inputs, monkeypatch):
    """CuTe rejects explicit positive rescale_threshold on training or missing gather4 for H>64, and accepts H<=64 inference."""
    monkeypatch.setattr(cute, "_environment_supported", lambda *args: True)
    monkeypatch.setattr(cute, "_gather4_available", lambda: True)
    query = cuda_inputs["query"].detach().requires_grad_()
    with torch.enable_grad():
        with pytest.raises(ValueError, match=r"'cute' backend.*autograd.*kernel_options\['rescale_threshold'\]"):
            gather_attn(
                query,
                cuda_inputs["local_kv"],
                cuda_inputs["sparse_kv"],
                cuda_inputs["kv_indices"],
                kernel_options={"backend": "cute", "rescale_threshold": 6.0},
            )
        assert (
            gather_attn(
                query,
                cuda_inputs["local_kv"],
                cuda_inputs["sparse_kv"],
                cuda_inputs["kv_indices"],
                kernel_options={"backend": "cute", "rescale_threshold": 0.0},
            ).shape
            == query.shape
        )
    q_h64 = cuda_inputs["query"][:, :64].contiguous()
    with torch.enable_grad():
        q_h64_grad = q_h64.detach().requires_grad_()
        with pytest.raises(ValueError, match=r"'cute' backend.*autograd.*kernel_options\['rescale_threshold'\]"):
            gather_attn(
                q_h64_grad,
                cuda_inputs["local_kv"],
                cuda_inputs["sparse_kv"],
                cuda_inputs["kv_indices"],
                kernel_options={"backend": "cute", "rescale_threshold": 6.0},
            )
    with torch.no_grad():
        assert (
            gather_attn(
                q_h64,
                cuda_inputs["local_kv"],
                cuda_inputs["sparse_kv"],
                cuda_inputs["kv_indices"],
                kernel_options={"backend": "cute", "rescale_threshold": 6.0},
            ).shape
            == q_h64.shape
        )
        assert (
            gather_attn(
                q_h64,
                cuda_inputs["local_kv"],
                cuda_inputs["sparse_kv"],
                cuda_inputs["kv_indices"],
                kernel_options={"backend": "cute", "rescale_threshold": 0.0},
            ).shape
            == q_h64.shape
        )
        assert (
            gather_attn(**cuda_inputs, kernel_options={"backend": "cute", "rescale_threshold": 6.0}).shape
            == cuda_inputs["query"].shape
        )
        monkeypatch.setattr(cute, "_gather4_available", lambda: False)
        # 1-CTA H<=64 delayed rescaling does not require gather4.
        assert (
            gather_attn(
                q_h64,
                cuda_inputs["local_kv"],
                cuda_inputs["sparse_kv"],
                cuda_inputs["kv_indices"],
                kernel_options={"backend": "cute", "rescale_threshold": 6.0},
            ).shape
            == q_h64.shape
        )
        with pytest.raises(ValueError, match=r"'cute' backend.*kernel_options\['rescale_threshold'\]"):
            gather_attn(**cuda_inputs, kernel_options={"backend": "cute", "rescale_threshold": 6.0})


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


@pytest.mark.parametrize("recorded", [True, False], ids=["train", "no-grad"])
@pytest.mark.parametrize("route", ["explicit", "auto-d256", "auto-unequal"])
def test_general_cute_rejects_saved_probabilities_when_autograd_records(cutedsl_available, route, recorded):
    """General CuTe always recomputes probabilities; bwd_recompute_p=False raises under autograd, runs without."""
    with FakeTensorMode():
        if route == "auto-unequal":
            q = torch.empty(1, 16, 8, 192, device="cuda", dtype=torch.bfloat16)
            k = torch.empty(1, 2, 16, 192, device="cuda", dtype=torch.bfloat16)
            v = torch.empty(1, 2, 16, 128, device="cuda", dtype=torch.bfloat16)
            options = {"bwd_recompute_p": False}
        elif route == "auto-d256":
            q = torch.empty(1, 64, 8, 256, device="cuda", dtype=torch.bfloat16)
            k = torch.empty(1, 1, 16, 256, device="cuda", dtype=torch.bfloat16)
            v = None
            options = {"bwd_recompute_p": False}
        else:
            q = torch.empty(1, 16, 8, 128, device="cuda", dtype=torch.bfloat16)
            k = torch.empty(1, 2, 16, 128, device="cuda", dtype=torch.bfloat16)
            v = None
            options = {"backend": "cute", "bwd_recompute_p": False}
        idx = torch.empty(1, 8, 4, device="cuda", dtype=torch.int32)
        q = q.requires_grad_()
        with torch.set_grad_enabled(recorded):
            if recorded:
                with pytest.raises(
                    ValueError, match=r"'cute' general backend.*kernel_options\['bwd_recompute_p'\]=False"
                ):
                    gather_attn(q, None, k, idx, sliding_window_size=0, sparse_v=v, kernel_options=options)
            else:
                out = gather_attn(q, None, k, idx, sliding_window_size=0, sparse_v=v, kernel_options=options)
                assert out.shape == (1, q.shape[1], 8, v.shape[-1] if v is not None else q.shape[-1])


@pytest.mark.parametrize("threshold", [0.0, 6.0])
@pytest.mark.parametrize("route", ["explicit", "auto-d256", "auto-unequal"])
def test_general_cute_rejects_explicit_rescale_threshold(cutedsl_available, route, threshold):
    """General CuTe has no delayed rescaling, so any explicit rescale_threshold raises while omitted runs."""
    with FakeTensorMode():
        if route == "auto-unequal":
            q = torch.empty(1, 16, 8, 192, device="cuda", dtype=torch.bfloat16)
            k = torch.empty(1, 2, 16, 192, device="cuda", dtype=torch.bfloat16)
            v = torch.empty(1, 2, 16, 128, device="cuda", dtype=torch.bfloat16)
            options = {"rescale_threshold": threshold}
        elif route == "auto-d256":
            q = torch.empty(1, 64, 8, 256, device="cuda", dtype=torch.bfloat16)
            k = torch.empty(1, 1, 16, 256, device="cuda", dtype=torch.bfloat16)
            v = None
            options = {"rescale_threshold": threshold}
        else:
            q = torch.empty(1, 16, 8, 128, device="cuda", dtype=torch.bfloat16)
            k = torch.empty(1, 2, 16, 128, device="cuda", dtype=torch.bfloat16)
            v = None
            options = {"backend": "cute", "rescale_threshold": threshold}
        idx = torch.empty(1, 8, 4, device="cuda", dtype=torch.int32)
        with torch.no_grad():
            with pytest.raises(ValueError, match=r"'cute' general backend.*kernel_options\['rescale_threshold'\]"):
                gather_attn(q, None, k, idx, sliding_window_size=0, sparse_v=v, kernel_options=options)
            omitted = {k: v for k, v in options.items() if k != "rescale_threshold"}
            out = gather_attn(q, None, k, idx, sliding_window_size=0, sparse_v=v, kernel_options=omitted)
            assert out.shape == (1, q.shape[1], 8, v.shape[-1] if v is not None else q.shape[-1])


def test_h_gt_65535_grouped_auto_promotes_to_cute(cutedsl_available, monkeypatch):
    """H > 65535 auto-promotes to CuTe general even for GQA / separate-value inputs."""
    from types import SimpleNamespace

    from attn_gym.sparse.gather_attn.impl import routing as ga_routing

    monkeypatch.setattr(ga_routing, "get_device_properties", lambda *args: SimpleNamespace(major=10, minor=0))
    with FakeTensorMode():
        q = torch.empty(1, 65536, 1, 64, device="cuda", dtype=torch.bfloat16)
        k = torch.empty(1, 16, 4, 64, device="cuda", dtype=torch.bfloat16)
        v = torch.empty(1, 16, 4, 64, device="cuda", dtype=torch.bfloat16)
        idx = torch.empty(1, 1, 2, device="cuda", dtype=torch.int32)
        launch = Mock(return_value=(q, None))
        monkeypatch.setattr(api, "fused_gather_attn", launch)
        gather_attn(q, None, k, idx, sliding_window_size=0, sparse_v=v)
        assert launch.call_args.kwargs["backend"] == "cute"


def test_scalar_sparse_v_raises_validation_error_not_index_error(cuda_inputs):
    """Auto routing must not raise IndexError before operand validation sees a scalar sparse_v."""
    with pytest.raises(ValueError, match="sparse_v must match"):
        gather_attn(
            cuda_inputs["query"],
            None,
            cuda_inputs["sparse_kv"],
            cuda_inputs["kv_indices"],
            sliding_window_size=0,
            sparse_v=cuda_inputs["sparse_kv"].new_empty(()),
        )
