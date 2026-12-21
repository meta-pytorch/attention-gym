"""When public eager calls may run a registered operator's implementation directly."""

from concurrent.futures import ThreadPoolExecutor

import pytest
import torch
from torch._dispatch.python import enable_python_dispatcher
from torch._subclasses import fake_tensor
from torch._vmap_internals import _vmap
from torch.fx.experimental.proxy_tensor import make_fx
from torch.testing._internal.two_tensor import TwoTensor

from attn_gym._backends.dispatch import runs_eagerly

pytestmark = pytest.mark.skipif(not torch.cuda.is_available(), reason="direct calls run CUDA implementations")


@pytest.fixture
def plain() -> torch.Tensor:
    """A tensor that runs directly outside every mode, so each refusal below has one cause."""
    tensor = torch.ones(2, 2, device="cuda")
    assert runs_eagerly(tensor)
    return tensor


def _runs_eagerly_inside(transform, plain: torch.Tensor) -> bool:
    """Return the predicate as seen by a function that ``transform`` runs on ``plain``."""
    seen = []

    def probe(x):
        with torch._C.DisableTorchFunction():
            seen.append(runs_eagerly(x))
        return x + 1

    transform(probe, plain)
    (result,) = seen
    return result


def test_only_plain_tensors_and_parameters_run_eagerly_outside_modes(plain):
    """A Parameter wrapping a tensor subclass keeps the subclass's type, so it still dispatches,
    as does every call under a device context."""
    assert runs_eagerly(plain, torch.nn.Parameter(plain), None)
    wrapped = torch.nn.Parameter(TwoTensor(plain, plain.clone()))
    assert type(wrapped) is TwoTensor
    assert not runs_eagerly(plain, wrapped)
    with torch.device("cuda"):
        assert not runs_eagerly(plain)


@pytest.mark.parametrize("context", [torch.no_grad, torch.inference_mode, lambda: torch.autocast("cuda")])
def test_grad_modes_and_autocast_run_eagerly(plain, context):
    """The usual eager contexts keep the direct route, for tensors made before or inside them."""
    with context():
        assert runs_eagerly(plain, torch.ones(2, device="cuda"))


@pytest.mark.parametrize(
    "wrap",
    [
        torch._to_functional_tensor,
        torch._neg_view,
        lambda plain: torch._efficientzerotensor(2, device="cuda"),
        torch.Tensor.to_sparse,
        lambda plain: torch.nested.nested_tensor([plain]),
        torch.Tensor.cpu,
    ],
    ids=["functional", "negative", "zero", "sparse", "nested", "cpu"],
)
def test_other_tensor_kinds_run_the_dispatcher(plain, wrap):
    """These are plain ``Tensor``s by type; only their dispatch keys tell them apart."""
    tensor = wrap(plain)
    assert type(tensor) is torch.Tensor
    assert not runs_eagerly(tensor)


@pytest.mark.skipif(not hasattr(fake_tensor, "CppFakeTensorMode"), reason="PyTorch has no C++ fake tensors")
def test_cpp_fake_tensors_run_the_dispatcher(plain):
    """C++ fake tensors are plain ``Tensor``s without storage and their mode is not on the dispatch-mode
    stack; a direct launch would read a null pointer."""
    with fake_tensor.CppFakeTensorMode():
        fake = torch.empty(2, device="cuda")
        assert not runs_eagerly(plain)
    assert type(fake) is torch.Tensor
    assert not runs_eagerly(fake)


def test_profiling_all_threads_runs_the_dispatcher_on_other_threads(plain):
    """``profile_all_threads`` records operators on threads whose own profiler state is off."""
    config = torch.profiler._ExperimentalConfig(profile_all_threads=True)
    with (
        ThreadPoolExecutor(1) as pool,
        torch.profiler.profile(activities=[torch.profiler.ProfilerActivity.CPU], experimental_config=config),
    ):
        assert not pool.submit(runs_eagerly, plain).result()
    assert runs_eagerly(plain)


def test_functionalization_runs_the_dispatcher(plain):
    """Functionalization reroutes even plain tensors created before it was enabled."""
    torch._enable_functionalization(reapply_views=True)
    try:
        assert not runs_eagerly(plain)
    finally:
        torch._disable_functionalization()


def test_python_dispatcher_and_profiler_run_the_dispatcher(plain):
    with enable_python_dispatcher():
        assert not runs_eagerly(plain)
    with torch.profiler.profile(activities=[torch.profiler.ProfilerActivity.CPU]):
        assert not runs_eagerly(plain)


@pytest.mark.parametrize(
    "transform",
    [
        lambda f, x: make_fx(f, pre_dispatch=True)(x),
        lambda f, x: torch.jit._get_trace_graph(f, (x,)),
        lambda f, x: torch.func.vmap(f)(x),
        lambda f, x: _vmap(f)(x),
        lambda f, x: torch.func.vjp(f, x),
    ],
    ids=["pre_dispatch", "torchscript", "vmap", "legacy_vmap", "vjp"],
)
def test_tracers_and_transforms_run_the_dispatcher(plain, transform):
    """Pre-dispatch tracing records operators through a dispatch key even with torch functions
    disabled. The TorchScript tracer behind the legacy ONNX exporter and the legacy vmap behind
    batched gradients see only dispatched operators."""
    assert not _runs_eagerly_inside(transform, plain)
