"""Which CUDA capabilities run the SM100-family (tcgen05) kernels."""

from types import SimpleNamespace

import pytest
import torch

from attn_gym._backends import arch


@pytest.fixture(autouse=True)
def cuda_not_rocm(monkeypatch):
    monkeypatch.setattr(torch.version, "hip", None)


@pytest.fixture
def fresh_cutedsl_probe():
    arch.cutedsl_targets_rubin.cache_clear()
    yield
    arch.cutedsl_targets_rubin.cache_clear()


@pytest.fixture
def fresh_device_probe():
    arch.get_device_properties.cache_clear()
    arch.device_runs_sm100_kernels.cache_clear()
    yield
    arch.get_device_properties.cache_clear()
    arch.device_runs_sm100_kernels.cache_clear()


@pytest.mark.parametrize(
    ("capability", "expected"),
    [
        (None, False),
        ((9, 0), False),
        ((10, 0), True),
        ((10, 3), True),
        ((11, 0), False),
        ((12, 0), False),
    ],
)
def test_blackwell_runs_sm100_kernels(capability, expected):
    assert arch.runs_sm100_kernels(capability) is expected


@pytest.mark.usefixtures("fresh_cutedsl_probe")
@pytest.mark.parametrize(
    ("installed", "expected"),
    [
        ("4.6.2", False),
        ("4.7.0rc1", False),
        ("4.8rc1", True),
        ("4.8.0", True),
        ("4.10.0", True),
    ],
)
def test_rubin_runs_sm100_kernels_only_with_a_cutedsl_that_targets_it(monkeypatch, installed, expected):
    """CuTeDSL before 4.8 cannot compile sm_107a, so Rubin keeps the portable paths."""
    monkeypatch.setattr(arch, "version", lambda _package: installed)
    assert arch.runs_sm100_kernels((10, 7)) is expected


@pytest.mark.usefixtures("fresh_cutedsl_probe")
def test_rubin_keeps_portable_paths_without_cutedsl(monkeypatch):
    def missing(package):
        raise arch.PackageNotFoundError(package)

    monkeypatch.setattr(arch, "version", missing)
    assert not arch.runs_sm100_kernels((10, 7))


@pytest.fixture
def two_gpus(monkeypatch):
    """CUDA 0 is SM100 and CUDA 1 is SM90; the current device starts at 0."""
    capabilities = {0: (10, 0), 1: (9, 0)}
    current = [0]
    monkeypatch.setattr(torch.cuda, "is_available", lambda: True)
    monkeypatch.setattr(torch.cuda, "is_initialized", lambda: True)

    def index(device):
        if isinstance(device, torch.device):
            device = device.index
        return current[0] if device is None else device

    def properties(device):
        major, minor = capabilities[index(device)]
        return SimpleNamespace(major=major, minor=minor)

    monkeypatch.setattr(torch.cuda, "get_device_properties", properties)
    monkeypatch.setattr(torch.cuda, "get_device_capability", lambda device=None: capabilities[index(device)])
    arch.get_device_properties.cache_clear()
    arch.device_runs_sm100_kernels.cache_clear()
    yield current
    arch.get_device_properties.cache_clear()
    arch.device_runs_sm100_kernels.cache_clear()


def test_cuda_runs_sm100_kernels_answers_per_device_and_follows_the_current_one(two_gpus):
    assert arch.cuda_runs_sm100_kernels(torch.device("cuda", 0))
    assert not arch.cuda_runs_sm100_kernels(torch.device("cuda", 1))
    # An unindexed device names whichever device is current, so its answer is never cached.
    assert arch.cuda_runs_sm100_kernels(torch.device("cuda"))
    two_gpus[0] = 1
    assert not arch.cuda_runs_sm100_kernels(torch.device("cuda"))
    assert not arch.cuda_runs_sm100_kernels()
    assert arch.cuda_runs_sm100_kernels(torch.device("cuda", 0))


def test_cuda_runs_sm100_kernels_is_false_without_cuda(monkeypatch):
    monkeypatch.setattr(torch.cuda, "is_available", lambda: False)
    monkeypatch.setattr(torch.cuda, "is_initialized", lambda: False)
    assert not arch.cuda_runs_sm100_kernels(torch.device("cuda", 0))


@pytest.mark.usefixtures("fresh_cutedsl_probe")
@pytest.mark.parametrize("capability", [(10, 0), (10, 3), (10, 7)])
def test_rocm_never_runs_sm100_kernels(monkeypatch, capability):
    """ROCm capabilities such as gfx1030 (10, 3) must not collide with NVIDIA SM100-family targets."""
    monkeypatch.setattr(torch.version, "hip", "6.3.42131")
    monkeypatch.setattr(arch, "version", lambda _package: "4.8.0")
    assert not arch.runs_sm100_kernels(capability)


@pytest.mark.usefixtures("fresh_device_probe")
@pytest.mark.parametrize(("hip_version", "expected"), [(None, True), ("6.3.42131", False)])
def test_rocm_device_and_cuda_probes_return_false(monkeypatch, hip_version, expected):
    monkeypatch.setattr(torch.version, "hip", hip_version)
    monkeypatch.setattr(torch.cuda, "is_available", lambda: True)
    monkeypatch.setattr(torch.cuda, "get_device_capability", lambda _device=None: (10, 3))
    monkeypatch.setattr(torch.cuda, "get_device_properties", lambda _device: SimpleNamespace(major=10, minor=3))

    assert arch.cuda_runs_sm100_kernels() is expected
    assert arch.device_runs_sm100_kernels(0) is expected
