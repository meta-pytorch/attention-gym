"""Which CUDA devices run the SM100-family (tcgen05) CuTeDSL and warpdrive kernels."""

import functools
import re
from importlib.metadata import PackageNotFoundError, version

import torch

# Datacenter Blackwell (SM100, SM103) and Rubin (SM107) share the tcgen05 MMA, tensor memory,
# and TMA programming model that the CuTeDSL and warpdrive kernels are written against.
_SM100_FAMILY = frozenset(((10, 0), (10, 3), (10, 7)))
_RUBIN = (10, 7)
# CuTeDSL 4.8 added the sm_107a target; older versions cannot compile for Rubin.
_RUBIN_MIN_CUTEDSL = (4, 8)

SM100_KERNELS_REQUIREMENT = "an SM100-family GPU (SM100, SM103, or SM107 with CuTeDSL 4.8+)"


@functools.lru_cache(maxsize=8)
def get_device_properties(device: torch.device | int) -> torch.cuda._CudaDeviceProperties:
    """Return cached CUDA properties for a device or device ordinal."""
    return torch.cuda.get_device_properties(device)


@functools.cache
def cutedsl_targets_rubin() -> bool:
    """Return whether the installed CuTeDSL can compile for SM107 (without importing it)."""
    try:
        installed = version("nvidia-cutlass-dsl")
    except PackageNotFoundError:
        return False
    release = re.match(r"(\d+)\.(\d+)", installed)
    return release is not None and tuple(map(int, release.groups())) >= _RUBIN_MIN_CUTEDSL


def runs_sm100_kernels(capability: tuple[int, int] | None) -> bool:
    """Return whether a CUDA capability runs the SM100-family kernels.

    ROCm builds always return False so AMD architectures (e.g. ``gfx1030``, which reports
    capability ``(10, 3)``) never collide with NVIDIA SM100-family targets. Rubin qualifies
    only when the installed CuTeDSL can target it; otherwise it keeps the portable paths.
    """
    if torch.version.hip is not None:
        return False
    if capability == _RUBIN:
        return cutedsl_targets_rubin()
    return capability in _SM100_FAMILY


@functools.lru_cache(maxsize=8)
def device_runs_sm100_kernels(device: torch.device | int) -> bool:
    """Check a CUDA device already known to be available on the launch path."""
    properties = get_device_properties(device)
    return runs_sm100_kernels((properties.major, properties.minor))


def cuda_runs_sm100_kernels(device: torch.device | int | None = None) -> bool:
    """Return whether CUDA is available and ``device`` (default: the current one) runs the
    SM100-family kernels. An indexed CUDA device of an initialized runtime, which a CUDA
    tensor's device is, takes the cached per-device answer (``device_runs_sm100_kernels``)
    except while compiling, where Dynamo traces the uncached query instead of the cache."""
    if (
        not torch.compiler.is_compiling()
        and isinstance(device, torch.device)
        and device.type == "cuda"
        and device.index is not None
        and torch.cuda.is_initialized()
    ):
        return device_runs_sm100_kernels(device)
    return torch.cuda.is_available() and runs_sm100_kernels(torch.cuda.get_device_capability(device))
