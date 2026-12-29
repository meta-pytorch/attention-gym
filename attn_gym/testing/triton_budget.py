"""Check which Triton launches another GPU would select, and their on-chip memory needs.

``compile_only_for_target`` compiles launches for the emulated target without running them, so
a GB300 host can check which configurations an A10G (SM86) would select and whether they fit
its per-block limit, or whether Blackwell launches fit its shared and tensor memory.
"""

from collections import defaultdict
from collections.abc import Iterator
from contextlib import contextmanager
from dataclasses import dataclass, field
from unittest import mock

import torch
import triton
from triton import knobs
from triton.backends.compiler import GPUTarget
from triton.runtime.jit import JITFunction

from attn_gym._backends.arch import device_runs_sm100_kernels, get_device_properties
from attn_gym._backends.triton.tune import TritonTuner
from attn_gym._backends.tune import device_identity
from attn_gym.warpdrive.cache import get_compile_target


@dataclass
class Launch:
    """One host launch: a fixed config, or every config its autotuner may benchmark.

    ``shared`` (bytes) and ``tmem`` (tensor-memory columns, 0 without tcgen05) list each
    config's needs in the same order.
    """

    kernel: str
    shared: list[int] = field(default_factory=list)
    tmem: list[int] = field(default_factory=list)

    def fits(self, max_shared: int, max_tmem: float = float("inf")) -> bool:
        """Whether some config fits both limits, so tuning (or the fixed config) can run."""
        return any(shared <= max_shared and tmem <= max_tmem for shared, tmem in zip(self.shared, self.tmem))


class EmulatedDeviceProperties:
    """Real device properties with an emulated capability and shared-memory limit."""

    def __init__(self, properties, capability: tuple[int, int], max_shared_mem: int):
        self._properties = properties
        self.major, self.minor = capability
        self.shared_memory_per_block_optin = max_shared_mem

    def __getattr__(self, name: str):
        return getattr(self._properties, name)


@contextmanager
def emulate_device_dispatch(capability: tuple[int, int], max_shared_mem: int) -> Iterator[None]:
    """Make host dispatch see ``capability`` and ``max_shared_mem`` while compiling locally.

    ``torch.cuda.get_device_capability`` and ``get_device_properties`` report the emulated
    device. Triton derives its compile target from the capability, so it is pinned to the
    local GPU; kernels still run here. Winner keys use the emulated capability.
    """
    local_target = triton.runtime.driver.active.get_current_target()
    # TritonTuner keys winners by the process-wide compile target, discovered once from the
    # device properties; resolve it from the real device before they are emulated.
    get_compile_target()
    real_get_device_properties = torch.cuda.get_device_properties

    def device_properties(device=None):
        return EmulatedDeviceProperties(real_get_device_properties(device), capability, max_shared_mem)

    # Clear cached device facts before and after emulation to keep them from leaking across modes.
    def clear_device_caches() -> None:
        from attn_gym.linear._delta_rule.decode_dispatch import device_runs_decode_warpdrive

        get_device_properties.cache_clear()
        device_runs_sm100_kernels.cache_clear()
        device_runs_decode_warpdrive.cache_clear()
        device_identity.cache_clear()

    clear_device_caches()
    try:
        with (
            mock.patch.object(triton.runtime.driver.active, "get_current_target", return_value=local_target),
            mock.patch.object(torch.cuda, "get_device_capability", return_value=capability),
            mock.patch.object(torch.cuda, "get_device_properties", device_properties),
        ):
            yield
    finally:
        clear_device_caches()


def _skip_cubin_stage(*args):
    """Stop compile-only builds after PTX: shared and tensor memory are known after LLIR.

    Triton calls the hook without arguments for a cache-key suffix, which keeps these partial
    builds apart from real ones, and with the backend's stage table when building.
    """
    if not args:
        return "attn-gym-compile-only-ptx", "attn-gym-compile-only-ptx"
    stages = args[1]
    stages["cubin"] = lambda src, metadata: b""


@contextmanager
def compile_only_for_target(capability: tuple[int, int], max_shared_mem: int) -> Iterator[list[Launch]]:
    """Record Triton launches as compile-only builds for ``capability``.

    Host dispatch is emulated as in ``emulate_device_dispatch``, but kernels compile for the
    emulated target and never run: outputs stay unwritten and only the recorded shared memory
    is meaningful. Builds stop after PTX, so ptxas, the slowest stage, never runs and its
    rejections for the target go unchecked. Tuned and pinned ``TritonTuner`` launches record
    every candidate left after pruning.
    """
    target = GPUTarget("cuda", capability[0] * 10 + capability[1], 32)
    launches: list[Launch] = []
    active_autotune: list[Launch] = []
    replaced_caches: dict[JITFunction, dict] = {}
    original_jit_run = JITFunction.run

    def jit_run(self, *args, grid, warmup, **kwargs):
        # Compiled kernels and the target are cached per device; keep emulated builds apart.
        if self not in replaced_caches:
            replaced_caches[self] = self.device_caches
            self.device_caches = defaultdict(self.create_binder)
        kernel = original_jit_run(self, *args, grid=grid, warmup=True, **kwargs)
        launch = active_autotune[0] if active_autotune else Launch(self.__name__)
        launch.shared.append(kernel.metadata.shared)
        launch.tmem.append(getattr(kernel.metadata, "tmem_size", None) or 0)
        if not active_autotune:
            launches.append(launch)
        return kernel

    def launch_candidates(self, grid, bound):
        kernel = self.compile()
        launch = Launch(self.jit_function.__name__)
        active_autotune.append(launch)
        try:
            for candidate in self.configs(grid, bound):
                self.launch(kernel, candidate, grid, bound)
        finally:
            active_autotune.clear()
        launches.append(launch)

    def tuner_getitem(self, grid):
        # ``autotune`` stays required but is unused: both launches build every candidate.
        return lambda *args, autotune, **kwargs: launch_candidates(self, grid, self.bind(args, kwargs))

    try:
        with (
            emulate_device_dispatch(capability, max_shared_mem),
            mock.patch.object(JITFunction, "run", jit_run),
            mock.patch.object(knobs.runtime, "add_stages_inspection_hook", _skip_cubin_stage),
            mock.patch.object(TritonTuner, "__getitem__", tuner_getitem),
            mock.patch.object(triton.runtime.driver.active, "get_current_target", return_value=target),
        ):
            yield launches
    finally:
        for function, caches in replaced_caches.items():
            function.device_caches = caches
