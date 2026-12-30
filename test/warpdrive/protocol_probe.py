"""Host-side compilation for protocol tests; each test module owns its traced role code."""

import warnings
from collections.abc import Callable

import cutlass
from cutlass import cute

from attn_gym.warpdrive import WarpSpecialized
from attn_gym.warpdrive.cache import compile_tvm_ffi, jit_cache, make_fake_compact_tensor


def probe_args():
    return make_fake_compact_tensor(cutlass.Int32, (1,), assumed_align=4), cutlass.Int32(1)


def trace_probe(op: WarpSpecialized) -> None:
    """Run the real role trace and protocol checks, without building PTX or a loadable kernel."""
    cute.compile[cute.GPUArch("sm_100a")].to_precompiled_mlir(op, *probe_args(), cute.runtime.make_fake_stream())


@jit_cache
def compile_probe(op: WarpSpecialized) -> Callable:
    """Compile a probe taking an unused one-element int32 tensor and a runtime int32 count."""
    return compile_tvm_ffi(op, *probe_args(), name=f"warpdrive_{type(op).__name__.lower()}")


def compile_quietly(
    op: WarpSpecialized, build: Callable[[WarpSpecialized], Callable | None] = trace_probe
) -> tuple[Callable | None, list[str]]:
    """Capture alias warnings. Trace only unless the caller supplies a kernel build."""
    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("always")
        fn = build(op)
    return fn, [str(w.message) for w in caught if "alias diagnostic" in str(w.message)]
