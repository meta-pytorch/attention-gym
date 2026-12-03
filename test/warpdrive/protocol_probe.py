"""Host-side compilation for protocol tests; each test module owns its traced role code."""

import warnings
from collections.abc import Callable

import cutlass

from attn_gym.warpdrive import WarpSpecialized
from attn_gym.warpdrive.cache import compile_tvm_ffi, jit_cache, make_fake_compact_tensor


@jit_cache
def compile_probe(op: WarpSpecialized) -> Callable:
    """Compile a probe taking an unused one-element int32 tensor and a runtime int32 count."""
    unused = make_fake_compact_tensor(cutlass.Int32, (1,), assumed_align=4)
    return compile_tvm_ffi(
        op, unused, cutlass.Int32(1), name=f"warpdrive_{type(op).__name__.lower()}"
    )


def compile_quietly(
    op: WarpSpecialized, build: Callable[[WarpSpecialized], Callable] = compile_probe
) -> tuple[Callable, list[str]]:
    """Return the compiled kernel and the alias diagnostic's warnings from this build."""
    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("always")
        fn = build(op)
    return fn, [str(w.message) for w in caught if "alias diagnostic" in str(w.message)]
