"""A pickleable fake compiler shared by the compiler-process and tuning tests.

Their cache fixtures (``isolated_cache``, ``reset_compile_target``) live in ``test/conftest.py``.
"""

from __future__ import annotations

import os
import time
from pathlib import Path
from typing import TYPE_CHECKING, Any, NamedTuple

from attn_gym.warpdrive.cache import jit as cute_cache
from attn_gym.warpdrive.cache._key import canonical_key

if TYPE_CHECKING:
    from collections.abc import Iterable

    import pytest

_DRIVER_LOG_ENV = "ATTN_GYM_TEST_CUTE_DRIVER_LOG"
_DRIVER_READY_ENV = "ATTN_GYM_TEST_CUTE_DRIVER_READY"
_DRIVER_EXPECTED_ENV = "ATTN_GYM_TEST_CUTE_DRIVER_EXPECTED"


class CompileConfig(NamedTuple):
    """Typed static config used across the compiler-process boundary."""

    variant: str
    timing: float


class FakeCompiled:
    """Minimal compiled callable that exports a loadable test artifact."""

    def __init__(self, value: str):
        self.value = value

    def __call__(self) -> str:
        return self.value

    def export_to_c(self, object_file_path: str, function_name: str) -> None:
        Path(object_file_path).write_text(f"{function_name}:{self.value}")


def forbid_canonical_keys(monkeypatch: pytest.MonkeyPatch) -> None:
    """Fail any later ``get_or_build`` or ``jit_cache`` lookup that canonicalizes its arguments,
    which a warm launch of typed-key arguments never does."""
    from attn_gym.warpdrive import kernel  # imports CuTeDSL, which CPU-only tests lack

    def canonicalized(*args, **kwargs):
        raise AssertionError("a warm launch canonicalized its arguments")

    monkeypatch.setattr(kernel, "canonical_key", canonicalized)
    monkeypatch.setattr(cute_cache, "_make_runtime_key", canonicalized)


def typed_canonical_key(value: Any) -> Any:
    """The canonical key with every leaf's type spelled out, so 1 and True or 0.0 and -0.0
    differ, as they do in the pickled keys."""

    def typed(part):
        if type(part) is tuple:
            return tuple(map(typed, part))
        return (type(part).__module__, type(part).__qualname__, repr(part))

    return typed(canonical_key(value))


def assert_runtime_keys_consistent(values: Iterable[Any]) -> None:
    """Every value takes a typed in-memory key (``fast_key``), and values sharing one have equal
    canonical keys: a type implementing ``__cute_runtime_key__`` covers every static choice."""
    canonical_by_key: dict[Any, set] = {}
    for value in values:
        key = cute_cache.fast_key(value)
        assert key is not None, f"{value!r} has no typed key"
        canonical_by_key.setdefault(key, set()).add(typed_canonical_key(value))
    merged = [canonical for canonical in canonical_by_key.values() if len(canonical) > 1]
    assert not merged, merged


def load_fake_compiled(path: Path) -> FakeCompiled:
    """Load the test artifact format written by ``FakeCompiled``."""
    function_name, separator, value = path.read_text().partition(":")
    if separator != ":" or function_name != cute_cache.EXPORT_FUNCTION_NAME:
        raise RuntimeError("corrupt test artifact")
    return FakeCompiled(value)


def record_worker_compiles(tmp_path: Path, monkeypatch: pytest.MonkeyPatch, *, concurrent: int = 0) -> Path:
    """Log each compile; optionally require ``concurrent`` calls to reach the compiler together."""
    log_path = tmp_path / "compiles.log"
    monkeypatch.setenv(_DRIVER_LOG_ENV, str(log_path))
    if concurrent:
        monkeypatch.setenv(_DRIVER_READY_ENV, str(tmp_path / "ready"))
        monkeypatch.setenv(_DRIVER_EXPECTED_ENV, str(concurrent))
    return log_path


@cute_cache.jit_cache
def compile_test_variant(config: CompileConfig) -> FakeCompiled:
    """Importable fake compiler used to exercise the fresh compiler process."""
    ready_directory = os.getenv(_DRIVER_READY_ENV)
    expected = int(os.getenv(_DRIVER_EXPECTED_ENV, "0"))
    if ready_directory and expected:
        ready_path = Path(ready_directory)
        ready_path.mkdir(parents=True, exist_ok=True)
        (ready_path / f"{config.variant}-{os.getpid()}.ready").touch()
        deadline = time.monotonic() + 10
        while len(list(ready_path.glob("*.ready"))) < expected:
            if time.monotonic() >= deadline:
                raise RuntimeError("compiler workers did not run concurrently")
            time.sleep(0.01)

    log_path = os.getenv(_DRIVER_LOG_ENV)
    if log_path:
        with Path(log_path).open("a") as log:
            log.write(f"{os.getpid()},{os.getppid()},{config.variant},{os.getenv('CUTE_DSL_ARCH', '')}\n")
    return FakeCompiled(config.variant)
