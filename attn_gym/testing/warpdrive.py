"""Shared host-only helpers for warpdrive tests."""

from collections.abc import Callable
from pathlib import Path

import pytest

from attn_gym.warpdrive import ProtocolError, WarpSpecialized
from attn_gym.warpdrive.named import TMEM_TEARDOWN_BARRIER_ID
from attn_gym.warpdrive.ptx_check import (
    capture_ptx,
    check_bulk_copies,
    check_tcgen05_sync,
    read_ptx,
)

# Match a rejected CUDA launch, such as an oversized grid, in pytest.raises.
# CuTeDSL may report the name or, on a fresh process's first launch, code 1
# (cudaErrorInvalidValue). The wording also varies by version and cache state.
INVALID_LAUNCH = r"cudaErrorInvalidValue|CUDA Error Code: 1\b"


def assert_state_pipeline_ptx(directory: Path, build, *args, **kwargs) -> None:
    """Check the freshly compiled kernel's raw TMEM handoffs, teardown and bulk stores."""
    with capture_ptx(directory):
        build.__wrapped__(*args, **kwargs)
    (artifact,) = directory.glob("*.ptx")
    ptx = read_ptx(artifact)
    findings = check_tcgen05_sync(ptx, teardown_barrier=TMEM_TEARDOWN_BARRIER_ID)
    findings += check_bulk_copies(ptx)
    assert not findings, "\n".join(f.describe() for f in findings)


def assert_checked_pipeline(
    op: WarpSpecialized, *, tma: tuple[str, ...] = (), waive_alias: tuple[str, str] | None = None
) -> None:
    """Check a traced build, allowing only a named overlap ordered by an unmodeled raw signal."""
    checks = op.checks()
    for name in tma:
        assert checks.channels[name].tma == "verified", op.describe()
    aliases = checks.aliases.copy()
    if waive_alias is not None:
        aliases.pop(waive_alias)
    assert "potential hazard" not in aliases.values(), op.describe()
    assert "missing fence" not in checks.fences.values(), op.describe()
    assert checks.liveness not in (None, "error", "possible deadlock"), op.describe()


def raises_protocol(match: str, fn: Callable[[], object]) -> None:
    with pytest.raises(Exception, match=match) as info:
        fn()
    assert isinstance(info.value, ProtocolError) or "ProtocolError" in repr(info.value)


def alias_section(op: WarpSpecialized) -> str:
    text = op.describe()
    return text[text.index("Alias diagnostic") :]


def status(op: WarpSpecialized, pair: str) -> str:
    """Alias status for ``pair``, written as ``"Y ~ X"`` in ``describe()``."""
    aliases = op.checks().aliases
    names = tuple(pair.split(" ~ "))
    assert names in aliases, alias_section(op)
    return aliases[names]
