"""Where the persistent cache lives, whether it is on, and how small files are published to it.

Standard library only: ``_key`` needs it.
"""

from __future__ import annotations

import os
import tempfile
from collections.abc import Iterator
from contextlib import contextmanager
from pathlib import Path
from typing import BinaryIO

_cache_path: Path | None = None


def set_cache_path(path: str | os.PathLike[str] | None) -> None:
    """Store persistent artifacts under ``path``; ``None`` restores the environment default."""
    global _cache_path
    _cache_path = None if path is None else Path(path).expanduser()


def get_cache_path() -> Path:
    """Return the root directory used for persistent CuTeDSL artifacts."""
    if _cache_path is not None:
        return _cache_path
    configured = os.getenv("WARPDRIVE_CACHE_DIR")
    if configured:
        return Path(configured).expanduser()
    xdg_cache = os.getenv("XDG_CACHE_HOME")
    cache_home = Path(xdg_cache).expanduser() if xdg_cache else Path.home() / ".cache"
    return cache_home / "warpdrive"


def cache_enabled() -> bool:
    """False when ``CUTE_DSL_NO_CACHE`` is set to anything but 0/false/no/off (any case)."""
    value = os.getenv("CUTE_DSL_NO_CACHE")
    return value is None or value.lower() in {"0", "false", "no", "off"}


@contextmanager
def atomic_writer(destination: Path) -> Iterator[BinaryIO]:
    """Open a temporary file that replaces ``destination`` once the block succeeds."""
    destination.parent.mkdir(parents=True, exist_ok=True)
    fd, temporary_name = tempfile.mkstemp(
        prefix=f".{destination.stem}.", suffix=f".tmp{destination.suffix}", dir=destination.parent
    )
    try:
        with os.fdopen(fd, "wb") as artifact:
            yield artifact
        os.replace(temporary_name, destination)
    finally:
        Path(temporary_name).unlink(missing_ok=True)
