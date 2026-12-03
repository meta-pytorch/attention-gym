"""Inspect fresh PTX from a single-kernel test build, never an artifact from a cache hit."""

from collections.abc import Callable
from pathlib import Path

from attn_gym.warpdrive import WarpSpecialized
from attn_gym.warpdrive.ptx_check import capture_ptx, read_ptx


def dumped_ptx(directory: Path) -> str:
    (path,) = directory.glob("*.ptx")
    return read_ptx(path)


def compile_ptx(directory: Path, build: Callable, op: WarpSpecialized) -> str:
    with capture_ptx(directory):
        build.__wrapped__(op)
    return dumped_ptx(directory)
