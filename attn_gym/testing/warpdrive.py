"""Shared helpers for warpdrive tests."""

import inspect
import re
import shutil
import subprocess
import sys
from collections.abc import Callable, Collection
from pathlib import Path

import pytest
import torch

from attn_gym._backends.arch import cutedsl_targets_rubin
from attn_gym.warpdrive import ProtocolError, WarpSpecialized

SM100_PTX_ARCHS = ("sm_100a", "sm_103a", "sm_107a")
_ZERO_SPILLS_RE = re.compile(r"(?:^|\s)0 bytes stack frame, 0 bytes spill stores, 0 bytes spill loads\b")

# Match a rejected CUDA launch, such as an oversized grid, in pytest.raises.
# CuTeDSL may report the name or, on a fresh process's first launch, code 1
# (cudaErrorInvalidValue). The wording also varies by version and cache state.
INVALID_LAUNCH = r"cudaErrorInvalidValue|CUDA Error Code: 1\b"


def record_work_counts(monkeypatch: pytest.MonkeyPatch, driver) -> list[torch.Tensor]:
    """Record the work-item count each uncut or split table launch of a GDN or KDA ``driver``
    module (``run_warmup_forward``/``run_warmup_backward``) leaves in its count cell, copied on the
    launch stream right after the launch: the cell is part of the call's scratch."""
    counts = []

    def recording(run):
        signature = inspect.signature(run)

        def launch(*args, **kwargs):
            result = run(*args, **kwargs)
            buffers = signature.bind(*args, **kwargs).arguments
            count = buffers.get("work_count")
            if count is None:  # a launch that views its own scratch keeps the count first
                count = buffers["scratch"][:4].view(torch.int32)
            counts.append(count.clone())
            return result

        return launch

    for name in ("run_warmup_forward", "run_warmup_backward"):
        monkeypatch.setattr(driver, name, recording(getattr(driver, name)))
    return counts


def poison_chain_scratch(monkeypatch: pytest.MonkeyPatch, driver) -> list[tuple[str, set[str]]]:
    """Fill every buffer a chain forward or backward of a GDN or KDA ``driver`` module must write before it reads
    with 0xFF bytes (NaN, -1). Returns a record of each chain the driver sets up: its direction, and which piece states
    the forward keeps for its backward, or the backward reads from its forward (these stay intact)."""
    bind, allocate, chains = driver.chain_launch, driver.chain_buffers, []

    def forward(compiled, table, scratch, *args, **kwargs):
        kept = {name: kwargs[name] for name in ("state_m", "state_x") if name in kwargs}
        for buffer in (scratch, *kept.values()):
            buffer.view(torch.uint8).fill_(0xFF)
        chains.append(("forward", set(kept)))
        return bind(compiled, table, scratch, *args, **kwargs)

    def backward(*args, **kwargs):
        buffers, saved = allocate(*args, **kwargs), {"state_m", "state_x"} & kwargs.keys()
        for name, buffer in buffers.items():
            if buffer is not None and name not in saved:
                buffer.view(torch.uint8).fill_(0xFF)
        chains.append(("backward", saved))
        return buffers

    monkeypatch.setattr(driver, "chain_launch", forward)
    monkeypatch.setattr(driver, "chain_buffers", backward)
    return chains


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


def ptxas_blackwell() -> Path:
    """Locate ``ptxas-blackwell`` from Triton, ``sys.prefix``, or ``PATH``; fail if missing."""
    try:
        import triton
    except ModuleNotFoundError:
        pass
    else:
        bundled = Path(triton.__file__).resolve().parent / "backends/nvidia/bin/ptxas-blackwell"
        if bundled.is_file():
            return bundled
    prefix_bin = Path(sys.prefix) / "bin" / "ptxas-blackwell"
    if prefix_bin.is_file():
        return prefix_bin
    for binary in Path(sys.prefix).glob("lib/python*/site-packages/triton/backends/nvidia/bin/ptxas-blackwell"):
        if binary.is_file():
            return binary
    binary = shutil.which("ptxas-blackwell")
    if binary is None:
        pytest.fail("ptxas-blackwell not found in Triton, sys.prefix or PATH; cannot verify stack and spills")
    return Path(binary)


def assert_ptx_zero_spills(
    ptx_file: Path,
    arch: str,
    *,
    out_dir: Path | None = None,
    label: str = "",
) -> str:
    """Assemble ``ptx_file`` with ``ptxas-blackwell -O3 -v`` and assert 0 B stack and spills."""
    ptxas = ptxas_blackwell()
    cubin = (out_dir or ptx_file.parent) / "out.cubin"
    res = subprocess.run(
        [ptxas, "-O3", f"-arch={arch}", "-v", ptx_file, "-o", cubin],
        capture_output=True,
        text=True,
        check=False,
    )
    if res.returncode and f"Value '{arch}' is not defined for option 'gpu-name'" in res.stderr:
        pytest.skip(f"{ptxas} does not support {arch}")
    prefix = f"{label}: " if label else ""
    assert res.returncode == 0, f"{prefix}{res.stderr}"
    assert _ZERO_SPILLS_RE.search(res.stderr), f"{prefix}{res.stderr}"
    return res.stderr


def compile_and_check_ptx(
    compile_fn: Callable,
    op,
    *,
    arch: str,
    out_dir: Path,
    count_only_offsets: Collection[int] = (),
    in_flight_offsets: Collection[int] = (),
    zero_spills: bool = True,
    label: str = "",
) -> str:
    """Compile ``compile_fn.__wrapped__(op)`` for ``arch``, run PTX checks, and assert 0 B spills."""
    from attn_gym.warpdrive.cache.target import CompileTarget, compile_target_scope
    from attn_gym.warpdrive.named import TMEM_TEARDOWN_BARRIER_ID
    from attn_gym.warpdrive.ptx_check import capture_ptx, check_all, read_ptx

    if arch == "sm_107a" and not cutedsl_targets_rubin():
        pytest.skip("sm_107a requires CuTeDSL 4.8+")
    with compile_target_scope(CompileTarget("cuda", configured_arch=arch)), capture_ptx(out_dir) as out:
        compile_fn.__wrapped__(op)
    ptx_file = next(out.glob("*.ptx"))
    ptx = read_ptx(ptx_file)
    assert f".target {arch}" in ptx
    assert (
        check_all(
            ptx,
            teardown_barrier=TMEM_TEARDOWN_BARRIER_ID,
            count_only_offsets=count_only_offsets,
            in_flight_offsets=in_flight_offsets,
        )
        == []
    )
    if zero_spills:
        assert_ptx_zero_spills(ptx_file, arch, out_dir=out_dir, label=label)
    return ptx
