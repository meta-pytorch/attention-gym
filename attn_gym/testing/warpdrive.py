"""Shared helpers for warpdrive tests."""

import inspect
from collections.abc import Callable

import pytest
import torch

from attn_gym.warpdrive import ProtocolError, WarpSpecialized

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
