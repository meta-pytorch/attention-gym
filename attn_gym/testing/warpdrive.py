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
    """Record work counts from the shared forward and the given driver's backward. Copy the count
    on the launch stream right after the launch: the cell is part of the call's scratch."""
    from attn_gym.linear._delta_rule.warpdrive.drivers import forward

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

    monkeypatch.setattr(forward, "run_warmup_forward", recording(forward.run_warmup_forward))
    monkeypatch.setattr(driver, "run_warmup_backward", recording(driver.run_warmup_backward))
    return counts


def poison_chain_scratch(monkeypatch: pytest.MonkeyPatch, driver) -> list[tuple[str, set[str]]]:
    """Poison scratch in the shared forward and the given driver's backward with 0xFF (NaN, -1).
    Record each chain's direction and saved piece states. Leave backward inputs intact."""
    from attn_gym.linear._delta_rule.warpdrive.drivers import forward as fwd

    bind, allocate, chains = fwd.chain_launch, driver.chain_buffers, []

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

    monkeypatch.setattr(fwd, "chain_launch", forward)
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
