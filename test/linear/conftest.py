"""Fixtures shared by the linear-attention tests."""

import importlib

import pytest


@pytest.fixture
def mamba2_first_candidate(isolated_winners, monkeypatch):
    """Launch every Mamba2 Triton kernel over one candidate only, from empty caches.

    One candidate makes compile counts deterministic; emptying the winner and pinned-candidate
    caches keeps choices that other tests made over every candidate from launching other
    configurations. Each tuner keeps its first ``BP=32`` candidate, which ``prune_p_tiles``
    keeps for every head size.
    """
    from attn_gym._backends.triton.tune import TritonTuner

    for name in ("chunk_fwd", "chunk_bwd"):
        module = importlib.import_module(f"attn_gym.linear.mamba2.triton.{name}")
        for tuner in vars(module).values():
            if isinstance(tuner, TritonTuner):
                narrow = next(c for c in tuner._configs if c.kwargs["BP"] == 32)
                monkeypatch.setattr(tuner, "_configs", [narrow])
                monkeypatch.setattr(tuner, "_pinned_candidates", {})
