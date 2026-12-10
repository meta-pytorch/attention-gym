"""Mamba2 chooses a bounded wave from shapes, not packed offset contents."""

from importlib.util import find_spec
from pathlib import Path

import pytest
import torch


def test_prefix_cache_does_not_depend_on_adjoint_source():
    from attn_gym.warpdrive.cache._key import module_closure

    bundles = "attn_gym.linear._delta_rule.warpdrive.bundles"
    for name in ("mamba2_prefix", "mamba2_forward"):
        dependencies = {p.stem for p in module_closure(Path(find_spec(f"{bundles}.{name}").origin))}
        assert "mamba2_bprop_summary" not in dependencies
        # Only the output scan needs the full prefill; the prefix uses recompute's leaf math.
        assert ("mamba2_prefill" in dependencies) == (name == "mamba2_forward")


@pytest.mark.parametrize("backward", [False, True])
def test_low_occupancy_pack_chains(monkeypatch, backward):
    pytest.importorskip("cutlass.cute")
    from attn_gym.linear._delta_rule.warpdrive.drivers import plan
    from attn_gym.linear._delta_rule.warpdrive.drivers.mamba2_plan import mamba2_chain_plan

    monkeypatch.setattr(plan, "_num_sm", lambda device: 152)
    # Total packed tokens, sequences, heads. The low-B*H benchmark has just 16 uncut CTAs.
    args = (32768, 2, 8, torch.device("cuda"))
    split = mamba2_chain_plan(*args, backward=backward)
    assert split.chain == plan.PieceTable(18)
    # Too little serial work, or enough independent (sequence, head) tiles already.
    for tokens, seqs, heads in ((257, 2, 8), (8192, 4, 32), (16384, 8, 64), (32768, 8, 64)):
        assert not mamba2_chain_plan(tokens, seqs, heads, args[-1], backward=backward).chain
    # The same two-piece geometry can win or lose depending on how much serial work it saves.
    if backward:
        assert not mamba2_chain_plan(2048, 1, 64, args[-1], backward=True).chain
        assert mamba2_chain_plan(4096, 1, 64, args[-1], backward=True).chain == plan.PieceTable(2)


@pytest.mark.parametrize(
    ("tokens", "sequences", "heads", "chain"),
    [
        (2048, 1, 64, False),
        (4096, 1, 64, False),
        (8192, 1, 64, True),
        (32768, 1, 64, True),
        (32782, 4, 4, True),  # Ragged: lengths 1, 0, 32771, 7 plus 3 unused tokens.
        (16384, 4, 80, False),
        (16384, 4, 128, False),
        (16384, 5, 64, False),
    ],
)
def test_inference_chain_only_for_long_underfilled_prefills(monkeypatch, tokens, sequences, heads, chain):
    pytest.importorskip("cutlass.cute")
    from attn_gym.linear._delta_rule.warpdrive.drivers import plan
    from attn_gym.linear._delta_rule.warpdrive.drivers.mamba2_plan import mamba2_chain_plan

    monkeypatch.setattr(plan, "_num_sm", lambda device: 152)
    selected = mamba2_chain_plan(tokens, sequences, heads, torch.device("cuda"), backward=False, inference=True)
    assert selected.chain == (plan.PieceTable(2 * sequences) if chain else None)
    if selected.chain:
        assert selected.chain.slots * heads <= 152
