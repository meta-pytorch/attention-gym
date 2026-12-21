"""End-to-end checks for NOTE [Dead backward summaries] in ``piece_chain``."""

from __future__ import annotations

import pytest
import torch

pytest.importorskip("cutlass.cute", reason="the warpdrive backend requires CuTeDSL")

from attn_gym._backends.arch import cuda_runs_sm100_kernels
from attn_gym.linear import chunk_kda
from attn_gym.linear._delta_rule.warpdrive.drivers import kda, plan
from attn_gym.testing.kda import clone_kda_inputs, cumulative_sequence_offsets, make_gaussian_kda_inputs

pytestmark = pytest.mark.skipif(not cuda_runs_sm100_kernels(), reason="warpdrive KDA requires an SM100-family GPU")

# On a two-slot wave, these sequences get [3, 1, 2, 2] pieces of 1024 tokens.
MIXED, HEADS = (3072, 1024, 2048, 2048), 16


def _require_plan(lengths, mode):
    args = (sum(lengths), len(lengths), HEADS, 128, torch.device("cuda"))
    backward = kda.BackwardPlan.build(*args, with_entries=True)
    if plan.saved_states(kda.ForwardPlan.build(*args), backward, entries=True) != mode or (
        mode == "entries" and backward.chain.slots != 2 * len(lengths)
    ):
        pytest.skip(f"this GPU does not select the {mode} chain plan for {lengths}")


def _grads(inputs, lengths, d_output, d_final=None, *, uncut=False):
    leaves = clone_kda_inputs(inputs, requires_grad=True)
    output, final = chunk_kda(
        *leaves,
        cu_seqlens=cumulative_sequence_offsets(lengths),
        output_final_state=d_final is not None,
        kernel_options={"backend": "warpdrive", "autotune": False, "batch_invariant": uncut},
    )
    if d_final is None:
        return torch.autograd.grad(output, leaves, d_output)
    return torch.autograd.grad((output, final), leaves, (d_output, d_final))


@pytest.mark.parametrize("mode", ["entries", "chain", "rebuild"])
@pytest.mark.parametrize("with_final", [False, True], ids=["no-exit", "exit"])
def test_skipped_summaries_are_never_read(mode, with_final, monkeypatch):
    lengths = MIXED if mode == "entries" else (16384,)
    _require_plan(lengths, "entries" if mode == "entries" else "chain")
    if mode == "rebuild":
        monkeypatch.setattr(plan, "saved_states", lambda *args, **kwargs: None)
    inputs = make_gaussian_kda_inputs(sum(lengths), HEADS)
    state = torch.randn(len(lengths), HEADS, 128, 128, device="cuda")
    args = ((*inputs, state), lengths, torch.randn_like(inputs[2]), torch.randn_like(state) if with_final else None)
    clean = _grads(*args)
    saved_buffers = []
    allocate = kda.chain_buffers

    def poison(*args, backward, scratch=None, **saved):
        buffers = allocate(*args, backward=backward, scratch=scratch, **saved)
        if backward:
            saved_buffers.append(set(saved))
            for name in ("state_h", "state_m", "state_x", "state_g", "state_dx_end"):
                if buffers[name] is not None and saved.get(name) is None:
                    buffers[name].fill_(torch.nan)
        else:
            # A forward writes every piece state it saves and never reads the summaries it skips.
            for name in {"state_h", "state_m", *saved}:
                buffers[name].fill_(torch.nan)
        return buffers

    monkeypatch.setattr(kda, "chain_buffers", poison)
    poisoned = _grads(*args)
    expected = {"entries": {"state_x"}, "chain": {"state_x", "state_m"}, "rebuild": set()}
    assert saved_buffers == [expected[mode]]
    for got, want in zip(poisoned, clean, strict=True):
        assert torch.isfinite(want).all()
        assert torch.equal(got.view(torch.uint8), want.view(torch.uint8))


def test_an_overflowed_transition_without_a_final_cotangent_stays_unread():
    _require_plan(MIXED, "entries")
    inputs = make_gaussian_kda_inputs(sum(MIXED), HEADS)
    _, k, v, gate, beta = inputs
    d_output = torch.randn_like(v)
    # The final piece doubles one key direction every token, but sends no cotangent back.
    gate[:, -1024:], beta[:, -1024:], d_output[:, -1024:] = 0, 3, 0
    k[:, -1024:] = k[:, -1024:-1023].clone()
    grads = _grads(inputs, MIXED, d_output)
    prefix = _grads([t[:, :-1024] for t in inputs], (*MIXED[:-1], MIXED[-1] - 1024), d_output[:, :-1024], uncut=True)
    for got, want in zip(grads, prefix, strict=True):
        assert torch.isfinite(want).all()
        assert torch.equal(got[:, :-1024].view(torch.uint8), want.view(torch.uint8))


def test_non_finite_inputs_of_a_last_piece_still_reach_its_earlier_pieces():
    _require_plan(MIXED, "entries")
    inputs = make_gaussian_kda_inputs(sum(MIXED), HEADS)
    inputs[1][:, -1024, 3] = torch.nan
    d_output = torch.randn_like(inputs[2])
    chained, uncut = (_grads(inputs, MIXED, d_output, uncut=flag) for flag in (False, True))
    assert uncut[1][:, -2048:-1024, 3].isnan().any()  # dK of the preceding piece
    for got, want in zip(chained, uncut, strict=True):
        assert torch.equal(torch.isfinite(got), torch.isfinite(want))
