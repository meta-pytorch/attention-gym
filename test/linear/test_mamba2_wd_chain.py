"""Stitch Mamba2's scalar summaries around independent FP64 piece interiors.

The interiors deliberately use torch rather than the training kernels: these tests isolate
whether a piece receives the right forward state and outgoing state cotangent. The uncut
oracle contracts the full causal matrix, independently of the 128-token summary schedule.
"""

from __future__ import annotations

import math
from dataclasses import dataclass
from itertools import accumulate, pairwise

import pytest
import torch
import torch.nn.functional as F

from attn_gym.linear._delta_rule.wd_support import NO_DT_LIMIT

TOKEN_INPUTS = ("x", "dt", "b", "c")
PARAM_INPUTS = ("a", "dt_bias")
DIFFERENTIABLE = (*TOKEN_INPUTS, *PARAM_INPUTS, "initial")


@dataclass(frozen=True)
class ChainResult:
    entries: torch.Tensor
    exits: torch.Tensor
    piece_offsets: list[int]
    slot_offsets: list[int]

    @classmethod
    def from_workspace(cls, workspace) -> ChainResult:
        buf = workspace.buffers
        return cls(
            buf["state_x"].cpu(),
            buf["state_dx_end"].cpu(),
            buf["cu_pieces"].tolist(),
            (buf["main_rows"] // workspace.heads).tolist(),
        )


def inputs_for(
    lengths: list[int],
    dtype: torch.dtype,
    *,
    heads: int = 3,
    groups: int = 1,
    slack: int = 19,
    softplus: bool = False,
) -> dict[str, torch.Tensor]:
    """Rounded IO, weak signed/positive gates and nonzero states, with poisoned capacity."""
    generator = torch.Generator().manual_seed(421)
    used = sum(lengths)
    capacity = used + slack

    def randn(*shape: int) -> torch.Tensor:
        return torch.randn(shape, generator=generator)

    inputs = {
        "x": (0.2 * randn(capacity, heads, 64)).to(dtype),
        "b": (0.2 * randn(capacity, groups, 128)).to(dtype),
        "c": (0.2 * randn(capacity, groups, 128)).to(dtype),
        "dt": -4.0 + 0.6 * randn(capacity, heads) if softplus else 0.006 + 0.012 * randn(capacity, heads),
        "a": -torch.linspace(0.25, 1.0, heads),
        "dt_bias": 0.1 * randn(heads) if softplus else 0.001 * randn(heads),
        "initial": 0.15 * randn(len(lengths), heads, 64, 128),
        "dpre": (0.2 * randn(capacity, heads, 64)).to(dtype),
        "terminal": 0.15 * randn(len(lengths), heads, 64, 128),
    }
    for name in (*TOKEN_INPUTS, "dpre"):
        inputs[name][used:] = float("nan")
    return inputs


def transformed_steps(
    inputs: dict[str, torch.Tensor],
    start: int,
    end: int,
    *,
    softplus: bool,
    limits: tuple[float, float],
) -> torch.Tensor:
    steps = inputs["dt"][start:end] + inputs["dt_bias"]
    if softplus:
        steps = F.softplus(steps)
    return steps if limits == NO_DT_LIMIT else steps.clamp(*limits)


def piece_reference(
    inputs: dict[str, torch.Tensor],
    start: int,
    end: int,
    initial: torch.Tensor,
    *,
    softplus: bool,
    limits: tuple[float, float],
) -> tuple[torch.Tensor, torch.Tensor]:
    """Differentiable full causal contraction; state is value-major ``[H,P,N]``."""
    x = inputs["x"][start:end]
    if start == end:
        return x.new_zeros(x.shape), initial
    steps = transformed_steps(inputs, start, end, softplus=softplus, limits=limits)
    prefix = (steps * inputs["a"]).cumsum(0)
    heads, groups = x.shape[1], inputs["b"].shape[1]
    b = inputs["b"][start:end].repeat_interleave(heads // groups, dim=1)
    c = inputs["c"][start:end].repeat_interleave(heads // groups, dim=1)
    length = end - start
    causal = torch.ones(length, length, dtype=torch.bool, device=x.device).tril()
    decay = (prefix.T[:, :, None] - prefix.T[:, None, :]).masked_fill(~causal, -math.inf)
    weights = decay.exp() * steps.T[:, None, :]
    scores = torch.einsum("thn,shn->hts", c, b)
    output = torch.einsum("hts,shp->thp", weights * scores, x)
    output = output + prefix.exp()[..., None] * torch.einsum("thn,hpn->thp", c, initial)
    written = x * (steps * (prefix[-1] - prefix).exp())[..., None]
    final = prefix[-1].exp()[:, None, None] * initial
    final = final + torch.einsum("thp,thn->hpn", written, b)
    return output, final


def uncut_reference(
    inputs: dict[str, torch.Tensor],
    lengths: list[int],
    *,
    softplus: bool,
    limits: tuple[float, float],
) -> dict[str, torch.Tensor]:
    leaves = {name: inputs[name].double().requires_grad_() for name in DIFFERENTIABLE}
    outputs, finals = [], []
    offsets = list(accumulate(lengths, initial=0))
    for sequence, (start, end) in enumerate(pairwise(offsets)):
        out, final = piece_reference(leaves, start, end, leaves["initial"][sequence], softplus=softplus, limits=limits)
        outputs.append(out)
        finals.append(final)
    output, final = torch.cat(outputs), torch.stack(finals)
    # Slice the cotangent too: multiplying a zero output by NaN capacity would poison the loss.
    loss = (output * inputs["dpre"][: offsets[-1]].double()).sum()
    loss = loss + (final * inputs["terminal"].double()).sum()
    gradients = torch.autograd.grad(loss, tuple(leaves.values()), allow_unused=True)
    result = {
        name: torch.zeros_like(leaves[name]) if grad is None else grad.detach()
        for name, grad in zip(leaves, gradients, strict=True)
    }
    result.update(y=output.detach(), final=final.detach())
    return result


def boundary_reference(
    inputs: dict[str, torch.Tensor],
    result: ChainResult,
    *,
    softplus: bool,
    limits: tuple[float, float],
) -> tuple[torch.Tensor, torch.Tensor]:
    inputs = {name: tensor.double() for name, tensor in inputs.items()}
    entries, exits = [], []
    for sequence, (first, last) in enumerate(pairwise(result.slot_offsets)):
        state = inputs["initial"][sequence]
        for slot in range(first, last):
            entries.append(state)
            start, end = result.piece_offsets[slot : slot + 2]
            _, state = piece_reference(inputs, start, end, state, softplus=softplus, limits=limits)
        adjoint = inputs["terminal"][sequence]
        sequence_exits = []
        for slot in reversed(range(first, last)):
            sequence_exits.append(adjoint)
            start, end = result.piece_offsets[slot : slot + 2]
            if start < end:
                steps = transformed_steps(inputs, start, end, softplus=softplus, limits=limits)
                prefix = (steps * inputs["a"]).cumsum(0)
                heads, groups = inputs["x"].shape[1], inputs["c"].shape[1]
                c = inputs["c"][start:end].repeat_interleave(heads // groups, dim=1)
                dpre = inputs["dpre"][start:end] * prefix.exp()[..., None]
                adjoint = adjoint * prefix[-1].exp()[:, None, None]
                adjoint = adjoint + torch.einsum("thp,thn->hpn", dpre, c)
        exits.extend(reversed(sequence_exits))
    return torch.stack(entries), torch.stack(exits)


def stitched_reference(
    inputs: dict[str, torch.Tensor],
    result: ChainResult,
    *,
    softplus: bool,
    limits: tuple[float, float],
) -> dict[str, torch.Tensor]:
    """Differentiate each piece separately, treating the GPU's two boundary seeds as constants."""
    gradients = {name: torch.zeros_like(inputs[name], dtype=torch.float64) for name in DIFFERENTIABLE}
    outputs, finals = [], []
    for sequence, (first, last) in enumerate(pairwise(result.slot_offsets)):
        for slot in range(first, last):
            start, end = result.piece_offsets[slot : slot + 2]
            leaves = {name: inputs[name][start:end].double().requires_grad_() for name in TOKEN_INPUTS}
            leaves.update({name: inputs[name].double().requires_grad_() for name in PARAM_INPUTS})
            initial = result.entries[slot].double().requires_grad_()
            out, final = piece_reference(leaves, 0, end - start, initial, softplus=softplus, limits=limits)
            loss = (out * inputs["dpre"][start:end].double()).sum()
            loss = loss + (final * result.exits[slot].double()).sum()
            grads = torch.autograd.grad(loss, (*leaves.values(), initial), allow_unused=True)
            for name, grad in zip(leaves, grads[:-1], strict=True):
                if grad is not None:
                    if name in TOKEN_INPUTS:
                        gradients[name][start:end] = grad
                    else:
                        gradients[name] += grad
            if slot == first:
                gradients["initial"][sequence] = grads[-1]
            outputs.append(out.detach())
            if slot == last - 1:
                finals.append(final.detach())
    gradients.update(y=torch.cat(outputs), final=torch.stack(finals))
    return gradients


def run_chain(
    inputs: dict[str, torch.Tensor],
    lengths: list[int],
    slots: int,
    *,
    softplus: bool,
    limits: tuple[float, float],
    seeded: bool = True,
) -> ChainResult:
    from attn_gym.linear._delta_rule.warpdrive.bundles.mamba2_chain import Mamba2Chain
    from attn_gym.linear._delta_rule.warpdrive.drivers.plan import PieceTable

    cuda_inputs = {name: tensor.cuda() for name, tensor in inputs.items()}
    cu = torch.tensor(list(accumulate(lengths, initial=0)), device="cuda", dtype=torch.int32)
    heads = inputs["x"].shape[1]
    workspace = Mamba2Chain.allocate(cu, heads, PieceTable(slots), mode="paired")
    for name in ("state_h", "state_m", "state_x", "state_g", "state_dx_end"):
        workspace.buffers[name].fill_(float("nan"))
    workspace.prepare_backward(
        cuda_inputs["b"], cuda_inputs["x"], cuda_inputs["c"], cuda_inputs["dpre"], cuda_inputs["dt"],
        cuda_inputs["a"], cuda_inputs["dt_bias"], cu,
        initial_state=cuda_inputs["initial"] if seeded else None,
        final_cotangent=cuda_inputs["terminal"] if seeded else None,
        dt_softplus=softplus, dt_limit=limits,
    )  # fmt: skip
    return ChainResult.from_workspace(workspace)


def assert_numerics(
    actual: torch.Tensor,
    expected: torch.Tensor,
    dtype: torch.dtype,
    name: str,
    *,
    budget: float = 1.0,
) -> None:
    """Bound source-operand rounding without allowing cancellation points to dominate RMS.

    Each summary rounds one weighted operand before its FP32 dot. Two source-dtype eps RMS
    cover the forward and reverse boundary roundings in a stitched interior; the pointwise
    bound additionally catches a bad token or state element hidden by a global RMS check.
    """
    actual, expected = actual.double(), expected.double()
    assert torch.isfinite(actual).all(), name
    if not expected.numel():
        return
    epsilon = budget * torch.finfo(dtype).eps
    scale = expected.square().mean().sqrt()
    error = actual - expected
    rms = error.square().mean().sqrt()
    assert rms <= 2 * epsilon * scale, (name, (rms / scale).item(), epsilon)
    assert (error.abs() <= 8 * epsilon * (expected.abs() + scale)).all(), (
        name,
        error.abs().max().item(),
        scale.item(),
    )


@pytest.mark.usefixtures("requires_blackwell")
@pytest.mark.parametrize(
    ("dtype", "lengths", "slots", "softplus", "limits"),
    [
        (torch.bfloat16, [0, 1, 129, 769, 127, 0], 18, False, NO_DT_LIMIT),
        (torch.float16, [0, 1, 129, 769, 127, 0], 18, False, NO_DT_LIMIT),
        (torch.bfloat16, [897, 0, 129], 6, True, NO_DT_LIMIT),
        (torch.float16, [0, 1, 129, 769, 127, 0], 18, True, (0.006, 0.025)),
    ],
    ids=["bf16-signed-ragged", "fp16-signed-ragged", "bf16-softplus-wrap", "fp16-clamped"],
)
def test_chained_interiors_match_uncut_and_fp64(dtype, lengths, slots, softplus, limits):
    inputs = inputs_for(lengths, dtype, softplus=softplus)
    split = run_chain(inputs, lengths, slots, softplus=softplus, limits=limits)
    uncut = run_chain(inputs, lengths, len(lengths), softplus=softplus, limits=limits)
    reference = uncut_reference(inputs, lengths, softplus=softplus, limits=limits)
    stitched = stitched_reference(inputs, split, softplus=softplus, limits=limits)
    uncut_interior = stitched_reference(inputs, uncut, softplus=softplus, limits=limits)
    entries, exits = boundary_reference(inputs, split, softplus=softplus, limits=limits)
    filled = split.slot_offsets[-1]
    comparisons = [
        ("entries", split.entries[:filled], entries, 1),
        ("exits", split.exits[:filled], exits, 1),
    ]
    assert max(b - a for a, b in pairwise(split.slot_offsets)) > 1
    assert uncut.slot_offsets == list(range(len(lengths) + 1))
    for name in (*DIFFERENTIABLE, "y", "final"):
        comparisons.append((f"split {name}", stitched[name], reference[name], 1))
        comparisons.append((f"uncut {name}", uncut_interior[name], reference[name], 1))
        # Two independently rounded paths can differ by the sum of their error allowances.
        comparisons.append((f"split/uncut {name}", stitched[name], uncut_interior[name], 2))
    failures = {}
    for name, actual, expected, budget in comparisons:
        try:
            assert_numerics(actual, expected, dtype, name, budget=budget)
        except AssertionError as error:
            failures[name] = str(error)
    assert not failures, failures
    for name in TOKEN_INPUTS:
        assert torch.count_nonzero(stitched[name][sum(lengths) :]) == 0


@pytest.mark.usefixtures("requires_blackwell")
@pytest.mark.parametrize(
    ("lengths", "slack"),
    [([0, 0, 0], 0), ([0, 0, 0], 19), ([0, 257, 1], 19)],
    ids=["zero-capacity", "empty-poisoned-capacity", "mixed-slots"],
)
@pytest.mark.parametrize("seeded", [False, True])
def test_empty_and_one_slot_identities(lengths, slack, seeded):
    inputs = inputs_for(lengths, torch.bfloat16, heads=1, slack=slack)
    if not seeded:
        inputs["initial"].zero_()
        inputs["terminal"].zero_()
    result = run_chain(inputs, lengths, 4 * len(lengths), softplus=False, limits=NO_DT_LIMIT, seeded=seeded)
    entries, exits = boundary_reference(inputs, result, softplus=False, limits=NO_DT_LIMIT)
    count = result.slot_offsets[-1]
    assert_numerics(result.entries[:count], entries, torch.bfloat16, "entries")
    assert_numerics(result.exits[:count], exits, torch.bfloat16, "exits")
    for sequence, length in enumerate(lengths):
        if length == 0:
            slot = result.slot_offsets[sequence]
            assert result.slot_offsets[sequence + 1] == slot + 1
            torch.testing.assert_close(result.entries[slot], inputs["initial"][sequence], rtol=0, atol=0)
            torch.testing.assert_close(result.exits[slot], inputs["terminal"][sequence], rtol=0, atol=0)


@pytest.mark.usefixtures("requires_blackwell")
def test_affine_prefill_overwrites_poisoned_first_piece_seeds(monkeypatch):
    from attn_gym.linear._delta_rule.warpdrive.bundles.mamba2_chain import Mamba2Chain
    from attn_gym.linear._delta_rule.warpdrive.drivers.plan import PieceTable

    prepare = Mamba2Chain._prepare

    def prepare_then_poison_first_entries(chain, *args, **kwargs):
        prepare(chain, *args, **kwargs)
        # Intervene between the two launches: poison only the implicit entries. Later pieces
        # must still read the finite states produced by the real affine summary and chain.
        first_slots = (chain.buffers["main_rows"][:-1] // chain.heads).long()
        chain.buffers["state_x"].index_fill_(0, first_slots, torch.nan)

    monkeypatch.setattr(Mamba2Chain, "_prepare", prepare_then_poison_first_entries)
    with torch.device("cuda"):
        length = 193  # two 64-token chunks in the first piece, then a second piece
        cu = torch.tensor([0, length, 2 * length], dtype=torch.int32)
        x = torch.zeros(2 * length, 1, 64, dtype=torch.bfloat16)
        x[0], x[length] = 1, -2
        projection = torch.zeros(2 * length, 1, 128, dtype=x.dtype)
        projection[..., 0] = 1
        y, final = Mamba2Chain.prefill(
            projection, projection, x, torch.ones(x.shape[:2]), torch.zeros(1), cu,
            table=PieceTable(4), prefixes=False, initial_state=None, output_final_state=True,
            skip=None, out_gate=None,
        )  # fmt: skip
    # Each sequence writes only at its first token. With A=0 every later read sees that write.
    expected = x[[0, length]]
    torch.testing.assert_close(y, expected.repeat_interleave(length, dim=0), rtol=0, atol=0)
    expected_final = torch.zeros_like(final)
    expected_final[..., 0] = expected
    torch.testing.assert_close(final, expected_final, rtol=0, atol=0)


@pytest.mark.usefixtures("requires_blackwell")
def test_chain_cuda_graph_replay_reads_changed_boundary_seeds():
    from attn_gym.linear._delta_rule.warpdrive.bundles.mamba2_chain import Mamba2Chain
    from attn_gym.linear._delta_rule.warpdrive.drivers.plan import PieceTable

    lengths, heads = [1, 0, 257], 1
    inputs = inputs_for(lengths, torch.bfloat16, heads=heads)
    cuda_inputs = {name: tensor.cuda() for name, tensor in inputs.items()}
    cu = torch.tensor(list(accumulate(lengths, initial=0)), device="cuda", dtype=torch.int32)
    workspace = Mamba2Chain.allocate(cu, heads, PieceTable(3 * len(lengths)), mode="paired")

    def launch():
        workspace.prepare_backward(
            cuda_inputs["b"], cuda_inputs["x"], cuda_inputs["c"], cuda_inputs["dpre"], cuda_inputs["dt"],
            cuda_inputs["a"], cuda_inputs["dt_bias"], cu,
            initial_state=cuda_inputs["initial"], final_cotangent=cuda_inputs["terminal"],
        )  # fmt: skip

    launch()
    torch.cuda.synchronize()
    graph = torch.cuda.CUDAGraph()
    with torch.cuda.graph(graph):
        launch()
    inputs["initial"].mul_(-0.5)
    inputs["terminal"].add_(0.125)
    for name in ("initial", "terminal"):
        cuda_inputs[name].copy_(inputs[name])
    for name in ("state_x", "state_dx_end"):
        workspace.buffers[name].fill_(float("nan"))
    graph.replay()
    result = ChainResult.from_workspace(workspace)
    entries, exits = boundary_reference(inputs, result, softplus=False, limits=NO_DT_LIMIT)
    filled = result.slot_offsets[-1]
    assert_numerics(result.entries[:filled], entries, torch.bfloat16, "captured entries")
    assert_numerics(result.exits[:filled], exits, torch.bfloat16, "captured exits")


@pytest.mark.usefixtures("requires_blackwell")
def test_chain_reuses_compiles_across_runtime_shapes():
    from attn_gym.linear._delta_rule.warpdrive.bundles.mamba2_chain import compile_mamba2_chain

    compile_mamba2_chain.cache_clear()
    # Keep the scalar row block at eight while varying every dynamic integer class and the
    # piece-capacity bucket. Token capacity exactly one must not inherit a larger TMA extent.
    cases = [([1], 1, 1), ([16, 0], 4, 3), ([129], 3, 16), ([0, 257], 8, 1), ([1] * 16, 32, 1)]
    for lengths, slots, heads in cases:
        inputs = inputs_for(lengths, torch.bfloat16, heads=heads, slack=0)
        result = run_chain(inputs, lengths, slots, softplus=False, limits=NO_DT_LIMIT)
        entries, exits = boundary_reference(inputs, result, softplus=False, limits=NO_DT_LIMIT)
        filled = result.slot_offsets[-1]
        assert_numerics(result.entries[:filled], entries, torch.bfloat16, "entries")
        assert_numerics(result.exits[:filled], exits, torch.bfloat16, "exits")
    info = compile_mamba2_chain.cache_info()
    assert info.currsize == 1 and info.hits + info.misses == len(cases), info
