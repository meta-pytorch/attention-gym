"""A chain backward over the forward's own piece table reads the forward chain's piece states.

When a differentiated warpdrive KDA or GDN forward chains the pieces its backward chains, the
forward keeps its state chain's piece entry states ``X`` and its summary's transitions ``M``
(NOTE [Piece entry states] in the warpdrive KDA driver). The backward then runs neither the
summary nor the forward state chain: its gradients are the bits of the backward that rebuilds
them wherever both walk the chain the same way, and it reads nothing else for the entry states.
"""

from __future__ import annotations

import itertools

import pytest
import torch

pytest.importorskip("cutlass.cute", reason="the warpdrive backend requires CuTeDSL")

from attn_gym._backends.arch import cuda_runs_sm100_kernels
from attn_gym.linear import chunk_gdn, chunk_kda
from attn_gym.testing.kda import (
    clone_kda_inputs,
    cumulative_sequence_offsets,
    make_gaussian_kda_inputs,
)

pytestmark = pytest.mark.skipif(
    not cuda_runs_sm100_kernels(), reason="the warpdrive path requires an SM100-family GPU"
)

SCALE = 128**-0.5
# One-sequence packs; the first whose plans pair on this GPU runs.
CANDIDATES = [(8192, 16), (16384, 32), (8192, 8), (4096, 4), (2048, 2)]
# Ragged packs with an empty sequence, as (lengths, heads); the first that pairs runs.
RAGGED = [([16384, 0, 16384], 8), ([20000, 0, 9000, 3768], 4), ([16384, 0, 8192], 4)]


def _driver(op: str):
    from attn_gym.linear._delta_rule.warpdrive.drivers import gdn, kda

    return kda if op == "kda" else gdn


def _chain_slots(op: str, tokens: int, num_seqs: int, heads: int, device) -> int:
    """Piece slots whose ``X`` and ``M`` a forward of this shape saves for its backward, 0
    unless both plans chain the same table (``plan.saved_states``)."""
    from attn_gym.linear._delta_rule.warpdrive.drivers import plan

    driver, entries = _driver(op), op == "kda"
    forward = driver.ForwardPlan.build(tokens, num_seqs, heads, 128, device)
    backward = driver.BackwardPlan.build(tokens, num_seqs, heads, 128, device, *(True,) * entries)
    paired = plan.saved_states(forward, backward, entries=entries) == "chain"
    return backward.chain.slots if paired else 0


def _paired_shape(op: str) -> tuple[int, int, int]:
    """``(tokens, heads, pieces)`` of a pack whose forward and backward chain the same pieces,
    with forward and paired backward walking the chain the same way (equal chain rows)."""
    from attn_gym.linear._delta_rule.warpdrive.piece_chain import chain_rows_per_cta

    device = torch.device("cuda")
    num_sm = torch.cuda.get_device_properties(device).multi_processor_count
    for tokens, heads in CANDIDATES:
        pieces = _chain_slots(op, tokens, 1, heads, device)
        rows = {chain_rows_per_cta(128, 128, 1, heads, num_sm, chains=chains) for chains in (1, 2)}
        if pieces and len(rows) == 1:
            return tokens, heads, pieces
    pytest.skip("no candidate pack chains the same pieces in both directions on this GPU")


def _ragged_shape(op: str) -> tuple[list[int], int]:
    """``(lengths, heads)`` of a ragged pack with an empty sequence whose plans pair."""
    device = torch.device("cuda")
    for lengths, heads in RAGGED:
        if _chain_slots(op, sum(lengths), len(lengths), heads, device):
            return lengths, heads
    pytest.skip("no ragged candidate chains the same pieces in both directions on this GPU")


def _inputs(op: str, lengths: int | list[int], heads: int, key_heads: int | None = None):
    lengths = [lengths] if isinstance(lengths, int) else lengths
    q, k, v, gate, beta = make_gaussian_kda_inputs(sum(lengths), heads, gate_scale=0.05)
    if op == "gdn":
        gate = gate[..., 0].contiguous()
    if key_heads is not None:
        q, k = (tensor[:, :, :key_heads].contiguous() for tensor in (q, k))
    generator = torch.Generator(device="cuda").manual_seed(5)
    state, d_final = (
        torch.randn(len(lengths), heads, 128, 128, device="cuda", generator=generator)
        for _ in range(2)
    )
    d_output = torch.randn(v.shape, device="cuda", generator=generator).to(v.dtype)
    return (q, k, v, gate, beta), state, d_final, d_output, cumulative_sequence_offsets(lengths)


def _forward(op, operands, initial_state, cu, rows):
    """The differentiated forward op: output, final state and the saved piece states."""
    if op == "kda":
        from attn_gym.linear.kda.impl.warpdrive_ops import (
            chunk_warpdrive_packed_fwd_entry_states_op as forward,
        )

        return forward(*operands, initial_state, cu, SCALE, True, True, True, "bf16", rows)
    from attn_gym.linear.gdn.impl.warpdrive_ops import chunk_gdn_warpdrive_packed_fwd_op as forward

    return forward(*operands, initial_state, cu, SCALE, False, False, True, rows)


def _backward(op, operands, d_output, cu, initial_state, d_final, entry_states):
    if op == "kda":
        from attn_gym.linear.kda.impl.warpdrive_ops import (
            chunk_warpdrive_packed_bwd_with_state_op as backward,
        )

        return backward(
            *operands, d_output, cu, initial_state, d_final, SCALE, True, "bf16", False,
            entry_states,
        )  # fmt: skip
    from attn_gym.linear.gdn.impl.warpdrive_ops import (
        chunk_gdn_warpdrive_packed_bwd_with_state_op as backward,
    )

    return backward(*operands, d_output, initial_state, d_final, cu, SCALE, False, entry_states)


def _entry_state_rows(op, gate, value, cu):
    if op == "kda":
        from attn_gym.linear.kda.impl.warpdrive import entry_state_rows
    else:
        from attn_gym.linear.gdn.impl.warpdrive import entry_state_rows
    return entry_state_rows(gate, value, cu)


@pytest.mark.parametrize("op", ["kda", "gdn"])
def test_chain_backward_reads_the_forward_chain_states(op) -> None:
    """The saved ``X`` and ``M`` (two FP32 ``[H, V, K]`` states per piece) replace the
    backward's own: its gradients, the entry-state cotangent included, keep the rebuilding
    backward's bits, and overwriting the saved states changes them."""
    tokens, heads, pieces = _paired_shape(op)
    operands, state, d_final, d_output, cu = _inputs(op, tokens, heads)
    rows = _entry_state_rows(op, operands[3], operands[2], cu)
    assert rows == 2 * pieces
    *_, saved = _forward(op, operands, state, cu, rows)
    assert saved.dtype == torch.float32
    assert saved.numel() == 2 * pieces * heads * 128 * 128

    reused = _backward(op, operands, d_output, cu, state, d_final, saved)
    rebuilt = _backward(op, operands, d_output, cu, state, d_final, None)
    for name, got, want in zip(("dq", "dk", "dv", "dgate", "dbeta", "dh0"), reused, rebuilt):
        assert torch.equal(got, want), name

    poisoned = _backward(op, operands, d_output, cu, state, d_final, torch.full_like(saved, 1e30))
    assert not torch.equal(poisoned[0], reused[0])


@pytest.mark.parametrize(
    ("op", "key_heads"), [("kda", None), ("gdn", None), ("gdn", "half")], ids=str
)
def test_ragged_pack_reads_the_forward_chain_states(op, key_heads) -> None:
    """A ragged pack with an empty sequence and an entry state, and grouped GDN key heads: the
    backward that reads the saved states keeps the rebuilding backward's bits."""
    lengths, heads = _ragged_shape(op)
    operands, state, d_final, d_output, cu = _inputs(
        op, lengths, heads, heads // 2 if key_heads else None
    )
    rows = _entry_state_rows(op, operands[3], operands[2], cu)
    slots = _chain_slots(op, sum(lengths), len(lengths), heads, cu.device)
    assert rows == 2 * slots
    *_, saved = _forward(op, operands, state, cu, rows)
    reused = _backward(op, operands, d_output, cu, state, d_final, saved)
    rebuilt = _backward(op, operands, d_output, cu, state, d_final, None)
    for name, got, want in zip(("dq", "dk", "dv", "dgate", "dbeta", "dh0"), reused, rebuilt):
        assert torch.equal(got, want), name


@pytest.mark.parametrize("op", ["kda", "gdn"])
def test_retained_graph_backward_reads_unchanged_states(op) -> None:
    """The backward only reads the saved states: a second backward through a retained graph
    repeats the first's bits."""
    tokens, heads, _ = _paired_shape(op)
    operands, state, _, d_output, _ = _inputs(op, tokens, heads)
    function = chunk_kda if op == "kda" else chunk_gdn
    leaves = clone_kda_inputs((*operands, state), requires_grad=True)
    *inputs, initial_state = leaves
    output = function(
        *inputs, initial_state=initial_state, kernel_options={"backend": "warpdrive"}
    )
    first = torch.autograd.grad(output[0], leaves, d_output, retain_graph=True)
    second = torch.autograd.grad(output[0], leaves, d_output)
    for name, got, want in zip(("dq", "dk", "dv", "dgate", "dbeta", "dh0"), second, first):
        assert torch.equal(got, want), name


@pytest.mark.parametrize("length_aware", [False, True], ids=["default", "length_aware"])
@pytest.mark.parametrize("op", ["kda", "gdn"])
def test_compiled_row_bound_holds_every_chain_forward(op, length_aware, monkeypatch) -> None:
    """The rows ``torch.compile`` allocates from the token and sequence counts hold the piece
    states of every token count whose plans pair, the length-aware chain's of crowded packs
    included."""
    device = torch.device("cuda")
    driver = _driver(op)
    if length_aware:
        monkeypatch.setattr(driver, "LENGTH_AWARE_MIN_MEAN_TOKENS", 0)
    for num_seqs in (1, 2, 3, 4, 8, 16):
        for heads in (1, 2, 4, 8, 16, 32):
            for tokens in (num_seqs * 64 << shift for shift in range(13)):
                bound = driver.saved_state_rows_bound(tokens, num_seqs, heads, device)
                rows = driver.saved_state_rows(tokens, num_seqs, heads, 128, device)
                assert rows <= bound, (num_seqs, heads, tokens)


@pytest.mark.parametrize("op", ["kda", "gdn"])
def test_length_aware_chain_reads_the_forward_chain_states(op, monkeypatch) -> None:
    """Both directions of the length-aware chain build the same table from the lengths, so its
    backward reads the forward's ``X`` and ``M`` too (one row each per piece slot) and keeps the
    rebuilding backward's bits through a skewed pack with an empty sequence."""
    driver = _driver(op)
    monkeypatch.setattr(driver, "LENGTH_AWARE_MIN_MEAN_TOKENS", 0)
    num_sm = torch.cuda.get_device_properties("cuda").multi_processor_count
    lengths, heads = [6000, 900, 0, 231], num_sm // 4
    tokens, num_seqs = sum(lengths), len(lengths)
    forward = driver.ForwardPlan.build(tokens, num_seqs, heads, 128, "cuda")
    assert forward.chain.span_budget
    slots = _chain_slots(op, tokens, num_seqs, heads, "cuda")
    assert slots == forward.chain.slots
    operands, state, d_final, d_output, cu = _inputs(op, lengths, heads)
    rows = _entry_state_rows(op, operands[3], operands[2], cu)
    assert rows == 2 * slots
    *_, saved = _forward(op, operands, state, cu, rows)
    reused = _backward(op, operands, d_output, cu, state, d_final, saved)
    rebuilt = _backward(op, operands, d_output, cu, state, d_final, None)
    for name, got, want in zip(("dq", "dk", "dv", "dgate", "dbeta", "dh0"), reused, rebuilt):
        assert torch.equal(got, want), name
    poisoned = _backward(op, operands, d_output, cu, state, d_final, torch.full_like(saved, 1e30))
    assert not torch.equal(poisoned[0], reused[0])


@pytest.mark.parametrize("op", ["kda", "gdn"])
def test_compiled_training_keeps_the_eager_bits(op) -> None:
    """Under ``torch.compile`` the forward saves a row bound sized from the symbolic shape; the
    gradients keep the eager call's bits."""
    tokens, heads, _ = _paired_shape(op)
    operands, *_ = _inputs(op, tokens, heads)
    function = chunk_kda if op == "kda" else chunk_gdn
    options = {"backend": "warpdrive", "autotune": False}
    d_output = torch.randn_like(operands[2])

    def gradients(run):
        leaves = clone_kda_inputs(operands, requires_grad=True)
        output = run(*leaves, kernel_options=options)[0]
        return output.detach(), torch.autograd.grad(output, leaves, d_output)

    eager_output, eager = gradients(function)
    compiled_output, compiled = gradients(torch.compile(function, fullgraph=True))
    assert torch.equal(compiled_output, eager_output)
    for name, got, want in zip(("dq", "dk", "dv", "dgate", "dbeta"), compiled, eager):
        assert torch.equal(got, want), name


@pytest.mark.parametrize("op", ["kda", "gdn"])
def test_saved_tensor_hooks_may_restore_other_strides(op) -> None:
    """``saved_tensors_hooks`` preserve values, not strides: restoring every saved tensor with
    its last two modes column-major, the saved chain states included, keeps the gradients'
    bits."""
    tokens, heads, _ = _paired_shape(op)
    operands, *_ = _inputs(op, tokens, heads)
    function = chunk_kda if op == "kda" else chunk_gdn
    d_output = torch.randn_like(operands[2])

    def unpack(tensor):
        if tensor.ndim < 2:
            return tensor
        return tensor.transpose(-1, -2).contiguous().transpose(-1, -2)

    def gradients():
        leaves = clone_kda_inputs(operands, requires_grad=True)
        output = function(*leaves, kernel_options={"backend": "warpdrive"})[0]
        return torch.autograd.grad(output, leaves, d_output)

    expected = gradients()
    with torch.autograd.graph.saved_tensors_hooks(lambda tensor: tensor, unpack):
        actual = gradients()
    for name, got, want in zip(("dq", "dk", "dv", "dgate", "dbeta"), actual, expected):
        assert torch.equal(got, want), name


def test_gdn_compiles_once_across_token_counts() -> None:
    """One dynamic GDN graph trains every token count of a one-sequence pack, those that chain
    in both directions and those that do not, with the eager bits."""
    _, heads, _ = _paired_shape("gdn")
    options = {"backend": "warpdrive", "autotune": False}
    torch._dynamo.reset()
    compiled = torch.compile(chunk_gdn, fullgraph=True, dynamic=True)

    def gradients(run, operands, d_output):
        leaves = clone_kda_inputs(operands, requires_grad=True)
        output = run(*leaves, kernel_options=options)[0]
        return output.detach(), torch.autograd.grad(output, leaves, d_output)

    with torch._dynamo.config.patch(error_on_recompile=True):
        for tokens in (2048, 8192, 32768, 4096):
            operands, *_ = _inputs("gdn", tokens, heads)
            d_output = torch.randn_like(operands[2])
            eager_output, eager = gradients(chunk_gdn, operands, d_output)
            compiled_output, actual = gradients(compiled, operands, d_output)
            assert torch.equal(compiled_output, eager_output), tokens
            for name, got, want in zip(("dq", "dk", "dv", "dgate", "dbeta"), actual, eager):
                assert torch.equal(got, want), (tokens, name)


def test_gdn_saved_state_head_compiles_once_across_chain_rows() -> None:
    """The GDN backward head that reads a chain forward's ``X`` and ``M`` runs no forward
    state chain, so packs whose state chains take different rows per CTA share its compile;
    the tail runs the reverse chain at each pack's own rows."""
    from attn_gym.linear._delta_rule.warpdrive.bundles import gdn_chain_backward
    from attn_gym.linear._delta_rule.warpdrive.piece_chain import chain_rows_per_cta

    device = torch.device("cuda")
    num_sm = torch.cuda.get_device_properties(device).multi_processor_count
    tokens = 8192
    heads_by_rows = {
        chain_rows_per_cta(128, 128, 1, heads, num_sm): heads
        for heads in (4, 8, 16, 32)
        if _chain_slots("gdn", tokens, 1, heads, device)
    }
    if len(heads_by_rows) < 2:
        pytest.skip("no two paired head counts take different chain rows on this GPU")
    head = gdn_chain_backward._compile_chain_backward_head
    tail = gdn_chain_backward._compile_chain_backward_tail
    head.cache_clear()
    tail.cache_clear()
    for heads in list(heads_by_rows.values())[:2]:
        operands, state, d_final, d_output, cu = _inputs("gdn", tokens, heads)
        rows = _entry_state_rows("gdn", operands[3], operands[2], cu)
        *_, saved = _forward("gdn", operands, state, cu, rows)
        _backward("gdn", operands, d_output, cu, state, d_final, saved)
    assert head.cache_info().currsize == 1, head.cache_info()
    assert tail.cache_info().currsize == 2, tail.cache_info()


def test_gdn_chain_state_ops_pass_opcheck() -> None:
    """The GDN forward op, saving the piece states or not, with every state mode and schedule,
    and the backward ops that read the saved states."""
    from attn_gym.linear.gdn.impl.warpdrive_ops import (
        chunk_gdn_warpdrive_packed_bwd_op,
        chunk_gdn_warpdrive_packed_fwd_op,
    )

    tokens, heads, _ = _paired_shape("gdn")
    operands, state, d_final, d_output, cu = _inputs("gdn", tokens, heads)
    rows = _entry_state_rows("gdn", operands[3], operands[2], cu)
    utils = ("test_schema", "test_faketensor", "test_aot_dispatch_dynamic")
    schedules = ((False, False), (True, False), (False, True))  # (split, batch_invariant)
    for entry_rows, (split, invariant), initial_state, final in itertools.product(
        (0, rows), schedules, (None, state), (False, True)
    ):
        if (split and (initial_state is not None or final)) or (
            entry_rows and (split or invariant)
        ):
            continue  # The split schedule takes no state; only the plain chain saves states.
        torch.library.opcheck(
            chunk_gdn_warpdrive_packed_fwd_op,
            (*operands, initial_state, cu, SCALE, split, invariant, final, entry_rows),
            test_utils=utils,
        )
    _, _, saved = chunk_gdn_warpdrive_packed_fwd_op(
        *operands, None, cu, SCALE, False, False, False, rows
    )
    torch.library.opcheck(
        chunk_gdn_warpdrive_packed_bwd_op,
        (*operands, d_output, cu, False, SCALE, False, d_final, saved),
        test_utils=utils,
    )


@pytest.mark.parametrize("schedule", ["split", "batch_invariant"])
def test_gdn_forward_saves_states_only_on_the_plain_chain(schedule) -> None:
    """The split and pinned schedules chain no pieces a backward could read: asking them to
    save piece states raises instead of returning a buffer nothing wrote."""
    from attn_gym.linear.gdn.impl.warpdrive_ops import chunk_gdn_warpdrive_packed_fwd_op

    tokens, heads, _ = _paired_shape("gdn")
    operands, _, _, _, cu = _inputs("gdn", tokens, heads)
    rows = _entry_state_rows("gdn", operands[3], operands[2], cu)
    split, invariant = schedule == "split", schedule == "batch_invariant"
    with pytest.raises(ValueError, match="saves its chain states"):
        chunk_gdn_warpdrive_packed_fwd_op(
            *operands, None, cu, SCALE, split, invariant, False, rows
        )
