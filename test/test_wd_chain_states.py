"""A chain backward over the forward's own piece table reads the forward chain's piece states.

When a differentiated warpdrive KDA or GDN forward chains the pieces its backward chains, the
forward keeps its state chain's piece entry states ``X`` and its summary's transitions ``M``
(NOTE [Piece entry states] in the warpdrive KDA driver). The backward then runs neither the
summary nor the forward state chain: its gradients are the bits of the backward that rebuilds
them wherever both walk the chain the same way, and it reads nothing else for the entry states.
"""

from __future__ import annotations

import importlib
import itertools
from types import SimpleNamespace

import pytest
import torch

pytest.importorskip("cutlass.cute", reason="the warpdrive backend requires CuTeDSL")

from attn_gym._backends.arch import cuda_runs_sm100_kernels
from attn_gym.linear import StateCheckpoints, chunk_gdn, chunk_kda, paged_chunk_gdn, paged_chunk_kda
from attn_gym.testing import assert_bitwise
from attn_gym.testing.kda import (
    clone_kda_inputs,
    cumulative_sequence_offsets,
    make_gaussian_kda_inputs,
)
from attn_gym.testing.warpdrive import poison_chain_scratch

pytestmark = pytest.mark.skipif(not cuda_runs_sm100_kernels(), reason="the warpdrive path requires an SM100-family GPU")

SCALE = 128**-0.5
GRADIENTS = ("dq", "dk", "dv", "dgate", "dbeta", "dh0")
# Packs to draw fixtures from, as (lengths, heads); the first that pairs on this GPU runs.
POOLS = {
    # One sequence whose forward and backward chain the same pieces.
    "single": [([8192], 16), ([16384], 32), ([8192], 8), ([4096], 4), ([2048], 2)],
    # A ragged pack with an empty sequence, likewise.
    "ragged": [([16384, 0, 16384], 8), ([20000, 0, 9000, 3768], 4), ([16384, 0, 8192], 4)],
    # KDA only: an uncut forward that stores one entry state per backward piece.
    "entries": [([512], heads) for heads in (8, 4, 2, 1)],
}
KIND = {"single": "chain", "ragged": "chain", "entries": "entries"}
# Packs with empty sequences, and the SMs per head to run them at: no exact chain fits, and the
# length-aware chain (forced on) splits only the long sequence. A KDA forward that saves nothing
# scans the second one whole.
LENGTH_AWARE = {"length_aware": ([6000, 900, 0, 231], 4), "length_aware_two_sms": ([6144, 0, 0], 2)}
# GDN at two SMs per sequence and head (NOTE [Chain plans] in the warpdrive plan): a
# skewed pack with an empty sequence and a balanced one, both past the paired chain's mean length.
DEAD_ZONE = {"dead_zone_skewed": [12000, 900, 0, 231], "dead_zone_balanced": [2048, 2048]}


def _driver(op: str):
    from attn_gym.linear._delta_rule.warpdrive.drivers import gdn, kda

    return kda if op == "kda" else gdn


def _pairing(op: str, lengths: list[int], heads: int):
    """``(kind, slots, forward)``: the piece states a forward of this pack hands its backward
    (``plan.saved_states``), the backward's piece slots, and the forward plan."""
    from attn_gym.linear._delta_rule.warpdrive.drivers import plan

    driver, entries, device = _driver(op), op == "kda", torch.device("cuda")
    tokens, num_seqs = sum(lengths), len(lengths)
    forward = driver.ForwardPlan.build(tokens, num_seqs, heads, 128, device, with_entries=True)
    backward = driver.BackwardPlan.build(tokens, num_seqs, heads, 128, device, True)
    kind = plan.saved_states(forward, backward, entries=entries)
    return kind, backward.chain.slots if kind else 0, forward


def _equal_walks(heads: int) -> bool:
    """Whether a one-sequence forward and its paired backward walk the chain the same way
    (equal chain rows), so their arithmetic matches bit for bit."""
    from attn_gym.linear._delta_rule.warpdrive.piece_chain import chain_rows_per_cta

    num_sm = torch.cuda.get_device_properties("cuda").multi_processor_count
    rows = {chain_rows_per_cta(128, 128, 1, heads, num_sm, chains=chains) for chains in (1, 2)}
    return len(rows) == 1


def _shape(op: str, pack: str, monkeypatch=None) -> tuple[list[int], int, int]:
    """``(lengths, heads, slots)`` of the named pack on this GPU; skip when none pairs."""
    if pack in LENGTH_AWARE:
        monkeypatch.setattr(_driver(op), "LENGTH_AWARE_MIN_MEAN_TOKENS", 0)
        lengths, sms_per_head = LENGTH_AWARE[pack]
        heads = torch.cuda.get_device_properties("cuda").multi_processor_count // sms_per_head
        kind, slots, forward = _pairing(op, lengths, heads)
        assert kind == "chain" and forward.chain.span_budget
        return lengths, heads, slots
    if pack in DEAD_ZONE:
        lengths = DEAD_ZONE[pack]
        heads = torch.cuda.get_device_properties("cuda").multi_processor_count // (2 * len(lengths))
        kind, slots, forward = _pairing(op, lengths, heads)
        assert kind == "chain" and forward.chain.span_budget
        return lengths, heads, slots
    for lengths, heads in POOLS[pack]:
        kind, slots, _ = _pairing(op, lengths, heads)
        if kind == KIND[pack] and (pack != "single" or _equal_walks(heads)):
            return lengths, heads, slots
    pytest.skip(f"no {pack} pack pairs its plans that way on this GPU")


def _inputs(op: str, lengths: list[int], heads: int, key_heads: int | None = None):
    q, k, v, gate, beta = make_gaussian_kda_inputs(sum(lengths), heads, gate_scale=0.05)
    if op == "gdn":
        gate = gate[..., 0].contiguous()
    if key_heads is not None:
        q, k = (tensor[:, :, :key_heads].contiguous() for tensor in (q, k))
    generator = torch.Generator(device="cuda").manual_seed(5)
    state, d_final = (torch.randn(len(lengths), heads, 128, 128, device="cuda", generator=generator) for _ in range(2))
    d_output = torch.randn(v.shape, device="cuda", generator=generator).to(v.dtype)
    return (q, k, v, gate, beta), state, d_final, d_output, cumulative_sequence_offsets(lengths)


def _forward(op, operands, initial_state, cu):
    """The differentiated forward op: output, final state and the saved piece states."""
    if op == "kda":
        from attn_gym.linear.kda.impl.warpdrive import entry_state_rows
        from attn_gym.linear.kda.impl.warpdrive_ops import chunk_warpdrive_packed_fwd_op as forward

        rows = entry_state_rows(operands[3], operands[2], cu)
        return forward(*operands, initial_state, cu, SCALE, False, False, True, True, True, "bf16", True, rows)
    from attn_gym.linear.gdn.impl.warpdrive import entry_state_rows
    from attn_gym.linear.gdn.impl.warpdrive_ops import chunk_gdn_warpdrive_packed_fwd_op as forward

    rows = entry_state_rows(operands[3], operands[2], cu)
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


def _assert_equal_gradients(actual, expected, context=()):
    for name, got, want in zip(GRADIENTS, actual, expected):
        assert torch.equal(got, want), (*context, name)


@pytest.mark.parametrize(
    ("op", "pack", "key_heads"),
    [
        *itertools.product(("kda", "gdn"), ("single", "ragged", "length_aware"), (None,)),
        ("kda", "length_aware_two_sms", None),
        ("gdn", "ragged", "half"),
        ("gdn", "dead_zone_skewed", None),
        ("gdn", "dead_zone_balanced", None),
    ],
    ids=lambda value: value or "",
)
def test_backward_reads_the_saved_chain_states(op, pack, key_heads, monkeypatch) -> None:
    """The saved ``X`` and ``M`` (two FP32 ``[H, V, K]`` states per piece slot) replace the
    backward's own: through one sequence, a ragged pack with an empty sequence (grouped GDN key
    heads too), the length-aware chain's skewed pack, whose two directions build the same
    table from the lengths, and GDN's paired dead-zone chain on a skewed and a balanced pack.
    Every gradient, the entry state's included, keeps the rebuilding backward's bits, and
    overwriting the saved states changes them."""
    lengths, heads, slots = _shape(op, pack, monkeypatch)
    operands, state, d_final, d_output, cu = _inputs(op, lengths, heads, heads // 2 if key_heads else None)
    *_, saved = _forward(op, operands, state, cu)
    assert saved.dtype == torch.float32
    assert saved.numel() == 2 * slots * heads * 128 * 128

    reused = _backward(op, operands, d_output, cu, state, d_final, saved)
    with monkeypatch.context() as patch:
        if pack in DEAD_ZONE:
            # Only a backward reading saved states takes the paired table; rebuild over the same one.
            build = _driver(op).BackwardPlan.build
            patch.setattr(_driver(op).BackwardPlan, "build", lambda *args, **_: build(*args, with_entries=True))
        rebuilt = _backward(op, operands, d_output, cu, state, d_final, None)
    _assert_equal_gradients(reused, rebuilt)
    poisoned = _backward(op, operands, d_output, cu, state, d_final, torch.full_like(saved, 1e30))
    assert not torch.equal(poisoned[0], reused[0])


def _function(op: str):
    return chunk_kda if op == "kda" else chunk_gdn


@pytest.mark.parametrize("op", ["kda", "gdn"])
def test_chain_reads_no_unwritten_scratch(op, monkeypatch) -> None:
    """Chain scratch starts uninitialized: poisoning it changes no bit of a length-aware chained training
    step, whose table pads its piece offsets."""
    lengths, heads, _ = _shape(op, "length_aware", monkeypatch)
    operands, _, _, d_output, cu = _inputs(op, lengths, heads)
    options = {"backend": "warpdrive", "autotune": False}

    def step():
        leaves = clone_kda_inputs(operands, requires_grad=True)
        output = _function(op)(*leaves, cu_seqlens=cu, kernel_options=options)[0]
        return output, *torch.autograd.grad(output, leaves, d_output)

    expected = step()
    chains = poison_chain_scratch(monkeypatch, _driver(op))
    assert_bitwise(step(), expected, "poisoned chain scratch")
    assert [direction for direction, _ in chains] == ["forward", "backward"]


@pytest.mark.parametrize("op", ["kda", "gdn"])
def test_retained_graph_backward_reads_unchanged_states(op) -> None:
    """The backward only reads the saved states: a second backward through a retained graph
    repeats the first's bits."""
    lengths, heads, _ = _shape(op, "single")
    operands, state, _, d_output, _ = _inputs(op, lengths, heads)
    leaves = clone_kda_inputs((*operands, state), requires_grad=True)
    *inputs, initial_state = leaves
    output = _function(op)(*inputs, initial_state=initial_state, kernel_options={"backend": "warpdrive"})
    first = torch.autograd.grad(output[0], leaves, d_output, retain_graph=True)
    second = torch.autograd.grad(output[0], leaves, d_output)
    _assert_equal_gradients(second, first)


@pytest.mark.parametrize(("op", "pack"), [("kda", "entries"), ("kda", "single"), ("gdn", "single")])
def test_saved_tensor_hooks_may_restore_other_strides(op, pack) -> None:
    """``saved_tensors_hooks`` preserve values, not strides: restoring every saved tensor with
    its last two modes column-major, the saved piece states included (an uncut KDA forward's
    entry states, or a chain forward's ``X`` and ``M``), keeps the gradients' bits."""
    lengths, heads, _ = _shape(op, pack)
    operands, *_ = _inputs(op, lengths, heads)
    d_output = torch.randn_like(operands[2])

    def unpack(tensor):
        if tensor.ndim < 2:
            return tensor
        return tensor.transpose(-1, -2).contiguous().transpose(-1, -2)

    def gradients():
        leaves = clone_kda_inputs(operands, requires_grad=True)
        output = _function(op)(*leaves, kernel_options={"backend": "warpdrive"})[0]
        return torch.autograd.grad(output, leaves, d_output)

    expected = gradients()
    with torch.autograd.graph.saved_tensors_hooks(lambda tensor: tensor, unpack):
        actual = gradients()
    _assert_equal_gradients(actual, expected)


def _assert_one_graph_trains(op: str, heads: int, packs) -> None:
    """One dynamic ``torch.compile`` graph trains every pack (a list of sequence lengths) with
    the eager output and gradients, never recompiling. Multi-sequence packs pass
    ``cu_seqlens``, so their token and sequence counts are both symbolic."""
    function = _function(op)
    options = {"backend": "warpdrive", "autotune": False}
    torch._dynamo.reset()
    compiled = torch.compile(function, fullgraph=True, dynamic=True)

    def gradients(run, operands, cu_seqlens, d_output):
        leaves = clone_kda_inputs(operands, requires_grad=True)
        output = run(*leaves, cu_seqlens=cu_seqlens, kernel_options=options)[0]
        return output.detach(), torch.autograd.grad(output, leaves, d_output)

    with torch._dynamo.config.patch(error_on_recompile=True):
        for lengths in packs:
            operands, *_, cu_seqlens = _inputs(op, lengths, heads)
            cu_seqlens = cu_seqlens if len(lengths) > 1 else None
            d_output = torch.randn_like(operands[2])
            eager_output, eager = gradients(function, operands, cu_seqlens, d_output)
            compiled_output, actual = gradients(compiled, operands, cu_seqlens, d_output)
            assert torch.equal(compiled_output, eager_output), lengths
            _assert_equal_gradients(actual, eager, (lengths,))


@pytest.mark.parametrize(("op", "pack"), [("kda", "single"), ("gdn", "single"), ("gdn", "dead_zone")])
def test_one_dynamic_graph_trains_every_token_count(op, pack) -> None:
    """Under ``torch.compile`` the forward saves a row bound sized from the symbolic shape: one
    dynamic graph trains every token count of a one-sequence pack, those that chain in both
    directions and those that do not, with the eager output and gradients. At two SMs per head
    (GDN's paired dead-zone chain) the token counts cross its minimum mean length."""
    if pack == "dead_zone":
        paired = 4096
        heads = torch.cuda.get_device_properties("cuda").multi_processor_count // 2
        assert _pairing(op, [paired], heads)[0] == "chain" and not _pairing(op, [1024], heads)[0]
        token_counts = (paired, 1024, 2048, 8192)
    else:
        (paired,), heads, _ = _shape(op, pack)
        token_counts = (paired, 2048, 32768, 4096)
    _assert_one_graph_trains(op, heads, [[tokens] for tokens in dict.fromkeys(token_counts)])


def test_one_dynamic_graph_trains_dead_zone_packs_of_every_sequence_count() -> None:
    """At two SMs per sequence and head, one dynamic graph trains skewed and balanced packs of
    three and four sequences on both sides of the paired dead-zone chain's minimum mean length
    (NOTE [Chain plans] in the warpdrive plan): the forward and backward pair exactly
    on the packs that reach it, and every pack keeps the eager output and gradients."""
    from attn_gym.linear._delta_rule.warpdrive.drivers import gdn

    num_sm = torch.cuda.get_device_properties("cuda").multi_processor_count
    heads = num_sm // 8
    packs = ([12000, 900, 0, 231], [2048] * 3, [3000, 17, 1000], [1024] * 4)
    for lengths in packs:
        assert num_sm // (len(lengths) * heads) == 2, lengths
        kind, _, forward = _pairing("gdn", lengths, heads)
        paired = sum(lengths) >= gdn.PAIRED_MIN_MEAN_TOKENS * len(lengths)
        assert (kind == "chain") == paired == bool(forward.chain), lengths
    _assert_one_graph_trains("gdn", heads, packs)


def test_gdn_saved_state_head_compiles_once_across_chain_rows() -> None:
    """The GDN backward head that reads a chain forward's ``X`` and ``M`` runs no forward
    state chain, so packs whose state chains take different rows per CTA share its compile;
    the tail runs the reverse chain at each pack's own rows."""
    from attn_gym.linear._delta_rule.warpdrive.bundles import gdn_chain_backward
    from attn_gym.linear._delta_rule.warpdrive.piece_chain import chain_rows_per_cta

    num_sm = torch.cuda.get_device_properties("cuda").multi_processor_count
    tokens = 8192
    heads_by_rows = {
        chain_rows_per_cta(128, 128, 1, heads, num_sm): heads
        for heads in (4, 8, 16, 32)
        if _pairing("gdn", [tokens], heads)[0]
    }
    if len(heads_by_rows) < 2:
        pytest.skip("no two paired head counts take different chain rows on this GPU")
    head = gdn_chain_backward._compile_chain_backward_head
    tail = gdn_chain_backward._compile_chain_backward_tail
    head.cache_clear()
    tail.cache_clear()
    for heads in list(heads_by_rows.values())[:2]:
        operands, state, d_final, d_output, cu = _inputs("gdn", [tokens], heads)
        *_, saved = _forward("gdn", operands, state, cu)
        _backward("gdn", operands, d_output, cu, state, d_final, saved)
    assert head.cache_info().currsize == 1, head.cache_info()
    assert tail.cache_info().currsize == 2, tail.cache_info()


def test_gdn_chain_state_ops_pass_opcheck() -> None:
    """The GDN forward op, saving the piece states or not, with every state mode and schedule,
    and the backward ops that read the saved states."""
    from attn_gym.linear.gdn.impl.warpdrive import entry_state_rows
    from attn_gym.linear.gdn.impl.warpdrive_ops import (
        chunk_gdn_warpdrive_packed_bwd_op,
        chunk_gdn_warpdrive_packed_fwd_op,
    )

    lengths, heads, _ = _shape("gdn", "single")
    operands, state, d_final, d_output, cu = _inputs("gdn", lengths, heads)
    rows = entry_state_rows(operands[3], operands[2], cu)
    utils = ("test_schema", "test_faketensor", "test_aot_dispatch_dynamic")
    schedules = ((False, False), (True, False), (False, True))  # (split, batch_invariant)
    for entry_rows, (split, invariant), initial_state, final in itertools.product(
        (0, rows), schedules, (None, state), (False, True)
    ):
        if (split and (initial_state is not None or final)) or (entry_rows and (split or invariant)):
            continue  # The split schedule takes no state; only the plain chain saves states.
        torch.library.opcheck(
            chunk_gdn_warpdrive_packed_fwd_op,
            (*operands, initial_state, cu, SCALE, split, invariant, final, entry_rows),
            test_utils=utils,
        )
    _, _, saved = chunk_gdn_warpdrive_packed_fwd_op(*operands, None, cu, SCALE, False, False, False, rows)
    torch.library.opcheck(
        chunk_gdn_warpdrive_packed_bwd_op,
        (*operands, d_output, cu, False, SCALE, False, d_final, saved),
        test_utils=utils,
    )


@pytest.mark.parametrize("schedule", ["split", "batch_invariant"])
def test_gdn_forward_saves_states_only_on_the_plain_chain(schedule) -> None:
    """The split and pinned schedules chain no pieces a backward could read: asking them to
    save piece states raises instead of returning a buffer nothing wrote."""
    from attn_gym.linear.gdn.impl.warpdrive import entry_state_rows
    from attn_gym.linear.gdn.impl.warpdrive_ops import chunk_gdn_warpdrive_packed_fwd_op

    lengths, heads, _ = _shape("gdn", "single")
    operands, _, _, _, cu = _inputs("gdn", lengths, heads)
    rows = entry_state_rows(operands[3], operands[2], cu)
    split, invariant = schedule == "split", schedule == "batch_invariant"
    with pytest.raises(ValueError, match="saves its chain states"):
        chunk_gdn_warpdrive_packed_fwd_op(*operands, None, cu, SCALE, split, invariant, False, rows)


@pytest.mark.parametrize("paged", [False, True], ids=["training", "paged"])
@pytest.mark.parametrize("op", ["kda", "gdn"])
def test_int64_chain_forward_matches_int32(op, paged, monkeypatch) -> None:
    """Scratch past int32 selects the wide build of the chain launch, which no pack small enough to
    test needs: force it over a chain that keeps its piece states for the backward, and a paged one."""
    lengths, heads, _ = _shape(op, "single")
    operands, state, d_final, d_output, cu = _inputs(op, lengths, heads)
    options = {"backend": "warpdrive"}

    def run():
        if paged:
            pool = torch.cat((torch.zeros_like(state), state, torch.zeros_like(state)))
            slots = cu.new_ones(1)
            checkpoints = StateCheckpoints(pool, slots * 1024, slots * 2)
            chunk = paged_chunk_kda if op == "kda" else paged_chunk_gdn
            output = chunk(*operands, pool, slots, cu_seqlens=cu, state_checkpoints=checkpoints, kernel_options=options)
            return output, pool
        chunk = chunk_kda if op == "kda" else chunk_gdn
        leaves = [tensor.clone().requires_grad_() for tensor in (*operands, state)]
        output, final = chunk(*leaves[:5], leaves[5], cu_seqlens=cu, output_final_state=True, kernel_options=options)
        return output, final, *torch.autograd.grad((output, final), leaves, (d_output, d_final))

    from attn_gym.linear._delta_rule.warpdrive.drivers import forward

    driver, keys = _driver(op), []
    bundle = importlib.import_module(driver.build_chain_forward.__module__)
    compile_chain = bundle._compile_chain_forward
    record = SimpleNamespace(by_args=lambda *key: keys.append(key) or compile_chain.by_args(*key))
    monkeypatch.setattr(bundle, "_compile_chain_forward", record)
    expected, size = run(), forward.chain_scratch
    monkeypatch.setattr(forward, "chain_scratch", lambda *args: size(*args)._replace(int64=True))
    assert_bitwise(run(), expected, "the int64 launch")
    assert [pair for pair in zip(*keys, strict=True) if pair[0] != pair[1]] == [(False, True)]
