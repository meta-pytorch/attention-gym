"""Native stateful backward: registration, fragment handoff parity, and reference accuracy."""

from __future__ import annotations

import math
from collections.abc import Sequence
from dataclasses import replace

import pytest
import torch

pytest.importorskip("cutlass.cute", reason="the warpdrive backend requires CuTeDSL")

from attn_gym._backends.arch import cuda_runs_sm100_kernels
from attn_gym.linear import chunk_kda
from attn_gym.linear.kda.impl.warpdrive_ops import (
    chunk_warpdrive_packed_bwd_with_exit_cotangent_op,
    chunk_warpdrive_packed_bwd_with_state_op,
    chunk_warpdrive_packed_fwd_with_state_op,
    chunk_warpdrive_packed_local_bwd_op,
)
from attn_gym.linear.kda.stages import (
    ChunkKDAWarpdriveBackward,
    ChunkKDAWarpdriveSaved,
    chunk_kda_prepare,
    chunk_kda_prepare_backward,
)
from attn_gym.linear.kda.validation import DEFAULT_INTRA_CHUNK_DTYPES
from attn_gym.testing.kda import (
    assert_matches_low_precision_reference,
    assert_rms_matches_low_precision_reference,
    clone_kda_inputs,
    cumulative_sequence_offsets,
    kda_reference,
    make_kda_test_inputs,
)

# The warpdrive ops' arguments after ``scale``: ``fastmath`` and the default operand precision
# for BF16 inputs (``KernelOptions``).
PRECISION = (True, DEFAULT_INTRA_CHUNK_DTYPES)
# The stateful forward schema keeps nonempty ahead of intra_chunk_dtypes.
FORWARD_PRECISION = {"fastmath": True, "intra_chunk_dtypes": DEFAULT_INTRA_CHUNK_DTYPES}

pytestmark = pytest.mark.skipif(
    not cuda_runs_sm100_kernels(),
    reason="the warpdrive KDA path requires an SM100-family GPU",
)

D = 128
SCALE = D**-0.5
OPCHECK_UTILITIES = ("test_schema", "test_faketensor", "test_aot_dispatch_dynamic")
MILD_GATE = 0.05  # Decay per token in [e^-0.05, 1): the entry state still matters 4096 tokens in.
GRADIENT_NAMES = ("dq", "dk", "dv", "dgate", "dbeta", "d_initial_state")


@pytest.fixture(params=[0, 4], ids=["uncut", "chain"])
def backward_pieces(request, monkeypatch) -> int:
    """Pin the backward plan: one work item per sequence and head, or a four-piece chain whose
    piece boundaries carry the state cotangent through the reverse state chain."""
    from attn_gym.linear._delta_rule.warpdrive.drivers import kda

    build = kda.BackwardPlan.build
    monkeypatch.setattr(
        kda.BackwardPlan, "build", lambda *args: replace(build(*args), pieces=request.param)
    )
    return request.param


def _make_inputs(
    lengths: list[int],
    *,
    heads: int,
    gate_scale: float,
    seed: int,
    dtype: torch.dtype = torch.bfloat16,
    tail_capacity: int = 0,
) -> tuple[torch.Tensor, ...]:
    """Public warpdrive operands, a nonzero FP32 entry state, and an output cotangent per token."""
    q, k, value, gate, beta = make_kda_test_inputs(
        sum(lengths) + tail_capacity,
        heads=heads,
        seed=seed,
        gate_scale=gate_scale,
        sigmoid_beta=True,
        normalize_qk=True,
        dtype=dtype,
    )
    generator = torch.Generator(device="cuda").manual_seed(seed + 1)
    initial_state = torch.randn(len(lengths), heads, D, D, device="cuda", generator=generator)
    d_output = torch.randn(value.shape, device="cuda", generator=generator).to(value.dtype)
    d_final_state = torch.randn(initial_state.shape, device="cuda", generator=generator)
    return q, k, value, gate, beta, initial_state, d_output, d_final_state


def _swap_state_head_value_storage(tensor: torch.Tensor) -> torch.Tensor:
    """Copy `[N,H,V,K]` data into dense TMA-compatible `[N,V,H,K]` storage order."""
    _, heads, value_dim, key_dim = tensor.shape
    storage = torch.empty(tensor.numel(), dtype=tensor.dtype, device=tensor.device)
    return torch.as_strided(
        storage,
        tensor.shape,
        (heads * value_dim * key_dim, key_dim, heads * key_dim, 1),
    ).copy_(tensor)


def _assert_gradients_equal(
    actual: Sequence[torch.Tensor], expected: Sequence[torch.Tensor]
) -> None:
    """Bit-exact comparison of ``(dq, dk, dv, dgate, dbeta[, d_initial_state])`` tuples."""
    names = GRADIENT_NAMES[: len(expected)]
    for name, got, reference in zip(names, actual, expected, strict=True):
        torch.testing.assert_close(got, reference, atol=0, rtol=0, msg=name)


@pytest.mark.parametrize("outer_strided", [False, True], ids=["compact", "outer-strided"])
def test_stateful_backward_op_registration(outer_strided: bool) -> None:
    """Both fixed-arity ops register cleanly with and without an exit cotangent."""
    q, k, value, gate, beta, initial_state, d_output, d_final_state = _make_inputs(
        [65, 0, 63], heads=2, gate_scale=math.log(2.0), seed=97
    )
    if outer_strided:
        initial_state = _swap_state_head_value_storage(initial_state)
        d_final_state = _swap_state_head_value_storage(d_final_state)
        assert not initial_state.is_contiguous()
    operands = (q, k, value, gate, beta, d_output, cumulative_sequence_offsets([65, 0, 63]))
    for exit_cotangent in (d_final_state, None):
        with_state = (*operands, initial_state, exit_cotangent, SCALE, *PRECISION)
        grads = chunk_warpdrive_packed_bwd_with_state_op(*with_state)
        assert len(grads) == 6
        assert grads[5].shape == initial_state.shape and grads[5].is_contiguous()
        assert grads[5].dtype == torch.float32
        torch.library.opcheck(
            chunk_warpdrive_packed_bwd_with_state_op, with_state, test_utils=OPCHECK_UTILITIES
        )
        # Without an entry state the fixed-arity sibling returns the five token gradients.
        without_state = (*operands, exit_cotangent, SCALE, *PRECISION)
        assert len(chunk_warpdrive_packed_bwd_with_exit_cotangent_op(*without_state)) == 5
        torch.library.opcheck(
            chunk_warpdrive_packed_bwd_with_exit_cotangent_op,
            without_state,
            test_utils=OPCHECK_UTILITIES,
        )


def test_staged_backward_copies_misaligned_contiguous_states() -> None:
    """A contiguous view whose storage offset breaks TMA alignment is cloned, not passed through.

    ``.contiguous()`` would return such a view unchanged and the launcher would reject it.
    """
    lengths = [65, 63]
    q, k, value, gate, beta, initial_state, d_output, d_final_state = _make_inputs(
        lengths, heads=2, gate_scale=MILD_GATE, seed=7
    )
    offsets = cumulative_sequence_offsets(lengths)

    def misaligned(state: torch.Tensor) -> torch.Tensor:
        storage = torch.empty(state.numel() + 1, dtype=state.dtype, device=state.device)
        view = storage[1:].view(state.shape).copy_(state)
        assert view.is_contiguous() and view.data_ptr() % 16 != 0
        return view

    prepared = chunk_kda_prepare(
        q, k, value, gate, beta, cu_seqlens=offsets, kernel_options={"backend": "warpdrive"}
    )
    prepared.run(initial_state, output_final_state=True)
    expected = chunk_kda_prepare_backward(
        prepared.saved, d_output, initial_state, scale=prepared.scale
    ).run(d_final_state)
    actual = chunk_kda_prepare_backward(
        prepared.saved, d_output, misaligned(initial_state), scale=prepared.scale
    ).run(misaligned(d_final_state))
    _assert_gradients_equal(actual, expected)


def test_stateful_backward_without_state_is_the_local_backward() -> None:
    """``None`` keeps the no-state kernel specializations, so the two ops agree bit for bit."""
    q, k, value, gate, beta, _, d_output, _ = _make_inputs(
        [65, 0, 63], heads=2, gate_scale=math.log(2.0), seed=11
    )
    operands = (q, k, value, gate, beta, d_output, cumulative_sequence_offsets([65, 0, 63]))
    _assert_gradients_equal(
        chunk_warpdrive_packed_bwd_with_exit_cotangent_op(*operands, None, SCALE, *PRECISION),
        chunk_warpdrive_packed_local_bwd_op(*operands, False, SCALE, *PRECISION),
    )


def _slice(tensors: tuple[torch.Tensor, ...], start: int, stop: int) -> tuple[torch.Tensor, ...]:
    return tuple(tensor[:, start:stop].contiguous() for tensor in tensors)


def _fragments(cu_seqlens: list[int], cut: int) -> tuple[list[int], list[int], int]:
    """Split packed boundaries at ``cut``; returns both fragments' local offsets and the cut doc."""
    document = max(index for index, start in enumerate(cu_seqlens[:-1]) if start <= cut)
    assert cu_seqlens[document] < cut < cu_seqlens[document + 1], "cut must be inside a document"
    assert (cut - cu_seqlens[document]) % 16 == 0, "cut must be 16-aligned to the document"
    first = [*cu_seqlens[: document + 1], cut]
    second = [offset - cut for offset in (cut, *cu_seqlens[document + 1 :])]
    return first, second, document


@pytest.mark.parametrize(
    ("lengths", "cut", "heads", "gate_scale"),
    [
        pytest.param([4096], 2064, 64, MILD_GATE, id="h64-t4096-mild"),
        # Documents start at 0, 17, 82, 211, 468, 981; cuts are 16-aligned to their document.
        pytest.param([17, 65, 129, 257, 513, 1025], 211 + 16 * 5, 4, MILD_GATE, id="ragged-mild"),
        pytest.param([17, 65, 129, 257, 513, 1025], 468 + 16 * 3, 4, 5.0, id="ragged-strong"),
    ],
)
def test_two_aligned_fragments_with_state_handoff_match_one_native_call(
    lengths: list[int], cut: int, heads: int, gate_scale: float, kda_plan_comparison
) -> None:
    """Aligned handoff is bit-exact within uncut; automatic plans agree within 1% relative L2.

    Plans depend on shape by design: prep and chain can change across the cut.
    Rank 0 owns ``[0, cut)`` and rank 1 ``[cut, T)``; the cut document's exit state travels
    forward and its entry cotangent travels backward, as the context-parallel recipe does.
    """
    q, k, value, gate, beta, initial_state, d_output, d_final_state = _make_inputs(
        lengths, heads=heads, gate_scale=gate_scale, seed=3
    )
    offsets = cumulative_sequence_offsets(lengths)
    cu_seqlens = offsets.tolist()
    first, second, document = _fragments(cu_seqlens, cut)
    first_offsets = torch.tensor(first, dtype=torch.int32, device="cuda")
    second_offsets = torch.tensor(second, dtype=torch.int32, device="cuda")

    operands = (q, k, value, gate, beta, d_output)
    output, final_state = chunk_warpdrive_packed_fwd_with_state_op(
        *operands[:5], initial_state, offsets, SCALE, **FORWARD_PRECISION
    )
    expected = chunk_warpdrive_packed_bwd_with_state_op(
        *operands, offsets, initial_state, d_final_state, SCALE, *PRECISION
    )

    head, tail = _slice(operands, 0, cut), _slice(operands, cut, cu_seqlens[-1])
    head_output, head_states = chunk_warpdrive_packed_fwd_with_state_op(
        *head[:5], initial_state[: document + 1], first_offsets, SCALE, **FORWARD_PRECISION
    )
    tail_entry = torch.cat((head_states[document:], initial_state[document + 1 :]))
    tail_output, tail_states = chunk_warpdrive_packed_fwd_with_state_op(
        *tail[:5], tail_entry, second_offsets, SCALE, **FORWARD_PRECISION
    )
    kda_plan_comparison(torch.cat((head_output, tail_output), 1), output, "output")
    kda_plan_comparison(head_states[:document], final_state[:document], "head final state")
    kda_plan_comparison(tail_states, final_state[document:], "tail final state")

    tail_grads = chunk_warpdrive_packed_bwd_with_state_op(
        *tail, second_offsets, tail_entry, d_final_state[document:], SCALE, *PRECISION
    )
    head_exit = torch.cat((d_final_state[:document], tail_grads[5][:1]))
    head_grads = chunk_warpdrive_packed_bwd_with_state_op(
        *head, first_offsets, initial_state[: document + 1], head_exit, SCALE, *PRECISION
    )
    joined = [
        *(torch.cat(pair, 1) for pair in zip(head_grads[:5], tail_grads[:5], strict=True)),
        torch.cat((head_grads[5], tail_grads[5][1:])),
    ]
    for name, actual, reference in zip(GRADIENT_NAMES, joined, expected, strict=True):
        kda_plan_comparison(actual, reference, name)


def test_staged_warpdrive_backward_is_the_native_op() -> None:
    """``chunk_kda_prepare_backward`` on a warpdrive tape runs the stateful op, not the fused
    recompute."""
    lengths = [100, 156]
    q, k, value, gate, beta, initial_state, d_output, d_final_state = _make_inputs(
        lengths, heads=2, gate_scale=MILD_GATE, seed=5
    )
    offsets = cumulative_sequence_offsets(lengths)
    operands = (q, k, value, gate, beta, d_output, offsets)
    prepared = chunk_kda_prepare(
        q, k, value, gate, beta, cu_seqlens=offsets, kernel_options={"backend": "warpdrive"}
    )
    assert isinstance(prepared.saved, ChunkKDAWarpdriveSaved)
    prepared.run(initial_state, output_final_state=True)
    grads = chunk_kda_prepare_backward(
        prepared.saved, d_output, initial_state, scale=prepared.scale
    )
    assert isinstance(grads, ChunkKDAWarpdriveBackward)
    _assert_gradients_equal(
        grads.run(d_final_state),
        chunk_warpdrive_packed_bwd_with_state_op(
            *operands, initial_state, d_final_state, SCALE, *PRECISION
        ),
    )

    # Reverse maps are warpdrive's own probes (test_kda_wd_native_summary covers their contents).
    bounds = torch.tensor([[0, 100], [100, 256]], dtype=torch.int32, device="cuda")
    assert grads.state_grad_summaries(bounds).shape == (2, 2, 256, 128)
    # Without an entry state the tape's backward keeps warpdrive's no-state arithmetic.
    no_state = chunk_kda_prepare_backward(prepared.saved, d_output, None, scale=prepared.scale)
    *no_state_grads, d_initial_state = no_state.run(None)
    assert d_initial_state is None
    _assert_gradients_equal(
        no_state_grads, chunk_warpdrive_packed_local_bwd_op(*operands, False, SCALE, *PRECISION)
    )


def test_stateful_backward_matches_fp64_reference_including_d_initial_state(
    backward_pieces: int,
) -> None:
    """All six gradients, including the entry-state cotangent, sit within the reference budget."""
    lengths = [100, 156]
    q, k, value, gate, beta, initial_state, d_output, d_final_state = _make_inputs(
        lengths, heads=1, gate_scale=MILD_GATE, seed=7
    )
    offsets = cumulative_sequence_offsets(lengths)
    actual = chunk_warpdrive_packed_bwd_with_state_op(
        q, k, value, gate, beta, d_output, offsets, initial_state, d_final_state, SCALE, *PRECISION
    )
    references = []
    for precision in (torch.float64, torch.float32):
        leaves = tuple(
            tensor.detach().to(precision).requires_grad_()
            for tensor in (q, k, value, gate, beta, initial_state)
        )
        output, final_state = kda_reference(
            *leaves, cu_seqlens=offsets, scale=SCALE, output_final_state=True
        )
        assert final_state is not None
        references.append(
            torch.autograd.grad(
                (output, final_state),
                leaves,
                (d_output.to(precision), d_final_state.to(precision)),
            )
        )
    high, low = references
    for name, actual_grad, high_grad, low_grad in zip(
        GRADIENT_NAMES, actual, high, low, strict=True
    ):
        assert_matches_low_precision_reference(actual_grad, high_grad, low_grad, name)
    # The entry state must actually reach the gradient: a dead state makes the check vacuous.
    assert high[5].abs().max() > 1e-3


@pytest.mark.parametrize("dtype", [torch.bfloat16, torch.float16])
def test_stateful_backward_ignores_poison_past_terminal_offset(
    backward_pieces: int, dtype: torch.dtype
) -> None:
    """Ragged TMA loads must ignore in-bounds storage past a document's terminal token."""
    lengths = [1, 0, 257]
    tokens = sum(lengths)
    q, k, value, gate, beta, initial_state, d_output, d_final_state = _make_inputs(
        lengths, heads=1, gate_scale=MILD_GATE, seed=7, dtype=dtype, tail_capacity=15
    )
    inputs = (q, k, value, gate, beta)
    offsets = cumulative_sequence_offsets(lengths)

    # Poison the output cotangent as well as the forward operands. Zero-valued padded
    # factors do not protect a valid gradient from a NaN cotangent in a TMA tile.
    for tensor in (*inputs, d_output):
        tensor[:, tokens:] = torch.nan
    leaves = clone_kda_inputs((*inputs, initial_state), requires_grad=True)
    output, final_state = chunk_kda(
        *leaves,
        cu_seqlens=offsets,
        output_final_state=True,
        kernel_options={"backend": "warpdrive", "exact_recompute": True},
    )
    assert final_state is not None
    grads = torch.autograd.grad((output, final_state), leaves, (d_output, d_final_state))
    valid_grads = (*[grad[:, :tokens] for grad in grads[:5]], grads[5])
    torch.testing.assert_close(final_state[1], initial_state[1], atol=0, rtol=0)
    torch.testing.assert_close(grads[5][1], d_final_state[1], atol=0, rtol=0)

    references = []
    for precision in (torch.float64, torch.float32):
        ref_leaves = clone_kda_inputs(
            (*[tensor[:, :tokens] for tensor in inputs], initial_state),
            dtype=precision,
            requires_grad=True,
        )
        ref_output, ref_final = kda_reference(*ref_leaves, cu_seqlens=offsets)
        assert ref_final is not None
        references.append(
            torch.autograd.grad(
                (ref_output, ref_final),
                ref_leaves,
                (d_output[:, :tokens].to(precision), d_final_state.to(precision)),
            )
        )
    for name, actual, high, low in zip(GRADIENT_NAMES, valid_grads, *references, strict=True):
        assert_matches_low_precision_reference(actual, high, low, name, source_dtype=dtype)
        assert_rms_matches_low_precision_reference(actual, high, low, name, source_dtype=dtype)


def _public_gradients(inputs, entry_state, offsets, loss: str, *, compile_fn=None):
    """The five input gradients of a public call that returns its final state."""
    leaves = tuple(tensor.detach().clone().requires_grad_() for tensor in inputs)

    def step(*operands):
        return chunk_kda(
            *operands,
            entry_state,
            cu_seqlens=offsets,
            output_final_state=True,
            kernel_options={"backend": "warpdrive"},
        )

    output, final_state = (compile_fn(step) if compile_fn else step)(*leaves)
    generator = torch.Generator(device="cuda").manual_seed(3)
    d_output = torch.randn(output.shape, device="cuda", generator=generator).to(output.dtype)
    d_final = torch.randn(final_state.shape, device="cuda", generator=generator)
    outs = {"output": (output,), "final": (final_state,), "both": (output, final_state)}[loss]
    cots = {"output": (d_output,), "final": (d_final,), "both": (d_output, d_final)}[loss]
    return _grads(outs, leaves, cots), cots


def _grads(outs, leaves, cotangents):
    """Gradients of every leaf; one the outputs do not depend on (q of the final state) is zero."""
    grads = torch.autograd.grad(outs, leaves, cotangents, allow_unused=True)
    return tuple(
        torch.zeros_like(leaf) if grad is None else grad
        for grad, leaf in zip(grads, leaves, strict=True)
    )


@pytest.mark.parametrize("loss", ["output", "final", "both"])
def test_final_state_without_entry_state_trains_like_a_zero_entry_state(loss: str) -> None:
    """With no entry state, the exit cotangent still reaches every input: the gradients equal a
    zero-entry-state call's and sit within the FP64/FP32 reference budget, eager and compiled."""
    lengths = [100, 156]
    q, k, value, gate, beta, *_ = _make_inputs(lengths, heads=1, gate_scale=MILD_GATE, seed=7)
    inputs, offsets = (q, k, value, gate, beta), cumulative_sequence_offsets(lengths)
    zeros = torch.zeros(len(lengths), 1, D, D, device="cuda")

    actual, cotangents = _public_gradients(inputs, None, offsets, loss)
    with_zeros, _ = _public_gradients(inputs, zeros, offsets, loss)
    compiled, _ = _public_gradients(
        inputs, None, offsets, loss, compile_fn=lambda fn: torch.compile(fn, fullgraph=True)
    )
    _assert_gradients_equal(actual, compiled)
    for name, got, want in zip(GRADIENT_NAMES, actual, with_zeros, strict=False):
        torch.testing.assert_close(got, want, rtol=1e-5, atol=1e-6, msg=name)

    references = []
    for precision in (torch.float64, torch.float32):
        leaves = tuple(tensor.detach().to(precision).requires_grad_() for tensor in inputs)
        output, final_state = kda_reference(
            *leaves, cu_seqlens=offsets, scale=SCALE, output_final_state=True
        )
        outs = {"output": (output,), "final": (final_state,), "both": (output, final_state)}[loss]
        references.append(_grads(outs, leaves, tuple(c.to(precision) for c in cotangents)))
    for name, got, high, low in zip(GRADIENT_NAMES, actual, *references, strict=False):
        assert_matches_low_precision_reference(got, high, low, name)


def test_public_stateful_backward_carries_a_tiny_cotangent_in_fp32(backward_pieces: int) -> None:
    """A ``2^-25`` exit cotangent reaches ``d_initial_state`` at FP32 precision in every plan.

    Zero Q/K/V reduce the backward to the per-channel decay ``dS_entry = dS_exit exp(sum gate)``,
    so rounding the carried cotangent to BF16 at any chunk, piece or work-item boundary would
    show as a relative error near ``2^-9``. The FP32 eager oracle drifts by about 1e-5 over these
    256 tokens; the closed form does not.
    """
    shape = (1, 256, 1, D)
    q, k, value = (torch.zeros(shape, device="cuda", dtype=torch.bfloat16) for _ in range(3))
    gate = torch.linspace(-0.02, -0.002, D, device="cuda").expand(shape).contiguous()
    beta = torch.full(shape[:-1], 0.5, device="cuda")
    state = torch.ones(1, 1, D, D, device="cuda", requires_grad=True)
    _, final_state = chunk_kda(
        q,
        k,
        value,
        gate,
        beta,
        state,
        output_final_state=True,
        kernel_options={"backend": "warpdrive"},
    )
    d_exit = 2.0**-25
    (actual,) = torch.autograd.grad(final_state, state, torch.full_like(state, d_exit))

    decay = gate.double().sum(dim=1).exp()  # [1, 1, K], broadcast over the value rows
    expected = (d_exit * decay).expand(actual.shape).float()
    torch.testing.assert_close(actual, expected, rtol=1e-5, atol=0.0)
