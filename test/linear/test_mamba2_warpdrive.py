"""Warpdrive Mamba2 (SSD) chunk forward on SM100-family GPUs against the FP64 recurrence.

The kernel carries the recurrent state in FP32 with FP32 log2 decays and rounds the MMA operands
to the activation dtype: ``C``, ``B`` and ``x`` as given, the A tiles ``C B^T exp2(g_i - g_j) dt_j``
(scaled by ``dt`` in FP32; FP16 score bands outside its range take a power-of-two scale), the decayed writes ``dt x exp2(g_63 - g)``
and the chunk-entry state read by ``C S^T``. The ``D`` skip and ``silu(z)`` gate apply to the
FP32 accumulator, so the output rounds once, and decays below ``2^-126`` split into normal
factors as in the Triton kernels. Guarantees assume finite log2 gate sums. The primary oracle is the FP64 token-by-token
recurrence on the same rounded inputs, the FP64 chunked reference a secondary check of the chunk
algebra; the FP32 eager recurrence sets the pointwise envelope, paired with an aggregate
relative-RMS bound in source-dtype epsilon.
"""

from __future__ import annotations

import math
from functools import partial

import pytest
import torch

from attn_gym._backends.arch import cuda_runs_sm100_kernels
from attn_gym._backends.cute.utils import requires_int64_abi
from attn_gym.linear import chunk_mamba2, recurrent_mamba2
from attn_gym.testing.kda import (
    assert_matches_low_precision_reference,
    assert_relative_rms_within,
    cumulative_sequence_offsets,
)
from attn_gym.testing.mamba2 import make_mamba2_inputs

pytestmark = pytest.mark.skipif(
    not cuda_runs_sm100_kernels(), reason="the warpdrive Mamba2 forward requires an SM100 GPU"
)

# On GB200, healthy cases measure at most 0.42 source-dtype eps of relative RMS error (the
# gated dense output; ungated outputs reach 0.41, final states and pool slots 0.30). The limit
# keeps about 2x headroom.
RMS_EPS_LIMIT = 0.8
# With A = -1, one 64-token chunk of these step sizes decays by 2^-155, below the FP32 range.
STEEP_DT = 155 * math.log(2) / 64
# A steep FP32 log2 decay sum carries about 1e-5 relative error into the decayed values.
DECAY_SUM_RTOL = 1e-4
# One rounding to BF16 (unit roundoff 2^-8).
BF16_ROUNDING_RTOL = 2**-7


def _inputs(batch, tokens, heads, groups, head_dim, state_dim, dtype, seed=0):
    return make_mamba2_inputs(
        batch,
        tokens,
        heads=heads,
        groups=groups,
        head_dim=head_dim,
        state_dim=state_dim,
        dtype=dtype,
        seed=seed,
    )


def _without_skip_and_gate(inputs):
    return {k: v for k, v in inputs.items() if k not in ("D", "z")}


def _constant_inputs(tokens, *, x=0.0, dt=0.0, B=0.0, C=0.0, dtype=torch.bfloat16):
    """One head with P = N = 64 and constant inputs, ``A = -1``."""

    def full(*shape, value, dtype=torch.float32):
        return torch.full(shape, value, device="cuda", dtype=dtype)

    return {
        "x": full(1, tokens, 1, 64, value=x, dtype=dtype),
        "dt": full(1, tokens, 1, value=dt),
        "A": full(1, value=-1.0),
        "B": full(1, tokens, 1, 64, value=B, dtype=dtype),
        "C": full(1, tokens, 1, 64, value=C, dtype=dtype),
    }


def _recurrence(inputs, precision=None, **kwargs):
    """The eager token-by-token recurrence on copies upcast to ``precision`` (by default the
    inputs' promoted precision: FP32 for 16-bit activations)."""
    if precision is not None:
        inputs = {name: tensor.to(precision) for name, tensor in inputs.items()}
    return recurrent_mamba2(**inputs, impl="reference", **kwargs)


def _references(inputs, **kwargs):
    """Per result (output, final state): the FP64 recurrence, the FP32 recurrence and the FP64
    chunked reference."""
    chunked = chunk_mamba2(
        **{name: tensor.double() for name, tensor in inputs.items()}, impl="reference", **kwargs
    )
    return tuple(
        zip(_recurrence(inputs, torch.float64, **kwargs), _recurrence(inputs, **kwargs), chunked)
    )


def _assert_close(actual, high, low, name, dtype):
    assert_matches_low_precision_reference(actual, high, low, name, source_dtype=dtype)
    assert_relative_rms_within(actual, high, name, max_eps=RMS_EPS_LIMIT, source_dtype=dtype)


def _assert_matches_references(actual, references, name, dtype):
    """``actual`` against the FP64 recurrence and the FP64 chunked reference, within the FP32
    recurrence's envelope (``references`` as one entry of ``_references``)."""
    high, low, chunked = references
    _assert_close(actual, high, low, name, dtype)
    _assert_close(actual, chunked, low, f"{name} (chunked reference)", dtype)


def _check(
    inputs, *, cu_seqlens=None, initial_state=None, final=True, skip_gate=False, softplus=True
):
    from attn_gym.linear.mamba2.impl.warpdrive import chunk_forward_warpdrive

    dtype = inputs["x"].dtype
    if not skip_gate:
        inputs = _without_skip_and_gate(inputs)
    kwargs = {"cu_seqlens": cu_seqlens, "output_final_state": final, "dt_softplus": softplus}
    with torch.no_grad():
        y, state = chunk_forward_warpdrive(**inputs, initial_state=initial_state, **kwargs)
        torch.cuda.synchronize()
        if initial_state is not None:
            inputs = {**inputs, "initial_state": initial_state}
        output_refs, state_refs = _references(inputs, **kwargs)
    active = y.shape[1] if cu_seqlens is None else int(cu_seqlens[-1])
    output_refs = [ref[:, :active] for ref in output_refs]
    _assert_matches_references(y[:, :active], output_refs, "output", dtype)
    if final:
        _assert_matches_references(state, state_refs, "final state", dtype)
    else:
        assert state is None


@pytest.mark.parametrize(
    ("lens", "heads", "groups", "head_dim", "state_dim", "dtype", "initial"),
    [
        # Partial, exact and one-past chunks, grouped B/C (two heads per group).
        ((1, 63, 64, 65, 128, 129), 4, 2, 64, 128, torch.bfloat16, True),
        # Empty sequences keep their entry state; no initial state runs the stateless peel.
        ((0, 70, 0, 5, 300), 4, 4, 64, 64, torch.float16, False),
        ((0, 70, 0, 5, 300), 2, 1, 128, 64, torch.bfloat16, True),
        # 160 items on at most 148 CTAs: ticket claims, rings wrapping across items, odd chunk
        # counts (a lone last chunk pair member).
        ((7,) * 39 + (1000,), 4, 1, 64, 128, torch.bfloat16, True),
        # P = 128 as two 64-column tiles (few tiles leave SMs idle) and as one tile.
        ((1, 65, 700), 4, 2, 128, 128, torch.float16, True),
        ((200, 333), 64, 8, 128, 128, torch.bfloat16, True),
        # Fewer tokens than one chunk in the whole batch.
        ((1, 5, 20), 2, 1, 64, 64, torch.bfloat16, True),
    ],
    ids=[
        "boundaries-grouped",
        "empty-no-state",
        "empty-state-p128",
        "many-items",
        "dv-split",
        "p128-one-tile",
        "tiny-batch",
    ],
)
def test_packed_matches_fp64_recurrence(lens, heads, groups, head_dim, state_dim, dtype, initial):
    inputs = _inputs(1, sum(lens) + 3, heads, groups, head_dim, state_dim, dtype)
    initial_state = None
    if initial:
        generator = torch.Generator(device="cuda").manual_seed(1)
        initial_state = torch.randn(
            len(lens), heads, head_dim, state_dim, device="cuda", generator=generator
        )
    _check(inputs, cu_seqlens=cumulative_sequence_offsets(lens), initial_state=initial_state)


@pytest.mark.parametrize("final", [True, False])
@pytest.mark.parametrize(
    ("batch", "heads", "head_dim", "dtype"),
    [(3, 8, 64, torch.bfloat16), (3, 8, 128, torch.float16), (2, 64, 128, torch.bfloat16)],
    ids=["p64", "p128-split", "p128-one-tile"],
)
def test_dense_batch_with_skip_and_gate(final, batch, heads, head_dim, dtype):
    """Per-channel D and random z on every value-tile layout: P = 64, P = 128 as two 64-column
    tiles, and P = 128 as one tile (enough tiles that the planner does not split)."""
    from attn_gym.linear._delta_rule.warpdrive.drivers.plan import ForwardPlan

    num_sm = torch.cuda.get_device_properties(0).multi_processor_count
    tiles = ForwardPlan.uncut(batch, heads, head_dim, num_sm).tiles_per_head
    assert tiles == (2 if head_dim == 128 and heads == 8 else 1)
    inputs = _inputs(batch, 200, heads, 2, head_dim, 128, dtype)
    if head_dim == 128:
        inputs["D"] = torch.randn(heads, head_dim, device="cuda")
    _check(inputs, final=final, skip_gate=True)


def test_strided_z_matches_its_contiguous_copy():
    """A z view with last stride 2 gives the bits of its contiguous copy."""
    from attn_gym.linear.mamba2.impl.warpdrive import chunk_forward_warpdrive

    inputs = _inputs(2, 100, 4, 2, 64, 64, torch.bfloat16)
    generator = torch.Generator(device="cuda").manual_seed(7)
    wide = torch.randn(2, 100, 4, 128, device="cuda", generator=generator, dtype=torch.bfloat16)
    strided = wide[..., ::2]
    assert strided.stride(-1) == 2
    with torch.no_grad():
        expected, _ = chunk_forward_warpdrive(
            **{**inputs, "z": strided.contiguous()}, dt_softplus=True
        )
        actual, _ = chunk_forward_warpdrive(**{**inputs, "z": strided}, dt_softplus=True)
    assert expected.isfinite().all()
    assert torch.equal(actual, expected)


def test_steep_and_near_zero_decays():
    """Steep heads decay past the FP32 range inside one chunk; near-zero heads keep a long
    memory. Both compare by value."""
    inputs = _inputs(1, 2048, 4, 2, 64, 128, torch.bfloat16)
    inputs["A"] = torch.tensor([-1.0, -16.0, -1e-4, -1e-6], device="cuda")
    inputs["dt"] = torch.full_like(inputs["dt"], STEEP_DT)
    inputs.pop("dt_bias")
    _check(inputs, softplus=False)
    # Model-range step sizes with near-zero decay: weak forgetting across 2048 tokens.
    weak = _inputs(1, 2048, 4, 2, 64, 128, torch.bfloat16, seed=3)
    weak["A"] = torch.full_like(weak["A"], -1e-5)
    generator = torch.Generator(device="cuda").manual_seed(2)
    _check(weak, initial_state=torch.randn(1, 4, 64, 128, device="cuda", generator=generator))


def _run(inputs, *, paged, initial_state=None):
    """The output and the state leaving the only sequence, through the chunk or paged entry (slot
    1 of a two-slot pool)."""
    from attn_gym.linear.mamba2.impl.warpdrive import (
        chunk_forward_warpdrive,
        paged_chunk_forward_warpdrive,
    )

    if initial_state is None:
        initial_state = torch.zeros(1, 1, 64, 64, device="cuda")
    with torch.no_grad():
        if not paged:
            return chunk_forward_warpdrive(
                **inputs, initial_state=initial_state, output_final_state=True
            )
        pool = torch.zeros(2, 1, 64, 64, device="cuda")
        pool[1] = initial_state[0]
        routes = torch.ones(1, dtype=torch.int32, device="cuda")
        output = paged_chunk_forward_warpdrive(**inputs, state_cache=pool, state_indices=routes)
        return output, pool[1:]


@pytest.mark.parametrize("paged", [False, True], ids=["chunk", "paged"])
def test_entry_state_decays_without_underflow(paged):
    """A 2^60 entry state decays by 2^-155 over one chunk: the final state is 2^-95 and the
    last output 2^-89. ``exp2`` of a decay formed alone flushes both to zero."""
    inputs = _constant_inputs(64, dt=STEEP_DT, C=1.0)
    initial_state = torch.full((1, 1, 64, 64), 2.0**60, device="cuda")
    output, state = _run(inputs, paged=paged, initial_state=initial_state)
    kwargs = {"initial_state": initial_state, "output_final_state": True}
    expected, expected_state = _recurrence(inputs, torch.float64, **kwargs)
    assert expected[0, -1, 0, 0].item() == pytest.approx(2.0**-89, rel=1e-3)
    torch.testing.assert_close(output.double(), expected, rtol=BF16_ROUNDING_RTOL, atol=0)
    torch.testing.assert_close(state.double(), expected_state, rtol=DECAY_SUM_RTOL, atol=0)


@pytest.mark.parametrize("paged", [False, True], ids=["chunk", "paged"])
def test_state_writes_decay_without_underflow(paged):
    """A 2^50 write decayed by 2^-155 within its chunk reaches the state as 2^-105; the
    decayed write is a normal BF16 MMA operand."""
    inputs = _constant_inputs(2, B=1.0)
    inputs["x"][:, 0] = 2.0**50
    inputs["dt"] = torch.tensor([1.0, 155 * math.log(2)], device="cuda").view(1, 2, 1)
    _, state = _run(inputs, paged=paged)
    _, expected_state = _recurrence(
        inputs,
        torch.float64,
        initial_state=torch.zeros(1, 1, 64, 64, device="cuda"),
        output_final_state=True,
    )
    torch.testing.assert_close(state.double(), expected_state, rtol=BF16_ROUNDING_RTOL, atol=0)


def test_in_chunk_reads_decay_without_underflow():
    """A 2^90 write on the first token, read by every token of a chunk decaying by 2^-155: the
    A tiles ``C B^T exp2(g_i - g_j)`` and the decayed write stay representable (down to an
    output of about 2^-56)."""
    inputs = _constant_inputs(64, dt=STEEP_DT, C=1.0)
    inputs["x"][:, 0] = 2.0**40
    inputs["B"][:, 0] = 2.0**50
    output, state = _run(inputs, paged=False)
    expected, expected_state = _recurrence(
        inputs,
        torch.float64,
        initial_state=torch.zeros(1, 1, 64, 64, device="cuda"),
        output_final_state=True,
    )
    # Three BF16 roundings reach the output (U, the A tile, the output) and two the state.
    torch.testing.assert_close(output.double(), expected, rtol=2**-6, atol=0)
    torch.testing.assert_close(state.double(), expected_state, rtol=2**-6, atol=0)


@pytest.mark.parametrize(
    "dt",
    [
        # Rounded by the parallel scan, g = [-126, -126.0000076, -126.0000076], but the padded
        # chunk end g[63] = -126: only the prefix range shows the steep chunk.
        [87.3365478515625, 2.379731995461043e-6, 2.379731995461043e-6],
        # A negative step recovers to g[1] = -115 after g[0] = -155.
        [155 * math.log(2), -40 * math.log(2)],
    ],
    ids=["nonmonotone-scan", "mixed-sign"],
)
def test_entry_state_reads_follow_the_steepest_prefix(dt):
    """A 2^60 entry state read by tokens whose decays reach below 2^-126 inside a chunk that
    does not end below it: every output is a representable nonzero value (about 2^-60 or
    2^-89), as is the final state."""
    inputs = _constant_inputs(len(dt), C=1.0)
    inputs["dt"] = torch.tensor(dt, device="cuda").view(1, -1, 1)
    initial_state = torch.full((1, 1, 64, 64), 2.0**60, device="cuda")
    output, state = _run(inputs, paged=False, initial_state=initial_state)
    kwargs = {"initial_state": initial_state, "output_final_state": True}
    expected, expected_state = _recurrence(inputs, torch.float64, **kwargs)
    assert expected.abs().min().item() > 2.0**-100
    torch.testing.assert_close(output.double(), expected, rtol=BF16_ROUNDING_RTOL, atol=0)
    torch.testing.assert_close(state.double(), expected_state, rtol=DECAY_SUM_RTOL, atol=0)


@pytest.mark.parametrize("paged", [False, True], ids=["chunk", "paged"])
@pytest.mark.parametrize(("bc", "dt"), [(32.0, 1 / 16), (64.0, 1 / 8)], ids=["4096", "32768"])
def test_fp16_scores_take_dt_before_their_rounding(paged, bc, dt):
    """One token with ``x = 1``: ``C B^T = 64 bc^2`` (65536 or 262144) overflows FP16, but the
    A tile ``C B^T dt`` (4096 or 32768) does not, so the output matches the FP64 recurrence
    exactly, as Triton's does."""
    inputs = _constant_inputs(1, x=1.0, dt=dt, B=bc, C=bc, dtype=torch.float16)
    output, state = _run(inputs, paged=paged)
    kwargs = {
        "initial_state": torch.zeros(1, 1, 64, 64, device="cuda"),
        "output_final_state": True,
    }
    expected, expected_state = _recurrence(inputs, torch.float64, **kwargs)
    assert expected.max().item() == 64 * bc * bc * dt
    torch.testing.assert_close(output.double(), expected, rtol=0, atol=0)
    torch.testing.assert_close(state.double(), expected_state, rtol=0, atol=0)


@pytest.mark.parametrize("paged", [False, True], ids=["chunk", "paged"])
def test_fp16_score_overflow_with_finite_output(paged):
    """The first score is 64 * 32**2 = 65536 but its output is 4096. At the next
    chunk a second overflowing score partly cancels the carried state. The final row
    reads the same state with an in-range score."""
    from attn_gym.linear.mamba2.impl.warpdrive import chunk_forward_warpdrive

    inputs = _constant_inputs(66, dt=1.0, dtype=torch.float16)
    inputs["A"].zero_()  # no decay
    inputs["x"][:, 0], inputs["x"][:, 64] = 1 / 16, -1 / 32
    inputs["B"][:, (0, 64)] = 32.0
    inputs["C"][:, (0, 64)] = 32.0
    inputs["C"][:, (17, 65)] = 1 / 32
    inputs["C"][:, 33] = 128.0  # a different band needs a larger power of two
    if paged:
        output, state = _run(inputs, paged=True)
    else:
        output, state = chunk_forward_warpdrive(**inputs, output_final_state=True)
    expected, expected_state = _recurrence(inputs, torch.float64, output_final_state=True)
    assert expected[0, (0, 17, 33, 64, 65), 0, 0].tolist() == [4096, 4, 16384, 2048, 2]
    torch.testing.assert_close(output.double(), expected, rtol=0, atol=0)
    torch.testing.assert_close(state.double(), expected_state, rtol=0, atol=0)


@pytest.mark.parametrize("dt", [[1.0, 1.0], [1.0, 155 * math.log(2)]], ids=["flat", "steep"])
def test_scores_above_the_diagonal_never_reach_the_output(dt):
    """``C_0 = B_1 = 2^70 e_0`` and ``B_0 = C_1 = 0``: every causal score is 0, so the output is
    exactly 0, but the never-read score ``C_0 B_1 = 2^140`` overflows FP32. Masking it by a
    zero decay would give ``inf * 0 = NaN`` in both rows."""
    inputs = _constant_inputs(2)
    inputs["dt"] = torch.tensor(dt, device="cuda").view(1, 2, 1)
    inputs["x"][..., 0] = 1.0
    inputs["C"][:, 0, :, 0] = 2.0**70
    inputs["B"][:, 1, :, 0] = 2.0**70
    output, state = _run(inputs, paged=False)
    kwargs = {
        "initial_state": torch.zeros(1, 1, 64, 64, device="cuda"),
        "output_final_state": True,
    }
    expected, expected_state = _recurrence(inputs, torch.float64, **kwargs)
    assert torch.equal(expected, torch.zeros_like(expected))
    torch.testing.assert_close(output.double(), expected, rtol=0, atol=0)
    torch.testing.assert_close(state.double(), expected_state, rtol=BF16_ROUNDING_RTOL, atol=0)


@pytest.mark.xfail(strict=True, raises=AssertionError, reason="log2 gate sums must be finite")
def test_log2_gate_overflow_is_outside_the_contract():
    """``dt A = -3e38`` resets the state (decay ``exp(-3e38) = 0``: state 3, output 192), but
    its log2 overflows to ``-inf`` and ``-inf - -inf`` gives NaN, as in the Triton kernels."""
    inputs = _constant_inputs(1, x=1.0, dt=3.0, B=1.0, C=1.0)
    inputs["A"] = torch.full((1,), -1e38, device="cuda")
    output, state = _run(inputs, paged=False)
    torch.testing.assert_close(output, torch.full_like(output, 192.0), rtol=0, atol=0)
    torch.testing.assert_close(state, torch.full_like(state, 3.0), rtol=0, atol=0)


@pytest.mark.parametrize("paged", [False, True], ids=["chunk", "paged"])
def test_fp16_skip_cancels_an_overflowing_state_read(paged):
    """The FP16 state read 64 * 2048 = 131072 overflows FP16; the skip ``D x = -131072`` cancels
    it in FP32 before the output's rounding."""
    inputs = _constant_inputs(1, x=2048.0, dt=1.0, B=1.0, C=1.0, dtype=torch.float16)
    inputs["D"] = torch.full((1,), -64.0, device="cuda")
    output, _ = _run(inputs, paged=paged)
    assert torch.equal(output, torch.zeros_like(output))


ROUTES = [3, 0, 5, -1, 2, 6]
HAS_INITIAL = [True, True, False, True, True, False]
LENGTHS = [40, 12, 130, 9, 0, 0]


@pytest.mark.parametrize("pool_dtype", [torch.float32, torch.bfloat16])
@pytest.mark.parametrize("masked", [True, False])
@pytest.mark.parametrize("skip_gate", [False, True])
def test_paged_routes(pool_dtype, masked, skip_gate):
    """Positive routes advance their slot (fresh slots from zero, empty fresh ones cleared);
    non-positive routes give zero output, with or without the skip and gate, and leave every
    other slot bit-identical."""
    from attn_gym.linear.mamba2.impl.warpdrive import paged_chunk_forward_warpdrive

    heads, head_dim, state_dim = 4, 64, 128
    inputs = _inputs(1, sum(LENGTHS) + 4, heads, 2, head_dim, state_dim, torch.bfloat16)
    if not skip_gate:
        inputs = _without_skip_and_gate(inputs)
    generator = torch.Generator(device="cuda").manual_seed(4)
    pool = torch.randn(8, heads, head_dim, state_dim, device="cuda", generator=generator)
    pool = pool.to(pool_dtype)
    has_initial = HAS_INITIAL if masked else [True] * len(ROUTES)
    entry = torch.stack(
        [
            pool[route].float() if route > 0 and resume else torch.zeros_like(pool[0].float())
            for route, resume in zip(ROUTES, has_initial)
        ]
    )
    before = pool.clone()
    cu_seqlens = cumulative_sequence_offsets(LENGTHS)
    with torch.no_grad():
        output = paged_chunk_forward_warpdrive(
            **inputs,
            state_cache=pool,
            state_indices=torch.tensor(ROUTES, dtype=torch.int32, device="cuda"),
            has_initial_state=torch.tensor(has_initial, device="cuda") if masked else None,
            cu_seqlens=cu_seqlens,
            dt_softplus=True,
        )
        torch.cuda.synchronize()
        kwargs = {"cu_seqlens": cu_seqlens, "output_final_state": True, "dt_softplus": True}
        output_refs, state_refs = _references({**inputs, "initial_state": entry}, **kwargs)
    for sequence, route in enumerate(ROUTES):
        span = slice(int(cu_seqlens[sequence]), int(cu_seqlens[sequence + 1]))
        if route <= 0:
            assert output[:, span].eq(0).all(), "null routes produce zero output"
            continue
        if span.start < span.stop:
            refs = [ref[:, span] for ref in output_refs]
            _assert_matches_references(output[:, span], refs, f"output {sequence}", torch.bfloat16)
        # A BF16 pool adds one rounding, inside the pointwise rounding band.
        refs = [ref[sequence] for ref in state_refs]
        _assert_matches_references(pool[route], refs, f"slot {route}", torch.bfloat16)
    untouched = [slot for slot in range(8) if slot not in [r for r in ROUTES if r > 0]]
    assert torch.equal(pool[untouched], before[untouched])


def _paged_args():
    inputs = _inputs(1, 10, 2, 1, 64, 64, torch.bfloat16)
    return {
        **inputs,
        "state_cache": torch.zeros(3, 2, 64, 64, device="cuda"),
        "state_indices": torch.tensor([1, 2], dtype=torch.int32, device="cuda"),
        "cu_seqlens": cumulative_sequence_offsets([4, 6]),
        "has_initial_state": torch.tensor([True, False], device="cuda"),
        "dt_softplus": True,
    }


@pytest.mark.parametrize(
    "name",
    ["x", "dt", "A", "B", "C", "D", "z", "dt_bias", "state_indices", "cu_seqlens"]
    + ["has_initial_state"],
)
def test_paged_rejects_a_pool_aliasing_a_read_only_input(name):
    """The kernel writes the pool while other CTAs still read the inputs."""
    from attn_gym.linear.mamba2.impl.warpdrive import paged_chunk_forward_warpdrive

    args = _paged_args()
    original = args[name]
    pool_bytes = args["state_cache"].view(-1).view(torch.uint8)
    nbytes = original.numel() * original.element_size()
    args[name] = pool_bytes[:nbytes].view(original.dtype).view(original.shape).copy_(original)
    with torch.no_grad(), pytest.raises(ValueError, match="state_cache must not alias"):
        paged_chunk_forward_warpdrive(**args)


@pytest.mark.parametrize(
    ("paged", "name"),
    [(False, name) for name in ("x", "dt", "A", "B", "C", "D", "z", "dt_bias", "initial_state")]
    + [(True, name) for name in ("x", "dt", "A", "B", "C", "D", "z", "dt_bias", "state_cache")],
)
def test_rejects_grad_tracked_inputs(paged, name):
    """The forward is inference-only: it would silently drop the gradients."""
    from attn_gym.linear.mamba2.impl.warpdrive import (
        chunk_forward_warpdrive,
        paged_chunk_forward_warpdrive,
    )

    if paged:
        args, run = _paged_args(), paged_chunk_forward_warpdrive
    else:
        args = {**_inputs(1, 10, 2, 1, 64, 64, torch.bfloat16), "dt_softplus": True}
        args["initial_state"] = torch.zeros(1, 2, 64, 64, device="cuda")
        run = chunk_forward_warpdrive
    args[name] = args[name].detach().clone().requires_grad_()
    with pytest.raises(RuntimeError, match="inference-only"):
        run(**args)


def test_fp64_dt_bias_transforms_step_sizes_in_fp32():
    """The kernel reads FP32 step sizes: an FP64 bias must not promote them."""
    from attn_gym.linear.mamba2.impl.warpdrive import chunk_forward_warpdrive

    inputs = _without_skip_and_gate(_inputs(1, 100, 4, 2, 64, 64, torch.bfloat16))
    kwargs = {"dt_softplus": True, "output_final_state": True}
    with torch.no_grad():
        expected = chunk_forward_warpdrive(**inputs, **kwargs)
        wide_bias = {**inputs, "dt_bias": inputs["dt_bias"].double()}
        actual = chunk_forward_warpdrive(**wide_bias, **kwargs)
    for value, reference in zip(actual, expected, strict=True):
        assert torch.equal(value, reference)


def test_rejects_more_heads_than_the_launch_addresses():
    """Heads beyond 65535 (the Triton bound) are rejected by the entry validation, before the
    step-size transform or any other preparation."""
    from attn_gym.linear.mamba2.impl.warpdrive import chunk_forward_warpdrive

    inputs = _constant_inputs(1)
    heads = 65536
    inputs["x"] = inputs["x"].expand(1, 1, heads, 64)
    inputs["dt"] = inputs["dt"].expand(1, 1, heads)
    inputs["A"] = inputs["A"].expand(heads)
    with torch.no_grad(), pytest.raises(ValueError, match="65535 heads"):
        chunk_forward_warpdrive(**inputs)


def test_compiles_for_the_input_device(monkeypatch, tmp_path, traced_compiles):
    """The kernel targets x's GPU, not CuTeDSL's default architecture (ordinal 0's)."""
    from cutlass.cutlass_dsl import CuTeDSL

    from attn_gym.linear._delta_rule.warpdrive.bundles import mamba2_forward
    from attn_gym.warpdrive.ptx_check import capture_ptx

    envar = CuTeDSL._get_dsl().envar
    monkeypatch.setattr(envar, "arch", "sm_80")  # model a different ordinal 0
    monkeypatch.delenv("CUTE_DSL_ARCH", raising=False)
    mamba2_forward._compile_mamba2_forward.cache_clear()
    try:
        with capture_ptx(tmp_path):
            _check(_inputs(1, 70, 4, 2, 64, 64, torch.bfloat16), final=True)
        major, minor = torch.cuda.get_device_capability()
        ptxs = list(tmp_path.glob("*.ptx"))
        assert ptxs and all(f".target sm_{major}{minor}a" in p.read_text() for p in ptxs), ptxs
    finally:
        mamba2_forward._compile_mamba2_forward.cache_clear()


def _wide_state(sequences, heads):
    """A zero ``[1, H, 64, 128]`` state whose unused slot stride exceeds INT32_MAX."""
    assert sequences == 1
    stride = (2**31 + 16, 64 * 128, 128, 1)
    state = torch.empty_strided((1, heads, 64, 128), stride, device="cuda").zero_()
    assert requires_int64_abi(state)
    return state


def _element_aligned_pool(slots, heads):
    """A zero pool with padded slots whose rows are 4-byte but not 16-byte aligned."""
    row = heads * 64 * 128
    storage = torch.zeros(1 + slots * (row + 4), device="cuda")
    return storage[1:].view(slots, row + 4)[:, :row].view(slots, heads, 64, 128)


def test_reuses_one_compile_across_runtime_shapes():
    """Tokens, sequences, heads and groups stay runtime values of one specialization per
    layout class; total token counts cover 1, 64, 80, other values and a ragged tail. The
    int64 ABI and an element-aligned pool each compile once more."""
    from attn_gym.linear._delta_rule.warpdrive.bundles import mamba2_forward
    from attn_gym.linear.mamba2.impl.warpdrive import (
        chunk_forward_warpdrive,
        paged_chunk_forward_warpdrive,
    )

    def zero_state(sequences, heads):
        return torch.zeros(sequences, heads, 64, 128, device="cuda")

    # (lens, heads, groups, layout): enough tiles per SM that P = 64 never splits.
    calls = [
        ((1,), 64, 1, zero_state),
        ((64, 16, 1), 64, 4, zero_state),
        ((5000, 1, 17), 128, 8, zero_state),
        ((64,), 64, 2, zero_state),
        ((30, 50), 64, 1, zero_state),
        ((1,), 64, 1, _wide_state),
        ((80,), 128, 2, _wide_state),
        ((3, 61), 64, 2, _element_aligned_pool),
        ((64, 16), 128, 1, _element_aligned_pool),
    ]
    mamba2_forward._compile_mamba2_forward.cache_clear()
    for lens, heads, groups, layout in calls:
        inputs = _without_skip_and_gate(
            _inputs(1, sum(lens), heads, groups, 64, 128, torch.bfloat16)
        )
        kwargs = {"cu_seqlens": cumulative_sequence_offsets(lens), "dt_softplus": True}
        with torch.no_grad():
            if layout is _element_aligned_pool:
                routes = torch.arange(1, len(lens) + 1, dtype=torch.int32, device="cuda")
                pool = layout(len(lens) + 1, heads)
                paged_chunk_forward_warpdrive(
                    **inputs, state_cache=pool, state_indices=routes, **kwargs
                )
            else:
                chunk_forward_warpdrive(
                    **inputs,
                    initial_state=layout(len(lens), heads),
                    output_final_state=True,
                    **kwargs,
                )
    torch.cuda.synchronize()
    info = mamba2_forward._compile_mamba2_forward.cache_info()
    assert info.currsize == 3, info
    assert info.hits + info.misses == len(calls), info


# Each backend measures at most RMS_EPS_LIMIT from the FP64 recurrence, so they differ by at
# most twice that.
BACKEND_RMS_EPS_LIMIT = 2 * RMS_EPS_LIMIT
TRITON = {"kernel_options": {"backend": "fused"}}


@pytest.mark.parametrize(
    ("head_dim", "dtype"), [(64, torch.bfloat16), (128, torch.float16)], ids=["p64", "p128"]
)
def test_matches_triton_fused(head_dim, dtype):
    """The warpdrive chunk and paged forwards agree with Triton's ``chunk_mamba2`` and
    ``paged_chunk_mamba2`` (pinned to Triton) on packed sequences with the skip, gate and entry states."""
    from attn_gym.linear import paged_chunk_mamba2
    from attn_gym.linear.mamba2.impl.warpdrive import (
        chunk_forward_warpdrive,
        paged_chunk_forward_warpdrive,
    )

    lens = (1, 64, 65, 700)
    cu_seqlens = cumulative_sequence_offsets(lens)
    inputs = _inputs(1, sum(lens), 8, 2, head_dim, 128, dtype)
    inputs["D"] = torch.randn(8, head_dim, device="cuda") if head_dim == 128 else inputs["D"]
    generator = torch.Generator(device="cuda").manual_seed(6)
    initial = torch.randn(len(lens), 8, head_dim, 128, device="cuda", generator=generator)
    pool = torch.randn(len(lens) + 1, 8, head_dim, 128, device="cuda", generator=generator)
    routes = torch.tensor([2, 0, 4, 1], dtype=torch.int32, device="cuda")
    kwargs = {"cu_seqlens": cu_seqlens, "dt_softplus": True}
    dense = {"initial_state": initial, "output_final_state": True, **kwargs}
    with torch.no_grad():
        results = [
            forward(**inputs, **dense)
            for forward in (chunk_forward_warpdrive, partial(chunk_mamba2, **TRITON))
        ]
        pools = [pool.clone(), pool.clone()]
        paged = [
            forward(**inputs, state_cache=slots, state_indices=routes, **kwargs)
            for forward, slots in zip(
                (paged_chunk_forward_warpdrive, partial(paged_chunk_mamba2, **TRITON)),
                pools,
                strict=True,
            )
        ]
    (y, state), (triton_y, triton_state) = results
    for name, actual, expected in (
        ("output", y, triton_y),
        ("final state", state, triton_state),
        ("paged output", paged[0], paged[1]),
        ("pool", pools[0], pools[1]),
    ):
        assert_relative_rms_within(
            actual, expected, name, max_eps=BACKEND_RMS_EPS_LIMIT, source_dtype=dtype
        )


def _checked_build_cases():
    """Outputs and states of no-chunk, one-chunk, pipeline-wrapping and ragged-tail sequences,
    dense with a steep head and paged with the skip and gate."""
    from attn_gym.linear.mamba2.impl.warpdrive import (
        chunk_forward_warpdrive,
        paged_chunk_forward_warpdrive,
    )

    lens = (0, 1, 64, 65, 600)
    cu_seqlens = cumulative_sequence_offsets(lens)
    inputs = _inputs(1, sum(lens), 4, 2, 64, 128, torch.bfloat16)
    inputs["A"][0] = -16.0  # with softplus step sizes, some chunks of head 0 are steep
    generator = torch.Generator(device="cuda").manual_seed(5)
    initial = torch.randn(len(lens), 4, 64, 128, device="cuda", generator=generator)
    pool = torch.randn(len(lens) + 1, 4, 64, 128, device="cuda", generator=generator)
    routes = torch.tensor([1, 2, 0, 4, 5], dtype=torch.int32, device="cuda")
    with torch.no_grad():
        y, state = chunk_forward_warpdrive(
            **_without_skip_and_gate(inputs),
            initial_state=initial,
            cu_seqlens=cu_seqlens,
            output_final_state=True,
            dt_softplus=True,
        )
        paged_y = paged_chunk_forward_warpdrive(
            **inputs,
            state_cache=pool,
            state_indices=routes,
            cu_seqlens=cu_seqlens,
            dt_softplus=True,
        )
    return y, state, paged_y, pool


def test_checked_build_matches_production(monkeypatch, tmp_path):
    """A ``checked=True`` build (every tensor index compared with its extent) gives bit-identical
    results on zero, one and many chunks per item and a ragged tail, and leaves no fence or
    alias finding."""
    from attn_gym.linear._delta_rule.warpdrive import mamba2_prefill
    from attn_gym.linear._delta_rule.warpdrive.bundles import mamba2_forward

    expected = _checked_build_cases()
    built = []

    def checked_prefill(*args, **kwargs):
        built.append(mamba2_prefill.Mamba2Prefill(*args, **kwargs).with_settings(checked=True))
        return built[-1]

    monkeypatch.setenv("WARPDRIVE_CACHE_DIR", str(tmp_path))
    monkeypatch.setattr(mamba2_forward, "Mamba2Prefill", checked_prefill)
    mamba2_forward._compile_mamba2_forward.cache_clear()
    try:
        actual = _checked_build_cases()
        torch.cuda.synchronize()
    finally:
        mamba2_forward._compile_mamba2_forward.cache_clear()
    assert len(built) == 2 and all(op.checked for op in built), built
    for production, checked in zip(expected, actual, strict=True):
        assert torch.equal(production, checked)
    for op in built:
        checks = op.checks()
        assert "missing fence" not in checks.fences.values(), op.describe()
        assert "potential hazard" not in checks.aliases.values(), op.describe()


@pytest.mark.parametrize(
    ("paged", "skip_gate", "save_pre_gate"),
    [(False, False, False), (False, True, False), (True, True, False), (False, True, True)],
    ids=["dense-ungated", "dense-skip-gate", "paged-skip-gate", "training-skip-gate"],
)
def test_bundle_ptx_is_fenced(tmp_path, paged, skip_gate, save_pre_gate):
    """Check the raw TMEM handoffs and teardown, and fence/commit/wait for bulk stores.

    Only the ungated path TMA-stores O. Gated prefill vector-stores the final output from
    registers, with inline step preparation and no tapes in the inference configurations.
    """
    import cutlass

    from attn_gym.linear._delta_rule.warpdrive.bundles import mamba2_forward
    from attn_gym.testing.warpdrive import assert_state_pipeline_ptx

    state = cutlass.BFloat16 if paged else cutlass.Float32
    args = (cutlass.BFloat16, state, 148, True, True, paged, paged, 128, 64, 1, False)
    raw_dt = skip_gate and not save_pre_gate
    assert_state_pipeline_ptx(
        tmp_path,
        mamba2_forward._compile_mamba2_forward,
        *args,
        has_skip=skip_gate,
        has_out_gate=skip_gate,
        save_pre_gate=save_pre_gate,
        raw_dt=raw_dt,
        has_dt_bias=raw_dt,
        dt_softplus=raw_dt,
    )
