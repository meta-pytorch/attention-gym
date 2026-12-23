"""Staged KDA/GDN primitives and the context-parallel routing simulated in one process."""

from __future__ import annotations

import importlib.util
import itertools
import pickle
from collections.abc import Callable
from functools import partial
from typing import NamedTuple

import pytest
import torch
from torch.utils._python_dispatch import TorchDispatchMode

pytest.importorskip("cutlass")

import attn_gym.linear.context_parallel as cp_impl
from attn_gym._backends.arch import cuda_runs_sm100_kernels
from attn_gym.linear._delta_rule.span import CHUNK_SIZE
from attn_gym.linear.context_parallel import (
    ContextParallelPlan,
    compose_entry_states,
    compose_exit_cotangents,
    compose_summaries,
    grad_summary_slots,
    merge_state,
    summary_slots,
)
from attn_gym.linear.gdn import chunk_gdn, context_parallel_gdn
from attn_gym.linear.gdn.stages import chunk_gdn_prepare, chunk_gdn_prepare_backward
from attn_gym.linear.kda import chunk_kda, context_parallel_kda
from attn_gym.linear.kda.constants import LOG2_E
from attn_gym.linear.kda.stages import chunk_kda_prepare, chunk_kda_prepare_backward
from attn_gym.testing.gdn import make_gdn_test_inputs
from attn_gym.testing.kda import (
    assert_matches_low_precision_reference,
    assert_relative_rms_within,
    make_kda_test_inputs,
    relative_rms_error,
)

HEAD_DIM = 128

requires_kda_target = pytest.mark.skipif(
    not (torch.cuda.is_available() and torch.cuda.get_device_capability()[0] >= 8),
    reason="fused delta-rule kernels require CUDA capability 8.0+",
)


Inputs = tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]


class Op(NamedTuple):
    """One delta-rule variant: its public op, staged entry points, and shared input factory."""

    chunk: Callable[..., tuple[torch.Tensor, torch.Tensor | None]]
    reference: Callable[..., tuple[torch.Tensor, torch.Tensor | None]]
    prepare: Callable[..., object]
    prepare_backward: Callable[..., object]
    factory: Callable[..., Inputs]  # (tokens, *, key_heads, value_heads, seed, dtype)
    key_heads: int
    value_heads: int
    warpdrive: bool = False  # Packed-only stages whose handles have no chunk metadata.

    def make_inputs(self, tokens: int, seed: int, dtype: torch.dtype = torch.bfloat16) -> Inputs:
        return self.factory(tokens, key_heads=self.key_heads, value_heads=self.value_heads, seed=seed, dtype=dtype)

    def public_gradients(
        self,
        inputs: Inputs,
        initial_state: torch.Tensor | None,
        cu_seqlens: torch.Tensor | None,
        d_output: torch.Tensor | None,
        d_final_state: torch.Tensor | None,
        *,
        scale: float | None = None,
    ) -> tuple[torch.Tensor, ...]:
        """Public-op gradients; a None cotangent drops that loss term."""
        leaves = tuple(tensor.detach().clone().requires_grad_() for tensor in inputs)
        if initial_state is not None:
            leaves += (initial_state.detach().clone().requires_grad_(),)
        output, final_state = self.chunk(*leaves, cu_seqlens=cu_seqlens, output_final_state=True, scale=scale)
        terms = [(output, d_output), (final_state, d_final_state)]
        outputs, cotangents = zip(*(term for term in terms if term[1] is not None), strict=True)
        return torch.autograd.grad(outputs, leaves, cotangents)


def assert_sharded_matches(
    name: str,
    actual: torch.Tensor,
    reference: torch.Tensor,
    unsharded: torch.Tensor,
    *,
    dtype,
    budget: torch.Tensor | None = None,
) -> None:
    """Sharding must not cost accuracy.

    Pointwise within the unsharded op's own budget against the FP32 oracle, and in aggregate
    within 1.5x of the unsharded op's relative RMS error: sharding only reorders accumulation, so
    a systematic precision loss in the summary path would show up as a multiple. ``budget`` is an
    optional per-element absolute error floor the sharded result may meet instead (see
    :func:`kda_dbeta_pack_budget`); it is reduced like the metric, so RMS(budget) / RMS(reference).
    """
    assert_matches_low_precision_reference(actual, reference, unsharded, name, source_dtype=dtype)
    sharded = relative_rms_error(actual, reference)
    baseline = relative_rms_error(unsharded, reference)
    floor = 0.0 if budget is None else relative_rms_error(reference + budget, reference)
    assert sharded <= max(1.5 * baseline + 1e-6, floor), (name, sharded, baseline, floor)


def kda_delta_residuals(k: torch.Tensor, v: torch.Tensor, gate: torch.Tensor, beta: torch.Tensor) -> torch.Tensor:
    """FP64 per-token delta-rule residual ``v_t - S_t k_t`` (decayed entering state) as [T, H, V]."""
    k64, v64, decay, beta64 = (
        k.double(),
        v.double(),
        (gate.double() * LOG2_E).exp2(),
        beta.double(),
    )
    _, tokens, heads, dim_k = k.shape
    state = torch.zeros(heads, v.shape[-1], dim_k, dtype=torch.float64, device=k.device)
    residuals = torch.empty(tokens, heads, v.shape[-1], dtype=torch.float64, device=k.device)
    for t in range(tokens):
        state = state * decay[0, t][:, None, :]
        residuals[t] = v64[0, t] - torch.einsum("hvk,hk->hv", state, k64[0, t])
        state = state + torch.einsum("hv,hk->hvk", residuals[t] * beta64[0, t][:, None], k64[0, t])
    return residuals


def kda_dbeta_pack_budget(inputs, d_value: torch.Tensor, token_ids: torch.Tensor, *, dtype) -> torch.Tensor:
    """Per-token dBeta error the bf16/fp16 kernels' operand packing can produce, as [1, len, H].

    ``dbeta_t = sum_v dY_tv * (v - S k)_tv`` where the kernels form ``dY`` from b16-packed MMA
    operands (``dU`` and the state cotangent), so each product carries an independent relative
    rounding of ``eps``; the random-walk sum is ``eps * ||dY_t * resid_t||_2``. ``dY = dv / beta``
    since ``dv = beta * dY``. Sharding a document mid-chunk changes which rounding realization
    the terminal chunk sees; with an O(1) FP32 state cotangent that chunk dominates the dbeta
    RMS, so the sharded/unsharded ratio is noise (0.8x-1.8x over seeds) rather than a precision
    signal, while every other gradient and every interior token stays at the 1.0x ratio.
    """
    _, k, v, gate, beta = inputs
    residuals = kda_delta_residuals(k, v, gate, beta)[token_ids]
    d_y = d_value[0, token_ids].double() / beta[0, token_ids].double()[..., None]
    return (torch.finfo(dtype).eps * (d_y * residuals).norm(dim=-1))[None]


def kda_inputs(tokens: int, *, key_heads: int, value_heads: int, seed: int, dtype) -> Inputs:
    assert key_heads == value_heads, "KDA has no grouped key heads"
    return make_kda_test_inputs(tokens, heads=value_heads, seed=seed, dtype=dtype, normalize_qk=True)


def gdn_inputs(tokens: int, *, key_heads: int, value_heads: int, seed: int, dtype) -> Inputs:
    return make_gdn_test_inputs(tokens, key_heads=key_heads, value_heads=value_heads, seed=seed, dtype=dtype)[:5]


# The default backend runs warpdrive on SM100-family GPUs, so the fused variants name their
# backend.
FUSED = {"backend": "fused"}
KDA = Op(
    partial(chunk_kda, kernel_options=FUSED),
    partial(chunk_kda, impl="reference"),
    partial(chunk_kda_prepare, kernel_options=FUSED),
    chunk_kda_prepare_backward,
    kda_inputs,
    key_heads=2,
    value_heads=2,
)
GDN = Op(
    partial(chunk_gdn, impl="fused", kernel_options=FUSED),
    partial(chunk_gdn, impl="reference"),
    partial(chunk_gdn_prepare, kernel_options=FUSED),
    chunk_gdn_prepare_backward,
    gdn_inputs,
    key_heads=2,
    value_heads=2,
)
WARPDRIVE = {"backend": "warpdrive"}
requires_warpdrive = pytest.mark.skipif(
    importlib.util.find_spec("cutlass.cute") is None or not torch.cuda.is_available() or not cuda_runs_sm100_kernels(),
    reason="warpdrive requires CuTeDSL on an SM100-family GPU",
)
# The warpdrive stages dispatch as their public ops do, so the public gradients are the oracle.
KDA_WARPDRIVE = KDA._replace(
    chunk=partial(chunk_kda, kernel_options=WARPDRIVE),
    prepare=partial(chunk_kda_prepare, kernel_options=WARPDRIVE),
    warpdrive=True,
)
GDN_WARPDRIVE = GDN._replace(
    chunk=partial(chunk_gdn, kernel_options=WARPDRIVE),
    prepare=partial(chunk_gdn_prepare, kernel_options=WARPDRIVE),
    warpdrive=True,
)
WARPDRIVE_OPS = [
    pytest.param(KDA_WARPDRIVE, id="kda-warpdrive", marks=requires_warpdrive),
    pytest.param(GDN_WARPDRIVE, id="gdn-warpdrive", marks=requires_warpdrive),
    pytest.param(GDN_WARPDRIVE._replace(key_heads=1), id="gdn-warpdrive-gqa", marks=requires_warpdrive),
]
op_param = pytest.mark.parametrize(
    "op",
    [
        pytest.param(KDA, id="kda"),
        pytest.param(GDN, id="gdn"),
        pytest.param(GDN._replace(key_heads=1), id="gdn-gqa"),
        *WARPDRIVE_OPS,
    ],
)


@pytest.mark.skipif(not torch.cuda.is_available(), reason="TF32 is a CUDA matmul mode")
def test_summary_algebra_ignores_the_float32_matmul_mode():
    """``set_float32_matmul_precision("high")`` must not round state routing to TF32."""
    generator = torch.Generator(device="cuda").manual_seed(7)
    first = torch.randn(2, 2 * HEAD_DIM, HEAD_DIM, device="cuda", generator=generator) / 16
    then = torch.randn(2, 2 * HEAD_DIM, HEAD_DIM, device="cuda", generator=generator) / 16
    state = torch.randn(2, HEAD_DIM, HEAD_DIM, device="cuda", generator=generator)
    exact_state = (state.double() @ then[:, HEAD_DIM:].double() + then[:, :HEAD_DIM]).float()
    exact_composed = torch.cat(
        (
            first[:, :HEAD_DIM].double() @ then[:, HEAD_DIM:].double() + then[:, :HEAD_DIM],
            first[:, HEAD_DIM:].double() @ then[:, HEAD_DIM:].double(),
        ),
        dim=1,
    ).float()

    precision = torch.get_float32_matmul_precision()
    torch.set_float32_matmul_precision("high")
    try:
        matmul_precision = torch.backends.cuda.matmul.fp32_precision
        merged = merge_state(state, then)
        assert torch.backends.cuda.matmul.fp32_precision == matmul_precision
        composed = compose_summaries(first, then)
        assert torch.backends.cuda.matmul.fp32_precision == matmul_precision
        for operation, operand in ((merge_state, state), (compose_summaries, first)):
            with pytest.raises(RuntimeError, match="Expected size"):
                operation(operand, then[..., :-1, :])
            assert torch.backends.cuda.matmul.fp32_precision == matmul_precision
    finally:
        torch.set_float32_matmul_precision(precision)
    # TF32 keeps 10 mantissa bits (~1e-3 relative); an FP64 product stays within FP32 rounding.
    torch.testing.assert_close(merged, exact_state, atol=1e-6, rtol=1e-6)
    torch.testing.assert_close(composed, exact_composed, atol=1e-6, rtol=1e-6)


@requires_kda_target
@op_param
def test_prepare_run_matches_chunk_op_with_packed_initial_state(op):
    """``prepare`` + ``run`` is the public op's own kernel sequence, so results are bitwise equal
    (no warpdrive summary splits at these lengths; test_wd_staged_pieces.py covers splits)."""
    q, k, v, gate, beta = op.make_inputs(320, seed=1)
    cu_seqlens = torch.tensor([0, 100, 320], dtype=torch.int32, device="cuda")
    initial_state = torch.randn(2, op.value_heads, HEAD_DIM, HEAD_DIM, device="cuda")

    expected, expected_state = op.chunk(
        q, k, v, gate, beta, initial_state, cu_seqlens=cu_seqlens, output_final_state=True
    )
    prepared = op.prepare(q, k, v, gate, beta, cu_seqlens=cu_seqlens)
    output, final_state = prepared.run(initial_state, output_final_state=True)

    torch.testing.assert_close(output, expected, atol=0, rtol=0)
    torch.testing.assert_close(final_state, expected_state, atol=0, rtol=0)

    # A head slice of a larger state buffer has a unit key stride but is not contiguous.
    wide = torch.randn(2, 2 * op.value_heads, HEAD_DIM, HEAD_DIM, device="cuda")
    sliced = wide[:, ::2]
    assert not sliced.is_contiguous()
    expected, expected_state = op.chunk(
        q, k, v, gate, beta, sliced.contiguous(), cu_seqlens=cu_seqlens, output_final_state=True
    )
    output, final_state = prepared.run(sliced, output_final_state=True)
    torch.testing.assert_close(output, expected, atol=0, rtol=0)
    torch.testing.assert_close(final_state, expected_state, atol=0, rtol=0)


@requires_kda_target
@op_param
@pytest.mark.parametrize("tokens", [128, 70], ids=["complete-chunks", "partial-tail"])
def test_prepare_run_matches_chunk_op_unpacked_with_strided_qkv(op, tokens):
    """Unpacked inputs and last-dim-strided Q/K/V follow the same normalization as the op."""
    q, k, v, gate, beta = op.make_inputs(tokens, seed=6)
    q, k, v = (torch.stack((tensor, tensor), dim=-1)[..., 0] for tensor in (q, k, v))
    assert q.stride(-1) == 2

    # The fused ops accept either layout and the stages normalize strided inputs themselves; the
    # public warpdrive op rejects strides, so every reference gets compact copies.
    expected, _ = op.chunk(q.contiguous(), k.contiguous(), v.contiguous(), gate, beta)
    output, final_state = op.prepare(q, k, v, gate, beta).run()

    torch.testing.assert_close(output, expected, atol=0, rtol=0)
    assert final_state is None


@requires_kda_target
@op_param
def test_state_summary_matches_zero_and_identity_probes(op):
    """``final(H) = H @ A + B`` for every H, so zero and identity probes recover ``[B; A]``."""
    q, k, v, gate, beta = op.make_inputs(200, seed=2)
    # Model-range gates forget everything over 72 tokens; keep the transition above rounding.
    gate = gate / 50
    cu_seqlens = torch.tensor([0, 72, 200], dtype=torch.int32, device="cuda")
    prepared = op.prepare(q, k, v, gate, beta, cu_seqlens=cu_seqlens)

    zero = torch.zeros(2, op.value_heads, HEAD_DIM, HEAD_DIM, device="cuda")
    identity = torch.eye(HEAD_DIM, device="cuda").expand_as(zero).contiguous()

    def probe(run, *inputs):
        _, bias = run(*inputs, zero, cu_seqlens=cu_seqlens, output_final_state=True)
        _, shifted = run(*inputs, identity, cu_seqlens=cu_seqlens, output_final_state=True)
        return bias, shifted - bias

    fused = probe(op.chunk, q, k, v, gate, beta)
    oracle = probe(op.reference, q.float(), k.float(), v.float(), gate, beta)
    summaries = prepared.state_summaries(bounds_of((0, 72), (72, 200)))
    assert summaries.shape == (2, op.value_heads, 2 * HEAD_DIM, HEAD_DIM)
    for index in range(2):
        assert_summary_parts_match(summaries[index], fused, oracle, index)


@requires_kda_target
@pytest.mark.usefixtures("nan_filled_empty")
@pytest.mark.parametrize(
    "op",
    [
        pytest.param(KDA, id="kda"),
        pytest.param(GDN, id="gdn"),
        pytest.param(GDN._replace(key_heads=1), id="gdn-gqa"),
        *WARPDRIVE_OPS,
    ],
)
def test_fixed_capacity_intermediates_may_be_uninitialized(op):
    """Intermediates are ``torch.empty``: their inactive suffix may hold NaN and must not leak.

    The last document ends mid-chunk at the active endpoint, so every kernel that TMA-loads whole
    64-token tiles over-reads into the capacity slack of the factors (w, u, kg, qg, aqk, ...) it
    produced itself. The forward, the CP summaries, and the staged backward must agree bitwise
    with the same computation on a buffer with no slack, where TMA zero-fills instead.
    """
    tokens, active = 256, 191
    inputs = op.make_inputs(tokens, seed=11)
    cu_seqlens = torch.tensor([0, 65, active], dtype=torch.int32, device="cuda")
    generator = torch.Generator(device="cuda").manual_seed(12)
    d_output = torch.randn(1, tokens, op.value_heads, HEAD_DIM, device="cuda", generator=generator).to(inputs[2].dtype)
    d_final_state = torch.randn(2, op.value_heads, HEAD_DIM, HEAD_DIM, device="cuda")
    ranges = bounds_of((0, 65), (65, active))

    def run(inputs, d_output):
        prepared = op.prepare(*inputs, cu_seqlens=cu_seqlens)
        summaries = prepared.state_summaries(ranges)
        output, final_state = prepared.run(None, output_final_state=True)
        grads = op.prepare_backward(prepared.saved, d_output, None, scale=prepared.scale)
        grad_summaries = grads.state_grad_summaries(ranges)
        dq, dk, dv, dgate, dbeta, _ = grads.run(d_final_state)
        return (summaries, final_state, grad_summaries), (output, dq, dk, dv, dgate, dbeta)

    expected_states, expected_rows = run(tuple(t[:, :active].clone() for t in inputs), d_output[:, :active].clone())
    states, rows = run(inputs, d_output)
    active_rows = tuple(t[:, :active] for t in rows)
    for got, want in zip(states + active_rows, expected_states + expected_rows, strict=True):
        torch.testing.assert_close(got, want, atol=0, rtol=0)
    # Unlike the other token gradients, the gate cotangent must be zero past the active tokens:
    # parameterized gate producers such as ``gate_transform`` reduce it over physical tokens
    # (docs/linear.md, "the internal reverse scan returns zero cotangents for inactive gate rows").
    dgate = rows[4]
    assert not dgate[:, active:].any()


def bounds_of(*ranges: tuple[int, int]) -> torch.Tensor:
    """``int32 [R, 2]`` device tensor of span ranges for ``state_summaries``."""
    return torch.tensor(ranges, dtype=torch.int32, device="cuda")


def assert_summary_parts_match(summary, fused, oracle, index: int) -> None:
    """Check ``[bias; transition]`` against probes of the fused op and the FP32 oracle."""
    for name, part, low, high in zip(
        ("bias", "transition"), summary.split(HEAD_DIM, dim=1), fused, oracle, strict=True
    ):
        assert_matches_low_precision_reference(part, high[index], low[index], name)
        assert_relative_rms_within(part, high[index], name, max_eps=1.0)


# Every op runs every state x loss pair; packing and scale are assigned so that every pair of
# (state, loss, packing, scale) values also occurs (a covering array instead of 36 products),
# and each stateful layout runs dense with both an output and a final-state cotangent.
@requires_kda_target
@op_param
@pytest.mark.parametrize(
    ("state", "loss", "packing", "scale"),
    [
        ("contiguous", "both", "packed", None),
        ("contiguous", "output-only", "dense", None),
        ("contiguous", "final-state-only", "dense", 0.5),
        ("strided-key", "both", "packed", None),
        ("strided-key", "output-only", "dense", None),
        ("strided-key", "final-state-only", "dense", 0.5),
        ("none", "both", "dense", 0.5),
        ("none", "output-only", "packed", 0.5),
        ("none", "final-state-only", "packed", None),
    ],
)
def test_prepare_backward_run_matches_chunk_op_gradients(op, state, loss, packing, scale):
    """All six staged gradients match the public op's backward bitwise, including optional losses.

    The matrix covers entry-state layouts, packed/dense schedules, and default/custom scales.
    """
    inputs = op.make_inputs(320, seed=7)
    if packing == "packed":
        cu_seqlens = torch.tensor([0, 100, 320], dtype=torch.int32, device="cuda")
        sequences = 2
    else:
        cu_seqlens = None
        sequences = 1
    generator = torch.Generator(device="cuda").manual_seed(8)
    wide = torch.randn(sequences, op.value_heads, HEAD_DIM, 2 * HEAD_DIM, device="cuda", generator=generator)
    initial_state = {
        "contiguous": wide[..., :HEAD_DIM].contiguous(),
        "strided-key": wide[..., ::2],
        "none": None,
    }[state]
    d_final_state = torch.randn(sequences, op.value_heads, HEAD_DIM, HEAD_DIM, device="cuda", generator=generator)

    d_output = torch.randn(inputs[2].shape, device="cuda", generator=generator).to(inputs[2].dtype)
    gradients = partial(op.public_gradients, inputs, initial_state, cu_seqlens, scale=scale)
    if loss == "output-only":
        expected = gradients(d_output, None)
        d_final_state = torch.zeros_like(d_final_state)
    elif loss == "final-state-only":
        expected = gradients(None, d_final_state)
        d_output = None
    else:
        expected = gradients(d_output, d_final_state)

    prepared = op.prepare(*inputs, cu_seqlens=cu_seqlens, scale=scale)
    prepared.run(initial_state, output_final_state=True)
    grads = op.prepare_backward(prepared.saved, d_output, initial_state, scale=prepared.scale)
    grads.state_grad_summaries(bounds_of((0, 64)))  # Exchange order: summary first, run reuses Aqk.
    actual = grads.run(d_final_state)

    assert len(actual) == 6
    names = ("dq", "dk", "dv", "dgate", "dbeta", "d_initial_state")
    if initial_state is None:
        assert actual[5] is None
        actual, names = actual[:5], names[:5]
    for name, got, want in zip(names, actual, expected, strict=True):
        torch.testing.assert_close(got, want, atol=0, rtol=0, msg=lambda m, name=name: f"{name}: {m}")


@requires_kda_target
@pytest.mark.parametrize("packing", ["dense", "packed"])
@pytest.mark.parametrize("dtype", [torch.bfloat16, torch.float16], ids=["bf16", "fp16"])
@pytest.mark.parametrize("with_state", [False, True], ids=["no-state", "with-state"])
def test_backward_from_a_tape_without_factors_matches_saved_factors(packing, dtype, with_state):
    """Recomputed intra factors must give bit-identical reverse summaries, gradients, and states."""
    inputs = KDA.make_inputs(128, seed=31, dtype=dtype)
    cu_seqlens = torch.tensor([0, 65, 65, 128], dtype=torch.int32, device="cuda") if packing == "packed" else None
    sequences = cu_seqlens.shape[0] - 1 if cu_seqlens is not None else 1
    generator = torch.Generator(device="cuda").manual_seed(32)
    state = torch.randn(sequences, KDA.value_heads, HEAD_DIM, HEAD_DIM, device="cuda", generator=generator)
    d_output = torch.randn(inputs[2].shape, device="cuda", dtype=dtype, generator=generator)
    bounds = bounds_of((0, 65), (65, 65), (65, 128)) if packing == "packed" else bounds_of((0, 128))

    prepared = chunk_kda_prepare(
        *inputs, cu_seqlens=cu_seqlens, scale=0.25, kernel_options={**FUSED, "autotune": False}
    )
    # A warpdrive forward saves no factors; its backward must match one that did, bit for bit.
    tapes = (prepared.saved, prepared.saved._replace(aqk=None, akk=None))
    results = []
    for saved in tapes:
        backward = chunk_kda_prepare_backward(
            saved,
            d_output,
            state if with_state else None,
            scale=prepared.scale,
            kernel_options={"autotune": False},
        )
        results.append((backward.state_grad_summaries(bounds), *backward.run(state)))
    for expected, actual in zip(*results, strict=True):
        torch.testing.assert_close(actual, expected, atol=0, rtol=0)


@requires_kda_target
@op_param
def test_state_grad_summary_matches_zero_and_identity_probes(op):
    """``d_entry = d_exit @ R + C``, so zero and identity exit cotangents recover ``[C; R]``."""
    q, k, v, gate, beta = op.make_inputs(200, seed=9)
    gate = gate / 50  # As in the forward probe: keep the transition above rounding.
    cu_seqlens = torch.tensor([0, 72, 200], dtype=torch.int32, device="cuda")
    zero = torch.zeros(2, op.value_heads, HEAD_DIM, HEAD_DIM, device="cuda")
    identity = torch.eye(HEAD_DIM, device="cuda").expand_as(zero).contiguous()
    d_output = torch.randn(v.shape, device="cuda", generator=torch.Generator(device="cuda").manual_seed(10))

    def probe(run, *inputs):
        def d_entry_state(d_exit_state):
            entry = zero.clone().requires_grad_()
            output, final_state = run(*inputs, entry, cu_seqlens=cu_seqlens, output_final_state=True)
            (grad,) = torch.autograd.grad((output, final_state), entry, (d_output.to(output.dtype), d_exit_state))
            return grad

        bias = d_entry_state(zero)
        return bias, d_entry_state(identity) - bias

    fused = probe(op.chunk, q, k, v, gate, beta)
    oracle = probe(op.reference, q.float(), k.float(), v.float(), gate, beta)
    prepared = op.prepare(q, k, v, gate, beta, cu_seqlens=cu_seqlens)
    prepared.run(zero, output_final_state=True)
    grads = op.prepare_backward(prepared.saved, d_output.to(v.dtype), zero, scale=prepared.scale)
    summaries = grads.state_grad_summaries(bounds_of((0, 72), (72, 200)))
    assert summaries.shape == (2, op.value_heads, 2 * HEAD_DIM, HEAD_DIM)
    for index in range(2):
        assert_summary_parts_match(summaries[index], fused, oracle, index)


@requires_kda_target
@pytest.mark.parametrize("op", WARPDRIVE_OPS[:2])
@pytest.mark.parametrize("bounds", [(0, 72), (72, 200)], ids=["partial-tail", "aligned-offset"])
@pytest.mark.parametrize("direction", ["forward", "reverse"])
def test_warpdrive_state_summaries_replay_under_cuda_graph(op, bounds, direction):
    """The lazily factored span reads its ranges on the device, so capture never syncs, and a
    replay with other ranges in the captured tensor summarizes those (GDN computes chunk
    inverses only for the summarized sequences, selected on the device)."""
    q, k, v, gate, beta = op.make_inputs(200, seed=7)
    cu_seqlens = torch.tensor([0, 72, 200], dtype=torch.int32, device="cuda")
    prepared = op.prepare(q, k, v, gate, beta, cu_seqlens=cu_seqlens)
    if direction == "forward":
        summarize, changed = prepared.state_summaries, prepared.saved.v
    else:
        grads = op.prepare_backward(prepared.saved, torch.ones_like(v), None, scale=0.1)
        summarize, changed = grads.state_grad_summaries, grads.d_output
    bounds = bounds_of(bounds)
    expected = summarize(bounds)

    stream = torch.cuda.Stream()
    stream.wait_stream(torch.cuda.current_stream())
    with torch.cuda.stream(stream):
        summarize(bounds)
    torch.cuda.current_stream().wait_stream(stream)
    graph = torch.cuda.CUDAGraph()
    with torch.cuda.graph(graph):
        captured = summarize(bounds)
    graph.replay()
    torch.cuda.synchronize()
    torch.testing.assert_close(captured, expected, atol=0, rtol=0)
    # Replay must recompute from the captured inputs rather than replay stale results.
    changed.mul_(0.5)
    fresh = summarize(bounds)
    graph.replay()
    torch.cuda.synchronize()
    assert not torch.equal(captured, expected)
    torch.testing.assert_close(captured, fresh, atol=0, rtol=0)
    other = (72, 200) if bounds[0, 0].item() == 0 else (0, 72)
    bounds.copy_(bounds_of(other))
    fresh = summarize(bounds)
    graph.replay()
    torch.cuda.synchronize()
    torch.testing.assert_close(captured, fresh, atol=0, rtol=0)


@requires_kda_target
@pytest.mark.parametrize("op", WARPDRIVE_OPS[:2])
@pytest.mark.parametrize("direction", ["forward", "reverse"])
def test_warpdrive_summaries_of_a_subset_match_those_of_every_sequence(op, direction):
    """Summarizing some sequences gives bitwise the maps of summarizing all of them, in any
    order, beside an identity row: the selection changes which work runs, not its results."""
    q, k, v, gate, beta = op.make_inputs(330, seed=12)
    cu_seqlens = torch.tensor([0, 72, 200, 330], dtype=torch.int32, device="cuda")
    prepared = op.prepare(q, k, v, gate, beta, cu_seqlens=cu_seqlens)
    summarize = prepared.state_summaries
    if direction == "reverse":
        grads = op.prepare_backward(prepared.saved, torch.ones_like(v), None, scale=0.1)
        summarize = grads.state_grad_summaries
    every = summarize(bounds_of((0, 72), (72, 200), (200, 330)))
    subset = summarize(bounds_of((200, 330), (5, 5), (0, 72)))
    assert torch.equal(subset[0], every[2]) and torch.equal(subset[2], every[0])


@requires_kda_target
@pytest.mark.parametrize("op", WARPDRIVE_OPS)
def test_warpdrive_stages_ignore_the_default_dtype(op):
    """The FP32 summaries and scratch name their dtype: a float64 default changes no bit."""
    inputs = op.make_inputs(200, seed=11)
    cu_seqlens = torch.tensor([0, 72, 200], dtype=torch.int32, device="cuda")
    bounds = bounds_of((0, 72), (72, 200))
    state = torch.randn(2, op.value_heads, HEAD_DIM, HEAD_DIM, device="cuda") / 8

    def stages():
        prepared = op.prepare(*inputs, cu_seqlens=cu_seqlens)
        grads = op.prepare_backward(prepared.saved, torch.ones_like(inputs[2]), state, scale=prepared.scale)
        return (
            prepared.state_summaries(bounds),
            grads.state_grad_summaries(bounds),
            *prepared.run(state, output_final_state=True),
            *grads.run(state),
        )

    expected = stages()
    default = torch.get_default_dtype()
    torch.set_default_dtype(torch.float64)
    try:
        actual = stages()
    finally:
        torch.set_default_dtype(default)
    for got, want in zip(actual, expected, strict=True):
        torch.testing.assert_close(got, want, atol=0, rtol=0)


@requires_kda_target
@requires_warpdrive
def test_warpdrive_gdn_stateless_stages_match_the_public_op():
    """Without states, the staged passes run the public op's no-state kernels bit for bit."""
    inputs = GDN_WARPDRIVE.make_inputs(320, seed=15)
    cu_seqlens = torch.tensor([0, 100, 320], dtype=torch.int32, device="cuda")
    leaves = tuple(tensor.detach().clone().requires_grad_() for tensor in inputs)
    expected, _ = GDN_WARPDRIVE.chunk(*leaves, cu_seqlens=cu_seqlens)
    d_output = torch.randn_like(expected)
    expected_grads = torch.autograd.grad(expected, leaves, d_output)

    prepared = GDN_WARPDRIVE.prepare(*inputs, cu_seqlens=cu_seqlens)
    output, final_state = prepared.run()
    grads = chunk_gdn_prepare_backward(prepared.saved, d_output, None, scale=prepared.scale)
    *actual_grads, d_initial_state = grads.run()
    assert final_state is None and d_initial_state is None
    for got, want in zip((output, *actual_grads), (expected, *expected_grads), strict=True):
        torch.testing.assert_close(got, want, atol=0, rtol=0)


@requires_kda_target
@pytest.mark.parametrize("op", [KDA, GDN], ids=["kda", "gdn"])
def test_warpdrive_prepare_rejects_split_schedules(op):
    """The option check precedes the availability check, so this needs no warpdrive install."""
    q, k, v, gate, beta = op.make_inputs(128, seed=8)
    for option in ("split_backward", "split_forward"):
        with pytest.raises(ValueError, match="split schedules"):
            op.prepare(q, k, v, gate, beta, kernel_options={**WARPDRIVE, option: True})


TAPE_OPS = [pytest.param(KDA, id="kda"), pytest.param(GDN, id="gdn"), *WARPDRIVE_OPS[:2]]


@requires_kda_target
@pytest.mark.parametrize("op", TAPE_OPS)
def test_prepare_backward_rejects_split_schedules(op):
    """The backward handle takes the forward's options and would run unsplit kernels: a split
    request raises instead of being ignored. Only a warpdrive tape has split schedules."""
    q, k, v, gate, beta = op.make_inputs(128, seed=8)
    prepared = op.prepare(q, k, v, gate, beta)
    message = "split schedules" if op.warpdrive else "requires kernel_options"
    for option in ("split_backward", "split_forward"):
        with pytest.raises(ValueError, match=message):
            op.prepare_backward(prepared.saved, None, None, scale=prepared.scale, kernel_options={option: True})


@requires_kda_target
@pytest.mark.parametrize("op", TAPE_OPS)
def test_prepare_backward_takes_the_backend_from_the_tape(op):
    """The backward inherits its tape's backend and rejects a conflicting backend or plan."""
    q, k, v, gate, beta = op.make_inputs(128, seed=8)
    prepared = op.prepare(q, k, v, gate, beta)
    backward = partial(op.prepare_backward, prepared.saved, None, None, scale=prepared.scale)
    assert type(backward(kernel_options={"backend": "auto"})) is type(backward())
    with pytest.raises(ValueError, match="does not match the saved"):
        backward(kernel_options={"batch_invariant": True})
    if op.warpdrive:
        invariant = {"backend": "warpdrive", "batch_invariant": True}
        pinned = op.prepare(q, k, v, gate, beta, kernel_options=invariant)
        assert op.prepare_backward(
            pinned.saved, None, None, scale=pinned.scale, kernel_options={"batch_invariant": True}
        ).batch_invariant
        mismatch = {"backend": "fused"}
    else:
        mismatch = {"backend": "warpdrive", "batch_invariant": True}
    with pytest.raises(ValueError, match="does not match the saved"):
        backward(kernel_options=mismatch)


def staged_backward(op: Op, inputs: Inputs, forward: dict, backward: dict) -> tuple[torch.Tensor, ...]:
    """Gradients of a packed pack, through a tape rebuilt from its tensors as autograd does."""
    cu_seqlens = torch.tensor([0, 72, 200], dtype=torch.int32, device="cuda")
    prepared = op.prepare(*inputs, cu_seqlens=cu_seqlens, **forward)
    prepared.run(None, output_final_state=True)
    saved = type(prepared.saved)._make(tuple(prepared.saved))
    grads = op.prepare_backward(saved, torch.ones_like(inputs[2]), None, scale=prepared.scale, **backward)
    return grads.run(None)[:5]


@requires_kda_target
@requires_warpdrive
def test_staged_backward_inherits_operand_precision():
    """An omitted option runs the forward's value, not the default."""
    inputs = KDA_WARPDRIVE.make_inputs(200, seed=8)
    forward = {"kernel_options": {**WARPDRIVE, "intra_chunk_dtypes": "tf32"}}
    omitted = staged_backward(KDA_WARPDRIVE, inputs, forward, {})
    repeated = staged_backward(KDA_WARPDRIVE, inputs, forward, forward)
    default = staged_backward(KDA_WARPDRIVE, inputs, {}, {})
    for got, want in zip(omitted, repeated, strict=True):
        assert torch.equal(got, want)
    assert any(not torch.equal(got, other) for got, other in zip(omitted, default, strict=True))


@requires_kda_target
@pytest.mark.parametrize("op", [KDA, GDN], ids=["kda", "gdn"])
def test_staged_backward_inherits_pinned_tuning(op, no_benchmarking):
    inputs = op.make_inputs(200, seed=8)
    staged_backward(op, inputs, {"kernel_options": {**FUSED, "autotune": False}}, {})


@requires_kda_target
@pytest.mark.parametrize(
    ("op", "contradiction"),
    [
        pytest.param(KDA, {"fastmath": False}, id="kda-fastmath"),
        pytest.param(KDA, {"kernel_options": {"autotune": False}}, id="kda-autotune"),
        pytest.param(KDA, {"kernel_options": {"schedule": "persistent"}}, id="kda-schedule"),
        pytest.param(GDN, {"kernel_options": {"autotune": False}}, id="gdn-autotune"),
        pytest.param(
            KDA_WARPDRIVE,
            {"kernel_options": {"intra_chunk_dtypes": "bf16"}},
            id="kda-warpdrive-intra_chunk_dtypes",
            marks=requires_warpdrive,
        ),
        pytest.param(
            KDA_WARPDRIVE,
            {"kernel_options": {"exact_recompute": True}},
            id="kda-warpdrive-exact_recompute",
            marks=requires_warpdrive,
        ),
    ],
)
def test_staged_backward_rejects_options_its_forward_did_not_run(op, contradiction):
    inputs = op.make_inputs(200, seed=8)
    with pytest.raises(ValueError, match="does not match the saved"):
        staged_backward(op, inputs, {}, contradiction)


@requires_kda_target
def test_staged_backward_accepts_options_that_pin_nothing():
    """The invariant forward pinned tuning itself, so permitting it again contradicts nothing."""
    inputs = KDA.make_inputs(200, seed=8)
    forward = {"kernel_options": {**FUSED, "batch_invariant": True, "schedule": "static"}}
    permissive = {"backend": "auto", "autotune": True, "batch_invariant": False, "schedule": "auto"}
    expected = staged_backward(KDA, inputs, forward, {})
    actual = staged_backward(KDA, inputs, forward, {"kernel_options": permissive})
    for got, want in zip(actual, expected, strict=True):
        assert torch.equal(got, want)


@requires_kda_target
@pytest.mark.parametrize("op", [KDA, GDN], ids=["kda", "gdn"])
def test_saved_tape_pickles_with_its_policy(op):
    saved = op.prepare(*op.make_inputs(64, seed=8), kernel_options={**FUSED, "autotune": False}).saved
    restored = pickle.loads(pickle.dumps(saved))
    assert type(restored) is type(saved)
    assert restored.policy == saved.policy
    assert torch.equal(restored.q, saved.q)


def context_parallel_gradients(monkeypatch, operation, inputs: Inputs, options: dict, edit: dict):
    """One-rank context-parallel gradients, with ``options`` edited after the forward."""
    monkeypatch.setattr(cp_impl.dist, "get_world_size", lambda group: 1)
    monkeypatch.setattr(cp_impl.dist, "get_rank", lambda group: 0)
    monkeypatch.setattr(cp_impl, "_all_gather_slots", lambda slots, group: slots[None])
    routing = ContextParallelPlan.from_fragments((0, 72, 200), [[(0, 200)]], 0).routing(inputs[0].device)
    leaves = tuple(tensor.detach().requires_grad_() for tensor in inputs)
    options = dict(options)
    output, _ = operation(*leaves, routing=routing, group=None, kernel_options=options)
    options.update(edit)
    return torch.autograd.grad(output, leaves, torch.ones_like(output))


@requires_kda_target
@pytest.mark.parametrize(
    ("op", "operation"), [(KDA, context_parallel_kda), (GDN, context_parallel_gdn)], ids=["kda", "gdn"]
)
def test_context_parallel_backward_keeps_pinned_tuning(op, operation, no_benchmarking, monkeypatch):
    """Editing the caller's options after the forward must not let its backward benchmark."""
    inputs = op.make_inputs(200, seed=8)
    context_parallel_gradients(monkeypatch, operation, inputs, {**FUSED, "autotune": False}, {"autotune": True})


@requires_kda_target
@requires_warpdrive
def test_context_parallel_backward_keeps_operand_precision(monkeypatch):
    inputs = KDA.make_inputs(200, seed=8)
    options = {**WARPDRIVE, "intra_chunk_dtypes": "tf32"}
    run = partial(context_parallel_gradients, monkeypatch, context_parallel_kda, inputs, options)
    for got, want in zip(run({"intra_chunk_dtypes": "bf16"}), run({}), strict=True):
        assert torch.equal(got, want)


@requires_kda_target
@pytest.mark.parametrize("op", [KDA, GDN, GDN._replace(key_heads=1)], ids=["kda", "gdn", "gdn-grouped"])
def test_fused_batch_invariant(op, no_benchmarking):
    """An aligned singleton and the same document behind a ragged neighbor use one arithmetic order."""
    options = {**FUSED, "batch_invariant": True}
    length, prefix = 1536, 2579  # Cross the summary split threshold and move off the chunk grid.
    inputs = op.make_inputs(prefix + length, seed=8)
    inputs[3].mul_(0.001)  # Keep contributions from distant chunks in both summary maps.
    states = torch.randn(2, op.value_heads, HEAD_DIM, HEAD_DIM, device="cuda") / 8
    d_output = torch.randn_like(inputs[2])
    d_final = torch.randn_like(states)

    def run(packed):
        start = 0 if packed else prefix
        tokens = [x[:, start:].detach().requires_grad_() for x in inputs]
        initial = states if packed else states[-1:]
        initial = initial.detach().requires_grad_()
        cu = torch.tensor([0, prefix, prefix + length], device="cuda", dtype=torch.int32) if packed else None
        dy, dh = d_output[:, start:], d_final[-len(initial) :]
        output, final = op.chunk(*tokens, initial, cu_seqlens=cu, output_final_state=True, kernel_options=options)
        *grads, d_initial = torch.autograd.grad((output, final), (*tokens, initial), (dy, dh))
        bounds = torch.tensor([[prefix - start, prefix - start + length]], device="cuda", dtype=torch.int32)
        prepared = op.prepare(*tokens, cu_seqlens=cu, kernel_options=options)
        summary = prepared.state_summaries(bounds)
        local, exit_state = prepared.run(initial, output_final_state=True)
        # The backward must inherit the plan even when no options accompany the saved tensors.
        saved = type(prepared.saved)._make(prepared.saved)
        backward = op.prepare_backward(saved, dy, initial, scale=prepared.scale)
        reverse = backward.state_grad_summaries(bounds)
        *local_grads, entry_grad = backward.run(dh)
        rows = [x[:, -length:] for x in (output, *grads, local, *local_grads)]
        return (*rows, final[-1], d_initial[-1], exit_state[-1], entry_grad[-1], summary, reverse)

    for alone, packed in zip(run(False), run(True), strict=True):
        assert torch.equal(alone.contiguous().view(torch.uint8), packed.contiguous().view(torch.uint8))


@requires_warpdrive
@pytest.mark.parametrize("op", [KDA, GDN], ids=["kda", "gdn"])
def test_only_fused_stages_build_chunk_offsets_and_scan_gates(op):
    """Warpdrive plans its own pieces and reads raw gates."""
    fused_ops = {
        torch.ops.attn_gym.kda_prepare_chunk_offsets.default,
        torch.ops.attn_gym._kda_plain_gate_scan.default,
    }
    launches = set()

    class RecordFusedOps(TorchDispatchMode):
        def __torch_dispatch__(self, func, types, args=(), kwargs=None):
            if func in fused_ops:
                launches.add(func)
            return func(*args, **(kwargs or {}))

    inputs = op.make_inputs(320, seed=3)
    cu_seqlens = torch.tensor([0, 100, 320], dtype=torch.int32, device="cuda")
    with RecordFusedOps():
        op.prepare(*inputs, cu_seqlens=cu_seqlens, kernel_options=WARPDRIVE)
        assert not launches
        op.prepare(*inputs, cu_seqlens=cu_seqlens)
        assert launches == fused_ops


@requires_kda_target
@pytest.mark.parametrize("op", WARPDRIVE_OPS[:2])
def test_warpdrive_summaries_select_whole_subsequences(op):
    """Selected, reordered, repeated and empty bounds return the matching rows bitwise.

    Unselected subsequences are skipped on the device, which must not change a selected row.
    """
    tokens, lengths = 300, (72, 0, 150, 78)
    inputs = op.make_inputs(tokens, seed=13)
    offsets = [0, *torch.tensor(lengths).cumsum(0).tolist()]
    cu_seqlens = torch.tensor(offsets, dtype=torch.int32, device="cuda")
    rows = list(itertools.pairwise(offsets))
    d_output = torch.randn(inputs[2].shape, device="cuda", generator=torch.Generator(device="cuda").manual_seed(14)).to(
        inputs[2].dtype
    )
    prepared = op.prepare(*inputs, cu_seqlens=cu_seqlens)
    grads = op.prepare_backward(prepared.saved, d_output, None, scale=prepared.scale)
    identity = torch.eye(HEAD_DIM, device="cuda").expand(op.value_heads, -1, -1)
    for summarize in (prepared.state_summaries, grads.state_grad_summaries):
        every = summarize(bounds_of(*rows))
        selected = summarize(bounds_of(rows[3], (0, 0), rows[0], rows[3]))
        for got, index in zip(selected[[0, 2, 3]], (3, 0, 3), strict=True):
            torch.testing.assert_close(got, every[index], atol=0, rtol=0)
        assert not selected[1, :, :HEAD_DIM].any()
        torch.testing.assert_close(selected[1, :, HEAD_DIM:], identity, atol=0, rtol=0)


class RankResult(NamedTuple):
    plan: ContextParallelPlan
    token_ids: torch.Tensor
    output: torch.Tensor
    final_state: torch.Tensor
    grads: tuple[torch.Tensor, ...]  # dq, dk, dv, dgate, dbeta


def simulate_context_parallel(
    op: Op, cu_seqlens_global, fragments, inputs, d_output, d_final_state
) -> list[RankResult]:
    """Run every rank's forward and backward in one process; a stack stands in for all-gather.

    Spans that are one whole subsequence take the dense kernels, as ``context_parallel_chunk``
    does; the handle's ``metadata`` confirms which path ran.
    """
    device = inputs[0].device
    ranks = range(len(fragments))
    plans = [ContextParallelPlan.from_fragments(cu_seqlens_global, fragments, cp_rank) for cp_rank in ranks]
    token_ids = [plan.global_token_ids(device) for plan in plans]
    routings = [plan.routing(device) for plan in plans]
    prepared = [
        op.prepare(
            *(tensor[:, token_ids[r]] for tensor in inputs),
            cu_seqlens=None if routings[r].cu_seqlens.shape[0] == 2 else routings[r].cu_seqlens,
        )
        for r in ranks
    ]
    if not op.warpdrive:  # warpdrive runs packed-only; the fused stages are dense iff chunk-aligned.
        for handle, routing in zip(prepared, routings, strict=True):
            dense = routing.cu_seqlens.shape[0] == 2 and routing.tokens % CHUNK_SIZE == 0
            assert (handle.metadata is None) is dense

    gathered = torch.stack([summary_slots(prepared[r], routings[r]) for r in ranks])
    initial_states = [compose_entry_states(gathered, routings[r]) for r in ranks]
    forward = [prepared[r].run(initial_states[r], output_final_state=True) for r in ranks]

    # The loss's state cotangent reaches only the subsequences that end their sequence.
    d_exit_states = [
        torch.stack(
            [
                d_final_state[subsequence.sequence] if index in plan.terminal else torch.zeros_like(d_final_state[0])
                for index, subsequence in enumerate(plan.subsequences)
            ]
        )
        for plan in plans
    ]
    grads = [
        op.prepare_backward(
            prepared[r].saved,
            d_output[:, token_ids[r]],
            initial_states[r],
            scale=prepared[r].scale,
        )
        for r in ranks
    ]
    gathered = torch.stack([grad_summary_slots(grads[r], d_exit_states[r], routings[r]) for r in ranks])
    input_grads = [grads[r].run(compose_exit_cotangents(gathered, d_exit_states[r], routings[r]))[:5] for r in ranks]
    return [RankResult(plans[r], token_ids[r], *forward[r], input_grads[r]) for r in ranks]


# Sequences [0, 40), [40, 232), [232, 384); each entry lists one rank's fragments.
CU_SEQLENS = (0, 40, 232, 384)
LAYOUTS = {
    "contiguous-2": (CU_SEQLENS, [[(0, 192)], [(192, 384)]]),
    "zigzag-2": (CU_SEQLENS, [[(0, 96), (288, 384)], [(96, 192), (192, 288)]]),
    "zigzag-3": (
        CU_SEQLENS,
        [[(0, 64), (320, 384)], [(64, 128), (256, 320)], [(128, 192), (192, 256)]],
    ),
    # Uneven ownership: rank 0 holds one short piece, rank 1 the rest in reversed order.
    "uneven-reordered": (CU_SEQLENS, [[(96, 160)], [(160, 384), (0, 96)]]),
    # One document over two ranks: each span is one whole subsequence of complete chunks, so
    # both ranks run the dense kernels and exchange summaries over the dense factor layout.
    "one-document-dense": ((0, 384), [[(0, 192)], [(192, 384)]]),
    # Same, cut mid-chunk: whole subsequences that fall back to a packed schedule.
    "one-document-partial-chunk": ((0, 384), [[(0, 200)], [(200, 384)]]),
    # A long document beside a short one: warpdrive splits the long subsequences' summaries into
    # pieces in both directions (NOTE [Summary split cost]).
    "long-document-split": ((0, 3000, 3100), [[(0, 1500)], [(1500, 3100)]]),
}
# Routing and summary composition do not depend on the input dtype: FP16 runs one packed
# multi-fragment layout and the dense one, which between them reach both kernel schedules.
CP_CASES = [
    pytest.param(*LAYOUTS[name], dtype, id=f"{name}-{dtype_id}")
    for dtype, dtype_id, names in [
        (torch.bfloat16, "bf16", LAYOUTS),
        (torch.float16, "fp16", ("zigzag-2", "one-document-dense")),
    ]
    for name in names
]


@requires_kda_target
@op_param
@pytest.mark.parametrize(("cu_seqlens", "layout", "dtype"), CP_CASES)
def test_simulated_context_parallel_matches_unsharded_op(op, cu_seqlens, layout, dtype):
    inputs = op.make_inputs(cu_seqlens[-1], seed=4, dtype=dtype)
    check_simulated_context_parallel(op, cu_seqlens, layout, inputs, dtype)


@requires_warpdrive
def test_long_split_document_context_parallel_carries_state():
    """One 16K-token document over two ranks, cut mid-chunk. Near-zero gates and small betas
    (the delta rule's own erasure, not only the decay, overwrites old state) keep the state
    entering rank 1 significant at its far end, and each rank's span is long enough for the
    warpdrive planner to chain it, so the summaries compose with chained local passes (the
    layouts above stay at or below 3100 tokens)."""
    from attn_gym.linear._delta_rule.warpdrive.drivers import gdn as gdn_driver

    op, tokens, cut = GDN_WARPDRIVE, 16384, 8000
    device = torch.device("cuda")
    for span in (cut, tokens - cut):
        assert gdn_driver.ForwardPlan.build(span, 1, op.value_heads, 128, device).chain
        assert gdn_driver.BackwardPlan.build(span, 1, op.value_heads, 128, device).chain
    q, k, v, gate, beta = make_gdn_test_inputs(
        tokens,
        key_heads=op.key_heads,
        value_heads=op.value_heads,
        seed=6,
        gate_pattern="near_zero",
    )[:5]
    inputs = (q, k, v, gate, beta * 0.02)
    # The entry state matters: rank 1's span run alone ends far from its unsharded output.
    whole, _ = op.chunk(*inputs, cu_seqlens=torch.tensor([0, tokens], dtype=torch.int32, device=device))
    alone, _ = op.chunk(
        *(tensor[:, cut:] for tensor in inputs),
        cu_seqlens=torch.tensor([0, tokens - cut], dtype=torch.int32, device=device),
    )
    tail = slice(-CHUNK_SIZE, None)
    entry_effect = relative_rms_error(alone[:, tail].float(), whole[:, cut:][:, tail].float())
    assert entry_effect > 0.1, entry_effect
    check_simulated_context_parallel(op, (0, tokens), [[(0, cut)], [(cut, tokens)]], inputs)


def check_simulated_context_parallel(op, cu_seqlens, layout, inputs, dtype=torch.bfloat16):
    """Every rank's output, terminal states and gradients match the unsharded op, both measured
    against the FP32 eager oracle (assert_sharded_matches)."""
    q, k, v, gate, beta = inputs
    inputs = tuple(tensor.detach().clone().requires_grad_() for tensor in (q, k, v, gate, beta))
    offsets = torch.tensor(cu_seqlens, dtype=torch.int32, device="cuda")

    output, final_state = op.chunk(*inputs, cu_seqlens=offsets, output_final_state=True)
    generator = torch.Generator(device="cuda").manual_seed(5)
    d_output = torch.randn(output.shape, device="cuda", generator=generator).to(output.dtype)
    d_final_state = torch.randn(final_state.shape, device="cuda", generator=generator)
    expected_grads = op.public_gradients((q, k, v, gate, beta), None, offsets, d_output, d_final_state)

    # Sharding must not cost accuracy: measure both paths against the FP32 eager oracle.
    f32 = tuple(tensor.detach().float().requires_grad_() for tensor in (q, k, v, gate, beta))
    ref_output, ref_final = op.reference(*f32, cu_seqlens=offsets, output_final_state=True)
    ref_grads = torch.autograd.grad((ref_output, ref_final), f32, grad_outputs=(d_output.float(), d_final_state))

    results = simulate_context_parallel(op, cu_seqlens, layout, (q, k, v, gate, beta), d_output, d_final_state)
    for result in results:
        ids = result.token_ids
        check = partial(assert_sharded_matches, dtype=dtype)
        check("output", result.output, ref_output[:, ids], output[:, ids])
        for index in result.plan.terminal:
            sequence = result.plan.subsequences[index].sequence
            check("state", result.final_state[index], ref_final[sequence], final_state[sequence])
        names = ("dq", "dk", "dv", "dgate", "dbeta")
        budgets = {}
        if op.factory is kda_inputs:
            budgets["dbeta"] = kda_dbeta_pack_budget((q, k, v, gate, beta), ref_grads[2], ids, dtype=dtype)
        for name, actual, expected, reference in zip(names, result.grads, expected_grads, ref_grads, strict=True):
            check(name, actual, reference[:, ids], expected[:, ids], budget=budgets.get(name))
