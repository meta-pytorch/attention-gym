"""Shared KDA test helpers."""

from __future__ import annotations

import math
from collections.abc import Callable, Sequence

import torch
import torch.nn.functional as F

from attn_gym.linear.kda.constants import LOG2_E
from attn_gym.linear.kda.naive import naive_recurrent_kda
from attn_gym.linear.kda.validation import DEFAULT_INTRA_CHUNK_DTYPES
from attn_gym.linear.types import StateCheckpoints


def cumulative_sequence_offsets(
    lengths: Sequence[int],
    *,
    device: torch.device | str = "cuda",
) -> torch.Tensor:
    """Build an int32 packed-sequence boundary tensor from token lengths."""
    offsets = [0]
    for length in lengths:
        offsets.append(offsets[-1] + length)
    return torch.tensor(offsets, device=device, dtype=torch.int32)


CHECKPOINT_SENTINEL = 12345.0


def sentinel_state_checkpoints(
    positions: Sequence[int],
    state_shape: tuple[int, int, int],
    *,
    spare: int = 2,
) -> StateCheckpoints:
    """Give sequence i slot i + 1 in an FP32 pool; untouched slots retain the sentinel."""
    n = len(positions)
    pool = torch.full((1 + n + spare, *state_shape), CHECKPOINT_SENTINEL, device="cuda")
    return StateCheckpoints(
        pool,
        torch.tensor(positions, device="cuda", dtype=torch.int32),
        torch.arange(1, n + 1, device="cuda", dtype=torch.int32),
    )


def assert_checkpoints_into_cache_match(
    run: Callable[[torch.Tensor, StateCheckpoints], torch.Tensor],
    cache: torch.Tensor,
    reference: StateCheckpoints,
    checkpoint_slots: Sequence[int],
    produced_sequences: Sequence[int],
) -> None:
    """Check that checkpoints written into the state cache match a separate FP32 pool.

    ``reference`` comes from :func:`sentinel_state_checkpoints`. Compare the whole backing
    storage, not just the visible states, so writes into page padding also fail.
    """

    def clone(tensor: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        """Copy the whole backing storage; return the flat copy and the matching view."""
        elements = tensor.untyped_storage().nbytes() // tensor.element_size()
        flat = tensor.new_empty(0).set_(tensor.untyped_storage(), 0, (elements,)).clone()
        return flat, flat.as_strided(tensor.shape, tensor.stride(), tensor.storage_offset())

    reference_storage, reference_cache = clone(cache)
    reference.state_pool.fill_(CHECKPOINT_SENTINEL)
    expected_output = run(reference_cache, reference)
    written = (reference.state_pool != CHECKPOINT_SENTINEL).flatten(1).any(dim=1)
    assert written.nonzero().flatten().tolist() == sorted(i + 1 for i in produced_sequences)
    pool_storage, pool_cache = clone(cache)
    slots = torch.tensor(checkpoint_slots, device=cache.device, dtype=torch.int32)
    output = run(pool_cache, reference._replace(state_pool=pool_cache, checkpoint_slots=slots))
    for i in produced_sequences:
        if checkpoint_slots[i] > 0:
            reference_cache[checkpoint_slots[i]] = reference.state_pool[i + 1]
    torch.testing.assert_close(output, expected_output, rtol=0, atol=0)
    torch.testing.assert_close(pool_storage, reference_storage, rtol=0, atol=0, equal_nan=True)


def packed_chunk_routes(
    lengths: Sequence[int],
    chunk_size: int = 64,
    *,
    device: torch.device | str = "cuda",
) -> torch.Tensor:
    """List the ``(sequence, chunk)`` pair of every chunk of a packed batch, as int64."""
    return torch.tensor(
        [
            (sequence, chunk)
            for sequence, length in enumerate(lengths)
            for chunk in range(-(-length // chunk_size))
        ],
        device=device,
        dtype=torch.int64,
    )


def strided_state_pool(
    num_slots: int,
    heads: int,
    key_dim: int,
    value_dim: int,
    *,
    prefix: int = 11,
    suffix: int = 17,
    dtype: torch.dtype = torch.float32,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Create the slot-strided recurrent state view produced by vLLM's packed byte pages.

    Returns the flat backing storage plus a non-contiguous ``[num_slots, heads, V, K]`` view
    whose slots are separated by padding, matching how serving engines carve recurrent state
    out of larger per-slot pages. Keep the storage alive while the view is in use.

    The default ``prefix`` deliberately misaligns the pool base (and, for BF16, the default
    ``suffix`` the slot stride) to exercise every backend's unaligned state rows. Pass
    ``prefix=0`` and a suffix that keeps the slot stride a multiple of 16 bytes for 16-byte
    aligned rows.
    """
    state_elements = heads * key_dim * value_dim
    storage = torch.randn(num_slots, prefix + state_elements + suffix, device="cuda", dtype=dtype)
    state = storage[:, prefix : prefix + state_elements].view(num_slots, heads, value_dim, key_dim)
    assert not state.is_contiguous()
    assert state.stride()[1:] == (value_dim * key_dim, key_dim, 1)
    return storage, state


def swap_middle_storage(tensor: torch.Tensor) -> torch.Tensor:
    """Copy a four-dimensional tensor with the middle axes swapped in storage, not in shape.

    This gives tokens [B,H,T,D] storage or states [N,V,H,K] storage while keeping their
    innermost rows contiguous.
    """
    return tensor.transpose(1, 2).clone(memory_format=torch.contiguous_format).transpose(1, 2)


def _model_rows(shape: tuple[int, ...], generator: torch.Generator) -> torch.Tensor:
    """Generate heterogeneous, model-scale rows without poorly conditioned extremes."""
    rows = math.prod(shape[:-1])
    means = torch.randn(rows, 1, device="cuda", generator=generator) * 0.05
    values = means + torch.rand(rows, shape[-1], device="cuda", generator=generator) * 0.5 - 0.25
    return values.reshape(shape)


def make_kda_test_inputs(
    tokens: int,
    *,
    batch: int = 1,
    heads: int = 1,
    seed: int = 41,
    gate_scale: float = 5.0,
    gate_value: float | None = None,
    sigmoid_gate_bound: float | None = None,
    log_uniform_gate: bool = True,
    sigmoid_beta: bool = False,
    dtype: torch.dtype = torch.bfloat16,
    normalize_qk: bool = False,
    value_scale: float = 1.0,
    requires_grad: bool = False,
) -> tuple[torch.Tensor, ...]:
    """Create deterministic public KDA inputs with model-range values and log gates.

    ``gate_value`` gives uniform gates; ``sigmoid_gate_bound`` Kimi-style bounded gates
    ``-bound * sigmoid(2 z)`` with standard normal ``z``.
    """
    generator = torch.Generator(device="cuda").manual_seed(seed)
    shape = (batch, tokens, heads, 128)
    if normalize_qk:
        q = F.normalize(torch.randn(shape, device="cuda", generator=generator), dim=-1)
        k = F.normalize(torch.randn(shape, device="cuda", generator=generator), dim=-1)
    else:
        q = _model_rows(shape, generator)
        k = F.normalize(_model_rows(shape, generator), dim=-1)
    q = q.to(dtype)
    k = k.to(dtype)
    value = (_model_rows(shape, generator) * value_scale).to(dtype)
    if gate_value is not None:
        gate = torch.full(shape, gate_value, device="cuda")
    elif sigmoid_gate_bound is not None:
        z = torch.randn(shape, device="cuda", generator=generator)
        gate = -sigmoid_gate_bound * torch.sigmoid(2 * z)
    elif log_uniform_gate:
        gate = (
            torch.empty(shape, device="cuda")
            .uniform_(math.exp(-gate_scale), 1.0, generator=generator)
            .log_()
        )
    else:
        gate = -torch.rand(shape, device="cuda", generator=generator) * gate_scale
    beta = (
        torch.randn(batch, tokens, heads, device="cuda", generator=generator).sigmoid_()
        if sigmoid_beta
        else torch.rand(batch, tokens, heads, device="cuda", generator=generator)
    )
    values = (q, k, value, gate, beta)
    return tuple(value.requires_grad_(requires_grad) for value in values)


def make_gaussian_kda_inputs(
    tokens: int,
    heads: int,
    dtype: torch.dtype = torch.bfloat16,
    *,
    batch: int = 1,
    key_heads: int | None = None,
    key_dim: int = 128,
    value_dim: int | None = None,
    value_scale: float | torch.Tensor = 1.0,
    gate_scale: float = 5.0,
    seed: int = 0,
) -> tuple[torch.Tensor, ...]:
    """Normalized Gaussian Q/K, Gaussian V and uniform log gates for precision tests.

    Unlike the model-range inputs, V here is unbounded. ``value_scale`` may set a different
    magnitude for each channel to exercise operand overflow and underflow together.
    """
    generator = torch.Generator(device="cuda").manual_seed(seed)
    shape = (batch, tokens, heads, key_dim)

    def normal(shape: tuple[int, ...]) -> torch.Tensor:
        return torch.randn(shape, device="cuda", generator=generator)

    k_shape = (batch, tokens, heads if key_heads is None else key_heads, key_dim)
    v_shape = (batch, tokens, heads, key_dim if value_dim is None else value_dim)
    q = F.normalize(normal(shape), dim=-1).to(dtype)
    k = F.normalize(normal(k_shape), dim=-1).to(dtype)
    v = normal(v_shape).mul_(value_scale).to(dtype)
    gate = -gate_scale * torch.rand(shape, device="cuda", generator=generator)
    beta = torch.rand(shape[:-1], device="cuda", generator=generator)
    return q, k, v, gate, beta


def make_kda_prefill_inputs(
    lengths: Sequence[int],
    heads: int,
    key_heads: int,
    key_dim: int,
    dtype: torch.dtype,
    *,
    value_dim: int | None = None,
    gate_dtype: torch.dtype = torch.float32,
    seed: int = 0,
) -> tuple[torch.Tensor, ...]:
    """Flat operands and packed boundaries for the raw prefill kernels."""
    q, k, v, gate, beta = make_gaussian_kda_inputs(
        sum(lengths),
        heads,
        dtype,
        key_heads=key_heads,
        key_dim=key_dim,
        value_dim=value_dim,
        gate_scale=0.3,
        seed=seed,
    )
    return q[0], k[0], v[0], gate[0].to(gate_dtype), beta[0], cumulative_sequence_offsets(lengths)


def clone_kda_inputs(
    inputs: Sequence[torch.Tensor],
    *,
    dtype: torch.dtype | None = None,
    requires_grad: bool | None = None,
) -> tuple[torch.Tensor, ...]:
    """Clone inputs into independent autograd leaves.

    Preserve each input's dtype and requires_grad unless overridden.
    """
    return tuple(
        value.detach()
        .to(dtype=value.dtype if dtype is None else dtype)
        .clone()
        .requires_grad_(value.requires_grad if requires_grad is None else requires_grad)
        for value in inputs
    )


def warpdrive_forward_args(
    q: torch.Tensor,
    k: torch.Tensor,
    value: torch.Tensor,
    gate: torch.Tensor,
    beta: torch.Tensor,
    cu_seqlens: torch.Tensor,
    *,
    scale: float,
    initial_state: torch.Tensor | None = None,
    output_final_state: bool = False,
    split: bool = False,
    batch_invariant: bool = False,
    fastmath: bool = True,
    nonempty: bool = False,
    intra_chunk_dtypes: str = DEFAULT_INTRA_CHUNK_DTYPES,
    exact_recompute: bool = False,
    entry_rows: int = 0,
) -> tuple:
    """Positional arguments of ``attn_gym::kda_chunk_warpdrive_packed_fwd``, which has no
    defaults; these follow the launcher's (``run_forward``)."""
    return (
        q,
        k,
        value,
        gate,
        beta,
        initial_state,
        cu_seqlens,
        scale,
        split,
        batch_invariant,
        output_final_state,
        fastmath,
        nonempty,
        intra_chunk_dtypes,
        exact_recompute,
        entry_rows,
    )


def kda_reference(
    q: torch.Tensor,
    k: torch.Tensor,
    value: torch.Tensor,
    gate: torch.Tensor,
    beta: torch.Tensor,
    initial_state: torch.Tensor | None = None,
    *,
    cu_seqlens: torch.Tensor | None = None,
    scale: float | None = None,
    output_final_state: bool = True,
) -> tuple[torch.Tensor, torch.Tensor | None]:
    """Run the eager recurrent KDA oracle using natural-log public gates."""
    return naive_recurrent_kda(
        q,
        k,
        value,
        gate * LOG2_E,
        beta,
        scale=scale,
        initial_state=initial_state,
        output_final_state=output_final_state,
        cu_seqlens=cu_seqlens,
    )


def kda_reference_vjp(
    inputs: Sequence[torch.Tensor],
    cotangents: Sequence[torch.Tensor],
    *,
    dtype: torch.dtype,
    cu_seqlens: torch.Tensor | None = None,
    scale: float | None = None,
) -> tuple[tuple[torch.Tensor, ...], tuple[torch.Tensor, ...]]:
    """Evaluate and differentiate the recurrent oracle on the caller's quantized values.

    Supply the five token operands and, when present, the entry state. A second cotangent
    requests the final state as an output of the differentiated recurrence.
    """
    leaves = clone_kda_inputs(inputs, dtype=dtype, requires_grad=True)
    output, final = kda_reference(
        *leaves, cu_seqlens=cu_seqlens, scale=scale, output_final_state=len(cotangents) == 2
    )
    outputs = (output,) if final is None else (output, final)
    grads = torch.autograd.grad(outputs, leaves, tuple(d.to(dtype) for d in cotangents))
    return outputs, grads


def assert_kda_prefill_matches_reference(
    output: torch.Tensor,
    final: torch.Tensor | None,
    inputs: tuple[torch.Tensor, ...],
    state: torch.Tensor | None,
    *,
    scale: float,
    output_final_state: bool,
) -> None:
    """Check a flat packed prefill, expanding its grouped keys for the recurrent oracle."""
    q, k, v, gate, beta, cu = inputs
    k = k.repeat_interleave(q.shape[1] // k.shape[1], dim=1)
    assert (final is not None) == output_final_state
    references = []
    for dtype in (torch.float64, torch.float32):
        out, last = kda_reference(
            *(tensor[None].to(dtype) for tensor in (q, k, v, gate, beta)),
            None if state is None else state.to(dtype),
            cu_seqlens=cu,
            scale=scale,
            output_final_state=output_final_state,
        )
        references.append((out[0],) if last is None else (out[0], last))
    actual = (output,) if final is None else (output, final)
    for name, got, high, low in zip(
        ("output", "final")[: len(actual)], actual, *references, strict=True
    ):
        assert_low_precision_accuracy(got, high, low, name, source_dtype=q.dtype)


def assert_matches_low_precision_reference(
    actual: torch.Tensor,
    high_precision: torch.Tensor,
    low_precision: torch.Tensor,
    name: str,
    *,
    source_dtype: torch.dtype = torch.bfloat16,
    budget_scale: float = 1.0,
) -> None:
    """Bound pointwise kernel error by reference error and source precision.

    ``budget_scale`` loosens one call site's budget; every use needs a TODO explaining why.
    """
    high_precision = high_precision.double()
    rounding_band = torch.finfo(source_dtype).eps * high_precision.abs().max().item()
    actual_error = (actual.double() - high_precision).abs().max().item()
    reference_error = (low_precision.double() - high_precision).abs().max().item()
    budget = 2 * budget_scale * (reference_error + rounding_band)
    assert torch.isfinite(actual).all(), f"{name}: kernel output contains non-finite values"
    assert actual_error <= budget, (
        f"{name}: kernel error {actual_error:.3e} exceeds {budget:.3e} "
        f"(reference error {reference_error:.3e})"
    )


@torch.no_grad()
def assert_rms_matches_low_precision_reference(
    actual: torch.Tensor,
    high_precision: torch.Tensor,
    low_precision: torch.Tensor,
    name: str,
    *,
    source_dtype: torch.dtype = torch.bfloat16,
) -> None:
    """Apply the pointwise reference-error policy to aggregate RMS error.

    This is an accuracy envelope, not an analytical bound for every kernel's
    rounding tree. Pair it with ``assert_matches_low_precision_reference`` so
    neither isolated outliers nor widespread errors can hide in the other metric.
    """
    high_precision = high_precision.double()
    scale = high_precision.square().mean().sqrt().item()
    actual_error = (actual.double() - high_precision).square().mean().sqrt().item()
    reference_error = (low_precision.double() - high_precision).square().mean().sqrt().item()
    budget = 2 * (reference_error + torch.finfo(source_dtype).eps * scale)
    assert torch.isfinite(actual).all(), f"{name}: kernel output contains non-finite values"
    assert actual_error <= budget, (
        f"{name}: RMS error {actual_error:.3e} exceeds {budget:.3e} "
        f"(reference error {reference_error:.3e})"
    )


def assert_low_precision_accuracy(
    actual: torch.Tensor,
    high: torch.Tensor,
    low: torch.Tensor,
    name: str,
    *,
    source_dtype: torch.dtype = torch.bfloat16,
    pointwise_budget_scale: float = 1.0,
) -> None:
    """Enforce both the pointwise and the aggregate RMS low-precision reference budgets.

    Use this pair for numerical kernel contracts: either metric alone can hide a different
    class of regression. ``pointwise_budget_scale`` is ``budget_scale`` of the pointwise check.
    """
    assert_matches_low_precision_reference(
        actual, high, low, name, source_dtype=source_dtype, budget_scale=pointwise_budget_scale
    )
    assert_rms_matches_low_precision_reference(actual, high, low, name, source_dtype=source_dtype)


def relative_rms_error(actual: torch.Tensor, reference: torch.Tensor) -> float:
    """Return ``RMS(actual - reference) / RMS(reference)``, computed in float64."""
    reference = reference.double()
    return (
        ((actual.double() - reference).square().mean() / reference.square().mean()).sqrt().item()
    )


@torch.no_grad()
def assert_relative_rms_within(
    actual: torch.Tensor,
    expected: torch.Tensor,
    name: str,
    *,
    max_eps: float,
    source_dtype: torch.dtype = torch.bfloat16,
) -> None:
    """Bound aggregate relative RMS error in units of source-dtype epsilon.

    A zero reference has a zero budget and therefore requires an exactly zero result.
    """
    expected = expected.double()
    finite, error, scale = torch.stack(
        (
            torch.isfinite(actual).all(),
            (actual.double() - expected).square().mean().sqrt(),
            expected.square().mean().sqrt(),
        )
    ).tolist()
    assert finite, f"{name}: kernel output contains non-finite values"
    if scale == 0:
        assert error == 0, f"{name}: expected exact zero, got RMS error {error:.3e}"
        return
    relative_error = error / scale
    limit = max_eps * torch.finfo(source_dtype).eps
    assert relative_error <= limit, (
        f"{name}: relative RMS error {relative_error:.3e} exceeds {limit:.3e} "
        f"({relative_error / torch.finfo(source_dtype).eps:.2f} {source_dtype} eps)"
    )


def assert_matches_fused(actual: torch.Tensor, fused: torch.Tensor, name: str) -> None:
    """Assert matching dtypes and BF16-based error bounds against the fused reference.

    Allow pointwise error up to two BF16 eps times the reference's maximum magnitude
    and relative RMS error up to 1%, regardless of the tensors' dtype.
    """
    assert actual.dtype == fused.dtype, name
    assert_matches_low_precision_reference(actual, fused, fused, name)
    assert_relative_rms_within(actual, fused, name, max_eps=1e-2 / torch.finfo(torch.bfloat16).eps)


def bwd_daqk_reference(
    value: torch.Tensor,
    d_output: torch.Tensor,
    lengths: Sequence[int],
    scale: float,
    chunk_size: int = 64,
) -> torch.Tensor:
    """Compute packed sequence-local dAqk in FP32."""
    result = torch.zeros(*value.shape[:-1], chunk_size, device=value.device)
    begin = 0
    for length in lengths:
        for offset in range(0, length, chunk_size):
            end = min(offset + chunk_size, length)
            size = end - offset
            token = slice(begin + offset, begin + end)
            block = torch.einsum(
                "blhv,bmhv->blhm",
                d_output[:, token].float(),
                value[:, token].float(),
            )
            causal = torch.ones(size, size, dtype=torch.bool, device=value.device).tril()
            result[:, token, :, :size] = block * scale * causal[None, :, None, :]
        begin += length
    return result


def bwd_intra_reference(
    q: torch.Tensor,
    k: torch.Tensor,
    g: torch.Tensor,
    beta: torch.Tensor,
    dAqk: torch.Tensor,
    dAkk: torch.Tensor,
    chunk_size: int = 64,
    cu_seqlens: torch.Tensor | None = None,
    chunk_indices: torch.Tensor | None = None,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
    """fp64 oracle for ``chunk_kda_bwd_intra`` (the intra-chunk backward of the K3b/K4b
    forward).

    Given the incoming grads ``dAqk``/``dAkk`` (grad of loss w.r.t. the forward Aqk/Akk),
    returns this stage's intra contributions (dq, dk, db, dg) with the running grads set to
    zero. Per 64-token chunk, indexing i=query/row, j=key/col, ``exp2 = 2^{g_i - g_j}``::

        Aqk path:  dq = sum_j dAqk*exp2*k_j        dk += sum_i dAqk*exp2*q_i
                   dg  = sum_j dAqk*exp2*q_i*k_j - sum_i (same)
        Akk path:  dk += sum_j dAkk*exp2*beta_i*k_j + sum_i dAkk*exp2*beta_i*k_i
                   db  = sum_j dAkk * <exp2*k_i, k_j>
                   dg += sum_j dAkk*exp2*beta_i*k_i*k_j - sum_i (same)

    Both dAqk and dAkk are masked with a NON-strict causal mask (i>=j, incl. diagonal) to
    match fla upstream. There is no ``scale`` because it is folded upstream into dAqk.
    The final ``dg`` writer applies ``ln(2)`` for the derivative of ``2**g``.
    """
    B, T, H, Kd = q.shape
    device = q.device
    acc = torch.float64 if q.dtype == torch.float64 else torch.float32
    qf, kf, gf, bf = (t.to(acc) for t in (q, k, g, beta))
    daqk, dakk = dAqk.to(acc), dAkk.to(acc)
    dq = torch.zeros(B, T, H, Kd, dtype=acc, device=device)
    dk = torch.zeros_like(dq)
    dg = torch.zeros_like(dq)
    db = torch.zeros(B, T, H, dtype=acc, device=device)
    # Varlen work-list iteration (see ``bwd_wy_dqkg_reference``): a partial last chunk uses only its
    # ``valid`` rows/cols so the non-strict causal mask never straddles a document boundary.
    if chunk_indices is None:
        cu_seqlens = torch.tensor([0, T], dtype=torch.int32, device=device)
        chunk_indices = packed_chunk_routes([T], chunk_size, device=device)
    cu = cu_seqlens.tolist()
    for b in range(B):
        for seq_idx, chunk_idx in chunk_indices.tolist():
            bos, eos = cu[seq_idx], cu[seq_idx + 1]
            row_start = bos + chunk_idx * chunk_size
            cl = min(eos - row_start, chunk_size)
            s = slice(row_start, row_start + cl)
            mask = torch.tril(torch.ones(cl, cl, dtype=torch.bool, device=device))[:, :, None]
            q_i, k_i, k_j = qf[b, s][:, None], kf[b, s][:, None], kf[b, s][None, :]
            beta_i = bf[b, s][:, None, :, None]
            exp2 = torch.exp2(gf[b, s][:, None] - gf[b, s][None, :])  # 2^{g_i - g_j}
            aq = torch.where(mask, daqk[b, s, :, :cl].permute(0, 2, 1), 0.0)  # (i, j, H)
            ak = torch.where(mask, dakk[b, s, :, :cl].permute(0, 2, 1), 0.0)

            aqk = aq[..., None] * exp2  # (i, j, H, K)
            t_aqk = aqk * q_i * k_j
            dq[b, s] = (aqk * k_j).sum(1)
            dk[b, s] = (aqk * q_i).sum(0)
            dg[b, s] = t_aqk.sum(1) - t_aqk.sum(0)

            akk = ak[..., None] * exp2 * beta_i  # (i, j, H, K)
            t_akk = akk * k_i * k_j
            dk[b, s] += (akk * k_j).sum(1) + (akk * k_i).sum(0)
            db[b, s] = (ak * (exp2 * k_i * k_j).sum(-1)).sum(1)
            dg[b, s] += t_akk.sum(1) - t_akk.sum(0)
    return dq, dk, db, dg * math.log(2.0)


def bwd_wy_dqkg_reference(
    q: torch.Tensor,
    k: torch.Tensor,
    v: torch.Tensor,
    v_new: torch.Tensor,
    g: torch.Tensor,
    beta: torch.Tensor,
    A: torch.Tensor,
    h: torch.Tensor,
    do: torch.Tensor,
    dh: torch.Tensor,
    dv: torch.Tensor,
    scale: float,
    chunk_size: int = 64,
    cu_seqlens: torch.Tensor | None = None,
    chunk_indices: torch.Tensor | None = None,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
    """fp64 oracle for ``chunk_kda_bwd_wy_dqkg_fused`` — the fused WY / ``(I-Akk)^-1``
    chunk-level backward.

    Given the recomputed forward intermediates (``A`` = Akk inverse, ``h`` = chunk-start
    hidden state, ``v_new``) and the incoming grads (``do``, ``dh``, ``dv``), produces the
    six per-token grads. All six are FRESH (write-only). Conventions: ``scale`` (=K**-0.5)
    multiplies ``dq`` only; ``beta`` enters raw; gate grads differentiate ``2^g`` directly
    (no ``ln2``); ``dA`` is masked with a STRICT-lower mask (diagonal=-1)::

        dq  = (do @ h) * 2^g * scale
        dv2 = (A^T @ dv) * beta ; dk = (v_new @ dh) * 2^{g_last-g} + (A^T @ dw) * 2^g * beta
        dA  = -A^T @ striL(beta * (dv@v^T + dw@kg^T)) @ A     (dw = -dv @ h, kg = k*2^g)

    Per 64-token chunk; ``A``/``dA`` sliced to ``[:chunk_len]``; ``h``/``dh`` indexed by
    the chunk id on the num_chunks axis.
    """
    B, T, H, K = q.shape
    V = v.shape[3]
    device = q.device
    acc = torch.float64 if q.dtype == torch.float64 else torch.float32
    dq = torch.zeros(B, T, H, K, dtype=acc, device=device)
    dk = torch.zeros(B, T, H, K, dtype=acc, device=device)
    dv2 = torch.zeros(B, T, H, V, dtype=acc, device=device)
    db = torch.zeros(B, T, H, dtype=acc, device=device)
    dg = torch.zeros(B, T, H, K, dtype=acc, device=device)
    dA = torch.zeros(B, T, H, chunk_size, dtype=acc, device=device)
    if chunk_indices is None:
        cu_seqlens = torch.tensor([0, T], dtype=torch.int32, device=device)
        chunk_indices = packed_chunk_routes([T], chunk_size, device=device)
    cu = cu_seqlens.tolist()
    for b in range(B):
        for flat, (seq_idx, chunk_idx) in enumerate(chunk_indices.tolist()):
            bos, eos = cu[seq_idx], cu[seq_idx + 1]
            row_start = bos + chunk_idx * chunk_size
            cl = min(eos - row_start, chunk_size)
            s = slice(row_start, row_start + cl)
            q_f, k_f, v_f = q[b, s].to(acc), k[b, s].to(acc), v[b, s].to(acc)
            v_new_f, g_f = v_new[b, s].to(acc), g[b, s].to(acc)
            beta_f = beta[b, s].to(acc)
            A_f = A[b, s, :, :cl].to(acc)
            h_f, dh_f = h[b, flat].to(acc), dh[b, flat].to(acc)
            do_f, dv_f = do[b, s].to(acc), dv[b, s].to(acc)

            strict = torch.tril(torch.ones(cl, cl, device=device, dtype=torch.bool), -1)
            exp2_g = torch.exp2(g_f)
            beta_k = beta_f.unsqueeze(-1)
            kg = k_f * exp2_g  # k * 2^g
            A_t = A_f.permute(1, 2, 0)  # (H, col, row): A_f transposed on (row, col)

            rev_decay = torch.exp2(g_f[-1:].float() - g_f)  # 2^{g_last - g}, per key channel
            dq_chunk = torch.einsum("thv,hkv->thk", do_f, h_f) * exp2_g * scale
            dk_state = torch.einsum("thv,hkv->thk", v_new_f, dh_f) * rev_decay
            dw = -torch.einsum("thv,hkv->thk", dv_f, h_f)  # (row, H, K)
            dvb = torch.einsum("ths,thv->shv", A_f, dv_f)  # (A^T @ dv)  (col, H, V)
            dkgb = torch.einsum("ths,thk->shk", A_f, dw)  # (A^T @ dw)  (col, H, K)

            dv2_chunk = dvb * beta_k
            db_chunk = (dvb * v_f).sum(-1) + (dkgb * kg).sum(-1)
            dk_chunk = dk_state + dkgb * exp2_g * beta_k
            kdk_state = k_f * dk_state
            dg_chunk = q_f * dq_chunk - kdk_state + kg * dkgb * beta_k
            dg_chunk[-1] += (h_f * dh_f).sum(-1) * torch.exp2(g_f[-1]) + kdk_state.sum(0)

            dA_repr = torch.einsum("thv,shv->hts", dv_f, v_f) + torch.einsum(
                "thk,shk->hts", dw, kg
            )
            dA_repr = torch.where(strict, dA_repr, 0.0) * beta_f.transpose(0, 1).unsqueeze(1)
            dA_raw = torch.where(strict, -torch.bmm(A_t, torch.bmm(dA_repr, A_t)), 0.0)

            dq[b, s], dk[b, s] = dq_chunk, dk_chunk
            dv2[b, s], db[b, s], dg[b, s] = dv2_chunk, db_chunk, dg_chunk
            dA[b, s, :, :cl] = dA_raw.permute(1, 0, 2)
    return dq, dk, dv2, db, dg, dA


__all__ = [
    "assert_kda_prefill_matches_reference",
    "assert_low_precision_accuracy",
    "assert_matches_fused",
    "assert_matches_low_precision_reference",
    "assert_relative_rms_within",
    "assert_rms_matches_low_precision_reference",
    "bwd_daqk_reference",
    "bwd_intra_reference",
    "bwd_wy_dqkg_reference",
    "clone_kda_inputs",
    "cumulative_sequence_offsets",
    "kda_reference",
    "kda_reference_vjp",
    "make_gaussian_kda_inputs",
    "make_kda_prefill_inputs",
    "make_kda_test_inputs",
    "packed_chunk_routes",
    "relative_rms_error",
    "swap_middle_storage",
    "warpdrive_forward_args",
]
