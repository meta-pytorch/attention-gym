"""Registered operators for the fused (Triton) and warpdrive Mamba2 SSD scans; autograd for the
chunked form."""

from __future__ import annotations

import importlib
from types import ModuleType

import torch

from attn_gym._backends.autograd import apply_function
from attn_gym._backends.autotune import should_autotune
from attn_gym.linear._delta_rule.validation import tracks_grad
from attn_gym.linear.mamba2.validation import (
    AUTO_INFERENCE_MIN_PAIRS,
    BPROP128_DIMS,
    has_dt_transform,
    reject_unsupported_bwd_options,
    resolve_warpdrive,
    validate_decode_aliasing,
    validate_decode_op,
    validate_state_cache_aliasing,
    warpdrive_backward_fits,
    warpdrive_chunk_rejection,
)

_INPUT_ARGS = (
    "Tensor x, Tensor dt, Tensor A, Tensor B, Tensor C, Tensor? D, Tensor? z, "
    "Tensor? initial_state, Tensor? dt_bias, Tensor? cu_seqlens"
)
_TRANSFORM_ARGS = "bool dt_softplus, float dt_min, float dt_max"
# ``autotune`` is resolved by the caller (``should_autotune``); the paged and recurrent scans
# never tune, so their schemas omit it. The last two chunk outputs are backward tapes:
# the FP32 pre-gate output and transformed dt, empty when not needed. dt_eff is flat so its
# metadata is independent of the backend: warpdrive writes head-major, Triton token-major.
_CHUNK_FWD_ARGS = (
    f"{_INPUT_ARGS}, {_TRANSFORM_ARGS}, bool training, bool scan_grads, bool autotune, str backend, "
    "bool? bwd_range_safe=None, bool? bwd_fp32_partials=None, bool? bwd_direct_gate_grad=None"
)
torch.library.define("attn_gym::mamba2_chunk_fwd", f"({_CHUNK_FWD_ARGS}) -> (Tensor, Tensor, Tensor)")
torch.library.define(
    "attn_gym::mamba2_chunk_fwd_with_state",
    f"({_CHUNK_FWD_ARGS}) -> (Tensor, Tensor, Tensor, Tensor)",
)
torch.library.define(
    "attn_gym::mamba2_recurrent_fwd",
    f"({_INPUT_ARGS}, {_TRANSFORM_ARGS}) -> (Tensor, Tensor)",
)
torch.library.define("attn_gym::mamba2_recurrent_fwd_no_state", f"({_INPUT_ARGS}, {_TRANSFORM_ARGS}) -> Tensor")
_PAGED_ARGS = (
    "Tensor x, Tensor dt, Tensor A, Tensor B, Tensor C, Tensor? D, Tensor? z, "
    "Tensor(a!) state_cache, Tensor state_indices, Tensor? has_initial_state, Tensor? dt_bias"
)
torch.library.define(
    "attn_gym::mamba2_recurrent_fwd_paged",
    f"({_PAGED_ARGS}, Tensor? cu_seqlens, {_TRANSFORM_ARGS}) -> Tensor",
)
# Paged prefill selects Triton or warpdrive in its CUDA implementation; neither backend tunes.
torch.library.define(
    "attn_gym::mamba2_chunk_fwd_paged",
    f"({_PAGED_ARGS}, Tensor? cu_seqlens, {_TRANSFORM_ARGS}, str backend) -> Tensor",
)
torch.library.define(
    "attn_gym::mamba2_decode",
    f"({_PAGED_ARGS}, {_TRANSFORM_ARGS}, Tensor(b!) out) -> ()",
)
# Gradients of absent optional inputs are empty tensors, keeping the output arity fixed, as are
# the scan inputs' (x, dt, A, B, C, dt_bias, initial_state) without ``scan_grads``: D and z
# alone need only the gate epilogue (``SCAN_INPUTS``).
torch.library.define(
    "attn_gym::mamba2_chunk_bwd",
    f"({_INPUT_ARGS}, Tensor? pre_gate, Tensor dt_eff, Tensor d_output, Tensor? d_final_state, "
    f"{_TRANSFORM_ARGS}, bool scan_grads, bool need_dinitial, bool autotune, str backend, "
    "bool bwd_range_safe, bool bwd_fp32_partials, bool bwd_direct_gate_grad) -> "
    "(Tensor, Tensor, Tensor, Tensor, Tensor, Tensor, Tensor, Tensor, Tensor)",
)


def _triton_module(name: str) -> ModuleType:
    # Note: Lazy Imports (see attn_gym/linear/__init__.py)
    try:
        return importlib.import_module(f"attn_gym.linear.mamba2.triton.{name}")
    except ImportError as error:
        raise ImportError("the fused Mamba2 kernels require CUDA with Triton support") from error


def _warpdrive_module(name: str) -> ModuleType:
    # Note: Lazy Imports (see attn_gym/linear/__init__.py)
    return importlib.import_module(f"attn_gym.linear.mamba2.impl.{name}")


def _chunk_runs_warpdrive(
    backend: str,
    x: torch.Tensor,
    B: torch.Tensor,
    cu_seqlens: torch.Tensor | None,
    *,
    training: bool,
) -> bool:
    """Select on real tensors; see NOTE [Mamba2 backend selection]."""
    if training and (x.shape[-1], B.shape[-1]) != BPROP128_DIMS:
        if backend == "warpdrive":
            raise ValueError("the warpdrive Mamba2 backward serves P=64, N=128")
        if backend == "auto":
            return False
    if backend == "auto" and not training:
        sequences = x.shape[0] if cu_seqlens is None else cu_seqlens.shape[0] - 1
        if sequences * x.shape[2] < AUTO_INFERENCE_MIN_PAIRS:
            return False
    if not resolve_warpdrive(backend, x, lambda: warpdrive_chunk_rejection(x, B, cu_seqlens)):
        return False
    if training and not warpdrive_backward_fits(x, B, cu_seqlens):
        if backend == "warpdrive":
            raise NotImplementedError("the warpdrive Mamba2 backward serves int32 extents")
        return False
    return True


def chunk_fwd_triton(*args, output_final_state: bool) -> tuple[torch.Tensor, ...]:
    *inputs, training, scan_grads, autotune = args
    output, final_state, pre_gate, dt_eff = _triton_module("chunk_fwd").mamba2_chunk_fwd(
        *inputs,
        autotune=autotune,
        output_final_state=output_final_state,
        training=training,
        scan_grads=scan_grads,
    )
    if final_state is None:
        return output, pre_gate, dt_eff
    return output, final_state, pre_gate, dt_eff


def chunk_fwd_warpdrive(*args, output_final_state: bool) -> tuple[torch.Tensor, ...]:
    module = _warpdrive_module("warpdrive_train")
    return module.chunk_fwd(*args, output_final_state=output_final_state)


def _check_training_flags(training: bool, scan_grads: bool) -> None:
    if scan_grads and not training:
        raise ValueError("scan gradients require a training forward")


def _chunk_fwd_outputs(
    x,
    dt,
    A,
    B,
    C,
    D,
    z,
    initial_state,
    dt_bias,
    cu_seqlens,
    dt_softplus,
    dt_min,
    dt_max,
    training,
    scan_grads,
    autotune,
    backend,
    bwd_range_safe=None,
    bwd_fp32_partials=None,
    bwd_direct_gate_grad=None,
    *,
    output_final_state: bool,
) -> tuple[torch.Tensor, ...]:
    _check_training_flags(training, scan_grads)
    warpdrive = _chunk_runs_warpdrive(backend, x, B, cu_seqlens, training=training)
    if training:
        reject_unsupported_bwd_options((bwd_range_safe, bwd_fp32_partials, bwd_direct_gate_grad), warpdrive, x, B)
    inputs = (x, dt, A, B, C, D, z, initial_state, dt_bias, cu_seqlens, dt_softplus, dt_min, dt_max)
    launch = chunk_fwd_warpdrive if warpdrive else chunk_fwd_triton
    return launch(*inputs, training, scan_grads, autotune, output_final_state=output_final_state)


def _chunk_fwd_cuda(*args, **kwargs) -> tuple[torch.Tensor, ...]:
    return _chunk_fwd_outputs(*args, **kwargs, output_final_state=False)


def _chunk_fwd_with_state_cuda(*args, **kwargs) -> tuple[torch.Tensor, ...]:
    return _chunk_fwd_outputs(*args, **kwargs, output_final_state=True)


# Positions of the scan inputs (x, dt, A, B, C, initial_state, dt_bias) among the chunk ops'
# inputs; their gradients take the same positions among ``mamba2_chunk_bwd``'s outputs, where
# dt_bias's comes before initial_state's.
SCAN_INPUTS = (0, 1, 2, 3, 4, 7, 8)


def chunk_bwd_triton(*args) -> tuple[torch.Tensor, ...]:
    *inputs, scan_grads, need_dinitial, autotune = args
    grads = _triton_module("chunk_bwd").mamba2_chunk_bwd(*inputs, need_dinitial, autotune)
    if scan_grads:
        return grads
    # The fused kernels compute the scan gradients with dD; the schema returns them empty, in
    # x's dtype like every omitted gradient (``_chunk_bwd_fake``).
    x = inputs[0]
    return tuple(x.new_empty(0) if i in SCAN_INPUTS else g for i, g in enumerate(grads))


def chunk_bwd_warpdrive(*args) -> tuple[torch.Tensor, ...]:
    return _warpdrive_module("warpdrive_train").chunk_bwd(*args)


def _chunk_bwd_cuda(
    x, dt, A, B, C, D, z, initial_state, dt_bias, cu_seqlens, pre_gate, dt_eff, d_output,
    d_final_state, dt_softplus, dt_min, dt_max, scan_grads, need_dinitial, autotune, backend,
    bwd_range_safe, bwd_fp32_partials, bwd_direct_gate_grad,
) -> tuple[torch.Tensor, ...]:  # fmt: skip
    if z is not None and (
        pre_gate is None or pre_gate.shape != x.shape or pre_gate.dtype != torch.float32 or pre_gate.device != x.device
    ):
        raise ValueError("mamba2_chunk_bwd requires the FP32 pre-gate output with z")
    store_steps = scan_grads and has_dt_transform(dt_bias, dt_softplus, dt_min, dt_max)
    size = dt.numel() if store_steps else 0
    if (
        dt_eff.shape != (size,)
        or dt_eff.dtype != torch.float32
        or not dt_eff.is_contiguous()
        or dt_eff.device != x.device
    ):
        raise ValueError(f"mamba2_chunk_bwd requires a compact FP32 step tape of length {size}")
    common = (
        x, dt, A, B, C, D, z, initial_state, dt_bias, cu_seqlens, pre_gate, dt_eff, d_output,
        d_final_state, dt_softplus, dt_min, dt_max, scan_grads, need_dinitial, autotune,
    )  # fmt: skip
    if _chunk_runs_warpdrive(backend, x, B, cu_seqlens, training=True):
        precision = (bwd_range_safe, bwd_fp32_partials, bwd_direct_gate_grad)
        return chunk_bwd_warpdrive(*common, *precision)
    return chunk_bwd_triton(*common)


def _recurrent_fwd_cuda(*args) -> tuple[torch.Tensor, torch.Tensor]:
    return _triton_module("recurrent").mamba2_recurrent_fwd(*args, output_final_state=True)


def _recurrent_fwd_no_state_cuda(*args) -> torch.Tensor:
    return _triton_module("recurrent").mamba2_recurrent_fwd(*args, output_final_state=False)[0]


def _recurrent_fwd_paged_cuda(*args) -> torch.Tensor:
    validate_state_cache_aliasing(args[7], (*args[:7], *args[8:12]), "recurrent_mamba2")
    return _triton_module("recurrent").mamba2_recurrent_fwd_paged(*args)


# Each backend's launcher rejects state-pool aliasing itself: the opaque kernels must honor the
# schema, writing only the pool.
def chunk_fwd_paged_triton(*args) -> torch.Tensor:
    validate_state_cache_aliasing(args[7], (*args[:7], *args[8:12]), "paged_chunk_mamba2")
    return _triton_module("chunk_fwd").mamba2_paged_chunk_fwd(*args)


def chunk_fwd_paged_warpdrive(
    x,
    dt,
    A,
    B,
    C,
    D,
    z,
    state_cache,
    state_indices,
    has_initial_state,
    dt_bias,
    cu_seqlens,
    dt_softplus,
    dt_min,
    dt_max,
) -> torch.Tensor:
    return _warpdrive_module("warpdrive").paged_chunk_forward_warpdrive(
        x,
        dt,
        A,
        B,
        C,
        state_cache,
        state_indices,
        D,
        z,
        cu_seqlens=cu_seqlens,
        has_initial_state=has_initial_state,
        dt_bias=dt_bias,
        dt_softplus=dt_softplus,
        dt_limit=(dt_min, dt_max),
    )


def _chunk_fwd_paged_cuda(*args) -> torch.Tensor:
    *inputs, backend = args
    x, B, cu_seqlens = inputs[0], inputs[3], inputs[11]
    if resolve_warpdrive(backend, x, lambda: warpdrive_chunk_rejection(x, B, cu_seqlens)):
        return chunk_fwd_paged_warpdrive(*inputs)
    return chunk_fwd_paged_triton(*inputs)


def _decode_cuda(
    x,
    dt,
    A,
    B,
    C,
    D,
    z,
    state_cache,
    state_indices,
    has_initial_state,
    dt_bias,
    dt_softplus,
    dt_min,
    dt_max,
    out,
) -> None:
    validate_decode_op(
        x, dt, A, B, C, D, z, state_cache, state_indices, has_initial_state, dt_bias, (dt_min, dt_max), out
    )
    validate_decode_aliasing(x, dt, A, B, C, D, z, state_cache, state_indices, has_initial_state, dt_bias, out)
    # One token per sequence: a dense batch of length-one sequences.
    _triton_module("recurrent").mamba2_recurrent_fwd_paged(
        x.unsqueeze(1),
        dt.unsqueeze(1),
        A,
        B.unsqueeze(1),
        C.unsqueeze(1),
        D,
        None if z is None else z.unsqueeze(1),
        state_cache,
        state_indices,
        has_initial_state,
        dt_bias,
        None,
        dt_softplus,
        dt_min,
        dt_max,
        y=out.unsqueeze(1),
    )


torch.library.impl("attn_gym::mamba2_chunk_fwd", "CUDA", _chunk_fwd_cuda)
torch.library.impl("attn_gym::mamba2_chunk_fwd_with_state", "CUDA", _chunk_fwd_with_state_cuda)
torch.library.impl("attn_gym::mamba2_chunk_bwd", "CUDA", _chunk_bwd_cuda)
torch.library.impl("attn_gym::mamba2_recurrent_fwd", "CUDA", _recurrent_fwd_cuda)
torch.library.impl("attn_gym::mamba2_recurrent_fwd_no_state", "CUDA", _recurrent_fwd_no_state_cuda)
torch.library.impl("attn_gym::mamba2_recurrent_fwd_paged", "CUDA", _recurrent_fwd_paged_cuda)
torch.library.impl("attn_gym::mamba2_chunk_fwd_paged", "CUDA", _chunk_fwd_paged_cuda)
torch.library.impl("attn_gym::mamba2_decode", "CUDA", _decode_cuda)


def _final_state_fake(x: torch.Tensor, B: torch.Tensor, cu_seqlens: torch.Tensor | None) -> torch.Tensor:
    num_states = x.shape[0] if cu_seqlens is None else cu_seqlens.shape[0] - 1
    return x.new_empty(num_states, *x.shape[2:], B.shape[-1], dtype=torch.float32)


@torch.library.register_fake("attn_gym::mamba2_recurrent_fwd")
def _recurrent_fwd_fake(x, dt, A, B, C, D, z, initial_state, dt_bias, cu_seqlens, *transform):
    return x.new_empty(x.shape), _final_state_fake(x, B, cu_seqlens)


@torch.library.register_fake("attn_gym::mamba2_recurrent_fwd_no_state")
@torch.library.register_fake("attn_gym::mamba2_recurrent_fwd_paged")
@torch.library.register_fake("attn_gym::mamba2_chunk_fwd_paged")
def _output_fake(x, *args):
    return x.new_empty(x.shape)


@torch.library.register_fake("attn_gym::mamba2_decode")
def _decode_fake(
    x,
    dt,
    A,
    B,
    C,
    D,
    z,
    state_cache,
    state_indices,
    has_initial_state,
    dt_bias,
    dt_softplus,
    dt_min,
    dt_max,
    out,
) -> None:
    del dt_softplus
    validate_decode_op(
        x, dt, A, B, C, D, z, state_cache, state_indices, has_initial_state, dt_bias, (dt_min, dt_max), out
    )


@torch.library.register_fake("attn_gym::mamba2_chunk_fwd")
def _chunk_fwd_fake(
    x: torch.Tensor,
    dt: torch.Tensor,
    A: torch.Tensor,
    B: torch.Tensor,
    C: torch.Tensor,
    D: torch.Tensor | None,
    z: torch.Tensor | None,
    initial_state: torch.Tensor | None,
    dt_bias: torch.Tensor | None,
    cu_seqlens: torch.Tensor | None,
    dt_softplus: bool,
    dt_min: float,
    dt_max: float,
    training: bool,
    scan_grads: bool,
    autotune: bool,
    backend: str,
    bwd_range_safe: bool | None = None,
    bwd_fp32_partials: bool | None = None,
    bwd_direct_gate_grad: bool | None = None,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    _check_training_flags(training, scan_grads)
    if training and backend == "fused":
        reject_unsupported_bwd_options((bwd_range_safe, bwd_fp32_partials, bwd_direct_gate_grad), False, x, B)
    pre_gate = x.new_empty(x.shape, dtype=torch.float32) if training and z is not None else x.new_empty(0)
    store_steps = scan_grads and has_dt_transform(dt_bias, dt_softplus, dt_min, dt_max)
    dt_eff = x.new_empty(dt.numel() if store_steps else 0, dtype=torch.float32)
    return x.new_empty(x.shape), pre_gate, dt_eff


@torch.library.register_fake("attn_gym::mamba2_chunk_fwd_with_state")
def _chunk_fwd_with_state_fake(
    *args,
) -> tuple[torch.Tensor, ...]:
    output, pre_gate, dt_eff = _chunk_fwd_fake(*args)
    x, B, cu_seqlens = args[0], args[3], args[9]
    return output, _final_state_fake(x, B, cu_seqlens), pre_gate, dt_eff


@torch.library.register_fake("attn_gym::mamba2_chunk_bwd")
def _chunk_bwd_fake(
    x: torch.Tensor,
    dt: torch.Tensor,
    A: torch.Tensor,
    B: torch.Tensor,
    C: torch.Tensor,
    D: torch.Tensor | None,
    z: torch.Tensor | None,
    initial_state: torch.Tensor | None,
    dt_bias: torch.Tensor | None,
    cu_seqlens: torch.Tensor | None,
    pre_gate: torch.Tensor | None,
    dt_eff: torch.Tensor,
    d_output: torch.Tensor,
    d_final_state: torch.Tensor | None,
    dt_softplus: bool,
    dt_min: float,
    dt_max: float,
    scan_grads: bool,
    need_dinitial: bool,
    autotune: bool,
    backend: str,
    bwd_range_safe: bool,
    bwd_fp32_partials: bool,
    bwd_direct_gate_grad: bool,
) -> tuple[torch.Tensor, ...]:
    grads = (x, dt, A, B, C, D, z, dt_bias, initial_state if need_dinitial else None)
    return tuple(
        x.new_empty(0) if tensor is None or (i in SCAN_INPUTS and not scan_grads) else tensor.new_empty(tensor.shape)
        for i, tensor in enumerate(grads)
    )


chunk_fwd_op = torch.ops.attn_gym.mamba2_chunk_fwd.default
chunk_fwd_with_state_op = torch.ops.attn_gym.mamba2_chunk_fwd_with_state.default
chunk_bwd_op = torch.ops.attn_gym.mamba2_chunk_bwd.default


class ChunkMamba2(torch.autograd.Function):
    """First-order autograd over the chunk scan's forward and backward operators, which run
    the backend ``backend`` selects (``_chunk_runs_warpdrive``) in both phases."""

    @staticmethod
    def forward(
        ctx,
        x,
        dt,
        A,
        B,
        C,
        D,
        z,
        initial_state,
        dt_bias,
        cu_seqlens,
        dt_softplus,
        dt_min,
        dt_max,
        output_final_state,
        training,
        autotune,
        backend,
        bwd_precision,
    ):
        args = (x, dt, A, B, C, D, z, initial_state, dt_bias, cu_seqlens)
        transform = (dt_softplus, dt_min, dt_max)
        ctx.transform = transform
        ctx.autotune = autotune
        ctx.backend = backend
        ctx.bwd_precision = bwd_precision
        ctx.set_materialize_grads(False)
        ctx.scan_grads = training and any(ctx.needs_input_grad[i] for i in SCAN_INPUTS)
        options = (training, ctx.scan_grads, autotune, backend, *bwd_precision)
        if output_final_state:
            output, final_state, pre_gate, dt_eff = chunk_fwd_with_state_op(*args, *transform, *options)
            outputs = (output, final_state)
        else:
            output, pre_gate, dt_eff = chunk_fwd_op(*args, *transform, *options)
            outputs = output
        ctx.save_for_backward(*args, pre_gate if z is not None else None, dt_eff)
        return outputs

    @staticmethod
    @torch.autograd.function.once_differentiable
    def backward(ctx, d_output, d_final_state=None):
        *args, pre_gate, dt_eff = ctx.saved_tensors
        x = args[0]
        if d_output is None:
            d_output = torch.zeros_like(x)
        dx, ddt, dA, dB, dC, dD, dz, ddt_bias, d_initial_state = chunk_bwd_op(
            *args,
            pre_gate,
            dt_eff,
            d_output,
            d_final_state,
            *ctx.transform,
            ctx.scan_grads,
            ctx.needs_input_grad[7],  # Keep a detached seed as a scan input, not an output.
            # The mode can change between an eager forward and its backward.
            should_autotune(ctx.autotune),
            ctx.backend,
            *(True if flag is None else flag for flag in ctx.bwd_precision),
        )
        grads = (dx, ddt, dA, dB, dC, dD, dz, ddt_bias, d_initial_state)
        # Inputs in forward order; the op returns dt_bias's gradient before initial_state's.
        by_input = (*grads[:7], grads[8], grads[7])
        return (
            *(g if ctx.needs_input_grad[i] else None for i, g in enumerate(by_input)),
            *(None,) * 9,
        )


def chunk_forward(
    x: torch.Tensor,
    dt: torch.Tensor,
    A: torch.Tensor,
    B: torch.Tensor,
    C: torch.Tensor,
    D: torch.Tensor | None,
    z: torch.Tensor | None,
    initial_state: torch.Tensor | None,
    *,
    dt_bias: torch.Tensor | None,
    dt_softplus: bool,
    dt_limit: tuple[float, float],
    cu_seqlens: torch.Tensor | None,
    output_final_state: bool,
    autotune: bool,
    backend: str,
    bwd_precision: tuple[bool | None, bool | None, bool | None],
) -> tuple[torch.Tensor, torch.Tensor | None]:
    """Run the differentiable chunk scan on validated inputs with ``kernel_options["backend"]``.

    ``autotune`` is the resolved forward request; the backward resolves it again.
    """
    dt_min, dt_max = dt_limit
    inputs = (x, dt, A, B, C, D, z, initial_state, dt_bias)
    result = apply_function(
        ChunkMamba2,
        *inputs,
        cu_seqlens,
        dt_softplus,
        float(dt_min),
        float(dt_max),
        output_final_state,
        tracks_grad(inputs),
        autotune,
        backend,
        bwd_precision,
    )
    return result if output_final_state else (result, None)


recurrent_fwd_op = torch.ops.attn_gym.mamba2_recurrent_fwd.default
recurrent_fwd_no_state_op = torch.ops.attn_gym.mamba2_recurrent_fwd_no_state.default
recurrent_fwd_paged_op = torch.ops.attn_gym.mamba2_recurrent_fwd_paged.default
chunk_fwd_paged_op = torch.ops.attn_gym.mamba2_chunk_fwd_paged.default
decode_op = torch.ops.attn_gym.mamba2_decode.default


__all__ = [
    "chunk_bwd_op",
    "chunk_forward",
    "chunk_fwd_op",
    "chunk_fwd_paged_op",
    "chunk_fwd_with_state_op",
    "decode_op",
    "recurrent_fwd_no_state_op",
    "recurrent_fwd_op",
    "recurrent_fwd_paged_op",
]
