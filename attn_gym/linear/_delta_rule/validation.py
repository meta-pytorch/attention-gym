"""Structural validation shared by public delta-rule operations."""

from __future__ import annotations

import importlib.util
import math
import sys
from collections.abc import Iterable, Mapping
from numbers import Real
from typing import Any, Literal

import torch

from attn_gym._backends.arch import cuda_runs_sm100_kernels
from attn_gym._cu_seqlens import validate_cu_seqlens, validate_packed_offsets
from attn_gym.linear._delta_rule.constants import DEFAULT_CHUNK_SIZE as _CHUNK_SIZE
from attn_gym.linear._delta_rule.paged_state import (
    PagedState,
    overlaps_any,
    validate_has_initial_state,
    validate_state_indices,
    validate_state_pool,
)
from attn_gym.linear._delta_rule.tape import inherit_option
from attn_gym.linear.types import ReplayState, StateCheckpoints
from attn_gym.types import KernelOptionSpec, validate_kernel_options

SUPPORTED_ACTIVATION_DTYPES = (torch.float16, torch.bfloat16, torch.float32)
# Probed without importing, so selecting a backend never loads the optional CuTeDSL kernels.
_CUTEDSL_INSTALLED = importlib.util.find_spec("cutlass") is not None
_TVM_FFI_INSTALLED = importlib.util.find_spec("tvm_ffi") is not None


def warpdrive_installed() -> bool:
    """CuTeDSL and its separately packaged TVM-FFI launch runtime are both required."""
    return _CUTEDSL_INSTALLED and _TVM_FFI_INSTALLED


def validate_delta_rule_inputs(
    q: torch.Tensor,
    k: torch.Tensor,
    v: torch.Tensor,
    gate: torch.Tensor,
    beta: torch.Tensor,
    initial_state: torch.Tensor | None,
    cu_seqlens: torch.Tensor | None,
    *,
    op_name: str,
    gate_name: str,
    vector_gate: bool,
    allow_grouped_heads: bool,
    warpdrive_operator: bool = False,
) -> None:
    """Validate structural invariants shared by scalar- and vector-gated delta rules.

    With ``warpdrive_operator``, the call reaches a registered warpdrive forward operator, which
    checks the packed operands itself (``check_packed_forward``). Only what the implementation reads
    before it is checked here: nonempty operands of the right ranks, and that a dense batch's
    operands share q's ``[B, T]``, which packing them into one row would hide.
    """
    if q.ndim != 4:
        raise ValueError(f"q must have shape [B, T, H, K], got {tuple(q.shape)}")
    batch, tokens, key_heads, key_dim = q.shape
    if batch == 0 or tokens == 0 or key_heads == 0 or key_dim == 0:
        raise ValueError(f"q must have nonempty dimensions, got {tuple(q.shape)}")
    if warpdrive_operator:
        for name, tensor, rank in (
            ("k", k, 4),
            ("v", v, 4),
            (gate_name, gate, 4 if vector_gate else 3),
            ("beta", beta, 3),
        ):
            shape = tensor.shape
            if len(shape) != rank or 0 in shape or (cu_seqlens is None and shape[:2] != (batch, tokens)):
                raise ValueError(f"{name} must have shape [{batch}, {tokens}, ...] of rank {rank}, got {tuple(shape)}")
        if initial_state is not None and initial_state.ndim != 4:
            raise ValueError(f"initial_state must have shape [N, H, V, K], got {tuple(initial_state.shape)}")
        return
    if k.shape != q.shape:
        raise ValueError(f"k must have shape {tuple(q.shape)}, got {tuple(k.shape)}")
    if v.ndim != 4 or v.shape[:2] != (batch, tokens) or v.shape[-1] < 1:
        raise ValueError(f"v must have shape [{batch}, {tokens}, H, V], got {tuple(v.shape)}")

    heads = v.shape[2]
    grouped_heads = heads != key_heads
    if grouped_heads and not (allow_grouped_heads and heads != 0 and heads % key_heads == 0):
        relation = "be a positive multiple of" if allow_grouped_heads else "match"
        raise ValueError(
            f"v heads must {relation} q heads for {op_name}, got {heads} value heads for {key_heads} query heads"
        )

    gate_shape = (batch, tokens, heads, key_dim) if vector_gate else (batch, tokens, heads)
    if gate.shape != gate_shape:
        raise ValueError(f"{gate_name} must have shape {gate_shape}, got {tuple(gate.shape)}")
    if beta.shape != (batch, tokens, heads):
        raise ValueError(f"beta must have shape {(batch, tokens, heads)}, got {tuple(beta.shape)}")

    if cu_seqlens is not None:
        validate_cu_seqlens(batch, q.device, cu_seqlens=cu_seqlens)

    state_batch = batch if cu_seqlens is None else cu_seqlens.shape[0] - 1
    expected_state = (state_batch, heads, v.shape[-1], key_dim)
    if initial_state is not None and initial_state.shape != expected_state:
        raise ValueError(f"initial_state must have shape {expected_state}, got {tuple(initial_state.shape)}")

    tensors = (q, k, v, gate, beta) + (() if initial_state is None else (initial_state,))
    if any(tensor.device != q.device for tensor in tensors[1:]):
        raise ValueError("all inputs must be on the same device")


def tracks_grad(tensors: Iterable[torch.Tensor | None]) -> bool:
    """Whether autograd would record an operation on any given tensor."""
    return torch.is_grad_enabled() and any(tensor is not None and tensor.requires_grad for tensor in tensors)


def require_inference_only(tensors: Iterable[torch.Tensor | None], message: str) -> None:
    """Raise ``RuntimeError(message)`` if autograd would track any given tensor."""
    if tracks_grad(tensors):
        raise RuntimeError(message)


def resolve_chunk_kernel_options(
    kernel_options: Mapping[str, object] | None,
    spec: KernelOptionSpec,
    *,
    op_name: str,
    saved: Mapping[str, object] | None = None,
) -> dict[str, Any]:
    """Resolve chunk options using ``SPLIT_OPTION_SPEC`` or an extension of it.

    Split schedules and ``device_plan`` require explicit warpdrive. Batch invariance
    pins Triton tiles and excludes split schedules, whose work tables follow the stream's shape.
    ``device_plan`` excludes ``batch_invariant``, since its pick depends on the neighbors' lengths,
    and ``split_forward``, which replaces the plans it picks between.

    A staged backward passes the options its forward ``saved``, which replace omitted ones; a
    request that contradicts a saved option raises (``inherit_option``).
    """
    options = validate_kernel_options(kernel_options, spec, op_name=op_name)
    if saved is not None:
        requested = kernel_options or {}
        for name in saved.keys() & options.keys():
            options[name] = inherit_option(name, requested.get(name), saved[name], op_name=op_name)
    for name in ("split_backward", "split_forward", "device_plan"):
        if options.get(name) and options["backend"] != "warpdrive":
            raise ValueError(f"{name} requires kernel_options['backend']='warpdrive'")
    if options["batch_invariant"]:
        if options["split_backward"] or options["split_forward"]:
            raise ValueError("batch_invariant excludes the split schedules")
        options["autotune"] = False
    for name in ("batch_invariant", "split_forward"):
        if options.get("device_plan") and options[name]:
            raise ValueError(f"device_plan excludes {name}")
    return options


# NOTE [Default chunk backend]
# With CuTeDSL and TVM-FFI installed, auto selects warpdrive on SM100 and SM103, and on SM107
# with CuTeDSL 4.8+. Other supported GPUs use Triton. The choice is independent of shape and Q/K/V
# dtype, though the warpdrive plan follows the packed shape. Explicit requests are never rerouted.
# See "Chunk backend selection" in docs/linear.md.
def resolve_chunk_backend(backend: str, q: torch.Tensor) -> Literal["fused", "warpdrive"]:
    """Leave explicit requests unchanged; resolve ``"auto"`` as in NOTE [Default chunk backend]."""
    if backend != "auto":
        return backend
    warpdrive = warpdrive_installed() and q.is_cuda and cuda_runs_sm100_kernels(q.device)
    return "warpdrive" if warpdrive else "fused"


def resolve_scale(scale: float | None, key_dim: int) -> float:
    """Resolve a query-scale override to a validated float, defaulting to ``1/sqrt(K)``."""
    if scale is None:
        return key_dim**-0.5
    if not isinstance(scale, Real) or isinstance(scale, bool):
        raise TypeError("scale must be a real scalar or None")
    scale = float(scale)
    if (
        scale != scale  # noqa: PLR0124 - compile-safe NaN check
        or scale <= 0
        or scale > sys.float_info.max
    ):
        raise ValueError(f"scale must be finite and positive, got {scale}")
    return scale


def validate_decode_inputs(
    packed_qkv: torch.Tensor,
    raw_gate: torch.Tensor,
    raw_beta: torch.Tensor,
    A_log: torch.Tensor,
    dt_bias: torch.Tensor,
    state_cache: torch.Tensor,
    state_indices: torch.Tensor,
    has_initial_state: torch.Tensor | None,
    *,
    op_name: str,
    allow_strided_indices: bool = False,
    cu_seqlens: torch.Tensor | None = None,
    checkpoint_slots: torch.Tensor | None = None,
) -> tuple[int, int, int, int]:
    """Validate the family-independent fused-decode contract.

    Family-specific checks (packed channel layout, gate/beta/dt_bias shapes) stay with the
    caller. ``cu_seqlens`` and ``checkpoint_slots`` (supplied together) select speculative
    decode: ``packed_qkv`` holds ``N = len(cu_seqlens) - 1`` ragged rows and ``state_indices``
    one read slot per row. Returns ``(tokens, heads, value_dim, key_dim)`` from the pool and
    buffer; ``tokens`` is the batch size for ordinary decode.
    """
    if packed_qkv.ndim != 2 or packed_qkv.shape[0] < 1 or packed_qkv.stride(1) != 1:
        raise ValueError("packed_qkv must have shape [B, C] and be contiguous within each token")
    if state_cache.ndim != 4:
        raise ValueError("state_cache must have shape [num_slots, H, V, K]")
    num_slots, heads, value_dim, key_dim = state_cache.shape
    tokens = batch = packed_qkv.shape[0]
    spec_metadata: tuple[torch.Tensor, ...] = ()
    if (cu_seqlens is None) != (checkpoint_slots is None):
        raise ValueError("cu_seqlens and checkpoint_slots must be supplied together")
    if cu_seqlens is not None:
        assert checkpoint_slots is not None
        if has_initial_state is not None:
            raise ValueError(f"{op_name} does not support has_initial_state in speculative decode")
        validate_packed_offsets(cu_seqlens, packed_qkv.device)
        batch = cu_seqlens.shape[0] - 1
        # The launcher passes both table strides, so the table may be strided.
        if (
            checkpoint_slots.ndim != 2
            or checkpoint_slots.shape[0] != batch
            or checkpoint_slots.shape[1] < 1
            or checkpoint_slots.dtype != torch.int32
        ):
            raise ValueError(f"checkpoint_slots must be int32 with shape ({batch}, num_speculative_tokens + 1)")
        spec_metadata = (cu_seqlens, checkpoint_slots)
    if num_slots < 1 or heads < 1 or key_dim < 1 or value_dim < 1:
        raise ValueError(f"state_cache must have nonempty dimensions, got {tuple(state_cache.shape)}")
    if A_log.shape != (heads,) or A_log.dtype != torch.float32 or not A_log.is_contiguous():
        raise ValueError(f"A_log must be contiguous float32 with shape ({heads},)")
    # Inline rather than ``validate_state_pool``: through the helpers, a 16-sequence decode call took
    # about 2 us (3%) more eager host time on GB300.
    if state_cache.dtype not in (torch.float32, torch.bfloat16):
        raise TypeError("state_cache must use float32 or bfloat16")
    if state_cache.stride()[1:] != (value_dim * key_dim, key_dim, 1):
        raise TypeError("state_cache must be contiguous within each [H, V, K] slot")
    if state_cache.stride(0) < heads * key_dim * value_dim:
        raise ValueError("state_cache slots must not overlap")
    if (
        state_indices.shape != (batch,)
        or state_indices.dtype != torch.int32
        or (not allow_strided_indices and not state_indices.is_contiguous())
    ):
        layout = "" if allow_strided_indices else "contiguous "
        raise ValueError(f"state_indices must be {layout}int32 with shape ({batch},)")
    validate_has_initial_state(has_initial_state, batch, packed_qkv.device)
    if key_dim > 256:
        raise ValueError(f"{op_name} requires K in [1, 256], got {key_dim}")

    device = packed_qkv.device
    all_tensors = (raw_gate, raw_beta, A_log, dt_bias, state_cache, state_indices, *spec_metadata)
    if any(tensor.device != device for tensor in all_tensors):
        raise ValueError(f"all {op_name} inputs must be on the same device")
    activation_tensors = (packed_qkv, raw_gate, raw_beta)
    if any(tensor.dtype not in SUPPORTED_ACTIVATION_DTYPES for tensor in activation_tensors):
        supported = ", ".join(str(dtype) for dtype in SUPPORTED_ACTIVATION_DTYPES)
        raise TypeError(f"decode activation inputs must use one of {supported}")
    return tokens, heads, value_dim, key_dim


def validate_decode_aliases(
    op_name: str, output: torch.Tensor, state_cache: torch.Tensor, *read_only_inputs: torch.Tensor | None
) -> None:
    """Check storage overlap on real tensors, inside the registered decode op."""
    if overlaps_any(output, (*read_only_inputs, state_cache)):
        raise ValueError(f"out must not alias any {op_name} input")
    if overlaps_any(state_cache, read_only_inputs):
        raise ValueError(f"state_cache must not alias {op_name} read-only inputs")


def resolve_decode_out(
    packed_qkv: torch.Tensor,
    out: torch.Tensor | None,
    expected_shape: tuple[int, ...],
) -> torch.Tensor:
    """Allocate the decode output or validate a caller-owned buffer."""
    if out is None:
        return packed_qkv.new_empty(expected_shape)
    if out.shape != expected_shape:
        raise ValueError(f"out must have shape {expected_shape}, got {tuple(out.shape)}")
    if out.dtype != packed_qkv.dtype:
        raise TypeError(f"out must use packed_qkv.dtype ({packed_qkv.dtype}), got {out.dtype}")
    if out.device != packed_qkv.device:
        raise ValueError("out must be on packed_qkv.device")
    if not out.is_contiguous():
        raise ValueError("out must be contiguous")
    return out


def validate_paged_state(
    q: torch.Tensor,
    v: torch.Tensor,
    state_cache: torch.Tensor,
    cu_seqlens: torch.Tensor | None,
    state_indices: torch.Tensor,
    has_initial_state: torch.Tensor | None = None,
    checkpoints: StateCheckpoints | None = None,
    *,
    commit_boundary: bool = False,
) -> PagedState:
    """Validate the shared mutable ``[slots, H, V, K]`` pool, its routes and mask, and return them
    with ``checkpoints`` (validated by the caller) as a ``PagedState``.

    The pool carries one state per value head, so grouped-head callers size ``H`` from ``v``.
    """
    num_sequences = q.shape[0] if cu_seqlens is None else cu_seqlens.shape[0] - 1
    device = q.device
    validate_state_pool(state_cache, heads=v.shape[2], value_dim=v.shape[-1], key_dim=q.shape[3], device=device)
    validate_state_indices(state_indices, num_sequences, device)
    validate_has_initial_state(has_initial_state, num_sequences, device)
    return PagedState(state_cache, state_indices, has_initial_state, checkpoints, commit_boundary)


def replay_pack_capacity(tokens: int, sequences: int) -> int:
    """Bound new tokens plus up to one unfinished chunk per sequence for int32 routing."""
    capacity = tokens + (_CHUNK_SIZE - 1) * sequences
    if capacity >= 2**31:
        raise ValueError("replay pack token count must fit int32 packed offsets")
    return capacity


def has_dense_token_rows(tensor: torch.Tensor) -> bool:
    """Whether each `[slot, token]` row of a `[slots, tokens, ...]` tensor is one dense run."""
    if tensor.is_contiguous():
        return True
    expected_stride = 1
    for size, stride in reversed(tuple(zip(tensor.shape[2:], tensor.stride()[2:]))):
        if size != 1 and stride != expected_stride:
            return False
        expected_stride *= size
    return tensor.shape[1] == 1 or tensor.stride(1) == expected_stride


def validate_replay_state(
    replay_state: ReplayState,
    q: torch.Tensor,
    v: torch.Tensor,
    num_slots: int,
    *,
    scalar_gate: bool = False,
) -> None:
    """Check replay cache shapes, dtypes and disjoint slot strides without reading device data.

    ``q`` supplies key heads and width, ``v`` supplies value heads and width, and
    ``scalar_gate=True`` selects the ``(64, H)`` scalar gate cache used by GDN.
    """
    layout = ReplayState.slot_layout(
        v.shape[2],
        q.shape[3],
        value_dim=v.shape[3],
        key_heads=q.shape[2],
        scalar_gate=scalar_gate,
    )
    for name, tensor, (slot_shape, expected_dtype) in zip(
        ReplayState._fields[:-1], replay_state[:-1], layout[:-1], strict=True
    ):
        expected_shape = (num_slots, *slot_shape)
        if tensor.shape != expected_shape:
            raise ValueError(f"replay_state {name} tensor must have shape {expected_shape}, got {tuple(tensor.shape)}")
        if tensor.dtype != expected_dtype or tensor.device != q.device:
            raise TypeError(f"replay_state {name} tensor must use {expected_dtype} on the input device")
        if not has_dense_token_rows(tensor):
            raise ValueError(f"replay_state {name} tensor must have dense per-token rows")
        if num_slots > 1 and tensor.stride(0) < _CHUNK_SIZE * math.prod(tensor.shape[2:]):
            raise ValueError(f"replay_state {name} tensor slots must not overlap")
    count_shape, count_dtype = layout[-1]
    if replay_state.count.shape not in ((num_slots,), (num_slots, *count_shape)):
        raise ValueError(
            f"replay_state count tensor must have shape ({num_slots},) or "
            f"({num_slots}, 1), got {tuple(replay_state.count.shape)}"
        )
    if replay_state.count.dtype != count_dtype or replay_state.count.device != q.device:
        raise TypeError("replay_state count tensor must be int32 on the input device")
    if num_slots > 1 and replay_state.count.stride(0) == 0:
        raise ValueError("replay_state count tensor slots must not overlap")
    # Invariant: callers initialize counts to zero, and replay kernels keep them in [0, 63].


def validate_chunk_grid_y(chunks: int, op: str) -> None:
    """Reject a static launch with more chunks than CUDA's grid Y holds, before any mutation."""
    if chunks > 65535:
        raise ValueError(f"fused {op} exceeds CUDA's grid-y limit of 65,535 chunks: {chunks}")


__all__ = [
    "SUPPORTED_ACTIVATION_DTYPES",
    "has_dense_token_rows",
    "replay_pack_capacity",
    "require_inference_only",
    "resolve_chunk_backend",
    "resolve_chunk_kernel_options",
    "resolve_decode_out",
    "resolve_scale",
    "validate_chunk_grid_y",
    "validate_decode_inputs",
    "validate_delta_rule_inputs",
    "validate_has_initial_state",
    "validate_paged_state",
    "validate_replay_state",
]
