"""Validation shared by public Mamba2 operations."""

from __future__ import annotations

import math
from collections.abc import Callable

import torch

from attn_gym._backends.arch import SM100_KERNELS_REQUIREMENT, runs_sm100_kernels
from attn_gym._cu_seqlens import validate_cu_seqlens
from attn_gym.linear._delta_rule.paged_state import overlaps_any
from attn_gym.linear._delta_rule.validation import (
    resolve_chunk_backend,
    validate_paged_state,
    warpdrive_installed,
)
from attn_gym.linear._delta_rule.wd_support import HEAD_DIMS, MAX_WORK_ITEMS, NO_DT_LIMIT

MISSING_CUTEDSL = "the warpdrive Mamba2 backend requires CUDA and attn-gym[linear]"
# The warpdrive chunk forward addresses TMA descriptor slots with int32 offsets
# (``ragged.slot_region``), which wrap near 700000 head tiles; this is the Triton kernels' bound.
MAX_CHUNK_HEADS = 65535
# Public selection stays torch-only: these match mamba2_chunk128.{P,N,TRAIN_B_T}.
BPROP128_DIMS = (64, 128)
BPROP_CHUNK_TOKENS = 128
BWD_PRECISION_OPTION_NAMES = ("bwd_range_safe", "bwd_fp32_partials", "bwd_direct_gate_grad")
# Fewest (sequence, head) pairs, empty packed sequences included, for which "auto" runs a chunk
# scan without gradients on warpdrive. Triton splits each long sequence into parallel segments,
# while warpdrive walks it serially per pair (in at most two pieces): on GB200 Triton was up to
# 4.1x faster from 2048 tokens per sequence with 8 or fewer pairs, and warpdrive 1.4-3.2x
# faster with 64 or more. The threshold is conservative: warpdrive also won on some short scans
# and at 16 to 32 pairs. See "Mamba2 backend selection" in docs/linear.md.
AUTO_INFERENCE_MIN_PAIRS = 64


def has_dt_limit(dt_min: float, dt_max: float) -> bool:
    return (dt_min, dt_max) != NO_DT_LIMIT


def has_dt_transform(dt_bias: torch.Tensor | None, dt_softplus: bool, dt_min: float, dt_max: float) -> bool:
    return dt_bias is not None or dt_softplus or has_dt_limit(dt_min, dt_max)


def validate_mamba2_inputs(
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
    dt_limit: tuple[float, float],
    cu_seqlens: torch.Tensor | None,
) -> None:
    """Validate backend-independent Mamba2 tensor invariants."""
    if x.ndim != 4 or 0 in x.shape:
        raise ValueError(f"x must have nonempty shape [batch, T, H, P], got {tuple(x.shape)}")
    batch, tokens, heads, head_dim = x.shape
    if dt.shape != (batch, tokens, heads):
        raise ValueError(f"dt must have shape {(batch, tokens, heads)}, got {tuple(dt.shape)}")
    if A.shape != (heads,):
        raise ValueError(f"A must have shape {(heads,)}, got {tuple(A.shape)}")
    if B.ndim != 4 or B.shape[:2] != (batch, tokens) or 0 in B.shape[2:]:
        raise ValueError(f"B must have shape [{batch}, {tokens}, G, N], got {tuple(B.shape)}")
    if C.shape != B.shape:
        raise ValueError(f"C must have shape {tuple(B.shape)}, got {tuple(C.shape)}")
    groups, state_dim = B.shape[2:]
    if heads % groups:
        raise ValueError(f"heads ({heads}) must be a multiple of the B/C groups ({groups})")
    if D is not None and D.shape not in ((heads,), (heads, head_dim)):
        raise ValueError(f"D must have shape {(heads,)} or {(heads, head_dim)}, got {D.shape}")
    if z is not None and z.shape != x.shape:
        raise ValueError(f"z must have shape {tuple(x.shape)}, got {tuple(z.shape)}")
    if dt_bias is not None and dt_bias.shape != (heads,):
        raise ValueError(f"dt_bias must have shape {(heads,)}, got {tuple(dt_bias.shape)}")
    low, high = dt_limit
    if not (0.0 <= low <= high) or math.isnan(high):
        raise ValueError(f"dt_limit must satisfy 0 <= low <= high, got {dt_limit}")

    if cu_seqlens is not None:
        validate_cu_seqlens(batch, x.device, cu_seqlens=cu_seqlens)
    states = batch if cu_seqlens is None else cu_seqlens.shape[0] - 1
    expected_state = (states, heads, head_dim, state_dim)
    if initial_state is not None and initial_state.shape != expected_state:
        raise ValueError(f"initial_state must have shape {expected_state}, got {tuple(initial_state.shape)}")

    activations = (x, B, C) + (() if z is None else (z,))
    if any(tensor.dtype != x.dtype for tensor in activations):
        raise ValueError("x, B, C, and z must have the same dtype")
    optional = (D, z, initial_state, dt_bias)
    tensors = (x, dt, A, B, C) + tuple(tensor for tensor in optional if tensor is not None)
    if not all(tensor.is_floating_point() for tensor in tensors):
        raise ValueError("all inputs must have floating-point dtypes")
    if any(tensor.device != x.device for tensor in tensors):
        raise ValueError("all inputs must be on the same device")


def validate_fused_inputs(x: torch.Tensor, B: torch.Tensor) -> None:
    """Validate the device, dtype, and state width the fused kernels support."""
    if not x.is_cuda:
        raise ValueError("impl='fused' requires CUDA tensors")
    if x.dtype not in (torch.float16, torch.bfloat16):
        raise TypeError("impl='fused' requires float16 or bfloat16 x, B, C, and z")
    state_dim = B.shape[-1]
    if state_dim not in (16, 32, 64, 128, 256):
        raise ValueError(f"impl='fused' requires N in {{16, 32, 64, 128, 256}}, got {state_dim}")
    # Heads (and the head splits of chunk-parallel launches) index CUDA grid axis 1.
    if x.shape[2] > 65535:
        raise ValueError(f"impl='fused' supports at most 65535 heads, got {x.shape[2]}")
    # Chunk loops step int32 token offsets one 64-token chunk past the sequence length.
    if x.shape[1] > 2**31 - 65:
        raise ValueError("impl='fused' supports at most 2^31 - 65 tokens per sequence")


def validate_recurrent_fused_inputs(x: torch.Tensor, B: torch.Tensor) -> None:
    """Validate the device, dtype, and state width of the fused token-by-token scan."""
    if not x.is_cuda:
        raise ValueError("impl='fused' requires CUDA tensors")
    if x.dtype not in (torch.float16, torch.bfloat16, torch.float32):
        raise TypeError("the fused recurrent scan requires float16, bfloat16, or float32 x")
    if B.shape[-1] > 256:
        raise ValueError(f"the fused recurrent scan requires N <= 256, got {B.shape[-1]}")


def validate_decode_inputs(
    x: torch.Tensor,
    dt: torch.Tensor,
    A: torch.Tensor,
    B: torch.Tensor,
    C: torch.Tensor,
    D: torch.Tensor | None,
    z: torch.Tensor | None,
    *,
    dt_bias: torch.Tensor | None,
    dt_limit: tuple[float, float],
) -> None:
    """Validate one-token decode inputs: ``x``/``z`` ``[batch, H, P]``, ``B``/``C`` ``[batch, G, N]``.

    Every input may be a strided view (for example a slice of a packed projection buffer) as
    long as its last axis is contiguous.
    """
    if x.ndim != 3:
        raise ValueError(f"x must have shape [batch, H, P], got {tuple(x.shape)}")
    if dt.ndim != 2 or B.ndim != 3:
        raise ValueError("dt must have shape [batch, H] and B, C shape [batch, G, N]")
    validate_mamba2_inputs(
        x.unsqueeze(1),
        dt.unsqueeze(1),
        A,
        B.unsqueeze(1),
        C.unsqueeze(1),
        D,
        None if z is None else z.unsqueeze(1),
        None,
        dt_bias=dt_bias,
        dt_limit=dt_limit,
        cu_seqlens=None,
    )
    tensors = (x, dt, B, C) + (() if z is None else (z,))
    if any(tensor.stride(-1) != 1 for tensor in tensors):
        raise ValueError("decode inputs must be contiguous along their last axis")
    validate_recurrent_fused_inputs(x, B)


def device_capability(device: torch.device) -> tuple[int, int]:
    """The CUDA capability of ``device``, read where the registered ops select a backend."""
    return torch.cuda.get_device_capability(device)


# The error an explicit warpdrive request raises, built only when that request is rejected.
Rejection = Callable[[], Exception]


def warpdrive_chunk_rejection(x: torch.Tensor, B: torch.Tensor, cu_seqlens: torch.Tensor | None) -> Rejection | None:
    """``None`` if the warpdrive chunk forward serves ``x``/``B``, else its error's factory. It
    serves CuTeDSL, an SM100-family GPU, FP16/BF16 activations, ``P`` and ``N`` in
    ``HEAD_DIMS``, int32 packed token offsets, at most ``MAX_CHUNK_HEADS`` heads, and at most
    ``MAX_WORK_ITEMS`` (sequence, head) pairs, counting empty packed sequences."""
    if not warpdrive_installed():
        return lambda: ImportError(MISSING_CUTEDSL)
    if not x.is_cuda or not runs_sm100_kernels(device_capability(x.device)):
        return lambda: ValueError(f"the warpdrive Mamba2 backend requires {SM100_KERNELS_REQUIREMENT}")
    if x.dtype not in (torch.float16, torch.bfloat16) or B.dtype != x.dtype:
        return lambda: TypeError("the warpdrive Mamba2 backend takes float16 or bfloat16 x, B and C")
    if x.shape[-1] not in HEAD_DIMS or B.shape[-1] not in HEAD_DIMS:
        return lambda: ValueError(f"the warpdrive Mamba2 backend serves P and N in {HEAD_DIMS}")
    # The work table stores flattened token offsets as int32, even for a wide tensor ABI.
    if x.shape[0] * x.shape[1] >= 2**31:
        return lambda: ValueError("the warpdrive Mamba2 backend needs int32 packed token offsets")
    heads = x.shape[2]
    if heads > MAX_CHUNK_HEADS:
        return lambda: ValueError(f"the warpdrive Mamba2 backend supports at most {MAX_CHUNK_HEADS} heads")
    # One work item per (sequence, head) value tile; the plan splits a head into two tiles only
    # when every pair fits half an SM wave, far below the table's capacity.
    sequences = x.shape[0] if cu_seqlens is None else cu_seqlens.shape[0] - 1
    if sequences * heads > MAX_WORK_ITEMS:
        return lambda: ValueError(
            f"the warpdrive Mamba2 backend needs one work item per sequence and head, at most "
            f"{MAX_WORK_ITEMS:,}; got {sequences:,} sequences x {heads:,} heads"
        )
    return None


def warpdrive_backward_fits(x: torch.Tensor, B: torch.Tensor, cu_seqlens: torch.Tensor | None) -> bool:
    """Check the largest int32-indexed buffers for P=64, N=128: per-head dB/dC partials and
    the uncut checkpoint series. A split uses at most one piece per four chunks on average;
    even including the extra checkpoint per piece, its series is smaller than the partials."""
    batch, length, heads, p = x.shape
    n = B.shape[-1]
    tokens = batch * length
    seqs = batch if cu_seqlens is None else cu_seqlens.shape[0] - 1
    rows = tokens // BPROP_CHUNK_TOKENS + seqs
    return max(tokens, rows * p) * heads * n < 2**31


# NOTE [Mamba2 backend selection]
# kernel_options["backend"] follows NOTE [Default chunk backend] with one difference: the
# warpdrive Mamba2 kernels serve fewer shapes than Triton. Under "auto", paged prefill uses
# warpdrive when it serves the call, and chunk_mamba2 without gradients also needs at least
# AUTO_INFERENCE_MIN_PAIRS (sequence, head) pairs. Warpdrive training requires P=64, N=128
# and int32 extents in both phases, even if only the gate or skip needs a gradient.
# Selection runs inside the CUDA implementations: device queries and work-table limits do not
# specialize a Dynamo graph. Forward and backward select using the same inputs and grad mode,
# independent of whether a z gate is present. An explicit request never switches backend.
# See "Mamba2 backend selection" in docs/linear.md.
def resolve_warpdrive(backend: str, x: torch.Tensor, rejection: Callable[[], Rejection | None]) -> bool:
    """Whether a call with ``backend`` launches warpdrive, per NOTE [Mamba2 backend selection].

    ``rejection`` returns warpdrive's rejection of the call's inputs. It runs only when warpdrive
    is a candidate (never for ``"fused"``), and an explicit request raises the rejection's
    error."""
    if backend not in ("auto", "fused", "warpdrive"):
        raise ValueError(f"unknown Mamba2 backend {backend!r}")
    if resolve_chunk_backend(backend, x) == "fused":
        return False
    reject = rejection()
    if reject is not None and backend == "warpdrive":
        raise reject()
    return reject is None


def reject_unsupported_bwd_options(
    bwd_precision: tuple[bool | None, bool | None, bool | None],
    warpdrive: bool,
    x: torch.Tensor,
    B: torch.Tensor,
    *,
    op_name: str = "chunk_mamba2",
) -> None:
    """Reject explicit ``bwd_*`` options when the resolved backend or shape cannot honor them."""
    for name, value in zip(BWD_PRECISION_OPTION_NAMES, bwd_precision, strict=True):
        if value is None:
            continue
        if not warpdrive:
            raise ValueError(
                f"{op_name}: this call runs on the 'fused' backend, which cannot honor "
                f"kernel_options[{name!r}]={value!r}. Omit {name!r}, or set 'backend' to 'warpdrive' on "
                f"{SM100_KERNELS_REQUIREMENT} with P=64, N=128"
            )
        if (x.shape[-1], B.shape[-1]) != BPROP128_DIMS:
            raise ValueError(
                f"{op_name}: the warpdrive backward serves P=64, N=128, so this call cannot honor "
                f"kernel_options[{name!r}]={value!r}. Omit {name!r}"
            )


def validate_state_cache_aliasing(
    state_cache: torch.Tensor, read_only: tuple[torch.Tensor | None, ...], operation: str
) -> None:
    """Reject a state pool overlapping any ``read_only`` input of ``operation``: the kernels
    advance it in place while other CTAs still read their inputs, and an opaque operation may
    write only the pool."""
    if overlaps_any(state_cache, read_only):
        raise ValueError(f"state_cache must not alias {operation} read-only inputs")


def validate_decode_aliasing(
    x: torch.Tensor,
    dt: torch.Tensor,
    A: torch.Tensor,
    B: torch.Tensor,
    C: torch.Tensor,
    D: torch.Tensor | None,
    z: torch.Tensor | None,
    state_cache: torch.Tensor,
    state_indices: torch.Tensor,
    has_initial_state: torch.Tensor | None,
    dt_bias: torch.Tensor | None,
    out: torch.Tensor,
) -> None:
    """Reject decode writes into read storage: a decode kernel writes only ``state_cache`` and
    ``out``, and its CTAs would overwrite inputs that others still read."""
    read_only = (x, dt, A, B, C, D, z, state_indices, has_initial_state, dt_bias)
    if overlaps_any(out, (*read_only, state_cache)):
        raise ValueError("out must not alias any recurrent_mamba2_decode input")
    validate_state_cache_aliasing(state_cache, read_only, "recurrent_mamba2_decode")


__all__ = [
    "BWD_PRECISION_OPTION_NAMES",
    "Rejection",
    "device_capability",
    "reject_unsupported_bwd_options",
    "resolve_warpdrive",
    "validate_decode_aliasing",
    "validate_decode_inputs",
    "validate_fused_inputs",
    "validate_mamba2_inputs",
    "validate_recurrent_fused_inputs",
    "validate_state_cache_aliasing",
    "warpdrive_chunk_rejection",
]


def allocate_decode_out(x: torch.Tensor, out: torch.Tensor | None) -> torch.Tensor:
    """Allocate the decode output buffer when omitted; metadata validation lives in the op."""
    return x.new_empty(x.shape) if out is None else out


def validate_decode_op(
    x: torch.Tensor,
    dt: torch.Tensor,
    A: torch.Tensor,
    B: torch.Tensor,
    C: torch.Tensor,
    D: torch.Tensor | None,
    z: torch.Tensor | None,
    state_cache: torch.Tensor,
    state_indices: torch.Tensor,
    has_initial_state: torch.Tensor | None,
    dt_bias: torch.Tensor | None,
    dt_limit: tuple[float, float],
    out: torch.Tensor,
) -> None:
    """Validate decode operands and output metadata once in both CUDA dispatch and fake."""
    validate_decode_inputs(x, dt, A, B, C, D, z, dt_bias=dt_bias, dt_limit=dt_limit)
    validate_paged_state(C.unsqueeze(1), x.unsqueeze(1), state_cache, None, state_indices, has_initial_state)
    expected_shape = tuple(x.shape)
    if out.shape != expected_shape:
        raise ValueError(f"out must have shape {expected_shape}, got {tuple(out.shape)}")
    if out.dtype != x.dtype:
        raise TypeError(f"out must use x.dtype ({x.dtype}), got {out.dtype}")
    if out.device != x.device:
        raise ValueError("out must be on x.device")
    if not out.is_contiguous():
        raise ValueError("out must be contiguous")
