"""Private operators for the fused paged MLA decode.

Schemas and fakes register at import, so ``torch.compile`` traces each FlashAttention launch
as one opaque op. The CUDA kernel picks FlashAttention-4 or FlashAttention-3 by device and
imports it on first call. The CUDA implementation and the fake both run :func:`check_inputs`,
so raw operator callers are checked like the public API.
"""

from __future__ import annotations

import torch
from torch import Tensor

from attn_gym._backends.arch import SM100_KERNELS_REQUIREMENT, get_device_properties, runs_sm100_kernels
from attn_gym._cu_seqlens import validate_paged_metadata

from .impl import cute, fa3

# Two fixed-arity ops instead of an optional LSE output.
torch.library.define(
    "attn_gym::paged_mla_decode",
    "(Tensor q_latent, Tensor q_rope, Tensor latent_cache, Tensor rope_cache,"
    " Tensor block_table, Tensor cu_seqlens_q, Tensor seqused_k, SymInt max_seqlen_q,"
    " SymInt? max_seqlen_k, float scale, bool autotune, bool batch_invariant=False) -> Tensor",
)
torch.library.define(
    "attn_gym::paged_mla_decode_with_lse",
    "(Tensor q_latent, Tensor q_rope, Tensor latent_cache, Tensor rope_cache,"
    " Tensor block_table, Tensor cu_seqlens_q, Tensor seqused_k, SymInt max_seqlen_q,"
    " SymInt? max_seqlen_k, float scale, bool autotune, bool batch_invariant=False) -> (Tensor, Tensor)",
)

# Traced bounds arrive as SymInt; bool is an int subclass and is rejected.
_BOUND_TYPES = (int, torch.SymInt)


def _shown(bound: object) -> object:
    """Name a non-int bound by type: formatting a CUDA scalar tensor would synchronize."""
    return bound if type(bound) in _BOUND_TYPES else type(bound).__name__


def check_bound_types(max_seqlen_q: int, max_seqlen_k: int | None) -> None:
    """Check the host bounds' types; public calls run it before the schema converts them, and
    ``check_inputs`` checks their values."""
    if type(max_seqlen_q) not in _BOUND_TYPES:
        raise ValueError(f"max_seqlen_q must be a positive Python int, got {_shown(max_seqlen_q)}.")
    if max_seqlen_k is not None and type(max_seqlen_k) not in _BOUND_TYPES:
        raise ValueError(f"max_seqlen_k must be None or a positive Python int, got {_shown(max_seqlen_k)}.")


def check_inputs(
    q_latent: Tensor,
    q_rope: Tensor,
    latent_cache: Tensor,
    rope_cache: Tensor,
    block_table: Tensor,
    cu_seqlens_q: Tensor,
    seqused_k: Tensor,
    max_seqlen_q: int,
    max_seqlen_k: int | None,
    scale: float,
) -> None:
    """Check every implementation's contract from metadata only, without reading values.

    Bounds have the types ``check_bound_types`` checks.
    """
    if max_seqlen_q < 1:
        raise ValueError(f"max_seqlen_q must be a positive Python int, got {max_seqlen_q}.")
    if max_seqlen_k is not None and max_seqlen_k < 1:
        raise ValueError(f"max_seqlen_k must be None or a positive Python int, got {max_seqlen_k}.")
    if not scale > 0:
        raise ValueError(f"scale must be greater than 0, got {scale}.")
    if q_latent.ndim != 3 or q_rope.ndim != 3 or q_latent.shape[:2] != q_rope.shape[:2]:
        raise ValueError(
            "q_latent and q_rope must have shapes [tokens, heads, latent_dim] and "
            f"[tokens, heads, rope_dim], got {list(q_latent.shape)} and {list(q_rope.shape)}."
        )
    if (
        latent_cache.ndim != 3
        or rope_cache.ndim != 3
        or latent_cache.shape[:2] != rope_cache.shape[:2]
        or latent_cache.shape[2] != q_latent.shape[2]
        or rope_cache.shape[2] != q_rope.shape[2]
    ):
        raise ValueError(
            "latent_cache and rope_cache must have shapes [num_blocks, block_size, latent_dim] "
            f"and [num_blocks, block_size, rope_dim], got {list(latent_cache.shape)} and "
            f"{list(rope_cache.shape)}."
        )
    if not q_latent.is_floating_point():
        raise TypeError(f"q_latent must have a floating-point dtype, got {q_latent.dtype}.")
    device, dtype = q_latent.device, q_latent.dtype
    for name, tensor in (
        ("q_latent", q_latent),
        ("q_rope", q_rope),
        ("latent_cache", latent_cache),
        ("rope_cache", rope_cache),
    ):
        if tensor.dtype != dtype:
            raise ValueError(f"{name} must have the same dtype as q_latent, got {tensor.dtype} and {dtype}.")
        if tensor.device != device:
            raise ValueError(f"{name} must be on the same device as q_latent, got {tensor.device} and {device}.")
        if tensor.stride(-1) != 1:
            raise ValueError(f"{name} must have a contiguous last dimension.")
        if tensor.requires_grad:
            raise ValueError(f"{name} requires grad, but paged_mla_decode is forward-only; detach it first.")

    validate_paged_metadata(
        cu_seqlens_q,
        seqused_k,
        ("block_table", block_table),
        device=device,
        reference_name="q_latent",
    )
    if block_table.stride(-1) != 1:
        raise ValueError("block_table must have a contiguous last dimension.")


def decode(
    q_latent: Tensor,
    q_rope: Tensor,
    latent_cache: Tensor,
    rope_cache: Tensor,
    block_table: Tensor,
    cu_seqlens_q: Tensor,
    seqused_k: Tensor,
    max_seqlen_q: int,
    max_seqlen_k: int | None,
    scale: float,
    autotune: bool,
    batch_invariant: bool = False,
    *,
    return_lse: bool,
) -> tuple[Tensor, Tensor | None]:
    """The CUDA operators' implementation; the public API calls it directly in plain eager."""
    args = (q_latent, q_rope, latent_cache, rope_cache, block_table, cu_seqlens_q, seqused_k)
    check_inputs(*args, max_seqlen_q, max_seqlen_k, scale)
    options = {"max_seqlen_q": max_seqlen_q, "scale": scale, "return_lse": return_lse}
    properties = get_device_properties(q_latent.get_device())
    capability = properties.major, properties.minor
    if runs_sm100_kernels(capability):
        # Autotuning allocates and captures graphs on the current device.
        with torch.cuda.device(q_latent.device):
            return cute.paged_mla_decode(
                *args, **options, max_seqlen_k=max_seqlen_k, autotune=autotune, batch_invariant=batch_invariant
            )
    if capability in fa3.SUPPORTED_CAPABILITIES:
        # Even with one split, FA3 can switch causal and paged-TMA paths with max_seqlen_q.
        if batch_invariant:
            raise ValueError(
                "paged_mla_decode with batch_invariant=True requires FlashAttention-4, not FlashAttention-3."
            )
        return fa3.paged_mla_decode(*args, **options)
    raise ValueError(
        "The fused paged_mla_decode requires SM90 (FlashAttention-3) or "
        f"{SM100_KERNELS_REQUIREMENT} (FlashAttention-4), got SM{capability[0]}{capability[1]}."
    )


torch.library.impl(
    "attn_gym::paged_mla_decode",
    "CUDA",
    lambda *args: decode(*args, return_lse=False)[0],
)
torch.library.impl(
    "attn_gym::paged_mla_decode_with_lse",
    "CUDA",
    lambda *args: decode(*args, return_lse=True),
)


@torch.library.register_fake("attn_gym::paged_mla_decode")
def _decode_fake(
    q_latent: Tensor,
    q_rope: Tensor,
    latent_cache: Tensor,
    rope_cache: Tensor,
    block_table: Tensor,
    cu_seqlens_q: Tensor,
    seqused_k: Tensor,
    max_seqlen_q: int,
    max_seqlen_k: int | None,
    scale: float,
    autotune: bool,
    batch_invariant: bool = False,
) -> Tensor:
    check_inputs(
        q_latent,
        q_rope,
        latent_cache,
        rope_cache,
        block_table,
        cu_seqlens_q,
        seqused_k,
        max_seqlen_q,
        max_seqlen_k,
        scale,
    )
    # Both backends return contiguous outputs regardless of query strides.
    return q_latent.new_empty(q_latent.shape)


@torch.library.register_fake("attn_gym::paged_mla_decode_with_lse")
def _decode_with_lse_fake(q_latent: Tensor, *args: object) -> tuple[Tensor, Tensor]:
    return _decode_fake(q_latent, *args), q_latent.new_empty(q_latent.shape[:2], dtype=torch.float32)


decode_op = torch.ops.attn_gym.paged_mla_decode.default
decode_with_lse_op = torch.ops.attn_gym.paged_mla_decode_with_lse.default
