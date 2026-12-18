from __future__ import annotations

from dataclasses import dataclass
from typing import overload

import torch
from torch import Tensor

from attn_gym._backends.autotune import should_autotune
from attn_gym._cu_seqlens import validate_paged_metadata
from attn_gym.types import (
    BATCH_INVARIANT_OPTION_SPEC,
    AuxRequest,
    BatchInvariantOptions,
    Impl,
    KernelOptionSpec,
    TuningOptions,
    resolve_impl,
    validate_kernel_options,
)

from . import ops  # noqa: F401  # registers the attn_gym::paged_mla_decode ops
from .impl import reference


class PagedMLADecodeKernelOptions(TuningOptions, BatchInvariantOptions, total=False):
    """Paged MLA decode defaults to no tuning. Batch invariance overrides tuning on FA4."""


KERNEL_OPTION_SPEC: KernelOptionSpec = {**BATCH_INVARIANT_OPTION_SPEC, "autotune": (bool, False)}


@dataclass(frozen=True, slots=True)
class PagedMLADecodeAux:
    """Auxiliary outputs returned by paged_mla_decode when requested.

    Attributes:
        lse: Natural-log log-sum-exp of the scaled logits, float32 ``[tokens, heads]``,
            or None if not requested.
    """

    lse: Tensor | None = None


def _validate_inputs(
    q_latent: Tensor,
    q_rope: Tensor,
    latent_cache: Tensor,
    rope_cache: Tensor,
    block_table: Tensor,
    cu_seqlens_q: Tensor,
    seqused_k: Tensor,
    max_seqlen_q: int,
    max_seqlen_k: int | None,
) -> None:
    """Validate tensor metadata without reading values."""
    if type(max_seqlen_q) is not int or max_seqlen_q < 1:
        raise ValueError(f"max_seqlen_q must be a positive Python int, got {max_seqlen_q!r}.")
    if max_seqlen_k is not None and (type(max_seqlen_k) is not int or max_seqlen_k < 1):
        raise ValueError(f"max_seqlen_k must be None or a positive Python int, got {max_seqlen_k!r}.")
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


@overload
def paged_mla_decode(
    q_latent: Tensor,
    q_rope: Tensor,
    latent_cache: Tensor,
    rope_cache: Tensor,
    block_table: Tensor,
    cu_seqlens_q: Tensor,
    seqused_k: Tensor,
    *,
    max_seqlen_q: int,
    max_seqlen_k: int | None = None,
    scale: float,
    impl: Impl | str = Impl.FUSED,
    kernel_options: PagedMLADecodeKernelOptions | None = None,
    return_aux: None = ...,
) -> Tensor: ...


@overload
def paged_mla_decode(
    q_latent: Tensor,
    q_rope: Tensor,
    latent_cache: Tensor,
    rope_cache: Tensor,
    block_table: Tensor,
    cu_seqlens_q: Tensor,
    seqused_k: Tensor,
    *,
    max_seqlen_q: int,
    max_seqlen_k: int | None = None,
    scale: float,
    impl: Impl | str = Impl.FUSED,
    kernel_options: PagedMLADecodeKernelOptions | None = None,
    return_aux: AuxRequest,
) -> tuple[Tensor, PagedMLADecodeAux]: ...


def paged_mla_decode(
    q_latent: Tensor,
    q_rope: Tensor,
    latent_cache: Tensor,
    rope_cache: Tensor,
    block_table: Tensor,
    cu_seqlens_q: Tensor,
    seqused_k: Tensor,
    *,
    max_seqlen_q: int,
    max_seqlen_k: int | None = None,
    scale: float,
    impl: Impl | str = Impl.FUSED,
    kernel_options: PagedMLADecodeKernelOptions | None = None,
    return_aux: AuxRequest | None = None,
) -> Tensor | tuple[Tensor, PagedMLADecodeAux]:
    """Attend packed queries to a paged, compressed MLA cache without expanding it.

    This is the absorbed ("latent space") form of multi-head latent attention used for
    decode. The cache stores one latent row and one shared rope key per token, for all
    heads. Each head attends with

        softmax(scale * (q_latent @ latent^T + q_rope @ rope^T)) @ latent,

    so the latent rows act as both keys and values. ``q_latent`` is the per-head nope query
    already multiplied by that head's key up-projection, and the returned output is still
    in latent space: the caller applies the value up-projection.

    Forward-only: inputs must not require grad, and the output carries no autograd history.

    The queries of each sequence are its last tokens: query ``i`` of a sequence with ``n``
    queries and ``k`` cached keys attends to keys ``0 .. k - n + i``. Multi-token rows
    (speculative decoding, short prefills) use the same rule.

    Args:
        q_latent: Absorbed nope queries ``[tokens, heads, latent_dim]``.
        q_rope: Rope queries ``[tokens, heads, rope_dim]``.
        latent_cache: Paged latent rows ``[num_blocks, block_size, latent_dim]``.
        rope_cache: Paged shared rope keys ``[num_blocks, block_size, rope_dim]``.
            Both caches may be strided views of one ``[..., latent_dim + rope_dim]`` cache;
            only their last dimension must be contiguous, so neither is copied.
        block_table: int32 ``[num_sequences, max_blocks_per_sequence]`` with a contiguous
            last dimension; row ``s`` lists the cache blocks of sequence ``s`` in order.
        cu_seqlens_q: Contiguous int32 ``[num_sequences + 1]`` packed query offsets.
        seqused_k: Contiguous int32 ``[num_sequences]`` cached key count per sequence,
            including the keys of the current queries.
        max_seqlen_q: Host-side upper bound on any sequence's query count.
        max_seqlen_k: Optional host-side upper bound on ``seqused_k``. Only autotuning
            reads it, to give short and long contexts separate winners; without it, every
            context uses the ``block_table`` capacity. A wrong value costs speed, not
            correctness.
        scale: Positive multiplier for the logits. There is no default: the right value
            is the model's ``1 / sqrt(qk_nope_head_dim + qk_rope_head_dim)`` (times any
            rope scaling correction), not ``1 / sqrt(latent_dim + rope_dim)``.
        impl: ``Impl.FUSED`` (default) runs FlashAttention's absorbed MLA kernel:
            FlashAttention-4 on SM100-family GPUs, FlashAttention-3 on SM90. Both support
            ``torch.compile``. ``Impl.REFERENCE`` runs eager PyTorch on CPU or CUDA.
        kernel_options: Both options default to ``False``. On FlashAttention-4,
            ``"batch_invariant": True`` pins the kernel and disables split-KV and tuning,
            even with ``"autotune": True``. With fixed inputs, page size, GPU model and
            software, a request's output and LSE bits are independent of batch size,
            position, neighbors and length bounds. Keep unused rows in the last cache
            page finite: a full-page load can multiply masked values by zero.
            FlashAttention-3 does not support this mode. The reference validates and
            ignores both options.

            Otherwise, ``"autotune": True`` benchmarks FlashAttention-4's MLA kernels and
            split counts on the first call of each workload bucket and launches the fastest;
            winners are cached in memory and on disk. Buckets
            are the head count, block size, and power-of-two buckets of ``max_seqlen_q``, the
            sequence count, and ``max_seqlen_k``. Run each bucket once before CUDA graph
            capture; an untuned bucket raises ``RuntimeError`` there. Tuning has no effect on
            SM90, with ``Impl.REFERENCE``, or for empty inputs; options are still validated.
        return_aux: If None (default), return only the output tensor. If an AuxRequest
            instance, return ``(output, PagedMLADecodeAux)`` with the requested outputs.

    Returns:
        If return_aux is None: the output, shaped like ``q_latent``. Otherwise a tuple of
        the output and ``PagedMLADecodeAux``. Rows past ``cu_seqlens_q[-1]`` are undefined.
    """
    selected_impl = resolve_impl(impl)
    options = validate_kernel_options(kernel_options, KERNEL_OPTION_SPEC, op_name="paged_mla_decode")
    _validate_inputs(
        q_latent,
        q_rope,
        latent_cache,
        rope_cache,
        block_table,
        cu_seqlens_q,
        seqused_k,
        max_seqlen_q,
        max_seqlen_k,
    )
    if not scale > 0:
        raise ValueError(f"scale must be greater than 0, got {scale}.")

    return_lse = return_aux is not None and return_aux.lse
    with torch.no_grad():
        if selected_impl is Impl.REFERENCE:
            out, lse = reference.paged_mla_decode(
                q_latent,
                q_rope,
                latent_cache,
                rope_cache,
                block_table,
                cu_seqlens_q,
                seqused_k,
                scale=scale,
            )
        else:
            if not q_latent.is_cuda:
                raise ValueError("The fused paged_mla_decode requires CUDA tensors.")
            args = (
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
                should_autotune(options["autotune"]),
                options["batch_invariant"],
            )
            if return_lse:
                out, lse = torch.ops.attn_gym.paged_mla_decode_with_lse.default(*args)
            else:
                out, lse = torch.ops.attn_gym.paged_mla_decode.default(*args), None

    if return_aux is None:
        return out

    return out, PagedMLADecodeAux(lse=lse if return_lse else None)
