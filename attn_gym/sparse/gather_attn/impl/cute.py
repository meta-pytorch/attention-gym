"""CuTe DSL (SM100 family) backend for gather attention.

Launches FlashAttention-4 sparse MLA kernels behind the backend-neutral opaque
operators. The caller owns the tensor autograd tape; FA4 owns kernel compilation,
workspace allocation, and backward orchestration.

Constraints
-----------
- latent width = 512 with independent RoPE width 0 or 64, 1 <= nheads <= 128, one KV
  head that is also the values (fewer than 128 heads are zero-padded to FA4's 64/128-head
  tiles in-kernel via TMA out-of-bounds)
- dtype = bfloat16, SM100 family (compute capability 10.0, 10.3, or 10.7)
- Requires FA4 4.0.0b32+ for sparse MLA attention sinks and, with fewer than 128
  heads, sparse-MLA head padding; 4.0.0b33+ to recompute probabilities in backward
  for any head count
"""

from __future__ import annotations

import importlib
import inspect
import warnings
from functools import cache

import torch

from attn_gym._backends.arch import SM100_KERNELS_REQUIREMENT, runs_sm100_kernels

from .ops import _output_buffer

# ---------------------------------------------------------------------------
# Validation
# ---------------------------------------------------------------------------

# FA4's sparse MLA kernels fix the latent (value) width and the key-only RoPE width.
VALUE_DIM = 512
ROPE_DIMS = (0, 64)


def _metadata_violation(
    query: torch.Tensor,
    share_kv: bool,
    query_rope: torch.Tensor | None,
    *,
    report_heads: bool = False,
) -> Exception | None:
    if query.dtype != torch.bfloat16:
        return TypeError("CuTe backend requires bfloat16.")
    if not share_kv:
        return ValueError("CuTe backend requires one KV head that is also the values.")
    if query.shape[-1] != VALUE_DIM or (query_rope is not None and query_rope.shape[-1] not in ROPE_DIMS):
        return ValueError("CuTe backend requires latent width 512 and RoPE width 0 or 64.")
    if not 0 < query.shape[1] <= 128:
        # Routing runs under tracing, where formatting a symbolic head count would specialize
        # the compiled Triton fallback; only the launch, with concrete shapes, reports it.
        got = f", got {query.shape[1]}" if report_heads else ""
        return ValueError(f"CuTe backend requires at most 128 query heads{got}.")
    return None


def _has_sparse_mla_head_padding() -> bool:
    """Detect FA4's arbitrary-head sparse MLA kernels; older FA4 requires H=128.

    The tile helper arrived in ``pack_gqa`` and later moved to ``config``.
    """
    for module in ("flash_attn.cute.config", "flash_attn.cute.pack_gqa"):
        try:
            if hasattr(importlib.import_module(module), "sparse_mla_qhead_tile"):
                return True
        except ImportError:
            continue
    return False


@cache
def _fa4_available(with_sink: bool, *, padded_heads: bool = False) -> bool:
    """Probe the optional dependency once, only after tensor metadata qualifies."""
    try:
        from flash_attn.cute.interface import flash_attn_func  # noqa: F401

        if padded_heads and not _has_sparse_mla_head_padding():
            return False

        if with_sink:
            from flash_attn.cute.flash_fwd_mla_sm100 import FlashAttentionMLAForwardSm100

            return "learnable_sink" in inspect.signature(FlashAttentionMLAForwardSm100.__call__).parameters
    except ImportError:
        return False
    return True


@torch.compiler.assume_constant_result
def _environment_supported(device: torch.device, with_sink: bool, padded_heads: bool) -> bool:
    """Device and installed FA4 capabilities are stable for the lifetime of a compiled graph.

    Do not pass tensors or hide model sizes/determinism here: the caller guards those.
    """
    if not runs_sm100_kernels(torch.cuda.get_device_capability(device)):
        return False
    return _fa4_available(with_sink, padded_heads=padded_heads)


def is_supported(query, attention_sink, share_kv, query_rope) -> bool:
    """Guard tensor metadata; inspect optional FA4 features without tracing its launcher."""
    if query.device.type != "cuda" or _metadata_violation(query, share_kv, query_rope) is not None:
        return False
    # FA4 requires a unit leading stride. Its contiguous repair skips singleton views,
    # which PyTorch considers contiguous even when their stride is not one.
    if attention_sink is not None and attention_sink.numel() == 1 and attention_sink.stride(0) != 1:
        return False
    # An explicit branch guards symbolic head counts and passes a concrete bool to the probe.
    padded_heads = False if query.shape[1] == 128 else True  # noqa: SIM211
    return _environment_supported(query.device, attention_sink is not None, padded_heads)


def _check_backward_mode() -> None:
    if torch.are_deterministic_algorithms_enabled():
        message = (
            "CuTe gather attention does not support deterministic backward; "
            "use kernel_options={'backend': 'triton'} for the forward call."
        )
        if torch.is_deterministic_algorithms_warn_only_enabled():
            warnings.warn(message, stacklevel=2)
        else:
            raise RuntimeError(message)


def _sparse_mla_operands(query, kv, query_rope, kv_rope):
    # The exact same latent KV operand contributes both score and value gradients.
    return {"qv": query, "v": kv, "q": query_rope, "k": kv_rope}


def _sequence_major(tensor, packed):
    if tensor is None:
        return None
    native = tensor.permute(0, 2, 1, 3)
    return native.squeeze(0) if packed else native


def _prepare_inputs(
    query: torch.Tensor,
    local_kv: torch.Tensor | None,
    sparse_kv: torch.Tensor,
    kv_indices: torch.Tensor,
    cu_seqlens: torch.Tensor | None,
    cu_seqlens_k: torch.Tensor | None,
    sliding_window_size: int,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor | None, torch.Tensor | None]:
    from .indices import build_gather_indices
    from .packed_kv import launch_pack_kv

    indices = build_gather_indices(
        kv_indices,
        cu_seqlens,
        cu_seqlens_k,
        sliding_window_size,
        sparse_kv.shape[2],
        has_local=local_kv is not None,
    )
    if local_kv is None:
        if cu_seqlens is None:
            return (
                _sequence_major(query, False),
                _sequence_major(sparse_kv, False),
                indices,
                None,
                None,
            )
        # Tiny metadata copies append an isolated inactive-capacity document, not KV copies.
        cu_q = torch.cat((cu_seqlens, cu_seqlens.new_full((1,), query.shape[2])))
        cu_kv = torch.cat((cu_seqlens_k, cu_seqlens_k.new_full((1,), sparse_kv.shape[2])))
        return (
            _sequence_major(query, True),
            _sequence_major(sparse_kv, True),
            indices[0],
            cu_q,
            cu_kv,
        )
    if cu_seqlens is None:
        kv = torch.cat([local_kv, sparse_kv], dim=2).permute(0, 2, 1, 3)
        return query.permute(0, 2, 1, 3), kv, indices, None, None
    kv, cu_q, cu_kv = launch_pack_kv(local_kv, sparse_kv, cu_seqlens, cu_seqlens_k)
    return query.squeeze(0).transpose(0, 1), kv, indices[0], cu_q, cu_kv


def _launch_forward(
    query: torch.Tensor,
    local_kv: torch.Tensor | None,
    sparse_kv: torch.Tensor,
    kv_indices: torch.Tensor,
    attention_sink: torch.Tensor | None,
    cu_seqlens: torch.Tensor | None,
    cu_seqlens_k: torch.Tensor | None,
    sliding_window_size: int,
    share_kv: bool,
    scale: float,
    needs_backward: bool,
    bwd_recompute_p: bool,
    *,
    query_rope: torch.Tensor | None = None,
    sparse_rope: torch.Tensor | None = None,
    local_rope: torch.Tensor | None = None,
) -> tuple[torch.Tensor, torch.Tensor, tuple[torch.Tensor | None, ...]]:
    if query.device.type != "cuda":
        raise ValueError("CuTe backend requires CUDA tensors.")
    if not runs_sm100_kernels(torch.cuda.get_device_capability(query.device)):
        raise ValueError(f"CuTe backend requires {SM100_KERNELS_REQUIREMENT}.")
    if (violation := _metadata_violation(query, share_kv, query_rope, report_heads=True)) is not None:
        raise violation
    from flash_attn.cute.interface import _flash_attn_fwd

    q, kv, indices, cu_q, cu_kv = _prepare_inputs(
        query, local_kv, sparse_kv, kv_indices, cu_seqlens, cu_seqlens_k, sliding_window_size
    )
    # FA4 decides which tape to allocate from requires_grad, not grad mode. AOT can
    # supply detached inputs to this opaque launcher; mark a private view explicitly.
    q_rope = _sequence_major(query_rope, cu_seqlens is not None)
    kv_rope = None
    if query_rope is not None:
        if local_kv is None:
            kv_rope = _sequence_major(sparse_rope, cu_seqlens is not None)
        elif cu_seqlens is None:
            kv_rope = torch.cat((local_rope, sparse_rope), dim=2).permute(0, 2, 1, 3)
        else:
            from .packed_kv import launch_pack_kv

            kv_rope, _, _ = launch_pack_kv(local_rope, sparse_rope, cu_seqlens, cu_seqlens_k, build_cu_seqlens=False)
    operands = _sparse_mla_operands(q, kv, q_rope, kv_rope)
    operands = {name: None if tensor is None else tensor.detach() for name, tensor in operands.items()}
    operands["qv"].requires_grad_(needs_backward)
    out, lse, p, row_max, o_lo = _flash_attn_fwd(
        **operands,
        cu_seqlens_q=cu_q,
        cu_seqlens_k=cu_kv,
        gather_kv_indices=indices,
        softmax_scale=scale,
        learnable_sink=None if attention_sink is None else attention_sink.detach(),
        causal=False,
        pack_gqa=True,
        return_lse=True,
        gather_bwd_recompute_p=bwd_recompute_p,
    )
    if cu_seqlens is not None:
        out, lse = out.unsqueeze(0), lse.unsqueeze(0)
    return (
        # Preserve FA4's sequence-major storage without making the custom Function
        # return a view. The fake advertises the same strides.
        out.permute(0, 2, 1, 3).detach(),
        lse.permute(0, 2, 1).contiguous(),
        (
            None if local_kv is None else kv,
            indices,
            cu_q,
            cu_kv,
            p,
            row_max,
            o_lo,
            None if local_kv is None else kv_rope,
        ),
    )


def _launch_backward(
    query: torch.Tensor,
    local_kv: torch.Tensor | None,
    sparse_kv: torch.Tensor,
    attention_sink: torch.Tensor | None,
    cu_seqlens: torch.Tensor | None,
    cu_seqlens_k: torch.Tensor | None,
    output: torch.Tensor,
    lse: torch.Tensor,
    grad_output: torch.Tensor,
    state: tuple[torch.Tensor | None, ...],
    scale: float,
    bwd_recompute_p: bool,
    *,
    query_rope: torch.Tensor | None = None,
    sparse_rope: torch.Tensor | None = None,
    local_rope: torch.Tensor | None = None,
) -> tuple[
    torch.Tensor,
    torch.Tensor,
    torch.Tensor | None,
    torch.Tensor | None,
    torch.Tensor | None,
    torch.Tensor | None,
    torch.Tensor | None,
]:
    if local_kv is None and sparse_kv.shape[2] == 0:
        # FA4 forward returns no probability or residual state for an empty pool.
        return (
            _output_buffer(query, "cute").zero_(),
            sparse_kv.new_zeros(sparse_kv.shape),
            None,
            None if query_rope is None else _output_buffer(query_rope, "cute").zero_(),
            None if sparse_rope is None else sparse_rope.new_zeros(sparse_rope.shape),
            None,
            None if attention_sink is None else attention_sink.new_zeros(attention_sink.shape),
        )
    _check_backward_mode()
    from flash_attn.cute.interface import _flash_attn_bwd_sparse_mla

    from .packed_kv import launch_unpack_kv

    kv, indices, cu_q, cu_kv, p, row_max, o_lo, kv_rope = state
    packed = cu_seqlens is not None
    if local_kv is None:
        kv = _sequence_major(sparse_kv, packed)
        kv_rope = _sequence_major(sparse_rope, packed)
    q = _sequence_major(query, packed)
    out = _sequence_major(output, packed)
    dout = _sequence_major(grad_output, packed)
    native_lse = lse.permute(0, 2, 1)
    if packed:
        native_lse = native_lse.squeeze(0)
    # Allocate query gradients sequence-major (matching forward output) so FA4's
    # dQdQv TMA stores write contiguous head tiles instead of striding across S.
    grad_query = _output_buffer(query, "cute")
    grad_query_rope = None if query_rope is None else _output_buffer(query_rope, "cute")
    _, dk, dv, _, dsink = _flash_attn_bwd_sparse_mla(
        **_sparse_mla_operands(q, kv, _sequence_major(query_rope, packed), kv_rope),
        out=out,
        dout=dout,
        lse=native_lse,
        p=p,
        row_max=row_max,
        o_lo=o_lo,
        gather_kv_indices=indices,
        learnable_sink=attention_sink,
        softmax_scale=scale,
        cu_seqlens_q=cu_q,
        cu_seqlens_k=cu_kv,
        recompute_p=bwd_recompute_p,
        dqv=_sequence_major(grad_query, packed),
        dq=_sequence_major(grad_query_rope, packed),
    )

    # FA4 may return FP32 scatter accumulators. The public autograd wrapper normally
    # casts these to each leaf's dtype; our opaque backward must do that explicitly.
    def split_grad(grad, local, sparse):
        if grad is None:
            return (
                None if local is None else local.new_zeros(local.shape),
                None if sparse is None else sparse.new_zeros(sparse.shape),
            )
        if local is None:
            # With one KV head, dense (B, S, 1, D) and varlen (S, 1, D) share contiguous
            # layout with (B, 1, S, D); cast once directly without a second copy.
            casted = grad.to(sparse.dtype, memory_format=torch.contiguous_format)
            return None, casted.reshape(sparse.shape)
        if cu_seqlens is None:
            # Slice before casting so we avoid allocating/converting a combined bf16 buffer.
            local_len = local.shape[2]
            grad_local = grad[:, :local_len].to(local.dtype, copy=True, memory_format=torch.contiguous_format)
            grad_sparse = grad[:, local_len:].to(sparse.dtype, copy=True, memory_format=torch.contiguous_format)
            return grad_local.reshape(local.shape), grad_sparse.reshape(sparse.shape)
        return launch_unpack_kv(grad, local.shape, sparse.shape, cu_seqlens, cu_seqlens_k, dtype=sparse.dtype)

    grad_local, grad_sparse = split_grad(dv, local_kv, sparse_kv)
    grad_local_rope, grad_sparse_rope = split_grad(dk, local_rope, sparse_rope)
    if dsink is not None:
        dsink = dsink.to(attention_sink.dtype).contiguous()
    return (
        grad_query,
        grad_sparse,
        grad_local,
        grad_query_rope,
        grad_sparse_rope,
        grad_local_rope,
        dsink,
    )
