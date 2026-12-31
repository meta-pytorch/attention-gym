"""Native warpdrive CuTe DSL (SM100 family) backend for gather attention.

Launches Attention Gym's native warpdrive sparse MLA kernels behind the
backend-neutral opaque operators. The caller owns the tensor autograd tape;
warpdrive owns kernel compilation, workspace allocation, and backward
orchestration (both non-deterministic and bitwise-deterministic).

Constraints
-----------
- latent width = 512 with independent RoPE width 0 or 64, 1 <= nheads <= 128,
  one KV head that is also the values (fewer than 128 heads are zero-padded in
  the 2-CTA kernel via TMA out-of-bounds)
- dtype = bfloat16, SM100 family (compute capability 10.0, 10.3, or 10.7)
"""

from __future__ import annotations

from functools import cache

import torch

from attn_gym._backends.arch import SM100_KERNELS_REQUIREMENT, device_runs_sm100_kernels
from attn_gym._backends.cute.utils import normalize_tma_tensor, untracked

# ---------------------------------------------------------------------------
# Validation
# ---------------------------------------------------------------------------
from attn_gym.sparse._warpdrive_routing import MLA_MAX_HEADS
from attn_gym.sparse._warpdrive_routing import MLA_ROPE_DIMS as ROPE_DIMS
from attn_gym.sparse._warpdrive_routing import MLA_VALUE_DIM as VALUE_DIM


@cache
def _gather4_available() -> bool:
    if not _cutedsl_available():
        return False
    from .warpdrive_mla_fwd_gather4 import GATHER4_AVAILABLE

    return GATHER4_AVAILABLE


def _can_delay_rescale(
    query: torch.Tensor,
    local_kv: torch.Tensor | None,
    sparse_kv: torch.Tensor,
    cu_seqlens: torch.Tensor | None,
) -> bool:
    """Pure-metadata eligibility check for CuTe MLA delayed rescaling (fake-tensor safe)."""
    if 1 <= query.shape[1] <= 64:
        return True
    if not (65 <= query.shape[1] <= 128) or not _gather4_available():
        return False
    kv_tokens = sparse_kv.shape[2] + (0 if local_kv is None else query.shape[2])
    kv_rows = kv_tokens if cu_seqlens is not None else query.shape[0] * kv_tokens
    if kv_rows > 2**31 - 1:
        return False
    return not (
        local_kv is None
        and cu_seqlens is None
        and sparse_kv.shape[0] > 1
        and sparse_kv.stride(0) != sparse_kv.shape[2] * sparse_kv.stride(2)
    )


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
    if not 0 < query.shape[1] <= MLA_MAX_HEADS:
        # Routing runs under tracing, where formatting a symbolic head count would specialize
        # the compiled Triton fallback; only the launch, with concrete shapes, reports it.
        got = f", got {query.shape[1]}" if report_heads else ""
        return ValueError(f"CuTe backend requires at most 128 query heads{got}.")
    return None


@cache
def _cutedsl_available() -> bool:
    """Probe CuTeDSL once, only after tensor metadata qualifies."""
    try:
        import cutlass.cute  # noqa: F401
    except ImportError:
        return False
    return True


def _environment_supported(device: torch.device) -> bool:
    """Device and installed CuTeDSL capabilities are stable for the lifetime of a compiled graph.

    Do not pass tensors or hide model sizes/determinism here: the caller guards those.
    """
    if not device_runs_sm100_kernels(device):
        return False
    return _cutedsl_available()


# What torch.compiler.assume_constant_result sets. Calling it here would load torch._dynamo during
# ``import attn_gym``.
_environment_supported._dynamo_marked_constant = True


def is_supported(query, attention_sink, share_kv, query_rope) -> bool:
    """Guard tensor metadata; inspect CuTeDSL availability without tracing its launcher."""
    if query.device.type != "cuda" or _metadata_violation(query, share_kv, query_rope) is not None:
        return False
    return _environment_supported(query.device)


@cache
def _fwd_launcher():
    """Import warpdrive sparse MLA forward once, on the first launch."""
    from . import warpdrive_mla_fwd

    return warpdrive_mla_fwd


@cache
def _bwd_launcher():
    """Import warpdrive sparse MLA backward once, on the first backward launch."""
    from . import warpdrive_mla_bwd

    return warpdrive_mla_bwd


@cache
def _window_launchers():
    """Import Triton index and packed-KV helpers once, only for windowed calls."""
    from . import indices, packed_kv

    return indices, packed_kv


def _sequence_major(tensor: torch.Tensor | None, packed: bool) -> torch.Tensor | None:
    if tensor is None:
        return None
    native = tensor.permute(0, 2, 1, 3)
    return native.squeeze(0) if packed else native


def _ensure_mla_aligned(tensor: torch.Tensor | None) -> torch.Tensor | None:
    """Keep zero-copy aligned views; clone any layout violating the 16-byte TMA contract."""
    return None if tensor is None else normalize_tma_tensor(tensor)


def _raw_indices(kv_indices: torch.Tensor, packed: bool) -> torch.Tensor:
    """Normalize caller indices for direct CuTe MLA consumption."""
    indices = _fwd_launcher()._ensure_unit_inner_stride(kv_indices)
    return indices[0] if packed else indices


def _prepare_inputs(
    query: torch.Tensor,
    local_kv: torch.Tensor | None,
    sparse_kv: torch.Tensor,
    kv_indices: torch.Tensor,
    cu_seqlens: torch.Tensor | None,
    cu_seqlens_k: torch.Tensor | None,
    sliding_window_size: int,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor | None, torch.Tensor | None]:
    sliding_window_size = min(sliding_window_size, query.shape[2])
    if local_kv is None and sliding_window_size == 0:
        if max(query.shape[2], sparse_kv.shape[2]) >= 2**31:
            raise ValueError("Query and combined KV capacity must fit in int32 CuTe MLA lengths.")
        packed = cu_seqlens is not None
        return (
            _sequence_major(query, packed),
            _sequence_major(sparse_kv, packed),
            _raw_indices(kv_indices, packed),
            None if not packed else cu_seqlens.contiguous(),
            None if not packed else cu_seqlens_k.contiguous(),
        )
    index_kernels, packed_kv = _window_launchers()
    indices = index_kernels.build_gather_indices(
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
            indices.select(0, 0),
            cu_q,
            cu_kv,
        )
    if cu_seqlens is None:
        kv = torch.cat([local_kv, sparse_kv], dim=2).permute(0, 2, 1, 3)
        return query.permute(0, 2, 1, 3), kv, indices, None, None
    kv, cu_q, cu_kv = packed_kv.launch_pack_kv(local_kv, sparse_kv, cu_seqlens, cu_seqlens_k)
    return query.squeeze(0).transpose(0, 1), kv, indices.select(0, 0), cu_q, cu_kv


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
    rescale_threshold: float | None = None,
    query_rope: torch.Tensor | None = None,
    sparse_rope: torch.Tensor | None = None,
    local_rope: torch.Tensor | None = None,
) -> tuple[torch.Tensor, torch.Tensor, tuple[torch.Tensor | None, ...]]:
    if not device_runs_sm100_kernels(query.device):
        raise ValueError(f"CuTe backend requires {SM100_KERNELS_REQUIREMENT}.")
    if (violation := _metadata_violation(query, share_kv, query_rope, report_heads=True)) is not None:
        raise violation
    warpdrive_mla_fwd = _fwd_launcher()
    no_window = local_kv is None and sliding_window_size == 0
    q, kv, indices, cu_q, cu_kv = _prepare_inputs(
        query, local_kv, sparse_kv, kv_indices, cu_seqlens, cu_seqlens_k, sliding_window_size
    )
    q_rope = _sequence_major(query_rope, cu_seqlens is not None)
    kv_rope = None
    if query_rope is not None:
        if local_kv is None:
            kv_rope = _sequence_major(sparse_rope, cu_seqlens is not None)
        elif cu_seqlens is None:
            kv_rope = torch.cat((local_rope, sparse_rope), dim=2).permute(0, 2, 1, 3)
        else:
            _, packed_kv = _window_launchers()
            kv_rope, _, _ = packed_kv.launch_pack_kv(
                local_rope, sparse_rope, cu_seqlens, cu_seqlens_k, write_offsets=False
            )

    if local_kv is None and sparse_kv.shape[2] == 0:
        batch, heads, tokens, dim = query.shape
        out = query.new_zeros((batch, tokens, heads, dim)).permute(0, 2, 1, 3).detach()
        lse = query.new_empty((batch, tokens, heads), dtype=torch.float32).permute(0, 2, 1).detach()
        if attention_sink is None:
            lse.fill_(float("-inf"))
        else:
            lse.copy_(untracked(attention_sink)[None, :, None])
        return (
            out,
            lse,
            (
                None,
                None if no_window else indices,
                None if no_window else cu_q,
                None if no_window else cu_kv,
                None,
                None,
                None,
                None,
                None,
                None,
            ),
        )

    q_in = _ensure_mla_aligned(untracked(q))
    kv_in = _ensure_mla_aligned(untracked(kv))
    q_rope_in = _ensure_mla_aligned(untracked(q_rope))
    kv_rope_in = _ensure_mla_aligned(untracked(kv_rope))
    sink_in = None if attention_sink is None else untracked(attention_sink).contiguous()
    if not needs_backward and rescale_threshold is not None and rescale_threshold > 0.0 and query.shape[1] > 64:
        from .warpdrive_mla_fwd_gather4 import supports_gather4_mla_fwd

        if not (
            65 <= query.shape[1] <= 128
            and supports_gather4_mla_fwd(kv_in, kv_rope_in, indices, varlen=cu_seqlens is not None)
        ):
            raise ValueError(
                "gather_attn runs on the 'cute' backend here, which cannot honor "
                f"kernel_options['rescale_threshold']={rescale_threshold!r} (delayed rescaling requires "
                "1 <= H <= 64 or eligible gather4 inference for 65 <= H <= 128). Omit it, or pass 0.0"
            )
    effective_rescale = 0.0 if needs_backward else (6.0 if rescale_threshold is None else rescale_threshold)
    bwd_max = bwd_inv_sum = None
    if needs_backward:
        stats_shape = q_in.shape[:-1]
        bwd_max = q_in.new_empty(stats_shape, dtype=torch.float32)
        bwd_inv_sum = q_in.new_empty(stats_shape, dtype=torch.float32)
    out, lse, p, row_max, o_lo = warpdrive_mla_fwd.sparse_mla_fwd(
        q_in,
        kv_in,
        indices,
        q_rope=q_rope_in,
        k_rope=kv_rope_in,
        softmax_scale=scale,
        causal=False,
        attention_sink=sink_in,
        cu_seqlens_q=cu_q,
        cu_seqlens_k=cu_kv,
        bwd_recompute_p=True if not needs_backward else bwd_recompute_p,
        rescale_threshold=effective_rescale,
        save_o_lo=needs_backward,
        bwd_max=bwd_max,
        bwd_inv_sum=bwd_inv_sum,
    )
    if cu_seqlens is not None:
        out, lse = out.unsqueeze(0), lse.unsqueeze(0)
    return (
        # Preserve sequence-major storage without making the custom Function
        # return a view. The fake advertises the same strides.
        out.permute(0, 2, 1, 3).detach(),
        lse.permute(0, 2, 1).detach(),
        (
            None if local_kv is None else kv,
            None if no_window else indices,
            None if no_window else cu_q,
            None if no_window else cu_kv,
            p,
            row_max,
            o_lo,
            None if local_kv is None else kv_rope,
            bwd_max,
            bwd_inv_sum,
        ),
    )


def _launch_backward(
    query: torch.Tensor,
    local_kv: torch.Tensor | None,
    sparse_kv: torch.Tensor,
    kv_indices: torch.Tensor,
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
        return tuple(
            None if tensor is None else tensor.new_zeros(tensor.shape)
            for tensor in (
                query,
                sparse_kv,
                local_kv,
                query_rope,
                sparse_rope,
                local_rope,
                attention_sink,
            )
        )
    warpdrive_mla_bwd = _bwd_launcher()
    kv, indices, cu_q, cu_kv, p, row_max, o_lo, kv_rope, bwd_max, bwd_inv_sum = state
    if local_kv is None:
        packed = cu_seqlens is not None
        kv = _sequence_major(sparse_kv, packed)
        kv_rope = _sequence_major(sparse_rope, packed)
        if indices is None:
            indices = _raw_indices(kv_indices, packed)
            cu_q = None if not packed else cu_seqlens.contiguous()
            cu_kv = None if not packed else cu_seqlens_k.contiguous()
    q = _sequence_major(query, cu_seqlens is not None)
    out = _sequence_major(output, cu_seqlens is not None)
    dout = _sequence_major(grad_output, cu_seqlens is not None)
    native_lse = lse.permute(0, 2, 1)
    if cu_seqlens is not None:
        native_lse = native_lse.squeeze(0)

    # Preallocate contiguous sequence-major storage for dQv and dQ so the backward
    # kernel writes directly into the returned gradient view without an extra copy.
    batch, heads, tokens, dim = query.shape
    grad_query = query.new_empty((batch, tokens, heads, dim)).permute(0, 2, 1, 3).detach()
    native_grad_query = _sequence_major(grad_query, cu_seqlens is not None)
    grad_query_rope = None
    native_grad_query_rope = None
    if query_rope is not None:
        rope_dim = query_rope.shape[-1]
        grad_query_rope = query_rope.new_empty((batch, tokens, heads, rope_dim)).permute(0, 2, 1, 3).detach()
        native_grad_query_rope = _sequence_major(grad_query_rope, cu_seqlens is not None)

    _, dk, dv, _, dsink = warpdrive_mla_bwd.sparse_mla_bwd(
        dout=dout,
        out=out,
        qv=q,
        v=kv,
        lse=native_lse,
        gather_kv_indices=indices,
        q=_sequence_major(query_rope, cu_seqlens is not None),
        k=kv_rope,
        p=p,
        row_max=row_max,
        o_lo=o_lo,
        bwd_max=bwd_max,
        bwd_inv_sum=bwd_inv_sum,
        softmax_scale=scale,
        causal=False,
        cu_seqlens_q=cu_q,
        cu_seqlens_k=cu_kv,
        live_cu_seqlens_q=cu_seqlens,
        attention_sink=attention_sink,
        recompute_p=bwd_recompute_p,
        deterministic=torch.are_deterministic_algorithms_enabled(),
        dqv=native_grad_query,
        dq=native_grad_query_rope,
    )

    def split_grad(grad, local, sparse):
        if grad is None:
            return (
                None if local is None else local.new_zeros(local.shape),
                None if sparse is None else sparse.new_zeros(sparse.shape),
            )
        if local is None:
            native = grad.unsqueeze(0) if cu_seqlens is not None else grad
            return None, native.permute(0, 2, 1, 3).to(
                dtype=sparse.dtype, memory_format=torch.contiguous_format, copy=True
            )
        if cu_seqlens is None:
            grad = grad.permute(0, 2, 1, 3)
            return (
                grad.narrow(2, 0, local.shape[2]).to(
                    dtype=sparse.dtype, memory_format=torch.contiguous_format, copy=True
                ),
                grad.narrow(2, local.shape[2], sparse.shape[2]).to(
                    dtype=sparse.dtype, memory_format=torch.contiguous_format, copy=True
                ),
            )
        _, packed_kv = _window_launchers()
        return packed_kv.launch_unpack_kv(
            grad, local.shape, sparse.shape, cu_seqlens, cu_seqlens_k, out_dtype=sparse.dtype
        )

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
