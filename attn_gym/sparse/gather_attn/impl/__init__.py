"""Autograd integration for graph-specialized gather-attention backends."""

from itertools import repeat

import torch
from torch import Tensor

from .ops import _gather_attn_bwd_op, _gather_attn_fwd_op, check_inputs


class _GatherAttnFunction(torch.autograd.Function):
    @staticmethod
    def forward(
        ctx,
        query: Tensor,
        sparse_kv: Tensor,
        local_kv: Tensor | None,
        kv_indices: Tensor,
        attention_sink: Tensor | None,
        cu_seqlens: Tensor | None,
        cu_seqlens_k: Tensor | None,
        sliding_window_size: int,
        share_kv: bool,
        scale: float,
        backend: str,
        bwd_recompute_p: bool,
        query_rope: Tensor | None,
        sparse_rope: Tensor | None,
        local_rope: Tensor | None,
        sparse_v: Tensor | None,
        local_v: Tensor | None,
        autotune: bool,
        batch_invariant: bool,
        rescale_threshold: float | None = None,
    ) -> tuple[Tensor, Tensor]:
        if batch_invariant and not bwd_recompute_p and (sliding_window_size or kv_indices.shape[-1]):
            raise ValueError(
                f"gather_attn runs on the {backend!r} backend with batch_invariant=True here, which has no "
                "backward and cannot honor kernel_options['bwd_recompute_p']=False. Omit it"
            )
        output, lse, state = _gather_attn_fwd_op(
            query,
            sparse_kv,
            sparse_kv if local_kv is None and sliding_window_size else local_kv,
            kv_indices,
            attention_sink,
            cu_seqlens,
            cu_seqlens_k,
            sliding_window_size,
            share_kv,
            scale,
            not batch_invariant,  # Only supported backwards need a reverse query map.
            backend,
            bwd_recompute_p,
            query_rope,
            sparse_rope,
            local_rope,
            sparse_v,
            local_v,
            autotune=autotune,
            batch_invariant=batch_invariant,
            rescale_threshold=rescale_threshold,
        )
        ctx.save_for_backward(
            query,
            sparse_kv,
            local_kv,
            kv_indices,
            attention_sink,
            cu_seqlens,
            cu_seqlens_k,
            output,
            lse,
            query_rope,
            sparse_rope,
            local_rope,
            sparse_v,
            local_v,
            *state,
        )
        ctx.options = (sliding_window_size, share_kv, scale, backend, bwd_recompute_p)
        ctx.autotune = autotune
        ctx.batch_invariant = batch_invariant
        ctx.mark_non_differentiable(lse)
        return output, lse

    @staticmethod
    @torch.autograd.function.once_differentiable
    def backward(ctx, grad_output: Tensor, grad_lse: Tensor):
        (
            query,
            sparse_kv,
            local_kv,
            kv_indices,
            attention_sink,
            cu_seqlens,
            cu_seqlens_k,
            output,
            lse,
            query_rope,
            sparse_rope,
            local_rope,
            sparse_v,
            local_v,
            *state,
        ) = ctx.saved_tensors
        dq, ds, dl, dqr, dsr, dlr, dsink, dsv, dlv = _gather_attn_bwd_op(
            query,
            sparse_kv,
            local_kv,
            kv_indices,
            state,
            attention_sink,
            cu_seqlens,
            cu_seqlens_k,
            output,
            lse,
            grad_output,
            *ctx.options,
            query_rope,
            sparse_rope,
            local_rope,
            sparse_v,
            local_v,
            autotune=ctx.autotune,
            batch_invariant=ctx.batch_invariant,
        )
        return (
            *(dq, ds, dl, None, dsink, None, None, None, None, None, None, None),
            *(dqr, dsr, dlr, dsv, dlv),
            None,
            None,
            None,
        )


def gather_attn(
    query: Tensor,
    local_kv: Tensor | None,
    sparse_kv: Tensor,
    kv_indices: Tensor,
    attention_sink: Tensor | None,
    cu_seqlens: Tensor | None,
    cu_seqlens_k: Tensor | None,
    sliding_window_size: int,
    share_kv: bool,
    *,
    scale: float,
    backend: str,
    bwd_recompute_p: bool = True,
    rescale_threshold: float | None = None,
    autotune: bool,
    batch_invariant: bool,
    query_rope: Tensor | None = None,
    sparse_rope: Tensor | None = None,
    local_rope: Tensor | None = None,
    local_v: Tensor | None = None,
    sparse_v: Tensor | None = None,
) -> tuple[Tensor, Tensor]:
    """Flatten independent operands into one common opaque operator contract.

    ``local_v``/``sparse_v`` are separate values; with them, or with 1 < kv_heads < heads,
    inputs run on the Triton grouped schedule or the SM100-family CuTe general path.
    ``autotune`` lets Triton kernels benchmark
    candidate configurations; the CuTe backend selects a schedule without tuning.
    """
    batch, heads = query.shape[:2]
    grid_yz_limit = 65535
    triton_work = backend == "triton" and (sliding_window_size or kv_indices.shape[-1])
    if triton_work:
        if heads > grid_yz_limit:
            raise ValueError(
                "Triton gather_attn supports at most 65535 query heads (CUDA grid Y/Z limit); "
                "use impl='reference' for larger head counts."
            )
        query = query.contiguous()
        kv_indices = kv_indices.contiguous()
    if attention_sink is not None:
        attention_sink = attention_sink.contiguous()
    if (
        backend == "triton"
        and local_kv is sparse_kv
        and sparse_kv.dtype == torch.float16
        and torch.is_grad_enabled()
        and sparse_kv.requires_grad
        and sliding_window_size
        and kv_indices.shape[-1]
    ):
        # Pass the pool just once, before splitting or making autograd views. With a nonzero
        # window the missing local operand means backward owes one combined FP16 gradient.
        local_kv = None
    batched = (
        query,
        sparse_kv,
        local_kv,
        kv_indices,
        query_rope,
        sparse_rope,
        local_rope,
        sparse_v,
        local_v,
    )
    shared = (attention_sink, cu_seqlens, cu_seqlens_k)
    needs_tape = torch.is_grad_enabled() and any(x is not None and x.requires_grad for x in (*batched, *shared))
    if needs_tape:
        # Distinct views avoid duplicate HOP inputs while preserving leaf accumulation.
        batched = tuple(x.view_as(x) if x is not None else None for x in batched)
        shared = tuple(x.view_as(x) if x is not None else None for x in shared)

    def run(slab, shared):
        q, sparse, local, indices, *extras = slab
        inputs = (q, sparse, local, indices, *shared, sliding_window_size, share_kv, scale)
        if needs_tape:
            return _GatherAttnFunction.apply(
                *inputs, backend, bwd_recompute_p, *extras, autotune, batch_invariant, rescale_threshold
            )
        output, lse, _ = _gather_attn_fwd_op(
            *inputs,
            False,
            backend,
            bwd_recompute_p,
            *extras,
            autotune=autotune,
            batch_invariant=batch_invariant,
            rescale_threshold=rescale_threshold,
        )
        return output, lse

    # Triton binds (batch * heads) to grid.y/z; CuTe deterministic backward binds batch to grid.z.
    max_batch = grid_yz_limit // heads if triton_work else grid_yz_limit
    if batch <= max_batch:
        return run(batched, shared)

    # Each slab's operator sees only its own batch and the FP32 sink, so check the whole call.
    check_inputs(
        query,
        sparse_kv,
        sparse_kv if local_kv is None and sliding_window_size else local_kv,
        kv_indices,
        attention_sink,
        cu_seqlens,
        cu_seqlens_k,
        sliding_window_size,
        scale,
        query_rope,
        sparse_rope,
        local_rope,
        sparse_v,
        local_v,
    )
    # Split each batched tensor once so its backward concatenates slab gradients. The sink is
    # shared, so accumulate its slab gradients in FP32 before casting to the caller's dtype.
    sink, cu_q, cu_k = shared
    shared = (None if sink is None else sink.float(), cu_q, cu_k)
    slabs = zip(*(repeat(None) if x is None else x.split(max_batch) for x in batched))
    outputs, lses = zip(*(run(slab, shared) for slab in slabs))
    return torch.cat(outputs), torch.cat(lses)
