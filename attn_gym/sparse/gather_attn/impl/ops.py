"""Backend-neutral opaque operators and tensor tape for gather attention.

The graph specializes on a concrete backend, so each fake describes only that backend's
GPU tensor state. Returning the native buffers avoids packing/copying backward workspace;
no worst-case scratch reservation or CPU bookkeeping output is needed.
"""

import importlib
from functools import partial

import torch
from torch import Tensor

from attn_gym._backends.autotune import should_autotune
from attn_gym.sparse._routing_spec import routing_spec
from attn_gym.sparse._warpdrive_routing import (
    bi_unsupported_reason,
    general_unsupported_reason,
    is_mla_cute_shape,
    per_kv_head_backend,
)

from .routing import query_map_offset_dtype, uses_grouped_schedule

torch.library.define(
    "attn_gym::_gather_attn_fwd",
    "(Tensor query, Tensor sparse_kv, Tensor? local_kv, Tensor kv_indices, "
    "Tensor? attention_sink, Tensor? cu_seqlens, Tensor? cu_seqlens_k, "
    "int sliding_window_size, bool share_kv, float scale, bool needs_backward, "
    "str backend, bool bwd_recompute_p=True, Tensor? query_rope=None, "
    "Tensor? sparse_rope=None, Tensor? local_rope=None, Tensor? sparse_v=None, "
    "Tensor? local_v=None, *, bool autotune, bool batch_invariant=False, float rescale_threshold=6.0) "
    "-> (Tensor, Tensor, Tensor?[])",
)
torch.library.define(
    "attn_gym::_gather_attn_bwd",
    "(Tensor query, Tensor sparse_kv, Tensor? local_kv, Tensor kv_indices, "
    "Tensor?[] state, Tensor? attention_sink, "
    "Tensor? cu_seqlens, Tensor? cu_seqlens_k, Tensor output, Tensor lse, "
    "Tensor grad_output, int sliding_window_size, bool share_kv, float scale, "
    "str backend, bool bwd_recompute_p=True, Tensor? query_rope=None, "
    "Tensor? sparse_rope=None, Tensor? local_rope=None, Tensor? sparse_v=None, "
    "Tensor? local_v=None, *, bool autotune, bool batch_invariant=False) "
    "-> (Tensor, Tensor, Tensor?, Tensor?, Tensor?, Tensor?, Tensor?, Tensor?, Tensor?)",
)


def _canonical_indices(query: Tensor, sparse_kv: Tensor, kv_indices: Tensor, backend: str) -> Tensor:
    if backend not in ("cute", "triton"):
        raise ValueError(f"gather-attention operators require a concrete backend, got {backend!r}")
    if kv_indices.ndim == 3:
        return kv_indices
    routes = routing_spec(query, sparse_kv.shape[1], kv_indices)
    if routes.num_routes > 1:
        per_kv_head_backend(backend)
    return routes.indices


def _output_buffer(query: Tensor, backend: str, head_dim_v: int | None = None) -> Tensor:
    batch, heads, tokens, dim = query.shape
    out_dim = dim if head_dim_v is None else head_dim_v
    if backend == "cute":
        return query.new_empty((batch, tokens, heads, out_dim)).permute(0, 2, 1, 3).detach()
    return query.new_empty((batch, heads, tokens, out_dim))


def _use_general_cute(
    query: Tensor,
    sparse_kv: Tensor,
    sparse_v: Tensor | None,
    query_rope: Tensor | None,
    batch_invariant: bool,
) -> bool:
    return not batch_invariant and not is_mla_cute_shape(query, sparse_kv.shape[1], sparse_v, query_rope)


def _validate_warpdrive_gather_fwd(
    query: Tensor,
    sparse_kv: Tensor,
    head_dim_v: int,
    query_rope: Tensor | None,
    *,
    batch_invariant: bool,
    needs_backward: bool,
    bwd_recompute_p: bool,
) -> str:
    rope_dim = 0 if query_rope is None else query_rope.shape[-1]
    if batch_invariant:
        reason = bi_unsupported_reason(query, query.shape[-1], head_dim_v, rope_dim, sparse_kv.shape[1])
        label = "backend='cute' batch_invariant gather_attn"
    else:
        reason = general_unsupported_reason(query, query.shape[-1], head_dim_v, rope_dim, sparse_kv.shape[1])
        label = "backend='cute' general gather_attn"
        if needs_backward and not bwd_recompute_p:
            raise ValueError(
                "backend='cute' general gather_attn does not support bwd_recompute_p=False; set bwd_recompute_p=True."
            )
    if reason is not None:
        raise ValueError(f"{label} {reason}.")
    return label


def _empty_rope(query_rope: Tensor | None) -> bool:
    return query_rope is not None and query_rope.shape[-1] == 0


def _triton_operands(
    query: Tensor,
    kv_indices: Tensor,
    attention_sink: Tensor | None,
    share_kv: bool,
    sparse_kv: Tensor,
    *optional_pools: Tensor | None,
) -> tuple[Tensor, Tensor, Tensor, int, tuple[Tensor | None, ...]]:
    kv_heads = sparse_kv.shape[1]
    pools = (sparse_kv, *optional_pools)
    if share_kv:
        heads = query.shape[1]
        pools = tuple(None if pool is None else pool.expand(-1, heads, -1, -1) for pool in pools)
    sink = query.new_full((query.shape[1],), float("-inf")) if attention_sink is None else attention_sink.contiguous()
    return query.contiguous(), kv_indices.contiguous(), sink, kv_heads, pools


def _gather_attn_fwd_cuda(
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
    needs_backward: bool,
    backend: str,
    bwd_recompute_p: bool = True,
    query_rope: Tensor | None = None,
    sparse_rope: Tensor | None = None,
    local_rope: Tensor | None = None,
    sparse_v: Tensor | None = None,
    local_v: Tensor | None = None,
    *,
    autotune: bool,
    batch_invariant: bool = False,
    rescale_threshold: float = 6.0,
) -> tuple[Tensor, Tensor, list[Tensor | None]]:
    kv_indices = _canonical_indices(query, sparse_kv, kv_indices, backend)
    with torch.cuda.device(query.device):
        if _empty_rope(query_rope):
            query_rope = sparse_rope = local_rope = None
        head_dim_v = query.shape[-1] if sparse_v is None else sparse_v.shape[-1]
        has_work = sliding_window_size != 0 or kv_indices.shape[-1] != 0
        general_cute = backend == "cute" and _use_general_cute(query, sparse_kv, sparse_v, query_rope, batch_invariant)
        if has_work and backend == "cute" and (batch_invariant or general_cute):
            label = _validate_warpdrive_gather_fwd(
                query,
                sparse_kv,
                head_dim_v,
                query_rope,
                batch_invariant=batch_invariant,
                needs_backward=needs_backward,
                bwd_recompute_p=bwd_recompute_p,
            )
        if not has_work:
            output = _output_buffer(query, backend, head_dim_v).zero_()
            if attention_sink is None:
                lse = query.new_full(query.shape[:3], float("-inf"), dtype=torch.float32)
            else:
                lse = (
                    attention_sink.float()[None, :, None]
                    .expand(query.shape[:3])
                    .clone(memory_format=torch.contiguous_format)
                )
            return output, lse, []
        state = ()
        if backend == "cute":
            if batch_invariant or general_cute:
                try:
                    launch_general_forward = importlib.import_module(
                        "..._warpdrive_batch_invariant", __package__
                    ).gather_forward
                except ImportError as error:
                    if (error.name or "").partition(".")[0] not in ("cutlass", "cuda", "tvm_ffi"):
                        raise
                    raise ValueError(f"{label} needs CuTeDSL (nvidia-cutlass-dsl); use impl='reference'.") from error

                save_bwd_stats = general_cute and needs_backward
                fwd_result = launch_general_forward(
                    query,
                    sparse_kv,
                    local_kv,
                    kv_indices,
                    attention_sink,
                    cu_seqlens,
                    cu_seqlens_k,
                    sliding_window_size,
                    scale,
                    kv_heads=sparse_kv.shape[1],
                    sparse_v=sparse_v,
                    local_v=local_v,
                    query_rope=query_rope,
                    sparse_rope=sparse_rope,
                    local_rope=local_rope,
                    return_bwd_stats=save_bwd_stats,
                )
                if save_bwd_stats:
                    output, lse, bwd_max, bwd_inv_sum = fwd_result
                    state = (bwd_max, bwd_inv_sum)
                else:
                    output, lse = fwd_result
                    state = ()
            else:
                from . import cute

                output, lse, state = cute._launch_forward(
                    query,
                    local_kv,
                    sparse_kv,
                    kv_indices,
                    attention_sink,
                    cu_seqlens,
                    cu_seqlens_k,
                    sliding_window_size,
                    share_kv,
                    scale,
                    needs_backward,
                    bwd_recompute_p,
                    rescale_threshold=rescale_threshold,
                    query_rope=query_rope,
                    sparse_rope=sparse_rope,
                    local_rope=local_rope,
                )
        else:
            from .triton.backward import _build_index_query_map
            from .triton.forward import _launch_forward

            query, kv_indices, sink, kv_heads, pools = _triton_operands(
                query,
                kv_indices,
                attention_sink,
                share_kv,
                sparse_kv,
                local_kv,
                sparse_v,
                local_v,
                sparse_rope,
                local_rope,
            )
            sparse_kv, local_kv, sparse_v, local_v, sparse_rope, local_rope = pools
            if batch_invariant:
                from ..._batch_invariant import gather_forward as launch_forward
            else:
                launch_forward = partial(_launch_forward, autotune=should_autotune(autotune))
            output, lse = launch_forward(
                query,
                sparse_kv,
                local_kv,
                kv_indices,
                sink,
                cu_seqlens,
                cu_seqlens_k,
                sliding_window_size,
                scale,
                kv_heads=kv_heads,
                sparse_v=sparse_v,
                local_v=local_v,
                query_rope=query_rope,
                sparse_rope=sparse_rope,
                local_rope=local_rope,
            )
            if needs_backward:
                # Save the full-width reverse map even if determinism is enabled after forward.
                # Paired and grouped backward build their own maps when needed.
                needs_map = query_rope is None and not uses_grouped_schedule(
                    query.shape[1], kv_heads, sparse_v is not None
                )
                state = (
                    _build_index_query_map(kv_indices, sparse_kv.shape[2], cu_seqlens, cu_seqlens_k)
                    if needs_map
                    else (None, None)
                )
        return output, lse, list(state) if needs_backward else []


def _gather_attn_bwd_cuda(
    query: Tensor,
    sparse_kv: Tensor,
    local_kv: Tensor | None,
    kv_indices: Tensor,
    state: list[Tensor | None],
    attention_sink: Tensor | None,
    cu_seqlens: Tensor | None,
    cu_seqlens_k: Tensor | None,
    output: Tensor,
    lse: Tensor,
    grad_output: Tensor,
    sliding_window_size: int,
    share_kv: bool,
    scale: float,
    backend: str,
    bwd_recompute_p: bool = True,
    query_rope: Tensor | None = None,
    sparse_rope: Tensor | None = None,
    local_rope: Tensor | None = None,
    sparse_v: Tensor | None = None,
    local_v: Tensor | None = None,
    *,
    autotune: bool,
    batch_invariant: bool = False,
) -> tuple[Tensor | None, ...]:
    # AOTAutograd traces backward during forward; reject only when backward executes.
    if batch_invariant:
        raise RuntimeError(
            "Fused gather_attn backward does not support batch_invariant=True. "
            "Disable batch_invariant in the forward call to compute gradients."
        )
    kv_indices = _canonical_indices(query, sparse_kv, kv_indices, backend)
    with torch.cuda.device(query.device):
        if sliding_window_size == 0 and kv_indices.shape[-1] == 0:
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
                    sparse_v,
                    local_v,
                )
            )
        empty_rope_grads = None
        if _empty_rope(query_rope):
            # Kernels see bare operands; autograd still needs gradients in the input shapes.
            empty_rope_grads = tuple(
                None if rope is None else rope.new_empty(rope.shape) for rope in (query_rope, sparse_rope, local_rope)
            )
            query_rope = sparse_rope = local_rope = None
        # Autograd passes the forward's concrete choice, even if determinism changes.
        if backend == "cute":
            if _use_general_cute(query, sparse_kv, sparse_v, query_rope, batch_invariant):
                from .warpdrive_general_bwd import sparse_general_bwd

                bwd_max, bwd_inv_sum = state if len(state) == 2 else (None, None)
                # Preserve distinct value-gradient slots if a direct op caller passed sparse_v is sparse_kv.
                bwd_sparse_v = sparse_v.view_as(sparse_v) if sparse_v is sparse_kv else sparse_v
                bwd_local_v = local_v.view_as(local_v) if (local_v is not None and local_v is local_kv) else local_v
                dq, dlocal, dsparse, dsink, dqr, dsr, dlr, dlocal_v, dsparse_v = sparse_general_bwd(
                    query,
                    local_kv,
                    sparse_kv,
                    kv_indices,
                    output,
                    lse,
                    grad_output,
                    attention_sink,
                    sliding_window_size=sliding_window_size,
                    cu_seqlens=cu_seqlens,
                    cu_seqlens_k=cu_seqlens_k,
                    scale=scale,
                    query_rope=query_rope,
                    sparse_rope=sparse_rope,
                    local_rope=local_rope,
                    local_v=bwd_local_v,
                    sparse_v=bwd_sparse_v,
                    bwd_max=bwd_max,
                    bwd_inv_sum=bwd_inv_sum,
                )
            else:
                from . import cute

                dq, dsparse, dlocal, dqr, dsr, dlr, dsink = cute._launch_backward(
                    query,
                    local_kv,
                    sparse_kv,
                    attention_sink,
                    cu_seqlens,
                    cu_seqlens_k,
                    output,
                    lse,
                    grad_output,
                    state,
                    scale,
                    bwd_recompute_p,
                    query_rope=query_rope,
                    sparse_rope=sparse_rope,
                    local_rope=local_rope,
                )
                # MLA CuTe runs only shared values, so there are no value gradients.
                dsparse_v = dlocal_v = None
        else:
            from .triton.backward import _launch_backward

            selected_queries, block_offsets = state
            query, kv_indices, sink, kv_heads, pools = _triton_operands(
                query,
                kv_indices,
                attention_sink,
                share_kv,
                sparse_kv,
                local_kv,
                sparse_v,
                local_v,
                sparse_rope,
                local_rope,
            )
            sparse_kv, local_kv, sparse_v, local_v, sparse_rope, local_rope = pools
            dq, dsparse, dlocal, dqr, dsr, dlr, dsink, dsparse_v, dlocal_v = _launch_backward(
                query,
                sparse_kv,
                local_kv,
                kv_indices,
                selected_queries,
                block_offsets,
                sink,
                cu_seqlens,
                cu_seqlens_k,
                output,
                lse,
                grad_output,
                sliding_window_size,
                share_kv,
                scale,
                kv_heads=kv_heads,
                sparse_v=sparse_v,
                local_v=local_v,
                query_rope=query_rope,
                sparse_rope=sparse_rope,
                local_rope=local_rope,
                # Recheck the mode at launch; eager code may have changed it since forward.
                autotune=should_autotune(autotune),
            )
        if empty_rope_grads is not None:
            dqr, dsr, dlr = empty_rope_grads
        return (
            dq,
            dsparse,
            dlocal,
            dqr,
            dsr,
            dlr,
            dsink if attention_sink is not None else None,
            dsparse_v,
            dlocal_v,
        )


torch.library.impl("attn_gym::_gather_attn_fwd", "CUDA", _gather_attn_fwd_cuda)
torch.library.impl("attn_gym::_gather_attn_bwd", "CUDA", _gather_attn_bwd_cuda)


@torch.library.register_fake("attn_gym::_gather_attn_fwd")
def _gather_attn_fwd_fake(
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
    needs_backward: bool,
    backend: str,
    bwd_recompute_p: bool = True,
    query_rope: Tensor | None = None,
    sparse_rope: Tensor | None = None,
    local_rope: Tensor | None = None,
    sparse_v: Tensor | None = None,
    local_v: Tensor | None = None,
    *,
    autotune: bool,
    batch_invariant: bool = False,
    rescale_threshold: float = 6.0,
) -> tuple[Tensor, Tensor, list[Tensor | None]]:
    kv_indices = _canonical_indices(query, sparse_kv, kv_indices, backend)
    batch, heads, tokens, head_dim = query.shape
    head_dim_v = head_dim if sparse_v is None else sparse_v.shape[-1]
    sparse_tokens = sparse_kv.shape[2]
    output = _output_buffer(query, backend, head_dim_v)
    state = []
    if _empty_rope(query_rope):
        query_rope = None
    has_work = sliding_window_size != 0 or kv_indices.shape[-1] != 0
    general_cute = backend == "cute" and _use_general_cute(query, sparse_kv, sparse_v, query_rope, batch_invariant)
    if has_work and backend == "cute" and (batch_invariant or general_cute):
        _validate_warpdrive_gather_fwd(
            query,
            sparse_kv,
            head_dim_v,
            query_rope,
            batch_invariant=batch_invariant,
            needs_backward=needs_backward,
            bwd_recompute_p=bwd_recompute_p,
        )
    sliding_window_size = min(sliding_window_size, tokens)
    if needs_backward and has_work and backend == "cute" and general_cute:
        state = [
            query.new_empty((batch, heads, tokens), dtype=torch.float32),
            query.new_empty((batch, heads, tokens), dtype=torch.float32),
        ]
    elif needs_backward and (sliding_window_size != 0 or kv_indices.shape[-1] != 0):
        if backend == "cute" and batch_invariant:
            state = []
        elif backend == "triton" and uses_grouped_schedule(heads, sparse_kv.shape[1], sparse_v is not None):
            state = [None, None]
        elif backend == "triton":
            topk = kv_indices.shape[-1]
            state = (
                [
                    kv_indices.new_empty((batch, tokens * topk), dtype=torch.int32),
                    kv_indices.new_empty((batch, sparse_tokens + 1), dtype=query_map_offset_dtype(tokens, topk)),
                ]
                if query_rope is None
                else [None, None]
            )
        else:
            width = max((sliding_window_size + kv_indices.shape[-1] + 127) // 128 * 128, 128)
            prefix = (batch, tokens) if cu_seqlens is None else (tokens,)
            residual = query.new_empty((batch, tokens, heads, head_dim))
            if cu_seqlens is None:
                # Match the native views, including singleton strides, without copying state.
                kv = query.new_empty((batch, 1, (0 if local_kv is None else tokens) + sparse_tokens, head_dim)).permute(
                    0, 2, 1, 3
                )
                cu_q = cu_kv = None
                if local_kv is None:
                    kv = None
            else:
                kv = query.new_empty(((0 if local_kv is None else tokens) + sparse_tokens, 1, head_dim))
                cu_q = cu_seqlens.new_empty((cu_seqlens.numel() + 1,))
                cu_kv = cu_seqlens.new_empty((cu_seqlens.numel() + 1,))
                residual = residual.squeeze(0)
                if local_kv is None:
                    kv = None
            kv_rope = None
            if query_rope is not None and local_kv is not None:
                if cu_seqlens is None:
                    kv_rope = query.new_empty((batch, 1, tokens + sparse_tokens, query_rope.shape[-1])).permute(
                        0, 2, 1, 3
                    )
                else:
                    kv_rope = query.new_empty((tokens + sparse_tokens, 1, query_rope.shape[-1]))
            empty_pool = local_kv is None and sparse_tokens == 0
            state = [
                kv,
                kv_indices.new_empty((*prefix, width), dtype=torch.int32),
                cu_q,
                cu_kv,
                None if bwd_recompute_p or empty_pool else query.new_empty((*prefix, heads, width)),
                None
                if bwd_recompute_p or empty_pool
                else query.new_empty((*prefix, width // 128, heads), dtype=torch.float32),
                None if empty_pool else residual,
                kv_rope,
                None if empty_pool else query.new_empty((*prefix, heads), dtype=torch.float32),
                None if empty_pool else query.new_empty((*prefix, heads), dtype=torch.float32),
            ]
    return (
        output,
        query.new_empty((batch, heads, tokens), dtype=torch.float32),
        state,
    )


@torch.library.register_fake("attn_gym::_gather_attn_bwd")
def _gather_attn_bwd_fake(
    query: Tensor,
    sparse_kv: Tensor,
    local_kv: Tensor | None,
    kv_indices: Tensor,
    state: list[Tensor | None],
    attention_sink: Tensor | None,
    cu_seqlens: Tensor | None,
    cu_seqlens_k: Tensor | None,
    output: Tensor,
    lse: Tensor,
    grad_output: Tensor,
    sliding_window_size: int,
    share_kv: bool,
    scale: float,
    backend: str,
    bwd_recompute_p: bool = True,
    query_rope: Tensor | None = None,
    sparse_rope: Tensor | None = None,
    local_rope: Tensor | None = None,
    sparse_v: Tensor | None = None,
    local_v: Tensor | None = None,
    *,
    autotune: bool,
    batch_invariant: bool = False,
) -> tuple[Tensor | None, ...]:
    kv_indices = _canonical_indices(query, sparse_kv, kv_indices, backend)
    empty_pool = local_kv is None and sparse_kv.shape[2] == 0
    empty_keys = sliding_window_size == 0 and kv_indices.shape[-1] == 0
    rope_for_route = None if _empty_rope(query_rope) else query_rope
    general_cute = backend == "cute" and _use_general_cute(query, sparse_kv, sparse_v, rope_for_route, batch_invariant)
    contiguous_q_grad = empty_pool or empty_keys or general_cute
    grad_query = query.new_empty(query.shape) if contiguous_q_grad else _output_buffer(query, backend)
    grad_query_rope = (
        None
        if query_rope is None
        else (
            query_rope.new_empty(query_rope.shape)
            if contiguous_q_grad or _empty_rope(query_rope)
            else _output_buffer(query_rope, backend)
        )
    )
    return (
        grad_query,
        sparse_kv.new_empty(sparse_kv.shape),
        None if local_kv is None else local_kv.new_empty(local_kv.shape),
        grad_query_rope,
        None if sparse_rope is None else sparse_rope.new_empty(sparse_rope.shape),
        None if local_rope is None else local_rope.new_empty(local_rope.shape),
        None if attention_sink is None else attention_sink.new_empty(attention_sink.shape),
        None if sparse_v is None else sparse_v.new_empty(sparse_v.shape),
        None if local_v is None else local_v.new_empty(local_v.shape),
    )


_gather_attn_fwd_op = torch.ops.attn_gym._gather_attn_fwd.default
_gather_attn_bwd_op = torch.ops.attn_gym._gather_attn_bwd.default
