"""Backend-neutral opaque operators and tensor tape for gather attention.

The graph specializes on a concrete backend, so each fake describes only that backend's
GPU tensor state. Returning the native buffers avoids packing/copying backward workspace;
no worst-case scratch reservation or CPU bookkeeping output is needed.
"""

import importlib
from functools import cache, partial

import torch
from torch import Tensor

from attn_gym._backends.autotune import should_autotune
from attn_gym._backends.device import on_tensor_device
from attn_gym._cu_seqlens import validate_cu_seqlens_pair
from attn_gym.sparse._warpdrive_routing import (
    bi_unsupported_reason,
    general_unsupported_reason,
    is_mla_cute_shape,
)

from . import cute
from .routing import query_map_offset_dtype, require_grouped_schedule, uses_grouped_schedule

# Inductor's on-disk cache keys a graph by operator name, not by what the fake returns, so changing
# an output's dtype or layout needs a new name. v2 returns CuTe's LSE as a token-major view;
# v3 adds native CuTe centered stats and token-major dQ strides; v4 omits saved index/cu_seqlens when unwindowed;
# v5 adds native general CuTe state arity and contiguous general dQ strides.
torch.library.define(
    "attn_gym::_gather_attn_fwd_v5",
    "(Tensor query, Tensor sparse_kv, Tensor? local_kv, Tensor kv_indices, "
    "Tensor? attention_sink, Tensor? cu_seqlens, Tensor? cu_seqlens_k, "
    "int sliding_window_size, bool share_kv, float scale, bool needs_backward, "
    "str backend, bool bwd_recompute_p=True, Tensor? query_rope=None, "
    "Tensor? sparse_rope=None, Tensor? local_rope=None, Tensor? sparse_v=None, "
    "Tensor? local_v=None, *, bool autotune, bool batch_invariant=False, float? rescale_threshold=None) "
    "-> (Tensor, Tensor, Tensor?[])",
)
torch.library.define(
    "attn_gym::_gather_attn_bwd_v4",
    "(Tensor query, Tensor sparse_kv, Tensor? local_kv, Tensor kv_indices, "
    "Tensor?[] state, Tensor? attention_sink, "
    "Tensor? cu_seqlens, Tensor? cu_seqlens_k, Tensor output, Tensor lse, "
    "Tensor grad_output, int sliding_window_size, bool share_kv, float scale, "
    "str backend, bool bwd_recompute_p=True, Tensor? query_rope=None, "
    "Tensor? sparse_rope=None, Tensor? local_rope=None, Tensor? sparse_v=None, "
    "Tensor? local_v=None, *, bool autotune, bool batch_invariant=False) "
    "-> (Tensor, Tensor, Tensor?, Tensor?, Tensor?, Tensor?, Tensor?, Tensor?, Tensor?)",
)


def check_inputs(
    query: Tensor,
    sparse_kv: Tensor,
    local_kv: Tensor | None,
    kv_indices: Tensor,
    attention_sink: Tensor | None,
    cu_seqlens: Tensor | None,
    cu_seqlens_k: Tensor | None,
    sliding_window_size: int,
    scale: float | None,
    query_rope: Tensor | None = None,
    sparse_rope: Tensor | None = None,
    local_rope: Tensor | None = None,
    sparse_v: Tensor | None = None,
    local_v: Tensor | None = None,
    *,
    allow_empty_work: bool = False,
) -> None:
    """Check the operand contract both implementations share, reading metadata only.

    ``scale=None`` stands for the public bare-input default, which is positive.

    The public operation runs it for the reference; the fused operator's CUDA and fake
    implementations run it with ``check_fused_inputs`` so raw operator callers and
    traced graphs are checked too. Operand types are the caller's: the operator schema
    enforces them.
    """
    paired = query_rope is not None
    for name, latent, rope in (("sparse_kv", sparse_kv, sparse_rope), ("local_kv", local_kv, local_rope)):
        if (rope is not None) != (paired and latent is not None):
            raise ValueError(f"{name} must use the same bare/paired form as query.")
    if sparse_v is None and local_v is not None:
        raise ValueError("local_v and sparse_v must be supplied together")
    if sparse_v is not None and (local_v is None) != (local_kv is None):
        if local_kv is None:
            raise ValueError("local_kv=None requires local_v=None.")
        raise ValueError("local_v and sparse_v must be supplied together")

    for name, tensor in (
        ("local_kv", local_kv),
        ("sparse_kv", sparse_kv),
        ("local_v", local_v),
        ("sparse_v", sparse_v),
    ):
        if tensor is None:
            continue
        if tensor.dtype != query.dtype:
            raise ValueError(f"{name} must have the same dtype as query, but got {tensor.dtype} and {query.dtype}.")
        if tensor.device != query.device:
            raise ValueError(f"{name} must be on the same device as query, but got {tensor.device} and {query.device}.")

    if query.ndim != 4:
        raise ValueError("query must have shape [batch, heads, sequence_length, head_dim].")
    batch, heads, sequence_length, head_dim = query.shape
    if min(heads, head_dim) <= 0 or (not allow_empty_work and min(batch, sequence_length) <= 0):
        raise ValueError("query dimensions must all be positive.")
    if not query.is_floating_point():
        raise TypeError("Gather attention inputs must have a floating-point dtype.")

    if sliding_window_size < 0:
        raise ValueError("sliding_window_size must be non-negative.")
    if local_kv is None and sliding_window_size != 0:
        raise ValueError("local_kv=None requires sliding_window_size=0.")

    if sparse_kv.ndim != 4 or sparse_kv.shape[0] != batch or sparse_kv.shape[3] != head_dim:
        raise ValueError(
            "sparse_kv must have shape [batch, kv_heads, sparse_sequence_length, head_dim], "
            f"got {list(sparse_kv.shape)}."
        )
    kv_heads = sparse_kv.shape[1]
    if kv_heads <= 0 or heads % kv_heads != 0:
        raise ValueError(f"sparse_kv must have a KV head count that divides the {heads} query heads, got {kv_heads}.")
    if local_kv is not None and (
        local_kv.ndim != 4
        or local_kv.shape[0] != batch
        or local_kv.shape[1] != kv_heads
        or local_kv.shape[2] != sequence_length
        or local_kv.shape[3] != head_dim
    ):
        raise ValueError(
            f"local_kv must have shape [batch, {kv_heads}, sequence_length, head_dim], got {list(local_kv.shape)}."
        )
    for name, values, keys, keys_name in (
        ("local_v", local_v, local_kv, "local_kv"),
        ("sparse_v", sparse_v, sparse_kv, "sparse_kv"),
    ):
        if values is not None and (values.ndim != 4 or values.shape[:-1] != keys.shape[:-1]):
            raise ValueError(
                f"{name} must match the batch, heads, and token dimensions of {keys_name}, "
                f"got {list(values.shape)} and {list(keys.shape)}."
            )

    if sparse_v is not None and sparse_v.shape[-1] == 0:
        raise ValueError("sparse_v must have a positive value width.")
    if local_v is not None and local_v.shape[-1] != sparse_v.shape[-1]:
        raise ValueError("local_v and sparse_v must have the same value width.")

    if kv_indices.ndim != 3 or kv_indices.shape[0] != batch or kv_indices.shape[1] != sequence_length:
        raise ValueError(
            f"kv_indices must have shape [batch, sequence_length, num_topk], got {list(kv_indices.shape)}."
        )
    if kv_indices.dtype not in (torch.int32, torch.int64):
        raise TypeError(f"kv_indices must be an integer tensor (int32 or int64), got {kv_indices.dtype}.")
    if kv_indices.device != query.device:
        raise ValueError(f"kv_indices must be on {query.device}, got {kv_indices.device}.")

    if attention_sink is not None:
        if attention_sink.dtype not in (query.dtype, torch.float32):
            raise ValueError(
                "attention_sink must have the same dtype as query or use torch.float32, "
                f"but got {attention_sink.dtype} and {query.dtype}."
            )
        if attention_sink.device != query.device:
            raise ValueError(
                f"attention_sink must be on the same device as query, but got {attention_sink.device} and {query.device}."
            )
        if attention_sink.shape != (heads,):
            raise ValueError(f"attention_sink must have shape [{heads}], got {list(attention_sink.shape)}.")

    validate_cu_seqlens_pair(cu_seqlens, cu_seqlens_k, batch=batch, device=query.device)

    if paired:
        for name, latent, rope in (
            ("query", query, query_rope),
            ("sparse_kv", sparse_kv, sparse_rope),
            ("local_kv", local_kv, local_rope),
        ):
            if latent is None:
                continue
            if rope.ndim != 4 or rope.shape[:-1] != latent.shape[:-1]:
                raise ValueError(f"{name} rope must match its latent leading dimensions.")
            if rope.shape[-1] != query_rope.shape[-1]:
                raise ValueError(f"{name} rope width must match query rope width.")
            if rope.dtype != query.dtype or rope.device != query.device:
                raise ValueError(f"{name} rope must match query dtype and device.")
    if scale is not None and not scale > 0:
        raise ValueError("scale must be greater than 0.")


def check_fused_inputs(
    query: Tensor,
    sparse_kv: Tensor,
    local_kv: Tensor | None,
    sliding_window_size: int,
    backend: str,
    batch_invariant: bool,
    query_rope: Tensor | None = None,
    sparse_v: Tensor | None = None,
    local_v: Tensor | None = None,
    *,
    has_work: bool = True,
) -> None:
    """Check what the fused backends add to ``check_inputs`` for a concrete backend choice."""
    if backend not in ("cute", "triton"):
        raise ValueError(f"gather-attention operators require a concrete backend, got {backend!r}")
    if not has_work:
        return
    kv_heads = sparse_kv.shape[1]
    head_dim = query.shape[-1]
    head_dim_v = head_dim if sparse_v is None else sparse_v.shape[-1]
    rope_dim = 0 if query_rope is None else query_rope.shape[-1]
    grouped = uses_grouped_schedule(query.shape[1], kv_heads, sparse_v is not None)
    if backend != "cute":
        if sparse_v is not None and (query_rope is not None or head_dim_v != head_dim):
            raise ValueError(
                "gather_attn runs on the 'triton' backend here, which requires bare inputs and equal key/value "
                "widths for separate values; use kernel_options={'backend': 'cute'} on SM100-family GPUs or "
                "impl='reference'."
            )
        if query_rope is not None and rope_dim > 0 and kv_heads != 1:
            raise ValueError(
                "Triton paired gather_attn requires a single shared KV head; "
                "use kernel_options={'backend': 'cute'} on SM100-family GPUs or impl='reference'."
            )
        if grouped:
            kv_tensors = (sparse_kv, local_kv, sparse_v, local_v)
            require_grouped_schedule(
                query,
                [tensor for tensor in kv_tensors if tensor is not None],
                sliding_window_size=sliding_window_size,
            )
    elif not batch_invariant and not is_mla_cute_shape(query, kv_heads, sparse_v, query_rope):
        reason = general_unsupported_reason(query, head_dim, head_dim_v, rope_dim, kv_heads)
        if reason is not None:
            raise ValueError(
                f"the CuTe gather_attn backend {reason}; "
                "use kernel_options={'backend': 'triton'} or impl='reference'."
            )


@cache
def _triton_launchers():
    """Import the Triton backend once, on first use: CPU-only users never import Triton."""
    from .triton import backward, forward

    return forward, backward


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
                "gather_attn runs on the 'cute' general backend here, which always recomputes probabilities in "
                "backward and cannot honor kernel_options['bwd_recompute_p']=False. Omit it, or set it to True"
            )
    if reason is not None:
        raise ValueError(f"{label} {reason}.")
    return label


def _lse_buffer(query: Tensor, backend: str) -> Tensor:
    """FP32 LSE shaped [batch, heads, tokens]; CuTe keeps FA4's token-major storage."""
    batch, heads, tokens, _ = query.shape
    if backend == "cute":
        return query.new_empty((batch, tokens, heads), dtype=torch.float32).permute(0, 2, 1).detach()
    return query.new_empty((batch, heads, tokens), dtype=torch.float32)


def _empty_rope(query_rope: Tensor | None) -> bool:
    return query_rope is not None and query_rope.shape[-1] == 0


def _triton_operands(
    query: Tensor,
    kv_indices: Tensor,
    attention_sink: Tensor | None,
    share_kv: bool,
    sparse_kv: Tensor,
    *optional_pools: Tensor | None,
) -> tuple[Tensor, Tensor, Tensor | None, int, tuple[Tensor | None, ...]]:
    kv_heads = sparse_kv.shape[1]
    pools = (sparse_kv, *optional_pools)
    if share_kv:
        heads = query.shape[1]
        pools = tuple(None if pool is None else pool.expand(-1, heads, -1, -1) for pool in pools)
    sink = None if attention_sink is None else attention_sink.contiguous()
    return query.contiguous(), kv_indices.contiguous(), sink, kv_heads, pools


def _check_forward_operands(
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
    rescale_threshold: float | None = None,
) -> None:
    """Run both operand checks on the forward operator's full argument list."""
    check_inputs(
        query,
        sparse_kv,
        local_kv,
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
    check_fused_inputs(
        query,
        sparse_kv,
        local_kv,
        sliding_window_size,
        backend,
        batch_invariant,
        query_rope,
        sparse_v,
        local_v,
        has_work=sliding_window_size != 0 or kv_indices.shape[-1] != 0,
    )
    # With no keys there are no probabilities to save or recompute.
    if needs_backward and not bwd_recompute_p and backend == "triton" and (sliding_window_size or kv_indices.shape[-1]):
        raise ValueError(
            "gather_attn runs on the 'triton' backend here, which always recomputes probabilities in backward and "
            "cannot honor kernel_options['bwd_recompute_p']=False. Omit it, or set 'backend' to 'cute'"
        )
    if rescale_threshold is not None:
        if backend == "triton":
            raise ValueError(
                "gather_attn runs on the 'triton' backend here, which cannot honor "
                f"kernel_options['rescale_threshold']={rescale_threshold!r}. Omit it, or set 'backend' to 'cute'"
            )
        if batch_invariant:
            raise ValueError(
                "gather_attn runs on the 'cute' backend with batch_invariant=True here, which cannot honor "
                f"kernel_options['rescale_threshold']={rescale_threshold!r}. Omit it"
            )
        rope_for_route = None if _empty_rope(query_rope) else query_rope
        if _use_general_cute(query, sparse_kv, sparse_v, rope_for_route, batch_invariant):
            raise ValueError(
                "gather_attn runs on the 'cute' general backend here, which cannot honor "
                f"kernel_options['rescale_threshold']={rescale_threshold!r}. Omit it"
            )
        if rescale_threshold > 0.0:
            if needs_backward:
                raise ValueError(
                    "gather_attn runs on the 'cute' backend with autograd recording here, which requires exact "
                    f"per-block rescaling and cannot honor kernel_options['rescale_threshold']={rescale_threshold!r}. "
                    "Omit it, or pass 0.0"
                )
            if (sliding_window_size or kv_indices.shape[-1]) and not cute._can_delay_rescale(
                query, local_kv, sparse_kv, cu_seqlens
            ):
                raise ValueError(
                    "gather_attn runs on the 'cute' backend here, which cannot honor "
                    f"kernel_options['rescale_threshold']={rescale_threshold!r} (delayed rescaling requires "
                    "1 <= H <= 64 or eligible gather4 inference for 65 <= H <= 128). Omit it, or pass 0.0"
                )
    # The kernels index unexpanded pools by query head, so a wrong flag reads past one-head pools.
    if share_kv != (sparse_kv.shape[1] == 1):
        raise ValueError(f"share_kv must be True exactly when sparse_kv has one KV head, got {share_kv}.")


def gather_attn_forward(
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
    rescale_threshold: float | None = None,
) -> tuple[Tensor, Tensor, list[Tensor | None]]:
    """Run the forward operator on operands that passed ``_check_forward_operands``."""
    with on_tensor_device(query):
        if _empty_rope(query_rope):
            query_rope = sparse_rope = local_rope = None
        head_dim_v = query.shape[-1] if sparse_v is None else sparse_v.shape[-1]
        if sliding_window_size == 0 and kv_indices.shape[-1] == 0:
            output = _output_buffer(query, backend, head_dim_v).zero_()
            lse = _lse_buffer(query, backend)
            if attention_sink is None:
                lse.fill_(float("-inf"))
            else:
                lse.copy_(attention_sink[None, :, None])
            return output, lse, []
        state = ()
        if backend == "cute":
            general_cute = _use_general_cute(query, sparse_kv, sparse_v, query_rope, batch_invariant)
            if batch_invariant or general_cute:
                label = _validate_warpdrive_gather_fwd(
                    query,
                    sparse_kv,
                    head_dim_v,
                    query_rope,
                    batch_invariant=batch_invariant,
                    needs_backward=needs_backward,
                    bwd_recompute_p=bwd_recompute_p,
                )
                try:
                    launch_general_forward = importlib.import_module(
                        "..._warpdrive_batch_invariant", __package__
                    ).gather_forward
                except ImportError as error:
                    if (error.name or "").partition(".")[0] not in ("cutlass", "cuda", "tvm_ffi"):
                        raise
                    raise ValueError(f"{label} needs CuTeDSL (nvidia-cutlass-dsl); use backend='triton'.") from error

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
            triton_forward, triton_backward = _triton_launchers()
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
                launch_forward = partial(triton_forward._launch_forward, autotune=should_autotune(autotune))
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
                    triton_backward._build_index_query_map(kv_indices, sparse_kv.shape[2], cu_seqlens, cu_seqlens_k)
                    if needs_map
                    else (None, None)
                )
        return output, lse, list(state) if needs_backward else []


def _gather_attn_fwd_cuda(*args, **kwargs) -> tuple[Tensor, Tensor, list[Tensor | None]]:
    _check_forward_operands(*args, **kwargs)
    return gather_attn_forward(*args, **kwargs)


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
    with on_tensor_device(query):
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
                dq, dsparse, dlocal, dqr, dsr, dlr, dsink = cute._launch_backward(
                    query,
                    local_kv,
                    sparse_kv,
                    kv_indices,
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
            _, triton_backward = _triton_launchers()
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
            dq, dsparse, dlocal, dqr, dsr, dlr, dsink, dsparse_v, dlocal_v = triton_backward._launch_backward(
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


torch.library.impl("attn_gym::_gather_attn_fwd_v5", "CUDA", _gather_attn_fwd_cuda)
torch.library.impl("attn_gym::_gather_attn_bwd_v4", "CUDA", _gather_attn_bwd_cuda)


def _gather_attn_fwd_metadata(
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
    rescale_threshold: float | None = None,
) -> tuple[Tensor, Tensor, list[Tensor | None]]:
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
            topk = kv_indices.shape[2]
            state = (
                [
                    kv_indices.new_empty((batch, tokens * topk), dtype=torch.int32),
                    kv_indices.new_empty((batch, sparse_tokens + 1), dtype=query_map_offset_dtype(tokens, topk)),
                ]
                if query_rope is None
                else [None, None]
            )
        else:
            effective_window = min(sliding_window_size, tokens)
            width = max((effective_window + kv_indices.shape[2] + 127) // 128 * 128, 128)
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
            no_window = local_kv is None and sliding_window_size == 0
            state = [
                kv,
                None if no_window else kv_indices.new_empty((*prefix, width), dtype=torch.int32),
                None if no_window else cu_q,
                None if no_window else cu_kv,
                None if bwd_recompute_p or empty_pool else query.new_empty((*prefix, heads, width)),
                None
                if bwd_recompute_p or empty_pool
                else query.new_empty((*prefix, width // 128, heads), dtype=torch.float32),
                None if empty_pool else residual,
                kv_rope,
                None if empty_pool else query.new_empty((*prefix, heads), dtype=torch.float32),
                None if empty_pool else query.new_empty((*prefix, heads), dtype=torch.float32),
            ]
    return output, _lse_buffer(query, backend), state


@torch.library.register_fake("attn_gym::_gather_attn_fwd_v5")
def _gather_attn_fwd_fake(*args, **kwargs) -> tuple[Tensor, Tensor, list[Tensor | None]]:
    _check_forward_operands(*args, **kwargs)
    return _gather_attn_fwd_metadata(*args, **kwargs)


@torch.library.register_fake("attn_gym::_gather_attn_bwd_v4")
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


_gather_attn_fwd_op = torch.ops.attn_gym._gather_attn_fwd_v5.default
_gather_attn_bwd_op = torch.ops.attn_gym._gather_attn_bwd_v4.default
