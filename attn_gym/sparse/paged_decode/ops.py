"""Opaque CUDA operators keep launch setup out of ``torch.compile`` tracing.

Schemas and fake implementations register at import time. Tracing uses output metadata only;
execution passes real tensors to the warpdrive or Triton launcher, which chooses the grid and
scratch sizes.
"""

from __future__ import annotations

import importlib

import torch
from torch import Tensor

from .._routing_spec import paged_bi_sizes, routing_spec
from .._warpdrive_routing import bi_unsupported_reason
from .impl import routing

# Top-level packages whose absence means CuTeDSL is not installed (or not importable).
_CUTEDSL_PACKAGES = frozenset(("cutlass", "cuda", "tvm_ffi"))

_SCHEMA_ARGS = (
    "(Tensor query, Tensor key_cache, Tensor value_cache, Tensor block_table, Tensor indices,"
    " Tensor cu_seqlens_q, Tensor seqused_k, Tensor? topk_length, Tensor? window_key_cache,"
    " Tensor? window_value_cache, Tensor? window_block_table, Tensor? attention_sink,"
    " int index_block_size, int window_size, float scale,"
    " *, bool batch_invariant=False, str? backend=None)"
)
# Separate schemas let tracing know the output structure without an optional Tensor result.
torch.library.define("attn_gym::paged_sparse_decode", _SCHEMA_ARGS + " -> Tensor")
torch.library.define("attn_gym::paged_sparse_decode_with_lse", _SCHEMA_ARGS + " -> (Tensor, Tensor)")


def _warpdrive_module(*, required: bool):
    """Import the CuTeDSL kernel module once routing chose it; None without CuTeDSL unless required."""
    try:
        return importlib.import_module(".impl.warpdrive", __package__)
    except ImportError as error:
        if (error.name or "").partition(".")[0] not in _CUTEDSL_PACKAGES:
            raise
        if required:
            raise ValueError(
                "backend='cute' paged_sparse_decode needs CuTeDSL (nvidia-cutlass-dsl); use impl='reference'."
            ) from error
        return None


def _warpdrive_bi_module(*, required: bool):
    """Import the native warpdrive batch-invariant module lazily."""
    try:
        return importlib.import_module(".._warpdrive_batch_invariant", __package__)
    except ImportError as error:
        if (error.name or "").partition(".")[0] not in _CUTEDSL_PACKAGES:
            raise
        if required:
            raise ValueError(
                "backend='cute' paged_sparse_decode needs CuTeDSL (nvidia-cutlass-dsl); use impl='reference'."
            ) from error
        return None


def _decode_cuda(
    query: Tensor,
    key: Tensor,
    value: Tensor,
    table: Tensor,
    indices: Tensor,
    cu_q: Tensor,
    used: Tensor,
    topk_length: Tensor | None,
    window_key: Tensor | None,
    window_value: Tensor | None,
    window_table: Tensor | None,
    sink: Tensor | None,
    index_block_size: int,
    window_size: int,
    scale: float,
    *,
    return_lse: bool,
    batch_invariant: bool = False,
    backend: str | None = None,
) -> tuple[Tensor, Tensor | None]:
    if indices.ndim != 2:
        routes = routing_spec(query, key.shape[2], indices, topk_length)
        indices, topk_length = routes.indices, routes.topk_length
    kv = key, value, table
    # An explicitly supplied window is a distinct source even when its tensors alias KV.
    shared_window = window_key is None
    # An unused separate cache must not force wide addressing or a new specialization.
    window_kv = kv if shared_window or window_size == 0 else (window_key, window_value, window_table)
    args = (query, kv, indices, cu_q, used, topk_length, window_kv, sink, index_block_size, window_size, scale)
    with torch.cuda.device(query.get_device()):
        if batch_invariant and (
            backend == "cute"
            or (
                backend is None
                and routing.triton_unsupported_reason(query, value, key.shape[2], register_tile=False) is not None
            )
        ):
            reason = bi_unsupported_reason(query, query.shape[-1], value.shape[-1], 0, key.shape[2])
            if reason is None:
                wd_bi = _warpdrive_bi_module(required=backend == "cute")
                if wd_bi is not None:
                    return wd_bi.paged_forward(*args, shared_window=shared_window, return_lse=return_lse)
            elif backend == "cute":
                raise ValueError(f"backend='cute' batch_invariant paged_sparse_decode {reason}; use impl='reference'.")
        if not batch_invariant and backend != "triton":
            reason = routing.warpdrive_unsupported_reason(
                query, kv, indices, None if shared_window else window_kv, index_block_size
            )
            if reason is not None and backend == "cute":
                raise ValueError(f"backend='cute' paged_sparse_decode {reason}; use impl='reference'.")
            if backend == "cute" or (
                reason is None
                and routing.auto_selects_warpdrive(query, kv, indices, index_block_size, window_size, shared_window)
            ):
                warpdrive = _warpdrive_module(required=backend == "cute")
                if warpdrive is not None:
                    return warpdrive.paged_sparse_decode_warpdrive(
                        *args, shared_window=shared_window, return_lse=return_lse
                    )
        reason = routing.triton_unsupported_reason(query, value, key.shape[2], register_tile=not batch_invariant)
        if reason is not None:
            raise ValueError(f"The fused paged_sparse_decode {reason}; use impl='reference'.")
        if batch_invariant:
            from .._batch_invariant import paged_forward
        else:
            from .impl.triton import paged_sparse_decode as paged_forward

        return paged_forward(*args, shared_window=shared_window, return_lse=return_lse)


torch.library.impl(
    "attn_gym::paged_sparse_decode",
    "CUDA",
    lambda *args, **kwargs: _decode_cuda(*args, return_lse=False, **kwargs)[0],
)
torch.library.impl(
    "attn_gym::paged_sparse_decode_with_lse",
    "CUDA",
    lambda *args, **kwargs: _decode_cuda(*args, return_lse=True, **kwargs),
)


@torch.library.register_fake("attn_gym::paged_sparse_decode")
def _decode_fake(
    query,
    key_cache,
    value_cache,
    block_table,
    indices,
    cu_q,
    used,
    topk_length,
    window_key,
    window_value,
    window_table,
    sink,
    index_block_size,
    window_size,
    scale,
    *,
    batch_invariant=False,
    backend=None,
) -> torch.Tensor:
    if indices.ndim != 2:
        routes = routing_spec(query, key_cache.shape[2], indices, topk_length)
        if routes.num_routes > 1:
            kv = key_cache, value_cache, block_table
            window_kv = None if window_key is None or not window_size else (window_key, window_value, window_table)
            # With automatic dispatch, CuTe constraints apply only when Triton cannot run.
            require_cute = backend == "cute"
            if not require_cute:
                reason = routing.triton_unsupported_reason(
                    query, value_cache, key_cache.shape[2], register_tile=not batch_invariant
                )
                if reason is not None and backend == "triton":
                    raise ValueError(f"The fused paged_sparse_decode {reason}; use impl='reference'.")
                require_cute = reason is not None
            if require_cute:
                if batch_invariant:
                    reason = bi_unsupported_reason(query, query.shape[-1], value_cache.shape[-1], 0, key_cache.shape[2])
                else:
                    reason = routing.warpdrive_unsupported_reason(
                        query, kv, indices, window_kv, index_block_size, check_pointer=False
                    )
                if reason is not None:
                    raise ValueError(f"backend='cute' paged_sparse_decode {reason}; use impl='reference'.")
            if batch_invariant and query.shape[0] and used.numel():
                paged_bi_sizes(indices, index_block_size, kv, window_kv or kv, allow_wide_entries=not require_cute)
    return query.new_empty(*query.shape[:2], value_cache.shape[-1])


@torch.library.register_fake("attn_gym::paged_sparse_decode_with_lse")
def _decode_with_lse_fake(query, *args, batch_invariant=False, backend=None) -> tuple[torch.Tensor, torch.Tensor]:
    out = _decode_fake(query, *args, batch_invariant=batch_invariant, backend=backend)
    return out, query.new_empty(query.shape[:2], dtype=torch.float32)


decode_op = torch.ops.attn_gym.paged_sparse_decode.default
decode_with_lse_op = torch.ops.attn_gym.paged_sparse_decode_with_lse.default
