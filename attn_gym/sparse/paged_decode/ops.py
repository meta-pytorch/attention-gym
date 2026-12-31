"""Opaque CUDA operators keep launch setup out of ``torch.compile`` tracing.

Schemas and fake implementations register at import time. Tracing uses output metadata only;
execution passes real tensors to the warpdrive or Triton launcher, which chooses the grid and
scratch sizes. The CUDA implementation and the fake both run :func:`check_inputs`, so raw
operator callers are checked like the public API.
"""

from __future__ import annotations

import functools
import importlib
from collections.abc import Callable

import torch
from torch import Tensor

from attn_gym._backends.arch import device_runs_sm100_kernels
from attn_gym._cu_seqlens import validate_paged_metadata
from attn_gym.utils import cdiv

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


def _check_operand(name: str, tensor: Tensor, device: torch.device) -> None:
    # Validation runs on every decode call, so callers read query.device once and the full
    # name is formatted only on failure.
    if tensor.device != device:
        raise ValueError(f"{name} must be on the same device as query, got {tensor.device} and {device}.")
    # A last dimension of size 0 or 1 is never strided over, so its stride is irrelevant.
    if tensor.stride(-1) != 1 and tensor.shape[-1] > 1:
        raise ValueError(f"{name} must have a contiguous last dimension.")
    if tensor.requires_grad:
        raise ValueError(f"{name} requires grad, but paged_sparse_decode is forward-only.")


def _check_source(
    name: str,
    key_cache: Tensor,
    value_cache: Tensor,
    block_table: Tensor,
    query: Tensor,
    device: torch.device,
    unit_table_stride: bool,
) -> None:
    if key_cache.ndim != 4 or value_cache.ndim != 4:
        raise ValueError(
            f"{name}.key_cache and {name}.value_cache must have shapes "
            "[num_pages, page_size, kv_heads, head_dim], got "
            f"{list(key_cache.shape)} and {list(value_cache.shape)}."
        )
    if value_cache.shape[:3] != key_cache.shape[:3]:
        raise ValueError(
            f"{name}.value_cache must match {name}.key_cache in pages, page size, and heads, "
            f"got {list(value_cache.shape)} and {list(key_cache.shape)}."
        )
    if key_cache.shape[3] != query.shape[2]:
        raise ValueError(f"{name}.key_cache head_dim must match query, got {key_cache.shape[3]} and {query.shape[2]}.")
    if min(key_cache.shape[1:]) <= 0 or value_cache.shape[3] <= 0:
        raise ValueError(f"{name} caches must have positive page size, heads, and head dims.")
    if query.shape[1] % key_cache.shape[2] != 0:
        raise ValueError(
            f"query heads ({query.shape[1]}) must be a multiple of {name} KV heads ({key_cache.shape[2]})."
        )
    # validate_paged_metadata owns the table's shape, dtype and device, and skips a missing one.
    if block_table is None:
        raise ValueError(f"{name}.block_table must be a tensor.")
    if unit_table_stride and block_table.stride(-1) != 1 and block_table.shape[-1] > 1:
        raise ValueError(f"{name}.block_table must have a contiguous last dimension.")
    for field, tensor in ((".key_cache", key_cache), (".value_cache", value_cache)):
        if tensor.dtype != query.dtype:
            raise ValueError(f"{name}{field} must have the same dtype as query, got {tensor.dtype} and {query.dtype}.")
        _check_operand(name + field, tensor, device)


def _shown(value: object) -> object:
    """Name a non-int argument by type: formatting a CUDA scalar tensor would synchronize."""
    return value if type(value) is int else type(value).__name__


def check_scalar_types(index_block_size: int, window_size: int) -> None:
    """Check the integer arguments' types; public calls run it before the schema converts them,
    and ``check_inputs`` checks their values."""
    if type(index_block_size) is not int:
        raise ValueError(f"index_block_size must be a positive Python int, got {_shown(index_block_size)}.")
    if type(window_size) is not int:
        raise ValueError(f"window_size must be a non-negative Python int, got {_shown(window_size)}.")


def check_inputs(
    query: Tensor,
    key_cache: Tensor,
    value_cache: Tensor,
    block_table: Tensor,
    indices: Tensor,
    cu_seqlens_q: Tensor,
    seqused_k: Tensor,
    topk_length: Tensor | None,
    window_key_cache: Tensor | None,
    window_value_cache: Tensor | None,
    window_block_table: Tensor | None,
    attention_sink: Tensor | None,
    index_block_size: int,
    window_size: int,
    scale: float,
    *,
    fused: bool,
    batch_invariant: bool = False,
    backend: str | None = None,
) -> None:
    """Check an implementation's contract from metadata only: reading tensor contents would
    synchronize CUDA execution. The reference passes ``fused=False``. The integers have the types
    ``check_scalar_types`` checks."""
    if index_block_size < 1:
        raise ValueError(f"index_block_size must be a positive Python int, got {index_block_size}.")
    if window_size < 0:
        raise ValueError(f"window_size must be a non-negative Python int, got {window_size}.")
    if not scale > 0:
        raise ValueError(f"scale must be greater than 0, got {scale}.")
    if query.ndim != 3 or min(query.shape[1:]) <= 0:
        raise ValueError(f"query must have shape [tokens, heads, head_dim], got {list(query.shape)}.")
    if not query.is_floating_point():
        raise TypeError(f"query must have a floating-point dtype, got {query.dtype}.")
    device = query.device
    _check_operand("query", query, device)

    validate_paged_metadata(
        cu_seqlens_q,
        seqused_k,
        ("kv.block_table", block_table),
        ("window_kv.block_table", window_block_table),
        device=device,
        reference_name="query",
    )
    # Only the batch-invariant and reference paths read tables through both strides.
    unit_table_stride = fused and not batch_invariant
    _check_source("kv", key_cache, value_cache, block_table, query, device, unit_table_stride)
    if not (window_key_cache is None) == (window_value_cache is None) == (window_block_table is None):
        raise ValueError("window_key_cache, window_value_cache and window_block_table must be given together.")
    if window_key_cache is not None:
        _check_source(
            "window_kv", window_key_cache, window_value_cache, window_block_table, query, device, unit_table_stride
        )
        if window_key_cache.shape[2] != key_cache.shape[2] or window_value_cache.shape[3] != value_cache.shape[3]:
            raise ValueError("window_kv must have the same KV heads and value head_dim as kv.")

    if indices.ndim != 2 or indices.shape[0] != query.shape[0]:
        raise ValueError(f"indices must have shape [{query.shape[0]}, topk], got {list(indices.shape)}.")
    if topk_length is not None and topk_length.shape != (query.shape[0],):
        raise ValueError(f"topk_length must have shape [{query.shape[0]}], got {list(topk_length.shape)}.")
    for name, tensor in (("indices", indices), ("topk_length", topk_length)):
        if tensor is None:
            continue
        if tensor.dtype != torch.int32:
            raise TypeError(f"{name} must be int32, got {tensor.dtype}.")
        _check_operand(name, tensor, device)

    if attention_sink is not None:
        if attention_sink.shape != (query.shape[1],):
            raise ValueError(f"attention_sink must have shape [{query.shape[1]}], got {list(attention_sink.shape)}.")
        if attention_sink.dtype not in (query.dtype, torch.float32):
            raise TypeError(f"attention_sink must use the query dtype or float32, got {attention_sink.dtype}.")
        _check_operand("attention_sink", attention_sink, device)

    if fused:
        if backend not in (None, "cute", "triton"):
            raise ValueError(f"paged_sparse_decode backend must be None, 'cute' or 'triton', got {backend!r}.")
        if backend == "cute":
            if batch_invariant:
                bi_reason = bi_unsupported_reason(query, query.shape[-1], value_cache.shape[-1], 0, key_cache.shape[2])
                if bi_reason is not None:
                    triton_ok = (
                        routing.triton_unsupported_reason(query, value_cache, key_cache.shape[2], register_tile=False)
                        is None
                    )
                    fallback = "backend='triton'" if triton_ok else "impl='reference'"
                    raise ValueError(f"backend='cute' batch_invariant paged_sparse_decode {bi_reason}; use {fallback}.")
                if query.shape[0] and seqused_k.shape[0]:
                    wkey = key_cache if window_key_cache is None or window_size == 0 else window_key_cache
                    wtable = block_table if window_block_table is None or window_size == 0 else window_block_table
                    if (
                        block_table.shape[1] * key_cache.shape[1] > routing.INT32_LIMIT
                        or wtable.shape[1] * wkey.shape[1] > routing.INT32_LIMIT
                    ):
                        raise ValueError(
                            "backend='cute' batch_invariant paged_sparse_decode needs block-table capacities < 2**31."
                        )
                    if indices.shape[1] * index_block_size > routing.INT32_LIMIT:
                        raise ValueError(
                            "backend='cute' batch_invariant paged_sparse_decode: topk * index_block_size must fit in int32."
                        )
            else:
                shared_window = window_key_cache is None
                window_kv = (
                    None
                    if shared_window or window_size == 0
                    else (window_key_cache, window_value_cache, window_block_table)
                )
                is_fake = isinstance(query, torch._subclasses.FakeTensor) or query.device.type == "meta"
                wd_reason = routing.warpdrive_unsupported_reason(
                    query,
                    (key_cache, value_cache, block_table),
                    indices,
                    window_kv,
                    index_block_size,
                    check_alignment=not is_fake,
                )
                if wd_reason is not None:
                    raise ValueError(f"backend='cute' paged_sparse_decode {wd_reason}; use backend='triton'.")
        if query.dtype not in (torch.float16, torch.bfloat16):
            raise ValueError(f"The fused paged_sparse_decode needs float16 or bfloat16 inputs, got {query.dtype}.")
        head_dim, head_dim_v = query.shape[-1], value_cache.shape[-1]
        kv_heads = key_cache.shape[2]
        triton_reason = routing.triton_unsupported_reason(
            query, value_cache, kv_heads, register_tile=not batch_invariant
        )
        warpdrive_dims = (
            query.dtype == torch.bfloat16
            and head_dim % routing.TILE_K == 0
            and head_dim <= 576
            and head_dim_v % routing.TILE_K == 0
            and head_dim_v <= min(head_dim, 512)
        )
        can_auto_warpdrive = (
            backend is None and warpdrive_dims and query.is_cuda and device_runs_sm100_kernels(query.device)
        )
        if backend != "cute" and triton_reason is not None and not can_auto_warpdrive:
            if backend == "triton":
                raise ValueError(
                    f"paged_sparse_decode runs on the 'triton' backend here, which {triton_reason}; "
                    "use backend='cute' or impl='reference'."
                )
            raise ValueError(f"The fused paged_sparse_decode {triton_reason}; use impl='reference'.")
            raise ValueError(f"The fused paged_sparse_decode {triton_reason}; use impl='reference'.")
        # KV heads are grid Y. Grid Z in _batch_invariant uses _head_tile = 16 for both fused dtypes.
        grid_heads = kv_heads * cdiv(query.shape[1] // kv_heads, 16) if batch_invariant else kv_heads
        if backend != "cute" and grid_heads > 65535 and query.shape[0] and seqused_k.shape[0]:
            raise ValueError(
                f"The fused paged_sparse_decode needs at most 65535 {'16-head tiles' if batch_invariant else 'KV heads'}, "
                f"the CUDA grid Y/Z limit, got {grid_heads}; use impl='reference'."
            )


@functools.cache
def _forward(batch_invariant: bool) -> Callable[..., tuple[Tensor, Tensor | None]]:
    # Triton is optional, so the launchers import on first use.
    if batch_invariant:
        from .._batch_invariant import paged_forward

        return paged_forward
    from .impl.triton import paged_sparse_decode

    return paged_sparse_decode


def _warpdrive_module(*, required: bool):
    """Import the CuTeDSL kernel module once routing chose it; None without CuTeDSL unless required."""
    try:
        return importlib.import_module(".impl.warpdrive", __package__)
    except ImportError as error:
        if (error.name or "").partition(".")[0] not in _CUTEDSL_PACKAGES:
            raise
        if required:
            raise ValueError(
                "backend='cute' paged_sparse_decode needs CuTeDSL (nvidia-cutlass-dsl); use backend='triton'."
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
                "backend='cute' paged_sparse_decode needs CuTeDSL (nvidia-cutlass-dsl); use backend='triton'."
            ) from error
        return None


def decode(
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
    """The CUDA operators' implementation."""
    check_inputs(
        query,
        key,
        value,
        table,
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
        fused=True,
        batch_invariant=batch_invariant,
        backend=backend,
    )
    kv = key, value, table
    # An explicitly supplied window is a distinct source even when its tensors alias KV.
    shared_window = window_key is None
    # An unused separate cache must not force wide addressing or a new specialization.
    window_kv = kv if shared_window or window_size == 0 else (window_key, window_value, window_table)
    args = (query, kv, indices, cu_q, used, topk_length, window_kv, sink, index_block_size, window_size, scale)
    with torch.cuda.device(query.get_device()):
        if batch_invariant:
            triton_reason = routing.triton_unsupported_reason(query, value, key.shape[2], register_tile=False)
            if backend == "cute" or (backend is None and triton_reason is not None):
                reason = bi_unsupported_reason(query, query.shape[-1], value.shape[-1], 0, key.shape[2])
                if reason is None:
                    wd_bi = _warpdrive_bi_module(required=backend == "cute")
                    if wd_bi is not None:
                        return wd_bi.paged_forward(*args, shared_window=shared_window, return_lse=return_lse)
                elif backend == "cute":
                    fallback = "backend='triton'" if triton_reason is None else "impl='reference'"
                    raise ValueError(f"backend='cute' batch_invariant paged_sparse_decode {reason}; use {fallback}.")
        if not batch_invariant and backend != "triton":
            reason = routing.warpdrive_unsupported_reason(
                query, kv, indices, None if shared_window else window_kv, index_block_size
            )
            if reason is not None and backend == "cute":
                raise ValueError(f"backend='cute' paged_sparse_decode {reason}; use backend='triton'.")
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
        return _forward(batch_invariant)(*args, shared_window=shared_window, return_lse=return_lse)


torch.library.impl(
    "attn_gym::paged_sparse_decode",
    "CUDA",
    lambda *args, **kwargs: decode(*args, return_lse=False, **kwargs)[0],
)
torch.library.impl(
    "attn_gym::paged_sparse_decode_with_lse",
    "CUDA",
    lambda *args, **kwargs: decode(*args, return_lse=True, **kwargs),
)


@torch.library.register_fake("attn_gym::paged_sparse_decode")
def _decode_fake(query, key_cache, value_cache, *args, batch_invariant=False, backend=None) -> torch.Tensor:
    check_inputs(query, key_cache, value_cache, *args, fused=True, batch_invariant=batch_invariant, backend=backend)
    return query.new_empty(*query.shape[:2], value_cache.shape[-1])


@torch.library.register_fake("attn_gym::paged_sparse_decode_with_lse")
def _decode_with_lse_fake(query, *args, batch_invariant=False, backend=None) -> tuple[torch.Tensor, torch.Tensor]:
    return _decode_fake(query, *args, batch_invariant=batch_invariant, backend=backend), query.new_empty(
        query.shape[:2], dtype=torch.float32
    )


decode_op = torch.ops.attn_gym.paged_sparse_decode.default
decode_with_lse_op = torch.ops.attn_gym.paged_sparse_decode_with_lse.default
