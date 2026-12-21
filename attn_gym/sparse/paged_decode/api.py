from __future__ import annotations

from dataclasses import dataclass
from typing import Literal, TypedDict, overload

import torch
from torch import Tensor

from attn_gym._cu_seqlens import validate_paged_metadata
from attn_gym.types import (
    AuxRequest,
    Impl,
    KernelOptionSpec,
    resolve_impl,
    validate_kernel_options,
)

from .._routing_spec import RoutingSpec, routing_spec
from .._warpdrive_routing import per_kv_head_backend
from .impl import reference
from .ops import decode_op, decode_with_lse_op


class PagedSparseDecodeKernelOptions(TypedDict, total=False):
    batch_invariant: bool
    """Use fixed forward arithmetic shared with batch-invariant gather_attn. Defaults to False."""
    backend: Literal["cute", "triton"]
    """Override the backend. The warpdrive (CuTe) kernel needs an SM100-family GPU, bfloat16,
    head dims that are multiples of 64 with ``head_dim <= 576`` and
    ``head_dim_v <= min(head_dim, 512)``, and 16-byte aligned rows; explicit ``"cute"`` raises
    otherwise or without CuTeDSL. Per-KV-head lists with more than one KV head always use
    warpdrive. For shared lists, with ``batch_invariant=True``, ``backend="cute"`` launches
    the shared native warpdrive batch-invariant kernel (bit-identical to ``gather_attn`` with
    ``backend="cute", batch_invariant=True``); automatic selection with ``batch_invariant=True``
    prefers Triton where supported and falls back to warpdrive where Triton cannot run (such as
    ``head_dim=576/head_dim_v=512``). When ``batch_invariant=False`` and ``backend`` is omitted,
    eligible inputs use warpdrive where Triton cannot run (head dims that are not powers of two,
    such as 576/512, or more than 32 query heads per KV head at ``head_dim = 512``), for
    ``head_dim = 512`` with more than one query row, at least 64 keys per row and 8192 row-keys,
    and for ``head_dim = 128`` prefill that Triton would run as query tiles over at least 2048
    selected entries; everything else, and every input when CuTeDSL is not installed, uses
    Triton (see ``impl/routing.py::auto_selects_warpdrive`` for the measurements)."""


KERNEL_OPTION_SPEC: KernelOptionSpec = {"batch_invariant": (bool, False), "backend": (("cute", "triton"), None)}


@dataclass(frozen=True, slots=True)
class PagedKV:
    """Key/value cache whose sequence-local entries map to physical pages and slots.

    Attributes:
        key_cache: Keys ``[num_pages, page_size, kv_heads, head_dim]``.
        value_cache: Values ``[num_pages, page_size, kv_heads, head_dim_v]``. Latent (MLA)
            caches whose values are a prefix of each key pass a view such as
            ``key_cache[..., :head_dim_v]``; nothing is copied.
        block_table: int32 ``[num_sequences, max_pages]`` physical page ids. Logical entry
            ``e`` of sequence ``s`` lives at page ``block_table[s, e // page_size]``,
            slot ``e % page_size``. These page ids are distinct from the block ids in
            ``paged_sparse_decode``'s ``indices``.
    """

    key_cache: Tensor
    value_cache: Tensor
    block_table: Tensor


@dataclass(frozen=True, slots=True)
class PagedSparseDecodeAux:
    """Optional softmax statistics from :func:`paged_sparse_decode`.

    Attributes:
        lse: Natural-log log-sum-exp of the scaled logits, including the attention sink,
            float32 ``[tokens, heads]``, or None if not requested.
    """

    lse: Tensor | None = None


def _tensors(kv: PagedKV | None) -> tuple[Tensor | None, Tensor | None, Tensor | None]:
    return (None,) * 3 if kv is None else (kv.key_cache, kv.value_cache, kv.block_table)


def _check_operand(name: str, tensor: Tensor, device: torch.device, field: str = "") -> None:
    # Validation runs on every decode call, so callers read query.device once and the full
    # name is formatted only on failure.
    if tensor.device != device:
        raise ValueError(f"{name}{field} must be on the same device as query, got {tensor.device} and {device}.")
    # A last dimension of size 0 or 1 is never strided over, so its stride is irrelevant.
    if tensor.stride(-1) != 1 and tensor.shape[-1] > 1:
        raise ValueError(f"{name}{field} must have a contiguous last dimension.")
    if tensor.requires_grad:
        raise ValueError(f"{name}{field} requires grad, but paged_sparse_decode is forward-only.")


def _validate_source(name: str, kv: PagedKV, query: Tensor, device: torch.device) -> None:
    key_cache, value_cache, block_table = kv.key_cache, kv.value_cache, kv.block_table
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
    _check_operand(name, block_table, device, ".block_table")
    for field, tensor in ((".key_cache", key_cache), (".value_cache", value_cache)):
        if tensor.dtype != query.dtype:
            raise ValueError(f"{name}{field} must have the same dtype as query, got {tensor.dtype} and {query.dtype}.")
        _check_operand(name, tensor, device, field)


def _validate_inputs(
    query: Tensor,
    kv: PagedKV,
    indices: Tensor,
    cu_seqlens_q: Tensor,
    seqused_k: Tensor,
    topk_length: Tensor | None,
    window_kv: PagedKV | None,
    attention_sink: Tensor | None,
    index_block_size: int,
    window_size: int,
) -> RoutingSpec:
    """Validate metadata only: reading tensor contents would synchronize CUDA execution."""
    if type(index_block_size) is not int or index_block_size < 1:
        raise ValueError(f"index_block_size must be a positive Python int, got {index_block_size!r}.")
    if type(window_size) is not int or window_size < 0:
        raise ValueError(f"window_size must be a non-negative Python int, got {window_size!r}.")
    if query.ndim != 3 or min(query.shape[1:]) <= 0:
        raise ValueError(f"query must have shape [tokens, heads, head_dim], got {list(query.shape)}.")
    if not query.is_floating_point():
        raise TypeError(f"query must have a floating-point dtype, got {query.dtype}.")
    device = query.device
    _check_operand("query", query, device)

    validate_paged_metadata(
        cu_seqlens_q,
        seqused_k,
        ("kv.block_table", kv.block_table),
        ("window_kv.block_table", None if window_kv is None else window_kv.block_table),
        device=device,
        reference_name="query",
    )
    _validate_source("kv", kv, query, device)
    if window_kv is not None:
        _validate_source("window_kv", window_kv, query, device)
        if (
            window_kv.key_cache.shape[2] != kv.key_cache.shape[2]
            or window_kv.value_cache.shape[3] != kv.value_cache.shape[3]
        ):
            raise ValueError("window_kv must have the same KV heads and value head_dim as kv.")

    routes = routing_spec(query, kv.key_cache.shape[2], indices, topk_length)
    if indices.dtype != torch.int32:
        raise TypeError(f"indices must be int32, got {indices.dtype}.")
    _check_operand("indices", indices, device)

    if attention_sink is not None:
        if attention_sink.shape != (query.shape[1],):
            raise ValueError(f"attention_sink must have shape [{query.shape[1]}], got {list(attention_sink.shape)}.")
        if attention_sink.dtype not in (query.dtype, torch.float32):
            raise TypeError(f"attention_sink must use the query dtype or float32, got {attention_sink.dtype}.")
        _check_operand("attention_sink", attention_sink, device)
    return routes


@overload
def paged_sparse_decode(
    query: Tensor,
    kv: PagedKV,
    indices: Tensor,
    cu_seqlens_q: Tensor,
    seqused_k: Tensor,
    *,
    topk_length: Tensor | None = None,
    index_block_size: int = 1,
    window_size: int = 0,
    window_kv: PagedKV | None = None,
    attention_sink: Tensor | None = None,
    scale: float | None = None,
    impl: Impl | str = Impl.FUSED,
    kernel_options: PagedSparseDecodeKernelOptions | None = None,
    return_aux: None = ...,
) -> Tensor: ...


@overload
def paged_sparse_decode(
    query: Tensor,
    kv: PagedKV,
    indices: Tensor,
    cu_seqlens_q: Tensor,
    seqused_k: Tensor,
    *,
    topk_length: Tensor | None = None,
    index_block_size: int = 1,
    window_size: int = 0,
    window_kv: PagedKV | None = None,
    attention_sink: Tensor | None = None,
    scale: float | None = None,
    impl: Impl | str = Impl.FUSED,
    kernel_options: PagedSparseDecodeKernelOptions | None = None,
    return_aux: AuxRequest,
) -> tuple[Tensor, PagedSparseDecodeAux]: ...


def paged_sparse_decode(
    query: Tensor,
    kv: PagedKV,
    indices: Tensor,
    cu_seqlens_q: Tensor,
    seqused_k: Tensor,
    *,
    topk_length: Tensor | None = None,
    index_block_size: int = 1,
    window_size: int = 0,
    window_kv: PagedKV | None = None,
    attention_sink: Tensor | None = None,
    scale: float | None = None,
    impl: Impl | str = Impl.FUSED,
    kernel_options: PagedSparseDecodeKernelOptions | None = None,
    return_aux: AuxRequest | None = None,
) -> Tensor | tuple[Tensor, PagedSparseDecodeAux]:
    """Attend decode queries to selected entries of a paged cache plus a causal window.

    Each query row attends to two key sets in one softmax:

    - **Sparse set:** each block id ``b`` in the selected prefix selects the
      ``index_block_size`` consecutive logical entries starting at ``b * index_block_size``
      in ``kv``. Negative block ids are padding. Repeated selections retain their multiplicity.
    - **Window set:** positions ``window_start`` through ``p`` (inclusive) of the window
      source, where ``p`` is the query position and
      ``window_start = max(p + 1 - window_size, 0)`` before shared-source alignment.

    The window source is ``window_kv`` when supplied, otherwise ``kv``:

    - **Shared source:** round ``window_start`` down to a multiple of ``index_block_size``
      and discard sparse entries at or after that boundary. This removes sparse/window
      overlap, not duplicate sparse selections. The window includes the causal part of the
      query's incomplete block even when ``window_size=0``; an indexer selecting only complete
      blocks cannot supply that part.
    - **Separate sources:** do not align the window start or filter sparse entries by query
      position. The caller (usually the indexer) is responsible for sparse causality.
      Sparse and window entries contribute separately, even if the sources alias.

    A sequence's queries are its last tokens: query ``i`` (zero-based) of a sequence with
    ``n`` queries and ``k = seqused_k[s]`` keys has position ``p = k - n + i`` in the window
    source. Negative positions have no keys, including sparse keys. Rows at or beyond
    ``cu_seqlens_q[-1]`` produce undefined output. A row with no keys returns zeros; its LSE
    is the sink logit if supplied, otherwise ``-inf``.

    Forward-only: inputs must not require grad, and the output carries no autograd history.

    Args:
        query: Queries ``[tokens, heads, head_dim]``. Each KV head serves a consecutive group
            of ``heads // kv_heads`` query heads; ``heads`` must be divisible by ``kv_heads``.
        kv: Paged source that ``indices`` address. See :class:`PagedKV`.
        indices: int32 sequence-local block IDs with a contiguous last dimension,
            [N, K] shared across heads or [N, Hkv, K] with one list per KV head and
            its query group. For Hkv > 1, fused per-head lists use the CuTe backend;
            Hkv = 1 is equivalent to shared routing.
        cu_seqlens_q: Contiguous int32 ``[num_sequences + 1]`` packed query offsets.
        seqused_k: Contiguous int32 ``[num_sequences]`` key count per sequence within the
            window source, including the current queries; it determines their positions.
        topk_length: Optional contiguous int32 on query.device shaped like indices
            without K, or [N] shared across routes. Clamp to [0, K] and read only this
            prefix of slots before filtering IDs or expanding blocks. Holes consume
            slots and duplicates count separately. Defaults to K.
        index_block_size: Number of consecutive logical entries selected by one block id.
        window_size: Requested number of trailing positions in the window set, before
            shared-source alignment. Zero disables the window except for the incomplete block
            of a shared source described above.
        window_kv: Optional separate paged source for the window set, with the same KV heads
            and head dims as ``kv``.
        attention_sink: Optional per-head logit ``[heads]`` (query dtype or float32) that adds
            ``exp(sink)`` to the softmax denominator and contributes no value. It is not
            scaled.
        scale: Positive logit multiplier. Defaults to ``1 / sqrt(head_dim)``.
        impl: ``Impl.FUSED`` (default) runs the Triton kernel, or the warpdrive kernel on the
            SM100-family inputs ``kernel_options["backend"]`` describes.
            ``Impl.REFERENCE`` runs eager PyTorch on CPU or CUDA.
        kernel_options: ``{"batch_invariant": True}`` uses fixed tiles without
            split reductions, independent of batch size and graph padding. It preserves
            output/LSE bits and matches batch-invariant ``gather_attn`` for the same
            ordered selected tokens followed by the window, Q/K/V, scale and sink.
            Triton supports power-of-two head dimensions <= 512; ``backend='cute'`` on
            SM100-family GPUs supports BF16 64-aligned ``head_dim <= 576`` and
            ``head_dim_v <= min(head_dim, 512)`` (auto-selected where Triton cannot run, such as
            ``head_dim=576/head_dim_v=512``) with block-table capacities < 2**31. The expanded
            selection width (``indices.shape[-1] * index_block_size``) must fit in int32 for
            nonempty launches.
            Defaults to False. The guarantee assumes one GPU model and software stack.
            ``{"backend": "cute" | "triton"}`` selects the fused backend. Reference validates
            and ignores these options.
        return_aux: If None (default), return only the output. If an AuxRequest, return
            ``(output, PagedSparseDecodeAux)`` with the requested outputs.

    Returns:
        The output ``[tokens, heads, head_dim_v]`` in the query dtype, or a tuple of it and
        ``PagedSparseDecodeAux`` when ``return_aux`` is given.
    """
    selected_impl = resolve_impl(impl)
    options = validate_kernel_options(kernel_options, KERNEL_OPTION_SPEC, op_name="paged_sparse_decode")
    routes = _validate_inputs(
        query,
        kv,
        indices,
        cu_seqlens_q,
        seqused_k,
        topk_length,
        window_kv,
        attention_sink,
        index_block_size,
        window_size,
    )
    indices, topk_length = routes.indices, routes.topk_length
    if scale is None:
        scale = query.shape[-1] ** -0.5
    if not scale > 0:
        raise ValueError(f"scale must be greater than 0, got {scale}.")

    return_lse = return_aux is not None and return_aux.lse
    with torch.no_grad():
        if selected_impl is Impl.REFERENCE:
            out, lse = reference.paged_sparse_decode(
                query,
                kv,
                indices,
                cu_seqlens_q,
                seqused_k,
                topk_length,
                window_kv,
                attention_sink,
                index_block_size=index_block_size,
                window_size=window_size,
                scale=scale,
            )
        else:
            if not query.is_cuda:
                raise ValueError("The fused paged_sparse_decode requires CUDA tensors.")
            args = (
                query,
                *_tensors(kv),
                indices,
                cu_seqlens_q,
                seqused_k,
                topk_length,
                *_tensors(window_kv),
                attention_sink,
                index_block_size,
                window_size,
                scale,
            )
            backend = options["backend"]
            if routes.num_routes > 1:
                backend = per_kv_head_backend(backend)
            flags = {"batch_invariant": options["batch_invariant"], "backend": backend}
            if return_lse:
                out, lse = decode_with_lse_op(*args, **flags)
            else:
                out, lse = decode_op(*args, **flags), None

    if return_aux is None:
        return out
    return out, PagedSparseDecodeAux(lse=lse if return_lse else None)
