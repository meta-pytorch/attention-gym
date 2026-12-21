from __future__ import annotations

import sys
from dataclasses import dataclass
from typing import Literal, NamedTuple, overload

import torch
from torch import Tensor

from attn_gym._cu_seqlens import validate_cu_seqlens_pair
from attn_gym.types import (
    TUNING_OPTION_SPEC,
    AuxRequest,
    Impl,
    KernelOptionSpec,
    TuningOptions,
    resolve_impl,
    validate_kernel_options,
)

from .._routing_spec import RoutingSpec, routing_spec
from .._warpdrive_routing import general_unsupported_reason, is_mla_cute_shape, per_kv_head_backend
from .impl import gather_attn as fused_gather_attn
from .impl.routing import (
    grouped_schedule_violation,
    require_grouped_schedule,
    shared_kv_schedule_supported,
    uses_grouped_schedule,
)


class RopePair(NamedTuple):
    """Latent and already-rotated RoPE tensors, kept as separate operands."""

    latent: Tensor
    rope: Tensor


AttentionInput = Tensor | tuple[Tensor, Tensor]


class GatherAttnKernelOptions(TuningOptions, total=False):
    """Fused ``gather_attn`` backend options, validated and then ignored by ``Impl.REFERENCE``.

    ``autotune`` applies to the Triton kernels, whose candidates differ in floating-point
    order. CuTe selects a schedule without tuning.
    """

    backend: Literal["cute", "triton"]
    """Override the backend; omit it to prefer eligible CuTe calls, otherwise Triton.
    Per-KV-head lists with more than one KV head require CuTe and never fall back to Triton.
    Both backends support deterministic backward (bitwise-deterministic warpdrive reduction
    for CuTe, output-owned reduction for Triton). Explicit requests are honored; execution
    failures are never retried on another backend."""

    bwd_recompute_p: bool
    """Defaults to ``True``: CuTe backward recomputes attention probabilities. ``False`` saves
    them in forward instead (BF16, tokens x heads x keys, with backend padding) on the dedicated
    CuTe MLA path; general CuTe training requires ``True``. Triton always recomputes and ignores
    this option."""

    rescale_threshold: float
    """Maximum rise in log2 units before eligible CuTe inference rescales its accumulator.
    Accepts finite nonnegative float64-range numbers (``0.0 <= T <= sys.float_info.max``).
    Defaults to 6.0 (FlashMLA); use 0.0 for exact per-block rescaling and the sequential
    two-CTA QK reduction (eligible ``T > 0`` gather4 inference also sums two 256-wide QK
    partials per key). Training, saved P, batch-invariant calls, Triton and the reference
    validate this option but never delay rescaling.

    In a GB300 prototype sweep, 6.0 matched FA4's 8.0 throughput while giving four times
    the BF16 headroom. In a power-of-two sweep with m equal same-sign payloads at integer
    rise T, the finite limit was BF16max / (m * 2**T) (first overflowing powers of two at
    T=6: 2**122 for one payload and 2**112 for 1024).
    """

    batch_invariant: bool
    """Use fixed forward arithmetic, independent of batching and packing.
    Defaults to False. Preserves output/LSE bits for the same ordered keys, sink and scale
    on one GPU model/software stack (including bit-identical parity with ``paged_sparse_decode``
    under the same backend). Supports both Triton (default for shared lists) and native warpdrive CuTe
    (``backend="cute"`` on SM100-family GPUs for BF16 64-aligned head dims). The fixed forward
    never tunes. Fused backward raises because packing can change its reduction order."""


KERNEL_OPTION_SPEC: KernelOptionSpec = {
    **TUNING_OPTION_SPEC,
    "backend": (("cute", "triton"), None),
    "bwd_recompute_p": (bool, True),
    "rescale_threshold": (float, 6.0),
    "batch_invariant": (bool, False),
}


def _split_input(value: AttentionInput, name: str) -> tuple[Tensor, Tensor | None]:
    if isinstance(value, Tensor):
        return value, None
    if not isinstance(value, tuple) or len(value) != 2 or not all(isinstance(tensor, Tensor) for tensor in value):
        raise TypeError(f"{name} must be a Tensor or a (latent, rope) tensor pair.")
    return value


@dataclass(frozen=True, slots=True)
class GatherAttnAux:
    """Auxiliary outputs returned by gather_attn when requested.

    Attributes:
        lse: Sink-inclusive log-sum-exp values with shape
            (batch_size, num_heads, sequence_length), or None if not requested.
            Fused implementations return nondifferentiable float32 LSE.
    """

    lse: Tensor | None = None


def _validate_inputs(
    query: Tensor,
    local_kv: Tensor | None,
    sparse_kv: Tensor,
    kv_indices: Tensor,
    attention_sink: Tensor | None,
    sliding_window_size: int,
    cu_seqlens: Tensor | None,
    cu_seqlens_k: Tensor | None,
    local_v: Tensor | None = None,
    sparse_v: Tensor | None = None,
    *,
    allow_empty_work: bool = False,
) -> RoutingSpec:
    """Validate tensor metadata without reading values or skipping compiled callers."""
    if type(sliding_window_size) is not int:
        raise TypeError(f"sliding_window_size must be a Python int, got {type(sliding_window_size).__name__}.")

    tensors = {
        "query": query,
        "sparse_kv": sparse_kv,
    }

    if local_kv is not None:
        tensors["local_kv"] = local_kv
    if attention_sink is not None:
        tensors["attention_sink"] = attention_sink
    if sparse_v is None and local_v is not None:
        raise ValueError("local_v and sparse_v must be supplied together")
    if sparse_v is not None and (local_v is None) != (local_kv is None):
        if local_kv is None:
            raise ValueError("local_kv=None requires local_v=None.")
        raise ValueError("local_v and sparse_v must be supplied together")
    if sparse_v is not None:
        tensors["sparse_v"] = sparse_v
    if local_v is not None:
        tensors["local_v"] = local_v

    for name, tensor in tensors.items():
        if not isinstance(tensor, torch.Tensor):
            raise TypeError(f"{name} must be a torch.Tensor, got {type(tensor).__name__}.")

    kv_tensors = {"local_kv": local_kv, "sparse_kv": sparse_kv}
    kv_tensors.update(local_v=local_v, sparse_v=sparse_v)
    for name, tensor in kv_tensors.items():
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

    routes = routing_spec(query, kv_heads, kv_indices)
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
    return routes


def _select_backend(
    query: Tensor,
    attention_sink: Tensor | None,
    share_kv: bool,
    *,
    num_keys: int,
    query_rope: Tensor | None = None,
) -> str:
    """Choose a CUDA backend after public input validation; paired metadata is guarded."""
    # Metadata remains guarded by Dynamo. Only environment capabilities are constant for a
    # compiled graph; tape shapes specialize to the selected backend.
    if num_keys == 0:
        return "triton"

    from .impl import cute as cute_backend

    return "cute" if cute_backend.is_supported(query, attention_sink, share_kv, query_rope) else "triton"


@overload
def gather_attn(
    query: AttentionInput,
    local_kv: AttentionInput | None,
    sparse_kv: AttentionInput,
    kv_indices: Tensor,
    attention_sink: Tensor | None = ...,
    *,
    sliding_window_size: int = ...,
    cu_seqlens: Tensor | None = ...,
    cu_seqlens_k: Tensor | None = ...,
    impl: Impl | str = Impl.FUSED,
    kernel_options: GatherAttnKernelOptions | None = None,
    scale: float | None = None,
    return_aux: None = ...,
    local_v: Tensor | None = None,
    sparse_v: Tensor | None = None,
) -> Tensor: ...


@overload
def gather_attn(
    query: AttentionInput,
    local_kv: AttentionInput | None,
    sparse_kv: AttentionInput,
    kv_indices: Tensor,
    attention_sink: Tensor | None = ...,
    *,
    sliding_window_size: int = ...,
    cu_seqlens: Tensor | None = ...,
    cu_seqlens_k: Tensor | None = ...,
    impl: Impl | str = Impl.FUSED,
    kernel_options: GatherAttnKernelOptions | None = None,
    scale: float | None = None,
    return_aux: AuxRequest,
    local_v: Tensor | None = None,
    sparse_v: Tensor | None = None,
) -> tuple[Tensor, GatherAttnAux]: ...


def gather_attn(
    query: AttentionInput,
    local_kv: AttentionInput | None,
    sparse_kv: AttentionInput,
    kv_indices: Tensor,
    attention_sink: Tensor | None = None,
    *,
    sliding_window_size: int = 512,
    cu_seqlens: Tensor | None = None,
    cu_seqlens_k: Tensor | None = None,
    impl: Impl | str = Impl.FUSED,
    kernel_options: GatherAttnKernelOptions | None = None,
    scale: float | None = None,
    return_aux: AuxRequest | None = None,
    local_v: Tensor | None = None,
    sparse_v: Tensor | None = None,
) -> Tensor | tuple[Tensor, GatherAttnAux]:
    """Attend to selected sparse KV and a causal local window with one softmax.

    For each head at query position t, let M_t be the multiset union of local positions
    max(document_start, t - sliding_window_size + 1) <= j <= t and valid sparse
    selections. Every sparse slot contributes separately, including duplicates;
    local and sparse occurrences are not deduplicated. For each occurrence i::

        z_i = scale * (dot(query.latent, kv_i.latent) + dot(query.rope, kv_i.rope))
        Z = sum_{i in M_t} exp(z_i) + exp(s_h)
        output = sum_{i in M_t} exp(z_i) * v_i / Z
        LSE = log(Z)

    Bare tensors omit the RoPE dot product and use the whole KV tensor as both key
    and value (v_i = kv_i) unless local_v/sparse_v supply separate values. Paired
    inputs default to the latent component as value; the caller has already rotated
    the RoPE components. Query head h reads KV head h // (num_heads // kv_heads), so
    kv_heads = 1 is MQA, kv_heads = num_heads is MHA, and other divisors are GQA. The
    optional sink logit s_h = attention_sink[h] is unscaled and contributes only to the
    denominator and LSE, not the numerator.
    Without a sink, s_h = -inf. When Z = 0, output is defined as zero and LSE as
    -inf. A row with no real keys returns zero even when a sink is present.

    Args:
        query: A floating-point tensor shaped (batch_size, num_heads, sequence_length,
            latent_dim), or a (latent, rope) tensor tuple, optionally written as
            RopePair(latent, rope). In paired form the RoPE tensor has shape
            (batch_size, num_heads, sequence_length, rope_dim); rope_dim may be zero.
            All query latent dimensions must be positive. Every component of query
            and the KV pools must share the query latent tensor's dtype and device. The Triton
            backend supports at most 65535 query heads for nonempty selections or windows; it
            splits large batches when their combined batch and head count exceeds 65535.

        local_kv: Keys and values for the causal local window, as a bare tensor or
            (latent, rope) pair matching query's form. The latent shape is
            (batch_size, kv_heads, sequence_length, latent_dim); the paired RoPE
            shape has the same leading dimensions and query's rope_dim. kv_heads
            must divide num_heads and match sparse_kv.
            None requires sliding_window_size=0. A supplied pool is still validated
            when the window is zero.

        sparse_kv: Candidate keys and values for the indexing branch, as a bare
            tensor or pair matching query's form. The latent shape is
            (batch_size, kv_heads, sparse_sequence_length, latent_dim); the paired
            RoPE shape has the same leading dimensions and query's rope_dim.
            sparse_sequence_length may be zero. Triton paired inputs with nonzero
            rope_dim require kv_heads=1; SM100-family CuTe general gather supports paired
            GQA/MQA with 64-aligned widths up to 256 and rope_dim in {64, 128}. Zero-width pairs support the same KV head
            counts as bare inputs, including grouped heads under the ``sparse_v`` limits.
            The reference allows any kv_heads dividing num_heads. See docs/sparse.md for
            backend-specific dtype, shape, and layout limits.

        kv_indices: int32 or int64 selections on query.device, shaped
            [B, T, K] shared across heads or [B, Hkv, T, K] with one list per KV
            head and its query group. For Hkv > 1, fused per-head lists use the
            CuTe backend; Hkv = 1 is equivalent to shared routing. Without packed offsets,
            these index the batch's sparse_kv pool. With packed offsets they are
            zero-based within the query's document: local index j
            selects sparse_kv at cu_seqlens_k[document] + j. Negative or out-of-pool
            indices are ignored. Repeated indices retain their multiplicity. The
            slot count may be zero or exceed the pool length; -1 pads unused slots.
            Sparse causality is the caller's responsibility; no causal mask is
            applied to sparse selections.

        attention_sink: Optional learnable per-head sink logits, shaped (num_heads,)
            on query.device, using the query dtype or torch.float32. These unscaled
            logits occupy the softmax denominator without supplying values.
            None omits the sink.

        sliding_window_size: Non-negative Python int counting local keys, including
            the current position. Zero disables the local branch. The window is
            clipped at the beginning of the query's document.

        cu_seqlens: Packed offsets shaped [N + 1] for batch-one inputs, as contiguous
            int32 on query.device. They partition queries and every local_kv
            component; the local window never crosses a document boundary. Offsets
            start at zero, never decrease, may repeat for empty sequences, and may
            end before sequence_length. Output values and token-input gradients
            beyond that endpoint are undefined; fixed-capacity callers must mask
            them. Offset values are a caller contract and are not inspected on the
            host. Supply both offset tensors or neither.

        cu_seqlens_k: Packed offsets shaped [N + 1] for every sparse_kv component, as
            contiguous int32 on query.device. They describe the same documents as
            cu_seqlens, start at zero, never decrease, and end at or before the sparse
            pool length. Empty sparse documents have repeated offsets. These
            offsets need not match query offsets: for compressed KV, each document
            contributes only its complete compressed blocks. Without offsets, each
            batch element is a single document.

        impl: Impl.FUSED (default, or "fused") uses optimized CUDA kernels;
            Impl.REFERENCE (or "reference") uses eager PyTorch on CPU or CUDA.

        kernel_options: See :class:`GatherAttnKernelOptions`. Batch-invariant forward
            supports FP16/BF16/FP32, head dims <= 512, and nonempty RoPE <= 128 on the
            BF16 shared-KV schedule. Grouped inputs retain the limits under ``sparse_v``.
            Shared-KV Triton backward, including paired RoPE, and the grouped schedule's
            sparse dK/dV for sparse selections over small heads, accumulate with
            nondeterministic atomics unless deterministic algorithms are enabled.

        scale: Positive multiplier for query-key logits. Bare tensors default to
            1 / sqrt(latent_dim). Paired inputs, including zero-width RoPE pairs,
            require an explicit model scale: absorbing a key projection changes
            the latent width, not the model's attention scale. Sink logits are not
            scaled.

        local_v: Values for the local window, matching the batch, heads and tokens of local_kv
            and the width of sparse_v. Supply it when both sparse_v and local_kv are given.

        sparse_v: Values for the indexing branch, matching the batch, heads and tokens of sparse_kv.
            Omit both values to reuse the keys (latent components for paired inputs).
            Impl.REFERENCE accepts separate values of any positive width, including with
            paired inputs. Triton's separate-value path requires bare inputs and equal key
            and value widths (SM100-family GPU, bfloat16, 16-aligned head_dim <= 256,
            unit inner strides, sliding_window_size <= 2048). The SM100-family CuTe general
            backend supports separate/unequal values (64-aligned 0 < V <= D <= 256), grouped
            KV heads, and paired rope_dim in {64, 128} with bwd_recompute_p=True; the
            dedicated CuTe MLA path (D=512) requires shared values and one KV head. Passing the key tensor objects
            themselves as both values (local_v is local_kv and sparse_v is sparse_kv)
            runs them as shared values; other aliases, such as views, count as separate
            values. With kv_heads == num_heads, separate values run one query head per
            grouped-schedule tile, slower than the shared-value MHA kernels. With
            sliding_window_size=0, the grouped schedule reads every pool row in the
            selection span of a run of nearby queries, selected or not, so a NaN or Inf
            in an unselected row near selected ones can make those queries' outputs and
            gradients NaN. Keep unused pool capacity finite, for example zero-filled.

        return_aux: If None (default), return only the output tensor. If an AuxRequest
            instance, return (output, GatherAttnAux) containing the requested
            auxiliary outputs, such as LSE when return_aux.lse is True.

    Returns:
        If return_aux is None: output tensor with shape
        (batch_size, num_heads, sequence_length, value_dim), in query's dtype and
        on query.device. value_dim is the latent width when values are omitted.
        If return_aux is an AuxRequest: (output, GatherAttnAux), where aux.lse has
        shape (batch_size, num_heads, sequence_length) when requested, otherwise
        None. LSE includes the unscaled sink; fused backends return nondifferentiable
        float32 LSE.

        A row with no selected or local keys returns zero output, with LSE equal
        to its sink logit, or -inf when there is no sink. Its output-loss gradient
        contributions to all inputs are zero. Inactive packed tails remain undefined.
    """
    selected_impl = resolve_impl(impl)
    options = validate_kernel_options(kernel_options, KERNEL_OPTION_SPEC, op_name="gather_attn")
    # Only user values need checking. Converting the spec's default here makes
    # Dynamo lift an unused symbolic float even for Triton and training graphs.
    if kernel_options is not None and "rescale_threshold" in kernel_options:
        threshold = options["rescale_threshold"]
        if not 0.0 <= threshold <= sys.float_info.max:
            raise ValueError("kernel_options['rescale_threshold'] must be finite and non-negative")
        options["rescale_threshold"] = float(threshold)

    query_latent, query_rope = _split_input(query, "query")
    paired = query_rope is not None
    if local_kv is None:
        local_latent = local_rope = None
    else:
        local_latent, local_rope = _split_input(local_kv, "local_kv")
        if (local_rope is not None) != paired:
            raise ValueError("local_kv must use the same bare/paired form as query.")
    sparse_latent, sparse_rope = _split_input(sparse_kv, "sparse_kv")
    if (sparse_rope is not None) != paired:
        raise ValueError("sparse_kv must use the same bare/paired form as query.")
    routes = _validate_inputs(
        query_latent,
        local_latent,
        sparse_latent,
        kv_indices,
        attention_sink,
        sliding_window_size,
        cu_seqlens,
        cu_seqlens_k,
        local_v,
        sparse_v,
    )
    kv_indices = routes.indices
    kv_heads = sparse_latent.shape[1]
    share_kv = kv_heads == 1
    if paired:
        for name, latent, rope in (
            ("query", query_latent, query_rope),
            ("sparse_kv", sparse_latent, sparse_rope),
            ("local_kv", local_latent, local_rope),
        ):
            if latent is None:
                continue
            if rope.ndim != 4 or rope.shape[:-1] != latent.shape[:-1]:
                raise ValueError(f"{name} rope must match its latent leading dimensions.")
            if rope.shape[-1] != query_rope.shape[-1]:
                raise ValueError(f"{name} rope width must match query rope width.")
            if rope.dtype != query_latent.dtype or rope.device != query_latent.device:
                raise ValueError(f"{name} rope must match query dtype and device.")
        if scale is None:
            raise ValueError("Paired attention inputs require an explicit model scale.")
    if sparse_v is sparse_latent and local_v is local_latent:
        # Values that are the keys themselves keep the shared-value kernels.
        local_v = sparse_v = None
    if scale is not None and not scale > 0:
        raise ValueError("scale must be greater than 0.")
    scale = query_latent.shape[-1] ** -0.5 if scale is None else scale

    if selected_impl is Impl.REFERENCE:
        from .impl import reference

        if attention_sink is None:
            attention_sink = torch.full(
                (query_latent.shape[1],),
                float("-inf"),
                dtype=query_latent.dtype,
                device=query_latent.device,
            )
        output, lse = reference.gather_attn(
            query_latent,
            local_latent,
            sparse_latent,
            kv_indices,
            attention_sink,
            cu_seqlens,
            cu_seqlens_k,
            sliding_window_size,
            share_kv,
            scale=scale,
            query_rope=query_rope,
            sparse_rope=sparse_rope,
            local_rope=local_rope,
            local_v=local_v,
            sparse_v=sparse_v,
        )
    else:
        if query_latent.device.type != "cuda":
            raise ValueError("fused gather_attn requires CUDA tensors; use impl='reference'")
        backend = options["backend"]
        batch_invariant = options["batch_invariant"]
        if routes.num_routes > 1:
            backend = per_kv_head_backend(backend)
        elif batch_invariant and backend is None:
            backend = "triton"
        grouped = uses_grouped_schedule(query_latent.shape[1], kv_heads, sparse_v is not None)
        has_work = sliding_window_size != 0 or kv_indices.shape[-1] != 0
        # Routed calls use warpdrive's op-level checks, never Triton's shared-list probes.
        if has_work and routes.num_routes == 1:
            rope_dim = 0 if query_rope is None else query_rope.shape[-1]
            head_dim = query_latent.shape[-1]
            head_dim_v = head_dim if sparse_v is None else sparse_v.shape[-1]
            kv_tensors = [tensor for tensor in (sparse_latent, local_latent, sparse_v, local_v) if tensor is not None]
            triton_unsupported_separate_v = sparse_v is not None and (paired or head_dim_v != head_dim)
            triton_unsupported_paired_gqa = paired and rope_dim > 0 and not share_kv
            triton_unsupported_paired_shared = (
                paired
                and rope_dim > 0
                and share_kv
                and not shared_kv_schedule_supported(
                    query_latent,
                    sparse_latent,
                    local_latent,
                    sliding_window_size,
                    query_rope,
                    sparse_rope,
                    local_rope,
                    require_unit_query_stride=False,
                )
            )
            triton_unsupported_grouped = (
                grouped
                and grouped_schedule_violation(query_latent, kv_tensors, sliding_window_size=sliding_window_size)
                is not None
            )
            triton_unsupported_head_count = query_latent.shape[1] > 65535
            # Bare shared-KV MQA at D in {192, 256} misses Triton's shared-KV schedule (D <= 128 or 512)
            # and falls back to per-head TMA (~43-86x slower on GB300).
            triton_fallback_bare_shared = (
                not paired and share_kv and not grouped and head_dim in (192, 256) and options["bwd_recompute_p"]
            )
            auto_selected_general_cute = False
            if backend is None and (
                triton_unsupported_separate_v
                or triton_unsupported_paired_gqa
                or triton_unsupported_paired_shared
                or triton_unsupported_grouped
                or triton_unsupported_head_count
                or triton_fallback_bare_shared
            ):
                from .impl import cute as cute_backend

                if general_unsupported_reason(
                    query_latent, head_dim, head_dim_v, rope_dim, kv_heads
                ) is None and cute_backend._environment_supported(query_latent.device):
                    backend = "cute"
                    auto_selected_general_cute = True
            if backend != "cute":
                if triton_unsupported_separate_v:
                    raise ValueError(
                        "Fused gather_attn requires bare inputs and equal key/value widths for separate "
                        "values unless routed to the SM100 CuTe backend; use impl='reference'."
                    )
                if triton_unsupported_paired_gqa:
                    raise ValueError(
                        "Triton paired gather_attn requires a single shared KV head; "
                        "use kernel_options={'backend': 'cute'} on SM100-family GPUs or impl='reference'."
                    )
                if grouped:
                    require_grouped_schedule(
                        query_latent,
                        kv_tensors,
                        sliding_window_size=sliding_window_size,
                    )
            elif (
                not batch_invariant
                and not auto_selected_general_cute
                and not is_mla_cute_shape(query_latent, kv_heads, sparse_v, query_rope)
            ):
                reason = general_unsupported_reason(query_latent, head_dim, head_dim_v, rope_dim, kv_heads)
                if reason is not None:
                    raise ValueError(
                        f"the CuTe gather_attn backend {reason}; "
                        "use kernel_options={'backend': 'triton'} or impl='reference'."
                    )
        if backend is None:
            backend = (
                "triton"
                if grouped
                else _select_backend(
                    query_latent,
                    attention_sink,
                    share_kv,
                    num_keys=sliding_window_size + kv_indices.shape[-1],
                    query_rope=query_rope,
                )
            )
        output, lse = fused_gather_attn(
            query_latent,
            local_latent,
            sparse_latent,
            kv_indices,
            attention_sink,
            cu_seqlens,
            cu_seqlens_k,
            sliding_window_size,
            share_kv,
            scale=scale,
            query_rope=query_rope,
            sparse_rope=sparse_rope,
            local_rope=local_rope,
            backend=backend,
            bwd_recompute_p=options["bwd_recompute_p"],
            rescale_threshold=options["rescale_threshold"] if backend == "cute" else 0.0,
            autotune=options["autotune"],
            batch_invariant=options["batch_invariant"],
            local_v=local_v,
            sparse_v=sparse_v,
        )

    if return_aux is None:
        return output

    return output, GatherAttnAux(lse=lse if return_aux.lse else None)
