"""Public weighted-ReLU Top-K selection and backend-independent validation."""

from typing import Literal, NamedTuple, TypedDict

import torch
from torch import Tensor

from attn_gym._cu_seqlens import validate_cu_seqlens_pair
from attn_gym.types import Impl, KernelOptionSpec, resolve_impl, validate_kernel_options

from .ops import _indexer_op
from .validation import validate_precision


class BlockScales(NamedTuple):
    """MXFP8 query and key scales, one E8M0 value per 32 channels."""

    q: Tensor
    k: Tensor


class IndexerKernelOptions(TypedDict, total=False):
    """Fused ``lightning_indexer`` options, validated and then ignored by ``Impl.REFERENCE``."""

    backend: Literal["cute", "triton"]
    """See :func:`lightning_indexer` for default selection and backend requirements."""

    batch_invariant: bool
    """Use fixed FP16/BF16 scoring and deterministic selection shared with the paged API."""


KERNEL_OPTION_SPEC: KernelOptionSpec = {
    "backend": (("cute", "triton"), None),
    "batch_invariant": (bool, False),
}


def _validate_inputs(
    q: Tensor,
    k: Tensor,
    weights: Tensor,
    topk: int,
    causal: bool,
    compress_ratio: int,
    cu_seqlens: Tensor | None,
    cu_seqlens_k: Tensor | None,
    q_scale: Tensor | None,
    k_scale: Tensor | None,
) -> None:
    """Validate metadata without synchronizing or inspecting tensor values."""
    # --- type checks ---
    for name, tensor in {"q": q, "k": k, "weights": weights}.items():
        if not isinstance(tensor, torch.Tensor):
            raise TypeError(f"{name} must be a torch.Tensor, got {type(tensor).__name__}.")

    if not isinstance(topk, int) or isinstance(topk, bool):
        raise TypeError(f"topk must be a Python int, got {type(topk).__name__}.")

    if not isinstance(causal, bool):
        raise TypeError(f"causal must be a bool, got {type(causal).__name__}.")

    if not isinstance(compress_ratio, int) or isinstance(compress_ratio, bool):
        raise TypeError(
            f"compress_ratio must be a Python int, got {type(compress_ratio).__name__}."
        )
    if compress_ratio < 1:
        raise ValueError(f"compress_ratio must be positive, got {compress_ratio}.")
    if compress_ratio != 1 and not causal:
        raise ValueError("compress_ratio != 1 requires causal selection; pass causal=True.")

    # --- ndim ---
    if q.ndim != 4:
        raise ValueError(f"q must have shape [B, T, H, D], got {list(q.shape)}.")
    if k.ndim != 3:
        raise ValueError(f"k must have shape [B, S, D], got {list(k.shape)}.")
    if weights.ndim != 3:
        raise ValueError(f"weights must have shape [B, T, H], got {list(weights.shape)}.")

    batch, queries, heads, head_dim = q.shape
    candidates = k.shape[1]

    # --- positive dimensions ---
    if min(batch, queries, heads, head_dim) <= 0:
        raise ValueError("All q dimensions must be positive.")

    # --- shape agreement ---
    if k.shape[0] != batch or k.shape[2] != head_dim:
        raise ValueError(f"k must have shape [B={batch}, S, D={head_dim}], got {list(k.shape)}.")
    if tuple(weights.shape) != (batch, queries, heads):
        raise ValueError(
            f"weights must have shape {[batch, queries, heads]}, got {list(weights.shape)}."
        )

    # --- dtype and optional FP8 scales ---
    validate_precision(q, k, weights, q_scale, k_scale)

    # --- device ---
    if k.device != q.device:
        raise ValueError(f"k must be on the same device as q, but got {k.device} and {q.device}.")
    if weights.device != q.device:
        raise ValueError(
            f"weights must be on the same device as q, but got {weights.device} and {q.device}."
        )

    # --- topk range ---
    if topk < 0:
        raise ValueError(f"topk must be non-negative, got {topk}.")

    if q_scale is not None and (cu_seqlens is not None or cu_seqlens_k is not None):
        raise ValueError("MXFP8 indexing does not support packed cu_seqlens.")
    validate_cu_seqlens_pair(cu_seqlens, cu_seqlens_k, batch=batch, device=q.device)

    # Packed pools contain the sum of independently floored document lengths.
    # Their device-resident offsets and per-document counts are caller invariants.
    if cu_seqlens is None and candidates != queries // compress_ratio:
        raise ValueError(
            f"k must hold S = T // compress_ratio = {queries // compress_ratio} candidates, "
            f"got S={candidates} (T={queries}, compress_ratio={compress_ratio})."
        )


def lightning_indexer(
    q: Tensor,
    k: Tensor,
    weights: Tensor,
    topk: int,
    *,
    causal: bool = False,
    compress_ratio: int = 1,
    cu_seqlens: Tensor | None = None,
    cu_seqlens_k: Tensor | None = None,
    scales: tuple[Tensor, Tensor] | None = None,
    impl: Impl | str = Impl.FUSED,
    kernel_options: IndexerKernelOptions | None = None,
) -> Tensor:
    """Return the Top-K candidate indices for every (batch, query) row.

    Computes a multi-head weighted ReLU score for each query-candidate pair
    and selects the topk highest-scoring candidates per query::

        dots[b, t, h, s] = q[b, t, h, :] · k[b, s, :]
        score[b, t, s]   = sum_h(w[b, t, h] * relu(dots[b, t, h, s]))
                           / sqrt(H * D)
        output[b, t, :]  = topk(score[b, t, :]).indices

    Args:
        q: Query tensor, [B, T, H, D].

        k: Key candidate pool shared across heads, [B, S, D]. Without packed
            offsets, ``S = T // compress_ratio``. With offsets, candidates from each
            document are concatenated in document order; S may include inactive capacity.

        weights: Per-head weights, [B, T, H]. May be negative. MXFP8 Q/K accept
            BF16 or FP32 weights; other inputs require matching dtypes.

        topk: Non-negative output width. Rows with fewer valid candidates are
            padded with -1, including when S is zero or topk exceeds S.

        causal: If True, query t can only select candidates
            ``s < (t + 1) // compress_ratio``, i.e. those whose covered tokens all
            lie at positions <= t (candidates ``0..t`` when ``compress_ratio=1``).

        compress_ratio: Number of consecutive tokens summarized by each
            candidate, as in DeepSeek compressed sparse attention. A trailing
            partial window forms no candidate. In packed mode grouping and the
            causal query position restart at each document boundary: document d has
            ``(cu_seqlens[d + 1] - cu_seqlens[d]) // compress_ratio`` candidates.
            Values other than 1 require ``causal=True``.

        cu_seqlens: Packed offsets shaped ``[N + 1]`` for batch-one inputs, as
            contiguous ``int32`` on ``q.device``; they start at zero, never
            decrease, may repeat for empty sequences, and may end before ``T``.
            Query rows beyond the endpoint return only -1. This API processes whole
            documents, not query chunks with cached history; use
            :func:`paged_lightning_indexer` for cached candidate pools. Must be supplied
            together with cu_seqlens_k. Offset values are caller invariants, not host-validated.

        cu_seqlens_k: Packed candidate offsets shaped ``[N + 1]``, contiguous
            ``int32`` on ``q.device``. They start at zero, never decrease, and end
            at or before S. Each document's span must equal its query length divided
            by compress_ratio, rounded down. Returned indices are zero-based within
            that document's candidate pool, suitable for gather_attn with these offsets.
            Without packed offsets, indices are positions in the batch element's pool.

        scales: Optional ``(q_scale, k_scale)`` tuple or :class:`BlockScales` for MXFP8.
            Both tensors are E8M0 (``torch.float8_e8m0fnu``), shaped [B, T, H, D // 32]
            for Q and [B, S, D // 32] for K. Each pair scales one 32-channel dot product
            before FP32 accumulation. Scale values and FP32 scoring intermediates must be
            finite, including the head sum before normalization; values are not checked on
            device. This function does not quantize.

        impl: Impl.REFERENCE (or ``"reference"``) uses eager PyTorch on CPU or CUDA;
            Impl.FUSED (default, or ``"fused"``) uses optimized CUDA kernels.

        kernel_options: Fused backend override, see :class:`IndexerKernelOptions`:
            ``{"backend": "cute"}`` or ``{"backend": "triton"}``. Omit options to select CuTe
            on SM100-family GPUs and Triton on other Hopper-or-newer NVIDIA GPUs. There is
            no fallback when the selected backend rejects a shape or layout.
            ``batch_invariant=True`` uses the paged API's fixed Triton scoring (FP16/BF16,
            SM80+, H <= 128, D <= 256, candidate capacity <= 2**22) and deterministic radix
            selection. For nonzero ``topk``, the uncompressed token count of each unpacked
            document must fit in int32, not necessarily the batch total. For packed documents
            the capacity limit applies to the entire candidate pool (``k.shape[1]``).
            The backend chooses only the selector in this mode. Fused MXFP8 scoring does not
            support this mode. Matching IDs requires identical queries, weights and transformed
            candidate keys on one GPU model and software stack.

    Returns:
        Contiguous [B, T, topk] INT32 indices. Order and tie-breaking are unspecified, and
        CuTe's may differ across repeated calls. Under
        ``torch.use_deterministic_algorithms(True)`` each fused backend is repeatable for
        identical inputs (results may differ between backends), and CuTe returns valid
        indices ascending, resolving equal ordered-FP32 scores toward lower indices.
        Rows with fewer than topk valid candidates contain -1 padding after the valid
        indices; topk=0 returns an empty last dimension. Packed selection excludes other
        documents before top-k, not by filtering its result.

    Fused backends support ``torch.compile(fullgraph=True)`` and CUDA Graph replay.
    Both support FP16/BF16 with T <= 2**20. Only the warpdrive CuTe scorer supports
    fused MXFP8 (E4M3FN Q/K with E8M0 scales): H in {32, 64}, D=128 on SM100/SM103.
    Scale tensors may have arbitrary nonnegative strides. MXFP8 rejects packed cu_seqlens;
    deterministic mode changes only selection, not scoring. CuTe requires an SM100-family GPU,
    even H, D divisible by 16, and Q/K with unit last strides and 16-byte-aligned bases and
    non-singleton outer strides. Other Q/K strides may vary independently;
    weights may have arbitrary strides and need only element alignment.
    Triton requires SM90 or newer, H <= 256, D <= 256 divisible by 8, and Q/K with
    unit last strides and 16-byte-aligned bases and outer strides; weights may be strided.
    Its register-resident selection makes per-tile cost grow with topk.
    CuTe reuses a per-call FP32 score workspace capped at 32 MiB and 1024 query
    rows. For nonzero topk, candidate capacity S must be at most 2**22 so one query
    pair fits that budget. Large inputs use slabs rather than an unbounded quadratic
    score allocation.
    This workspace is additional to the returned indices and is not shared across calls.
    Packed CuTe calls also prepare an INT32 [T, 2] bounds buffer, reused by scoring and
    top-k to restrict work to each document. Triton computes those bounds in its kernel
    prologue without a separate buffer.

    Selection with NaN/Inf scores is unspecified and may differ across backends.
    Indices are nondifferentiable even when inputs require gradients. Training
    attention over the selected positions does not propagate gradients through
    selection into q, k, weights, or scales.
    """

    selected_impl = resolve_impl(impl)
    if scales is not None and not (
        isinstance(scales, tuple)
        and len(scales) == 2
        and all(isinstance(s, Tensor) for s in scales)
    ):
        raise TypeError("scales must be a (q_scale, k_scale) tuple of tensors.")
    q_scale, k_scale = (None, None) if scales is None else scales
    _validate_inputs(
        q, k, weights, topk, causal, compress_ratio, cu_seqlens, cu_seqlens_k, q_scale, k_scale
    )
    options = validate_kernel_options(
        kernel_options, KERNEL_OPTION_SPEC, op_name="lightning_indexer"
    )
    match selected_impl:
        case Impl.REFERENCE:
            from .impl import reference

            return reference.launch(
                q,
                k,
                weights,
                topk,
                causal,
                compress_ratio,
                cu_seqlens,
                cu_seqlens_k,
                q_scale,
                k_scale,
            )
        case Impl.FUSED:
            if not q.is_cuda:
                raise ValueError("the fused lightning_indexer requires CUDA tensors")
            return _indexer_op(
                q,
                k,
                weights,
                topk,
                causal,
                compress_ratio,
                options["backend"] or "auto",
                cu_seqlens,
                cu_seqlens_k,
                q_scale,
                k_scale,
                batch_invariant=options["batch_invariant"],
            )
