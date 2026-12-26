"""Public weighted-ReLU Top-K selection and candidate-restricted rescoring."""

from dataclasses import dataclass
from typing import Literal, NamedTuple, TypedDict, overload

import torch
from torch import Tensor

from attn_gym.types import Impl, KernelOptionSpec, resolve_impl, validate_kernel_options

from .ops import _indexer_op
from .validation import (
    check_candidate_indexer,
    check_indexer,
    unpack_block_scales,
    validate_candidate_config,
    validate_seqused_k,
)


class BlockScales(NamedTuple):
    """MXFP8 query and key scales, one E8M0 value per 32 channels."""

    q: Tensor
    k: Tensor


@dataclass(frozen=True, slots=True)
class IndexerAux:
    """Optional candidate-block outputs returned by :func:`lightning_indexer`.

    Attributes:
        candidate_indices: Contiguous INT32 ``[B, T, candidate_topk_blocks * index_block_size]``
            visible positions with ``-1`` padding, or None when not requested.
    """

    candidate_indices: Tensor | None = None


@dataclass(frozen=True, slots=True)
class IndexerAuxRequest:
    """Specifies which optional outputs :func:`lightning_indexer` returns.

    Attributes:
        candidate_indices: If True, include visible candidate-block positions.
    """

    candidate_indices: bool = False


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


def _check_operand_types(
    q: Tensor,
    k: Tensor,
    weights: Tensor,
    topk: int,
    cu_seqlens: Tensor | None,
    cu_seqlens_k: Tensor | None,
    seqused_k: Tensor | None = None,
) -> None:
    """Check the Python types the operator schema would otherwise coerce or reject opaquely."""
    optional = {"cu_seqlens": cu_seqlens, "cu_seqlens_k": cu_seqlens_k, "seqused_k": seqused_k}
    for name, tensor in {"q": q, "k": k, "weights": weights, **optional}.items():
        if not isinstance(tensor, torch.Tensor) and (tensor is not None or name not in optional):
            raise TypeError(f"{name} must be a torch.Tensor, got {type(tensor).__name__}.")
    if not isinstance(topk, int) or isinstance(topk, bool):
        raise TypeError(f"topk must be a Python int, got {type(topk).__name__}.")


def _check_argument_types(
    q: Tensor,
    k: Tensor,
    weights: Tensor,
    topk: int,
    causal: bool,
    compress_ratio: int,
    cu_seqlens: Tensor | None,
    cu_seqlens_k: Tensor | None,
    seqused_k: Tensor | None = None,
) -> None:
    """Check the Python types the operator schema would otherwise coerce or reject opaquely."""
    _check_operand_types(q, k, weights, topk, cu_seqlens, cu_seqlens_k, seqused_k)
    if not isinstance(causal, bool):
        raise TypeError(f"causal must be a bool, got {type(causal).__name__}.")
    if not isinstance(compress_ratio, int) or isinstance(compress_ratio, bool):
        raise TypeError(f"compress_ratio must be a Python int, got {type(compress_ratio).__name__}.")


@overload
def lightning_indexer(
    q: Tensor,
    k: Tensor,
    weights: Tensor,
    topk: int,
    *,
    causal: bool = ...,
    compress_ratio: int = ...,
    cu_seqlens: Tensor | None = ...,
    cu_seqlens_k: Tensor | None = ...,
    seqused_k: Tensor | None = ...,
    candidate_topk_blocks: int = ...,
    index_block_size: int = ...,
    scales: tuple[Tensor, Tensor] | None = ...,
    impl: Impl | str = ...,
    kernel_options: IndexerKernelOptions | None = ...,
    return_aux: None = ...,
) -> Tensor: ...


@overload
def lightning_indexer(
    q: Tensor,
    k: Tensor,
    weights: Tensor,
    topk: int,
    *,
    causal: bool = ...,
    compress_ratio: int = ...,
    cu_seqlens: Tensor | None = ...,
    cu_seqlens_k: Tensor | None = ...,
    seqused_k: Tensor | None = ...,
    candidate_topk_blocks: int = ...,
    index_block_size: int = ...,
    scales: tuple[Tensor, Tensor] | None = ...,
    impl: Impl | str = ...,
    kernel_options: IndexerKernelOptions | None = ...,
    return_aux: IndexerAuxRequest = ...,
) -> tuple[Tensor, IndexerAux]: ...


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
    seqused_k: Tensor | None = None,
    candidate_topk_blocks: int = 0,
    index_block_size: int = 8,
    scales: tuple[Tensor, Tensor] | None = None,
    impl: Impl | str = Impl.FUSED,
    kernel_options: IndexerKernelOptions | None = None,
    return_aux: IndexerAuxRequest | None = None,
) -> Tensor | tuple[Tensor, IndexerAux]:
    """Return the Top-K candidate indices for every (batch, query) row.

    Computes a multi-head weighted ReLU score for each query-candidate pair
    and selects the topk highest-scoring candidates per query::

        dots[b, t, h, s] = q[b, t, h, :] · k[b, s, :]
        score[b, t, s]   = sum_h(w[b, t, h] * relu(dots[b, t, h, s]))
                           / sqrt(H * D)
        output[b, t, :]  = topk(score[b, t, :]).indices

    ``seqused_k`` takes raw token counts through the query rows' chunk end.
    ``return_aux=IndexerAuxRequest(candidate_indices=True)`` also returns visible candidate
    positions.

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
            With ``seqused_k``, query row ``i`` of a document with ``n`` rows has
            absolute position ``seqused_k - n + i``.

        compress_ratio: Number of consecutive tokens summarized by each
            candidate, as in DeepSeek compressed sparse attention. A trailing
            partial window forms no candidate. Without ``seqused_k``, packed grouping
            and the causal query position restart at each document boundary: document
            d has ``(cu_seqlens[d + 1] - cu_seqlens[d]) // compress_ratio`` candidates.
            Values other than 1 require ``causal=True``.

        cu_seqlens: Packed offsets shaped ``[N + 1]`` for batch-one inputs, as
            contiguous ``int32`` on ``q.device``; they start at zero, never
            decrease, may repeat for empty sequences, and may end before ``T``.
            Query rows beyond the endpoint return only -1. Must be supplied together with
            cu_seqlens_k. Offset values are caller invariants, not host-validated.

        cu_seqlens_k: Packed candidate offsets shaped ``[N + 1]``, contiguous
            ``int32`` on ``q.device``. They start at zero, never decrease, and end
            at or before S. Without ``seqused_k``, each document's span must equal
            its query length divided by compress_ratio, rounded down; with
            ``seqused_k`` it is the candidate-pool capacity. Returned indices are
            zero-based within that document's candidate pool; without packed offsets
            they index the batch element's pool.

        seqused_k: Optional contiguous ``int32`` on ``q.device``, shape ``[N]``;
            requires packed ``cu_seqlens`` and ``cu_seqlens_k``. Raw token count through
            the end of the current query rows; with ``n`` rows, positions are
            ``seqused_k - n + row`` (``seqused_k >= n``). Interior context-parallel
            chunks pass their end. Values are caller invariants. Reference only.

        candidate_topk_blocks: Non-negative candidate-block capacity, default 0.
            Requires ``return_aux=IndexerAuxRequest(candidate_indices=True)`` when nonzero.
            Blocks are scored by their maximum visible score; the newest visible block
            is pinned when ``causal=True`` and the best blocks expand to visible
            positions. Zero returns an empty candidate tensor when requested. Reference only.

        index_block_size: Positive number of candidate positions per block,
            default 8; candidate output width is ``candidate_topk_blocks * index_block_size``.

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

        return_aux: If None (default), return only ``indices``. With an ``IndexerAuxRequest``,
            return ``(indices, IndexerAux)``; set ``candidate_indices=True`` to include
            contiguous INT32 ``[B, T, candidate_topk_blocks * index_block_size]``
            candidate positions with ``-1`` padding.

    Returns:
        Contiguous [B, T, topk] INT32 indices. Order and tie-breaking are unspecified, and
        CuTe's may differ across repeated calls. Under
        ``torch.use_deterministic_algorithms(True)`` each fused backend is repeatable for
        identical inputs (results may differ between backends), and CuTe returns valid
        indices ascending, resolving equal ordered-FP32 scores toward lower indices.
        Rows with fewer than topk valid candidates contain -1 padding after the valid
        indices; topk=0 returns an empty last dimension. Packed selection excludes other
        documents before top-k, not by filtering its result.

        If ``return_aux`` is an ``IndexerAuxRequest``, returns ``(indices, IndexerAux)``;
        ``aux.candidate_indices`` is None unless ``return_aux.candidate_indices`` is True.

    ``seqused_k`` and candidate outputs are reference-only; ``impl="fused"`` raises
    ``NotImplementedError``.

    Fused backends support ``torch.compile(fullgraph=True)`` and CUDA Graph replay.
    Both support FP16/BF16 with T <= 2**20. Only the warpdrive CuTe scorer supports
    fused MXFP8 (E4M3FN Q/K with E8M0 scales): H in {32, 64}, D=128.
    Scale tensors may have arbitrary nonnegative strides. MXFP8 rejects packed cu_seqlens;
    deterministic mode changes only selection, not scoring. CuTe requires an SM100-family GPU,
    even H, D divisible by 16, and Q/K with unit last strides and 16-byte-aligned bases and
    non-singleton outer strides. Other Q/K strides may vary independently;
    weights may have arbitrary strides and need only element alignment.
    Triton requires SM90 or newer, H <= 256, D <= 256 divisible by 8, and Q/K with
    unit last strides and 16-byte-aligned bases and outer strides; weights may be strided.
    Each descriptor extent must be below 2**31 and each outer byte stride below 2**40.
    Its register-resident selection makes per-tile cost grow with topk.
    CuTe reuses a per-call FP32 score workspace capped at 1024 query rows and the
    larger of 32 MiB and 256 KiB per SM. For nonzero topk, candidate capacity S must
    be at most 2**22 so one query pair fits 32 MiB. Large inputs use slabs rather
    than an unbounded quadratic score allocation.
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
    q_scale, k_scale = unpack_block_scales(scales)
    _check_argument_types(q, k, weights, topk, causal, compress_ratio, cu_seqlens, cu_seqlens_k, seqused_k)
    validate_candidate_config(candidate_topk_blocks, index_block_size)
    want_candidates = return_aux is not None and return_aux.candidate_indices
    if candidate_topk_blocks != 0 and not want_candidates:
        raise ValueError("candidate_topk_blocks requires return_aux=IndexerAuxRequest(candidate_indices=True).")
    options = validate_kernel_options(kernel_options, KERNEL_OPTION_SPEC, op_name="lightning_indexer")
    # The reference honors the math, not the kernel options.
    batch_invariant = options["batch_invariant"] and selected_impl == Impl.FUSED
    args = (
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
    )
    if selected_impl == Impl.REFERENCE:
        # The fused operator runs this check itself.
        check_indexer(*args, fused=False, batch_invariant=False)
        validate_seqused_k(seqused_k, cu_seqlens, q.device)
        from .impl import reference

        result = reference.launch(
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
            seqused_k,
            candidate_topk_blocks,
            index_block_size,
            return_candidate_indices=want_candidates,
        )
        if return_aux is None:
            return result
        if want_candidates:
            indices, candidate_indices = result
        else:
            indices, candidate_indices = result, None
        return indices, IndexerAux(candidate_indices=candidate_indices)
    if seqused_k is not None or want_candidates:
        raise NotImplementedError(
            "seqused_k and candidate outputs are currently implemented only with impl='reference'."
        )
    if not q.is_cuda:
        raise ValueError("the fused lightning_indexer requires CUDA tensors")
    indices = _indexer_op(*args, batch_invariant=batch_invariant)
    if return_aux is None:
        return indices
    return indices, IndexerAux()


def sparse_lightning_indexer(
    q: Tensor,
    k: Tensor,
    weights: Tensor,
    candidate_indices: Tensor,
    topk: int,
    *,
    cu_seqlens: Tensor | None = None,
    cu_seqlens_k: Tensor | None = None,
    impl: Impl | str = Impl.REFERENCE,
) -> Tensor:
    """Rescore an explicit candidate subset and return its best ``topk`` positions.

    Candidate indices must be valid for each query and form a set: duplicates collapse
    and negative or out-of-range entries are ignored. ``q``, ``k``, and ``weights`` must
    share a floating-point dtype; MXFP8 ``scales`` are not accepted.

    Args:
        q, k, weights: Query ``[B, T, H, D]``, candidate pool ``[B, S, D]``, and
            per-head weights ``[B, T, H]``.
        candidate_indices: ``int32`` or ``int64`` ``[B, T, C]`` zero-based positions,
            ``-1`` padded; document-local when packed.
        topk: Non-negative output width.
        cu_seqlens, cu_seqlens_k: Optional packed offsets matching the producer.
        impl: Defaults to ``Impl.REFERENCE``; ``Impl.FUSED`` raises ``NotImplementedError``.

    Returns:
        Contiguous ``[B, T, topk]`` INT32 positions (document-local when packed), with
        ``-1`` padding; valid reference indices are ascending. Selection is nondifferentiable.
    """
    selected_impl = resolve_impl(impl)
    _check_operand_types(q, k, weights, topk, cu_seqlens, cu_seqlens_k)
    if not isinstance(candidate_indices, torch.Tensor):
        raise TypeError(f"candidate_indices must be a torch.Tensor, got {type(candidate_indices).__name__}.")
    check_candidate_indexer(q, k, weights, candidate_indices, topk, cu_seqlens, cu_seqlens_k)
    if selected_impl is not Impl.REFERENCE:
        raise NotImplementedError("sparse_lightning_indexer currently implements only impl='reference'.")
    from .impl import candidate_reference

    return candidate_reference.launch(q, k, weights, candidate_indices, topk, cu_seqlens, cu_seqlens_k)
