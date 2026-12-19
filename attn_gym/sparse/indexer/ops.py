"""Private operator boundary shared by the fused indexer backends.

Dispatch happens on real CUDA tensors, outside Dynamo tracing. This keeps CuTeDSL
compilation and Triton's host TMA descriptors behind one fake-tensor contract.
Each operator's CUDA implementation is its family check followed by ``run_*``; the fake runs
the same check. Public eager calls that already ran the check call ``run_*`` directly.
"""

import torch
from torch import Tensor

from attn_gym._backends.arch import SM100_KERNELS_REQUIREMENT, device_runs_sm100_kernels

from .validation import check_indexer, check_paged_indexer

torch.library.define(
    "attn_gym::_indexer",
    "(Tensor q, Tensor k, Tensor weights, int topk, bool causal, int compress_ratio, "
    "str backend, Tensor? cu_seqlens=None, Tensor? cu_seqlens_k=None, "
    "Tensor? q_scale=None, Tensor? k_scale=None, *, bool batch_invariant=False) -> Tensor",
)


def _check_fused_packing(q: Tensor, cu_seqlens: Tensor | None, cu_seqlens_k: Tensor | None) -> None:
    """Fused kernels do not take packed E4M3FN inputs; the reference does."""
    if q.dtype == torch.float8_e4m3fn and (cu_seqlens is not None or cu_seqlens_k is not None):
        raise ValueError("MXFP8 indexing does not support packed cu_seqlens.")


def run_indexer(
    q: Tensor,
    k: Tensor,
    weights: Tensor,
    topk: int,
    causal: bool,
    compress_ratio: int,
    backend: str,
    cu_seqlens: Tensor | None = None,
    cu_seqlens_k: Tensor | None = None,
    q_scale: Tensor | None = None,
    k_scale: Tensor | None = None,
    *,
    batch_invariant: bool = False,
) -> Tensor:
    """Select a launcher on the input device for inputs that passed ``check_indexer``.

    Deterministic mode is read when this implementation executes, so compiled
    calls see the current setting; CUDA Graph replay keeps the kernel captured.
    """
    _check_fused_packing(q, cu_seqlens, cu_seqlens_k)
    if backend == "auto":
        backend = "cute" if device_runs_sm100_kernels(q.device) else "triton"
    if backend == "triton" and not batch_invariant and q.dtype == torch.float8_e4m3fn:
        raise ValueError(
            f"Triton does not support MXFP8; fused MXFP8 scoring requires the CuTe backend on {SM100_KERNELS_REQUIREMENT}."
        )
    if batch_invariant:
        from .impl.batch_invariant import launch

        return launch(q, k, weights, topk, causal, compress_ratio, cu_seqlens, cu_seqlens_k, backend=backend)
    if backend == "triton":
        from .impl.triton import launch

        return launch(q, k, weights, topk, causal, compress_ratio, cu_seqlens, cu_seqlens_k)
    from .impl.cute import launch

    candidate_bounds = None
    if cu_seqlens is not None:
        from .impl.triton import prepare_candidate_bounds

        candidate_bounds = prepare_candidate_bounds(cu_seqlens, cu_seqlens_k, q.shape[1], causal, compress_ratio)
    deterministic = torch.are_deterministic_algorithms_enabled()
    return launch(
        q,
        k,
        weights,
        topk,
        causal,
        compress_ratio,
        deterministic,
        candidate_bounds,
        q_scale,
        k_scale,
    )


def _indexer_cuda(*args, **kwargs) -> Tensor:
    check_indexer(*args, **kwargs)
    return run_indexer(*args, **kwargs)


torch.library.impl("attn_gym::_indexer", "CUDA", _indexer_cuda)


@torch.library.register_fake("attn_gym::_indexer")
def _indexer_fake(
    q: Tensor,
    k: Tensor,
    weights: Tensor,
    topk: int,
    causal: bool,
    compress_ratio: int,
    backend: str,
    cu_seqlens: Tensor | None = None,
    cu_seqlens_k: Tensor | None = None,
    q_scale: Tensor | None = None,
    k_scale: Tensor | None = None,
    *,
    batch_invariant: bool = False,
) -> Tensor:
    """Describe the common contiguous, nondifferentiable index output."""
    check_indexer(
        q,
        k,
        weights,
        topk,
        causal,
        compress_ratio,
        backend,
        cu_seqlens,
        cu_seqlens_k,
        q_scale,
        k_scale,
        batch_invariant=batch_invariant,
    )
    _check_fused_packing(q, cu_seqlens, cu_seqlens_k)
    return q.new_empty((q.shape[0], q.shape[1], topk), dtype=torch.int32)


_indexer_op = torch.ops.attn_gym._indexer.default


torch.library.define(
    "attn_gym::_paged_indexer",
    "(Tensor query, Tensor key_cache, Tensor weights, Tensor block_table, "
    "Tensor cu_seqlens_q, Tensor seqused_k, int topk, int compress_ratio, "
    "Tensor? query_positions, str backend, Tensor? q_scale=None, Tensor? k_scale=None, "
    "*, bool batch_invariant=False) -> Tensor",
)


def run_paged_indexer(
    query,
    key_cache,
    weights,
    block_table,
    cu_seqlens_q,
    seqused_k,
    topk,
    compress_ratio,
    query_positions,
    backend,
    q_scale=None,
    k_scale=None,
    *,
    batch_invariant=False,
):
    """Launch the paged selector for inputs that passed ``check_paged_indexer``."""
    if backend == "auto":
        backend = "cute" if device_runs_sm100_kernels(query.device) else "triton"
    from .impl.paged_triton import launch

    return launch(
        query,
        key_cache,
        weights,
        block_table,
        cu_seqlens_q,
        seqused_k,
        topk,
        compress_ratio,
        query_positions,
        backend,
        q_scale,
        k_scale,
        batch_invariant=batch_invariant,
    )


def _paged_indexer_cuda(*args, **kwargs) -> Tensor:
    check_paged_indexer(*args, **kwargs)
    return run_paged_indexer(*args, **kwargs)


torch.library.impl("attn_gym::_paged_indexer", "CUDA", _paged_indexer_cuda)


@torch.library.register_fake("attn_gym::_paged_indexer")
def _paged_indexer_fake(
    query,
    key_cache,
    weights,
    block_table,
    cu_seqlens_q,
    seqused_k,
    topk,
    compress_ratio,
    query_positions,
    backend,
    q_scale=None,
    k_scale=None,
    *,
    batch_invariant=False,
):
    check_paged_indexer(
        query,
        key_cache,
        weights,
        block_table,
        cu_seqlens_q,
        seqused_k,
        topk,
        compress_ratio,
        query_positions,
        backend,
        q_scale,
        k_scale,
        batch_invariant=batch_invariant,
    )
    return query.new_empty((query.shape[0], topk), dtype=torch.int32)


_paged_indexer_op = torch.ops.attn_gym._paged_indexer.default
