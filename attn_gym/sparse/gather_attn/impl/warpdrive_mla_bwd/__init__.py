"""Native warpdrive sparse MLA backward package (non-deterministic + bitwise-deterministic)."""

from __future__ import annotations

import warnings
from math import isqrt

import torch

from attn_gym._backends.arch import SM100_KERNELS_REQUIREMENT, device_runs_sm100_kernels, get_device_properties
from attn_gym._backends.cute.utils import cute_dtype
from attn_gym.sparse._warpdrive_det_reduce import (
    choose_det_num_workers,
    reduce_deterministic_accum,
    tensors_overlap,
)
from attn_gym.sparse.gather_attn.impl.warpdrive_mla_bwd.dk import (
    SparseMlaBwdDkKernel,
    compile_dk_bwd,
)
from attn_gym.sparse.gather_attn.impl.warpdrive_mla_bwd.dq_dqv import (
    SparseMlaBwdDqDqvKernel,
    compile_dq_dqv_bwd,
)
from attn_gym.sparse.gather_attn.impl.warpdrive_mla_bwd.gather import sparse_mla_qhead_tile
from attn_gym.sparse.gather_attn.impl.warpdrive_mla_bwd.main import (
    SparseMlaBwdMainKernel,
    compile_main_bwd,
)
from attn_gym.sparse.gather_attn.impl.warpdrive_mla_bwd.occurrence import invert_indices, reduce_occurrences
from attn_gym.sparse.gather_attn.impl.warpdrive_mla_bwd.preprocess import (
    SparseMlaBwdDsinkReduceKernel,
    SparseMlaBwdPreprocessKernel,
    compile_dsink_reduce,
    compile_preprocess,
    run_bwd_dsink_reduce,
    run_bwd_preprocess,
)
from attn_gym.warpdrive.cache.target import compile_target_scope, detect_cuda_compile_target


def cdiv(a: int, b: int) -> int:
    return (a + b - 1) // b


__all__ = [
    "SparseMlaBwdDkKernel",
    "SparseMlaBwdDqDqvKernel",
    "SparseMlaBwdDsinkReduceKernel",
    "SparseMlaBwdMainKernel",
    "SparseMlaBwdPreprocessKernel",
    "compile_dk_bwd",
    "compile_dq_dqv_bwd",
    "compile_dsink_reduce",
    "compile_main_bwd",
    "compile_preprocess",
    "sparse_mla_bwd",
    "sparse_mla_qhead_tile",
]


def _maybe_contiguous(t: torch.Tensor | None) -> torch.Tensor | None:
    if t is None:
        return None
    if t.data_ptr() % 16 != 0:
        return t.clone(memory_format=torch.contiguous_format)
    return t if t.is_contiguous() else t.contiguous()


def _balance_det_workers(items: int, keys: int, top_k: int, cap: int, *, knee: int, ctas: int) -> int:
    """Balance parallel scatter work against clearing and reducing full key-sized slices."""
    visits = items * top_k
    if visits == 0:
        return 1
    # GB300 fit: slice count grows with the square root of visits per key, saturating at knee.
    slices = isqrt(knee * knee * visits // (knee * keys + visits))
    target = min(cap, max(1, cdiv(slices, ctas)))
    # Round to whole trips, then use the fewest workers that can finish in that many trips.
    trips = max(cdiv(items, cap), (items + target // 2) // target)
    return cdiv(items, trips)


def sparse_mla_bwd(
    dout: torch.Tensor,
    out: torch.Tensor,
    qv: torch.Tensor,
    v: torch.Tensor,
    lse: torch.Tensor,
    gather_kv_indices: torch.Tensor,
    *,
    q: torch.Tensor | None = None,
    k: torch.Tensor | None = None,
    p: torch.Tensor | None = None,
    row_max: torch.Tensor | None = None,
    o_lo: torch.Tensor | None = None,
    bwd_max: torch.Tensor | None = None,
    bwd_inv_sum: torch.Tensor | None = None,
    softmax_scale: float | None = None,
    causal: bool = False,
    cu_seqlens_q: torch.Tensor | None = None,
    cu_seqlens_k: torch.Tensor | None = None,
    live_cu_seqlens_q: torch.Tensor | None = None,
    attention_sink: torch.Tensor | None = None,
    recompute_p: bool = True,
    token_chunk: int | None = None,
    deterministic: bool = False,
    dq: torch.Tensor | None = None,
    dk: torch.Tensor | None = None,
    dv: torch.Tensor | None = None,
    dqv: torch.Tensor | None = None,
    checked: bool = False,
) -> tuple[
    torch.Tensor | None,
    torch.Tensor | None,
    torch.Tensor,
    torch.Tensor,
    torch.Tensor | None,
]:
    """Run native warpdrive sparse MLA backward (``dQ``, ``dK_rope``, ``dV``, ``dQv``, ``dSink``).

    Args:
        dout: Output gradient, shape ``(B, S_q, H, 512)`` or ``(total_q, H, 512)``, bf16.
        out: Forward output, same shape and dtype as ``dout``.
        qv: Latent query, same shape and dtype as ``dout``.
        v: Latent KV, shape ``(B, S_k, 1, 512)`` or ``(total_k, 1, 512)``, bf16.
        lse: Natural-log LSE from forward, shape ``(B, S_q, H)`` or ``(total_q, H)``, fp32.
        gather_kv_indices: Top-k key indices, shape ``(B, S_q, top_k)`` or ``(total_q, top_k)``, int32.
            ``top_k`` must be a positive multiple of 128; ``-1`` or ``>= seqlen_k`` are masked.
        q: Optional RoPE query, shape ``(..., H, 64)``, bf16.
        k: Optional RoPE key, shape ``(..., 1, 64)``, bf16.
        p: Saved unnormalized attention weights (required when ``recompute_p=False``).
        row_max: Saved per-128-group unscaled row max (required when ``recompute_p=False``).
        o_lo: Optional low-order BF16 compensation term added to ``out`` in ``dPsum``.
        bwd_max: Optional unscaled forward running max ``(..., H)``, fp32 (must pair with ``bwd_inv_sum``).
        bwd_inv_sum: Optional forward inverse normalizer ``(..., H)``, fp32 (must pair with ``bwd_max``).
        softmax_scale: Softmax scale; defaults to ``(D_rope + D_v) ** -0.5``.
        causal: Apply bottom-right causal masking.
        cu_seqlens_q: Varlen cumulative query lengths ``(B + 1,)``, int32.
        cu_seqlens_k: Varlen cumulative key lengths ``(B + 1,)``, int32.
        attention_sink: Optional per-head learnable sink ``(H,)``.
        recompute_p: Recompute ``P`` on the fly from ``S`` + ``lse`` (default ``True``).
        token_chunk: Optional query-token chunk size to bound transient ``dS`` memory.
        deterministic: Use a fixed FP32 reduction order. For sparse fixed-length inputs,
            write one partial per gather occurrence, then reduce in stable key order. Otherwise
            reduce private ``TilePersistent("x")`` slices in worker order. Both use a gradient
            scratch budget of ``min(16 GiB, max(1 GiB, total_mem // 8))``; the occurrence path
            additionally builds an inverse index and key offsets on device.
        dq, dk, dv, dqv: Optional contiguous preallocated output buffers. ``dq``/``dqv`` are
            overwritten (``dq`` must not alias ``q`` when ``dK`` runs unfused); ``dk``/``dv``
            are fp32 and accumulated into.
        checked: Compile/run warpdrive ``checked=True`` debug bounds-checked builds.

    Returns:
        ``(dq, dk, dv, dqv, dsink)`` with ``dk`` and ``dv`` in ``torch.float32``.
    """
    varlen = cu_seqlens_q is not None or cu_seqlens_k is not None
    if varlen and (cu_seqlens_q is None or cu_seqlens_k is None):
        raise ValueError("sparse_mla_bwd: cu_seqlens_q and cu_seqlens_k must both be provided for varlen")
    if (q is None) != (k is None):
        raise ValueError("sparse_mla_bwd: q and k must both be provided or both None")
    if not recompute_p and (p is None or row_max is None):
        raise ValueError("sparse_mla_bwd: p and row_max are required when recompute_p=False")
    if (bwd_max is None) != (bwd_inv_sum is None):
        raise ValueError("sparse_mla_bwd: bwd_max and bwd_inv_sum must both be provided or both None")
    has_bwd_stats = bwd_max is not None

    dout = _maybe_contiguous(dout)
    out = _maybe_contiguous(out)
    qv = _maybe_contiguous(qv)
    v = _maybe_contiguous(v)
    lse = _maybe_contiguous(lse)
    gather_kv_indices = _maybe_contiguous(gather_kv_indices)
    q = _maybe_contiguous(q)
    k = _maybe_contiguous(k)
    p = _maybe_contiguous(p)
    row_max = _maybe_contiguous(row_max)
    o_lo = _maybe_contiguous(o_lo)
    bwd_max = _maybe_contiguous(bwd_max)
    bwd_inv_sum = _maybe_contiguous(bwd_inv_sum)
    cu_seqlens_q = _maybe_contiguous(cu_seqlens_q)
    cu_seqlens_k = _maybe_contiguous(cu_seqlens_k)
    attention_sink = _maybe_contiguous(attention_sink)

    device = v.device
    if device.type != "cuda" or not device_runs_sm100_kernels(device.index):
        raise ValueError(f"sparse_mla_bwd requires {SM100_KERNELS_REQUIREMENT}")
    dtype = dout.dtype
    if dtype != torch.bfloat16:
        raise ValueError(f"sparse_mla_bwd: only torch.bfloat16 is supported, got {dtype}")
    for name, tensor in (
        ("out", out),
        ("qv", qv),
        ("v", v),
        ("q", q),
        ("k", k),
        ("p", p),
        ("o_lo", o_lo),
    ):
        if tensor is not None and tensor.dtype != dtype:
            raise ValueError(f"sparse_mla_bwd: {name}.dtype must match dout.dtype ({dtype}), got {tensor.dtype}")
    dtype_cute = cute_dtype(dtype).cute_type

    nheads = qv.shape[-2]
    head_dim_v = qv.shape[-1]
    head_dim = q.shape[-1] if q is not None else 0
    top_k = gather_kv_indices.shape[-1]
    if head_dim not in (0, 64):
        raise ValueError(f"sparse_mla_bwd: head_dim must be 0 or 64, got {head_dim}")
    if head_dim_v != 512:
        raise ValueError(f"sparse_mla_bwd: head_dim_v must be 512, got {head_dim_v}")
    if top_k <= 0 or top_k % 128 != 0:
        raise ValueError(f"sparse_mla_bwd: top_k must be a positive multiple of 128, got {top_k}")
    if v.shape[-2] != 1:
        raise ValueError(f"sparse_mla_bwd: MLA requires nheads_kv == 1, got {v.shape[-2]}")
    if k is not None and k.shape[-2] != 1:
        raise ValueError(f"sparse_mla_bwd: MLA requires nheads_kv == 1, got {k.shape[-2]}")
    lead_q = qv.shape[:-2]
    if o_lo is not None and o_lo.shape != out.shape:
        raise ValueError(f"sparse_mla_bwd: o_lo.shape {tuple(o_lo.shape)} must match out.shape {tuple(out.shape)}")
    if has_bwd_stats:
        expected_stats = (*lead_q, nheads)
        for name, tensor in (("bwd_max", bwd_max), ("bwd_inv_sum", bwd_inv_sum)):
            if tensor.device != device:
                raise ValueError(f"sparse_mla_bwd: {name}.device must match v.device ({device}), got {tensor.device}")
            if tensor.dtype != torch.float32:
                raise ValueError(f"sparse_mla_bwd: {name}.dtype must be torch.float32, got {tensor.dtype}")
            if tensor.shape != expected_stats:
                raise ValueError(f"sparse_mla_bwd: {name}.shape {tuple(tensor.shape)} must match {expected_stats}")
    if not recompute_p:
        expected_p = (*lead_q, nheads, top_k)
        expected_row_max = (*lead_q, top_k // 128, nheads)
        if p.shape != expected_p:
            raise ValueError(f"sparse_mla_bwd: p.shape {tuple(p.shape)} must match {expected_p}")
        if row_max.shape != expected_row_max:
            raise ValueError(f"sparse_mla_bwd: row_max.shape {tuple(row_max.shape)} must match {expected_row_max}")

    if softmax_scale is None:
        softmax_scale = (head_dim + head_dim_v) ** (-0.5)

    if varlen:
        batch_size = cu_seqlens_q.shape[0] - 1
        total_q = qv.shape[0]
        seqlen_q = total_q
        seqlen_k = v.shape[0]
    else:
        batch_size, seqlen_q = qv.shape[:2]
        total_q = batch_size * seqlen_q
        seqlen_k = v.shape[1]

    if gather_kv_indices.dtype != torch.int32:
        raise ValueError(f"sparse_mla_bwd: gather_kv_indices must be int32, got {gather_kv_indices.dtype}")

    prealloc_dq = dq is not None
    prealloc_dk = dk is not None
    prealloc_dv = dv is not None
    prealloc_dqv = dqv is not None

    def _validate_prealloc(
        name: str, tensor: torch.Tensor, expected_shape: tuple[int, ...], expected_dtype: torch.dtype
    ) -> None:
        if tensor.device != device:
            raise ValueError(f"sparse_mla_bwd: preallocated {name} must be on {device}, got {tensor.device}")
        if tensor.dtype != expected_dtype:
            raise ValueError(
                f"sparse_mla_bwd: preallocated {name} must have dtype {expected_dtype}, got {tensor.dtype}"
            )
        if tuple(tensor.shape) != tuple(expected_shape):
            raise ValueError(
                f"sparse_mla_bwd: preallocated {name} must have shape {tuple(expected_shape)}, got {tuple(tensor.shape)}"
            )
        if not tensor.is_contiguous():
            raise ValueError(f"sparse_mla_bwd: preallocated {name} must be contiguous")
        if tensor.data_ptr() % 16:
            raise ValueError(f"sparse_mla_bwd: preallocated {name} must be 16-byte aligned")

    if prealloc_dq and q is not None:
        _validate_prealloc("dq", dq, q.shape, q.dtype)
    if prealloc_dqv:
        _validate_prealloc("dqv", dqv, qv.shape, qv.dtype)
    if prealloc_dv:
        _validate_prealloc("dv", dv, v.shape, torch.float32)
    if prealloc_dk and k is not None:
        _validate_prealloc("dk", dk, k.shape, torch.float32)

    # Reject preallocated outputs overlapping live read operands or each other.
    prealloc_outputs = [
        (name, tensor)
        for name, tensor in (
            ("dq", dq if q is not None else None),
            ("dqv", dqv),
            ("dv", dv),
            ("dk", dk if k is not None else None),
        )
        if tensor is not None
    ]
    if prealloc_outputs:
        live_inputs = [
            (name, tensor)
            for name, tensor in (
                ("dout", dout),
                ("out", out),
                ("qv", qv),
                ("v", v),
                ("lse", lse),
                ("gather_kv_indices", gather_kv_indices),
                ("q", q),
                ("k", k),
                ("p", p),
                ("row_max", row_max),
                ("o_lo", o_lo),
                ("bwd_max", bwd_max),
                ("bwd_inv_sum", bwd_inv_sum),
                ("attention_sink", attention_sink),
                ("cu_seqlens_q", cu_seqlens_q),
                ("cu_seqlens_k", cu_seqlens_k),
                ("live_cu_seqlens_q", live_cu_seqlens_q),
            )
            if tensor is not None
        ]
        for out_name, out_tensor in prealloc_outputs:
            for in_name, in_tensor in live_inputs:
                if tensors_overlap(out_tensor, in_tensor):
                    raise ValueError(f"sparse_mla_bwd: preallocated {out_name} must not overlap {in_name}")
        for i, (name_a, tensor_a) in enumerate(prealloc_outputs):
            for name_b, tensor_b in prealloc_outputs[i + 1 :]:
                if tensors_overlap(tensor_a, tensor_b):
                    raise ValueError(f"sparse_mla_bwd: preallocated {name_a} must not overlap {name_b}")

    if total_q == 0:
        if not prealloc_dq and q is not None:
            dq = torch.empty_like(q)
        if not prealloc_dqv:
            dqv = torch.empty_like(qv)
        if not prealloc_dv:
            dv = torch.zeros_like(v, dtype=torch.float32)
        if not prealloc_dk and k is not None:
            dk = torch.zeros_like(k, dtype=torch.float32)
        dsink = torch.zeros_like(attention_sink) if attention_sink is not None else None
        return dq, dk, dv, dqv, dsink

    if not prealloc_dq and q is not None:
        dq = torch.empty_like(q)
    if not prealloc_dqv:
        dqv = torch.empty_like(qv)

    bwd_chunk = token_chunk if token_chunk is not None else 0
    n_tokens = total_q if varlen else seqlen_q
    can_chunk = bwd_chunk > 0 and (varlen or batch_size == 1) and n_tokens > bwd_chunk
    if bwd_chunk > 0 and not can_chunk and n_tokens > bwd_chunk:
        warnings.warn(
            "token_chunk requires varlen or batch_size == 1; running sparse_mla_bwd unchunked.",
            stacklevel=2,
        )

    # A slot per gather avoids both key-sized clears and an underfilled static grid.
    # Keep the existing gradient scratch budget, and bound the sort and row coordinates
    # to int32. At higher density the private slices need much less memory on GB300.
    use_occurrences = False
    if deterministic:
        properties = get_device_properties(device.index)
        total_cap = min(16 * (1024**3), max(1024**3, properties.total_memory // 8))
        visits = seqlen_q * top_k
        use_occurrences = (
            not (varlen or can_chunk or causal)
            and batch_size == 1
            and nheads in (64, 128)
            and k is not None
            and 8192 <= seqlen_k < 2**31 - 1
            and visits <= 512 * seqlen_k
            and visits * head_dim_v * 4 <= total_cap
        )

    # Keep just one gradient workspace live. Even at 64 heads, reduce and free dV
    # before computing dK when using per-occurrence storage.
    fuse_dk_rope = recompute_p and q is not None and nheads <= 64 and not use_occurrences
    unfused_dk_active = k is not None and not fuse_dk_rope
    private_slices = deterministic and not use_occurrences
    det_num_cta_slices_dv = 2
    det_num_workers_dk = 1
    if use_occurrences:
        inverse = invert_indices(gather_kv_indices, seqlen_k)
    elif private_slices:
        num_sms = properties.multi_processor_count
        tokens_per_sched_batch = min(n_tokens, bwd_chunk) if can_chunk else n_tokens
        sched_batches = 1 if varlen else batch_size
        slice_elems_dv = v.numel() + (k.numel() if fuse_dk_rope else 0)
        if can_chunk and unfused_dk_active:
            dv_share = max(1, slice_elems_dv)
            dk_share = max(1, k.numel())
            dv_cap = max(2 * slice_elems_dv * 4, (total_cap * dv_share) // (dv_share + dk_share))
            dk_cap = max(k.numel() * 4, total_cap - dv_cap)
        else:
            dv_cap = total_cap
            dk_cap = total_cap

        # Each 2-CTA cluster owns 2 private slices (factor 2 in slice_elems); cap per batch
        max_clusters_per_batch = max(1, (num_sms // 2) // max(1, sched_batches))
        det_num_clusters_dv = choose_det_num_workers(
            tokens_per_sched_batch,
            max_clusters_per_batch,
            2 * slice_elems_dv,
            workspace_budget_bytes=dv_cap,
        )
        if unfused_dk_active:
            max_dk_workers = max(1, num_sms // max(1, sched_batches))
            det_num_workers_dk = choose_det_num_workers(
                tokens_per_sched_batch,
                max_dk_workers,
                k.numel(),
                workspace_budget_bytes=dk_cap,
            )

        # Preserve the existing FP32 reduction groups outside fixed-length, recomputed MLA.
        if (
            not (varlen or can_chunk or causal)
            and batch_size == 1
            and recompute_p
            and k is not None
            and nheads in (64, 128)
            # Smaller grids regressed dense fused scatter on some GB300 placements.
            and (not fuse_dk_rope or seqlen_q * top_k < 1024 * seqlen_k)
        ):
            # At high density, GB300 favored one cluster short of a full 152-SM grid.
            dv_cap_clusters = min(det_num_clusters_dv, 75) if num_sms == 152 else det_num_clusters_dv
            det_num_clusters_dv = _balance_det_workers(
                seqlen_q, seqlen_k, top_k, dv_cap_clusters, knee=128 if fuse_dk_rope else 200, ctas=2
            )
            if unfused_dk_active:
                det_num_workers_dk = _balance_det_workers(
                    seqlen_q, seqlen_k, top_k, det_num_workers_dk, knee=256, ctas=1
                )
        det_num_cta_slices_dv = 2 * det_num_clusters_dv

    if not prealloc_dv:
        dv = torch.empty_like(v, dtype=torch.float32) if deterministic else torch.zeros_like(v, dtype=torch.float32)
    if not prealloc_dk and k is not None:
        dk = (
            torch.empty_like(k, dtype=torch.float32)
            if (deterministic and (use_occurrences or fuse_dk_rope or det_num_workers_dk > 1))
            else torch.zeros_like(k, dtype=torch.float32)
        )

    live_cu_q = live_cu_seqlens_q if live_cu_seqlens_q is not None else cu_seqlens_q
    # 1. Fused preprocess: dPsum + lse_log2 / scale_p (+ tile-width head padding)
    dpsum, lse_log2, scale_p = run_bwd_preprocess(
        out,
        dout,
        lse,
        softmax_scale,
        recompute_p=recompute_p,
        row_max=row_max,
        o_lo=o_lo,
        bwd_max=bwd_max,
        bwd_inv_sum=bwd_inv_sum,
        live_cu_seqlens_q=live_cu_q,
        checked=checked,
    )

    # 2. Allocate transient dS (sized to one chunk when chunked) and deterministic partials
    ds_tokens = bwd_chunk if can_chunk else n_tokens
    if varlen:
        ds = torch.empty(ds_tokens, nheads, top_k, dtype=dtype, device=device)
    else:
        ds = torch.empty(batch_size, ds_tokens, nheads, top_k, dtype=dtype, device=device)

    if deterministic:
        dv_accum_buf = (
            torch.empty((1, visits, 1, head_dim_v), dtype=torch.float32, device=device)
            if use_occurrences
            else torch.zeros((det_num_cta_slices_dv, *dv.shape), dtype=torch.float32, device=device)
        )
        dk_fused_buf = (
            torch.zeros((det_num_cta_slices_dv, *dk.shape), dtype=torch.float32, device=device)
            if fuse_dk_rope
            else None
        )
    else:
        dv_accum_buf = dv
        dk_fused_buf = dk if fuse_dk_rope else None

    main_kwargs = {"checked": checked, "store_occurrences": use_occurrences}
    if has_bwd_stats and recompute_p:
        main_kwargs["has_bwd_stats"] = True
    main_op = SparseMlaBwdMainKernel.get_or_build(
        dtype_cute,
        nheads,
        head_dim if recompute_p else 0,
        head_dim_v,
        causal,
        recompute_p,
        varlen,
        private_slices,
        **main_kwargs,
    )
    dq_dqv_op = SparseMlaBwdDqDqvKernel.get_or_build(
        dtype_cute, nheads, head_dim, head_dim_v, varlen, is_causal=causal, checked=checked
    )
    dk_op = (
        SparseMlaBwdDkKernel.get_or_build(
            dtype_cute,
            nheads,
            head_dim,
            varlen,
            private_slices,
            is_causal=causal,
            checked=checked,
            store_occurrences=use_occurrences,
        )
        if unfused_dk_active
        else None
    )
    with compile_target_scope(detect_cuda_compile_target(device.index)):
        main_fn = compile_main_bwd(main_op)
        dq_dqv_fn = compile_dq_dqv_bwd(dq_dqv_op)
        dk_fn = compile_dk_bwd(dk_op) if dk_op is not None else None

    v_sq = v.squeeze(-2)
    k_sq = k.squeeze(-2) if k is not None else None
    dk_sq = dk.squeeze(-2) if k is not None else None
    dk_unfused_part = None
    if deterministic and can_chunk and unfused_dk_active:
        dk_unfused_part = (
            torch.zeros((det_num_workers_dk, *dk_sq.shape), dtype=torch.float32, device=device)
            if det_num_workers_dk > 1
            else dk_sq.unsqueeze(0)
        )

    token_ranges = (
        [(i, min(i + bwd_chunk, n_tokens)) for i in range(0, n_tokens, bwd_chunk)] if can_chunk else [(0, n_tokens)]
    )

    with torch.cuda.device_of(v):
        for tok0, tok1 in token_ranges:
            tok_len = tok1 - tok0
            if can_chunk:
                if varlen:
                    sl = (slice(tok0, tok1),)
                    ds_c = ds[:tok_len]
                    cu_q_c = (cu_seqlens_q - tok0).clamp_(0, tok_len)
                    dout_c, qv_c, dpsum_c, idx_c = dout[sl], qv[sl], dpsum[sl], gather_kv_indices[sl]
                    q_c = q[sl] if q is not None else None
                    dq_c = dq[sl] if dq is not None else None
                    dqv_c = dqv[sl]
                    p_c = p[sl] if p is not None else None
                    scale_p_c = scale_p[sl] if scale_p is not None else None
                    lse_log2_c = lse_log2[sl] if lse_log2 is not None else None
                    inv_sum_c = bwd_inv_sum[sl] if (recompute_p and has_bwd_stats) else None
                else:
                    # batch_size == 1: .view(1, tok_len, ...) is zero-copy and normalizes stride[0]
                    sl = (slice(None), slice(tok0, tok1))
                    ds_c = ds.view(-1)[: tok_len * nheads * top_k].view(1, tok_len, nheads, top_k)
                    cu_q_c = None
                    dout_c = dout[sl].view(1, tok_len, nheads, head_dim_v)
                    qv_c = qv[sl].view(1, tok_len, nheads, head_dim_v)
                    dpsum_c = dpsum[sl].view(1, tok_len, dpsum.shape[-1])
                    idx_c = gather_kv_indices[sl].view(1, tok_len, top_k)
                    q_c = q[sl].view(1, tok_len, nheads, head_dim) if q is not None else None
                    dq_c = dq[sl].view(1, tok_len, nheads, head_dim) if dq is not None else None
                    dqv_c = dqv[sl].view(1, tok_len, nheads, head_dim_v)
                    p_c = p[sl].view(1, tok_len, nheads, top_k) if p is not None else None
                    scale_p_c = scale_p[sl].view(1, tok_len, *scale_p.shape[2:]) if scale_p is not None else None
                    lse_log2_c = lse_log2[sl].view(1, tok_len, lse_log2.shape[-1]) if lse_log2 is not None else None
                    inv_sum_c = bwd_inv_sum[sl].view(1, tok_len, nheads) if (recompute_p and has_bwd_stats) else None
            else:
                dout_c, qv_c, dpsum_c, idx_c = dout, qv, dpsum, gather_kv_indices
                q_c, dq_c, dqv_c, ds_c = q, dq, dqv, ds
                p_c, scale_p_c, lse_log2_c = p, scale_p, lse_log2
                inv_sum_c = bwd_inv_sum if (recompute_p and has_bwd_stats) else None
                cu_q_c = cu_seqlens_q

            # Causal K-clamping shared across main, dQ/dQv, and unfused dK kernels
            v_mk, dv_mk = v, dv_accum_buf
            k_mk = k if recompute_p else None
            dk_mk = dk_fused_buf
            k_sq_mk, v_sq_mk, dk_sq_mk = k_sq, v_sq, dk_sq
            dk_unfused_mk = dk_unfused_part
            cu_k_mk = cu_seqlens_k
            skip_main = False
            if can_chunk and causal:
                if not varlen:
                    k_end = min(seqlen_k, seqlen_k - seqlen_q + tok1)
                    if k_end <= 0:
                        skip_main = True
                    else:
                        v_mk = v[:, :k_end]
                        dv_mk = dv_accum_buf[:, :, :k_end] if deterministic else dv[:, :k_end]
                        k_mk = k[:, :k_end] if (recompute_p and k is not None) else None
                        dk_mk = (
                            (dk_fused_buf[:, :, :k_end] if deterministic else dk[:, :k_end]) if fuse_dk_rope else None
                        )
                        v_sq_mk = v_sq[:, :k_end]
                        k_sq_mk = k_sq[:, :k_end] if k_sq is not None else None
                        dk_sq_mk = dk_sq[:, :k_end] if dk_sq is not None else None
                        if dk_unfused_part is not None:
                            dk_unfused_mk = dk_unfused_part[:, :, :k_end]
                else:
                    len_q_doc = cu_seqlens_q[1:] - cu_seqlens_q[:-1]
                    len_k_doc = cu_seqlens_k[1:] - cu_seqlens_k[:-1]
                    q1_doc = torch.minimum((tok1 - cu_seqlens_q[:-1]).clamp_(min=0), len_q_doc)
                    len_k_eff = (len_k_doc - len_q_doc + q1_doc).clamp_(min=0)
                    cu_k_mk = torch.cat([cu_seqlens_k[:1], cu_seqlens_k[:-1] + len_k_eff])

            if skip_main:
                if dq_c is not None:
                    dq_c.zero_()
                dqv_c.zero_()
                continue

            # Kernel 1: Main 2-CTA backward (dP, S recompute, dS, dV, optional fused dK_rope)
            main_fn(
                dout_c,
                v_mk,
                qv_c,
                p_c if not recompute_p else None,
                dv_mk,
                ds_c,
                idx_c,
                float(softmax_scale),
                scale_p_c if not recompute_p else None,
                dpsum_c,
                q_c if recompute_p else None,
                k_mk if recompute_p else None,
                lse_log2_c if recompute_p else None,
                inv_sum_c if (recompute_p and has_bwd_stats) else None,
                dk_mk if fuse_dk_rope else None,
                cu_q_c,
                cu_k_mk,
            )

            # Reduce & free main deterministic partials before allocating unfused dK workspace
            if use_occurrences:
                reduce_occurrences(dv_accum_buf, inverse, dv, accumulate=prealloc_dv, checked=checked)
                dv_accum_buf = dv_mk = None
            elif deterministic and not can_chunk:
                reduce_deterministic_accum(dv_accum_buf, dv, accumulate=prealloc_dv, checked=checked)
                if fuse_dk_rope:
                    reduce_deterministic_accum(dk_fused_buf, dk, accumulate=prealloc_dk, checked=checked)
                dv_accum_buf = dv_mk = None
                dk_fused_buf = dk_mk = None

            # Kernel 2: Unified dQ / dQv gather-GEMM
            dq_dqv_fn(
                ds_c,
                k_sq_mk,
                v_sq_mk,
                dq_c,
                dqv_c,
                idx_c,
                cu_q_c,
                cu_k_mk,
            )

            # Kernel 3: Unfused dK_rope scatter-GEMM
            if unfused_dk_active:
                if use_occurrences:
                    dk_part = torch.empty((1, visits, head_dim), dtype=torch.float32, device=device)
                    dk_fn(ds_c, idx_c, q_c, dk_part, cu_q_c, cu_k_mk)
                    reduce_occurrences(dk_part, inverse, dk, accumulate=prealloc_dk, checked=checked)
                elif deterministic:
                    if not can_chunk:
                        dk_unfused_part = (
                            torch.zeros((det_num_workers_dk, *dk_sq.shape), dtype=torch.float32, device=device)
                            if det_num_workers_dk > 1
                            else dk_sq.unsqueeze(0)
                        )
                        dk_unfused_mk = dk_unfused_part
                    dk_fn(ds_c, idx_c, q_c, dk_unfused_mk, cu_q_c, cu_k_mk)
                    if not can_chunk:
                        if det_num_workers_dk > 1:
                            reduce_deterministic_accum(dk_unfused_part, dk_sq, accumulate=prealloc_dk, checked=checked)
                        dk_unfused_part = None
                else:
                    dk_fn(ds_c, idx_c, q_c, dk_sq_mk, cu_q_c, cu_k_mk)

        if deterministic and can_chunk:
            reduce_deterministic_accum(dv_accum_buf, dv, accumulate=prealloc_dv, checked=checked)
            if fuse_dk_rope:
                reduce_deterministic_accum(dk_fused_buf, dk, accumulate=prealloc_dk, checked=checked)
            if dk_unfused_part is not None and det_num_workers_dk > 1:
                reduce_deterministic_accum(dk_unfused_part, dk_sq, accumulate=prealloc_dk, checked=checked)

    dsink = (
        run_bwd_dsink_reduce(
            dpsum[..., :nheads],
            lse,
            attention_sink,
            softmax_scale=float(softmax_scale),
            bwd_max=bwd_max,
            bwd_inv_sum=bwd_inv_sum,
            live_cu_seqlens_q=live_cu_q,
            checked=checked,
        )
        if attention_sink is not None
        else None
    )
    return dq, dk, dv, dqv, dsink
