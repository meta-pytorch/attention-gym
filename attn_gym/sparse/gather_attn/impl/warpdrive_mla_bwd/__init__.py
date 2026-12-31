"""Native warpdrive sparse MLA backward package (non-deterministic + bitwise-deterministic)."""

from __future__ import annotations

from math import isqrt, prod

import torch
from cutlass import Int32, Int64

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


DEFAULT_DS_BUDGET_BYTES = 4 * (1024**3)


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


def _select_det_workers(
    *,
    num_sms: int,
    total_cap: int,
    batch_size: int,
    batch_chunk: int,
    seqlen_q: int,
    seqlen_k: int,
    tok_chunk: int,
    top_k: int,
    nheads: int,
    varlen: bool,
    causal: bool,
    recompute_p: bool,
    has_k: bool,
    fuse_dk_rope: bool,
    unfused_dk_active: bool,
    chunked_tokens: bool,
    v_numel: int,
    k_numel: int,
    slice_elems_dv: int,
    slice_elems_dk: int,
    ds_saved_bytes: int,
    un_grad_bytes_override: int | None = None,
) -> tuple[int, int]:
    """Select deterministic (dV clusters, dK workers) without raising peak HBM above unchunked."""
    sched_batches = 1 if varlen else batch_chunk
    max_clusters = max(1, (num_sms // 2) // max(1, sched_batches))
    max_dk_workers = max(1, num_sms // max(1, sched_batches))
    balance_eligible = (
        not (varlen or causal)
        and batch_size == 1
        and recompute_p
        and has_k
        and nheads in (64, 128)
        and (not fuse_dk_rope or seqlen_q * top_k < 1024 * seqlen_k)
    )

    def _pick(
        tokens: int, max_c: int, max_k: int, dv_el: int, dk_el: int, dv_budget: int, dk_budget: int
    ) -> tuple[int, int]:
        c = choose_det_num_workers(tokens, max_c, 2 * dv_el, workspace_budget_bytes=dv_budget)
        w = choose_det_num_workers(tokens, max_k, dk_el, workspace_budget_bytes=dk_budget) if unfused_dk_active else 1
        if balance_eligible:
            c_cap = min(c, 75) if num_sms == 152 else c
            c = _balance_det_workers(seqlen_q, seqlen_k, top_k, c_cap, knee=128 if fuse_dk_rope else 200, ctas=2)
            if unfused_dk_active:
                w = _balance_det_workers(seqlen_q, seqlen_k, top_k, w, knee=256, ctas=1)
        return c, w

    if not chunked_tokens and batch_chunk == batch_size:
        return _pick(tok_chunk, max_clusters, max_dk_workers, slice_elems_dv, slice_elems_dk, total_cap, total_cap)

    # Compute the exact unchunked gradient peak so dS_chunk + live gradient scratch never exceeds
    # dS_unchunked + unchunked_grad_scratch (occurrence or private-slice) on any chunked plan.
    if un_grad_bytes_override is not None:
        un_grad_bytes = un_grad_bytes_override
    else:
        un_batches = 1 if varlen else batch_size
        un_max_c = max(1, (num_sms // 2) // max(1, un_batches))
        un_max_k = max(1, num_sms // max(1, un_batches))
        un_dv_el = v_numel + (k_numel if fuse_dk_rope else 0)
        un_c, un_w = _pick(seqlen_q, un_max_c, un_max_k, un_dv_el, k_numel, total_cap, total_cap)
        un_grad_bytes = max(2 * un_c * un_dv_el * 4, (un_w * k_numel * 4) if (unfused_dk_active and un_w > 1) else 0)

    if not (chunked_tokens and unfused_dk_active):
        # Sequential scratch (batch-only shares one buffer; fused/no-RoPE has one gradient buffer).
        seq_cap = min(total_cap, un_grad_bytes + ds_saved_bytes)
        return _pick(tok_chunk, max_clusters, max_dk_workers, slice_elems_dv, slice_elems_dk, seq_cap, seq_cap)

    # Token-chunked unfused dK keeps dV and dK partials live simultaneously across chunks,
    # allowing dK up to total_cap // 4 from saved dS bytes so large-sequence dV keeps full SM parallelism.
    coexist_ceiling = min(total_cap + min(total_cap // 4, ds_saved_bytes), un_grad_bytes + ds_saved_bytes)

    dv_c, _ = _pick(
        tok_chunk,
        max_clusters,
        max_dk_workers,
        slice_elems_dv,
        slice_elems_dk,
        min(total_cap, coexist_ceiling),
        total_cap,
    )
    dv_live_bytes = 2 * dv_c * slice_elems_dv * 4
    dk_rem_bytes = max(0, coexist_ceiling - dv_live_bytes)
    dk_budget = min(total_cap // 4, dk_rem_bytes)
    if dk_budget < 2 * slice_elems_dk * 4:
        # Single-worker dK writes directly into dk_sq (0 extra scratch bytes).
        dk_w = 1
    else:
        _, dk_w = _pick(tok_chunk, max_clusters, max_dk_workers, slice_elems_dv, slice_elems_dk, total_cap, dk_budget)
    return dv_c, dk_w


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
        gather_kv_indices: Top-k key indices, shape ``(B, S_q, top_k)`` or ``(total_q, top_k)``,
            int32 or int64 (``1 <= top_k <= 2**31 - 128``); ``-1`` or ``>= seqlen_k`` are masked.
            Saved ``p`` and internal ``dS`` use ``padded_k = ceil(top_k / 128) * 128``.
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
            ``None`` (default) automatically chunks ``dS`` to ``<= 4 GiB`` (with a one-token
            floor, across tokens for ``B=1``/``varlen`` and across batch/tokens for ``B > 1``);
            ``0`` disables chunking; positive integers set an explicit token chunk size.
        deterministic: Use a fixed FP32 reduction order. For sparse fixed-length inputs,
            write one partial per gather occurrence, then reduce in stable key order. Otherwise
            reduce private ``TilePersistent("x")`` slices in worker order. Both use a per-workspace
            gradient scratch budget of ``min(16 GiB, max(1 GiB, total_mem // 8))`` (token-chunked
            unfused ``dK`` may borrow up to ``total_cap // 4`` from saved ``dS`` bytes while keeping
            total ``dS`` + gradient scratch within the unchunked peak); the occurrence path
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
    if token_chunk is not None and (
        isinstance(token_chunk, bool) or not isinstance(token_chunk, int) or token_chunk < 0
    ):
        raise ValueError(f"sparse_mla_bwd: token_chunk must be a non-negative int or None, got {token_chunk!r}")
    has_bwd_stats = bwd_max is not None

    dout = _maybe_contiguous(dout)
    out = _maybe_contiguous(out)
    qv = _maybe_contiguous(qv)
    v = _maybe_contiguous(v)
    lse = _maybe_contiguous(lse)
    from attn_gym.sparse.gather_attn.impl.warpdrive_mla_fwd import _ensure_unit_inner_stride

    gather_kv_indices = _ensure_unit_inner_stride(gather_kv_indices)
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
    if nheads <= 0:
        raise ValueError(f"sparse_mla_bwd: nheads must be positive, got {nheads}")
    if head_dim not in (0, 64):
        raise ValueError(f"sparse_mla_bwd: head_dim must be 0 or 64, got {head_dim}")
    if head_dim_v != 512:
        raise ValueError(f"sparse_mla_bwd: head_dim_v must be 512, got {head_dim_v}")
    if not 0 < top_k <= 2**31 - 128:
        raise ValueError(f"sparse_mla_bwd: top_k must be in [1, 2**31 - 128], got {top_k}")
    padded_k = cdiv(top_k, 128) * 128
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
        expected_p = (*lead_q, nheads, padded_k)
        expected_row_max = (*lead_q, padded_k // 128, nheads)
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

    if gather_kv_indices.dtype not in (torch.int32, torch.int64):
        raise ValueError(f"sparse_mla_bwd: gather_kv_indices must be int32 or int64, got {gather_kv_indices.dtype}")
    index_dtype_cute = Int32 if gather_kv_indices.dtype == torch.int32 else Int64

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

    n_tokens = total_q if varlen else seqlen_q
    ds_bytes_per_token = nheads * padded_k * 2
    if token_chunk is None:
        max_ds_tokens = max(1, DEFAULT_DS_BUDGET_BYTES // ds_bytes_per_token)
        if varlen:
            batch_chunk = 1
            tok_chunk = min(n_tokens, max_ds_tokens)
        elif total_q <= max_ds_tokens:
            batch_chunk = batch_size
            tok_chunk = seqlen_q
        elif seqlen_q <= max_ds_tokens:
            batch_chunk = max(1, max_ds_tokens // seqlen_q)
            tok_chunk = seqlen_q
        else:
            batch_chunk = 1
            tok_chunk = max_ds_tokens
    elif token_chunk == 0:
        batch_chunk = 1 if varlen else batch_size
        tok_chunk = n_tokens
    else:
        tok_chunk = min(n_tokens, token_chunk)
        batch_chunk = 1 if (varlen or tok_chunk < seqlen_q) else batch_size
    chunked_batch = (not varlen) and batch_chunk < batch_size
    chunked_tokens = tok_chunk < n_tokens
    can_chunk = chunked_batch or chunked_tokens

    # A slot per gather avoids both key-sized clears and an underfilled static grid.
    # Keep the existing gradient scratch budget, and bound the sort and row coordinates
    # to int32. At higher density the private slices need much less memory on GB300.
    # Note: padded dS (ceil(top_k / 128) * 128) can exceed the 4 GiB chunk budget on very
    # long sequences with small top_k; ``not can_chunk`` safely falls back to private slices.
    use_occurrences = False
    un_use_occurrences = False
    visits = 0
    if deterministic:
        properties = get_device_properties(device.index)
        total_cap = min(16 * (1024**3), max(1024**3, properties.total_memory // 8))
        visits = seqlen_q * top_k
        un_use_occurrences = (
            not (varlen or causal)
            and batch_size == 1
            and nheads in (64, 128)
            and k is not None
            and 8192 <= seqlen_k < 2**31 - 1
            and visits <= 512 * seqlen_k
            and visits * head_dim_v * 4 <= total_cap
        )
        use_occurrences = (not can_chunk) and un_use_occurrences

    # Keep one gradient workspace live except token-chunked unfused dK (which borrows from saved dS).
    # Even at 64 heads, reduce and free dV before computing dK when using per-occurrence storage.
    fuse_dk_rope = recompute_p and q is not None and nheads <= 64 and not use_occurrences
    unfused_dk_active = k is not None and not fuse_dk_rope
    private_slices = deterministic and not use_occurrences
    det_num_cta_slices_dv = 2
    det_num_workers_dk = 1
    dv_chunk_shape = v.shape if varlen else (batch_chunk, *v.shape[1:])
    dk_chunk_shape = (k.shape if varlen else (batch_chunk, *k.shape[1:])) if k is not None else None
    slice_elems_dv = prod(dv_chunk_shape) + (prod(dk_chunk_shape) if fuse_dk_rope else 0)
    slice_elems_dk = prod(dk_chunk_shape) if dk_chunk_shape is not None else 0
    if use_occurrences:
        inverse = invert_indices(gather_kv_indices, seqlen_k)
    elif private_slices:
        ds_chunk_tokens = tok_chunk if varlen else batch_chunk * tok_chunk
        ds_saved_bytes = max(0, total_q - ds_chunk_tokens) * ds_bytes_per_token
        det_num_clusters_dv, det_num_workers_dk = _select_det_workers(
            num_sms=properties.multi_processor_count,
            total_cap=total_cap,
            batch_size=batch_size,
            batch_chunk=batch_chunk,
            seqlen_q=n_tokens,
            seqlen_k=v.shape[0] if varlen else seqlen_k,
            tok_chunk=tok_chunk,
            top_k=top_k,
            nheads=nheads,
            varlen=varlen,
            causal=causal,
            recompute_p=recompute_p,
            has_k=k is not None,
            fuse_dk_rope=fuse_dk_rope,
            unfused_dk_active=unfused_dk_active,
            chunked_tokens=chunked_tokens,
            v_numel=v.numel(),
            k_numel=k.numel() if k is not None else 0,
            slice_elems_dv=slice_elems_dv,
            slice_elems_dk=slice_elems_dk,
            ds_saved_bytes=ds_saved_bytes,
            un_grad_bytes_override=(visits * head_dim_v * 4) if un_use_occurrences else None,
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
    if varlen:
        ds = torch.empty(tok_chunk, nheads, padded_k, dtype=dtype, device=device)
    else:
        ds = torch.empty(batch_chunk, tok_chunk, nheads, padded_k, dtype=dtype, device=device)

    share_batch_det_scratch = (
        private_slices and chunked_batch and not chunked_tokens and unfused_dk_active and det_num_workers_dk > 1
    )
    det_shared_scratch = None
    if deterministic:
        if share_batch_det_scratch:
            shared_elems = max(det_num_cta_slices_dv * prod(dv_chunk_shape), det_num_workers_dk * slice_elems_dk)
            det_shared_scratch = torch.empty(shared_elems, dtype=torch.float32, device=device)
            dv_accum_buf = det_shared_scratch[: det_num_cta_slices_dv * prod(dv_chunk_shape)].view(
                det_num_cta_slices_dv, *dv_chunk_shape
            )
        else:
            dv_accum_buf = (
                torch.empty((1, visits, 1, head_dim_v), dtype=torch.float32, device=device)
                if use_occurrences
                else torch.zeros((det_num_cta_slices_dv, *dv_chunk_shape), dtype=torch.float32, device=device)
            )
        dk_fused_buf = (
            torch.zeros((det_num_cta_slices_dv, *dk_chunk_shape), dtype=torch.float32, device=device)
            if fuse_dk_rope
            else None
        )
    else:
        dv_accum_buf = dv
        dk_fused_buf = dk if fuse_dk_rope else None

    main_kwargs = {"checked": checked, "store_occurrences": use_occurrences}
    if has_bwd_stats and recompute_p:
        main_kwargs["has_bwd_stats"] = True
    idx_kwarg = {} if index_dtype_cute is Int32 else {"index_dtype": index_dtype_cute}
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
        **idx_kwarg,
    )
    dq_dqv_op = SparseMlaBwdDqDqvKernel.get_or_build(
        dtype_cute, nheads, head_dim, head_dim_v, varlen, is_causal=causal, checked=checked, **idx_kwarg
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
            **idx_kwarg,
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
    if private_slices and chunked_tokens and unfused_dk_active and det_num_workers_dk > 1:
        dk_sq_chunk_shape = dk_sq.shape if varlen else (batch_chunk, *dk_sq.shape[1:])
        dk_unfused_part = torch.zeros((det_num_workers_dk, *dk_sq_chunk_shape), dtype=torch.float32, device=device)

    batch_ranges = (
        [(0, 1)] if varlen else [(b0, min(b0 + batch_chunk, batch_size)) for b0 in range(0, batch_size, batch_chunk)]
    )
    token_ranges = (
        [(i, min(i + tok_chunk, n_tokens)) for i in range(0, n_tokens, tok_chunk)]
        if chunked_tokens
        else [(0, n_tokens)]
    )

    with torch.cuda.device_of(v):
        for b0, b1 in batch_ranges:
            b_len = b1 - b0
            if varlen:
                v_b, dv_b, k_b, dk_b = v, dv, k, dk
                v_sq_b, k_sq_b, dk_sq_b = v_sq, k_sq, dk_sq
                dv_acc_b = dv_accum_buf
                dk_fused_b = dk_fused_buf
                dk_unfused_b = (
                    dk_unfused_part
                    if dk_unfused_part is not None
                    else (
                        dk_sq.unsqueeze(0)
                        if (private_slices and unfused_dk_active and det_num_workers_dk == 1)
                        else None
                    )
                )
            else:
                bsl = slice(b0, b1)
                v_b, dv_b = v[bsl], dv[bsl]
                k_b = k[bsl] if k is not None else None
                dk_b = dk[bsl] if dk is not None else None
                v_sq_b = v_sq[bsl]
                k_sq_b = k_sq[bsl] if k_sq is not None else None
                dk_sq_b = dk_sq[bsl] if dk_sq is not None else None
                if private_slices:
                    # Contiguous zero-copy views so tail batch chunks (b_len < batch_chunk)
                    # remain compact for reduce_deterministic_accum.
                    dv_acc_b = dv_accum_buf.view(-1)[: det_num_cta_slices_dv * dv_b.numel()].view(
                        det_num_cta_slices_dv, *dv_b.shape
                    )
                    if share_batch_det_scratch or b0 > 0:
                        dv_acc_b.zero_()
                    dk_fused_b = (
                        dk_fused_buf.view(-1)[: det_num_cta_slices_dv * dk_b.numel()].view(
                            det_num_cta_slices_dv, *dk_b.shape
                        )
                        if fuse_dk_rope
                        else None
                    )
                    if dk_fused_b is not None and b0 > 0:
                        dk_fused_b.zero_()
                    if dk_unfused_part is not None:
                        dk_unfused_b = dk_unfused_part.view(-1)[: det_num_workers_dk * dk_sq_b.numel()].view(
                            det_num_workers_dk, *dk_sq_b.shape
                        )
                        if b0 > 0:
                            dk_unfused_b.zero_()
                    elif unfused_dk_active and det_num_workers_dk == 1:
                        dk_unfused_b = dk_sq_b.unsqueeze(0)
                    else:
                        dk_unfused_b = None
                else:
                    dv_acc_b = dv_accum_buf if use_occurrences else dv_b
                    dk_fused_b = dk_b if fuse_dk_rope else None
                    dk_unfused_b = None

            for tok0, tok1 in token_ranges:
                tok_len = tok1 - tok0
                if varlen:
                    if chunked_tokens:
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
                        dout_c, qv_c, dpsum_c, idx_c = dout, qv, dpsum, gather_kv_indices
                        q_c, dq_c, dqv_c, ds_c = q, dq, dqv, ds
                        p_c, scale_p_c, lse_log2_c = p, scale_p, lse_log2
                        inv_sum_c = bwd_inv_sum if (recompute_p and has_bwd_stats) else None
                        cu_q_c = cu_seqlens_q
                elif chunked_tokens:
                    # b_len == 1: .view(1, tok_len, ...) is zero-copy and normalizes stride[0]
                    sl = (slice(b0, b1), slice(tok0, tok1))
                    ds_c = ds.view(-1)[: tok_len * nheads * padded_k].view(1, tok_len, nheads, padded_k)
                    cu_q_c = None
                    dout_c = dout[sl].view(1, tok_len, nheads, head_dim_v)
                    qv_c = qv[sl].view(1, tok_len, nheads, head_dim_v)
                    dpsum_c = dpsum[sl].view(1, tok_len, dpsum.shape[-1])
                    idx_c = gather_kv_indices[sl]
                    q_c = q[sl].view(1, tok_len, nheads, head_dim) if q is not None else None
                    dq_c = dq[sl].view(1, tok_len, nheads, head_dim) if dq is not None else None
                    dqv_c = dqv[sl].view(1, tok_len, nheads, head_dim_v)
                    p_c = p[sl].view(1, tok_len, nheads, padded_k) if p is not None else None
                    scale_p_c = scale_p[sl].view(1, tok_len, *scale_p.shape[2:]) if scale_p is not None else None
                    lse_log2_c = lse_log2[sl].view(1, tok_len, lse_log2.shape[-1]) if lse_log2 is not None else None
                    inv_sum_c = bwd_inv_sum[sl].view(1, tok_len, nheads) if (recompute_p and has_bwd_stats) else None
                elif chunked_batch:
                    bsl = slice(b0, b1)
                    ds_c = ds[:b_len]
                    cu_q_c = None
                    dout_c, qv_c, dpsum_c, idx_c = dout[bsl], qv[bsl], dpsum[bsl], gather_kv_indices[bsl]
                    q_c = q[bsl] if q is not None else None
                    dq_c = dq[bsl] if dq is not None else None
                    dqv_c = dqv[bsl]
                    p_c = p[bsl] if p is not None else None
                    scale_p_c = scale_p[bsl] if scale_p is not None else None
                    lse_log2_c = lse_log2[bsl] if lse_log2 is not None else None
                    inv_sum_c = bwd_inv_sum[bsl] if (recompute_p and has_bwd_stats) else None
                else:
                    dout_c, qv_c, dpsum_c, idx_c = dout, qv, dpsum, gather_kv_indices
                    q_c, dq_c, dqv_c, ds_c = q, dq, dqv, ds
                    p_c, scale_p_c, lse_log2_c = p, scale_p, lse_log2
                    inv_sum_c = bwd_inv_sum if (recompute_p and has_bwd_stats) else None
                    cu_q_c = cu_seqlens_q

                # Causal K-clamping shared across main, dQ/dQv, and unfused dK kernels
                v_mk, dv_mk = v_b, dv_acc_b
                k_mk = k_b if recompute_p else None
                dk_mk = dk_fused_b
                k_sq_mk, v_sq_mk, dk_sq_mk = k_sq_b, v_sq_b, dk_sq_b
                dk_unfused_mk = dk_unfused_b
                cu_k_mk = cu_seqlens_k
                skip_main = False
                if chunked_tokens and causal:
                    if not varlen:
                        k_end = min(seqlen_k, seqlen_k - seqlen_q + tok1)
                        if k_end <= 0:
                            skip_main = True
                        else:
                            v_mk = v_b[:, :k_end]
                            dv_mk = dv_acc_b[:, :, :k_end] if deterministic else dv_b[:, :k_end]
                            k_mk = k_b[:, :k_end] if (recompute_p and k_b is not None) else None
                            dk_mk = (
                                (dk_fused_b[:, :, :k_end] if deterministic else dk_b[:, :k_end])
                                if fuse_dk_rope
                                else None
                            )
                            v_sq_mk = v_sq_b[:, :k_end]
                            k_sq_mk = k_sq_b[:, :k_end] if k_sq_b is not None else None
                            dk_sq_mk = dk_sq_b[:, :k_end] if dk_sq_b is not None else None
                            if dk_unfused_b is not None:
                                dk_unfused_mk = dk_unfused_b[:, :, :k_end]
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
                    dv_accum_buf = dv_acc_b = dv_mk = None
                elif private_slices and not chunked_tokens:
                    reduce_deterministic_accum(dv_acc_b, dv_b, accumulate=prealloc_dv, checked=checked)
                    if fuse_dk_rope:
                        reduce_deterministic_accum(dk_fused_b, dk_b, accumulate=prealloc_dk, checked=checked)
                    if not chunked_batch:
                        dv_accum_buf = dv_acc_b = dv_mk = None
                        dk_fused_buf = dk_fused_b = dk_mk = None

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
                    elif private_slices:
                        if not chunked_tokens:
                            if share_batch_det_scratch:
                                dk_unfused_b = det_shared_scratch[: det_num_workers_dk * dk_sq_b.numel()].view(
                                    det_num_workers_dk, *dk_sq_b.shape
                                )
                                dk_unfused_b.zero_()
                            else:
                                dk_unfused_b = (
                                    torch.zeros(
                                        (det_num_workers_dk, *dk_sq_b.shape), dtype=torch.float32, device=device
                                    )
                                    if det_num_workers_dk > 1
                                    else dk_sq_b.unsqueeze(0)
                                )
                            dk_unfused_mk = dk_unfused_b
                        dk_fn(ds_c, idx_c, q_c, dk_unfused_mk, cu_q_c, cu_k_mk)
                        if not chunked_tokens:
                            if det_num_workers_dk > 1:
                                reduce_deterministic_accum(
                                    dk_unfused_b, dk_sq_b, accumulate=prealloc_dk, checked=checked
                                )
                            dk_unfused_b = None
                    else:
                        dk_fn(ds_c, idx_c, q_c, dk_sq_mk, cu_q_c, cu_k_mk)

            if private_slices and chunked_tokens:
                reduce_deterministic_accum(dv_acc_b, dv_b, accumulate=prealloc_dv, checked=checked)
                if fuse_dk_rope:
                    reduce_deterministic_accum(dk_fused_b, dk_b, accumulate=prealloc_dk, checked=checked)
                if dk_unfused_b is not None and det_num_workers_dk > 1:
                    reduce_deterministic_accum(dk_unfused_b, dk_sq_b, accumulate=prealloc_dk, checked=checked)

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
