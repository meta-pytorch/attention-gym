"""Triton forward/backward kernels for ``packed_short_seq_sdpa``.

Imported lazily so ``import attn_gym`` does not import Triton.
"""

import torch
import triton
import triton.language as tl


@triton.jit(do_not_specialize=["BH"])
def _packed_fwd_kernel(
    Q,  # [B*H, Tq, D]
    K,  # [B*H, Tk, D]
    V,  # [B*H, Tk, D]
    Out,  # [B*H, Tq, D]
    LSE,  # [B*H, Tq]
    stride_qb,
    stride_qm,
    stride_qd,
    stride_kb,
    stride_kn,
    stride_kd,
    stride_vb,
    stride_vn,
    stride_vd,
    stride_ob,
    stride_om,
    stride_od,
    sm_scale,
    BH,  # B * H total elements; a runtime value, so every batch size shares one binary
    TQ: tl.constexpr,
    TK: tl.constexpr,
    D: tl.constexpr,
    PACK: tl.constexpr,  # elements packed per block
    IS_CAUSAL: tl.constexpr,
):
    pid = tl.program_id(0)
    start_bh = pid * PACK
    BLOCK_M: tl.constexpr = PACK * TQ
    BLOCK_N: tl.constexpr = PACK * TK

    offs_m = tl.arange(0, BLOCK_M)
    offs_n = tl.arange(0, BLOCK_N)
    offs_d = tl.arange(0, D)

    # Which packed element does each row/col belong to?
    pack_m = offs_m // TQ
    pack_n = offs_n // TK
    tok_m = offs_m % TQ
    tok_n = offs_n % TK
    bh_m = start_bh + pack_m
    bh_n = start_bh + pack_n

    valid_m = bh_m < BH
    valid_n = bh_n < BH

    # Load Q: gather from (B*H, Tq, D)
    q_ptrs = (
        Q + bh_m[:, None] * stride_qb + tok_m[:, None] * stride_qm + offs_d[None, :] * stride_qd
    )
    q = tl.load(q_ptrs, mask=valid_m[:, None], other=0.0)

    # Load K: gather from (B*H, Tk, D)
    k_ptrs = (
        K + bh_n[:, None] * stride_kb + tok_n[:, None] * stride_kn + offs_d[None, :] * stride_kd
    )
    k = tl.load(k_ptrs, mask=valid_n[:, None], other=0.0)

    # QK^T: [BLOCK_M, BLOCK_N]
    qk = tl.dot(q, tl.trans(k)).to(tl.float32) * sm_scale

    # Block-diagonal mask: each packed element only attends to itself
    diag_mask = pack_m[:, None] == pack_n[None, :]
    boundary_mask = valid_m[:, None] & valid_n[None, :]
    mask = diag_mask & boundary_mask

    if IS_CAUSAL:
        causal_mask = tok_m[:, None] >= tok_n[None, :]
        mask = mask & causal_mask

    qk = tl.where(mask, qk, float("-inf"))

    # Full softmax (no online needed — entire attention in one tile)
    m_i = tl.max(qk, axis=1)
    p = tl.exp(qk - m_i[:, None])
    l_i = tl.sum(p, axis=1)
    p = p / l_i[:, None]

    # Load V
    v_ptrs = (
        V + bh_n[:, None] * stride_vb + tok_n[:, None] * stride_vn + offs_d[None, :] * stride_vd
    )
    v = tl.load(v_ptrs, mask=valid_n[:, None], other=0.0)

    # P @ V
    o = tl.dot(p.to(v.dtype), v).to(tl.float32)

    # Store output
    o_ptrs = (
        Out + bh_m[:, None] * stride_ob + tok_m[:, None] * stride_om + offs_d[None, :] * stride_od
    )
    tl.store(o_ptrs, o.to(Out.dtype.element_ty), mask=valid_m[:, None])

    # Store LSE
    lse = m_i + tl.log(l_i)
    lse_ptrs = LSE + bh_m * TQ + tok_m
    tl.store(lse_ptrs, lse, mask=valid_m)


@triton.jit(do_not_specialize=["BH"])
def _packed_bwd_kernel(
    Q,
    K,
    V,
    Out,
    DO,
    LSE,
    DQ,
    DK,
    DV,
    stride_qb,
    stride_qm,
    stride_qd,
    stride_kb,
    stride_kn,
    stride_kd,
    stride_vb,
    stride_vn,
    stride_vd,
    stride_ob,
    stride_om,
    stride_od,
    sm_scale,
    BH,
    TQ: tl.constexpr,
    TK: tl.constexpr,
    D: tl.constexpr,
    PACK: tl.constexpr,
    IS_CAUSAL: tl.constexpr,
):
    pid = tl.program_id(0)
    start_bh = pid * PACK
    BLOCK_M: tl.constexpr = PACK * TQ
    BLOCK_N: tl.constexpr = PACK * TK

    offs_m = tl.arange(0, BLOCK_M)
    offs_n = tl.arange(0, BLOCK_N)
    offs_d = tl.arange(0, D)

    pack_m = offs_m // TQ
    pack_n = offs_n // TK
    tok_m = offs_m % TQ
    tok_n = offs_n % TK
    bh_m = start_bh + pack_m
    bh_n = start_bh + pack_n
    valid_m = bh_m < BH
    valid_n = bh_n < BH

    d_mask_m = valid_m[:, None]
    d_mask_n = valid_n[:, None]

    # Load Q, K, V, O, dO
    q = tl.load(
        Q + bh_m[:, None] * stride_qb + tok_m[:, None] * stride_qm + offs_d[None, :] * stride_qd,
        mask=d_mask_m,
        other=0.0,
    )
    k = tl.load(
        K + bh_n[:, None] * stride_kb + tok_n[:, None] * stride_kn + offs_d[None, :] * stride_kd,
        mask=d_mask_n,
        other=0.0,
    )
    v = tl.load(
        V + bh_n[:, None] * stride_vb + tok_n[:, None] * stride_vn + offs_d[None, :] * stride_vd,
        mask=d_mask_n,
        other=0.0,
    )
    o = tl.load(
        Out + bh_m[:, None] * stride_ob + tok_m[:, None] * stride_om + offs_d[None, :] * stride_od,
        mask=d_mask_m,
        other=0.0,
    )
    do = tl.load(
        DO + bh_m[:, None] * stride_ob + tok_m[:, None] * stride_om + offs_d[None, :] * stride_od,
        mask=d_mask_m,
        other=0.0,
    )
    lse = tl.load(LSE + bh_m * TQ + tok_m, mask=valid_m, other=0.0)

    # Recompute P
    qk = tl.dot(q, tl.trans(k)).to(tl.float32) * sm_scale

    diag_mask = pack_m[:, None] == pack_n[None, :]
    boundary_mask = valid_m[:, None] & valid_n[None, :]
    mask = diag_mask & boundary_mask
    if IS_CAUSAL:
        causal_mask = tok_m[:, None] >= tok_n[None, :]
        mask = mask & causal_mask

    qk = tl.where(mask, qk, float("-inf"))
    p = tl.exp(qk - lse[:, None])

    # Delta = rowsum(dO * O)
    delta = tl.sum(do * o, axis=1)

    # dV = P^T @ dO  [BLOCK_N, D]
    dv = tl.dot(tl.trans(p.to(do.dtype)), do).to(tl.float32)

    # dP = dO @ V^T  [BLOCK_M, BLOCK_N]
    dp = tl.dot(do, tl.trans(v)).to(tl.float32)

    # dS = P * (dP - delta) * sm_scale
    ds = p * (dp - delta[:, None]) * sm_scale

    # dQ = dS @ K  [BLOCK_M, D]
    dq = tl.dot(ds.to(k.dtype), k).to(tl.float32)

    # dK = dS^T @ Q  [BLOCK_N, D]
    dk = tl.dot(tl.trans(ds.to(q.dtype)), q).to(tl.float32)

    # Store dQ, dK, dV
    tl.store(
        DQ + bh_m[:, None] * stride_qb + tok_m[:, None] * stride_qm + offs_d[None, :] * stride_qd,
        dq.to(DQ.dtype.element_ty),
        mask=d_mask_m,
    )
    tl.store(
        DK + bh_n[:, None] * stride_kb + tok_n[:, None] * stride_kn + offs_d[None, :] * stride_kd,
        dk.to(DK.dtype.element_ty),
        mask=d_mask_n,
    )
    tl.store(
        DV + bh_n[:, None] * stride_vb + tok_n[:, None] * stride_vn + offs_d[None, :] * stride_vd,
        dv.to(DV.dtype.element_ty),
        mask=d_mask_n,
    )


class _PackedSDPA(torch.autograd.Function):
    @staticmethod
    def forward(
        ctx,
        q: torch.Tensor,
        k: torch.Tensor,
        v: torch.Tensor,
        is_causal: bool,
        scale: float,
        pack: int,
    ) -> torch.Tensor:
        B, H, TQ, D = q.shape
        _, _, TK, _ = k.shape
        BH = B * H

        q_flat = q.reshape(BH, TQ, D).contiguous()
        k_flat = k.reshape(BH, TK, D).contiguous()
        v_flat = v.reshape(BH, TK, D).contiguous()

        out = torch.empty_like(q_flat)
        lse = torch.empty(BH, TQ, device=q.device, dtype=torch.float32)

        grid = (triton.cdiv(BH, pack),)
        _packed_fwd_kernel[grid](
            q_flat,
            k_flat,
            v_flat,
            out,
            lse,
            q_flat.stride(0),
            q_flat.stride(1),
            q_flat.stride(2),
            k_flat.stride(0),
            k_flat.stride(1),
            k_flat.stride(2),
            v_flat.stride(0),
            v_flat.stride(1),
            v_flat.stride(2),
            out.stride(0),
            out.stride(1),
            out.stride(2),
            scale,
            BH=BH,
            TQ=TQ,
            TK=TK,
            D=D,
            PACK=pack,
            IS_CAUSAL=is_causal,
            num_warps=8,
            num_stages=1,
        )

        ctx.save_for_backward(q_flat, k_flat, v_flat, out, lse)
        ctx.scale = scale
        ctx.is_causal = is_causal
        ctx.pack = pack
        ctx.shape = (B, H, TQ, TK, D, BH)

        return out.reshape(B, H, TQ, D)

    @staticmethod
    def backward(ctx, grad_output: torch.Tensor):
        q_flat, k_flat, v_flat, out, lse = ctx.saved_tensors
        B, H, TQ, TK, D, BH = ctx.shape
        pack = ctx.pack

        do_flat = grad_output.reshape(BH, TQ, D).contiguous()

        dq = torch.empty_like(q_flat)
        dk = torch.empty_like(k_flat)
        dv = torch.empty_like(v_flat)

        grid = (triton.cdiv(BH, pack),)
        _packed_bwd_kernel[grid](
            q_flat,
            k_flat,
            v_flat,
            out,
            do_flat,
            lse,
            dq,
            dk,
            dv,
            q_flat.stride(0),
            q_flat.stride(1),
            q_flat.stride(2),
            k_flat.stride(0),
            k_flat.stride(1),
            k_flat.stride(2),
            v_flat.stride(0),
            v_flat.stride(1),
            v_flat.stride(2),
            out.stride(0),
            out.stride(1),
            out.stride(2),
            ctx.scale,
            BH=BH,
            TQ=TQ,
            TK=TK,
            D=D,
            PACK=pack,
            IS_CAUSAL=ctx.is_causal,
            num_warps=8,
            num_stages=1,
        )

        return (
            dq.reshape(B, H, TQ, D),
            dk.reshape(B, H, TK, D),
            dv.reshape(B, H, TK, D),
            None,
            None,
            None,
        )
