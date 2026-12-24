"""Standalone GPU oracle and PTX zero-spill tests for SparseMlaBwdMainKernel."""

import pytest
import torch

cutlass = pytest.importorskip("cutlass")

from attn_gym._backends.device import initialized_cuda_device
from attn_gym.sparse._warpdrive_det_reduce import reduce_deterministic_accum
from attn_gym.sparse.gather_attn.impl.warpdrive_mla_bwd.main import SparseMlaBwdMainKernel, compile_main_bwd
from attn_gym.sparse.gather_attn.impl.warpdrive_mla_bwd.preprocess import run_bwd_preprocess
from attn_gym.sparse.gather_attn.impl.warpdrive_mla_fwd import sparse_mla_fwd
from attn_gym.testing.kda import assert_relative_rms_within
from attn_gym.testing.warpdrive import SM100_PTX_ARCHS, compile_and_check_ptx
from attn_gym.warpdrive.cache.target import compile_target_scope, detect_cuda_compile_target

BF16 = torch.bfloat16
DV = 512


def _gather_with_zero_dummy(table: torch.Tensor, idx: torch.Tensor, valid: torch.Tensor) -> torch.Tensor:
    """Gather ``table[idx]`` safely without multiplying NaN-poisoned excluded rows by zero."""
    dummy = torch.zeros((1, table.shape[-1]), device=table.device, dtype=torch.float64)
    ext = torch.cat([table.double(), dummy], dim=0)
    safe = torch.where(valid, idx.long(), table.shape[0])
    return ext[safe]


def _fp64_ds_dv_dk_doc(q, qv, k, v, idx, dout, scale, *, causal: bool):
    """FP64 reference for a single unbatched document ``(sq, h, d)`` / ``(sk, 1, d)``."""
    sq, h, _ = qv.shape
    sk = v.shape[0]
    k_lim = (torch.arange(sq, device=qv.device).view(sq, 1) + 1 + sk - sq).clamp(min=0) if causal else sk
    valid = (idx >= 0) & (idx < k_lim)
    v_2d = v.squeeze(1)
    k_2d = k.squeeze(1) if k is not None else None
    ds = torch.zeros((sq, h, idx.shape[-1]), device=qv.device, dtype=torch.float64)
    dv = torch.zeros((sk, 1, DV), device=qv.device, dtype=torch.float64)
    dk = torch.zeros((sk, 1, q.shape[-1]), device=qv.device, dtype=torch.float64) if q is not None else None
    for ti in range(sq):
        m = valid[ti]
        if not m.any():
            continue
        v_g = _gather_with_zero_dummy(v_2d, idx[ti], m)
        scores = qv[ti].double() @ v_g.T
        if q is not None and k_2d is not None:
            k_g = _gather_with_zero_dummy(k_2d, idx[ti], m)
            scores = scores + q[ti].double() @ k_g.T
        scores = (scores * scale).masked_fill(~m.unsqueeze(0), float("-inf"))
        probs = torch.softmax(scores, dim=-1)
        probs = torch.where(m.unsqueeze(0), probs, torch.zeros_like(probs))
        dp = dout[ti].double() @ v_g.T
        out_ref = probs @ v_g
        dpsum = (dout[ti].double() * out_ref).sum(dim=-1, keepdim=True)
        ds_ti = torch.where(m.unsqueeze(0), probs * (dp - dpsum) * scale, torch.zeros_like(probs))
        ds[ti] = ds_ti
        rows = idx[ti, m].long()
        dv[:, 0].index_add_(0, rows, probs[:, m].T @ dout[ti].double() + ds_ti[:, m].T @ qv[ti].double())
        if dk is not None:
            dk[:, 0].index_add_(0, rows, ds_ti[:, m].T @ q[ti].double())
    return ds, dv, dk


def _fp64_ds_dv_dk(q, qv, k, v, idx, dout, scale, *, causal: bool):
    b = qv.shape[0]
    ds_list, dv_list, dk_list = [], [], []
    for bi in range(b):
        ds_b, dv_b, dk_b = _fp64_ds_dv_dk_doc(
            q[bi] if q is not None else None,
            qv[bi],
            k[bi] if k is not None else None,
            v[bi],
            idx[bi],
            dout[bi],
            scale,
            causal=causal,
        )
        ds_list.append(ds_b)
        dv_list.append(dv_b)
        if dk_b is not None:
            dk_list.append(dk_b)
    return torch.stack(ds_list), torch.stack(dv_list), (torch.stack(dk_list) if dk_list else None)


@pytest.mark.usefixtures("requires_blackwell")
@pytest.mark.parametrize("heads", [64, 128])
@pytest.mark.parametrize("recompute_p", [True, False], ids=["recompute-p", "saved-p"])
@pytest.mark.parametrize("deterministic", [False, True], ids=["atomic", "det"])
@pytest.mark.parametrize("causal", [False, True], ids=["noncausal", "causal"])
def test_main_kernel_gpu_oracle_batched(heads, recompute_p, deterministic, causal):
    """SparseMlaBwdMainKernel matches FP64 across multiple live groups, interior holes, suffix trim, and det bit-identity."""
    torch.manual_seed(303 + heads + int(recompute_p) * 10 + int(deterministic) * 100 + int(causal) * 1000)
    b, sq, sk, top_k, dr = 2, 4, 24, 512, 64  # 4 groups: G0 live, G1 all-neg interior, G2 live, G3 all-neg suffix
    scale = 0.125
    qv = torch.randn((b, sq, heads, DV), device="cuda", dtype=BF16) * 0.5
    v = torch.randn((b, sk, 1, DV), device="cuda", dtype=BF16) * 0.5
    q = torch.randn((b, sq, heads, dr), device="cuda", dtype=BF16) * 0.5
    k = torch.randn((b, sk, 1, dr), device="cuda", dtype=BF16) * 0.5
    dout = torch.randn((b, sq, heads, DV), device="cuda", dtype=BF16) * 0.5
    # Groups 0 and 2 both contain live keys with cross-half & cross-group duplicates; G1 is interior all-neg; G3 suffix.
    idx = torch.randint(0, sk, (b, sq, top_k), device="cuda", dtype=torch.int32)
    idx[:, :, 1::11] = -1
    idx[:, :, 128:256] = -1
    idx[:, :, 384:512] = -1

    bwd_max = torch.empty((b, sq, heads), device="cuda", dtype=torch.float32)
    bwd_inv_sum = torch.empty((b, sq, heads), device="cuda", dtype=torch.float32)
    out, lse, p_buf, row_max, o_lo = sparse_mla_fwd(
        qv,
        v,
        idx,
        q_rope=q,
        k_rope=k,
        softmax_scale=scale,
        causal=causal,
        bwd_recompute_p=recompute_p,
        save_o_lo=True,
        bwd_max=bwd_max,
        bwd_inv_sum=bwd_inv_sum,
    )
    dpsum, lse_ref, scale_p = run_bwd_preprocess(
        out,
        dout,
        lse,
        scale,
        recompute_p=recompute_p,
        row_max=row_max if not recompute_p else None,
        o_lo=o_lo,
        bwd_max=bwd_max,
        bwd_inv_sum=bwd_inv_sum,
    )
    op = SparseMlaBwdMainKernel.get_or_build(
        cutlass.BFloat16,
        heads,
        dr if recompute_p else 0,
        DV,
        causal,
        recompute_p,
        False,
        deterministic,
        has_bwd_stats=True,
        checked=True,
    )
    expected_fuse_dk = recompute_p and heads <= 64
    assert op.fuse_dk_rope is expected_fuse_dk

    with compile_target_scope(detect_cuda_compile_target(qv.device.index)):
        kernel = compile_main_bwd(op)

    workers = 4 if deterministic else 0

    def _run_once():
        ds_out = torch.full((b, sq, heads, top_k), float("nan"), device="cuda", dtype=BF16)
        dv_out = (
            torch.zeros((workers, b, sk, 1, DV), device="cuda", dtype=torch.float32)
            if deterministic
            else torch.zeros((b, sk, 1, DV), device="cuda", dtype=torch.float32)
        )
        dk_out = (
            torch.zeros((workers, b, sk, 1, dr), device="cuda", dtype=torch.float32)
            if (expected_fuse_dk and deterministic)
            else torch.zeros((b, sk, 1, dr), device="cuda", dtype=torch.float32)
            if expected_fuse_dk
            else None
        )
        with initialized_cuda_device(qv):
            kernel(
                dout,
                v,
                qv,
                p_buf if not recompute_p else None,
                dv_out,
                ds_out,
                idx,
                scale,
                scale_p,
                dpsum,
                q if recompute_p else None,
                k if recompute_p else None,
                lse_ref if recompute_p else None,
                bwd_inv_sum if recompute_p else None,
                dk_out,
                None,
                None,
            )
        return ds_out, dv_out, dk_out

    ds, dv_buf, dk_buf = _run_once()
    if deterministic:
        ds2, dv_buf2, dk_buf2 = _run_once()
        live_end = 384 if causal else top_k
        assert torch.equal(ds[..., :live_end], ds2[..., :live_end])
        assert torch.equal(dv_buf, dv_buf2)
        if expected_fuse_dk:
            assert torch.equal(dk_buf, dk_buf2)
        dv = torch.empty((b, sk, 1, DV), device="cuda", dtype=torch.float32)
        reduce_deterministic_accum(dv_buf.reshape(workers, -1), dv.reshape(-1), accumulate=False)
        dk = None
        if expected_fuse_dk:
            dk = torch.empty((b, sk, 1, dr), device="cuda", dtype=torch.float32)
            reduce_deterministic_accum(dk_buf.reshape(workers, -1), dk.reshape(-1), accumulate=False)
    else:
        dv, dk = dv_buf, dk_buf

    ref_ds, ref_dv, ref_dk = _fp64_ds_dv_dk(q, qv, k, v, idx, dout, scale, causal=causal)
    # Ensure dS is genuinely non-trivial so an all-zero dS store cannot pass.
    assert ref_ds[..., :384].abs().max().item() > 2e-2
    if causal:
        assert_relative_rms_within(ds[..., :384], ref_ds[..., :384], "dS", max_eps=4.0)
        torch.testing.assert_close(ds[..., :384].double(), ref_ds[..., :384], atol=1e-2, rtol=3e-2)
        assert ds[..., 384:].isnan().all()
    else:
        assert_relative_rms_within(ds, ref_ds, "dS", max_eps=4.0)
        torch.testing.assert_close(ds.double(), ref_ds, atol=1e-2, rtol=3e-2)
    assert_relative_rms_within(dv, ref_dv, "dV", max_eps=3.0)
    if dk is not None:
        assert_relative_rms_within(dk, ref_dk, "dK", max_eps=3.0)


@pytest.mark.usefixtures("requires_blackwell")
@pytest.mark.parametrize("heads", [24, 65])
@pytest.mark.parametrize("has_bwd_stats", [False, True], ids=["stats-free", "centered"])
def test_main_kernel_padded_heads_norope_and_poisoned_kv(heads, has_bwd_stats):
    """Padded heads (H=24/65), no-RoPE recompute, stats-free vs centered, and NaN-poisoned excluded KV rows."""
    torch.manual_seed(404 + heads + 10 * int(has_bwd_stats))
    b, sq, sk, top_k = 2, 4, 24, 256
    scale = 0.125
    qv = torch.randn((b, sq, heads, DV), device="cuda", dtype=BF16) * 0.5
    # Give neighboring tokens distinct scales to catch TMA padding/clipping bleed across tokens.
    qv[:, 1::2] *= 1.5
    v = torch.randn((b, sk, 1, DV), device="cuda", dtype=BF16) * 0.5
    dout = torch.randn((b, sq, heads, DV), device="cuda", dtype=BF16) * 0.5
    idx = torch.randint(0, sk - 1, (b, sq, top_k), device="cuda", dtype=torch.int32)
    idx[:, :, ::9] = -1
    # Poison row sk-1 (causally excluded for q < sq-1, and never selected by q == sq-1).
    v[:, sk - 1] = float("nan")
    idx[:, : sq - 1, 3] = sk - 1

    bwd_max = torch.empty((b, sq, heads), device="cuda", dtype=torch.float32) if has_bwd_stats else None
    bwd_inv_sum = torch.empty((b, sq, heads), device="cuda", dtype=torch.float32) if has_bwd_stats else None
    out, lse, _, _, o_lo = sparse_mla_fwd(
        qv,
        v,
        idx,
        q_rope=None,
        k_rope=None,
        softmax_scale=scale,
        causal=True,
        bwd_recompute_p=True,
        save_o_lo=True,
        bwd_max=bwd_max,
        bwd_inv_sum=bwd_inv_sum,
    )
    dpsum, lse_ref, _ = run_bwd_preprocess(
        out,
        dout,
        lse,
        scale,
        recompute_p=True,
        o_lo=o_lo,
        bwd_max=bwd_max,
        bwd_inv_sum=bwd_inv_sum,
    )
    op = SparseMlaBwdMainKernel.get_or_build(
        cutlass.BFloat16,
        heads,
        0,
        DV,
        True,
        True,
        False,
        True,
        has_bwd_stats=has_bwd_stats,
        checked=True,
    )
    assert not op.fuse_dk_rope
    with compile_target_scope(detect_cuda_compile_target(qv.device.index)):
        kernel = compile_main_bwd(op)

    workers = 4
    ds = torch.full((b, sq, heads, top_k), float("nan"), device="cuda", dtype=BF16)
    dv_buf = torch.zeros((workers, b, sk, 1, DV), device="cuda", dtype=torch.float32)
    with initialized_cuda_device(qv):
        kernel(
            dout,
            v,
            qv,
            None,
            dv_buf,
            ds,
            idx,
            scale,
            None,
            dpsum,
            None,
            None,
            lse_ref,
            bwd_inv_sum,
            None,
            None,
            None,
        )
    dv = torch.empty((b, sk, 1, DV), device="cuda", dtype=torch.float32)
    reduce_deterministic_accum(dv_buf.reshape(workers, -1), dv.reshape(-1), accumulate=False)
    ref_ds, ref_dv, _ = _fp64_ds_dv_dk(None, qv, None, v, idx, dout, scale, causal=True)
    assert_relative_rms_within(ds, ref_ds, "dS", max_eps=4.0)
    assert_relative_rms_within(dv, ref_dv, "dV", max_eps=3.0)
    assert torch.isfinite(ds).all() and torch.isfinite(dv).all()


@pytest.mark.usefixtures("requires_blackwell")
def test_main_kernel_varlen_causal_boundaries():
    """Packed varlen causal Main handles repeated offsets, empty KV doc, capacity tails, OOB indices, and poisoned KV."""
    torch.manual_seed(505)
    # doc 0: sq=2, sk=0; doc 1: sq=0, sk=0; doc 2: sq=3, sk=8; doc 3: sq=4, sk=2 (sq > sk)
    cu_q = torch.tensor([0, 2, 2, 5, 9], device="cuda", dtype=torch.int32)
    cu_k = torch.tensor([0, 0, 0, 8, 10], device="cuda", dtype=torch.int32)
    total_q_cap, total_k_cap = 11, 13  # physical capacity beyond cu_q[-1]=9 and cu_k[-1]=10
    heads, top_k, scale = 65, 256, 0.125

    qv = torch.randn((total_q_cap, heads, DV), device="cuda", dtype=BF16) * 0.5
    v = torch.randn((total_k_cap, 1, DV), device="cuda", dtype=BF16) * 0.5
    dout = torch.randn((total_q_cap, heads, DV), device="cuda", dtype=BF16) * 0.5
    idx = torch.full((total_q_cap, top_k), -1, device="cuda", dtype=torch.int32)
    idx[0:2, :16] = 0  # doc 0 has sk=0 -> must all mask out
    idx[2:5, :128] = torch.randint(0, 10, (3, 128), device="cuda", dtype=torch.int32)  # includes positive OOB (8, 9)
    idx[2:5, 128:256] = torch.randint(0, 7, (3, 128), device="cuda", dtype=torch.int32)
    idx[2:5, ::11] = -1
    # Poison doc 2 row 7 (causally excluded for tokens 2, 3) and keep token 4 from selecting it.
    idx[4] = torch.where(idx[4] == 7, -1, idx[4])
    v[7] = float("nan")
    idx[5:9, :128] = torch.randint(0, 4, (4, 128), device="cuda", dtype=torch.int32)
    idx[9:11, :16] = 0  # inactive capacity tail

    live_q = cu_q[-1].item()
    bwd_max = torch.zeros((total_q_cap, heads), device="cuda", dtype=torch.float32)
    bwd_inv_sum = torch.zeros((total_q_cap, heads), device="cuda", dtype=torch.float32)
    out, lse, _, _, o_lo = sparse_mla_fwd(
        qv[:live_q],
        v[: cu_k[-1].item()],
        idx[:live_q],
        q_rope=None,
        k_rope=None,
        softmax_scale=scale,
        causal=True,
        cu_seqlens_q=cu_q,
        cu_seqlens_k=cu_k,
        bwd_recompute_p=True,
        save_o_lo=True,
        bwd_max=bwd_max[:live_q],
        bwd_inv_sum=bwd_inv_sum[:live_q],
    )
    dpsum_live, lse_ref_live, _ = run_bwd_preprocess(
        out,
        dout[:live_q],
        lse,
        scale,
        recompute_p=True,
        o_lo=o_lo,
        bwd_max=bwd_max[:live_q],
        bwd_inv_sum=bwd_inv_sum[:live_q],
    )
    dpsum = torch.zeros((total_q_cap, dpsum_live.shape[-1]), device="cuda", dtype=torch.float32)
    lse_ref = torch.zeros((total_q_cap, lse_ref_live.shape[-1]), device="cuda", dtype=torch.float32)
    dpsum[:live_q] = dpsum_live
    lse_ref[:live_q] = lse_ref_live

    op = SparseMlaBwdMainKernel.get_or_build(
        cutlass.BFloat16, heads, 0, DV, True, True, True, True, has_bwd_stats=True, checked=True
    )
    with compile_target_scope(detect_cuda_compile_target(qv.device.index)):
        kernel = compile_main_bwd(op)

    workers = 4
    ds = torch.zeros((total_q_cap, heads, top_k), device="cuda", dtype=BF16)
    dv_buf = torch.zeros((workers, total_k_cap, 1, DV), device="cuda", dtype=torch.float32)
    dv_buf[:, cu_k[-1].item() :] = 3.25  # canary in unused KV capacity rows
    with initialized_cuda_device(qv):
        kernel(
            dout, v, qv, None, dv_buf, ds, idx, scale, None, dpsum, None, None, lse_ref, bwd_inv_sum, None, cu_q, cu_k
        )
    assert torch.all(dv_buf[:, cu_k[-1].item() :] == 3.25)
    dv = torch.empty((total_k_cap, 1, DV), device="cuda", dtype=torch.float32)
    reduce_deterministic_accum(dv_buf.reshape(workers, -1), dv.reshape(-1), accumulate=False)

    for doc in range(len(cu_q) - 1):
        qs, qe = cu_q[doc].item(), cu_q[doc + 1].item()
        ks, ke = cu_k[doc].item(), cu_k[doc + 1].item()
        if qs == qe:
            continue
        ref_ds, ref_dv, _ = _fp64_ds_dv_dk_doc(
            None, qv[qs:qe], None, v[ks:ke], idx[qs:qe], dout[qs:qe], scale, causal=True
        )
        torch.testing.assert_close(ds[qs:qe].double(), ref_ds, atol=1e-2, rtol=3e-2)
        if ks < ke:
            assert_relative_rms_within(dv[ks:ke], ref_dv, f"doc{doc}_dV", max_eps=3.0)


@pytest.mark.usefixtures("requires_blackwell")
def test_main_kernel_extreme_tied_logits_centered_stats():
    """Centered bwd_stats reconstructs exact P=0.5 for tied 2**26 logits where FP32 LSE absorbs ln(2)."""
    b, sq, sk, heads, top_k = 1, 1, 2, 64, 128
    scale = 0.5
    # Score for keys 0 and 1 is 8192 * 8192 = 2**26; scaled score is 2**25 where FP32 LSE rounds out ln(2).
    qv = torch.zeros((b, sq, heads, DV), device="cuda", dtype=BF16)
    v = torch.zeros((b, sk, 1, DV), device="cuda", dtype=BF16)
    dout = torch.zeros((b, sq, heads, DV), device="cuda", dtype=BF16)
    qv[..., 0] = 8192.0
    v[..., 0] = 8192.0
    dout[..., 1] = 1.0  # orthogonal to V -> dP = dPsum = dS = 0, so dV[:, k, :, 1] == sum_h P_h,k
    idx = torch.full((b, sq, top_k), -1, device="cuda", dtype=torch.int32)
    idx[0, 0, 0] = 0
    idx[0, 0, 1] = 1

    bwd_max = torch.empty((b, sq, heads), device="cuda", dtype=torch.float32)
    bwd_inv_sum = torch.empty((b, sq, heads), device="cuda", dtype=torch.float32)
    out, lse, _, _, o_lo = sparse_mla_fwd(
        qv,
        v,
        idx,
        softmax_scale=scale,
        causal=False,
        bwd_recompute_p=True,
        save_o_lo=True,
        bwd_max=bwd_max,
        bwd_inv_sum=bwd_inv_sum,
    )
    dpsum, lse_ref, _ = run_bwd_preprocess(
        out, dout, lse, scale, recompute_p=True, o_lo=o_lo, bwd_max=bwd_max, bwd_inv_sum=bwd_inv_sum
    )
    op = SparseMlaBwdMainKernel.get_or_build(
        cutlass.BFloat16, heads, 0, DV, False, True, False, False, has_bwd_stats=True, checked=True
    )
    with compile_target_scope(detect_cuda_compile_target(qv.device.index)):
        kernel = compile_main_bwd(op)
    ds = torch.empty((b, sq, heads, top_k), device="cuda", dtype=BF16)
    dv = torch.zeros((b, sk, 1, DV), device="cuda", dtype=torch.float32)
    with initialized_cuda_device(qv):
        kernel(dout, v, qv, None, dv, ds, idx, scale, None, dpsum, None, None, lse_ref, bwd_inv_sum, None, None, None)
    # Each key gets probability 0.5 across 64 heads -> dV[..., 1] == 32.0 (would be 64.0 if LSE absorbed ln(2)).
    torch.testing.assert_close(dv[0, :, 0, 1], torch.full((sk,), 32.0, device="cuda"), atol=1e-4, rtol=1e-4)
    assert torch.all(ds[..., :2] == 0)


@pytest.mark.parametrize("arch", SM100_PTX_ARCHS)
def test_main_bwd_ptx_sync_bulk_and_zero_spills(tmp_path, arch):
    """SparseMlaBwdMainKernel builds clean PTX with 0 B stack and 0 B spills on SM100/SM103/SM107."""
    cases = [
        (
            "main_h128_recomp_mux",
            SparseMlaBwdMainKernel.get_or_build(cutlass.BFloat16, 128, 64, 512, True, True, False, False),
        ),
        (
            "main_h128_saved_p_det",
            SparseMlaBwdMainKernel.get_or_build(cutlass.BFloat16, 128, 0, 512, True, False, True, True),
        ),
        (
            "main_h128_recomp_norope_det",
            SparseMlaBwdMainKernel.get_or_build(
                cutlass.BFloat16, 128, 0, 512, True, True, True, True, has_bwd_stats=True
            ),
        ),
        (
            "main_h65_recomp_stats_det",
            SparseMlaBwdMainKernel.get_or_build(
                cutlass.BFloat16, 65, 64, 512, True, True, False, True, has_bwd_stats=True
            ),
        ),
        (
            "main_h64_recomp_det",
            SparseMlaBwdMainKernel.get_or_build(
                cutlass.BFloat16, 64, 64, 512, False, True, False, True, has_bwd_stats=True
            ),
        ),
    ]
    for name, op in cases:
        sub = tmp_path / name
        sub.mkdir()
        count_only = {op.barrier_offset(ch, "empty") for ch in ("dpt", "st", "dv", "dkr")}
        compile_and_check_ptx(compile_main_bwd, op, arch=arch, out_dir=sub, count_only_offsets=count_only, label=name)
