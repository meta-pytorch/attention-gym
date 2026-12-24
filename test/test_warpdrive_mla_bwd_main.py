"""Standalone GPU oracle and PTX zero-spill tests for SparseMlaBwdMainKernel."""

import shutil
import subprocess
import sys
from pathlib import Path

import pytest
import torch

cutlass = pytest.importorskip("cutlass")

from attn_gym._backends.arch import cutedsl_targets_rubin
from attn_gym.sparse._warpdrive_det_reduce import reduce_deterministic_accum
from attn_gym.sparse.gather_attn.impl.warpdrive_mla_bwd.main import SparseMlaBwdMainKernel, compile_main_bwd
from attn_gym.sparse.gather_attn.impl.warpdrive_mla_bwd.preprocess import run_bwd_preprocess
from attn_gym.sparse.gather_attn.impl.warpdrive_mla_fwd import sparse_mla_fwd
from attn_gym.warpdrive.cache.target import CompileTarget, compile_target_scope, detect_cuda_compile_target

BF16 = torch.bfloat16
DV = 512


def _ptxas_blackwell() -> Path:
    try:
        import triton
    except ModuleNotFoundError:
        pass
    else:
        bundled = Path(triton.__file__).resolve().parent / "backends/nvidia/bin/ptxas-blackwell"
        if bundled.is_file():
            return bundled
    for binary in Path(sys.prefix).glob("lib/python*/site-packages/triton/backends/nvidia/bin/ptxas-blackwell"):
        if binary.is_file():
            return binary
    binary = shutil.which("ptxas-blackwell")
    if binary is None:
        pytest.fail("ptxas-blackwell not found")
    return Path(binary)


def _fp64_ds_dv_dk(q, qv, k, v, idx, dout, scale, *, causal: bool):
    b, sq, _h, _ = qv.shape
    sk = v.shape[1]
    k_lim = torch.arange(sq, device=qv.device).view(1, sq, 1) + 1 + sk - sq if causal else sk
    valid = (idx >= 0) & (idx < k_lim)
    safe_idx = idx.clamp(0, sk - 1).long()
    b_idx = torch.arange(b, device=qv.device).view(b, 1, 1)
    v_g = v.double().squeeze(2)[b_idx, safe_idx]
    scores = torch.einsum("bshd,bskd->bshk", qv.double(), v_g)
    if q is not None and k is not None:
        scores = scores + torch.einsum("bshd,bskd->bshk", q.double(), k.double().squeeze(2)[b_idx, safe_idx])
    scores = (scores * scale).masked_fill(~valid.unsqueeze(2), float("-inf"))
    probs = torch.softmax(scores, dim=-1)
    probs = torch.where(valid.unsqueeze(2), probs, torch.zeros_like(probs))
    dp = torch.einsum("bshd,bskd->bshk", dout.double(), v_g)
    out_ref = torch.einsum("bshk,bskd->bshd", probs, v_g)
    dpsum = (dout.double() * out_ref).sum(dim=-1, keepdim=True)
    ds = torch.where(valid.unsqueeze(2), probs * (dp - dpsum) * scale, torch.zeros_like(probs))
    dv = torch.zeros((b, sk, 1, DV), device=qv.device, dtype=torch.float64)
    dk = torch.zeros((b, sk, 1, q.shape[-1]), device=qv.device, dtype=torch.float64) if q is not None else None
    for bi in range(b):
        for ti in range(sq):
            m = valid[bi, ti]
            if not m.any():
                continue
            rows = idx[bi, ti, m].long()
            dv[bi, :, 0].index_add_(
                0,
                rows,
                probs[bi, ti, :, m].T @ dout[bi, ti].double() + ds[bi, ti, :, m].T @ qv[bi, ti].double(),
            )
            if dk is not None:
                dk[bi, :, 0].index_add_(0, rows, ds[bi, ti, :, m].T @ q[bi, ti].double())
    return ds, dv, dk


@pytest.mark.usefixtures("requires_blackwell")
@pytest.mark.parametrize("heads", [64, 128])
@pytest.mark.parametrize("recompute_p", [True, False], ids=["recompute-p", "saved-p"])
@pytest.mark.parametrize("deterministic", [False, True], ids=["atomic", "det"])
@pytest.mark.parametrize("causal", [False, True], ids=["noncausal", "causal"])
def test_main_kernel_gpu_oracle_batched(heads, recompute_p, deterministic, causal):
    """SparseMlaBwdMainKernel matches FP64 dS, dV, and fused RoPE dK across modes and suffix trim."""
    torch.manual_seed(303 + heads + int(recompute_p) * 10 + int(deterministic) * 100 + int(causal) * 1000)
    b, sq, sk, top_k, dr = 2, 4, 32, 256, 64
    scale = 0.0625
    qv = torch.randn((b, sq, heads, DV), device="cuda", dtype=BF16) * 0.25
    v = torch.randn((b, sk, 1, DV), device="cuda", dtype=BF16) * 0.25
    q = torch.randn((b, sq, heads, dr), device="cuda", dtype=BF16) * 0.25
    k = torch.randn((b, sk, 1, dr), device="cuda", dtype=BF16) * 0.25
    dout = torch.randn((b, sq, heads, DV), device="cuda", dtype=BF16) * 0.25
    idx = torch.randint(0, sk, (b, sq, top_k), device="cuda", dtype=torch.int32)
    # Unsorted interior holes + trailing all-negative suffix block to exercise suffix trim.
    idx[:, :, 1::11] = -1
    idx[:, :, 128:] = -1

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
    dpsum, lse_log2, scale_p = run_bwd_preprocess(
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
    ds = torch.full((b, sq, heads, top_k), float("nan"), device="cuda", dtype=BF16)
    fuse_dk = op.fuse_dk_rope
    workers = 4 if deterministic else 0
    dv_buf = (
        torch.zeros((workers, b, sk, 1, DV), device="cuda", dtype=torch.float32)
        if deterministic
        else torch.zeros((b, sk, 1, DV), device="cuda", dtype=torch.float32)
    )
    dk_buf = (
        torch.zeros((workers, b, sk, 1, dr), device="cuda", dtype=torch.float32)
        if (fuse_dk and deterministic)
        else torch.zeros((b, sk, 1, dr), device="cuda", dtype=torch.float32)
        if fuse_dk
        else None
    )
    with compile_target_scope(detect_cuda_compile_target(qv.device.index)):
        kernel = compile_main_bwd(op)
    kernel(
        dout,
        v,
        qv,
        p_buf if not recompute_p else None,
        dv_buf,
        ds,
        idx,
        scale,
        scale_p,
        dpsum,
        q if recompute_p else None,
        k if recompute_p else None,
        lse_log2 if recompute_p else None,
        bwd_inv_sum if recompute_p else None,
        dk_buf,
        None,
        None,
    )
    if deterministic:
        dv = torch.empty((b, sk, 1, DV), device="cuda", dtype=torch.float32)
        reduce_deterministic_accum(dv_buf.reshape(workers, -1), dv.reshape(-1), accumulate=False)
        dk = None
        if fuse_dk:
            dk = torch.empty((b, sk, 1, dr), device="cuda", dtype=torch.float32)
            reduce_deterministic_accum(dk_buf.reshape(workers, -1), dk.reshape(-1), accumulate=False)
    else:
        dv, dk = dv_buf, dk_buf

    ref_ds, ref_dv, ref_dk = _fp64_ds_dv_dk(q, qv, k, v, idx, dout, scale, causal=causal)
    if causal:
        torch.testing.assert_close(ds[..., :128].double(), ref_ds[..., :128], atol=2e-2, rtol=2e-2)
        assert ds[..., 128:].isnan().all()
    else:
        torch.testing.assert_close(ds.double(), ref_ds, atol=2e-2, rtol=2e-2)
    torch.testing.assert_close(dv.double(), ref_dv, atol=2e-2, rtol=2e-2)
    if dk is not None:
        torch.testing.assert_close(dk.double(), ref_dk, atol=2e-2, rtol=2e-2)


@pytest.mark.parametrize("arch", ["sm_100a", "sm_103a", "sm_107a"])
def test_main_bwd_ptx_sync_bulk_and_zero_spills(tmp_path, arch):
    """SparseMlaBwdMainKernel builds clean PTX with 0 B stack and 0 B spills on SM100/SM103/SM107."""
    from attn_gym.warpdrive.named import TMEM_TEARDOWN_BARRIER_ID
    from attn_gym.warpdrive.ptx_check import capture_ptx, check_bulk_copies, check_tcgen05_sync, read_ptx

    if arch == "sm_107a" and not cutedsl_targets_rubin():
        pytest.skip("sm_107a requires CuTeDSL 4.8+")
    ptxas = _ptxas_blackwell()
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
            "main_h64_recomp_det",
            SparseMlaBwdMainKernel.get_or_build(cutlass.BFloat16, 64, 64, 512, False, True, False, True),
        ),
    ]
    for name, op in cases:
        sub = tmp_path / name
        sub.mkdir()
        with compile_target_scope(CompileTarget("cuda", configured_arch=arch)), capture_ptx(sub) as out:
            compile_main_bwd.__wrapped__(op)
        ptx_file = next(out.glob("*.ptx"))
        ptx = read_ptx(ptx_file)
        assert f".target {arch}" in ptx
        assert check_tcgen05_sync(ptx, teardown_barrier=TMEM_TEARDOWN_BARRIER_ID) == []
        assert check_bulk_copies(ptx) == []
        res = subprocess.run(
            [ptxas, "-O3", f"-arch={arch}", "-v", ptx_file, "-o", sub / "out.cubin"],
            capture_output=True,
            text=True,
            check=False,
        )
        if res.returncode and f"Value '{arch}' is not defined for option 'gpu-name'" in res.stderr:
            pytest.skip(f"{ptxas} does not support {arch}")
        assert res.returncode == 0, res.stderr
        assert "0 bytes stack frame, 0 bytes spill stores, 0 bytes spill loads" in res.stderr, f"{name}: {res.stderr}"
