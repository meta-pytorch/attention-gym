"""Standalone GPU oracle and PTX zero-spill tests for MLA backward dQ/dQv and dK kernels."""

import shutil
import subprocess
import sys
from pathlib import Path

import pytest
import torch

cutlass = pytest.importorskip("cutlass")

from attn_gym._backends.arch import cutedsl_targets_rubin
from attn_gym.sparse._warpdrive_det_reduce import reduce_deterministic_accum
from attn_gym.sparse.gather_attn.impl.warpdrive_mla_bwd.dk import SparseMlaBwdDkKernel, compile_dk_bwd
from attn_gym.sparse.gather_attn.impl.warpdrive_mla_bwd.dq_dqv import (
    SparseMlaBwdDqDqvKernel,
    compile_dq_dqv_bwd,
)
from attn_gym.warpdrive.cache.target import CompileTarget, compile_target_scope, detect_cuda_compile_target

pytestmark = pytest.mark.usefixtures("requires_blackwell")
BF16 = torch.bfloat16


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


@pytest.mark.parametrize("heads", [24, 65])
@pytest.mark.parametrize("causal", [False, True])
def test_dq_dqv_kernel_gpu_oracle(heads, causal):
    """SparseMlaBwdDqDqvKernel matches FP64 dQ = dS @ K_gathered and dQv = dS @ V_gathered."""
    torch.manual_seed(101 + heads + int(causal))
    b, sq, sk, top_k = 2, 4, 32, 128
    ds = torch.randn((b, sq, heads, top_k), device="cuda", dtype=BF16) * 0.25
    k = torch.randn((b, sk, 64), device="cuda", dtype=BF16) * 0.5
    v = torch.randn((b, sk, 512), device="cuda", dtype=BF16) * 0.5
    idx = torch.randint(0, sk, (b, sq, top_k), device="cuda", dtype=torch.int32)
    idx[:, :, ::5] = -1
    dq = torch.empty((b, sq, heads, 64), device="cuda", dtype=BF16)
    dqv = torch.empty((b, sq, heads, 512), device="cuda", dtype=BF16)
    op = SparseMlaBwdDqDqvKernel.get_or_build(cutlass.BFloat16, heads, 64, 512, False, is_causal=causal, checked=True)
    with compile_target_scope(detect_cuda_compile_target(ds.device.index)):
        kernel = compile_dq_dqv_bwd(op)
    kernel(ds, k, v, dq, dqv, idx, None, None)
    valid = (idx >= 0) & (idx < sk)
    if causal:
        valid &= idx <= (torch.arange(sq, device="cuda")[None, :, None] + sk - sq)
    safe_idx = torch.where(valid, idx, 0).long()
    mask = valid.unsqueeze(2).double()
    ds_eff = ds.double() * mask
    for bi in range(b):
        ref_dq = ds_eff[bi] @ k[bi][safe_idx[bi]].double()
        ref_dqv = ds_eff[bi] @ v[bi][safe_idx[bi]].double()
        torch.testing.assert_close(dq[bi].double(), ref_dq, atol=2e-2, rtol=2e-2)
        torch.testing.assert_close(dqv[bi].double(), ref_dqv, atol=3e-2, rtol=2e-2)


@pytest.mark.parametrize("heads", [24, 65])
@pytest.mark.parametrize("deterministic", [False, True])
def test_dk_kernel_gpu_oracle(heads, deterministic):
    """SparseMlaBwdDkKernel scatters dS^T @ Q into dK accurately in atomic and deterministic modes."""
    torch.manual_seed(202 + heads + int(deterministic))
    b, sq, sk, top_k = 2, 4, 24, 128
    ds = torch.randn((b, sq, heads, top_k), device="cuda", dtype=BF16) * 0.25
    q = torch.randn((b, sq, heads, 64), device="cuda", dtype=BF16) * 0.5
    idx = torch.randint(0, sk, (b, sq, top_k), device="cuda", dtype=torch.int32)
    idx[:, :, ::7] = -1
    op = SparseMlaBwdDkKernel.get_or_build(
        cutlass.BFloat16, heads, 64, False, deterministic=deterministic, is_causal=False, checked=True
    )
    with compile_target_scope(detect_cuda_compile_target(ds.device.index)):
        kernel = compile_dk_bwd(op)
    if deterministic:
        workers = 4
        accum = torch.zeros((workers, b, sk, 64), device="cuda", dtype=torch.float32)
        kernel(ds, idx, q, accum, None, None)
        dk = torch.empty((b, sk, 64), device="cuda", dtype=torch.float32)
        reduce_deterministic_accum(accum.reshape(workers, -1), dk.reshape(-1), accumulate=False)
    else:
        dk = torch.zeros((b, sk, 64), device="cuda", dtype=torch.float32)
        kernel(ds, idx, q, dk, None, None)
    ref_dk = torch.zeros((b, sk, 64), device="cuda", dtype=torch.float64)
    for bi in range(b):
        for ti in range(sq):
            contrib = ds[bi, ti].double().T @ q[bi, ti].double()  # (top_k, 64)
            valid = (idx[bi, ti] >= 0) & (idx[bi, ti] < sk)
            ref_dk[bi].index_add_(0, idx[bi, ti][valid].long(), contrib[valid])
    torch.testing.assert_close(dk.double(), ref_dk, atol=5e-2, rtol=2e-2)


@pytest.mark.parametrize("arch", ["sm_100a", "sm_103a", "sm_107a"])
def test_dq_dqv_and_dk_ptx_zero_spills(tmp_path, arch):
    from attn_gym.warpdrive.named import TMEM_TEARDOWN_BARRIER_ID
    from attn_gym.warpdrive.ptx_check import capture_ptx, check_bulk_copies, check_tcgen05_sync, read_ptx

    if arch == "sm_107a" and not cutedsl_targets_rubin():
        pytest.skip("sm_107a requires CuTeDSL 4.8+")
    ptxas = _ptxas_blackwell()
    cases = [
        (
            "dq_dqv_h64",
            lambda: compile_dq_dqv_bwd.__wrapped__(
                SparseMlaBwdDqDqvKernel.get_or_build(cutlass.BFloat16, 64, 64, 512, False, is_causal=True)
            ),
        ),
        (
            "dq_dqv_h128",
            lambda: compile_dq_dqv_bwd.__wrapped__(
                SparseMlaBwdDqDqvKernel.get_or_build(cutlass.BFloat16, 128, 64, 512, True, is_causal=True)
            ),
        ),
        (
            "dk_h128_det",
            lambda: compile_dk_bwd.__wrapped__(
                SparseMlaBwdDkKernel.get_or_build(cutlass.BFloat16, 128, 64, True, deterministic=True, is_causal=True)
            ),
        ),
    ]
    for name, fn in cases:
        sub = tmp_path / name
        sub.mkdir()
        with compile_target_scope(CompileTarget("cuda", configured_arch=arch)), capture_ptx(sub) as out:
            fn()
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
