"""Standalone GPU oracle and PTX zero-spill tests for MLA backward dQ/dQv and dK kernels."""

import re

import pytest
import torch

cutlass = pytest.importorskip("cutlass")

from attn_gym._backends.device import initialized_cuda_device
from attn_gym.sparse._warpdrive_det_reduce import reduce_deterministic_accum
from attn_gym.sparse.gather_attn.impl.warpdrive_mla_bwd.dk import SparseMlaBwdDkKernel, compile_dk_bwd
from attn_gym.sparse.gather_attn.impl.warpdrive_mla_bwd.dq_dqv import (
    SparseMlaBwdDqDqvKernel,
    compile_dq_dqv_bwd,
)
from attn_gym.testing.warpdrive import SM100_PTX_ARCHS, compile_and_check_ptx
from attn_gym.warpdrive.cache.target import compile_target_scope, detect_cuda_compile_target

BF16 = torch.bfloat16


def _gather_with_zero_dummy(table: torch.Tensor, idx: torch.Tensor, valid: torch.Tensor) -> torch.Tensor:
    """Gather ``table[idx]`` safely without multiplying NaN-poisoned excluded rows by zero."""
    dummy = torch.zeros((1, table.shape[-1]), device=table.device, dtype=torch.float64)
    ext = torch.cat([table.double(), dummy], dim=0)
    safe = torch.where(valid, idx.long(), table.shape[0])
    return ext[safe]


@pytest.mark.usefixtures("requires_blackwell")
@pytest.mark.parametrize("heads", [24, 65])
@pytest.mark.parametrize("causal", [False, True])
def test_dq_dqv_kernel_gpu_oracle(heads, causal):
    """SparseMlaBwdDqDqvKernel matches FP64 across multi-stage KV ring wrap, trimmed suffixes, and sliced views."""
    torch.manual_seed(101 + heads + int(causal))
    b, sq, sk, top_k = 2, 4, 32, 384  # 3 KV pairs wrap the 3-stage KV ring and exercise 2-block prefetch
    ds = torch.randn((b, sq, heads, top_k), device="cuda", dtype=BF16) * 0.25
    # Sliced views exercise non-zero base alignment and strided outer K/V layouts.
    k_backing = torch.randn((b, sk + 4, 64), device="cuda", dtype=BF16) * 0.5
    v_backing = torch.randn((b, sk + 4, 512), device="cuda", dtype=BF16) * 0.5
    k = k_backing[:, 2 : 2 + sk]
    v = v_backing[:, 2 : 2 + sk]
    idx = torch.randint(0, sk, (b, sq, top_k), device="cuda", dtype=torch.int32)
    idx[:, :, ::5] = -1
    # Interior all-negative group followed by live keys on token 0; trailing all-negative group on token 1.
    # Suffix trimming runs when is_causal or varlen, so poison the trimmed dS suffix with NaN under causal=True.
    idx[:, 0, 128:256] = -1
    idx[:, 1, 256:384] = -1
    if causal:
        ds[:, 1, :, 256:384] = float("nan")
    if causal:
        # Poison a causally excluded row for q < 3 (row sk-1), keeping q=3 from selecting it.
        idx[0, 3] = torch.where(idx[0, 3] == sk - 1, -1, idx[0, 3])
        k[0, sk - 1] = float("nan")
        v[0, sk - 1] = float("nan")

    dq = torch.empty((b, sq, heads, 64), device="cuda", dtype=BF16)
    dqv = torch.empty((b, sq, heads, 512), device="cuda", dtype=BF16)
    op = SparseMlaBwdDqDqvKernel.get_or_build(cutlass.BFloat16, heads, 64, 512, False, is_causal=causal, checked=True)
    with compile_target_scope(detect_cuda_compile_target(ds.device.index)):
        kernel = compile_dq_dqv_bwd(op)
    with initialized_cuda_device(ds):
        kernel(ds, k, v, dq, dqv, idx, None, None)

    valid = (idx >= 0) & (idx < sk)
    if causal:
        valid &= idx <= (torch.arange(sq, device="cuda")[None, :, None] + sk - sq)
    ds_eff = torch.where(valid.unsqueeze(2), ds.double(), 0.0)
    for bi in range(b):
        for ti in range(sq):
            k_g = _gather_with_zero_dummy(k[bi], idx[bi, ti], valid[bi, ti])
            v_g = _gather_with_zero_dummy(v[bi], idx[bi, ti], valid[bi, ti])
            ref_dq = ds_eff[bi, ti] @ k_g
            ref_dqv = ds_eff[bi, ti] @ v_g
            torch.testing.assert_close(dq[bi, ti].double(), ref_dq, atol=3e-2, rtol=2e-2)
            torch.testing.assert_close(dqv[bi, ti].double(), ref_dqv, atol=4e-2, rtol=2e-2)


@pytest.mark.usefixtures("requires_blackwell")
@pytest.mark.parametrize("heads", [24, 65])
@pytest.mark.parametrize("deterministic", [False, True])
@pytest.mark.parametrize("causal", [False, True])
def test_dk_kernel_gpu_oracle(heads, deterministic, causal):
    """SparseMlaBwdDkKernel wraps its 8-stage accumulator ring and handles causal masks and trimmed suffixes."""
    torch.manual_seed(202 + heads + 10 * int(deterministic) + 100 * int(causal))
    b, sq, sk, top_k = 2, 4, 24, 1152  # 9 M-tiles wrap the 8-stage TMEM accumulator ring and 2-stage index prefetch
    ds = torch.randn((b, sq, heads, top_k), device="cuda", dtype=BF16) * 0.125
    q = torch.randn((b, sq, heads, 64), device="cuda", dtype=BF16) * 0.5
    idx = torch.randint(0, sk, (b, sq, top_k), device="cuda", dtype=torch.int32)
    idx[:, :, ::7] = -1
    # Interior all-negative group followed by live keys; trailing all-negative suffix poisoned with NaN dS.
    idx[:, 0, 128:256] = -1
    idx[:, 1, 896:1152] = -1
    ds[:, 1, :, 896:1152] = float("nan")

    op = SparseMlaBwdDkKernel.get_or_build(
        cutlass.BFloat16, heads, 64, False, deterministic=deterministic, is_causal=causal, checked=True
    )
    with compile_target_scope(detect_cuda_compile_target(ds.device.index)):
        kernel = compile_dk_bwd(op)
    with initialized_cuda_device(ds):
        if deterministic:
            workers = 3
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
            limit = ti + 1 + sk - sq if causal else sk
            valid = (idx[bi, ti] >= 0) & (idx[bi, ti] < limit)
            ds_live = torch.where(valid.unsqueeze(0), ds[bi, ti].double(), 0.0)
            contrib = ds_live.T @ q[bi, ti].double()
            ref_dk[bi].index_add_(0, idx[bi, ti][valid].long(), contrib[valid])
    # BF16 tensor-core inputs accumulate into FP32; random sums over up to ~1000 slots stay well under 2e-2.
    torch.testing.assert_close(dk.double(), ref_dk, atol=2e-2, rtol=1e-2)


@pytest.mark.usefixtures("requires_blackwell")
def test_dk_deterministic_per_worker_and_bit_identity():
    """Deterministic dK assigns q_pos % workers exactly, handles both unique and duplicate tiles, and is bit-identical."""
    b, sq, sk, top_k, workers, heads = 2, 7, 160, 256, 3, 24  # sq > workers -> multiple queries per worker
    # Exact dyadic BF16 values make dS^T @ Q and every FP32 scatter sum exact with zero rounding error.
    ds = torch.full((b, sq, heads, top_k), 0.25, device="cuda", dtype=BF16)
    q = torch.full((b, sq, heads, 64), 0.5, device="cuda", dtype=BF16)
    for ti in range(sq):
        ds[:, ti] = 0.125 * ((ti % 4) + 1)

    idx = torch.full((b, sq, top_k), -1, device="cuda", dtype=torch.int32)
    # Query 0: strictly unique valid keys in both tiles -> exercises the cta_has_dup == 0 fast path.
    idx[:, 0, :128] = torch.arange(128, device="cuda", dtype=torch.int32)
    idx[:, 0, 128:160] = torch.arange(128, 160, device="cuda", dtype=torch.int32)
    # Remaining queries: deliberate in-tile and cross-tile duplicates + OOB positive indices.
    for ti in range(1, sq):
        idx[:, ti, :128] = (torch.arange(128, device="cuda", dtype=torch.int32) % 13) + ti
        idx[:, ti, 128:256] = (torch.arange(128, device="cuda", dtype=torch.int32) % 11) + ti
        idx[:, ti, 15] = sk + 5  # positive OOB -> must be ignored

    op = SparseMlaBwdDkKernel.get_or_build(
        cutlass.BFloat16, heads, 64, False, deterministic=True, is_causal=False, checked=True
    )
    with compile_target_scope(detect_cuda_compile_target(ds.device.index)):
        kernel = compile_dk_bwd(op)

    accum1 = torch.zeros((workers, b, sk, 64), device="cuda", dtype=torch.float32)
    accum2 = torch.zeros((workers, b, sk, 64), device="cuda", dtype=torch.float32)
    with initialized_cuda_device(ds):
        kernel(ds, idx, q, accum1, None, None)
        kernel(ds, idx, q, accum2, None, None)

    assert torch.equal(accum1, accum2)

    ref_accum = torch.zeros((workers, b, sk, 64), device="cuda", dtype=torch.float32)
    for bi in range(b):
        for ti in range(sq):
            w = ti % workers
            valid = (idx[bi, ti] >= 0) & (idx[bi, ti] < sk)
            contrib = (ds[bi, ti].float().T @ q[bi, ti].float())[valid]
            ref_accum[w, bi].index_add_(0, idx[bi, ti][valid].long(), contrib)
    assert torch.equal(accum1, ref_accum)


@pytest.mark.usefixtures("requires_blackwell")
def test_dq_dqv_and_dk_varlen_causal_boundaries():
    """Packed varlen causal kernels handle empty KV docs, S_q > S_k, OOB indices, capacity tails, and no-RoPE dQv."""
    torch.manual_seed(303)
    # 4 packed docs:
    #   doc 0: sq=3, sk=0 (nonempty query doc with zero keys)
    #   doc 1: sq=0, sk=0 (repeated offsets)
    #   doc 2: sq=2, sk=8 (sq < sk)
    #   doc 3: sq=5, sk=3 (sq > sk, so bottom-right causal mask excludes q=0,1 completely!)
    cu_q = torch.tensor([0, 3, 3, 5, 10], device="cuda", dtype=torch.int32)
    cu_k = torch.tensor([0, 0, 0, 8, 11], device="cuda", dtype=torch.int32)
    total_q_cap, total_k_cap = 12, 14  # extra physical capacity beyond cu_q[-1]=10 and cu_k[-1]=11
    heads, top_k = 65, 256

    ds = torch.randn((total_q_cap, heads, top_k), device="cuda", dtype=BF16) * 0.25
    q = torch.randn((total_q_cap, heads, 64), device="cuda", dtype=BF16) * 0.5
    v = torch.randn((total_k_cap, 512), device="cuda", dtype=BF16) * 0.5
    idx = torch.full((total_q_cap, top_k), -1, device="cuda", dtype=torch.int32)
    # Doc 0 (sk=0): supply non-negative indices that must all be masked out.
    idx[0:3, :16] = 0
    # Doc 2 (sk=8): mix valid, causally excluded (row 7 for q=0 has limit=7), positive OOB (10), and -1.
    idx[3:5, :128] = torch.randint(0, 10, (2, 128), device="cuda", dtype=torch.int32)
    idx[3:5, 128:256] = torch.randint(0, 8, (2, 128), device="cuda", dtype=torch.int32)
    idx[3:5, ::9] = -1
    # Poison doc 2 row 7 (excluded for token 3 where limit=7) and keep token 4 from selecting row 7.
    idx[4] = torch.where(idx[4] == 7, -1, idx[4])
    v[7] = float("nan")
    # Doc 3 (sq=5, sk=3): bottom-right limits are [-1, 0, 1, 2, 3].
    idx[5:10, :128] = torch.randint(0, 5, (5, 128), device="cuda", dtype=torch.int32)
    # Inactive capacity tail [10:12] gets nonzero indices that must never touch KV rows.
    idx[10:12, :16] = 0

    # 1. No-RoPE dQv (head_dim_k=0) in packed varlen causal mode
    dqv = torch.empty((total_q_cap, heads, 512), device="cuda", dtype=BF16)
    op_dqv = SparseMlaBwdDqDqvKernel.get_or_build(cutlass.BFloat16, heads, 0, 512, True, is_causal=True, checked=True)
    with compile_target_scope(detect_cuda_compile_target(ds.device.index)):
        dqv_kernel = compile_dq_dqv_bwd(op_dqv)
    with initialized_cuda_device(ds):
        dqv_kernel(ds, None, v, None, dqv, idx, cu_q, cu_k)

    # 2. Deterministic varlen causal dK with sentinel canary in unused KV capacity rows [11:14]
    workers = 3
    accum = torch.zeros((workers, total_k_cap, 64), device="cuda", dtype=torch.float32)
    accum[:, 11:, :] = 7.5
    op_dk = SparseMlaBwdDkKernel.get_or_build(
        cutlass.BFloat16, heads, 64, True, deterministic=True, is_causal=True, checked=True
    )
    with compile_target_scope(detect_cuda_compile_target(ds.device.index)):
        dk_kernel = compile_dk_bwd(op_dk)
    with initialized_cuda_device(ds):
        dk_kernel(ds, idx, q, accum, cu_q, cu_k)
    dk = torch.empty((total_k_cap, 64), device="cuda", dtype=torch.float32)
    reduce_deterministic_accum(accum.reshape(workers, -1), dk.reshape(-1), accumulate=False)

    # Verify unused KV tail canaries were never modified.
    assert torch.all(accum[:, 11:, :] == 7.5)

    ref_dk = torch.zeros((cu_k[-1].item(), 64), device="cuda", dtype=torch.float64)
    for doc in range(len(cu_q) - 1):
        qs, qe = cu_q[doc].item(), cu_q[doc + 1].item()
        ks, ke = cu_k[doc].item(), cu_k[doc + 1].item()
        doc_sq, doc_sk = qe - qs, ke - ks
        for local_q in range(doc_sq):
            t = qs + local_q
            limit = max(0, local_q + 1 + doc_sk - doc_sq)
            valid = (idx[t] >= 0) & (idx[t] < limit)
            ds_live = torch.where(valid.unsqueeze(0), ds[t].double(), 0.0)
            if doc_sk > 0:
                v_g = _gather_with_zero_dummy(v[ks:ke], idx[t], valid)
                ref_dqv = ds_live @ v_g
            else:
                ref_dqv = torch.zeros((heads, 512), device="cuda", dtype=torch.float64)
            torch.testing.assert_close(dqv[t].double(), ref_dqv, atol=4e-2, rtol=2e-2)
            if valid.any():
                contrib = (ds_live.T @ q[t].double())[valid]
                ref_dk[ks:ke].index_add_(0, idx[t][valid].long(), contrib)

    torch.testing.assert_close(dk[: cu_k[-1].item()].double(), ref_dk, atol=3e-2, rtol=2e-2)


@pytest.mark.parametrize("arch", SM100_PTX_ARCHS)
def test_dq_dqv_and_dk_ptx_zero_spills(tmp_path, arch):
    from attn_gym.warpdrive.ptx_check import check_cp_async_handoffs

    cases = [
        (
            "dq_dqv_h64",
            compile_dq_dqv_bwd,
            SparseMlaBwdDqDqvKernel.get_or_build(cutlass.BFloat16, 64, 64, 512, False, is_causal=True),
        ),
        (
            "dq_dqv_h128",
            compile_dq_dqv_bwd,
            SparseMlaBwdDqDqvKernel.get_or_build(cutlass.BFloat16, 128, 64, 512, True, is_causal=True),
        ),
        (
            "dk_h128_det",
            compile_dk_bwd,
            SparseMlaBwdDkKernel.get_or_build(cutlass.BFloat16, 128, 64, True, deterministic=True, is_causal=True),
        ),
    ]
    for name, fn, op in cases:
        sub = tmp_path / name
        sub.mkdir()
        if isinstance(op, SparseMlaBwdDqDqvKernel):
            in_flight = tuple(range(op.barrier_offset("kv"), op.barrier_offset("kv") + op.num_stages_kv * 8, 8))
        else:
            # Epilogue prefetches the next sI index tile with wait_group(1) while releasing the TMEM acc barrier.
            in_flight = tuple(
                range(op.barrier_offset("acc", "empty"), op.barrier_offset("acc", "empty") + op.num_acc_stages * 8, 8)
            )
        ptx = compile_and_check_ptx(fn, op, arch=arch, out_dir=sub, in_flight_offsets=in_flight, label=name)
        if isinstance(op, SparseMlaBwdDqDqvKernel):
            # Confirm the 1-group-in-flight wait_group(1) and tail drain wait_group(0) are both emitted
            # and that weakening wait_group(1) -> wait_group(2) fails cp.async handoff checking.
            waits1 = [m.span(1) for m in re.finditer(r"cp\.async\.wait_group\s+(1);", ptx)]
            assert waits1 and re.search(r"cp\.async\.wait_group\s+0;", ptx)
            for start, end in waits1:
                weaker = check_cp_async_handoffs(ptx[:start] + "2" + ptx[end:], in_flight_offsets=in_flight)
                assert {f.rule for f in weaker} == {"cp-async"}
