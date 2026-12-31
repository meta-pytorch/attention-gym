"""Tests for native warpdrive sparse MLA backward (non-deterministic and bitwise-deterministic)."""

from __future__ import annotations

import pytest
import torch

from attn_gym.testing.bitwise import assert_bitwise
from attn_gym.testing.kda import assert_low_precision_accuracy, assert_relative_rms_within

pytest.importorskip("cutlass.cute")

from attn_gym.sparse.gather_attn.impl.warpdrive_mla_bwd import (
    _balance_det_workers,
    compile_dk_bwd,
    compile_dq_dqv_bwd,
    compile_main_bwd,
    sparse_mla_bwd,
)
from attn_gym.sparse.gather_attn.impl.warpdrive_mla_bwd.preprocess import (
    SparseMlaBwdPreprocessKernel,
    compile_dsink_reduce,
    compile_preprocess,
)
from attn_gym.sparse.gather_attn.impl.warpdrive_mla_fwd import sparse_mla_fwd

requires_blackwell = pytest.mark.usefixtures("requires_blackwell")

BF16 = torch.bfloat16
DV = 512


def _cu(lens: list[int]) -> torch.Tensor:
    return torch.tensor([0, *torch.tensor(lens).cumsum(0).tolist()], device="cuda", dtype=torch.int32)


def _make_operands(q_lead: tuple[int, ...], k_lead: tuple[int, ...], H: int, D: int = 64, *, sink: bool = False):
    q = torch.randn(*q_lead, H, D, device="cuda", dtype=BF16) * 0.2 if D > 0 else None
    qv = torch.randn(*q_lead, H, DV, device="cuda", dtype=BF16) * 0.2
    k = torch.randn(*k_lead, 1, D, device="cuda", dtype=BF16) * 0.2 if D > 0 else None
    v = torch.randn(*k_lead, 1, DV, device="cuda", dtype=BF16) * 0.2
    dout = torch.randn(*q_lead, H, DV, device="cuda", dtype=BF16) * 0.2
    s = torch.randn(H, device="cuda", dtype=torch.float32) * 0.4 if sink else None
    return q, qv, k, v, dout, s, (D + DV) ** -0.5


def _ref_mla_bwd_batched(q, qv, k, v, idx, dout, scale, *, causal: bool = False, sink=None, dtype=torch.float32):
    """Autograd reference for batched sparse MLA forward + backward."""
    B, Sq, H, _ = qv.shape
    Sk, K = v.shape[1], idx.shape[-1]
    qv_f = qv.detach().to(dtype).requires_grad_()
    v_f = v.detach().to(dtype).requires_grad_()
    q_f = q.detach().to(dtype).requires_grad_() if q is not None else None
    k_f = k.detach().to(dtype).requires_grad_() if k is not None else None
    sink_f = sink.detach().to(dtype).requires_grad_() if sink is not None else None

    if Sk == 0:
        lse = (
            sink_f.view(1, 1, H).expand(B, Sq, H).clone()
            if sink_f is not None
            else torch.full((B, Sq, H), float("-inf"), device=qv.device, dtype=torch.float32)
        )
        return (
            torch.zeros_like(qv),
            torch.zeros_like(qv),
            lse,
            torch.zeros((B, Sq, H, K), device=qv.device, dtype=qv.dtype),
            torch.full((B, Sq, K // 128, H), float("-inf"), device=qv.device, dtype=torch.float32),
            torch.zeros_like(q_f) if q_f is not None else None,
            torch.zeros_like(k_f) if k_f is not None else None,
            torch.zeros_like(v_f),
            torch.zeros_like(qv_f),
            torch.zeros_like(sink_f) if sink_f is not None else None,
        )

    k_lim = torch.arange(Sq, device=qv.device).view(1, Sq, 1) + 1 + Sk - Sq if causal else Sk
    valid = (idx >= 0) & (idx < k_lim)
    safe_idx = idx.clamp(0, max(Sk - 1, 0))
    b_idx = torch.arange(B, device=qv.device).view(B, 1, 1)
    v_g = v_f.squeeze(2)[b_idx, safe_idx]

    S = torch.einsum("bshd,bskd->bshk", qv_f, v_g)
    if q_f is not None and k_f is not None:
        S = S + torch.einsum("bshd,bskd->bshk", q_f, k_f.squeeze(2)[b_idx, safe_idx])

    S_masked = S.masked_fill(~valid.unsqueeze(2), float("-inf"))
    S_scaled = S_masked * scale
    if sink_f is not None:
        lse = torch.logsumexp(torch.cat([S_scaled, sink_f.view(1, 1, H, 1).expand(B, Sq, H, 1)], dim=-1), dim=-1)
    else:
        lse = torch.logsumexp(S_scaled, dim=-1)

    S_grp = S_masked.view(B, Sq, H, K // 128, 128)
    row_max_h = S_grp.max(dim=-1).values
    rm_safe = torch.where(torch.isneginf(row_max_h), torch.zeros_like(row_max_h), row_max_h)
    p_unnorm = (
        torch.exp((S_grp - rm_safe.unsqueeze(-1)) * scale)
        .masked_fill(~valid.view(B, Sq, 1, K // 128, 128), 0.0)
        .view(B, Sq, H, K)
    )
    row_max = row_max_h.transpose(2, 3).contiguous()

    lse_safe = torch.where(torch.isneginf(lse), torch.zeros_like(lse), lse)
    P = torch.exp(S_scaled - lse_safe.unsqueeze(-1)).masked_fill(~valid.unsqueeze(2), 0.0)
    out_f = torch.einsum("bshk,bskd->bshd", P, v_g)
    (out_f * dout.to(dtype)).sum().backward()

    out_bf16 = out_f.to(qv.dtype).detach()
    o_lo = (out_f - out_bf16.float()).to(qv.dtype).detach()
    return (
        out_bf16,
        o_lo,
        lse.detach(),
        p_unnorm.to(qv.dtype).detach(),
        row_max.detach(),
        q_f.grad.detach() if q_f is not None else None,
        k_f.grad.detach() if k_f is not None else None,
        v_f.grad.detach(),
        qv_f.grad.detach(),
        sink_f.grad.detach() if sink_f is not None else None,
    )


def _ref_mla_bwd_varlen(q, qv, k, v, idx, dout, cu_q, cu_k, scale, *, causal: bool = False, sink=None):
    """Exact FP32 autograd reference for varlen sparse MLA forward + backward."""
    parts = {name: [] for name in ("out", "o_lo", "lse", "p", "rm", "dq", "dk", "dv", "dqv")}
    dsink_acc = torch.zeros_like(sink, dtype=torch.float32) if sink is not None else None
    for d in range(cu_q.shape[0] - 1):
        qs, qe, ks, ke = int(cu_q[d]), int(cu_q[d + 1]), int(cu_k[d]), int(cu_k[d + 1])
        if qe == qs:
            if ke > ks:
                if k is not None:
                    parts["dk"].append(torch.zeros((ke - ks, 1, k.shape[-1]), device=k.device, dtype=torch.float32))
                parts["dv"].append(torch.zeros((ke - ks, 1, v.shape[-1]), device=v.device, dtype=torch.float32))
            continue
        res = _ref_mla_bwd_batched(
            q[qs:qe].unsqueeze(0) if q is not None else None,
            qv[qs:qe].unsqueeze(0),
            k[ks:ke].unsqueeze(0) if k is not None else None,
            v[ks:ke].unsqueeze(0),
            idx[qs:qe].unsqueeze(0),
            dout[qs:qe].unsqueeze(0),
            scale,
            causal=causal,
            sink=sink,
        )
        for name, t in zip(("out", "o_lo", "lse", "p", "rm", "dq", "dk", "dv", "dqv"), res[:9]):
            if t is not None:
                parts[name].append(t.squeeze(0))
        if dsink_acc is not None:
            dsink_acc = dsink_acc + res[9]
    cat = lambda key: torch.cat(parts[key], dim=0) if parts[key] else None
    return (
        cat("out"),
        cat("o_lo"),
        cat("lse"),
        cat("p"),
        cat("rm"),
        cat("dq") if q is not None else None,
        cat("dk") if k is not None else None,
        cat("dv"),
        cat("dqv"),
        dsink_acc,
    )


def _assert_grads_close(dq, dk, dv, dqv, dsink, rq, rk, rv, rqv, rsink):
    for name, got, ref, base_atol in (
        ("dqv", dqv, rqv, 2e-3),
        ("dv", dv, rv, 5e-3),
        ("dq", dq, rq, 2e-3),
        ("dk", dk, rk, 5e-3),
        ("dsink", dsink, rsink, 5e-3),
    ):
        if ref is None:
            continue
        assert got is not None and torch.isfinite(got).all(), f"{name} non-finite"
        torch.testing.assert_close(got.float(), ref, atol=max(base_atol, 5e-3 * float(ref.abs().max())), rtol=2e-2)


@pytest.mark.parametrize(
    ("B", "Sq", "Sk", "H", "D", "K", "recompute_p", "causal", "det", "use_sink", "use_olo"),
    [
        # Primary H=128 paths (2-CTA dQ/dQv + standalone dK)
        (1, 64, 512, 128, 64, 256, True, False, False, False, False),
        (1, 64, 512, 128, 64, 256, True, True, True, True, True),
        (1, 32, 384, 128, 64, 256, False, False, False, False, False),
        (1, 32, 384, 128, 64, 256, False, True, True, True, True),
        (2, 48, 512, 128, 64, 512, True, True, True, False, False),
        # Primary H=64 paths (1-CTA dQ/dQv + fused dK_rope when recompute_p=True)
        (1, 64, 512, 64, 64, 256, True, False, False, False, False),
        (1, 64, 512, 64, 64, 256, True, True, True, True, True),
        (1, 32, 384, 64, 64, 256, False, True, True, True, False),
        (2, 48, 512, 64, 64, 512, True, False, True, False, False),
        # Non-tile-multiple head counts + boundary H=1, H=65 + non-pow2 top_k=384
        (2, 32, 256, 96, 64, 256, True, True, True, True, False),
        (2, 32, 256, 48, 64, 256, True, False, False, False, False),
        (1, 32, 256, 32, 64, 128, True, True, True, False, False),
        (1, 16, 256, 1, 64, 128, True, True, True, True, False),
        (1, 16, 384, 65, 64, 384, True, False, True, False, False),
        # No-RoPE (head_dim == 0)
        (1, 48, 384, 128, 0, 256, True, False, True, False, False),
        (1, 48, 384, 64, 0, 256, False, True, False, True, False),
    ],
)
@requires_blackwell
def test_batched_correctness(B, Sq, Sk, H, D, K, recompute_p, causal, det, use_sink, use_olo):
    torch.manual_seed(100 + H + K + int(det) * 7 + int(causal) * 3)
    q, qv, k, v, dout, sink, scale = _make_operands((B, Sq), (B, Sk), H, D, sink=use_sink)
    idx = torch.randint(0, Sk, (B, Sq, K), device="cuda", dtype=torch.int32)
    idx[:, :, :6] = idx[:, :, 0:1]
    idx[:, :, -9:-3] = -1
    idx[:, :, -3:] = Sk + 5

    out, o_lo, lse, _, _, *refs = _ref_mla_bwd_batched(q, qv, k, v, idx, dout, scale, causal=causal, sink=sink)
    if not recompute_p:
        # Exercise the real native forward tape end-to-end.
        out, lse, p_unnorm, row_max, o_lo = sparse_mla_fwd(
            qv, v, idx, q_rope=q, k_rope=k, softmax_scale=scale, causal=causal, attention_sink=sink, return_p=True
        )
    else:
        p_unnorm = row_max = None
    grads = sparse_mla_bwd(
        dout,
        out,
        qv,
        v,
        lse,
        idx,
        q=q,
        k=k,
        p=p_unnorm,
        row_max=row_max,
        o_lo=o_lo if use_olo else None,
        softmax_scale=scale,
        causal=causal,
        attention_sink=sink,
        recompute_p=recompute_p,
        deterministic=det,
    )
    torch.cuda.synchronize()
    _assert_grads_close(*grads, *refs)


@pytest.mark.parametrize(
    ("H", "recompute_p", "causal", "det", "token_chunk"),
    [
        (128, True, False, False, None),
        (128, True, True, True, None),
        (128, True, True, True, 23),
        (128, False, True, False, 29),
        (64, True, True, True, 19),
        (64, False, False, True, None),
    ],
)
@requires_blackwell
def test_varlen_correctness(H, recompute_p, causal, det, token_chunk):
    torch.manual_seed(2026 + H + int(det) * 11 + int(causal) * 5)
    q_lens, k_lens, K = [17, 0, 35, 29], [192, 64, 256, 300], 256
    cu_q, cu_k = _cu(q_lens), _cu(k_lens)
    q, qv, k, v, dout, sink, scale = _make_operands((int(cu_q[-1]),), (int(cu_k[-1]),), H, sink=True)
    idx_parts = []
    for ql, kl in zip(q_lens, k_lens):
        if ql == 0:
            continue
        di = torch.randint(0, kl, (ql, K), device="cuda", dtype=torch.int32)
        di[:, :4], di[:, -5:-2], di[:, -2:] = di[:, 0:1], -1, kl + 3
        idx_parts.append(di)
    idx = torch.cat(idx_parts, dim=0)

    out, o_lo, lse, p_unnorm, row_max, *refs = _ref_mla_bwd_varlen(
        q, qv, k, v, idx, dout, cu_q, cu_k, scale, causal=causal, sink=sink
    )
    grads = sparse_mla_bwd(
        dout,
        out,
        qv,
        v,
        lse,
        idx,
        q=q,
        k=k,
        p=None if recompute_p else p_unnorm,
        row_max=None if recompute_p else row_max,
        o_lo=o_lo,
        softmax_scale=scale,
        causal=causal,
        cu_seqlens_q=cu_q,
        cu_seqlens_k=cu_k,
        attention_sink=sink,
        recompute_p=recompute_p,
        token_chunk=token_chunk,
        deterministic=det,
    )
    torch.cuda.synchronize()
    _assert_grads_close(*grads, *refs)


@pytest.mark.parametrize("det", [False, True])
@pytest.mark.parametrize("recompute_p", [True, False])
@requires_blackwell
def test_batched_token_chunk_with_causal_k_clamp(det, recompute_p):
    """Chunked batched backward (including early causal chunks where k_end <= 0) matches unchunked."""
    torch.manual_seed(77 + int(det) * 13 + int(recompute_p))
    q, qv, k, v, dout, sink, scale = _make_operands((1, 60), (1, 40), 128, sink=True)
    idx = torch.randint(0, 40, (1, 60, 256), device="cuda", dtype=torch.int32)
    idx[:, :, -4:] = -1
    out, o_lo, lse, p_unnorm, row_max, *refs = _ref_mla_bwd_batched(
        q, qv, k, v, idx, dout, scale, causal=True, sink=sink
    )
    kw = {
        "q": q,
        "k": k,
        "p": None if recompute_p else p_unnorm,
        "row_max": None if recompute_p else row_max,
        "o_lo": o_lo,
        "softmax_scale": scale,
        "causal": True,
        "attention_sink": sink,
        "recompute_p": recompute_p,
        "deterministic": det,
    }
    g_ch = sparse_mla_bwd(dout, out, qv, v, lse, idx, token_chunk=16, **kw)
    g_un = sparse_mla_bwd(dout, out, qv, v, lse, idx, token_chunk=None, **kw)
    torch.cuda.synchronize()
    _assert_grads_close(*g_ch, *refs)
    for got, ref, tol in zip(g_ch, g_un, (1e-5, 1e-4, 1e-4, 1e-5, 1e-5)):
        torch.testing.assert_close(got, ref, atol=tol, rtol=tol)


@pytest.mark.parametrize("det", [False, True])
@requires_blackwell
def test_all_masked_and_extreme_duplicates_and_prealloc(det):
    """Verify all-masked rows, OOB rows, 100% duplicate keys, and preallocated accumulation buffers."""
    torch.manual_seed(999 + int(det))
    q, qv, k, v, dout, _, scale = _make_operands((1, 24), (1, 128), 128)
    idx = torch.randint(0, 128, (1, 24, 256), device="cuda", dtype=torch.int32)
    idx[:, 0, :], idx[:, 1, :], idx[:, 2, :] = -1, 138, 7
    out, _, lse, _, _, *refs = _ref_mla_bwd_batched(q, qv, k, v, idx, dout, scale)

    dv_init, dk_init = torch.full_like(v, 0.25, dtype=torch.float32), torch.full_like(k, -0.5, dtype=torch.float32)
    dv_buf, dk_buf, dq_buf, dqv_buf = dv_init.clone(), dk_init.clone(), torch.empty_like(q), torch.empty_like(qv)
    dq, dk, dv, dqv, _ = sparse_mla_bwd(
        dout,
        out,
        qv,
        v,
        lse,
        idx,
        q=q,
        k=k,
        softmax_scale=scale,
        recompute_p=True,
        deterministic=det,
        dq=dq_buf,
        dk=dk_buf,
        dv=dv_buf,
        dqv=dqv_buf,
    )
    torch.cuda.synchronize()
    assert dq is dq_buf and dk is dk_buf and dv is dv_buf and dqv is dqv_buf
    _assert_grads_close(dq, dk - dk_init, dv - dv_init, dqv, None, *refs)


@pytest.mark.parametrize(
    ("H", "recompute_p", "det", "varlen"),
    [
        (128, True, False, False),
        (128, True, True, False),
        (128, False, False, False),
        (64, True, False, False),
        (64, True, True, False),
        (128, True, True, True),
    ],
)
@requires_blackwell
def test_checked_builds(H, recompute_p, det, varlen):
    """Run warpdrive checked=True builds on multi-tile, duplicate-key, and masked inputs."""
    torch.manual_seed(314 + H + int(det) * 3 + int(varlen) * 5)
    K = 256
    if varlen:
        cu_q, cu_k = _cu([9, 12]), _cu([128, 172])
        q, qv, k, v, dout, sink, scale = _make_operands((21,), (300,), H, sink=True)
        idx = torch.cat(
            [
                torch.randint(0, 128, (9, K), device="cuda", dtype=torch.int32),
                torch.randint(0, 172, (12, K), device="cuda", dtype=torch.int32),
            ],
            dim=0,
        )
        idx[:, :3], idx[0, :] = idx[:, 0:1], -1
        out, _, lse, p_unnorm, row_max, *refs = _ref_mla_bwd_varlen(
            q, qv, k, v, idx, dout, cu_q, cu_k, scale, causal=True, sink=sink
        )
    else:
        cu_q = cu_k = None
        q, qv, k, v, dout, sink, scale = _make_operands((1, 16), (1, 256), H, sink=True)
        idx = torch.randint(0, 256, (1, 16, K), device="cuda", dtype=torch.int32)
        idx[:, :, :4], idx[:, 0, :] = idx[:, :, 0:1], -1
        out, _, lse, p_unnorm, row_max, *refs = _ref_mla_bwd_batched(q, qv, k, v, idx, dout, scale, sink=sink)

    grads = sparse_mla_bwd(
        dout,
        out,
        qv,
        v,
        lse,
        idx,
        q=q,
        k=k,
        p=None if recompute_p else p_unnorm,
        row_max=None if recompute_p else row_max,
        softmax_scale=scale,
        causal=varlen,
        cu_seqlens_q=cu_q,
        cu_seqlens_k=cu_k,
        attention_sink=sink,
        recompute_p=recompute_p,
        deterministic=det,
        checked=True,
    )
    torch.cuda.synchronize()
    _assert_grads_close(*grads, *refs)


@pytest.mark.parametrize(
    ("H", "recompute_p", "varlen", "token_chunk"),
    [(128, True, False, None), (64, True, False, None), (128, False, False, None), (128, True, True, 47)],
)
@requires_blackwell
def test_bitwise_determinism_10x(H, recompute_p, varlen, token_chunk):
    """Verify 10 consecutive deterministic runs produce bit-identical gradients."""
    torch.manual_seed(1337 + H + int(varlen))
    K = 512
    if varlen:
        q_lens, k_lens = [64, 96, 80], [512, 640, 512]
        cu_q, cu_k = _cu(q_lens), _cu(k_lens)
        q, qv, k, v, dout, sink, scale = _make_operands((int(cu_q[-1]),), (int(cu_k[-1]),), H, sink=True)
        idx = torch.cat(
            [torch.randint(0, kl // 4, (ql, K), device="cuda", dtype=torch.int32) for ql, kl in zip(q_lens, k_lens)],
            dim=0,
        )
        out, _, lse, p_unnorm, row_max, *_ = _ref_mla_bwd_varlen(
            q, qv, k, v, idx, dout, cu_q, cu_k, scale, causal=True, sink=sink
        )
    else:
        cu_q = cu_k = None
        q, qv, k, v, dout, sink, scale = _make_operands((1, 256), (1, 512), H, sink=True)
        idx = torch.randint(0, 128, (1, 256, K), device="cuda", dtype=torch.int32)
        idx[:, :, -5:] = -1
        out, _, lse, p_unnorm, row_max, *_ = _ref_mla_bwd_batched(q, qv, k, v, idx, dout, scale, causal=True, sink=sink)

    baseline = None
    for run in range(10):
        res = sparse_mla_bwd(
            dout,
            out,
            qv,
            v,
            lse,
            idx,
            q=q,
            k=k,
            p=None if recompute_p else p_unnorm,
            row_max=None if recompute_p else row_max,
            softmax_scale=scale,
            causal=True,
            cu_seqlens_q=cu_q,
            cu_seqlens_k=cu_k,
            attention_sink=sink,
            recompute_p=recompute_p,
            token_chunk=token_chunk,
            deterministic=True,
        )
        torch.cuda.synchronize()
        if baseline is None:
            baseline = res
        else:
            for name, a, b in zip(("dq", "dk", "dv", "dqv", "dsink"), baseline, res):
                assert torch.equal(a, b), f"Run {run} differed bitwise on {name}"


@requires_blackwell
@pytest.mark.parametrize("H", [64, 128], ids=["fused-dk", "unfused-dk"])
def test_balanced_det_workers_gradients(H):
    torch.manual_seed(42)
    Sq, Sk, K = 128, 4096, 256
    q, qv, k, v, dout, sink, scale = _make_operands((1, Sq), (1, Sk), H, sink=True)
    idx = torch.randint(Sk, (1, Sq, K), device="cuda", dtype=torch.int32)
    out, lse, _, _, o_lo = sparse_mla_fwd(
        qv, v, idx, q_rope=q, k_rope=k, softmax_scale=scale, attention_sink=sink, save_o_lo=True
    )

    def backward():
        return sparse_mla_bwd(
            dout,
            out,
            qv,
            v,
            lse,
            idx,
            q=q,
            k=k,
            o_lo=o_lo,
            softmax_scale=scale,
            attention_sink=sink,
            deterministic=True,
        )

    grads = backward()
    assert_bitwise(backward(), grads, "eager repeat")
    graph = torch.cuda.CUDAGraph()
    with torch.cuda.graph(graph):
        captured = backward()
    for _ in range(2):
        graph.replay()
        assert_bitwise(captured, grads, "graph replay")

    eager = _ref_mla_bwd_batched(q, qv, k, v, idx, dout, scale, sink=sink, dtype=BF16)[5:]
    exact = _ref_mla_bwd_batched(q, qv, k, v, idx, dout, scale, sink=sink, dtype=torch.float64)[5:]
    for name, got, high, low in zip(("dq", "dk", "dv", "dqv", "dsink"), grads, exact, eager, strict=True):
        assert_low_precision_accuracy(got, high, low, name, source_dtype=BF16)
        assert_relative_rms_within(got, high, name, max_eps=2.0, source_dtype=BF16)


@requires_blackwell
def test_float16_and_dtype_mismatch_rejected():
    """Sparse MLA backward is BF16-only; float16 and mismatched dtypes must raise ValueError."""
    q, qv, k, v, dout, _, _ = _make_operands((1, 8), (1, 128), 64)
    out = torch.randn_like(qv)
    lse = torch.zeros(1, 8, 64, device="cuda", dtype=torch.float32)
    idx = torch.randint(0, 128, (1, 8, 128), device="cuda", dtype=torch.int32)
    with pytest.raises(ValueError, match="bfloat16"):
        sparse_mla_bwd(dout.half(), out.half(), qv.half(), v.half(), lse, idx, q=q.half(), k=k.half())
    with pytest.raises(ValueError, match="o_lo.dtype"):
        sparse_mla_bwd(dout, out, qv, v, lse, idx, q=q, k=k, o_lo=out.half())


@pytest.mark.parametrize("det", [False, True])
@pytest.mark.parametrize("varlen", [False, True])
@requires_blackwell
def test_empty_queries(det, varlen):
    """Empty query inputs return cleanly and preserve preallocated dK/dV buffers untouched."""
    q_lead, k_lead = ((0,), (64,)) if varlen else ((1, 0), (1, 64))
    q, qv, k, v, dout, sink, _ = _make_operands(q_lead, k_lead, 64, sink=True)
    out = torch.empty_like(qv)
    lse = torch.empty(*q_lead, 64, device="cuda", dtype=torch.float32)
    idx = torch.empty(*q_lead, 128, device="cuda", dtype=torch.int32)
    cu_q, cu_k = (_cu([0, 0]), _cu([32, 32])) if varlen else (None, None)

    dq, dk, dv, dqv, dsink = sparse_mla_bwd(
        dout,
        out,
        qv,
        v,
        lse,
        idx,
        q=q,
        k=k,
        cu_seqlens_q=cu_q,
        cu_seqlens_k=cu_k,
        attention_sink=sink,
        deterministic=det,
    )
    assert dq.shape == q.shape and dqv.shape == qv.shape
    assert torch.count_nonzero(dk) == 0 and torch.count_nonzero(dv) == 0 and torch.count_nonzero(dsink) == 0

    dv_pre, dk_pre = torch.full_like(v, 0.5, dtype=torch.float32), torch.full_like(k, -0.25, dtype=torch.float32)
    _, dk2, dv2, _, _ = sparse_mla_bwd(
        dout,
        out,
        qv,
        v,
        lse,
        idx,
        q=q,
        k=k,
        cu_seqlens_q=cu_q,
        cu_seqlens_k=cu_k,
        deterministic=det,
        dk=dk_pre,
        dv=dv_pre,
    )
    assert dv2 is dv_pre and dk2 is dk_pre
    assert torch.equal(dv2, torch.full_like(v, 0.5, dtype=torch.float32))
    assert torch.equal(dk2, torch.full_like(k, -0.25, dtype=torch.float32))


@pytest.mark.parametrize("det", [False, True])
@requires_blackwell
def test_varlen_zero_len_k_doc(det):
    """Varlen document with len_k == 0 and len_q > 0 must mask all keys cleanly."""
    torch.manual_seed(404 + int(det))
    q_lens, k_lens = [12, 8, 16], [128, 0, 192]
    cu_q, cu_k = _cu(q_lens), _cu(k_lens)
    q, qv, k, v, dout, sink, scale = _make_operands((int(cu_q[-1]),), (int(cu_k[-1]),), 128, sink=True)
    idx = torch.cat(
        [torch.randint(0, kl or 16, (ql, 128), device="cuda", dtype=torch.int32) for ql, kl in zip(q_lens, k_lens)],
        dim=0,
    )
    out, o_lo, lse, _, _, *refs = _ref_mla_bwd_varlen(q, qv, k, v, idx, dout, cu_q, cu_k, scale, sink=sink)
    grads = sparse_mla_bwd(
        dout,
        out,
        qv,
        v,
        lse,
        idx,
        q=q,
        k=k,
        o_lo=o_lo,
        softmax_scale=scale,
        cu_seqlens_q=cu_q,
        cu_seqlens_k=cu_k,
        attention_sink=sink,
        recompute_p=True,
        deterministic=det,
    )
    torch.cuda.synchronize()
    _assert_grads_close(*grads, *refs)


@requires_blackwell
def test_dynamic_shape_compile_reuse():
    """Verify dynamic shapes reuse compiles across non-det, det, varlen, preprocess, dsink, and load-P hdim."""
    caches = (compile_main_bwd, compile_dq_dqv_bwd, compile_dk_bwd, compile_preprocess, compile_dsink_reduce)
    for fn in caches:
        fn.cache_clear()
    sizes = lambda: tuple(fn.cache_info().currsize for fn in caches)

    def _run(q_lead, k_lead, K, *, det, recompute_p=True, D=64, cu_q=None, cu_k=None):
        q, qv, k, v, dout, sink, scale = _make_operands(q_lead, k_lead, 128, D, sink=True)
        out = torch.randn_like(qv)
        lse = torch.zeros(*q_lead, 128, device="cuda", dtype=torch.float32)
        sk_bound = int(min(cu_k[1:] - cu_k[:-1])) if cu_k is not None else k_lead[-1]
        idx = torch.randint(0, sk_bound, (*q_lead, K), device="cuda", dtype=torch.int32)
        p = None if recompute_p else torch.zeros(*q_lead, 128, K, device="cuda", dtype=BF16)
        rm = None if recompute_p else torch.zeros(*q_lead, K // 128, 128, device="cuda", dtype=torch.float32)
        sparse_mla_bwd(
            dout,
            out,
            qv,
            v,
            lse,
            idx,
            q=q,
            k=k,
            p=p,
            row_max=rm,
            softmax_scale=scale,
            cu_seqlens_q=cu_q,
            cu_seqlens_k=cu_k,
            attention_sink=sink,
            recompute_p=recompute_p,
            deterministic=det,
        )
        torch.cuda.synchronize()

    for det in (False, True):
        _run((1, 1), (1, 128), 128, det=det)
        before = sizes()
        for B, Sq, Sk, K in [(1, 16, 256, 256), (2, 17, 300, 128), (3, 32, 512, 512)]:
            _run((B, Sq), (B, Sk), K, det=det)
        assert sizes() == before

    _run((1,), (128,), 128, det=True, cu_q=_cu([1]), cu_k=_cu([128]))
    before = sizes()
    for ql, kl, K in [([16, 16], [128, 256], 256), ([5, 17, 9], [140, 200, 180], 384)]:
        _run((sum(ql),), (sum(kl),), K, det=True, cu_q=_cu(ql), cu_k=_cu(kl))
    assert sizes() == before

    # recompute_p=False must not fragment compile_main_bwd cache on unused hdim (0 vs 64).
    _run((1, 8), (1, 128), 128, det=False, recompute_p=False, D=0)
    main_before = compile_main_bwd.cache_info().currsize
    _run((1, 8), (1, 128), 128, det=False, recompute_p=False, D=64)
    assert compile_main_bwd.cache_info().currsize == main_before


@pytest.mark.parametrize("recompute_p", [True, False])
@requires_blackwell
def test_large_logit_recompute_and_load_p(recompute_p):
    """Natural-logit centering before LOG2_E prevents exp2 overflow/underflow at q=kv=16000."""
    B, Sq, Sk, H, D, K, scale = 1, 2, 16, 64, 64, 128, 1.75
    qv = torch.full((B, Sq, H, DV), 16000.0, device="cuda", dtype=BF16)
    v = torch.full((B, Sk, 1, DV), 16000.0, device="cuda", dtype=BF16)
    q = torch.full((B, Sq, H, D), 16000.0, device="cuda", dtype=BF16)
    k = torch.full((B, Sk, 1, D), 16000.0, device="cuda", dtype=BF16)
    idx = torch.full((B, Sq, K), -1, device="cuda", dtype=torch.int32)
    idx[:, :, 0] = 0
    raw_dot = float((D + DV) * 16000 * 16000)
    lse = torch.full((B, Sq, H), raw_dot * scale, device="cuda", dtype=torch.float32)
    out = torch.full((B, Sq, H, DV), 16000.0, device="cuda", dtype=BF16)
    dout = torch.ones((B, Sq, H, DV), device="cuda", dtype=BF16)
    p = torch.zeros((B, Sq, H, K), device="cuda", dtype=BF16)
    p[:, :, :, 0] = 1.0
    row_max = torch.full((B, Sq, K // 128, H), raw_dot, device="cuda", dtype=torch.float32)
    sink = torch.full((H,), -1e9, device="cuda", dtype=torch.float32)

    dq, dk, dv, dqv, dsink = sparse_mla_bwd(
        dout,
        out,
        qv,
        v,
        lse,
        idx,
        q=q,
        k=k,
        p=None if recompute_p else p,
        row_max=None if recompute_p else row_max,
        softmax_scale=scale,
        attention_sink=sink,
        recompute_p=recompute_p,
    )
    assert all(torch.isfinite(g).all() for g in (dq, dk, dv, dqv, dsink))
    torch.testing.assert_close(
        dv[0, 0, 0], torch.full((DV,), float(Sq * H), device="cuda", dtype=torch.float32), atol=1.0, rtol=1e-2
    )


@requires_blackwell
def test_packed_capacity_tail_nan_does_not_contaminate_dsink():
    """Inactive packed capacity rows (>= live_cu_seqlens_q[-1]) must not poison dSink."""
    qv = torch.zeros((2, 1, DV), device="cuda", dtype=BF16)
    v = torch.ones((2, 1, DV), device="cuda", dtype=BF16)
    out = torch.full((2, 1, DV), 0.5, device="cuda", dtype=BF16)
    dout = torch.tensor([1.0, 0.0], device="cuda", dtype=BF16).view(2, 1, 1).expand(2, 1, DV).contiguous()
    lse = torch.full((2, 1), float(torch.log(torch.tensor(2.0))), device="cuda", dtype=torch.float32)
    idx = torch.full((2, 128), -1, device="cuda", dtype=torch.int32)
    idx[0, 0] = 0
    cu_q, live_cu_q = _cu([1, 1]), _cu([1])
    sink = torch.zeros((1,), device="cuda", dtype=torch.float32)

    _, _, _, _, dsink_clean = sparse_mla_bwd(
        dout,
        out,
        qv,
        v,
        lse,
        idx,
        softmax_scale=1.0,
        cu_seqlens_q=cu_q,
        cu_seqlens_k=cu_q,
        live_cu_seqlens_q=live_cu_q,
        attention_sink=sink,
    )
    out_nan = out.clone()
    out_nan[1] = float("nan")
    _, _, _, _, dsink_nan = sparse_mla_bwd(
        dout,
        out_nan,
        qv,
        v,
        lse,
        idx,
        softmax_scale=1.0,
        cu_seqlens_q=cu_q,
        cu_seqlens_k=cu_q,
        live_cu_seqlens_q=live_cu_q,
        attention_sink=sink,
    )
    assert torch.isfinite(dsink_nan).all()
    torch.testing.assert_close(dsink_nan, dsink_clean, atol=0, rtol=0)


@requires_blackwell
def test_score_accumulation_order_matches_forward_under_cancellation():
    """Recompute-P must accumulate RoPE before latent halves so cancelling terms match forward LSE."""
    q = torch.zeros(1, 1, 64, DV, dtype=BF16, device="cuda")
    kv = torch.zeros(1, 4, 1, DV, dtype=BF16, device="cuda")
    q_rope = torch.zeros(1, 1, 64, 64, dtype=BF16, device="cuda")
    k_rope = torch.zeros(1, 4, 1, 64, dtype=BF16, device="cuda")
    q[:, :, :, 0], q[:, :, :, 256] = 16384.0, 16384.0
    kv[:, :2, :, 0], kv[:, :2, :, 256], kv[:, :2, :, 1] = 2048.0, -2048.0, 1.0
    q_rope[:, :, :, 0], k_rope[:, :2, :, 0] = 1.0, -1.0
    idx = torch.full((1, 1, 128), -1, dtype=torch.int32, device="cuda")
    idx[0, 0, 0], idx[0, 0, 1] = 0, 1

    out, lse, saved_p, row_max, o_lo = sparse_mla_fwd(
        q, kv, idx, q_rope=q_rope, k_rope=k_rope, softmax_scale=1.0, return_p=True
    )
    dout = torch.zeros_like(out)
    dout[:, :, :, 1] = 1.0
    _, _, dv_saved, _, _ = sparse_mla_bwd(
        dout,
        out,
        q,
        kv,
        lse,
        idx,
        q=q_rope,
        k=k_rope,
        softmax_scale=1.0,
        p=saved_p,
        row_max=row_max,
        o_lo=o_lo,
        recompute_p=False,
    )
    _, _, dv_recomp, _, _ = sparse_mla_bwd(
        dout,
        out,
        q,
        kv,
        lse,
        idx,
        q=q_rope,
        k=k_rope,
        softmax_scale=1.0,
        recompute_p=True,
    )
    expected = torch.tensor([32.0, 32.0], device="cuda")
    torch.testing.assert_close(dv_saved[0, :2, 0, 1], expected, atol=0, rtol=0)
    torch.testing.assert_close(dv_recomp[0, :2, 0, 1], expected, atol=0, rtol=0)


@pytest.mark.parametrize("det", [False, True])
@requires_blackwell
def test_direct_varlen_packed_tail_past_cu_seqlens_checked(det):
    """Direct launcher with unextended cu_seqlens and extra packed tail rows must not read OOB."""
    torch.manual_seed(77 + int(det))
    live_q, pad_q, total_k = 6, 4, 16
    cu_q, cu_k = _cu([3, 3]), _cu([8, 8])
    q, qv, k, v, dout, _, scale = _make_operands((live_q + pad_q,), (total_k,), 128)
    idx = torch.randint(0, 8, (live_q + pad_q, 128), device="cuda", dtype=torch.int32)
    out, lse, _, _, o_lo = sparse_mla_fwd(
        qv,
        v,
        idx,
        q_rope=q,
        k_rope=k,
        softmax_scale=scale,
        causal=True,
        cu_seqlens_q=cu_q,
        cu_seqlens_k=cu_k,
        save_o_lo=True,
    )
    _, _, _, _, _, *refs = _ref_mla_bwd_varlen(
        q[:live_q], qv[:live_q], k, v, idx[:live_q], dout[:live_q], cu_q, cu_k, scale, causal=True
    )
    dq, dk, dv, dqv, _ = sparse_mla_bwd(
        dout,
        out,
        qv,
        v,
        lse,
        idx,
        q=q,
        k=k,
        o_lo=o_lo,
        softmax_scale=scale,
        causal=True,
        cu_seqlens_q=cu_q,
        cu_seqlens_k=cu_k,
        deterministic=det,
        checked=True,
    )
    _assert_grads_close(dq[:live_q], dk, dv, dqv[:live_q], None, *refs)
    assert torch.count_nonzero(dq[live_q:]) == 0 and torch.count_nonzero(dqv[live_q:]) == 0


@pytest.mark.parametrize("saved_p", [False, True], ids=["recompute-p", "saved-p"])
@pytest.mark.parametrize("token_chunk", [None, 1], ids=["unchunked", "chunk1"])
@requires_blackwell
def test_causal_dq_ignores_nan_future_keys(saved_p, token_chunk):
    """dQ/dQv/dK must enforce the same causal upper bound as forward (including chunked causal)."""
    q = torch.ones((1, 2, 1, 64), device="cuda", dtype=BF16)
    qv = torch.ones((1, 2, 1, DV), device="cuda", dtype=BF16)
    k = torch.ones((1, 2, 1, 64), device="cuda", dtype=BF16)
    v = torch.ones((1, 2, 1, DV), device="cuda", dtype=BF16)
    k[:, 1], v[:, 1] = float("nan"), float("nan")
    idx = torch.full((1, 2, 128), -1, device="cuda", dtype=torch.int32)
    idx[0, 0, 0], idx[0, 0, 1], idx[0, 1, 0] = 0, 1, 0
    out, lse, p_buf, row_max, o_lo = sparse_mla_fwd(
        qv, v, idx, q_rope=q, k_rope=k, softmax_scale=1.0, causal=True, return_p=saved_p, save_o_lo=True
    )
    assert torch.isfinite(out).all()
    dq, dk, dv, dqv, _ = sparse_mla_bwd(
        torch.ones_like(out),
        out,
        qv,
        v,
        lse,
        idx,
        q=q,
        k=k,
        o_lo=o_lo,
        p=p_buf if saved_p else None,
        row_max=row_max if saved_p else None,
        recompute_p=not saved_p,
        softmax_scale=1.0,
        causal=True,
        token_chunk=token_chunk,
    )
    assert torch.isfinite(dq).all() and torch.isfinite(dqv).all()
    assert torch.count_nonzero(dq[:, 0]) == 0 and torch.count_nonzero(dqv[:, 0]) == 0
    assert torch.count_nonzero(dk[:, 1]) == 0 and torch.count_nonzero(dv[:, 1]) == 0


@requires_blackwell
def test_saved_p_rejects_mismatched_tape_shapes():
    q = torch.zeros((1, 2, 1, DV), device="cuda", dtype=BF16)
    v = torch.zeros((1, 4, 1, DV), device="cuda", dtype=BF16)
    lse = torch.zeros((1, 2, 1), device="cuda", dtype=torch.float32)
    idx = torch.zeros((1, 2, 256), device="cuda", dtype=torch.int32)
    p_ok = torch.zeros((1, 2, 1, 256), device="cuda", dtype=BF16)
    rm_short = torch.zeros((1, 2, 1, 1), device="cuda", dtype=torch.float32)  # needs 256 // 128 == 2 groups
    with pytest.raises(ValueError, match="row_max.shape"):
        sparse_mla_bwd(q, q, q, v, lse, idx, p=p_ok, row_max=rm_short, recompute_p=False, softmax_scale=1.0)
    with pytest.raises(ValueError, match="p.shape"):
        sparse_mla_bwd(
            q,
            q,
            q,
            v,
            lse,
            idx,
            p=p_ok[..., :128],
            row_max=torch.zeros((1, 2, 2, 1), device="cuda"),
            recompute_p=False,
            softmax_scale=1.0,
        )


@requires_blackwell
def test_mla_bwd_64bit_addressing_ptx(tmp_path):
    """Preprocess, dQ/dQv gather, and dK scatter must use 64-bit coordinate math (no 32-bit stride overflow)."""
    import re

    import cutlass

    from attn_gym.sparse.gather_attn.impl.warpdrive_mla_bwd.dk import SparseMlaBwdDkKernel
    from attn_gym.sparse.gather_attn.impl.warpdrive_mla_bwd.dq_dqv import SparseMlaBwdDqDqvKernel
    from attn_gym.warpdrive.cache.target import CompileTarget, compile_target_scope
    from attn_gym.warpdrive.ptx_check import capture_ptx, read_ptx

    cases = [
        (
            "preprocess_h128",
            lambda: compile_preprocess.__wrapped__(
                SparseMlaBwdPreprocessKernel.get_or_build(cutlass.BFloat16, 128, 512, True, True)
            ),
        ),
        (
            "preprocess_h128_bwdstats",
            lambda: compile_preprocess.__wrapped__(
                SparseMlaBwdPreprocessKernel.get_or_build(cutlass.BFloat16, 128, 512, False, True, True, True)
            ),
        ),
        (
            "dq_dqv_h64_varlen",
            lambda: compile_dq_dqv_bwd.__wrapped__(
                SparseMlaBwdDqDqvKernel.get_or_build(cutlass.BFloat16, 64, 64, 512, True, True)
            ),
        ),
        (
            "dk_h128_det",
            lambda: compile_dk_bwd.__wrapped__(
                SparseMlaBwdDkKernel.get_or_build(cutlass.BFloat16, 128, 64, False, True, True)
            ),
        ),
    ]
    bad_bf16 = re.compile(r"mul\.wide\.s32\s+%rd\d+,\s*%r\d+,\s*2;")
    bad_shift_widen = re.compile(
        r"shl\.b32\s+%r\d+,\s*%r\d+,\s*(6|9|16);\s*\n\s*(?:add\.s32|or\.b32)[^\n]*\n\s*mul\.wide\.[su]32"
    )
    good_64 = re.compile(r"shl\.b64|mul\.lo\.s64|mad\.lo\.s64")
    for name, fn in cases:
        sub = tmp_path / name
        sub.mkdir()
        with compile_target_scope(CompileTarget("cuda", configured_arch="sm_103a")), capture_ptx(sub) as out:
            fn()
        ptx = read_ptx(next(out.glob("*.ptx")))
        assert good_64.search(ptx), f"{name} missing 64-bit GMEM offset math"
        assert not bad_bf16.search(ptx), f"{name} emitted 32-bit BF16 GMEM offset widening"
        if name != "dq_dqv_h64_varlen":  # dq_dqv intra-top_k index tile load is bounded by top_k
            assert not bad_shift_widen.search(ptx), f"{name} emitted 32-bit shifted-stride widening"


@pytest.mark.parametrize("num_sms", [148, 152, 160], ids=["sm100", "sm103", "sm107"])
@pytest.mark.parametrize("knee,ctas,expected", [(128, 2, 29), (200, 2, 37), (256, 1, 86)], ids=["fused", "dv", "dk"])
def test_balance_det_workers(num_sms, knee, ctas, expected):
    cap = num_sms // ctas
    # For a fixed number of queries, a larger key set makes each private slice more expensive.
    for items in (0, 1, 128, 512, 4097):
        workers = {
            keys: _balance_det_workers(items, keys, 512, cap, knee=knee, ctas=ctas)
            for keys in (0, 512, 4096, 32768, 131072, 1 << 60)
        }
        assert list(workers.values()) == sorted(workers.values(), reverse=True)
        assert all(1 <= w <= min(cap, max(1, items)) for w in workers.values())
        if items == 128:
            assert workers[131072] < workers[32768] < cap
    assert _balance_det_workers(512, 32768, 2048, 1, knee=knee, ctas=ctas) == 1
    # Measured 512-query sparse case: counts are clusters for Main and single CTAs for dK.
    assert _balance_det_workers(512, 32768, 2048, cap, knee=knee, ctas=ctas) == expected


@requires_blackwell
def test_preallocated_output_overlap_rejected():
    """Preallocated gradient buffers overlapping live inputs or each other must fail loudly."""
    qv = torch.zeros((1, 2, 128, DV), device="cuda", dtype=BF16)
    q = torch.zeros((1, 2, 128, 64), device="cuda", dtype=BF16)
    v = torch.zeros((1, 4, 1, DV), device="cuda", dtype=BF16)
    k = torch.zeros((1, 4, 1, 64), device="cuda", dtype=BF16)
    lse = torch.zeros((1, 2, 128), device="cuda", dtype=torch.float32)
    idx = torch.zeros((1, 2, 128), device="cuda", dtype=torch.int32)
    # Without RoPE the public backward preallocates only dqv.
    with pytest.raises(ValueError, match="preallocated dqv must not overlap qv"):
        sparse_mla_bwd(torch.empty_like(qv), torch.empty_like(qv), qv, v, lse, idx, dqv=qv)
    with pytest.raises(ValueError, match="overlap"):
        sparse_mla_bwd(qv, qv, qv, v, lse, idx, q=q, k=k, dq=q, softmax_scale=1.0)
    v_big = torch.zeros((1, 2, 128, DV), device="cuda", dtype=BF16)
    v_alias = v_big.view(-1)[: 4 * DV].view(1, 4, 1, DV)
    k_big = torch.zeros((1, 2, 128, 64), device="cuda", dtype=BF16)
    k_alias = k_big.view(-1)[: 4 * 64].view(1, 4, 1, 64)
    with pytest.raises(ValueError, match="overlap"):
        sparse_mla_bwd(qv, qv, qv, v_alias, lse, idx, q=q, k=k, dqv=v_big, softmax_scale=1.0)
    with pytest.raises(ValueError, match="overlap"):
        sparse_mla_bwd(qv, qv, qv, v, lse, idx, q=q, k=k_alias, dq=k_big, softmax_scale=1.0)
    shared = torch.zeros((1, 2, 128, DV), device="cuda", dtype=BF16)
    with pytest.raises(ValueError, match="overlap"):
        sparse_mla_bwd(
            qv,
            qv,
            qv,
            v,
            lse,
            idx,
            q=q,
            k=k,
            dqv=shared,
            dq=shared.view(-1)[: q.numel()].view_as(q),
            softmax_scale=1.0,
        )


@requires_blackwell
def test_cuda_graph_capture_and_replay():
    """sparse_mla_bwd launch path is capture-safe and replays cleanly with mutated input buffers."""
    torch.manual_seed(0)
    b, sq, sk, h, top_k = 1, 4, 64, 64, 128
    qv = torch.randn((b, sq, h, DV), device="cuda", dtype=BF16) * 0.2
    q = torch.randn((b, sq, h, 64), device="cuda", dtype=BF16) * 0.2
    v = torch.randn((b, sk, 1, DV), device="cuda", dtype=BF16) * 0.2
    k = torch.randn((b, sk, 1, 64), device="cuda", dtype=BF16) * 0.2
    idx = torch.randint(0, sk, (b, sq, top_k), device="cuda", dtype=torch.int32)
    out, lse, _, _, o_lo = sparse_mla_fwd(qv, v, idx, q_rope=q, k_rope=k, causal=True, save_o_lo=True)
    dout = torch.randn_like(out)
    # Warm up compilation outside graph capture.
    sparse_mla_bwd(dout, out, qv, v, lse, idx, q=q, k=k, o_lo=o_lo, causal=True, deterministic=True)
    torch.cuda.synchronize()
    graph = torch.cuda.CUDAGraph()
    with torch.cuda.graph(graph):
        grads_g = sparse_mla_bwd(dout, out, qv, v, lse, idx, q=q, k=k, o_lo=o_lo, causal=True, deterministic=True)
    dout.mul_(0.5)
    graph.replay()
    grads_e = sparse_mla_bwd(dout, out, qv, v, lse, idx, q=q, k=k, o_lo=o_lo, causal=True, deterministic=True)
    for g_graph, g_eager in zip(grads_g[:4], grads_e[:4], strict=True):
        torch.testing.assert_close(g_graph, g_eager, atol=0, rtol=0)


def _run_bwd_stats_roundtrip(q, kv, idx, dout, scale, *, recompute_p: bool, sink=None, det: bool = False):
    bwd_max = torch.empty(q.shape[:3], dtype=torch.float32, device=q.device)
    bwd_inv_sum = torch.empty(q.shape[:3], dtype=torch.float32, device=q.device)
    out, lse, p_buf, row_max, o_lo = sparse_mla_fwd(
        q,
        kv,
        idx,
        softmax_scale=scale,
        attention_sink=sink,
        bwd_recompute_p=recompute_p,
        save_o_lo=True,
        bwd_max=bwd_max,
        bwd_inv_sum=bwd_inv_sum,
    )
    _, _, dv, dqv, dsink = sparse_mla_bwd(
        dout,
        out,
        q,
        kv,
        lse,
        idx,
        p=p_buf if not recompute_p else None,
        row_max=row_max if not recompute_p else None,
        o_lo=o_lo,
        bwd_max=bwd_max,
        bwd_inv_sum=bwd_inv_sum,
        softmax_scale=scale,
        attention_sink=sink,
        recompute_p=recompute_p,
        deterministic=det,
    )
    return dv, dqv, dsink


@pytest.mark.parametrize("heads", [1, 64, 128])
@pytest.mark.parametrize("recompute_p", [True, False], ids=["recompute-p", "saved-p"])
@pytest.mark.parametrize("det", [False, True], ids=["nondet", "det"])
@requires_blackwell
def test_extreme_tied_logits_bwd_stats_mozi_repro(heads, recompute_p, det):
    """Tied extreme logits where FP32 LSE absorbs ln(K) must still yield exact 1/K weights."""
    q = torch.full((1, 1, heads, DV), 16000.0, dtype=BF16, device="cuda")
    kv = torch.full((1, 1, 1, DV), 16000.0, dtype=BF16, device="cuda")
    idx = torch.zeros((1, 1, 128), dtype=torch.int32, device="cuda")
    dv, dqv, _ = _run_bwd_stats_roundtrip(q, kv, idx, torch.ones_like(q), 1.75, recompute_p=recompute_p, det=det)
    torch.testing.assert_close(dv, torch.full_like(dv, float(heads)), atol=1e-3, rtol=1e-3)
    torch.testing.assert_close(dqv, torch.zeros_like(dqv), atol=1e-3, rtol=1e-3)


@pytest.mark.parametrize("heads", [1, 64, 128])
@pytest.mark.parametrize("recompute_p", [True, False], ids=["recompute-p", "saved-p"])
@requires_blackwell
def test_extreme_tied_logits_sagan_repro(heads, recompute_p):
    """Two identical KV rows at 4096^2 (FP32 ULP > ln(2)) must yield dKV[..., 1] == 0.5 * H."""
    q = torch.zeros((1, 1, heads, DV), dtype=BF16, device="cuda")
    q[..., 0] = 4096.0
    kv = torch.zeros((1, 2, 1, DV), dtype=BF16, device="cuda")
    kv[:, :, :, 0], kv[:, :, :, 1] = 4096.0, 1.0
    idx = torch.full((1, 1, 128), -1, dtype=torch.int32, device="cuda")
    idx[0, 0, 0], idx[0, 0, 1] = 0, 1
    dout = torch.zeros_like(q)
    dout[..., 1] = 1.0
    dv, _, _ = _run_bwd_stats_roundtrip(q, kv, idx, dout, 1.0, recompute_p=recompute_p)
    torch.testing.assert_close(
        dv[0, :, 0, 1], torch.full((2,), 0.5 * heads, dtype=torch.float32, device="cuda"), atol=1e-4, rtol=1e-4
    )


@pytest.mark.parametrize("heads", [1, 64, 128])
@pytest.mark.parametrize("recompute_p", [True, False], ids=["recompute-p", "saved-p"])
@requires_blackwell
def test_extreme_tied_sink_bwd_stats_matches_fp64(heads, recompute_p):
    """Tied extreme attention_sink == raw_max * scale must match FP64 dSink and dKV."""
    scale = 1.75
    q = torch.full((1, 1, heads, DV), 16000.0, dtype=BF16, device="cuda")
    kv = torch.full((1, 1, 1, DV), 16000.0, dtype=BF16, device="cuda")
    idx = torch.zeros((1, 1, 128), dtype=torch.int32, device="cuda")
    sink = torch.full((heads,), 16000.0 * 16000.0 * DV * scale, dtype=torch.float32, device="cuda")
    dv, _, dsink = _run_bwd_stats_roundtrip(q, kv, idx, torch.ones_like(q), scale, recompute_p=recompute_p, sink=sink)
    q64, kv64, sink64 = (t.double().detach().requires_grad_() for t in (q, kv, sink))
    scores = torch.einsum("bshd,bthd->bsht", q64, kv64.expand(-1, 128, -1, -1)) * float(
        torch.tensor(scale, dtype=torch.float32)
    )
    probs = torch.softmax(torch.cat([scores, sink64.view(1, 1, heads, 1)], dim=-1), dim=-1)[..., :128]
    out64 = torch.einsum("bsht,bthd->bshd", probs, kv64.expand(-1, 128, -1, -1))
    dv_ref, dsink_ref = torch.autograd.grad(out64, (kv64, sink64), torch.ones_like(out64))
    torch.testing.assert_close(dv.double(), dv_ref, atol=0.0, rtol=2e-2)
    torch.testing.assert_close(dsink.double(), dsink_ref, atol=0.0, rtol=2e-2)


@pytest.mark.parametrize("heads", [1, 64, 128])
@pytest.mark.parametrize("recompute_p", [True, False], ids=["recompute-p", "saved-p"])
@requires_blackwell
def test_extreme_tied_sink_fractional_scale_mul_rn(heads, recompute_p):
    """At 12288 * 8192 * 0.1f, contracting sink - raw_max*scale into FMA shifts sink by +0.25 (+28% dSink error)."""
    scale = 0.1
    sink_val = float(torch.tensor(12288.0 * 8192.0, dtype=torch.float32) * torch.tensor(scale, dtype=torch.float32))
    q = torch.zeros((1, 1, heads, DV), dtype=BF16, device="cuda")
    kv = torch.zeros((1, 1, 1, DV), dtype=BF16, device="cuda")
    q[..., 0], kv[..., 0], kv[..., 1] = 12288.0, 8192.0, 1.0
    idx = torch.zeros((1, 1, 128), dtype=torch.int32, device="cuda")
    sink = torch.full((heads,), sink_val, dtype=torch.float32, device="cuda")
    dout = torch.zeros_like(q)
    dout[..., 1] = 1.0
    dv, _, dsink = _run_bwd_stats_roundtrip(q, kv, idx, dout, scale, recompute_p=recompute_p, sink=sink)
    torch.testing.assert_close(
        dv[0, 0, 0, 1].double(),
        torch.full((), heads * (128.0 / 129.0), dtype=torch.float64, device="cuda"),
        atol=0.0,
        rtol=2e-2,
    )
    torch.testing.assert_close(
        dsink.double(),
        torch.full((heads,), -(128.0 / (129.0 * 129.0)), dtype=torch.float64, device="cuda"),
        atol=0.0,
        rtol=2e-2,
    )


@requires_blackwell
def test_bwd_stats_varlen_chunked_and_validation():
    """Varlen + token_chunk with bwd_stats matches FP64, and malformed bwd_stats fail loudly."""
    heads = 24
    cu_q = _cu([2, 2])
    cu_k = _cu([1, 1])
    q = torch.full((4, heads, DV), 16000.0, dtype=BF16, device="cuda")
    kv = torch.full((2, 1, DV), 16000.0, dtype=BF16, device="cuda")
    idx = torch.zeros((4, 128), dtype=torch.int32, device="cuda")
    bwd_max = torch.empty((4, heads), dtype=torch.float32, device="cuda")
    bwd_inv_sum = torch.empty((4, heads), dtype=torch.float32, device="cuda")
    out, lse, p_buf, row_max, o_lo = sparse_mla_fwd(
        q,
        kv,
        idx,
        softmax_scale=1.75,
        cu_seqlens_q=cu_q,
        cu_seqlens_k=cu_k,
        bwd_recompute_p=False,
        save_o_lo=True,
        bwd_max=bwd_max,
        bwd_inv_sum=bwd_inv_sum,
        checked=True,
    )
    dout = torch.ones_like(out)
    for recomp in (True, False):
        _, _, dv, _, _ = sparse_mla_bwd(
            dout,
            out,
            q,
            kv,
            lse,
            idx,
            p=p_buf if not recomp else None,
            row_max=row_max if not recomp else None,
            o_lo=o_lo,
            bwd_max=bwd_max,
            bwd_inv_sum=bwd_inv_sum,
            softmax_scale=1.75,
            cu_seqlens_q=cu_q,
            cu_seqlens_k=cu_k,
            recompute_p=recomp,
            token_chunk=2,
            checked=True,
        )
        # Each of the 2 docs has 2 queries attending to its single key across 24 heads -> 2 * 24 = 48.
        torch.testing.assert_close(dv, torch.full_like(dv, float(2 * heads)), atol=1e-2, rtol=1e-3)

    # Validation: paired, float32, shape, and non-overlapping.
    with pytest.raises(ValueError, match="bwd_max and bwd_inv_sum"):
        sparse_mla_fwd(q, kv, idx, cu_seqlens_q=cu_q, cu_seqlens_k=cu_k, bwd_max=bwd_max)
    with pytest.raises(ValueError, match="overlap"):
        sparse_mla_fwd(q, kv, idx, cu_seqlens_q=cu_q, cu_seqlens_k=cu_k, bwd_max=bwd_max, bwd_inv_sum=bwd_max)
    with pytest.raises(ValueError, match="bwd_max and bwd_inv_sum"):
        sparse_mla_bwd(dout, out, q, kv, lse, idx, cu_seqlens_q=cu_q, cu_seqlens_k=cu_k, bwd_max=bwd_max)
    with pytest.raises(ValueError, match="float32"):
        sparse_mla_bwd(
            dout,
            out,
            q,
            kv,
            lse,
            idx,
            cu_seqlens_q=cu_q,
            cu_seqlens_k=cu_k,
            bwd_max=bwd_max.to(BF16),
            bwd_inv_sum=bwd_inv_sum,
        )
    with pytest.raises(ValueError, match="bwd_max.shape"):
        sparse_mla_bwd(
            dout,
            out,
            q,
            kv,
            lse,
            idx,
            cu_seqlens_q=cu_q,
            cu_seqlens_k=cu_k,
            bwd_max=bwd_max[:2],
            bwd_inv_sum=bwd_inv_sum,
        )
    dv_buf = torch.zeros((2, 1, DV), dtype=torch.float32, device="cuda")
    bwd_alias = dv_buf.view(-1)[: 4 * heads].view(4, heads)
    with pytest.raises(ValueError, match="overlap"):
        sparse_mla_bwd(
            dout,
            out,
            q,
            kv,
            lse,
            idx,
            cu_seqlens_q=cu_q,
            cu_seqlens_k=cu_k,
            bwd_max=bwd_alias,
            bwd_inv_sum=bwd_inv_sum,
            dv=dv_buf,
        )


@pytest.mark.parametrize("dim", [64, 512])
@pytest.mark.parametrize("accumulate", [False, True])
@pytest.mark.parametrize("checked", [False, True])
@requires_blackwell
def test_occurrence_reduce_exact_order(dim, accumulate, checked):
    """Two-pass aligned-1024 occurrence reducer matches sequential FP32 chunked oracle bit-for-bit."""
    import numpy as np

    from attn_gym.sparse.gather_attn.impl.warpdrive_mla_bwd.occurrence import (
        OccurrenceReduceKernel,
        compile_reduce_occ,
        invert_indices,
        reduce_occurrences,
    )

    chunk = OccurrenceReduceKernel.CHUNK
    seqlen_k = 12
    entries = (
        [-1] * 3
        + [0] * 1023
        + [1] * 1024
        + [2] * 1025
        + [3] * 1
        + [4] * 8193
        + [6] * 5
        + [seqlen_k] * 4
        + [seqlen_k + 99] * 3
    )
    rng = np.random.default_rng(1234 + dim)
    perm = rng.permutation(len(entries))
    idx_np = np.array(entries, dtype=np.int32)[perm]
    n = len(idx_np)

    partials_np = rng.standard_normal((n, dim)).astype(np.float32) * 0.25
    invalid_mask = (idx_np < 0) | (idx_np >= seqlen_k)
    partials_np[invalid_mask] = np.nan

    order_np = np.argsort(idx_np, kind="stable")
    keys_np = idx_np[order_np]
    starts_np = np.searchsorted(keys_np, np.arange(seqlen_k + 1, dtype=np.int32), side="left")
    work_np = partials_np.copy()
    for c_start in range(0, n - chunk + 1, chunk):
        k = keys_np[c_start]
        if 0 <= k < seqlen_k and k == keys_np[c_start + chunk - 1]:
            acc = np.zeros(dim, dtype=np.float32)
            for p in range(c_start, c_start + chunk):
                acc = np.float32(acc + work_np[order_np[p]])
            work_np[order_np[c_start]] = acc

    init_out_np = (
        (rng.standard_normal((seqlen_k, dim)).astype(np.float32) * 0.5)
        if accumulate
        else np.full((seqlen_k, dim), np.nan, dtype=np.float32)
    )
    ref_out_np = np.empty((seqlen_k, dim), dtype=np.float32)
    for row in range(seqlen_k):
        pos = int(starts_np[row])
        stop = int(starts_np[row + 1])
        acc = init_out_np[row].copy() if accumulate else np.zeros(dim, dtype=np.float32)
        first_chunk = ((pos + chunk - 1) // chunk) * chunk
        end_chunks = (stop // chunk) * chunk
        if first_chunk < end_chunks:
            for p in range(pos, first_chunk):
                acc = np.float32(acc + work_np[order_np[p]])
            for p in range(first_chunk, end_chunks, chunk):
                acc = np.float32(acc + work_np[order_np[p]])
            pos = end_chunks
        for p in range(pos, stop):
            acc = np.float32(acc + work_np[order_np[p]])
        ref_out_np[row] = acc

    idx = torch.from_numpy(idx_np).cuda()
    inv = invert_indices(idx, seqlen_k)
    partials = torch.from_numpy(partials_np).cuda()
    out = torch.from_numpy(init_out_np.copy()).cuda()
    reduce_occurrences(partials, inv, out, accumulate=accumulate, checked=checked)
    torch.testing.assert_close(out.cpu(), torch.from_numpy(ref_out_np), atol=0.0, rtol=0.0)

    cache_before = compile_reduce_occ.cache_info().currsize
    idx2 = torch.arange(chunk + 7, dtype=torch.int32, device="cuda") % (seqlen_k + 5)
    inv2 = invert_indices(idx2, seqlen_k + 5)
    reduce_occurrences(
        torch.zeros((idx2.numel(), dim), dtype=torch.float32, device="cuda"),
        inv2,
        torch.zeros((seqlen_k + 5, dim), dtype=torch.float32, device="cuda"),
        accumulate=accumulate,
        checked=checked,
    )
    assert compile_reduce_occ.cache_info().currsize == cache_before


@pytest.mark.parametrize("heads", [64, 128])
@pytest.mark.parametrize("recompute_p", [True, False])
@requires_blackwell
def test_occurrence_backward_gradients(heads, recompute_p):
    """Eligible fixed-length Sk>=8192 deterministic backward exercises per-occurrence dV+dK including 8193 skew."""
    B, Sq, Sk, D, K = 1, 9, 8193, 64, 1024
    torch.manual_seed(42 + heads)
    qv = torch.randn(B, Sq, heads, DV, device="cuda", dtype=BF16) * 0.25
    v = torch.randn(B, Sk, 1, DV, device="cuda", dtype=BF16) * 0.25
    q = torch.randn(B, Sq, heads, D, device="cuda", dtype=BF16) * 0.25
    k = torch.randn(B, Sk, 1, D, device="cuda", dtype=BF16) * 0.25
    dout = torch.randn(B, Sq, heads, DV, device="cuda", dtype=BF16) * 0.25
    idx = torch.full((B, Sq, K), 7, device="cuda", dtype=torch.int32)
    idx[:, 0, :128] = 0
    idx[:, 1, :64] = 8192
    idx[:, 2, :64] = -1
    idx[:, 3, :64] = Sk + 5

    scale = (DV + D) ** -0.5
    out, lse, p_buf, row_max, o_lo = sparse_mla_fwd(
        qv, v, idx, q_rope=q, k_rope=k, softmax_scale=scale, bwd_recompute_p=recompute_p
    )
    dv_init = torch.randn(B, Sk, 1, DV, device="cuda", dtype=torch.float32) * 0.1
    dk_init = torch.randn(B, Sk, 1, D, device="cuda", dtype=torch.float32) * 0.1

    dv1, dk1 = dv_init.clone(), dk_init.clone()
    dq1, _, _, dqv1, _ = sparse_mla_bwd(
        dout,
        out,
        qv,
        v,
        lse,
        idx,
        q=q,
        k=k,
        p=None if recompute_p else p_buf,
        row_max=None if recompute_p else row_max,
        o_lo=o_lo,
        softmax_scale=scale,
        recompute_p=recompute_p,
        deterministic=True,
        dv=dv1,
        dk=dk1,
    )
    dv2, dk2 = dv_init.clone(), dk_init.clone()
    dq2, _, _, dqv2, _ = sparse_mla_bwd(
        dout,
        out,
        qv,
        v,
        lse,
        idx,
        q=q,
        k=k,
        p=None if recompute_p else p_buf,
        row_max=None if recompute_p else row_max,
        o_lo=o_lo,
        softmax_scale=scale,
        recompute_p=recompute_p,
        deterministic=True,
        dv=dv2,
        dk=dk2,
    )
    for a, b in ((dq1, dq2), (dqv1, dqv2), (dv1, dv2), (dk1, dk2)):
        assert torch.equal(a, b)

    dq_ref, dk_ref, dv_ref, dqv_ref, _ = sparse_mla_bwd(
        dout,
        out,
        qv,
        v,
        lse,
        idx,
        q=q,
        k=k,
        p=None if recompute_p else p_buf,
        row_max=None if recompute_p else row_max,
        o_lo=o_lo,
        softmax_scale=scale,
        recompute_p=recompute_p,
        deterministic=False,
    )
    torch.testing.assert_close(dq1, dq_ref, atol=2e-2, rtol=2e-2)
    torch.testing.assert_close(dqv1, dqv_ref, atol=2e-2, rtol=2e-2)
    torch.testing.assert_close(dv1 - dv_init, dv_ref, atol=5e-2, rtol=2e-2)
    torch.testing.assert_close(dk1 - dk_init, dk_ref, atol=5e-2, rtol=2e-2)

    idx_s = idx[:, :1, :128].contiguous()
    out_s, lse_s, p_s, rm_s, o_lo_s = sparse_mla_fwd(
        qv[:, :1], v, idx_s, q_rope=q[:, :1], k_rope=k, softmax_scale=scale, bwd_recompute_p=recompute_p
    )
    _, dk_s, dv_s, _, _ = sparse_mla_bwd(
        dout[:, :1],
        out_s,
        qv[:, :1],
        v,
        lse_s,
        idx_s,
        q=q[:, :1],
        k=k,
        p=None if recompute_p else p_s,
        row_max=None if recompute_p else rm_s,
        o_lo=o_lo_s,
        softmax_scale=scale,
        recompute_p=recompute_p,
        deterministic=True,
    )
    _, dk_sr, dv_sr, _, _ = sparse_mla_bwd(
        dout[:, :1],
        out_s,
        qv[:, :1],
        v,
        lse_s,
        idx_s,
        q=q[:, :1],
        k=k,
        p=None if recompute_p else p_s,
        row_max=None if recompute_p else rm_s,
        o_lo=o_lo_s,
        softmax_scale=scale,
        recompute_p=recompute_p,
        deterministic=False,
    )
    torch.testing.assert_close(dv_s, dv_sr, atol=2e-2, rtol=2e-2)
    torch.testing.assert_close(dk_s, dk_sr, atol=2e-2, rtol=2e-2)


@requires_blackwell
def test_occurrence_graph_refreshes_inverse():
    """CUDA Graph capture of occurrence-path deterministic backward refreshes inverse on index mutation."""
    B, Sq, Sk, H, D, K = 1, 4, 8192, 64, 64, 256
    torch.manual_seed(7)
    qv = torch.randn(B, Sq, H, DV, device="cuda", dtype=BF16) * 0.25
    v = torch.randn(B, Sk, 1, DV, device="cuda", dtype=BF16) * 0.25
    q = torch.randn(B, Sq, H, D, device="cuda", dtype=BF16) * 0.25
    k = torch.randn(B, Sk, 1, D, device="cuda", dtype=BF16) * 0.25
    dout = torch.randn(B, Sq, H, DV, device="cuda", dtype=BF16) * 0.25
    scale = (DV + D) ** -0.5

    idx_a = torch.randint(0, 64, (B, Sq, K), device="cuda", dtype=torch.int32)
    idx_b = torch.randint(4096, 4160, (B, Sq, K), device="cuda", dtype=torch.int32)
    idx_neg = torch.full((B, Sq, K), -1, device="cuda", dtype=torch.int32)

    idx = idx_a.clone()
    out, lse, _, _, _ = sparse_mla_fwd(qv, v, idx, q_rope=q, k_rope=k, softmax_scale=scale, bwd_recompute_p=True)
    _ = sparse_mla_bwd(dout, out, qv, v, lse, idx, q=q, k=k, softmax_scale=scale, recompute_p=True, deterministic=True)
    torch.cuda.synchronize()

    g = torch.cuda.CUDAGraph()
    with torch.cuda.graph(g):
        g_out, g_lse, _, _, _ = sparse_mla_fwd(
            qv, v, idx, q_rope=q, k_rope=k, softmax_scale=scale, bwd_recompute_p=True
        )
        g_dq, g_dk, g_dv, g_dqv, _ = sparse_mla_bwd(
            dout, g_out, qv, v, g_lse, idx, q=q, k=k, softmax_scale=scale, recompute_p=True, deterministic=True
        )

    def _eager(cur_idx):
        eo, el, _, _, _ = sparse_mla_fwd(qv, v, cur_idx, q_rope=q, k_rope=k, softmax_scale=scale, bwd_recompute_p=True)
        return sparse_mla_bwd(
            dout, eo, qv, v, el, cur_idx, q=q, k=k, softmax_scale=scale, recompute_p=True, deterministic=True
        )[:4]

    saved_a = None
    for tag, src in (("a1", idx_a), ("b", idx_b), ("neg", idx_neg), ("a2", idx_a)):
        idx.copy_(src)
        g.replay()
        torch.cuda.synchronize()
        ref = _eager(src)
        for got, exp in zip((g_dq, g_dk, g_dv, g_dqv), ref, strict=True):
            assert torch.equal(got, exp), f"Mismatch on phase {tag}"
        if tag == "a1":
            saved_a = tuple(t.clone() for t in (g_dq, g_dk, g_dv, g_dqv))
        elif tag == "a2":
            for got, prev in zip((g_dq, g_dk, g_dv, g_dqv), saved_a, strict=True):
                assert torch.equal(got, prev)


@pytest.mark.parametrize("heads,recompute_p,varlen", [(65, False, False), (128, True, False), (128, True, True)])
@requires_blackwell
def test_causal_suffix_trim_unsorted_holes(heads, recompute_p, varlen):
    """Backward suffix trim preserves unsorted valid keys after interior holes, OOB suffixes, and all-masked rows."""
    Sq, Sk, D, K = 8, 64, 64, 640
    torch.manual_seed(99 + heads)
    scale = (DV + D) ** -0.5
    if varlen:
        qv = torch.randn(Sq, heads, DV, device="cuda", dtype=BF16) * 0.25
        v = torch.randn(Sk, 1, DV, device="cuda", dtype=BF16) * 0.25
        q = torch.randn(Sq, heads, D, device="cuda", dtype=BF16) * 0.25
        k = torch.randn(Sk, 1, D, device="cuda", dtype=BF16) * 0.25
        dout = torch.randn(Sq, heads, DV, device="cuda", dtype=BF16) * 0.25
        idx = torch.full((Sq, K), -1, device="cuda", dtype=torch.int32)
        cu_q = _cu([4, 4])
        cu_k = _cu([32, 32])
        idx[0, :3] = torch.tensor([0, 1, 2], device="cuda", dtype=torch.int32)
        idx[1, 0], idx[1, K - 1] = 0, 1
        idx[2, :5] = torch.tensor([0, 1, 2, 3, 4], device="cuda", dtype=torch.int32)
        idx[2, 512:] = 40
        idx[4, :4] = torch.tensor([0, 1, 2, 3], device="cuda", dtype=torch.int32)
        idx[5, 0], idx[5, K - 1] = 0, 2
        idx[6, :2] = torch.tensor([0, 1], device="cuda", dtype=torch.int32)
        idx[6, 384:] = 50
        v[10:32] = float("nan")
        k[10:32] = float("nan")
        v[42:64] = float("nan")
        k[42:64] = float("nan")
        out, lse, p_buf, rm, o_lo = sparse_mla_fwd(
            qv,
            v,
            idx,
            q_rope=q,
            k_rope=k,
            cu_seqlens_q=cu_q,
            cu_seqlens_k=cu_k,
            softmax_scale=scale,
            causal=True,
            bwd_recompute_p=recompute_p,
        )
        dq, dk, dv, dqv, _ = sparse_mla_bwd(
            dout,
            out,
            qv,
            v,
            lse,
            idx,
            q=q,
            k=k,
            p=None if recompute_p else p_buf,
            row_max=None if recompute_p else rm,
            o_lo=o_lo,
            cu_seqlens_q=cu_q,
            cu_seqlens_k=cu_k,
            softmax_scale=scale,
            causal=True,
            recompute_p=recompute_p,
            token_chunk=4,
        )
        for qs, qe, ks, ke in ((0, 4, 0, 32), (4, 8, 32, 64)):
            v_clean = torch.nan_to_num(v[ks:ke].unsqueeze(0), nan=0.0)
            k_clean = torch.nan_to_num(k[ks:ke].unsqueeze(0), nan=0.0)
            _, _, _, _, _, rq, rk, rv, rqv, _ = _ref_mla_bwd_batched(
                q[qs:qe].unsqueeze(0),
                qv[qs:qe].unsqueeze(0),
                k_clean,
                v_clean,
                idx[qs:qe].unsqueeze(0),
                dout[qs:qe].unsqueeze(0),
                scale,
                causal=True,
            )
            torch.testing.assert_close(dq[qs:qe].float(), rq[0], atol=2e-2, rtol=2e-2)
            torch.testing.assert_close(dqv[qs:qe].float(), rqv[0], atol=2e-2, rtol=2e-2)
            torch.testing.assert_close(dv[ks:ke], rv[0], atol=2e-2, rtol=2e-2)
            torch.testing.assert_close(dk[ks:ke], rk[0], atol=2e-2, rtol=2e-2)
    else:
        qv = torch.randn(1, Sq, heads, DV, device="cuda", dtype=BF16) * 0.25
        v = torch.randn(1, Sk, 1, DV, device="cuda", dtype=BF16) * 0.25
        q = torch.randn(1, Sq, heads, D, device="cuda", dtype=BF16) * 0.25
        k = torch.randn(1, Sk, 1, D, device="cuda", dtype=BF16) * 0.25
        dout = torch.randn(1, Sq, heads, DV, device="cuda", dtype=BF16) * 0.25
        idx = torch.full((1, Sq, K), -1, device="cuda", dtype=torch.int32)
        idx[0, 0, :1] = 0
        idx[0, 1, 0], idx[0, 1, K - 1] = 0, 1
        idx[0, 2, :2], idx[0, 2, 512:] = torch.tensor([0, 2], device="cuda", dtype=torch.int32), Sk + 3
        idx[0, 4, :3] = torch.tensor([4, 2, 0], device="cuda", dtype=torch.int32)
        idx[0, 5, 0], idx[0, 5, 255], idx[0, 5, K - 1] = 5, 3, 1
        v[:, 16:] = float("nan")
        k[:, 16:] = float("nan")
        out, lse, p_buf, rm, o_lo = sparse_mla_fwd(
            qv,
            v,
            idx,
            q_rope=q,
            k_rope=k,
            softmax_scale=scale,
            causal=True,
            bwd_recompute_p=recompute_p,
        )
        dq, dk, dv, dqv, _ = sparse_mla_bwd(
            dout,
            out,
            qv,
            v,
            lse,
            idx,
            q=q,
            k=k,
            p=None if recompute_p else p_buf,
            row_max=None if recompute_p else rm,
            o_lo=o_lo,
            softmax_scale=scale,
            causal=True,
            recompute_p=recompute_p,
        )
        v_clean = torch.nan_to_num(v, nan=0.0)
        k_clean = torch.nan_to_num(k, nan=0.0)
        _, _, _, _, _, rq, rk, rv, rqv, _ = _ref_mla_bwd_batched(
            q,
            qv,
            k_clean,
            v_clean,
            idx,
            dout,
            scale,
            causal=True,
        )
        torch.testing.assert_close(dq.float(), rq, atol=2e-2, rtol=2e-2)
        torch.testing.assert_close(dqv.float(), rqv, atol=2e-2, rtol=2e-2)
        torch.testing.assert_close(dv, rv, atol=2e-2, rtol=2e-2)
        torch.testing.assert_close(dk, rk, atol=2e-2, rtol=2e-2)


@requires_blackwell
def test_occurrence_output_contract():
    """Preallocated outputs and reducer arguments reject undersized/misaligned/wrong-dtype inputs without OOB writes."""
    from attn_gym.sparse.gather_attn.impl.warpdrive_mla_bwd.occurrence import invert_indices, reduce_occurrences

    B, Sq, Sk, H, D, K = 1, 1, 8192, 64, 64, 128
    qv = torch.randn(B, Sq, H, DV, device="cuda", dtype=BF16)
    v = torch.randn(B, Sk, 1, DV, device="cuda", dtype=BF16)
    q = torch.randn(B, Sq, H, D, device="cuda", dtype=BF16)
    k = torch.randn(B, Sk, 1, D, device="cuda", dtype=BF16)
    dout = torch.randn(B, Sq, H, DV, device="cuda", dtype=BF16)
    idx = torch.zeros((B, Sq, K), device="cuda", dtype=torch.int32)
    out, lse, _, _, _ = sparse_mla_fwd(qv, v, idx, q_rope=q, k_rope=k, bwd_recompute_p=True)

    backing = torch.full((Sk + 4, DV), 7.5, device="cuda", dtype=torch.float32)
    short_dv = backing[: Sk - 1].view(1, Sk - 1, 1, DV)
    dk_sentinel = torch.full((B, Sk, 1, D), 3.25, device="cuda", dtype=torch.float32)
    with pytest.raises(ValueError, match="shape"):
        sparse_mla_bwd(dout, out, qv, v, lse, idx, q=q, k=k, deterministic=True, dv=short_dv, dk=dk_sentinel)
    assert torch.equal(backing, torch.full_like(backing, 7.5))
    assert torch.equal(dk_sentinel, torch.full_like(dk_sentinel, 3.25))

    with pytest.raises(ValueError, match="shape"):
        sparse_mla_bwd(
            dout,
            out,
            qv,
            v,
            lse,
            idx,
            q=q,
            k=k,
            deterministic=True,
            dk=torch.zeros((B, Sk, 1, DV), device="cuda", dtype=torch.float32),
        )
    with pytest.raises(ValueError, match="dtype"):
        sparse_mla_bwd(
            dout,
            out,
            qv,
            v,
            lse,
            idx,
            q=q,
            k=k,
            deterministic=True,
            dv=torch.zeros((B, Sk, 1, DV), device="cuda", dtype=BF16),
        )
    with pytest.raises(ValueError, match="contiguous"):
        sparse_mla_bwd(
            dout,
            out,
            qv,
            v,
            lse,
            idx,
            q=q,
            k=k,
            deterministic=True,
            dv=torch.zeros((B, DV, 1, Sk), device="cuda", dtype=torch.float32).transpose(1, 3),
        )
    misaligned = torch.zeros(Sk * DV + 1, device="cuda", dtype=torch.float32)[1:].view(B, Sk, 1, DV)
    with pytest.raises(ValueError, match="16-byte aligned"):
        sparse_mla_bwd(dout, out, qv, v, lse, idx, q=q, k=k, deterministic=True, dv=misaligned)
    with pytest.raises(ValueError, match="int32 or int64"):
        sparse_mla_bwd(dout, out, qv, v, lse, idx.short(), q=q, k=k, deterministic=True)

    inv = invert_indices(idx, Sk)
    partials = torch.zeros((K, D), device="cuda", dtype=torch.float32)
    with pytest.raises(ValueError, match="int32 or int64"):
        invert_indices(idx.short(), Sk)
    with pytest.raises(ValueError, match="width mismatch"):
        reduce_occurrences(
            partials, inv, torch.zeros((Sk, DV), device="cuda", dtype=torch.float32), accumulate=False, checked=False
        )
    with pytest.raises(ValueError, match="output size mismatch"):
        reduce_occurrences(
            partials, inv, torch.zeros((Sk - 1, D), device="cuda", dtype=torch.float32), accumulate=False, checked=False
        )
    with pytest.raises(ValueError, match="partials size mismatch"):
        reduce_occurrences(
            partials[: K - 1],
            inv,
            torch.zeros((Sk, D), device="cuda", dtype=torch.float32),
            accumulate=False,
            checked=False,
        )


@pytest.mark.parametrize("arch", ["sm_100a", "sm_103a", "sm_107a"])
def test_occurrence_ptx_sync_bulk_and_zero_spills(tmp_path, arch):
    """Occurrence-mode Main/Dk and OccurrenceReduce kernels compile with 0 spills."""
    import shutil
    import subprocess
    import sys
    from pathlib import Path

    import cutlass
    import triton

    from attn_gym._backends.arch import cutedsl_targets_rubin
    from attn_gym.sparse.gather_attn.impl.warpdrive_mla_bwd.dk import SparseMlaBwdDkKernel, compile_dk_bwd
    from attn_gym.sparse.gather_attn.impl.warpdrive_mla_bwd.main import SparseMlaBwdMainKernel, compile_main_bwd
    from attn_gym.sparse.gather_attn.impl.warpdrive_mla_bwd.occurrence import (
        OccurrenceReduceKernel,
        compile_reduce_occ,
    )
    from attn_gym.warpdrive.cache.target import CompileTarget, compile_target_scope
    from attn_gym.warpdrive.named import TMEM_TEARDOWN_BARRIER_ID
    from attn_gym.warpdrive.ptx_check import capture_ptx, check_all, read_ptx

    if arch == "sm_107a" and not cutedsl_targets_rubin():
        pytest.skip("sm_107a requires CuTeDSL 4.8+")

    ptxas = None
    for cand in (
        Path(triton.__file__).resolve().parent / "backends" / "nvidia" / "bin" / "ptxas-blackwell",
        Path(sys.prefix) / "bin" / "ptxas-blackwell",
    ):
        if cand.is_file():
            ptxas = str(cand)
            break
    ptxas = ptxas or shutil.which("ptxas-blackwell")
    assert ptxas is not None, "ptxas-blackwell not found"

    cases = [
        (
            "main_h128_saved_occ",
            compile_main_bwd,
            SparseMlaBwdMainKernel.get_or_build(
                cutlass.BFloat16, 128, 0, 512, False, False, False, False, store_occurrences=True
            ),
            True,
        ),
        (
            "main_h64_recomp_occ",
            compile_main_bwd,
            SparseMlaBwdMainKernel.get_or_build(
                cutlass.BFloat16, 64, 64, 512, False, True, False, False, store_occurrences=True
            ),
            True,
        ),
        (
            "dk_h128_occ",
            compile_dk_bwd,
            SparseMlaBwdDkKernel.get_or_build(
                cutlass.BFloat16, 128, 64, False, False, is_causal=False, store_occurrences=True
            ),
            True,
        ),
        (
            "occ_512_chunks",
            compile_reduce_occ,
            OccurrenceReduceKernel.get_or_build(512, chunks=True, accumulate=False),
            False,
        ),
        (
            "occ_512_final",
            compile_reduce_occ,
            OccurrenceReduceKernel.get_or_build(512, chunks=False, accumulate=True),
            False,
        ),
        (
            "occ_64_final",
            compile_reduce_occ,
            OccurrenceReduceKernel.get_or_build(64, chunks=False, accumulate=False),
            False,
        ),
    ]
    for name, fn, op, has_tcgen in cases:
        sub = tmp_path / name
        sub.mkdir()
        with compile_target_scope(CompileTarget("cuda", configured_arch=arch)), capture_ptx(sub) as out:
            fn.__wrapped__(op)
        ptx_file = next(out.glob("*.ptx"))
        ptx = read_ptx(ptx_file)
        assert f".target {arch}" in ptx
        if has_tcgen:
            count_only = (
                {op.barrier_offset(ch, "empty") for ch in ("dpt", "st", "dv", "dkr")}
                if isinstance(op, SparseMlaBwdMainKernel)
                else ()
            )
            assert check_all(ptx, teardown_barrier=TMEM_TEARDOWN_BARRIER_ID, count_only_offsets=count_only) == []
        else:
            assert "mul.wide.s32" in ptx
        res = subprocess.run(
            [ptxas, "-O3", f"-arch={arch}", "-v", ptx_file, "-o", sub / "out.cubin"],
            capture_output=True,
            text=True,
            check=False,
        )
        assert res.returncode == 0, f"{name} {arch} ptxas failed: {res.stderr}"
        assert "0 bytes stack frame, 0 bytes spill stores, 0 bytes spill loads" in res.stderr, (
            f"{name} {arch}: {res.stderr}"
        )


@pytest.mark.parametrize(
    "h,rope,causal,varlen",
    [(24, False, False, False), (64, True, True, False), (64, True, True, True)],
)
@requires_blackwell
def test_1cta_store_p_roundtrip_into_sparse_mla_bwd(h, rope, causal, varlen, monkeypatch):
    """1-CTA ``store_p=True`` training tape round-trips cleanly into ``sparse_mla_bwd(recompute_p=False)``."""
    from attn_gym.sparse.gather_attn.impl import warpdrive_mla_fwd_1cta
    from attn_gym.sparse.gather_attn.impl.warpdrive_mla_fwd import sparse_mla_fwd
    from attn_gym.testing.kda import assert_relative_rms_within

    dispatched_1cta = []
    orig_1cta = warpdrive_mla_fwd_1cta.sparse_mla_fwd_1cta
    monkeypatch.setattr(
        warpdrive_mla_fwd_1cta,
        "sparse_mla_fwd_1cta",
        lambda *a, **kw: (dispatched_1cta.append(True), orig_1cta(*a, **kw))[1],
    )
    torch.manual_seed(303 + h + int(rope) * 5 + int(varlen) * 11)
    top_k = 256
    scale = (576 if rope else 512) ** -0.5
    sink = torch.linspace(-2.0, 2.0, h, device="cuda", dtype=torch.float32)
    if varlen:
        qlens, klens = [7, 0, 11], [64, 32, 96]
        q_in = torch.randn((sum(qlens), h, 512), device="cuda", dtype=torch.bfloat16) * 0.25
        kv_in = torch.randn((sum(klens), 1, 512), device="cuda", dtype=torch.bfloat16) * 0.25
        qr_in = torch.randn((sum(qlens), h, 64), device="cuda", dtype=torch.bfloat16) * 0.25 if rope else None
        kr_in = torch.randn((sum(klens), 1, 64), device="cuda", dtype=torch.bfloat16) * 0.25 if rope else None
        idx = torch.cat(
            [
                torch.randint(0, sk, (sq, top_k), device="cuda", dtype=torch.int32)
                for sq, sk in zip(qlens, klens, strict=True)
            ]
        )
        cu_q = torch.tensor([0, *qlens], device="cuda").cumsum(0, dtype=torch.int32)
        cu_k = torch.tensor([0, *klens], device="cuda").cumsum(0, dtype=torch.int32)
    else:
        b, sq, sk = 2, 8, 96
        q_in = torch.randn((b, sq, h, 512), device="cuda", dtype=torch.bfloat16) * 0.25
        kv_in = torch.randn((b, sk, 1, 512), device="cuda", dtype=torch.bfloat16) * 0.25
        qr_in = torch.randn((b, sq, h, 64), device="cuda", dtype=torch.bfloat16) * 0.25 if rope else None
        kr_in = torch.randn((b, sk, 1, 64), device="cuda", dtype=torch.bfloat16) * 0.25 if rope else None
        idx = torch.randint(0, sk, (b, sq, top_k), device="cuda", dtype=torch.int32)
        cu_q = cu_k = None
    idx[..., ::5] = -1
    dout = torch.randn_like(q_in) * 0.25
    out, lse, saved_p, row_max, o_lo = sparse_mla_fwd(
        q_in,
        kv_in,
        idx,
        q_rope=qr_in,
        k_rope=kr_in,
        softmax_scale=scale,
        causal=causal,
        attention_sink=sink,
        cu_seqlens_q=cu_q,
        cu_seqlens_k=cu_k,
        bwd_recompute_p=False,
    )
    assert dispatched_1cta, "expected H<=64 bwd_recompute_p=False to dispatch to 1-CTA forward"
    bwd_common = {
        "q": qr_in,
        "k": kr_in,
        "o_lo": o_lo,
        "softmax_scale": scale,
        "causal": causal,
        "attention_sink": sink,
        "cu_seqlens_q": cu_q,
        "cu_seqlens_k": cu_k,
        "deterministic": True,
    }
    grads_saved = sparse_mla_bwd(
        dout, out, q_in, kv_in, lse, idx, p=saved_p, row_max=row_max, recompute_p=False, **bwd_common
    )
    grads_recomp = sparse_mla_bwd(dout, out, q_in, kv_in, lse, idx, recompute_p=True, **bwd_common)
    for name, g_s, g_r in zip(("dq", "dk", "dv", "dqv", "dsink"), grads_saved, grads_recomp, strict=True):
        if g_r is None:
            assert g_s is None
        else:
            assert torch.isfinite(g_s).all(), f"non-finite {name}"
            assert_relative_rms_within(g_s, g_r, f"1cta_bwd.{name}", max_eps=2.0, source_dtype=torch.bfloat16)


@pytest.mark.parametrize("mode", ["residual", "stats_only", "return_p_recompute", "implicit_grad"])
@pytest.mark.parametrize("h,channels", [(1, (0, 64, 128)), (65, (0, 256, 320))])
@requires_blackwell
def test_recompute_p_cross_half_cancellation_bwd(mode, h, channels):
    """Recompute-P forward and backward share sequential 512-wide reduction under cancellation."""
    from attn_gym.sparse.gather_attn.impl.warpdrive_mla_fwd import sparse_mla_fwd

    q = torch.zeros((1, 1, h, 512), device="cuda", dtype=torch.bfloat16)
    kv = torch.zeros((1, 2, 1, 512), device="cuda", dtype=torch.bfloat16)
    a, b, c = channels
    q[..., a], q[..., b], q[..., c] = 32768, 32768, 1
    kv[:, 0, :, a], kv[:, 0, :, b], kv[:, 0, :, c] = 32768, -32768, 1
    idx = torch.full((1, 1, 128), -1, device="cuda", dtype=torch.int32)
    idx[..., 0], idx[..., 1] = 0, 1
    stats = {}
    fwd_kwargs = {"softmax_scale": 1.0, "bwd_recompute_p": True}
    if mode == "residual":
        fwd_kwargs["save_o_lo"] = True
    elif mode == "stats_only":
        fwd_kwargs["save_o_lo"] = False
        stats = {name: q.new_empty(q.shape[:-1], dtype=torch.float32) for name in ("bwd_max", "bwd_inv_sum")}
    elif mode == "return_p_recompute":
        fwd_kwargs["return_p"] = True
    else:
        q.requires_grad_(True)
    out, lse, _, _, o_lo = sparse_mla_fwd(q, kv, idx, **fwd_kwargs, **stats)
    dout = torch.zeros_like(out)
    dout[..., -1, 1] = 1
    _, _, dv, _, _ = sparse_mla_bwd(dout, out, q, kv, lse, idx, softmax_scale=1.0, o_lo=o_lo, recompute_p=True, **stats)
    values = kv[0, :, 0].double()
    scores = values @ q[0, 0, -1].double()
    probs = scores.softmax(0)
    torch.testing.assert_close(lse.double(), scores.logsumexp(0).expand_as(lse), atol=2e-6, rtol=1e-6)
    torch.testing.assert_close(out, (probs @ values).to(torch.bfloat16).expand_as(out), atol=0, rtol=0)
    torch.testing.assert_close(dv[0, :, 0, 1].double(), probs, atol=0, rtol=torch.finfo(torch.bfloat16).eps / 2)


@requires_blackwell
def test_preallocated_bf16_alignment_and_cu_seqlens_overlap_rejected():
    """Preallocated BF16 dQ/dQv require 16-byte TMA alignment and must not alias cu_seqlens."""
    from attn_gym.sparse.gather_attn.impl.warpdrive_mla_fwd import sparse_mla_fwd

    q = torch.randn((1, 2, 16, 64), device="cuda", dtype=BF16) * 0.25
    qv = torch.randn((1, 2, 16, DV), device="cuda", dtype=BF16) * 0.25
    k = torch.randn((1, 4, 1, 64), device="cuda", dtype=BF16) * 0.25
    v = torch.randn((1, 4, 1, DV), device="cuda", dtype=BF16) * 0.25
    idx = torch.zeros((1, 2, 128), device="cuda", dtype=torch.int32)
    out, lse, _, _, o_lo = sparse_mla_fwd(qv, v, idx, q_rope=q, k_rope=k, save_o_lo=True)
    dout = torch.randn_like(out)

    misaligned_slab = torch.empty(q.numel() + 1, device="cuda", dtype=BF16)
    misaligned_dq = misaligned_slab[1:].view_as(q)
    assert misaligned_dq.is_contiguous() and misaligned_dq.data_ptr() % 16 != 0
    with pytest.raises(ValueError, match="16-byte aligned"):
        sparse_mla_bwd(dout, out, qv, v, lse, idx, q=q, k=k, o_lo=o_lo, dq=misaligned_dq)

    q_p, qv_p, k_p, v_p = q[0], qv[0], k[0], v[0]
    idx_p = idx[0]
    cu_storage = torch.empty(qv_p.numel(), device="cuda", dtype=BF16)
    cu_q = cu_storage.view(torch.int32)[:2]
    cu_q[0], cu_q[1] = 0, 2
    cu_k = _cu([4])
    out_p, lse_p, _, _, o_lo_p = sparse_mla_fwd(
        qv_p, v_p, idx_p, q_rope=q_p, k_rope=k_p, cu_seqlens_q=cu_q, cu_seqlens_k=cu_k, save_o_lo=True
    )
    with pytest.raises(ValueError, match="must not overlap cu_seqlens_q"):
        sparse_mla_bwd(
            torch.randn_like(out_p),
            out_p,
            qv_p,
            v_p,
            lse_p,
            idx_p,
            q=q_p,
            k=k_p,
            cu_seqlens_q=cu_q,
            cu_seqlens_k=cu_k,
            o_lo=o_lo_p,
            dqv=cu_storage.view_as(qv_p),
        )


def _assert_rel_rms(actual: torch.Tensor, expected: torch.Tensor, *, tol: float = 5e-3) -> None:
    diff = actual.float() - expected.float()
    rms_err = diff.pow(2).mean().sqrt().item()
    rms_ref = expected.float().pow(2).mean().sqrt().item()
    assert rms_err <= tol * max(rms_ref, 1e-6), f"rel RMS {rms_err / max(rms_ref, 1e-6):.4e} > {tol}"


def test_auto_ds_chunking_worker_peak_hbm_invariant_cpu():
    """CPU invariant: auto 4 GiB chunking never raises peak (dS + det gradient scratch) above unchunked."""
    import importlib

    bwd_mod = importlib.import_module("attn_gym.sparse.gather_attn.impl.warpdrive_mla_bwd")
    gb = 1024**3
    cases = [
        (1, 8193, 8193, 128, 2048, True, False),
        (1, 12288, 53248, 128, 2048, True, False),
        (1, 65536, 65536, 128, 2048, True, False),
        (1, 131072, 131072, 128, 2048, True, False),
        (1, 262144, 262144, 128, 2048, True, False),
        (2, 4097, 131072, 128, 2048, True, False),
        (16, 544, 32768, 128, 2048, True, False),
        (16, 1088, 32768, 64, 2048, True, True),
        (16, 544, 32768, 128, 2048, False, False),
    ]
    for B, Sq, Sk, H, K, has_k, fuse_dk in cases:
        unfused_dk = has_k and not fuse_dk
        total_q = B * Sq
        ds_bpt = H * K * 2
        max_tok = max(1, bwd_mod.DEFAULT_DS_BUDGET_BYTES // ds_bpt)
        if total_q <= max_tok:
            bc, tc = B, Sq
        elif Sq <= max_tok:
            bc, tc = max(1, max_tok // Sq), Sq
        else:
            bc, tc = 1, max_tok
        chunked_tok = tc < Sq
        v_n = B * Sk * 512
        k_n = (B * Sk * 64) if has_k else 0
        un_dv_el = v_n + (k_n if fuse_dk else 0)
        dv_el = bc * Sk * 512 + ((bc * Sk * 64) if fuse_dk else 0)
        dk_el = (bc * Sk * 64) if has_k else 0
        un_c, un_w = bwd_mod._select_det_workers(
            num_sms=152,
            total_cap=16 * gb,
            batch_size=B,
            batch_chunk=B,
            seqlen_q=Sq,
            seqlen_k=Sk,
            tok_chunk=Sq,
            top_k=K,
            nheads=H,
            varlen=False,
            causal=False,
            recompute_p=True,
            has_k=has_k,
            fuse_dk_rope=fuse_dk,
            unfused_dk_active=unfused_dk,
            chunked_tokens=False,
            v_numel=v_n,
            k_numel=k_n,
            slice_elems_dv=un_dv_el,
            slice_elems_dk=k_n,
            ds_saved_bytes=0,
        )
        ds_un = total_q * ds_bpt
        peak_un = ds_un + max(2 * un_c * un_dv_el * 4, (un_w * k_n * 4) if (unfused_dk and un_w > 1) else 0)
        ds_ch = bc * tc * ds_bpt
        ch_c, ch_w = bwd_mod._select_det_workers(
            num_sms=152,
            total_cap=16 * gb,
            batch_size=B,
            batch_chunk=bc,
            seqlen_q=Sq,
            seqlen_k=Sk,
            tok_chunk=tc,
            top_k=K,
            nheads=H,
            varlen=False,
            causal=False,
            recompute_p=True,
            has_k=has_k,
            fuse_dk_rope=fuse_dk,
            unfused_dk_active=unfused_dk,
            chunked_tokens=chunked_tok,
            v_numel=v_n,
            k_numel=k_n,
            slice_elems_dv=dv_el,
            slice_elems_dk=dk_el,
            ds_saved_bytes=ds_un - ds_ch,
        )
        dv_ch = 2 * ch_c * dv_el * 4
        dk_ch = (ch_w * dk_el * 4) if (unfused_dk and ch_w > 1) else 0
        peak_ch = ds_ch + (dv_ch + dk_ch if (chunked_tok and unfused_dk) else max(dv_ch, dk_ch))
        assert peak_ch <= peak_un, f"Peak regression on {(B, Sq, Sk, H, has_k, fuse_dk)}: {peak_ch} > {peak_un}"

    # When padded dS forces chunking on a small raw K whose unchunked path uses occurrences,
    # private-slice scratch must stay bounded by unchunked dS + occurrence scratch (8.25 GiB).
    B, Sq, Sk, H, K, padded_k = 1, 135168, 262144, 128, 16, 128
    ds_bpt = H * padded_k * 2
    max_tok = max(1, bwd_mod.DEFAULT_DS_BUDGET_BYTES // ds_bpt)
    ds_un = Sq * ds_bpt
    ds_ch = max_tok * ds_bpt
    occ_grad = Sq * K * 512 * 4
    ch_c, ch_w = bwd_mod._select_det_workers(
        num_sms=152,
        total_cap=16 * gb,
        batch_size=B,
        batch_chunk=1,
        seqlen_q=Sq,
        seqlen_k=Sk,
        tok_chunk=max_tok,
        top_k=K,
        nheads=H,
        varlen=False,
        causal=False,
        recompute_p=True,
        has_k=True,
        fuse_dk_rope=False,
        unfused_dk_active=True,
        chunked_tokens=True,
        v_numel=Sk * 512,
        k_numel=Sk * 64,
        slice_elems_dv=Sk * 512,
        slice_elems_dk=Sk * 64,
        ds_saved_bytes=ds_un - ds_ch,
        un_grad_bytes_override=occ_grad,
    )
    peak_ch = ds_ch + 2 * ch_c * Sk * 512 * 4 + ((ch_w * Sk * 64 * 4) if ch_w > 1 else 0)
    assert peak_ch <= ds_un + occ_grad, (
        f"Occurrence peak regression: {peak_ch / gb:.3f} > {(ds_un + occ_grad) / gb:.3f} GiB"
    )


@requires_blackwell
@pytest.mark.parametrize("recompute_p", [True, False], ids=["recompute", "saved_p"])
@pytest.mark.parametrize("causal", [False, True], ids=["noncausal", "causal"])
@pytest.mark.parametrize("det", [False, True], ids=["nondet", "det"])
def test_auto_ds_chunking_b1(monkeypatch, recompute_p, causal, det):
    """Auto 4 GiB dS chunking on B=1 actually splits launches, matches unchunked, and stays deterministic."""
    import importlib

    bwd_mod = importlib.import_module("attn_gym.sparse.gather_attn.impl.warpdrive_mla_bwd")

    torch.manual_seed(42)
    B, Sq, Sk, H, K, D = 1, 48, 64, 64, 128, 64
    scale = (D + DV) ** -0.5
    qv = torch.randn(B, Sq, H, DV, device="cuda", dtype=BF16) * 0.25
    v = torch.randn(B, Sk, 1, DV, device="cuda", dtype=BF16) * 0.25
    q = torch.randn(B, Sq, H, D, device="cuda", dtype=BF16) * 0.25
    k = torch.randn(B, Sk, 1, D, device="cuda", dtype=BF16) * 0.25
    dout = torch.randn(B, Sq, H, DV, device="cuda", dtype=BF16) * 0.25
    idx = torch.randint(0, Sk, (B, Sq, K), device="cuda", dtype=torch.int32)
    sink = torch.randn(H, device="cuda", dtype=torch.float32) * 0.25

    bwd_max = torch.empty((B, Sq, H), device="cuda", dtype=torch.float32)
    bwd_inv_sum = torch.empty_like(bwd_max)
    out, lse, p_buf, rm, o_lo = sparse_mla_fwd(
        qv,
        v,
        idx,
        q_rope=q,
        k_rope=k,
        softmax_scale=scale,
        causal=causal,
        attention_sink=sink,
        bwd_recompute_p=recompute_p,
        save_o_lo=True,
        bwd_max=bwd_max,
        bwd_inv_sum=bwd_inv_sum,
    )
    kw = {
        "q": q,
        "k": k,
        "p": None if recompute_p else p_buf,
        "row_max": None if recompute_p else rm,
        "o_lo": o_lo,
        "bwd_max": bwd_max if recompute_p else None,
        "bwd_inv_sum": bwd_inv_sum if recompute_p else None,
        "attention_sink": sink,
        "softmax_scale": scale,
        "causal": causal,
        "recompute_p": recompute_p,
        "deterministic": det,
    }
    orig_compile_main = bwd_mod.compile_main_bwd
    seen_ds_shapes: list[tuple[int, ...]] = []

    def _spy_compile_main(op):
        fn = orig_compile_main(op)

        def _wrapped(*args, **kwargs):
            seen_ds_shapes.append(tuple(args[5].shape))
            return fn(*args, **kwargs)

        return _wrapped

    monkeypatch.setattr(bwd_mod, "compile_main_bwd", _spy_compile_main)

    # Exact-boundary budget (== full dS) stays single-launch; token_chunk=0 stays single-launch.
    monkeypatch.setattr(bwd_mod, "DEFAULT_DS_BUDGET_BYTES", Sq * H * K * 2)
    seen_ds_shapes.clear()
    g_un = sparse_mla_bwd(dout, out, qv, v, lse, idx, token_chunk=None, **kw)
    assert seen_ds_shapes == [(1, Sq, H, K)]

    # Budget 1 token below Sq splits into 2 chunks; 16 tokens splits into 3 chunks of 16.
    monkeypatch.setattr(bwd_mod, "DEFAULT_DS_BUDGET_BYTES", 16 * H * K * 2)
    seen_ds_shapes.clear()
    g_auto = sparse_mla_bwd(dout, out, qv, v, lse, idx, token_chunk=None, **kw)
    assert seen_ds_shapes == [(1, 16, H, K)] * 3

    # token_chunk=0 overrides auto budget and stays single-launch.
    seen_ds_shapes.clear()
    g_zero = sparse_mla_bwd(dout, out, qv, v, lse, idx, token_chunk=0, **kw)
    assert seen_ds_shapes == [(1, Sq, H, K)]

    # dQ / dQv are per-token (no cross-chunk reduction order change); dK / dV / dsink match closely.
    for a, b in zip(g_auto[:5], g_zero[:5], strict=True):
        _assert_rel_rms(a, b, tol=2e-3)
        torch.testing.assert_close(a.float(), b.float(), atol=5e-3, rtol=5e-3)
    for a, b in zip(g_un[:5], g_zero[:5], strict=True):
        torch.testing.assert_close(a.float(), b.float(), atol=5e-3, rtol=5e-3)
    if det:
        g_auto2 = sparse_mla_bwd(dout, out, qv, v, lse, idx, token_chunk=None, **kw)
        for a, b in zip(g_auto[:5], g_auto2[:5], strict=True):
            assert torch.equal(a, b)


@requires_blackwell
@pytest.mark.parametrize("mode", ["batch_tail", "batch_and_tokens", "token_chunk_1"])
@pytest.mark.parametrize("causal", [False, True], ids=["noncausal", "causal"])
@pytest.mark.parametrize("det", [False, True], ids=["nondet", "det"])
def test_auto_ds_chunking_batched(monkeypatch, mode, causal, det):
    """B > 1 auto-chunking handles tail batch chunks, token chunking, token_chunk=1 det single-worker dK, and prealloc."""
    import importlib
    import warnings

    bwd_mod = importlib.import_module("attn_gym.sparse.gather_attn.impl.warpdrive_mla_bwd")

    torch.manual_seed(77)
    D = 64
    if mode == "batch_tail":
        B, Sq, Sk, H, K = 5, 16, 32, 128, 128
    elif mode == "batch_and_tokens":
        B, Sq, Sk, H, K = 3, 40, 48, 128, 128
    else:
        B, Sq, Sk, H, K = 2, 4, 32, 128, 128
    scale = (D + DV) ** -0.5
    qv = torch.randn(B, Sq, H, DV, device="cuda", dtype=BF16) * 0.25
    v = torch.randn(B, Sk, 1, DV, device="cuda", dtype=BF16) * 0.25
    q = torch.randn(B, Sq, H, D, device="cuda", dtype=BF16) * 0.25
    k = torch.randn(B, Sk, 1, D, device="cuda", dtype=BF16) * 0.25
    dout = torch.randn(B, Sq, H, DV, device="cuda", dtype=BF16) * 0.25
    idx = torch.randint(0, Sk, (B, Sq, K), device="cuda", dtype=torch.int32)
    sink = torch.randn(H, device="cuda", dtype=torch.float32) * 0.2

    bwd_max = torch.empty((B, Sq, H), device="cuda", dtype=torch.float32)
    bwd_inv_sum = torch.empty_like(bwd_max)
    out, lse, _, _, o_lo = sparse_mla_fwd(
        qv,
        v,
        idx,
        q_rope=q,
        k_rope=k,
        softmax_scale=scale,
        causal=causal,
        attention_sink=sink,
        bwd_recompute_p=True,
        save_o_lo=True,
        bwd_max=bwd_max,
        bwd_inv_sum=bwd_inv_sum,
    )
    kw = {
        "q": q,
        "k": k,
        "o_lo": o_lo,
        "bwd_max": bwd_max,
        "bwd_inv_sum": bwd_inv_sum,
        "attention_sink": sink,
        "softmax_scale": scale,
        "causal": causal,
        "recompute_p": True,
        "deterministic": det,
    }
    g_un = sparse_mla_bwd(dout, out, qv, v, lse, idx, token_chunk=0, **kw)

    orig_compile_main = bwd_mod.compile_main_bwd
    orig_compile_dk = bwd_mod.compile_dk_bwd
    seen_ds_shapes: list[tuple[int, ...]] = []
    seen_dv_ptrs: list[int] = []
    seen_dk_ptrs: list[int] = []

    def _spy_compile_main(op):
        fn = orig_compile_main(op)

        def _wrapped(*args, **kwargs):
            seen_dv_ptrs.append(args[4].data_ptr())
            seen_ds_shapes.append(tuple(args[5].shape))
            return fn(*args, **kwargs)

        return _wrapped

    def _spy_compile_dk(op):
        fn = orig_compile_dk(op)

        def _wrapped(*args, **kwargs):
            seen_dk_ptrs.append(args[3].data_ptr())
            return fn(*args, **kwargs)

        return _wrapped

    monkeypatch.setattr(bwd_mod, "compile_main_bwd", _spy_compile_main)
    monkeypatch.setattr(bwd_mod, "compile_dk_bwd", _spy_compile_dk)

    # batch_tail: budget=2*Sq -> batch_chunk=2 over B=5 (chunks 2, 2, 1 tail)
    # batch_and_tokens: budget=16 (< Sq=40) -> batch_chunk=1, tok_chunk=16 (16, 16, 8 per batch)
    # token_chunk_1: explicit token_chunk=1 exercises single-worker dK (det_num_workers_dk == 1)
    budget_tokens = 2 * Sq if mode == "batch_tail" else 16
    monkeypatch.setattr(bwd_mod, "DEFAULT_DS_BUDGET_BYTES", budget_tokens * H * K * 2)
    tc_arg = 1 if mode == "token_chunk_1" else None
    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("always")
        g_auto = sparse_mla_bwd(dout, out, qv, v, lse, idx, token_chunk=tc_arg, **kw)
    assert not caught, f"unexpected warnings: {[str(w.message) for w in caught]}"
    if mode == "batch_tail":
        assert seen_ds_shapes == [(2, Sq, H, K), (2, Sq, H, K), (1, Sq, H, K)]
        if det:
            # Batch-only deterministic path reuses one flat FP32 scratch buffer across dV and dK.
            assert len(set(seen_dv_ptrs)) == 1 and seen_dk_ptrs == seen_dv_ptrs
    elif mode == "batch_and_tokens":
        assert seen_ds_shapes == [(1, 16, H, K), (1, 16, H, K), (1, 8, H, K)] * B
    else:
        assert seen_ds_shapes == [(1, 1, H, K)] * (B * Sq)

    for a, b in zip(g_auto[:5], g_un[:5], strict=True):
        _assert_rel_rms(a, b, tol=2e-3)
        torch.testing.assert_close(a.float(), b.float(), atol=5e-3, rtol=5e-3)

    # Verify preallocated accumulation + explicit positive token_chunk on B > 1 (no warning)
    dv_init = torch.randn_like(v, dtype=torch.float32) * 0.1
    dk_init = torch.randn_like(k, dtype=torch.float32) * 0.1
    dv_pre, dk_pre = dv_init.clone(), dk_init.clone()
    with warnings.catch_warnings(record=True) as caught2:
        warnings.simplefilter("always")
        g_pre = sparse_mla_bwd(
            dout,
            out,
            qv,
            v,
            lse,
            idx,
            token_chunk=None if mode == "batch_tail" else (1 if mode == "token_chunk_1" else 16),
            dv=dv_pre,
            dk=dk_pre,
            **kw,
        )
    assert not caught2
    _assert_rel_rms(g_pre[1], g_un[1] + dk_init, tol=2e-3)
    _assert_rel_rms(g_pre[2], g_un[2] + dv_init, tol=2e-3)
    torch.testing.assert_close(g_pre[1], g_un[1] + dk_init, atol=5e-3, rtol=5e-3)
    torch.testing.assert_close(g_pre[2], g_un[2] + dv_init, atol=5e-3, rtol=5e-3)

    if det:
        g_auto2 = sparse_mla_bwd(dout, out, qv, v, lse, idx, token_chunk=tc_arg, **kw)
        for a, b in zip(g_auto[:5], g_auto2[:5], strict=True):
            assert torch.equal(a, b)


@requires_blackwell
def test_auto_ds_chunking_varlen_validation_occurrence_lifetime_and_cuda_graph(monkeypatch):
    """Auto-chunking on varlen, input validation (incl. Sq=0 & H=0), occurrence dV free before dK, and CUDA Graphs."""
    import importlib
    import weakref

    bwd_mod = importlib.import_module("attn_gym.sparse.gather_attn.impl.warpdrive_mla_bwd")

    torch.manual_seed(101)
    H, K, D = 64, 128, 64
    scale = (D + DV) ** -0.5

    # Empty-query validation must still reject bad token_chunk, and H=0 must raise ValueError (not ZeroDivisionError).
    empty_qv = torch.empty((1, 0, H, DV), device="cuda", dtype=BF16)
    empty_v = torch.empty((1, 16, 1, DV), device="cuda", dtype=BF16)
    empty_lse = torch.empty((1, 0, H), device="cuda", dtype=torch.float32)
    empty_idx = torch.empty((1, 0, K), device="cuda", dtype=torch.int32)
    for bad in (-1, True, 1.5):
        with pytest.raises(ValueError, match="token_chunk"):
            sparse_mla_bwd(empty_qv, empty_qv, empty_qv, empty_v, empty_lse, empty_idx, token_chunk=bad)
    zero_h_qv = torch.empty((1, 4, 0, DV), device="cuda", dtype=BF16)
    zero_h_lse = torch.empty((1, 4, 0), device="cuda", dtype=torch.float32)
    zero_h_idx = torch.zeros((1, 4, K), device="cuda", dtype=torch.int32)
    with pytest.raises(ValueError, match="nheads"):
        sparse_mla_bwd(zero_h_qv, zero_h_qv, zero_h_qv, empty_v, zero_h_lse, zero_h_idx)

    cu_q = torch.tensor([0, 19, 43], device="cuda", dtype=torch.int32)
    cu_k = torch.tensor([0, 32, 80], device="cuda", dtype=torch.int32)
    total_q, total_k = 43, 80
    qv = torch.randn(total_q, H, DV, device="cuda", dtype=BF16) * 0.25
    v = torch.randn(total_k, 1, DV, device="cuda", dtype=BF16) * 0.25
    q = torch.randn(total_q, H, D, device="cuda", dtype=BF16) * 0.25
    k = torch.randn(total_k, 1, D, device="cuda", dtype=BF16) * 0.25
    dout = torch.randn(total_q, H, DV, device="cuda", dtype=BF16) * 0.25
    idx = torch.randint(0, 32, (total_q, K), device="cuda", dtype=torch.int32)

    out, lse, _, _, o_lo = sparse_mla_fwd(
        qv, v, idx, q_rope=q, k_rope=k, cu_seqlens_q=cu_q, cu_seqlens_k=cu_k, softmax_scale=scale, bwd_recompute_p=True
    )
    monkeypatch.setattr(bwd_mod, "DEFAULT_DS_BUDGET_BYTES", 16 * H * K * 2)
    orig_varlen_main = bwd_mod.compile_main_bwd
    varlen_ds_shapes: list[tuple[int, ...]] = []

    def _spy_varlen_main(op):
        fn = orig_varlen_main(op)

        def _w(*args, **kwargs):
            varlen_ds_shapes.append(tuple(args[5].shape))
            return fn(*args, **kwargs)

        return _w

    monkeypatch.setattr(bwd_mod, "compile_main_bwd", _spy_varlen_main)
    for det in (False, True):
        varlen_ds_shapes.clear()
        g_un = sparse_mla_bwd(
            dout,
            out,
            qv,
            v,
            lse,
            idx,
            q=q,
            k=k,
            o_lo=o_lo,
            cu_seqlens_q=cu_q,
            cu_seqlens_k=cu_k,
            softmax_scale=scale,
            recompute_p=True,
            deterministic=det,
            token_chunk=0,
        )
        g_auto = sparse_mla_bwd(
            dout,
            out,
            qv,
            v,
            lse,
            idx,
            q=q,
            k=k,
            o_lo=o_lo,
            cu_seqlens_q=cu_q,
            cu_seqlens_k=cu_k,
            softmax_scale=scale,
            recompute_p=True,
            deterministic=det,
            token_chunk=None,
        )
        assert varlen_ds_shapes == [(43, H, K), (16, H, K), (16, H, K), (11, H, K)]
        for a, b in zip(g_auto[:4], g_un[:4], strict=True):
            _assert_rel_rms(a, b, tol=2e-3)
            torch.testing.assert_close(a.float(), b.float(), atol=5e-3, rtol=5e-3)
    monkeypatch.setattr(bwd_mod, "compile_main_bwd", orig_varlen_main)

    # Occurrence-mode lifetime regression: dV occurrence scratch must be freed BEFORE dK launches.
    occ_sq, occ_sk, occ_h, occ_k = 16, 8192, 64, 128
    qv_o = torch.randn(1, occ_sq, occ_h, DV, device="cuda", dtype=BF16) * 0.25
    v_o = torch.randn(1, occ_sk, 1, DV, device="cuda", dtype=BF16) * 0.25
    q_o = torch.randn(1, occ_sq, occ_h, D, device="cuda", dtype=BF16) * 0.25
    k_o = torch.randn(1, occ_sk, 1, D, device="cuda", dtype=BF16) * 0.25
    dout_o = torch.randn(1, occ_sq, occ_h, DV, device="cuda", dtype=BF16) * 0.25
    idx_o = torch.randint(0, occ_sk, (1, occ_sq, occ_k), device="cuda", dtype=torch.int32)
    out_o, lse_o, _, _, o_lo_o = sparse_mla_fwd(qv_o, v_o, idx_o, q_rope=q_o, k_rope=k_o, softmax_scale=scale)
    monkeypatch.setattr(bwd_mod, "DEFAULT_DS_BUDGET_BYTES", 4 * (1024**3))
    dv_occ_ref: list[weakref.ref[torch.Tensor]] = []
    dv_alive_at_dk: list[bool] = []
    orig_main = bwd_mod.compile_main_bwd
    orig_dk = bwd_mod.compile_dk_bwd

    def _spy_occ_main(op):
        fn = orig_main(op)

        def _w(*args, **kwargs):
            dv_occ_ref.append(weakref.ref(args[4]))
            return fn(*args, **kwargs)

        return _w

    def _spy_occ_dk(op):
        fn = orig_dk(op)

        def _w(*args, **kwargs):
            dv_alive_at_dk.append(dv_occ_ref[-1]() is not None)
            return fn(*args, **kwargs)

        return _w

    monkeypatch.setattr(bwd_mod, "compile_main_bwd", _spy_occ_main)
    monkeypatch.setattr(bwd_mod, "compile_dk_bwd", _spy_occ_dk)
    sparse_mla_bwd(
        dout_o, out_o, qv_o, v_o, lse_o, idx_o, q=q_o, k=k_o, o_lo=o_lo_o, softmax_scale=scale, deterministic=True
    )
    assert dv_alive_at_dk == [False], "occurrence dV scratch was still alive when dK launched"
    monkeypatch.setattr(bwd_mod, "compile_main_bwd", orig_main)
    monkeypatch.setattr(bwd_mod, "compile_dk_bwd", orig_dk)

    # CUDA Graph capture + replay for BOTH batch-tail (H=128 unfused dK) and token-chunked (H=128 unfused dK).
    for case_name, B, Sq, Sk, budget_tokens in (
        ("batch_tail", 3, 16, 32, 32),
        ("token_chunk", 1, 32, 48, 16),
    ):
        H_g = 128
        qv_b = torch.randn(B, Sq, H_g, DV, device="cuda", dtype=BF16) * 0.25
        v_b = torch.randn(B, Sk, 1, DV, device="cuda", dtype=BF16) * 0.25
        q_b = torch.randn(B, Sq, H_g, D, device="cuda", dtype=BF16) * 0.25
        k_b = torch.randn(B, Sk, 1, D, device="cuda", dtype=BF16) * 0.25
        dout_b = torch.randn(B, Sq, H_g, DV, device="cuda", dtype=BF16) * 0.25
        idx_b = torch.randint(0, Sk, (B, Sq, K), device="cuda", dtype=torch.int32)
        out_b, lse_b, _, _, o_lo_b = sparse_mla_fwd(
            qv_b, v_b, idx_b, q_rope=q_b, k_rope=k_b, softmax_scale=scale, bwd_recompute_p=True, save_o_lo=True
        )
        monkeypatch.setattr(bwd_mod, "DEFAULT_DS_BUDGET_BYTES", budget_tokens * H_g * K * 2)
        s = torch.cuda.Stream()
        s.wait_stream(torch.cuda.current_stream())
        with torch.cuda.stream(s):
            ref = sparse_mla_bwd(
                dout_b,
                out_b,
                qv_b,
                v_b,
                lse_b,
                idx_b,
                q=q_b,
                k=k_b,
                o_lo=o_lo_b,
                softmax_scale=scale,
                deterministic=True,
            )
        torch.cuda.current_stream().wait_stream(s)
        g = torch.cuda.CUDAGraph()
        with torch.cuda.graph(g):
            cap = sparse_mla_bwd(
                dout_b,
                out_b,
                qv_b,
                v_b,
                lse_b,
                idx_b,
                q=q_b,
                k=k_b,
                o_lo=o_lo_b,
                softmax_scale=scale,
                deterministic=True,
            )
        g.replay()
        torch.cuda.synchronize()
        for a, b in zip(cap[:4], ref[:4], strict=True):
            assert torch.equal(a, b), f"CUDA Graph mismatch for {case_name}"


@requires_blackwell
@pytest.mark.parametrize("mode", ["token", "batch_tail", "varlen"])
def test_auto_ds_chunking_partial_topk_int64(monkeypatch, mode):
    """Auto dS chunking handles K=129 (padded_k=256 != top_k) with strided int64 indices and saved P."""
    import importlib

    bwd_mod = importlib.import_module("attn_gym.sparse.gather_attn.impl.warpdrive_mla_bwd")
    torch.manual_seed(777)
    H, K, padded_k, D = 64, 129, 256, 64
    scale = (D + DV) ** -0.5
    if mode == "token":
        B, Sq, Sk = 1, 24, 40
        qv = torch.randn(B, Sq, H, DV, device="cuda", dtype=BF16) * 0.25
        v = torch.randn(B, Sk, 1, DV, device="cuda", dtype=BF16) * 0.25
        q = torch.randn(B, Sq, H, D, device="cuda", dtype=BF16) * 0.25
        k = torch.randn(B, Sk, 1, D, device="cuda", dtype=BF16) * 0.25
        dout = torch.randn(B, Sq, H, DV, device="cuda", dtype=BF16) * 0.25
        idx = torch.randint(-1, Sk + 2, (B, Sq, K + 3), device="cuda", dtype=torch.int64)[..., :K]
        cu_q = cu_k = None
        budget = 8 * H * padded_k * 2
    elif mode == "batch_tail":
        B, Sq, Sk = 3, 6, 40
        qv = torch.randn(B, Sq, H, DV, device="cuda", dtype=BF16) * 0.25
        v = torch.randn(B, Sk, 1, DV, device="cuda", dtype=BF16) * 0.25
        q = torch.randn(B, Sq, H, D, device="cuda", dtype=BF16) * 0.25
        k = torch.randn(B, Sk, 1, D, device="cuda", dtype=BF16) * 0.25
        dout = torch.randn(B, Sq, H, DV, device="cuda", dtype=BF16) * 0.25
        idx = torch.randint(-1, Sk + 2, (Sq, B, K), device="cuda", dtype=torch.int64).transpose(0, 1)
        cu_q = cu_k = None
        budget = 12 * H * padded_k * 2
    else:
        cu_q = torch.tensor([0, 9, 21], device="cuda", dtype=torch.int32)
        cu_k = torch.tensor([0, 17, 40], device="cuda", dtype=torch.int32)
        total_q, total_k = 21, 40
        qv = torch.randn(total_q, H, DV, device="cuda", dtype=BF16) * 0.25
        v = torch.randn(total_k, 1, DV, device="cuda", dtype=BF16) * 0.25
        q = torch.randn(total_q, H, D, device="cuda", dtype=BF16) * 0.25
        k = torch.randn(total_k, 1, D, device="cuda", dtype=BF16) * 0.25
        dout = torch.randn(total_q, H, DV, device="cuda", dtype=BF16) * 0.25
        idx = torch.randint(-1, 20, (total_q, K + 3), device="cuda", dtype=torch.int64)[:, :K]
        budget = 8 * H * padded_k * 2
    assert not idx.is_contiguous() and idx.stride(-1) == 1
    idx[..., 0] = (1 << 32) + 1
    out, lse, p_buf, rm, o_lo = sparse_mla_fwd(
        qv,
        v,
        idx,
        q_rope=q,
        k_rope=k,
        cu_seqlens_q=cu_q,
        cu_seqlens_k=cu_k,
        softmax_scale=scale,
        bwd_recompute_p=False,
        save_o_lo=True,
    )
    assert p_buf.shape[-1] == padded_k
    kw = {
        "q": q,
        "k": k,
        "p": p_buf,
        "row_max": rm,
        "o_lo": o_lo,
        "cu_seqlens_q": cu_q,
        "cu_seqlens_k": cu_k,
        "softmax_scale": scale,
        "recompute_p": False,
        "deterministic": True,
    }
    ref = sparse_mla_bwd(dout, out, qv, v, lse, idx, **kw)
    seen_ds: list[tuple[int, ...]] = []
    orig_main = bwd_mod.compile_main_bwd

    def _spy(op):
        fn = orig_main(op)

        def _w(*args, **kwargs):
            seen_ds.append(tuple(args[5].shape))
            return fn(*args, **kwargs)

        return _w

    monkeypatch.setattr(bwd_mod, "DEFAULT_DS_BUDGET_BYTES", budget)
    monkeypatch.setattr(bwd_mod, "compile_main_bwd", _spy)
    got = sparse_mla_bwd(dout, out, qv, v, lse, idx, **kw)
    got2 = sparse_mla_bwd(dout, out, qv, v, lse, idx, **kw)
    assert len(seen_ds) >= 4 and all(shape[-1] == padded_k for shape in seen_ds), seen_ds
    for g, g2, r in zip(got, got2, ref, strict=True):
        if r is None:
            assert g is None and g2 is None
        else:
            torch.testing.assert_close(g, g2, atol=0, rtol=0)
            torch.testing.assert_close(g, r, atol=1e-5, rtol=1e-4)
