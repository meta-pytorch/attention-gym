"""Numerical, tape, and dynamic-shape contracts of native sparse MLA forward."""

import inspect
import math
import re

import pytest
import torch

cutlass = pytest.importorskip("cutlass")

from attn_gym.sparse.gather_attn.impl import warpdrive_mla_fwd_1cta
from attn_gym.sparse.gather_attn.impl.warpdrive_mla_fwd import (
    SparseMlaFwdKernel,
    _sparse_mla_fwd_2cta,
    _supports_ldred_rowmax,
    compile_sparse_mla_fwd,
    sparse_mla_fwd,
)
from attn_gym.sparse.gather_attn.impl.warpdrive_mla_fwd_1cta import (
    SparseMlaFwd1CtaKernel,
    compile_sparse_mla_fwd_1cta,
    sparse_mla_fwd_1cta,
)
from attn_gym.sparse.gather_attn.impl.warpdrive_mla_fwd_gather4 import (
    GATHER4_AVAILABLE,
    SparseMlaFwdGather4Kernel,
    compile_sparse_mla_fwd_gather4,
    sparse_mla_fwd_gather4,
    supports_gather4_mla_fwd,
)
from attn_gym.testing.compile_cache import forbid_canonical_keys
from attn_gym.testing.kda import assert_relative_rms_within, cumulative_sequence_offsets
from attn_gym.testing.warpdrive import SM100_PTX_ARCHS, compile_and_check_ptx
from attn_gym.warpdrive.cache.target import detect_cuda_compile_target

pytestmark = pytest.mark.usefixtures("requires_blackwell")
BF16 = torch.bfloat16


def _operands(b: int, s: int, h: int, rope: bool) -> tuple[torch.Tensor, torch.Tensor | None]:
    # Dyadic inputs give exact FP32 dot products. Splitting storage also exercises non-compact
    # head/sequence strides and, for the RoPE suffix, a nonzero data-pointer offset.
    data = torch.randint(-16, 17, (b, h, s, 576 if rope else 520), device="cuda").to(BF16) * 0.125
    data = data.transpose(1, 2)
    return data[..., :512], data[..., 512:] if rope else None


def _indices(sq: int, sk: int, top_k: int) -> torch.Tensor:
    idx = torch.randint(max(1, sk - 1), (sq, top_k), device="cuda", dtype=torch.int32)
    idx[:, ::4] = -1
    idx[:, 1::4] = sk
    idx[:, 2::29] = sk + 1000
    if sq > 2:
        idx[1] = -1
    return idx


def _assert_doc(q, kv, idx, qr, kr, sink, causal, scale, result, *, bwd_stats=None):
    """Check one document against FP64 softmax over gathered keys plus a zero-valued sink."""
    out, lse, p, row_max, o_lo = result
    s, h = q.shape[:2]
    sk, top_k = len(kv), idx.shape[-1]
    assert out.shape == q.shape and out.dtype == BF16
    assert lse.shape == (s, h) and lse.dtype == torch.float32
    valid = (idx >= 0) & (idx < sk)
    if causal:
        valid &= idx <= torch.arange(s, device="cuda")[:, None] + sk - s

    # A zero-valued dummy row avoids dereferencing OOB indices and 0*NaN in the oracle itself.
    def gather(t):
        padded = torch.cat([t.squeeze(1), t.new_zeros((1, t.shape[-1]))])
        return padded[torch.where(valid, idx, sk)].double()

    values = gather(kv)
    scores = q.double() @ values.mT
    if qr is not None:
        scores += qr.double() @ gather(kr).mT
    scores.masked_fill_(~valid[:, None], -torch.inf)
    logits = scores * scale
    if sink is not None:
        logits = torch.cat([logits, sink.double()[None, :, None].expand(s, h, 1)], dim=-1)
    ref_lse = logits.logsumexp(-1)
    torch.testing.assert_close(lse.double(), ref_lse, atol=2e-6, rtol=1e-6)
    log_norm = ref_lse.masked_fill(ref_lse.isneginf(), 0)
    if bwd_stats is not None:
        raw_max = scores.amax(-1)
        torch.testing.assert_close(bwd_stats[0].double(), raw_max, atol=0, rtol=0)
        inv_sum = (raw_max * scale - log_norm).exp()
        torch.testing.assert_close(bwd_stats[1].double(), inv_sum, atol=0, rtol=2e-6)
    probs = (scores * scale - log_norm[..., None]).exp()
    ref = probs @ values
    # PV rounds P to BF16 before the FP32 reduction, then rounds O once. Bound both errors
    # pointwise, using sum(P*abs(V)) rather than abs(sum(P*V)) at cancellation points.
    u = torch.finfo(BF16).eps / 2
    abs_pv = probs @ values.abs()
    budget = (u + 3e-5) * abs_pv + u * ref.abs()
    torch.testing.assert_close(
        (out.double() - ref).abs().sub(budget).clamp_min(0), torch.zeros_like(ref), atol=0, rtol=0
    )
    if out.numel():
        assert_relative_rms_within(out, ref, "sparse_mla_fwd.out", max_eps=2.0, source_dtype=BF16)

    if o_lo is not None:
        assert o_lo.shape == q.shape and o_lo.dtype == BF16 and o_lo.isfinite().all()
    if p is None:
        assert row_max is None
        return
    padded_k = ((top_k + 127) // 128) * 128
    assert p.shape == (s, h, padded_k) and p.dtype == BF16
    assert row_max.shape == (s, padded_k // 128, h) and row_max.dtype == torch.float32
    padded_scores = (
        scores
        if padded_k == top_k
        else torch.cat([scores, scores.new_full((s, h, padded_k - top_k), -torch.inf)], dim=-1)
    )
    groups = padded_scores.unflatten(-1, (-1, 128))
    # Blocks are visited in descending order. The tape stores the *unscaled running maximum*,
    # not a block-local max, and uses a safe zero before the first valid key.
    running = groups.amax(-1).flip([-1]).cummax(-1).values.flip([-1])
    safe = running.masked_fill(running.isneginf(), 0)
    torch.testing.assert_close(row_max.double(), safe.transpose(1, 2), atol=0, rtol=0)
    ref_p = ((groups - safe[..., None]) * scale).exp().flatten(-2).to(BF16)
    torch.testing.assert_close(p, ref_p, atol=0, rtol=torch.finfo(BF16).eps)
    # Reconstruct the pre-rounding PV with the *actual* BF16 weights the backward pass saves.
    # Only FP32 accumulation/normalization and the final residual rounding may differ.
    weights = p.double().unflatten(-1, (-1, 128)) * (safe * scale - log_norm[..., None]).exp()[..., None]
    pre_round = weights.flatten(-2)[..., :top_k] @ values
    err = (out.double() + o_lo.double() - pre_round).abs()
    budget = 3e-5 * abs_pv + u**2 * pre_round.abs()
    torch.testing.assert_close((err - budget).clamp_min(0), torch.zeros_like(ref), atol=0, rtol=0)


def _build_varlen_case(qlens, klens, h: int, top_k: int, rope: bool):
    q, qr = _operands(1, sum(qlens), h, rope)
    kv, kr = _operands(1, sum(klens), 1, rope)
    idx = torch.cat([_indices(sq, sk, top_k) for sq, sk in zip(qlens, klens, strict=True)])
    cu_q = cumulative_sequence_offsets(qlens, device="cuda")
    cu_k = cumulative_sequence_offsets(klens, device="cuda")
    return q[0], kv[0], idx, (qr[0] if rope else None), (kr[0] if rope else None), cu_q, cu_k


def _assert_varlen_docs(qlens, klens, q, kv, idx, qr, kr, sink, causal, scale, outputs, *, bwd_stats=None):
    oq = ok = 0
    for sq, sk in zip(qlens, klens, strict=True):
        qs, ks = slice(oq, oq + sq), slice(ok, ok + sk)
        if sq:
            _assert_doc(
                q[qs],
                kv[ks],
                idx[qs],
                qr[qs] if qr is not None else None,
                kr[ks] if kr is not None else None,
                sink,
                causal,
                scale,
                [t[qs] if t is not None else None for t in outputs],
                bwd_stats=[t[qs] for t in bwd_stats] if bwd_stats is not None else None,
            )
        oq += sq
        ok += sk


def _assert_checked_op(op, *, expected_tma, allowed_aliases, allowed_fences, alias_ok):
    checks = op.checks()
    assert checks.liveness in ("verified", "unverified"), op.describe()
    assert {name: c.tma for name, c in checks.channels.items() if c.tma} == expected_tma, checks
    assert set(checks.aliases) <= allowed_aliases and all(v in alias_ok for v in checks.aliases.values()), checks
    assert set(checks.fences) <= allowed_fences and all(
        v in ("covered", "verified", "unverified") for v in checks.fences.values()
    ), checks


@pytest.mark.parametrize("checked", [False, True])
@pytest.mark.parametrize(
    "h,rope,top_k,causal,sink_dtype,tape",
    [
        (1, False, 128, False, None, True),
        (24, True, 256, True, BF16, False),
        (64, False, 384, False, torch.float32, False),
        (65, False, 384, True, torch.float32, False),
        (65, True, 512, True, None, True),
        (96, False, 2048, True, torch.float32, True),
        (128, True, 2048, False, BF16, True),
        (128, True, 128, False, None, False),
    ],
)
def test_batched(h, rope, top_k, causal, sink_dtype, tape, checked, monkeypatch):
    b, sq, sk = 2, 5, 67
    q, qr = _operands(b, sq, h, rope)
    kv, kr = _operands(b, sk, 1, rope)
    idx = torch.stack([_indices(sq, sk, top_k) for _ in range(b)])
    kv[:, -1] = torch.nan  # Poison next to valid data must not affect any output.
    sink = torch.linspace(-12, 12, h, device="cuda").to(sink_dtype) if sink_dtype else None
    dispatched_1cta = []
    orig_1cta = warpdrive_mla_fwd_1cta.sparse_mla_fwd_1cta
    monkeypatch.setattr(
        warpdrive_mla_fwd_1cta,
        "sparse_mla_fwd_1cta",
        lambda *a, **kw: (dispatched_1cta.append(True), orig_1cta(*a, **kw))[1],
    )
    outputs = sparse_mla_fwd(
        q,
        kv,
        idx,
        q_rope=qr,
        k_rope=kr,
        causal=causal,
        attention_sink=sink,
        return_p=tape,
        bwd_recompute_p=not tape,
        checked=checked,
    )
    assert bool(dispatched_1cta) == (h <= 64)
    assert [(t is not None) for t in outputs[2:]] == [tape] * 3
    for i in range(b):
        _assert_doc(
            q[i],
            kv[i],
            idx[i],
            qr[i] if rope else None,
            kr[i] if rope else None,
            sink,
            causal,
            (576 if rope else 512) ** -0.5,
            [t[i] if t is not None else None for t in outputs],
        )
    if checked:
        dtype = {None: None, BF16: cutlass.BFloat16, torch.float32: cutlass.Float32}[sink_dtype]
        if h <= 64:
            extra = {"delayed_rescale": True} if not tape else {}
            op = SparseMlaFwd1CtaKernel.get_or_build(
                h, rope, causal, False, tape, tape, dtype, index_dtype=cutlass.Int32, checked=True, **extra
            )
            aliases = {("Vd", "V"), ("Vt", "V"), ("Vt", "Vd")} | ({("Kd", "K")} if rope else set())
            _assert_checked_op(
                op,
                expected_tma={},
                allowed_aliases=aliases,
                allowed_fences={("kv", "commit_fence"), ("s", "release_fence"), ("o", "release_fence")}
                | ({("k", "commit_fence")} if rope else set()),
                alias_ok=("verified", "unverified", "no hazard found"),
            )
        elif GATHER4_AVAILABLE:
            op = SparseMlaFwdGather4Kernel.get_or_build(
                h, rope, causal, False, tape, tape, dtype, store_bwd_stats=False, delayed_rescale=not tape, checked=True
            )
            checks = op.checks()
            assert checks.liveness == "unverified", op.describe()  # CTA pairs are not modeled.
            expected = {"qv": "verified", "kv": "opted out"}
            if rope:
                expected["qr"] = "verified"
            assert {name: c.tma for name, c in checks.channels.items() if c.tma} == expected, checks
            aliases = {("Vt", "V"): "unverified"}
            if op.tma_output:
                aliases[("O_write", "Qv")] = "unverified"
            assert checks.aliases == aliases
            fences = {("s", "release_fence"): "covered", ("o", "release_fence"): "covered"}
            if not tape:
                fences[("po", "commit_fence")] = "covered"
            assert checks.fences == fences
        else:
            use_ldred = _supports_ldred_rowmax(detect_cuda_compile_target(q.device.index))
            op = SparseMlaFwdKernel.get_or_build(
                h, rope, causal, False, tape, tape, dtype, use_ldred_rowmax=use_ldred, checked=True
            )
            fences = {("v", "commit_fence"), ("s", "release_fence"), ("o", "release_fence")} | (
                {("k", "commit_fence")} if rope else set()
            )
            _assert_checked_op(
                op,
                expected_tma={"qv": "verified", "q": "verified"} if rope else {"qv": "verified"},
                allowed_aliases={("Vt", "V")},
                allowed_fences=fences,
                alias_ok=("verified", "unverified"),
            )


@pytest.mark.parametrize("rope,checked", [(False, False), (False, True), (True, False), (True, True)])
def test_varlen_local_indices_and_empty_documents(rope, checked):
    h, top_k = (24 if rope else 65), 384
    qlens, klens = [0, 2, 0, 5, 1, 3, 0], [5, 4, 0, 3, 0, 7, 2]
    q, kv, idx, qr, kr, cu_q, cu_k = _build_varlen_case(qlens, klens, h, top_k, rope)
    # With Sk < Sq, bottom-right causal masking produces leading all-masked query rows.
    sink = torch.linspace(-20, 20, h, device="cuda") if rope else None
    outputs = sparse_mla_fwd(
        q,
        kv,
        idx,
        q_rope=qr,
        k_rope=kr,
        softmax_scale=0.03125,
        cu_seqlens_q=cu_q,
        cu_seqlens_k=cu_k,
        causal=True,
        attention_sink=sink,
        bwd_recompute_p=False,
        checked=checked,
    )
    assert all(t is not None for t in outputs)
    _assert_varlen_docs(qlens, klens, q, kv, idx, qr, kr, sink, True, 0.03125, outputs)


@pytest.mark.parametrize("checked", [False, True])
def test_exact_training_tape(checked):
    h, top_k = 65, 384
    q = torch.zeros(1, 2, h, 512, device="cuda", dtype=BF16)
    q[:, :, ::2, 0] = 1
    v = torch.ones(1, 3, 1, 512, device="cuda", dtype=BF16)
    v[0, :, 0, 0] = torch.tensor([0, 1, 2], device="cuda", dtype=BF16)
    v[0, 1, 0, 1::2] += 1 / 128
    idx = torch.full((1, 2, top_k), -1, device="cuda", dtype=torch.int32)
    idx[0, 0, [0, 71, 137, 383]] = torch.tensor([2, 0, 0, 1], dtype=torch.int32, device="cuda")
    out, lse, p, row_max, o_lo = sparse_mla_fwd(q, v, idx, return_p=True, softmax_scale=math.log(2), checked=checked)
    # Even heads have weights [4,1,1,2]/8 and odd heads [1,1,1,1]/4.
    expected_max = torch.zeros_like(row_max)
    expected_max[0, 0, :, ::2] = torch.tensor([2, 1, 1], device="cuda")[:, None]
    expected_p = torch.zeros_like(p)
    expected_p[0, 0, :, [0, 71, 137, 383]] = 1
    expected_p[0, 0, ::2, 71] = 0.25
    expected_p[0, 0, ::2, 137] = 0.5
    exact = torch.zeros_like(out, dtype=torch.float32)
    exact[0, 0] = 1
    exact[0, 0, ::2, 0] = 1.25
    exact[0, 0, 1::2, 0] = 0.75
    exact[0, 0, :, 1::2] += 1 / 512
    for actual, expected in [
        (row_max, expected_max),
        (p, expected_p),
        (out, exact.to(BF16)),
        (o_lo, (exact - exact.to(BF16)).to(BF16)),
    ]:
        torch.testing.assert_close(actual, expected, atol=0, rtol=0)
    assert lse[0, 1].isneginf().all()


@pytest.mark.parametrize("tape", [False, True])
@pytest.mark.parametrize("value", [1000, 16000, 30000])
def test_identical_large_logits_give_unit_probabilities(value, tape):
    # Every logit equals the maximum, so each probability is exactly exp(0). At 16000 a
    # score is 512 * 16000**2 ~ 1.3e11, whose FP32 product with the scale rounds by ~2**9.
    q = torch.full((1, 1, 1, 512), value, device="cuda", dtype=BF16)
    idx = torch.zeros((1, 1, 128), device="cuda", dtype=torch.int32)
    out, lse, p, row_max, o_lo = sparse_mla_fwd(q, q.clone(), idx, return_p=tape)
    score = 512 * q[0, 0, 0, 0].double() ** 2
    torch.testing.assert_close(out, q, atol=0, rtol=0)
    torch.testing.assert_close(lse.double(), (score * 512**-0.5 + math.log(128)).expand_as(lse), atol=0, rtol=1e-6)
    if tape:
        torch.testing.assert_close(p, torch.ones_like(p), atol=0, rtol=0)
        torch.testing.assert_close(row_max.double(), score.expand_as(row_max), atol=0, rtol=0)
        torch.testing.assert_close(o_lo, torch.zeros_like(o_lo), atol=0, rtol=0)


@pytest.mark.parametrize("causal,with_sink", [(False, False), (True, False), (True, True)])
def test_packed_capacity_past_last_document_is_empty(causal, with_sink):
    h = 24
    q, _ = _operands(1, 2, h, False)
    kv, _ = _operands(1, 128, 1, False)
    idx = torch.arange(128, device="cuda", dtype=torch.int32).expand(2, -1).contiguous()
    cu_q = torch.tensor([0, 1], device="cuda", dtype=torch.int32)
    # The word after cu_k is poison: reading cu_k[2] would give the padding token 2**30 keys.
    cu_k = torch.tensor([0, 128, 2**30], device="cuda", dtype=torch.int32)[:2]
    sink = torch.linspace(-3, 3, h, device="cuda") if with_sink else None
    outputs = sparse_mla_fwd(
        q[0], kv[0], idx, cu_seqlens_q=cu_q, cu_seqlens_k=cu_k, causal=causal, attention_sink=sink, return_p=True
    )
    _assert_doc(q[0, :1], kv[0], idx[:1], None, None, sink, causal, 512**-0.5, [t[:1] for t in outputs])
    out, lse, p, row_max, o_lo = (t[1] for t in outputs)
    for t in (out, p, row_max, o_lo):
        torch.testing.assert_close(t, torch.zeros_like(t), atol=0, rtol=0)
    expected_lse = sink if with_sink else torch.full_like(lse, -math.inf)
    torch.testing.assert_close(lse, expected_lse, atol=2e-6, rtol=1e-6)


def test_cuda_compile_target_respects_arch_override(monkeypatch):
    device = torch.cuda.current_device()
    physical = torch.cuda.get_device_capability(device)
    for arch, capability, ldred in (
        ("sm_100a", (10, 0), False),
        ("sm_103a", (10, 3), True),
        ("sm_107a", (10, 7), True),
    ):
        monkeypatch.setenv("CUTE_DSL_ARCH", arch)
        target = detect_cuda_compile_target(device)
        assert target.capability == physical
        assert target.effective_capability == capability
        assert _supports_ldred_rowmax(target) is ldred
    monkeypatch.delenv("CUTE_DSL_ARCH")
    assert detect_cuda_compile_target(device).effective_capability == physical


@pytest.mark.skipif(torch.cuda.device_count() < 2, reason="requires two CUDA devices")
def test_launches_on_operand_device(monkeypatch):
    current = torch.cuda.current_device()
    other = (current + 1) % torch.cuda.device_count()
    torch.zeros(1, device=current)  # Initialize the ambient GPU's context as well.
    with torch.cuda.device(other):
        q, qr = _operands(1, 3, 24, True)
        kv, kr = _operands(1, 67, 1, True)
        idx = _indices(3, 67, 256)[None]
        expected = sparse_mla_fwd(q, kv, idx, q_rope=qr, k_rope=kr, causal=True)
        torch.cuda.synchronize()
    actual = sparse_mla_fwd(q, kv, idx, q_rope=qr, k_rope=kr, causal=True)
    assert torch.cuda.current_device() == current
    torch.cuda.synchronize(other)
    for tensor, ref in zip(actual[:2], expected[:2], strict=True):
        torch.testing.assert_close(tensor, ref, atol=0, rtol=0)

    def fail_launch(*args):
        assert torch.cuda.current_device() == other
        raise RuntimeError("simulated launch failure")

    monkeypatch.setattr(warpdrive_mla_fwd_1cta, "compile_sparse_mla_fwd_1cta", lambda op: fail_launch)
    with pytest.raises(RuntimeError, match="simulated launch failure"):
        sparse_mla_fwd(q, kv, idx, q_rope=qr, k_rope=kr, causal=True)
    assert torch.cuda.current_device() == current


@pytest.mark.parametrize("sq,sk", [(0, 17), (3, 0)])
@pytest.mark.parametrize("with_sink", [False, True])
def test_empty_inputs(sq, sk, with_sink):
    q, _ = _operands(2, sq, 24, False)
    kv, _ = _operands(2, sk, 1, False)
    idx = torch.stack([_indices(sq, sk, 128) for _ in range(2)])
    sink = torch.arange(24, device="cuda", dtype=torch.float32) if with_sink else None
    outputs = sparse_mla_fwd(q, kv, idx, attention_sink=sink, return_p=True)
    assert all(t is not None for t in outputs)
    for i in range(2):
        _assert_doc(q[i], kv[i], idx[i], None, None, sink, False, 512**-0.5, [t[i] for t in outputs])


def test_recomputed_probabilities_save_only_output_residual():
    q = torch.zeros(1, 1, 1, 512, device="cuda", dtype=BF16, requires_grad=True)
    kv = torch.ones(1, 2, 1, 512, device="cuda", dtype=BF16)
    kv[:, 1] += 1 / 128
    idx = torch.zeros(1, 1, 128, dtype=torch.int32, device="cuda")
    idx[..., :32] = 1
    out, _, p, row_max, o_lo = sparse_mla_fwd(q, kv, idx)
    assert p is None and row_max is None
    torch.testing.assert_close(out, torch.ones_like(q), atol=0, rtol=0)
    torch.testing.assert_close(o_lo, torch.full_like(q, 1 / 512), atol=0, rtol=0)


@pytest.mark.parametrize(
    "mode,expect_dual_gemm",
    [
        ("residual", False),
        ("stats_only", False),
        ("implicit_grad", False),
        ("return_p", False),
        ("saved_p", True),
    ],
)
@pytest.mark.parametrize("h,channels", [(1, (0, 64, 128)), (65, (0, 256, 320))])
def test_dispatch_and_cross_half_cancellation(mode, expect_dual_gemm, h, channels, monkeypatch):
    """Recompute-P training routes to sequential 2-CTA for cancellation; saved-P routes to 1-CTA/gather4."""
    from attn_gym.sparse.gather_attn.impl import warpdrive_mla_fwd_gather4

    dispatched = []
    orig_1cta = warpdrive_mla_fwd_1cta.sparse_mla_fwd_1cta
    orig_g4 = warpdrive_mla_fwd_gather4.sparse_mla_fwd_gather4
    monkeypatch.setattr(
        warpdrive_mla_fwd_1cta,
        "sparse_mla_fwd_1cta",
        lambda *a, **kw: (dispatched.append("1cta"), orig_1cta(*a, **kw))[1],
    )
    monkeypatch.setattr(
        warpdrive_mla_fwd_gather4,
        "sparse_mla_fwd_gather4",
        lambda *a, **kw: (dispatched.append("gather4"), orig_g4(*a, **kw))[1],
    )
    q = torch.zeros((1, 1, h, 512), device="cuda", dtype=BF16)
    kv = torch.zeros((1, 2, 1, 512), device="cuda", dtype=BF16)
    a, b, c = channels
    q[..., a], q[..., b], q[..., c] = 32768, 32768, 1
    kv[:, 0, :, a], kv[:, 0, :, b], kv[:, 0, :, c] = 32768, -32768, 1
    idx = torch.full((1, 1, 128), -1, device="cuda", dtype=torch.int32)
    idx[..., 0], idx[..., 1] = 0, 1
    stats = {}
    fwd_kwargs = {"softmax_scale": 1.0}
    if mode == "residual":
        fwd_kwargs["save_o_lo"] = True
    elif mode == "stats_only":
        fwd_kwargs["save_o_lo"] = False
        stats = {name: q.new_empty(q.shape[:-1], dtype=torch.float32) for name in ("bwd_max", "bwd_inv_sum")}
    elif mode == "implicit_grad":
        q.requires_grad_(True)
    elif mode == "return_p":
        fwd_kwargs["return_p"] = True
    else:
        fwd_kwargs["bwd_recompute_p"] = False
    out, lse, _, _, _ = sparse_mla_fwd(q, kv, idx, **fwd_kwargs, **stats)
    expected_path = (["1cta"] if h <= 64 else (["gather4"] if GATHER4_AVAILABLE else [])) if expect_dual_gemm else []
    assert dispatched == expected_path
    if not expect_dual_gemm:
        values = kv[0, :, 0].double()
        scores = values @ q[0, 0, -1].double()
        probs = scores.softmax(0)
        torch.testing.assert_close(lse.double(), scores.logsumexp(0).expand_as(lse), atol=2e-6, rtol=1e-6)
        torch.testing.assert_close(out, (probs @ values).to(BF16).expand_as(out), atol=0, rtol=0)
        if stats:
            torch.testing.assert_close(stats["bwd_max"].double(), scores.max().expand_as(lse), atol=0, rtol=0)
            expected_inv = 1.0 / (scores - scores.max()).exp().sum()
            torch.testing.assert_close(stats["bwd_inv_sum"].double(), expected_inv.expand_as(lse), atol=2e-6, rtol=1e-6)


@pytest.mark.skipif(not GATHER4_AVAILABLE, reason="gather4 requires CuTeDSL 4.8+")
@pytest.mark.parametrize("packed", [False, True])
def test_gather4_requires_int32_coordinates(packed):
    prefix = () if packed else (1,)
    idx = torch.empty((*prefix, 1, 128), dtype=torch.int32, device="cuda")
    kv = torch.empty((*prefix, 2**31, 1, 512), dtype=BF16, device="meta")
    assert not supports_gather4_mla_fwd(kv, None, idx, varlen=packed)
    kv = kv[..., :-1, :, :]
    assert supports_gather4_mla_fwd(kv, None, idx, varlen=packed)
    assert supports_gather4_mla_fwd(kv, None, idx.long(), varlen=packed)
    assert not supports_gather4_mla_fwd(kv, None, idx[..., ::2], varlen=packed)


@pytest.mark.skipif(not GATHER4_AVAILABLE, reason="gather4 requires CuTeDSL 4.8+")
@pytest.mark.parametrize("layout", ["latent_pitch", "rope_pitch"])
def test_gather4_falls_back_to_sequential_pair(layout):
    b, sq, sk, h = 2, 3, 17, 65
    q, qr = _operands(b, sq, h, True)
    kv, kr = _operands(b, sk, 1, True)
    idx = torch.stack([_indices(sq, sk, 128) for _ in range(b)])
    assert supports_gather4_mla_fwd(kv, kr, idx, varlen=False)
    if layout == "latent_pitch":
        kv = _operands(b, sk + 1, 1, False)[0][:, :sk]
    else:
        kr = _operands(b, sk + 1, 1, True)[1][:, :sk]
    assert not supports_gather4_mla_fwd(kv, kr, idx, varlen=False)
    compile_sparse_mla_fwd.cache_clear()
    result = sparse_mla_fwd(q, kv, idx, q_rope=qr, k_rope=kr, bwd_recompute_p=False)
    assert compile_sparse_mla_fwd.cache_info().currsize == 1
    for i in range(b):
        _assert_doc(q[i], kv[i], idx[i], qr[i], kr[i], None, False, 576**-0.5, [t[i] for t in result])


@pytest.mark.parametrize("launcher", [sparse_mla_fwd_1cta, _sparse_mla_fwd_2cta], ids=["1cta", "2cta"])
@pytest.mark.parametrize("with_sink", [False, True])
def test_bwd_stats_oracle(launcher, with_sink):
    """Preallocated bwd_max and bwd_inv_sum match exact unscaled max and post-sink inverse sum."""
    h = 4
    q, _ = _operands(1, 3, h, False)
    kv, _ = _operands(1, 16, 1, False)
    idx = _indices(3, 16, 128)[None]
    idx[0, 1] = -1  # All-masked row.
    sink = torch.tensor([-2.5, 0.0, 4.0, float("inf")], device="cuda", dtype=torch.float32) if with_sink else None
    scale = 512**-0.5
    bwd_max = torch.empty((1, 3, h), device="cuda", dtype=torch.float32)
    bwd_inv_sum = torch.empty((1, 3, h), device="cuda", dtype=torch.float32)
    launcher(q, kv, idx, softmax_scale=scale, attention_sink=sink, bwd_max=bwd_max, bwd_inv_sum=bwd_inv_sum)
    valid = (idx[0] >= 0) & (idx[0] < 16)
    padded = torch.cat([kv[0].squeeze(1), kv.new_zeros((1, 512))])
    scores = (q[0].double() @ padded[torch.where(valid, idx[0], 16)].double().mT).masked_fill(
        ~valid[:, None], -torch.inf
    )
    ref_max = scores.amax(-1)
    has_keys = valid.any(-1)[:, None]
    safe_max = ref_max.masked_fill(~has_keys, 0.0)
    denom = ((scores - safe_max[..., None]) * scale).exp().sum(-1)
    if with_sink:
        sink_d = sink.double()[None, :].expand_as(ref_max)
        inf_sink = sink_d.isposinf()
        denom = torch.where(inf_sink, torch.ones_like(denom), denom + ((sink_d - safe_max * scale).exp()))
        ref_inv = torch.where(has_keys & ~inf_sink, 1.0 / denom, torch.zeros_like(denom))
    else:
        ref_inv = torch.where(has_keys, 1.0 / denom, torch.zeros_like(denom))
    torch.testing.assert_close(bwd_max[0].double(), ref_max, atol=0, rtol=0)
    torch.testing.assert_close(bwd_inv_sum[0].double(), ref_inv, atol=2e-6, rtol=1e-6)


@pytest.mark.skipif(not GATHER4_AVAILABLE, reason="gather4 requires CuTeDSL 4.8+")
@pytest.mark.parametrize("layout", ["index_offset", "index_pitch", "int64_partial", "causal_partial"])
def test_gather4_handles_unaligned_and_int64_indices(layout):
    b, sq, sk, h = 2, 3, 17, 65
    q, qr = _operands(b, sq, h, True)
    kv, kr = _operands(b, sk, 1, True)
    idx = torch.stack([_indices(sq, sk, 128) for _ in range(b)])
    causal = False
    if layout == "index_offset":
        idx = idx.new_empty(idx.numel() + 1)[1:].view_as(idx).copy_(idx)
    elif layout == "index_pitch":
        idx = idx.new_empty((b, sq, 129))[..., :128].copy_(idx)
    elif layout == "int64_partial":
        idx = idx[..., :65].long()
        idx[..., 0] = (1 << 32) + 1  # int64 OOB must not wrap into valid int32
    else:
        idx = torch.stack([_indices(sq, sk, 256) for _ in range(b)])[..., :129].long()
        idx[:, 0, 64:] = -1  # all-negative second group triggers _prefix_blocks trim & _clear_skipped_groups
        idx[:, 1, 64:128] = -1
        idx[:, 1, 128] = 0  # isolated valid key at slot 128 keeps second group live
        causal = True
    assert supports_gather4_mla_fwd(kv, kr, idx, varlen=False)
    compile_sparse_mla_fwd_gather4.cache_clear()
    result = sparse_mla_fwd(q, kv, idx, q_rope=qr, k_rope=kr, causal=causal, bwd_recompute_p=False)
    assert compile_sparse_mla_fwd_gather4.cache_info().currsize == 1
    for i in range(b):
        _assert_doc(q[i], kv[i], idx[i], qr[i], kr[i], None, causal, 576**-0.5, [t[i] for t in result])


def test_bwd_stats_rejects_expanded_and_padded_aliasing():
    """Preallocated bwd_max/bwd_inv_sum reject internally overlapping rows and padded aliases."""
    h = 4
    q = torch.zeros((1, 2, h, 512), device="cuda", dtype=BF16)
    kv = torch.zeros((1, 2, 1, 512), device="cuda", dtype=BF16)
    idx = torch.zeros((1, 2, 128), device="cuda", dtype=torch.int32)
    good = torch.empty((1, 2, h), device="cuda", dtype=torch.float32)

    expanded = torch.empty((1, 1, h), device="cuda", dtype=torch.float32).expand(1, 2, h)
    with pytest.raises(ValueError, match="internally overlapping"):
        sparse_mla_fwd(q, kv, idx, bwd_max=expanded, bwd_inv_sum=good)
    with pytest.raises(ValueError, match="internally overlapping"):
        sparse_mla_fwd(q, kv, idx, bwd_max=good, bwd_inv_sum=expanded)

    backing = torch.empty((1, 2, 16), device="cuda", dtype=torch.float32)
    a = backing[..., :h]
    disjoint_cols = backing[..., 8 : 8 + h]
    sparse_mla_fwd(q, kv, idx, bwd_max=a, bwd_inv_sum=disjoint_cols)
    overlap_cols = backing[..., 2 : 2 + h]
    with pytest.raises(ValueError, match="must not overlap"):
        sparse_mla_fwd(q, kv, idx, bwd_max=a, bwd_inv_sum=overlap_cols)
    sink = backing[0, 1, :h]
    with pytest.raises(ValueError, match="must not overlap input"):
        sparse_mla_fwd(q, kv, idx, attention_sink=sink, bwd_max=a, bwd_inv_sum=good)


@pytest.mark.parametrize("which", ["bwd_max", "bwd_inv_sum"])
def test_bwd_stats_reuse_bumps_autograd_version(which):
    """Reusing caller-owned bwd_max/bwd_inv_sum increments autograd version so stale graphs raise."""
    q = torch.zeros((1, 1, 1, 512), device="cuda", dtype=BF16)
    kv = torch.zeros((1, 2, 1, 512), device="cuda", dtype=BF16)
    bwd_max = torch.empty((1, 1, 1), device="cuda", dtype=torch.float32)
    bwd_inv_sum = torch.empty((1, 1, 1), device="cuda", dtype=torch.float32)
    idx = torch.full((1, 1, 128), -1, device="cuda", dtype=torch.int32)
    idx[..., :2] = 0
    sparse_mla_fwd(q, kv, idx, bwd_max=bwd_max, bwd_inv_sum=bwd_inv_sum)
    x = torch.ones((1, 1, 1), device="cuda", requires_grad=True)
    tracked = bwd_max if which == "bwd_max" else bwd_inv_sum
    loss = (x * tracked).sum()
    idx[..., 1] = -1
    sparse_mla_fwd(q, kv, idx, bwd_max=bwd_max, bwd_inv_sum=bwd_inv_sum)
    with pytest.raises(RuntimeError, match="modified by an inplace operation"):
        loss.backward()


def test_sparse_mla_fwd_accepts_int64_indices_consistently():
    """sparse_mla_fwd accepts int64 indices consistently across eval (1-CTA) and training (2-CTA)."""
    q = torch.zeros((1, 1, 64, 512), device="cuda", dtype=BF16)
    kv = torch.zeros((1, 128, 1, 512), device="cuda", dtype=BF16)
    idx64 = torch.zeros((1, 1, 128), device="cuda", dtype=torch.int64)
    with torch.no_grad():
        out_eval, lse_eval, *_ = sparse_mla_fwd(q, kv, idx64)
    out_train, lse_train, *_ = sparse_mla_fwd(q.detach().requires_grad_(True), kv, idx64)
    torch.testing.assert_close(out_eval, out_train, atol=0, rtol=0)
    torch.testing.assert_close(lse_eval, lse_train, atol=0, rtol=0)


@pytest.mark.parametrize("bad_dtype_operand", ["q", "kv", "qr", "kr"])
def test_float16_is_rejected(bad_dtype_operand):
    q, qr = _operands(1, 1, 1, True)
    kv, kr = _operands(1, 2, 1, True)
    tensors = {"q": q, "kv": kv, "qr": qr, "kr": kr}
    tensors[bad_dtype_operand] = tensors[bad_dtype_operand].half()
    with pytest.raises(ValueError):
        sparse_mla_fwd(
            tensors["q"], tensors["kv"], _indices(1, 2, 128)[None], q_rope=tensors["qr"], k_rope=tensors["kr"]
        )


@pytest.mark.parametrize(
    "strides,offset",
    [
        pytest.param((1024, 512, 512, 1), 1, id="misaligned-base"),
        pytest.param((2048, 1024, 1024, 2), 0, id="nonunit-inner-stride"),
        pytest.param((1040, 513, 512, 1), 0, id="misaligned-row-stride"),
        pytest.param((1024, 512, 513, 1), 0, id="misaligned-singleton-stride"),
    ],
)
def test_rejects_invalid_tma_layout(strides, offset):
    q = torch.empty(2048, device="cuda", dtype=BF16).as_strided((1, 2, 1, 512), strides, offset)
    kv = q.new_empty(1, 0, 1, 512)
    idx = torch.empty((1, 2, 128), device="cuda", dtype=torch.int32)
    with pytest.raises(ValueError, match="contiguous and 16-byte aligned"):
        sparse_mla_fwd(q, kv, idx)


@pytest.mark.parametrize("h,top_k", [(0, 128), (129, 128), (64, 0)])
def test_rejects_out_of_domain_head_counts_and_gather_sizes(h, top_k):
    q, _ = _operands(1, 1, h, False)
    kv, _ = _operands(1, 1, 1, False)
    with pytest.raises(ValueError):
        sparse_mla_fwd(q, kv, _indices(1, 1, top_k)[None])


def test_gaussian_training_tape_matches_fa4():
    fa = pytest.importorskip("flash_attn.cute.interface")
    if "gather_bwd_recompute_p" not in inspect.signature(fa._flash_attn_fwd).parameters:
        pytest.skip("installed FA4 lacks the sparse MLA training tape API")
    h = 65
    q, qr = _operands(2, 5, h, True)
    kv, kr = _operands(2, 53, 1, True)
    for t in (q, qr, kv, kr):
        t.normal_()
    idx = torch.stack([_indices(5, 53, 384) for _ in range(2)])
    sink = torch.linspace(-7, 11, h, device="cuda")
    expected = fa._flash_attn_fwd(
        q=qr,
        k=kr,
        v=kv,
        qv=q.detach().requires_grad_(True),
        gather_kv_indices=idx,
        learnable_sink=sink,
        causal=True,
        return_lse=True,
        pack_gqa=True,
        gather_bwd_recompute_p=False,
    )
    if len(expected) < 5 or expected[4] is None:
        pytest.skip("installed FA4 lacks the sparse MLA output residual")
    # FA4 and the sequential pair use the same dot-product association. The
    # gather4 pair rounds each 256-feature partial separately before summing.
    out, lse, p, row_max, o_lo = _sparse_mla_fwd_2cta(
        q, kv, idx, q_rope=qr, k_rope=kr, causal=True, attention_sink=sink, return_p=True
    )
    ref_out, ref_lse, ref_p, ref_max, ref_lo = expected
    # FA4 folds the scaled maximum into an FMA bias, and this kernel centers before scaling,
    # so a probability may round to a neighbouring BF16 value. The maxima are the same bits.
    torch.testing.assert_close(row_max, ref_max, atol=0, rtol=0)
    torch.testing.assert_close(p, ref_p, atol=0, rtol=torch.finfo(BF16).eps)
    torch.testing.assert_close(lse, ref_lse, atol=2e-6, rtol=1e-6)
    torch.testing.assert_close(out.float() + o_lo.float(), ref_out.float() + ref_lo.float(), atol=2e-4, rtol=1e-5)


@pytest.mark.parametrize(
    "h,save,compile_fn",
    [
        (24, False, compile_sparse_mla_fwd_1cta),
        (65, False, compile_sparse_mla_fwd),
        (65, False, compile_sparse_mla_fwd_gather4),
        (65, True, compile_sparse_mla_fwd_gather4),
    ],
)
@pytest.mark.parametrize("packed", [False, True])
def test_one_compile_across_dynamic_shapes_and_pipeline_phases(h, save, compile_fn, packed, monkeypatch):
    if compile_fn is compile_sparse_mla_fwd_gather4 and not GATHER4_AVAILABLE:
        pytest.skip("gather4 requires CuTeDSL 4.8+")
    compile_fn.cache_clear()
    # 272 query tokens force persistent workers across tiles with odd block counts.
    shapes = [(1, 1, 1, 128), (3, 16, 17, 256), (16, 17, 16, 384), (2, 7, 33, 512)]
    for i, (b, sq, sk, top_k) in enumerate(shapes):
        if i == 1:
            forbid_canonical_keys(monkeypatch)
        q = torch.zeros(b, sq, h, 512, device="cuda", dtype=BF16)
        kv, _ = _operands(b, sk, 1, False)
        idx = torch.full((b, sq, top_k), -1, device="cuda", dtype=torch.int32)
        local = torch.arange(b * sq, device="cuda").reshape(b, sq) % sk
        idx[..., -1] = local
        expected = kv[torch.arange(b, device="cuda")[:, None], local].expand_as(q)
        cu_q = cu_k = None
        if b == 1:
            # TVM-FFI must accept int64 strides even when a singleton axis makes the storage small.
            kv = kv.as_strided(kv.shape, (2**31 + 32, *kv.stride()[1:]))
        if packed:
            q, kv, idx, expected = [t.flatten(0, 1) for t in (q, kv, idx, expected)]
            cu_q, cu_k = [torch.arange(b + 1, dtype=torch.int32, device="cuda") * s for s in (sq, sk)]
        out, lse, p, row_max, o_lo = sparse_mla_fwd(
            q,
            kv,
            idx,
            cu_seqlens_q=cu_q,
            cu_seqlens_k=cu_k,
            bwd_recompute_p=not save,
            rescale_threshold=0.0 if compile_fn is compile_sparse_mla_fwd else 6.0,
        )
        torch.testing.assert_close(out, expected, atol=0, rtol=0)
        torch.testing.assert_close(lse, torch.zeros_like(lse), atol=0, rtol=0)
        if save:
            assert (p[..., -1] == 1).all() and not p[..., :-1].count_nonzero()
            assert not row_max.count_nonzero() and not o_lo.count_nonzero()
        else:
            assert p is None and row_max is None and o_lo is None
    info = compile_fn.cache_info()
    assert info.currsize == 1 and info.hits + info.misses == len(shapes), info


def test_tied_large_logit_sink_and_empty_row_sink_bits():
    """Merging sink in natural-logit units preserves exact 50/50 split and empty-row sink bits."""
    scale = 1.75
    q = torch.full((1, 1, 1, 512), 16000.0, device="cuda", dtype=BF16)
    kv = torch.full((1, 1, 1, 512), 16000.0, device="cuda", dtype=BF16)
    idx = torch.full((1, 1, 128), -1, device="cuda", dtype=torch.int32)
    idx[0, 0, 0] = 0
    sink = torch.tensor([512.0 * (16000.0**2) * scale], device="cuda", dtype=torch.float32)
    out, lse, *_ = sparse_mla_fwd(q, kv, idx, softmax_scale=scale, attention_sink=sink)
    torch.testing.assert_close(out, torch.full_like(out, 8000.0), atol=64.0, rtol=1e-2)
    assert torch.isfinite(lse).all()

    # Empty row with special sink values preserves exact sink bits (including -0.0, +/-inf).
    sink4 = torch.tensor([-0.0, float("inf"), -float("inf"), -4.25], device="cuda", dtype=torch.float32)
    q4 = torch.ones((1, 1, 4, 512), device="cuda", dtype=BF16)
    empty_idx = torch.full((1, 1, 128), -1, device="cuda", dtype=torch.int32)
    out4, lse4, *_ = sparse_mla_fwd(q4, kv, empty_idx, softmax_scale=1.0, attention_sink=sink4)
    assert torch.count_nonzero(out4) == 0
    torch.testing.assert_close(lse4[0, 0].view(torch.int32), sink4.view(torch.int32), atol=0, rtol=0)


def test_inference_large_value_channel_does_not_overflow():
    """Always rescaling on max increase keeps P <= 1 so large finite BF16 values stay finite."""
    q = torch.zeros((1, 1, 1, 512), device="cuda", dtype=BF16)
    q[0, 0, 0, 0] = 1.0
    kv = torch.zeros((1, 2, 1, 512), device="cuda", dtype=BF16)
    kv[0, 0, 0, 0] = 0.0
    kv[0, 1, 0, 0] = 4.0
    kv[0, 1, 0, 1] = 2.0**124
    # Blocks run last-to-first: put key 0 (score 0) in block 1 and key 1 (score 4) in block 0
    # so running_max genuinely rises 0 -> 4 and a delayed rescale would overflow 54.6 * 2**124.
    idx = torch.full((1, 1, 256), -1, device="cuda", dtype=torch.int32)
    idx[0, 0, 0] = 1
    idx[0, 0, 128] = 0
    out_inf, lse_inf, *_ = sparse_mla_fwd(q, kv, idx, softmax_scale=1.0, save_o_lo=False, rescale_threshold=0.0)
    out_trn, lse_trn, *_ = sparse_mla_fwd(q, kv, idx, softmax_scale=1.0, save_o_lo=True)
    assert torch.isfinite(out_inf).all() and torch.isfinite(lse_inf).all()
    expected_ch1 = torch.tensor(2.0**124 / (1.0 + math.exp(-4.0)), device="cuda", dtype=BF16)
    torch.testing.assert_close(out_inf[0, 0, 0, 1], expected_ch1, atol=0, rtol=0)
    torch.testing.assert_close(out_inf, out_trn, atol=0, rtol=0)
    torch.testing.assert_close(lse_inf, lse_trn, atol=0, rtol=0)


@pytest.mark.skipif(not GATHER4_AVAILABLE, reason="gather4 requires CuTeDSL 4.8+")
@pytest.mark.parametrize("count", [1, 1024])
def test_runtime_rescale_threshold_and_overflow_boundary(count):
    """An integer log2 rise of T can give a weight of 2**T, but a larger rise forces correction."""
    from attn_gym.sparse import gather_attn

    q = torch.zeros((1, 65, 1, 512), device="cuda", dtype=BF16)
    q[..., 0] = 1
    kv = torch.zeros((1, 1, 2, 512), device="cuda", dtype=BF16)
    # Seed the center with one zero key before the payloads. Channels 1 and 2
    # straddle BF16max / (count * 2**6), with a larger value in channel 3.
    kv[0, 0, 1, 0] = 6
    kv[0, 0, 1, 1] = torch.finfo(BF16).max / (64 * count)
    kv[0, 0, 1, 2] = 2.0**122 / count
    kv[0, 0, 1, 3] = 2.0**124 / count
    idx = torch.full((1, 1, 2048), -1, device="cuda", dtype=torch.int32)
    idx[..., -1], idx[..., :count] = 0, 1

    def run(**options):
        return gather_attn(q, None, kv, idx, sliding_window_size=0, scale=math.log(2), kernel_options=options)

    compile_sparse_mla_fwd_gather4.cache_clear()
    exact = run(rescale_threshold=0)
    assert exact.isfinite().all()
    expected = torch.full_like(exact[..., 3], 2.0**124 * 64 / (64 * count + 1))
    torch.testing.assert_close(exact[..., 3], expected, atol=0, rtol=0)
    assert compile_sparse_mla_fwd_gather4.cache_info().currsize == 0
    default = run()
    assert default[..., 1].isfinite().all() and default[..., 2:4].isposinf().all()
    assert torch.equal(default, run(rescale_threshold=6))
    # A seven-bit rise distinguishes T=6 from T=8 with exactly the same kernel.
    kv[0, 0, 1, 0] = 7
    assert run().isfinite().all()
    assert run(rescale_threshold=8.0)[..., 3].isposinf().all()
    assert compile_sparse_mla_fwd_gather4.cache_info().currsize == 1
    # Without autograd, bwd_recompute_p does not bind and rescale_threshold=8.0 still applies.
    assert run(rescale_threshold=8.0, bwd_recompute_p=False)[..., 3].isposinf().all()
    q.requires_grad_()
    for recompute in (False, True):
        with pytest.raises(ValueError, match=r"'cute' backend.*autograd.*rescale_threshold"):
            run(rescale_threshold=8.0, bwd_recompute_p=recompute)
        assert run(bwd_recompute_p=recompute).isfinite().all()
        assert run(rescale_threshold=0.0, bwd_recompute_p=recompute).isfinite().all()


@pytest.mark.parametrize("h", [16, 32, 64])
@pytest.mark.parametrize("rope", [False, True])
def test_1cta_delayed_rescale_parity_and_runtime_overflow(h, rope):
    """1-CTA H<=64 delayed rescaling matches exact on typical logits and honors runtime threshold T."""
    from attn_gym.sparse import gather_attn

    b, sq, sk, top_k = 1, 8, 256, 256
    q, qr = _operands(b, sq, h, rope)
    kv, kr = _operands(b, sk, 1, rope)
    idx = _indices(sq, sk, top_k)[None]
    scale = (576 if rope else 512) ** -0.5
    out_exact, lse_exact, *_ = sparse_mla_fwd(
        q, kv, idx, q_rope=qr, k_rope=kr, softmax_scale=scale, rescale_threshold=0.0
    )
    out_def, lse_def, *_ = sparse_mla_fwd(q, kv, idx, q_rope=qr, k_rope=kr, softmax_scale=scale)
    torch.testing.assert_close(out_def, out_exact, atol=2e-2, rtol=2e-2)
    torch.testing.assert_close(lse_def, lse_exact, atol=2e-3, rtol=2e-3)

    if not rope:
        # Runtime threshold boundary (T=6 vs T=8) on one compiled 1-CTA kernel + 1e40 clamp + all-masked NaN.
        q_ov = torch.zeros((1, h, 1, 512), device="cuda", dtype=BF16)
        q_ov[..., 0] = 1
        kv_ov = torch.zeros((1, 1, 2, 512), device="cuda", dtype=BF16)
        kv_ov[0, 0, 1, 0] = 6
        kv_ov[0, 0, 1, 1] = torch.finfo(BF16).max / 64
        kv_ov[0, 0, 1, 2] = 2.0**122
        kv_ov[0, 0, 1, 3] = 2.0**124
        idx_ov = torch.full((1, 1, 256), -1, device="cuda", dtype=torch.int32)
        idx_ov[..., -1], idx_ov[..., 0] = 0, 1

        def run(**options):
            return gather_attn(
                q_ov, None, kv_ov, idx_ov, sliding_window_size=0, scale=math.log(2), kernel_options=options
            )

        compile_sparse_mla_fwd_1cta.cache_clear()
        assert run(rescale_threshold=0).isfinite().all()
        default = run()
        assert default[..., 1].isfinite().all() and default[..., 2:4].isposinf().all()
        assert torch.equal(default, run(rescale_threshold=6.0))
        kv_ov[0, 0, 1, 0] = 7
        assert run().isfinite().all()
        assert run(rescale_threshold=8.0)[..., 3].isposinf().all()
        # Odd-block tail (blocks=3, top_k=192): rising key lands on block 0 (the odd tail).
        idx_odd = torch.full((1, 1, 192), -1, device="cuda", dtype=torch.int32)
        idx_odd[..., -1], idx_odd[..., 0] = 0, 1
        kv_ov[0, 0, 1, 0] = 6
        assert (
            gather_attn(q_ov, None, kv_ov, idx_odd, sliding_window_size=0, scale=math.log(2))[..., 2:4].isposinf().all()
        )
        kv_ov[0, 0, 1, 0] = 7
        assert gather_attn(q_ov, None, kv_ov, idx_odd, sliding_window_size=0, scale=math.log(2)).isfinite().all()
        assert (
            gather_attn(
                q_ov,
                None,
                kv_ov,
                idx_odd,
                sliding_window_size=0,
                scale=math.log(2),
                kernel_options={"rescale_threshold": 8.0},
            )[..., 3]
            .isposinf()
            .all()
        )
        # Exact (T=0) and delayed (T=6/8) compile at most two kernels (delayed T=6 and T=8 share one).
        assert compile_sparse_mla_fwd_1cta.cache_info().currsize == 2

        # Large finite threshold still initializes the first nonempty block on 1-CTA.
        q_big = torch.full((1, 1, h, 512), 10.0, device="cuda", dtype=BF16)
        kv_big = torch.ones((1, 1, 1, 512), device="cuda", dtype=BF16)
        idx_big = torch.full((1, 1, 128), -1, device="cuda", dtype=torch.int32)
        idx_big[..., 0] = 0
        out_big, lse_big, *_ = sparse_mla_fwd(q_big, kv_big, idx_big, rescale_threshold=1e40)
        torch.testing.assert_close(out_big, torch.ones_like(out_big), atol=0, rtol=0)
        torch.testing.assert_close(lse_big, torch.full_like(lse_big, 5120 * 512**-0.5))


@pytest.mark.skipif(not GATHER4_AVAILABLE, reason="gather4 requires CuTeDSL 4.8+")
def test_large_finite_threshold_initializes_first_nonempty_block():
    q = torch.full((1, 1, 65, 512), 10.0, device="cuda", dtype=BF16)
    kv = torch.ones((1, 1, 1, 512), device="cuda", dtype=BF16)
    idx = torch.full((1, 1, 128), -1, device="cuda", dtype=torch.int32)
    idx[..., 0] = 0
    out, lse, *_ = sparse_mla_fwd(q, kv, idx, rescale_threshold=1e40)
    torch.testing.assert_close(out, torch.ones_like(out), atol=0, rtol=0)
    torch.testing.assert_close(lse, torch.full_like(lse, 5120 * 512**-0.5))

    # A second nonempty block with a large jump must still recenter before exp2 overflows.
    q2 = torch.zeros((1, 1, 65, 512), device="cuda", dtype=BF16)
    q2[..., 0] = 128.0
    kv2 = torch.zeros((1, 2, 1, 512), device="cuda", dtype=BF16)
    kv2[0, 1, 0, 0] = 1.0
    idx2 = torch.full((1, 1, 128), -1, device="cuda", dtype=torch.int32)
    idx2[0, 0, 127], idx2[0, 0, 0] = 0, 1
    out2, lse2, *_ = sparse_mla_fwd(q2, kv2, idx2, softmax_scale=math.log(2.0), rescale_threshold=1e40)
    expected_o = torch.zeros_like(out2)
    expected_o[..., 0] = 1.0
    torch.testing.assert_close(out2, expected_o, atol=0, rtol=0)
    torch.testing.assert_close(lse2, torch.full_like(lse2, 128.0 * math.log(2.0)), atol=1e-4, rtol=1e-5)


@pytest.mark.skipif(not GATHER4_AVAILABLE, reason="gather4 requires CuTeDSL 4.8+")
def test_delayed_sink_correction_avoids_epilogue_underflow():
    """Large sink with delayed rescaling splits the negative shift so normal BF16 outputs do not flush to zero."""
    idx = torch.full((1, 1, 128), -1, device="cuda", dtype=torch.int32)
    idx[0, 0, 127], idx[0, 0, 0] = 0, 1
    sink = torch.full((65,), 152.0 * math.log(2.0), device="cuda", dtype=torch.float32)

    q = torch.zeros((1, 1, 65, 512), device="cuda", dtype=BF16)
    q[..., 0] = 1.0
    kv = torch.zeros((1, 2, 1, 512), device="cuda", dtype=BF16)
    kv[0, 1, 0, 0] = 6.0
    kv[0, 1, 0, 1] = 2.0**120
    out, lse, *_ = sparse_mla_fwd(q, kv, idx, softmax_scale=math.log(2.0), attention_sink=sink, rescale_threshold=6.0)
    torch.testing.assert_close(
        out[..., 1], torch.full((1, 1, 65), 2.0**-26, device="cuda", dtype=BF16), atol=0, rtol=1e-2
    )
    torch.testing.assert_close(lse, sink.view(1, 1, 65), atol=1e-4, rtol=1e-5)

    # Also check with Dr=64 (direct STG epilogue) and a large threshold.
    qr = torch.zeros((1, 1, 65, 64), device="cuda", dtype=BF16)
    kr = torch.zeros((1, 2, 1, 64), device="cuda", dtype=BF16)
    out_r, lse_r, *_ = sparse_mla_fwd(
        q, kv, idx, q_rope=qr, k_rope=kr, softmax_scale=math.log(2.0), attention_sink=sink, rescale_threshold=1e40
    )
    torch.testing.assert_close(
        out_r[..., 1], torch.full((1, 1, 65), 2.0**-26, device="cuda", dtype=BF16), atol=0, rtol=1e-2
    )
    torch.testing.assert_close(lse_r, sink.view(1, 1, 65), atol=1e-4, rtol=1e-5)


@pytest.mark.skipif(not GATHER4_AVAILABLE, reason="gather4 requires CuTeDSL 4.8+")
def test_gather4_query_nan_propagates_nan_and_honors_runtime_threshold():
    """Query NaN propagates NaN across exact/delayed/saved modes, and runtime threshold changes rounding."""
    q = torch.ones((1, 1, 65, 512), device="cuda", dtype=BF16)
    q[0, 0, 3, 0] = float("nan")
    kv = torch.ones((1, 1, 1, 512), device="cuda", dtype=BF16)
    idx = torch.full((1, 1, 128), -1, device="cuda", dtype=torch.int32)
    idx[..., 0] = 0
    for out in (
        sparse_mla_fwd(q, kv, idx, rescale_threshold=0.0)[0],
        sparse_mla_fwd(q, kv, idx, rescale_threshold=6.0)[0],
        sparse_mla_fwd(q, kv, idx, bwd_recompute_p=False)[0],
    ):
        assert torch.isnan(out[0, 0, 3]).all()
        torch.testing.assert_close(out[0, 0, 4], torch.ones(512, device="cuda", dtype=BF16), atol=0, rtol=0)

    # Two keys with score rise 1.0 (1.44 log2 units) separate runtime thresholds 1.0 vs 6.0.
    qt = torch.zeros((1, 1, 65, 512), device="cuda", dtype=BF16)
    qt[..., 0] = 1.0
    kvt = torch.zeros((1, 2, 1, 512), device="cuda", dtype=BF16)
    kvt[0, 0, 0, 1] = -8.0
    kvt[0, 1, 0, 0] = 1.0
    kvt[0, 1, 0, 1] = 3.0
    idxt = torch.full((1, 1, 128), -1, device="cuda", dtype=torch.int32)
    idxt[0, 0, 64], idxt[0, 0, 0] = 0, 1
    out_t1 = sparse_mla_fwd(qt, kvt, idxt, softmax_scale=1.0, rescale_threshold=1.0)[0]
    out_t6 = sparse_mla_fwd(qt, kvt, idxt, softmax_scale=1.0, rescale_threshold=6.0)[0]
    assert not torch.equal(out_t1[..., 1], out_t6[..., 1])
    expected_ch1 = (-8.0 + 3.0 * math.e) / (1.0 + math.e)
    torch.testing.assert_close(out_t1[..., 1], torch.full_like(out_t1[..., 1], expected_ch1), atol=5e-3, rtol=5e-2)
    torch.testing.assert_close(out_t6[..., 1], torch.full_like(out_t6[..., 1], expected_ch1), atol=5e-3, rtol=5e-2)


@pytest.mark.skipif(not GATHER4_AVAILABLE, reason="gather4 requires CuTeDSL 4.8+")
def test_direct_gather4_rejects_small_heads_without_mutating_bwd_stats():
    """Direct sparse_mla_fwd_gather4 rejects H < 65 before empty-KV fills can mutate caller bwd stats."""
    q = torch.zeros((1, 1, 64, 512), device="cuda", dtype=BF16)
    kv = torch.empty((1, 0, 1, 512), device="cuda", dtype=BF16)
    idx = torch.zeros((1, 1, 128), device="cuda", dtype=torch.int32)
    bwd_max = torch.full((1, 1, 64), 7.0, device="cuda", dtype=torch.float32)
    bwd_inv_sum = torch.full((1, 1, 64), 3.0, device="cuda", dtype=torch.float32)
    v_max, v_inv = bwd_max._version, bwd_inv_sum._version
    with pytest.raises(ValueError, match="65 <= H <= 128"):
        sparse_mla_fwd_gather4(q, kv, idx, bwd_max=bwd_max, bwd_inv_sum=bwd_inv_sum)
    assert bwd_max._version == v_max and bwd_inv_sum._version == v_inv
    torch.testing.assert_close(bwd_max, torch.full_like(bwd_max, 7.0), atol=0, rtol=0)
    torch.testing.assert_close(bwd_inv_sum, torch.full_like(bwd_inv_sum, 3.0), atol=0, rtol=0)


@pytest.mark.parametrize("h", [16, 64, 65])
@pytest.mark.parametrize("bad_q", [float("nan"), float("inf")])
def test_delayed_all_masked_nonfinite_query_returns_zero(h, bad_q):
    """Invalid zero-filled keys must stay masked even when Q has NaN/Inf in both halves."""
    if h > 64 and not GATHER4_AVAILABLE:
        pytest.skip("gather4 requires CuTeDSL 4.8+")
    from attn_gym.sparse import gather_attn
    from attn_gym.types import AuxRequest

    q = torch.zeros((1, h, 1, 512), device="cuda", dtype=BF16)
    q[..., 0] = bad_q
    q[..., 256] = bad_q
    kv = torch.ones((1, 1, 1, 512), device="cuda", dtype=BF16)
    idx = torch.full((1, 1, 128), -1, device="cuda", dtype=torch.int32)
    out, aux = gather_attn(
        q, None, kv, idx, sliding_window_size=0, return_aux=AuxRequest(lse=True), kernel_options={"backend": "cute"}
    )
    assert torch.equal(out, torch.zeros_like(out))
    assert torch.isneginf(aux.lse).all()


@pytest.mark.parametrize("h", [16, 64, 65])
def test_delayed_epilogue_preserves_subnormals_and_inf_sink(h):
    """Subnormal sink correction / reciprocal must not flush to zero; +inf sink yields exact zero."""
    if h > 64 and not GATHER4_AVAILABLE:
        pytest.skip("gather4 requires CuTeDSL 4.8+")
    from attn_gym.sparse import gather_attn

    # Case 1: T=6 stale center 0 + sink=128*ln(2) -> correction 2**-128 (subnormal) * 2**126 = 0.25.
    q = torch.zeros((1, h, 1, 512), device="cuda", dtype=BF16)
    q[..., 0] = 1.0
    kv = torch.zeros((1, 1, 2, 512), device="cuda", dtype=BF16)
    kv[0, 0, 1, 0] = 6.0
    kv[0, 0, 1, 1] = 2.0**120
    idx = torch.full((1, 1, 128), -1, device="cuda", dtype=torch.int32)
    idx[..., 0], idx[..., -1] = 1, 0
    sink = torch.full((h,), 128.0 * math.log(2.0), device="cuda", dtype=torch.float32)
    out = gather_attn(q, None, kv, idx, sink, sliding_window_size=0, scale=math.log(2.0))
    torch.testing.assert_close(out[..., 1], torch.full_like(out[..., 1], 0.25), atol=0, rtol=0)

    # Case 2: T=1e300 stale center 0 + score 127 -> denom 2**127, reciprocal 2**-127 (subnormal).
    q2 = torch.zeros((1, h, 1, 512), device="cuda", dtype=BF16)
    q2[..., 0] = 127.0
    kv2 = torch.zeros((1, 1, 2, 512), device="cuda", dtype=BF16)
    kv2[0, 0, 1, 0] = 1.0
    out2 = gather_attn(
        q2, None, kv2, idx, sliding_window_size=0, scale=math.log(2.0), kernel_options={"rescale_threshold": 1e300}
    )
    torch.testing.assert_close(out2[..., 0], torch.ones_like(out2[..., 0]), atol=0, rtol=0)

    # Case 3: +inf sink with overflowing delayed PV must return exact zero, not inf * 0 = NaN.
    kv_ovf = kv.clone()
    kv_ovf[0, 0, 1, 1] = 2.0**124
    inf_sink = torch.full((h,), float("inf"), device="cuda", dtype=torch.float32)
    out3 = gather_attn(q, None, kv_ovf, idx, inf_sink, sliding_window_size=0, scale=math.log(2.0))
    assert torch.equal(out3, torch.zeros_like(out3))


@pytest.mark.skipif(not GATHER4_AVAILABLE, reason="gather4 requires CuTeDSL 4.8+")
def test_delayed_accumulator_correction_nonzero_both_halves():
    """Nonzero seed in both V halves + mixed warp rises (>T and <=T) across persistent waves."""
    sq, sk, h, top_k = 160, 256, 96, 256
    q = torch.zeros((1, sq, h, 512), device="cuda", dtype=BF16)
    q[:, :, 0, 0] = 8.0
    q[:, :, 1, 0] = 3.0
    q[:, :, 2:65, 0] = 1.0
    q[:, :, 65, 0] = 7.0
    q[:, :, 66:, 0] = 2.0
    kv = torch.zeros((1, sk, 1, 512), device="cuda", dtype=BF16)
    kv[0, 0, 0, 10], kv[0, 0, 0, 300] = 1.5, -2.25
    kv[0, 1, 0, 0], kv[0, 1, 0, 10], kv[0, 1, 0, 300] = 1.0, -3.0, 4.5
    idx = torch.full((1, sq, top_k), -1, device="cuda", dtype=torch.int32)
    idx[:, :, 255], idx[:, :, 0] = 0, 1
    scale = math.log(2.0)
    out, lse, *_ = sparse_mla_fwd(q, kv, idx, softmax_scale=scale, rescale_threshold=6.0)
    _assert_doc(q[0], kv[0], idx[0], None, None, None, False, scale, (out[0], lse[0], None, None, None))


def test_no_grad_with_learnable_sink_skips_o_lo():
    """Inference under no_grad must not allocate O_lo even when a sink Parameter requires grad."""
    q = torch.randn(1, 4, 24, 512, device="cuda", dtype=BF16)
    kv = torch.randn(1, 64, 1, 512, device="cuda", dtype=BF16)
    idx = torch.randint(64, (1, 4, 128), device="cuda", dtype=torch.int32)
    sink = torch.nn.Parameter(torch.zeros(24, device="cuda"))
    with torch.no_grad():
        _, _, p, row_max, o_lo = sparse_mla_fwd(q, kv, idx, attention_sink=sink)
    assert p is None and row_max is None and o_lo is None


@pytest.mark.parametrize("rope", [False, True])
def test_publishes_a_stage_only_after_its_copies_land(tmp_path, rope):
    """The copy threads publish the previous stage with the newest copy group still in flight, no more."""
    from attn_gym.warpdrive.ptx_check import capture_ptx, check_cp_async_handoffs, read_ptx

    op = SparseMlaFwdKernel(64, rope, False, True, True, True, None)
    with capture_ptx(tmp_path) as out:
        compile_sparse_mla_fwd.__wrapped__(op)
    ptx = read_ptx(next(out.glob("*.ptx")))
    # A stage's barrier publishes older copies. The bitmask ring publishes ordinary stores.
    v = op.barrier_offset("v_cpasync")
    offsets = {op.barrier_offset("k_cpasync"), *range(v, v + 32, 8), op.barrier_offset("bitmask")}
    findings = check_cp_async_handoffs(ptx, in_flight_offsets=offsets)
    assert not findings, "\n".join(f.describe() for f in findings)

    waits = [m.span(1) for m in re.finditer(r"cp\.async\.wait_group\s+(1);", ptx)]
    assert waits
    # Nothing is published behind the first wait, and the next one covers its group.
    for start, end in waits[1:]:
        weaker = check_cp_async_handoffs(ptx[:start] + "2" + ptx[end:], in_flight_offsets=offsets)
        assert {f.rule for f in weaker} == {"cp-async"}


def test_ldred_rowmax_matches_software_and_emits_hw_load(tmp_path):
    """SM103 hardware LdRed row-max matches SM100 software max across full, partial-negative, and empty masks."""
    from attn_gym.warpdrive.cache.target import CompileTarget, compile_target_scope, detect_compile_target
    from attn_gym.warpdrive.ptx_check import capture_ptx, check_cluster_arrivals, read_ptx

    # Compile-time PTX check for both SM100 (software max) and SM103 (tcgen05.ld.red).
    for arch, ldred, expected_count in [("sm_100a", False, 0), ("sm_103a", True, 2)]:
        op = SparseMlaFwdKernel.get_or_build(64, False, False, False, False, False, None, use_ldred_rowmax=ldred)
        sub = tmp_path / arch
        sub.mkdir()
        with compile_target_scope(CompileTarget("cuda", configured_arch=arch)), capture_ptx(sub) as out:
            compile_sparse_mla_fwd.__wrapped__(op)
        ptx = read_ptx(next(out.glob("*.ptx")))
        assert ptx.count("tcgen05.ld.red") == expected_count
        # S EMPTY frees TMEM for QK, not the previous iteration's SMEM stats.
        findings = check_cluster_arrivals(ptx, count_only_offsets={op.barrier_offset("s", "empty")})
        assert not findings, "\n".join(f.describe() for f in findings)

    op_bad = SparseMlaFwdKernel.get_or_build(64, False, False, False, False, False, None, use_ldred_rowmax=True)
    with (
        compile_target_scope(CompileTarget("cuda", configured_arch="sm_100a")),
        pytest.raises(ValueError, match="SM103-family"),
    ):
        compile_sparse_mla_fwd.__wrapped__(op_bad)

    if not _supports_ldred_rowmax(detect_compile_target(torch.cuda.current_device())):
        return
    # Runtime parity on SM103: distinct negative scores across 32-key words so word=1 uniquely
    # holds the max on row 0, and masked slots 32:60 would beat valid slots 60:64 on row 1.
    b, sq, sk, h, top_k = 1, 3, 64, 65, 256
    q = torch.linspace(0.25, 0.75, h, device="cuda", dtype=BF16).view(1, 1, h, 1).expand(b, sq, h, 512).contiguous()
    kv = torch.full((b, sk, 1, 512), -1.0, device="cuda", dtype=BF16)
    kv[0, :, 0, 0] = -torch.linspace(0.125, 8.0, sk, device="cuda", dtype=BF16)
    kv[0, :, 0, 1:] = -0.125  # all dot products strictly negative; key 0 is highest (least negative)
    idx = torch.full((b, sq, top_k), 63, device="cuda", dtype=torch.int32)
    idx[0, 0, 40] = 0  # unique row max in word=1 of half=0 (all-valid word)
    idx[0, 1, 32:60] = -1  # partial mask in word=1; invalid zero-filled keys must not raise max to 0
    idx[0, 1, 60:64] = 10  # valid keys in the partially-masked word (distinct from key 63)
    idx[0, 2, :] = -1  # all-masked row
    args = (q, kv, idx, None, None, None, None, None)
    results = {}
    for ldred in (False, True):
        out = torch.empty_like(q)
        lse = torch.empty((b, sq, h), device="cuda", dtype=torch.float32)
        op = SparseMlaFwdKernel.get_or_build(h, False, False, False, False, False, None, use_ldred_rowmax=ldred)
        with compile_target_scope(detect_compile_target(q.device.index)):
            kernel = compile_sparse_mla_fwd(op)
        kernel(*args, out, lse, None, None, None, None, None, 512**-0.5)
        results[ldred] = (out, lse)
    torch.testing.assert_close(results[True][0], results[False][0], atol=0, rtol=0)
    torch.testing.assert_close(results[True][1], results[False][1], atol=0, rtol=0)
    _assert_doc(
        q[0],
        kv[0],
        idx[0],
        None,
        None,
        None,
        False,
        512**-0.5,
        (results[True][0][0], results[True][1][0], None, None, None),
    )


@pytest.mark.skipif(not GATHER4_AVAILABLE, reason="gather4 requires CuTeDSL 4.8+")
@pytest.mark.parametrize("tape", [False, True])
def test_causal_gather4_negative_suffix_replay(tape):
    """A changed tail must not drop isolated live keys or leave stale P/maxima on replay."""
    q, _ = _operands(1, 8, 65, False)
    kv, _ = _operands(1, 32, 1, False)
    idx = torch.zeros(1, 8, 2304, dtype=torch.int32, device="cuda")
    kwargs = {"causal": True, "return_p": tape, "bwd_recompute_p": not tape}
    sparse_mla_fwd_gather4(q, kv, idx, **kwargs)
    torch.cuda.synchronize()
    graph = torch.cuda.CUDAGraph()
    with torch.cuda.graph(graph):
        result = sparse_mla_fwd_gather4(q, kv, idx, **kwargs)
    graph.replay()
    idx.fill_(-1)
    idx[:, :, ::17] = torch.iinfo(torch.int32).min
    for row, last in enumerate((0, 63, 127, 128, 1023, 1024, 2303)):
        idx[0, row, last] = row
    graph.replay()
    tensors = [x[0] if x is not None else None for x in result]
    _assert_doc(q[0], kv[0], idx[0], None, None, None, True, 512**-0.5, tensors)


@pytest.mark.skipif(not GATHER4_AVAILABLE, reason="gather4 requires CuTeDSL 4.8+")
def test_causal_tma_output_multiwave_previous_item_handoff():
    """Multiwave causal Dr=0 inference exercises repeated previous-item 5D TMA O handoffs."""
    b, sq, sk, h, top_k = 2, 157, 160, 65, 384
    q, _ = _operands(b, sq, h, False)
    kv, _ = _operands(b, sk, 1, False)
    idx = torch.full((b, sq, top_k), -1, dtype=torch.int32, device="cuda")
    for bi in range(b):
        for ti in range(sq):
            live = ((ti * 73 + bi * 31) % top_k) + 1
            if ti % 19 == 0:
                continue
            idx[bi, ti, :live] = (torch.arange(live, device="cuda", dtype=torch.int32) + ti + bi) % sk
    out, lse, *_ = sparse_mla_fwd(q, kv, idx, causal=True, rescale_threshold=6.0)
    for bi in range(b):
        _assert_doc(q[bi], kv[bi], idx[bi], None, None, None, True, 512**-0.5, (out[bi], lse[bi], None, None, None))


def test_cuda_graph_capture_and_replay():
    """Launch path is capture-safe and replays cleanly when input buffers are mutated in place."""
    q, qr = _operands(1, 4, 24, True)
    kv, kr = _operands(1, 64, 1, True)
    idx = _indices(4, 64, 256)[None]
    # Warm up compilation outside graph capture.
    sparse_mla_fwd(q, kv, idx, q_rope=qr, k_rope=kr, causal=True)
    torch.cuda.synchronize()
    graph = torch.cuda.CUDAGraph()
    with torch.cuda.graph(graph):
        out_g, lse_g, *_ = sparse_mla_fwd(q, kv, idx, q_rope=qr, k_rope=kr, causal=True)
    q2, qr2 = _operands(1, 4, 24, True)
    q.copy_(q2)
    qr.copy_(qr2)
    graph.replay()
    out_e, lse_e, *_ = sparse_mla_fwd(q, kv, idx, q_rope=qr, k_rope=kr, causal=True)
    torch.testing.assert_close(out_g, out_e, atol=0, rtol=0)
    torch.testing.assert_close(lse_g, lse_e, atol=0, rtol=0)


@pytest.mark.parametrize(
    "h,rope,top_k,causal,varlen,sink_dtype,store_p,save_o_lo",
    [
        (1, False, 128, False, False, None, False, False),
        (24, False, 256, True, True, BF16, False, True),
        (64, True, 512, True, False, torch.float32, True, True),
        (64, True, 384, True, True, None, True, True),
        (65, False, 128, False, False, BF16, True, True),
        (65, True, 640, True, True, torch.float32, True, True),
        (96, True, 640, True, False, torch.float32, True, True),
        (128, False, 640, True, True, None, True, True),
        (65, False, 128, False, False, BF16, False, False),
        (65, True, 640, True, True, torch.float32, False, False),
        (96, False, 2048, False, True, BF16, False, False),
        (128, True, 2048, False, False, None, False, False),
    ],
)
def test_single_gather_parity_vs_2cta_and_fp64(h, rope, top_k, causal, varlen, sink_dtype, store_p, save_o_lo):
    """Check both dual GEMMs against the sequential pair and FP64, including clipped P boxes."""
    torch.manual_seed(100 + h + int(rope) * 7 + int(varlen) * 13 + int(store_p) * 19)
    scale = (576 if rope else 512) ** -0.5
    sink = torch.linspace(-10, 10, h, device="cuda").to(sink_dtype) if sink_dtype else None
    if sink is not None and h > 64 and not store_p:
        sink[0], sink[-1] = -torch.inf, torch.inf
    if varlen:
        qlens, klens = [0, 3, 1, 5, 0], [4, 7, 0, 11, 2]
        q_in, kv_in, idx, qr_in, kr_in, cu_q, cu_k = _build_varlen_case(qlens, klens, h, top_k, rope)
    else:
        b, sq, sk = 2, 5, 67
        q_in, qr_in = _operands(b, sq, h, rope)
        kv_in, kr_in = _operands(b, sk, 1, rope)
        idx = torch.stack([_indices(sq, sk, top_k) for _ in range(b)])
        kv_in[:, -1] = torch.nan
        if kr_in is not None:
            kr_in[:, -1] = torch.nan
        cu_q = cu_k = None

    kwargs = {
        "q_rope": qr_in,
        "k_rope": kr_in,
        "softmax_scale": scale,
        "causal": causal,
        "attention_sink": sink,
        "cu_seqlens_q": cu_q,
        "cu_seqlens_k": cu_k,
        "bwd_recompute_p": not store_p,
        "save_o_lo": save_o_lo,
    }
    stats = None
    if h <= 64:
        out1 = sparse_mla_fwd_1cta(q_in, kv_in, idx, **kwargs)
        out2 = _sparse_mla_fwd_2cta(q_in, kv_in, idx, **kwargs)
    elif not store_p:
        out1 = sparse_mla_fwd(q_in, kv_in, idx, **kwargs, rescale_threshold=6.0, checked=True)
        out2 = sparse_mla_fwd(q_in, kv_in, idx, **kwargs, rescale_threshold=0.0)
    else:
        stats = [q_in.new_empty(q_in.shape[:-1], dtype=torch.float32) for _ in range(2)]
        ref_stats = [torch.empty_like(t) for t in stats]
        out1 = sparse_mla_fwd(q_in, kv_in, idx, **kwargs, bwd_max=stats[0], bwd_inv_sum=stats[1], checked=True)
        out2 = _sparse_mla_fwd_2cta(q_in, kv_in, idx, **kwargs, bwd_max=ref_stats[0], bwd_inv_sum=ref_stats[1])
        torch.testing.assert_close(stats[0], ref_stats[0], atol=0, rtol=0)
        torch.testing.assert_close(stats[1], ref_stats[1], atol=0, rtol=2e-6)

    torch.testing.assert_close(out1[1], out2[1], atol=2e-6, rtol=1e-6)
    assert_relative_rms_within(out1[0], out2[0], "single_gather_vs_2cta.out", max_eps=2.0, source_dtype=BF16)
    if store_p:
        torch.testing.assert_close(out1[3], out2[3], atol=0, rtol=0)
        torch.testing.assert_close(out1[2], out2[2], atol=0, rtol=0)
    if save_o_lo or store_p:
        torch.testing.assert_close(
            out1[0].float() + out1[4].float(), out2[0].float() + out2[4].float(), atol=2e-4, rtol=1e-5
        )

    if varlen:
        _assert_varlen_docs(qlens, klens, q_in, kv_in, idx, qr_in, kr_in, sink, causal, scale, out1, bwd_stats=stats)
    else:
        for i in range(b):
            _assert_doc(
                q_in[i],
                kv_in[i],
                idx[i],
                qr_in[i] if rope else None,
                kr_in[i] if rope else None,
                sink,
                causal,
                scale,
                [t[i] if t is not None else None for t in out1],
                bwd_stats=[t[i] for t in stats] if stats else None,
            )


def test_1cta_int64_indices():
    """Int64 indices with +/- 2**32 OOB sentinels must be treated as invalid, not wrapped."""
    torch.manual_seed(42)
    b, sq, sk, h, top_k = 2, 4, 67, 24, 256
    q, qr = _operands(b, sq, h, True)
    kv, kr = _operands(b, sk, 1, True)
    idx64 = torch.stack([_indices(sq, sk, top_k).to(torch.int64) for _ in range(b)])
    idx64[:, :, 3::37] = (1 << 32) + 0
    idx64[:, :, 5::41] = -(1 << 32)
    out64 = sparse_mla_fwd_1cta(q, kv, idx64, q_rope=qr, k_rope=kr, causal=True, return_p=True, checked=True)
    idx32 = torch.where((idx64 >= 0) & (idx64 < sk), idx64, -1).to(torch.int32)
    for i in range(b):
        _assert_doc(q[i], kv[i], idx32[i], qr[i], kr[i], None, True, 576**-0.5, [t[i] for t in out64])


@pytest.mark.parametrize("h_w,launch", [(64, sparse_mla_fwd_1cta), (96, sparse_mla_fwd_gather4)])
def test_single_gather_multiwave_gaussian_parity(h_w, launch):
    """Sq=300 forces persistent CLC waves on GB300, with and without the 128-key tape."""
    if h_w > 64 and not GATHER4_AVAILABLE:
        pytest.skip("gather4 requires CuTeDSL 4.8+")
    torch.manual_seed(42)
    sq_w, sk_w, k_w = 300, 1024, 512
    qv = torch.randn((1, sq_w, h_w, 512), dtype=BF16, device="cuda")
    v = torch.randn((1, sk_w, 1, 512), dtype=BF16, device="cuda")
    q_r = torch.randn((1, sq_w, h_w, 64), dtype=BF16, device="cuda")
    k_r = torch.randn((1, sk_w, 1, 64), dtype=BF16, device="cuda")
    idx_w = torch.randint(0, sk_w, (1, sq_w, k_w), dtype=torch.int32, device="cuda")
    sink_w = torch.randn((h_w,), dtype=torch.float32, device="cuda")
    for store_p in (False, True):
        # For gather4 inference (store_p=False), exercise reachable delayed-rescale mode (save_o_lo=False).
        save_lo = store_p or h_w <= 64
        o1, lse1, p1, rm1, olo1 = launch(
            qv,
            v,
            idx_w,
            q_rope=q_r,
            k_rope=k_r,
            causal=True,
            attention_sink=sink_w,
            return_p=store_p,
            save_o_lo=save_lo,
        )
        o2, lse2, p2, rm2, olo2 = _sparse_mla_fwd_2cta(
            qv,
            v,
            idx_w,
            q_rope=q_r,
            k_rope=k_r,
            causal=True,
            attention_sink=sink_w,
            return_p=store_p,
            save_o_lo=save_lo,
        )
        assert_relative_rms_within(o1, o2, f"multiwave.store_p={store_p}", max_eps=2.0, source_dtype=BF16)
        torch.testing.assert_close(lse1, lse2, atol=2e-5, rtol=1e-5)
        if store_p:
            torch.testing.assert_close(rm1, rm2, atol=2e-4, rtol=2e-6)
            torch.testing.assert_close(p1, p2, atol=0, rtol=torch.finfo(BF16).eps)
            rel_full = ((o1.float() + olo1.float()) - (o2.float() + olo2.float())).norm() / o2.float().norm()
            assert rel_full < 2e-3


def test_1cta_constructor_validation():
    with pytest.raises(ValueError, match="1 <= H <= 64"):
        SparseMlaFwd1CtaKernel(65, False, False, False, False, False, None)
    with pytest.raises(ValueError, match="Int32 or Int64"):
        SparseMlaFwd1CtaKernel(64, False, False, False, False, False, None, index_dtype=cutlass.Float32)


@pytest.mark.parametrize("arch", SM100_PTX_ARCHS)
@pytest.mark.parametrize(
    "args,options",
    [
        pytest.param((64, False, False, False, False, False, None), {"index_dtype": cutlass.Int32}, id="no_rope"),
        pytest.param(
            (64, True, False, False, False, False, None),
            {"index_dtype": cutlass.Int32, "delayed_rescale": True},
            id="1cta_delayed_rope",
        ),
        pytest.param(
            (64, True, True, True, True, True, cutlass.BFloat16),
            {"index_dtype": cutlass.Int64, "store_bwd_stats": True},
            id="rope_saved_p_varlen_i64",
        ),
        pytest.param((128, False, False, False, True, True, None), {}, id="gather4_dense"),
        pytest.param((128, False, False, False, False, False, None), {"delayed_rescale": True}, id="gather4_delayed"),
        pytest.param(
            (65, False, True, True, False, False, cutlass.Float32),
            {"delayed_rescale": True},
            id="gather4_delayed_tma_out_causal_varlen",
        ),
        pytest.param(
            (65, True, True, True, False, False, cutlass.Float32),
            {"delayed_rescale": True},
            id="gather4_delayed_partial_varlen",
        ),
        pytest.param((96, True, True, False, True, True, None), {}, id="gather4_partial_dense_rope"),
        pytest.param(
            (65, True, True, True, True, True, cutlass.Float32), {"store_bwd_stats": True}, id="gather4_partial_varlen"
        ),
    ],
)
def test_ptx_sync_bulk_and_zero_spills(tmp_path, arch, args, options):
    gather4 = args[0] > 64
    if gather4 and not GATHER4_AVAILABLE:
        pytest.skip("gather4 requires CuTeDSL 4.8+")
    kernel = SparseMlaFwdGather4Kernel if gather4 else SparseMlaFwd1CtaKernel
    compile_fn = compile_sparse_mla_fwd_gather4 if gather4 else compile_sparse_mla_fwd_1cta
    op = kernel.get_or_build(*args, **options)
    count_only = {op.barrier_offset("s", "empty"), op.barrier_offset("o", "empty")} if gather4 else ()
    ptx = compile_and_check_ptx(compile_fn, op, arch=arch, out_dir=tmp_path, count_only_offsets=count_only)
    if gather4:
        assert ptx.count(".tile::gather4.") == 2 * (20 if op.has_rope else 16)
        assert "tcgen05.cp.cta_group::2.128x256b" in ptx
        assert ("cp.async.bulk.tensor.4d.global.shared::cta" in ptx) == op.store_p
        assert ("cp.async.bulk.tensor.5d.global.shared::cta" in ptx) == op.tma_output
