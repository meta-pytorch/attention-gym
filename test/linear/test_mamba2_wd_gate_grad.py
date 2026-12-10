# SPDX-License-Identifier: BSD-3-Clause
"""The gate gradient kernel returns only the strictly crossing pair contribution."""

import math
from itertools import accumulate, pairwise

import pytest
import torch
import torch.nn.functional as F

from attn_gym.testing.mamba2 import runs_warpdrive

from . import test_mamba2_wd_ranges as ranges

pytestmark = pytest.mark.skipif(not runs_warpdrive(), reason="requires CuTeDSL on Blackwell")


def _oracle(c, b, x, do, beta, g, offsets):
    """Take each crossing rectangle of the FP64 pair matrix, no scans or subtractions."""
    out = torch.zeros_like(g, dtype=torch.float64)
    for bos, eos in pairwise(offsets):
        for start in range(bos, eos, 128):
            chunk = slice(start, min(start + 128, eos))
            group = x.shape[1] // c.shape[1]
            q, k = [
                a[chunk].double().transpose(0, 1).repeat_interleave(group, dim=0) for a in (c, b)
            ]
            dy, v = [a[chunk].double().transpose(0, 1) for a in (do, x)]
            log2g = g[chunk].double().T
            p = (
                (q @ k.mT)
                * (dy @ v.mT)
                * beta[chunk].double().T[:, None, :]
                * (log2g[:, :, None] - log2g[:, None, :]).exp2()
            )
            for t in range(1, p.shape[-1]):
                out[start + t] = p[:, t:, :t].sum(dim=(1, 2))
    return out


@pytest.mark.parametrize(
    "dtype,checked", [(torch.float16, False), (torch.bfloat16, False), (torch.bfloat16, True)]
)
def test_ragged_crossings(dtype, checked):
    from attn_gym.linear._delta_rule.warpdrive.mamba2_gate_grad import (
        Mamba2GateGrad,
        compile_mamba2_gate_grad,
        mamba2_gate_grad,
    )

    op = (
        Mamba2GateGrad("bf16", checked=True, alias_check="strict", liveness_check="strict")
        if checked
        else None
    )
    generator = torch.Generator(device="cuda").manual_seed(129)
    compile_mamba2_gate_grad.cache_clear()
    # Empty/one-row chunks, several full and ragged chunks, different T and sequence counts.
    for lengths, slack, heads in [
        ([1], 0, 2),
        ([16] * 16, 3, 18),
        ([0, 127, 128, 129, 257, 0], 131, 10),
    ]:
        offsets = list(accumulate(lengths, initial=0))
        cu = torch.tensor(offsets, dtype=torch.int32, device="cuda")
        t = offsets[-1] + slack

        def sample(*shape):
            return torch.randn(shape, dtype=dtype, device="cuda", generator=generator)

        c, b = sample(t, 2, 128), sample(t, 2, 128)
        x, do = sample(t, heads, 64), sample(t, heads, 64)
        beta = sample(t, heads).float()
        g = torch.empty_like(beta)
        for bos, eos in pairwise(offsets):
            for start in range(bos, eos, 128):
                chunk = slice(start, min(eos, start + 128))
                g[chunk] = (-0.2 * beta[chunk]).cumsum(0)
        args = (c, b, x, do, beta, g)
        for a in args:
            a[offsets[-1] :] = float("nan")
        expected = _oracle(*args, offsets)
        if op is not None:
            # One CTA must reuse both the per-head and per-item stages, including a short team.
            got = torch.empty_like(beta)
            compile_mamba2_gate_grad(op)(*args, cu, got, 1)
        else:
            got = mamba2_gate_grad(*args, cu)
        # Two FP32 MMA sums (K=128,64) followed by 128-column and row sums. Compare each
        # head on its own scale so cancellation at a single output does not demand exact bits.
        err = (expected - got.double()).abs().amax(0)
        assert (
            err <= (128 + 64 + 2 * 128) * torch.finfo(torch.float32).eps * expected.abs().amax(0)
        ).all()
        assert not got[offsets[-1] :].count_nonzero()
    cache = compile_mamba2_gate_grad.cache_info()
    assert cache.currsize == 1
    assert cache.hits + cache.misses == 3
    if op is not None:
        from attn_gym.testing.warpdrive import assert_checked_pipeline

        assert_checked_pipeline(op, tma=("qk", "values"))


@pytest.mark.parametrize(
    "case", ["steep_score", "dp_step", "causal_mask", "fp16_dp_tile", "fp16_score_tile"]
)
@pytest.mark.parametrize("balanced", [True, False])
def test_range_crossings(case, balanced):
    from attn_gym.linear._delta_rule.warpdrive.mamba2_gate_grad import mamba2_gate_grad

    with torch.device("cuda"):
        inputs, cot = ranges.CASES[case](balanced)
    c, b, x = (inputs[name][0] for name in ("C", "B", "x"))
    c, b = (F.pad(a, (0, 128 - a.shape[-1])) for a in (c, b))
    do, beta = cot[0][0], inputs["dt"][0]
    if len(x) == 1:
        # Make the original fixture's overflowing diagonal dot cross a token increment.
        c, b, x, do, beta = (a.repeat((2,) + (1,) * (a.ndim - 1)) for a in (c, b, x, do, beta))
    if case == "dp_step":
        c[1, 0, 0] = 1  # expose the original dP range witness in P=dP*(CB^T)
    g = (inputs["A"] * beta * math.log2(math.e)).cumsum(0)
    args = (c, b, x, do, beta, g)
    cu = torch.tensor([0, len(x)], device="cuda", dtype=torch.int32)
    torch.testing.assert_close(
        mamba2_gate_grad(*args, cu).double(),
        _oracle(*args, [0, len(x)]),
        rtol=2e-5,
        atol=ranges.ATOL,
    )


@pytest.mark.parametrize(
    "operand_exp,beta_exp,delta,a_exp",
    [(60, 120, -400, -116), (-40, -80, 180, 80), (10, -127, 0, 0)],
)
def test_wide_product(operand_exp, beta_exp, delta, a_exp):
    """A finite crossing even when Z*R*beta or exp2(delta) leaves FP32 range alone."""
    from attn_gym.linear._delta_rule.warpdrive.mamba2_gate_grad import mamba2_gate_grad

    c = torch.zeros(2, 1, 128, device="cuda", dtype=torch.bfloat16)
    b = torch.zeros_like(c)
    x = torch.zeros(2, 1, 64, device="cuda", dtype=c.dtype)
    do = torch.zeros_like(x)
    c[1, 0, 0] = b[0, 0, 0] = do[1, 0, 0] = x[0, 0, 0] = 2.0**operand_exp
    a = -(2.0**a_exp)
    beta = torch.tensor([[-(2.0**beta_exp)], [delta * math.log(2) / a]], device="cuda")
    g = (beta * a * math.log2(math.e)).cumsum(0)
    args = (c, b, x, do, beta, g)
    cu = torch.tensor([0, 2], device="cuda", dtype=torch.int32)
    torch.testing.assert_close(
        mamba2_gate_grad(*args, cu).double(), _oracle(*args, [0, 2]), rtol=2e-5, atol=ranges.ATOL
    )


@pytest.mark.parametrize("dtype", [torch.bfloat16, torch.float16])
@pytest.mark.parametrize("exponent,jump", [(15, -160), (-15, 145)])
def test_steep_dense_chunk(dtype, exponent, jump):
    """Every raw product is ordinary; all pairs crossing token 64 see the steep jump."""
    from attn_gym.linear._delta_rule.warpdrive.mamba2_gate_grad import mamba2_gate_grad

    c = torch.zeros(128, 1, 128, device="cuda", dtype=dtype)
    c[:, :, 0] = 2.0**exponent
    x = c[:, :, :64]
    beta = torch.full((128, 1), 1 / 128, device="cuda")
    beta[64] = -jump
    g = (-beta).cumsum(0)
    args = (c, c, x, x, beta, g)
    cu = torch.tensor([0, 128], device="cuda", dtype=torch.int32)
    torch.testing.assert_close(
        mamba2_gate_grad(*args, cu).double(), _oracle(*args, [0, 128]), rtol=2e-5, atol=ranges.ATOL
    )


def test_production_ptx(tmp_path):
    from attn_gym.linear._delta_rule.warpdrive.mamba2_gate_grad import (
        Mamba2GateGrad,
        compile_mamba2_gate_grad,
    )
    from attn_gym.testing.warpdrive import assert_state_pipeline_ptx

    assert_state_pipeline_ptx(tmp_path, compile_mamba2_gate_grad, Mamba2GateGrad("bf16"))


def test_compiles_for_scoped_target(tmp_path):
    from attn_gym.linear._delta_rule.warpdrive.mamba2_gate_grad import (
        Mamba2GateGrad,
        compile_mamba2_gate_grad,
    )
    from attn_gym.warpdrive.cache.target import CompileTarget, compile_target_scope
    from attn_gym.warpdrive.ptx_check import capture_ptx

    # Target the other Blackwell ISA without executing the resulting binary.
    capability = (10, 3) if torch.cuda.get_device_capability() == (10, 0) else (10, 0)
    target = CompileTarget(device_type="cuda", capability=capability)
    with compile_target_scope(target), capture_ptx(tmp_path):
        compile_mamba2_gate_grad.__wrapped__(Mamba2GateGrad("bf16"))
    (ptx,) = tmp_path.glob("*.ptx")
    assert f".target {target.gpu_arch}" in ptx.read_text().splitlines()


def test_gate_chain_rule_against_recurrence():
    """A zero-state chunk has no boundary terms: crossing and dbeta suffice for ddt/dA."""
    from attn_gym.linear._delta_rule.warpdrive.mamba2_gate_grad import mamba2_gate_grad

    t, h = 19, 4
    gen = torch.Generator(device="cuda").manual_seed(82)

    def sample(*shape):
        return torch.randn(shape, device="cuda", generator=gen, dtype=torch.bfloat16)

    c, b = sample(t, 2, 128), sample(2, t, 128).transpose(0, 1)
    x, do = sample(h, t, 64).transpose(0, 1), sample(t, h, 64)
    raw = sample(t, h).double().requires_grad_()
    a = (-sample(h).abs().double()).requires_grad_()
    beta = F.softplus(raw)
    # Its zero-valued leaf isolates the derivative of the write from that of the decay.
    extra_write = torch.zeros_like(beta, requires_grad=True)
    state = torch.zeros(h, 128, 64, device="cuda", dtype=torch.float64)
    loss = 0
    for k in range(t):
        keys = b[k].double().repeat_interleave(2, dim=0)
        state = (a * beta[k]).exp()[:, None, None] * state + (
            (beta[k] + extra_write[k])[:, None] * keys
        )[:, :, None] * x[k].double()[:, None, :]
        query = c[k].double().repeat_interleave(2, dim=0)
        loss += (state * query[:, :, None] * do[k].double()[:, None, :]).sum()
    ddt, da, dbeta = torch.autograd.grad(loss, (raw, a, extra_write))
    # Distinct token strides for the two scalars and the contiguous output.
    step = beta.detach().float().T.contiguous().T
    prefix = (step * a.detach().float() * math.log2(math.e)).cumsum(0)
    g = F.pad(prefix, (0, 1))[:, :h]
    cu = torch.tensor([0, t], device="cuda", dtype=torch.int32)
    cross = mamba2_gate_grad(c, b, x, do, step, g, cu).double()
    torch.testing.assert_close((cross * step).sum(0), da, rtol=5e-5, atol=1e-5)
    torch.testing.assert_close(raw.sigmoid() * (dbeta + a * cross), ddt, rtol=5e-5, atol=1e-5)


def test_slack_tile_needs_int32_token_headroom():
    from attn_gym.linear._delta_rule.warpdrive.mamba2_gate_grad import mamba2_gate_grad

    # A full tile can start past T when the last real sequence ends mid-chunk. The
    # kernel adds this tile's lane before testing it against T. No large allocation
    # is necessary to exercise the shape check.
    tokens = 2**31 - 128
    c = torch.zeros(1, 1, 128, device="cuda", dtype=torch.bfloat16).expand(tokens, 1, 128)
    x = c[..., :64]
    beta = torch.ones(1, 1, device="cuda").expand(tokens, 1)
    cu = torch.tensor([0, 127], device="cuda", dtype=torch.int32)
    with pytest.raises(ValueError, match="int32.*headroom"):
        mamba2_gate_grad(c, c, x, x, beta, beta, cu)


def test_zero_scores_with_large_growth():
    from attn_gym.linear._delta_rule.warpdrive.mamba2_gate_grad import mamba2_gate_grad

    c = torch.zeros(128, 1, 128, device="cuda", dtype=torch.float16)
    x = c[:, :, :64]
    beta = torch.ones(128, 1, device="cuda")
    g = (beta * 3).cumsum(0)
    cu = torch.tensor([0, 128], device="cuda", dtype=torch.int32)
    assert not mamba2_gate_grad(c, c, x, x, beta, g, cu).count_nonzero()


def test_large_diagonal_does_not_cancel_crossing():
    from attn_gym.linear._delta_rule.warpdrive.mamba2_gate_grad import mamba2_gate_grad

    # The enormous token-0 diagonal crosses neither increment; only P[1,0] = -1 remains.
    c = torch.zeros(2, 1, 128, device="cuda", dtype=torch.bfloat16)
    b = torch.zeros_like(c)
    x = torch.zeros(2, 1, 64, device="cuda", dtype=c.dtype)
    do = torch.zeros_like(x)
    c[:, 0, 0], b[0, 0, 0], x[0, 0, 0], do[:, 0, 0] = 1, 1, 1, 1
    c[0, 0, 0] = 2.0**80
    beta = torch.tensor([[-1.0], [0.0]], device="cuda")
    g = torch.zeros_like(beta)
    cu = torch.tensor([0, 2], device="cuda", dtype=torch.int32)
    args = (c, b, x, do, beta, g, cu)
    expected = beta.flip((0,))
    torch.testing.assert_close(mamba2_gate_grad(*args), expected, rtol=0, atol=0)
    graph = torch.cuda.CUDAGraph()
    with torch.cuda.graph(graph):
        got = mamba2_gate_grad(*args)
    # A huge shared prefix does not change the pair decay; computing exp2(g_i) and
    # exp2(-g_j) separately would give 0 * inf instead of 1.
    g.fill_(-1e8)
    graph.replay()
    torch.testing.assert_close(got, expected, rtol=0, atol=0)
    # Same captured launch, now a singleton plus capacity slack: neither token crosses.
    cu[1] = 1
    graph.replay()
    assert not got.count_nonzero()
