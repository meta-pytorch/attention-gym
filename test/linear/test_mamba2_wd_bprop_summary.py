# SPDX-License-Identifier: BSD-3-Clause
"""The reverse piece summary: one weighted C/dpre contraction and the FP32 boundary carry."""

import math
from itertools import accumulate, pairwise

import pytest
import torch

pytestmark = pytest.mark.usefixtures("requires_blackwell")


def _table(lengths, heads):
    """Include empty pieces and one unused, invalid row beyond the device work count."""
    rows = []
    for slot, (start, end) in enumerate(pairwise(accumulate(lengths, initial=0))):
        n = (end - start + 127) // 128
        rows.extend([slot, h, 0, n, 0, n, start, end, slot, slot] for h in range(heads))
    count = torch.tensor([len(rows)], dtype=torch.int32, device="cuda")
    return count.new_tensor([*reversed(rows), [-1] * 10]), count


@pytest.mark.parametrize("dtype", [torch.bfloat16, torch.float16])
def test_checked_reverse_summary_and_compile_reuse(dtype):
    from attn_gym.linear._delta_rule.warpdrive.mamba2_bprop_summary import (
        Mamba2BpropSummary,
        compile_mamba2_bprop_summary,
        run_mamba2_bprop_summary,
    )

    name = "fp16" if dtype == torch.float16 else "bf16"
    g = torch.Generator(device="cuda").manual_seed(20)
    op = Mamba2BpropSummary(
        name,
        use_terminal=True,
        has_bias=True,
        dt_softplus=True,
        checked=True,
        alias_check="strict",
        liveness_check="strict",
    )
    compile_mamba2_bprop_summary.cache_clear()
    for lengths, heads, groups in (([0, 1, 127, 129, 641], 4, 2), ([16], 1, 1), ([0, 0], 3, 1)):
        used = sum(lengths)
        tokens = used + 3 if used else 0

        def randn(*shape):
            return torch.randn(shape, device="cuda", generator=g)

        c = randn(tokens, groups, 128).to(dtype)
        dpre = randn(tokens, heads, 64).to(dtype)
        dt = randn(heads, tokens).T  # scalar gate loads do not require head-contiguous dt
        dt -= 2.0
        a = -torch.linspace(0.001, 0.15, heads, device="cuda")
        bias = 0.2 * randn(heads)
        terminal = randn(len(lengths), heads, 64, 128)
        update = torch.full_like(terminal, torch.nan)
        for tensor in (c, dpre, dt):
            tensor[used:] = torch.nan
        items, count = _table(lengths, heads)
        run_mamba2_bprop_summary(
            c, dpre, dt, a, bias, items, count, update,
            terminal=terminal, dt_softplus=True, op=op,
        )  # fmt: skip
        for slot, (start, end) in enumerate(pairwise(accumulate(lengths, initial=0))):
            if start == end:
                torch.testing.assert_close(update[slot], terminal[slot], rtol=0, atol=0)
                continue
            steps = torch.nn.functional.softplus(dt[start:end].double() + bias.double())
            prefix = (steps * a.double()).cumsum(0)
            weights = dpre[start:end].double() * prefix.exp()[..., None]
            feature = c[start:end].double().repeat_interleave(heads // groups, dim=1)
            carry = terminal[slot].double() * prefix[-1].exp()[:, None, None]
            expected = carry + torch.einsum("thp,thn->hpn", weights, feature)
            # The weighted 16-bit operand rounds once. The absolute-dot budget also applies
            # near cancellation, where a relative elementwise tolerance is not meaningful.
            bound = torch.einsum("thp,thn->hpn", weights.abs(), feature.abs())
            bound = torch.finfo(dtype).eps * bound + 1e-5 * carry.abs()
            error = (update[slot].double() - expected).abs()
            assert (error <= bound).all()
            assert error.norm() <= torch.finfo(dtype).eps * expected.norm()
    assert compile_mamba2_bprop_summary.cache_info().currsize == 1
    from attn_gym.testing.warpdrive import assert_checked_pipeline

    assert_checked_pipeline(op, tma=("c", "raw"))


@pytest.mark.parametrize("dtype", [torch.bfloat16, torch.float16])
def test_extreme_weighted_operand_and_carry(dtype):
    from attn_gym.linear._delta_rule.warpdrive.mamba2_bprop_summary import (
        run_mamba2_bprop_summary,
    )

    # One one-token piece per case. Each tests a distinct intermediate that would
    # underflow/overflow even though the requested state-gradient element fits in FP32.
    decay, feature = (-170, 120) if dtype == torch.bfloat16 else (-29, 15)
    powers = [decay, 20, -155, 150, 400]
    dt = torch.tensor(powers, dtype=torch.float32, device="cuda")[:, None] * -math.log(2)
    h = 1
    a = dt.new_full((h,), -1.0)
    c = torch.zeros(len(powers), h, 128, dtype=dtype, device="cuda")
    dpre = torch.zeros_like(c[:, :, :64], memory_format=torch.contiguous_format)
    terminal = dt.new_zeros((len(powers), h, 64, 128))
    c[0], dpre[0] = 2.0**feature, 2.0**-8  # weighted dpre below the I/O type's minimum
    c[1], dpre[1] = 2.0**-10, 1024.0  # weighted dpre too large for FP16
    terminal[2], terminal[3] = 2.0**79, 2.0**-100  # single FP32 exp2 returns zero / inf
    # Slot 4 stays exactly zero: its overflowing positive transition must not produce 0*inf.
    update = torch.full_like(terminal, torch.nan)
    items, count = _table([1] * len(powers), h)
    run_mamba2_bprop_summary(c, dpre, dt, a, None, items, count, update, terminal=terminal)
    expected = terminal.double() + dpre.double()[:, :, :, None] * c.double()[:, :, None, :]
    expected *= (-dt.double()).exp()[:, :, None, None]
    torch.testing.assert_close(update.double(), expected, atol=0, rtol=2e-4)


@pytest.mark.parametrize(
    ("dtype", "c0", "dpre0", "dpre1", "growth"),
    [(torch.float16, 1.0, 2.0**-8, 1024.0, 10), (torch.bfloat16, 2.0**-120, 2.0**60, 2.0**110, 0)],
)
def test_one_large_row_does_not_flush_a_representable_small_row(dtype, c0, dpre0, dpre1, growth):
    from attn_gym.linear._delta_rule.warpdrive.mamba2_bprop_summary import (
        run_mamba2_bprop_summary,
    )

    dt = torch.tensor([[0.0], [-growth * math.log(2)]], device="cuda")
    a = dt.new_full((1,), -1.0)
    c = torch.zeros(2, 1, 128, dtype=dtype, device="cuda")
    dpre = torch.zeros_like(c[:, :, :64], memory_format=torch.contiguous_format)
    c[0, 0, 0], c[1, 0, 1] = c0, 1.0
    dpre[0], dpre[1] = dpre0, dpre1
    items, count = _table([2], 1)
    update = dt.new_full((1, 1, 64, 128), torch.nan)
    run_mamba2_bprop_summary(c, dpre, dt, a, None, items, count, update)
    expected = torch.zeros_like(update)
    expected[..., 0], expected[..., 1] = c0 * dpre0, dpre1 * 2**growth
    torch.testing.assert_close(update, expected, atol=0, rtol=2e-4)


def test_production_ptx(tmp_path):
    from attn_gym.linear._delta_rule.warpdrive.mamba2_bprop_summary import (
        Mamba2BpropSummary,
        compile_mamba2_bprop_summary,
    )
    from attn_gym.testing.warpdrive import assert_state_pipeline_ptx

    assert_state_pipeline_ptx(tmp_path, compile_mamba2_bprop_summary, Mamba2BpropSummary("bf16"))


def test_bf16_normalized_mma_sum_leaves_room_for_the_reduction():
    """Unit-normalized dpre would sum 128 * 2**121 in FP32, before undoing 2**155."""
    from attn_gym.linear._delta_rule.warpdrive.mamba2_bprop_summary import (
        run_mamba2_bprop_summary,
    )

    dt = torch.zeros(128, 1, device="cuda")
    dt[0] = 155 * math.log(2)
    a = dt.new_full((1,), -1.0)
    c = torch.full((128, 1, 128), 2.0**121, device="cuda", dtype=torch.bfloat16)
    dpre = torch.ones_like(c[:, :, :64], memory_format=torch.contiguous_format)
    update = dt.new_full((1, 1, 64, 128), torch.nan)
    items, count = _table([128], 1)
    run_mamba2_bprop_summary(c, dpre, dt, a, None, items, count, update)
    expected = math.exp(-float(dt[0])) * 128 * 2.0**121
    torch.testing.assert_close(update, torch.full_like(update, expected), atol=0, rtol=2e-4)
