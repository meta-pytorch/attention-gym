"""Warpdrive Mamba2 prefill contracts for the inference scan and its optional training tapes."""

import pytest
import torch

from attn_gym.linear import chunk_mamba2, paged_chunk_mamba2
from attn_gym.linear.mamba2.impl.warpdrive import chunk_forward_warpdrive
from attn_gym.testing.kda import cumulative_sequence_offsets
from attn_gym.testing.mamba2 import fp64_reference, make_mamba2_inputs, runs_warpdrive

from .test_mamba2_warpdrive import _assert_close

pytestmark = pytest.mark.skipif(not runs_warpdrive(), reason="requires CuTeDSL and SM100")


@torch.no_grad()
def test_prefill_tapes_respect_value_tiles_and_write_start():
    from attn_gym.linear._delta_rule.warpdrive.common import HEAD, WRITE_START, uncut_work_items
    from attn_gym.linear._delta_rule.warpdrive.mamba2_prefill import (
        Mamba2Prefill,
        compile_mamba2_prefill,
    )
    from attn_gym.linear._delta_rule.warpdrive.ragged import new_tma_slots
    from attn_gym.linear.mamba2.api import resolve_dt

    tokens, heads = 83, 2
    inputs = make_mamba2_inputs(1, tokens, heads=heads, groups=1, head_dim=128, state_dim=64)
    c, b, x, raw, z = (inputs[name][0] for name in ("C", "B", "x", "dt", "z"))
    a, bias = inputs["A"], inputs["dt_bias"]
    skip = inputs["D"][:, None].expand_as(x[0])
    cu = cumulative_sequence_offsets([tokens])
    # One exactly representable write, then only reads: check the FP32 residual, not its
    # activation-dtype rounding. Each skip is an FMA with the same carried state.
    limits = (0.05, 0.5)
    a.zero_()
    raw[0].fill_(10)
    b.zero_()
    b[0, :, 0] = 1
    c.zero_()
    c[..., 0] = 1
    ungated = (x.double() * skip + 0.5 * x[0].double()).float()

    items, count = uncut_work_items(cu, heads, tiles_per_head=2, b_t=64, dstate_dst=False)
    # Only tile 0 owns the shared step tape. Give it a warmup chunk that tile 1 *does* write:
    # a stray step store from either tile, and an early pre-gate store by tile 0, become visible.
    items[:, WRITE_START] = (items[:, HEAD] % 2 == 0).int()
    pre = torch.full_like(x, torch.nan, dtype=torch.float32)
    steps = raw.new_full((heads, tokens), torch.nan).mT
    op = Mamba2Prefill(
        "bf16", "fp32", 64, 64, 2, False, False, False, has_skip=True, has_out_gate=True,
        save_pre_gate=True, raw_dt=True, dt_softplus=True, dt_limit=limits,
        has_dt_bias=True, save_dt=True,
    )  # fmt: skip
    compile_mamba2_prefill(op)(
        c, b, x, raw, a, torch.empty_like(x), None, None, items, count, cu.new_zeros(2),
        new_tma_slots(op.tma_slot_rows(heads), x.device), skip, z, pre, bias, steps, len(items),
    )  # fmt: skip

    assert pre[:64, :, :64].isnan().all() and steps[:64].isnan().all()
    torch.testing.assert_close(pre[64:], ungated[64:], rtol=0, atol=0)
    torch.testing.assert_close(pre[:64, :, 64:], ungated[:64, :, 64:], rtol=0, atol=0)
    torch.testing.assert_close(steps[64:], resolve_dt(raw[64:], bias, True, limits))


@torch.no_grad()
def test_prepared_prefill_accepts_per_head_broadcast_skip():
    from attn_gym.linear._delta_rule.warpdrive.drivers.mamba2 import mamba2_forward

    with torch.device("cuda"):
        x = torch.ones(17, 3, 64, dtype=torch.bfloat16)
        bc = torch.zeros(17, 1, 128, dtype=x.dtype)
        dt = torch.zeros(17, 3)
        cu = torch.tensor([0, 17], dtype=torch.int32)
        skip = torch.arange(1, 4, dtype=torch.float32)[:, None].expand(3, 64)
        y, _ = mamba2_forward(bc, bc, x, dt, dt, cu, skip=skip)
        torch.testing.assert_close(y, skip.to(x.dtype).expand_as(y), rtol=0, atol=0)


@pytest.mark.parametrize("op", ["chunk", "paged"])
@pytest.mark.parametrize("dtype", [torch.bfloat16, torch.float16])
@torch.no_grad()
def test_gated_prefill_preserves_representable_negative_tail(op, dtype):
    # silu(-100) is subnormal in FP32. A large FP32 skip makes the product normal even in FP16.
    inputs = make_mamba2_inputs(1, 1, heads=1, groups=1, state_dim=128, dtype=dtype)
    inputs["x"].fill_(1)
    inputs["z"].fill_(-100)
    inputs["D"].fill_(2.0**126)
    inputs["B"].zero_()
    expected, _ = fp64_reference(inputs)
    expected = expected.to(dtype)
    assert (expected.abs() >= torch.finfo(dtype).tiny).all()
    if op == "paged":
        with torch.device("cuda"):
            actual = paged_chunk_mamba2(
                **inputs,
                state_cache=torch.zeros(2, 1, 64, 128),
                state_indices=torch.ones(1, dtype=torch.int32),
                kernel_options={"backend": "warpdrive"},
            )
    else:
        actual, _ = chunk_forward_warpdrive(**inputs)
    torch.testing.assert_close(actual, expected, rtol=0, atol=0)


@pytest.mark.parametrize("op", ["chunk", "paged"])
@pytest.mark.parametrize(
    ("dtype", "skip", "bias", "softplus", "limits", "longest"),
    [
        (torch.bfloat16, None, False, True, (0.06, 0.15), 131),
        (torch.float16, "head", True, True, (0.0, float("inf")), 32771),
        (torch.float16, "channel", True, False, (0.01, 0.07), 131),
        (torch.bfloat16, "head", False, False, (0.0, float("inf")), 131),
    ],
    ids=["clamped-softplus", "long-biased-softplus", "clamped-linear", "signed"],
)
@torch.no_grad()
def test_ragged_prefill_transforms_and_resumes(op, dtype, skip, bias, softplus, limits, longest):
    lengths = (1, 0, longest, 7)
    inputs = make_mamba2_inputs(1, sum(lengths) + 3, heads=4, groups=2, state_dim=128, dtype=dtype)
    if skip is None:
        inputs.pop("D")
    elif skip == "channel":
        inputs["D"] = inputs["D"][:, None] * torch.arange(1, 65, device="cuda")[None, :] / 64
    if not bias:
        inputs.pop("dt_bias")
    if not softplus:
        inputs["dt"] = (inputs["dt"] + 2) / 4
    inputs["A"] *= 1.0 / longest  # Keep incoming state visible across piece boundaries.
    for key in ("x", "B", "C", "dt", "z"):
        inputs[key][:, sum(lengths) :] = torch.nan
    kwargs = {
        "dt_softplus": softplus,
        "dt_limit": limits,
        "cu_seqlens": cumulative_sequence_offsets(lengths),
    }
    initial = torch.randn(len(lengths), 4, 64, 128, device="cuda")
    initial[-1] = 0
    if op == "paged":
        # The last slot is fresh despite its NaNs; the empty sequence resumes from slot 1.
        routes = torch.tensor([3, 1, 4, 2], device="cuda", dtype=torch.int32)
        pool = initial.new_full((6, 4, 64, 128), torch.nan)
        pool[routes[:-1].long()] = initial[:-1]
        y = paged_chunk_mamba2(
            **inputs,
            **kwargs,
            state_cache=pool,
            state_indices=routes,
            has_initial_state=torch.tensor([True, True, True, False], device="cuda"),
            kernel_options={"backend": "warpdrive"},
        )
        final = pool[routes.long()]
        assert pool[[0, 5]].isnan().all()
    else:
        y, final = chunk_forward_warpdrive(
            **inputs, **kwargs, initial_state=initial, output_final_state=True
        )
    oracle = inputs | {"initial_state": initial}
    high_y, high_state = fp64_reference(oracle, **kwargs, output_final_state=True)
    low_y, low_state = chunk_mamba2(**oracle, **kwargs, output_final_state=True, impl="reference")
    active = slice(0, sum(lengths))  # Output beyond the terminal offset is unspecified.
    _assert_close(y[:, active], high_y[:, active], low_y[:, active], "output", dtype)
    _assert_close(final, high_state, low_state, "final state", dtype)
    torch.testing.assert_close(final[1], initial[1], atol=0, rtol=0)
