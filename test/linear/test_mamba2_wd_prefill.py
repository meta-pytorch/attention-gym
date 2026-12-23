"""Warpdrive Mamba2 prefill contracts for the inference scan and its optional training tapes."""

import math
from functools import partial

import pytest
import torch

from attn_gym.linear import chunk_mamba2, paged_chunk_mamba2
from attn_gym.testing.kda import cumulative_sequence_offsets
from attn_gym.testing.mamba2 import fp64_reference, make_mamba2_inputs, runs_warpdrive

from .test_mamba2_warpdrive import _assert_close

pytestmark = pytest.mark.skipif(not runs_warpdrive(), reason="requires CuTeDSL and SM100")


warpdrive_chunk = partial(chunk_mamba2, kernel_options={"backend": "warpdrive"})


@pytest.mark.parametrize("dtype", [torch.float16, torch.bfloat16, torch.float64])
@torch.no_grad()
def test_split_prefill_normalizes_dense_seed(dtype):
    from attn_gym.linear.mamba2.impl.warpdrive import chunk_forward_warpdrive

    # Every read sees the seed, including the first read of the second piece. Returning the
    # untouched seed tensor would have the wrong dtype (and require a different FFI signature).
    with torch.device("cuda"):
        length, heads = 8192, 64
        x = torch.zeros(1, length, heads, 64, dtype=torch.bfloat16)
        c = torch.zeros(1, length, 8, 128, dtype=x.dtype)
        c[..., 0] = 1
        seed = torch.zeros(1, heads, 64, 128, dtype=dtype)
        seed[..., 0] = torch.arange(1, heads + 1)[:, None]
        args = (x, torch.zeros(x.shape[:3]), -torch.ones(heads), c, c)
        for forward in (warpdrive_chunk, chunk_forward_warpdrive):
            y, final = forward(*args, initial_state=seed, output_final_state=True)
            torch.testing.assert_close(final, seed.float(), rtol=0, atol=0)
            expected = seed[..., 0].to(x.dtype)[:, None].expand_as(y)
            torch.testing.assert_close(y, expected, rtol=0, atol=0)


@torch.no_grad()
def test_split_prefill_uses_wide_uncut_abi_for_large_singleton_stride():
    from attn_gym.linear._delta_rule.warpdrive.drivers.mamba2 import mamba2_forward

    with torch.device("cuda"):
        x = torch.ones(8192, 1, 64, dtype=torch.bfloat16)
        bc = torch.zeros(8192, 1, 128, dtype=x.dtype)
        skip = torch.arange(64, dtype=torch.float32).as_strided((1, 64), (2**32, 1))
        y, _ = mamba2_forward(
            bc, bc, x, None, torch.zeros(8192, 1), torch.tensor([0, 8192], dtype=torch.int32),
            a=-torch.ones(1), skip=skip, split=True,
        )  # fmt: skip
        torch.testing.assert_close(y, skip.to(x.dtype).expand_as(y), rtol=0, atol=0)


@torch.no_grad()
def test_skewed_prefill_bounds_direct_prefixes_per_sequence():
    from attn_gym.linear._delta_rule.warpdrive.bundles.mamba2_chain import Mamba2Chain
    from attn_gym.linear._delta_rule.warpdrive.drivers.plan import PieceTable
    from attn_gym.linear._delta_rule.wd_support import NO_DT_LIMIT

    lengths = (1, 0, 1025, 7)
    heads = 2
    cu = cumulative_sequence_offsets(lengths)
    inputs = make_mamba2_inputs(1, sum(lengths), heads=heads, groups=1, state_dim=128)
    c, b, x, dt = (inputs[name][0] for name in ("C", "B", "x", "dt"))
    chain = Mamba2Chain.allocate(cu, heads, PieceTable(2 * len(lengths)), mode="prefix")
    chain._prepare(c, b, x, dt, inputs["A"], None, cu, None, dt_softplus=True, dt_limit=NO_DT_LIMIT)
    # With only a pack-wide cap, the long sequence borrows slots from its short neighbors
    # and scans its prefix more than once. main_rows counts one work item per piece and head.
    assert chain.buffers["main_rows"].diff().tolist() == [heads, heads, 2 * heads, heads]


@torch.no_grad()
def test_prefill_tapes_respect_value_tiles_and_write_start():
    from attn_gym.linear._delta_rule.warpdrive.common import HEAD, WRITE_START, uncut_work_items
    from attn_gym.linear._delta_rule.warpdrive.mamba2_prefill import (
        Mamba2Prefill,
        compile_mamba2_prefill,
    )
    from attn_gym.linear.mamba2.api import resolve_dt
    from attn_gym.warpdrive.primitives.ragged_tma import new_tma_slots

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


@torch.no_grad()
def test_compiled_no_grad_prefill_splits_with_trainable_inputs(fresh_compile_cache):
    from attn_gym.linear._delta_rule.warpdrive.bundles.mamba2_prefix import (
        compile_mamba2_prefix_entries,
    )

    # Inference is a property of this call, not of the parameters: a model's inputs can
    # still carry requires_grad under no_grad, including when Dynamo traces its public op.
    inputs = make_mamba2_inputs(1, 8192, heads=2, groups=1, state_dim=128)
    inputs.pop("z")
    inputs["x"].requires_grad_()
    compile_mamba2_prefix_entries.cache_clear()
    compiled = torch.compile(warpdrive_chunk, fullgraph=True)
    y, state = compiled(**inputs, dt_softplus=True, output_final_state=True)
    assert compile_mamba2_prefix_entries.cache_info().currsize == 1
    expected_y, expected_state = warpdrive_chunk(**inputs, dt_softplus=True, output_final_state=True)
    torch.testing.assert_close(y, expected_y, rtol=0, atol=0)
    torch.testing.assert_close(state, expected_state, rtol=0, atol=0)


@torch.no_grad()
def test_prefix_and_scan_reuse_compiles_across_runtime_shapes():
    from attn_gym.linear._delta_rule.warpdrive.bundles.mamba2_prefix import (
        compile_mamba2_prefix_entries,
    )
    from attn_gym.linear._delta_rule.warpdrive.mamba2_prefill import compile_mamba2_prefill

    kernels = (compile_mamba2_prefix_entries, compile_mamba2_prefill)
    for kernel in kernels:
        kernel.cache_clear()
    cases = ((1, 8193, 1), (2, 8192, 16), (3, 8195, 3))
    for batch, tokens, heads in cases:
        inputs = make_mamba2_inputs(batch, tokens, heads=heads, groups=1, state_dim=128)
        y, final = warpdrive_chunk(**inputs, dt_softplus=True, output_final_state=True)
        assert y.isfinite().all() and final.isfinite().all()
    for kernel in kernels:
        info = kernel.cache_info()
        assert info.currsize == 1 and info.hits + info.misses == len(cases), info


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
        actual, _ = warpdrive_chunk(**inputs)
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
        y, final = warpdrive_chunk(**inputs, **kwargs, initial_state=initial, output_final_state=True)
    oracle = inputs | {"initial_state": initial}
    high_y, high_state = fp64_reference(oracle, **kwargs, output_final_state=True)
    low_y, low_state = chunk_mamba2(**oracle, **kwargs, output_final_state=True, impl="reference")
    active = slice(0, sum(lengths))  # Output beyond the terminal offset is unspecified.
    _assert_close(y[:, active], high_y[:, active], low_y[:, active], "output", dtype)
    _assert_close(final, high_state, low_state, "final state", dtype)
    torch.testing.assert_close(final[1], initial[1], atol=0, rtol=0)


@pytest.mark.parametrize(("length", "dtype"), [(8192, torch.float16), (32768, torch.bfloat16)])
@torch.no_grad()
def test_long_prefill_propagates_every_piece_carry(length, dtype):
    # With A=0 and B=C=e0 the FP64 state is the seed plus the sum of dt*x. A write every
    # 257 tokens spans unaligned chunks and survives every piece boundary. Partial sums stay
    # exactly representable, so not even one missing write can hide in a tolerance.
    with torch.device("cuda"):
        heads, dim = 64, 64
        x = torch.zeros(1, length, heads, dim, dtype=dtype)
        x[:, ::257, :, ::2] = 1
        x[:, ::257, :, 1::2] = -1
        projection = torch.zeros(1, length, 8, 128, dtype=dtype)
        projection[..., 0] = 1
        h = torch.arange(heads)
        # softplus(-4 + bias) is below 1/2 on even heads and above 1 on odd heads.
        bias = 4.75 * (h % 2)
        step = 0.5 + 0.5 * (h % 2)
        seed = torch.zeros(1, heads, dim, 128)
        seed[..., 0] = (h % 4 + 1)[:, None]
        seed[:, :, 1::2].neg_()
        y, final = warpdrive_chunk(
            x,
            torch.full((1, length, heads), -4.0),
            torch.zeros(heads),
            projection,
            projection,
            z=torch.full_like(x, 64),
            initial_state=seed,
            output_final_state=True,
            dt_bias=bias,
            dt_softplus=True,
            dt_limit=(0.5, 1.0),
        )
        count = (torch.arange(length) // 257 + 1).double()
        state = h % 4 + 1 + count[:, None] * step.double()
        read = (state * torch.nn.functional.silu(torch.tensor(64.0, dtype=torch.float64))).to(dtype)
        for channels, sign in ((slice(None, None, 2), 1), (slice(1, None, 2), -1)):
            actual = y[0, :, :, channels]
            assert torch.equal(actual, (sign * read[:, :, None]).expand_as(actual))
        expected_state = torch.zeros_like(seed)
        expected_state[:, :, ::2, 0] = state[-1, :, None].float()
        expected_state[:, :, 1::2, 0] = -state[-1, :, None].float()
        torch.testing.assert_close(final, expected_state, rtol=0, atol=0)


def piece_boundary_cases(reason: str):
    return pytest.mark.parametrize(
        "heads,training",
        [
            pytest.param(64, False, id="inference-H64"),
            pytest.param(8, False, id="inference-H8"),
            pytest.param(
                8,
                True,
                id="training-H8",
                marks=pytest.mark.xfail(strict=True, raises=AssertionError, reason=reason),
            ),
        ],
    )


def require_training_piece_boundary(x: torch.Tensor) -> None:
    from attn_gym.linear._delta_rule.warpdrive.drivers.mamba2_plan import mamba2_chain_plan
    from attn_gym.linear._delta_rule.warpdrive.drivers.plan import PieceTable

    batch, tokens, heads, _ = x.shape
    plan = mamba2_chain_plan(batch * tokens, batch, heads, x.device, backward=False)
    if plan.chain != PieceTable(16 * batch):
        pytest.skip("the training range regression requires the natural 16-piece plan")


@piece_boundary_cases("the 128-token training summary narrows a decayed write before B restores it")
@pytest.mark.parametrize(
    ("dtype", "step", "x_value", "b_value", "c_value"),
    [(torch.float16, 0.15, 8.0, 2**14, 2**10), (torch.bfloat16, 0.8, 1.0, 2**30, 2**30)],
)
def test_piece_seed_preserves_a_representable_decayed_write(dtype, step, x_value, b_value, c_value, heads, training):
    # A single write falls 128 tokens before a piece boundary. Narrowing dt*x after
    # 127 decay steps loses the write before B can amplify it; narrowing after 63 does not.
    with torch.device("cuda"), torch.set_grad_enabled(training):
        boundary = 4096
        x = torch.zeros(1, 2 * boundary, heads, 64, dtype=dtype)
        if training:
            require_training_piece_boundary(x)
        b = torch.zeros(1, 2 * boundary, 8, 128, dtype=dtype)
        c = torch.zeros_like(b)
        x[:, boundary - 128] = x_value
        b[:, boundary - 128, :, 0] = b_value
        c[:, boundary, :, 0] = c_value
        dt = torch.full(x.shape[:3], step)
        y, _ = chunk_mamba2(
            x,
            dt,
            -torch.ones(heads),
            b,
            c,
            z=torch.full_like(x, 64, requires_grad=training),
            kernel_options={"backend": "warpdrive"},
        )
    # FP64 recurrence with exactly the FP32 input step. At z=64, silu(z) rounds to 64.
    dt0 = dt[0, 0, 0].item()
    expected = (dt0 * x_value * b_value) * math.exp(-128 * dt0) * c_value * 64
    actual = y[:, boundary].double()
    # The write operand, carried state operand, and output each round once to IO precision.
    torch.testing.assert_close(actual, torch.full_like(actual, expected), rtol=2 * torch.finfo(dtype).eps, atol=0)


@torch.no_grad()
def test_unseeded_prefill_starts_without_a_state_accumulator():
    # An absent seed contributes nothing. Materializing zero and rescaling it by the
    # first chunk's exp(96) instead would create NaNs before the second chunk.
    with torch.device("cuda"):
        x = torch.zeros(1, 8192, 4, 64, dtype=torch.bfloat16)
        b = torch.zeros(1, 8192, 1, 128, dtype=x.dtype)
        dt = torch.zeros(x.shape[:3])
        dt[:, :64] = -1.5
        y, final = chunk_mamba2(
            x,
            dt,
            -torch.ones(4),
            b,
            torch.ones_like(b),
            z=torch.ones_like(x),
            output_final_state=True,
            kernel_options={"backend": "warpdrive"},
        )
    assert not y.any()
    assert not final.any()


@piece_boundary_cases("the training piece summary combines opposing out-of-range FP32 terms")
def test_seeded_prefill_cancellation_survives_large_growth(heads, training):
    # In FP64 exp(-2^-100) rounds to one. The first write cancels the seed exactly, then
    # there are no more writes. Each chunk's growth is finite, but constructing the piece
    # as a zero-seed update plus a scaled seed produces -exp(192) + exp(192) = NaN in FP32.
    with torch.device("cuda"), torch.set_grad_enabled(training):
        x = torch.zeros(1, 8192, heads, 64, dtype=torch.bfloat16)
        if training:
            require_training_piece_boundary(x)
        b = torch.zeros(1, 8192, 8, 128, dtype=x.dtype)
        c = torch.zeros_like(b)
        x[:, 0] = -1
        b[:, 0, :, 0] = 1
        c[..., 0] = 1
        initial = torch.zeros(1, heads, 64, 128)
        initial[..., 0] = 1
        dt = torch.zeros(x.shape[:3])
        dt[:, 0] = 1
        for begin in (128, 256, 384):
            dt[:, begin : begin + 64] = -(2.0**100)
        y, final = chunk_mamba2(
            x,
            dt,
            torch.full((heads,), -(2.0**-100)),
            b,
            c,
            z=torch.ones_like(x, requires_grad=training),
            initial_state=initial,
            output_final_state=True,
            kernel_options={"backend": "warpdrive"},
        )
    assert not y.any()
    assert not final.any()
