"""Range contracts of the warpdrive Mamba2 output scan (``Mamba2Prefill``) outside ordinary
decays: growth from signed steps and writes whose ``dt * x`` alone overflows FP32."""

import math
import re

import pytest
import torch

from attn_gym.linear import chunk_mamba2, paged_chunk_mamba2
from attn_gym.testing.mamba2 import runs_warpdrive

pytestmark = pytest.mark.skipif(not runs_warpdrive(), reason="requires CuTeDSL and SM100")


@pytest.mark.parametrize("step", [-96.0, -320.0], ids=["growth-2^138", "growth-2^462"])
@pytest.mark.parametrize("seed", ["zeros", "absent", "paged"])
@pytest.mark.parametrize("dtype", [torch.bfloat16, torch.float16])
@torch.no_grad()
def test_zero_state_survives_chunk_growth_beyond_fp32(seed, dtype, step):
    # The last token of chunk 1 grows the state by exp(-step): past one FP32 exp2 (2**138), or
    # past three capped factors (2**462, which the steep chunk's in-chunk decays also reach).
    # Everything the growth multiplies is exactly zero and must stay zero instead of
    # 0 * inf = NaN; the only write comes with the growth and then nothing decays it. A BF16
    # seed adds a tiny component (unread by C) whose grown 2**38.5 stays representable; FP16
    # stages the carried state in FP16, which that component would overflow.
    with torch.device("cuda"):
        tokens, heads = 192, 2
        x = torch.zeros(1, tokens, heads, 64, dtype=dtype)
        x[:, 127] = 1
        b = torch.zeros(1, tokens, 1, 128, dtype=dtype)
        b[:, 127, :, 0] = 1
        c = torch.zeros_like(b)
        c[..., 0] = 1
        dt = torch.zeros(x.shape[:3])
        dt[:, 127] = step
        args = (x, dt, -torch.ones(heads), b, c)
        options = {"backend": "warpdrive"}
        tiny = seed == "zeros" and dtype == torch.bfloat16 and step == -96
        if seed == "paged":
            cache = torch.zeros(2, heads, 64, 128)
            y = paged_chunk_mamba2(
                *args, state_cache=cache, state_indices=torch.ones(1, dtype=torch.int32),
                kernel_options=options,
            )  # fmt: skip
            final = cache[1:]
        else:
            initial = torch.zeros(1, heads, 64, 128) if seed == "zeros" else None
            if tiny:
                initial[..., 1] = 2.0**-100
            y, final = chunk_mamba2(
                *args, initial_state=initial, output_final_state=True, kernel_options=options
            )
    expected_y = torch.zeros_like(y)
    expected_y[:, 127:] = step
    torch.testing.assert_close(y, expected_y, rtol=0, atol=0)
    expected_state = torch.zeros_like(final)
    expected_state[..., 0] = step
    if tiny:
        grown = final[..., 1].double()
        expected = torch.full_like(grown, 2.0**-100 * math.exp(96))
        torch.testing.assert_close(grown, expected, rtol=1e-5, atol=0)
        final = final[..., [0, *range(2, 128)]]
        expected_state = expected_state[..., [0, *range(2, 128)]]
    torch.testing.assert_close(final, expected_state, rtol=0, atol=0)


@pytest.mark.parametrize(
    ("dtype", "log2_x", "log2_dt", "log2_decay"),
    [
        pytest.param(torch.bfloat16, 70, 60, 64, id="bf16"),
        pytest.param(torch.float16, 15, 114, 120, id="fp16"),
        pytest.param(torch.bfloat16, 70, 100, 150, id="bf16-steep"),
        # Decaying x first would underflow (2**120 * 2**-270) before dt restores it.
        pytest.param(torch.bfloat16, 120, 120, 270, id="bf16-steep-small-write"),
        # Growth: moving dt's exponent into 2**80 would overflow the factor itself.
        pytest.param(torch.bfloat16, -40, 70, -80, id="bf16-growth"),
    ],
)
@torch.no_grad()
def test_decayed_write_survives_an_overflowing_step_product(dtype, log2_x, log2_dt, log2_decay):
    # x * dt exceeds FP32 (or the decay grows) while the decayed write, x * dt * 2**-log2_decay, is
    # representable in the IO dtype. A small A keeps every log2 gate sum exact in FP32. The
    # next chunk reads the write through the carried state.
    with torch.device("cuda"):
        heads = 2
        x = torch.zeros(1, 128, heads, 64, dtype=dtype)
        x[:, 0] = 2.0**log2_x
        x[:, 0, :, 1] = 0  # its write must stay exactly zero
        b = torch.zeros(1, 128, 1, 128, dtype=dtype)
        b[:, 0, :, 0] = 1
        c = torch.zeros_like(b)
        c[:, 64, :, 0] = 1
        a = torch.full((heads,), -(2.0**-log2_dt))
        dt = torch.zeros(x.shape[:3])
        dt[:, 0] = 2.0**log2_dt  # dt * A = -1
        dt[:, 1] = log2_decay * math.log(2) * 2.0**log2_dt
        y, final = chunk_mamba2(
            x, dt, a, b, c, output_final_state=True, kernel_options={"backend": "warpdrive"}
        )
    # FP64 recurrence on the FP32 step: the write at token 0 decays by token 1's gate only.
    decay = math.exp(dt[0, 1, 0].double().item() * a[0].double().item())
    write = 2.0 ** (log2_x + log2_dt) * decay
    assert write < torch.finfo(dtype).max
    expected_state = torch.zeros_like(final, dtype=torch.float64)
    expected_state[..., 0] = write
    expected_state[..., 1, 0] = 0
    # The write rounds once to the IO dtype before the KV GEMM; the FP32 decay adds a few ulps.
    eps = torch.finfo(dtype).eps
    torch.testing.assert_close(final.double(), expected_state, rtol=eps, atol=0)
    torch.testing.assert_close(y[:, 64].double(), expected_state[..., 0], rtol=2 * eps, atol=0)


def zero_step_beside_growth(dt: torch.Tensor, x: torch.Tensor, b: torch.Tensor, start: int):
    """Fill the 64-token chunk at ``start`` (A = -1) with finite log2 gate sums whose spread
    overflows: a decay of ``2**-3e38``, a zero-step token with the chunk's only nonzero ``x``,
    then two growth steps of ``2**2e38`` in different 32-token columns, so no partial sum of
    the gate scan overflows. The decay to the chunk end is ``+inf`` for the first two tokens."""
    log2 = math.log(2)
    dt[:, start] = 3e38 * log2
    dt[:, [start + 2, start + 40]] = -2e38 * log2
    x[:, start + 1] = 1
    b[:, start + 1, :, 0] = 1


@pytest.mark.parametrize("dtype", [torch.bfloat16, torch.float16])
@torch.no_grad()
def test_zero_step_writes_zero_in_a_chunk_that_splits_its_weights(dtype):
    # Token 0's weight dt * 2**inf overflows, so the whole chunk applies its weights as three
    # factors. Token 1's step is zero: its factor must be zero as well, where folding
    # log2|0| = -inf into its infinite decay exponent gives NaN.
    with torch.device("cuda"):
        x = torch.zeros(1, 128, 2, 64, dtype=dtype)
        b = torch.zeros(1, 128, 1, 128, dtype=dtype)
        c = torch.zeros_like(b)
        c[:, 64:, :, 0] = 1  # the next chunk reads the write through the carried state
        dt = torch.zeros(x.shape[:3])
        zero_step_beside_growth(dt, x, b, 0)
        y, final = chunk_mamba2(
            x, dt, -torch.ones(2), b, c, output_final_state=True,
            kernel_options={"backend": "warpdrive"},
        )  # fmt: skip
    assert not y.any()
    assert not final.any()


@pytest.mark.xfail(
    strict=True,
    raises=AssertionError,
    reason="FP16 narrows each decayed write dt * x to FP16 without a scale before the KV GEMM, "
    "as the Triton kernels do; only B brings it back into range",
)
@torch.no_grad()
def test_fp16_write_beyond_fp16_reaches_a_representable_state():
    # dt * x = 76800 exceeds FP16, B = 2**-10 makes the state entry 75 (exact in FP16).
    with torch.device("cuda"):
        x = torch.zeros(1, 128, 1, 64, dtype=torch.float16)
        x[:, 0] = 256
        b = torch.zeros(1, 128, 1, 128, dtype=x.dtype)
        b[:, 0, :, 0] = 2.0**-10
        c = torch.zeros_like(b)
        c[:, 64, :, 0] = 1
        dt = torch.zeros(x.shape[:3])
        dt[:, 0] = 300
        y, final = chunk_mamba2(
            x, dt, torch.zeros(1), b, c, output_final_state=True,
            kernel_options={"backend": "warpdrive"},
        )  # fmt: skip
    torch.testing.assert_close(final[..., 0], torch.full_like(final[..., 0], 75), rtol=0, atol=0)
    torch.testing.assert_close(y[:, 64], torch.full_like(y[:, 64], 75), rtol=0, atol=0)


@pytest.mark.parametrize("case", ["overflowing-step-product", "growth-2^462"])
@torch.no_grad()
def test_split_prefill_carries_extreme_writes_across_the_piece_boundary(case):
    # The write sits in the last chunk before the 4096-token piece boundary, so the second
    # piece reads it only through its seed.
    # - overflowing-step-product: channel 0's x * dt overflows FP32; its ordinary neighbours
    #   must keep the same rounding in the prefix and the output scan.
    # - growth-2^462: the write comes with a growth step whose in-chunk factors leave FP32;
    #   every grown value is zero and must stay zero.
    with torch.device("cuda"):
        length, heads, read = 8192, 8, 4100
        x = torch.zeros(1, length, heads, 64, dtype=torch.bfloat16)
        b = torch.zeros(1, length, 1, 128, dtype=x.dtype)
        c = torch.zeros_like(b)
        c[:, read, :, 0] = 1
        dt = torch.zeros(x.shape[:3])
        if case == "growth-2^462":
            write = 4095
            a = -torch.ones(heads)
            dt[:, write] = -320.0
            x[:, write] = 1
            expected = torch.full((heads, 64), -320.0, dtype=torch.float64, device="cuda")
        else:
            write = 4096 - 64
            a = torch.full((heads,), -(2.0**-60))
            dt[:, write] = 2.0**60
            dt[:, write + 1] = 64 * math.log(2) * 2.0**60
            x[:, write] = 1
            x[:, write, :, 0] = 2.0**70
            decay = math.exp(dt[0, write + 1, 0].double().item() * a[0].double().item())
            expected = torch.full((heads, 64), 2.0**60 * decay, dtype=torch.float64, device="cuda")
            expected[:, 0] *= 2.0**70
        b[:, write, :, 0] = 1
        y, final = chunk_mamba2(
            x, dt, a, b, c, output_final_state=True, kernel_options={"backend": "warpdrive"}
        )
    eps = torch.finfo(x.dtype).eps
    torch.testing.assert_close(final[0, :, :, 0].double(), expected, rtol=eps, atol=0)
    torch.testing.assert_close(y[0, read].double(), expected, rtol=2 * eps, atol=0)


@pytest.mark.parametrize(
    "limits", [(0.0, 1e38), (1e-05, 0.15), (-2.5, float("inf")), (0, 1)], ids=str
)
def test_step_transform_names_are_valid_compile_names(limits):
    from attn_gym.linear._delta_rule.warpdrive.mamba2_prefill import step_name_suffix

    names = {
        "wd" + step_name_suffix(bias, True, lim, save)
        for bias in (False, True)
        for save in (False, True)
        for lim in (limits, (0.0, float("inf")))
    }
    assert len(names) == 8  # every transform and tape choice names a distinct kernel
    assert all(re.fullmatch(r"[a-z][a-z0-9_]*", name) for name in names), names


def test_implicit_first_state_requires_a_state_operand():
    from attn_gym.linear._delta_rule.warpdrive.mamba2_prefill import Mamba2Prefill

    with pytest.raises(ValueError, match="implicit_first_state requires use_initial_state"):
        Mamba2Prefill(
            "bf16", "fp32", 128, 64, 1, False, True, False, raw_dt=True, implicit_first_state=True
        )
