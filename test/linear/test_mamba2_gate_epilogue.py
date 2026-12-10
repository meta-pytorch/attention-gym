"""FP16 rounding in the gate backward epilogue shared by Triton and warpdrive."""

import pytest
import torch

from attn_gym.linear import chunk_mamba2
from attn_gym.testing.mamba2 import make_mamba2_inputs, runs_warpdrive

pytestmark = pytest.mark.skipif(not torch.cuda.is_available(), reason="requires CUDA")
BACKENDS = [
    "fused",
    pytest.param(
        "warpdrive", marks=pytest.mark.skipif(not runs_warpdrive(), reason="needs SM100")
    ),
]


@pytest.mark.parametrize("backend", BACKENDS)
@pytest.mark.parametrize("per_channel", [True, False])
def test_fp16_gate_keeps_subnormal_fp32_skip_gradient(backend, per_channel):
    inputs = make_mamba2_inputs(1, 1, heads=1, groups=1, state_dim=128, dtype=torch.float16)
    inputs["x"].fill_(1)
    inputs["z"].fill_(-100)
    inputs["D"] = inputs["dt"].new_zeros((1, 64) if per_channel else (1,), requires_grad=True)
    y, _ = chunk_mamba2(**inputs, dt_softplus=True, kernel_options={"backend": backend})
    # One live channel makes the subnormal witness independent of the channel reduction tree.
    dy = torch.zeros_like(y)
    dy[..., 0] = 1
    (d_skip,) = torch.autograd.grad(y, inputs["D"], dy)
    z = inputs["z"][0, 0].double()
    expected = (dy[0, 0] * z * torch.sigmoid(z)).float()
    fp32 = torch.finfo(torch.float32)
    assert expected[..., 0].ne(0).all() and (expected.abs() < fp32.tiny).all()
    torch.testing.assert_close(
        d_skip, expected if per_channel else expected[:, 0], atol=fp32.tiny * fp32.eps, rtol=0
    )


@pytest.mark.parametrize("backend", BACKENDS)
@pytest.mark.parametrize("per_channel", [True, False])
def test_fp16_skip_terms_round_before_row_reduction(backend, per_channel):
    inputs = make_mamba2_inputs(1, 32, heads=4, groups=1, state_dim=128, dtype=torch.float16)
    # At z=32.09375 the FP32 sigmoid is exactly one. Two live terms suffice to
    # distinguish rounding each three-factor product from contracting the sum with an FMA.
    inputs["z"].fill_(32.09375)
    inputs["D"] = inputs["dt"].new_zeros((4, 64) if per_channel else (4,), requires_grad=True)
    generator = torch.Generator(device="cuda").manual_seed(4321)
    dy = torch.randn_like(inputs["x"], generator=generator)
    dy[:, 1:16] = 0.0
    dy[:, 17:] = 0.0
    if not per_channel:
        dy[..., 1:] = 0.0
    result, _ = chunk_mamba2(**inputs, dt_softplus=True, kernel_options={"backend": backend})
    (d_skip,) = torch.autograd.grad(result, inputs["D"], dy)
    products = (dy.double() * inputs["x"].double() * inputs["z"].double()).float()
    expected = products[0, 0] + products[0, 16]
    torch.testing.assert_close(d_skip, expected if per_channel else expected[:, 0], rtol=0, atol=0)
