"""Gate-partial finalization through the registered Mamba2 training operator."""

import pytest
import torch

from attn_gym.linear import chunk_mamba2
from attn_gym.testing.mamba2 import make_mamba2_inputs, runs_warpdrive

pytestmark = pytest.mark.skipif(not runs_warpdrive(), reason="requires CuTeDSL and SM100")


def test_row_dot_widens_step_product_before_parameter_reduction():
    # With no writes, y = C * S0 * exp(A * dt) in the sole live channel. The row dot
    # dy*y fits in FP32; the derivative of a double parameter, dt*dy*y, does not.
    with torch.device("cuda"):
        x = torch.zeros(1, 1, 1, 64, dtype=torch.bfloat16)
        b = torch.zeros(1, 1, 1, 128, dtype=x.dtype)
        c = b.clone()
        c[..., 0] = 2.0**20
        seed = torch.zeros(1, 1, 64, 128)
        seed[..., 0, 0] = 2.0**20
        dt = torch.full((1, 1, 1), 2.0**70)
        a = torch.zeros(1, dtype=torch.float64, requires_grad=True)
    y, _ = chunk_mamba2(
        x,
        dt,
        a,
        b,
        c,
        initial_state=seed,
        kernel_options={"backend": "warpdrive", "bwd_direct_gate_grad": False},
    )
    (da,) = torch.autograd.grad(y[..., 0].sum(), a, y.new_tensor(2.0**20))
    assert da.item() == 2.0**130


def test_gate_finalizers_reuse_binaries_across_token_and_piece_counts(triton_compiles):
    # The last pack also crosses the old 256-partial-row reduction-tree boundary.
    for tokens, sequences in [(1, 1), (16, 16), (271, 257)]:
        inputs = make_mamba2_inputs(1, tokens, heads=8, groups=2, state_dim=128)
        inputs["dt"].requires_grad_()
        # A piece per sequence (including empties) with the same transforms and model dims.
        cu = torch.zeros(sequences + 1, dtype=torch.int32, device="cuda")
        cu[-1] = tokens
        y, _ = chunk_mamba2(
            **inputs, cu_seqlens=cu, dt_softplus=True, kernel_options={"backend": "warpdrive"}
        )
        (ddt,) = torch.autograd.grad(y, inputs["dt"], torch.ones_like(y))
        assert torch.isfinite(ddt).all()
    for name in ("_finish_gate_kernel", "mamba2_gate_bwd_kernel", "_finish_parameters"):
        assert triton_compiles[name] == 1, (name, triton_compiles)
