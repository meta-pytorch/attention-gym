"""Optional losses, epilogues and padding through the public 128-token warpdrive backward."""

from functools import partial

import pytest
import torch

from attn_gym.linear import chunk_mamba2
from attn_gym.testing.kda import cumulative_sequence_offsets
from attn_gym.testing.mamba2 import fp64_reference, make_mamba2_inputs, runs_warpdrive

from .test_mamba2_fused import (
    GRADIENT_TOLERANCE,
    assert_close_to_reference,
    assert_gradients_match_reference,
    random_state,
)

pytestmark = pytest.mark.skipif(not runs_warpdrive(), reason="requires CuTeDSL and SM100")
warpdrive = partial(chunk_mamba2, kernel_options={"backend": "warpdrive"})
TOKEN_INPUTS = ("x", "dt", "B", "C", "z")


def set_padding(inputs, dy, active, *, poison):
    for value in (dy, *(inputs[k] for k in TOKEN_INPUTS if k in inputs)):
        value[:, active::2] = torch.nan if poison else 0
        value[:, active + 1 :: 2] = torch.inf if poison else 0


def test_terminal_state_only_backward():
    # No y cotangent: C, D and z contribute exactly zero. A nonzero seed and terminal
    # cotangent still drive the scan, including passing dstate through an empty sequence.
    inputs = make_mamba2_inputs(1, 1, heads=2, groups=1, state_dim=128, dtype=torch.float16)
    inputs["A"].zero_()
    inputs["dt"].fill_(0.5)
    inputs["dt_bias"].fill_(0.25)
    inputs["initial_state"] = random_state(2, 2, 64, 128).sign_()
    inputs["x"].sign_()
    inputs["B"].sign_()
    kwargs = {"cu_seqlens": cumulative_sequence_offsets([0, 1]), "output_final_state": True}
    leaves = {k: v.requires_grad_() for k, v in inputs.items()}
    ref = {k: v.detach().double().requires_grad_() for k, v in inputs.items()}
    _, state = warpdrive(**leaves, **kwargs)
    _, expected = fp64_reference(ref, **kwargs)
    # An aligned pitched terminal cotangent need not share strides with the compact dS0.
    ds = random_state(*state.shape[:-1], state.size(-1) + 8).sign_()[..., : state.size(-1)]
    actual = torch.autograd.grad(state, tuple(leaves.values()), ds)
    want = torch.autograd.grad(expected, tuple(ref.values()), ds.double(), materialize_grads=True)
    # The only step is 3/4, with +/-1 operands and no decay: all contractions are exact.
    torch.testing.assert_close(state.double(), expected, rtol=0, atol=0)
    for name, grad, target in zip(inputs, actual, want, strict=True):
        if name == "initial_state":
            assert grad.is_contiguous()
        torch.testing.assert_close(grad.double(), target, rtol=0, atol=0, msg=name)


@pytest.mark.parametrize("epilogue", ["scalar-skip", "channel-skip", "gate"])
def test_single_trainable_epilogue_ignores_padding(epilogue):
    lengths = [1, 0, 129]
    active = sum(lengths)
    inputs = make_mamba2_inputs(1, active + 19, heads=2, groups=1, state_dim=128)
    cu = cumulative_sequence_offsets(lengths)
    if epilogue == "gate":
        inputs.pop("D")
        name = "z"
    else:
        inputs.pop("z")
        if epilogue == "channel-skip":
            inputs["D"] = random_state(2, 64)
        name = "D"
    dy = random_state(*inputs["x"].shape).to(inputs["x"].dtype)
    set_padding(inputs, dy, active, poison=True)
    inputs[name].requires_grad_()
    ref = {k: v.detach().double().requires_grad_(k == name) for k, v in inputs.items()}
    kwargs = {"cu_seqlens": cu, "dt_softplus": True}
    out, _ = warpdrive(**inputs, **kwargs)
    expected, _ = fp64_reference(ref, **kwargs)
    (grad,) = torch.autograd.grad(out, inputs[name], dy)
    (want,) = torch.autograd.grad(expected, ref[name], dy.double())
    assert_close_to_reference(grad, want, GRADIENT_TOLERANCE)
    if name == "z":
        assert (grad[:, active:] == 0).all()


@pytest.mark.parametrize("dtype", [torch.bfloat16, torch.float16])
@pytest.mark.parametrize("has_skip", [False, True], ids=["no-skip", "channel-skip"])
def test_per_group_io_partials_match_fp64(dtype, has_skip):
    # With H == G there is no head reduction; dB/dC can store directly to a single
    # group's IO-dtype rows. One-token and ragged sequences check clipping at both ends.
    lengths = [1, 0, 131]
    inputs = make_mamba2_inputs(1, sum(lengths) + 5, heads=2, groups=2, state_dim=128, dtype=dtype)
    if has_skip:
        inputs["D"] = random_state(2, 64)
    else:
        inputs.pop("D")
    # Parameters can also arrive in the activation dtype; their gradients must match it.
    inputs = {name: tensor.to(dtype) for name, tensor in inputs.items()}
    grads = assert_gradients_match_reference(
        inputs,
        tolerance=GRADIENT_TOLERANCE * torch.finfo(dtype).eps / torch.finfo(torch.bfloat16).eps,
        op=partial(
            chunk_mamba2, kernel_options={"backend": "warpdrive", "bwd_fp32_partials": False}
        ),
        dt_softplus=True,
        cu_seqlens=cumulative_sequence_offsets(lengths),
    )
    for name in ("B", "C"):
        assert (grads[name][:, sum(lengths) :] == 0).all(), name


@pytest.mark.parametrize("lengths", [(1, 0, 129), (8193,)], ids=["uncut", "chain"])
@pytest.mark.parametrize("gated", [False, True], ids=["ungated", "gated"])
def test_poisoned_capacity_cannot_change_outputs_or_gradients(lengths, gated):
    active = sum(lengths)
    inputs = make_mamba2_inputs(1, active + 17, heads=2, groups=1, state_dim=128)
    inputs["A"] *= 1e-3  # Keep the seed and inter-piece terms visible in the long scan.
    inputs["initial_state"] = random_state(len(lengths), 2, 64, 128)
    if not gated:
        inputs.pop("z")
    cu = cumulative_sequence_offsets(lengths)
    dy = random_state(*inputs["x"].shape).to(inputs["x"].dtype)
    ds = random_state(*inputs["initial_state"].shape)

    def run(poison: bool):
        leaves = {k: v.clone() for k, v in inputs.items()}
        cotangent = dy.clone()
        set_padding(leaves, cotangent, active, poison=poison)
        for value in leaves.values():
            value.requires_grad_()
        out, state = warpdrive(**leaves, cu_seqlens=cu, dt_softplus=True, output_final_state=True)
        grads = torch.autograd.grad((out, state), tuple(leaves.values()), (cotangent, ds))
        # Unlike the gradients, output past cu[-1] is unspecified by the public API.
        return {"y": out[:, :active], "state": state, **dict(zip(leaves, grads, strict=True))}

    clean, poisoned = run(False), run(True)
    for name, actual in poisoned.items():
        assert torch.isfinite(actual).all(), name
        torch.testing.assert_close(actual, clean[name], rtol=0, atol=0, msg=name)
        if name in TOKEN_INPUTS:
            assert (actual[:, active:] == 0).all(), name
