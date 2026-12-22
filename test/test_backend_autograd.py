# SPDX-License-Identifier: BSD-3-Clause

"""``apply_function`` runs a bare forward only when no autograd feature can observe the call."""

import pytest
import torch
from torch.autograd import forward_ad

from attn_gym._backends.autograd import apply_function
from attn_gym.linear import chunk_gdn, mask_inactive_token_gradients, mask_inactive_tokens
from attn_gym.testing.gdn import make_gdn_test_inputs


class _Scale(torch.autograd.Function):
    @staticmethod
    def forward(ctx, x, scale):
        assert not torch.is_grad_enabled()
        ctx.save_for_backward(x, scale)
        ctx.set_materialize_grads(False)
        return x * scale

    @staticmethod
    def backward(ctx, grad):
        x, scale = ctx.saved_tensors
        return grad * scale, grad * x


@pytest.mark.parametrize("mode", [torch.enable_grad, torch.no_grad, torch.inference_mode])
@pytest.mark.parametrize("tracked", [None, 0, 1])
def test_records_exactly_the_calls_autograd_tracks(mode, tracked, monkeypatch):
    recorded = []
    apply = _Scale.apply
    monkeypatch.setattr(_Scale, "apply", lambda *args: recorded.append(args) or apply(*args))
    operands = [torch.arange(3.0), torch.full((3,), 2.0)]
    if tracked is not None:
        operands[tracked].requires_grad_()
    with mode():
        output = apply_function(_Scale, *operands)
    records = tracked is not None and mode is torch.enable_grad
    assert output.tolist() == [0.0, 2.0, 4.0]
    assert output.requires_grad == records
    assert len(recorded) == records
    if records:
        output.sum().backward()
        assert torch.equal(operands[tracked].grad, operands[1 - tracked])


def test_compiled_calls_record_gradients():
    x = torch.arange(3.0, requires_grad=True)
    output = torch.compile(lambda x: apply_function(_Scale, x, torch.ones(3)), backend="eager", fullgraph=True)(x)
    output.sum().backward()
    assert x.grad.tolist() == [1.0, 1.0, 1.0]


MASKS = pytest.mark.parametrize("operation", [mask_inactive_tokens, mask_inactive_token_gradients])


@pytest.fixture
def mask_case():
    if not torch.cuda.is_available():
        pytest.skip("requires CUDA")
    pytest.importorskip("triton")
    x = torch.ones(1, 4, 2, device="cuda")
    x[:, 2:] = float("nan")
    mask = torch.tensor([True, True, False, False], device="cuda")
    return x, mask, mask[None, :, None].expand_as(x).float()


@MASKS
def test_masks_support_transforms(operation, mask_case):
    x, mask, expected = mask_case

    def masked(value):
        return operation(value, mask)

    with forward_ad.dual_level():
        assert torch.equal(forward_ad.unpack_dual(masked(forward_ad.make_dual(x, x))).tangent, expected)
    assert torch.equal(torch.func.jvp(masked, (x,), (x,))[1], expected)
    batched = torch.func.vmap(masked)(torch.stack((x, x)))
    torch.testing.assert_close(batched, torch.stack((masked(x), masked(x))), rtol=0, atol=0, equal_nan=True)
    assert torch.equal(torch.func.grad(lambda value: masked(value).sum())(x), expected)


@MASKS
def test_mask_backward_can_be_transformed_after_an_eager_forward(operation, mask_case):
    x, mask, expected = mask_case
    leaf = x.clone().requires_grad_()
    output = operation(leaf, mask)

    def vjp(cotangent):
        return torch.autograd.grad(output, leaf, cotangent, create_graph=True, retain_graph=True)[0]

    assert torch.equal(vjp(x), expected)
    assert torch.equal(torch.func.vmap(vjp)(torch.stack((x, x))), torch.stack((expected, expected)))
    assert torch.equal(torch.func.jvp(vjp, (x,), (x,))[1], expected)
    assert torch.equal(torch.func.grad(lambda cotangent: vjp(cotangent).sum())(x), expected)
    with forward_ad.dual_level():
        assert torch.equal(forward_ad.unpack_dual(vjp(forward_ad.make_dual(x, x))).tangent, expected)
    cotangent = x.clone().requires_grad_()
    assert torch.equal(torch.autograd.grad(vjp(cotangent).sum(), cotangent)[0], expected)


@pytest.mark.parametrize("edited", ["input", "output"])
def test_a_recorded_gradient_barrier_rejects_in_place_edits(edited, mask_case):
    """Its result aliases the input, so an edit would leave the masked gradient stale."""
    x, mask, _ = mask_case
    leaf = x.clone().requires_grad_()
    value = leaf * 2
    protected = mask_inactive_token_gradients(value, mask)
    assert protected.data_ptr() == value.data_ptr()
    with pytest.raises(RuntimeError, match="modified inplace"):
        (value if edited == "input" else protected).mul_(3)
        torch.autograd.grad(protected.sum(), leaf)


@pytest.mark.parametrize("edited", ["input", "output"])
def test_an_untracked_gradient_barrier_rejects_tracked_edits(edited, mask_case):
    x, mask, _ = mask_case
    value = x.clone()
    parameter = x.clone().requires_grad_()
    protected = mask_inactive_token_gradients(value, mask)
    with pytest.raises(RuntimeError, match="modified inplace"):
        (value if edited == "input" else protected).copy_(parameter)
        torch.autograd.grad((value + protected).sum(), parameter)


@pytest.mark.parametrize("mode", [torch.no_grad, torch.inference_mode])
def test_an_unrecorded_gradient_barrier_returns_a_detached_alias(mode, mask_case):
    x, mask, _ = mask_case
    x = x.clone().requires_grad_()
    with mode():
        protected = mask_inactive_token_gradients(x, mask)
    assert not protected.requires_grad
    protected.fill_(3.0)
    assert bool((x == 3.0).all())


@pytest.mark.skipif(not torch.cuda.is_available(), reason="requires CUDA")
def test_an_inference_call_leaves_later_training_intact():
    pytest.importorskip("triton")
    inputs = make_gdn_test_inputs(65, key_heads=2)[:5]  # q, k, v, gate, beta

    def train():
        leaves = [tensor.detach().requires_grad_() for tensor in inputs]
        output = chunk_gdn(*leaves)[0]
        return output.detach(), *torch.autograd.grad(output.float().sum(), leaves)

    expected = train()
    with torch.inference_mode():
        assert torch.equal(chunk_gdn(*inputs)[0], expected[0])
    for actual, reference in zip(train(), expected, strict=True):
        assert torch.equal(actual, reference)
