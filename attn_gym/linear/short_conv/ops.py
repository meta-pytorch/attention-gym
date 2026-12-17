# Copyright (c) 2025 Meta Platforms, Inc. and affiliates.
# All rights reserved.
#
# This source code is licensed under the BSD-style license found in the
# LICENSE file in the root directory of this source tree.

"""Torch-only private operator contracts for the fused short-convolution backends.

Schemas, fake implementations and the Triton autograd function live here so they exist before
graph capture. CuTeDSL registers its CUDA implementations in ``attn_gym.linear.short_conv.cute``;
the Triton CUDA implementations register lazily and import Triton when one first executes.
"""

from __future__ import annotations

import importlib

import torch

from attn_gym._backends.autotune import should_autotune
from attn_gym.linear._lazy import register_lazy_cuda_impls
from attn_gym.linear.short_conv.validation import validate_triton_activation

torch.library.define(
    "attn_gym::_cute_short_conv_fwd",
    "(Tensor x, Tensor weight, Tensor? cu_seqlens, Tensor? initial_state, int[3] schedule,"
    " *, str? activation=None, bool batch_invariant=False) -> Tensor",
)
torch.library.define(
    "attn_gym::_cute_short_conv_decode",
    "(Tensor x, Tensor weight, Tensor(a!) state, Tensor? state_indices, int[3]? schedule=None,"
    " *, str? activation=None, Tensor? has_initial_state=None) -> Tensor",
)
torch.library.define(
    "attn_gym::_cute_short_conv_paged_fwd",
    "(Tensor x, Tensor weight, Tensor(a!) state, Tensor state_indices,"
    " Tensor? has_initial_state, Tensor? cu_seqlens, *, str? activation=None) -> Tensor",
)
_BACKWARD_ARGS = (
    "(Tensor x, Tensor weight, Tensor grad_output, Tensor? cu_seqlens, {initial_state},"
    " int[3] input_schedule, int[3] weight_schedule, bool persistent_tma_input_gradient,"
    " *, str? activation=None, bool batch_invariant=False)"
)
torch.library.define(
    "attn_gym::_cute_short_conv_bwd",
    _BACKWARD_ARGS.format(initial_state="Tensor? initial_state") + " -> (Tensor, Tensor)",
)
torch.library.define(
    "attn_gym::_cute_short_conv_bwd_with_state_grad",
    _BACKWARD_ARGS.format(initial_state="Tensor initial_state") + " -> (Tensor, Tensor, Tensor)",
)

torch.library.define(
    "attn_gym::_triton_short_conv_fwd",
    "(Tensor x, Tensor weight, Tensor? cu_seqlens, Tensor? initial_state, bool autotune,"
    " *, str? activation=None) -> Tensor",
)
_TRITON_BACKWARD_ARGS = (
    "(Tensor x, Tensor weight, Tensor grad_output, Tensor? cu_seqlens, {initial_state}, bool autotune,"
    " *, str? activation=None)"
)
torch.library.define(
    "attn_gym::_triton_short_conv_bwd",
    _TRITON_BACKWARD_ARGS.format(initial_state="Tensor? initial_state") + " -> (Tensor, Tensor)",
)
torch.library.define(
    "attn_gym::_triton_short_conv_bwd_with_state_grad",
    _TRITON_BACKWARD_ARGS.format(initial_state="Tensor initial_state") + " -> (Tensor, Tensor, Tensor)",
)


def _forward_fake(x, *args, **kwargs):
    return x.new_empty(x.shape)


def _backward_fake(x, weight, *args, **kwargs):
    return x.new_empty(x.shape), weight.new_empty(weight.shape)


def _backward_with_state_grad_fake(x, weight, grad_output, cu_seqlens, initial_state, *args, **kwargs):
    return *_backward_fake(x, weight), torch.empty_like(initial_state)


# The training operators of both backends share their output metadata.
for _backend in ("cute", "triton"):
    torch.library.register_fake(f"attn_gym::_{_backend}_short_conv_fwd", _forward_fake)
    torch.library.register_fake(f"attn_gym::_{_backend}_short_conv_bwd", _backward_fake)
    torch.library.register_fake(f"attn_gym::_{_backend}_short_conv_bwd_with_state_grad", _backward_with_state_grad_fake)


def _register_triton_kernels(module: str, *ops: str) -> None:
    """Register each operator's CUDA implementation, imported on first execution.

    Operator ``_<name>`` runs ``<module>.<name>_cuda``.
    """
    register_lazy_cuda_impls(
        lambda: importlib.import_module(f"attn_gym.linear.short_conv.{module}"),
        {op: f"{op.removeprefix('_')}_cuda" for op in ops},
    )


_register_triton_kernels(
    "fused", "_triton_short_conv_fwd", "_triton_short_conv_bwd", "_triton_short_conv_bwd_with_state_grad"
)

short_conv_forward_op = torch.ops.attn_gym._cute_short_conv_fwd.default
short_conv_backward_op = torch.ops.attn_gym._cute_short_conv_bwd.default
short_conv_backward_with_state_grad_op = torch.ops.attn_gym._cute_short_conv_bwd_with_state_grad.default
short_conv_decode_op = torch.ops.attn_gym._cute_short_conv_decode.default
short_conv_paged_forward_op = torch.ops.attn_gym._cute_short_conv_paged_fwd.default
triton_short_conv_forward_op = torch.ops.attn_gym._triton_short_conv_fwd.default
triton_short_conv_backward_op = torch.ops.attn_gym._triton_short_conv_bwd.default
triton_short_conv_backward_with_state_grad_op = torch.ops.attn_gym._triton_short_conv_bwd_with_state_grad.default


class TritonShortConv(torch.autograd.Function):
    """First-order autograd of the Triton training operators."""

    @staticmethod
    def forward(ctx, x, weight, cu_seqlens, initial_state, activation, autotune):
        validate_triton_activation(activation)
        ctx.save_for_backward(x, weight, cu_seqlens, initial_state)
        ctx.activation = activation
        # Backward resolves the request again: deterministic mode may change in between.
        ctx.autotune = autotune
        return triton_short_conv_forward_op(
            x, weight, cu_seqlens, initial_state, should_autotune(autotune), activation=activation
        )

    @staticmethod
    @torch.autograd.function.once_differentiable
    def backward(ctx, grad_output):
        x, weight, cu_seqlens, initial_state = ctx.saved_tensors
        args = x, weight, grad_output, cu_seqlens, initial_state, should_autotune(ctx.autotune)
        if ctx.needs_input_grad[3]:
            grad_x, grad_weight, grad_state = triton_short_conv_backward_with_state_grad_op(
                *args, activation=ctx.activation
            )
        else:
            grad_x, grad_weight = triton_short_conv_backward_op(*args, activation=ctx.activation)
            grad_state = None
        return grad_x, grad_weight, None, grad_state, None, None


__all__ = [
    "TritonShortConv",
    "short_conv_backward_op",
    "short_conv_backward_with_state_grad_op",
    "short_conv_decode_op",
    "short_conv_forward_op",
    "short_conv_paged_forward_op",
    "triton_short_conv_backward_op",
    "triton_short_conv_backward_with_state_grad_op",
    "triton_short_conv_forward_op",
]
