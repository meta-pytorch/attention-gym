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

import functools
import importlib
from types import ModuleType

import torch

from attn_gym._backends.autotune import should_autotune
from attn_gym._backends.dispatch import runs_eagerly
from attn_gym.linear._lazy import lazy_cuda_launcher, register_lazy_cuda_impls
from attn_gym.linear.short_conv.validation import (
    validate_cute_forward,
    validate_decode_inputs,
    validate_inputs,
    validate_paged_inputs,
    validate_triton_activation,
)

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
torch.library.define(
    "attn_gym::_triton_short_conv_decode",
    "(Tensor x, Tensor weight, Tensor(a!) state, Tensor? state_indices, Tensor? has_initial_state,"
    " *, str? activation=None) -> Tensor",
)
torch.library.define(
    "attn_gym::_triton_short_conv_paged_fwd",
    "(Tensor x, Tensor weight, Tensor(a!) state, Tensor state_indices,"
    " Tensor? has_initial_state, Tensor? cu_seqlens, *, str? activation=None) -> Tensor",
)


@torch.library.register_fake("attn_gym::_cute_short_conv_fwd")
def _cute_forward_fake(x, weight, cu_seqlens, initial_state, schedule, *, activation=None, batch_invariant=False):
    validate_cute_forward(x, weight, cu_seqlens, initial_state, schedule)
    return x.new_empty(x.shape)


@torch.library.register_fake("attn_gym::_triton_short_conv_fwd")
def _triton_forward_fake(x, weight, cu_seqlens, initial_state, autotune, *, activation=None):
    validate_inputs(x, weight, cu_seqlens, initial_state)
    validate_triton_activation(activation)
    return x.new_empty(x.shape)


def _backward_fake(x, weight, *args, **kwargs):
    return x.new_empty(x.shape), weight.new_empty(weight.shape)


def _backward_with_state_grad_fake(x, weight, grad_output, cu_seqlens, initial_state, *args, **kwargs):
    return *_backward_fake(x, weight), initial_state.new_empty(initial_state.shape)


# The training backward operators of both backends share their output metadata.
for _backend in ("cute", "triton"):
    torch.library.register_fake(f"attn_gym::_{_backend}_short_conv_bwd", _backward_fake)
    torch.library.register_fake(f"attn_gym::_{_backend}_short_conv_bwd_with_state_grad", _backward_with_state_grad_fake)


@torch.library.register_fake("attn_gym::_triton_short_conv_paged_fwd")
def _triton_paged_forward_fake(x, weight, state, state_indices, has_initial_state, cu_seqlens, *, activation=None):
    validate_paged_inputs(x, weight, state, state_indices, has_initial_state, cu_seqlens)
    validate_triton_activation(activation)
    return x.new_empty(x.shape)


@torch.library.register_fake("attn_gym::_triton_short_conv_decode")
def _triton_decode_fake(x, weight, state, state_indices, has_initial_state, *, activation=None):
    validate_decode_inputs(x, weight, state, state_indices, has_initial_state)
    validate_triton_activation(activation)
    return x.new_empty(x.shape)


@functools.cache
def _triton_module(module: str) -> ModuleType:
    return importlib.import_module(f"attn_gym.linear.short_conv.{module}")


def _register_triton_kernels(module: str, *ops: str) -> None:
    """Register each operator's CUDA implementation, imported on first execution.

    Operator ``_<name>`` runs ``<module>.<name>_cuda``.
    """
    register_lazy_cuda_impls(
        functools.partial(_triton_module, module), {op: f"{op.removeprefix('_')}_cuda" for op in ops}
    )


_register_triton_kernels("fused", "_triton_short_conv_bwd", "_triton_short_conv_bwd_with_state_grad")
# Eager public calls run these registered kernels, which check their operands, without the
# dispatcher; the pool updates then bump the pool's version themselves.
triton_forward = lazy_cuda_launcher(functools.partial(_triton_module, "fused"), "triton_short_conv_fwd_cuda")
triton_paged_forward = lazy_cuda_launcher(
    functools.partial(_triton_module, "fused_paged"), "triton_short_conv_paged_fwd_cuda"
)
triton_decode = lazy_cuda_launcher(functools.partial(_triton_module, "fused_decode"), "triton_short_conv_decode_cuda")
torch.library.impl("attn_gym::_triton_short_conv_fwd", "CUDA", triton_forward)
torch.library.impl("attn_gym::_triton_short_conv_paged_fwd", "CUDA", triton_paged_forward)
torch.library.impl("attn_gym::_triton_short_conv_decode", "CUDA", triton_decode)

# Keeps the ADInplaceOrView registrations below alive.
_LIBRARY = torch.library.Library("attn_gym", "FRAGMENT")


def _bump_state_after(op: torch._ops.OpOverload):
    """Run ``op``, then bump the autograd version of the pool ``state`` it advanced in place.

    ``torch.library.define`` operators do not bump it. With the bump, a training graph that saved
    the pool (``causal_conv1d``'s ``initial_state``) raises instead of differentiating through
    the new history, and a call that validation rejects leaves the version untouched. AOTAutograd
    bumps a mutated graph input before running a compiled call, and CUDA Graph replay never bumps.
    """

    def redispatch_then_bump(keyset, x, weight, state, *args, **kwargs):
        result = op.redispatch(keyset & torch._C._after_ADInplaceOrView_keyset, x, weight, state, *args, **kwargs)
        torch.autograd.graph.increment_version(state)
        return result

    return redispatch_then_bump


for _name in (
    "_cute_short_conv_decode",
    "_cute_short_conv_paged_fwd",
    "_triton_short_conv_decode",
    "_triton_short_conv_paged_fwd",
):
    _LIBRARY.impl(
        _name, _bump_state_after(getattr(torch.ops.attn_gym, _name).default), "ADInplaceOrView", with_keyset=True
    )

short_conv_forward_op = torch.ops.attn_gym._cute_short_conv_fwd.default
short_conv_backward_op = torch.ops.attn_gym._cute_short_conv_bwd.default
short_conv_backward_with_state_grad_op = torch.ops.attn_gym._cute_short_conv_bwd_with_state_grad.default
short_conv_decode_op = torch.ops.attn_gym._cute_short_conv_decode.default
short_conv_paged_forward_op = torch.ops.attn_gym._cute_short_conv_paged_fwd.default
triton_short_conv_forward_op = torch.ops.attn_gym._triton_short_conv_fwd.default
triton_short_conv_backward_op = torch.ops.attn_gym._triton_short_conv_bwd.default
triton_short_conv_backward_with_state_grad_op = torch.ops.attn_gym._triton_short_conv_bwd_with_state_grad.default
triton_short_conv_paged_forward_op = torch.ops.attn_gym._triton_short_conv_paged_fwd.default
triton_short_conv_decode_op = torch.ops.attn_gym._triton_short_conv_decode.default


class TritonShortConv(torch.autograd.Function):
    """First-order autograd of the Triton training operators."""

    @staticmethod
    def forward(ctx, x, weight, cu_seqlens, initial_state, activation, autotune):
        # The forward operator's kernel checks the tensors and the activation; plain eager calls
        # run it without the dispatcher, unless the schema would convert or reject the activation.
        ctx.save_for_backward(x, weight, cu_seqlens, initial_state)
        ctx.activation = activation
        # Backward resolves the request again: deterministic mode may change in between.
        ctx.autotune = autotune
        direct = (activation is None or type(activation) is str) and runs_eagerly(x, weight, cu_seqlens, initial_state)
        forward = triton_forward if direct else triton_short_conv_forward_op
        return forward(x, weight, cu_seqlens, initial_state, should_autotune(autotune), activation=activation)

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
    "triton_decode",
    "triton_forward",
    "triton_paged_forward",
    "triton_short_conv_backward_op",
    "triton_short_conv_backward_with_state_grad_op",
    "triton_short_conv_decode_op",
    "triton_short_conv_forward_op",
    "triton_short_conv_paged_forward_op",
]
