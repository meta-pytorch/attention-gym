# SPDX-License-Identifier: BSD-3-Clause

"""Skip ``torch.autograd.Function.apply`` on calls that autograd would not record."""

from __future__ import annotations

import torch
from torch.autograd import forward_ad


class _UnrecordedContext:
    """Stands in for ``ctx`` when no backward can run: accepts what a forward stores, keeps no tensor."""

    def save_for_backward(self, *tensors: torch.Tensor | None) -> None:
        pass

    def set_materialize_grads(self, value: bool) -> None:
        pass


def transforms_active() -> bool:
    """Whether a ``torch.func`` transform or forward-mode AD level is active."""
    return torch._C._are_functorch_transforms_active() or forward_ad._current_level >= 0


def apply_function(function: type[torch.autograd.Function], *args):
    """``function.apply(*args)``, or its forward alone when nothing can observe the difference.

    ``apply`` builds a backward node on every call, even under ``torch.inference_mode()``. It is needed
    when autograd records the call, and where PyTorch hooks into it: compilation and transforms.

    ``function`` defines the combined ``forward(ctx, ...)``, which may set attributes on ``ctx``, call
    ``save_for_backward`` and ``set_materialize_grads``, and must return no input as an output.
    """
    if (
        torch.compiler.is_compiling()
        or (torch.is_grad_enabled() and any(isinstance(arg, torch.Tensor) and arg.requires_grad for arg in args))
        or transforms_active()
    ):
        return function.apply(*args)
    if torch.is_grad_enabled():
        with torch.no_grad():  # As ``apply`` runs it.
            return function.forward(_UnrecordedContext(), *args)
    return function.forward(_UnrecordedContext(), *args)


__all__ = ["apply_function", "transforms_active"]
