# SPDX-License-Identifier: BSD-3-Clause

"""When a public eager call may run a registered operator's implementation without the dispatcher."""

from __future__ import annotations

import torch
from torch import Tensor


def runs_eagerly(*tensors: Tensor | None) -> bool:
    """Whether a public operation that has checked everything its registered operator checks may
    run the operator's implementation directly instead of dispatching it. Not while tracing, under
    a dispatch or torch-function mode (``with torch.device(...)`` included), a functorch transform or
    the profiler (which records the operator), or for tensor subclasses and lazy negative views:
    those need the dispatcher, and simply take it. ``nn.Parameter`` is no such subclass: it has no
    ``__torch_dispatch__`` and disables ``__torch_function__``, and a Parameter wrapping a subclass
    keeps the subclass's type. Operators defined with ``torch.library.define`` do not advance a
    mutated operand's autograd version when dispatched, so a direct call need not either, unless
    the operator registers that bump itself; then the direct call must repeat it."""
    return (
        not torch.compiler.is_compiling()
        and not torch._C._len_torch_dispatch_stack()
        and not torch._C._is_torch_function_mode_enabled()
        and not torch._C._autograd._profiler_enabled()
        and torch._C._functorch.maybe_current_level() is None
        and all(
            tensor is None or (type(tensor) in (Tensor, torch.nn.Parameter) and not tensor.is_neg())
            for tensor in tensors
        )
    )


__all__ = ["runs_eagerly"]
