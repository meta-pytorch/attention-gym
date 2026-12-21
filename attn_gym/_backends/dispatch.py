# SPDX-License-Identifier: BSD-3-Clause

"""When a public eager call may run a registered operator's implementation without the dispatcher."""

from __future__ import annotations

from functools import reduce
from operator import or_

import torch
from torch import Tensor

_Key = torch._C.DispatchKey


def _outside(*keys: torch._C.DispatchKey) -> int:
    """Return the mask of every dispatch-key bit other than ``keys``'."""
    return ~reduce(or_, map(torch._C.DispatchKeySet, keys)).raw_repr()


# Allowlists, so a mode or tensor kind that PyTorch adds with its own dispatch key takes the
# dispatcher by default. The operators register no autocast kernel, and callers handle autograd.
_NOT_PLAIN_CUDA = _outside(_Key.CUDA, _Key.AutogradCUDA, _Key.ADInplaceOrView, _Key.AutocastCUDA)
_NOT_DEFAULT_TLS = _outside(_Key.BackendSelect, _Key.ADInplaceOrView)
_tensor_keys = torch._C._dispatch_keys
_tls_keys = torch._C._dispatch_tls_local_include_set


def runs_eagerly(*tensors: Tensor | None) -> bool:
    """Whether a public operation may run its registered operator's CUDA implementation, which checks
    the operands, directly instead of dispatching it.

    Only when nothing but plain CUDA execution would see the call: the thread enables no dispatch key
    beyond the defaults, which excludes dispatch modes, functorch transforms, functionalization, fake
    tensor modes and the TorchScript and pre-dispatch tracers; nor is it compiling, under a
    torch-function mode (``with torch.device(...)`` included) or under a profiler, on this thread or
    another, which have no such key. Every tensor must be an exact ``Tensor`` or ``nn.Parameter`` with
    only the keys of a dense CUDA tensor, which excludes subclasses and the plain ``Tensor``s that are
    fake, functional, batched, nested, sparse, lazily negated or storage-less zeros. Any other call
    simply takes the dispatcher.

    An observer with neither a key nor a query here is missed: ``ExecutionTraceObserver`` outside a
    profiler does not record a direct call, nor may a profiler started outside Python on another thread.

    ``nn.Parameter`` is no such subclass: it has no ``__torch_dispatch__`` and disables
    ``__torch_function__``, and a Parameter wrapping a subclass keeps the subclass's type. Operators
    defined with ``torch.library.define`` do not advance a mutated operand's autograd version when
    dispatched, so a direct call need not either, unless the operator registers that bump itself;
    then the direct call must repeat it. Callers also take the dispatcher for host scalars its schema
    would convert or reject.
    """
    if (
        torch.compiler.is_compiling()
        or torch._C._is_torch_function_mode_enabled()
        or torch._C._autograd._profiler_enabled()
        or torch.autograd.profiler._is_profiler_enabled
        or _tls_keys().raw_repr() & _NOT_DEFAULT_TLS
    ):
        return False
    # A loop, not all(...): this runs on every eager call, and a generator costs ~0.1 us per tensor.
    for tensor in tensors:
        if tensor is not None and (
            type(tensor) not in (Tensor, torch.nn.Parameter) or _tensor_keys(tensor).raw_repr() & _NOT_PLAIN_CUDA
        ):
            return False
    return True


__all__ = ["runs_eagerly"]
