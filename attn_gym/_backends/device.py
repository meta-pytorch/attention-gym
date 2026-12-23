"""Make a tensor's CUDA device current for a launch, at no more host time than the call needs."""

import contextlib
from contextlib import AbstractContextManager

import torch

_NO_CHANGE = contextlib.nullcontext()


def on_tensor_device(tensor: torch.Tensor) -> AbstractContextManager[object]:
    """Enter a CUDA tensor's device, doing nothing when it is already current.

    A CPU or meta tensor raises. Like ``torch.cuda.device``, this does not create a CUDA context on a thread that has none.
    """
    device = tensor.device
    return _NO_CHANGE if device.index == torch.cuda.current_device() else torch.cuda.device(device)


def initialized_cuda_device(tensor: torch.Tensor) -> AbstractContextManager[object]:
    """Like ``on_tensor_device``, and give the calling thread a CUDA context.

    TVM-FFI launches need one, and autograd's worker threads start without one while already
    reporting the right current device. Only ``set_device`` creates it, so it runs on every call.
    """
    context = on_tensor_device(tensor)
    if context is _NO_CHANGE:
        torch.cuda.set_device(tensor.device)
        return context
    return _initialized_other_device(tensor.device)


@contextlib.contextmanager
def _initialized_other_device(device: torch.device):
    previous = torch.cuda.current_device()
    torch.cuda.set_device(device)
    try:
        yield
    finally:
        torch.cuda.set_device(previous)


__all__ = ["initialized_cuda_device", "on_tensor_device"]
