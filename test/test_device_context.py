import ctypes
import threading

import pytest
import torch

from attn_gym._backends.device import initialized_cuda_device, on_tensor_device

pytestmark = pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA is required")


def _thread_has_cuda_context() -> bool:
    context = ctypes.c_void_p()
    assert ctypes.CDLL("libcuda.so.1").cuCtxGetCurrent(ctypes.byref(context)) == 0
    return bool(context.value)


def test_initialized_device_gives_a_fresh_thread_a_context():
    """An autograd worker already reports the tensor's device as current but has no context, which a
    TVM-FFI launch needs."""
    x = torch.ones(1, device="cuda")
    seen = {}

    def worker():
        seen["device"] = torch.cuda.current_device()
        seen["before"] = _thread_has_cuda_context()
        with initialized_cuda_device(x):
            seen["inside"] = _thread_has_cuda_context()

    thread = threading.Thread(target=worker)
    thread.start()
    thread.join()
    assert seen == {"device": x.device.index, "before": False, "inside": True}


@pytest.mark.parametrize("guard", [on_tensor_device, initialized_cuda_device])
@pytest.mark.skipif(torch.cuda.device_count() < 2, reason="needs two GPUs")
def test_guard_switches_device_and_restores_it_after_an_error(guard):
    x = torch.ones(1, device="cuda:1")
    with torch.cuda.device(0):
        with pytest.raises(RuntimeError, match="launch"), guard(x):
            assert torch.cuda.current_device() == 1
            raise RuntimeError("launch")
        assert torch.cuda.current_device() == 0
