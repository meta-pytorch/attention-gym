# SPDX-License-Identifier: BSD-3-Clause
"""What the warpdrive GDN/KDA kernels support, defined once for kernels, drivers and adapters.

Outside the ``warpdrive`` package and importing only torch, so ``import attn_gym.linear`` can
read it without loading any kernel module.
"""

import torch

from attn_gym._backends.arch import SM100_KERNELS_REQUIREMENT, device_runs_sm100_kernels

# Head dimensions every GDN/KDA kernel compiles for (keys and values alike).
HEAD_DIMS = (64, 128)
# Q/K/V dtypes the kernels read, and the names their compile keys use.
IO_DTYPE_NAMES = {torch.float16: "fp16", torch.bfloat16: "bf16"}


def validate_warpdrive_device(q: torch.Tensor, family: str) -> None:
    """Check that the warpdrive ``family`` (``"GDN"`` or ``"KDA"``) kernels can run on ``q``'s device,
    without importing them."""
    if not q.is_cuda:
        raise ValueError(f"the warpdrive {family} backend requires CUDA tensors")
    if not device_runs_sm100_kernels(q.device):
        raise ValueError(f"the warpdrive {family} backend requires {SM100_KERNELS_REQUIREMENT}")


def entry_state_rows(driver, gate: torch.Tensor, value: torch.Tensor, cu_seqlens: torch.Tensor):
    """Rows of the FP32 piece states a forward hands a backward over the same pieces (NOTE
    [Piece entry states] in the warpdrive KDA driver), for the packed ``[1, T, H, ...]`` gate of
    the GDN or KDA ``driver``; None when no such pair of plans runs. Under ``torch.compile`` the
    rows hold any token count's (``saved_state_rows_bound``), so the graph does not guard on
    it."""
    tokens, heads, num_seqs = gate.shape[1], gate.shape[2], cu_seqlens.shape[0] - 1
    if torch.compiler.is_compiling():
        return driver.saved_state_rows_bound(tokens, num_seqs, heads, gate.device)
    return driver.saved_state_rows(tokens, num_seqs, heads, value.shape[-1], gate.device) or None


def standalone_dtype(op, name: str) -> str:
    """The dtype ``op``'s own compile function reads from its constructor. A bundle that launches
    ``op`` from its own host keys the dtype itself and leaves the parameter None."""
    value = getattr(op, name)
    if value is None:
        raise ValueError(f"compiling {type(op).__name__} on its own needs {name}= at construction")
    return value


def check_supplied_op(op, expected: dict) -> None:
    """Reject a caller-supplied ``op`` (one built for tracing or a test hook) unless it has the
    ``expected`` constructor arguments, which the wrapper derived from its operands. Settings and
    test hooks outside ``expected`` stay the caller's."""
    wrong = [name for name, value in expected.items() if getattr(op, name) != value]
    if wrong:
        built = ", ".join(f"{name}={getattr(op, name)!r}" for name in wrong)
        needed = ", ".join(f"{name}={expected[name]!r}" for name in wrong)
        raise ValueError(f"op was built with {built}, but the operands need {needed}")
