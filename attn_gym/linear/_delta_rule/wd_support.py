# SPDX-License-Identifier: BSD-3-Clause
"""What the warpdrive GDN, KDA and Mamba2 kernels support, defined once for kernels, drivers
and adapters.

Outside the ``warpdrive`` package and importing only torch, so ``import attn_gym.linear`` can
read it without loading any kernel module.
"""

import math

import torch

# Head dimensions every GDN/KDA kernel compiles for (keys and values alike).
HEAD_DIMS = (64, 128)
# Q/K/V dtypes the kernels read, and the names their compile keys use.
IO_DTYPE_NAMES = {torch.float16: "fp16", torch.bfloat16: "bf16"}
# int32 fields per work-item table row.
WORK_ITEM_FIELDS = 10
# The kernels index their work-item tables and count its items in int32.
MAX_WORK_ITEMS = torch.iinfo(torch.int32).max // WORK_ITEM_FIELDS
# The Mamba2 ``dt_limit`` that clamps nothing: kernels compile no clamp for it.
NO_DT_LIMIT = (0.0, math.inf)


def entry_state_rows(driver, gate: torch.Tensor, value: torch.Tensor, cu_seqlens: torch.Tensor):
    """Rows of the FP32 piece states a forward hands a backward over the same pieces (NOTE
    [Piece entry states] in the warpdrive KDA driver), for the packed ``[1, T, H, ...]`` gate of
    the GDN or KDA ``driver``; None when no such pair of plans runs. Under ``torch.compile`` the
    rows hold any token count's (``saved_state_rows_bound``), so the graph does not guard on
    it. The operands are checked only by the operator that receives these rows, so shapes no plan
    covers get None and the operator rejects them."""
    unplannable = not isinstance(cu_seqlens, torch.Tensor) or cu_seqlens.ndim != 1 or cu_seqlens.shape[0] < 2
    if unplannable or not gate.is_cuda or value.shape[-1] not in driver.CHAIN_COST_FWD:
        return None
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
