"""Reject malformed warpdrive metadata before launching the backend on any CUDA GPU."""

from __future__ import annotations

from unittest.mock import Mock

import pytest
import torch

from attn_gym.linear._delta_rule.warpdrive.drivers import gdn as gdn_driver
from attn_gym.linear.gdn.impl import warpdrive_ops

pytestmark = pytest.mark.skipif(not torch.cuda.is_available(), reason="requires CUDA tensors")


@pytest.mark.parametrize(
    "op",
    [
        warpdrive_ops.chunk_gdn_warpdrive_packed_fwd_op,
        warpdrive_ops.chunk_gdn_warpdrive_packed_fwd_with_initial_state_op,
        warpdrive_ops.chunk_gdn_warpdrive_packed_fwd_with_state_op,
    ],
    ids=["no-state", "initial-only", "with-state"],
)
@pytest.mark.parametrize(
    ("invalid", "requirement"),
    [
        ("rank", "shape"),
        ("empty", "shape"),
        ("short", "shape"),
        ("dtype", "contiguous int32"),
        ("cpu", "same device"),
    ],
)
def test_raw_forward_rejects_metadata_before_device_reads(op, invalid, requirement, monkeypatch):
    """Raw callers must not reach the warpdrive kernels with a malformed metadata tensor."""
    backend = Mock(side_effect=AssertionError("malformed metadata reached the warpdrive backend"))
    monkeypatch.setattr(warpdrive_ops, "_forward_backend", backend)
    q = torch.zeros(1, 8, 1, 128, dtype=torch.bfloat16, device="cuda")
    gate = torch.zeros(1, 8, 1, device="cuda")
    match invalid:
        case "rank":
            offsets = torch.empty(2, 0, dtype=torch.int32, device="cuda")
        case "empty":
            offsets = torch.empty(0, dtype=torch.int32, device="cuda")
        case "short":
            offsets = torch.zeros(1, dtype=torch.int32, device="cuda")
        case "dtype":
            offsets = torch.tensor([0, 8], dtype=torch.int64, device="cuda")
        case "cpu":
            offsets = torch.tensor([0, 8], dtype=torch.int32)
    args = (q, q, q, gate, gate)
    trailing = (False, 128**-0.5)
    if op is not warpdrive_ops.chunk_gdn_warpdrive_packed_fwd_op:
        args = (*args, torch.zeros(1, 1, 128, 128, device="cuda"))
        trailing = (128**-0.5,)
    with pytest.raises(ValueError, match=f"cu_seqlens.*{requirement}"):
        op(*args, offsets, *trailing)
    backend.assert_not_called()


@pytest.mark.parametrize("with_state", [False, True], ids=["no-state", "with-state"])
@pytest.mark.parametrize(
    ("boundaries", "dtype", "requirement"),
    [(0, torch.int32, "must have shape"), ([0, 8], torch.int64, "must be contiguous int32")],
    ids=["scalar", "int64"],
)
def test_raw_backward_rejects_malformed_offsets(with_state, boundaries, dtype, requirement):
    pytest.importorskip("cutlass.cute", reason="the warpdrive backend requires CuTeDSL")
    q = torch.zeros(1, 8, 1, 128, dtype=torch.bfloat16, device="cuda")
    gate = torch.zeros(1, 8, 1, device="cuda")
    offsets = torch.tensor(boundaries, dtype=dtype, device="cuda")
    args = (q, q, q, gate, gate, q)
    if with_state:
        op = warpdrive_ops.chunk_gdn_warpdrive_packed_bwd_with_state_op
        state = torch.zeros(1, 1, 128, 128, device="cuda")
        args = (*args, state, None, offsets)
    else:
        op = warpdrive_ops.chunk_gdn_warpdrive_packed_bwd_op
        args = (*args, offsets, False)
    with pytest.raises(ValueError, match=f"cu_seqlens {requirement}"):
        op(*args, 128**-0.5)


def test_backward_driver_rejects_strided_offsets_before_aligning_them():
    """The driver's alignment copy compacts operands; offsets must be checked as given."""
    q = torch.zeros(8, 1, 128, dtype=torch.bfloat16, device="cuda")
    gate = torch.zeros(8, 1, device="cuda")
    offsets = torch.tensor([-1, 0, -1, 8], dtype=torch.int32, device="cuda")[1::2]
    with pytest.raises(ValueError, match="cu_seqlens must be contiguous int32"):
        gdn_driver.gdn_backward(q, q, q, gate, gate, q, offsets, scale=128**-0.5)
