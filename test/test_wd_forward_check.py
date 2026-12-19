"""The registered warpdrive GDN/KDA forward operators reject malformed operands before any
reaches the unchecked launchers. Runs on any CUDA GPU: the device check comes last."""

from __future__ import annotations

import importlib
from unittest.mock import Mock

import pytest
import torch

pytestmark = pytest.mark.skipif(not torch.cuda.is_available(), reason="requires CUDA tensors")
TOKENS, HEADS, DIM = 8, 2, 128


def _operands(family: str) -> dict[str, torch.Tensor | None]:
    bf16 = {"dtype": torch.bfloat16, "device": "cuda"}
    gate_shape = (1, TOKENS, HEADS) if family == "gdn" else (1, TOKENS, HEADS, DIM)
    return {
        "q": torch.zeros(1, TOKENS, HEADS, DIM, **bf16),
        "k": torch.zeros(1, TOKENS, HEADS, DIM, **bf16),
        "value": torch.zeros(1, TOKENS, HEADS, DIM, **bf16),
        "gate": torch.zeros(gate_shape, device="cuda"),
        "beta": torch.zeros(1, TOKENS, HEADS, device="cuda"),
        "initial_state": torch.zeros(1, HEADS, DIM, DIM, device="cuda"),
        "cu_seqlens": torch.tensor([0, TOKENS], dtype=torch.int32, device="cuda"),
    }


MALFORMED = {
    "q_rank": (ValueError, "q must have shape", lambda o: {"q": o["q"][0]}),
    "head_dim": (ValueError, "q must have shape", lambda o: {name: o[name][..., :96] for name in ("q", "k")}),
    "k_shape": (ValueError, "k must match q", lambda o: {"k": o["k"][:, :4]}),
    "value_heads": (ValueError, "value must have shape", lambda o: {"value": o["value"][:, :, :1]}),
    "gate_shape": (ValueError, "gate must have shape", lambda o: {"gate": o["gate"][:, :4]}),
    "qkv_dtype": (TypeError, "share dtype", lambda o: {"k": o["k"].half()}),
    "gate_dtype": (TypeError, "float32", lambda o: {"gate": o["gate"].bfloat16()}),
    "state_shape": (TypeError, "initial_state must be float32", lambda o: {"initial_state": o["initial_state"][:, :1]}),
    "offsets_dtype": (ValueError, "cu_seqlens must be int32", lambda o: {"cu_seqlens": o["cu_seqlens"].long()}),
}


@pytest.mark.parametrize("malformed", list(MALFORMED))
@pytest.mark.parametrize("paged", [False, True], ids=["chunk", "paged"])
@pytest.mark.parametrize("family", ["gdn", "kda"])
def test_forward_operator_rejects_malformed_operands(family, paged, malformed, monkeypatch) -> None:
    module = importlib.import_module(f"attn_gym.linear.{family}.impl.warpdrive_ops")
    backend = Mock(side_effect=AssertionError("a malformed operand reached the launcher"))
    monkeypatch.setattr(module, "_forward_backend", backend)
    error, message, change = MALFORMED[malformed]
    operands = _operands(family)
    operands.update(change(operands))
    q, k, value, gate, beta, state, cu = operands.values()
    if paged:
        if malformed == "state_shape":
            pytest.skip("a paged call takes no initial state")
        op = (
            module.chunk_gdn_warpdrive_packed_fwd_paged_op
            if family == "gdn"
            else module.chunk_warpdrive_packed_fwd_paged_op
        )
        pool = torch.zeros(2, HEADS, DIM, DIM, device="cuda")
        routes = torch.ones(1, dtype=torch.int32, device="cuda")
        call = lambda: op(q, k, value, gate, beta, pool, routes, None, cu, DIM**-0.5, torch.empty_like(value))
    elif family == "gdn":
        call = lambda: module.chunk_gdn_warpdrive_packed_fwd_op(
            q, k, value, gate, beta, state, cu, DIM**-0.5, False, False, True, 0
        )
    else:
        call = lambda: module.chunk_warpdrive_packed_fwd_op(
            q, k, value, gate, beta, state, cu, DIM**-0.5, False, False, True, True, False, "bf16", False, 0
        )
    with pytest.raises(error, match=message):
        call()
    backend.assert_not_called()
