"""The registered warpdrive GDN/KDA forward operators and their fakes reject malformed operands
before any reaches the unchecked launchers, and the public calls reject what packing would hide
from them. Runs on any CUDA GPU: the device check comes last."""

from __future__ import annotations

import importlib
from unittest.mock import Mock

import pytest
import torch
from torch._subclasses.fake_tensor import FakeTensorMode

from attn_gym.linear import chunk_gdn, chunk_kda, paged_chunk_gdn
from attn_gym.testing import make_paged_test_inputs

pytestmark = pytest.mark.skipif(not torch.cuda.is_available(), reason="requires CUDA tensors")
TOKENS, HEADS, DIM = 8, 2, 128


def _operands(family: str) -> dict[str, torch.Tensor]:
    q, k, value, gate, beta = make_paged_test_inputs(family, TOKENS, heads=HEADS)
    state = torch.zeros(1, HEADS, DIM, DIM, device="cuda")
    offsets = torch.tensor([0, TOKENS], dtype=torch.int32, device="cuda")
    return {"q": q, "k": k, "value": value, "gate": gate, "beta": beta, "initial_state": state, "cu_seqlens": offsets}


def _wider(tensor: torch.Tensor) -> torch.Tensor:
    """Twice the heads: a positive multiple GDN accepts and KDA does not."""
    return torch.cat((tensor, tensor), dim=2)


# Both families share one check, so each case runs on one family unless the rule differs by family
# (gate shape, value heads). Wrong-rank operands and offsets metadata have their own tests.
MALFORMED = {
    "head_dim": ("gdn", ValueError, "q must have shape", lambda o: {name: o[name][..., :96] for name in ("q", "k")}),
    "k_shape": ("kda", ValueError, "k must match q", lambda o: {"k": o["k"][:, :4]}),
    "gdn_value_heads": ("gdn", ValueError, "value must have shape", lambda o: {"value": o["value"][:, :, :1]}),
    "kda_value_heads": ("kda", ValueError, "value must have shape", lambda o: {"value": _wider(o["value"])}),
    "gdn_gate_shape": ("gdn", ValueError, "gate must have shape", lambda o: {"gate": o["gate"][:, :4]}),
    "kda_gate_shape": ("kda", ValueError, "gate must have shape", lambda o: {"gate": o["gate"][..., :64]}),
    "qkv_dtype": ("kda", TypeError, "share dtype", lambda o: {"k": o["k"].half()}),
    "gate_dtype": ("gdn", TypeError, "float32", lambda o: {"gate": o["gate"].bfloat16()}),
    "state_shape": (
        "kda",
        ValueError,
        "initial_state must have shape",
        lambda o: {"initial_state": o["initial_state"][:, :1]},
    ),
    # Checked before the operator copies offsets, so a rank or stride the copy would hide fails.
    "offsets_rank": (
        "gdn",
        ValueError,
        "cu_seqlens must have shape",
        lambda o: {"cu_seqlens": o["cu_seqlens"].view(1, 2)},
    ),
    "offsets_stride": (
        "kda",
        ValueError,
        "cu_seqlens must be contiguous int32",
        lambda o: {"cu_seqlens": torch.stack((o["cu_seqlens"], o["cu_seqlens"]), dim=1)[:, 0]},
    ),
}


def _rejects(module, call, error, message, monkeypatch) -> None:
    backend = Mock(side_effect=AssertionError("a malformed operand reached the launcher"))
    monkeypatch.setattr(module, "_forward_backend", backend)
    with pytest.raises(error, match=message):
        call()


def _forward_call(module, family, q, k, value, gate, beta, state, cu):
    if family == "gdn":
        return lambda: module.chunk_gdn_warpdrive_packed_fwd_op(
            q, k, value, gate, beta, state, cu, DIM**-0.5, False, False, True, 0
        )
    return lambda: module.chunk_warpdrive_packed_fwd_op(
        q, k, value, gate, beta, state, cu, DIM**-0.5, False, False, True, True, False, "bf16", False, 0
    )


@pytest.mark.parametrize("malformed", list(MALFORMED))
def test_forward_operator_rejects_malformed_operands(malformed, monkeypatch) -> None:
    family, error, message, change = MALFORMED[malformed]
    module = importlib.import_module(f"attn_gym.linear.{family}.impl.warpdrive_ops")
    operands = _operands(family)
    operands.update(change(operands))
    _rejects(module, _forward_call(module, family, *operands.values()), error, message, monkeypatch)


@pytest.mark.parametrize("family", ["gdn", "kda"])
def test_forward_fake_rejects_malformed_operands(family) -> None:
    """Compiled calls see the operator's operand check at trace time, through its fake."""
    module = importlib.import_module(f"attn_gym.linear.{family}.impl.warpdrive_ops")
    with FakeTensorMode(allow_non_fake_inputs=False) as mode:
        operands = {name: mode.from_tensor(tensor) for name, tensor in _operands(family).items()}
        operands["k"] = operands["k"][:, :4]
        with pytest.raises(ValueError, match="k must match q"):
            _forward_call(module, family, *operands.values())()


@pytest.mark.parametrize("family", ["gdn", "kda"])
def test_paged_forward_operator_rejects_malformed_operands(family, monkeypatch) -> None:
    module = importlib.import_module(f"attn_gym.linear.{family}.impl.warpdrive_ops")
    op = (
        module.chunk_gdn_warpdrive_packed_fwd_paged_op
        if family == "gdn"
        else module.chunk_warpdrive_packed_fwd_paged_op
    )
    q, k, value, gate, beta, _, cu = _operands(family).values()
    pool = torch.zeros(2, HEADS, DIM, DIM, device="cuda")
    routes = torch.ones(1, dtype=torch.int32, device="cuda")
    call = lambda: op(q, k.half(), value, gate, beta, pool, routes, None, cu, DIM**-0.5, torch.empty_like(value))
    _rejects(module, call, TypeError, "share dtype", monkeypatch)


@torch.no_grad()
def test_plain_warpdrive_paged_call_rejects_unpacked_checkpoints() -> None:
    """The paged operator receives checkpoints flattened, so the public call checks their container."""
    q, k, value, gate, beta, _, cu = _operands("gdn").values()
    pool = torch.zeros(2, HEADS, DIM, DIM, device="cuda")
    routes = torch.ones(1, dtype=torch.int32, device="cuda")
    checkpoints = (torch.zeros_like(pool), routes * TOKENS, routes)
    with pytest.raises(TypeError, match="StateCheckpoints"):
        paged_chunk_gdn(
            q,
            k,
            value,
            gate,
            beta,
            pool,
            routes,
            cu_seqlens=cu,
            state_checkpoints=checkpoints,
            kernel_options={"backend": "warpdrive"},
        )


@pytest.mark.parametrize("family", ["gdn", "kda"])
def test_paged_forward_fake_rejects_malformed_pool(family) -> None:
    """A compiled plain paged call leaves the pool to the operator, whose fake checks it."""
    module = importlib.import_module(f"attn_gym.linear.{family}.impl.warpdrive_ops")
    op = (
        module.chunk_gdn_warpdrive_packed_fwd_paged_op
        if family == "gdn"
        else module.chunk_warpdrive_packed_fwd_paged_op
    )
    q, k, value, gate, beta, _, cu = _operands(family).values()
    pool = torch.zeros(2, HEADS, DIM, DIM // 2, device="cuda")
    routes = torch.ones(1, dtype=torch.int32, device="cuda")
    out = torch.empty_like(value)
    with FakeTensorMode() as mode:
        q, k, value, gate, beta, pool, routes, cu, out = (
            mode.from_tensor(t) for t in (q, k, value, gate, beta, pool, routes, cu, out)
        )
        with pytest.raises(ValueError, match="paged state pool must have shape"):
            op(q, k, value, gate, beta, pool, routes, None, cu, DIM**-0.5, out)


@pytest.mark.parametrize("family", ["gdn", "kda"])
def test_warpdrive_call_rejects_dense_operands_that_pack_alike(family) -> None:
    """Packing ``[2, 4]`` and ``[4, 2]`` token grids gives the operator the same ``[1, 8]`` row, so
    the public call checks the dense split before packing."""
    q, k, value, gate, beta = make_paged_test_inputs(family, 4, batch=2, heads=HEADS)
    value = value.reshape(4, 2, *value.shape[2:])
    chunk = chunk_gdn if family == "gdn" else chunk_kda
    with pytest.raises(ValueError, match=r"v must have shape \[2, 4, ...\]"):
        chunk(q, k, value, gate, beta, kernel_options={"backend": "warpdrive"})


@pytest.mark.parametrize("family", ["gdn", "kda"])
def test_warpdrive_training_call_checks_operands_before_planning(family) -> None:
    """A recorded call plans its saved states from the operands, so it checks them first."""
    shape = (1, TOKENS, HEADS, 32)  # no warpdrive kernel takes K = V = 32
    q, k, value = (torch.randn(shape, device="cuda", dtype=torch.bfloat16, requires_grad=True) for _ in range(3))
    gate = -torch.rand(shape if family == "kda" else shape[:3], device="cuda", requires_grad=True)
    beta = torch.rand(shape[:3], device="cuda", requires_grad=True)
    chunk = chunk_gdn if family == "gdn" else chunk_kda
    with pytest.raises(ValueError, match="q must have shape"):
        chunk(q, k, value, gate, beta, kernel_options={"backend": "warpdrive"})
