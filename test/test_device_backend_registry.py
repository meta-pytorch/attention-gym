"""A package that owns another device type can supply the fused chunk kernels."""

import pytest
import torch

from attn_gym._backends import registry
from attn_gym.linear import chunk_gdn, chunk_kda

TOKENS, HEADS, DIM = 8, 2, 16


def _inputs(op_name: str) -> tuple[torch.Tensor, ...]:
    qkv = torch.randn(3, 1, TOKENS, HEADS, DIM, dtype=torch.bfloat16)
    gate_shape = (1, TOKENS, HEADS, DIM) if op_name == "chunk_kda" else (1, TOKENS, HEADS)
    return *qkv, -torch.rand(gate_shape), torch.rand(1, TOKENS, HEADS)


@pytest.fixture
def cpu_backend(monkeypatch):
    """Isolate the registry and mark the CPU entry points as already loaded."""
    monkeypatch.setattr(registry, "_HANDLERS", {})
    monkeypatch.setattr(registry, "_DISCOVERED", {"cpu"})
    return registry


@pytest.mark.parametrize(("op_name", "op"), [("chunk_kda", chunk_kda), ("chunk_gdn", chunk_gdn)])
def test_fused_call_runs_the_registered_handler(cpu_backend, op_name, op):
    received = {}

    def handler(q, k, v, gate, beta, initial_state, **kwargs):
        received.update(kwargs, initial_state=initial_state)
        return v, None

    cpu_backend.register_device_backend(op_name, "cpu", handler)
    q, k, v, gate, beta = _inputs(op_name)

    out, state = op(q, k, v, gate, beta, impl="fused")

    assert out is v and state is None
    assert received["scale"] == DIM**-0.5
    assert received["initial_state"] is None and received["cu_seqlens"] is None
    assert received["output_final_state"] is False
    assert received["kernel_options"] is not None

    # The public validation still runs before the handler.
    with pytest.raises((TypeError, ValueError)):
        op(q, k, v, gate, beta[:, :-1], impl="fused")

    # The reference implementation does not consult the registry.
    reference, _ = op(q, k, v, gate, beta, impl="reference")
    assert reference is not v

    cpu_backend.unregister_device_backend(op_name, "cpu")
    with pytest.raises(ValueError, match="CUDA"):
        op(q, k, v, gate, beta, impl="fused")


def test_entry_point_loads_once_for_its_device_type(cpu_backend, monkeypatch):
    def handler(*args, **kwargs):
        raise AssertionError("the lookup does not call the handler")

    loads = []

    class EntryPoint:
        def load(self):
            loads.append("load")
            return lambda: registry.register_device_backend("chunk_kda", "other", handler)

    def entry_points(*, group, name):
        assert group == registry.ENTRY_POINT_GROUP
        return [EntryPoint()] if name == "other" else []

    monkeypatch.setattr(registry, "entry_points", entry_points)

    assert registry.get_device_backend("chunk_gdn", "other") is None
    assert registry.get_device_backend("chunk_kda", "other") is handler
    assert registry.get_device_backend("chunk_kda", "cuda") is None
    assert loads == ["load"]
