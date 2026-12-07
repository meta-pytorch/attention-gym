"""A package that owns another device type can supply the fused chunk kernels."""

import pytest
import torch

from attn_gym import backends
from attn_gym.linear import chunk_gdn, chunk_kda

TOKENS, HEADS, DIM = 8, 2, 16


def _inputs(op_name: str) -> tuple[torch.Tensor, ...]:
    qkv = torch.randn(3, 1, TOKENS, HEADS, DIM, dtype=torch.bfloat16)
    gate_shape = (1, TOKENS, HEADS, DIM) if op_name == "chunk_kda" else (1, TOKENS, HEADS)
    return *qkv, -torch.rand(gate_shape), torch.rand(1, TOKENS, HEADS)


@pytest.fixture(autouse=True)
def isolate_backends(monkeypatch):
    monkeypatch.setattr(backends, "_HANDLERS", {})


@pytest.mark.parametrize(("op_name", "op"), [("chunk_kda", chunk_kda), ("chunk_gdn", chunk_gdn)])
def test_fused_call_runs_the_registered_handler(op_name, op):
    received = {}

    def handler(q, k, v, gate, beta, initial_state, **kwargs):
        received.update(kwargs, initial_state=initial_state)
        return v, None

    backends.register_device_backend(op_name, "cpu", handler)
    q, k, v, gate, beta = _inputs(op_name)
    options = {"neuron_lnc": 2}

    out, state = op(q, k, v, gate, beta, impl="fused", kernel_options=options)

    assert out is v and state is None
    assert received["scale"] == DIM**-0.5
    assert received["initial_state"] is None and received["cu_seqlens"] is None
    assert received["output_final_state"] is False
    assert received["kernel_options"] is options

    # The public validation still runs before the handler.
    with pytest.raises(ValueError, match="beta must have shape"):
        op(q, k, v, gate, beta[:, :-1], impl="fused", kernel_options=options)

    # The reference implementation does not consult the registry.
    reference, _ = op(q, k, v, gate, beta, impl="reference")
    assert reference is not v

    backends.unregister_device_backend(op_name, "cpu")
    with pytest.raises(ValueError, match="CUDA"):
        op(q, k, v, gate, beta, impl="fused")


def test_dispatch_fused_uses_registered_handler_or_cuda_impl_in_fullgraph():
    def cuda_impl(x, *, value):
        return x + value

    def handler(x, *, value):
        return x - value

    @torch.compile(backend="eager", fullgraph=True)
    def run(x):
        return backends.dispatch_fused("example", x.device, cuda_impl, x, value=3)

    x = torch.tensor(5)
    assert run(x).item() == 8
    backends.register_device_backend("example", "cpu", handler)
    assert run(x).item() == 2


def test_entry_point_registers_handler_without_scanning_on_lookup(monkeypatch):
    def handler(*args, **kwargs):
        raise AssertionError("the lookup does not call the handler")

    scans = []

    class EntryPoint:
        def load(self):
            return lambda: backends.register_device_backend("chunk_kda", "other", handler)

    def entry_points(*, group):
        scans.append(group)
        return [EntryPoint()]

    monkeypatch.setattr(backends, "entry_points", entry_points)
    backends._load_entry_points()

    assert backends.get_device_backend("chunk_kda", "other") is handler
    assert backends.get_device_backend("chunk_gdn", "other") is None
    assert backends.get_device_backend("chunk_kda", "cuda") is None
    assert scans == [backends.ENTRY_POINT_GROUP]


def test_broken_entry_point_warns_without_blocking_other_plugins(monkeypatch):
    def handler(*args, **kwargs):
        return args[2], None

    class BrokenEntryPoint:
        name = "broken"

        def load(self):
            raise RuntimeError("boom")

    class GoodEntryPoint:
        name = "good"

        def load(self):
            return lambda: backends.register_device_backend("chunk_gdn", "good", handler)

    monkeypatch.setattr(
        backends, "entry_points", lambda *, group: [BrokenEntryPoint(), GoodEntryPoint()]
    )
    with pytest.warns(RuntimeWarning, match="broken"):
        backends._load_entry_points()

    assert backends.get_device_backend("chunk_gdn", "good") is handler


@pytest.mark.parametrize(("op_name", "op"), [("chunk_kda", chunk_kda), ("chunk_gdn", chunk_gdn)])
def test_registered_chunk_op_compiles_fullgraph(op_name, op):
    def handler(q, k, v, gate, beta, initial_state, **kwargs):
        return v + 1, None

    backends.register_device_backend(op_name, "cpu", handler)
    q, k, v, gate, beta = _inputs(op_name)

    @torch.compile(backend="eager", fullgraph=True)
    def run(q, k, v, gate, beta):
        return op(q, k, v, gate, beta, impl="fused", kernel_options={"neuron_lnc": 2})

    out, state = run(q, k, v, gate, beta)
    assert torch.equal(out, v + 1)
    assert state is None
