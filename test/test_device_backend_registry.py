"""A package that owns another device type can supply the fused chunk kernels."""

import os
import subprocess
import sys

import pytest
import torch

from attn_gym import backends
from attn_gym.linear import chunk_gdn, chunk_kda

TOKENS, HEADS, DIM = 8, 2, 16


def _inputs(op_name: str) -> tuple[torch.Tensor, ...]:
    qkv = torch.randn(3, 1, TOKENS, HEADS, DIM, dtype=torch.bfloat16)
    gate_shape = (1, TOKENS, HEADS, DIM) if op_name == "chunk_kda" else (1, TOKENS, HEADS)
    return (
        *qkv,
        -torch.rand(gate_shape, dtype=torch.bfloat16),
        torch.rand(1, TOKENS, HEADS, dtype=torch.bfloat16),
    )


@pytest.fixture(autouse=True)
def isolate_backends(monkeypatch):
    monkeypatch.setattr(backends, "_HANDLERS", {})


@pytest.mark.parametrize(("op_name", "op"), [("chunk_kda", chunk_kda), ("chunk_gdn", chunk_gdn)])
def test_fused_call_runs_the_registered_handler(op_name, op):
    calls = []

    def handler(q, k, v, gate, beta, initial_state, **kwargs):
        calls.append(
            {
                "gate_dtype": gate.dtype,
                "beta_dtype": beta.dtype,
                "initial_state": initial_state,
                **kwargs,
            }
        )
        return v, initial_state

    backends.register_device_backend(op_name, "cpu", handler)
    q, k, v, gate, beta = _inputs(op_name)
    initial_state = torch.zeros(2, HEADS, DIM, DIM, dtype=torch.bfloat16)
    cu_seqlens = torch.tensor([0, 3, TOKENS], dtype=torch.int32)
    options = {"neuron_lnc": 2}
    extra = {"fastmath": False} if op_name == "chunk_kda" else {}

    out, state = op(
        q,
        k,
        v,
        gate,
        beta,
        initial_state,
        cu_seqlens=cu_seqlens,
        scale=0.5,
        output_final_state=True,
        impl="fused",
        kernel_options=options,
        **extra,
    )

    assert out is v and state is initial_state
    assert len(calls) == 1
    received = calls[0]
    assert received["scale"] == 0.5
    assert received["initial_state"] is initial_state
    assert received["cu_seqlens"] is cu_seqlens
    assert received["output_final_state"] is True
    assert received["kernel_options"] is options
    assert received["gate_dtype"] == torch.bfloat16
    assert received["beta_dtype"] == torch.bfloat16
    if op_name == "chunk_kda":
        assert received["fastmath"] is False

    # Public shape validation still runs before the handler.
    with pytest.raises(ValueError, match="beta must have shape"):
        op(q, k, v, gate, beta[:, :-1], impl="fused", kernel_options=options)
    assert len(calls) == 1

    # The reference implementation does not consult the registry.
    reference, _ = op(q, k, v, gate, beta, impl="reference")
    assert reference is not v
    assert len(calls) == 1

    backends.unregister_device_backend(op_name, "cpu")
    with pytest.raises(ValueError, match="CUDA"):
        op(q, k, v, gate, beta, impl="fused")


def test_register_device_backend_validates_arguments():
    def handler(*args, **kwargs):
        return args, kwargs

    with pytest.raises(ValueError, match="cuda"):
        backends.register_device_backend("chunk_kda", "cuda", handler)
    with pytest.raises(ValueError, match="device_type"):
        backends.register_device_backend("chunk_kda", "neuron:0", handler)
    with pytest.raises(ValueError, match="device_type"):
        backends.register_device_backend("chunk_kda", "Neuron", handler)
    with pytest.raises(ValueError, match="op_name"):
        backends.register_device_backend("", "neuron", handler)
    with pytest.raises(TypeError, match="callable"):
        backends.register_device_backend("chunk_kda", "neuron", "not-callable")


def test_dispatch_fused_tracks_registration_replacement_and_unregistration_in_fullgraph(
    fresh_compile_cache,
):
    def cuda_impl(x, *, value):
        return x + value

    def handler_a(x, *, value):
        return x - value

    def handler_b(x, *, value):
        return x * value

    @torch.compile(backend="eager", fullgraph=True)
    def run(x):
        return backends.dispatch_fused("example", x.device, cuda_impl, x, value=3)

    x = torch.tensor(5)
    assert run(x).item() == 8
    backends.register_device_backend("example", "cpu", handler_a)
    assert run(x).item() == 2
    backends.register_device_backend("example", "cpu", handler_b)
    assert run(x).item() == 15
    backends.unregister_device_backend("example", "cpu")
    assert run(x).item() == 8


def test_entry_point_discovery_warns_on_failure_and_registers_once(monkeypatch):
    def handler(*args, **kwargs):
        raise AssertionError("the lookup does not call the handler")

    scans = []

    class BrokenEntryPoint:
        name = "broken"
        value = "broken_pkg:register"

        def load(self):
            raise AssertionError()

    class GoodEntryPoint:
        name = "other"
        value = "other_pkg:register"

        def load(self):
            return lambda: backends.register_device_backend("chunk_kda", "other", handler)

    def fake_entry_points(*, group):
        scans.append(group)
        return [BrokenEntryPoint(), GoodEntryPoint()]

    monkeypatch.setattr(backends, "entry_points", fake_entry_points)
    with pytest.warns(RuntimeWarning, match=r"broken.*broken_pkg:register.*AssertionError"):
        backends._load_entry_points()

    assert backends.get_device_backend("chunk_kda", "other") is handler
    assert backends.get_device_backend("chunk_gdn", "other") is None
    assert backends.get_device_backend("chunk_kda", "cuda") is None
    assert scans == ["attn_gym.backends"]


def test_import_attn_gym_loads_installed_entry_point_in_fresh_process(tmp_path):
    dist_info = tmp_path / "fake_plugin-0.1.dist-info"
    dist_info.mkdir()
    (dist_info / "METADATA").write_text("Metadata-Version: 2.1\nName: fake-plugin\nVersion: 0.1\n")
    (dist_info / "entry_points.txt").write_text(
        "[attn_gym.backends]\nfake = fake_plugin:register\n"
    )
    (tmp_path / "fake_plugin.py").write_text(
        "import attn_gym\n"
        "from attn_gym.backends import register_device_backend\n"
        "def handler(*args, **kwargs):\n"
        "    return args, kwargs\n"
        "def register():\n"
        "    register_device_backend('chunk_kda', 'fake', handler)\n"
    )

    env = os.environ.copy()
    existing = env.get("PYTHONPATH", "")
    env["PYTHONPATH"] = f"{tmp_path}{os.pathsep}{existing}" if existing else str(tmp_path)
    result = subprocess.run(
        [
            sys.executable,
            "-c",
            (
                "import attn_gym; "
                "assert attn_gym.backends.get_device_backend('chunk_kda', 'fake') is not None"
            ),
        ],
        env=env,
        capture_output=True,
        text=True,
        check=False,
    )
    assert result.returncode == 0, result.stderr


@pytest.mark.parametrize(("op_name", "op"), [("chunk_kda", chunk_kda), ("chunk_gdn", chunk_gdn)])
def test_registered_chunk_op_compiles_fullgraph(fresh_compile_cache, op_name, op):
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
