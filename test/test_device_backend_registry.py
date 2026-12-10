"""A package that owns another device type can supply the fused chunk kernels."""

import os
import subprocess
import sys

import pytest
import torch

from attn_gym import backends
from attn_gym.linear import chunk_gdn, chunk_kda, chunk_mamba2

TOKENS, HEADS, DIM = 8, 2, 16


def _inputs(op_name: str) -> tuple[torch.Tensor, ...]:
    qkv = torch.randn(3, 1, TOKENS, HEADS, DIM, dtype=torch.bfloat16)
    gate_shape = (1, TOKENS, HEADS, DIM) if op_name == "chunk_kda" else (1, TOKENS, HEADS)
    gate = -torch.rand(gate_shape, dtype=torch.bfloat16)
    beta = torch.rand(1, TOKENS, HEADS, dtype=torch.bfloat16)
    return *qkv, gate, beta


@pytest.fixture(autouse=True)
def isolate_backends(monkeypatch):
    monkeypatch.setattr(backends, "_HANDLERS", {})


@pytest.mark.parametrize(("op_name", "op"), [("chunk_kda", chunk_kda), ("chunk_gdn", chunk_gdn)])
def test_fused_call_runs_the_registered_handler(op_name, op):
    calls = []

    def handler(q, k, v, gate, beta, initial_state, **kwargs):
        calls.append((gate.dtype, beta.dtype, initial_state, kwargs))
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
    gate_dtype, beta_dtype, recv_state, kw = calls[0]
    assert (gate_dtype, beta_dtype) == (torch.bfloat16, torch.bfloat16)
    assert recv_state is initial_state and kw["cu_seqlens"] is cu_seqlens
    assert kw["scale"] == 0.5 and kw["output_final_state"] is True
    assert kw["kernel_options"] is options
    if op_name == "chunk_kda":
        assert kw["fastmath"] is False

    # Validation runs before the handler; reference ignores the registry.
    with pytest.raises(ValueError, match="beta must have shape"):
        op(q, k, v, gate, beta[:, :-1], impl="fused", kernel_options=options)
    reference, _ = op(q, k, v, gate, beta, impl="reference")
    assert reference is not v and len(calls) == 1

    backends.unregister_device_backend(op_name, "cpu")
    with pytest.raises(ValueError, match="CUDA"):
        op(q, k, v, gate, beta, impl="fused")


def test_mamba2_dispatch_preserves_raw_steps_and_backend_options():
    x, B, C, z = torch.randn(4, 1, TOKENS, HEADS, DIM).unbind()
    dt = torch.rand(1, TOKENS, HEADS)
    A, D, bias = torch.rand(3, HEADS).unbind()
    offsets = torch.tensor([0, 3, TOKENS], dtype=torch.int32)
    state = torch.zeros(2, HEADS, DIM, DIM)
    options = {"plugin_option": 1}

    def handler(x_, dt_, A_, B_, C_, D_, z_, state_, **kwargs):
        assert all(a is b for a, b in zip((x_, dt_, A_, B_, C_, D_, z_, state_), inputs))
        assert kwargs["dt_bias"] is bias and kwargs["cu_seqlens"] is offsets
        assert kwargs["dt_limit"] == (0.1, 2.0) and kwargs["dt_softplus"]
        assert kwargs["output_final_state"] and kwargs["kernel_options"] is options
        return x_, state_

    backends.register_device_backend("chunk_mamba2", "cpu", handler)
    inputs = (x, dt, A, B, C, D, z, state)
    out, final = chunk_mamba2(
        *inputs,
        dt_bias=bias,
        dt_softplus=True,
        dt_limit=(0.1, 2.0),
        cu_seqlens=offsets,
        output_final_state=True,
        kernel_options=options,
    )
    assert out is x and final is state
    with pytest.raises(ValueError, match="dt must have shape"):
        chunk_mamba2(x, dt[:, :-1], A, B, C, kernel_options=options)
    with pytest.raises(ValueError, match="unsupported chunk_mamba2 kernel options"):
        chunk_mamba2(x, dt, A, B, C, impl="reference", kernel_options=options)


@pytest.mark.parametrize(
    ("args", "exc"),
    [
        (("chunk_kda", "cuda", lambda: None), ValueError),
        (("chunk_kda", "neuron:0", lambda: None), ValueError),
        (("chunk_kda", "Neuron", lambda: None), ValueError),
        (("", "neuron", lambda: None), ValueError),
        (("chunk_kda", "neuron", "not-callable"), TypeError),
    ],
)
def test_register_device_backend_rejects_invalid_args(args, exc):
    with pytest.raises(exc):
        backends.register_device_backend(*args)


def test_fullgraph_compile_tracks_registry_changes(fresh_compile_cache):
    @torch.compile(backend="eager", fullgraph=True)
    def run(x):
        return backends.dispatch_fused("chunk_gdn", x.device, lambda t: t + 1, x)

    x = torch.tensor(5)
    assert run(x).item() == 6
    backends.register_device_backend("chunk_gdn", "cpu", lambda t: t - 1)
    assert run(x).item() == 4
    backends.register_device_backend("chunk_gdn", "cpu", lambda t: t * 2)
    assert run(x).item() == 10
    backends.unregister_device_backend("chunk_gdn", "cpu")
    assert run(x).item() == 6

    backends.register_device_backend("chunk_kda", "cpu", lambda q, k, v, *a, **kw: (v + 1, None))
    q, k, v, gate, beta = _inputs("chunk_kda")
    compiled_kda = torch.compile(chunk_kda, backend="eager", fullgraph=True)
    out, state = compiled_kda(q, k, v, gate, beta, impl="fused", kernel_options={"neuron_lnc": 2})
    assert torch.equal(out, v + 1) and state is None


def test_entry_point_loading_warns_on_broken_plugin_and_runs_on_import(monkeypatch, tmp_path):
    scans = []

    class FakeEP:
        def __init__(self, name, value, loader):
            self.name, self.value, self._loader = name, value, loader

        def load(self):
            return self._loader()

    def good_handler(*args, **kwargs):
        return args[2], None

    def fail():
        raise AssertionError()

    monkeypatch.setattr(
        backends,
        "entry_points",
        lambda *, group: (
            scans.append(group)
            or [
                FakeEP("broken", "broken:reg", fail),
                FakeEP(
                    "other",
                    "other:reg",
                    lambda: (
                        lambda: backends.register_device_backend(
                            "chunk_kda", "other", good_handler
                        )
                    ),
                ),
            ]
        ),
    )
    with pytest.warns(RuntimeWarning, match=r"broken.*broken:reg.*AssertionError"):
        backends._load_entry_points()
    assert backends.get_device_backend("chunk_kda", "other") is good_handler
    assert scans == ["attn_gym.backends"]

    dist = tmp_path / "fake_plugin-0.1.dist-info"
    dist.mkdir()
    (dist / "METADATA").write_text("Metadata-Version: 2.1\nName: fake-plugin\nVersion: 0.1\n")
    (dist / "entry_points.txt").write_text("[attn_gym.backends]\nfake = fake_plugin:register\n")
    (tmp_path / "fake_plugin.py").write_text(
        "from attn_gym.backends import register_device_backend\n"
        "def register(): register_device_backend('chunk_kda', 'fake', lambda *a, **k: None)\n"
    )
    env = {**os.environ, "PYTHONPATH": f"{tmp_path}{os.pathsep}{os.environ.get('PYTHONPATH', '')}"}
    proc = subprocess.run(
        [
            sys.executable,
            "-c",
            "import attn_gym; assert attn_gym.backends.get_device_backend('chunk_kda', 'fake')",
        ],
        env=env,
        capture_output=True,
        text=True,
        check=False,
    )
    assert proc.returncode == 0, proc.stderr
