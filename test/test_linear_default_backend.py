# Copyright (c) 2026 Meta Platforms, Inc. and affiliates.
# All rights reserved.
#
# This source code is licensed under the BSD-style license found in the
# LICENSE file in the root directory of this source tree.

"""Backend selection for public KDA and GDN calls. Dispatch probes exercise the device and
call-specific rules without launching kernels; GPU tests compare real outputs and gradients
with the explicitly selected backend.
"""

from __future__ import annotations

import functools

import pytest
import torch

from attn_gym._backends import arch
from attn_gym._backends.arch import cuda_runs_sm100_kernels
from attn_gym.linear import chunk_gdn, chunk_kda, paged_chunk_gdn, paged_chunk_kda, recurrent_gdn_decode
from attn_gym.linear._delta_rule import validation
from attn_gym.linear.gdn import api as gdn_api
from attn_gym.linear.kda import api as kda_api
from attn_gym.linear.types import ReplayState
from attn_gym.testing import (
    cumulative_sequence_offsets,
    make_gdn_test_inputs,
    sentinel_state_checkpoints,
    strided_state_pool,
)
from attn_gym.testing.kda import make_kda_test_inputs

pytestmark = pytest.mark.skipif(not torch.cuda.is_available(), reason="chunk ops require CUDA")

# The SM100 family: SM100, SM103 and SM107 (simulated with a CuTeDSL that targets it).
BLACKWELL = ((10, 0), (10, 3), (10, 7))
ON_SM100 = cuda_runs_sm100_kernels()
OTHER_GPUS = ((8, 0), (9, 0), (12, 0))
PROBED = {
    kda_api: (
        "_warpdrive_chunk_forward",
        "_fused_chunk_forward",
        "_warpdrive_paged_chunk_forward",
        "_fused_paged_chunk_forward",
    ),
    gdn_api: (
        "warpdrive_chunk_forward",
        "fused_chunk_forward",
        "warpdrive_paged_chunk_forward",
        "fused_paged_chunk_forward",
    ),
}


@pytest.fixture
def dispatched(monkeypatch):
    """Record which backend each public call selects instead of running it."""
    calls: list[str] = []
    for module, names in PROBED.items():
        for name in names:
            backend = "warpdrive" if "warpdrive" in name else "fused"

            def probe(*args, backend=backend, **kwargs):
                calls.append(backend)
                return None, None

            monkeypatch.setattr(module, name, probe)
    return calls


def _simulate_capability(monkeypatch, capability: tuple[int, int], *, cutedsl_targets_rubin: bool = True) -> None:
    """Simulate GPU and compiler support at the selector. Patching torch.cuda directly would
    also change the capability seen by Dynamo's process-wide trace rules."""
    monkeypatch.setattr(arch, "cutedsl_targets_rubin", lambda: cutedsl_targets_rubin)
    selected = arch.runs_sm100_kernels(capability)
    monkeypatch.setattr(validation, "cuda_runs_sm100_kernels", lambda _device: selected)
    monkeypatch.setattr(validation, "_TVM_FFI_INSTALLED", True)


@pytest.mark.parametrize(
    ("capability", "expected"),
    [(capability, "warpdrive") for capability in BLACKWELL] + [(capability, "fused") for capability in OTHER_GPUS],
)
def test_delta_rule_decode_arch(monkeypatch, capability, expected):
    from attn_gym.linear._delta_rule import decode_dispatch
    from attn_gym.testing.triton_budget import emulate_device_dispatch

    monkeypatch.setattr(torch.version, "hip", None)
    monkeypatch.setattr(arch, "cutedsl_targets_rubin", lambda: True)
    monkeypatch.setattr(validation, "_CUTEDSL_INSTALLED", True)
    monkeypatch.setattr(validation, "_TVM_FFI_INSTALLED", True)
    cache = torch.empty(2, 1, 128, 128, device="cuda")
    with emulate_device_dispatch(capability, torch.cuda.get_device_properties(0).shared_memory_per_block_optin):
        for op_name in ("recurrent_gdn_decode", "recurrent_kda_decode"):
            assert decode_dispatch.select_decode_backend(op_name, "auto", cache) == expected
        if capability == (10, 7):
            monkeypatch.setattr(arch, "cutedsl_targets_rubin", lambda: False)
            arch.device_runs_sm100_kernels.cache_clear()
            for op_name in ("recurrent_gdn_decode", "recurrent_kda_decode"):
                assert decode_dispatch.select_decode_backend(op_name, "auto", cache) == "fused"


@pytest.mark.parametrize(
    ("cutedsl", "tvm_ffi", "dims", "expected"),
    [
        # dims is (V, K): auto uses warpdrive on SM100-family when K >= 64 and K % 8 == 0.
        (True, True, (128, 128), "warpdrive"),
        (True, True, (64, 64), "warpdrive"),
        (True, True, (48, 64), "warpdrive"),
        (True, True, (192, 96), "warpdrive"),
        (True, True, (128, 256), "warpdrive"),
        (True, True, (256, 256), "warpdrive"),
        (True, True, (32, 32), "fused"),
        (True, True, (128, 48), "fused"),
        (True, True, (97, 97), "fused"),
        (True, True, (128, 97), "fused"),
        (False, True, (128, 128), "fused"),
        (True, False, (128, 128), "fused"),
    ],
)
def test_delta_rule_decode_backend(monkeypatch, cutedsl, tvm_ffi, dims, expected):
    from attn_gym.linear._delta_rule import decode_dispatch

    monkeypatch.setattr(decode_dispatch, "device_runs_sm100_kernels", lambda device: True)
    monkeypatch.setattr(decode_dispatch, "device_runs_decode_warpdrive", lambda device: True)
    monkeypatch.setattr(validation, "_CUTEDSL_INSTALLED", cutedsl)
    monkeypatch.setattr(validation, "_TVM_FFI_INSTALLED", tvm_ffi)
    cache = torch.empty(2, 1, *dims, device="cuda")
    for op_name in ("recurrent_gdn_decode", "recurrent_kda_decode"):
        assert decode_dispatch.select_decode_backend(op_name, "auto", cache) == expected
        assert decode_dispatch.select_decode_backend(op_name, "fused", cache) == "fused"
        if not cutedsl or not tvm_ffi:
            with pytest.raises(ImportError, match="attn-gym"):
                decode_dispatch.select_decode_backend(op_name, "warpdrive", cache)
        else:
            assert decode_dispatch.select_decode_backend(op_name, "warpdrive", cache) == "warpdrive"


@pytest.mark.parametrize(
    ("capability", "hip", "rubin_ok", "explicit_ok"),
    [
        ((8, 0), None, True, True),
        ((8, 9), None, True, True),
        ((9, 0), None, True, True),
        ((10, 0), None, True, True),
        ((10, 3), None, True, True),
        ((10, 7), None, True, True),
        ((12, 0), None, True, True),
        ((7, 5), None, True, False),
        ((10, 7), None, False, False),
        ((10, 3), "6.2", True, False),
    ],
)
def test_delta_rule_decode_explicit_warpdrive_arch(monkeypatch, capability, hip, rubin_ok, explicit_ok):
    from attn_gym.linear._delta_rule import decode_dispatch
    from attn_gym.testing.triton_budget import emulate_device_dispatch

    monkeypatch.setattr(arch, "cutedsl_targets_rubin", lambda: rubin_ok)
    monkeypatch.setattr(validation, "_CUTEDSL_INSTALLED", True)
    monkeypatch.setattr(validation, "_TVM_FFI_INSTALLED", True)
    cache = torch.empty(2, 1, 32, 32, device="cuda")
    with emulate_device_dispatch(capability, torch.cuda.get_device_properties(0).shared_memory_per_block_optin):
        monkeypatch.setattr(torch.version, "hip", hip)
        for op_name in ("recurrent_gdn_decode", "recurrent_kda_decode"):
            if explicit_ok:
                assert decode_dispatch.select_decode_backend(op_name, "warpdrive", cache) == "warpdrive"
            else:
                with pytest.raises(ValueError, match="NVIDIA SM80"):
                    decode_dispatch.select_decode_backend(op_name, "warpdrive", cache)


def test_gdn_decode_rejects_unsupported_backend(monkeypatch):
    gate = torch.zeros(1, 1, 1, device="cuda")
    bias = torch.zeros(1, device="cuda")
    slots = torch.ones(1, device="cuda", dtype=torch.int32)
    with pytest.raises(ValueError, match="backend"):
        recurrent_gdn_decode(
            torch.empty(1, 96, device="cuda"),
            gate,
            gate,
            bias,
            bias,
            torch.empty(2, 1, 32, 32, device="cuda"),
            slots,
            kernel_options={"backend": "triton"},
        )
    from attn_gym.linear._delta_rule import decode_dispatch

    monkeypatch.setattr(torch.version, "hip", "6.2")
    decode_dispatch.device_runs_decode_warpdrive.cache_clear()
    try:
        with pytest.raises(ValueError, match="backend='warpdrive'"):
            recurrent_gdn_decode(
                torch.empty(1, 96, device="cuda"),
                gate,
                gate,
                bias,
                bias,
                torch.empty(2, 1, 32, 32, device="cuda"),
                slots,
                kernel_options={"backend": "warpdrive"},
            )
    finally:
        decode_dispatch.device_runs_decode_warpdrive.cache_clear()


def test_kda_decode_rejects_unsupported_backend(monkeypatch):
    from attn_gym.linear import recurrent_kda_decode

    gate = torch.zeros(1, 1, 1, 32, device="cuda")
    beta = torch.zeros(1, 1, 1, device="cuda")
    a_log = torch.zeros(1, device="cuda")
    dt_bias = torch.zeros(1, 32, device="cuda")
    slots = torch.ones(1, device="cuda", dtype=torch.int32)
    with pytest.raises(ValueError, match="backend"):
        recurrent_kda_decode(
            torch.empty(1, 96, device="cuda"),
            gate,
            beta,
            a_log,
            dt_bias,
            torch.empty(2, 1, 32, 32, device="cuda"),
            slots,
            kernel_options={"backend": "triton"},
        )
    from attn_gym.linear._delta_rule import decode_dispatch

    monkeypatch.setattr(torch.version, "hip", "6.2")
    decode_dispatch.device_runs_decode_warpdrive.cache_clear()
    try:
        with pytest.raises(ValueError, match="backend='warpdrive'"):
            recurrent_kda_decode(
                torch.empty(1, 96, device="cuda"),
                gate,
                beta,
                a_log,
                dt_bias,
                torch.empty(2, 1, 32, 32, device="cuda"),
                slots,
                kernel_options={"backend": "warpdrive"},
            )
    finally:
        decode_dispatch.device_runs_decode_warpdrive.cache_clear()


def _kda_inputs(dtype=torch.bfloat16, *, tokens=32, heads=2):
    """Normalized Q/K, gates in ``[-1, 0]`` and betas in ``[0, 1]``."""
    return make_kda_test_inputs(
        tokens, heads=heads, dtype=dtype, normalize_qk=True, gate_scale=1.0, log_uniform_gate=False
    )


def _gdn_inputs(dtype=torch.bfloat16, *, tokens=32, heads=2, dim=128):
    """Normalized Q/K, gates in ``[-5, 0]`` and betas in ``[0, 1]``."""
    q, k, v, gate, beta, _state, _offsets = make_gdn_test_inputs(
        tokens, key_heads=heads, value_heads=heads, key_dim=dim, dtype=dtype, value_scale=1.0
    )
    return q, k, v, gate, beta


def _inputs(family, **kwargs):
    return _kda_inputs(**kwargs) if family == "kda" else _gdn_inputs(**kwargs)


def _pool(prefix: int = 0):
    """Return a three-slot FP32 pool (with its storage) and the route of one sequence to slot 1.

    The slot stride stays 16-byte aligned; ``prefix=1`` misaligns the base by 4 bytes.
    """
    storage, pool = strided_state_pool(3, 2, 128, 128, prefix=prefix, suffix=4 - prefix)
    return storage, pool, torch.tensor([1], device="cuda", dtype=torch.int32)


def _run_kda(**kwargs):
    q, k, v, gate, beta = _kda_inputs(kwargs.pop("dtype", torch.bfloat16))
    chunk_kda(q, k, v, gate, beta, **kwargs)


def _run_gdn(**kwargs):
    q, k, v, gate, beta = _gdn_inputs(dim=kwargs.pop("dim", 128))
    chunk_gdn(q, k, v, gate, beta, **kwargs)


def _checkpoints(requested: bool):
    """Request a checkpoint at position zero to exercise dispatch without writing a slot."""
    return sentinel_state_checkpoints([0], (2, 128, 128)) if requested else None


def _run_paged_kda(prefix=0, replay=False, dtype=torch.bfloat16, kernel_options=None, checkpoints=False):
    _storage, pool, indices = _pool(prefix)
    replay_state = None
    if replay:
        layout = ReplayState.slot_layout(2, 128)
        replay_state = ReplayState(*(torch.zeros((3, *shape), dtype=dt, device="cuda") for shape, dt in layout))
    with torch.no_grad():
        paged_chunk_kda(
            *_kda_inputs(dtype),
            pool,
            indices,
            replay_state=replay_state,
            kernel_options=kernel_options,
            state_checkpoints=_checkpoints(checkpoints),
        )


def _run_paged_gdn(prefix=0, replay=False, kernel_options=None, checkpoints=False):
    _storage, pool, indices = _pool(prefix)
    replay_state = None
    if replay:
        layout = ReplayState.slot_layout(2, 128, scalar_gate=True)
        replay_state = ReplayState(*(torch.zeros((3, *shape), dtype=dt, device="cuda") for shape, dt in layout))
    with torch.no_grad():
        paged_chunk_gdn(
            *_gdn_inputs(),
            pool,
            indices,
            replay_state=replay_state,
            kernel_options=kernel_options,
            state_checkpoints=_checkpoints(checkpoints),
        )


SERVED = {
    "chunk_kda bf16": lambda: _run_kda(),
    "chunk_kda fp16": lambda: _run_kda(dtype=torch.float16),
    "chunk_kda fp32 (runs in bf16)": lambda: _run_kda(dtype=torch.float32),
    "chunk_kda with states": lambda: _run_kda(
        initial_state=torch.zeros(1, 2, 128, 128, device="cuda"), output_final_state=True
    ),
    "chunk_kda fastmath=False": lambda: _run_kda(fastmath=False),
    "chunk_gdn d128": lambda: _run_gdn(),
    "chunk_gdn d64": lambda: _run_gdn(dim=64),
    "paged_chunk_kda aligned pool": lambda: _run_paged_kda(),
    "paged_chunk_kda fp16": lambda: _run_paged_kda(dtype=torch.float16),
    "paged_chunk_gdn aligned pool": lambda: _run_paged_gdn(),
    "paged_chunk_kda replay_state": lambda: _run_paged_kda(replay=True),
    "paged_chunk_gdn replay_state": lambda: _run_paged_gdn(replay=True),
    "paged_chunk_kda misaligned pool": lambda: _run_paged_kda(prefix=1),
    "paged_chunk_gdn misaligned pool": lambda: _run_paged_gdn(prefix=1),
    "paged_chunk_kda state_checkpoints": lambda: _run_paged_kda(checkpoints=True),
    "paged_chunk_kda replay_state state_checkpoints": lambda: _run_paged_kda(replay=True, checkpoints=True),
    "paged_chunk_gdn state_checkpoints": lambda: _run_paged_gdn(checkpoints=True),
    "paged_chunk_gdn replay_state state_checkpoints": lambda: _run_paged_gdn(replay=True, checkpoints=True),
}


@pytest.mark.parametrize("capability", BLACKWELL)
@pytest.mark.parametrize("case", SERVED)
def test_default_runs_warpdrive_on_sm100_family(monkeypatch, dispatched, capability, case):
    _simulate_capability(monkeypatch, capability)
    monkeypatch.setattr(validation, "_CUTEDSL_INSTALLED", True)
    SERVED[case]()
    assert dispatched == ["warpdrive"]


@pytest.mark.parametrize("run", [_run_kda, _run_paged_kda], ids=["chunk", "paged"])
@pytest.mark.parametrize(
    ("capability", "backend", "honored", "ignored"),
    [
        *((capability, "warpdrive", "intra_chunk_dtypes", "schedule") for capability in BLACKWELL),
        *((capability, "fused", "schedule", "intra_chunk_dtypes") for capability in OTHER_GPUS),
    ],
)
def test_default_backend_honors_or_rejects_kda_options(
    monkeypatch, dispatched, run, capability, backend, honored, ignored
):
    """An option never steers ``"auto"``: the GPU picks the backend, which then takes or rejects it."""
    _simulate_capability(monkeypatch, capability)
    monkeypatch.setattr(validation, "_CUTEDSL_INSTALLED", True)
    values = {"schedule": "static", "intra_chunk_dtypes": "tf32"}
    with pytest.raises(ValueError, match=rf"'{backend}' backend, which cannot honor kernel_options\['{ignored}'\]"):
        run(kernel_options={ignored: values[ignored]})
    assert not dispatched
    run(kernel_options={honored: values[honored]})
    assert dispatched == [backend]


@pytest.mark.parametrize("capability", OTHER_GPUS)
@pytest.mark.parametrize("case", SERVED)
def test_default_runs_fused_off_sm100_family(monkeypatch, dispatched, capability, case):
    _simulate_capability(monkeypatch, capability)
    SERVED[case]()
    assert dispatched == ["fused"]


@pytest.mark.parametrize("case", SERVED)
@pytest.mark.parametrize("cutedsl, tvm_ffi", [(False, True), (True, False)])
def test_default_runs_fused_without_warpdrive_runtime(monkeypatch, dispatched, case, cutedsl, tvm_ffi):
    _simulate_capability(monkeypatch, (10, 0))
    monkeypatch.setattr(validation, "_CUTEDSL_INSTALLED", cutedsl)
    monkeypatch.setattr(validation, "_TVM_FFI_INSTALLED", tvm_ffi)
    SERVED[case]()
    assert dispatched == ["fused"]


@pytest.mark.parametrize("case", SERVED)
def test_default_runs_fused_on_rubin_without_a_cutedsl_that_targets_it(monkeypatch, dispatched, case):
    """SM107 needs CuTeDSL 4.8+ (``runs_sm100_kernels``); with an older one it stays on fused."""
    _simulate_capability(monkeypatch, (10, 7), cutedsl_targets_rubin=False)
    monkeypatch.setattr(validation, "_CUTEDSL_INSTALLED", True)
    SERVED[case]()
    assert dispatched == ["fused"]


@pytest.mark.parametrize("capability", (*BLACKWELL, (9, 0)))
def test_explicit_backends_are_never_rerouted(monkeypatch, dispatched, capability):
    """Explicit choices hold on every device and route, including checkpointed calls."""
    _simulate_capability(monkeypatch, capability)
    fused, warpdrive = {"backend": "fused"}, {"backend": "warpdrive"}
    _run_kda(kernel_options=fused)
    _run_gdn(kernel_options=fused)
    _run_paged_kda(prefix=1, kernel_options=warpdrive)
    _run_gdn(kernel_options=warpdrive)
    _run_paged_kda(replay=True, kernel_options=fused)
    _run_paged_kda(replay=True, kernel_options=warpdrive)
    for run in (_run_paged_kda, _run_paged_gdn):
        run(kernel_options=warpdrive, checkpoints=True)
    assert dispatched == [
        "fused",
        "fused",
        "warpdrive",
        "warpdrive",
        "fused",
        "warpdrive",
        "warpdrive",
        "warpdrive",
    ]


needs_warpdrive = pytest.mark.skipif(
    not ON_SM100 or not validation.warpdrive_installed(),
    reason="the warpdrive backend requires an SM100-family GPU and CuTeDSL",
)


def _train(op, inputs, initial_state, **kwargs):
    """Run one forward and backward; return the output, final state, and every gradient."""
    leaves = [tensor.detach().clone().requires_grad_() for tensor in (*inputs, initial_state)]
    output, final_state = op(*leaves[:5], leaves[5], output_final_state=True, **kwargs)
    cotangents = (torch.ones_like(output), torch.ones_like(final_state))
    grads = torch.autograd.grad((output, final_state), leaves, cotangents)
    return output, final_state, *grads


def _assert_bitwise(actual, expected):
    for got, want in zip(actual, expected, strict=True):
        assert torch.equal(got, want)


def _two_sequences():
    return torch.tensor([0, 20, 32], device="cuda", dtype=torch.int32)


@needs_warpdrive
@pytest.mark.parametrize("name", ["kda bf16", "kda fp16", "kda fastmath=False", "gdn bf16", "gdn fp16"])
def test_default_reproduces_the_selected_backend(name):
    """The default matches explicit warpdrive for outputs, final state and every gradient."""
    family, variant = name.split(" ")
    dtype = torch.float16 if variant == "fp16" else torch.bfloat16
    kwargs = {"fastmath": False} if variant == "fastmath=False" else {}
    op, inputs = (chunk_kda, _kda_inputs(dtype)) if family == "kda" else (chunk_gdn, _gdn_inputs(dtype))
    initial_state = torch.randn(2, 2, 128, 128, device="cuda") * 0.01
    default, selected = (
        _train(
            op,
            inputs,
            initial_state,
            cu_seqlens=_two_sequences(),
            kernel_options=options,
            **kwargs,
        )
        for options in ({"autotune": False}, {"backend": "warpdrive", "autotune": False})
    )
    _assert_bitwise(default, selected)


@needs_warpdrive
@pytest.mark.parametrize("name", ["kda bf16", "kda fp16", "kda fastmath=False", "gdn bf16"])
def test_default_stages_select_like_the_public_op(name):
    """The staged entry points behind context parallelism resolve the default as the ops do."""
    from attn_gym.linear.gdn.stages import ChunkGDNWarpdrivePrepared, chunk_gdn_prepare
    from attn_gym.linear.kda.stages import ChunkKDAWarpdrivePrepared, chunk_kda_prepare

    family, variant = name.split(" ")
    dtype = torch.float16 if variant == "fp16" else torch.bfloat16
    if family == "kda":
        prepared = chunk_kda_prepare(
            *_kda_inputs(dtype),
            cu_seqlens=_two_sequences(),
            fastmath=variant != "fastmath=False",
        )
        assert isinstance(prepared, ChunkKDAWarpdrivePrepared)
    else:
        prepared = chunk_gdn_prepare(*_gdn_inputs(dtype), cu_seqlens=_two_sequences())
        assert isinstance(prepared, ChunkGDNWarpdrivePrepared)


def _relative_rms(actual: torch.Tensor, expected: torch.Tensor) -> float:
    error = (actual.double() - expected.double()).square().mean().sqrt()
    return (error / expected.double().square().mean().sqrt()).item()


def _run_paged(family, backend, *, compiled=False, route="aligned", checkpoint_at=None):
    """Run one paged call from a seeded pool; return the output and every buffer it mutates.

    ``backend="auto"`` omits the backend. ``compiled`` runs the call under
    ``torch.compile(fullgraph=True)``.
    """
    inputs = _inputs(family, tokens=32 if checkpoint_at is None else 128)
    torch.manual_seed(1)
    _storage, pool, indices = _pool(prefix=int(route == "misaligned"))
    pool.mul_(0.01)
    extra = {}
    if route == "replay":
        layout = ReplayState.slot_layout(2, 128, scalar_gate=family == "gdn")
        extra["replay_state"] = ReplayState(
            *(torch.zeros((3, *shape), dtype=dt, device="cuda") for shape, dt in layout)
        )
    if checkpoint_at is not None:
        extra["state_checkpoints"] = sentinel_state_checkpoints([checkpoint_at], (2, 128, 128))
    options = {"autotune": False} if backend == "auto" else {"backend": backend, "autotune": False}
    op = functools.partial(paged_chunk_kda if family == "kda" else paged_chunk_gdn, kernel_options=options)
    if compiled:
        op = torch.compile(op, fullgraph=True)
    with torch.no_grad():
        output = op(*inputs, pool, indices, **extra)
    mutated = [pool.clone(), *extra.get("replay_state", ())]
    if checkpoint_at is not None:
        mutated.append(extra["state_checkpoints"].state_pool)
    return output, *mutated


@needs_warpdrive
@pytest.mark.parametrize("compiled", [False, True], ids=["eager", "compiled"])
@pytest.mark.parametrize("family", ["kda", "gdn"])
@pytest.mark.parametrize("route", ["aligned", "misaligned", "replay"])
def test_default_paged_routes_run_warpdrive(family, route, compiled):
    """Default paged outputs and state, eager or compiled, match warpdrive bit for bit, and
    Triton within tolerance."""
    default = _run_paged(family, "auto", compiled=compiled, route=route)
    _assert_bitwise(default, _run_paged(family, "warpdrive", route=route))
    output, pool, *replay = default
    fused_output, fused_pool, *fused_replay = _run_paged(family, "fused", route=route)
    assert _relative_rms(output, fused_output) < 1e-2
    assert _relative_rms(pool, fused_pool) < 1e-2
    _assert_bitwise(replay, fused_replay)  # the token caches hold inputs, not results


@needs_warpdrive
@pytest.mark.parametrize("compiled", [False, True], ids=["eager", "compiled"])
@pytest.mark.parametrize("family", ["kda", "gdn"])
def test_default_checkpointed_paged_call_runs_warpdrive(family, compiled):
    """Auto matches explicit warpdrive bit for bit, state cache and checkpoints included."""
    default = _run_paged(family, "auto", compiled=compiled, checkpoint_at=64)
    _assert_bitwise(default, _run_paged(family, "warpdrive", checkpoint_at=64))


@needs_warpdrive
@pytest.mark.parametrize("chained", [False, True], ids=["default_plan", "chained_plan"])
@pytest.mark.parametrize("family", ["kda", "gdn"])
def test_default_warpdrive_repeats_its_bits(monkeypatch, family, chained):
    """Repeated default calls reproduce outputs, final states, and gradients bitwise, including
    through the piece chains whose work claims use atomics (docs/determinism.md)."""
    from attn_gym.linear._delta_rule.warpdrive.drivers import gdn, kda

    if chained:
        for driver in (gdn, kda):
            for costs in (driver.CHAIN_COST_FWD, driver.CHAIN_COST_BWD):
                for dim, cost in costs.items():
                    monkeypatch.setitem(costs, dim, cost._replace(overhead_tokens=0))
    lengths = (3000, 0, 2000)
    cu_seqlens = cumulative_sequence_offsets(lengths)
    torch.manual_seed(2)
    op = chunk_kda if family == "kda" else chunk_gdn
    inputs = _inputs(family, tokens=sum(lengths), heads=1)
    initial_state = torch.randn(3, 1, 128, 128, device="cuda") * 0.01
    first, second = (_train(op, inputs, initial_state, cu_seqlens=cu_seqlens) for _ in range(2))
    _assert_bitwise(first, second)


@needs_warpdrive
def test_compiled_default_runs_warpdrive():
    """``torch.compile`` resolves the default at trace time to the same warpdrive call."""
    inputs = _kda_inputs()
    cu_seqlens = _two_sequences()
    compiled = torch.compile(chunk_kda, fullgraph=True)
    actual, _ = compiled(*inputs, cu_seqlens=cu_seqlens)
    expected, _ = chunk_kda(*inputs, cu_seqlens=cu_seqlens, kernel_options={"backend": "warpdrive"})
    assert torch.equal(actual, expected)
