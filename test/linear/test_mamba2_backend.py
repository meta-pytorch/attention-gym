"""Backend selection of the public Mamba2 operations (NOTE [Mamba2 backend selection]).

Dispatch probes simulate the GPU and CuTeDSL at the selectors and record which backend launcher
each registered op's CUDA implementation calls. FakeTensor compiles check that tracing never
selects. GPU tests run the warpdrive routes through the public functions: parity with Triton,
the default reproducing explicit warpdrive, opcheck, compile, and CUDA Graph capture.
"""

from __future__ import annotations

from functools import partial

import pytest
import torch
from torch._dynamo.testing import CompileCounter, CompileCounterWithBackend
from torch._subclasses.fake_tensor import FakeTensorMode

from attn_gym._backends import arch
from attn_gym.linear import chunk_mamba2, paged_chunk_mamba2, recurrent_mamba2_decode
from attn_gym.linear._delta_rule import validation as delta_validation
from attn_gym.linear.mamba2 import ops as mamba2_ops
from attn_gym.linear.mamba2 import validation as mamba2_validation
from attn_gym.testing.kda import assert_relative_rms_within, cumulative_sequence_offsets
from attn_gym.testing.mamba2 import make_mamba2_inputs, runs_warpdrive

pytestmark = pytest.mark.skipif(not torch.cuda.is_available(), reason="requires CUDA")

BLACKWELL = ((10, 0), (10, 3), (10, 7))
OTHER_GPUS = ((8, 0), (9, 0), (12, 0))
TRANSFORM = {"dt_softplus": True}
# The launchers the registered ops' CUDA implementations select between.
LAUNCHERS = {
    "chunk_fwd_paged_triton": "fused",
    "chunk_fwd_paged_warpdrive": "warpdrive",
}
CHUNK_LAUNCHERS = {"chunk_fwd_triton": "fused", "chunk_fwd_warpdrive": "warpdrive"}


@pytest.fixture
def dispatched(monkeypatch):
    """Record the backend each call launches instead of running it."""
    calls: list[str] = []
    for name, backend in LAUNCHERS.items():

        def probe(x, *_args, backend=backend):
            calls.append(backend)
            return torch.empty_like(x)

        monkeypatch.setattr(mamba2_ops, name, probe)

    for name, backend in CHUNK_LAUNCHERS.items():

        def chunk_probe(x, *_args, output_final_state, backend=backend):
            calls.append(backend)
            residuals = (
                x.new_empty(0),
                x.new_empty(x.numel() // x.shape[-1], dtype=torch.float32),
            )
            final = (x.new_empty(0),) if output_final_state else ()
            return torch.empty_like(x), *final, *residuals

        def backward_probe(x, *_args, backend=backend):
            calls.append(backend)
            return (torch.zeros_like(x), *(x.new_empty(0) for _ in range(8)))

        monkeypatch.setattr(mamba2_ops, name, chunk_probe)
        monkeypatch.setattr(mamba2_ops, name.replace("fwd", "bwd"), backward_probe)
    return calls


def _simulate(monkeypatch, capability, *, cutedsl=True, cutedsl_targets_rubin=True):
    """Simulate a GPU and CuTeDSL at the selectors without touching torch.cuda."""
    monkeypatch.setattr(arch, "cutedsl_targets_rubin", lambda: cutedsl_targets_rubin)
    sm100 = arch.runs_sm100_kernels(capability)
    monkeypatch.setattr(delta_validation, "_CUTEDSL_INSTALLED", cutedsl)
    monkeypatch.setattr(delta_validation, "_TVM_FFI_INSTALLED", cutedsl)
    monkeypatch.setattr(delta_validation, "cuda_runs_sm100_kernels", lambda _device: sm100)
    monkeypatch.setattr(mamba2_validation, "device_capability", lambda _device: capability)


def _paged(kernel_options=None, *, head_dim=64, state_dim=64):
    inputs = make_mamba2_inputs(1, 20, head_dim=head_dim, state_dim=state_dim)
    pool = torch.zeros(3, 4, head_dim, state_dim, device="cuda")
    routes = torch.tensor([1], dtype=torch.int32, device="cuda")
    with torch.no_grad():
        paged_chunk_mamba2(**inputs, state_cache=pool, state_indices=routes, kernel_options=kernel_options)


def _chunk(kernel_options=None, *, head_dim=64, state_dim=64, training=False, heads=4):
    inputs = make_mamba2_inputs(1, 20, heads=heads, head_dim=head_dim, state_dim=state_dim)
    # No gate: a training forward cannot infer its backend from a pre-gate residual.
    inputs.pop("z")
    inputs["x"].requires_grad_(training)
    output, _ = chunk_mamba2(**inputs, kernel_options=kernel_options)
    if training:
        output.sum().backward()


# Shapes Triton serves and warpdrive does not, with the explicit request's error.
UNSERVED = {
    "paged N=32": (partial(_paged, state_dim=32), "P and N in"),
    "paged P=32": (partial(_paged, head_dim=32), "P and N in"),
    "paged P=256": (partial(_paged, head_dim=256), "P and N in"),
    "chunk P=32": (partial(_chunk, head_dim=32), "P and N in"),
}


@pytest.mark.parametrize("capability", BLACKWELL)
def test_default_runs_warpdrive_on_sm100_family(monkeypatch, dispatched, capability):
    _simulate(monkeypatch, capability)
    _paged()
    assert dispatched == ["warpdrive"]


@pytest.mark.parametrize("capability", OTHER_GPUS)
def test_default_runs_triton_off_sm100_family(monkeypatch, dispatched, capability):
    _simulate(monkeypatch, capability)
    _paged()
    _chunk(state_dim=128)
    _chunk(state_dim=128, training=True)
    assert dispatched == ["fused"] * 4


def test_default_runs_triton_without_cutedsl(monkeypatch, dispatched):
    _simulate(monkeypatch, (10, 0), cutedsl=False)
    _paged()
    _chunk(state_dim=128, training=True)
    assert dispatched == ["fused"] * 3


def test_default_runs_triton_on_rubin_without_a_cutedsl_that_targets_it(monkeypatch, dispatched):
    _simulate(monkeypatch, (10, 7), cutedsl_targets_rubin=False)
    _paged()
    assert dispatched == ["fused"]


@pytest.mark.parametrize("case", UNSERVED)
def test_default_runs_triton_for_shapes_warpdrive_does_not_serve(monkeypatch, dispatched, case):
    _simulate(monkeypatch, (10, 0))
    run, _message = UNSERVED[case]
    run()
    assert dispatched == ["fused"]


@pytest.mark.parametrize("case", UNSERVED)
def test_explicit_warpdrive_rejects_shapes_it_does_not_serve(monkeypatch, dispatched, case):
    _simulate(monkeypatch, (10, 0))
    run, message = UNSERVED[case]
    with pytest.raises(ValueError, match=message):
        run({"backend": "warpdrive"})
    assert dispatched == []


def test_compiled_explicit_warpdrive_rejects_at_launch(monkeypatch, dispatched):
    """A compiled explicit request traces one op and raises its rejection when it launches."""
    _simulate(monkeypatch, (10, 0))
    inputs = make_mamba2_inputs(2, 20, head_dim=32, state_dim=64)
    pool = torch.zeros(3, 4, 32, 64, device="cuda")
    routes = torch.tensor([1, 2], dtype=torch.int32, device="cuda")
    counter = CompileCounterWithBackend("eager")
    compiled = torch.compile(paged_chunk_mamba2, backend=counter, fullgraph=True)
    with torch.no_grad(), pytest.raises(ValueError):
        compiled(
            **inputs,
            state_cache=pool,
            state_indices=routes,
            kernel_options={"backend": "warpdrive"},
        )
    assert counter.frame_count == 1
    assert dispatched == []


def test_ops_reject_unknown_backends():
    x = torch.empty(1)
    with pytest.raises(ValueError, match="unknown Mamba2 backend 'triton'"):
        mamba2_validation.resolve_warpdrive("triton", x, lambda: None)


@pytest.mark.parametrize("capability", (*BLACKWELL, *OTHER_GPUS))
def test_explicit_triton_is_never_rerouted(monkeypatch, dispatched, capability):
    _simulate(monkeypatch, capability)
    _paged({"backend": "fused", "autotune": False})
    assert dispatched == ["fused"]


@pytest.mark.parametrize("capability", BLACKWELL)
def test_explicit_warpdrive_runs_warpdrive(monkeypatch, dispatched, capability):
    _simulate(monkeypatch, capability)
    _paged({"backend": "warpdrive", "autotune": True})
    assert dispatched == ["warpdrive"]


def test_explicit_warpdrive_requires_sm100_family(monkeypatch, dispatched):
    _simulate(monkeypatch, (9, 0))
    with pytest.raises(ValueError, match="SM100-family"):
        _paged({"backend": "warpdrive"})
    assert dispatched == []


@pytest.mark.parametrize(("sequences", "served"), [(60000, False), (52428, True)])
def test_prefill_work_table_capacity(monkeypatch, sequences, served):
    """Packed sequences, empty ones included, times heads must fit the int32 work table
    (214,748,364 rows): auto keeps Triton past it and explicit warpdrive raises."""
    _simulate(monkeypatch, (10, 0))
    x = torch.zeros(1, 1, 1, 1, device="cuda", dtype=torch.bfloat16).expand(1, 64, 4096, 64)
    B = torch.zeros(1, 1, 1, 1, device="cuda", dtype=torch.bfloat16).expand(1, 64, 1, 64)
    cu_seqlens = torch.zeros(sequences + 1, dtype=torch.int32, device="cuda")
    reject = mamba2_validation.warpdrive_chunk_rejection(x, B, cu_seqlens)
    assert (reject is None) == served
    assert mamba2_validation.resolve_warpdrive("auto", x, lambda: reject) == served
    if not served:
        with pytest.raises(ValueError, match="one work item per sequence and head"):
            mamba2_validation.resolve_warpdrive("warpdrive", x, lambda: reject)


@pytest.mark.parametrize("tokens,served", [(2**30 - 1, True), (2**30, False)])
def test_prefill_requires_int32_packed_token_offsets(monkeypatch, tokens, served):
    _simulate(monkeypatch, (10, 0))
    scalar = torch.empty(1, device="cuda", dtype=torch.bfloat16)
    x = scalar.expand(2, tokens, 1, 64)
    b = scalar.expand(2, tokens, 1, 128)
    reject = mamba2_validation.warpdrive_chunk_rejection(x, b, None)
    assert mamba2_validation.resolve_warpdrive("auto", x, lambda: reject) == served
    if not served:
        with pytest.raises(ValueError, match="int32 packed token offsets"):
            mamba2_validation.resolve_warpdrive("warpdrive", x, lambda: reject)


@pytest.fixture
def selection_outside_tracing(monkeypatch):
    """Fail if tracing queries the GPU or the CuTeDSL version, or checks warpdrive's limits."""

    def traced(*_args):
        raise AssertionError("backend selection ran while tracing")

    monkeypatch.setattr(arch, "cutedsl_targets_rubin", traced)
    monkeypatch.setattr(delta_validation, "cuda_runs_sm100_kernels", traced)
    monkeypatch.setattr(mamba2_validation, "device_capability", traced)
    monkeypatch.setattr(mamba2_ops, "warpdrive_chunk_rejection", traced)


def _fake_compile(public, calls) -> int:
    """Trace ``public`` with ``fullgraph=True, dynamic=True`` on each FakeTensor input set
    ``calls`` builds, allocating nothing; return the number of traced frames."""
    counter = CompileCounter()
    compiled = torch.compile(public, backend=counter, fullgraph=True, dynamic=True)
    for call in calls:
        with FakeTensorMode(), torch.no_grad():
            args, kwargs = call()
            compiled(*args, **kwargs)
    return counter.frame_count


@pytest.mark.parametrize("backend", ["auto", "warpdrive"])
def test_compiled_prefill_traces_once_across_the_work_table_limit(selection_outside_tracing, backend):
    """52,428 and 60,000 packed sequences x 4096 heads sit on either side of the work table's
    capacity; one fullgraph serves both, since the op selects its backend at launch."""

    def call(sequences):
        def build():
            x = torch.empty(1, 2, 4096, 64, device="cuda", dtype=torch.bfloat16)
            B = torch.empty(1, 2, 1, 64, device="cuda", dtype=torch.bfloat16)
            args = (
                x,
                torch.empty(1, 2, 4096, device="cuda"),
                torch.empty(4096, device="cuda"),
                B,
                torch.empty_like(B),
                torch.empty(2, 4096, 64, 64, device="cuda"),
                torch.empty(sequences, device="cuda", dtype=torch.int32),
            )
            cu_seqlens = torch.empty(sequences + 1, device="cuda", dtype=torch.int32)
            return args, {"cu_seqlens": cu_seqlens, "kernel_options": {"backend": backend}}

        return build

    assert _fake_compile(paged_chunk_mamba2, [call(52428), call(60000)]) == 1


@pytest.mark.parametrize("capability", (*BLACKWELL, *OTHER_GPUS))
def test_triton_selection_skips_the_warpdrive_checks(monkeypatch, dispatched, capability):
    """Pinned Triton calls, and auto off the SM100 family, never consult warpdrive's limits."""
    _simulate(monkeypatch, capability)

    def consulted(*_args):
        raise AssertionError("consulted a warpdrive check")

    monkeypatch.setattr(mamba2_ops, "warpdrive_chunk_rejection", consulted)
    _paged({"backend": "fused"})
    if capability in OTHER_GPUS:
        _paged()
    assert dispatched == ["fused"] * (1 + (capability in OTHER_GPUS))


def test_explicit_warpdrive_without_cutedsl_raises(monkeypatch, dispatched):
    _simulate(monkeypatch, (10, 0), cutedsl=False)
    with pytest.raises(ImportError, match=r"attn-gym\[linear\]"):
        _paged({"backend": "warpdrive"})
    assert dispatched == []


@pytest.mark.parametrize("dims", [(64, 128), (64, 64), (128, 64), (128, 128)])
def test_chunk_selects_same_training_backend_in_both_phases(monkeypatch, dispatched, dims):
    # The SM100-family members select alike (test_default_runs_warpdrive_on_sm100_family).
    _simulate(monkeypatch, (10, 0))
    options = {"head_dim": dims[0], "state_dim": dims[1]}
    _paged(**options)
    _chunk(**options, heads=64)
    assert dispatched == ["warpdrive", "warpdrive"]
    for backend in ("auto", "warpdrive", "fused"):
        dispatched.clear()
        if dims != (64, 128) and backend == "warpdrive":
            with pytest.raises(ValueError, match="the warpdrive Mamba2 backward serves P=64, N=128"):
                _chunk({"backend": backend}, **options, training=True)
            assert not dispatched
        else:
            _chunk({"backend": backend}, **options, training=True)
            expected = "warpdrive" if dims == (64, 128) and backend != "fused" else "fused"
            assert dispatched == [expected, expected]


def test_training_dims_match_the_128_token_kernels():
    pytest.importorskip("cutlass.cute")
    from attn_gym.linear._delta_rule.warpdrive import mamba2_chunk128

    assert (mamba2_chunk128.P, mamba2_chunk128.N) == mamba2_validation.BPROP128_DIMS
    assert mamba2_chunk128.TRAIN_B_T == mamba2_validation.BPROP_CHUNK_TOKENS


# (batch, heads, packed lengths): (sequence, head) pairs count empty packed sequences.
INFERENCE_PAIRS = {
    "1x63": (1, 63, None, "fused"),
    "1x64": (1, 64, None, "warpdrive"),
    "2x32": (2, 32, None, "warpdrive"),
    "15-packed x4": (1, 4, [5, 0] * 7 + [6], "fused"),
    "16-packed x4": (1, 4, [5, 0] * 8, "warpdrive"),
}


@pytest.mark.parametrize("case", INFERENCE_PAIRS)
@pytest.mark.parametrize("dims", [(64, 128), (64, 64), (128, 128)])
def test_auto_chunk_inference_needs_enough_pairs(monkeypatch, dispatched, case, dims):
    """Without gradients "auto" keeps chunk scans with fewer than 64 (sequence, head) pairs on
    Triton, which splits long sequences into parallel segments; explicit warpdrive and training
    are unaffected."""
    _simulate(monkeypatch, (10, 0))
    batch, heads, lengths, expected = INFERENCE_PAIRS[case]
    tokens = 20 if lengths is None else sum(lengths)
    inputs = make_mamba2_inputs(batch, tokens, heads=heads, groups=1, head_dim=dims[0], state_dim=dims[1])
    inputs.pop("z")
    cu = None if lengths is None else cumulative_sequence_offsets(lengths)
    for options, want in ((None, expected), ({"backend": "warpdrive"}, "warpdrive")):
        dispatched.clear()
        with torch.no_grad():
            chunk_mamba2(**inputs, cu_seqlens=cu, kernel_options=options)
        assert dispatched == [want]
    if dims == mamba2_validation.BPROP128_DIMS:
        dispatched.clear()
        inputs["x"].requires_grad_()
        output, _ = chunk_mamba2(**inputs, cu_seqlens=cu)
        output.sum().backward()
        assert dispatched == ["warpdrive", "warpdrive"]


def test_compiled_auto_chunk_traces_once_across_the_pair_threshold(selection_outside_tracing):
    """15 and 16 packed sequences x 4 heads sit on either side of the inference threshold; one
    fullgraph serves both, since the op selects its backend at launch."""

    def call(sequences):
        def build():
            x = torch.empty(1, 64, 4, 64, device="cuda", dtype=torch.bfloat16)
            B = torch.empty(1, 64, 1, 128, device="cuda", dtype=torch.bfloat16)
            args = (x, torch.empty(1, 64, 4, device="cuda"), torch.empty(4, device="cuda"), B, B)
            cu_seqlens = torch.empty(sequences + 1, device="cuda", dtype=torch.int32)
            return args, {"cu_seqlens": cu_seqlens}

        return build

    assert _fake_compile(chunk_mamba2, [call(15), call(16)]) == 1


def test_training_falls_back_when_backward_extents_do_not_fit(monkeypatch, dispatched):
    _simulate(monkeypatch, (10, 0))
    monkeypatch.setattr(mamba2_ops, "warpdrive_backward_fits", lambda *_args: False)
    _chunk(state_dim=128, training=True)
    assert dispatched == ["fused", "fused"]
    with pytest.raises(NotImplementedError, match="int32"):
        _chunk({"backend": "warpdrive"}, state_dim=128, training=True)
    assert dispatched == ["fused", "fused"]


@pytest.mark.parametrize("capability", OTHER_GPUS)
def test_explicit_chunk_warpdrive_rejects_other_gpus(monkeypatch, dispatched, capability):
    _simulate(monkeypatch, capability)
    with pytest.raises(ValueError, match="SM100"):
        _chunk({"backend": "warpdrive"})
    assert dispatched == []


needs_warpdrive = pytest.mark.skipif(
    not runs_warpdrive(), reason="the warpdrive Mamba2 backend requires CuTeDSL and SM100"
)
WARPDRIVE = {"backend": "warpdrive"}
HEADS, GROUPS = 8, 2
LENGTHS = (1, 64, 65, 300, 0)
ROUTES = (2, 0, 5, 1, -1)
HAS_INITIAL = (True, True, False, True, True)
# Each backend's tests bound its relative RMS error from the FP64 recurrence at 0.8 source-dtype
# eps or less for these 16-bit results, so the backends differ by at most twice that.
BACKEND_RMS_EPS_LIMIT = 1.6


def _serving_inputs(head_dim, dtype, *, per_channel_d=False, seed=0, capacity_pad=3):
    """Packed prefill inputs and a seeded pool with garbage in fresh slots."""
    inputs = make_mamba2_inputs(
        1,
        sum(LENGTHS) + capacity_pad,
        heads=HEADS,
        groups=GROUPS,
        head_dim=head_dim,
        state_dim=128,
        dtype=dtype,
        seed=seed,
    )
    if per_channel_d:
        inputs["D"] = torch.randn(HEADS, head_dim, device="cuda")
    generator = torch.Generator(device="cuda").manual_seed(seed + 1)
    pool = torch.randn(6, HEADS, head_dim, 128, device="cuda", generator=generator)
    routing = {
        "state_indices": torch.tensor(ROUTES, dtype=torch.int32, device="cuda"),
        "has_initial_state": torch.tensor(HAS_INITIAL, device="cuda"),
    }
    return inputs, pool, routing


def _serve(backend, inputs, pool, routing, step, *, pool_dtype=torch.float32):
    """Prefill then decode one token per sequence; return both outputs and the final pool."""
    pool = pool.to(pool_dtype, copy=True)
    options = None if backend == "auto" else {"backend": backend}
    with torch.no_grad():
        prefill = paged_chunk_mamba2(
            **inputs,
            state_cache=pool,
            cu_seqlens=cumulative_sequence_offsets(LENGTHS),
            kernel_options=options,
            **routing,
            **TRANSFORM,
        )
        decoded = recurrent_mamba2_decode(
            **step,
            state_cache=pool,
            state_indices=routing["state_indices"],
            **TRANSFORM,
        )
    return prefill[:, : sum(LENGTHS)], decoded, pool


@needs_warpdrive
@pytest.mark.parametrize("pool_dtype", [torch.float32, torch.bfloat16], ids=["fp32", "bf16"])
@pytest.mark.parametrize(
    ("head_dim", "dtype", "per_channel_d"),
    [(64, torch.bfloat16, False), (128, torch.float16, True)],
    ids=["p64-bf16", "p128-fp16-per-channel-D"],
)
def test_warpdrive_matches_triton_through_the_public_ops(head_dim, dtype, per_channel_d, pool_dtype):
    """Both prefill backends compose with Triton decode on packed routed sequences; the
    default reproduces explicit warpdrive prefill bitwise."""
    inputs, pool, routing = _serving_inputs(head_dim, dtype, per_channel_d=per_channel_d)
    steps = make_mamba2_inputs(
        len(ROUTES),
        1,
        heads=HEADS,
        groups=GROUPS,
        head_dim=head_dim,
        state_dim=128,
        dtype=dtype,
        seed=2,
    )
    step = {name: value[:, 0] for name, value in steps.items() if value.ndim > 1}
    step |= {name: inputs[name] for name in ("A", "D", "dt_bias")}
    args = inputs, pool, routing, step
    warpdrive = _serve("warpdrive", *args, pool_dtype=pool_dtype)
    triton = _serve("fused", *args, pool_dtype=pool_dtype)
    for name, actual, expected in zip(("prefill", "decode", "pool"), warpdrive, triton):
        # An FP32 pool holds states computed from 16-bit activations.
        storage = pool_dtype if name == "pool" and pool_dtype is torch.bfloat16 else dtype
        assert_relative_rms_within(actual, expected, name, max_eps=BACKEND_RMS_EPS_LIMIT, source_dtype=storage)
    for actual, expected in zip(_serve("auto", *args, pool_dtype=pool_dtype), warpdrive):
        assert torch.equal(actual, expected)


@pytest.mark.parametrize("backend", ["fused", pytest.param("warpdrive", marks=needs_warpdrive)])
def test_dt_limit_keeps_nan_step_sizes(backend):
    """A NaN step size stays NaN through the ``dt_limit`` clamp, as in ``torch.clamp``, on both
    backends: the selected slot and the output turn NaN instead of taking a zero step."""
    inputs = make_mamba2_inputs(1, 20)
    inputs["dt"].fill_(float("nan"))
    pool = torch.ones(3, 4, 64, 64, device="cuda")
    with torch.no_grad():
        output = paged_chunk_mamba2(
            **inputs,
            state_cache=pool,
            state_indices=torch.tensor([1], dtype=torch.int32, device="cuda"),
            dt_limit=(0.0, 1.0),
            kernel_options={"backend": backend},
        )
    assert output.isnan().all() and pool[1].isnan().all()
    assert pool[2].eq(1).all()


@pytest.mark.parametrize("backend", ["fused", pytest.param("warpdrive", marks=needs_warpdrive)])
@pytest.mark.parametrize("state_dim", [128, 64], ids=["P64-N128", "P64-N64"])
@pytest.mark.parametrize("permuted", [False, True], ids=["compact", "permuted"])
def test_chunk_ops_pass_opcheck(backend, state_dim, permuted):
    # Both backends share the same schema and fake for training and inference. Leave no
    # capacity slack: AOT opcheck compares every output, including unspecified tail rows.
    lengths = (1, 0, 29, 70)
    inputs = make_mamba2_inputs(1, sum(lengths), state_dim=state_dim)
    x = inputs["x"]
    inputs["D"] = torch.randn(*x.shape[2:], device=x.device)
    pool = torch.randn(len(lengths) + 1, *x.shape[2:], state_dim, device=x.device)
    initial = pool[1:].clone()
    dy, ds = torch.randn_like(x), torch.randn_like(initial)

    def layout(t):
        if not permuted or t.ndim < 2:
            return t
        axis = 1 if t.ndim >= 3 else 0
        result = t.movedim(axis, -1).contiguous().movedim(-1, axis)
        assert result.stride(axis) == 1 and not result.is_contiguous()
        return result

    tokens = tuple(layout(inputs[k]) for k in ("x", "dt", "A", "B", "C", "D", "z"))
    cu = cumulative_sequence_offsets(lengths)
    transform = (True, 0.0, float("inf"))
    indices = torch.tensor([3, 2, 0, 1], device=x.device, dtype=torch.int32)
    resume = torch.tensor([True, True, True, False], device=x.device)
    # The mutable pool must be contiguous within slots, and the route vector must be compact.
    torch.library.opcheck(
        mamba2_ops.chunk_fwd_paged_op,
        (*tokens, pool, indices, resume, inputs["dt_bias"], cu, *transform, backend),
    )
    args = (*tokens, layout(initial), inputs["dt_bias"], cu)
    forward_ops = (mamba2_ops.chunk_fwd_op, mamba2_ops.chunk_fwd_with_state_op)
    for op in forward_ops:
        torch.library.opcheck(op, (*args, *transform, False, False, False, backend))
    if backend == "warpdrive" and state_dim != 128:
        return  # Warpdrive serves inference but not training at P=64, N=64.
    for op in forward_ops:
        for scan_grads in (False, True):
            torch.library.opcheck(op, (*args, *transform, True, scan_grads, False, backend))
    for scan_grads, need_dinitial in ((True, True), (True, False), (False, False)):
        _, pre_gate, steps = mamba2_ops.chunk_fwd_op(*args, *transform, True, scan_grads, False, backend)
        bwd_args = (
            *args, layout(pre_gate), steps, layout(dy), layout(ds), *transform,
            scan_grads, need_dinitial, False, backend, True, True, True,
        )  # fmt: skip
        torch.library.opcheck(mamba2_ops.chunk_bwd_op, bwd_args)
        dinitial = mamba2_ops.chunk_bwd_op(*bwd_args)[-1]
        assert dinitial.shape == (initial.shape if need_dinitial else (0,))


def _prefill(lengths, prefill, *, capacity_pad=3):
    """Prefill ``lengths`` into fresh slots with ``prefill``; return the output and pool."""
    inputs = make_mamba2_inputs(1, sum(lengths) + capacity_pad, heads=HEADS, groups=GROUPS)
    pool = torch.zeros(len(lengths) + 1, HEADS, 64, 64, device="cuda")
    routes = torch.arange(1, len(lengths) + 1, dtype=torch.int32, device="cuda")
    with torch.no_grad():
        output = prefill(
            **inputs,
            state_cache=pool,
            state_indices=routes,
            cu_seqlens=cumulative_sequence_offsets(lengths),
            **TRANSFORM,
        )
    return output[:, : sum(lengths)], pool


# Token counts of 1, multiples of 16 and 64, and other values; then sequence counts after the
# first avoid the model sizes, which duck sizing would tie them to.
PREFILL_LENGTHS = ([16, 32, 5], [37, 0, 5, 9], [1, 64, 3, 250, 9, 17, 40], [64, 64, 64])


@needs_warpdrive
def test_compiled_warpdrive_reuses_one_graph_and_kernel(fresh_compile_cache):
    """Changing token and sequence counts requires neither retracing nor recompiling prefill."""
    from attn_gym.linear._delta_rule.warpdrive.bundles import mamba2_forward

    kernel = mamba2_forward._compile_mamba2_forward
    eager = partial(paged_chunk_mamba2, kernel_options=WARPDRIVE)
    counter = CompileCounterWithBackend("inductor")
    compiled = torch.compile(eager, backend=counter, dynamic=True, fullgraph=True)
    kernel.cache_clear()
    traced = None
    for lengths in PREFILL_LENGTHS:
        for actual, expected in zip(_prefill(lengths, compiled), _prefill(lengths, eager), strict=True):
            assert torch.equal(actual, expected)
        traced = counter.frame_count if traced is None else traced
    assert counter.frame_count == traced
    assert kernel.cache_info().currsize == 1


@needs_warpdrive
def test_warpdrive_prefill_replays_under_cuda_graph_capture():
    """Captured prefill replays new inputs and packed lengths, matching eager on that data."""
    inputs, pool, routing = _serving_inputs(64, torch.bfloat16)
    cu_seqlens = cumulative_sequence_offsets(LENGTHS)
    static_pool = pool.clone()

    def prefill(state_cache):
        with torch.no_grad():
            return paged_chunk_mamba2(
                **inputs,
                state_cache=state_cache,
                cu_seqlens=cu_seqlens,
                kernel_options=WARPDRIVE,
                **routing,
                **TRANSFORM,
            )

    stream = torch.cuda.Stream()
    stream.wait_stream(torch.cuda.current_stream())
    with torch.cuda.stream(stream):
        prefill(static_pool)  # compiles outside the capture
    torch.cuda.current_stream().wait_stream(stream)
    graph = torch.cuda.CUDAGraph()
    with torch.cuda.graph(graph):
        captured = prefill(static_pool)

    replay_inputs, replay_pool, _routing = _serving_inputs(64, torch.bfloat16, seed=7)
    for name, tensor in inputs.items():
        tensor.copy_(replay_inputs[name])
    cu_seqlens.copy_(cumulative_sequence_offsets((5, 0, 200, 64, 161)))
    static_pool.copy_(replay_pool)
    expected_pool = replay_pool.clone()
    graph.replay()
    expected = prefill(expected_pool)
    active = int(cu_seqlens[-1])
    assert torch.equal(captured[:, :active], expected[:, :active])
    assert torch.equal(static_pool, expected_pool)


@pytest.mark.parametrize("option", ["bwd_range_safe", "bwd_fp32_partials", "bwd_direct_gate_grad"])
@pytest.mark.parametrize("value", [True, False])
def test_bwd_precision_options_reject_unsupported_backend_or_shape(monkeypatch, dispatched, option, value):
    """Explicit ``bwd_*`` options raise when autograd records a call on Triton (#1327)."""
    _simulate(monkeypatch, (10, 0))
    # Explicit Triton rejects training even at P=64, N=128.
    with pytest.raises(ValueError, match=rf"fused.*{option}"):
        _chunk({"backend": "fused", option: value}, head_dim=64, state_dim=128, training=True)
    # Auto on non-SM100 or non-(64, 128) resolves training to Triton and rejects.
    with pytest.raises(ValueError, match=rf"fused.*{option}"):
        _chunk({option: value}, head_dim=64, state_dim=64, training=True)
    _simulate(monkeypatch, (9, 0))
    with pytest.raises(ValueError, match=rf"fused.*{option}"):
        _chunk({option: value}, head_dim=64, state_dim=128, training=True)
    assert not dispatched
    # Unrecorded inference calls do not run backward, so an eval pass with a shared
    # training option dict (even when <64 pairs routes auto to Triton) still succeeds.
    _simulate(monkeypatch, (10, 0))
    _chunk({option: value}, head_dim=64, state_dim=128, training=False)
    assert dispatched == ["fused"]
    dispatched.clear()
    # Warpdrive training at P=64, N=128 accepts explicit flags.
    _chunk({"backend": "warpdrive", option: value}, head_dim=64, state_dim=128, training=True)
    assert dispatched == ["warpdrive", "warpdrive"]
    # Explicit Triton + training also raises during FakeTensor tracing.
    with FakeTensorMode(), pytest.raises(ValueError, match=rf"fused.*{option}"):
        x = torch.empty(1, 2, 4, 64, device="cuda", dtype=torch.bfloat16, requires_grad=True)
        dt = torch.empty(1, 2, 4, device="cuda")
        A = torch.empty(4, device="cuda")
        B = torch.empty(1, 2, 1, 128, device="cuda", dtype=torch.bfloat16)
        chunk_mamba2(x, dt, A, B, B.clone(), kernel_options={"backend": "fused", option: value})


@pytest.mark.parametrize("mode", [torch.enable_grad, torch.no_grad, torch.inference_mode])
@pytest.mark.parametrize("tracked", [False, True])
def test_chunk_mamba2_skips_autograd_apply_on_unrecorded_calls(monkeypatch, dispatched, mode, tracked):
    """``chunk_mamba2`` routes through ``apply_function`` so unrecorded calls skip ``Function.apply``."""
    _simulate(monkeypatch, (10, 0))
    applied = []
    original = mamba2_ops.ChunkMamba2.apply
    monkeypatch.setattr(mamba2_ops.ChunkMamba2, "apply", lambda *args: applied.append(True) or original(*args))
    inputs = make_mamba2_inputs(1, 20, heads=4, head_dim=64, state_dim=128)
    inputs.pop("z")
    inputs["x"].requires_grad_(tracked)
    with mode():
        out, _ = chunk_mamba2(**inputs, kernel_options={"backend": "fused"})
    records = tracked and mode is torch.enable_grad
    assert out.requires_grad == records
    assert len(applied) == records
