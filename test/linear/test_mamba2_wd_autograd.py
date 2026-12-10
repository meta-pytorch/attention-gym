"""Autograd through ``chunk_mamba2(kernel_options={"backend": "warpdrive"})`` against FP64
autograd of ``recurrent_mamba2(impl="reference")`` on the same rounded inputs and cotangents,
plus its registered operators under opcheck, ``torch.compile`` and CUDA Graph capture."""

from __future__ import annotations

from functools import partial

import pytest
import torch

from attn_gym._backends.arch import cuda_runs_sm100_kernels
from attn_gym.linear import chunk_mamba2, recurrent_mamba2
from attn_gym.testing.kda import cumulative_sequence_offsets as _cu

from .test_mamba2_numerics import decay_terms

pytestmark = pytest.mark.skipif(
    not cuda_runs_sm100_kernels(), reason="the warpdrive Mamba2 backward requires an SM100 GPU"
)

# Relative RMS in source-dtype eps; measured at most 0.63 over the cases below.
RMS_EPS_LIMIT = 1.25
# dA sums dgate * dt over every token of a head, so it is bounded against the summed term
# magnitudes (``decay_terms``), in BF16 eps. On these cases its error is the signed sum of the
# per-token term errors (at most 0.24); their absolute sum, the bound that holds without
# cancellation, is at most 0.41. The FP32 summation itself contributes under 1e-5. The term
# errors come from the bprop's 16-bit staged tiles and checkpoints.
REDUCTION_EPS_LIMIT = 0.5
REDUCTIONS = ("A",)


def _inputs(batch, tokens, heads, groups, P, N, dtype, *, decay, D_shape, z, init, seqs):
    torch.manual_seed(0)
    dev = "cuda"
    t = {
        "x": torch.randn(batch, tokens, heads, P, device=dev).to(dtype),
        "dt": torch.randn(batch, tokens, heads, device=dev) - 2.0,
        "A": -torch.exp(torch.rand(heads, device=dev) * 2.77) * decay,
        "B": (torch.randn(batch, tokens, groups, N, device=dev) / N**0.5).to(dtype),
        "C": (torch.randn(batch, tokens, groups, N, device=dev) / N**0.5).to(dtype),
        "dt_bias": torch.randn(heads, device=dev) * 0.5,
    }
    if D_shape is not None:
        t["D"] = torch.randn(*D_shape, device=dev)
    if z:
        t["z"] = torch.randn(batch, tokens, heads, P, device=dev).to(dtype)
    if init:
        t["initial_state"] = torch.randn(seqs, heads, P, N, device=dev)
    return t


def _grads(fn, inputs, cotangents, *, double, **kwargs):
    leaves = {
        k: (v.double() if double else v).detach().requires_grad_() for k, v in inputs.items()
    }
    out, final = fn(**leaves, output_final_state=True, **kwargs)
    targets = [out, final][: len(cotangents)]
    grads = torch.autograd.grad(
        targets, list(leaves.values()), [c.to(t.dtype) for c, t in zip(cotangents, targets)]
    )
    return out, dict(zip(leaves, grads, strict=True))


_reference = partial(recurrent_mamba2, impl="reference")
_warpdrive = partial(chunk_mamba2, kernel_options={"backend": "warpdrive"})


def _cotangents(batch, tokens, heads, P, N, seqs, dtype):
    torch.manual_seed(1)
    # Rounded to the activation dtype: the warpdrive path receives d_out in that dtype.
    d_out = torch.randn(batch, tokens, heads, P, device="cuda").to(dtype)
    d_final = torch.randn(seqs, heads, P, N, device="cuda")
    return [d_out, d_final]


CASES = {
    "dense": {"batch": 2, "tokens": 200, "lengths": None},
    "packed": {"batch": 1, "tokens": 394, "lengths": [1, 0, 64, 200, 129]},
}


def _check(layout, dtype, *, decay, D_shape, z, init):
    case = CASES[layout]
    P, N = 64, 128
    heads, groups = 4, 2
    cu, seqs = None, case["batch"]
    if case["lengths"] is not None:
        cu, seqs = _cu(case["lengths"]), len(case["lengths"])
    inputs = _inputs(
        case["batch"], case["tokens"], heads, groups, P, N, dtype, decay=decay,
        D_shape=D_shape, z=z, init=init, seqs=seqs,
    )  # fmt: skip
    cot = _cotangents(case["batch"], case["tokens"], heads, P, N, seqs, dtype)
    kwargs = {"dt_softplus": True, "cu_seqlens": cu}
    out, grads = _grads(_warpdrive, inputs, cot, double=False, **kwargs)
    ref_out, ref = _grads(_reference, inputs, cot, double=True, **kwargs)
    errs = _rms_errors(grads, ref, dtype)
    errs["out"] = _rms_errors({"out": out}, {"out": ref_out}, dtype)["out"]
    scale = decay_terms(inputs, cot, **kwargs)
    for name in REDUCTIONS:
        ratio = ((grads[name].double() - ref[name]).abs() / scale).max().item()
        errs[name] = ratio / torch.finfo(torch.bfloat16).eps
    limits = dict.fromkeys(REDUCTIONS, REDUCTION_EPS_LIMIT)
    bad = {n: e for n, e in errs.items() if e > limits.get(n, RMS_EPS_LIMIT)}
    assert not bad, (bad, errs)


def _rms_errors(actual, expected, dtype):
    eps = torch.finfo(dtype).eps
    errs = {}
    for name, want in expected.items():
        got = actual[name].double()
        assert torch.isfinite(got).all(), name
        scale = want.square().mean().sqrt()
        errs[name] = ((got - want).square().mean().sqrt() / scale).item() / eps
    return errs


@pytest.mark.parametrize("layout", list(CASES))
@pytest.mark.parametrize("dtype", [torch.bfloat16, torch.float16])
def test_grads_match_fp64_reference(layout, dtype):
    _check(layout, dtype, decay=1.0, D_shape=(4,), z=True, init=True)


@pytest.mark.parametrize("decay", [40.0, 1e-6])
def test_extreme_decay(decay):
    _check("packed", torch.bfloat16, decay=decay, D_shape=(4, 64), z=False, init=True)


def test_without_state_or_epilogue():
    _check("packed", torch.bfloat16, decay=1.0, D_shape=None, z=False, init=False)


def test_strided_inputs_and_expanded_state_cotangent():
    """Feature-strided x, B, C and z, and ``final.sum()``'s zero-stride state cotangent."""
    inputs = _inputs(1, 200, 4, 2, 64, 128, torch.bfloat16, decay=1.0, D_shape=(4,),
                     z=True, init=True, seqs=2)  # fmt: skip
    cu = _cu([150, 50])
    strided = {
        name: t.transpose(-1, -2).contiguous().transpose(-1, -2)
        if name in ("x", "B", "C", "z")
        else t
        for name, t in inputs.items()
    }
    assert strided["x"].stride(-1) != 1
    torch.manual_seed(1)
    weight = torch.randn(1, 200, 4, 64, device="cuda").to(torch.bfloat16).double()

    def grads(fn, tensors, double):
        leaves = {
            k: (v.double() if double else v).detach().requires_grad_() for k, v in tensors.items()
        }
        out, final = fn(**leaves, dt_softplus=True, cu_seqlens=cu, output_final_state=True)
        (out.double() * weight).sum().add(final.sum()).backward()
        return {k: v.grad for k, v in leaves.items()}

    actual = grads(_warpdrive, strided, False)
    expected = grads(_reference, inputs, True)
    errs = _rms_errors(actual, expected, torch.bfloat16)
    errs.pop("A")  # a reduction; covered by the conditioned bound above
    assert all(err <= 2 * RMS_EPS_LIMIT for err in errs.values()), errs


def test_nan_capacity_tail():
    """Rows past ``cu_seqlens[-1]`` hold NaN inputs and cotangents: every gradient stays finite,
    tail-row gradients are zero, and the rest match the reference on the valid rows."""
    inputs = _inputs(1, 300, 4, 2, 64, 128, torch.bfloat16, decay=1.0, D_shape=(4,),
                     z=True, init=True, seqs=2)  # fmt: skip
    cu = _cu([150, 70])  # 80 tail rows
    tail = slice(220, None)
    poisoned = {k: v.clone() for k, v in inputs.items()}
    for name in ("x", "B", "C", "z", "dt"):
        poisoned[name][:, tail] = float("nan")
    cot = _cotangents(1, 300, 4, 64, 128, 2, torch.bfloat16)
    poisoned_cot = [cot[0].clone(), cot[1]]
    poisoned_cot[0][:, tail] = float("nan")
    _, actual = _grads(_warpdrive, poisoned, poisoned_cot, double=False, dt_softplus=True,
                       cu_seqlens=cu)  # fmt: skip
    clean = {k: v.clone() for k, v in inputs.items()}
    for name in ("x", "B", "C", "z", "dt"):
        clean[name][:, tail] = 0
    clean_cot = [cot[0].clone(), cot[1]]
    clean_cot[0][:, tail] = 0
    _, expected = _grads(_reference, clean, clean_cot, double=True, dt_softplus=True,
                         cu_seqlens=cu)  # fmt: skip
    for name in ("x", "B", "C", "z", "dt"):
        assert (actual[name][:, tail] == 0).all(), name
    errs = _rms_errors(actual, expected, torch.bfloat16)
    errs.pop("A")
    assert all(err <= RMS_EPS_LIMIT for err in errs.values()), errs


def test_grouped_head_partials_do_not_overflow():
    """FP16 per-head dC of +-131072 cancel to 0 across a group: 16-bit head partials would turn
    the sum into inf - inf = NaN."""
    dev = "cuda"
    T, H, N, P = 1, 2, 128, 64
    x = torch.ones(1, T, H, P, device=dev, dtype=torch.float16)
    B = torch.zeros(1, T, 1, N, device=dev, dtype=torch.float16)
    B[0, 0, 0, 0] = 1024
    C = torch.zeros_like(B, requires_grad=True)
    dt = torch.ones(1, T, H, device=dev)
    A = torch.zeros(H, device=dev)
    d_out = torch.full((1, T, H, P), 2.0, device=dev, dtype=torch.float16)
    d_out[:, :, 1] = -2.0
    out, _ = _warpdrive(x=x, dt=dt, A=A, B=B, C=C)
    (dC,) = torch.autograd.grad(out, C, d_out)
    assert (dC == 0).all(), dC


@pytest.mark.parametrize(
    ("tokens", "seqs", "fits"),
    [
        (131071, 1, True),
        (131072, 1, False),  # Per-head dB/dC partials.
        (65536, 1535, True),
        (65536, 1536, False),  # Padded checkpoint series.
    ],
)
def test_backward_fits_int32_workspaces(tokens, seqs, fits):
    from attn_gym.linear.mamba2.validation import warpdrive_backward_fits

    with torch.device("meta"):
        x = torch.empty(1, tokens, 128, 64)
        b = torch.empty(1, tokens, 8, 128)
        cu = torch.empty(seqs + 1, dtype=torch.int32)
    assert warpdrive_backward_fits(x, b, cu) == fits


def test_gate_backward_compiles_once_across_backends(triton_compiles):
    """Without D, both backends launch the shared gate backward with the same flags, so one
    compile serves both."""
    inputs, cot, cu = _train_inputs([30, 0, 70], 100)
    for backend in ("fused", "warpdrive"):
        z = inputs["z"].detach().requires_grad_()
        out, _ = chunk_mamba2(
            *(inputs[name] for name in ("x", "dt", "A", "B", "C")), z=z,
            dt_bias=inputs["dt_bias"], dt_softplus=True, cu_seqlens=cu,
            kernel_options={"backend": backend},
        )  # fmt: skip
        torch.autograd.grad(out, z, cot[0])
    assert triton_compiles["mamba2_gate_bwd_kernel"] == 1, triton_compiles


def test_head_major_inputs_with_gate():
    """A head-major x (unit last stride, aligned rows, so no normalizing copy) with z and a
    nonuniform cotangent: gradients stay token-major wherever the layouts differ."""
    inputs = _inputs(1, 200, 4, 2, 64, 128, torch.bfloat16, decay=1.0, D_shape=(4,),
                     z=True, init=True, seqs=2)  # fmt: skip
    cu = _cu([150, 50])
    head_major = dict(inputs)
    head_major["x"] = inputs["x"].transpose(1, 2).contiguous().transpose(1, 2)
    assert head_major["x"].stride(-1) == 1 and not head_major["x"].is_contiguous()
    cot = _cotangents(1, 200, 4, 64, 128, 2, torch.bfloat16)
    kwargs = {"dt_softplus": True, "cu_seqlens": cu}
    _, actual = _grads(_warpdrive, head_major, cot, double=False, **kwargs)
    _, expected = _grads(_reference, inputs, cot, double=True, **kwargs)
    errs = _rms_errors(actual, expected, torch.bfloat16)
    errs.pop("A")
    assert all(err <= RMS_EPS_LIMIT for err in errs.values()), errs


@pytest.mark.skipif(torch.cuda.device_count() < 2, reason="needs two GPUs")
def test_inputs_on_a_device_other_than_the_current_one():
    """Inputs on cuda:1 with cuda:0 current: every launch (CuTe and Triton) follows the
    inputs, and the gradients equal the same run on cuda:1 as the current device."""
    inputs = _inputs(1, 200, 4, 2, 64, 128, torch.bfloat16, decay=1.0, D_shape=(4,), z=True,
                     init=True, seqs=2)  # fmt: skip
    inputs = {k: v.to("cuda:1") for k, v in inputs.items()}
    cu = _cu([150, 50]).to("cuda:1")
    cot = [t.to("cuda:1") for t in _cotangents(1, 200, 4, 64, 128, 2, torch.bfloat16)]
    kwargs = {"dt_softplus": True, "cu_seqlens": cu}
    with torch.cuda.device(1):
        expected_out, expected = _grads(_warpdrive, inputs, cot, double=False, **kwargs)
    with torch.cuda.device(0):
        out, actual = _grads(_warpdrive, inputs, cot, double=False, **kwargs)
    torch.cuda.synchronize(1)
    assert torch.equal(out, expected_out)
    for name, grad in actual.items():
        assert grad.device == torch.device("cuda:1") and torch.equal(grad, expected[name]), name


def test_fp32_pre_gate_holds_a_large_skip():
    """FP16 ``D x = 131072`` exceeds FP16 but ``silu(0) = 0`` gates it away: y is 0 and dz is
    ``dy pre silu'(0) = 16384`` exactly from the saved FP32 pre-gate (a 16-bit one gives
    ``inf * 0 = NaN`` and an infinite dz)."""
    dev = "cuda"
    x = torch.full((1, 1, 1, 64), 128.0, device=dev, dtype=torch.float16)
    B = torch.zeros(1, 1, 1, 128, device=dev, dtype=torch.float16)
    z = torch.zeros_like(x, requires_grad=True)
    D = torch.full((1,), 1024.0, device=dev)
    out, _ = _warpdrive(x=x, dt=torch.ones(1, 1, 1, device=dev), A=-torch.ones(1, device=dev),
                        B=B, C=B.clone(), D=D, z=z)  # fmt: skip
    (dz,) = torch.autograd.grad(out, z, torch.full_like(out, 0.25))
    assert (out == 0).all() and (dz == 16384).all(), (out.unique(), dz.unique())


def _train_inputs(lengths, capacity, *, seed=0, dtype=torch.bfloat16, state_dim=128):
    """Packed batch-one inputs with ``z``, ``D``, ``dt_bias`` and an initial state, and their
    output and final-state cotangents."""
    inputs = _inputs(1, capacity, 4, 2, 64, state_dim, dtype, decay=1.0, D_shape=(4,), z=True,
                     init=True, seqs=len(lengths))  # fmt: skip
    for name in ("x", "dt", "B", "C", "z"):  # new contents for a replay
        inputs[name] = inputs[name].roll(seed, dims=1)
    cot = _cotangents(1, capacity, 4, 64, state_dim, len(lengths), dtype)
    return inputs, cot, _cu(lengths)


def _step(fn, inputs, cot, cu_seqlens, *, training=True):
    """Outputs and requested gradients; mask unspecified output rows past the terminal offset."""
    leaves = {k: t.detach().requires_grad_() for k, t in inputs.items()}
    with torch.set_grad_enabled(training):
        out, final = fn(**leaves, cu_seqlens=cu_seqlens)
    grads = torch.autograd.grad((out, final), tuple(leaves.values()), cot) if training else ()
    valid = torch.arange(out.shape[1], device="cuda")[None, :, None, None] < cu_seqlens[-1]
    return torch.where(valid, out, 0), final, *grads


_chunk = partial(
    chunk_mamba2,
    dt_softplus=True,
    output_final_state=True,
    kernel_options={"backend": "warpdrive", "autotune": False},
)


# Packed lengths covering 1 token, multiples of 16 and 64, other values and an empty sequence.
# Avoid matching sequence and offset counts to the model dimensions (Dynamo duck sizing).
TRAIN_LENGTHS = (
    [16, 32, 5, 0, 9],
    [37, 0, 5, 9, 2, 11],
    [1, 64, 3, 250, 9, 17, 40],
    [64, 64, 64, 64, 1],
)


@pytest.mark.parametrize(
    "backend,state_dim,training",
    [("warpdrive", 64, False)]
    + [
        (backend, n, training)
        for backend, n in (("warpdrive", 128), ("fused", 128), ("auto", 128), ("auto", 64))
        for training in (True, False)
    ],
)
def test_compiled_chunk_reuses_one_graph(fresh_compile_cache, backend, state_dim, training):
    """``torch.compile(fullgraph=True, dynamic=True)`` installs one graph per phase
    across packed lengths, matching eager bitwise. (Dynamo hands the frame to the
    backend twice on its first trace, the second a cache hit, so backend calls are no count.)"""
    from torch._dynamo.utils import counters
    from torch._inductor.compile_fx import compile_fx, compile_fx_inner

    backward_compiles = 0

    def inner_compile(gm, example_inputs, **kwargs):
        nonlocal backward_compiles
        backward_compiles += bool(kwargs.get("is_backward"))
        return compile_fx_inner(gm, example_inputs, **kwargs)

    def compiler(gm, example_inputs):
        return compile_fx(gm, example_inputs, inner_compile=inner_compile)

    counters.clear()
    requested = partial(_chunk, kernel_options={"backend": backend, "autotune": False})
    compiled = torch.compile(requested, backend=compiler, dynamic=True, fullgraph=True)
    expected_backend = backend
    if backend == "auto":
        # At most 7 sequences x 4 heads: too few pairs for warpdrive inference.
        expected_backend = "warpdrive" if training and state_dim == 128 else "fused"
    eager = partial(_chunk, kernel_options={"backend": expected_backend, "autotune": False})
    for lengths in TRAIN_LENGTHS:
        inputs, cot, cu = _train_inputs(lengths, sum(lengths) + 3, state_dim=state_dim)
        if backend == "auto":
            inputs.pop("z")  # Training must select its backward even without a gate residual.
        expected = _step(eager, inputs, cot, cu, training=training)
        actual = _step(compiled, inputs, cot, cu, training=training)
        names = ("out", "final", *inputs) if training else ("out", "final")
        for name, a, e in zip(names, actual, expected, strict=True):
            assert torch.equal(a, e), name
    graphs = counters["stats"]["unique_graphs"]
    assert (graphs, backward_compiles) == (1, int(training)), (graphs, backward_compiles)


@pytest.mark.parametrize(
    "backend,state_dim,training",
    [("warpdrive", 64, False)]
    + [
        (backend, 128, training)
        for backend in ("warpdrive", "fused")
        for training in (True, False)
    ],
)
def test_chunk_replays_under_cuda_graph_capture(backend, state_dim, training):
    """A captured forward and backward replays new contents of its static buffers, including
    different packed lengths, as an eager step on those contents does."""
    inputs, cot, cu = _train_inputs([30, 0, 70, 1], 128, state_dim=state_dim)
    op = partial(_chunk, kernel_options={"backend": backend, "autotune": False})
    step = partial(_step, op, training=training)
    stream = torch.cuda.Stream()
    stream.wait_stream(torch.cuda.current_stream())
    with torch.cuda.stream(stream):
        step(inputs, cot, cu)  # compiles outside the capture
    torch.cuda.current_stream().wait_stream(stream)
    graph = torch.cuda.CUDAGraph()
    with torch.cuda.graph(graph):
        captured = step(inputs, cot, cu)
    fresh, fresh_cot, fresh_cu = _train_inputs([64, 5, 0, 57], 128, seed=7, state_dim=state_dim)
    for name, tensor in inputs.items():
        tensor.copy_(fresh[name])
    for static, new in zip(cot, fresh_cot, strict=True):
        static.copy_(new)
    cu.copy_(fresh_cu)
    graph.replay()
    expected = step(inputs, cot, cu)
    names = ("out", "final", *inputs) if training else ("out", "final")
    for name, a, e in zip(names, captured, expected, strict=True):
        assert torch.equal(a, e), name


def test_detached_seed_keeps_the_scan_gradients():
    """A detached initial state skips its own gradient, and every other gradient matches the
    step with a trainable seed bitwise, empty sequences included."""
    inputs, cot, cu = _train_inputs([30, 0, 70, 1], 104)
    expected = _step(_chunk, inputs, cot, cu)
    seed = inputs.pop("initial_state")
    leaves = {k: t.detach().requires_grad_() for k, t in inputs.items()}
    out, final = _chunk(**leaves, initial_state=seed, cu_seqlens=cu)
    grads = torch.autograd.grad((out, final), tuple(leaves.values()), cot)
    # expected: masked output, final state, then every gradient with the seed's last.
    for name, a, e in zip(("final", *leaves), (final, *grads), expected[1:-1], strict=True):
        assert torch.equal(a, e), name


def test_chain_initial_state_gradient_is_compact(monkeypatch):
    """On a piece chain the seed gradient owns compact ``[S, H, P, N]`` storage (no view of a
    per-piece buffer), passes an empty sequence's cotangent through, and matches FP64."""
    from attn_gym.linear._delta_rule.warpdrive.bundles.mamba2_chain import Mamba2Chain

    chains = []
    allocate = Mamba2Chain.allocate.__func__
    monkeypatch.setattr(
        Mamba2Chain,
        "allocate",
        classmethod(
            lambda cls, *args, **kw: chains.append(kw["mode"]) or allocate(cls, *args, **kw)
        ),
    )
    lengths = [8193, 0]
    inputs = _inputs(1, sum(lengths), 2, 1, 64, 128, torch.bfloat16, decay=1.0, D_shape=None,
                     z=False, init=True, seqs=len(lengths))  # fmt: skip
    inputs.pop("dt_bias")
    cot = _cotangents(1, sum(lengths), 2, 64, 128, len(lengths), torch.bfloat16)
    kwargs = {"dt_softplus": True, "cu_seqlens": _cu(lengths)}
    _, actual = _grads(_warpdrive, inputs, cot, double=False, **kwargs)
    assert "paired" in chains, chains
    grad = actual["initial_state"]
    assert grad.is_contiguous() and grad.untyped_storage().nbytes() == grad.numel() * 4
    assert torch.equal(grad[1], cot[1][1]), "an empty sequence passes its cotangent through"
    _, expected = _grads(_reference, inputs, cot, double=True, **kwargs)
    errs = _rms_errors({"initial_state": grad}, {"initial_state": expected["initial_state"]},
                       torch.bfloat16)  # fmt: skip
    assert errs["initial_state"] <= RMS_EPS_LIMIT, errs


@pytest.mark.parametrize("layout", ["stride-2", "expanded"])
def test_strided_dt_bias_matches_its_contiguous_twin(layout):
    """A strided or expanded per-head bias gives the gradients of its contiguous copy."""
    inputs, cot, cu = _train_inputs([30, 0, 70], 100)
    heads = inputs["A"].shape[0]
    if layout == "stride-2":
        base = torch.tensor([0.0, 20.0, -20.0, 20.0] * heads, device="cuda")
        bias = base[::2][:heads]
    else:
        bias = torch.tensor(-20.0, device="cuda").expand(heads)
    inputs["dt"] = torch.zeros_like(inputs["dt"])
    twin = {**inputs, "dt_bias": bias.contiguous()}
    expected = _step(_chunk, twin, cot, cu)
    actual = _step(_chunk, {**inputs, "dt_bias": bias}, cot, cu)
    for name, a, e in zip(("out", "final", *inputs), actual, expected, strict=True):
        assert torch.equal(a, e), name


@pytest.mark.parametrize("training,state_dim", [(True, 128), (False, 128), (False, 64)])
def test_singleton_strides_match_compact(training, state_dim):
    inputs = _inputs(1, 8, 1, 1, 64, state_dim, torch.bfloat16, decay=1.0,
                     D_shape=(1,), z=True, init=True, seqs=2)  # fmt: skip
    cot = _cotangents(1, 8, 1, 64, state_dim, 2, torch.bfloat16)
    cu = _cu([1, 7])
    expected = _step(_chunk, inputs, cot, cu, training=training)
    # Each view still spans compact storage. The FFI must not narrow a wide group stride,
    # or assume a unit stride on a size-one axis merely because PyTorch calls it contiguous.
    for name in ("B", "C"):
        t = inputs[name]
        inputs[name] = t.as_strided(t.shape, (*t.stride()[:2], 2**31, 1))
    for name in ("dt", "A", "dt_bias"):
        t = inputs[name]
        inputs[name] = t.as_strided(t.shape, (*t.stride()[:-1], 5))
    actual = _step(_chunk, inputs, cot, cu, training=training)
    for got, want in zip(actual, expected, strict=True):
        torch.testing.assert_close(got, want, rtol=0, atol=0)


@pytest.mark.parametrize("case", ["permuted B", "permuted C", "bf16 state", "fp16 state"])
def test_backward_outputs_match_the_fake(case):
    """The warpdrive chunk backward returns what the shared fake promises: compact dB/dC for
    head-major B/C (``G = H``, so no group sum) and d_initial_state in the state's dtype."""
    from attn_gym.linear.mamba2.ops import chunk_bwd_op, chunk_fwd_with_state_op

    torch.manual_seed(0)
    heads, p, n = 2, 64, 128

    def head_major(t):
        return t.transpose(1, 2).contiguous().transpose(1, 2)

    x = torch.randn(1, 3, heads, p, device="cuda").bfloat16()
    bc = [(torch.randn(1, 3, heads, n, device="cuda") / 8).bfloat16() for _ in range(2)]
    if case.startswith("permuted"):
        bc[case.endswith("C")] = head_major(bc[case.endswith("C")])
    state_dtype = {"bf16 state": torch.bfloat16, "fp16 state": torch.float16}.get(case)
    state = None
    if state_dtype is not None:
        state = torch.randn(1, heads, p, n, device="cuda").to(state_dtype)
    dt = torch.randn(1, 3, heads, device="cuda")
    A = -torch.rand(heads, device="cuda")
    args = (x, dt, A, *bc, None, None, state, None, None, True, 0.0, float("inf"))
    options = (True, True, False, "warpdrive")
    torch.library.opcheck(chunk_fwd_with_state_op, (*args, *options))
    _, final, pre, steps = chunk_fwd_with_state_op(*args, *options)
    bwd_args = (*args[:10], pre, steps, torch.randn_like(x), torch.randn_like(final), *args[10:])
    torch.library.opcheck(
        chunk_bwd_op, (*bwd_args, True, state is not None, False, "warpdrive", True, True, True)
    )


@pytest.mark.parametrize("backend", ["fused", "warpdrive"])
def test_gate_keeps_a_finite_output_under_grad(backend):
    """BF16 ``x = 1``, ``D = 2**126`` and ``z = -64``: ``pre silu(z) = -8.7188e11`` is finite,
    and the training gate gives the reference output bit for bit, on
    warpdrive also the inference output; ``(pre z) sigmoid(z)`` overflows first. With ``dy =
    8``, ``dz = dy (pre silu'(z))`` stays finite where ``dy pre`` overflows."""
    dev = "cuda"
    x = torch.ones(1, 1, 1, 64, device=dev, dtype=torch.bfloat16)
    B = torch.zeros(1, 1, 1, 128, device=dev, dtype=x.dtype)
    inputs = {"x": x, "dt": torch.ones(1, 1, 1, device=dev), "A": -torch.ones(1, device=dev),
              "B": B, "C": B.clone(), "D": torch.full((1,), 2.0**126, device=dev),
              "z": torch.full_like(x, -64.0)}  # fmt: skip
    options = {"backend": backend}
    with torch.no_grad():
        reference, _ = recurrent_mamba2(**inputs, impl="reference")
        inference, _ = chunk_mamba2(**inputs, kernel_options=options)
    z = inputs["z"].clone().requires_grad_()
    out, _ = chunk_mamba2(**{**inputs, "z": z}, kernel_options=options)
    assert torch.isfinite(reference).all() and torch.equal(out, reference), (out, reference)
    if backend == "warpdrive":
        assert torch.equal(out, inference), (out, inference)
    (dz,) = torch.autograd.grad(out, z, torch.full_like(out, 8.0))
    z64 = torch.tensor(-64.0, dtype=torch.float64, device=dev)
    sig = torch.sigmoid(z64)
    expected = 8 * (2.0**126 * (sig * (1 + z64 * (1 - sig))))
    torch.testing.assert_close(dz.double(), expected.expand(dz.shape), rtol=1e-2, atol=0)


@pytest.mark.parametrize("backend", ["fused", "warpdrive"])
def test_chunk_ops_reject_inconsistent_training_tapes(backend):
    """Reject invalid scan flags or a missing/malformed training tape before a kernel reads it."""
    from attn_gym.linear.mamba2.ops import chunk_bwd_op, chunk_fwd_op

    inputs, cot, cu = _train_inputs([30, 0, 70], 100)
    x, dt, A, B, C, dt_bias, D, z, state = inputs.values()
    args = (x, dt, A, B, C, D, z, state, dt_bias, cu, True, 0.0, float("inf"))
    with pytest.raises(ValueError, match="training forward"):
        chunk_fwd_op(*args, False, True, False, backend)

    def backward(pre, steps):
        return chunk_bwd_op(
            *args[:10], pre, steps, *cot, *args[10:], True, True, False, backend, True, True, True
        )

    _, no_pre, no_steps = chunk_fwd_op(*args, False, False, False, backend)
    _, pre, steps = chunk_fwd_op(*args, True, True, False, backend)
    with pytest.raises(ValueError, match="pre-gate output"):
        backward(no_pre, steps)
    for invalid in (no_steps, steps[:-1], steps.half(), torch.empty_like(steps, device="cpu")):
        with pytest.raises(ValueError, match="step tape"):
            backward(pre, invalid)


def test_skip_and_gate_gradients_skip_the_scan_backward(monkeypatch):
    """With only D and z trainable, the gate epilogue alone produces their scan-path gradients."""
    from attn_gym.linear.mamba2.impl import warpdrive_train

    inputs, cot, cu = _train_inputs([30, 0, 70], 100)
    trainable = ("D", "z")

    def step(scan_input=()):
        leaves = {
            k: v.detach().requires_grad_(k in trainable + scan_input) for k, v in inputs.items()
        }
        out, _ = _chunk(**leaves, cu_seqlens=cu)
        return torch.autograd.grad(out, [leaves[k] for k in trainable], cot[0])

    expected = step(scan_input=("x",))

    def no_scan_backward(*args, **kwargs):
        raise AssertionError("the scan backward ran")

    monkeypatch.setattr(warpdrive_train, "_scan_backward128", no_scan_backward)
    for name, a, e in zip(trainable, step(), expected, strict=True):
        assert torch.equal(a, e), name


@pytest.mark.parametrize("trainable", ["x", "z"])
def test_other_training_dimensions_require_triton(trainable):
    """Even with only a gate gradient, N=64 training must never run the warpdrive forward."""
    inputs, cot, cu = _train_inputs([1, 0, 37], 38, state_dim=64)
    inputs[trainable].requires_grad_()
    with pytest.raises(ValueError, match="the warpdrive Mamba2 backward serves P=64, N=128"):
        _chunk(**inputs, cu_seqlens=cu)

    def step(backend):
        out, final = _chunk(
            **inputs, cu_seqlens=cu, kernel_options={"backend": backend, "autotune": False}
        )
        (grad,) = torch.autograd.grad(out, inputs[trainable], cot[0])
        return out, final, grad

    for actual, expected in zip(step("auto"), step("fused"), strict=True):
        assert torch.equal(actual, expected)
