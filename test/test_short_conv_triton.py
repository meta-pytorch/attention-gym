"""The portable Triton backend of ``causal_conv1d``: numerics, tuning, and registration, plus
the checks shared by every Triton short-convolution operation: one-pass bits across operations,
supported activations, and portability.

The shared training contract against the FP64 reference runs in ``test_short_conv_reference.py``.
"""

import functools
import re
from types import SimpleNamespace

import pytest
import torch
import torch.nn.functional as F
import triton
from short_conv_testing import KERNEL_BACKENDS, assert_bitwise
from torch._subclasses.fake_tensor import FakeTensorMode

from attn_gym._backends import tune as tune_module
from attn_gym._backends.triton import utils as triton_utils
from attn_gym.linear._lazy import register_lazy_cuda_impls
from attn_gym.linear.short_conv import (
    causal_conv1d,
    causal_conv1d_decode,
    fused,
    fused_decode,
    fused_paged,
    paged_causal_conv1d,
)
from attn_gym.linear.short_conv import ops as short_conv_ops
from attn_gym.testing import cumulative_sequence_offsets

pytestmark = pytest.mark.skipif(not torch.cuda.is_available(), reason="requires a GPU")

FUSED = {"backend": "fused"}
PINNED = {"backend": "fused", "autotune": False}
DTYPES = [torch.float32, torch.bfloat16, torch.float16]


def _problem(
    *,
    batch=1,
    tokens=150,
    channels=72,
    width=4,
    lengths=None,
    state=False,
    dtype=torch.bfloat16,
):
    """Build ``(x, weight, cu_seqlens, initial_state)`` requiring gradients.

    Packed ``lengths`` may leave padding rows after ``cu_seqlens[-1]``.
    """
    cu_seqlens = None if lengths is None else cumulative_sequence_offsets(lengths)
    sequences = batch if lengths is None else len(lengths)
    x = torch.randn(batch, tokens, channels, device="cuda", dtype=dtype, requires_grad=True)
    weight = torch.randn(channels, width, device="cuda", dtype=dtype, requires_grad=True)
    history = None
    if state:
        history = torch.randn(sequences, width - 1, channels, device="cuda", dtype=dtype, requires_grad=True)
    return x, weight, cu_seqlens, history


def _cotangent(shape, dtype, seed=1):
    generator = torch.Generator(device="cuda").manual_seed(seed)
    return torch.randn(shape, device="cuda", dtype=dtype, generator=generator)


def _run(x, weight, cu_seqlens, history, *, activation="silu", kernel_options=PINNED, impl="fused", grad_output=None):
    """Return the output and the gradients of every differentiable input."""
    output = causal_conv1d(
        x,
        weight,
        activation=activation,
        cu_seqlens=cu_seqlens,
        initial_state=history,
        kernel_options=kernel_options,
        impl=impl,
    )
    inputs = [tensor for tensor in (x, weight, history) if tensor is not None]
    if grad_output is None:
        grad_output = _cotangent(output.shape, output.dtype)
    return (output, *torch.autograd.grad(output, inputs, grad_output))


def _active(result, cu_seqlens):
    """Drop the undefined rows past ``cu_seqlens[-1]`` from the output and input gradient."""
    if cu_seqlens is None:
        return result
    end = int(cu_seqlens[-1])
    return (result[0][:, :end], result[1][:, :end], *result[2:])


EDGE_CASES = {
    "dense-one-token": {"batch": 3, "tokens": 1, "state": True},
    "dense-shorter-than-width": {"batch": 2, "tokens": 2, "width": 5, "state": True},
    "dense-width-one": {"batch": 2, "tokens": 33, "width": 1},
    "dense-width-two": {"batch": 2, "tokens": 65, "width": 2, "state": True},
    "packed-empty-and-padding": {"tokens": 160, "lengths": [0, 1, 3, 64, 0, 70], "state": True},
    "packed-ragged-channels": {"tokens": 131, "channels": 37, "lengths": [65, 2, 64], "width": 3, "state": True},
}


@pytest.mark.parametrize("case", EDGE_CASES.values(), ids=EDGE_CASES)
@pytest.mark.parametrize("dtype", DTYPES)
def test_output_without_activation_equals_the_reference_bitwise(dtype, case):
    """Without FMA contraction every dtype rounds exactly as the PyTorch implementation does.

    The FP64 error budgets of these shapes, with SiLU and every gradient, are checked in
    ``test_short_conv_reference.py``.
    """
    x, weight, cu_seqlens, history = (
        None if tensor is None else tensor.detach() for tensor in _problem(dtype=dtype, **case)
    )
    end = None if cu_seqlens is None else int(cu_seqlens[-1])
    actual, expected = (
        causal_conv1d(x, weight, cu_seqlens=cu_seqlens, initial_state=history, impl=impl, kernel_options=PINNED)
        for impl in ("fused", "reference")
    )
    assert_bitwise([actual[:, :end]], [expected[:, :end]])


def test_strided_inputs_match_contiguous_inputs():
    """A permuted ``[T, B, C]`` view and an odd row pitch give the contiguous input's bits."""
    x, weight, _, history = _problem(batch=3, tokens=70, channels=48, state=True)
    expected = _run(x, weight, None, history)
    permuted = x.detach().transpose(0, 1).contiguous().transpose(0, 1).requires_grad_()
    pitched = torch.empty(3, 70, 56, device="cuda", dtype=x.dtype)[..., :48]
    pitched.copy_(x.detach())
    for view in (permuted, pitched.requires_grad_()):
        assert not view.is_contiguous()
        assert_bitwise(_run(view, weight, None, history), expected)


@pytest.mark.parametrize("backend", KERNEL_BACKENDS)
def test_strided_weight_and_history_match_contiguous_ones(backend):
    """Triton reads a channel-strided weight and history in place, with the contiguous copies' bits and
    gradients; the CuTeDSL kernels require them contiguous."""
    x, weight, _, history = _problem(batch=3, tokens=70, channels=48, state=True)
    strided_weight = weight.detach().t().contiguous().t().requires_grad_()
    strided_history = history.detach().transpose(1, 2).contiguous().transpose(1, 2).requires_grad_()
    if backend["kernel_options"]["backend"] == "warpdrive":
        with pytest.raises(ValueError, match="CuTeDSL backend requires a contiguous weight"):
            _run(x, strided_weight, None, strided_history, **backend)
        return
    assert_bitwise(_run(x, strided_weight, None, strided_history), _run(x, weight, None, history))


@pytest.mark.parametrize("packed", [False, True])
@pytest.mark.parametrize("activation", [None, "silu"])
def test_splitting_a_sequence_across_calls_matches_one_pass(activation, packed):
    """Carrying the final history into the next call reproduces one call bitwise, across pieces
    shorter than the history and pieces crossing time tiles.

    FP32 is where a changed summation order shows; BF16 rounding hides most of it.
    """
    x, weight, _, history = _problem(batch=2, tokens=100, channels=72, state=True, dtype=torch.float32)
    x, weight, history = x.detach(), weight.detach(), history.detach()

    def call(part, state):
        if not packed:
            return causal_conv1d(
                part, weight, activation=activation, initial_state=state, return_final_state=True, kernel_options=FUSED
            )
        # Both sequences packed back to back in one row.
        tokens = part.shape[1]
        return causal_conv1d(
            part.reshape(1, -1, part.shape[2]),
            weight,
            activation=activation,
            cu_seqlens=cumulative_sequence_offsets([tokens, tokens]),
            initial_state=state,
            return_final_state=True,
            kernel_options=FUSED,
        )

    whole, whole_state = call(x, history)
    pieces, state = [], history
    for start, end in ((0, 1), (1, 3), (3, 37), (37, 64), (64, 100)):
        piece, state = call(x[:, start:end], state)
        pieces.append(piece.reshape(2, end - start, -1))
    assert_bitwise((torch.cat(pieces, dim=1), state), (whole.reshape(2, 100, -1), whole_state))


@pytest.mark.parametrize(
    ("dtype", "width", "activation"),
    [(torch.float32, 4, None), (torch.float32, 2, "silu"), (torch.bfloat16, 3, "silu")],
    ids=["fp32-w4", "fp32-w2-silu", "bf16-w3-silu"],
)
def test_sequence_split_across_operations_matches_one_pass(dtype, width, activation):
    """A prefix through ``causal_conv1d``, a resumed ``paged_causal_conv1d`` chunk and several
    ``causal_conv1d_decode`` steps give the bits of one ``causal_conv1d`` pass and its final state."""
    prefix, chunk, steps, channels = 37, 45, 5, 160
    x = torch.randn(1, prefix + chunk + steps, channels, device="cuda", dtype=dtype)
    weight = torch.randn(channels, width, device="cuda", dtype=dtype)
    history = torch.randn(1, width - 1, channels, device="cuda", dtype=dtype)
    convolve = functools.partial(causal_conv1d, activation=activation, return_final_state=True, kernel_options=FUSED)
    expected, expected_state = convolve(x, weight, initial_state=history)

    pieces, state = convolve(x[:, :prefix], weight, initial_state=history)
    pool = torch.randn(4, width - 1, channels, device="cuda", dtype=dtype)
    pool[2] = state[0]
    slot = torch.tensor((2,), device="cuda", dtype=torch.int32)
    pieces = [pieces]
    pieces.append(
        paged_causal_conv1d(
            x[:, prefix : prefix + chunk], weight, pool, slot, activation=activation, kernel_options=FUSED
        )
    )
    for token in range(prefix + chunk, x.shape[1]):
        decoded = causal_conv1d_decode(
            x[:, token], weight, pool, activation=activation, state_indices=slot, kernel_options=FUSED
        )
        pieces.append(decoded[:, None])

    assert_bitwise((torch.cat(pieces, dim=1), pool[2]), (expected, expected_state[0]))


@pytest.mark.parametrize(
    ("dtype", "activation", "packed"),
    [(torch.float32, "silu", False), (torch.bfloat16, None, True)],
    ids=["fp32-silu-dense", "bf16-packed"],
)
def test_zero_history_matches_no_history(dtype, activation, packed):
    """An all-zero history gives the bits of no history, gradients included."""
    lengths = [40, 0, 77] if packed else None
    x, weight, cu_seqlens, _ = _problem(batch=1 if packed else 2, tokens=130, lengths=lengths, dtype=dtype)
    zeros = torch.zeros(3 if packed else 2, 3, 72, device="cuda", dtype=dtype, requires_grad=True)
    with_zeros = _active(_run(x, weight, cu_seqlens, zeros, activation=activation), cu_seqlens)
    without = _active(_run(x, weight, cu_seqlens, None, activation=activation), cu_seqlens)
    assert_bitwise(with_zeros[:3], without)


@pytest.mark.parametrize(
    ("dtype", "activation", "packed"),
    [(torch.bfloat16, "silu", True), (torch.float16, None, False)],
    ids=["bf16-silu-packed", "fp16-dense"],
)
def test_low_precision_rounds_the_fp32_computation_once(dtype, activation, packed):
    """Low-precision inputs give the FP32 run on their upcast values, rounded once.

    The kernels accumulate everything in FP32 and round only at the stores (the weight gradient
    after its FP32 chunk reduction), so a low-precision accumulator anywhere would show here.
    """
    lengths = [1, 63, 130, 0, 66] if packed else None
    problem = _problem(batch=1 if packed else 2, tokens=270, channels=300, lengths=lengths, state=True, dtype=dtype)
    x, weight, cu_seqlens, history = problem
    grad_output = _cotangent(x.shape, dtype)
    actual = _run(*problem, activation=activation, grad_output=grad_output)
    upcast = [tensor.detach().float().requires_grad_() for tensor in (x, weight, history)]
    exact = _run(upcast[0], upcast[1], cu_seqlens, upcast[2], activation=activation, grad_output=grad_output.float())
    expected = [tensor.to(dtype) for tensor in exact]
    assert_bitwise(_active(actual, cu_seqlens), _active(expected, cu_seqlens))


def _candidates(tuner):
    """Each configuration of ``tuner`` alone, pinned without benchmarking."""
    for config in list(tuner._configs):
        with pytest.MonkeyPatch.context() as patch:
            patch.setattr(tuner, "_configs", [config])
            patch.setattr(tuner, "_pinned_candidates", {})
            yield config


@pytest.mark.parametrize(
    ("dtype", "activation", "packed"),
    [(torch.float32, "silu", True), (torch.bfloat16, None, False)],
    ids=["fp32-silu-packed", "bf16-dense"],
)
def test_every_tuning_candidate_computes_the_same_bits(dtype, activation, packed):
    """Tuning moves only independent parallel work, so every candidate agrees bitwise.

    1100 channels keep every channel tile, each ragged; packed sequences straddle the fixed
    weight-gradient row chunks.
    """
    lengths = [1, 63, 130, 0, 66] if packed else None
    x, weight, cu_seqlens, history = _problem(
        batch=1 if packed else 2, tokens=270, channels=1100, lengths=lengths, state=True, dtype=dtype
    )
    expected = _run(x, weight, cu_seqlens, history, activation=activation)
    for tuner in (fused.forward_tuner, fused.backward_tuner):
        for config in _candidates(tuner):
            assert_bitwise(_run(x, weight, cu_seqlens, history, activation=activation), expected, str(config))


@pytest.mark.parametrize("kernel_options", [FUSED, {**FUSED, "autotune": True}], ids=["default", "explicit"])
def test_autotune_false_and_deterministic_mode_launch_the_same_pinned_kernels(no_benchmarking, request, kernel_options):
    problem = _problem(tokens=300, lengths=[100, 0, 150], state=True)
    pinned = _run(*problem, kernel_options=PINNED)
    request.getfixturevalue("deterministic_algorithms")
    assert_bitwise(_run(*problem, kernel_options=kernel_options), pinned)


def test_default_options_tune_once_per_row_bucket(isolated_winners, monkeypatch):
    """The default options benchmark the forward and the backward. Repeats and other lengths whose
    row count shares a power of two reuse the winners; the next power of two tunes again."""
    sweeps = []
    tune = tune_module.tune

    def counting_tune(*args, **kwargs):
        sweeps.append(None)
        return tune(*args, **kwargs)

    monkeypatch.setattr(tune_module, "tune", counting_tune)
    counts = []
    # Rows 65 to 128 share one bucket; 129 starts the next.
    for tokens in (65, 65, 100, 128, 129):
        _run(*_problem(tokens=tokens, channels=200, state=True), kernel_options=FUSED)
        counts.append(len(sweeps))
    assert counts == [2, 2, 2, 2, 4]


def test_backward_follows_deterministic_mode_enabled_after_the_forward(isolated_winners, request):
    x, weight, _, history = _problem(state=True)
    grad_output = _cotangent(x.shape, x.dtype)
    pinned = _run(x, weight, None, history, grad_output=grad_output)
    output = causal_conv1d(x, weight, activation="silu", initial_state=history, kernel_options=FUSED)
    request.getfixturevalue("no_benchmarking")
    request.getfixturevalue("deterministic_algorithms")
    gradients = torch.autograd.grad(output, (x, weight, history), grad_output)
    assert_bitwise((output, *gradients), pinned)


def _fp64_oracle(x, weight, history, grad_output, activation):
    """Dense output and gradients of ``x``, ``weight`` and ``history`` in FP64."""
    tensors = [tensor.detach().double().requires_grad_() for tensor in (x, weight, history)]
    extended = torch.cat((tensors[2], tensors[0]), dim=1).transpose(1, 2)
    output = F.conv1d(extended, tensors[1][:, None], groups=x.shape[2]).transpose(1, 2)
    if activation == "silu":
        output = F.silu(output)
    return (output, *torch.autograd.grad(output, tensors, grad_output.double()))


def test_silu_matches_the_fp64_oracle_over_its_range():
    """SiLU and its derivative stay within fixed FP32 ulp bounds everywhere, saturating to exact zeros.

    Bounds: 2 ulps relative to ``max(1, |y|)`` for the output and 12 ulps for the derivative,
    whose ``1 - sigmoid`` form cancels near z = 17 (measured 1.24 and 8.18, as PyTorch's).
    """
    special = [-3e38, -1e30, -104.0, -88.7, 88.7, 104.0, 1e30, 3e38]
    z = torch.cat((torch.linspace(-110, 110, 8801), torch.tensor(special))).cuda()
    x = z.view(1, -1, 1).clone().requires_grad_()
    weight = torch.ones(1, 1, device="cuda")
    output = causal_conv1d(x, weight, activation="silu", kernel_options=PINNED)
    (derivative,) = torch.autograd.grad(output, x, torch.ones_like(output))
    output, derivative = output.flatten().double(), derivative.flatten().double()
    exact = z.double()
    gate = torch.sigmoid(exact)
    eps = torch.finfo(torch.float32).eps
    assert ((output - exact * gate).abs() <= 2 * eps * (exact * gate).abs().clamp(min=1)).all()
    assert ((derivative - gate * (1 + exact * (1 - gate))).abs() <= 12 * eps).all()
    assert (output[z < -104] == 0).all()


@pytest.mark.parametrize("dtype", DTYPES)
def test_extreme_inputs_match_the_fp64_oracle(dtype):
    """Saturating inputs and cotangents stay within 16 ulps of the FP64 oracle's error scale, and
    reproduce its infinities: ±30 sigma inputs and a 1e30 cotangent, or FP16 values near 6e4."""
    torch.manual_seed(3)
    batch, tokens, channels, width = 2, 100, 40, 4
    extreme = 6e4 if dtype == torch.float16 else 30.0
    scale = 3e4 if dtype == torch.float16 else 1e30
    x = (torch.randn(batch, tokens, channels, device="cuda").sign() * extreme).to(dtype).requires_grad_()
    weight = torch.randn(channels, width, device="cuda", dtype=dtype, requires_grad=True)
    history = (torch.randn(batch, width - 1, channels, device="cuda") * extreme).clamp(-extreme, extreme)
    history = history.to(dtype).requires_grad_()
    grad_output = (torch.randn(batch, tokens, channels, device="cuda") * scale).clamp(-2 * scale, 2 * scale).to(dtype)
    actual = _run(x, weight, None, history, grad_output=grad_output)
    expected = _fp64_oracle(x, weight, history, grad_output, "silu")
    # Each element's error scale: the same sums over absolute values, without the activation.
    magnitude = _fp64_oracle(x.abs(), weight.abs(), history.abs(), grad_output.abs(), None)
    eps = torch.finfo(dtype).eps
    for name, left, right, bound in zip(("y", "dx", "dw", "dstate"), actual, expected, magnitude, strict=True):
        rounded = right.to(dtype)
        finite = rounded.isfinite()
        assert torch.equal(left[~finite], rounded[~finite]), f"{name} non-finite values differ"
        error = (left.double() - right)[finite].abs()
        assert (error <= 16 * eps * (bound[finite] + right[finite].abs())).all(), f"{name} exceeds its bound"


def _nonfinite_case(name):
    """Return ``(x, weight, history, cu_seqlens, activation)`` with a non-finite value next to a sequence."""
    if name == "infinite-input":
        torch.manual_seed(0)
        x = torch.randn(2, 70, 5, device="cuda")
        x[:, -1, 0] = float("inf")
        return x, torch.randn(5, 4, device="cuda"), None, None, None
    if name == "infinite-tap":
        weight = torch.tensor([[1.0, float("inf")]], device="cuda")
        return torch.ones(1, 1, 1, device="cuda"), weight, torch.ones(1, 1, 1, device="cuda"), None, None
    # One token whose preactivation recomputed past the sequence overflows from the input or the history.
    after_input = name == "overflow-after-the-input"
    x = torch.tensor([[[1e20 if after_input else 0.0]]], device="cuda")
    weight = torch.tensor([(1e20, 1.0) if after_input else (1.0, 1e20)], device="cuda")
    history = None if after_input else torch.tensor([[[1e20]]], device="cuda")
    return x, weight, history, cumulative_sequence_offsets([1]), "silu"


@pytest.mark.parametrize(
    "case", ["infinite-input", "infinite-tap", "overflow-after-the-input", "overflow-after-the-history"]
)
def test_nonfinite_values_reach_gradients_only_through_rows_of_their_sequence(case):
    """The backward recomputes windows of rows outside every sequence: tile padding past the
    64-row chunks, and rows before a sequence that its history gradient reads. Their zero
    cotangents must not multiply an infinite input or tap, or an overflowing preactivation's NaN
    SiLU derivative, into any gradient: every result matches the reference's non-finite values."""
    x, weight, history, cu_seqlens, activation = _nonfinite_case(case)
    inputs = [tensor.requires_grad_() for tensor in (x, weight, history) if tensor is not None]
    grad_output = _cotangent(x.shape, x.dtype)
    actual, expected = (
        _run(*inputs[:2], cu_seqlens, history, activation=activation, impl=impl, grad_output=grad_output)
        for impl in ("fused", "reference")
    )
    torch.testing.assert_close(actual, expected, equal_nan=True)


@pytest.mark.parametrize("operation", ["causal_conv1d", "paged_causal_conv1d", "causal_conv1d_decode"])
def test_registered_activations_name_the_warpdrive_backend(operation):
    """Every Triton operation rejects activations other than None and SiLU; a name added with
    ``register_activation`` runs only on the warpdrive backend."""
    x, weight, state = (torch.zeros(shape, device="cuda") for shape in ((1, 4, 16), (16, 4), (2, 3, 16)))
    routes = torch.ones(1, device="cuda", dtype=torch.int32)
    run = {
        "causal_conv1d": lambda activation: causal_conv1d(x, weight, activation=activation, kernel_options=FUSED),
        "paged_causal_conv1d": lambda activation: paged_causal_conv1d(
            x, weight, state, routes, activation=activation, kernel_options=FUSED
        ),
        "causal_conv1d_decode": lambda activation: causal_conv1d_decode(
            x[:, 0], weight, state[:1], activation=activation, kernel_options=FUSED
        ),
    }[operation]
    with pytest.raises(ValueError, match="supports the activations None and 'silu', not 'gelu'"):
        run("gelu")
    activations = pytest.importorskip("attn_gym.linear.short_conv.activations")
    activations.register_activation("triton-test-identity", activations._identity, activations._identity_derivative)
    with pytest.raises(ValueError, match="register_activation run only with kernel_options=.*warpdrive"):
        run("triton-test-identity")


# Every module holding Triton short-convolution kernels.
_TRITON_MODULES = (fused, fused_paged, fused_decode)


def _compile_every_kernel():
    """Compile representative specializations of every Triton short-convolution kernel."""
    _run(*_problem(tokens=150, lengths=[60, 0, 80], state=True))
    _run(*_problem(batch=2, tokens=70, width=2, state=True, dtype=torch.float32), activation=None)
    weight = torch.randn(72, 4, device="cuda", dtype=torch.bfloat16)
    state = torch.randn(4, 3, 72, device="cuda", dtype=torch.bfloat16)
    routes = torch.tensor((1, 3), device="cuda", dtype=torch.int32)
    resumed = torch.tensor((True, False), device="cuda")
    x = torch.randn(1, 50, 72, device="cuda", dtype=torch.bfloat16)
    paged_causal_conv1d(
        x,
        weight,
        state,
        routes,
        activation="silu",
        cu_seqlens=cumulative_sequence_offsets([20, 25]),
        has_initial_state=resumed,
        kernel_options=FUSED,
    )
    paged_causal_conv1d(x.view(2, 25, 72), weight, state, routes, kernel_options=FUSED)
    token = torch.randn(2, 72, device="cuda", dtype=torch.bfloat16)
    causal_conv1d_decode(
        token, weight, state, activation="silu", state_indices=routes, has_initial_state=resumed, kernel_options=FUSED
    )
    causal_conv1d_decode(token, weight, state[:2], kernel_options=FUSED)


def _constant(spec, name):
    """The value of constexpr ``name`` in a compiled specialization, or None if the kernel has none."""
    names = list(spec["signature"])
    return spec["constants"].get((names.index(name),)) if name in names else None


@pytest.mark.skipif("amd" not in triton.backends.backends, reason="Triton was built without the AMD backend")
@pytest.mark.parametrize("wide", [False, True], ids=["int32", "int64"])
def test_kernels_compile_for_rocm(triton_compiles, monkeypatch, wide):
    """Each kernel specialization a CUDA run builds also compiles offline for AMD gfx950.

    This proves the source and launch options lower on ROCm, not that ROCm runs them correctly.
    """
    from triton.backends.compiler import GPUTarget
    from triton.compiler import ASTSource

    monkeypatch.setattr(triton_utils, "force_int64_offsets", wide)
    specializations = []
    previous = triton.knobs.runtime.jit_post_compile_hook

    def capture(**kwargs):
        if kwargs["fn"].module.startswith("attn_gym.linear.short_conv."):
            specializations.append((kwargs["fn"], kwargs["compile"]))
        if previous is not None:
            previous(**kwargs)

    triton.knobs.runtime.jit_post_compile_hook = capture
    try:
        _compile_every_kernel()
    finally:
        triton.knobs.runtime.jit_post_compile_hook = previous
    barriers_checked = 0
    for function, spec in specializations:
        source = ASTSource(function.jit_function, spec["signature"], spec["constants"], spec["configs"][0])
        options = {"num_warps": spec["num_warps"], "enable_fp_fusion": spec["enable_fp_fusion"]}
        compiled = triton.compile(source, target=GPUTarget("hip", "gfx950", 64), options=options)
        assert compiled.asm["hsaco"], function.name
        if function.name == "short_conv_paged_history_kernel":
            # Every thread reads its slot's old rows before any thread overwrites them.
            assert "s_barrier" in compiled.asm["amdgcn"]
            barriers_checked += 1
        if not _constant(spec, "SILU"):
            # Without SiLU's exp, any FP32 FMA is a tap product contracted against enable_fp_fusion.
            assert not re.search(r"\bv_(pk_)?fmac?_", compiled.asm["amdgcn"]), function.name
    assert barriers_checked > 0
    kernels = {name for module in _TRITON_MODULES for name in vars(module) if name.endswith("_kernel")}
    assert {function.name for function, _ in specializations} == kernels


def test_oversized_grids_raise_before_anything_is_allocated():
    """A broadcast input describes a terabyte-sized output in a few hundred bytes. The grid check
    raises from its shape before the output is allocated."""
    x = torch.empty(1, 1, 129, device="cuda").expand(2**31, 1, 129)
    weight = torch.empty(129, 4, device="cuda")
    with pytest.raises(ValueError, match="thread blocks on grid axis 0, more than the limit"):
        causal_conv1d(x, weight, kernel_options=PINNED)


@pytest.mark.skipif(torch.version.hip is not None, reason="on HIP no forward candidate fits these grids")
@pytest.mark.parametrize(
    "shape",
    # One channel prefers the narrowest tiles, whose grid is too large; wider tiles still fit.
    [(2**29, 33, 129), (2**30, 33, 1)],
)
def test_candidates_past_the_grid_limit_are_dropped(shape):
    """Tuning and pinning choose among the candidates whose grids fit: a large grid drops some
    candidates and keeps the rest."""
    with FakeTensorMode():
        x = torch.empty(shape, device="cuda", dtype=torch.bfloat16)
    kept = fused.launchable_candidates(fused.forward_programs, fused.FORWARD_CONFIGS, x)
    assert 0 < len(kept) < len(fused.FORWARD_CONFIGS)
    for config in kept:
        grid = fused.forward_programs(*x.shape, config.kwargs)
        assert triton_utils.grid_limit_violation(grid, x.device, config.num_warps) is None


class _WidthRecorder:
    """Stands in for a kernel or tuner: records each launch's ``USE_INT64_OFFSETS`` and runs nothing."""

    def __init__(self):
        self.widths = []

    def __getitem__(self, grid):
        return self

    def __call__(self, *args, USE_INT64_OFFSETS, **kwargs):
        self.widths.append(USE_INT64_OFFSETS)


# Each launch whose rows reach past the input: its module, the launchers it calls (the first is
# recorded), channels, how many rows past the input it forms, and a call on ``(x, weight)``.
_PADDED_LAUNCHES = {
    "forward": (
        fused,
        ("forward_tuner",),
        128,
        fused.FORWARD_PADDING,
        lambda x, weight: fused.triton_short_conv_fwd_cuda(x, weight, None, None, False),
    ),
    # The last chunk's W - 1 row lookahead: at T = 2**31 - 1 its loop bound passes int32.
    "backward": (
        fused,
        ("backward_tuner",),
        1,
        fused.WEIGHT_GRAD_CHUNK + 3,
        lambda x, weight: fused.launch_backward(x, weight, torch.empty_like(x), None, None, None, False, False),
    ),
    # The last 32-row time tile; the history kernel forms no row past the input.
    "paged": (
        fused_paged,
        ("short_conv_paged_output_kernel", "short_conv_paged_history_kernel"),
        128,
        32,
        lambda x, weight: fused_paged.triton_short_conv_paged_fwd_cuda(
            x,
            weight,
            torch.empty(2, 3, x.shape[2], device="cuda"),
            torch.empty(1, device="cuda", dtype=torch.int32),
            None,
            None,
        ),
    ),
}


@pytest.mark.parametrize("launch", _PADDED_LAUNCHES)
def test_rows_padded_past_int32_select_wide_offsets(monkeypatch, launch):
    """Tile padding and the backward's lookahead form row offsets past the input. When they pass
    int32 the launch is wide, even though every tensor's extent fits."""
    module, launchers, channels, padding, run = _PADDED_LAUNCHES[launch]
    monkeypatch.setattr(triton_utils, "force_int64_offsets", False)
    recorders = [_WidthRecorder() for _ in launchers]
    for name, recorder in zip(launchers, recorders, strict=True):
        monkeypatch.setattr(module, name, recorder)
    limit = 2**31 // channels
    with FakeTensorMode():
        for tokens in (limit - padding - 1, limit - padding, limit - 1):
            run(torch.empty(1, tokens, channels, device="cuda"), torch.empty(channels, 4, device="cuda"))
    assert recorders[0].widths == [False, True, True]


def test_custom_op_registration():
    """Schemas and fakes match the kernels for packed and token-major inputs, with each backward arity."""
    x, weight, cu_seqlens, history = _problem(tokens=70, lengths=[0, 30, 33], state=True)
    x, weight, history = x.detach(), weight.detach(), history.detach()
    token_major = _problem(batch=2, tokens=70)[0].detach().transpose(0, 1).contiguous().transpose(0, 1)
    for view, offsets, state in ((x, cu_seqlens, history), (token_major, None, None)):
        torch.library.opcheck(
            short_conv_ops.triton_short_conv_forward_op, (view, weight, offsets, state, False), {"activation": "silu"}
        )
        backward = (
            short_conv_ops.triton_short_conv_backward_op
            if state is None
            else short_conv_ops.triton_short_conv_backward_with_state_grad_op
        )
        grad_output = torch.randn_like(view)
        torch.library.opcheck(backward, (view, weight, grad_output, offsets, state, False), {"activation": "silu"})


_LAZY_PROBE = "_test_lazy_cuda_device_probe"
_LAZY_PROBE_DEVICES = []


@pytest.mark.skipif(torch.cuda.device_count() < 2, reason="needs two GPUs")
def test_lazy_cuda_impls_run_on_the_input_gpu_and_forward_keywords():
    """``register_lazy_cuda_impls`` runs each kernel with its first tensor's GPU current, forwards
    keyword arguments, and leaves the caller's current device alone."""
    if not hasattr(torch.ops.attn_gym, _LAZY_PROBE):
        torch.library.define(f"attn_gym::{_LAZY_PROBE}", "(Tensor x, *, int scale) -> Tensor")

        def probe(x, *, scale):
            _LAZY_PROBE_DEVICES.append(torch.cuda.current_device())
            return x * scale

        register_lazy_cuda_impls(lambda: SimpleNamespace(probe=probe), {_LAZY_PROBE: "probe"})
    _LAZY_PROBE_DEVICES.clear()
    with torch.cuda.device(0):
        outputs = [
            getattr(torch.ops.attn_gym, _LAZY_PROBE)(torch.ones(2, device=f"cuda:{index}"), scale=3) for index in (1, 0)
        ]
        assert torch.cuda.current_device() == 0
    assert _LAZY_PROBE_DEVICES == [1, 0]
    assert [output.tolist() for output in outputs] == [[3.0, 3.0]] * 2


@pytest.mark.skipif(torch.cuda.device_count() < 2, reason="needs two GPUs")
def test_inputs_on_another_gpu_match_the_current_gpu():
    """Tuning, forward and backward on a GPU that is not current reproduce a current-GPU run."""
    problem = _problem(tokens=150, lengths=[60, 0, 80], state=True)
    expected = _run(*problem, kernel_options=FUSED)
    moved = [None if tensor is None else tensor.detach().cpu().to("cuda:1") for tensor in problem]
    for index in (0, 1, 3):
        moved[index].requires_grad_()
    grad_output = _cotangent(expected[0].shape, torch.bfloat16).cpu().to("cuda:1")
    with torch.cuda.device(0):
        actual = _run(*moved, kernel_options=FUSED, grad_output=grad_output)
        assert torch.cuda.current_device() == 0
    assert all(tensor.device == torch.device("cuda:1") for tensor in actual)
    assert_bitwise([tensor.cpu() for tensor in actual], [tensor.cpu() for tensor in expected])


def test_fullgraph_compile_matches_eager(fresh_compile_cache):
    x, weight, cu_seqlens, history = _problem(tokens=200, lengths=[60, 0, 100], state=True)

    def run(x, weight, history):
        return causal_conv1d(
            x, weight, activation="silu", cu_seqlens=cu_seqlens, initial_state=history, kernel_options=PINNED
        )

    compiled = torch.compile(run, fullgraph=True)
    grad_output = torch.randn_like(x)
    inputs = (x, weight, history)
    expected = run(*inputs)
    actual = compiled(*inputs)
    assert_bitwise(
        (actual, *torch.autograd.grad(actual, inputs, grad_output)),
        (expected, *torch.autograd.grad(expected, inputs, grad_output)),
    )


def test_cuda_graph_replay_matches_eager():
    """Captured forward and backward replay new values in place, bitwise."""
    x, weight, cu_seqlens, history = _problem(tokens=200, lengths=[60, 0, 100], state=True)
    x, weight, history = x.detach(), weight.detach(), history.detach()
    grad_output = torch.randn_like(x)

    def launch():
        return (
            short_conv_ops.triton_short_conv_forward_op(x, weight, cu_seqlens, history, False, activation="silu"),
            *short_conv_ops.triton_short_conv_backward_with_state_grad_op(
                x, weight, grad_output, cu_seqlens, history, False, activation="silu"
            ),
        )

    launch()
    torch.cuda.synchronize()
    graph = torch.cuda.CUDAGraph()
    with torch.cuda.graph(graph):
        captured = launch()
    with torch.no_grad():
        x.mul_(-0.5)
        history.add_(1.0)
        cu_seqlens.copy_(cumulative_sequence_offsets([100, 60, 0]))
    graph.replay()
    torch.cuda.synchronize()
    assert_bitwise(captured, launch())


def test_runtime_sizes_reuse_one_compile(triton_compiles):
    """Token counts, batch, and sequence counts are runtime values: one compile per kernel for
    dense inputs and one for packed inputs.

    Lengths cover 1, multiples of 16, and other values. 208 channels keep batch offsets aligned
    for every length (``BATCH_ALIGNED``), and with width 3 keep these specializations apart from
    other tests in the process.
    """
    kernels = ("short_conv_fwd_kernel", "short_conv_bwd_kernel", "short_conv_state_grad_kernel")
    for batch, tokens in ((1, 1), (2, 16), (3, 17), (2, 333), (1, 4096)):
        _run(*_problem(batch=batch, tokens=tokens, channels=208, width=3, state=True))
    assert [triton_compiles[name] for name in kernels] == [1, 1, 1]
    for lengths in ([1], [16, 0, 17], [333, 64, 1, 2]):
        _run(*_problem(tokens=sum(lengths) + 5, channels=208, width=3, lengths=lengths, state=True))
    assert [triton_compiles[name] for name in kernels] == [2, 2, 2]


def test_layout_classes_bound_the_compiles(triton_compiles):
    """A dense input compiles per class of its layout, never per size: whether batch offsets keep
    16-element alignment, and whether the token stride is one, a multiple of 16, or neither.

    With one channel the token stride of a contiguous input is one and that of a token-major view
    is its batch size. Nine layouts reach four classes.
    """
    layouts = [(1, 5), (2, 16), (2, 17), (2, 48), (3, 33)] + [(16, 5, True), (32, 9, True), (3, 5, True), (5, 7, True)]
    for batch, tokens, *token_major in layouts:
        x, weight, _, history = _problem(batch=batch, tokens=tokens, channels=1, width=3, state=True)
        if token_major:
            x = x.detach().transpose(0, 1).contiguous().transpose(0, 1).requires_grad_()
        _run(x, weight, None, history)
    assert triton_compiles["short_conv_fwd_kernel"] <= 4
    assert triton_compiles["short_conv_bwd_kernel"] <= 4
