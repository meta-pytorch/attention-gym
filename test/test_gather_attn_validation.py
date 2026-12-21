"""CPU coverage for the public gather-attention metadata contract."""

import pytest
import torch

from attn_gym.sparse.gather_attn import AuxRequest, Impl, gather_attn


@pytest.fixture
def inputs() -> dict[str, torch.Tensor]:
    """Build a small, nontrivial shared-KV attention input."""
    generator = torch.Generator().manual_seed(42)
    return {
        "query": torch.randn(1, 2, 4, 3, generator=generator),
        "local_kv": torch.randn(1, 1, 4, 3, generator=generator),
        "sparse_kv": torch.randn(1, 1, 2, 3, generator=generator),
        "kv_indices": torch.tensor([[[0], [0], [-1], [0]]]),
        "attention_sink": torch.randn(2, generator=generator),
        "cu_seqlens": torch.tensor([0, 2, 4], dtype=torch.int32),
        "cu_seqlens_k": torch.tensor([0, 1, 2], dtype=torch.int32),
    }


@pytest.mark.parametrize(
    "name",
    [
        "query",
        "local_kv",
        "sparse_kv",
        "kv_indices",
        "attention_sink",
        "cu_seqlens",
        "cu_seqlens_k",
    ],
)
def test_non_tensor_input(inputs, name):
    """Malformed inputs report their own name rather than incidental attribute errors."""
    inputs[name] = []
    requirement = "Tensor or a" if name in ("query", "local_kv", "sparse_kv") else "torch.Tensor"
    with pytest.raises(TypeError, match=rf"{name} must be a {requirement}"):
        gather_attn(**inputs, impl=Impl.REFERENCE)


@pytest.mark.parametrize(
    "name",
    [
        "query",
        "local_kv",
        "sparse_kv",
        "kv_indices",
        "attention_sink",
        "cu_seqlens",
        "cu_seqlens_k",
    ],
)
@pytest.mark.parametrize("rank", [0, 1, 5])
def test_invalid_rank(inputs, name, rank):
    """Rank errors are raised before indexing a malformed tensor's shape."""
    inputs[name] = torch.zeros((1,) * rank, dtype=inputs[name].dtype)
    with pytest.raises(ValueError, match=rf"{name} must have shape"):
        gather_attn(**inputs, impl=Impl.REFERENCE)


@pytest.mark.parametrize("impl", ["", "eager", "invalid", None])
def test_invalid_impl(inputs, impl):
    with pytest.raises(ValueError, match="unknown impl"):
        gather_attn(**inputs, impl=impl)


@pytest.mark.parametrize("impl", [Impl.FUSED, "fused"])
def test_fused_requires_cuda(inputs, impl):
    with pytest.raises(ValueError, match="requires CUDA tensors"):
        gather_attn(**inputs, impl=impl)


@pytest.mark.parametrize(
    ("options", "error", "message"),
    [
        ({"backend": "auto"}, ValueError, "'backend'. must be 'cute' or 'triton'"),
        ({"backend": None}, ValueError, "'backend'. must be 'cute' or 'triton'"),
        ({"other": "triton"}, ValueError, "unsupported gather_attn kernel options: other"),
        (
            {"backend": "triton", "other": "x"},
            ValueError,
            "unsupported gather_attn kernel options: other",
        ),
        ({"bwd_recompute_p": None}, TypeError, "'bwd_recompute_p'. must be a bool"),
        ({"bwd_recompute_p": 1}, TypeError, "'bwd_recompute_p'. must be a bool"),
        ({"rescale_threshold": True}, TypeError, "rescale_threshold"),
        ({"rescale_threshold": False}, TypeError, "rescale_threshold"),
        ({"rescale_threshold": "6"}, TypeError, "rescale_threshold"),
        ({"rescale_threshold": -1.0}, ValueError, "rescale_threshold"),
        ({"rescale_threshold": float("nan")}, ValueError, "rescale_threshold"),
        ({"rescale_threshold": float("inf")}, ValueError, "rescale_threshold"),
        ({"rescale_threshold": float("-inf")}, ValueError, "rescale_threshold"),
        ({"rescale_threshold": 10**400}, ValueError, "rescale_threshold"),
    ],
)
def test_invalid_kernel_options(inputs, options, error, message):
    with pytest.raises(error, match=message):
        gather_attn(**inputs, kernel_options=options)
    with pytest.raises(error, match=message):
        gather_attn(**inputs, impl=Impl.REFERENCE, kernel_options=options)


@pytest.mark.parametrize("threshold", [0.0, 6.0, 8.0, 0, 6, 0.5, 1e300])
def test_reference_ignores_rescale_threshold(inputs, threshold):
    expected = gather_attn(**inputs, impl=Impl.REFERENCE)
    actual = gather_attn(**inputs, impl=Impl.REFERENCE, kernel_options={"rescale_threshold": threshold})
    assert torch.equal(actual, expected)


def test_compiled_dynamic_rejects_invalid_rescale_threshold_after_warmup(inputs):
    """Dynamo must not fold away the finite bound on symbolic float reuse."""
    fn = torch.compile(gather_attn, backend="eager", fullgraph=True, dynamic=True)
    out = fn(**inputs, impl=Impl.REFERENCE, kernel_options={"rescale_threshold": 6.0})
    assert out.shape == inputs["query"].shape
    for bad in (float("inf"), float("-inf"), float("nan"), -1.0):
        with pytest.raises((ValueError, torch._dynamo.exc.Unsupported), match="rescale_threshold"):
            fn(**inputs, impl=Impl.REFERENCE, kernel_options={"rescale_threshold": bad})


@pytest.mark.parametrize("options", [{"bwd_recompute_p": False}, {"backend": "cute", "bwd_recompute_p": True}])
def test_recompute_p_option_is_valid(inputs, options):
    # Valid options reach device dispatch instead of failing option validation.
    with pytest.raises(ValueError, match="requires CUDA tensors"):
        gather_attn(**inputs, kernel_options=options)


@pytest.mark.parametrize("backend", ["cute", "triton"])
def test_reference_ignores_backend_options(inputs, backend):
    expected = gather_attn(**inputs, impl=Impl.REFERENCE)
    actual = gather_attn(**inputs, impl=Impl.REFERENCE, kernel_options={"backend": backend})
    assert torch.equal(actual, expected)


@pytest.mark.usefixtures("fresh_compile_cache")
@pytest.mark.parametrize("dynamic", [False, True])
@pytest.mark.parametrize("impl", [Impl.REFERENCE, "reference"])
def test_public_reference_fullgraph(inputs, dynamic, impl):
    """Public validation supports fullgraph reference outputs, LSE, and gradients."""
    differentiable = tuple(tensor for tensor in inputs.values() if tensor.is_floating_point())
    for tensor in differentiable:
        tensor.requires_grad_()
    compiled = torch.compile(gather_attn, backend="eager", fullgraph=True, dynamic=dynamic)
    expected, expected_aux = gather_attn(**inputs, impl=Impl.REFERENCE, return_aux=AuxRequest(lse=True))
    actual, actual_aux = compiled(**inputs, impl=impl, return_aux=AuxRequest(lse=True))
    torch.testing.assert_close(actual, expected)
    torch.testing.assert_close(actual_aux.lse, expected_aux.lse)
    expected_gradients = torch.autograd.grad(expected.square().sum(), differentiable)
    actual_gradients = torch.autograd.grad(actual.square().sum(), differentiable)
    for actual_gradient, expected_gradient in zip(actual_gradients, expected_gradients):
        torch.testing.assert_close(actual_gradient, expected_gradient)


@pytest.mark.usefixtures("fresh_compile_cache")
@pytest.mark.parametrize("compile_call", [False, True])
@pytest.mark.parametrize("window", [-1, True, 1.5])
def test_invalid_window(inputs, compile_call, window):
    """Metadata validation is not bypassed while Dynamo traces the public API."""
    call = torch.compile(gather_attn, backend="eager") if compile_call else gather_attn
    error = ValueError if window == -1 else TypeError
    with pytest.raises(error, match="sliding_window_size must"):
        call(**inputs, sliding_window_size=window, impl=Impl.REFERENCE)


def _values(inputs) -> dict[str, torch.Tensor]:
    """Separate values with the same shapes as the fixture's keys."""
    return {"local_v": inputs["local_kv"].clone(), "sparse_v": inputs["sparse_kv"].clone()}


def _grouped(inputs, *, heads: int = 4) -> dict[str, torch.Tensor]:
    """Widen the fixture's query to `heads` heads over its two-head KV pools."""
    generator = torch.Generator().manual_seed(7)
    return {
        **inputs,
        "query": torch.randn(1, heads, 4, 3, generator=generator),
        "local_kv": torch.randn(1, 2, 4, 3, generator=generator),
        "sparse_kv": torch.randn(1, 2, 2, 3, generator=generator),
        "attention_sink": torch.randn(heads, generator=generator),
    }


@pytest.mark.parametrize("name", ["local_v", "sparse_v"])
def test_values_must_be_supplied_together(inputs, name):
    with pytest.raises(ValueError, match="local_v and sparse_v must be supplied together"):
        gather_attn(**inputs, **{name: _values(inputs)[name]}, impl=Impl.REFERENCE)


@pytest.mark.parametrize("name", ["local_v", "sparse_v"])
def test_non_tensor_values(inputs, name):
    values = {**_values(inputs), name: []}
    with pytest.raises(TypeError, match=rf"{name} must be a torch.Tensor"):
        gather_attn(**inputs, **values, impl=Impl.REFERENCE)


@pytest.mark.parametrize("name", ["local_v", "sparse_v"])
@pytest.mark.parametrize(
    "corrupt,match",
    [
        (lambda values: values[:, :, :-1], "must match the batch, heads, and token dimensions"),
        (lambda values: values.double(), "must have the same dtype as query"),
    ],
)
def test_values_must_match_their_keys(inputs, name, corrupt, match):
    values = _values(inputs)
    values[name] = corrupt(values[name])
    with pytest.raises(ValueError, match=rf"{name} {match}"):
        gather_attn(**inputs, **values, impl=Impl.REFERENCE)


def test_kv_heads_must_divide_query_heads(inputs):
    with pytest.raises(ValueError, match="KV head count that divides the 3 query heads, got 2"):
        gather_attn(**_grouped(inputs, heads=3), impl=Impl.REFERENCE)


def test_local_kv_heads_must_match_sparse_kv(inputs):
    inputs["sparse_kv"] = inputs["sparse_kv"].expand(-1, 2, -1, -1)
    with pytest.raises(ValueError, match=r"local_kv must have shape \[batch, 2, "):
        gather_attn(**inputs, impl=Impl.REFERENCE)


@pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA required")
@pytest.mark.parametrize("case", ["separate_values", "grouped_heads"])
def test_cute_rejects_unsupported_separate_values_and_grouped_heads(inputs, case):
    """Unsupported dtype/widths on CuTe general gather must fail loudly rather than falling back."""
    call = {**inputs, **_values(inputs)} if case == "separate_values" else _grouped(inputs)
    call = {name: tensor.cuda() for name, tensor in call.items()}
    with pytest.raises(ValueError, match="CuTe gather_attn backend needs"):
        gather_attn(**call, kernel_options={"backend": "cute"})


@pytest.mark.usefixtures("fresh_compile_cache")
@pytest.mark.parametrize("paired", [False, True])
def test_public_reference_fullgraph_grouped_separate_values(inputs, paired):
    """Validation of separate values and grouped KV heads traces under fullgraph compile."""
    call = {
        **_grouped(inputs),
        "local_v": torch.randn(1, 2, 4, 3),
        "sparse_v": torch.randn(1, 2, 2, 3),
    }
    differentiable = tuple(tensor for tensor in call.values() if tensor.is_floating_point())
    for tensor in differentiable:
        tensor.requires_grad_()
    if paired:
        for name in ("query", "local_kv", "sparse_kv"):
            call[name] = call[name].split((2, 1), dim=-1)
        call["scale"] = 3**-0.5
    compiled = torch.compile(gather_attn, backend="eager", fullgraph=True)
    expected, expected_aux = gather_attn(**call, impl=Impl.REFERENCE, return_aux=AuxRequest(lse=True))
    actual, actual_aux = compiled(**call, impl=Impl.REFERENCE, return_aux=AuxRequest(lse=True))
    torch.testing.assert_close(actual, expected)
    torch.testing.assert_close(actual_aux.lse, expected_aux.lse)
    expected_gradients = torch.autograd.grad(expected.square().sum(), differentiable)
    actual_gradients = torch.autograd.grad(actual.square().sum(), differentiable)
    for actual_gradient, expected_gradient in zip(actual_gradients, expected_gradients):
        torch.testing.assert_close(actual_gradient, expected_gradient)
