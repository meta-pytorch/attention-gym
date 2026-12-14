"""D=512 training coverage for portable and shared-KV Triton schedules."""

from collections.abc import Callable
from types import SimpleNamespace

import pytest
import torch

from attn_gym._backends.arch import cuda_runs_sm100_kernels
from attn_gym.sparse.gather_attn import (
    AuxRequest,
    GatherAttnAux,
    Impl,
    gather_attn,
)
from attn_gym.testing.gather_attn import (
    AttentionInputs,
    as_fp64,
    assert_gather_training_close,
    assert_sink_gradient_fp32,
)

pytestmark = pytest.mark.usefixtures("gather_attn_single_config")


def make_inputs(
    heads: int,
    share_kv: bool,
    dtype: torch.dtype,
    seq_len: int = 33,
    topk: int = 19,
    with_docs: bool = True,
    batch: int = 1,
) -> AttentionInputs:
    if not torch.cuda.is_available():
        pytest.skip("CUDA required for Triton")
    if heads >= 16 and torch.cuda.get_device_capability()[0] < 8:
        pytest.skip("Ampere or newer required for the shared-KV schedule")

    generator = torch.Generator(device="cuda").manual_seed(2026)
    kv_heads = 1 if share_kv else heads
    doc_starts = list(range(0, seq_len, 11)) if with_docs else [0]
    sparse_seq_len = max(23, topk, len(doc_starts))

    def randn(*shape: int) -> torch.Tensor:
        return torch.randn(*shape, device="cuda", dtype=dtype, generator=generator, requires_grad=True)

    query = randn(batch, heads, seq_len, 512)
    local_kv = randn(batch, kv_heads, seq_len, 512)
    sparse_kv = randn(batch, kv_heads, sparse_seq_len, 512)
    kv_indices = torch.randint(sparse_seq_len, (batch, seq_len, topk), device="cuda", generator=generator)
    cu_seqlens = cu_seqlens_k = None
    if with_docs:
        assert batch == 1
        q_offsets = [*doc_starts, seq_len]
        k_offsets = [i * sparse_seq_len // len(doc_starts) for i in range(len(doc_starts) + 1)]
        cu_seqlens = torch.tensor(q_offsets, device="cuda", dtype=torch.int32)
        cu_seqlens_k = torch.tensor(k_offsets, device="cuda", dtype=torch.int32)
        for doc, start in enumerate(doc_starts):
            end = q_offsets[doc + 1]
            kv_indices[:, start:end] = torch.randint(
                k_offsets[doc + 1] - k_offsets[doc],
                (batch, end - start, topk),
                device="cuda",
                generator=generator,
            )
    if topk:
        kv_indices[:, :, 1] = kv_indices[:, :, 0]
        kv_indices[:, ::3, -1] = -1
        kv_indices[:, 0, :] = -1
    # Keep the sink and its gradient in FP32: BF16 casts would hide delta-reduction errors.
    attention_sink = torch.randn(heads, device="cuda", dtype=torch.float32, generator=generator, requires_grad=True)
    return AttentionInputs(query, local_kv, sparse_kv, kv_indices, attention_sink, cu_seqlens, cu_seqlens_k)


def check_training(
    inputs: AttentionInputs,
    window: int,
    operation: Callable[..., tuple[torch.Tensor, GatherAttnAux]] = gather_attn,
    *,
    repeat_backward: bool = False,
    kernel_options: dict[str, str] | None,
) -> None:
    from attn_gym.sparse.gather_attn.impl.triton.primitives import (
        can_use_shared_kv_schedule,
    )

    differentiable = inputs.differentiable()
    query, local_kv, sparse_kv, sink = differentiable
    heads = query.shape[1]
    shared = local_kv.shape[1] == 1
    assert can_use_shared_kv_schedule(
        query,
        sparse_kv.expand(-1, heads, -1, -1),
        local_kv.expand(-1, heads, -1, -1),
        window,
    ) == (heads >= 16)
    high_precision_inputs = as_fp64(inputs)
    high_precision_output = gather_attn(
        **high_precision_inputs.kwargs(), sliding_window_size=window, impl=Impl.REFERENCE
    )
    low_precision_output = gather_attn(**inputs.kwargs(), sliding_window_size=window, impl=Impl.REFERENCE)
    actual, aux = operation(
        **inputs.kwargs(),
        sliding_window_size=window,
        kernel_options=kernel_options,
        return_aux=AuxRequest(lse=True),
    )
    generator = torch.Generator(device="cuda").manual_seed(1234)
    grad_output = torch.randn(query.shape, device=query.device, dtype=query.dtype, generator=generator)
    high_precision_grads = torch.autograd.grad(
        high_precision_output, high_precision_inputs.differentiable(), grad_output.double()
    )
    low_precision_grads = torch.autograd.grad(low_precision_output, differentiable, grad_output)

    was_enabled = torch.are_deterministic_algorithms_enabled()
    was_warn_only = torch.is_deterministic_algorithms_warn_only_enabled()
    try:
        if repeat_backward:
            # Forward already ran: switching modes must still use the output-owned fallback.
            torch.use_deterministic_algorithms(True)
        actual_grads = torch.autograd.grad(actual, differentiable, grad_output, retain_graph=repeat_backward)
        if repeat_backward:
            for repeat in range(3):
                repeated_grads = torch.autograd.grad(actual, differentiable, grad_output, retain_graph=repeat < 2)
                for repeated, first in zip(repeated_grads, actual_grads, strict=True):
                    torch.testing.assert_close(repeated, first, atol=0, rtol=0)
    finally:
        torch.use_deterministic_algorithms(was_enabled, warn_only=was_warn_only)

    topk = inputs.kv_indices.shape[-1]
    assert_gather_training_close(
        (actual, *actual_grads),
        (low_precision_output, *low_precision_grads),
        (high_precision_output, *high_precision_grads),
        window=window,
        topk=topk,
    )

    assert aux.lse is not None and not aux.lse.requires_grad
    from attn_gym.sparse.gather_attn.api import _select_backend

    backend = (kernel_options or {}).get("backend") or _select_backend(query, sink, shared, num_keys=topk + window)
    # FA4 uses its own dPsum precision (including the saved output residual); only Triton
    # promises the FP32 arithmetic on rounded output checked by this helper. Both backends
    # passed the FP64/eager sink-gradient bound above.
    if backend == "triton":
        assert_sink_gradient_fp32(sink, aux.lse, actual, grad_output, actual_grads[3])
    if topk == 0:
        assert actual_grads[2].count_nonzero() == 0
    if window == 0:
        assert actual_grads[1].count_nonzero() == 0
    if topk == window == 0:
        assert actual.count_nonzero() == 0
        assert all(gradient.count_nonzero() == 0 for gradient in actual_grads)


@pytest.mark.parametrize(
    "heads,share_kv,dtype,seq_len,topk,window,with_docs",
    [
        pytest.param(17, True, torch.bfloat16, 33, 19, 19, True, id="shared-bf16"),
        pytest.param(2, True, torch.bfloat16, 257, 32, 33, True, id="generic-bf16-shared"),
        pytest.param(2, False, torch.bfloat16, 17, 19, 19, True, id="generic-bf16-unshared"),
        pytest.param(2, True, torch.float16, 17, 19, 19, True, id="generic-fp16-shared"),
        pytest.param(2, False, torch.float16, 33, 19, 19, True, id="generic-fp16-unshared"),
        pytest.param(2, True, torch.float32, 33, 19, 19, True, id="generic-fp32-shared"),
        pytest.param(2, False, torch.float32, 17, 19, 19, True, id="generic-fp32-unshared"),
        pytest.param(2, True, torch.bfloat16, 17, 19, 0, False, id="selected-only"),
        pytest.param(17, True, torch.bfloat16, 33, 0, 19, True, id="local-only"),
        pytest.param(2, False, torch.float32, 17, 0, 0, False, id="sink-only"),
        pytest.param(16, True, torch.bfloat16, 17, 512, 128, False, id="dsv4-topk512"),
    ],
)
def test_d512_training(heads, share_kv, dtype, seq_len, topk, window, with_docs):
    inputs = make_inputs(heads, share_kv, dtype, seq_len, topk, with_docs)
    check_training(inputs, window, kernel_options={"backend": "triton"})


@pytest.mark.parametrize("heads,share_kv", [(2, False), (17, True)], ids=["generic", "shared"])
@pytest.mark.parametrize("batch,with_docs", [(2, False), (1, True)], ids=["batched", "packed"])
def test_d512_deterministic_backward(heads, share_kv, batch, with_docs):
    inputs = make_inputs(heads, share_kv, torch.bfloat16, batch=batch, with_docs=with_docs)
    check_training(inputs, 19, repeat_backward=True, kernel_options={"backend": "triton"})


@pytest.mark.parametrize("heads,share_kv", [(2, False), (17, True)], ids=["generic", "shared"])
@pytest.mark.parametrize("kernel_options", [None, {"backend": "triton"}], ids=["auto", "triton"])
@pytest.mark.usefixtures("fresh_compile_cache")
def test_d512_torch_compile_fullgraph(heads, share_kv, kernel_options):
    # Stride tuples are Triton constexpr arguments, so each shape specializes independently.
    compiled = torch.compile(gather_attn, fullgraph=True, dynamic=False)
    for seq_len in (17, 33):
        inputs = make_inputs(heads, share_kv, torch.bfloat16, seq_len=seq_len)
        check_training(inputs, 19, operation=compiled, kernel_options=kernel_options)


@pytest.mark.usefixtures("fresh_compile_cache")
def test_cute_eligible_auto_fullgraph_training():
    from attn_gym.sparse.gather_attn.api import _select_backend
    from attn_gym.sparse.gather_attn.impl.cute import _fa4_available

    if not cuda_runs_sm100_kernels():
        pytest.skip("SM100-family GPU required")
    if not _fa4_available(with_sink=False):
        pytest.skip("FA4 required to exercise compiled CuTe dispatch")
    torch.manual_seed(0)
    inputs = make_inputs(128, True, torch.bfloat16, seq_len=17, topk=2, with_docs=False)
    assert _select_backend(inputs.query, None, True, num_keys=21) == "cute"
    # Omit the sink: both the metadata and installed FA4 permit CuTe outside compilation.
    args = (inputs.query, inputs.local_kv, inputs.sparse_kv, inputs.kv_indices)
    expected = gather_attn(*args, sliding_window_size=19, kernel_options={"backend": "cute"})
    compiled = torch.compile(gather_attn, fullgraph=True, dynamic=False)
    actual = compiled(*args, sliding_window_size=19)
    assert torch.isfinite(expected).all() and torch.isfinite(actual).all()
    # Query zero has no valid sparse selections and can attend only to local token zero.
    torch.testing.assert_close(actual[:, :, 0], inputs.local_kv[:, :, 0].expand_as(actual[:, :, 0]), atol=0, rtol=0)
    grad_output = torch.randn_like(actual)
    expected_grads = torch.autograd.grad(expected, args[:3], grad_output)
    actual_grads = torch.autograd.grad(actual, args[:3], grad_output)
    torch.testing.assert_close(actual, expected, atol=0, rtol=0)
    torch.testing.assert_close(actual_grads[0], expected_grads[0], atol=0, rtol=0)
    # Match the existing compiled/eager gradient budgets.
    torch.testing.assert_close(actual_grads[1], expected_grads[1], atol=0.01, rtol=0.01)
    torch.testing.assert_close(actual_grads[2], expected_grads[2], atol=0.06, rtol=0.03)


def test_d512_auto_fallback_training():
    from attn_gym.sparse.gather_attn.api import _select_backend

    inputs = make_inputs(2, False, torch.bfloat16)
    assert _select_backend(inputs.query, inputs.attention_sink, False, num_keys=38) == "triton"
    check_training(inputs, 19, kernel_options=None)


@pytest.mark.parametrize("head_dim", [16, 64, 128, 144, 256, 496, 512, 528])
def test_shared_schedule_head_dimensions(monkeypatch, head_dim):
    pytest.importorskip("triton")
    from attn_gym.sparse.gather_attn.impl.triton import primitives

    monkeypatch.setattr(primitives, "get_device_properties", lambda device: SimpleNamespace(major=10))
    query = torch.empty(1, 16, 1, head_dim, dtype=torch.bfloat16, device="meta")
    kv = torch.empty(1, 1, 1, head_dim, dtype=query.dtype, device="meta").expand(-1, 16, -1, -1)
    eligible = primitives.can_use_shared_kv_schedule(query, kv, kv, 128)
    assert eligible == (head_dim in (16, 64, 128, 144, 256, 512))


@pytest.mark.full_autotune
@pytest.mark.parametrize("kernel_name", ["dq_shared", "dsparse_shared_atomic", "dsparse_generic"])
def test_d512_backward_config_pruning(kernel_name):
    pytest.importorskip("triton")
    from attn_gym.sparse.gather_attn.impl.triton import backward, shared_backward

    tuners = {
        "dq_shared": shared_backward.BWD_DQ_SHARED,
        "dsparse_shared_atomic": shared_backward.BWD_DSPARSE_KV_SHARED_ATOMIC,
        "dsparse_generic": backward._BWD_DSPARSE_KV,
    }
    tuner = tuners[kernel_name]
    wide_configs = [dict(candidate) for candidate in tuner.configs(None, {"D": 512})]
    assert len(wide_configs) == 1
    config = wide_configs[0]
    assert config["num_warps"] == 4
    assert config["num_stages"] == 1
    assert all(config[name] == 16 for name in config if name.startswith("BLOCK_"))
    narrow_configs = [dict(candidate) for candidate in tuner.configs(None, {"D": 128})]
    assert len(narrow_configs) > 1
    if kernel_name == "dq_shared":
        assert {config["BLOCK_N"] for config in narrow_configs} == {64, 128}
    else:
        assert len(narrow_configs) == len(tuner._configs)


@pytest.mark.parametrize("deterministic", [False, True], ids=["default", "deterministic"])
def test_shared_schedule_d144_with_rope_and_split_k(deterministic, request):
    """Non-power-of-two 128 < D < 256 with RoPE, split_k > 1, and odd-H head_splits=2 match FP64."""
    from attn_gym.testing.gather_attn import as_fp64, assert_numerics
    from attn_gym.testing.gather_attn import make_inputs as make_mla_inputs

    if deterministic:
        request.getfixturevalue("deterministic_algorithms")
    # Small S=16 with topk=192 triggers split_k > 1 with non-divisible num_k_tiles % split_k != 0;
    # H=65 with S=16 triggers head_splits=2 on _gather_attn_bwd_dlocal_kv_shared with odd head count.
    inputs = make_mla_inputs(heads=65, latent_dim=144, rope_dim=64, seq_len=16, topk=192, with_docs=False)
    ref_inputs = as_fp64(inputs)
    options = {"sliding_window_size": 7, "scale": 0.0625}
    expected = gather_attn(**ref_inputs.kwargs(), **options, impl=Impl.REFERENCE)
    grad_out = torch.randn_like(expected)
    expected_grads = torch.autograd.grad(expected, ref_inputs.differentiable(), grad_out)

    actual = gather_attn(**inputs.kwargs(), **options, kernel_options={"backend": "triton"})
    actual_grads = torch.autograd.grad(actual, inputs.differentiable(), grad_out.to(actual.dtype))
    assert_numerics(actual, expected, "output")
    for idx, (got, ref) in enumerate(zip(actual_grads, expected_grads, strict=True)):
        assert_numerics(got, ref, f"gradient {idx}")


@pytest.mark.parametrize("emulate_sm86", [False, True], ids=["shared-local", "generic-local"])
def test_combined_pool_empty_topk_matches_reference(emulate_sm86):
    """Direct combined-pool backward (local_kv=None, window>0, topk=0) reduces local gradients into sparse_kv."""
    from contextlib import nullcontext

    from attn_gym.sparse.gather_attn.impl.triton.backward import _launch_backward
    from attn_gym.sparse.gather_attn.impl.triton.forward import _launch_forward
    from attn_gym.testing.triton_budget import emulate_device_dispatch

    generator = torch.Generator(device="cuda").manual_seed(11)
    q = torch.randn(1, 16, 32, 128, device="cuda", dtype=torch.bfloat16, generator=generator)
    kv = torch.randn(1, 1, 32, 128, device="cuda", dtype=torch.bfloat16, generator=generator)
    indices = torch.empty(1, 32, 0, device="cuda", dtype=torch.int32)
    sink = torch.zeros(16, device="cuda", dtype=torch.float32)
    grad_out = torch.randn_like(q)

    q_ref = q.double().requires_grad_()
    kv_ref = kv.double().requires_grad_()
    out_ref = gather_attn(
        q_ref, kv_ref, kv_ref, indices, sink.double(), sliding_window_size=8, scale=0.0625, impl=Impl.REFERENCE
    )
    dq_ref, dkv_ref = torch.autograd.grad(out_ref, (q_ref, kv_ref), grad_out.double())

    kv_expanded = kv.expand(-1, 16, -1, -1)
    ctx = emulate_device_dispatch((8, 6), 101376) if emulate_sm86 else nullcontext()
    with ctx:
        out, lse = _launch_forward(
            q,
            kv_expanded,
            kv_expanded,
            indices,
            sink,
            None,
            None,
            sliding_window_size=8,
            scale=0.0625,
            kv_heads=1,
            autotune=False,
        )
        dq, dsparse, dlocal, *_ = _launch_backward(
            q,
            kv_expanded,
            None,
            indices,
            None,
            None,
            sink,
            None,
            None,
            out,
            lse,
            grad_out,
            sliding_window_size=8,
            share_kv=True,
            scale=0.0625,
            kv_heads=1,
            autotune=False,
        )
    assert dlocal is None
    torch.testing.assert_close(dq.double(), dq_ref, atol=2e-2, rtol=2e-2)
    torch.testing.assert_close(dsparse.double(), dkv_ref, atol=2e-2, rtol=2e-2)
