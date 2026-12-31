"""Packed gather attention uses document-local indices and matches independent documents."""

from functools import wraps

import pytest
import torch

from attn_gym._backends.arch import cuda_runs_sm100_kernels
from attn_gym.sparse.gather_attn import AuxRequest, gather_attn
from attn_gym.testing.gather_attn import assert_gather_training_close


def _device(backend):
    if backend == "reference":
        return "cpu"
    if not torch.cuda.is_available():
        pytest.skip("CUDA required")
    if backend == "cute":
        pytest.importorskip("cutlass.cute")
        if not cuda_runs_sm100_kernels():
            pytest.skip("CuTe gather requires an SM100-family GPU")
    return "cuda"


def _backend_kwargs(backend):
    return {"impl": "reference"} if backend == "reference" else {"kernel_options": {"backend": backend}}


def _inputs(device="cpu", dtype=torch.float64, *, share_kv=True, head_dim=16, capacity=0, heads=None):
    cu_q = torch.tensor([0, 0, 3, 12, 12, 17, 17], device=device, dtype=torch.int32)
    cu_k = torch.tensor([0, 0, 0, 2, 2, 3, 3], device=device, dtype=torch.int32)
    heads = (16 if device == "cuda" else 2) if heads is None else heads
    kv_heads = 1 if share_kv else heads
    tensors = [
        torch.randn(1, heads, 17 + capacity, head_dim, device=device, dtype=dtype) * 0.2,
        torch.randn(1, kv_heads, 17 + capacity, head_dim, device=device, dtype=dtype) * 0.2,
        torch.randn(1, kv_heads, 3 + capacity, head_dim, device=device, dtype=dtype) * 0.2,
        torch.linspace(-0.7, 0.9, heads, device=device, dtype=torch.float32 if device == "cuda" else dtype),
    ]
    for tensor in tensors:
        tensor.requires_grad_()
    # Include a duplicate, a sentinel, and an OOB index that overflows when a base is added.
    indices = torch.tensor([0, 0, 1, -1, 99, 2**31 - 1], device=device, dtype=torch.int32)
    indices = indices.expand(1, 17 + capacity, -1).contiguous()
    return tensors, indices, cu_q, cu_k


def _per_document(tensors, indices, cu_q, cu_k, window):
    query, local, sparse, sink = tensors
    outputs, lses = [], []
    # The test oracle knows the CPU offsets; production must not inspect device values.
    q_offsets, k_offsets = cu_q.cpu().tolist(), cu_k.cpu().tolist()
    for q_start, q_end, k_start, k_end in zip(q_offsets[:-1], q_offsets[1:], k_offsets[:-1], k_offsets[1:]):
        if q_start == q_end:
            continue
        result, aux = gather_attn(
            query[:, :, q_start:q_end],
            local[:, :, q_start:q_end],
            sparse[:, :, k_start:k_end],
            indices[:, q_start:q_end],
            sink,
            sliding_window_size=window,
            impl="reference",
            return_aux=AuxRequest(lse=True),
        )
        outputs.append(result)
        lses.append(aux.lse)
    return torch.cat(outputs, dim=2), torch.cat(lses, dim=2)


@pytest.mark.parametrize("share_kv", [True, False])
@pytest.mark.parametrize(
    "dtype,slots,window",
    [(torch.float64, 6, 7), (torch.float32, 0, 3), (torch.float32, 1, 3), (torch.float32, 3, 3)],
)
def test_packed_reference_matches_document_outputs_and_gradients(share_kv, dtype, slots, window):
    tensors, indices, cu_q, cu_k = _inputs(dtype=dtype, share_kv=share_kv, capacity=3)
    indices = indices[..., :slots]
    tolerance = 1e-12 if dtype == torch.float64 else 1e-5
    query, local, sparse, sink = tensors
    expected, expected_lse = _per_document(tensors, indices, cu_q, cu_k, window=window)
    actual, aux = gather_attn(
        query,
        local,
        sparse,
        indices,
        sink,
        sliding_window_size=window,
        cu_seqlens=cu_q,
        cu_seqlens_k=cu_k,
        impl="reference",
        return_aux=AuxRequest(lse=True),
    )
    torch.testing.assert_close(actual[:, :, :17], expected, atol=tolerance, rtol=tolerance)
    torch.testing.assert_close(aux.lse[:, :, :17], expected_lse, atol=tolerance, rtol=tolerance)
    grad = torch.randn_like(expected)
    expected_grads = torch.autograd.grad(expected, tensors, grad)
    actual_grads = torch.autograd.grad(actual[:, :, :17], tensors, grad)
    for actual_grad, expected_grad in zip(actual_grads, expected_grads):
        torch.testing.assert_close(actual_grad, expected_grad, atol=tolerance, rtol=tolerance)


@pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA memory accounting required")
def test_shared_reference_keeps_kv_slots_shared_in_backward():
    """Reference workspace scales with KV heads, not query heads times the gathered slots."""
    heads, tokens, dim, slots, window = 128, 128, 64, 32, 16
    q = torch.randn(1, heads, tokens, dim, device="cuda", dtype=torch.float64, requires_grad=True)
    local = torch.randn(1, 1, tokens, dim, device="cuda", dtype=q.dtype, requires_grad=True)
    sparse = torch.randn_like(local, requires_grad=True)
    indices = torch.arange(slots, device="cuda", dtype=torch.int32).expand(1, tokens, -1)
    offsets = torch.tensor([0, 64, 128], device="cuda", dtype=torch.int32)
    grad = torch.randn_like(q)
    torch.cuda.synchronize()
    before = torch.cuda.memory_allocated()
    torch.cuda.reset_peak_memory_stats()
    out = gather_attn(
        q,
        local,
        sparse,
        indices,
        cu_seqlens=offsets,
        cu_seqlens_k=offsets,
        sliding_window_size=window,
        impl="reference",
    )
    gradients = torch.autograd.grad(out, (q, local, sparse), grad)
    peak = torch.cuda.max_memory_allocated() - before
    # Allow eight copies of input/slot/score-sized intermediates across forward/backward.
    # Head-replicated slots or gradients of a token-expanded full pool exceed this bound.
    elements = q.numel() + local.numel() + sparse.numel()
    elements += tokens * (slots + window) * (dim + heads)
    assert peak < 8 * elements * q.element_size(), f"reference workspace grew to {peak} bytes"
    assert all(torch.isfinite(tensor).all() for tensor in (out, *gradients))


@pytest.mark.parametrize("backend", ["reference", "triton", "cute"])
@pytest.mark.parametrize("with_sink", [False, True])
@pytest.mark.parametrize("slots", [0, 5])
def test_empty_sparse_pool_and_attention_have_zero_output_gradients(backend, with_sink, slots):
    device = _device(backend)
    dtype = torch.float64 if backend == "reference" else torch.bfloat16
    heads, dim = (16, 512) if backend == "cute" else (2, 16)
    q = torch.randn(1, heads, 5, dim, device=device, dtype=dtype, requires_grad=True)
    local = torch.randn(1, 1, 5, dim, device=device, dtype=dtype, requires_grad=True)
    sparse = torch.empty(1, 1, 0, dim, device=device, dtype=dtype, requires_grad=True)
    sink = torch.randn(heads, device=device, dtype=torch.float32, requires_grad=True)
    cu_q = torch.tensor([0, 0, 3, 5, 5], dtype=torch.int32, device=device)
    cu_k = torch.zeros_like(cu_q)
    indices = torch.full((1, 5, slots), -1, device=device, dtype=torch.int32)
    out, aux = gather_attn(
        q,
        local,
        sparse,
        indices,
        sink if with_sink else None,
        cu_seqlens=cu_q,
        cu_seqlens_k=cu_k,
        sliding_window_size=0,
        return_aux=AuxRequest(lse=True),
        **_backend_kwargs(backend),
    )
    assert torch.equal(out, torch.zeros_like(out))
    expected_lse = sink[None, :, None].expand_as(aux.lse) if with_sink else torch.full_like(aux.lse, -torch.inf)
    torch.testing.assert_close(aux.lse, expected_lse.to(aux.lse.dtype))
    inputs = [q, local, sparse] + ([sink] if with_sink else [])
    for gradient in torch.autograd.grad(out.sum(), inputs):
        assert torch.equal(gradient, torch.zeros_like(gradient))


def test_packed_reference_fullgraph_and_dynamic_offsets():
    tensors, indices, cu_q, cu_k = _inputs(capacity=3)
    q, local, sparse, sink = tensors
    compiled = torch.compile(gather_attn, backend="eager", fullgraph=True, dynamic=True)
    for offsets in ([0, 0, 3, 12, 12, 17, 17], [0, 2, 3, 10, 10, 16, 17]):
        cu_q.copy_(torch.tensor(offsets, dtype=torch.int32))
        expected, _ = _per_document(tensors, indices, cu_q, cu_k, window=7)
        actual = compiled(
            q,
            local,
            sparse,
            indices,
            sink,
            sliding_window_size=7,
            cu_seqlens=cu_q,
            cu_seqlens_k=cu_k,
            impl="reference",
        )
        torch.testing.assert_close(actual[:, :, :17], expected)


@pytest.mark.parametrize("backend", ["reference", "triton", "cute"])
@pytest.mark.parametrize("poison_start,checked_tokens", [(2, 12), (3, 17)])
def test_unused_sparse_storage_cannot_poison_another_document(backend, poison_start, checked_tokens):
    device = _device(backend)
    dtype = torch.float64 if backend == "reference" else torch.bfloat16
    tensors, indices, cu_q, cu_k = _inputs(device, dtype, head_dim=512 if backend == "cute" else 16, capacity=3)
    q, local, sparse, sink = tensors
    kwargs = dict(
        sliding_window_size=7,
        cu_seqlens=cu_q,
        cu_seqlens_k=cu_k,
        **_backend_kwargs(backend),
    )
    with torch.no_grad():
        expected = gather_attn(q, local, sparse, indices, sink, **kwargs)
        # Check another document's pool and inactive capacity separately. Local OOB index 1
        # in the last document would address the poisoned capacity if only global bounds applied.
        sparse[:, :, poison_start:] = torch.nan
        actual = gather_attn(q, local, sparse, indices, sink, **kwargs)
    torch.testing.assert_close(actual[:, :, :checked_tokens], expected[:, :, :checked_tokens])


@pytest.mark.parametrize(
    "backend,share_kv,heads",
    [("triton", True, 16), ("triton", False, 16), ("cute", True, 16), ("cute", True, 128)],
)
@pytest.mark.parametrize("index_dtype", [torch.int32, torch.int64])
def test_packed_gpu_matches_per_document_forward_backward(
    backend, share_kv, heads, index_dtype, gather_attn_single_config
):
    _device(backend)

    dim = 512 if backend == "cute" else 64
    tensors, indices, cu_q, cu_k = _inputs("cuda", torch.bfloat16, share_kv=share_kv, head_dim=dim, heads=heads)
    if index_dtype == torch.int64:
        indices = indices.to(index_dtype)
        indices[..., -2] = 2**32 + 1  # Would become a valid local index if narrowed too early.
        indices[..., -1] = torch.iinfo(index_dtype).max
    high_inputs = [tensor.detach().double().requires_grad_() for tensor in tensors]
    low_inputs = [tensor.detach().clone().requires_grad_() for tensor in tensors]
    high, high_lse = _per_document(high_inputs, indices, cu_q, cu_k, window=7)
    low, _ = _per_document(low_inputs, indices, cu_q, cu_k, window=7)
    q, local, sparse, sink = tensors
    actual, aux = gather_attn(
        q,
        local,
        sparse,
        indices,
        sink,
        sliding_window_size=7,
        cu_seqlens=cu_q,
        cu_seqlens_k=cu_k,
        kernel_options={"backend": backend},
        return_aux=AuxRequest(lse=True),
    )
    # LSE is FP32: allow dot-product accumulation and exp/log rounding, not BF16 output error.
    fp32_eps = torch.finfo(torch.float32).eps
    torch.testing.assert_close(aux.lse.double(), high_lse, atol=8 * dim * fp32_eps, rtol=8 * fp32_eps)
    grad = torch.randn_like(actual) * 0.2
    high_grads = torch.autograd.grad(high, high_inputs, grad.double())
    low_grads = torch.autograd.grad(low, low_inputs, grad)
    actual_grads = torch.autograd.grad(actual, tensors, grad)
    assert_gather_training_close(
        (actual, *actual_grads),
        (low, *low_grads),
        (high, *high_grads),
        window=7,
        topk=indices.shape[-1],
    )


def test_packed_triton_fullgraph_and_graph_replay(gather_attn_single_config):
    if not torch.cuda.is_available():
        pytest.skip("CUDA required")
    tensors, indices, cu_q, cu_k = _inputs("cuda", torch.bfloat16, capacity=3)
    tensors = [tensor.detach() for tensor in tensors]
    q, local, sparse, sink = tensors

    def run():
        return gather_attn(
            q,
            local,
            sparse,
            indices,
            sink,
            sliding_window_size=7,
            cu_seqlens=cu_q,
            cu_seqlens_k=cu_k,
            kernel_options={"backend": "triton"},
        )

    compiled = torch.compile(run, fullgraph=True)
    torch.testing.assert_close(compiled(), run())
    for _ in range(3):
        run()
    graph = torch.cuda.CUDAGraph()
    with torch.cuda.graph(graph):
        actual = run()
    cu_q.copy_(torch.tensor([0, 2, 3, 10, 10, 16, 17], device="cuda", dtype=torch.int32))
    cu_k.copy_(torch.tensor([0, 0, 0, 1, 1, 2, 2], device="cuda", dtype=torch.int32))
    graph.replay()
    torch.testing.assert_close(actual, run())


@pytest.mark.parametrize("strided", [False, True], ids=["contiguous", "strided"])
def test_packed_triton_fullgraph_dynamic_capacities(gather_attn_single_config, strided):
    """Reuse dynamic training/inference graphs across capacities and padded KV strides."""
    if not torch.cuda.is_available():
        pytest.skip("CUDA required")
    from torch._dynamo.testing import CompileCounterWithBackend

    counter = CompileCounterWithBackend("inductor")
    compiled = torch.compile(gather_attn, fullgraph=True, dynamic=True, backend=counter)
    for step, capacity in enumerate((6, 15), start=2):
        tensors, indices, cu_q, cu_k = _inputs("cuda", torch.bfloat16, capacity=capacity)
        if strided:
            tensors[0] = tensors[0].transpose(1, 2).contiguous().transpose(1, 2).detach().requires_grad_()
            # Keep the last dimension contiguous while exercising strided local/sparse KV.
            for i in (1, 2):
                tensors[i] = tensors[i].detach().repeat_interleave(step, dim=2)[:, :, ::step].requires_grad_()
        q, local, sparse, sink = tensors
        kwargs = {
            "sliding_window_size": 7,
            "cu_seqlens": cu_q,
            "cu_seqlens_k": cu_k,
            "kernel_options": {"backend": "triton"},
        }
        expected = gather_attn(q, local, sparse, indices, sink, **kwargs)
        actual = compiled(q, local, sparse, indices, sink, **kwargs)
        torch.testing.assert_close(actual, expected)
        grad = torch.randn_like(actual[:, :, :17])
        expected_grads = torch.autograd.grad(expected[:, :, :17], tensors, grad)
        actual_grads = torch.autograd.grad(actual[:, :, :17], tensors, grad)
        for actual_grad, expected_grad in zip(actual_grads, expected_grads):
            torch.testing.assert_close(actual_grad, expected_grad)
        with torch.no_grad():
            torch.testing.assert_close(compiled(q, local, sparse, indices, sink, **kwargs), expected)
    # Grad mode requires separate graphs; changing capacities/strides must not add any.
    assert counter.frame_count == 2


@pytest.mark.parametrize("changed_offsets", ["query", "sparse"])
@pytest.mark.parametrize("backend", ["triton", "cute"])
def test_packed_backward_rejects_changed_boundaries(gather_attn_single_config, changed_offsets, backend):
    _device(backend)
    tensors, indices, cu_q, cu_k = _inputs(
        "cuda", torch.bfloat16, capacity=3, head_dim=512 if backend == "cute" else 16
    )
    q, local, sparse, sink = tensors
    output = gather_attn(
        q,
        local,
        sparse,
        indices,
        sink,
        sliding_window_size=7,
        cu_seqlens=cu_q,
        cu_seqlens_k=cu_k,
        kernel_options={"backend": backend},
    )
    if changed_offsets == "query":
        cu_q[2] = 2
    else:
        cu_k[3] = 1
    with pytest.raises(RuntimeError, match="modified by an inplace operation"):
        output.sum().backward()


def test_packed_reverse_map_rejects_topk_above_grid_limit():
    from attn_gym.sparse.gather_attn.impl.triton.backward import _build_index_query_map

    indices = torch.empty(1, 1, 65535 * 256 + 1, dtype=torch.int32, device="meta")
    offsets = torch.empty(2, dtype=torch.int32, device="meta")
    with pytest.raises(ValueError, match="CUDA grid Y limit"):
        _build_index_query_map(indices, 1, offsets, offsets)


@pytest.mark.parametrize("packed", [False, True])
@pytest.mark.parametrize("dtype", [torch.int32, torch.int64])
def test_reverse_map_preserves_local_selection_multiplicity(packed, dtype):
    """Only valid selections enter each global key's query list, including duplicates."""
    from attn_gym.sparse.gather_attn.impl.triton.backward import _build_index_query_map

    if not torch.cuda.is_available():
        pytest.skip("CUDA required")
    q_offsets, k_offsets = [0, 0, 2, 5, 5, 7], [0, 0, 1, 3, 3, 4]
    cu_q = torch.tensor(q_offsets, device="cuda", dtype=torch.int32) if packed else None
    cu_k = torch.tensor(k_offsets, device="cuda", dtype=torch.int32) if packed else None
    values = [-3, -1, 0, 0, 1, 2, 9, torch.iinfo(dtype).max]
    for tokens in (9, 11):
        indices = torch.tensor(values, device="cuda", dtype=dtype).repeat(1, tokens, 1)
        indices = indices.transpose(1, 2).contiguous().transpose(1, 2)
        queries, bounds = _build_index_query_map(indices, 6, cu_q, cu_k)
        expected = [[] for _ in range(6)]
        intervals = zip(q_offsets, q_offsets[1:], k_offsets, k_offsets[1:]) if packed else [(0, tokens, 0, 6)]
        for qs, qe, ks, ke in intervals:
            for query in range(qs, qe):
                for index in values:
                    if 0 <= index < ke - ks:
                        expected[ks + index].append(query)
        queries, bounds = queries.cpu(), bounds.cpu()
        for key, selected in enumerate(expected):
            actual = queries[0, bounds[0, key] : bounds[0, key + 1]].sort().values.tolist()
            assert actual == selected


def test_packed_cute_native_varlen_replays_offsets_and_gradients(monkeypatch):
    """Packed calls must use native warpdrive document-relative entry point, including replay."""
    _device("cute")
    from attn_gym.sparse.gather_attn.impl import warpdrive_mla_fwd

    native = warpdrive_mla_fwd.sparse_mla_fwd
    called = False

    @wraps(native)
    def check_native(q_latent, kv_latent, kv_indices, *args, **kwargs):
        nonlocal called
        called = True
        assert q_latent.ndim == 3
        assert kv_indices.ndim == 2
        assert kwargs["cu_seqlens_q"] is not None
        assert kwargs["cu_seqlens_k"] is not None
        assert kwargs["q_rope"] is None and kwargs["k_rope"] is None
        return native(q_latent, kv_latent, kv_indices, *args, **kwargs)

    monkeypatch.setattr(warpdrive_mla_fwd, "sparse_mla_fwd", check_native)
    tensors, indices, cu_q, cu_k = _inputs("cuda", torch.bfloat16, head_dim=512, capacity=3)
    q, local, sparse, sink = tensors
    grad = torch.randn_like(q) * 0.2

    def run():
        output = gather_attn(
            q,
            local,
            sparse,
            indices,
            sink,
            sliding_window_size=7,
            cu_seqlens=cu_q,
            cu_seqlens_k=cu_k,
            kernel_options={"backend": "cute"},
        )
        return output, *torch.autograd.grad(output, tensors, grad)

    for _ in range(3):
        run()
    assert called
    graph = torch.cuda.CUDAGraph()
    previous_override = torch._C._override_stale_capture_stream()
    torch.autograd.graph.set_override_stale_capture_stream(True)
    try:
        with torch.cuda.graph(graph):
            actual = run()
    finally:
        torch.autograd.graph.set_override_stale_capture_stream(previous_override)
    for q_offsets, k_offsets in (
        ([0, 2, 3, 10, 10, 16, 17], [0, 0, 0, 1, 1, 2, 2]),
        ([0, 0, 0, 0, 0, 0, 0], [0, 0, 0, 0, 0, 0, 0]),
    ):
        cu_q.copy_(torch.tensor(q_offsets, device="cuda", dtype=torch.int32))
        cu_k.copy_(torch.tensor(k_offsets, device="cuda", dtype=torch.int32))
        graph.replay()
        expected = run()
        for result, reference in zip(actual, expected):
            torch.testing.assert_close(result, reference)


def test_packed_cute_query_batch_view_has_zero_copy_backward(monkeypatch):
    """Dropping the singleton batch must not allocate and copy a full query gradient."""
    _device("cute")
    from attn_gym.sparse.gather_attn.impl import warpdrive_mla_bwd

    native = warpdrive_mla_bwd.sparse_mla_bwd
    native_gradients = []

    @wraps(native)
    def capture_gradient(*args, **kwargs):
        result = native(*args, **kwargs)
        native_gradients.append(result[3])  # dQv in sequence-major layout.
        return result

    monkeypatch.setattr(warpdrive_mla_bwd, "sparse_mla_bwd", capture_gradient)
    tensors, indices, cu_q, cu_k = _inputs("cuda", torch.bfloat16, head_dim=512)
    query, local, sparse, sink = tensors
    output = gather_attn(
        query,
        local,
        sparse,
        indices,
        sink,
        sliding_window_size=7,
        cu_seqlens=cu_q,
        cu_seqlens_k=cu_k,
        kernel_options={"backend": "cute"},
    )
    (grad_query,) = torch.autograd.grad(output, query, torch.randn_like(output))
    native_gradient = native_gradients[0]
    torch.testing.assert_close(grad_query, native_gradient.transpose(0, 1).unsqueeze(0))
    assert grad_query.untyped_storage().data_ptr() == native_gradient.untyped_storage().data_ptr()


def test_packed_cute_inactive_tail_nan_does_not_poison_dsink_and_misaligned_slice():
    """Inactive packed capacity tail must not contaminate dSink; 1-elem-offset slices align safely."""
    _device("cute")
    cu = torch.tensor([0, 1], device="cuda", dtype=torch.int32)
    q = torch.zeros((1, 1, 2, 512), device="cuda", dtype=torch.bfloat16)
    loc = torch.ones((1, 1, 2, 512), device="cuda", dtype=torch.bfloat16)
    sp = torch.ones((1, 1, 2, 512), device="cuda", dtype=torch.bfloat16)
    idx = torch.zeros((1, 2, 1), device="cuda", dtype=torch.int32)
    sink = torch.zeros((1,), device="cuda", dtype=torch.float32, requires_grad=True)

    out1 = gather_attn(
        q, loc, sp, idx, sink, sliding_window_size=1, cu_seqlens=cu, cu_seqlens_k=cu, kernel_options={"backend": "cute"}
    )
    (ds1,) = torch.autograd.grad(out1[:, :, :1].sum(), sink)

    q_nan = q.clone()
    loc_nan = loc.clone()
    q_nan[:, :, 1] = float("nan")
    loc_nan[:, :, 1] = float("nan")
    sink2 = torch.zeros((1,), device="cuda", dtype=torch.float32, requires_grad=True)
    out2 = gather_attn(
        q_nan,
        loc_nan,
        sp,
        idx,
        sink2,
        sliding_window_size=1,
        cu_seqlens=cu,
        cu_seqlens_k=cu,
        kernel_options={"backend": "cute"},
    )
    (ds2,) = torch.autograd.grad(out2[:, :, :1].sum(), sink2)
    assert torch.isfinite(ds2).all()
    torch.testing.assert_close(ds1, ds2, atol=0, rtol=0)

    # 1-element storage offset contiguous BF16 slice (data_ptr % 16 == 2) with 2 distinct keys so dQ != 0.
    torch.manual_seed(0)
    buf = torch.randn(513, device="cuda", dtype=torch.bfloat16)
    q_off = buf[1:].view(1, 1, 1, 512).requires_grad_()
    assert q_off.is_contiguous() and q_off.data_ptr() % 16 == 2
    sp_off = torch.randn((1, 1, 2, 512), device="cuda", dtype=torch.bfloat16)
    idx2 = torch.tensor([[[0, 1]]], device="cuda", dtype=torch.int32)
    out_off = gather_attn(q_off, None, sp_off, idx2, sliding_window_size=0, kernel_options={"backend": "cute"})
    q_ref = q_off.detach().clone().requires_grad_()
    out_ref = gather_attn(q_ref, None, sp_off, idx2, sliding_window_size=0, impl="reference")
    torch.testing.assert_close(out_off, out_ref, rtol=3e-2, atol=2e-2)
    grad_out = torch.randn_like(out_off)
    (dq_off,) = torch.autograd.grad(out_off, q_off, grad_out)
    (dq_ref,) = torch.autograd.grad(out_ref, q_ref, grad_out)
    assert dq_ref.abs().max() > 0
    torch.testing.assert_close(dq_off, dq_ref, rtol=5e-2, atol=5e-2)

    # Contiguous tensor whose size-1 outer batch stride is 1 (fails TMA 16B outer-stride check unless cloned).
    q_base = torch.randn((1, 2, 3, 512), device="cuda", dtype=torch.bfloat16)
    q_bad_outer = q_base.as_strided((1, 2, 3, 512), (1, 1536, 512, 1))
    assert q_bad_outer.is_contiguous() and q_bad_outer.stride(0) == 1
    sp3 = torch.randn((1, 1, 4, 512), device="cuda", dtype=torch.bfloat16)
    idx3 = torch.tensor([[[0, 1], [1, 2], [2, 3]]], device="cuda", dtype=torch.int32)
    out_outer = gather_attn(q_bad_outer, None, sp3, idx3, sliding_window_size=0, kernel_options={"backend": "cute"})
    out_outer_ref = gather_attn(q_base, None, sp3, idx3, sliding_window_size=0, impl="reference")
    torch.testing.assert_close(out_outer, out_outer_ref, rtol=3e-2, atol=2e-2)
