"""Native warpdrive CuTe must remain the selected training backend inside a compiled gather_attn call."""

from collections import Counter
from functools import wraps

import pytest
import torch
from torch.utils._pytree import tree_map

from attn_gym.sparse.gather_attn import AuxRequest, gather_attn
from attn_gym.testing.gather_attn import (
    as_fp64,
    assert_numerics,
    latent,
    make_inputs,
    skip_unsupported,
    tensor_leaves,
)

pytestmark = pytest.mark.usefixtures("fresh_compile_cache")


@pytest.fixture
def cute_launches(monkeypatch):
    """Observe real warpdrive MLA launches, not just metadata that would qualify for that backend."""
    skip_unsupported("cute")
    from attn_gym.sparse.gather_attn.impl import warpdrive_mla_bwd, warpdrive_mla_fwd

    counts = Counter()
    for mod, name in (
        (warpdrive_mla_fwd, "sparse_mla_fwd"),
        (warpdrive_mla_bwd, "sparse_mla_bwd"),
    ):
        original = getattr(mod, name)

        def observe(fn, label):
            @wraps(fn)
            def call(*args, **kwargs):
                counts[label] += 1
                counts[(label, "capturing")] += int(torch.cuda.is_current_stream_capturing())
                return fn(*args, **kwargs)

            return call

        monkeypatch.setattr(mod, name, observe(original, name))
    return counts


@pytest.mark.parametrize(
    "rope_dim,packed,with_sink,window,recompute,backend",
    [
        pytest.param(64, True, False, 0, True, None, id="glm-auto"),
        pytest.param(64, False, True, 0, False, "cute", id="glm-batched-saved-p"),
        pytest.param(0, True, True, 4, True, None, id="dsv4-auto"),
        pytest.param(0, False, False, 4, False, "cute", id="dsv4-batched-saved-p"),
    ],
)
def test_compiled_training_uses_cute(cute_launches, rope_dim, packed, with_sink, window, recompute, backend):
    from torch._dynamo.testing import CompileCounterWithBackend

    counter = CompileCounterWithBackend("inductor")
    compiled = torch.compile(gather_attn, fullgraph=True, dynamic=True, backend=counter)
    for tokens in (33, 49):
        inputs = make_inputs(
            heads=64,
            latent_dim=512,
            rope_dim=rope_dim,
            seq_len=tokens,
            topk=16,
            with_docs=packed,
            with_sink=with_sink,
            batch=1 if packed else 2,
            local=window != 0,
        )
        options = {"bwd_recompute_p": recompute, "rescale_threshold": 0.0}
        if backend is not None:
            options["backend"] = backend
        kwargs = {"sliding_window_size": window, "scale": 0.0625}
        ref_inputs = as_fp64(inputs)
        expected, ref_aux = gather_attn(
            **ref_inputs.kwargs(), **kwargs, impl="reference", return_aux=AuxRequest(lse=True)
        )
        before = cute_launches.copy()
        actual, aux = compiled(**inputs.kwargs(), **kwargs, kernel_options=options, return_aux=AuxRequest(lse=True))
        grad = torch.randn_like(actual)
        leaves = inputs.differentiable()
        ref_leaves = ref_inputs.differentiable()
        actual_grads = torch.autograd.grad(actual, leaves, grad)
        expected_grads = torch.autograd.grad(expected, ref_leaves, grad.double())
        assert cute_launches["sparse_mla_fwd"] > before["sparse_mla_fwd"]
        assert cute_launches["sparse_mla_bwd"] > before["sparse_mla_bwd"]
        assert_numerics(actual, expected, "output")
        for i, (got, ref) in enumerate(zip(actual_grads, expected_grads, strict=True)):
            assert_numerics(got, ref, f"gradient {i}")
        assert not aux.lse.requires_grad
        torch.testing.assert_close(aux.lse.double(), ref_aux.lse, rtol=1e-5, atol=1e-5)
        if tokens == 33:
            # Some torch versions first emit an empty initialization graph. Neither it nor
            # the attention graph may recompile when token/document counts change.
            initial_frames = counter.frame_count
            assert initial_frames > 0
        else:
            assert counter.frame_count == initial_frames


@pytest.mark.parametrize("window", [0, 7])
def test_compiled_aliases_use_cute(cute_launches, window):
    """One KV pool and one offsets tensor may fill both roles, as model callers do."""
    inputs = make_inputs(heads=64, latent_dim=512, rope_dim=64, seq_len=33, topk=16, with_docs=True, with_sink=False)
    q, kv, indices, cu = inputs.query, inputs.sparse_kv, inputs.kv_indices, inputs.cu_seqlens

    def operation(q, kv, indices, cu):
        return gather_attn(
            q,
            kv,
            kv,
            indices,
            cu_seqlens=cu,
            cu_seqlens_k=cu,
            sliding_window_size=window,
            scale=0.0625,
        )

    ref_inputs = as_fp64(inputs)
    # Both candidate pools refer to the same values, but remain independent oracle leaves.
    with torch.no_grad():
        for local, sparse in zip(ref_inputs.local_kv, ref_inputs.sparse_kv, strict=True):
            local.copy_(sparse)
    expected = gather_attn(**ref_inputs.kwargs(), sliding_window_size=window, scale=0.0625, impl="reference")
    grad = torch.randn_like(latent(q))
    ref_grads = torch.autograd.grad(expected, ref_inputs.differentiable(), grad.double())
    expected_grads = (*ref_grads[:2], ref_grads[2] + ref_grads[4], ref_grads[3] + ref_grads[5])
    before = cute_launches.copy()
    actual = torch.compile(operation, fullgraph=True)(q, kv, indices, cu)
    actual_grads = torch.autograd.grad(actual, tensor_leaves((q, kv)), grad)
    assert cute_launches["sparse_mla_fwd"] > before["sparse_mla_fwd"]
    assert cute_launches["sparse_mla_bwd"] > before["sparse_mla_bwd"]
    assert_numerics(actual, expected, "aliased output")
    for i, (got, ref) in enumerate(zip(actual_grads, expected_grads, strict=True)):
        assert_numerics(got, ref, f"aliased gradient {i}")


@pytest.mark.parametrize(
    "rope_dim,packed,recompute,with_local",
    [
        (64, True, True, True),
        (64, True, True, False),
        (None, False, False, True),
        (0, False, False, True),
    ],
)
@pytest.mark.parametrize("permuted", [False, True], ids=["compact", "dense-permuted"])
def test_cute_operator_contracts(cute_launches, rope_dim, packed, recompute, with_local, permuted):
    """Check real/fake tape metadata, including bare inputs (None) and empty RoPE pairs (0)."""
    from attn_gym.sparse.gather_attn.impl.ops import _gather_attn_bwd_op, _gather_attn_fwd_op

    inputs = make_inputs(
        heads=64,
        latent_dim=512,
        rope_dim=0 if rope_dim is None else 64,
        seq_len=33,
        topk=16,
        with_docs=packed,
        with_sink=True,
        batch=1 if packed else 2,
        local=with_local,
    )

    def prepare(tensor):
        if tensor is None:
            return None
        tensor = tensor.detach()
        if permuted and tensor.ndim >= 2:
            tensor = tensor.transpose(-1, -2).contiguous().transpose(-1, -2)
        return tensor

    tensors = tree_map(prepare, inputs.kwargs())
    q, local, sparse = (tensors[name] for name in ("query", "local_kv", "sparse_kv"))
    indices, sink = tensors["kv_indices"], tensors["attention_sink"]
    cu, cuk = tensors["cu_seqlens"], tensors["cu_seqlens_k"]
    ropes = tuple(
        None if x is None or isinstance(x, torch.Tensor) else x.rope[..., :rope_dim] for x in (q, sparse, local)
    )
    q, local, sparse = (None if x is None else latent(x) for x in (q, local, sparse))
    window = 0 if rope_dim else 4
    args = (q, sparse, local, indices, sink, cu, cuk, window, True, 0.0625)
    for needs_backward in (False, True):
        torch.library.opcheck(
            _gather_attn_fwd_op,
            (*args, needs_backward, "cute", recompute, *ropes),
            {"autotune": True, "rescale_threshold": 0.0 if needs_backward else None},
        )
    out, lse, tape = _gather_attn_fwd_op(*args, True, "cute", recompute, *ropes, autotune=True)
    grad = torch.randn_like(out).transpose(-1, -2).contiguous().transpose(-1, -2)
    torch.library.opcheck(
        _gather_attn_bwd_op,
        (
            q,
            sparse,
            local,
            indices,
            tape,
            sink,
            cu,
            cuk,
            out,
            lse,
            grad,
            window,
            True,
            0.0625,
            "cute",
            recompute,
            *ropes,
        ),
        {"autotune": True},
    )


@torch.no_grad()
def test_cute_delayed_rescale_inference(cute_launches):
    """Fullgraph, fake metadata and changed-input replay exercise the gather4 inference launch."""
    from attn_gym.sparse.gather_attn.impl.ops import _gather_attn_fwd_op
    from attn_gym.sparse.gather_attn.impl.warpdrive_mla_fwd_gather4 import (
        GATHER4_AVAILABLE,
        compile_sparse_mla_fwd_gather4,
    )

    if not GATHER4_AVAILABLE:
        pytest.skip("gather4 requires CuTeDSL 4.8+")
    data = make_inputs(heads=65, rope_dim=0, topk=257, local=False)
    q, kv, idx, sink = data.query.detach(), data.sparse_kv.detach(), data.kv_indices, data.attention_sink.detach()
    args = (q, kv, None, idx, sink, data.cu_seqlens, data.cu_seqlens_k, 0, True, 0.0625, False, "cute")
    torch.library.opcheck(_gather_attn_fwd_op, args, {"autotune": False, "rescale_threshold": 8.0})

    def step(fn, threshold=8.0):
        out, aux = fn(
            **data.kwargs(),
            sliding_window_size=0,
            scale=0.0625,
            return_aux=AuxRequest(lse=True),
            kernel_options={"backend": "cute", "rescale_threshold": threshold},
        )
        return out, aux.lse

    compile_sparse_mla_fwd_gather4.cache_clear()
    compiled = torch.compile(gather_attn, fullgraph=True, dynamic=True)
    actual, lse = step(compiled, 6.0)
    actual_t8, lse_t8 = step(compiled, 8.0)
    actual_t0, lse_t0 = step(compiled, 0.0)
    assert compile_sparse_mla_fwd_gather4.cache_info().currsize == 1
    with pytest.raises((ValueError, torch._dynamo.exc.Unsupported), match="rescale_threshold"):
        step(compiled, float("inf"))
    ref, aux = gather_attn(
        **as_fp64(data).kwargs(), sliding_window_size=0, scale=0.0625, impl="reference", return_aux=AuxRequest(lse=True)
    )
    for label, got, got_lse in (("T=6", actual, lse), ("T=8", actual_t8, lse_t8), ("T=0", actual_t0, lse_t0)):
        assert_numerics(got, ref, f"gather4 inference {label}")
        torch.testing.assert_close(got_lse.double(), aux.lse, atol=1e-5, rtol=1e-5)
    graph = torch.cuda.CUDAGraph()
    with torch.cuda.graph(graph):
        captured = step(gather_attn)
    idx.fill_(0)
    expected = step(gather_attn)
    for t in captured:
        t.fill_(torch.nan)
    graph.replay()
    for got, want in zip(captured, expected, strict=True):
        torch.testing.assert_close(got, want, atol=0, rtol=0)


@pytest.mark.parametrize("recompute", [True, False], ids=["recompute-p", "save-p"])
def test_cute_cuda_graph_training_replay(cute_launches, recompute):
    """Replay must refresh saved tensor buffers from changed selections."""
    inputs = make_inputs(
        heads=64,
        latent_dim=512,
        rope_dim=64,
        seq_len=33,
        topk=16,
        with_docs=True,
        with_sink=True,
    )
    leaves = inputs.differentiable()
    grad = torch.randn_like(latent(inputs.query))

    def step():
        out = gather_attn(
            **inputs.kwargs(),
            sliding_window_size=0,
            scale=0.0625,
            kernel_options={"backend": "cute", "bwd_recompute_p": recompute},
        )
        return out, *torch.autograd.grad(out, leaves, grad)

    stream = torch.cuda.Stream()
    stream.wait_stream(torch.cuda.current_stream())
    with torch.cuda.stream(stream):
        for _ in range(2):
            step()
    torch.cuda.current_stream().wait_stream(stream)
    graph = torch.cuda.CUDAGraph()
    with torch.cuda.graph(graph, stream=stream):
        captured = step()
    torch.cuda.synchronize()
    with torch.no_grad():
        for tensor in tensor_leaves(inputs.query):
            tensor.mul_(0.7)
        for tensor in tensor_leaves(inputs.sparse_kv):
            tensor.add_(0.1)
        # Change selection membership while retaining valid document-local positions.
        inputs.kv_indices.fill_(0)
    expected = step()
    for tensor in captured:
        tensor.fill_(float("nan"))
    graph.replay()
    torch.cuda.synchronize()
    for got, ref in zip(captured, expected, strict=True):
        torch.testing.assert_close(got, ref)


def test_cute_failure_does_not_retry_triton(cute_launches, monkeypatch):
    from attn_gym.sparse.gather_attn.impl import warpdrive_mla_fwd
    from attn_gym.sparse.gather_attn.impl.triton import forward

    def failure(*args, **kwargs):
        raise RuntimeError("intentional CuTe launch failure")

    def unexpected(*args, **kwargs):
        raise AssertionError("CuTe failure retried Triton")

    monkeypatch.setattr(warpdrive_mla_fwd, "sparse_mla_fwd", failure)
    monkeypatch.setattr(forward, "_launch_forward", unexpected)
    inputs = make_inputs(
        heads=64,
        latent_dim=512,
        rope_dim=64,
        seq_len=33,
        topk=16,
        with_docs=True,
        with_sink=False,
    )
    with pytest.raises(RuntimeError, match="intentional CuTe launch failure"):
        torch.compile(gather_attn, fullgraph=True)(
            **inputs.kwargs(),
            sliding_window_size=0,
            scale=0.0625,
        )


@pytest.mark.parametrize("warn_only", [False, True], ids=["strict", "warn-only"])
def test_compiled_cute_determinism(cute_launches, warn_only):
    """Native warpdrive CuTe backward is bitwise deterministic under deterministic mode."""
    inputs = make_inputs(
        heads=64,
        latent_dim=512,
        rope_dim=64,
        seq_len=33,
        topk=16,
        with_docs=True,
        with_sink=False,
    )
    compiled = torch.compile(gather_attn, fullgraph=True)
    leaves = inputs.differentiable()
    grad = torch.randn_like(latent(inputs.query))
    enabled = torch.are_deterministic_algorithms_enabled()
    old_warn = torch.is_deterministic_algorithms_warn_only_enabled()
    try:
        torch.use_deterministic_algorithms(True, warn_only=warn_only)
        before = cute_launches.copy()
        out1 = compiled(
            **inputs.kwargs(),
            sliding_window_size=0,
            scale=0.0625,
            kernel_options={"backend": "cute"},
        )
        grads1 = torch.autograd.grad(out1, leaves, grad)
        out2 = compiled(
            **inputs.kwargs(),
            sliding_window_size=0,
            scale=0.0625,
            kernel_options={"backend": "cute"},
        )
        grads2 = torch.autograd.grad(out2, leaves, grad)
        assert cute_launches["sparse_mla_fwd"] >= before["sparse_mla_fwd"] + 2
        assert cute_launches["sparse_mla_bwd"] >= before["sparse_mla_bwd"] + 2
        assert torch.equal(out1, out2)
        for g1, g2 in zip(grads1, grads2, strict=True):
            assert torch.equal(g1, g2)
    finally:
        torch.use_deterministic_algorithms(enabled, warn_only=old_warn)


def test_reduce_overhead_captures_cute_forward_and_backward(cute_launches):
    """Successful compilation is insufficient: Inductor must capture both opaque launches."""
    inputs = make_inputs(
        heads=64,
        latent_dim=512,
        rope_dim=64,
        seq_len=33,
        topk=16,
        with_docs=True,
        with_sink=False,
    )
    q, kv, idx, cu = inputs.query, inputs.sparse_kv, inputs.kv_indices, inputs.cu_seqlens
    grad = torch.randn_like(latent(q))

    def operation(q, kv, idx, cu):
        return gather_attn(
            q,
            kv,
            kv,
            idx,
            cu_seqlens=cu,
            cu_seqlens_k=cu,
            sliding_window_size=0,
            scale=0.0625,
        )

    compiled = torch.compile(operation, fullgraph=True, mode="reduce-overhead")
    for _ in range(4):
        torch.compiler.cudagraph_mark_step_begin()
        out = compiled(q, kv, idx, cu)
        grads = torch.autograd.grad(out, tensor_leaves((q, kv)), grad)
        del out, grads
    for name in ("sparse_mla_fwd", "sparse_mla_bwd"):
        assert cute_launches[(name, "capturing")] > 0, f"{name} was never CUDA-graph captured"
    launches_before = cute_launches.copy()
    with torch.no_grad():
        for tensor in tensor_leaves(q):
            tensor.mul_(0.7)
        idx.fill_(0)
    torch.compiler.cudagraph_mark_step_begin()
    out = compiled(q, kv, idx, cu)
    grads = torch.autograd.grad(out, tensor_leaves((q, kv)), grad)
    # Replay launches GPU kernels without reentering the Python warpdrive launchers.
    assert cute_launches == launches_before
    expected = operation(q, kv, idx, cu)
    expected_grads = torch.autograd.grad(expected, tensor_leaves((q, kv)), grad)
    torch.testing.assert_close(out, expected)
    for got, ref in zip(grads, expected_grads, strict=True):
        torch.testing.assert_close(got, ref)


def test_build_gather_indices_no_recompilation_across_lengths(triton_compiles):
    """Clamping sliding_window_size to T must not trigger per-length Triton recompilations."""
    skip_unsupported("cute")
    from attn_gym.sparse.gather_attn.impl.indices import build_gather_indices

    triton_compiles.clear()
    for tokens in (33, 34, 35, 140):
        idx = torch.zeros((1, tokens, 16), device="cuda", dtype=torch.int32)
        window = min(512, tokens)
        out = build_gather_indices(idx, None, None, window, tokens, has_local=True)
        assert out.shape == (1, tokens, ((window + 16 + 127) // 128) * 128)
    assert triton_compiles["_build_gather_indices_kernel"] == 1


def test_compiled_deterministic_fixed_length_occurrence_int64_indices(cute_launches):
    """Public fixed-length B=1 Sk>=8192 deterministic training routes through occurrence backward with int64 indices."""
    skip_unsupported("cute")
    torch.manual_seed(11)
    B, Sq, Sk, H, Dv, Dr, K = 1, 8, 8192, 64, 512, 64, 128
    q_lat = torch.randn(B, H, Sq, Dv, device="cuda", dtype=torch.bfloat16, requires_grad=True)
    q_rope = torch.randn(B, H, Sq, Dr, device="cuda", dtype=torch.bfloat16, requires_grad=True)
    kv_lat = torch.randn(B, 1, Sk, Dv, device="cuda", dtype=torch.bfloat16, requires_grad=True)
    k_rope = torch.randn(B, 1, Sk, Dr, device="cuda", dtype=torch.bfloat16, requires_grad=True)
    # Include int64 OOB value 2**32 + 1 (must mask to OOB, NOT wrap to key 1!).
    idx = torch.randint(0, 64, (B, Sq, K), device="cuda", dtype=torch.int64)
    idx[0, 0, 0] = (1 << 32) + 1
    idx[0, 1, :16] = -1
    grad = torch.randn_like(q_lat)

    def fn(ql, qr, kvl, kr, indices):
        return gather_attn(
            (ql, qr),
            None,
            (kvl, kr),
            indices,
            sliding_window_size=0,
            scale=(Dv + Dr) ** -0.5,
            kernel_options={"backend": "cute"},
        )

    enabled = torch.are_deterministic_algorithms_enabled()
    old_warn = torch.is_deterministic_algorithms_warn_only_enabled()
    torch.use_deterministic_algorithms(True)
    try:
        compiled = torch.compile(fn, fullgraph=True)
        out1 = compiled(q_lat, q_rope, kv_lat, k_rope, idx)
        grads1 = torch.autograd.grad(out1, (q_lat, q_rope, kv_lat, k_rope), grad)
        out2 = compiled(q_lat, q_rope, kv_lat, k_rope, idx)
        grads2 = torch.autograd.grad(out2, (q_lat, q_rope, kv_lat, k_rope), grad)
        assert torch.equal(out1, out2)
        for g1, g2 in zip(grads1, grads2, strict=True):
            assert torch.equal(g1, g2)
        # Verify 2**32 + 1 matches explicit -1 masking identically.
        idx_masked = idx.clone()
        idx_masked[0, 0, 0] = -1
        out_ref = fn(q_lat, q_rope, kv_lat, k_rope, idx_masked)
        grads_ref = torch.autograd.grad(out_ref, (q_lat, q_rope, kv_lat, k_rope), grad)
        assert torch.equal(out1, out_ref)
        for g1, gr in zip(grads1, grads_ref, strict=True):
            assert torch.equal(g1, gr)
    finally:
        torch.use_deterministic_algorithms(enabled, warn_only=old_warn)


def test_compiled_training_with_auto_ds_chunking(monkeypatch, cute_launches):
    """Fullgraph dynamic torch.compile training matches eager when dS auto-chunking splits backward."""
    import importlib

    bwd_mod = importlib.import_module("attn_gym.sparse.gather_attn.impl.warpdrive_mla_bwd")
    monkeypatch.setattr(bwd_mod, "DEFAULT_DS_BUDGET_BYTES", 8 * 64 * 128 * 2)
    seen_ds: list[tuple[int, ...]] = []
    orig_compile_main = bwd_mod.compile_main_bwd

    def _spy(op):
        fn = orig_compile_main(op)

        def _w(*args, **kwargs):
            seen_ds.append(tuple(args[5].shape))
            return fn(*args, **kwargs)

        return _w

    monkeypatch.setattr(bwd_mod, "compile_main_bwd", _spy)

    def run(fn, tensors):
        out = fn(
            **tensors.kwargs(),
            sliding_window_size=0,
            scale=0.0625,
            kernel_options={"backend": "cute", "bwd_recompute_p": True},
        )
        grad_out = torch.randn_like(out)
        out.backward(grad_out)
        leaves = [
            tensors.query.latent,
            tensors.query.rope,
            tensors.sparse_kv.latent,
            tensors.sparse_kv.rope,
            tensors.attention_sink,
        ]
        return out, [t.grad for t in leaves]

    enabled = torch.are_deterministic_algorithms_enabled()
    old_warn = torch.is_deterministic_algorithms_warn_only_enabled()
    # Deterministic mode eliminates non-deterministic FP32 atomicAdd rounding flips across
    # BF16 midpoints (1 BF16 ULP at |x| ~ 9.5 is 0.0625), testing exact compile/eager parity.
    torch.use_deterministic_algorithms(True)
    try:
        torch.manual_seed(123)
        eager_data = make_inputs(batch=2, seq_len=24, heads=64, rope_dim=64, topk=128, with_docs=False, local=False)
        eager_out, eager_grads = run(gather_attn, eager_data)

        seen_ds.clear()
        torch.manual_seed(123)
        compiled_data = make_inputs(batch=2, seq_len=24, heads=64, rope_dim=64, topk=128, with_docs=False, local=False)
        compiled = torch.compile(gather_attn, fullgraph=True, dynamic=True)
        comp_out, comp_grads = run(compiled, compiled_data)

        assert seen_ds == [(1, 8, 64, 128)] * 6
        assert cute_launches["sparse_mla_fwd"] >= 2
        assert cute_launches["sparse_mla_bwd"] >= 2
        assert torch.equal(comp_out, eager_out)
        for cg, eg in zip(comp_grads, eager_grads, strict=True):
            assert torch.equal(cg, eg)
    finally:
        torch.use_deterministic_algorithms(enabled, warn_only=old_warn)

    # Also verify default (non-deterministic) compiled chunked training: forward, dQ, and dSink
    # are bitwise identical, while BF16 atomicAdd gradients (dKV latent/RoPE) can differ by 1 BF16
    # ULP (up to 2^-7 = 7.8125e-3 relative at binary decade boundaries; observed rel RMS ~7e-5).
    torch.use_deterministic_algorithms(False)
    try:
        torch.manual_seed(123)
        eager_nd = make_inputs(batch=2, seq_len=24, heads=64, rope_dim=64, topk=128, with_docs=False, local=False)
        eager_nd_out, eager_nd_grads = run(gather_attn, eager_nd)

        seen_ds.clear()
        torch.manual_seed(123)
        comp_nd = make_inputs(batch=2, seq_len=24, heads=64, rope_dim=64, topk=128, with_docs=False, local=False)
        compiled_nd = torch.compile(gather_attn, fullgraph=True, dynamic=True)
        comp_nd_out, comp_nd_grads = run(compiled_nd, comp_nd)

        assert seen_ds == [(1, 8, 64, 128)] * 6
        assert torch.equal(comp_nd_out, eager_nd_out)
        for idx, (cg, eg) in enumerate(zip(comp_nd_grads, eager_nd_grads, strict=True)):
            if idx in (0, 1, 4):  # q_latent, q_rope, attention_sink
                assert torch.equal(cg, eg)
            else:  # sparse_kv latent/rope (BF16 casts of FP32 atomicAdd sums)
                torch.testing.assert_close(cg.float(), eg.float(), atol=1e-4, rtol=1e-2)
                diff = cg.float() - eg.float()
                rel_rms = diff.pow(2).mean().sqrt().item() / max(eg.float().pow(2).mean().sqrt().item(), 1e-12)
                assert rel_rms <= 1e-3, f"non-det dKV rel_rms={rel_rms:.3e} > 1e-3"
    finally:
        torch.use_deterministic_algorithms(enabled, warn_only=old_warn)
