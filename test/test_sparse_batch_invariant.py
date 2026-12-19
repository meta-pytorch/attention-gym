"""Exact per-sequence sparse forwards, including training/paged numerical parity."""

import pytest
import torch

from attn_gym.sparse import (
    AuxRequest,
    PagedKV,
    gather_attn,
    paged_sparse_decode,
)
from attn_gym.testing import cumulative_sequence_offsets
from attn_gym.testing.gather_attn import make_gather_attn_test_inputs, make_inputs
from attn_gym.testing.kda import relative_rms_error
from attn_gym.testing.paged_decode import make_paged_sparse_decode_inputs, paged_decode_op_args

OPTIONS = {"batch_invariant": True}
CUDA = torch.cuda.is_available() and torch.cuda.get_device_capability()[0] >= 8
gpu = pytest.mark.skipif(not CUDA, reason="NVIDIA SM80+ required")
blackwell = pytest.mark.skipif(
    not CUDA or torch.cuda.get_device_capability()[0] != 10, reason="grouped gather needs SM100"
)


@gpu
@pytest.mark.parametrize("dtype", [torch.float16, torch.bfloat16])
@pytest.mark.parametrize("separate", [False, True])
def test_paged_batch_bits_and_reference(dtype, separate, no_benchmarking):
    inputs = make_paged_sparse_decode_inputs(
        [3003],
        [1],
        dtype=dtype,
        compress_ratio=4 if separate else 1,
        window_size=17 if separate else 0,
        topk_length=False,
        attention_sink=True,
    )
    expected, expected_aux = paged_sparse_decode(**inputs, kernel_options=OPTIONS, return_aux=AuxRequest(lse=True))
    assert torch.equal(paged_sparse_decode(**inputs, kernel_options=OPTIONS), expected)
    ref = paged_sparse_decode(**inputs, impl="reference")
    torch.testing.assert_close(expected, ref, atol=2e-3, rtol=2e-2)
    assert relative_rms_error(expected, ref) < 0.01
    for batch in (2, 16, 17, 64):
        kwargs = dict(inputs)
        for name in ("query", "indices"):
            kwargs[name] = inputs[name].repeat(batch, *([1] * (inputs[name].ndim - 1)))
        kwargs["cu_seqlens_q"] = cumulative_sequence_offsets([1] * batch, device="cuda")
        kwargs["seqused_k"] = inputs["seqused_k"].repeat(batch)
        for name in ("kv", "window_kv"):
            source = inputs[name]
            if source is not None:
                kwargs[name] = PagedKV(source.key_cache, source.value_cache, source.block_table.repeat(batch, 1))
        actual, aux = paged_sparse_decode(**kwargs, kernel_options=OPTIONS, return_aux=AuxRequest(lse=True))
        assert torch.equal(actual, expected.expand_as(actual))
        assert torch.equal(aux.lse, expected_aux.lse.expand_as(aux.lse))


@gpu
@pytest.mark.skipif(torch.cuda.device_count() < 2, reason="requires two CUDA devices")
def test_paged_uses_query_device():
    current = torch.cuda.current_device()
    other = (current + 1) % torch.cuda.device_count()
    # Initialize the ambient GPU's CUDA context as well as the input GPU's.
    torch.zeros(1, device=current)
    with torch.cuda.device(other):
        inputs = make_paged_sparse_decode_inputs([11], [2], head_dim=32, topk=2)
        expected = paged_sparse_decode(**inputs, kernel_options=OPTIONS)
        stream = torch.cuda.Stream()
        stream.wait_stream(torch.cuda.current_stream())
        graph = torch.cuda.CUDAGraph()
        with torch.cuda.graph(graph, stream=stream), torch.cuda.device(current):
            actual = paged_sparse_decode(**inputs, kernel_options=OPTIONS)
            assert torch.cuda.current_device() == current
        # A peer-capable GPU may legally read the tensors but miss this graph's stream.
        actual.fill_(float("nan"))
        graph.replay()
        assert torch.equal(actual, expected)
    assert torch.cuda.current_device() == current


@gpu
def test_paged_query_chunking_bits():
    inputs = make_paged_sparse_decode_inputs([71], [3], head_dim=32, topk=7)
    expected, ea = paged_sparse_decode(**inputs, kernel_options=OPTIONS, return_aux=AuxRequest(lse=True))
    for row in range(3):
        single = {
            **inputs,
            **{name: inputs[name][row : row + 1] for name in ("query", "indices", "topk_length")},
            "cu_seqlens_q": cumulative_sequence_offsets([1], device="cuda"),
            "seqused_k": inputs["seqused_k"] - (2 - row),
        }
        actual, aa = paged_sparse_decode(**single, kernel_options=OPTIONS, return_aux=AuxRequest(lse=True))
        assert torch.equal(actual, expected[row : row + 1])
        assert torch.equal(aa.lse, ea.lse[row : row + 1])


@gpu
@pytest.mark.parametrize("window", [0, 11])
@pytest.mark.parametrize("grouped", [False, pytest.param(True, marks=blackwell)])
def test_gather_packing_padding_and_strides(window, grouped, no_benchmarking):
    inputs = make_gather_attn_test_inputs(
        batch=1,
        heads=34,
        kv_heads=2 if grouped else 1,
        head_dim=256,
        tokens=37,
        sparse_tokens=37,
        topk=39,
        separate_values=grouped,
        dtype=torch.bfloat16,
        device="cuda",
    )
    indices = torch.arange(39, device="cuda")[None].expand(37, -1).clone()
    indices[indices > torch.arange(37, device="cuda")[:, None]] = -1
    inputs["kv_indices"] = indices[None]
    expected, ea = gather_attn(
        **inputs,
        sliding_window_size=window,
        kernel_options=OPTIONS,
        return_aux=AuxRequest(lse=True),
    )
    ref, ra = gather_attn(
        **inputs,
        sliding_window_size=window,
        impl="reference",
        return_aux=AuxRequest(lse=True),
    )
    torch.testing.assert_close(expected, ref, atol=2e-2, rtol=2e-2)
    torch.testing.assert_close(ea.lse, ra.lse, atol=2e-5, rtol=2e-5)
    for prefix in (1, 3, 16):
        padded = {}
        for name, tensor in inputs.items():
            if tensor is None or tensor.ndim != 4:
                padded[name] = tensor
            else:
                extended = torch.cat((torch.zeros_like(tensor[:, :, :prefix]), tensor), 2)
                padded[name] = extended.transpose(1, 2).contiguous().transpose(1, 2)
        padded["kv_indices"] = torch.cat(
            (
                torch.full((prefix, 39), -1, device="cuda", dtype=indices.dtype),
                torch.where(indices >= 0, indices + prefix, -1),
            )
        )[None]
        # Global indices reproduce TorchTitan's QSA call. A local window needs document bounds.
        if window:
            padded["kv_indices"][:, prefix:] = indices
            offsets = cumulative_sequence_offsets([prefix, 37], device="cuda")
            padded.update(cu_seqlens=offsets, cu_seqlens_k=offsets)
        actual, aa = gather_attn(
            **padded,
            sliding_window_size=window,
            kernel_options=OPTIONS,
            return_aux=AuxRequest(lse=True),
        )
        assert torch.equal(actual[:, :, prefix:], expected)
        assert torch.equal(aa.lse[:, :, prefix:], ea.lse)


def _shared_kv_forward(op, query, kv, indices, sink=None, *, index_block_size=1):
    """Run one query over shared K/V rows through either public API."""
    kwargs = {
        "scale": 1.0,
        "attention_sink": sink,
        "kernel_options": OPTIONS,
        "return_aux": AuxRequest(lse=True),
    }
    if op is gather_attn:
        out, aux = gather_attn(
            query[None, :, None],
            None,
            kv[None, None],
            indices[None, None],
            sliding_window_size=0,
            **kwargs,
        )
        return out[0, :, 0], aux.lse[0, :, 0]

    cache = kv[None, :, None]
    table = indices.new_zeros((1, 1))
    out, aux = paged_sparse_decode(
        query[None],
        PagedKV(cache, cache, table),
        indices[None],
        indices.new_tensor([0, 1]),
        indices.new_tensor([len(kv)]),
        index_block_size=index_block_size,
        **kwargs,
    )
    return out[0], aux.lse[0]


@gpu
@pytest.mark.parametrize("op", [gather_attn, paged_sparse_decode])
def test_within_tile_fp16_weighted_values(op):
    query = torch.zeros(1, 16, device="cuda", dtype=torch.float16)
    query[0, 0] = 1
    kv = query.new_zeros(2, 16)
    kv[0, 1] = 64256  # The FP64 result is near the center of an FP16 rounding interval.
    kv[1, 0] = 20
    indices = torch.arange(2, device="cuda", dtype=torch.int32)
    out, lse = _shared_kv_forward(op, query, kv, indices)
    logits = query.double() @ kv.double().T
    # P[0,0] rounds to zero in FP16, but its product with V is normal in FP16.
    expected = logits.softmax(-1) @ kv.double()
    torch.testing.assert_close(out, expected.half(), atol=0, rtol=0)
    torch.testing.assert_close(lse, logits.logsumexp(-1).float(), atol=0, rtol=0)


@gpu
@pytest.mark.parametrize("op", [gather_attn, paged_sparse_decode])
def test_nonempty_row_with_infinite_sink(op):
    query = torch.zeros(2, 16, device="cuda", dtype=torch.float16)
    kv = torch.ones_like(query[:1])
    sink = torch.tensor([float("inf"), -0.0], device="cuda")
    out, lse = _shared_kv_forward(op, query, kv, query.new_zeros(1, dtype=torch.int32), sink)
    # The infinite sink takes all the mass. The other head splits it equally with the key.
    torch.testing.assert_close(out[0], torch.zeros_like(kv[0]), atol=0, rtol=0)
    torch.testing.assert_close(out[1], kv[0] * 0.5, atol=0, rtol=0)
    torch.testing.assert_close(lse, torch.logaddexp(torch.zeros_like(sink), sink))


@gpu
@pytest.mark.parametrize("op", [gather_attn, paged_sparse_decode])
def test_empty_row_keeps_sink_bits(op):
    sink = torch.tensor([-0.0, float("inf"), -float("inf"), -4.25], device="cuda")
    query = torch.ones(len(sink), 16, device="cuda", dtype=torch.float16)
    kv = torch.full_like(query[:1], float("nan"))
    for width in (0, 3):
        indices = torch.full((width,), -1, device="cuda", dtype=torch.int32)
        out, lse = _shared_kv_forward(op, query, kv, indices, sink)
        assert torch.count_nonzero(out) == 0
        torch.testing.assert_close(lse.view(torch.int32), sink.view(torch.int32), atol=0, rtol=0)


@gpu
def test_dominant_sink_preserves_fp16_value():
    inputs = make_paged_sparse_decode_inputs(
        [1], [1], heads=1, kv_heads=1, head_dim=16, index_block_size=1, topk=1, dtype=torch.float16
    )
    query = inputs["query"].zero_()[0]
    inputs["kv"].key_cache.fill_(65504)
    inputs["kv"].value_cache.fill_(65504)
    sink = inputs["attention_sink"] = torch.tensor([20.0], device="cuda")
    # The FP16 probability rounds to zero, but its product with the value is representable.
    expected = (65504 * torch.sigmoid(-sink.double())).half().expand_as(query)
    gather, gather_lse = _shared_kv_forward(
        gather_attn, query, torch.full_like(query, 65504), inputs["indices"][0], sink
    )
    paged, aux = paged_sparse_decode(**inputs, kernel_options=OPTIONS, return_aux=AuxRequest(lse=True))
    assert torch.equal(gather, expected)
    assert torch.equal(paged[0], expected)
    assert torch.equal(gather_lse, aux.lse[0])


@gpu
def test_gather_matches_paged_across_selection_window_boundary():
    query = torch.zeros(1, 16, device="cuda", dtype=torch.bfloat16)
    query[0, 0] = 1
    kv = query.new_zeros(5, 16)
    kv[-1, 0] = 1  # Only the window key raises the maximum logit.
    kv[:4, 1] = 1
    kv[-1, 1] = -1.46875  # Cancels 4 * bf16(exp(-1)), but not 4 * exp(-1).
    indices = torch.arange(5, device="cuda", dtype=torch.int32)
    gather, gather_lse = _shared_kv_forward(gather_attn, query, kv, indices)
    paged, paged_lse = _shared_kv_forward(paged_sparse_decode, query, kv, indices[:1], index_block_size=4)
    torch.testing.assert_close(paged, gather, atol=0, rtol=0)
    torch.testing.assert_close(paged_lse, gather_lse, atol=0, rtol=0)


@gpu
@pytest.mark.parametrize("tail", [0, 1, 3])
@pytest.mark.parametrize("grouped", [False, pytest.param(True, marks=blackwell)])
def test_gather_matches_paged_bits(tail, grouped):
    length = 3000 + tail
    inputs = make_paged_sparse_decode_inputs(
        [length],
        [1],
        kv_heads=2 if grouped else 1,
        latent_values=not grouped,
        attention_sink=True,
        topk_length=False,
    )
    kv = inputs["kv"]
    positions = torch.arange(length, device="cuda")
    pages = kv.block_table[0, positions // kv.key_cache.shape[1]].long()
    key = kv.key_cache[pages, positions % kv.key_cache.shape[1]]
    value = kv.value_cache[pages, positions % kv.value_cache.shape[1]]
    blocks = inputs["indices"][0]
    blocks = blocks[blocks >= 0]
    selected = (blocks[:, None] * 4 + torch.arange(4, device="cuda")).flatten()
    selected = torch.cat((selected, torch.arange(length // 4 * 4, length, device="cuda")))
    actual, aa = gather_attn(
        inputs["query"].transpose(0, 1)[None],
        None,
        key.transpose(0, 1)[None],
        selected[None, None],
        inputs["attention_sink"],
        sliding_window_size=0,
        sparse_v=value.transpose(0, 1)[None] if grouped else None,
        kernel_options=OPTIONS,
        return_aux=AuxRequest(lse=True),
    )
    expected, ea = paged_sparse_decode(**inputs, kernel_options=OPTIONS, return_aux=AuxRequest(lse=True))
    assert torch.equal(actual[0, :, 0], expected[0])
    assert torch.equal(aa.lse[0, :, 0], ea.lse[0])


@blackwell
@pytest.mark.parametrize("batch_invariant", [False, True])
def test_gather_backward_and_fullgraph(batch_invariant, no_benchmarking):
    inputs = make_gather_attn_test_inputs(
        batch=1,
        heads=6,
        kv_heads=2,
        head_dim=32,
        tokens=17,
        sparse_tokens=11,
        topk=7,
        separate_values=True,
        dtype=torch.bfloat16,
        device="cuda",
    )
    inputs.pop("attention_sink", None)
    leaves = [x.requires_grad_() for x in inputs.values() if x is not None and x.is_floating_point()]
    options = {"batch_invariant": batch_invariant, "autotune": False}
    actual = torch.compile(gather_attn, fullgraph=True)(**inputs, sliding_window_size=3, kernel_options=options)
    expected = gather_attn(**inputs, sliding_window_size=3, impl="reference", kernel_options=options)
    torch.testing.assert_close(actual, expected, rtol=0.03, atol=0.01)
    grad = torch.randn_like(actual)
    expected_grads = torch.autograd.grad(expected, leaves, grad)
    if batch_invariant:
        with pytest.raises(RuntimeError, match="gather_attn backward.*batch_invariant"):
            torch.autograd.grad(actual, leaves, grad)
        return
    actual_grads = torch.autograd.grad(actual, leaves, grad)
    for a, e in zip(actual_grads, expected_grads):
        torch.testing.assert_close(a, e, rtol=0.06, atol=0.06)
        assert (a.float() - e.float()).norm() / e.float().norm().clamp_min(1e-6) < 0.03


@gpu
@pytest.mark.parametrize("permuted", [False, True])
def test_gather_operator_contract(permuted, no_benchmarking):
    from attn_gym.sparse.gather_attn.impl.ops import _gather_attn_bwd_op, _gather_attn_fwd_op

    inputs = make_gather_attn_test_inputs(
        heads=2,
        kv_heads=1,
        head_dim=32,
        tokens=5,
        sparse_tokens=7,
        topk=3,
        separate_values=False,
        dtype=torch.bfloat16,
        device="cuda",
    )
    if permuted:
        inputs = {
            name: x.transpose(0, -1).contiguous().transpose(0, -1) if x.ndim > 1 else x for name, x in inputs.items()
        }
    args = (
        inputs["query"],
        inputs["sparse_kv"],
        inputs["local_kv"],
        inputs["kv_indices"],
        inputs["attention_sink"],
        None,
        None,
        3,
        True,
        32**-0.5,
    )
    torch.library.opcheck(_gather_attn_fwd_op, (*args, False, "triton"), {**OPTIONS, "autotune": True})
    out, lse, state = _gather_attn_fwd_op(*args, True, "triton", autotune=False)
    torch.library.opcheck(
        _gather_attn_bwd_op,
        (*args[:4], state, *args[4:7], out, lse, torch.randn_like(out), *args[7:], "triton"),
        {"autotune": False},
    )


@gpu
@pytest.mark.parametrize("head_dim", [24, 32])
def test_gather_tokens_and_topk_reuse_batch_invariant_kernels(head_dim, triton_compiles):
    for tokens, topk in ((1, 1), (16, 16), (17, 17)):
        inputs = make_gather_attn_test_inputs(
            heads=4,
            kv_heads=1,
            head_dim=head_dim,
            tokens=tokens,
            sparse_tokens=tokens,
            topk=topk,
            separate_values=False,
            dtype=torch.bfloat16,
        )
        gather_attn(**inputs, sliding_window_size=3, kernel_options=OPTIONS)
    # Cross the stride specialization classes for operands (head_dim=24), LSE, and indices.
    assert triton_compiles["_attention"] == 1
    assert triton_compiles["_resolve_selected_rows"] == 1


@gpu
def test_paged_compile_graph_and_kernel_reuse(triton_compiles):
    fn = torch.compile(paged_sparse_decode, fullgraph=True, dynamic=True)
    # The builder adds a spare page, so the block-table row stride also crosses 16.
    for batch, length in ((1, 71), (16, 15 * 64), (17, 16 * 64)):
        inputs = make_paged_sparse_decode_inputs([length] * batch, [1] * batch, topk=7)
        actual = fn(**inputs, kernel_options=OPTIONS)
        expected = paged_sparse_decode(**inputs, kernel_options=OPTIONS)
        assert torch.equal(actual, expected)
    # At most one kernel per address width, independent of singleton/divisibility classes.
    assert triton_compiles["_attention"] == 1
    assert triton_compiles["_paged_rows"] == 1
    stream = torch.cuda.Stream()
    stream.wait_stream(torch.cuda.current_stream())
    with torch.cuda.stream(stream):
        paged_sparse_decode(**inputs, kernel_options=OPTIONS)
    torch.cuda.current_stream().wait_stream(stream)
    graph = torch.cuda.CUDAGraph()
    with torch.cuda.graph(graph):
        output = paged_sparse_decode(**inputs, kernel_options=OPTIONS)
    inputs["seqused_k"].sub_(3)
    inputs["kv"].block_table.copy_(inputs["kv"].block_table.flip(0))
    graph.replay()
    assert torch.equal(output, paged_sparse_decode(**inputs, kernel_options=OPTIONS))


@gpu
@pytest.mark.parametrize("permuted", [False, True])
def test_paged_opcheck_and_wide_equivalence(permuted, monkeypatch):
    from attn_gym._backends.triton import utils
    from attn_gym.sparse.paged_decode.ops import decode_with_lse_op

    inputs = make_paged_sparse_decode_inputs([37, 25], [3, 1], head_dim=32, topk=7)
    expected, ea = paged_sparse_decode(**inputs, kernel_options=OPTIONS, return_aux=AuxRequest(lse=True))
    kv = inputs["kv"]
    if permuted:
        kv = PagedKV(
            kv.key_cache.movedim(1, 0).contiguous().movedim(0, 1),
            kv.value_cache.movedim(1, 0).contiguous().movedim(0, 1),
            kv.block_table.T.contiguous().T,
        )
        inputs["kv"] = kv
    torch.library.opcheck(decode_with_lse_op, paged_decode_op_args(inputs), OPTIONS)
    # The raw operator handles arbitrary table strides; the public API requires unit inner stride.
    inputs["kv"] = PagedKV(kv.key_cache, kv.value_cache, kv.block_table.contiguous())
    monkeypatch.setattr(utils, "force_int64_offsets", True)
    actual, aa = paged_sparse_decode(**inputs, kernel_options=OPTIONS, return_aux=AuxRequest(lse=True))
    assert torch.equal(actual, expected)
    assert torch.equal(aa.lse, ea.lse)


@gpu
@pytest.mark.parametrize("sink", [False, True])
def test_empty_duplicate_and_padded_selections(sink):
    inputs = make_paged_sparse_decode_inputs(
        [100, 0], [1, 2], heads=6, kv_heads=2, head_dim=32, topk=3, attention_sink=sink
    )
    inputs["indices"][0] = torch.tensor([0, 0, -1], device="cuda", dtype=torch.int32)
    inputs["topk_length"] = None
    expected, ea = paged_sparse_decode(**inputs, kernel_options=OPTIONS, return_aux=AuxRequest(lse=True))
    ref, ra = paged_sparse_decode(**inputs, impl="reference", return_aux=AuxRequest(lse=True))
    torch.testing.assert_close(expected, ref, atol=2e-3, rtol=2e-2)
    torch.testing.assert_close(ea.lse, ra.lse, atol=2e-5, rtol=2e-5)
    inputs["indices"] = torch.nn.functional.pad(inputs["indices"], (5, 73), value=-1)
    actual, aa = paged_sparse_decode(**inputs, kernel_options=OPTIONS, return_aux=AuxRequest(lse=True))
    assert torch.equal(actual, expected)
    assert torch.equal(aa.lse, ea.lse)
    inputs["indices"] = inputs["indices"][:, :0]
    actual, aa = paged_sparse_decode(**inputs, kernel_options=OPTIONS, return_aux=AuxRequest(lse=True))
    assert torch.count_nonzero(actual) == 0
    if sink:
        assert torch.equal(aa.lse, inputs["attention_sink"].expand_as(aa.lse))
    else:
        assert torch.isneginf(aa.lse).all()


@gpu
@pytest.mark.parametrize("window", [0, 7])
def test_gather_rope_and_selection_padding(window, no_benchmarking):
    inputs = make_inputs(heads=17, latent_dim=96, rope_dim=32, seq_len=19, topk=9, local=bool(window)).kwargs()
    kwargs = {"sliding_window_size": window, "scale": 0.0625, "return_aux": AuxRequest(lse=True)}
    expected, ea = gather_attn(**inputs, **kwargs, kernel_options=OPTIONS)
    ref, ra = gather_attn(**inputs, **kwargs, impl="reference")
    torch.testing.assert_close(expected, ref, atol=2e-2, rtol=2e-2)
    torch.testing.assert_close(ea.lse, ra.lse, atol=2e-5, rtol=2e-5)
    inputs["kv_indices"] = torch.nn.functional.pad(inputs["kv_indices"], (3, 61), value=-1)
    actual, aa = gather_attn(**inputs, **kwargs, kernel_options=OPTIONS)
    assert torch.equal(actual, expected)
    assert torch.equal(aa.lse, ea.lse)


@gpu
@pytest.mark.parametrize("dim", [256, 512])
@pytest.mark.parametrize("small_head_tile", [False, True])
def test_large_fp32_gather(dim, small_head_tile, monkeypatch):
    if small_head_tile:
        from attn_gym.sparse import _batch_invariant

        monkeypatch.setattr(_batch_invariant, "_head_tile", lambda *args: 4)
    inputs = make_gather_attn_test_inputs(
        heads=7,
        kv_heads=1,
        head_dim=dim,
        tokens=3,
        sparse_tokens=3,
        topk=2,
        separate_values=False,
        dtype=torch.float32,
        device="cuda",
    )
    actual = gather_attn(**inputs, sliding_window_size=0, kernel_options=OPTIONS)
    expected = gather_attn(**inputs, sliding_window_size=0, impl="reference")
    torch.testing.assert_close(actual, expected, atol=2e-5, rtol=2e-5)
    assert relative_rms_error(actual, expected) <= 2e-5


@gpu
def test_gather_split_boundaries_aliasing_and_alignment_bits(no_benchmarking):
    # Cover 0 sparse (pure window), exact BN=64 (no straddle), and 67 (pure sparse + straddle + pure window).
    inputs = make_gather_attn_test_inputs(
        batch=1,
        heads=16,
        kv_heads=1,
        head_dim=128,
        tokens=150,
        sparse_tokens=150,
        topk=70,
        separate_values=False,
        dtype=torch.bfloat16,
        device="cuda",
    )
    indices = torch.full((1, 150, 70), -1, device="cuda", dtype=torch.int32)
    for row, count in ((140, 0), (141, 64), (142, 67), (143, 70)):
        indices[0, row, :count] = torch.arange(count, device="cuda", dtype=torch.int32)
    inputs["kv_indices"] = indices
    inputs["local_kv"] = inputs["sparse_kv"]
    kwargs = {"sliding_window_size": 75, "kernel_options": OPTIONS, "return_aux": AuxRequest(lse=True)}
    same_out, same_aux = gather_attn(**inputs, **kwargs)
    ref_out, ref_aux = gather_attn(**inputs, sliding_window_size=75, impl="reference", return_aux=AuxRequest(lse=True))
    torch.testing.assert_close(same_out, ref_out, atol=2e-2, rtol=2e-2)
    torch.testing.assert_close(same_aux.lse, ref_aux.lse, atol=2e-5, rtol=2e-5)

    # Distinct local pool triggers the 3-phase split path; bits must match the single-pool path.
    split_inputs = {**inputs, "local_kv": inputs["sparse_kv"].clone()}
    split_out, split_aux = gather_attn(**split_inputs, **kwargs)
    assert torch.equal(split_out, same_out)
    assert torch.equal(split_aux.lse, same_aux.lse)

    # Unaligned base pointer (with 16B-aligned strides) and non-unit inner stride must stay bit-exact.
    # Shift a flat buffer by one element so strides stay divisible by elem_align while data_ptr % 16 != 0.
    def unalign(tensor):
        if tensor is None or tensor.ndim != 4:
            return tensor
        buf = torch.empty(tensor.numel() + 1, dtype=tensor.dtype, device=tensor.device)
        view = buf[1:].view(tensor.shape)
        view.copy_(tensor)
        return view

    unaligned = {name: unalign(tensor) for name, tensor in split_inputs.items()}
    assert unaligned["sparse_kv"].data_ptr() % 16 != 0
    assert all(s % 8 == 0 for s in unaligned["sparse_kv"].stride()[:-1])
    unaligned_out, unaligned_aux = gather_attn(**unaligned, **kwargs)
    assert torch.equal(unaligned_out, same_out)
    assert torch.equal(unaligned_aux.lse, same_aux.lse)

    nonunit = {
        name: tensor.transpose(-2, -1).contiguous().transpose(-2, -1)
        if tensor is not None and tensor.ndim == 4
        else tensor
        for name, tensor in split_inputs.items()
    }
    assert nonunit["sparse_kv"].stride(-1) != 1
    nonunit_out, nonunit_aux = gather_attn(**nonunit, **kwargs)
    assert torch.equal(nonunit_out, same_out)
    assert torch.equal(nonunit_aux.lse, same_aux.lse)


@gpu
def test_gather_unused_local_kv_reuses_compile(triton_compiles):
    inputs = make_gather_attn_test_inputs(
        batch=1,
        heads=16,
        kv_heads=1,
        head_dim=64,
        tokens=19,
        sparse_tokens=19,
        topk=9,
        separate_values=False,
        dtype=torch.bfloat16,
        device="cuda",
    )
    expected = gather_attn(**{**inputs, "local_kv": None}, sliding_window_size=0, kernel_options=OPTIONS)
    # Distinct unaligned local_kv is unread at window=0 and must not specialize a new kernel.
    buf = torch.empty(inputs["sparse_kv"].numel() + 1, dtype=torch.bfloat16, device="cuda")
    unaligned_local = buf[1:].view(inputs["sparse_kv"].shape)
    unaligned_local.copy_(inputs["sparse_kv"])
    assert unaligned_local.data_ptr() % 16 != 0
    actual = gather_attn(**{**inputs, "local_kv": unaligned_local}, sliding_window_size=0, kernel_options=OPTIONS)
    assert torch.equal(actual, expected)
    assert triton_compiles["_attention"] == 1


@gpu
def test_paged_split_boundaries_and_value_aliasing_bits(no_benchmarking):
    # Separate window pool with sparse counts {0, 64, 68} straddling BN=64 plus multi-tile window (75).
    inputs = make_paged_sparse_decode_inputs(
        [512],
        [3],
        heads=16,
        kv_heads=1,
        head_dim=256,
        index_block_size=4,
        topk=17,
        compress_ratio=4,
        window_size=75,
        latent_values=True,
        dtype=torch.bfloat16,
    )
    inputs["topk_length"] = torch.tensor([0, 16, 17], device="cuda", dtype=torch.int32)
    inputs["indices"][:] = torch.arange(17, device="cuda", dtype=torch.int32)
    shared_out, shared_aux = paged_sparse_decode(**inputs, kernel_options=OPTIONS, return_aux=AuxRequest(lse=True))
    ref_out, ref_aux = paged_sparse_decode(**inputs, impl="reference", return_aux=AuxRequest(lse=True))
    torch.testing.assert_close(shared_out, ref_out, atol=2e-2, rtol=2e-2)
    torch.testing.assert_close(shared_aux.lse, ref_aux.lse, atol=2e-5, rtol=2e-5)

    # Cloned value caches disable V_IS_K; bits must remain identical across all three rows.
    cloned = {
        **inputs,
        "kv": PagedKV(inputs["kv"].key_cache, inputs["kv"].value_cache.clone(), inputs["kv"].block_table),
        "window_kv": PagedKV(
            inputs["window_kv"].key_cache,
            inputs["window_kv"].value_cache.clone(),
            inputs["window_kv"].block_table,
        ),
    }
    sep_out, sep_aux = paged_sparse_decode(**cloned, kernel_options=OPTIONS, return_aux=AuxRequest(lse=True))
    assert torch.equal(sep_out, shared_out)
    assert torch.equal(sep_aux.lse, shared_aux.lse)

    # Unaligned query base pointer with aligned strides must also remain bit-exact.
    q = inputs["query"]
    q_buf = torch.empty(q.numel() + 1, dtype=q.dtype, device=q.device)
    q_unaligned = q_buf[1:].view(q.shape)
    q_unaligned.copy_(q)
    assert q_unaligned.data_ptr() % 16 != 0
    assert all(s % 8 == 0 for s in q_unaligned.stride()[:-1])
    u_out, u_aux = paged_sparse_decode(
        **{**inputs, "query": q_unaligned}, kernel_options=OPTIONS, return_aux=AuxRequest(lse=True)
    )
    assert torch.equal(u_out, shared_out)
    assert torch.equal(u_aux.lse, shared_aux.lse)


@gpu
@pytest.mark.parametrize(
    "capability,budget,dtype",
    [
        ((8, 0), 163840, torch.bfloat16),
        ((8, 0), 163840, torch.float16),
        ((8, 6), 101376, torch.bfloat16),
        ((9, 0), 232448, torch.bfloat16),
        ((10, 0), 232448, torch.float16),
        ((12, 0), 101376, torch.bfloat16),
    ],
)
def test_paged_separate_window_tiles_fit_target(capability, budget, dtype):
    from attn_gym.testing.triton_budget import compile_only_for_target

    inputs = make_paged_sparse_decode_inputs(
        [128],
        [1],
        heads=24,
        kv_heads=2,
        head_dim=256,
        index_block_size=4,
        topk=32,
        compress_ratio=4,
        window_size=32,
        dtype=dtype,
    )
    with compile_only_for_target(capability, budget) as launches:
        paged_sparse_decode(**inputs, kernel_options=OPTIONS)
    assert "_attention" in {launch.kernel for launch in launches}
    assert all(launch.fits(budget, 512) for launch in launches), launches


@gpu
@pytest.mark.parametrize(
    "capability,budget,dtype,dim,rope",
    [
        ((8, 0), 163840, torch.float16, 512, 0),
        ((8, 6), 101376, torch.float16, 256, 0),
        ((8, 6), 101376, torch.float16, 512, 0),
        ((9, 0), 232448, torch.float16, 512, 0),
        ((10, 0), 232448, torch.float16, 512, 0),
        ((12, 0), 101376, torch.float16, 512, 0),
        ((8, 0), 163840, torch.bfloat16, 512, 128),
        ((8, 6), 101376, torch.bfloat16, 512, 128),
        ((8, 0), 163840, torch.float32, 512, 0),
        ((8, 6), 101376, torch.float32, 512, 0),
        ((8, 6), 101376, torch.float32, 384, 0),
        ((9, 0), 232448, torch.float32, 512, 0),
        ((10, 0), 232448, torch.float32, 512, 0),
        ((12, 0), 101376, torch.float32, 512, 0),
    ],
)
def test_attention_tiles_fit_target(capability, budget, dtype, dim, rope):
    from attn_gym.testing.triton_budget import compile_only_for_target

    inputs = make_inputs(heads=17, latent_dim=dim, rope_dim=rope, seq_len=19, topk=9, dtype=dtype)
    with compile_only_for_target(capability, budget) as launches:
        gather_attn(**inputs.kwargs(), sliding_window_size=7, scale=0.0625, kernel_options=OPTIONS)
    assert "_attention" in {launch.kernel for launch in launches}
    assert all(launch.fits(budget, 512) for launch in launches), launches


def test_paged_rejects_expanded_width_outside_int32(monkeypatch):
    from attn_gym.sparse import _batch_invariant
    from attn_gym.sparse.paged_decode.ops import _decode_cuda

    # Meta storage can describe the 8 GiB scratch buffer; never launch a kernel on it.
    inputs = make_paged_sparse_decode_inputs(
        [1],
        [1],
        heads=1,
        kv_heads=1,
        head_dim=16,
        topk=65536,
        index_block_size=32768,
        topk_length=False,
        dtype=torch.float16,
        device="meta",
    )
    monkeypatch.setattr(_batch_invariant, "_paged_rows", None)
    with pytest.raises(ValueError, match=r"topk \* index_block_size must fit in int32"):
        _decode_cuda(*paged_decode_op_args(inputs), return_lse=False, batch_invariant=True)


@gpu
def test_rejects_unsupported_fp64():
    inputs = make_gather_attn_test_inputs(
        heads=2,
        kv_heads=1,
        head_dim=16,
        tokens=3,
        sparse_tokens=3,
        topk=1,
        separate_values=False,
        dtype=torch.float64,
        device="cuda",
    )
    with pytest.raises(ValueError, match="FP16, BF16, and FP32"):
        gather_attn(**inputs, sliding_window_size=0, kernel_options=OPTIONS)


@gpu
@pytest.mark.parametrize("dtype", [torch.float16, torch.float32])
def test_nonempty_rope_requires_bfloat16(dtype):
    paired = make_inputs(heads=16, latent_dim=64, rope_dim=64, dtype=dtype, local=False)
    with pytest.raises(ValueError, match="shared-KV schedule"):
        gather_attn(**paired.kwargs(), sliding_window_size=0, scale=0.0625, kernel_options=OPTIONS)


@pytest.mark.parametrize("value", [1, "yes", None])
def test_batch_invariant_validation(value):
    q = torch.randn(1, 2, 4, 16)
    options = {"batch_invariant": value}
    with pytest.raises(TypeError, match="batch_invariant"):
        gather_attn(
            q,
            q,
            q,
            torch.zeros(1, 4, 1, dtype=torch.int32),
            impl="reference",
            kernel_options=options,
        )
    args = make_paged_sparse_decode_inputs([8], [1], device="cpu")
    with pytest.raises(TypeError, match="batch_invariant"):
        paged_sparse_decode(**args, impl="reference", kernel_options=options)
