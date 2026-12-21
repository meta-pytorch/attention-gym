"""Tests for native warpdrive batch-invariant sparse forward across gather_attn and paged_sparse_decode."""

import pytest
import torch

from attn_gym._backends.arch import SM100_KERNELS_REQUIREMENT, cuda_runs_sm100_kernels

pytest.importorskip("cutlass.cute")

from attn_gym.sparse import AuxRequest, PagedKV, gather_attn, paged_sparse_decode
from attn_gym.testing import cumulative_sequence_offsets
from attn_gym.testing.gather_attn import make_gather_attn_test_inputs, make_inputs
from attn_gym.testing.paged_decode import make_paged_sparse_decode_inputs, paged_decode_op_args

_REQUIRE_SM100 = pytest.mark.skipif(
    not cuda_runs_sm100_kernels(),
    reason=f"requires {SM100_KERNELS_REQUIREMENT}",
)

CUTE_BI = {"backend": "cute", "batch_invariant": True}


def _shared_kv_forward(op, query, kv, indices, sink=None, *, index_block_size=1):
    kwargs = {
        "scale": 1.0,
        "attention_sink": sink,
        "kernel_options": CUTE_BI,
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


@_REQUIRE_SM100
@pytest.mark.parametrize(
    "head_dim,kv_heads,separate", [(64, 1, False), (128, 2, True), (256, 2, False), (512, 1, False)]
)
@pytest.mark.parametrize("window", [0, 37])
def test_gather_batch_and_packing_invariance_and_reference(head_dim, kv_heads, separate, window):
    torch.manual_seed(0)
    inputs = make_gather_attn_test_inputs(
        batch=1,
        heads=16 if head_dim < 512 else 32,
        kv_heads=kv_heads,
        head_dim=head_dim,
        tokens=23,
        sparse_tokens=190,
        topk=130,
        separate_values=separate,
        dtype=torch.bfloat16,
        device="cuda",
    )
    if window == 0:
        inputs["local_kv"] = None
        inputs.pop("local_v", None)
    expected, ea = gather_attn(
        **inputs, sliding_window_size=window, kernel_options=CUTE_BI, return_aux=AuxRequest(lse=True)
    )
    ref, ra = gather_attn(**inputs, sliding_window_size=window, impl="reference", return_aux=AuxRequest(lse=True))
    torch.testing.assert_close(expected, ref, rtol=3e-2, atol=2e-2)
    torch.testing.assert_close(ea.lse, ra.lse, rtol=1e-4, atol=1e-4)

    # Batched (B=3, reordered) must produce bit-identical slices.
    other = make_gather_attn_test_inputs(
        batch=2,
        heads=inputs["query"].shape[1],
        kv_heads=kv_heads,
        head_dim=head_dim,
        tokens=23,
        sparse_tokens=190,
        topk=130,
        separate_values=separate,
        dtype=torch.bfloat16,
        device="cuda",
    )
    if window == 0:
        other["local_kv"] = None
        other.pop("local_v", None)
    batched = {}
    for k, v in inputs.items():
        if v is None or k == "attention_sink":
            batched[k] = v
        else:
            batched[k] = torch.cat((other[k][:1], v, other[k][1:]), dim=0)
    actual_b, ab = gather_attn(
        **batched, sliding_window_size=window, kernel_options=CUTE_BI, return_aux=AuxRequest(lse=True)
    )
    assert torch.equal(actual_b[1:2], expected)
    assert torch.equal(ab.lse[1:2], ea.lse)

    # -1 selection padding must produce bit-identical bits.
    padded = {**inputs, "kv_indices": torch.nn.functional.pad(inputs["kv_indices"], (5, 73), value=-1)}
    actual_p, ap = gather_attn(
        **padded, sliding_window_size=window, kernel_options=CUTE_BI, return_aux=AuxRequest(lse=True)
    )
    assert torch.equal(actual_p, expected)
    assert torch.equal(ap.lse, ea.lse)

    # Packed varlen prefix must produce bit-identical suffix bits.
    prefix = 11
    packed = {
        **inputs,
        "query": torch.cat((torch.randn_like(inputs["query"][:, :, :prefix]), inputs["query"]), dim=2),
        "sparse_kv": torch.cat((torch.randn_like(inputs["sparse_kv"][:, :, :prefix]), inputs["sparse_kv"]), dim=2),
        "kv_indices": torch.cat(
            (
                torch.full((1, prefix, 130), -1, device="cuda", dtype=inputs["kv_indices"].dtype),
                inputs["kv_indices"],
            ),
            dim=1,
        ),
        "cu_seqlens": cumulative_sequence_offsets([prefix, 23], device="cuda"),
        "cu_seqlens_k": cumulative_sequence_offsets([prefix, 190], device="cuda"),
    }
    if inputs.get("local_kv") is not None:
        packed["local_kv"] = torch.cat((torch.randn_like(inputs["local_kv"][:, :, :prefix]), inputs["local_kv"]), dim=2)
    if inputs.get("sparse_v") is not None:
        packed["sparse_v"] = torch.cat((torch.randn_like(inputs["sparse_v"][:, :, :prefix]), inputs["sparse_v"]), dim=2)
    if inputs.get("local_v") is not None:
        packed["local_v"] = torch.cat((torch.randn_like(inputs["local_v"][:, :, :prefix]), inputs["local_v"]), dim=2)
    actual_v, av = gather_attn(
        **packed, sliding_window_size=window, kernel_options=CUTE_BI, return_aux=AuxRequest(lse=True)
    )
    assert torch.equal(actual_v[:, :, prefix:], expected)
    assert torch.equal(av.lse[:, :, prefix:], ea.lse)


@_REQUIRE_SM100
@pytest.mark.parametrize(
    "rope_dim,window,topk",
    [(64, 0, 140), (64, 17, 140), (128, 0, 140), pytest.param(64, 0, 3 * 128 + 17, id="separate_key_rope_pr_wrap")],
)
def test_gather_mla_rope_batch_and_padding_invariance(rope_dim, window, topk):
    torch.manual_seed(1)
    inputs = make_inputs(
        heads=64, latent_dim=512, rope_dim=rope_dim, seq_len=19, topk=topk, local=bool(window)
    ).kwargs()
    kwargs = {"sliding_window_size": window, "scale": 0.0625, "return_aux": AuxRequest(lse=True)}
    with torch.no_grad():
        expected, ea = gather_attn(**inputs, **kwargs, kernel_options=CUTE_BI)
        ref, ra = gather_attn(**inputs, **kwargs, impl="reference")
        torch.testing.assert_close(expected, ref, rtol=3e-2, atol=2e-2)
        torch.testing.assert_close(ea.lse, ra.lse, rtol=1e-4, atol=1e-4)
        padded = {**inputs, "kv_indices": torch.nn.functional.pad(inputs["kv_indices"], (7, 131), value=-1)}
        actual, aa = gather_attn(**padded, **kwargs, kernel_options=CUTE_BI)
        assert torch.equal(actual, expected)
        assert torch.equal(aa.lse, ea.lse)


@_REQUIRE_SM100
@pytest.mark.parametrize("tail", [0, 1, 3])
@pytest.mark.parametrize("grouped", [False, True])
def test_gather_matches_paged_bits_warpdrive(tail, grouped):
    """gather_attn and paged_sparse_decode with backend='cute', batch_invariant=True match bit-for-bit."""
    torch.manual_seed(2)
    length = 300 + tail
    inputs = make_paged_sparse_decode_inputs(
        [length],
        [1],
        heads=32,
        kv_heads=2 if grouped else 1,
        head_dim=128 if grouped else 512,
        latent_values=not grouped,
        attention_sink=True,
        topk=40,
        index_block_size=4,
        topk_length=False,
        dtype=torch.bfloat16,
    )
    kv = inputs["kv"]
    positions = torch.arange(length, device="cuda")
    pages = kv.block_table[0, positions // kv.key_cache.shape[1]].long()
    key = kv.key_cache[pages, positions % kv.key_cache.shape[1]]
    value = kv.value_cache[pages, positions % kv.key_cache.shape[1]]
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
        kernel_options=CUTE_BI,
        return_aux=AuxRequest(lse=True),
    )
    expected, ea = paged_sparse_decode(**inputs, kernel_options=CUTE_BI, return_aux=AuxRequest(lse=True))
    assert torch.equal(actual[0, :, 0], expected[0])
    assert torch.equal(aa.lse[0, :, 0], ea.lse[0])


@_REQUIRE_SM100
@pytest.mark.parametrize(
    "heads,latent_values",
    [(32, False), (32, True), (64, True)],
    ids=["g32_sepkv", "g32_shkv_ovpr", "g64_shkv_ovpr"],
)
def test_paged_d576_dv512_auto_batch_invariant_and_invariance(heads, latent_values):
    """D576/Dv512 (unsupported by Triton) runs warpdrive automatically under batch_invariant=True."""
    torch.manual_seed(3)
    single = make_paged_sparse_decode_inputs(
        [260],
        [3],
        heads=heads,
        kv_heads=1,
        head_dim=576,
        head_dim_v=512,
        latent_values=latent_values,
        topk=40,
        index_block_size=4,
        attention_sink=True,
        dtype=torch.bfloat16,
    )
    out_auto, aux_auto = paged_sparse_decode(
        **single, kernel_options={"batch_invariant": True}, return_aux=AuxRequest(lse=True)
    )
    out_cute, aux_cute = paged_sparse_decode(**single, kernel_options=CUTE_BI, return_aux=AuxRequest(lse=True))
    ref, ref_aux = paged_sparse_decode(**single, impl="reference", return_aux=AuxRequest(lse=True))
    assert torch.equal(out_auto, out_cute)
    assert torch.equal(aux_auto.lse, aux_cute.lse)
    torch.testing.assert_close(out_auto, ref, rtol=3e-2, atol=2e-2)
    torch.testing.assert_close(aux_auto.lse, ref_aux.lse, rtol=1e-4, atol=1e-4)

    # Padding indices with -1 preserves exact bits.
    padded = {**single, "indices": torch.nn.functional.pad(single["indices"], (5, 73), value=-1), "topk_length": None}
    no_len = {**single, "topk_length": None}
    e1, a1 = paged_sparse_decode(**no_len, kernel_options=CUTE_BI, return_aux=AuxRequest(lse=True))
    e2, a2 = paged_sparse_decode(**padded, kernel_options=CUTE_BI, return_aux=AuxRequest(lse=True))
    assert torch.equal(e1, e2)
    assert torch.equal(a1.lse, a2.lse)


@_REQUIRE_SM100
@pytest.mark.parametrize("op", [gather_attn, paged_sparse_decode])
def test_empty_row_and_infinite_sink_bits(op):
    sink = torch.tensor([-0.0, float("inf"), -float("inf"), -4.25], device="cuda", dtype=torch.float32)
    query = torch.ones(len(sink), 64, device="cuda", dtype=torch.bfloat16)
    kv = torch.full_like(query[:1], float("nan"))
    for width in (0, 3):
        indices = torch.full((width,), -1, device="cuda", dtype=torch.int32)
        out, lse = _shared_kv_forward(op, query, kv, indices, sink)
        assert torch.count_nonzero(out) == 0
        torch.testing.assert_close(lse.view(torch.int32), sink.view(torch.int32), atol=0, rtol=0)

    # Non-empty row with +inf sink takes all probability mass without NaN.
    query2 = torch.zeros(2, 64, device="cuda", dtype=torch.bfloat16)
    kv2 = torch.ones_like(query2[:1])
    sink2 = torch.tensor([float("inf"), -0.0], device="cuda", dtype=torch.float32)
    out2, lse2 = _shared_kv_forward(op, query2, kv2, query2.new_zeros(1, dtype=torch.int32), sink2)
    assert torch.count_nonzero(out2[0]) == 0
    torch.testing.assert_close(out2[1], kv2[0] * 0.5, atol=1e-2, rtol=1e-2)
    assert torch.isposinf(lse2[0])


@_REQUIRE_SM100
@pytest.mark.parametrize("mode", ["mla", "general"])
def test_gather_cute_batch_invariant_fullgraph_and_backward_rejected(mode):
    torch.manual_seed(4)
    if mode == "mla":
        inputs = make_inputs(heads=64, latent_dim=512, rope_dim=64, seq_len=17, topk=24, local=True).kwargs()
        window, scale = 5, 0.0625
    else:
        inputs = make_gather_attn_test_inputs(
            batch=1,
            heads=16,
            kv_heads=2,
            head_dim=128,
            tokens=17,
            sparse_tokens=32,
            topk=16,
            separate_values=True,
            dtype=torch.bfloat16,
            device="cuda",
        )
        window, scale = 5, 128**-0.5

    def make_leaves(d):
        out = {}
        leaves = []
        for k, v in d.items():
            if isinstance(v, tuple):
                t = tuple(x.detach().clone().requires_grad_() for x in v)
                out[k] = t
                leaves.extend(t)
            elif isinstance(v, torch.Tensor) and v.is_floating_point():
                x = v.detach().clone().requires_grad_()
                out[k] = x
                leaves.append(x)
            else:
                out[k] = v
        return out, leaves

    inp1, leaves1 = make_leaves(inputs)
    inp2, _ = make_leaves(inputs)
    compiled = torch.compile(gather_attn, fullgraph=True)
    out1 = compiled(**inp1, sliding_window_size=window, scale=scale, kernel_options=CUTE_BI)
    out2 = compiled(**inp2, sliding_window_size=window, scale=scale, kernel_options=CUTE_BI)
    assert torch.equal(out1, out2)
    ref = gather_attn(**inputs, sliding_window_size=window, scale=scale, impl="reference")
    torch.testing.assert_close(out1, ref, rtol=3e-2, atol=2e-2)
    with pytest.raises(RuntimeError, match="gather_attn backward.*batch_invariant"):
        torch.autograd.grad(out1, leaves1, torch.randn_like(out1))


@_REQUIRE_SM100
def test_checked_build_and_compile_cache_reuse():
    from attn_gym.sparse import _warpdrive_batch_invariant as wbi

    # Checked build across true 0-block (window=0 + all -1), 1-block, and multi-block wrap rows.
    torch.manual_seed(5)
    inputs = make_gather_attn_test_inputs(
        batch=1,
        heads=16,
        kv_heads=2,
        head_dim=128,
        tokens=12,
        sparse_tokens=200,
        topk=130,
        separate_values=True,
        dtype=torch.bfloat16,
        device="cuda",
    )
    inputs["local_kv"] = None
    inputs.pop("local_v", None)
    inputs["kv_indices"][:, 0, :] = -1
    inputs["kv_indices"][:, 1, 1:] = -1
    out, lse = wbi.gather_forward(
        inputs["query"],
        inputs["sparse_kv"],
        None,
        inputs["kv_indices"],
        inputs["attention_sink"],
        None,
        None,
        0,
        128**-0.5,
        kv_heads=2,
        sparse_v=inputs["sparse_v"],
        local_v=None,
        checked=True,
    )
    op = wbi.WarpdriveBatchInvariantAttnKernel.get_or_build(
        8, 128, 128, 0, False, 32, "bf16", True, False, checked=True
    )
    checks = op.checks()
    assert checks.liveness not in ("error", "possible deadlock"), checks
    assert "potential hazard" not in checks.aliases.values(), checks
    assert checks.fences and "missing fence" not in checks.fences.values(), checks
    ref, ra = gather_attn(**inputs, sliding_window_size=0, impl="reference", return_aux=AuxRequest(lse=True))
    torch.testing.assert_close(out, ref, rtol=3e-2, atol=2e-2)
    torch.testing.assert_close(lse, ra.lse, rtol=1e-4, atol=1e-4)

    # Checked shared-KV MLA build with separate key_rope (G64 D512+R64, overlap_p_rope=True, addr_arrays=2).
    mla = make_inputs(heads=64, latent_dim=512, rope_dim=64, seq_len=12, topk=140, local=True).kwargs()
    mla["kv_indices"][:, 0, :] = -1
    q_lat, q_rope = mla["query"]
    sk_lat, sk_rope = mla["sparse_kv"]
    lk_lat, lk_rope = mla["local_kv"]
    out_m, lse_m = wbi.gather_forward(
        q_lat,
        sk_lat,
        lk_lat,
        mla["kv_indices"],
        mla["attention_sink"],
        mla["cu_seqlens"],
        mla["cu_seqlens_k"],
        5,
        0.0625,
        kv_heads=1,
        query_rope=q_rope,
        sparse_rope=sk_rope,
        local_rope=lk_rope,
        checked=True,
    )
    op_m = wbi.WarpdriveBatchInvariantAttnKernel.get_or_build(
        64, 512, 512, 64, False, 32, "fp32", True, True, checked=True
    )
    assert op_m.overlap_p_rope
    checks_m = op_m.checks()
    assert checks_m.liveness not in ("error", "possible deadlock"), checks_m
    assert "potential hazard" not in checks_m.aliases.values(), checks_m
    assert checks_m.aliases.get(("V", "K")) == "no hazard found", checks_m
    pairs = {r.names: r.pairs for r in op_m._ws_results.alias.results}
    assert pairs["V", "K"] > 0
    assert pairs["P", "R"] > 0
    assert checks_m.fences and "missing fence" not in checks_m.fences.values(), checks_m
    ref_m, ra_m = gather_attn(
        **mla, sliding_window_size=5, scale=0.0625, impl="reference", return_aux=AuxRequest(lse=True)
    )
    torch.testing.assert_close(out_m, ref_m, rtol=3e-2, atol=2e-2)
    torch.testing.assert_close(lse_m, ra_m.lse, rtol=1e-4, atol=1e-4)

    # Dynamic-shape compile-cache reuse across specialization classes (1, 16, 17).
    wbi.compile_batch_invariant_attn.cache_clear()
    for tokens, topk in ((1, 1), (16, 16), (17, 17)):
        p = make_paged_sparse_decode_inputs(
            [256], [tokens], heads=16, kv_heads=1, head_dim=128, topk=topk, dtype=torch.bfloat16
        )
        paged_sparse_decode(**p, kernel_options=CUTE_BI)
    info = wbi.compile_batch_invariant_attn.cache_info()
    assert info.currsize == 1 and info.hits + info.misses == 3


@_REQUIRE_SM100
def test_misaligned_offset_slice_and_unsupported_training_shapes():
    # 1-element-offset contiguous BF16 slice (data_ptr % 16 == 2) must clone-align safely.
    raw = torch.randn(1 + 16 * 128, device="cuda", dtype=torch.bfloat16)
    q_off = raw[1:].view(1, 16, 1, 128)
    assert q_off.is_contiguous() and q_off.data_ptr() % 16 == 2
    kv_off = raw[1 : 1 + 2 * 128].view(1, 1, 2, 128)
    assert kv_off.is_contiguous() and kv_off.data_ptr() % 16 == 2
    idx = torch.tensor([[[0, 1]]], device="cuda", dtype=torch.int32)
    out = gather_attn(q_off, None, kv_off, idx, sliding_window_size=0, kernel_options=CUTE_BI)
    ref = gather_attn(q_off.clone(), None, kv_off.clone(), idx, sliding_window_size=0, impl="reference")
    torch.testing.assert_close(out, ref, rtol=3e-2, atol=2e-2)

    # D=384 forward succeeds (including with requires_grad=True); backward rejects batch_invariant=True.
    q384 = torch.randn(1, 16, 4, 384, device="cuda", dtype=torch.bfloat16, requires_grad=True)
    kv384 = torch.randn(1, 1, 8, 384, device="cuda", dtype=torch.bfloat16)
    idx4 = torch.zeros(1, 4, 4, device="cuda", dtype=torch.int32)
    out384 = gather_attn(q384, None, kv384, idx4, sliding_window_size=0, kernel_options=CUTE_BI)
    ref384 = gather_attn(q384.detach(), None, kv384, idx4, sliding_window_size=0, impl="reference")
    torch.testing.assert_close(out384, ref384, rtol=3e-2, atol=2e-2)
    with pytest.raises(RuntimeError, match="gather_attn backward.*batch_invariant"):
        out384.sum().backward()


@_REQUIRE_SM100
def test_cuda_graph_replay_gather_and_paged():
    # Native BI warpdrive forward must replay updated indices bit-identically to eager.
    torch.manual_seed(11)
    g = make_gather_attn_test_inputs(
        batch=2,
        heads=16,
        kv_heads=2,
        head_dim=128,
        tokens=8,
        sparse_tokens=128,
        topk=32,
        separate_values=True,
        dtype=torch.bfloat16,
        device="cuda",
    )
    g_warm = gather_attn(**g, sliding_window_size=4, kernel_options=CUTE_BI)
    assert g_warm.shape == g["query"].shape
    g_graph = torch.cuda.CUDAGraph()
    with torch.cuda.graph(g_graph):
        g_out, g_aux = gather_attn(**g, sliding_window_size=4, kernel_options=CUTE_BI, return_aux=AuxRequest(lse=True))
    g["kv_indices"].copy_(torch.randint(0, 128, g["kv_indices"].shape, device="cuda", dtype=g["kv_indices"].dtype))
    g_graph.replay()
    g_eager, g_eager_aux = gather_attn(
        **g, sliding_window_size=4, kernel_options=CUTE_BI, return_aux=AuxRequest(lse=True)
    )
    assert torch.equal(g_out, g_eager) and torch.equal(g_aux.lse, g_eager_aux.lse)

    p = make_paged_sparse_decode_inputs(
        [256, 128], [2, 3], heads=16, kv_heads=1, head_dim=128, topk=32, window_size=8, dtype=torch.bfloat16
    )
    paged_sparse_decode(**p, kernel_options=CUTE_BI, return_aux=AuxRequest(lse=True))
    p_graph = torch.cuda.CUDAGraph()
    with torch.cuda.graph(p_graph):
        p_out, p_aux = paged_sparse_decode(**p, kernel_options=CUTE_BI, return_aux=AuxRequest(lse=True))
    p["indices"].fill_(1)
    p_graph.replay()
    p_eager, p_eager_aux = paged_sparse_decode(**p, kernel_options=CUTE_BI, return_aux=AuxRequest(lse=True))
    assert torch.equal(p_out, p_eager) and torch.equal(p_aux.lse, p_eager_aux.lse)


@_REQUIRE_SM100
def test_alias_alignment_dedup_fake_d96_rejection_and_large_window(monkeypatch):
    from torch._subclasses.fake_tensor import FakeTensorMode

    from attn_gym.sparse import _warpdrive_batch_invariant as wbi

    # Misaligned sparse-only KV pool (aliased across K, V, wK, wV) must clone at most once.
    raw = torch.randn(1 + 16 * 128, device="cuda", dtype=torch.bfloat16)
    q_aligned = torch.randn(1, 16, 1, 128, device="cuda", dtype=torch.bfloat16)
    kv_off = raw[1 : 1 + 4 * 128].view(1, 1, 4, 128)
    assert kv_off.data_ptr() % 16 == 2
    idx = torch.tensor([[[0, 1]]], device="cuda", dtype=torch.int32)
    orig_align = wbi.ensure_16b_aligned
    clones = []

    def counting_align(t):
        res = orig_align(t)
        if t is not None and res is not t:
            clones.append(t.data_ptr())
        return res

    monkeypatch.setattr(wbi, "ensure_16b_aligned", counting_align)
    out = gather_attn(q_aligned, None, kv_off, idx, sliding_window_size=0, kernel_options=CUTE_BI)
    assert len(clones) == 1, f"expected 1 aligned KV clone for aliased pool, got {len(clones)}"
    ref = gather_attn(q_aligned, None, kv_off.clone(), idx, sliding_window_size=0, impl="reference")
    torch.testing.assert_close(out, ref, rtol=3e-2, atol=2e-2)

    # FakeTensorMode inference must reject unsupported D=96 just like eager execution.
    q96 = torch.randn(1, 16, 2, 96, device="cuda", dtype=torch.bfloat16)
    kv96 = torch.randn(1, 1, 4, 96, device="cuda", dtype=torch.bfloat16)
    idx2 = torch.zeros(1, 2, 2, device="cuda", dtype=torch.int32)
    with pytest.raises(ValueError, match="multiple of 64"):
        gather_attn(q96, None, kv96, idx2, sliding_window_size=0, kernel_options=CUTE_BI)
    with FakeTensorMode() as mode, pytest.raises(ValueError, match="multiple of 64"):
        gather_attn(
            mode.from_tensor(q96),
            None,
            mode.from_tensor(kv96),
            mode.from_tensor(idx2),
            sliding_window_size=0,
            kernel_options=CUTE_BI,
        )

    # Oversized sliding_window_size (> INT32_MAX) matches clamped window bit-identically in forward.
    q2 = torch.randn(1, 8, 2, 64, device="cuda", dtype=torch.bfloat16)
    lk2 = torch.randn(1, 1, 2, 64, device="cuda", dtype=torch.bfloat16)
    sk2 = torch.randn(1, 1, 4, 64, device="cuda", dtype=torch.bfloat16)
    idx_w = torch.zeros(1, 2, 1, device="cuda", dtype=torch.int32)
    out_big = gather_attn(q2, lk2, sk2, idx_w, sliding_window_size=1 << 32, kernel_options=CUTE_BI)
    out_clamped = gather_attn(q2, lk2, sk2, idx_w, sliding_window_size=2, kernel_options=CUTE_BI)
    assert torch.equal(out_big, out_clamped)


@_REQUIRE_SM100
@pytest.mark.skipif(torch.cuda.device_count() < 2, reason="needs at least two CUDA devices")
def test_paged_and_gather_cute_bi_respect_operand_device():
    torch.cuda.set_device(0)
    with torch.cuda.device(1):
        p = make_paged_sparse_decode_inputs(
            [256], [2], heads=16, kv_heads=1, head_dim=64, topk=16, dtype=torch.bfloat16
        )
    assert p["query"].device == torch.device("cuda:1") and torch.cuda.current_device() == 0
    out = paged_sparse_decode(**p, kernel_options=CUTE_BI)
    ref = paged_sparse_decode(**p, impl="reference")
    assert out.device == torch.device("cuda:1")
    torch.testing.assert_close(out, ref, rtol=3e-2, atol=2e-2)


@_REQUIRE_SM100
def test_paged_and_gather_opcheck_cute_bi():
    from attn_gym.sparse.gather_attn.impl.ops import _gather_attn_bwd_op, _gather_attn_fwd_op
    from attn_gym.sparse.paged_decode.ops import decode_with_lse_op

    p = make_paged_sparse_decode_inputs(
        [300, 45], [2, 3], heads=16, kv_heads=2, head_dim=128, topk=16, dtype=torch.bfloat16
    )
    torch.library.opcheck(decode_with_lse_op, paged_decode_op_args(p), CUTE_BI)

    g = make_gather_attn_test_inputs(
        batch=1,
        heads=16,
        kv_heads=2,
        head_dim=128,
        tokens=7,
        sparse_tokens=19,
        topk=8,
        separate_values=True,
        dtype=torch.bfloat16,
        device="cuda",
    )
    args = (
        g["query"],
        g["sparse_kv"],
        g["local_kv"],
        g["kv_indices"],
        g["attention_sink"],
        None,
        None,
        4,
        False,
        128**-0.5,
    )
    torch.library.opcheck(
        _gather_attn_fwd_op,
        (*args, False, "cute", True, None, None, None, g["sparse_v"], g["local_v"]),
        {"autotune": False, "batch_invariant": True},
    )

    # Non-BI CuTe backward opcheck with permuted dense query + empty sparse pool.
    q_perm = torch.randn(1, 4, 2, 64, device="cuda", dtype=torch.bfloat16).transpose(1, 2)
    empty_sp = torch.empty(1, 2, 0, 64, device="cuda", dtype=torch.bfloat16)
    idx_e = torch.full((1, 4, 4), -1, device="cuda", dtype=torch.int32)
    out_e = torch.zeros_like(q_perm)
    lse_e = torch.full((1, 2, 4), float("-inf"), device="cuda", dtype=torch.float32)
    do_e = torch.randn_like(q_perm)
    torch.library.opcheck(
        _gather_attn_bwd_op,
        (q_perm, empty_sp, None, idx_e, [], None, None, None, out_e, lse_e, do_e, 0, False, 64**-0.5, "cute", True),
        {"autotune": False},
    )


@pytest.mark.parametrize(
    "paged,rope_dim,share_kv",
    [(False, 64, False), (False, 64, True), (True, 0, False), (True, 0, True)],
)
def test_meta_64bit_addressing_ptx(tmp_path, paged, rope_dim, share_kv):
    """``Meta[R, 3]`` subscripts must widen to 64-bit byte offsets without 32-bit ``mul.lo.s32 ..., 3`` wrap."""
    import re

    from attn_gym.sparse import _warpdrive_batch_invariant as wbi
    from attn_gym.warpdrive.cache.target import CompileTarget, compile_target_scope
    from attn_gym.warpdrive.ptx_check import capture_ptx, read_ptx

    op = wbi.WarpdriveBatchInvariantAttnKernel.get_or_build(8, 128, 128, rope_dim, paged, 32, "bf16", True, share_kv)
    with compile_target_scope(CompileTarget("cuda", configured_arch="sm_103a")), capture_ptx(tmp_path) as out:
        wbi.compile_batch_invariant_attn.__wrapped__(op)
    ptx = read_ptx(next(out.glob("*.ptx")))
    assert not re.search(r"mul\.lo\.s32\s+%r\d+,\s*%r\d+,\s*3;", ptx), (
        "emitted 32-bit Meta[R, 3] row*3 multiply that wraps past row 1,431,655,765"
    )
    assert re.search(r"mul\.wide\.[su]32\s+%rd\d+,\s*%r\d+,\s*24;|(?:mul|mad)\.lo\.s64", ptx), (
        "expected 64-bit Meta[R, 3] byte-offset scaling"
    )


BI_PTX_BUILDS = {
    "paged_g64_d576_dv512_shkv_ovpr": (64, 576, 512, 0, True, 32, "fp32", True, True),
    "gather_g64_d512_r64_shkv_ovpr": (64, 512, 512, 64, False, 32, "fp32", True, True),
    "gather_g64_d512_r64_sepkv": (64, 512, 512, 64, False, 32, "fp32", True, False),
}


@pytest.mark.parametrize("name", BI_PTX_BUILDS)
def test_bi_production_ptx_passes_tcgen05_checks(name, tmp_path, monkeypatch):
    from cutlass import cute

    from attn_gym.sparse import _warpdrive_batch_invariant as wbi
    from attn_gym.warpdrive import compat
    from attn_gym.warpdrive.cache.target import CompileTarget, compile_target_scope
    from attn_gym.warpdrive.named import TMEM_TEARDOWN_BARRIER_ID
    from attn_gym.warpdrive.ptx_check import capture_ptx, check_bulk_copies, check_tcgen05_sync, read_ptx

    monkeypatch.setattr(compat, "COMPILE_OPTIONS", (*compat.COMPILE_OPTIONS, cute.GenerateLineInfo(True)))
    op = wbi.WarpdriveBatchInvariantAttnKernel.get_or_build(*BI_PTX_BUILDS[name])
    with compile_target_scope(CompileTarget("cuda", configured_arch="sm_103a")), capture_ptx(tmp_path) as out:
        wbi.compile_batch_invariant_attn.__wrapped__(op)
    (ptx_file,) = out.glob("*.ptx")
    ptx = read_ptx(ptx_file)
    findings = check_tcgen05_sync(ptx, teardown_barrier=TMEM_TEARDOWN_BARRIER_ID) + check_bulk_copies(ptx)
    assert not findings, "\n".join(f.describe() for f in findings)


@_REQUIRE_SM100
@pytest.mark.parametrize("threshold", [0.0, 6.0])
def test_cute_batch_invariant_rejects_explicit_rescale_threshold(threshold):
    """Warpdrive batch_invariant gather_attn rejects any explicit rescale_threshold while omitted runs."""
    torch.manual_seed(0)
    q = torch.randn(1, 16, 4, 128, device="cuda", dtype=torch.bfloat16)
    kv = torch.randn(1, 1, 16, 128, device="cuda", dtype=torch.bfloat16)
    idx = torch.randint(0, 16, (1, 4, 8), device="cuda", dtype=torch.int32)
    with pytest.raises(ValueError, match=r"'cute' backend.*batch_invariant.*rescale_threshold"):
        gather_attn(
            q,
            None,
            kv,
            idx,
            sliding_window_size=0,
            kernel_options={"backend": "cute", "batch_invariant": True, "rescale_threshold": threshold},
        )
    out = gather_attn(
        q, None, kv, idx, sliding_window_size=0, kernel_options={"backend": "cute", "batch_invariant": True}
    )
    assert out.shape == q.shape


def test_paged_decode_cute_batch_invariant_fake_rejects_unsupported_dtype(monkeypatch):
    """Fake/compile path rejects backend='cute', batch_invariant=True on unsupported dtypes."""
    from torch._subclasses.fake_tensor import FakeTensorMode

    from attn_gym.sparse import _warpdrive_routing

    monkeypatch.setattr(_warpdrive_routing, "device_runs_sm100_kernels", lambda *args: True)
    with FakeTensorMode():
        q = torch.empty(2, 16, 128, device="cuda", dtype=torch.float16)
        k = torch.empty(4, 16, 1, 128, device="cuda", dtype=torch.float16)
        v = torch.empty(4, 16, 1, 128, device="cuda", dtype=torch.float16)
        bt = torch.zeros(2, 4, device="cuda", dtype=torch.int32)
        idx = torch.zeros(2, 8, device="cuda", dtype=torch.int32)
        cu_q = torch.tensor([0, 1, 2], device="cuda", dtype=torch.int32)
        seq_k = torch.tensor([16, 16], device="cuda", dtype=torch.int32)
        with pytest.raises(ValueError, match="bfloat16"):
            paged_sparse_decode(
                q,
                PagedKV(k, v, bt),
                idx,
                cu_q,
                seq_k,
                kernel_options={"backend": "cute", "batch_invariant": True},
            )


@pytest.mark.parametrize("backend", [None, "triton", "cute"])
def test_batch_invariant_rejects_saved_probabilities_when_autograd_records(monkeypatch, backend):
    """batch_invariant gather_attn has no backward, so bwd_recompute_p=False raises when autograd records."""
    from torch._subclasses.fake_tensor import FakeTensorMode

    from attn_gym.sparse import _warpdrive_routing

    monkeypatch.setattr(_warpdrive_routing, "device_runs_sm100_kernels", lambda *args: True)
    with FakeTensorMode():
        q = torch.empty(1, 16, 4, 128, device="cuda", dtype=torch.bfloat16, requires_grad=True)
        kv = torch.empty(1, 1, 16, 128, device="cuda", dtype=torch.bfloat16)
        idx = torch.zeros(1, 4, 8, device="cuda", dtype=torch.int32)
        options = {"batch_invariant": True, "bwd_recompute_p": False}
        if backend is not None:
            options["backend"] = backend
        expected_backend = "triton" if backend is None else backend
        with (
            torch.enable_grad(),
            pytest.raises(ValueError, match=rf"'{expected_backend}' backend.*batch_invariant.*bwd_recompute_p"),
        ):
            gather_attn(q, None, kv, idx, sliding_window_size=0, kernel_options=options)
