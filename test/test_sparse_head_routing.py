"""Per-KV-head selection semantics and paged block-prefix semantics."""

import pytest
import torch
from torch import Tensor
from torch._subclasses.fake_tensor import FakeTensorMode

from attn_gym._backends import arch
from attn_gym.sparse import AuxRequest, PagedKV, _warpdrive_routing, gather_attn, paged_sparse_decode
from attn_gym.sparse.gather_attn.impl.ops import _gather_attn_bwd_op, _gather_attn_fwd_op
from attn_gym.sparse.paged_decode.ops import decode_op, decode_with_lse_op
from attn_gym.testing.gather_attn import assert_matches_low_precision_eager, gather_attn_oracle, skip_unsupported
from attn_gym.testing.paged_decode import make_paged_sparse_decode_inputs, paged_decode_op_args

LSE = AuxRequest(lse=True)


def _gradients(out: Tensor, lse: Tensor, leaves: tuple[Tensor, ...], grad: Tensor, live: int) -> tuple[Tensor, ...]:
    grads = torch.autograd.grad(out, leaves, grad)
    # Token gradients outside the live packed queries are unspecified.
    capacity = leaves[0].shape[2]
    if live != capacity:
        grads = tuple(g[:, :, :live] if g.ndim == 4 and g.shape[2] == capacity else g for g in grads)
    return out[:, :, :live], lse[:, :, :live], *grads


def _require_triton_grouped() -> None:
    skip_unsupported("triton")
    if torch.cuda.get_device_capability() not in ((10, 0), (10, 3), (10, 7)):
        pytest.skip("Triton grouped schedule requires an SM100-family GPU")


@pytest.mark.parametrize(
    "kv_heads,group,packed,separate,backend,dtype,dim,pool",
    [
        (1, 3, False, False, None, torch.float64, 5, 9),
        (2, 1, False, True, None, torch.float64, 5, 9),
        (2, 3, True, True, None, torch.float64, 5, 9),
        (2, 3, True, False, None, torch.float64, 5, 9),
        pytest.param(2, 1, False, False, "cute", torch.bfloat16, 128, 9, id="cute-expanded-mha-tied-rope128"),
        pytest.param(2, 3, True, True, "cute", torch.bfloat16, 128, 9, id="cute-packed-gqa-unequal-rope64"),
        pytest.param(2, 1, True, False, "triton", torch.float16, 37, 9, id="triton-packed-mha-generic"),
        pytest.param(2, 1, False, False, "triton", torch.float32, 64, 9, id="triton-mha-tma"),
        pytest.param(2, 1, True, False, "triton", torch.bfloat16, 96, 9, id="triton-packed-mha-tma"),
        pytest.param(16, 1, False, False, "triton", torch.bfloat16, 64, 9, id="triton-expanded-mha"),
        pytest.param(2, 3, False, False, "triton", torch.bfloat16, 64, 9, id="triton-gqa-prefix"),
        # Sparse 4-of-257 selections favor the atomic kernel even with three documents.
        pytest.param(2, 7, True, True, "triton", torch.bfloat16, 32, 257, id="triton-packed-gqa-atomic"),
    ],
)
def test_gather_per_head_multisets_and_decomposition(kv_heads, group, packed, separate, backend, dtype, dim, pool):
    """Compare each gradient to both independent FP64 multisets and legacy shared-row calls."""
    if backend == "triton" and group > 1:
        _require_triton_grouped()
    elif backend:
        skip_unsupported(backend)
    if backend == "triton":
        rope, val = 0, dim
    elif backend == "cute":
        rope, val = (64 if separate else 128), 64
    else:
        rope, val = 2, 3
    torch.manual_seed(51)
    batch, heads, tokens = 1 if packed else 2, kv_heads * group, 8
    live = 6 if packed else tokens
    cu_q = torch.tensor([0, 3, 3, 6], dtype=torch.int32) if packed else None
    cu_k = torch.tensor([0, 2, 4, 7], dtype=torch.int32) if packed else None
    info = torch.iinfo(torch.int64)
    # Identical, disjoint, overlapping, permuted, duplicate and invalid selections.
    rows = [
        [[0, 1, 1, -1], [0, 0, -1, 0], [1, 0, 1, 0], [2, 0, 1, 2], [info.min, 1, info.max, 0], [1, -1, 0, 1]],
        [[0, 1, 1, -1], [1, 1, -1, 1], [1, 1, -1, 1], [1, 2, 2, 0], [info.max, 0, info.min, 1], [0, 0, 1, 0]],
    ]
    indices = torch.tensor(rows[:kv_heads]).repeat(batch, max(1, kv_heads // 2), 2, 1)[:, :, :tokens]
    if batch > 1:
        indices[1] = indices[1].flip(0)
    indices = indices.transpose(-2, -1).contiguous().transpose(-2, -1)

    def rand(*shape: int) -> Tensor:
        # All three implementations see exactly the same quantized operands.
        operand_dtype = torch.float32 if backend and len(shape) == 1 else dtype
        return torch.randn(*shape, dtype=operand_dtype).double().requires_grad_()

    query, qr = rand(batch, heads, tokens, dim), rand(batch, heads, tokens, rope)
    local, lr = rand(batch, kv_heads, tokens, dim), rand(batch, kv_heads, tokens, rope)
    sparse, sr = rand(batch, kv_heads, pool, dim), rand(batch, kv_heads, pool, rope)
    if dtype == torch.bfloat16 and group == 1:
        # Physical aliasing does not imply shared routes. Compare individual head gradients too.
        local, lr, sparse, sr = (p[:, :1].expand_as(p).detach().requires_grad_() for p in (local, lr, sparse, sr))
    sink = rand(heads)
    leaves = (query, local, sparse, sink)
    if rope:
        leaves += (qr, lr, sr)
    if separate:
        lv, sv = rand(batch, kv_heads, tokens, val), rand(batch, kv_heads, pool, val)
        leaves += (lv, sv)
    else:
        lv, sv = local, sparse
    scale = (dim + rope) ** -0.5 if backend else 0.4
    options = {"sliding_window_size": 2, "scale": scale, "cu_seqlens": cu_q, "cu_seqlens_k": cu_k}
    grad = rand(batch, heads, tokens, sv.shape[-1]).detach()
    if packed:
        with torch.no_grad():
            for x in (query, qr, local, lr, grad):
                x[:, :, live:] = torch.nan

    def run(operands: tuple[Tensor, ...], impl: str) -> tuple[Tensor, ...]:
        q, lk, sk, bias = operands[:4]
        local_v, sparse_v = operands[-2:] if separate else (None, None)
        out, aux = gather_attn(
            (q, operands[4]) if rope else q,
            (lk, operands[5]) if rope else lk,
            (sk, operands[6]) if rope else sk,
            indices,
            bias,
            local_v=local_v,
            sparse_v=sparse_v,
            impl=impl,
            kernel_options={"backend": backend, "autotune": False} if backend else None,
            return_aux=LSE,
            **options,
        )
        return _gradients(out, aux.lse, operands, grad.to(q), live)

    result = run(leaves, "reference")
    oracle, decomposed = [], []
    for j in range(kv_heads):
        selected = indices[:, j]
        hs = slice(j * group, (j + 1) * group)
        js = slice(j, j + 1)
        output, aux = gather_attn(
            (query[:, hs], qr[:, hs]) if rope else query[:, hs],
            (local[:, js], lr[:, js]) if rope else local[:, js],
            (sparse[:, js], sr[:, js]) if rope else sparse[:, js],
            selected,
            sink[hs],
            local_v=lv[:, js] if separate else None,
            sparse_v=sv[:, js] if separate else None,
            impl="reference",
            return_aux=LSE,
            **options,
        )
        decomposed.append((output, aux.lse))
        for h in range(hs.start, hs.stop):
            # Concatenating rotary channels makes the oracle's dot independent of the split Q/K path.
            oracle.append(
                gather_attn_oracle(
                    torch.cat((query, qr), -1)[:, h : h + 1, :live],
                    torch.cat((local, lr), -1)[:, js, :live],
                    torch.cat((sparse, sr), -1)[:, js],
                    selected[:, :live],
                    sink[h : h + 1],
                    local_v=lv[:, js, :live],
                    sparse_v=sv[:, js],
                    **options,
                )
            )
    for pieces, dout in ((oracle, grad[:, :, :live]), (decomposed, grad)):
        out, lse = (torch.cat(part, 1) for part in zip(*pieces))
        torch.testing.assert_close(result, _gradients(out, lse, leaves, dout, live), atol=1e-12, rtol=1e-12)

    if backend:

        def on_device(x: Tensor) -> Tensor:
            y = x.detach().to(device="cuda", dtype=torch.float32 if x is sink else dtype)
            if x.ndim == 4 and x.stride(1) == 0:
                y = y[:, :1].expand_as(y)
            return y.requires_grad_()

        operands = tuple(map(on_device, leaves))
        indices = indices.cuda()
        if packed:
            options.update(cu_seqlens=cu_q.cuda(), cu_seqlens_k=cu_k.cuda())
        _assert_routed_training_close(
            run(operands, "fused"),
            run(operands, "reference"),
            result,
            (dim + rope, indices.shape[-1] + 2, heads * tokens),
        )


def _assert_routed_training_close(
    actual: tuple[Tensor, ...], eager: tuple[Tensor, ...], exact: tuple[Tensor, ...], reductions: tuple[int, ...]
) -> None:
    for i, (got, low, high) in enumerate(zip(actual, eager, exact, strict=True)):
        high = high.to(got.device)
        if i == 1:  # LSE has no low-precision intermediate.
            torch.testing.assert_close(got, high.float(), rtol=1e-5, atol=1e-5)
        else:
            # Quantized P in forward; backward also uses saved O in delta and rounds dS for MMA.
            assert_matches_low_precision_eager(
                got,
                low,
                high,
                reductions,
                quantized_intermediates=1 if i == 0 else 3,
                intermediate_dtype=actual[0].dtype,
                max_output_roundings=len(reductions),
            )


def test_triton_routed_fp16_combined_pool():
    """Local and sparse contributions to the same leaf must be summed before the FP16 cast."""
    skip_unsupported("triton")
    q = torch.zeros(1, 2, 5, 16, device="cuda", dtype=torch.float16)
    kv = torch.zeros_like(q, requires_grad=True)
    ids = torch.full((1, 2, 5, 2), -1, device=q.device, dtype=torch.int32)
    ids[:, 0, 2:] = 0
    ids[:, 1, 2:] = 1
    out = gather_attn(q, kv, kv, ids, sliding_window_size=2, kernel_options={"backend": "triton", "autotune": False})
    grad = torch.full_like(q, 8)
    grad[:, 0, :2] = 65504
    grad[:, 0, 2:] = -65504
    # Head 0, key 0: local +1.5 * 65504 cancels sparse -1.5 * 65504 exactly.
    (dkv,) = torch.autograd.grad(out, kv, grad)
    expected = kv.new_tensor([[0, 16376, -32752, -32752, -16376], [12, 18, 4, 4, 2]])
    torch.testing.assert_close(dkv, expected[None, :, :, None].expand_as(dkv), rtol=0, atol=0)


def test_gather_route_isolation_and_fullgraph():
    torch.manual_seed(238)
    group = 65
    q = torch.randn(1, 2 * group, 4, 5, dtype=torch.float64, requires_grad=True)
    k = torch.randn(1, 2, 6, 5, dtype=torch.float64, requires_grad=True)
    v = torch.randn(1, 2, 6, 3, dtype=torch.float64, requires_grad=True)
    sink = torch.randn(2 * group, dtype=torch.float64, requires_grad=True)
    grad = torch.randn(1, 2 * group, 4, 3, dtype=torch.float64)
    # Duplicate keys straddling both 32- and 128-slot tile boundaries.
    indices = torch.full((1, 2, 4, 130), -1, dtype=torch.int32)
    indices[..., [0, 31, 32, 127, 128]] = torch.tensor([1, 2, 2, 3, 3], dtype=torch.int32)

    def run(call):
        out, aux = call(
            q,
            None,
            k,
            indices,
            sink,
            sparse_v=v,
            sliding_window_size=0,
            impl="reference",
            return_aux=LSE,
        )
        return _gradients(out, aux.lse, (q, k, v, sink), grad, 4)

    before = run(gather_attn)
    compiled = torch.compile(gather_attn, backend="eager", fullgraph=True, dynamic=True)
    torch.testing.assert_close(run(compiled), before)
    indices[:, 1, :, 0] = 5
    after = run(compiled)
    _assert_route_isolation(before, after)


def _assert_route_isolation(before: tuple[Tensor, ...], after: tuple[Tensor, ...]) -> None:
    for a, b in zip(before, after, strict=True):
        axis = 0 if a.ndim == 1 else 1
        first, second = a.chunk(2, dim=axis)
        other_first, other_second = b.chunk(2, dim=axis)
        torch.testing.assert_close(first, other_first, atol=0, rtol=0)
        assert not torch.equal(second, other_second)


@pytest.mark.parametrize("backend", [None, "cute", "triton"])
@pytest.mark.parametrize("with_sink", [False, True])
def test_empty_and_invalid_slots(backend, with_sink):
    if backend:
        skip_unsupported(backend)
    q = torch.ones(
        1,
        2,
        1,
        64,
        device="cuda" if backend else "cpu",
        dtype=torch.bfloat16 if backend else torch.float32,
        requires_grad=True,
    )
    kv = torch.full_like(q, torch.nan, requires_grad=True)
    sink = torch.tensor([0.5, 1.0], device=q.device, requires_grad=True) if with_sink else None
    for width in (0, 1):
        indices = torch.full((1, 2, 1, width), -1, dtype=torch.int32, device=q.device)
        out, aux = gather_attn(
            q,
            None,
            kv,
            indices,
            sink,
            sliding_window_size=0,
            impl="fused" if backend else "reference",
            kernel_options={"backend": backend} if backend else None,
            return_aux=LSE,
        )
        expected_lse = torch.full((2,), -torch.inf, device=q.device) if sink is None else sink
        torch.testing.assert_close(aux.lse.flatten(), expected_lse)
        leaves = (q, kv, sink) if with_sink else (q, kv)
        for x in (out, *torch.autograd.grad(out.sum(), leaves)):
            torch.testing.assert_close(x, torch.zeros_like(x))


@pytest.mark.parametrize(
    "source,window,kv_heads",
    [("shared", 2, 2), ("shared", 0, 2), ("separate", 2, 2), ("alias", 2, 2), ("shared", 2, 1)],
)
def test_paged_routes_against_expanded_gather(source, window, kv_heads):
    torch.manual_seed(97)
    heads = 3 * kv_heads
    query = torch.randn(3, heads, 5, dtype=torch.float64)
    sink = torch.randn(heads, dtype=torch.float64)

    def cache(table):
        return PagedKV(
            torch.randn(4, 2, kv_heads, 5, dtype=torch.float64),
            torch.randn(4, 2, kv_heads, 3, dtype=torch.float64),
            torch.tensor([table], dtype=torch.int32),
        )

    kv = cache([2, 0, 3, 1])
    window_kv = {"shared": None, "separate": cache([3, 2, 1, 0]), "alias": kv}[source]
    indices = torch.tensor(
        [[[1, -1, 0, 0], [0, 0, 1, 3]], [[2, 1, 0, 0], [1, 2**31 - 1, 0, 1]], [[0] * 4] * 2], dtype=torch.int32
    )[:, :kv_heads]
    lengths = torch.tensor([[3, 7], [-1, 0], [0, 0]], dtype=torch.int32)[:, :kv_heads].contiguous()
    if window == 0:
        lengths = lengths[:, 0].contiguous()
    elif source == "alias":
        lengths = None
    out, aux = paged_sparse_decode(
        query,
        kv,
        indices,
        torch.tensor([0, 2], dtype=torch.int32),
        torch.tensor([7], dtype=torch.int32),
        index_block_size=2,
        window_size=window,
        window_kv=window_kv,
        topk_length=lengths,
        attention_sink=sink,
        impl="reference",
        return_aux=LSE,
    )

    # Translate the physical pages once to two contiguous logical pools and append window IDs by hand.
    def logical(pool, j):
        def unpage(x):
            return x[pool.block_table[0].long(), :, j].flatten(0, 1)

        return unpage(pool.key_cache), unpage(pool.value_cache)

    for h in range(heads):
        j = h // 3
        keys, values = logical(kv, j)
        wk, wv = logical(kv if window_kv is None else window_kv, j)
        rows = []
        for t, position in enumerate((5, 6)):
            budget = indices.shape[-1] if lengths is None else int(lengths[t] if lengths.ndim == 1 else lengths[t, j])
            blocks = indices[t, j].tolist()[: max(0, budget)]
            boundary = position + 1 - window
            if window_kv is None:
                boundary -= boundary % 2
            limit = boundary if window_kv is None else len(keys)
            entries = [2 * b + i for b in blocks for i in range(2) if 0 <= 2 * b + i < limit]
            entries.extend(len(keys) + i for i in range(boundary, position + 1))
            rows.append(entries + [-1] * (12 - len(entries)))
        expected, stats = gather_attn(
            query[None, None, :2, h],
            None,
            torch.cat((keys, wk))[None, None],
            torch.tensor([rows]),
            sink[h : h + 1],
            sparse_v=torch.cat((values, wv))[None, None],
            sliding_window_size=0,
            impl="reference",
            return_aux=LSE,
        )
        torch.testing.assert_close(out[:2, h], expected[0, 0])
        torch.testing.assert_close(aux.lse[:2, h], stats.lse[0, 0].float())


@pytest.mark.parametrize("source,window", [("shared", 0), ("shared", 5), ("separate", 5), ("alias", 5)])
@pytest.mark.parametrize("backend", ["cute", "triton"])
def test_routed_batch_invariant_bits(source, window, backend):
    """Map each routed prefix to an ordered logical token stream, including partial tails."""
    tied_mha = backend == "triton" and source == "shared"
    if backend == "triton" and not tied_mha:
        _require_triton_grouped()
    else:
        skip_unsupported(backend)
    options = {"backend": backend, "batch_invariant": True}
    inputs = make_paged_sparse_decode_inputs(
        [519],
        [3],
        heads=2 if tied_mha else 6,
        kv_heads=2,
        head_dim=192 if backend == "cute" else 128,
        head_dim_v=128,
        latent_values=tied_mha,
        page_size=13,
        index_block_size=4,
        topk=137,
        window_size=window,
        attention_sink=True,
        compress_ratio=2 if source == "separate" else 1,
        window_page_size=7,
    )
    kv = inputs["kv"]
    if source == "alias":
        inputs["window_kv"] = kv
    window_kv = inputs["window_kv"]
    blocks = inputs["indices"].cpu()
    blocks = torch.stack((blocks, blocks.flip(-1)), dim=1)
    blocks[:, 0, :4] = blocks.new_tensor([1, -1, 1, 129])
    blocks[:, 1, :4] = blocks.new_tensor([2, 2, 68, 2**31 - 1])
    lengths = blocks.new_tensor([[137, 3], [0, 32], [-1, 200]])
    if window == 0:
        lengths = lengths[:, 0].contiguous()
    inputs.update(indices=blocks.cuda(), topk_length=lengths.cuda())
    out, aux = paged_sparse_decode(**inputs, kernel_options=options, return_aux=LSE)

    def logical(pool: PagedKV) -> tuple[Tensor, Tensor]:
        pages = pool.block_table[0].long()
        return tuple(t[pages].flatten(0, 1).transpose(0, 1) for t in (pool.key_cache, pool.value_cache))

    key, value = logical(kv)
    wk, wv = logical(kv if window_kv is None else window_kv)
    selected = blocks.new_full((1, 2, 3, blocks.shape[-1] * 4 + window + 3), -1)
    for row, position in enumerate((516, 517, 518)):
        start = position + 1 - window
        if window_kv is None:
            start -= start % 4
        limit = start if window_kv is None else key.shape[1]
        for j in range(2):
            budget = int(lengths[row] if lengths.ndim == 1 else lengths[row, j])
            prefix = blocks[row, j, : max(budget, 0)].tolist()
            entries = [4 * b + i for b in prefix for i in range(4) if 0 <= 4 * b + i < limit]
            entries.extend(key.shape[1] + i for i in range(start, position + 1))
            selected[0, j, row, : len(entries)] = selected.new_tensor(entries)
    expected, stats = gather_attn(
        inputs["query"].transpose(0, 1)[None],
        None,
        torch.cat((key, wk), dim=1)[None],
        selected.cuda(),
        inputs["attention_sink"],
        sparse_v=None if tied_mha else torch.cat((value, wv), dim=1)[None],
        sliding_window_size=0,
        kernel_options=options,
        return_aux=LSE,
    )
    for actual, reference in ((out, expected), (aux.lse, stats.lse)):
        assert torch.equal(actual.view(torch.uint8), reference[0].transpose(0, 1).contiguous().view(torch.uint8))


@pytest.mark.parametrize("paged", [False, True])
def test_invalid_routes_and_prefixes(paged):
    def call(indices, lengths=None, impl="reference"):
        if paged:
            keys = torch.ones(1, 5, 2, 4)
            cache = PagedKV(keys, keys, torch.tensor([[0]], dtype=torch.int32))
            return paged_sparse_decode(
                torch.ones(5, 6, 4),
                cache,
                indices,
                torch.tensor([0, 5], dtype=torch.int32),
                torch.tensor([5], dtype=torch.int32),
                topk_length=lengths,
                impl=impl,
            )
        return gather_attn(
            torch.ones(1, 6, 5, 4),
            None,
            torch.ones(1, 2, 5, 4),
            indices,
            sliding_window_size=0,
            impl=impl,
        )

    def routed(j):
        return torch.zeros((5, j, 3) if paged else (1, j, 5, 3), dtype=torch.int32)

    indices = routed(2)
    for malformed in (indices.unsqueeze(-1), routed(1), routed(3), routed(6), indices.transpose(-3, -2)):
        with pytest.raises(ValueError, match="indices must have shape"):
            call(malformed)
    with pytest.raises(ValueError, match="CUDA|SM100"):
        call(indices, impl="fused")
    if not paged:
        return
    lengths = indices[..., 0].contiguous()
    with pytest.raises(ValueError, match="topk_length must have shape"):
        call(indices.select(1, 0), lengths)
    with pytest.raises(TypeError, match="topk_length must be int32"):
        call(indices, lengths.long())
    with pytest.raises(ValueError, match="topk_length must be contiguous"):
        call(indices, indices[..., 0])
    with pytest.raises(ValueError, match="same device"):
        call(indices, lengths.to("meta"))


@pytest.mark.parametrize("cap", [(10, 0), (10, 3), (10, 7), (9, 0)], ids=["sm100", "sm103", "sm107", "sm90"])
@pytest.mark.parametrize("batch_invariant", [False, True])
def test_routed_fake_dispatch(monkeypatch, cap, batch_invariant):
    monkeypatch.setattr(arch, "cutedsl_targets_rubin", lambda: True)
    monkeypatch.setattr(_warpdrive_routing, "device_runs_sm100_kernels", lambda device: arch.runs_sm100_kernels(cap))

    def call(paged, backend, *, dim=128, dtype=torch.bfloat16):
        options = {"batch_invariant": batch_invariant}
        if backend:
            options["backend"] = backend
        # Expanded MHA is eligible for a shared-list specialization only with shared indices.
        query = torch.empty(5, 2, dim, device="cuda", dtype=dtype)
        keys = torch.empty(1, 8, 1, dim, device="cuda", dtype=dtype).expand(-1, -1, 2, -1)
        ids = torch.empty(5, 2, 3, device="cuda", dtype=torch.int32)
        if paged:
            kv = PagedKV(keys, keys, ids.new_empty((1, 1)))
            return paged_sparse_decode(
                query,
                kv,
                ids,
                ids.new_empty(2),
                ids.new_empty(1),
                topk_length=ids.new_empty((5, 2)),
                kernel_options=options,
                return_aux=LSE,
            )
        return gather_attn(
            query.transpose(0, 1).unsqueeze(0),
            None,
            keys.transpose(1, 2),
            ids.transpose(0, 1).unsqueeze(0),
            sliding_window_size=0,
            kernel_options=options,
            return_aux=LSE,
        )

    with FakeTensorMode():
        for paged in (False, True):
            for backend in (None, "triton", "cute"):
                if backend == "cute" and not arch.runs_sm100_kernels(cap):
                    with pytest.raises(ValueError, match="SM100"):
                        call(paged, backend)
                    continue
                out, aux = call(paged, backend)
                assert out.shape == ((5, 2, 128) if paged else (1, 2, 5, 128))
                assert out.transpose(1, 2).is_contiguous() if backend == "cute" and not paged else out.is_contiguous()
                assert aux.lse.shape == out.shape[:-1] and aux.lse.dtype == torch.float32
                if backend == "cute":
                    with pytest.raises(ValueError, match="head_dim"):
                        call(paged, backend, dim=32)
                    with pytest.raises(ValueError, match="bfloat16"):
                        call(paged, backend, dtype=torch.float16)
                else:
                    narrow, _ = call(paged, backend, dim=32, dtype=torch.float16)
                    assert narrow.is_contiguous() and narrow.dtype == torch.float16 and narrow.shape[-1] == 32


@pytest.mark.parametrize("backend,batch_invariant", [("cute", False), ("cute", True), ("triton", True)])
def test_routed_paged_capacity_guards(monkeypatch, backend, batch_invariant):
    """Limits apply per route, not to the product of all routes' expanded widths."""
    monkeypatch.setattr(_warpdrive_routing, "device_runs_sm100_kernels", lambda device: True)
    with FakeTensorMode():
        query = torch.empty(1, 2, 64, device="cuda", dtype=torch.bfloat16)
        cache = query[None]
        metadata = torch.empty(2, device="cuda", dtype=torch.int32)
        kv = PagedKV(cache, cache, metadata.view(1, 2))
        indices = metadata.new_empty((1, 2, 65536))
        kwargs = {"kernel_options": {"backend": backend, "batch_invariant": batch_invariant}}
        paged_sparse_decode(query, kv, indices, metadata, metadata[:1], index_block_size=16384, **kwargs)
        with pytest.raises(ValueError, match="int32"):
            paged_sparse_decode(query, kv, indices, metadata, metadata[:1], index_block_size=32768, **kwargs)


def _nsa_inputs(tokens: int, width: int) -> tuple[Tensor, Tensor, Tensor, Tensor, Tensor]:
    def rand(*shape: int) -> Tensor:
        return torch.randn(*shape, device="cuda", dtype=torch.bfloat16)

    q, k, v = rand(1, 64, tokens, 192), rand(1, 4, 37, 192), rand(1, 4, 37, 128)
    indices = torch.randint(37, (1, 4, tokens, width), dtype=torch.int32, device="cuda")
    # Force different block counts (including 0) for different routes of the same query.
    indices[:, 0] = -1
    indices[:, 1, :, 1:] = -1
    indices[:, 2, :, ::2] = -1
    return q, k, v, indices, torch.randn(64, device="cuda")


@pytest.mark.parametrize("permuted", [False, True], ids=["compact", "permuted"])
def test_routed_gather_opcheck(permuted, deterministic_algorithms):
    skip_unsupported("cute")
    torch.manual_seed(84)
    q, k, v, ids, sink = _nsa_inputs(7, 13)

    def layout(x: Tensor) -> Tensor:
        return x.movedim(1, -1).contiguous().movedim(-1, 1) if permuted else x

    q, k, v, ids = map(layout, (q, k, v, ids))
    inputs = (q, k, None, ids)
    meta = (sink, None, None)
    schedule = (0, False, 192**-0.5)
    backend = ("cute", True, None, None, None, v)
    flags = {"autotune": False}
    fwd_args = (*inputs, *meta, *schedule, True, *backend)
    torch.library.opcheck(_gather_attn_fwd_op, fwd_args, flags)
    out, lse, tape = _gather_attn_fwd_op(*fwd_args, **flags)
    assert out.transpose(1, 2).is_contiguous()
    assert len(tape) == 2
    for stat in (lse, *tape):
        assert stat.shape == q.shape[:3] and stat.dtype == torch.float32 and stat.is_contiguous()
    dout = layout(torch.randn(out.shape, device=out.device, dtype=out.dtype))
    bwd_args = (*inputs, tape, *meta, out, lse, dout, *schedule, *backend)
    torch.library.opcheck(_gather_attn_bwd_op, bwd_args, flags)
    assert _gather_attn_bwd_op(*bwd_args, **flags)[0].is_contiguous()
    for selection, bi in ((ids, True), (ids[..., :0], False)):
        _, _, state = _gather_attn_fwd_op(
            q, k, None, selection, *meta, *schedule, True, *backend, batch_invariant=bi, **flags
        )
        assert state == []


@pytest.mark.parametrize(
    "group,permuted,topk", [(1, False, 13), (1, True, 13), (1, False, 0), (3, False, 13), (3, True, 13)]
)
def test_triton_routed_gather_opcheck(group, permuted, topk, deterministic_algorithms):
    """MHA saves a CSR per route even with a local-only window; GQA rebuilds its inverse."""
    if group > 1:
        _require_triton_grouped()
    else:
        skip_unsupported("triton")
    torch.manual_seed(84)
    batch, routes, tokens, dim, keys = 2, 2, 7, 64, 37
    heads = routes * group

    def layout(x: Tensor) -> Tensor:
        # Grouped pools must retain unit inner strides, even when head and time axes are swapped.
        return x.transpose(1, 2).contiguous().transpose(1, 2) if permuted else x

    def rand(h: int, length: int) -> Tensor:
        return layout(torch.randn(batch, h, length, dim, device="cuda", dtype=torch.bfloat16))

    q, k, local = rand(heads, tokens), rand(routes, keys), rand(routes, tokens)
    values = (rand(routes, keys), rand(routes, tokens)) if group > 1 else (None, None)
    ids = layout(torch.randint(-1, keys, (batch, routes, tokens, topk), device="cuda", dtype=torch.int32))
    inputs = (q, k, local, ids)
    meta = (torch.randn(heads, device="cuda"), None, None)
    schedule = (2, False, dim**-0.5)
    backend = ("triton", True, None, None, None, *values)
    flags = {"autotune": False}
    fwd_args = (*inputs, *meta, *schedule, True, *backend)
    torch.library.opcheck(_gather_attn_fwd_op, fwd_args, flags)
    out, lse, tape = _gather_attn_fwd_op(*fwd_args, **flags)
    assert out.is_contiguous() and lse.is_contiguous()
    if group > 1:
        assert tape == [None, None]
    else:
        queries, offsets = tape
        assert queries.shape == (batch * routes, tokens * topk) and queries.dtype == torch.int32
        assert offsets.shape == (batch * routes, keys + 1) and offsets.dtype == torch.int32
        if topk == 0:
            assert torch.count_nonzero(offsets) == 0
    bwd_args = (*inputs, tape, *meta, out, lse, rand(heads, tokens), *schedule, *backend)
    torch.library.opcheck(_gather_attn_bwd_op, bwd_args, flags)


@pytest.mark.parametrize("width,offset_dtype", [(2**14, torch.int32), (2**16, torch.int64)])
def test_triton_routed_csr_offset_width(width, offset_dtype):
    """CSR offsets are domain-relative, even when the flat map has more than INT32_MAX slots."""
    with FakeTensorMode():
        tokens = 2**15
        q = torch.empty(2, 2, tokens, 64, device="cuda", dtype=torch.bfloat16)
        k = q.new_empty((2, 2, 37, 64))
        ids = q.new_empty((2, 2, tokens, width), dtype=torch.int32)
        _, _, (queries, offsets) = _gather_attn_fwd_op(
            q, k, None, ids, None, None, None, 0, False, 0.125, True, "triton", autotune=False
        )
        assert queries.shape == (4, tokens * width) and queries.dtype == torch.int32
        assert offsets.shape == (4, 38) and offsets.dtype == offset_dtype


def test_routed_gather_nsa_and_cache_reuse():
    skip_unsupported("cute")
    from attn_gym.sparse import _warpdrive_batch_invariant as wbi
    from attn_gym.sparse.gather_attn.impl import warpdrive_general_bwd as bwd

    torch.manual_seed(108)
    wbi.compile_batch_invariant_attn.cache_clear()
    bwd.compile_sparse_general_bwd.cache_clear()
    for tokens, width in ((1, 1), (16, 16), (5, 259)):
        q, k, v, ids, sink = _nsa_inputs(tokens, width)
        leaves = (q, k, v, sink)
        for leaf in leaves:
            leaf.requires_grad_()
        out, aux = gather_attn(
            q, None, k, ids, sink, sparse_v=v, sliding_window_size=0, kernel_options={"backend": "cute"}, return_aux=LSE
        )
        grad = torch.randn_like(out)
        actual = _gradients(out, aux.lse, leaves, grad, tokens)
        _check_sparse_only(actual, q, k, v, ids, sink, grad)
    for compile_fn in (wbi.compile_batch_invariant_attn, bwd.compile_sparse_general_bwd):
        assert compile_fn.cache_info().currsize == 1


def _check_sparse_only(
    actual: tuple[Tensor, ...], q: Tensor, k: Tensor, v: Tensor, ids: Tensor, sink: Tensor, grad: Tensor
) -> None:
    def reference(dtype: torch.dtype) -> tuple[Tensor, ...]:
        query, key, value = (x.detach().to(dtype).requires_grad_() for x in (q, k, v))
        bias = sink.detach().to(dtype=torch.float64 if dtype == torch.float64 else torch.float32).requires_grad_()
        ref, aux = gather_attn(
            query, None, key, ids, bias, sparse_v=value, sliding_window_size=0, impl="reference", return_aux=LSE
        )
        return _gradients(ref, aux.lse, (query, key, value, bias), grad.to(dtype), query.shape[2])

    _assert_routed_training_close(
        actual,
        reference(torch.bfloat16),
        reference(torch.float64),
        (q.shape[-1], ids.shape[-1], q.shape[1] * q.shape[2]),
    )


@pytest.mark.usefixtures("fresh_compile_cache")
@pytest.mark.parametrize("warn_only", [False, True], ids=["strict", "warn_only"])
@pytest.mark.parametrize("backend", ["cute", "triton"])
def test_route_isolation_compile_and_replay(request, backend, warn_only):
    """Head tiles per route must share a list and ordered dKV destinations across replays."""
    if backend == "triton":
        _require_triton_grouped()
        # More 32-key tiles than slots forces the global-sort inverse under determinism.
        dim, pool = 64, 4481
        options = {"backend": "triton", "autotune": False}
    else:
        skip_unsupported("cute")
        dim, pool = 128, 23
        options = None  # Unequal widths must select CuTe automatically.
    from torch._dynamo.testing import CompileCounterWithBackend

    torch.manual_seed(238)
    counter = CompileCounterWithBackend("inductor")
    compiled = torch.compile(gather_attn, backend=counter, fullgraph=True, dynamic=True)
    group = 65

    def rand(*shape: int) -> Tensor:
        return torch.randn(*shape, device="cuda", dtype=torch.bfloat16, requires_grad=True)

    def step(call=gather_attn):
        # Use the same storage but keep AccumulateGrad nodes local to the calling stream.
        leaves = tuple(x.detach().requires_grad_() for x in (q, k, v, sink))
        query, key, value, bias = leaves
        out, aux = call(
            query, None, key, ids, bias, sparse_v=value, sliding_window_size=0, kernel_options=options, return_aux=LSE
        )
        return _gradients(out, aux.lse, leaves, grad, tokens)

    initial_frames = None
    for tokens, width in ((7, 137), (11, 139)):
        q = rand(1, 2 * group, tokens, dim)
        k, v = rand(1, 2, pool, dim), rand(1, 2, pool, 64)
        sink = torch.randn(2 * group, device="cuda", requires_grad=True)
        grad = rand(1, 2 * group, tokens, 64).detach()
        ids = torch.randint(pool, (1, 2, tokens, width), device="cuda", dtype=torch.int32)
        ids[..., [0, 31, 32, 127, 128]] = ids.new_tensor([1, 2, 2, 3, 3])
        if not torch.are_deterministic_algorithms_enabled():
            _check_sparse_only(step(), q, k, v, ids, sink, grad)
        out, aux = gather_attn(
            q, None, k, ids, sink, sparse_v=v, sliding_window_size=0, kernel_options=options, return_aux=LSE
        )
        # Determinism is selected at backward launch, not when the tape is built.
        prev_det = torch.are_deterministic_algorithms_enabled()
        prev_warn = torch.is_deterministic_algorithms_warn_only_enabled()
        request.addfinalizer(lambda d=prev_det, w=prev_warn: torch.use_deterministic_algorithms(d, warn_only=w))
        torch.use_deterministic_algorithms(True, warn_only=warn_only)
        before = _gradients(out, aux.lse, (q, k, v, sink), grad, tokens)
        _check_sparse_only(before, q, k, v, ids, sink, grad)
        torch.testing.assert_close(step(compiled), before, rtol=0, atol=0)
        if initial_frames is None:
            initial_frames = counter.frame_count
            assert initial_frames > 0
        else:
            assert counter.frame_count == initial_frames
    for a, b in zip(before, step(), strict=True):
        assert torch.equal(a.contiguous().view(torch.uint8), b.contiguous().view(torch.uint8))

    stream = torch.cuda.Stream()
    stream.wait_stream(torch.cuda.current_stream())
    with torch.cuda.stream(stream):
        step()
    torch.cuda.current_stream().wait_stream(stream)
    graph = torch.cuda.CUDAGraph()
    with torch.cuda.graph(graph, stream=stream):
        captured = step()
    # Only route 1 loses a block. Neither route 0's data nor its channel epochs change.
    ids[:, 1, :, 1:] = -1
    ids[:, 1, :, 0] = 5
    graph.replay()
    after = step()
    torch.testing.assert_close(captured, after, rtol=0, atol=0)
    _assert_route_isolation(before, after)
    # Reuse the same graph with the two routing lists exchanged in place.
    ids.copy_(ids.flip(1))
    graph.replay()
    torch.testing.assert_close(captured, step(), rtol=0, atol=0)

    # A strided input must not be replaced on the tape by a private copy.
    ids = ids.transpose(-1, -2).contiguous().transpose(-1, -2)
    out = gather_attn(q, None, k, ids, sparse_v=v, sliding_window_size=0, kernel_options=options)
    ids.zero_()
    with pytest.raises(RuntimeError, match="modified by an inplace operation"):
        torch.autograd.grad(out, q, grad)


@pytest.mark.parametrize("kv_heads", [1, 3], ids=["mqa", "mha"])
def test_explicit_routes_fused_fullgraph(kv_heads):
    """Compile the shared MQA and domain-indexed MHA CSR tapes across token counts."""
    skip_unsupported("triton")
    torch.manual_seed(75)
    compiled = torch.compile(gather_attn, fullgraph=True, dynamic=True)
    for tokens in (11, 17):
        q = torch.randn(1, 3, tokens, 16, device="cuda", requires_grad=True)
        k = torch.randn(1, kv_heads, 19, 16, device="cuda", requires_grad=True)
        indices = torch.tensor([0, -1, 1, 1, 2], device="cuda", dtype=torch.int32).repeat(1, kv_heads, tokens, 1)
        indices[0, :, :, 0] = torch.arange(kv_heads, device="cuda")[:, None]
        opts = {"kernel_options": {"backend": "triton", "autotune": False}, "sliding_window_size": 0, "return_aux": LSE}
        grad = torch.randn_like(q)
        expected, aux = gather_attn(q, None, k, indices[:, 0] if kv_heads == 1 else indices, **opts)
        actual, compiled_aux = compiled(q, None, k, indices, **opts)
        torch.testing.assert_close(
            _gradients(actual, compiled_aux.lse, (q, k), grad, tokens),
            _gradients(expected, aux.lse, (q, k), grad, tokens),
        )


def test_paged_explicit_mqa_routes_fused():
    skip_unsupported("triton")
    torch.manual_seed(10)
    q = torch.randn(2, 3, 16, device="cuda", dtype=torch.bfloat16)
    k = torch.randn(1, 8, 1, 16, device="cuda", dtype=q.dtype)
    kv = PagedKV(k, k, torch.tensor([[0]], dtype=torch.int32, device="cuda"))
    indices = torch.tensor([[1, 2], [3, 4]], dtype=torch.int32, device="cuda")
    lengths = indices.new_tensor([1, 2])
    cu_q, used = indices.new_tensor([0, 2]), indices.new_tensor([7])
    shared = paged_sparse_decode(q, kv, indices, cu_q, used, topk_length=lengths)
    routed = paged_sparse_decode(q, kv, indices[:, None], cu_q, used, topk_length=lengths[:, None])
    torch.testing.assert_close(routed, shared, rtol=0, atol=0)


def _routed_decode_inputs(rows: int, topk: int, *, separate: bool = False) -> dict:
    inputs = make_paged_sparse_decode_inputs(
        [519, 283],
        [rows // 2, rows - rows // 2],
        heads=6,
        kv_heads=2,
        head_dim=128,
        page_size=13,
        index_block_size=4,
        topk=topk,
        window_size=5,
        attention_sink=True,
        compress_ratio=2 if separate else 1,
        window_page_size=7,
    )
    # Keep K contiguous but put requests, not routes, next to each other in storage.
    ids = inputs["indices"]
    ids = torch.stack((ids, ids.roll(3, -1))).transpose(0, 1)
    ids[:, 0, :4] = ids.new_tensor([1, -1, 1, 129])
    ids[:, 1, :4] = ids.new_tensor([2, 2, 2**31 - 1, 0])
    lengths = torch.stack((inputs["topk_length"], inputs["topk_length"] // 2), dim=1)
    lengths[:3] = ids.new_tensor([[topk + 1, 3], [0, 33], [-1, 1]])
    inputs.update(indices=ids, topk_length=lengths)
    return inputs


@pytest.mark.parametrize(
    "splits,source,budget",
    [
        (1, "shared", "routed"),
        (3, "shared", "shared"),
        (1, "separate", "shared"),
        (3, "separate", "routed"),
        (3, "alias", None),
    ],
)
def test_triton_routed_paged_decode(splits, source, budget, monkeypatch):
    skip_unsupported("triton")
    from attn_gym.sparse.paged_decode.impl import triton

    monkeypatch.setattr(triton, "_choose_splits", lambda *args: splits)
    inputs = _routed_decode_inputs(7, 137, separate=source == "separate")
    if source == "alias":
        inputs["window_kv"] = inputs["kv"]
    if budget is None:
        inputs["topk_length"] = None
    elif budget == "shared":
        inputs["topk_length"] = inputs["topk_length"][:, 0].contiguous()
    out, aux = paged_sparse_decode(**inputs, kernel_options={"backend": "triton"}, return_aux=LSE)

    def widen(x):
        if isinstance(x, PagedKV):
            return PagedKV(x.key_cache.double(), x.value_cache.double(), x.block_table)
        return x.double() if isinstance(x, Tensor) and x.is_floating_point() else x

    exact, stats = paged_sparse_decode(**{k: widen(v) for k, v in inputs.items()}, impl="reference", return_aux=LSE)
    eager = paged_sparse_decode(**inputs, impl="reference")
    # Round P once for the value dot; split accumulation and LSE stay in FP32.
    block = inputs["index_block_size"]
    keys = inputs["indices"].shape[-1] * block + inputs["window_size"] + block - 1
    reductions = (inputs["query"].shape[-1], keys, keys, splits)
    assert_matches_low_precision_eager(out, eager, exact, reductions, quantized_intermediates=1)
    torch.testing.assert_close(aux.lse, stats.lse, atol=1e-5, rtol=1e-5)


@pytest.mark.parametrize("permuted", [False, True])
def test_triton_routed_paged_opcheck(permuted):
    skip_unsupported("triton")
    inputs = _routed_decode_inputs(5, 17)
    kv = inputs["kv"]

    def layout(t: Tensor) -> Tensor:
        return t.transpose(0, 1).contiguous().transpose(0, 1) if permuted else t.contiguous()

    inputs["query"] = layout(inputs["query"])
    inputs["indices"] = layout(inputs["indices"])
    inputs["kv"] = PagedKV(layout(kv.key_cache), layout(kv.value_cache), kv.block_table)
    for op in (decode_op, decode_with_lse_op):
        torch.library.opcheck(op, paged_decode_op_args(inputs), {"backend": "triton"})


@pytest.mark.usefixtures("fresh_compile_cache")
@pytest.mark.parametrize("batch_invariant", [False, True])
def test_triton_routed_paged_compile_and_replay(batch_invariant, triton_compiles, monkeypatch):
    skip_unsupported("triton")
    from attn_gym.sparse.paged_decode.impl import triton

    # D128 prefill with >=2048 entries would select CuTe or row-only query tiles for shared lists.
    monkeypatch.setattr(triton, "_choose_splits", lambda *args: 1)
    decode = torch.compile(paged_sparse_decode, fullgraph=True, dynamic=True)
    options = {"batch_invariant": batch_invariant, "backend": "triton"}
    for rows, topk in ((32, 512), (33, 513)):
        inputs = _routed_decode_inputs(rows, topk)
        actual, aux = decode(**inputs, kernel_options=options, return_aux=LSE)
        auto, stats = paged_sparse_decode(**inputs, kernel_options={"batch_invariant": batch_invariant}, return_aux=LSE)
        torch.testing.assert_close((actual, aux.lse), (auto, stats.lse), atol=0, rtol=0)
    assert triton_compiles["_attention" if batch_invariant else "_paged_sparse_decode_kernel"] == 1
    assert triton_compiles["_selection_bitmap_kernel"] == triton_compiles["_query_tile_kernel"] == 0

    stream = torch.cuda.Stream()
    stream.wait_stream(torch.cuda.current_stream())
    with torch.cuda.stream(stream):
        paged_sparse_decode(**inputs, kernel_options=options, return_aux=LSE)
    torch.cuda.current_stream().wait_stream(stream)
    with torch.cuda.graph(graph := torch.cuda.CUDAGraph(), stream=stream):
        out, aux = paged_sparse_decode(**inputs, kernel_options=options, return_aux=LSE)
    for tensor in (inputs["indices"], inputs["topk_length"], inputs["kv"].block_table):
        tensor.copy_(tensor.flip(1))
    inputs["cu_seqlens_q"][1].sub_(3)
    graph.replay()
    expected, stats = paged_sparse_decode(**inputs, kernel_options=options, return_aux=LSE)
    assert not torch.equal(actual, expected)
    torch.testing.assert_close((out, aux.lse), (expected, stats.lse), atol=0, rtol=0)


def test_paged_triton_grid_yz_limit_guard():
    from attn_gym.sparse.paged_decode.impl.routing import triton_unsupported_reason

    with FakeTensorMode():
        q = torch.empty(1, 65536, 16, device="cuda", dtype=torch.bfloat16)
        v = torch.empty(1, 16, 65536, 16, device="cuda", dtype=torch.bfloat16)
        assert "65535" in (triton_unsupported_reason(q, v, 65536) or "")
        assert "65535" in (triton_unsupported_reason(q, v, 65536, register_tile=False) or "")
        q_bi = torch.empty(1, 65536 * 16, 16, device="cuda", dtype=torch.bfloat16)
        v_bi = torch.empty(1, 16, 32768, 16, device="cuda", dtype=torch.bfloat16)
        assert "65535" in (triton_unsupported_reason(q_bi, v_bi, 32768, register_tile=False) or "")


@pytest.mark.parametrize("backend", ["triton", "cute"])
def test_routed_posinf_sink_produces_zero_output_and_posinf_lse(backend):
    skip_unsupported(backend)
    torch.manual_seed(303)
    q = torch.randn(1, 4, 8, 64, device="cuda", dtype=torch.bfloat16)
    k = torch.randn(1, 2, 16, 64, device="cuda", dtype=torch.bfloat16)
    ids = torch.randint(0, 16, (1, 2, 8, 4), device="cuda", dtype=torch.int32)
    sink = torch.tensor([0.5, float("inf"), float("-inf"), float("inf")], device="cuda", dtype=torch.float32)
    ref_out, ref_aux = gather_attn(
        q.double(), None, k.double(), ids, sink.double(), sliding_window_size=0, impl="reference", return_aux=LSE
    )
    out, aux = gather_attn(
        q, None, k, ids, sink, sliding_window_size=0, kernel_options={"backend": backend}, return_aux=LSE
    )
    assert (ref_out[:, [1, 3]] == 0).all() and torch.isposinf(ref_aux.lse[:, [1, 3]]).all()
    assert (out[:, [1, 3]] == 0).all() and torch.isposinf(aux.lse[:, [1, 3]]).all()
    torch.testing.assert_close(out[:, [0, 2]], ref_out[:, [0, 2]].to(out.dtype), atol=2e-2, rtol=2e-2)
    torch.testing.assert_close(aux.lse[:, [0, 2]], ref_aux.lse[:, [0, 2]].float(), atol=2e-2, rtol=2e-2)

    # Paged decode with mixed +inf / finite sinks on routed indices
    inputs = _routed_decode_inputs(4, 8)
    inputs["attention_sink"] = torch.full((inputs["query"].shape[1],), 0.25, device="cuda", dtype=torch.float32)
    inputs["attention_sink"][1::2] = float("inf")
    p_out, p_aux = paged_sparse_decode(**inputs, kernel_options={"backend": backend}, return_aux=LSE)
    assert (p_out[:, 1::2] == 0).all() and torch.isposinf(p_aux.lse[:, 1::2]).all()
    assert torch.isfinite(p_out[:, 0::2]).all() and torch.isfinite(p_aux.lse[:, 0::2]).all()
