"""Per-KV-head selection semantics and paged block-prefix semantics."""

import pytest
import torch
from torch import Tensor
from torch._subclasses.fake_tensor import FakeTensorMode

from attn_gym._backends import arch
from attn_gym.sparse import AuxRequest, PagedKV, _warpdrive_routing, gather_attn, paged_sparse_decode
from attn_gym.sparse.gather_attn.impl.ops import _gather_attn_bwd_op, _gather_attn_fwd_op
from attn_gym.testing.gather_attn import assert_matches_low_precision_eager, gather_attn_oracle, skip_unsupported
from attn_gym.testing.paged_decode import make_paged_sparse_decode_inputs

LSE = AuxRequest(lse=True)


def _gradients(out: Tensor, lse: Tensor, leaves: tuple[Tensor, ...], grad: Tensor, live: int) -> tuple[Tensor, ...]:
    grads = torch.autograd.grad(out, leaves, grad)
    # Token gradients outside the live packed queries are unspecified.
    capacity = leaves[0].shape[2]
    if live != capacity:
        grads = tuple(g[:, :, :live] if g.ndim == 4 and g.shape[2] == capacity else g for g in grads)
    return out[:, :, :live], lse[:, :, :live], *grads


@pytest.mark.parametrize(
    "kv_heads,group,packed,separate,backend",
    [
        (1, 3, False, False, None),
        (2, 1, False, True, None),
        (2, 3, True, True, None),
        (2, 3, True, False, None),
        pytest.param(2, 1, False, False, "cute", id="cute-expanded-mha-tied-rope128"),
        pytest.param(2, 3, True, True, "cute", id="cute-packed-gqa-unequal-rope64"),
    ],
)
def test_gather_per_head_multisets_and_decomposition(kv_heads, group, packed, separate, backend):
    """Compare each gradient to both independent FP64 multisets and legacy shared-row calls."""
    if backend:
        skip_unsupported(backend)
    dim, rope, val = (128, 64 if separate else 128, 64) if backend else (5, 2, 3)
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
    indices = torch.tensor(rows[:kv_heads]).repeat(batch, 1, 2, 1)[:, :, :tokens]
    indices = indices.transpose(-2, -1).contiguous().transpose(-2, -1)

    def rand(*shape: int) -> Tensor:
        # All three implementations see exactly the same quantized operands.
        dtype = torch.float32 if len(shape) == 1 else torch.bfloat16
        return torch.randn(*shape, dtype=dtype if backend else torch.float64).double().requires_grad_()

    query, qr = rand(batch, heads, tokens, dim), rand(batch, heads, tokens, rope)
    local, lr = rand(batch, kv_heads, tokens, dim), rand(batch, kv_heads, tokens, rope)
    sparse, sr = rand(batch, kv_heads, 9, dim), rand(batch, kv_heads, 9, rope)
    if backend and group == 1:
        # Physical aliasing does not imply shared routes. Compare individual head gradients too.
        local, lr, sparse, sr = (p[:, :1].expand_as(p).detach().requires_grad_() for p in (local, lr, sparse, sr))
    sink = rand(heads)
    leaves = (query, qr, local, lr, sparse, sr, sink)
    if separate:
        lv, sv = rand(batch, kv_heads, tokens, val), rand(batch, kv_heads, 9, val)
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
        q, q_r, lk, l_r, sk, s_r, bias, *values = operands
        local_v, sparse_v = values if separate else (None, None)
        out, aux = gather_attn(
            (q, q_r),
            (lk, l_r),
            (sk, s_r),
            indices,
            bias,
            local_v=local_v,
            sparse_v=sparse_v,
            impl=impl,
            kernel_options={"backend": backend} if backend else None,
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
            (query[:, hs], qr[:, hs]),
            (local[:, js], lr[:, js]),
            (sparse[:, js], sr[:, js]),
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
            y = x.detach().to(device="cuda", dtype=torch.float32 if x is sink else torch.bfloat16)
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
        if i == 1:  # LSE has no BF16 intermediate.
            torch.testing.assert_close(got, high.float(), rtol=1e-5, atol=1e-5)
        else:
            # Quantized P in forward; backward also uses saved BF16 O in delta and rounds dS for MMA.
            assert_matches_low_precision_eager(
                got,
                low,
                high,
                reductions,
                quantized_intermediates=1 if i == 0 else 3,
                intermediate_dtype=torch.bfloat16,
                max_output_roundings=len(reductions),
            )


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


@pytest.mark.parametrize("backend", [None, "cute"])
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
def test_routed_batch_invariant_bits(source, window):
    """Map each routed prefix to an ordered logical token stream, including partial tails."""
    skip_unsupported("cute")
    options = {"backend": "cute", "batch_invariant": True}
    inputs = make_paged_sparse_decode_inputs(
        [519],
        [3],
        heads=6,
        kv_heads=2,
        head_dim=192,
        head_dim_v=128,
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
        sparse_v=torch.cat((value, wv), dim=1)[None],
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
            with pytest.raises(ValueError, match="Per-KV-head routing"):
                call(paged, "triton")
            for backend in (None, "cute"):
                if not arch.runs_sm100_kernels(cap):
                    with pytest.raises(ValueError, match="SM100"):
                        call(paged, backend)
                    continue
                out, aux = call(paged, backend)
                assert out.shape == ((5, 2, 128) if paged else (1, 2, 5, 128))
                assert out.is_contiguous() if paged else out.transpose(1, 2).is_contiguous()
                assert aux.lse.shape == out.shape[:-1] and aux.lse.dtype == torch.float32
                with pytest.raises(ValueError, match="head_dim"):
                    call(paged, backend, dim=32)
                with pytest.raises(ValueError, match="bfloat16"):
                    call(paged, backend, dtype=torch.float16)


@pytest.mark.parametrize("batch_invariant", [False, True])
def test_routed_paged_capacity_guards(monkeypatch, batch_invariant):
    """Limits apply per route, not to the product of all routes' expanded widths."""
    monkeypatch.setattr(_warpdrive_routing, "device_runs_sm100_kernels", lambda device: True)
    with FakeTensorMode():
        query = torch.empty(1, 2, 64, device="cuda", dtype=torch.bfloat16)
        cache = query[None]
        metadata = torch.empty(2, device="cuda", dtype=torch.int32)
        kv = PagedKV(cache, cache, metadata.view(1, 2))
        indices = metadata.new_empty((1, 2, 65536))
        kwargs = {"kernel_options": {"batch_invariant": batch_invariant}}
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
def test_cute_route_isolation_compile_and_replay(request):
    """Two head tiles per route must share a list and ordered dKV destinations across replays."""
    skip_unsupported("cute")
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
        out, aux = call(query, None, key, ids, bias, sparse_v=value, sliding_window_size=0, return_aux=LSE)
        return _gradients(out, aux.lse, leaves, grad, tokens)

    initial_frames = None
    for tokens, width in ((7, 137), (11, 139)):
        q = rand(1, 2 * group, tokens, 128)
        k, v = rand(1, 2, 23, 128), rand(1, 2, 23, 64)
        sink = torch.randn(2 * group, device="cuda", requires_grad=True)
        grad = rand(1, 2 * group, tokens, 64).detach()
        ids = torch.randint(23, (1, 2, tokens, width), device="cuda", dtype=torch.int32)
        ids[..., [0, 31, 32, 127, 128]] = ids.new_tensor([1, 2, 2, 3, 3])
        if not torch.are_deterministic_algorithms_enabled():
            _check_sparse_only(step(), q, k, v, ids, sink, grad)
        out, aux = gather_attn(q, None, k, ids, sink, sparse_v=v, sliding_window_size=0, return_aux=LSE)
        # Determinism is selected at backward launch, not when the tape is built.
        request.getfixturevalue("deterministic_algorithms")
        before = _gradients(out, aux.lse, (q, k, v, sink), grad, tokens)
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
    out = gather_attn(q, None, k, ids, sparse_v=v, sliding_window_size=0)
    ids.zero_()
    with pytest.raises(RuntimeError, match="modified by an inplace operation"):
        torch.autograd.grad(out, q, grad)


def test_explicit_mqa_routes_fused_fullgraph():
    """A singleton list axis is a view of the legacy fused inputs."""
    skip_unsupported("triton")
    torch.manual_seed(75)
    compiled = torch.compile(gather_attn, fullgraph=True, dynamic=True)
    for tokens in (11, 17):
        q = torch.randn(1, 3, tokens, 16, device="cuda", requires_grad=True)
        k = torch.randn(1, 1, 19, 16, device="cuda", requires_grad=True)
        indices = torch.tensor([0, -1, 1, 1, 2], device="cuda", dtype=torch.int32).repeat(1, tokens, 1)
        opts = {"kernel_options": {"backend": "triton", "autotune": False}, "sliding_window_size": 0, "return_aux": LSE}
        grad = torch.randn_like(q)
        expected, aux = gather_attn(q, None, k, indices, **opts)
        actual, compiled_aux = compiled(q, None, k, indices[:, None], **opts)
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
