"""Per-KV-head selection semantics and paged block-prefix semantics."""

import pytest
import torch
from torch import Tensor

from attn_gym.sparse import AuxRequest, PagedKV, gather_attn, paged_sparse_decode
from attn_gym.testing.gather_attn import gather_attn_oracle, skip_unsupported

LSE = AuxRequest(lse=True)


def _gradients(out: Tensor, lse: Tensor, leaves: tuple[Tensor, ...], grad: Tensor, live: int) -> tuple[Tensor, ...]:
    grads = torch.autograd.grad(out, leaves, grad)
    # Token gradients outside the live packed queries are unspecified.
    capacity = leaves[0].shape[2]
    if live != capacity:
        grads = tuple(g[:, :, :live] if g.ndim == 4 and g.shape[2] == capacity else g for g in grads)
    return out[:, :, :live], lse[:, :, :live], *grads


@pytest.mark.parametrize(
    "kv_heads,group,packed,separate",
    [(1, 3, False, False), (2, 1, False, True), (2, 3, True, True), (2, 3, True, False)],
)
def test_gather_per_head_multisets_and_decomposition(kv_heads, group, packed, separate):
    """Compare each gradient to both independent FP64 multisets and legacy shared-row calls."""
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

    def rand(*shape):
        return torch.randn(*shape, dtype=torch.float64, requires_grad=True)

    query, qr = rand(batch, heads, tokens, 5), rand(batch, heads, tokens, 2)
    local, lr = rand(batch, kv_heads, tokens, 5), rand(batch, kv_heads, tokens, 2)
    sparse, sr = rand(batch, kv_heads, 9, 5), rand(batch, kv_heads, 9, 2)
    sink = rand(heads)
    leaves = (query, qr, local, lr, sparse, sr, sink)
    if separate:
        lv, sv = rand(batch, kv_heads, tokens, 3), rand(batch, kv_heads, 9, 3)
        leaves += (lv, sv)
    else:
        lv, sv = local, sparse
    options = {"sliding_window_size": 2, "scale": 0.4, "cu_seqlens": cu_q, "cu_seqlens_k": cu_k}
    grad = torch.randn(batch, heads, tokens, sv.shape[-1], dtype=torch.float64)
    if packed:
        with torch.no_grad():
            for x in (query, qr, local, lr, grad):
                x[:, :, live:] = torch.nan
    actual, aux = gather_attn(
        (query, qr),
        (local, lr),
        (sparse, sr),
        indices,
        sink,
        local_v=lv if separate else None,
        sparse_v=sv if separate else None,
        impl="reference",
        return_aux=LSE,
        **options,
    )
    result = _gradients(actual, aux.lse, leaves, grad, live)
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
    for a, b in zip(before, after, strict=True):
        axis = 0 if a.ndim == 1 else 1
        first, second = a.chunk(2, dim=axis)
        other_first, other_second = b.chunk(2, dim=axis)
        torch.testing.assert_close(first, other_first, atol=0, rtol=0)
        assert not torch.equal(second, other_second)


@pytest.mark.parametrize("sink", [None, torch.tensor([0.5, 1.0])])
def test_empty_and_invalid_slots(sink):
    q = torch.ones(1, 2, 1, 2, requires_grad=True)
    kv = torch.full_like(q, torch.nan, requires_grad=True)
    for width in (0, 1):
        indices = torch.full((1, 2, 1, width), -1, dtype=torch.int32)
        out, aux = gather_attn(
            q,
            None,
            kv,
            indices,
            sink,
            sliding_window_size=0,
            impl="reference",
            return_aux=LSE,
        )
        expected_lse = torch.full((2,), -torch.inf) if sink is None else sink
        torch.testing.assert_close(aux.lse.flatten(), expected_lse)
        for x in (out, *torch.autograd.grad(out.sum(), (q, kv))):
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
    with pytest.raises(ValueError, match="Per-KV-head.*reference"):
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
