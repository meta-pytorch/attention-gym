"""The Qwen4 indexed-attention front, isolated score kernel and group selector."""

from dataclasses import replace

import pytest
import torch
import torch.nn.functional as F

pytest.importorskip("cutlass.cute")

from attn_gym.warpdrive.examples.qwen4_megakernel import ref
from attn_gym.warpdrive.examples.qwen4_megakernel.indexer_kernel import (
    AttnFront,
    ScoreGroups,
    compile_scores,
)
from attn_gym.warpdrive.examples.qwen4_megakernel.select_kernel import GroupSelector
from attn_gym.warpdrive.examples.qwen_megakernel.ref import compare_logits

pytestmark = pytest.mark.usefixtures("requires_blackwell", "fp32_bf16_matmul_reductions")


@pytest.mark.parametrize(("budget", "checked"), [(512, False), (3, True)])
def test_selector_prefix_ties_and_multilevel_merge(budget, checked):
    pos = torch.empty(1, device="cuda", dtype=torch.int32)
    groups = torch.empty(budget, device="cuda", dtype=torch.int32)
    for capacity, counts in (
        (1, (0, 1)),
        (8, (1, 4, 8)),
        (262144, (0, 1, 511, 512, 513, 1024, 1025, 2049, 262144)),
    ):
        selector = GroupSelector(budget, max_len=4 * capacity, device="cuda", checked=checked)
        calls = selector.kernels()
        # Interleaved duplicates span every chunk/merge; sentinel future scores outrank all.
        ids = torch.arange(capacity, device="cuda", dtype=torch.int32)
        for count in counts:
            pos.fill_(max(0, 4 * count - 1))
            scores = torch.where(ids < count, (ids * 17) % 71, 1024).float()
            groups.fill_(-3)
            selector(scores, pos, groups)
            best = scores[:count].argsort(descending=True, stable=True)[:budget].sort().values
            expected = F.pad(best.int(), (0, budget - best.numel()), value=-1)
            torch.testing.assert_close(groups, expected, rtol=0, atol=0)
        sizes = [fn.cache_info().currsize for fn, _ in calls]
        if capacity == 1:
            first_sizes = sizes
        assert sizes == first_sizes


def test_scores_skip_prefix_and_unused_rows():
    """Scoring is skipped for a dense prefix; each visible group is scored once otherwise,
    by one compiled kernel up to a 524288-token cache's 131072 groups."""
    op = ScoreGroups.get_or_build(checked=True)
    gen = torch.Generator(device="cuda").manual_seed(1234)
    pos = torch.empty(1, dtype=torch.int32, device="cuda")
    q = torch.randn(4, 128, generator=gen, device="cuda").bfloat16()
    capacities = [(1, (0, 1)), (8, (3, 4)), (2053, (2051,)), (131072, (65537, 131072))]
    for capacity, counts in capacities:
        k = torch.randn(capacity, 128, generator=gen, device="cuda").bfloat16()
        for count in counts:
            pos.fill_(max(0, 4 * count - 1))
            scores = torch.full((capacity,), float("nan"), device="cuda")
            compile_scores(op)(q, k, scores, pos, 3)
            if count <= 3:
                assert scores.isnan().all()
            else:
                oracle = (q.double() @ k[:count].double().T).relu().sum(0) / 128**0.5
                # Each lane sums four products, then five warp-shuffle levels reduce them.
                # Include the four-head sum and final fp32 scale in the forward-error bound.
                magnitude = (q.double().abs() @ k[:count].double().abs().T).sum(0) / 128**0.5
                assert (
                    (scores[:count].double() - oracle).abs()
                    <= 16 * torch.finfo(torch.float32).eps * magnitude
                ).all()
                assert scores[count:].isnan().all()
        if capacity == 1:
            compiled = compile_scores.cache_info().currsize
        assert compile_scores.cache_info().currsize == compiled


@pytest.fixture(scope="module")
def indexed_weights():
    w = ref.random_weights(ref.KERNEL_TEST_CONFIG)
    return w.layers[w.config.attention_layers[0]].mixer


@pytest.mark.parametrize(("budget", "checked"), [(2048, False), (8, True)])
def test_front_matches_oracle_through_close_and_rewind(indexed_weights, budget, checked):
    """An exact dot (one nonzero input) isolates every head, RoPE and cache write from
    GEMV accumulation error. A rewind into a formerly complete group must not republish it.
    """
    w = indexed_weights
    cfg = replace(ref.KERNEL_TEST_CONFIG, index_budget=budget)
    pos = torch.empty(1, device="cuda", dtype=torch.int32)
    gen = torch.Generator(device="cuda").manual_seed(42)
    for length, positions in [(4, range(4)), (32, (*range(17), 13, 14, 15))]:
        front = AttnFront(cfg, max_len=length, device="cuda", checked=checked)
        actual, expected = (ref.Qwen4Cache.empty(cfg, length) for _ in range(2))
        for cache in (actual, expected):
            for t in (cache.k, cache.v, cache.index_k, cache.index_groups):
                t.fill_(float("nan"))
        q = torch.empty(cfg.num_q_heads, cfg.head_dim, device="cuda", dtype=torch.bfloat16)
        gate = torch.empty_like(q).flatten()
        groups = torch.empty(budget // cfg.index_group, device="cuda", dtype=torch.int32)
        for start in positions:
            pos.fill_(start)
            # Projections are columns (varied for repeat positions), with no dot-product error.
            x = torch.zeros(cfg.hidden_size, device="cuda", dtype=torch.bfloat16)
            x.scatter_(0, torch.randint(cfg.hidden_size, (1,), device="cuda", generator=gen), 1)
            front(
                w,
                x,
                actual.k[0],
                actual.v[0],
                actual.index_k[0],
                actual.index_groups[0],
                pos,
                q,
                gate,
                groups,
            )
            p = pos.long()
            cos, sin = ref.rope_cos_sin(cfg, p)
            key = F.linear(x, w.k).view(cfg.num_kv_heads, cfg.head_dim)
            expected.k[0, :, start] = ref.rope(ref.rms_norm(key, w.k_norm, cfg.rms_eps), cos, sin)
            expected.v[0, :, start] = F.linear(x, w.v).view_as(key)
            selected = ref.indexer(cfg, w, expected, 0, x[None], p, start, cos, sin)
            full = (start + 1) // cfg.index_group
            ids = torch.where(selected[0, : full * cfg.index_group : cfg.index_group])[0].int()
            torch.testing.assert_close(
                groups, F.pad(ids, (0, groups.numel() - ids.numel()), value=-1)
            )
            raw_q, raw_gate = F.linear(x, w.q).view(cfg.num_q_heads, -1).chunk(2, dim=-1)
            expected_q = ref.rope(ref.rms_norm(raw_q, w.q_norm, cfg.rms_eps), cos, sin)
            torch.testing.assert_close(q, expected_q, rtol=0, atol=0)
            torch.testing.assert_close(gate, raw_gate.flatten(), rtol=0, atol=0)
            for got, want in zip(
                (actual.k, actual.v, actual.index_k, actual.index_groups),
                (expected.k, expected.v, expected.index_k, expected.index_groups),
            ):
                torch.testing.assert_close(got, want, rtol=0, atol=0, equal_nan=True)
        sizes = [fn.cache_info().currsize for fn, _ in front.kernels()]
        if length == 4:
            first_sizes = sizes
        assert sizes == first_sizes


def test_replayed_front_crosses_checkpoint_selection_budget(indexed_weights):
    """Cross 512 groups in one CUDA graph; the newest complete group can be picked or skipped."""
    cfg, w = ref.KERNEL_TEST_CONFIG, indexed_weights
    budget, length = cfg.index_budget // cfg.index_group, 2056
    front = AttnFront(cfg, max_len=length)
    cache = ref.Qwen4Cache.empty(cfg, length)
    pos = torch.zeros(1, device="cuda", dtype=torch.int32)
    x = torch.zeros(cfg.hidden_size, device="cuda", dtype=torch.bfloat16)
    x[0] = 1
    raw_q, raw_k = F.linear(x, w.index_qk).split(
        [cfg.index_heads * cfg.index_head_dim, cfg.index_head_dim]
    )
    iq = ref.rms_norm(raw_q.view(cfg.index_heads, -1), w.index_q_norm, cfg.rms_eps)
    q = torch.empty(cfg.num_q_heads, cfg.head_dim, device="cuda", dtype=torch.bfloat16)
    gate = torch.empty_like(q).flatten()
    groups = torch.empty(budget, device="cuda", dtype=torch.int32)
    args = (
        w,
        x,
        cache.k[0],
        cache.v[0],
        cache.index_k[0],
        cache.index_groups[0],
        pos,
        q,
        gate,
        groups,
    )
    front(*args)
    graph = torch.cuda.CUDAGraph()
    with torch.cuda.graph(graph):
        front(*args)

    for count, tail in [(0, 1), (1, 1), (511, 1), (512, 1), (513, 0), (513, 1)]:
        start = 4 * count + tail - 1
        pos.fill_(start)
        p = pos.long()
        cos, sin = ref.rope_cos_sin(cfg, p)
        # Every complete key has a strictly positive score except one. When closing the
        # group we cancel its new raw key with an older key: the newest group must lose.
        cache.index_groups.fill_(float("nan"))
        cache.index_groups[0, :count] = ref.rope(iq, cos, sin)[0]
        if tail == 0:
            cache.index_k[0, start - 3 : start] = 0
            cache.index_k[0, start - 1] = -raw_k
        elif count > budget:
            cache.index_groups[0, 17] = 0
        selected = ref.indexer(cfg, w, cache, 0, x[None], p, start, cos, sin)
        # Poison the just-published group so the replay must republish before scoring.
        if tail == 0:
            cache.index_groups[0, count - 1] = ref.rope(iq, cos, sin)[0]
        graph.replay()
        ids = torch.where(selected[0, : 4 * count : 4])[0].int()
        torch.testing.assert_close(groups, F.pad(ids, (0, budget - ids.numel()), value=-1))
        if count > budget:
            assert (count - 1 in groups) == bool(tail)


def test_all_projection_rows_against_fp32(indexed_weights):
    """Dense activations exercise the GEMVs' accumulation and all projection row layouts."""
    w, cfg = indexed_weights, ref.KERNEL_TEST_CONFIG
    front = AttnFront(cfg, max_len=4, device="cuda")
    cache = ref.Qwen4Cache.empty(cfg, 4)
    x = torch.randn(
        cfg.hidden_size, device="cuda", generator=torch.Generator(device="cuda").manual_seed(7)
    ).bfloat16()
    q = torch.empty((cfg.num_q_heads, cfg.head_dim), device="cuda", dtype=torch.bfloat16)
    gate = torch.empty_like(q).flatten()
    groups = torch.empty(cfg.index_budget // cfg.index_group, dtype=torch.int32, device="cuda")
    pos = torch.zeros(1, device="cuda", dtype=torch.int32)
    front(
        w, x, cache.k[0], cache.v[0], cache.index_k[0], cache.index_groups[0], pos, q, gate, groups
    )
    for matrix, got in zip((w.q, w.k, w.v, w.index_qk), front.rows):
        metrics = compare_logits(got, F.linear(x, matrix), F.linear(x.float(), matrix.float()))
        assert metrics["passed"], metrics
