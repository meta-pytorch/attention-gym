"""warpdrive paged KDA prefill at shapes whose unpaged plan chains (NOTE [Paged piece chain])."""

from unittest.mock import patch

import pytest
import torch

pytest.importorskip("cutlass.cute", reason="the warpdrive backend requires CuTeDSL")

from attn_gym._backends.arch import cuda_runs_sm100_kernels
from attn_gym.linear import StateCheckpoints, chunk_kda, paged_chunk_kda
from attn_gym.linear._delta_rule.warpdrive import kda_prefill
from attn_gym.linear._delta_rule.warpdrive.bundles import kda_chain_forward
from attn_gym.linear._delta_rule.warpdrive.common import BATCH
from attn_gym.linear._delta_rule.warpdrive.drivers import kda
from attn_gym.linear.kda.naive import l2norm_fwd_ref
from attn_gym.testing import cumulative_sequence_offsets, strided_state_pool
from attn_gym.testing.kda import assert_low_precision_accuracy, kda_reference, make_kda_test_inputs

pytestmark = pytest.mark.skipif(not cuda_runs_sm100_kernels(), reason="warpdrive requires an SM100-family GPU")
WARPDRIVE = {"backend": "warpdrive"}


def _assert_bitwise(actual: torch.Tensor, expected: torch.Tensor, name: str) -> None:
    assert actual.dtype == expected.dtype and actual.shape == expected.shape, name
    assert torch.equal(actual.view(torch.uint8), expected.view(torch.uint8)), name


def _chained(lengths, heads) -> None:
    if not kda.ForwardPlan.build(sum(lengths), len(lengths), heads, 128, "cuda").chain:
        pytest.skip("the planner does not chain this pack on this GPU")


def _unpaged_reference(
    inputs: tuple[torch.Tensor, ...],
    cu_seqlens: torch.Tensor,
    pool: torch.Tensor,
    routes: torch.Tensor,
    resumed: torch.Tensor | None,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Run chunk_kda on the routed seeds; update the caller's expected pool."""
    loads = routes > 0 if resumed is None else (routes > 0) & resumed
    seed = torch.where(loads[:, None, None, None], pool[routes.clamp_min(0).long()].float(), 0)
    output, final = chunk_kda(*inputs, seed, cu_seqlens=cu_seqlens, output_final_state=True, kernel_options=WARPDRIVE)
    for sequence, slot in enumerate(routes.tolist()):
        if slot <= 0:
            output[:, cu_seqlens[sequence] : cu_seqlens[sequence + 1]] = 0
        elif cu_seqlens[sequence] != cu_seqlens[sequence + 1] or not loads[sequence]:
            pool[slot] = final[sequence]
    return output, final


@pytest.mark.parametrize("dtype", [torch.float32, torch.bfloat16], ids=["resumed", "mixed-graph"])
@torch.no_grad()
def test_paged_chain_matches_unpaged_bitwise(dtype) -> None:
    lengths = (32768,) if dtype == torch.float32 else (16384, 4096, 8192, 0, 4096, 2048, 0, 1024)
    _chained(lengths, 16)
    inputs = make_kda_test_inputs(sum(lengths), heads=16, seed=7)
    cu = cumulative_sequence_offsets(lengths)
    routes = torch.arange(1, len(lengths) + 1, dtype=torch.int32, device="cuda")
    resumed = None if dtype == torch.float32 else routes > 0
    storage, pool = strided_state_pool(len(lengths) + 1, 16, 128, 128, prefix=0, suffix=17, dtype=dtype)
    if resumed is not None:
        # After rerouting, slot 2 resumes an empty sequence. A float round trip can canonicalize its NaN.
        pool[2].view(torch.int16)[0, 0, 0] = 0x7FC1
    initial = storage.clone()

    def paged():
        out = torch.full_like(inputs[2], torch.nan)
        return paged_chunk_kda(
            *inputs, pool, routes, cu_seqlens=cu, has_initial_state=resumed, kernel_options=WARPDRIVE, out=out
        )

    output = paged()
    if resumed is not None:
        graph = torch.cuda.CUDAGraph()
        with torch.cuda.graph(graph):
            output = paged()
        storage.copy_(initial)
        routes.copy_(routes.new_tensor([8, -1, 7, 1, 4, 3, 2, 5]))
        resumed.copy_(routes % 2 == 0)
        graph.replay()
    expected = initial.clone()
    expected_pool = expected[:, : pool[0].numel()].view_as(pool)
    reference, final = _unpaged_reference(inputs, cu, expected_pool, routes, resumed)
    if resumed is not None:
        _assert_bitwise(final[3], torch.zeros_like(final[3]), "empty fresh sequence")
        _assert_bitwise(storage[2], initial[2], "empty resumed slot and padding")
    _assert_bitwise(output, reference, "output")
    _assert_bitwise(storage, expected, "state pool and padding")


@torch.no_grad()
def test_split_summary_walk_on_replay(monkeypatch) -> None:
    # The H32 / 152 SM geometry at one eighth scale. Slow decay keeps the seed and
    # both halves of every summary visible in later pieces.
    heads, tokens = 4, 509
    plan = kda.ForwardPlan(kda.PieceTable(4), 1, 19)
    monkeypatch.setattr(kda.ForwardPlan, "build", lambda *_: plan)
    allocate = kda.chain_buffers
    chain = {}

    def buffers(*args, **kwargs):
        nonlocal chain
        chain = allocate(*args, **kwargs)
        return chain

    monkeypatch.setattr(kda, "chain_buffers", buffers)
    inputs = make_kda_test_inputs(tokens, heads=heads, gate_scale=0.001, seed=7)
    cu = cumulative_sequence_offsets((tokens,))
    routes = cu.new_tensor([1])
    initial = 0.05 * torch.randn(2, heads, 128, 128, device="cuda", generator=torch.Generator("cuda").manual_seed(3))
    pool = initial.clone()

    # Without fused normalization, this same geometry must keep chunk_kda's composition order.
    expected = initial.clone()
    plain, _ = _unpaged_reference(inputs, cu, expected, routes, None)
    output = paged_chunk_kda(*inputs, pool, routes, cu_seqlens=cu, kernel_options=WARPDRIVE)
    _assert_bitwise(output, plain, "unfused output")
    _assert_bitwise(pool, expected, "unfused pool")
    pool.copy_(initial)
    resumed = routes > 0

    def paged():
        return paged_chunk_kda(
            *inputs, pool, routes, cu_seqlens=cu, has_initial_state=resumed, qk_l2norm=True, kernel_options=WARPDRIVE
        )

    def reference(length: int, dtype: torch.dtype, seed: torch.Tensor | None):
        q, k, v, g, beta = (x[:, :length].to(dtype) for x in inputs)
        state = None if seed is None else seed[1:].to(dtype)
        return kda_reference(l2norm_fwd_ref(q), l2norm_fwd_ref(k), v, g, beta, state)

    eager = paged()
    final = pool.clone()
    graph = torch.cuda.CUDAGraph()
    with torch.cuda.graph(graph):
        output = paged()
    for length, slots, summaries, seed in (
        (0, [0], 0, initial),
        (47, [0, 1, 2], 3, initial),
        (143, [0, 2, 4], 5, None),
        (tokens, [0, 2, 4, 6], 7, initial),
        (1, [0], 0, -initial),  # No summary rows, but slot zero still needs the new seed.
    ):
        pool.copy_(initial if seed is None else seed)
        resumed.fill_(seed is not None)
        cu[1] = length
        graph.replay()
        assert chain["summary_count"].item() == summaries * heads
        main = chain["work_items"][: chain["main_count"].item()]
        assert main[::heads, BATCH].tolist() == slots
        if length == 0:
            _assert_bitwise(pool, initial, "empty sequence")
            continue
        if length == tokens:
            _assert_bitwise(output, eager, "output")
            _assert_bitwise(pool, final, "pool")
        out64, state64 = reference(length, torch.float64, seed)
        out32, state32 = reference(length, torch.float32, seed)
        assert_low_precision_accuracy(output[:, :length], out64, out32, "output")
        assert_low_precision_accuracy(pool[1:], state64, state32, "state")

    pool.copy_(initial)
    routes.zero_()
    cu[1] = tokens
    graph.replay()
    _assert_bitwise(output, torch.zeros_like(output), "null output")
    _assert_bitwise(pool, initial, "null pool")


@pytest.mark.parametrize(
    "table,stop,shared,checked",
    [
        (kda.PieceTable(21), 192, True, False),
        (kda.PieceTable(15, span_budget=8), 2048, False, False),
        (kda.PieceTable(15, span_budget=8), 2048, False, True),
    ],
)
@torch.no_grad()
def test_chain_checkpoints(monkeypatch, table, stop, shared, checked):
    # Seq 1 duplicates seq 0 up to `stop`. Shared wave: 192 is the first piece end.
    # Length-aware: both sequences have earlier cuts at 688 and 1376, so seq 1's final
    # is the same scan as seq 0's checkpoint 672 tokens into its last piece.
    lengths = (2064, stop, 256, 16, 79, 0, 256)
    sm = torch.cuda.get_device_properties().multi_processor_count
    monkeypatch.setattr(kda.ForwardPlan, "build", lambda *_: kda.ForwardPlan(table, 1, sm))
    inputs = make_kda_test_inputs(sum(lengths), heads=2, seed=7, gate_scale=0.01)
    for x in inputs:
        x[:, 2064 : 2064 + stop].copy_(x[:, :stop])
    routes = torch.tensor([1, 2, 0, 3, 4, 5, 6], dtype=torch.int32, device="cuda")
    cu = cumulative_sequence_offsets(lengths)
    cache = torch.randn(14, 2, 128, 128, device="cuda", generator=torch.Generator("cuda").manual_seed(3)).bfloat16()
    cache[1].copy_(cache[2])
    pool = cache if shared else cache.float()
    expected_cache = cache.clone()
    resumed = routes < 4 if checked else None
    output, final = _unpaged_reference(inputs, cu, expected_cache, routes, resumed)
    expected_pool = expected_cache if shared else pool.clone()
    expected_pool[7], expected_pool[13] = final[1], final[6]
    requests = StateCheckpoints(
        pool, routes.new_tensor([stop, 0, 64, 64, 63, 64, 256]), torch.arange(7, 14, device="cuda", dtype=torch.int32)
    )
    if checked:
        make = kda_prefill.KdaPrefill

        def checked_op(*args, **kwargs):
            nonlocal op
            op = make(*args, checked=True, alias_check="strict", **kwargs)
            return op

        op = None
        monkeypatch.setattr(kda_prefill, "KdaPrefill", checked_op)
        compile_chain = kda_chain_forward._compile_chain_forward
        monkeypatch.setattr(compile_chain, "by_args", compile_chain.__wrapped__)
    actual = paged_chunk_kda(
        *inputs,
        cache,
        routes,
        cu_seqlens=cu,
        has_initial_state=resumed,
        state_checkpoints=requests,
        kernel_options=WARPDRIVE,
    )
    _assert_bitwise(actual, output, "output")
    _assert_bitwise(cache, expected_cache, "cache")
    _assert_bitwise(pool, expected_pool, "checkpoints")
    if checked:
        checks = op.checks()
        assert checks.liveness not in ("error", "possible deadlock"), op.describe()
        assert "missing fence" not in checks.fences.values(), op.describe()


@torch.no_grad()
def test_paged_chain_null_pieces_need_no_pool(monkeypatch) -> None:
    sm = torch.cuda.get_device_properties().multi_processor_count
    monkeypatch.setattr(kda.ForwardPlan, "build", lambda *_: kda.ForwardPlan(kda.PieceTable(8), 1, sm))
    lengths = (0, 317, 0, 199)
    inputs = make_kda_test_inputs(sum(lengths), heads=2, seed=6)
    pool = torch.empty(0, 2, 128, 128, device="cuda")
    routes = torch.tensor([-1, 0, 0, -1], device="cuda", dtype=torch.int32)
    output = paged_chunk_kda(
        *inputs,
        pool,
        routes,
        cu_seqlens=cumulative_sequence_offsets(lengths),
        kernel_options=WARPDRIVE,
        out=torch.full_like(inputs[2], torch.nan),
    )
    _assert_bitwise(output, torch.zeros_like(output), "null pieces")


@torch.no_grad()
def test_paged_chain_wide_unaligned_pool(monkeypatch) -> None:
    sm = torch.cuda.get_device_properties().multi_processor_count
    monkeypatch.setattr(kda.ForwardPlan, "build", lambda *_: kda.ForwardPlan(kda.PieceTable(8), 1, sm))
    # Each nonempty sequence shares its start with a null route.
    lengths = (0, 317, 0, 199)
    inputs = make_kda_test_inputs(sum(lengths), heads=2, seed=6)
    cu = cumulative_sequence_offsets(lengths)
    routes = torch.tensor([-1, 1, 0, 2], device="cuda", dtype=torch.int32)
    resumed = routes != 2
    storage, pool = strided_state_pool(3, 2, 128, 128, prefix=1, suffix=2, dtype=torch.bfloat16)
    expected = storage.clone()
    reference, _ = _unpaged_reference(inputs, cu, expected[:, 1:-2].view_as(pool), routes, resumed)
    with patch.object(kda_chain_forward, "requires_int64_abi", return_value=True) as wide:
        output = paged_chunk_kda(
            *inputs, pool, routes, cu_seqlens=cu, has_initial_state=resumed, kernel_options=WARPDRIVE
        )
    wide.assert_called()
    _assert_bitwise(output, reference, "output")
    _assert_bitwise(storage, expected, "state pool and padding")


@torch.no_grad()
def test_paged_chain_reuses_its_compiles_across_packs(triton_compiles) -> None:
    compile_chain = kda_chain_forward._compile_chain_forward
    packs = [(32768,), (16384, 16384), (24576,) + (1024,) * 7]
    for i, (lengths, padding) in enumerate(zip(packs, [32, 17, 1], strict=True)):
        _chained(lengths, 16)
        count = len(lengths)
        inputs = make_kda_test_inputs(sum(lengths), heads=16, seed=count)
        _, pool = strided_state_pool(count + 1, 16, 128, 128, prefix=0, suffix=padding)
        routes = torch.arange(count, 0, -1, device="cuda", dtype=torch.int32)
        paged_chunk_kda(
            *inputs, pool, routes, cu_seqlens=cumulative_sequence_offsets(lengths), kernel_options=WARPDRIVE
        )
        if i == 0:
            before = compile_chain.cache_info()
            triton_compiles.clear()
    after = compile_chain.cache_info()
    assert after.currsize == before.currsize
    assert after.hits + after.misses == before.hits + before.misses + len(packs) - 1
    assert not triton_compiles, dict(triton_compiles)


@pytest.mark.parametrize("bad", ["extra_routes", "inner_padding", "mask_dtype", "int64_cu_seqlens"])
def test_driver_rejects_bad_chain_metadata(bad, monkeypatch) -> None:
    monkeypatch.setattr(kda.ForwardPlan, "build", lambda *_: kda.ForwardPlan(kda.PieceTable(4), 1, 1))
    inputs = tuple(t[0] for t in make_kda_test_inputs(64, heads=2, seed=5))
    pool = torch.empty(3, 2, 129 if bad == "inner_padding" else 128, 128, device="cuda")[:, :, :128]
    routes = torch.ones(3 if bad == "extra_routes" else 2, device="cuda", dtype=torch.int32)
    mask = torch.ones(2, device="cuda", dtype=torch.bool if bad == "mask_dtype" else torch.uint8)
    cu = cumulative_sequence_offsets((32, 32))
    if bad == "int64_cu_seqlens":
        cu = cu.long()
    with pytest.raises((ValueError, TypeError), match="paged state pool|state_indices|has_initial_state|cu_seqlens"):
        kda.kda_forward(
            *inputs,
            cu,
            scale=128**-0.5,
            initial_state=pool,
            state_indices=routes,
            has_initial_state=mask,
            intra_chunk_dtypes="bf16",
        )
