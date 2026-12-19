"""warpdrive paged KDA and GDN prefill at shapes whose unpaged plan chains (NOTE [Paged piece chain])."""

from collections.abc import Callable
from types import ModuleType
from typing import NamedTuple
from unittest.mock import patch

import pytest
import torch

pytest.importorskip("cutlass.cute", reason="the warpdrive backend requires CuTeDSL")

from attn_gym._backends.arch import cuda_runs_sm100_kernels
from attn_gym.linear import StateCheckpoints, chunk_gdn, chunk_kda, paged_chunk_gdn, paged_chunk_kda
from attn_gym.linear._delta_rule.triton import paged_state as triton_paged_state
from attn_gym.linear._delta_rule.warpdrive import gdn_prefill, kda_prefill
from attn_gym.linear._delta_rule.warpdrive.bundles import gdn_chain_forward, kda_chain_forward
from attn_gym.linear._delta_rule.warpdrive.common import BATCH
from attn_gym.linear._delta_rule.warpdrive.drivers import gdn, kda
from attn_gym.linear._delta_rule.warpdrive.drivers.plan import PieceTable
from attn_gym.linear.kda.naive import l2norm_fwd_ref
from attn_gym.testing import assert_bitwise, cumulative_sequence_offsets, make_gdn_test_inputs, strided_state_pool
from attn_gym.testing.kda import assert_low_precision_accuracy, kda_reference, make_kda_test_inputs

pytestmark = pytest.mark.skipif(not cuda_runs_sm100_kernels(), reason="warpdrive requires an SM100-family GPU")
WARPDRIVE = {"backend": "warpdrive"}


class Family(NamedTuple):
    """A delta-rule family's public chunk and paged calls, and the warpdrive pieces tests patch."""

    chunk: Callable
    paged: Callable
    driver: ModuleType
    chain_bundle: ModuleType
    prefill_module: ModuleType
    prefill: str  # the chain prefill class a checked build replaces
    make_inputs: Callable  # (lengths, value heads) -> (q, k, v, gate, beta)


# Slow gates keep the entry state visible in every output row and checkpoint: with fast decay the
# chained and uncut plans can round alike.
def _kda_inputs(lengths, heads):
    return make_kda_test_inputs(sum(lengths), heads=heads, seed=7, gate_scale=0.01)


def _gdn_inputs(lengths, heads):
    return make_gdn_test_inputs(lengths, key_heads=max(heads // 2, 1), value_heads=heads, gate_pattern="near_zero")[:5]


FAMILIES = {
    "kda": Family(chunk_kda, paged_chunk_kda, kda, kda_chain_forward, kda_prefill, "KdaPrefill", _kda_inputs),
    "gdn": Family(chunk_gdn, paged_chunk_gdn, gdn, gdn_chain_forward, gdn_prefill, "GdnPrefillGmem", _gdn_inputs),
}


def _chained(lengths, heads, driver) -> None:
    if not driver.ForwardPlan.build(sum(lengths), len(lengths), heads, 128, "cuda").chain:
        pytest.skip("the planner does not chain this pack on this GPU")


def _unpaged_reference(
    family: Family,
    inputs: tuple[torch.Tensor, ...],
    cu_seqlens: torch.Tensor,
    pool: torch.Tensor,
    routes: torch.Tensor,
    resumed: torch.Tensor | None,
    kernel_options: dict = WARPDRIVE,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Run the unpaged chunk call on the routed seeds; update the caller's expected pool."""
    loads = routes > 0 if resumed is None else (routes > 0) & resumed
    seed = torch.where(loads[:, None, None, None], pool[routes.clamp_min(0).long()].float(), 0)
    output, final = family.chunk(
        *inputs, seed, cu_seqlens=cu_seqlens, output_final_state=True, kernel_options=kernel_options
    )
    for sequence, slot in enumerate(routes.tolist()):
        if slot <= 0:
            output[:, cu_seqlens[sequence] : cu_seqlens[sequence + 1]] = 0
        elif cu_seqlens[sequence] != cu_seqlens[sequence + 1] or not loads[sequence]:
            pool[slot] = final[sequence]
    return output, final


@pytest.mark.parametrize("dtype", [torch.float32, torch.bfloat16], ids=["resumed", "mixed-graph"])
@pytest.mark.parametrize("family", FAMILIES)
@torch.no_grad()
def test_paged_chain_matches_unpaged_bitwise(family, dtype) -> None:
    single = dtype == torch.float32
    lengths = (32768,) if single else (16384, 4096, 8192, 0, 4096, 2048, 0, 1024)
    # The KDA and GDN planners chain the mixed pack at different head counts.
    heads = 2 if single else {"kda": 16, "gdn": 4}[family]
    family = FAMILIES[family]
    _chained(lengths, heads, family.driver)
    inputs = family.make_inputs(lengths, heads)
    cu = cumulative_sequence_offsets(lengths)
    routes = torch.arange(1, len(lengths) + 1, dtype=torch.int32, device="cuda")
    resumed = None if single else routes > 0
    storage, pool = strided_state_pool(len(lengths) + 1, heads, 128, 128, prefix=0, suffix=17, dtype=dtype)
    storage.mul_(0.01)
    if resumed is not None:
        # After rerouting, slot 2 resumes an empty sequence. A float round trip can canonicalize its NaN.
        pool[2].view(torch.int16)[0, 0, 0] = 0x7FC1
    initial = storage.clone()

    def paged():
        out = torch.full_like(inputs[2], torch.nan)
        return family.paged(
            *inputs, pool, routes, cu_seqlens=cu, has_initial_state=resumed, kernel_options=WARPDRIVE, out=out
        )

    output = paged()
    if resumed is not None:
        graph = torch.cuda.CUDAGraph()
        with torch.cuda.graph(graph):
            output = paged()
        # Replay new routes, seed flags and offsets; sequences 3 and 6 stay empty.
        storage.copy_(initial)
        routes.copy_(routes.new_tensor([8, -1, 7, 1, 4, 3, 2, 5]))
        resumed.copy_(routes % 2 == 0)
        cu.copy_(cumulative_sequence_offsets((4096, 8192, 1024, 0, 16384, 4096, 0, 2048)))
        graph.replay()
    expected = initial.clone()
    expected_pool = expected[:, : pool[0].numel()].view_as(pool)
    reference, final = _unpaged_reference(family, inputs, cu, expected_pool, routes, resumed)
    if resumed is not None:
        assert_bitwise(final[3], torch.zeros_like(final[3]), "empty fresh sequence")
        assert_bitwise(storage[2], initial[2], "empty resumed slot and padding")
    assert_bitwise(output, reference, "output")
    assert_bitwise(storage, expected, "state pool and padding")


@torch.no_grad()
@pytest.mark.parametrize("num_sm", [19, 17])
def test_split_summary_walk_on_replay(num_sm, monkeypatch) -> None:
    # The H32 geometry on 152 SMs (two turns) or 136 (three turns) at one eighth scale. Slow
    # decay keeps the seed and both parts of every summary visible in later pieces.
    heads, tokens = 4, 509
    plan = kda.ForwardPlan(kda.PieceTable(4), 1, num_sm)
    turns = kda.summary_turns(1, 4, heads, num_sm)
    assert turns == {19: 2, 17: 3}[num_sm]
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
    plain, _ = _unpaged_reference(FAMILIES["kda"], inputs, cu, expected, routes, None)
    output = paged_chunk_kda(*inputs, pool, routes, cu_seqlens=cu, kernel_options=WARPDRIVE)
    assert_bitwise(output, plain, "unfused output")
    assert_bitwise(pool, expected, "unfused pool")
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
        # Pieces of three chunks split only into thirds.
        (143, [0, 2, 4] if turns == 2 else [0, 1, 2], 5 if turns == 2 else 3, None),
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
            assert_bitwise(pool, initial, "empty sequence")
            continue
        if length == tokens:
            assert_bitwise(output, eager, "output")
            assert_bitwise(pool, final, "pool")
        out64, state64 = reference(length, torch.float64, seed)
        out32, state32 = reference(length, torch.float32, seed)
        assert_low_precision_accuracy(output[:, :length], out64, out32, "output")
        assert_low_precision_accuracy(pool[1:], state64, state32, "state")

    pool.copy_(initial)
    routes.zero_()
    cu[1] = tokens
    graph.replay()
    assert_bitwise(output, torch.zeros_like(output), "null output")
    assert_bitwise(pool, initial, "null pool")


# Sequence 1 duplicates sequence 0 up to its own length, so its final state is the scan sequence 0
# checkpoints there. Shared wave: that is sequence 0's first piece end (KDA 16-token chunks: 192
# tokens; GDN 64-token chunks: 384). Length-aware: both long sequences have the same earlier cuts
# (KDA 688 and 1376; GDN 2752 and 5504), so the checkpoint lies inside sequence 0's last piece
# (672 or 2688 tokens in). GDN's sequence 3 also publishes its aligned end.
CHECKPOINT_PACKS = {
    ("kda", "shared"): ((2064, 192, 256, 16, 79, 0, 256), PieceTable(21)),
    ("kda", "length-aware"): ((2064, 2048, 256, 16, 79, 0, 256), PieceTable(15, span_budget=8)),
    ("gdn", "shared"): ((4096, 384, 256, 64, 79, 0, 256), PieceTable(21)),
    ("gdn", "length-aware"): ((8256, 8192, 1024, 64, 316, 0, 1024), PieceTable(15, span_budget=8)),
}


@pytest.mark.parametrize(
    "table,shared,variant",
    [
        ("shared", True, None),
        ("shared", False, "wide"),
        ("length-aware", False, None),
        ("length-aware", True, "checked"),
    ],
    ids=["shared-bf16", "shared-fp32-wide", "length-aware-fp32", "length-aware-bf16-checked"],
)
@pytest.mark.parametrize("family", FAMILIES)
@torch.no_grad()
def test_chain_checkpoints(monkeypatch, family, table, shared, variant):
    lengths, pieces = CHECKPOINT_PACKS[family, table]
    family = FAMILIES[family]
    stop = lengths[1]
    sm = torch.cuda.get_device_properties().multi_processor_count
    monkeypatch.setattr(family.driver.ForwardPlan, "build", lambda *_: family.driver.ForwardPlan(pieces, 1, sm))
    inputs = family.make_inputs(lengths, 2)
    for x in inputs:
        x[:, lengths[0] : lengths[0] + stop].copy_(x[:, :stop])
    routes = torch.tensor([1, 2, 0, 3, 4, 5, 6], dtype=torch.int32, device="cuda")
    cu = cumulative_sequence_offsets(lengths)
    generator = torch.Generator("cuda").manual_seed(3)
    cache = (torch.randn(14, 2, 128, 128, device="cuda", generator=generator) * 0.01).bfloat16()
    cache[1].copy_(cache[2])
    pool = cache if shared else cache.float()
    expected_cache = cache.clone()
    resumed = routes < 4 if family.driver is kda and variant == "checked" else None
    output, final = _unpaged_reference(family, inputs, cu, expected_cache, routes, resumed)
    expected_pool = expected_cache if shared else pool.clone()
    # Null route 2, unaligned 63, and 64 past an empty sequence publish nothing.
    positions = [stop, 0, 64, 64, 63, 64, lengths[6]]
    for sequence, final_of in ((0, 1), (3, 3), (6, 6)):
        if positions[sequence] <= lengths[sequence]:
            expected_pool[7 + sequence] = final[final_of]
    requests = StateCheckpoints(
        pool, routes.new_tensor(positions), torch.arange(7, 14, device="cuda", dtype=torch.int32)
    )
    compile_chain = family.chain_bundle._compile_chain_forward
    op = None
    if variant == "checked":
        make = getattr(family.prefill_module, family.prefill)

        def checked_op(*args, **kwargs):
            nonlocal op
            op = make(*args, checked=True, alias_check="strict", **kwargs)
            return op

        monkeypatch.setattr(family.prefill_module, family.prefill, checked_op)
        monkeypatch.setattr(compile_chain, "by_args", compile_chain.__wrapped__)
    elif variant == "wide":
        monkeypatch.setattr(family.chain_bundle, "requires_int64_abi", lambda *_: True)
    before = compile_chain.cache_info()
    actual = family.paged(
        *inputs,
        cache,
        routes,
        cu_seqlens=cu,
        has_initial_state=resumed,
        state_checkpoints=requests,
        kernel_options=WARPDRIVE,
    )
    if op is None:
        # The checkpointed call ran the chain.
        after = compile_chain.cache_info()
        assert after.hits + after.misses == before.hits + before.misses + 1
    assert_bitwise(actual, output, "output")
    assert_bitwise(cache, expected_cache, "cache")
    assert_bitwise(pool, expected_pool, "checkpoints")
    if op is not None:
        checks = op.checks()
        assert checks.liveness not in ("error", "possible deadlock"), op.describe()
        assert "missing fence" not in checks.fences.values(), op.describe()


@torch.no_grad()
def test_gdn_chain_checkpoint_differs_from_batch_invariant_control(monkeypatch):
    """The resumed length-aware GDN pack publishes a checkpoint inside sequence 0's last piece.
    The chained default and the uncut ``batch_invariant`` call each match their own unpaged plan,
    and their checkpoints differ, so the chained checks above see the chain's entry states."""
    lengths, pieces = CHECKPOINT_PACKS["gdn", "length-aware"]
    family = FAMILIES["gdn"]
    sm = torch.cuda.get_device_properties().multi_processor_count
    monkeypatch.setattr(family.driver.ForwardPlan, "build", lambda *_: family.driver.ForwardPlan(pieces, 1, sm))
    inputs = family.make_inputs(lengths, 2)
    for x in inputs:
        x[:, lengths[0] : lengths[0] + lengths[1]].copy_(x[:, : lengths[1]])
    cu = cumulative_sequence_offsets(lengths)
    routes = torch.arange(1, len(lengths) + 1, dtype=torch.int32, device="cuda")
    generator = torch.Generator("cuda").manual_seed(5)
    initial = torch.randn(2 * len(lengths) + 1, 2, 128, 128, device="cuda", generator=generator) * 0.01
    initial[1].copy_(initial[2])
    positions = routes.new_tensor([lengths[1], 0, 0, 0, 0, 0, 0])
    checkpoints = {}
    for invariant in (False, True):
        options = {**WARPDRIVE, "batch_invariant": invariant}
        cache = initial.clone()
        expected_cache = initial.clone()
        output, final = _unpaged_reference(family, inputs, cu, expected_cache, routes, None, options)
        requests = StateCheckpoints(cache, positions, routes + len(lengths))
        actual = family.paged(*inputs, cache, routes, cu_seqlens=cu, state_checkpoints=requests, kernel_options=options)
        # Sequence 1 duplicates sequence 0's prefix, so its final state is the checkpoint.
        expected_cache[len(lengths) + 1] = final[1]
        assert_bitwise(actual, output, f"output, batch_invariant={invariant}")
        assert_bitwise(cache, expected_cache, f"cache and checkpoint, batch_invariant={invariant}")
        checkpoints[invariant] = cache[len(lengths) + 1]
    assert not torch.equal(checkpoints[False], checkpoints[True])


@pytest.mark.parametrize("family", FAMILIES)
@torch.no_grad()
def test_chain_checkpoint_pool_alone_selects_the_wide_abi(monkeypatch, family):
    """A one-head checkpoint pool whose unused head stride passes INT32_MAX is the only wide
    tensor: the chain compiles its int64 ABI for it and publishes the narrow pool's state."""
    lengths, pieces = CHECKPOINT_PACKS[family, "shared"]
    family = FAMILIES[family]
    sm = torch.cuda.get_device_properties().multi_processor_count
    monkeypatch.setattr(family.driver.ForwardPlan, "build", lambda *_: family.driver.ForwardPlan(pieces, 1, sm))
    inputs = family.make_inputs(lengths, 1)
    cu = cumulative_sequence_offsets(lengths)
    routes = torch.arange(1, len(lengths) + 1, dtype=torch.int32, device="cuda")
    positions = routes.new_tensor([lengths[1], 0, 0, 0, 0, 0, 0])
    slots = routes + len(lengths)
    initial = torch.randn(len(lengths) + 1, 1, 128, 128, device="cuda") * 0.01
    narrow = torch.zeros(2 * len(lengths) + 1, 1, 128, 128, device="cuda")
    wide = torch.zeros_like(narrow).as_strided(narrow.shape, (128 * 128, 2**31, 128, 1))
    widths = []

    def record(*tensors, requires_int64_abi=family.chain_bundle.requires_int64_abi):
        widths.append(requires_int64_abi(*tensors))
        return widths[-1]

    monkeypatch.setattr(family.chain_bundle, "requires_int64_abi", record)
    results = []
    for pool in (narrow, wide):
        cache = initial.clone()
        requests = StateCheckpoints(pool, positions, slots)
        output = family.paged(
            *inputs, cache, routes, cu_seqlens=cu, state_checkpoints=requests, kernel_options=WARPDRIVE
        )
        results.append((output, cache, pool[:, 0]))
    assert widths == [False, True]
    assert results[0][2][len(lengths) + 1].abs().sum() > 0
    for (narrow_result, wide_result), name in zip(zip(*results), ("output", "cache", "checkpoints"), strict=True):
        assert_bitwise(wide_result, narrow_result, name)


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
    assert_bitwise(output, torch.zeros_like(output), "null pieces")


@pytest.mark.parametrize("heads,dtype", [(2, torch.bfloat16), (4, torch.float32)], ids=["fma", "mma"])
@torch.no_grad()
def test_paged_chain_wide_unaligned_pool(monkeypatch, heads, dtype) -> None:
    sm = torch.cuda.get_device_properties().multi_processor_count
    monkeypatch.setattr(kda.ForwardPlan, "build", lambda *_: kda.ForwardPlan(kda.PieceTable(8), 1, sm))
    # Each nonempty sequence shares its start with a null route.
    lengths = (0, 317, 0, 199)
    inputs = make_kda_test_inputs(sum(lengths), heads=heads, seed=6)
    cu = cumulative_sequence_offsets(lengths)
    routes = torch.tensor([-1, 1, 0, 2], device="cuda", dtype=torch.int32)
    resumed = routes != 2
    # Odd element offsets for both the resumed seed and the fresh slot's final store.
    storage, pool = strided_state_pool(3, heads, 128, 128, prefix=1, suffix=1, dtype=dtype)
    expected = storage.clone()
    reference, _ = _unpaged_reference(FAMILIES["kda"], inputs, cu, expected[:, 1:-1].view_as(pool), routes, resumed)
    with patch.object(kda_chain_forward, "requires_int64_abi", return_value=True) as wide:
        output = paged_chunk_kda(
            *inputs, pool, routes, cu_seqlens=cu, has_initial_state=resumed, kernel_options=WARPDRIVE
        )
    wide.assert_called()
    assert_bitwise(output, reference, "output")
    assert_bitwise(storage, expected, "state pool and padding")


@pytest.mark.parametrize("family", FAMILIES)
@torch.no_grad()
def test_paged_chain_reuses_its_compiles_across_packs(family, triton_compiles) -> None:
    family = FAMILIES[family]
    compile_chain = family.chain_bundle._compile_chain_forward
    # Up to four sequences of two heads keep the state chain's rows per CTA (``chain_rows_per_cta``).
    packs = [(32768,), (16384, 16384), (24576,) + (1024,) * 3]
    for i, (lengths, padding) in enumerate(zip(packs, [32, 17, 1], strict=True)):
        _chained(lengths, 2, family.driver)
        count = len(lengths)
        inputs = family.make_inputs(lengths, 2)
        _, pool = strided_state_pool(count + 1, 2, 128, 128, prefix=0, suffix=padding)
        routes = torch.arange(count, 0, -1, device="cuda", dtype=torch.int32)
        family.paged(*inputs, pool, routes, cu_seqlens=cumulative_sequence_offsets(lengths), kernel_options=WARPDRIVE)
        if i == 0:
            before = compile_chain.cache_info()
            triton_compiles.clear()
    after = compile_chain.cache_info()
    assert after.currsize == before.currsize
    assert after.hits + after.misses == before.hits + before.misses + len(packs) - 1
    assert not triton_compiles, dict(triton_compiles)


@pytest.mark.parametrize("bad", ["extra_routes", "inner_padding", "mask_dtype", "int64_cu_seqlens"])
@pytest.mark.parametrize("family", FAMILIES)
def test_driver_rejects_bad_chain_metadata(family, bad, monkeypatch) -> None:
    driver = FAMILIES[family].driver
    monkeypatch.setattr(driver.ForwardPlan, "build", lambda *_: driver.ForwardPlan(PieceTable(4), 1, 1))
    monkeypatch.setattr(triton_paged_state, "gather_paged_states", lambda *_: pytest.fail("unsafe gather"))
    pool = torch.empty(3, 2, 129 if bad == "inner_padding" else 128, 128, device="cuda")[:, :, :128]
    routes = torch.ones(3 if bad == "extra_routes" else 2, device="cuda", dtype=torch.int32)
    mask = torch.ones(2, device="cuda", dtype=torch.bool if bad == "mask_dtype" else torch.uint8)
    cu = cumulative_sequence_offsets((32, 32))
    if bad == "int64_cu_seqlens":
        cu = cu.long()
    inputs = tuple(t[0] for t in FAMILIES[family].make_inputs((32, 32), 2))
    paged = {"scale": 128**-0.5, "initial_state": pool, "state_indices": routes, "has_initial_state": mask}
    with pytest.raises((ValueError, TypeError), match="paged state pool|state_indices|has_initial_state|cu_seqlens"):
        if family == "kda":
            kda.kda_forward(*inputs, cu, intra_chunk_dtypes="bf16", **paged)
        else:
            gdn.gdn_forward(*inputs, cu, **paged)
