"""warpdrive paged KDA and GDN prefill at shapes whose unpaged plan chains (NOTE [Paged piece chain])."""

from collections.abc import Callable, Iterator
from contextlib import contextmanager
from types import ModuleType
from typing import NamedTuple

import pytest
import torch

pytest.importorskip("cutlass.cute", reason="the warpdrive backend requires CuTeDSL")

from attn_gym._backends.arch import cuda_runs_sm100_kernels
from attn_gym.linear import StateCheckpoints, chunk_gdn, chunk_kda, paged_chunk_gdn, paged_chunk_kda
from attn_gym.linear._delta_rule.warpdrive import gdn_prefill, kda_prefill
from attn_gym.linear._delta_rule.warpdrive.bundles import gdn_chain_forward, kda_chain_forward
from attn_gym.linear._delta_rule.warpdrive.drivers import gdn, kda
from attn_gym.linear._delta_rule.warpdrive.drivers.plan import PieceTable
from attn_gym.linear.gdn.impl.warpdrive import _paged_chunk_state_forward as gdn_forward
from attn_gym.linear.kda.impl.warpdrive import _paged_chunk_state_forward as kda_forward
from attn_gym.testing import (
    assert_bitwise,
    cumulative_sequence_offsets,
    int32_tensor,
    make_gdn_test_inputs,
    paged_chunk_reference,
    sentinel_state_checkpoints,
    strided_state_pool,
)
from attn_gym.testing.kda import assert_matches_fused, make_kda_test_inputs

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


@pytest.mark.parametrize("dtype", [torch.float32, torch.bfloat16], ids=["resumed", "mixed-graph"])
@pytest.mark.parametrize("family", FAMILIES)
@torch.no_grad()
def test_paged_chain_matches_unpaged_bitwise(family, dtype, monkeypatch, request) -> None:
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
        return family.paged(*inputs, pool, routes, cu_seqlens=cu, has_initial_state=resumed, kernel_options=WARPDRIVE)

    # NaN-filled allocations show any row the chain skips; ``monkeypatch.undo`` lifts them.
    request.getfixturevalue("nan_filled_empty")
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
    monkeypatch.undo()
    expected = initial.clone()
    expected_pool = expected[:, : pool[0].numel()].view_as(pool)
    reference, _ = paged_chunk_reference(family.chunk, inputs, cu, expected_pool, routes, resumed, WARPDRIVE)
    assert_bitwise(output, reference, "output")
    assert_bitwise(storage, expected, "state pool and padding")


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


@contextmanager
def _assert_chain_launch(monkeypatch: pytest.MonkeyPatch, family: Family, *, checked: bool) -> Iterator[None]:
    """Check the chain cache lookup or, for a fresh checked build, the prefill's trace."""
    compile_chain = family.chain_bundle._compile_chain_forward
    if not checked:
        before = compile_chain.cache_info()
        yield
        after = compile_chain.cache_info()
        assert after.hits + after.misses == before.hits + before.misses + 1
        return

    make = getattr(family.prefill_module, family.prefill)
    op = None

    def checked_op(*args, **kwargs):
        nonlocal op
        op = make(*args, checked=True, alias_check="strict", **kwargs)
        return op

    with monkeypatch.context() as patch:
        patch.setattr(family.prefill_module, family.prefill, checked_op)
        patch.setattr(compile_chain, "by_args", compile_chain.__wrapped__)
        yield
    assert op is not None, "the chain prefill was not built"
    checks = op.checks()
    assert checks.liveness not in ("error", "possible deadlock", "possible phase lap"), op.describe()
    assert "missing fence" not in checks.fences.values(), op.describe()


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
    monkeypatch.setattr(family.driver.ForwardPlan, "build", lambda *_, **__: family.driver.ForwardPlan(pieces, 1, sm))
    inputs = family.make_inputs(lengths, 2)
    for x in inputs:
        x[:, lengths[0] : lengths[0] + stop].copy_(x[:, :stop])
    routes = int32_tensor([1, 2, 0, 3, 4, 5, 6])
    cu = cumulative_sequence_offsets(lengths)
    generator = torch.Generator("cuda").manual_seed(3)
    cache = (torch.randn(14, 2, 128, 128, device="cuda", generator=generator) * 0.01).bfloat16()
    cache[1].copy_(cache[2])
    pool = cache if shared else cache.float()
    expected_cache = cache.clone()
    output, final = paged_chunk_reference(family.chunk, inputs, cu, expected_cache, routes, None, WARPDRIVE)
    expected_pool = expected_cache if shared else pool.clone()
    # Null route 2, unaligned 63, and 64 past an empty sequence publish nothing.
    positions = [stop, 0, 64, 64, 63, 64, lengths[6]]
    for sequence, final_of in ((0, 1), (3, 3), (6, 6)):
        if positions[sequence] <= lengths[sequence]:
            expected_pool[7 + sequence] = final[final_of]
    requests = StateCheckpoints(
        pool, routes.new_tensor(positions), torch.arange(7, 14, device="cuda", dtype=torch.int32)
    )
    if variant == "wide":
        monkeypatch.setattr(family.chain_bundle, "requires_int64_abi", lambda *_: True)
    with _assert_chain_launch(monkeypatch, family, checked=variant == "checked"):
        actual = family.paged(
            *inputs, cache, routes, cu_seqlens=cu, state_checkpoints=requests, kernel_options=WARPDRIVE
        )
    assert_bitwise(actual, output, "output")
    assert_bitwise(cache, expected_cache, "cache")
    assert_bitwise(pool, expected_pool, "checkpoints")


@pytest.mark.parametrize("family", FAMILIES)
@pytest.mark.parametrize(
    "dtype,checked",
    [(torch.float32, False), (torch.bfloat16, False), (torch.bfloat16, True)],
    ids=["fp32", "bf16", "bf16-checked"],
)
@torch.no_grad()
def test_chain_commit_boundary(monkeypatch, family, dtype, checked) -> None:
    # With 22 slots both families cut sequence 0 every 128 tokens: its boundary belongs
    # to the penultimate piece, not the one-token tail. Sequence 1 commits inside the last
    # piece (KDA starts it at 224, GDN at 256), and sequence 2 commits its aligned end.
    lengths = (897, 321, 512, 33, 47, 0, 0, 96)
    driver = FAMILIES[family].driver
    plan = driver.ForwardPlan(PieceTable(22), 1, torch.cuda.get_device_properties().multi_processor_count)
    monkeypatch.setattr(driver.ForwardPlan, "build", lambda *_, **__: plan)
    if family == "kda":
        forward = kda_forward
        inputs = make_kda_test_inputs(sum(lengths), heads=2, seed=7, gate_scale=0.1, normalize_qk=True)
        options = {"intra_chunk_dtypes": "tf32+bf16"}
    else:
        forward = gdn_forward
        inputs = _gdn_inputs(lengths, 2)
        options = {}
    routes = int32_tensor([3, 1, 2, 4, 5, 6, 7, -1])
    resumed = torch.tensor([True, False, True, True, False, True, False, True], device="cuda")
    generator = torch.Generator("cuda").manual_seed(5)
    initial = torch.randn(8, 2, 128, 128, device="cuda", dtype=dtype, generator=generator) * 0.05
    if dtype == torch.bfloat16:
        # A resumed short sequence must not round-trip through the chain's FP32 seeds.
        initial[4].view(torch.int16)[0, 0, 0] = 0x7FC1
    cu = cumulative_sequence_offsets(lengths)

    def run(positions, *, commit, invariant=False):
        cache = initial.clone()
        requests = sentinel_state_checkpoints(positions, (2, 128, 128))
        output = forward(
            *inputs,
            cache,
            routes,
            cu_seqlens=cu,
            has_initial_state=resumed,
            scale=128**-0.5,
            state_checkpoints=requests,
            commit_boundary=commit,
            device_plan=False,
            batch_invariant=invariant,
            **options,
        )
        return output, cache, requests.state_pool

    positions = [896, 64, 128, 0, 0, 0, 0, 64]
    reference, _, checkpoints = run(positions, commit=False)
    _, _, boundaries = run([n // 64 * 64 for n in lengths], commit=False)
    expected = initial.clone()
    expected[routes[:3].long()] = boundaries[1:4].to(dtype)
    expected[5].zero_()
    expected[7].zero_()
    with _assert_chain_launch(monkeypatch, FAMILIES[family], checked=checked):
        output, cache, saved = run(positions, commit=True)
    assert_bitwise(output, reference, "chain output")
    assert_bitwise(cache, expected, "committed pool")
    assert_bitwise(saved, checkpoints, "independent checkpoints")
    uncut, uncut_cache, _ = run(positions, commit=True, invariant=True)
    assert_matches_fused(output[:, : sum(lengths[:3])], uncut[:, : sum(lengths[:3])], "chain vs uncut output")
    assert_matches_fused(cache[1:4], uncut_cache[1:4], "chain vs uncut boundary states")


@torch.no_grad()
def test_gdn_chain_checkpoint_differs_from_batch_invariant_control(monkeypatch):
    """The resumed length-aware GDN pack publishes a checkpoint inside sequence 0's last piece.
    The chained default and the uncut ``batch_invariant`` call each match their own unpaged plan,
    and their checkpoints differ, so the chained checks above see the chain's entry states."""
    lengths, pieces = CHECKPOINT_PACKS["gdn", "length-aware"]
    family = FAMILIES["gdn"]
    sm = torch.cuda.get_device_properties().multi_processor_count
    monkeypatch.setattr(family.driver.ForwardPlan, "build", lambda *_, **__: family.driver.ForwardPlan(pieces, 1, sm))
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
        output, final = paged_chunk_reference(family.chunk, inputs, cu, expected_cache, routes, None, options)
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
    monkeypatch.setattr(family.driver.ForwardPlan, "build", lambda *_, **__: family.driver.ForwardPlan(pieces, 1, sm))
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


def test_dead_zone_inference_keeps_the_uncut_plan() -> None:
    """At two SMs per sequence and head only a forward that saves its piece states for a
    backward chains (NOTE [Chain plans]); a skewed pack there would chain several
    times faster, a balanced pack of the same shape 1.2x slower. ``paged_chunk_gdn`` and no-grad
    ``chunk_gdn`` keep the uncut d_v split, the plan before the paired chain: with slow gates their
    bits equal those of the ``batch_invariant`` call, which pins the uncut plan."""
    device = torch.device("cuda")
    lengths = [12000, 900, 0, 231]
    num_sm = torch.cuda.get_device_properties(device).multi_processor_count
    heads = num_sm // (2 * len(lengths))
    plan_args = (sum(lengths), len(lengths), heads, 128, device)
    assert gdn.ForwardPlan.build(*plan_args) == gdn.ForwardPlan.uncut(len(lengths), heads, 128, num_sm)
    assert gdn.ForwardPlan.build(*plan_args, True).chain
    inputs = make_gdn_test_inputs(lengths, key_heads=1, value_heads=heads, gate_pattern="near_zero")
    q, k, value, gate, beta = inputs[:5]
    offsets = cumulative_sequence_offsets(lengths)
    seed = torch.randn(len(lengths), heads, 128, 128, device=device) * 0.01
    pool = torch.cat([torch.full_like(seed[:1], float("nan")), seed])  # slot 0 is the null route
    routes = torch.arange(1, len(lengths) + 1, dtype=torch.int32, device=device)
    with torch.no_grad():
        output = paged_chunk_gdn(
            q, k, value, gate, beta, pool, routes, cu_seqlens=offsets, kernel_options=WARPDRIVE
        )  # fmt: skip
        expected, final = chunk_gdn(
            q, k, value, gate, beta, seed, cu_seqlens=offsets, output_final_state=True, kernel_options=WARPDRIVE
        )  # fmt: skip
        uncut, uncut_final = chunk_gdn(
            q, k, value, gate, beta, seed, cu_seqlens=offsets, output_final_state=True,
            kernel_options={**WARPDRIVE, "batch_invariant": True},
        )  # fmt: skip
    for got, got_final in ((output, pool[1:]), (expected, final)):
        assert torch.equal(got, uncut)
        assert torch.equal(got_final, uncut_final)
