"""warpdrive paged KDA and GDN prefill at shapes whose unpaged plan chains (NOTE [Paged piece chain])."""

from collections.abc import Callable
from types import ModuleType
from typing import NamedTuple

import pytest
import torch

pytest.importorskip("cutlass.cute", reason="the warpdrive backend requires CuTeDSL")

from attn_gym._backends.arch import cuda_runs_sm100_kernels
from attn_gym.linear import StateCheckpoints, chunk_gdn, chunk_kda, paged_chunk_gdn, paged_chunk_kda
from attn_gym.linear._delta_rule.triton import paged_state as triton_paged_state
from attn_gym.linear._delta_rule.warpdrive import gdn_prefill, kda_prefill
from attn_gym.linear._delta_rule.warpdrive.bundles import gdn_chain_forward, kda_chain_forward
from attn_gym.linear._delta_rule.warpdrive.drivers import gdn, kda
from attn_gym.linear._delta_rule.warpdrive.drivers.plan import PieceTable
from attn_gym.testing import cumulative_sequence_offsets, make_gdn_test_inputs, strided_state_pool
from attn_gym.testing.kda import make_kda_test_inputs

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


def _assert_bitwise(actual: torch.Tensor, expected: torch.Tensor, name: str) -> None:
    assert actual.dtype == expected.dtype and actual.shape == expected.shape, name
    assert torch.equal(actual.view(torch.uint8), expected.view(torch.uint8)), name


def _chained(lengths, heads, driver) -> None:
    if not driver.ForwardPlan.build(sum(lengths), len(lengths), heads, 128, "cuda").chain:
        pytest.skip("the planner does not chain this pack on this GPU")


def _poison_allocations(monkeypatch) -> None:
    """Fill floating ``torch.empty``/``torch.empty_like`` allocations with NaN, so a row the chain skips shows."""
    for name in ("empty", "empty_like"):
        allocate = getattr(torch, name)

        def poisoned(*args, allocate=allocate, **kwargs):
            tensor = allocate(*args, **kwargs)
            return tensor.fill_(float("nan")) if tensor.is_floating_point() else tensor

        monkeypatch.setattr(torch, name, poisoned)


def _unpaged_reference(
    family: Family,
    inputs: tuple[torch.Tensor, ...],
    cu_seqlens: torch.Tensor,
    pool: torch.Tensor,
    routes: torch.Tensor,
    resumed: torch.Tensor | None,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Run the unpaged chunk call on the routed seeds; update the caller's expected pool."""
    loads = routes > 0 if resumed is None else (routes > 0) & resumed
    seed = torch.where(loads[:, None, None, None], pool[routes.clamp_min(0).long()].float(), 0)
    output, final = family.chunk(
        *inputs, seed, cu_seqlens=cu_seqlens, output_final_state=True, kernel_options=WARPDRIVE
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
def test_paged_chain_matches_unpaged_bitwise(family, dtype, monkeypatch) -> None:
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

    _poison_allocations(monkeypatch)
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
    reference, final = _unpaged_reference(family, inputs, cu, expected_pool, routes, resumed)
    if resumed is not None:
        _assert_bitwise(final[3], torch.zeros_like(final[3]), "empty fresh sequence")
        _assert_bitwise(storage[2], initial[2], "empty resumed slot and padding")
    _assert_bitwise(output, reference, "output")
    _assert_bitwise(storage, expected, "state pool and padding")


# Sequence 1 duplicates sequence 0 up to its own length, so its final state is the scan sequence 0
# checkpoints there. Shared wave: that is sequence 0's first piece end (192 tokens). Length-aware:
# both long sequences have earlier cuts at 688 and 1376, so the checkpoint lies 672 tokens into
# sequence 0's last piece.
CHECKPOINT_PACKS = {
    ("kda", "shared"): ((2064, 192, 256, 16, 79, 0, 256), PieceTable(21)),
    ("kda", "length-aware"): ((2064, 2048, 256, 16, 79, 0, 256), PieceTable(15, span_budget=8)),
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
# Paged GDN does not chain checkpointed calls yet.
@pytest.mark.parametrize("family", ["kda"])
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
    output, final = _unpaged_reference(family, inputs, cu, expected_cache, routes, None)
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
    actual = family.paged(*inputs, cache, routes, cu_seqlens=cu, state_checkpoints=requests, kernel_options=WARPDRIVE)
    if op is None:
        # The checkpointed call ran the chain.
        after = compile_chain.cache_info()
        assert after.hits + after.misses == before.hits + before.misses + 1
    _assert_bitwise(actual, output, "output")
    _assert_bitwise(cache, expected_cache, "cache")
    _assert_bitwise(pool, expected_pool, "checkpoints")
    if op is not None:
        checks = op.checks()
        assert checks.liveness not in ("error", "possible deadlock"), op.describe()
        assert "missing fence" not in checks.fences.values(), op.describe()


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
def test_driver_rejects_bad_metadata_before_gather(family, bad, monkeypatch) -> None:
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
