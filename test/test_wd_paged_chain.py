"""warpdrive paged KDA prefill at shapes whose unpaged plan chains (NOTE [Paged piece chain])."""

import pytest
import torch

pytest.importorskip("cutlass.cute", reason="the warpdrive backend requires CuTeDSL")

from attn_gym._backends.arch import cuda_runs_sm100_kernels
from attn_gym.linear import StateCheckpoints, chunk_kda, paged_chunk_kda
from attn_gym.linear._delta_rule.warpdrive.bundles import kda_chain_forward
from attn_gym.linear._delta_rule.warpdrive.drivers import kda
from attn_gym.testing import cumulative_sequence_offsets, strided_state_pool
from attn_gym.testing.kda import make_kda_test_inputs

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
def test_paged_chain_matches_unpaged_bitwise(dtype, monkeypatch) -> None:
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
    empty_like = torch.empty_like

    def poisoned(*args, **kwargs):
        tensor = empty_like(*args, **kwargs)
        return tensor.fill_(float("nan")) if tensor.is_floating_point() else tensor

    def paged():
        return paged_chunk_kda(
            *inputs, pool, routes, cu_seqlens=cu, has_initial_state=resumed, kernel_options=WARPDRIVE
        )

    monkeypatch.setattr(torch, "empty_like", poisoned)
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
def test_sequence_end_checkpoint_matches_updated_slot_on_a_chained_shape() -> None:
    lengths, heads = (32768,), 16
    _chained(lengths, heads)
    inputs = make_kda_test_inputs(sum(lengths), heads=heads, seed=7)
    pool = torch.zeros(3, heads, 128, 128, device="cuda")
    pool[2].fill_(float("nan"))
    checkpoints = StateCheckpoints(
        pool,
        torch.tensor(lengths, dtype=torch.int32, device="cuda"),
        torch.full((1,), 2, dtype=torch.int32, device="cuda"),
    )
    paged_chunk_kda(
        *inputs,
        pool,
        torch.ones(1, dtype=torch.int32, device="cuda"),
        cu_seqlens=cumulative_sequence_offsets(lengths),
        state_checkpoints=checkpoints,
        kernel_options=WARPDRIVE,
    )
    _assert_bitwise(pool[2], pool[1], "checkpoint at the sequence end")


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
def test_driver_rejects_bad_metadata_before_gather(bad, monkeypatch) -> None:
    monkeypatch.setattr(kda.ForwardPlan, "build", lambda *_: kda.ForwardPlan(kda.PieceTable(4), 1, 1))
    monkeypatch.setattr(kda, "gather_paged_states", lambda *_: pytest.fail("unsafe gather"))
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
