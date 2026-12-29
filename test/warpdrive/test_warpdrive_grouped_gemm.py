import random
from itertools import accumulate

import pytest
import torch

pytest.importorskip("cutlass.cute")

import cutlass
from cutlass import Int32, cute

from attn_gym.testing.kda import assert_relative_rms_within
from attn_gym.warpdrive import (
    AtomicPersistent,
    ClusterLaunchControl,
    CtaPair,
    OneShot,
    RoleConfig,
    StaticPersistent,
)
from attn_gym.warpdrive.cache import compile_tvm_ffi, jit_cache, make_fake_compact_tensor
from attn_gym.warpdrive.examples import grouped_gemm as gg
from attn_gym.warpdrive.examples.grouped_gemm import (
    GroupedGemm,
    compile_grouped_gemm,
    grouped_gemm,
    grouped_gemm_reference,
)


def _inputs(sizes: list[int], n: int, k: int):
    torch.manual_seed(0)
    a = torch.randn(sum(sizes), k, device="cuda", dtype=torch.bfloat16)
    b = torch.randn(len(sizes), n, k, device="cuda", dtype=torch.bfloat16)
    return a, b, torch.tensor(list(accumulate(sizes)), device="cuda", dtype=torch.int32)


def _bf16_baseline_error(a, b, sizes, ref) -> float:
    """The error of per-group bf16 ``torch.mm`` against the fp32 reference."""
    worst, start = 0.0, 0
    for g, size in enumerate(sizes):
        if size:
            out = (a[start : start + size] @ b[g].T).float()
            worst = max(worst, (out - ref[start : start + size]).abs().max().item())
        start += size
    return worst


def _check(sizes, n, k, rows_after: int = 0, **config):
    """Compare against per-group fp32 matmuls; rows past the last offset must stay untouched."""
    a, b, offsets = _inputs(sizes, n, k)
    if rows_after:
        a = torch.cat([a, torch.randn(rows_after, k, device="cuda", dtype=torch.bfloat16)])
    out = torch.full((a.shape[0], n), float("nan"), device="cuda", dtype=torch.bfloat16)
    assert grouped_gemm(a, b, offsets, out=out, **config) is out
    torch.cuda.synchronize()
    ref = grouped_gemm_reference(a, b, offsets)
    rows = sum(sizes)
    err = (out[:rows].float() - ref[:rows]).abs().max().item() if rows else 0.0
    torch_err = _bf16_baseline_error(a, b, sizes, ref)
    assert err <= 2 * torch_err + 1e-3, (sizes, n, k, config, err, torch_err)
    if rows:  # fp32 accumulation followed by one bf16 output rounding
        assert_relative_rms_within(out[:rows], ref[:rows], "grouped GEMM", max_eps=1)
    assert torch.isnan(out[rows:]).all(), "rows past the last offset were written"


# (sizes, N, K, rows of A past the last offset): one compiled kernel covers them all.
SIZE_CASES = [
    ([128], 256, 64, 0),  # single group
    ([333], 520, 136, 0),  # single ragged group
    ([256] * 8, 512, 256, 0),
    ([1000, 24, 0, 129, 128, 1, 256, 300], 520, 136, 0),
    ([0, 0, 200, 0, 50, 0, 0, 7], 264, 72, 0),  # empty leading and trailing groups
    ([0] * 7 + [3], 64, 64, 0),  # all but one empty
    ([37] * 64, 1032, 200, 0),
    ([0, 1, 127, 128, 129, 255, 256, 257] * 8, 2056, 264, 0),
    ([300, 0, 128, 77], 512, 256, 131),  # A holds more rows (padded routing buffers)
    ([5, 0, 1000], 2056, 1032, 0),
    ([0, 0, 0, 5], 8, 8, 0),
]


def test_grouped_gemm_shapes_and_routings_reuse_one_compile(requires_blackwell):
    """Shapes, G and the routing are runtime values of one compiled kernel."""
    sizes, n, k, rows_after = SIZE_CASES[0]
    _check(sizes, n, k, rows_after)  # the default configuration is compiled (or loaded) once
    before = compile_grouped_gemm.cache_info()
    for sizes, n, k, rows_after in SIZE_CASES[1:]:
        _check(sizes, n, k, rows_after)
    after = compile_grouped_gemm.cache_info()
    assert after.currsize == before.currsize, "a shape or offset change compiled another kernel"
    assert after.misses == before.misses
    assert after.hits == before.hits + len(SIZE_CASES) - 1  # one launch each


def _skewed_sizes(groups: int, total: int, seed: int = 0) -> list[int]:
    """Heavy-tailed routing as in the benchmark: a few large groups, an eighth of them empty."""
    gen = torch.Generator().manual_seed(seed)
    weights = torch.rand(groups, generator=gen) ** 3
    weights[torch.randperm(groups, generator=gen)[: groups // 8]] = 0
    sizes = (weights / weights.sum() * total).floor().to(torch.int64)
    sizes[sizes.argmax()] += total - int(sizes.sum())
    return sizes.tolist()


SCHEDULE_SIZES = {
    "skewed_96": _skewed_sizes(96, 6000),
    "empty_runs": [0] * 30 + [5] + [0] * 40 + [300] + [0] * 9,
}


@pytest.mark.parametrize(
    "schedule",
    [OneShot(), StaticPersistent(), AtomicPersistent(), ClusterLaunchControl()],
    ids=lambda s: s.get_key(),
)
def test_grouped_gemm_schedules(requires_blackwell, schedule):
    """Every schedule runs every tile once, whether a unit's indices cross several groups per
    item (a full grid) or walk through all of them (7 CTAs)."""
    for sizes in SCHEDULE_SIZES.values():
        for max_ctas in (None, 7):
            _check(sizes, 264, 72, schedule=schedule, max_ctas=max_ctas)


@pytest.mark.parametrize("schedule", [AtomicPersistent(), StaticPersistent()], ids=lambda s: s.get_key())
@pytest.mark.parametrize("cluster", [None, CtaPair()], ids=["cta", "pair"])
def test_grouped_gemm_ragged_loads(requires_blackwell, cluster, schedule):
    """Wrap the input ring across empty groups and every number of 32-row A boxes."""
    sizes = [1000, 24, 0, 1, 5, 31, 32, 33, 65, 127, 128, 129, 161, 193, 255, 256, 257, 300]
    _check(sizes, 520, 136, schedule=schedule, cluster=cluster, max_ctas=4)


@pytest.mark.parametrize("cluster", [None, CtaPair()], ids=["cta", "pair"])
def test_grouped_gemm_stale_rows(requires_blackwell, cluster):
    """Fill every A stage with NaNs, skip boxes in the next group, then need them again."""
    # One work unit and one N tile force stage reuse across group boundaries.
    a, b, offsets = _inputs([256, 1, 129, 256], 256, 384)
    a[:256].fill_(float("nan"))
    a.round_()  # Small integer products sum exactly in fp32.
    b.round_()
    out = grouped_gemm(a, b, offsets, cluster=cluster, max_ctas=2 if cluster else 1)
    ref = grouped_gemm_reference(a, b, offsets).bfloat16()
    torch.testing.assert_close(out, ref, rtol=0, atol=0, equal_nan=True)


@pytest.mark.parametrize("cluster", [None, CtaPair()], ids=["cta", "pair"])
def test_grouped_gemm_checked_groups_inside_the_first_store_box(requires_blackwell, cluster):
    """Groups ending before row 128 store through per-item descriptor slots, and a pair's peer
    can hold no rows of a group: the checked build keeps every slot and selector index in
    bounds, with fewer than 128 rows in all (a select extent of 1) and with more. Rows after a
    last group ending early stay unwritten, so its store clips at the group's end, not at the
    tensor's. The output view starts at the output, so no bounds check is opted out."""
    for sizes, rows_after in (([5, 5], 0), ([10], 16), ([1, 0, 126, 1, 200], 0)):
        _check(sizes, 264, 72, rows_after, cluster=cluster, checked=True)
    _check([1, 32, 33, 128, 129, 256], 264, 456, cluster=cluster, checked=True, max_ctas=2)
    # The instance grouped_gemm launched: it builds with schedule=None explicitly.
    op = GroupedGemm.get_or_build(schedule=None, cluster=cluster, checked=True)
    assert "domain_offset @" not in op.describe()


def test_grouped_gemm_slots_keyed_by_n_tile(requires_blackwell, monkeypatch):
    """Each n-tile of a group ending before row 128 writes its own descriptor slot, so CTAs
    storing the group's n-tiles never share one; no other slot is written."""
    made, real = [], gg.output_tma_slots

    def prefilled(*args):
        made.append(real(*args).fill_(-1))
        return made[-1]

    monkeypatch.setattr(gg, "output_tma_slots", prefilled)
    _check([5, 5], 264, 72)
    (slots,) = made
    written = (slots.view(11, -1, slots.shape[1]) != -1).any(-1).cpu()
    assert written.shape[1] > 1, "one n-tile cannot tell the keys apart"
    expected = torch.zeros_like(written)
    expected[[5, 10]] = True
    torch.testing.assert_close(written, expected)


CONFIGS = [
    {"tile_n": 128},
    {"tile_n": 224, "epi_tile_n": 16, "c_stages": 3},
    {"ab_stages": 2, "acc_stages": 1},
    {"roles": {"epilogue": RoleConfig(range(4), regs=152)}},
]


@pytest.mark.parametrize(
    "config",
    CONFIGS,
    ids=["_".join(f"{k}{v}" for k, v in c.items() if k != "roles") or "roles" for c in CONFIGS],
)
def test_grouped_gemm_configs(requires_blackwell, config):
    _check([1000, 24, 0, 129, 128, 1, 256, 300], 520, 136, **config)


def test_grouped_gemm_unaligned_epilogue(requires_blackwell):
    """Epilogue on warps 2-5 (no budgets), straddling two warpgroups: its TMEM rows follow the
    hardware warp quadrant, its TMA-store warp the role."""
    roles = {
        "load": RoleConfig(0),
        "mma": RoleConfig(1, cta="leader"),
        "epilogue": RoleConfig(range(2, 6)),
    }
    _check([1000, 24, 0, 129, 128, 1, 256, 300], 520, 136, roles=roles)


def _launch_count(groups: int, total_m: int, n_tiles: int, tile_m: int) -> int:
    mapping = gg.GroupedTiles(tile_m)
    offsets = torch.empty(groups, device="meta", dtype=torch.int32)  # only shape is known
    return int(mapping.count64(mapping.bind((offsets, total_m, n_tiles))))


@pytest.mark.parametrize("tile_m", [128, 256])
@pytest.mark.parametrize(
    "sizes",
    [
        [128],
        [1000, 24, 0, 129, 128, 1, 256, 300],
        [0, 0, 200, 0, 50, 0, 0, 7],
        [0] * 7 + [3],
        [37] * 64,
        [0, 1, 127, 128, 129, 255, 256, 257] * 16,
    ],
    ids=["one", "ragged", "empty_runs", "last_only", "small_64", "mixed_128"],
)
def test_grouped_tiles_launch_covers_every_tile(sizes, tile_m):
    """The host reserves enough slots without knowing the routing."""
    tiles = sum(len(range(0, size, tile_m)) for size in sizes)
    assert _launch_count(len(sizes), sum(sizes), 1, tile_m) >= tiles


@pytest.mark.parametrize("sizes", [[0] * 253 + [1, 1, 1], [1, 1, 257]], ids=["sparse", "dense"])
def test_grouped_tiles_worst_case_routing_fills_the_launch(sizes):
    """One row per active group, then whole extra tiles: no unused slots are necessary."""
    tile_m, n_tiles = 128, 3
    slots = _launch_count(len(sizes), sum(sizes), n_tiles, tile_m)
    assert slots == n_tiles * sum(len(range(0, size, tile_m)) for size in sizes)


class DecodeProbe:
    """Decodes ``indices`` in order on one warp with ``GroupedTiles``, threading the state, and
    decodes each again from a fresh ``start`` state: ``out[i] = (keep, words..., fresh keep,
    fresh words...)``."""

    def __init__(self, tile_m: int):
        self.mapping = gg.GroupedTiles(tile_m=tile_m)

    @cute.kernel
    def kernel(self, space, indices: cute.Tensor, out: cute.Tensor):
        mapping = self.mapping
        state = mapping.start(space)
        for i in cutlass.range(indices.shape[0], unroll=1):
            keep, words, state = mapping.decode(indices[i], space, state)
            fresh_keep, fresh, _ = mapping.decode(indices[i], space, mapping.start(space))
            row = (cutlass.select_(keep, 1, 0), *words, cutlass.select_(fresh_keep, 1, 0), *fresh)
            if cute.arch.lane_idx() == 0:
                for j in cutlass.range_constexpr(len(row)):
                    out[i, j] = Int32(row[j])

    @cute.jit
    def __call__(self, offsets, total_m: Int32, n_tiles: Int32, indices, out, stream):
        space = self.mapping.bind((offsets, total_m, n_tiles))
        self.kernel(space, indices, out).launch(grid=(1, 1, 1), block=(32, 1, 1), stream=stream)

    def __cute_cache_key__(self):
        return ("grouped_decode_probe", self.mapping)


@jit_cache
def compile_decode_probe(op: DecodeProbe):
    i32 = cutlass.Int32
    return compile_tvm_ffi(
        op,
        make_fake_compact_tensor(i32, (cute.sym_int(),)),
        Int32(1),
        Int32(1),
        make_fake_compact_tensor(i32, (cute.sym_int(),)),
        make_fake_compact_tensor(i32, (cute.sym_int(), 10)),
        name=f"grouped_decode_probe{op.mapping.tile_m}",
    )


def _check_decode_orders(
    offsets: list[int], total_m: int, n_tiles: int, tile_m: int, orders: dict[str, list[int]]
) -> None:
    # The valid items are the concatenation of the groups' row tiles, with n fastest.
    # Ranges keep even the Int32-limit routing cheap to index.
    groups, start = [], 0
    for offset in offsets:
        end = min(max(offset, start), total_m)
        groups.append(range(start, end, tile_m))
        start = end
    assert _launch_count(len(groups), total_m, n_tiles, tile_m) >= sum(map(len, groups)) * n_tiles

    def expected(index: int) -> tuple[int, int, int, int, int] | None:
        mt, nt = divmod(index, n_tiles)
        for g, starts in enumerate(groups):
            if mt < len(starts):
                row0 = starts[mt]
                return 1, g, row0, min(starts.stop - row0, tile_m), nt
            mt -= len(starts)
        return None  # padding: only the keep bit matters

    fn = compile_decode_probe(DecodeProbe(tile_m))
    ends = torch.tensor(offsets, dtype=torch.int32, device="cuda")
    for name, order in orders.items():
        indices = torch.tensor(order, dtype=torch.int32, device="cuda")
        out = torch.full((len(order), 10), -1, dtype=torch.int32, device="cuda")
        fn(ends, total_m, n_tiles, indices, out)
        for index, row in zip(order, out.tolist(), strict=True):
            item = expected(index)
            if item is None:
                assert row[0] == row[5] == 0, (name, index, row)
            else:
                assert tuple(row[:5]) == tuple(row[5:]) == item, (name, index, row)


def _index_orders(count: int, units: int, seed: int) -> dict[str, list[int]]:
    rng = random.Random(seed)
    return {
        "strided": [i for b in range(min(units, count)) for i in range(b, count, units)],
        "ascending": list(range(count)),
        "descending": list(range(count - 1, -1, -1)),
        "random": rng.sample(range(count), count),
        "jumps": [rng.choice([0, count - 1, rng.randrange(count)]) for _ in range(count)],
    }


@pytest.mark.parametrize("tile_m", [128, 256])
@pytest.mark.parametrize(
    "sizes, n_tiles, extra_rows",
    [
        ([1000, 24, 0, 129, 128, 1, 256, 300], 3, 0),
        ([0, 0, 200, 0, 50, 0, 0, 7], 1, 131),  # rows past the last offset: trailing slots
        ([37] * 64, 5, -400),  # offsets past A: clamped
        ([300, -100, 50, 400, -500, 90, 0, 7], 2, 0),  # out of order: clamped to the last end
        # A dip at group 31 stays below the carried row for two full warp-sized stripes.
        ([0] * 30 + [513, -450] + [0] * 94 + [100, 500, -80, 2, 700], 2, 0),
    ],
    ids=["ragged", "empty_runs", "clamped", "unordered", "unordered_long_empty_run"],
)
def test_grouped_tiles_state_never_changes_the_item(requires_blackwell, sizes, n_tiles, extra_rows, tile_m):
    """Stateful decoding must match a fresh decode and the host reference at every index.

    Cover static-persistent strides, ascending, descending, random, and large jumps.
    """
    offsets = list(accumulate(sizes))
    total_m = offsets[-1] + extra_rows
    count = _launch_count(len(sizes), total_m, n_tiles, tile_m)
    _check_decode_orders(offsets, total_m, n_tiles, tile_m, _index_orders(count, 7, len(sizes)))


@pytest.mark.parametrize("tile_m", [128, 256])
def test_grouped_tiles_extreme_offsets_stay_in_int32(requires_blackwell, tile_m):
    """Offsets at the Int32 extremes with ``total_M`` at the host's bound: every decoded row
    stays inside ``A`` and the stateful decode still matches the reference."""
    G, n_tiles = 6, 3
    total_m = 2**31 - 1 - (G + 1) * gg.MAX_TILE_M
    offsets = [2**31 - 1, -(2**31), 5, 2**30, 2**30 + 7, 2**31 - 1]
    count = _launch_count(G, total_m, n_tiles, tile_m)
    rng = random.Random(tile_m)
    order = [0, 1, 2, 3, count - 1, count - 2, 3 * (2**30 // tile_m), count // 2, 0]
    order += [rng.randrange(count) for _ in range(40)]
    _check_decode_orders(offsets, total_m, n_tiles, tile_m, {"extreme": order})


def test_grouped_gemm_zero_work(requires_blackwell):
    """Empty K writes zeros over the covered rows only; an empty output or G=0 launches
    nothing and leaves ``out`` alone."""
    a, b, offsets = _inputs([64, 0, 24], 24, 0)
    a = torch.cat([a, a[:10]])
    out = torch.full((98, 24), float("nan"), device="cuda", dtype=torch.bfloat16)
    assert grouped_gemm(a, b, offsets, out) is out
    torch.cuda.synchronize()
    assert torch.equal(out[:88], torch.zeros_like(out[:88]))
    assert torch.isnan(out[88:]).all()
    a, b, offsets = _inputs([0, 0], 8, 64)
    assert grouped_gemm(a, b, offsets).shape == (0, 8)
    a, b, offsets = _inputs([], 8, 64)
    a = torch.randn(16, 64, device="cuda", dtype=torch.bfloat16)
    out = torch.full((16, 8), float("nan"), device="cuda", dtype=torch.bfloat16)
    assert grouped_gemm(a, b, offsets, out) is out
    assert torch.isnan(out).all()


def test_grouped_gemm_clamps_offsets_to_a(requires_blackwell):
    """Out-of-bounds offsets must not read or write outside A.

    Compute existing rows with the group named by the offsets; ignore nonexistent rows.
    """
    sizes = [64, 300]
    a, b, offsets = _inputs(sizes, 72, 64)
    a = a[:200].clone()  # offsets say [0, 64) and [64, 364) but A has 200 rows
    out = torch.full((200, 72), float("nan"), device="cuda", dtype=torch.bfloat16)
    grouped_gemm(a, b, offsets, out=out)
    torch.cuda.synchronize()
    ref = torch.cat([a[:64].float() @ b[0].float().T, a[64:].float() @ b[1].float().T])
    assert (out.float() - ref).abs().max().item() <= 0.1


@pytest.mark.parametrize("schedule", [StaticPersistent(), AtomicPersistent()], ids=["static", "atomic"])
def test_grouped_gemm_clamps_out_of_order_offsets(requires_blackwell, schedule):
    """Clamp negative or decreasing offsets to the previous group's end.

    All groups stay inside A. Here group 0 owns [0, 300), groups 1-3 are empty, and group 4
    owns the remaining rows of the 400-row input.
    """
    a, b, _ = _inputs([80] * 5, 72, 64)
    offsets = torch.tensor([300, 100, -5, 250, 2000], device="cuda", dtype=torch.int32)
    out = torch.full((400, 72), float("nan"), device="cuda", dtype=torch.bfloat16)
    grouped_gemm(a, b, offsets, out=out, schedule=schedule)
    torch.cuda.synchronize()
    ref = torch.cat([a[:300].float() @ b[0].float().T, a[300:].float() @ b[4].float().T])
    assert (out.float() - ref).abs().max().item() <= 0.1


@pytest.mark.parametrize(
    "mutate, error, match",
    [
        (lambda a, b, o: (a.float(), b, o), TypeError, "bfloat16"),
        (lambda a, b, o: (a, b, o.long()), TypeError, "int32"),
        (lambda a, b, o: (a, b[:, :, :32], o), ValueError, "incompatible shapes"),
        (lambda a, b, o: (a, b, o[:3]), ValueError, "offsets must have shape"),
        (lambda a, b, o: (a[:, ::2], b[:, :, ::2], o), ValueError, "contiguous"),
        (
            lambda a, b, o: (a[:, :60].contiguous(), b[:, :, :60].contiguous(), o),
            ValueError,
            "multiples of 8",
        ),
    ],
    ids=[
        "a_dtype",
        "offsets_dtype",
        "k_mismatch",
        "offsets_shape",
        "strided",
        "k_mod_8",
    ],
)
def test_grouped_gemm_rejects_bad_operands(requires_blackwell, mutate, error, match):
    a, b, offsets = _inputs([64, 64, 64, 64], 64, 64)
    with pytest.raises(error, match=match):
        grouped_gemm(*mutate(a, b, offsets))


def test_grouped_gemm_rejects_too_many_rows(requires_blackwell):
    """The decode's Int32 arithmetic covers ``total_M + (G + 1) * 256`` rows."""
    _, b, offsets = _inputs([64, 64], 64, 64)
    a = torch.empty(1, 64, device="cuda", dtype=torch.bfloat16).expand(2**31 - 600, 64)
    with pytest.raises(ValueError, match="fit in int32"):
        grouped_gemm(a, b, offsets)


def test_grouped_gemm_rejects_bad_out(requires_blackwell):
    a, b, offsets = _inputs([64, 64], 64, 64)
    with pytest.raises(ValueError, match="must not overlap"):
        grouped_gemm(a, b, offsets, out=a)
    with pytest.raises(ValueError, match="must not overlap"):
        grouped_gemm(a, b, offsets, out=b.view(128, 64))
    with pytest.raises(TypeError, match="out must be bfloat16"):
        grouped_gemm(a, b, offsets, out=torch.empty(128, 64, device="cuda"))
    with pytest.raises(ValueError, match="out must have shape"):
        grouped_gemm(a, b, offsets, out=torch.empty(64, 64, device="cuda", dtype=torch.bfloat16))
    with pytest.raises(ValueError, match="contiguous"):
        grouped_gemm(a, b, offsets, out=torch.empty(64, 128, device="cuda", dtype=torch.bfloat16).T)


def test_grouped_gemm_rejects_offsets_overlapping_out():
    a = torch.empty(2, 8, device="cpu", dtype=torch.bfloat16)
    b = torch.empty(2, 8, 8, device="cpu", dtype=torch.bfloat16)
    out = torch.empty_like(a)
    offsets = out.view(torch.int32).flatten()[-2:]
    with pytest.raises(ValueError, match="must not overlap .*offsets"):
        grouped_gemm(a, b, offsets, out=out)


def test_grouped_gemm_rejects_unfit_configurations():
    with pytest.raises(ValueError, match="epi_tile_n must be one of"):
        GroupedGemm(epi_tile_n=128)
    with pytest.raises(ValueError, match="multiple of epi_tile_n=64"):
        GroupedGemm(tile_n=224, epi_tile_n=64)
    with pytest.raises(ValueError, match="c_stages must be in"):
        GroupedGemm(c_stages=0)
    assert GroupedGemm(tile_n=128).get_name() != GroupedGemm().get_name()
    assert GroupedGemm(cluster=CtaPair()).work.mapping.tile_m == 256
    assert "GroupedTiles(tile_m=128, state=Window: 5 x Int32)" in GroupedGemm().describe()
