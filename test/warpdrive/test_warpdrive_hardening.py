"""Test TMA checks and boundaries between managed and raw synchronization.

Cover raw state, signals, roles, barriers, overrides, and per-site opt-outs, plus a
mixed managed/raw GEMM and the raw-interop example.
"""

import re
import warnings
from dataclasses import dataclass, fields
from types import SimpleNamespace

import pytest
import torch

pytest.importorskip("cutlass.cute")

import cutlass
from cuda.bindings import driver as cuda
from cutlass import Int32, cute, pipeline
from cutlass.cute.nvgpu import cpasync, tcgen05
from kernel_ptx import compile_ptx

from attn_gym.testing.warpdrive import raises_protocol
from attn_gym.warpdrive import (
    Barriers,
    Cluster,
    Consumer,
    CtaPair,
    Producer,
    ProtocolError,
    Ring,
    RoleConfig,
    SingleCta,
    Slots,
    StaticPersistent,
    Threads,
    Tma,
    Tmem,
    Umma,
    WarpSpecialized,
    WorkCursor,
    WorkStream,
    ptx_check,
    role,
    unchecked,
)
from attn_gym.warpdrive.cache import compile_tvm_ffi, jit_cache, make_fake_compact_tensor
from attn_gym.warpdrive.examples.gemm import Gemm, GemmParams
from attn_gym.warpdrive.examples.persistent_gemm import PersistentGemm, compile_persistent_gemm
from attn_gym.warpdrive.examples.raw_interop import (
    WORDS,
    RawInterop,
    compile_raw_interop,
    raw_interop,
)
from attn_gym.warpdrive.primitives.ragged_tma import descriptor_at
from attn_gym.warpdrive.primitives.tma_tiles import TiledTma, wrap_tma

TILE_ROWS = 64  # one 64x64 bf16 TMA tile per stage
TILE_BYTES = TILE_ROWS * 64 * 2
DELAY = 200_000  # cycles: far longer than one try_acquire probe may suspend


@cute.jit
def spin(cycles):
    start = cute.arch.clock64()
    while cute.arch.clock64() - start < cycles:
        pass


# TMA toy: a load role copies 64x64 tiles into a 2-stage ring; the consumer records the first
# element of each tile (tile i holds the value i + 1), each after spinning ``delay`` cycles.
# ``consumer_cta`` places the consumer: in a pair, "leader" makes the channel pair-scoped (both
# CTAs' bytes complete on the leader), "all" keeps it CTA-local. ``group`` picks the atom's
# CtaGroup; ``tx`` the declared bytes; ``mode`` how the load role issues its copies.


class _TmaToy(WarpSpecialized):
    def __init__(
        self, cluster, group="ONE", tx=TILE_BYTES, mode="plain", wait="suspend", roles=None
    ):
        self.cluster = cluster
        self.roles = roles
        self.group, self.mode = group, mode
        self.ld = Ring(2, Tma(tx), Threads, wait=wait)
        suffix = "" if wait == "suspend" else f"_{wait}"
        self.key = f"{cluster.get_key()}_{self.consumer_cta}_{group.lower()}_{tx}_{mode}{suffix}"

    @role(warps=0)
    @cute.jit
    def load(self, ld: Producer, ctx):
        trips = ctx.n
        if cutlass.const_expr(self.mode == "bulk_lane_loop"):
            trips = ctx.n if cute.arch.lane_idx() == 0 else 0
        for i in cutlass.range(trips, unroll=1):
            if cutlass.const_expr(self.mode == "token"):
                token = ld.try_acquire()
                h = ld.acquire(token=token)
            elif cutlass.const_expr(self.mode == "tile_bytes"):  # less than the channel's maximum
                h = ld.acquire(bytes=TILE_BYTES)
            else:
                h = ld.acquire()
            if cutlass.const_expr(self.mode == "opaque"):
                # The barrier reaches the copy through a pointer the layer did not hand out.
                bar = cute.make_ptr(cutlass.Int64, h.barrier.toint(), cute.AddressSpace.smem, assumed_align=8)
                cute.copy(ctx.tma, ctx.tg[None, i % ctx.tiles], ctx.ts[None, h.index], tma_bar_ptr=bar)
            elif cutlass.const_expr(self.mode in ("half_opaque", "mixed_end")):
                # Two copies of the tile per stage (Tma(2 x tile)); only one through h.barrier.
                src, dst = ctx.tg[None, i % ctx.tiles], ctx.ts[None, h.index]
                cute.copy(ctx.tma, src, dst, tma_bar_ptr=h.barrier)
                if cutlass.const_expr(self.mode == "half_opaque"):
                    other = cute.make_ptr(cutlass.Int64, h.barrier.toint(), cute.AddressSpace.smem, assumed_align=8)
                else:
                    other = ld.full_barrier(h.index)
                cute.copy(ctx.tma, src, dst, tma_bar_ptr=other)
            elif cutlass.const_expr(self.mode == "nested"):
                if ctx.n > 0:  # a dynamic branch: the copy's execution count is not static
                    cute.copy(
                        ctx.tma,
                        ctx.tg[None, i % ctx.tiles],
                        ctx.ts[None, h.index],
                        tma_bar_ptr=h.barrier,
                    )
            elif cutlass.const_expr(self.mode == "rawptr"):
                bar = self.barrier_ptr("ld") + h.index  # the full barrier, not handed out
                cute.copy(ctx.tma, ctx.tg[None, i % ctx.tiles], ctx.ts[None, h.index], tma_bar_ptr=bar)
            elif cutlass.const_expr(self.mode == "bulk"):
                # A cp.async.bulk (non-tensor) copy of the whole tile, like FA4 bwd's LSE rows;
                # bulk copies do not elect a lane themselves.
                with cute.arch.elect_one():
                    cute.copy(ctx.bulk, *self.flat(ctx, i, h), mbar_ptr=h.barrier)
            elif cutlass.const_expr(self.mode == "bulk_lane0"):
                if cute.arch.lane_idx() == 0:  # a generic branch, not elect_one(): not counted
                    cute.copy(ctx.bulk, *self.flat(ctx, i, h), mbar_ptr=h.barrier)
            elif cutlass.const_expr(self.mode == "bulk_shared_unknown"):
                bar = h.barrier
                src, dst = self.flat(ctx, i, h)
                cute.copy(ctx.bulk, src, dst, mbar_ptr=bar)
                cute.copy(ctx.bulk, src, dst, mbar_ptr=bar)
                atom = ctx.bulk
                for _ in cutlass.range(ctx.n, unroll=1):
                    atom = cute.make_copy_atom(cpasync.CopyBulkG2SOp(), cutlass.BFloat16)
                cute.copy(atom, src, dst, mbar_ptr=bar)
            elif cutlass.const_expr(self.mode in ("bulk_repeat", "bulk_dynamic_repeat")):
                trips_per_stage = cutlass.Int32(2) if cutlass.const_expr(self.mode == "bulk_repeat") else ctx.n
                for _ in cutlass.range(trips_per_stage, unroll=1):
                    cute.copy(ctx.bulk, *self.flat(ctx, i, h), mbar_ptr=h.barrier)
            elif cutlass.const_expr(
                self.mode in ("bulk_direct", "bulk_lane_loop", "bulk_twice", "bulk_empty", "bulk_exact")
            ):
                cute.copy(ctx.bulk, *self.flat(ctx, i, h), mbar_ptr=h.barrier)
                if cutlass.const_expr(self.mode == "bulk_twice"):
                    cute.copy(ctx.bulk, *self.flat(ctx, i, h), mbar_ptr=h.barrier)
            elif cutlass.const_expr(self.mode == "optout"):
                with unchecked("tma", reason="toy: atom verified by hand"):
                    bar = h.barrier
                cute.copy(ctx.tma, ctx.tg[None, i % ctx.tiles], ctx.ts[None, h.index], tma_bar_ptr=bar)
            else:
                cute.copy(
                    ctx.tma,
                    ctx.tg[None, i % ctx.tiles],
                    ctx.ts[None, h.index],
                    tma_bar_ptr=h.barrier,
                )
            h.commit()
            if cutlass.const_expr(self.mode == "token"):
                if cute.arch.lane_idx() == 0:  # the probe's readiness, after the tiles
                    ctx.out[ctx.n + i] = cutlass.Float32(cutlass.Int32(token.ready))
        if cutlass.const_expr(self.mode == "tail"):
            ld.tail()
        return ld

    @cute.jit
    def flat(self, ctx, i, h):
        """The tile and its stage as flat vectors (a bulk copy moves contiguous bytes)."""
        flat = cute.make_layout(TILE_ROWS * 64)
        src = cute.make_tensor(ctx.g[None, None, i % ctx.tiles].iterator, flat)
        dst = cute.make_tensor(ctx.s[None, None, h.index].iterator, flat)
        return src, dst

    @cute.jit
    def consume(self, ld, ctx):
        rank = self.cluster.rank()  # warp-uniform: not inside the lane-0 branch
        for i in cutlass.range(ctx.n, unroll=1):
            spin(ctx.delay)
            if cutlass.const_expr(self.mode == "preview"):
                ld.peek()
            with ld.consume() as h:
                if cute.arch.lane_idx() == 0:
                    first = ctx.s[0, 0, h.index].to(cutlass.Float32)
                    last = ctx.s[TILE_ROWS - 1, 63, h.index].to(cutlass.Float32)
                    ctx.out[rank * ctx.n + i] = first + 1000.0 * (last - first)
        return ld

    @cute.kernel
    def kernel(self, tma, tg, g, out, n: cutlass.Int32, tiles: cutlass.Int32, delay, s_layout):
        smem = self.begin_roles()
        s = smem.allocate_tensor(cutlass.BFloat16, s_layout, 128)
        ts, tgp = cpasync.tma_partition(
            tma, 0, cute.make_layout(1), cute.group_modes(s, 0, 2), cute.group_modes(tg, 0, 2)
        )
        bulk = cute.make_copy_atom(cpasync.CopyBulkG2SOp(), cutlass.BFloat16)
        if cutlass.const_expr(self.mode in ("bulk_empty", "bulk_exact")):
            n = cutlass.Int32(0 if self.mode == "bulk_empty" else 2)
        ctx = SimpleNamespace(tma=tma, tg=tgp, ts=ts, s=s, g=g, bulk=bulk, out=out, n=n, tiles=tiles, delay=delay)
        self.run_roles(ctx)

    @cute.jit
    def __call__(self, src, out, n: cutlass.Int32, delay: cutlass.Int64, stream):
        group = tcgen05.CtaGroup.TWO if self.group == "TWO" else tcgen05.CtaGroup.ONE
        s_layout = cute.make_ordered_layout((TILE_ROWS, 64, 2), order=(1, 0, 2))
        tma, tg = cpasync.make_tiled_tma_atom(
            cpasync.CopyBulkTensorTileG2SOp(group),
            src,
            cute.select(s_layout, mode=[0, 1]),
            (TILE_ROWS, 64),
        )
        tiles = cute.local_tile(tg, (TILE_ROWS, 64), (None, 0))
        g = cute.local_tile(src, (TILE_ROWS, 64), (None, 0))  # plain (rows, cols, tile) view
        self.kernel(tma, tiles, g, out, n, src.shape[0] // TILE_ROWS, delay, s_layout).launch(
            **self.launch_config(grid=(self.cluster.size, 1, 1)), stream=stream
        )


class _TmaToyAll(_TmaToy):
    consumer_cta = "all"

    @role(warps=1)
    @cute.jit
    def use(self, ld: Consumer, ctx):
        ld = self.consume(ld, ctx)
        return ld


class _PreviewPassToy(_TmaToyAll):
    """Read a sample through a preview before the producer reuses its SMEM stage."""

    @cute.jit
    def sample(self, ctx, stage, i):
        if cute.arch.lane_idx() == 0:
            ctx.out[i] = ctx.s[0, 0, stage].to(cutlass.Float32)

    @cute.jit
    def consume(self, ld, ctx):
        if cutlass.const_expr(self.mode == "backedge"):
            for i in cutlass.range(ctx.n - 1, unroll=1):
                ld.consume_unread()  # releases the preview from the previous trip
                self.sample(ctx, ld.peek().index, i + 1)
            with ld.consume():  # releases the final preview
                pass
        elif cutlass.const_expr(self.mode == "zero_trip"):
            self.sample(ctx, ld.peek().index, 0)
            for _ in cutlass.range(ctx.n - 3, unroll=1):
                with ld.consume():  # traced even when the loop never runs
                    pass
            ld.consume_unread()  # releases the preview when n == 3
            for _ in cutlass.range_constexpr(2):  # tile 2 refills tile 0's stage
                with ld.consume():
                    pass
        else:
            for i in cutlass.range(ctx.n, unroll=1):
                self.sample(ctx, ld.peek().index, i)
                ld.consume_unread()
        return ld


class _TmaToyLeader(_TmaToy):
    consumer_cta = "leader"

    @role(warps=1, cta="leader")
    @cute.jit
    def use(self, ld: Consumer, ctx):
        ld = self.consume(ld, ctx)
        return ld


def make_tma_toy(
    cluster, consumer_cta="all", group="ONE", tx=TILE_BYTES, mode="plain", wait="suspend"
):
    cls = _TmaToyLeader if consumer_cta == "leader" else _TmaToyAll
    return cls(cluster, group, tx, mode, wait)


def tma_toy_args():
    src = make_fake_compact_tensor(cutlass.BFloat16, (cute.sym_int(divisibility=64), 64))
    out = make_fake_compact_tensor(cutlass.Float32, (cute.sym_int(),), assumed_align=4)
    return src, out, cutlass.Int32(1), cutlass.Int64(0)


@jit_cache
def compile_tma_toy(op):
    return compile_tvm_ffi(op, *tma_toy_args(), name=f"warpdrive_tma_toy_{op.key}")


@pytest.mark.parametrize("mode", ["backedge", "zero_trip", "straight_line"])
def test_preview_read_fenced_on_every_releasing_path(requires_blackwell, mode, tmp_path):
    ptx = compile_ptx(tmp_path, compile_tma_toy, _PreviewPassToy(SingleCta(), mode=mode))
    ((_, first, body, _),) = ptx_check._kernels(ptx)
    code, labels = ptx_check._parse(body, first, {})
    reads = [pc for pc, ins in enumerate(code) if ins.opcode.startswith("ld.shared.")]
    # The only ordinary arrivals are the consumer's EMPTY signals. The producer arms FULL
    # with arrive.expect_tx and completes it through the TMA copy.
    releases = {pc for pc, ins in enumerate(code) if ins.opcode == "mbarrier.arrive.shared.b64"}
    assert reads and releases
    assert any(ins.opcode.startswith("cp.async.bulk.tensor.") for ins in code)
    for pc in reads:
        work = [pc + 1]
        seen = set()
        while work:
            i = work.pop()
            if i in seen:
                continue
            seen.add(i)
            ins = code[i]
            if ins.opcode == "fence.proxy.async.shared::cta" and not ins.guard:
                continue
            assert i not in releases, f"{mode} PTX line {ins.line}: unfenced read at line {code[pc].line}"
            work.extend(ptx_check._next(code, labels, i, None if ins.guard else True))


def run_tma_toy(op, n=7, tiles=3, delay=0):
    """Checks every reader's tiles; returns what follows them (token mode: probe results)."""
    rows = torch.arange(tiles * TILE_ROWS, device="cuda") // TILE_ROWS + 1
    src = rows.view(-1, 1).expand(-1, 64).to(torch.bfloat16).contiguous()
    src[torch.arange(tiles, device="cuda") * TILE_ROWS + TILE_ROWS - 1, 63] += 0.5  # last elem
    out = torch.zeros((op.cluster.size + 1) * n, device="cuda", dtype=torch.float32)
    compile_tma_toy(op)(src, out, n, delay)
    torch.cuda.synchronize()
    expect = [i % tiles + 1 + 500.0 for i in range(n)]
    readers = 1 if op.consumer_cta == "leader" else op.cluster.size
    assert out[: readers * n].view(readers, n).tolist() == [expect] * readers
    return out[op.cluster.size * n :].tolist()


@pytest.mark.parametrize(
    "cluster, consumer_cta, group, tx, mode, verified",
    [
        (SingleCta(), "all", "ONE", TILE_BYTES, "plain", "CtaGroup.ONE"),
        (CtaPair(), "leader", "TWO", TILE_BYTES, "plain", "CtaGroup.TWO"),
        # The leader arms both CTAs' ``acquire(bytes=)``, not the channel's maximum.
        (CtaPair(), "leader", "TWO", 2 * TILE_BYTES, "tile_bytes", "CtaGroup.TWO"),
        (CtaPair(), "all", "ONE", TILE_BYTES, "plain", "CtaGroup.ONE"),
        # A cp.async.bulk load (mbar_ptr=) inside elect_one() is counted like a tensor TMA
        # load: its bytes complete on the issuing CTA's barrier.
        (SingleCta(), "all", "ONE", TILE_BYTES, "bulk", "cp.async.bulk"),
    ],
    ids=["single", "pair_scoped", "pair_stage_bytes", "pair_local", "bulk"],
)
def test_tma_check_accepts_matching_atoms(requires_blackwell, cluster, consumer_cta, group, tx, mode, verified):
    op = make_tma_toy(cluster, consumer_cta, group, tx, mode)
    with warnings.catch_warnings():
        warnings.simplefilter("error")
        run_tma_toy(op)
    assert f"tma       verified {verified}, {TILE_BYTES} B/stage per CTA @ " in op.describe()


def test_tma_try_acquire_arms_once(requires_blackwell):
    """A token-based acquire must arm the TMA barrier exactly once.

    With a delayed reader, try_acquire probes fail after the first two stages. Arming twice
    hangs the full barrier; omitting the arm lets a reader see an incomplete copy.
    """
    op = make_tma_toy(SingleCta(), mode="token")
    run_tma_toy(op)
    assert run_tma_toy(op, delay=DELAY) == [1.0, 1.0] + [0.0] * 5


def test_tma_reuse_wait_across_wraps(requires_blackwell):
    op = _TmaToyAll(SingleCta(), wait="reuse", checked=True, alias_check="strict")
    # Empty, only virgin stages, first refill, and multiple parity wraps with a slow reader.
    for n in (0, 1, 2, 3, 9):
        run_tma_toy(op, n=n, delay=DELAY)
    assert op.checks().channels["ld"].tma == "verified"


def test_tma_reuse_wait_ptx(tmp_path):
    ptx = compile_ptx(tmp_path, compile_tma_toy, make_tma_toy(SingleCta(), wait="reuse"))
    polls = re.findall(r"mbarrier\.try_wait\.parity\.[^;]+;\s*([^;]+);", ptx)
    assert len(polls) == 2
    assert all(re.fullmatch(r"@!\w+ bra \w+", op.strip()) for op in polls)
    # Only EMPTY has a forward branch bypassing its wait and rejoining before TMA arming.
    assert re.search(
        r"@%p\d+\s+bra\s+(\$\w+);[^@]*mbarrier\.try_wait\.parity\.[^;]+;"
        r"\s*@!\w+ bra \w+;\s*}\s*// end inline asm\s*\1:\s*elect\.sync",
        ptx,
    )


@pytest.mark.parametrize(
    "mode, op", [("token", "try_acquire"), ("preview", "peek"), ("tail", "tail")]
)
def test_tma_reuse_rejects_other_wait_paths(mode, op):
    toy = make_tma_toy(SingleCta(), mode=mode, wait="reuse")
    raises_protocol(
        rf"ld\.{op}\(\).*not supported with wait='reuse'", lambda: compile_tma_toy(toy)
    )


def test_tma_reuse_requires_two_stage_ring():
    with pytest.raises(ValueError, match="wait='reuse' needs a managed two-stage Ring"):
        Slots(2, Tma(TILE_BYTES), Threads, wait="reuse")
    with pytest.raises(ValueError, match="wait='reuse' needs a managed two-stage Ring"):
        Ring(3, Tma(TILE_BYTES), Threads, wait="reuse")


@pytest.mark.parametrize(
    "cluster, roles",
    [(CtaPair(), None), (SingleCta(), {"use": RoleConfig(range(1, 3))})],
    ids=["pair", "multiwarp"],
)
def test_tma_reuse_rejects_unsupported_placement(cluster, roles):
    with pytest.raises(
        ProtocolError, match="needs one CTA and distinct single-warp managed roles"
    ):
        _TmaToyAll(cluster, wait="reuse", roles=roles).describe()


PAIR = {"cluster": CtaPair(), "consumer_cta": "leader", "group": "TWO"}
SINGLE = {"cluster": SingleCta()}


@pytest.mark.parametrize(
    "toy, message",
    [
        ({**PAIR, "group": "ONE"}, r"needs CtaGroup\.TWO: ld is pair-scoped.*leader hangs"),
        ({**PAIR, "consumer_cta": "all"}, r"needs CtaGroup\.ONE: ld is CTA-local"),
        # The leader arms both CTAs' bytes, but a bulk copy from the peer completes on the
        # peer's own barrier: rejected like a CtaGroup.ONE tensor load.
        (
            {**PAIR, "mode": "bulk"},
            (
                r"a cp\.async\.bulk copy, which completes on the issuing CTA's barrier, but ld "
                r"needs CtaGroup\.TWO: ld is pair-scoped.*use a tensor TMA atom"
            ),
        ),
        (
            {**SINGLE, "tx": TILE_BYTES // 2},
            (
                rf"deliver {TILE_BYTES} bytes, but the layer arms {TILE_BYTES // 2} .*completes "
                rf"before every copy lands.*Tma\({TILE_BYTES}\)"
            ),
        ),
        (
            {**SINGLE, "tx": 2 * TILE_BYTES, "mode": "bulk"},
            rf"deliver {TILE_BYTES} bytes, but the layer arms {2 * TILE_BYTES} .*never completes",
        ),
        ({**SINGLE, "mode": "bulk_direct"}, r"every lane issues .*bulk copy.*elect_one\(\)"),
        # Pair-scoped: the leader arms 2 x Tma(tx); each CTA must copy tx.
        (
            {**PAIR, "tx": 2 * TILE_BYTES},
            rf"deliver {TILE_BYTES} bytes per CTA, but the layer arms {2 * TILE_BYTES} per CTA",
        ),
    ],
    ids=[
        "one_atom_on_pair",
        "two_atom_on_local",
        "bulk_on_pair",
        "short_tx",
        "long_tx",
        "bulk_direct",
        "pair_tx",
    ],
)
def test_tma_check_rejects_hanging_kernels(toy, message):
    """Compile-time errors for kernels that would hang on the GPU (they are never launched),
    pointing at the user's copy line."""
    op = make_tma_toy(**toy)
    raises_protocol(rf"(?s)test_warpdrive_hardening\.py:.*{message}", lambda: compile_tma_toy(op))


@pytest.mark.filterwarnings("error:warpdrive. TMA check could not verify:UserWarning")
def test_tma_check_fails_open_on_opaque_barrier(requires_blackwell, traced_compiles):
    """Only a fresh checked trace warns; every build retains the unverified result."""
    compile_tma_toy.cache_clear()
    op = make_tma_toy(SingleCta(), mode="opaque")
    run_tma_toy(op)
    assert "tma       unverified (barrier taken at test_warpdrive_hardening.py:" in op.describe()

    checked = op.with_settings(checked=True)
    with pytest.warns(UserWarning, match=r"TMA check could not verify channel\(s\) \['ld'\]"):
        compile_tma_toy(checked)
    restored = op.with_settings(checked=True)
    compile_tma_toy(restored)
    assert restored.checks().channels["ld"].tma == "unverified"
    assert restored.describe() == checked.describe()


@pytest.mark.parametrize(
    "mode, tx, reason",
    [
        ("half_opaque", 2 * TILE_BYTES, r"barrier taken at .* reaches no recognized TMA copy"),
        ("mixed_end", 2 * TILE_BYTES, r"bytes of ld\[i\] acquire at .*end\.full_barrier\(\)"),
        ("nested", TILE_BYTES, r"bytes of ld\[i\] acquire at .*nested loop/branch"),
        ("bulk_lane0", TILE_BYTES, r"bytes of ld\[i\] acquire at .*nested loop/branch"),
        ("rawptr", TILE_BYTES, r"no TMA copy completes on a barrier taken from the layer"),
    ],
)
def test_tma_check_fails_open_on_partial_accounting(mode, tx, reason):
    """Incomplete byte accounting is unverified, not an error.

    These kernels are correct, but the check cannot see every copy.
    """
    op = make_tma_toy(SingleCta(), tx=tx, mode=mode)
    assert op.checks().channels["ld"].tma == "not checked yet"
    compile_tma_toy(op)
    assert op.checks().channels["ld"].tma == "unverified"
    assert re.search(rf"tma       unverified \(.*{reason}", op.describe()), op.describe()


def trace_bulk_toy(op):
    # Stop after the frontend: these toys need neither a device nor an executable.
    cute.compile[cute.GPUArch("sm_100a")].to_precompiled_mlir(op, *tma_toy_args(), cute.runtime.make_fake_stream())


@pytest.mark.parametrize("mode", ["bulk_twice", "bulk_repeat", "bulk_shared_unknown"])
def test_whole_warp_bulk_bytes_add_within_one_stage(mode):
    armed = 32 * TILE_BYTES  # each copy fits; two copies in the same stage do not
    op = make_tma_toy(SingleCta(), mode=mode, tx=armed)
    raises_protocol(rf"{2 * armed} bytes.*{armed} armed per CTA.*elect_one", lambda: trace_bulk_toy(op))


@pytest.mark.parametrize(
    "mode, armed",
    [("bulk_empty", TILE_BYTES), ("bulk_dynamic_repeat", TILE_BYTES), ("bulk_exact", 32 * TILE_BYTES)],
)
def test_bulk_without_proven_overissue_is_unverified(mode, armed):
    # bulk_exact executes twice, but arms a fresh stage for each whole-warp copy.
    op = make_tma_toy(SingleCta(), mode=mode, tx=armed)
    trace_bulk_toy(op)
    assert op.checks().channels["ld"].tma == "unverified"


def test_direct_bulk_in_lane_dependent_loop_has_unknown_issuer_count():
    op = make_tma_toy(SingleCta(), mode="bulk_lane_loop")
    compile_tma_toy(op)  # compile only: the checker must not infer 32 issuers from the acquire's block
    assert op.checks().channels["ld"].tma == "unverified"


def test_tma_opt_out_is_listed(requires_blackwell):
    op = make_tma_toy(SingleCta(), mode="optout")
    run_tma_toy(op)
    text = op.describe()
    assert "Unchecked opt-outs\n  unchecked tma @ test_warpdrive_hardening.py:" in text
    assert "load: 'toy: atom verified by hand' -> ld barrier at" in text
    assert op.checks().channels["ld"].tma == "opted out"


class OddTx(_TmaToyLeader):
    def __init__(self):
        super().__init__(CtaPair(), group="TWO")
        self.ld = Ring(2, Tma(TILE_BYTES), Threads, override={"tx": 2 * TILE_BYTES + 1})


def test_pair_tx_override_counts_the_last_byte(requires_blackwell):
    raises_protocol("deliver 16384 bytes, but the layer arms 16385", lambda: compile_tma_toy.__wrapped__(OddTx()))


class MissingCopy(_TmaToyAll):
    @role(warps=0)
    @cute.jit
    def load(self, ld: Producer, ctx):
        with ld.produce() as h:
            cute.copy(ctx.tma, ctx.tg[None, 0], ctx.ts[None, h.index], tma_bar_ptr=h.barrier)
        with ld.produce():  # arms another stage without issuing a copy
            pass
        return ld


def test_one_verified_copy_does_not_cover_another_armed_stage(requires_blackwell):
    op = MissingCopy(SingleCta()).with_settings(checked=True)
    with pytest.warns(UserWarning, match="no TMA copy completes on a barrier taken from the layer"):
        compile_tma_toy.__wrapped__(op)
    assert op.checks().channels["ld"].tma == "unverified"


class Multicast(WarpSpecialized):
    """Rank r sends row r to both CTAs. A full replica receives two 16-byte rows."""

    def __init__(self, kind: str, tx: int):
        self.cluster = Cluster(2, 1)
        self.kind = kind
        self.ld = Ring(1, Tma(tx, multicast="m"), Threads)

    @role(warps=0)
    @cute.jit
    def load(self, ld: Producer, ctx):
        if cutlass.const_expr(self.kind == "conditional"):
            if ctx.rank == 0:
                ld = self.issue(ld, ctx)
        else:
            ld = self.issue(ld, ctx)
        return ld

    @cute.jit
    def issue(self, ld, ctx):
        with ld.produce() as h:
            if cutlass.const_expr(self.kind == "bulk"):
                atom = cute.make_copy_atom(cpasync.CopyBulkG2SMulticastOp(), Int32)
                with cute.arch.elect_one():
                    cute.copy(
                        atom, ctx.src[ctx.rank, None], ctx.s[ctx.rank, None], mbar_ptr=h.barrier, mcast_mask=ctx.mask
                    )
            else:
                # Compile-only override: no static evidence about a runtime descriptor pointer's box.
                desc = None
                if cutlass.const_expr(self.kind == "override"):
                    desc = descriptor_at(ctx.src.iterator.toint())
                cute.copy(ctx.atom, ctx.g, ctx.d, tma_bar_ptr=h.barrier, mcast_mask=ctx.mask, tma_desc_ptr=desc)
        return ld

    @role(warps=1)
    @cute.jit
    def read(self, ld: Consumer, ctx):
        lane = cute.arch.lane_idx()
        with ld.consume():
            if lane < 4:
                ctx.out[ctx.rank, lane] = ctx.s[0, lane] + ctx.s[1, lane]
        return ld

    @cute.kernel
    def kernel(self, src, out, atom, coords):
        smem = self.begin_roles()
        # Tensor TMA needs a 128-byte-aligned SMEM address even for a 16-byte box.
        s = smem.allocate_tensor(Int32, cute.make_layout((2, 4), stride=(32, 1)), 128)
        rank = self.cluster.rank()
        mask = self.cluster.multicast("m").mask
        dst = cute.local_tile(s, (1, 4), (rank, 0))
        g = cute.local_tile(coords, (1, 4), (rank, 0))
        atom = atom.unwrap() if cutlass.const_expr(isinstance(atom, TiledTma)) else atom
        d, g = cpasync.tma_partition(
            atom, 0, cute.make_layout(1), cute.group_modes(dst, 0, 2), cute.group_modes(g, 0, 2)
        )
        self.run_roles(SimpleNamespace(src=src, out=out, s=s, rank=rank, mask=mask, atom=atom, g=g, d=d))

    @cute.jit
    def __call__(self, src: cute.Tensor, out: cute.Tensor, stream):
        layout = cute.make_ordered_layout((1, 4), order=(1, 0))
        op = cpasync.CopyBulkTensorTileG2SMulticastOp()
        atom, coords = cpasync.make_tiled_tma_atom(op, src, layout, (1, 4), num_multicast=1)
        if cutlass.const_expr(self.kind != "raw"):
            atom = wrap_tma(atom, num_multicast=1)
        self.kernel(src, out, atom, coords).launch(**self.launch_config(grid=(2, 1, 1)), stream=stream)


@jit_cache
def compile_multicast(op):
    fake = make_fake_compact_tensor(Int32, (2, 4))
    return compile_tvm_ffi(op, fake, fake, name=f"multicast_{op.kind}_{op.ld.producer.tx_bytes}")


@pytest.mark.parametrize("kind", ["bulk", "tensor"])
def test_multicast_counts_all_issuers_at_each_barrier(requires_blackwell, kind):
    # The short transaction could publish the first half before the second lands. Never launch it.
    raises_protocol("deliver 32 bytes, but the layer arms 16", lambda: compile_multicast(Multicast(kind, 16)))
    op = Multicast(kind, 32)
    src = torch.arange(8, dtype=torch.int32, device="cuda").view(2, 4)
    out = torch.full_like(src, -1)
    compile_multicast(op)(src, out)
    assert op.checks().channels["ld"].tma == "verified"
    assert torch.equal(out, (src[0] + src[1]).expand_as(out))


@pytest.mark.parametrize("kind", ["raw", "override"])
def test_tensor_multicast_requires_a_known_descriptor_split(requires_blackwell, kind):
    op = Multicast(kind, 16).with_settings(checked=True)
    with pytest.warns(UserWarning, match="unknown tensor multicast descriptor split"):
        compile_multicast.__wrapped__(op)
    assert op.checks().channels["ld"].tma == "unverified"


def test_conditional_multicast_stage_cannot_assume_all_ctas_issue(requires_blackwell):
    # Only rank 0 executes the acquire and copy. The global role placement alone would predict 32 bytes.
    op = Multicast("conditional", 32).with_settings(checked=True)
    with pytest.warns(UserWarning, match="conditional acquire"):
        compile_multicast.__wrapped__(op)
    assert op.checks().channels["ld"].tma == "unverified"


def test_pair_gemm_multicast_descriptor_splits_the_issued_box(requires_blackwell):
    op = PersistentGemm(cluster=Cluster(2, 2, pair=True), tile_n=256)
    compile_persistent_gemm(op)
    # A: 2 issuers x 8192 B per destination. B: 16384 B unicast per destination.
    # Both destinations complete on the pair leader's single 65536-byte barrier.
    assert op.ab.scope.tx == 65536 and op.checks().channels["ab"].tma == "verified"


# Raw state and raw signals on managed ends


class RawStateToy(WarpSpecialized):
    """The producer signals through the raw full barrier (``commit(signal=False)``); the
    consumer logs the end's next index/phase and each handle's index/phase."""

    def __init__(self):
        self.ch = Ring(2, Threads, Threads)

    @role(warps=0)
    @cute.jit
    def prod(self, ch: Producer, ctx):
        for _ in cutlass.range(ctx.n, unroll=1):
            h = ch.acquire()
            cute.arch.mbarrier_arrive(h.full_barrier)  # count: 32 threads, as derived
            h.commit(signal=False)
        return ch

    @role(warps=1)
    @cute.jit
    def cons(self, ch: Consumer, ctx):
        for i in cutlass.range(ctx.n, unroll=1):
            nxt_index, nxt_phase = ch.index, ch.phase()
            h = ch.wait()
            if cute.arch.lane_idx() == 0:
                ctx.out[4 * i + 0] = nxt_index
                ctx.out[4 * i + 1] = nxt_phase
                ctx.out[4 * i + 2] = h.index
                ctx.out[4 * i + 3] = h.phase
            h.release()
        return ch

    @cute.kernel
    def kernel(self, out: cute.Tensor, n: cutlass.Int32):
        self.begin_roles()
        self.run_roles(SimpleNamespace(out=out, n=n))

    @cute.jit
    def __call__(self, out: cute.Tensor, n: cutlass.Int32, stream: cuda.CUstream):
        self.kernel(out, n).launch(**self.launch_config(grid=(1, 1, 1)), stream=stream)


@jit_cache
def compile_raw_state_toy(op: RawStateToy):
    fake = make_fake_compact_tensor(cutlass.Int32, (cute.sym_int(),), assumed_align=4)
    return compile_tvm_ffi(op, fake, cutlass.Int32(1), name="warpdrive_raw_state")


def test_raw_state_and_raw_signal(requires_blackwell):
    n = 5
    out = torch.full((4 * n,), -1, device="cuda", dtype=torch.int32)
    compile_raw_state_toy(RawStateToy())(out, n)
    torch.cuda.synchronize()
    rows = out.view(n, 4).tolist()
    assert rows == [[i % 2, i // 2 % 2, i % 2, i // 2 % 2] for i in range(n)]


# Per-site opt-outs


@pytest.mark.parametrize("check", ["unclosed", "cross_region", "alias", "token"])
def test_checks_with_another_hatch_take_no_opt_out(check):
    """Handles, the alias diagnostic and tokens have their own hatches (dropping-down.md)."""
    with pytest.raises(ValueError, match=f"unknown check '{check}'"):
        unchecked(check, reason="x").__enter__()


# Host-side declarations: raw roles, Barriers, overrides


class _RawWithEnd(WarpSpecialized):
    def __init__(self):
        self.ch = Slots(1, Threads, Threads)

    @role(warps=0, raw=True)
    @cute.jit
    def prod(self, ch: Producer, ctx):
        pass


class _RawInPersistent(WarpSpecialized):
    def __init__(self, labels=None, *, user_init=False):
        self.work = WorkStream(schedule=StaticPersistent())
        self.bars = Barriers(2, counts=None if user_init else [32, 1], labels=labels)

    @role(warps=0)
    @cute.jit
    def work(self, work: WorkCursor, ctx):
        return work

    @role(warps=range(4, 8), regs=200, raw=True)
    @cute.jit
    def side(self, bars: Barriers, ctx):
        pass


def test_raw_role_declarations():
    op = _RawInPersistent()
    text = op.describe()  # raw roles need not loop over the stream
    assert op.num_warps == 8  # padded to whole warpgroups
    assert "  4-7    side        200  all  raw\n" in text
    assert "  bars  2 mbarriers  layer-initialized [32, 1]  user-driven (unchecked)" in text


@pytest.mark.parametrize("user_init", [False, True])
def test_describe_labels_raw_slots_with_their_arrival_counts(user_init):
    text = _RawInPersistent(labels=("readers_done", "tile_ready"), user_init=user_init).describe()
    assert "user-driven (unchecked)" in text
    assert "slot 0: readers_done" in text and "slot 1: tile_ready" in text
    if user_init:
        assert "user-initialized" in text and "(arrivals:" not in text
    else:
        assert "slot 0: readers_done (arrivals: 32)" in text
        assert "slot 1: tile_ready (arrivals: 1)" in text


class RawCountToy(WarpSpecialized):
    """One raw warp arrives lane by lane on a layer-initialized ``Barriers(1, counts=32)`` and
    records after each arrival whether phase 0 has completed."""

    def __init__(self):
        self.bar = Barriers(1, counts=32)

    @role(warps=0, raw=True)
    @cute.jit
    def lanes(self, ctx, *, bar: Barriers):
        lane = cute.arch.lane_idx()
        for i in cutlass.range(32, unroll=1):
            if lane == i:
                cute.arch.mbarrier_arrive(bar)
            cute.arch.sync_warp()
            if lane == i:
                ctx.out[i] = cutlass.Int32(cute.arch.mbarrier_test_wait(bar, 0))

    @cute.kernel
    def kernel(self, out: cute.Tensor):
        self.begin_roles()
        self.run_roles(SimpleNamespace(out=out))

    @cute.jit
    def __call__(self, out: cute.Tensor, stream: cuda.CUstream):
        self.kernel(out).launch(**self.launch_config(grid=(1, 1, 1)), stream=stream)


def test_layer_initialized_barriers_complete_after_their_count(requires_blackwell):
    fake = make_fake_compact_tensor(cutlass.Int32, (32,), assumed_align=4)
    fn = compile_tvm_ffi(RawCountToy(), fake, name="warpdrive_raw_count")
    out = torch.full((32,), -1, device="cuda", dtype=torch.int32)
    fn(out)
    assert out.tolist() == [0] * 31 + [1]


class _Overrides(WarpSpecialized):
    def __init__(self, **override):
        self.ab = Ring(2, Tma(4096), Umma, override=override or None)
        self.acc = Ring(1, Umma, Threads, remote_scope="cluster")

    @role(warps=0)
    @cute.jit
    def load(self, ab: Producer, ctx):
        return ab

    @role(warps=1)
    @cute.jit
    def mma(self, ab: Consumer, acc: Producer, ctx):
        return ab, acc

    @role(warps=range(4, 8))
    @cute.jit
    def epi(self, acc: Consumer, ctx):
        return acc


def test_overrides_are_shown_against_derived_values():
    op = _Overrides(tx=4096, empty_counts=[1, 4])
    text = op.describe()
    # Effective counts, then each override as derived -> effective.
    assert "empty     [1, 4]\n" in text
    assert "override  tx 4096 -> 4096\n" in text
    assert "override  empty_counts 1 x2 -> [1, 4]  (differs from derived)\n" in text
    assert "override  remote_scope cta -> cluster  (differs from derived)" in text


class _PairMasks(WarpSpecialized):
    def __init__(self, **override):
        self.cluster = CtaPair()
        self.back = Ring(2, Umma, Threads, override=override or None)

    @role(warps=0, cta="leader")
    @cute.jit
    def mma(self, back: Producer, ctx):
        return back

    @role(warps=1)
    @cute.jit
    def sink(self, back: Consumer, ctx):
        return back


def test_pair_mask_override_wins():
    op = _PairMasks(full_mask=0b01)
    text = op.describe()
    assert op.back.scope.empty_mask == 0b01  # derived: the leader-only producer's CTA
    assert "scope     pair-scoped, commit_mask 0b01, remote_scope cta\n" in text
    assert "override  full_mask 0b11 -> 0b01  (differs from derived)" in text


@pytest.mark.parametrize(
    "make, error, message",
    [
        (lambda: _RawWithEnd().describe(), ProtocolError, "raw role prod: parameter ch is Prod"),
        (lambda: Barriers(2, counts=[1]), ValueError, "Barriers counts must be 2 positive ints"),
        (lambda: Barriers(2, labels=("ready",)), ValueError, "2 non-empty single-line labels"),
        (lambda: Barriers(1, labels=("row\nbreak",)), ValueError, "1 non-empty single-line"),
        (lambda: Ring(2, Threads, Threads, override={"x": 1}), ValueError, "unknown override"),
        (lambda: _Overrides(full_counts=[1, 2, 3]).describe(), ProtocolError, "2 positive cou"),
        (lambda: _PairMasks(full_mask=0b101).describe(), ProtocolError, "outside the cluster"),
        (lambda: _Overrides(empty_mask=0b11).describe(), ProtocolError, "outside the cluster"),
        (lambda: unchecked("tma", reason=" ").__enter__(), ValueError, "non-empty reason"),
        (lambda: unchecked("arrivals", reason="x").__enter__(), ValueError, "unknown check"),
    ],
    ids=[
        "raw_role_end",
        "barrier_counts",
        "barrier_labels",
        "multiline_label",
        "override_key",
        "override_counts",
        "pair_full_mask_outside_cluster",
        "local_empty_mask_outside_cluster",
        "reason",
        "check",
    ],
)
def test_escape_hatch_declaration_errors(make, error, message):
    with pytest.raises(error, match=message):
        make()


# Mixed managed/raw GEMM: the ab edge stays managed but the MMA releases it with a raw
# tcgen05.commit; the acc edge is user-driven Barriers behind cutlass.pipeline.PipelineUmmaAsync;
# the epilogue is a raw role.


@dataclass(frozen=True)
class MixedGemmParams(GemmParams):
    """Gemm's parameters plus the user-built accumulator pipeline; Gemm's load role still takes
    ``params: GemmParams``, a base of this type."""

    acc_pipe: pipeline.PipelineUmmaAsync


class MixedGemm(Gemm):
    def __init__(self):
        super().__init__(ab_stages=3, acc_stages=1)
        del self.acc  # replaced by a user-driven edge
        self.ab = Ring(
            3,
            Tma(sum(self.tile[:2]) * self.tile[2] * 2),
            Umma,
            override={"empty_counts": 1},
            buffer=self.ab.buffer,
        )
        self.acc_bars = Barriers(2)  # full + empty of a 1-stage PipelineUmmaAsync

    def get_name(self) -> str:
        return "warpdrive_mixed_gemm"

    @role(warps=5, regs=48)
    @cute.jit
    def mma(self, ab: Consumer, tmem: Tmem, ctx: MixedGemmParams):
        tiled_mma = ctx.tiled_mma
        tCtAcc = cute.make_tensor(tmem.ptr("acc"), ctx.acc_layout)
        acc_producer, _ = ctx.acc_pipe.make_participants()
        a = acc_producer.acquire_and_advance()
        tiled_mma.set(tcgen05.Field.ACCUMULATE, False)
        ab = ab.views(A=ctx.tCrA, B=ctx.tCrB)
        for k in cutlass.range(ctx.num_k_tiles, unroll=1):
            s = ab.wait()
            for kb in cutlass.range_constexpr(cute.size(ctx.tCrA.tensor, mode=[2])):
                cute.gemm(
                    tiled_mma,
                    tCtAcc[None, None, None, a.index],
                    s.view("A", None, None, kb),
                    s.view("B", None, None, kb),
                    tCtAcc[None, None, None, a.index],
                )
                tiled_mma.set(tcgen05.Field.ACCUMULATE, True)
            with cute.arch.elect_one():  # the layer's Umma release, spelled out
                tcgen05.commit(s.empty_barrier)
            s.release(signal=False)
        a.commit()
        return ab

    @role(warps=range(4), regs=160, raw=True)
    @cute.jit
    def epilogue(self, tmem: Tmem, ctx: MixedGemmParams):
        tidx, _, _ = cute.arch.thread_idx()
        t2r = tcgen05.make_tmem_copy(
            cute.make_copy_atom(tcgen05.Ld32x32bOp(tcgen05.Repetition.x32), cutlass.Float32),
            cute.zipped_divide(ctx.acc_fake, ctx.epi_tiler)[None, 0],
        ).get_slice(tidx)
        # A raw role takes no work cursor; single_item() reads the OneShot item the way the cursor
        # does (blockIdx on the tile grid, decoded on the 1-D fallback). The wrapper never
        # launches an empty space, so the item is valid.
        _, (m, n, _) = self.work.single_item()
        tDgC = t2r.partition_D(cute.zipped_divide(ctx.tCgC[None, None, None, m, n], ctx.epi_tiler))
        tDcC = t2r.partition_D(cute.zipped_divide(ctx.tCcC[None, None, None, m, n], ctx.epi_tiler))
        rAcc = cute.make_rmem_tensor(tDgC[None, None, 0].shape, cutlass.Float32)
        rC = cute.make_rmem_tensor(tDgC[None, None, 0].shape, self.dtype)
        tAcc = cute.make_tensor(tmem.ptr("acc"), ctx.acc_layout)
        _, acc_consumer = ctx.acc_pipe.make_participants()
        a = acc_consumer.wait_and_advance()
        tDtC = t2r.partition_S(cute.zipped_divide(tAcc[None, None, None, a.index], ctx.epi_tiler))
        for i in cutlass.range_constexpr(cute.size(tDtC, mode=[2])):
            cute.copy(t2r, tDtC[None, None, i], rAcc)
            rC.store(rAcc.load().to(self.dtype))
            g, crd = tDgC[None, None, i], tDcC[None, None, i]
            for j in cutlass.range_constexpr(cute.size(rC)):
                if cute.elem_less(crd[j], ctx.mC.shape):
                    g[j] = rC[j]
        a.release()

    def run_roles(self, ctx):
        # User code between begin_roles() and run_roles(): build the raw pipeline on the
        # reserved barriers; the layer's init fence and CTA sync cover its initialization.
        acc_pipe = pipeline.PipelineUmmaAsync.create(
            num_stages=1,
            producer_group=pipeline.CooperativeGroup(pipeline.Agent.Thread),
            consumer_group=pipeline.CooperativeGroup(pipeline.Agent.Thread, 128),
            barrier_storage=self.barrier_ptr("acc_bars"),
            defer_sync=True,
        )
        values = {f.name: getattr(ctx, f.name) for f in fields(ctx)}
        super().run_roles(MixedGemmParams(**values, acc_pipe=acc_pipe))


def test_mixed_managed_and_raw_gemm(requires_blackwell):
    from attn_gym.warpdrive.examples.gemm import compile_gemm

    op = MixedGemm()
    fn = compile_gemm(op)
    torch.manual_seed(0)
    for m, n, k in [(300, 520, 136), (1000, 1000, 1000)]:  # ragged; many tiles and ring wraps
        a = torch.randn(m, k, device="cuda", dtype=torch.bfloat16)
        b = torch.randn(n, k, device="cuda", dtype=torch.bfloat16)
        ref = torch.nn.functional.linear(a.float(), b.float())
        torch_err = (torch.nn.functional.linear(a, b).float() - ref).abs().max().item()
        out = torch.full((m, n), float("nan"), device="cuda", dtype=torch.bfloat16)
        fn(a, b, out)
        assert (out.float() - ref).abs().max().item() <= 2 * torch_err + 1e-3
    text = op.describe()
    assert "  0-3    epilogue    160  all  raw\n" in text
    assert "  acc_bars  2 mbarriers  user-initialized  user-driven (unchecked)" in text
    assert "override  empty_counts 1 x3 -> 1 x3\n" in text
    assert "differs from derived" not in text
    assert "tma       verified CtaGroup.ONE, 49152 B/stage per CTA @ " in text


# The raw-interop example: a managed producer, a raw consumer that drives the ring's external
# consumer side by pointer under an overridden empty count, and a raw role that waits natively
# on a NamedBarrier's ID.


def test_raw_interop_describe_marks_what_the_raw_code_leaves_unverified():
    op = RawInterop()
    compile_raw_interop(op)
    text = op.describe()
    assert "ring  Ring(2)  producer -> raw code\n" in text, text
    assert "empty     1 x2\n" in text, text
    assert "external  consumer side driven by raw code; empty counts are the override's" in text
    row = next(line for line in text.splitlines() if line.strip().startswith("done "))
    assert "arrive by consumer; native id by watcher" in row, row
    assert "unverified: roles calling it have 64 of 96 threads" in row, row


@pytest.mark.parametrize("stages", [1, 2, 3])
def test_raw_interop_consumer_sees_every_epoch(requires_blackwell, stages):
    for n in (0, 1, 7, 64, 7):  # the repeat starts from fresh barriers
        bad, total = raw_interop(n, stages).tolist()
        assert bad == 0 and total == int(torch.arange(n * WORDS, dtype=torch.int64).sum()), n
