"""TMEM and SMEM limits of each SM100-family target: 512 columns and 227 KiB, or 576 and 327 KiB on SM107."""

import re
from types import SimpleNamespace

import pytest

pytest.importorskip("cutlass.cute")

import cutlass
import torch
from cuda.bindings import driver as cuda
from cutlass import cute
from kernel_ptx import compile_ptx

from attn_gym._backends.arch import cuda_runs_sm100_kernels
from attn_gym.testing.kda import assert_low_precision_accuracy
from attn_gym.warpdrive import (
    Consumer,
    CtaPair,
    Producer,
    Ring,
    SingleCta,
    SmemPlan,
    Threads,
    TmemPlan,
    WarpSpecialized,
    role,
)
from attn_gym.warpdrive.cache import (
    CompileTarget,
    compile_tvm_ffi,
    jit_cache,
    make_fake_compact_tensor,
    precompile_many,
)
from attn_gym.warpdrive.compat import SmemAllocator, target_arch
from attn_gym.warpdrive.examples.persistent_gemm import PersistentGemm, compile_persistent_gemm, persistent_gemm
from attn_gym.warpdrive.ptx_check import check_cluster_arrivals

BLACKWELL = ("sm_100a", "sm_103a")
# Three 192-column accumulators: columns [384, 576) hold every third tile.
WIDE_TMEM = {"tile_n": 192, "acc_stages": 3}


@pytest.fixture
def requires_rubin() -> None:
    if not cuda_runs_sm100_kernels() or torch.cuda.get_device_capability() != (10, 7):
        pytest.skip("requires an SM107 GPU and CuTeDSL 4.8+")


@pytest.mark.parametrize("arch, capacity", [("sm_100a", 512), ("sm_103a", 512), ("sm_107a", 576)])
def test_tmem_allocation_follows_target(compile_for, arch, capacity):
    compile_for(arch)
    assert TmemPlan().region("X", 512).alloc_cols == 512
    if capacity > 512:
        assert [TmemPlan().region("X", used).alloc_cols for used in (513, 544, 576)] == [576] * 3
    with pytest.raises(ValueError, match=f"needs {capacity + 1} > {capacity} columns on {arch[:-1]}"):
        _ = TmemPlan().region("X", capacity + 1).alloc_cols


@pytest.mark.parametrize("cluster, group", [(SingleCta(), 1), (CtaPair(), 2)], ids=["single", "pair"])
def test_wide_tmem_is_allocated_and_freed_exclusively(compile_for, tmp_path, cluster, group):
    compile_for("sm_107a")
    ptx = compile_ptx(tmp_path, compile_persistent_gemm, PersistentGemm(cluster=cluster, **WIDE_TMEM))
    for op in ("alloc", "dealloc"):
        (line,) = re.findall(rf"tcgen05\.{op}\..*", ptx)
        assert line.startswith(f"tcgen05.{op}.exclusive.cta_group::{group}."), line
    assert not check_cluster_arrivals(ptx)  # recognizes the pair's exclusive dealloc handshake


@pytest.mark.parametrize("arch", BLACKWELL)
def test_blackwell_rejects_wide_tmem(compile_for, arch):
    compile_for(arch)
    with pytest.raises(ValueError, match="needs 576 > 512 columns"):
        PersistentGemm(**WIDE_TMEM).describe()


def test_precompile_checks_limits_of_its_target(compile_for, reset_compile_target, tmp_path, monkeypatch):
    """A process targeting SM100 can precompile a kernel that only fits SM107, and not the reverse."""
    compile_for("sm_107a")  # skips when CuTeDSL cannot
    compile_for("sm_100a")
    monkeypatch.setenv("WARPDRIVE_CACHE_DIR", str(tmp_path))
    monkeypatch.delenv("CUTE_DSL_NO_CACHE", raising=False)
    calls = [(PersistentGemm(**WIDE_TMEM),)]
    precompile_many(compile_persistent_gemm, calls, target=CompileTarget("cuda", configured_arch="sm_107a"))
    with pytest.raises(RuntimeError, match="needs 576 > 512 columns on sm_100"):
        precompile_many(compile_persistent_gemm, calls, target=CompileTarget("cuda", configured_arch="sm_100a"))


def test_decode_plan_is_checked_against_the_compile_target(compile_for):
    """384 S, 64 L and 128 O columns: constructed for any target, compiled only for SM107."""
    pytest.importorskip("flash_attn.cute")
    from attn_gym.warpdrive.examples.fa4_decode_swapab import SwapABDecode, compile_decode

    compile_for("sm_100a")
    op = SwapABDecode(32, s_stages=6, head_dim_v=256)
    compile_for("sm_107a")
    compile_decode.__wrapped__(op)
    compile_for("sm_100a")
    assert "576 columns used, 576 allocated" in op.describe()  # as compiled, not for this target
    with pytest.raises(ValueError, match="needs 576 > 512 columns on sm_100"):
        compile_decode.__wrapped__(op)


class FullSmem(WarpSpecialized):
    """``size`` bytes of buffer beside the two 8-byte barriers of a one-stage ring."""

    def __init__(self, size: int):
        self.size = size
        self.smem_plan = SmemPlan()
        words = self.smem_plan.buffer("words", cutlass.Int32)
        self.smem_plan.buffer("alias", cutlass.Int32, overlaps=words)
        self.ch = Ring(1, Threads, Threads)

    @role(warps=0)
    @cute.jit
    def write(self, ctx, *, ch: Producer):
        words = self.buffer("words")
        with ch.produce():
            for i in cutlass.range(cute.arch.lane_idx(), self.size // 4, 32):
                words[i] = i
        return ch

    @role(warps=1)
    @cute.jit
    def read(self, ctx, *, ch: Consumer):
        words, wrong = self.buffer("words"), cutlass.Int32(0)
        with ch.consume():
            for i in cutlass.range(cute.arch.lane_idx(), self.size // 4, 32):
                if words[i] != i:
                    wrong += 1
        ctx.out[cute.arch.lane_idx()] = wrong
        return ch

    @cute.kernel
    def kernel(self, out: cute.Tensor):
        layout = cute.make_layout(self.size // 4)
        self.begin_roles(layouts={"words": layout, "alias": layout})
        self.run_roles(SimpleNamespace(out=out))

    @cute.jit
    def __call__(self, out: cute.Tensor, stream: cuda.CUstream):
        self.kernel(out).launch(grid=(1, 1, 1), block=(self.num_threads, 1, 1), stream=stream)


@jit_cache
def compile_full_smem(op: FullSmem):
    return compile_tvm_ffi(op, make_fake_compact_tensor(cutlass.Int32, (32,)), name="full_smem")


@pytest.mark.parametrize("arch, capacity", [("sm_100a", 232448), ("sm_103a", 232448), ("sm_107a", 334848)])
def test_smem_check_counts_barriers_and_not_overlaps(compile_for, arch, capacity):
    compile_for(arch)
    compile_full_smem.__wrapped__(FullSmem(capacity - 16))
    with pytest.raises(ValueError, match=f"at least {capacity + 4} > {capacity} bytes"):
        compile_full_smem.__wrapped__(FullSmem(capacity - 12))


class UnusedTmem(FullSmem):
    def __init__(self):
        super().__init__(64)
        self.tmem_plan = TmemPlan().region("X", 576)


def test_describe_reports_a_tmem_plan_without_users(compile_for):
    """Nothing allocates a plan no role takes, so its size is not checked either."""
    compile_for("sm_100a")
    op = UnusedTmem()
    assert "TMEM: unused" in op.describe()
    compile_full_smem.__wrapped__(op)
    assert "TMEM: unused" in op.describe()


def test_every_smem_byte_of_the_target_is_usable(requires_blackwell):
    """A kernel of exactly the limit launches: 334,848 bytes on SM107, 232,448 on SM100 and SM103."""
    out = torch.full((32,), -1, device="cuda", dtype=torch.int32)
    compile_full_smem(FullSmem(SmemAllocator.capacity_in_bytes(target_arch()) - 16))(out)
    assert out.tolist() == [0] * 32


@pytest.mark.parametrize(
    "cluster, ab_stages, smem_bytes",
    [(SingleCta(), 8, 331776), (CtaPair(), 11, 319488)],
    ids=["single", "pair"],
)
def test_wide_tmem_and_oversized_smem_run(requires_rubin, cluster, ab_stages, smem_bytes):
    """One GEMM uses every accumulator (columns up to 576) and every A/B stage (above 227 KiB)."""
    config = dict(WIDE_TMEM, cluster=cluster, ab_stages=ab_stages, c_stages=1, epi_tile_n=16)
    op = PersistentGemm(**config)
    compile_persistent_gemm(op)
    assert "TMEM: 576 columns used, 576 allocated" in op.describe()
    assert f"SMEM plan: {smem_bytes} B" in op.describe()
    # Eight CTAs run at least 12 tiles each, over 24 K steps: both rings wrap.
    a = torch.randn(3000, 1536, device="cuda", dtype=torch.bfloat16)
    b = torch.randn(1536, 1536, device="cuda", dtype=torch.bfloat16)
    ref = torch.nn.functional.linear(a.float(), b.float())
    low = torch.nn.functional.linear(a, b)
    for max_ctas in (8, None):  # None: the resident capacity
        out = persistent_gemm(a, b, max_ctas=max_ctas, **config)
        assert_low_precision_accuracy(out, ref, low, f"wide GEMM, max_ctas={max_ctas}")
