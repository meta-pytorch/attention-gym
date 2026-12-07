"""The entry CTA sync of ``run_roles`` and its ``entry_sync=False`` opt-out.

The sync publishes barrier initialization, the TMEM base address, and whatever the kernel body
wrote before dispatch. A kernel whose body writes nothing the roles read passes
``entry_sync=False``; the layer keeps the sync when its own declarations need it. One role over
every warp dispatches without a warp test either way.
"""

import re
from dataclasses import dataclass

import pytest
import torch

pytest.importorskip("cutlass.cute")

import cutlass
from cuda.bindings import driver as cuda
from cutlass import Int32, cute
from kernel_ptx import compile_ptx

from attn_gym.warpdrive import (
    Barriers,
    Local,
    SmemPlan,
    Tmem,
    TmemPlan,
    WarpSpecialized,
    role,
)
from attn_gym.warpdrive.cache import compile_tvm_ffi, jit_cache, make_fake_compact_tensor

THREADS = 128


@dataclass(frozen=True)
class RotateCtx:
    out: cute.Tensor
    data: cute.Tensor


class Rotate(WarpSpecialized):
    """Thread ``t`` stores ``t * 3`` to SMEM, syncs, and stores ``data[(t + 1) % THREADS]`` to
    ``out[t]``: a read of another warp's store, which the role orders with its own barrier.
    ``barriers`` declares user-initialized mbarriers, whose initialization the entry sync
    publishes."""

    def __init__(self, entry_sync: bool, barriers: bool = False):
        self.entry_sync, self.barriers = entry_sync, barriers
        self.smem_plan = SmemPlan()
        self.smem_plan.buffer("buf", Int32)
        if barriers:
            self.bars = Barriers(1)

    def get_name(self) -> str:
        return f"warpdrive_entry_sync_rotate_{int(self.entry_sync)}{int(self.barriers)}"

    @role(warps=range(THREADS // 32), raw=True)
    @cute.jit
    def rotate(self, ctx: RotateCtx, me: Local):
        ctx.data[me.tid] = me.tid * Int32(3)
        cute.arch.barrier()
        ctx.out[me.tid] = ctx.data[(me.tid + Int32(1)) % Int32(THREADS)]

    @cute.kernel
    def kernel(self, out: cute.Tensor):
        self.begin_roles(layouts={"buf": cute.make_layout(THREADS)})
        self.run_roles(RotateCtx(out, self.buffer("buf")), entry_sync=self.entry_sync)

    @cute.jit
    def __call__(self, out: cute.Tensor, stream: cuda.CUstream):
        self.kernel.set_name_prefix(self.get_name())
        config = self.launch_config(grid=(1, 1, 1))
        del config["cluster"]
        self.kernel(out).launch(**config, stream=stream)


class TmemMark(WarpSpecialized):
    """One TMEM role over every warp that opts out: the sync still publishes the TMEM base
    address."""

    def __init__(self):
        self.tmem_plan = TmemPlan().region("acc", 512)

    def get_name(self) -> str:
        return "warpdrive_entry_sync_tmem"

    @role(warps=range(THREADS // 32))
    @cute.jit
    def mark(self, ctx, *, tmem: Tmem):
        ctx.out[cute.arch.thread_idx()[0]] = Int32(1)

    @cute.kernel
    def kernel(self, out: cute.Tensor):
        self.begin_roles()
        self.run_roles(RotateCtx(out, out), entry_sync=False)

    @cute.jit
    def __call__(self, out: cute.Tensor, stream: cuda.CUstream):
        self.kernel.set_name_prefix(self.get_name())
        config = self.launch_config(grid=(1, 1, 1))
        del config["cluster"]
        self.kernel(out).launch(**config, stream=stream)


@jit_cache
def compile_op(op: WarpSpecialized):
    return compile_tvm_ffi(
        op, make_fake_compact_tensor(cutlass.Int32, (THREADS,), assumed_align=4)
    )


@pytest.mark.parametrize(
    ("entry_sync", "barriers", "synced"),
    [
        (True, False, True),  # the default keeps it
        (False, False, False),  # opted out, nothing declared
        (False, True, True),  # opted out, but declared barriers need it
    ],
)
def test_entry_sync_unless_opted_out(requires_blackwell, tmp_path, entry_sync, barriers, synced):
    op = Rotate(entry_sync, barriers)
    ptx = compile_ptx(tmp_path, compile_op, op)
    # The role's own barrier and the entry sync.
    assert ptx.count("barrier.sync") + ptx.count("bar.sync") == 1 + synced
    assert ("fence.mbarrier_init" in ptx) == synced
    # One role on every warp: no warp test to branch on, and this role has no branches.
    assert not re.search(r"\bsetp\.|\bbra\b", ptx)
    out = torch.full((THREADS,), -1, dtype=torch.int32, device="cuda")
    compile_op(op)(out)
    expect = (torch.arange(THREADS, device="cuda").roll(-1) * 3).to(torch.int32)
    assert torch.equal(out, expect)


def test_tmem_keeps_entry_sync(requires_blackwell, tmp_path):
    op = TmemMark()
    ptx = compile_ptx(tmp_path, compile_op, op)
    assert "fence.mbarrier_init" in ptx
    out = torch.zeros((THREADS,), dtype=torch.int32, device="cuda")
    compile_op(op)(out)
    assert torch.equal(out, torch.ones_like(out))
