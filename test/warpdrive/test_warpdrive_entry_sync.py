"""The entry CTA sync of ``run_roles``: emitted only when it orders something.

It publishes barrier initialization, the TMEM base address, and whatever the kernel body wrote
before dispatch, before or after ``begin_roles``. A kernel with none of them, such as one raw
role over ``smem_plan`` buffers, starts its roles without it, and one role over every warp
dispatches without a warp test.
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

from attn_gym.warpdrive import Local, SmemPlan, WarpSpecialized, role
from attn_gym.warpdrive.cache import compile_tvm_ffi, jit_cache, make_fake_compact_tensor

THREADS = 128
FILLS = ("in_role", "pure_between", "nested", "before_begin", "between")
SYNCED = ("nested", "before_begin", "between")  # the fills only the entry sync orders


@dataclass(frozen=True)
class RotateCtx:
    out: cute.Tensor
    data: cute.Tensor


class Rotate(WarpSpecialized):
    """Thread ``t`` stores ``data[(t + 1) % THREADS]`` to ``out[t]``: a read of another warp's
    store. ``fill`` says where ``data`` is written: in the role, which orders the reads with
    its own barrier (SMEM), or in the kernel body before ``begin_roles`` or between it and
    ``run_roles`` (global scratch), which only the entry sync orders. ``"pure_between"`` fills
    in the role but reads the thread index and builds a layout between the calls, which
    orders nothing; ``"nested"`` fills in the role but calls both from inside a branch, whose
    body the layer cannot see whole."""

    def __init__(self, fill: str):
        self.fill = fill
        self.smem_plan = SmemPlan()
        self.smem_plan.buffer("buf", Int32)

    def get_name(self) -> str:
        return f"warpdrive_entry_sync_rotate_{self.fill}"

    @role(warps=range(THREADS // 32), raw=True)
    @cute.jit
    def rotate(self, ctx: RotateCtx, me: Local):
        if cutlass.const_expr(self.fill in ("in_role", "pure_between", "nested")):
            ctx.data[me.tid] = me.tid * Int32(3)
            cute.arch.barrier()
        ctx.out[me.tid] = ctx.data[(me.tid + Int32(1)) % Int32(THREADS)]

    @cute.jit
    def fill_scratch(self, scratch: cute.Tensor):
        tid = Int32(cute.arch.thread_idx()[0])
        scratch[tid] = tid * Int32(3)

    @cute.jit
    def body(self, out: cute.Tensor, scratch: cute.Tensor):
        if cutlass.const_expr(self.fill == "before_begin"):
            self.fill_scratch(scratch)
        self.begin_roles(layouts={"buf": cute.make_layout(THREADS)})
        if cutlass.const_expr(self.fill == "between"):
            self.fill_scratch(scratch)
        if cutlass.const_expr(self.fill == "pure_between"):
            cute.make_layout((Int32(cute.arch.thread_idx()[0]) + Int32(1), 2))
        in_role = self.fill in ("in_role", "pure_between", "nested")
        data = self.buffer("buf") if cutlass.const_expr(in_role) else scratch
        self.run_roles(RotateCtx(out, data))

    @cute.kernel
    def kernel(self, out: cute.Tensor, scratch: cute.Tensor):
        if cutlass.const_expr(self.fill == "nested"):
            if Int32(cute.arch.block_idx()[0]) == Int32(0):  # always taken
                self.body(out, scratch)
        else:
            self.body(out, scratch)

    @cute.jit
    def __call__(self, out: cute.Tensor, scratch: cute.Tensor, stream: cuda.CUstream):
        self.kernel.set_name_prefix(self.get_name())
        config = self.launch_config(grid=(1, 1, 1))
        del config["cluster"]
        self.kernel(out, scratch).launch(**config, stream=stream)


@jit_cache
def compile_rotate(op: Rotate):
    vector = make_fake_compact_tensor(cutlass.Int32, (THREADS,), assumed_align=4)
    return compile_tvm_ffi(op, vector, vector)


@pytest.mark.parametrize("fill", FILLS)
def test_entry_sync_only_when_the_body_wrote_memory(requires_blackwell, tmp_path, fill):
    op = Rotate(fill)
    ptx = compile_ptx(tmp_path, compile_rotate, op)
    # The role's own barrier and the entry sync, as each fill needs them.
    syncs = ptx.count("barrier.sync") + ptx.count("bar.sync")
    assert syncs == (fill in SYNCED) + (fill in ("in_role", "pure_between", "nested"))
    assert ("fence.mbarrier_init" in ptx) == (fill in SYNCED)
    # One role on every warp: no warp test to branch on, so the kernel is straight-line.
    if fill != "nested":
        assert not re.search(r"\bsetp\.|\bbra\b", ptx)
    out = torch.full((THREADS,), -1, dtype=torch.int32, device="cuda")
    scratch = torch.full((THREADS,), -1, dtype=torch.int32, device="cuda")
    compile_rotate(op)(out, scratch)
    expect = (torch.arange(THREADS, device="cuda").roll(-1) * 3).to(torch.int32)
    assert torch.equal(out, expect)
