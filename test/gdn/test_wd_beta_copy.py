# Copyright (c) 2026 Meta Platforms, Inc. and affiliates.
# All rights reserved.
#
# SPDX-License-Identifier: BSD-3-Clause

"""Check GDN beta copies directly: multiplying a stale beta by a zero K row could hide it."""

from dataclasses import dataclass

import pytest
import torch

from attn_gym._backends.arch import cuda_runs_sm100_kernels

pytest.importorskip("cutlass.cute")

import cutlass
from cuda.bindings import driver as cuda
from cutlass import Float32, Int32, cute

from attn_gym.linear._delta_rule.warpdrive.gate_scan import copy_beta
from attn_gym.warpdrive import Local, OneShot, SmemPlan, WarpSpecialized, WorkCursor, WorkStream, role
from attn_gym.warpdrive.cache import compile_tvm_ffi, jit_cache, make_fake_compact_tensor

pytestmark = pytest.mark.skipif(not cuda_runs_sm100_kernels(), reason="warpdrive GDN requires an SM100-family GPU")


@dataclass(frozen=True)
class Params:
    beta: cute.Tensor
    dst: cute.Tensor
    valid: Int32


class BetaProbe(WarpSpecialized):
    def __init__(self):
        self.work = WorkStream(schedule=OneShot(grid="1d"))
        self.smem_plan = SmemPlan()
        self.smem_plan.buffer("Beta", Float32)

    @role(0)
    @cute.jit
    def check(self, params: Params, me: Local, work: WorkCursor):
        while work.valid:
            stage = self.buffer("Beta")
            lane = me.lane
            tokens = [lane, lane + 32]
            for i in cutlass.range_constexpr(2):
                stage[tokens[i]] = Float32(-123.0)
            cute.arch.sync_warp()
            valid = [t < params.valid for t in tokens]
            copy_beta(stage, params.beta, 1, lane, tokens, valid)
            cute.arch.cp_async_commit_group()
            cute.arch.cp_async_wait_group(0)
            cute.arch.sync_warp()
            for i in cutlass.range_constexpr(2):
                params.dst[tokens[i]] = stage[tokens[i]]
            work.advance()
        return work

    @cute.jit
    def __call__(self, beta: cute.Tensor, dst: cute.Tensor, valid: Int32, stream: cuda.CUstream):
        bound = self.work.bind((1, 1, 1))
        self.kernel(Params(beta, dst, valid), bound).launch(**self.launch_config(bound), stream=stream)

    @cute.kernel
    def kernel(self, params: Params, bound):
        self.begin_roles(work=bound, layouts={"Beta": cute.make_layout((64,))})
        self.run_roles(params)


@jit_cache
def compile_probe(op: BetaProbe):
    return compile_tvm_ffi(
        op,
        make_fake_compact_tensor(Float32, (cute.sym_int(), 3), assumed_align=4),
        make_fake_compact_tensor(Float32, (64,), assumed_align=4),
        Int32(1),
        name="wd_copy_beta_probe",
    )


@pytest.mark.parametrize("checked", [False, True])
def test_beta_copy_zero_fills_masked_lanes(checked):
    copy = compile_probe(BetaProbe(checked=checked))
    # Mask off nonzero sources within the allocation, then addresses past the last row.
    for size, valid in [(64, 64), (64, 0), (64, 17), (64, 32), (64, 63), (1, 1), (17, 17), (33, 33), (63, 63)]:
        beta = torch.arange(1, size * 3 + 1, device="cuda", dtype=torch.float32).reshape(size, 3)
        dst = torch.full((64,), -1.0, device="cuda")
        copy(beta, dst, valid)
        expected = torch.zeros_like(dst)
        expected[:valid] = beta[:valid, 1]
        assert torch.equal(dst.view(torch.int32), expected.view(torch.int32)), (size, valid)
