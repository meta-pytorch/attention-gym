# SPDX-License-Identifier: BSD-3-Clause
"""Exercise signs and ragged tails across the four stripes of the 128-token step scan."""

import math
from dataclasses import dataclass

import pytest
import torch
import torch.nn.functional as F

pytest.importorskip("cutlass")

import cutlass
from cuda.bindings import driver as cuda
from cutlass import Float32, Int32, cute

from attn_gym.linear._delta_rule.warpdrive.mamba2_chunk128 import TRAIN_B_T, gate128
from attn_gym.warpdrive import Local, OneShot, WarpSpecialized, WorkStream, role
from attn_gym.warpdrive.cache import compile_tvm_ffi, jit_cache, make_fake_compact_tensor

pytestmark = pytest.mark.usefixtures("requires_blackwell")


@dataclass(frozen=True)
class GateArgs:
    dt: cute.Tensor
    out: cute.Tensor
    first: Int32
    last: Int32


class GateProbe(WarpSpecialized):
    def __init__(self, use_softplus: bool, limits: tuple[float, float]):
        self.use_softplus, self.limits = use_softplus, limits
        self.work = WorkStream(schedule=OneShot(grid="3d"))

    def get_name(self) -> str:
        return "wd_mamba2_gate128_probe"

    @role(warps=range(1), raw=True)
    @cute.jit
    def probe(self, p: GateArgs, me: Local):
        steps, prefix, span = gate128(
            p.dt, Float32(-1), Float32(0), p.first, p.last, 0, me.lane,
            self.use_softplus, self.limits,
        )  # fmt: skip
        for stripe in cutlass.range_constexpr(4):
            i = me.lane + 32 * stripe
            p.out[i, 0], p.out[i, 1], p.out[i, 2] = steps[stripe], prefix[stripe], span

    @cute.kernel
    def kernel(self, args, bound):
        self.begin_roles(work=bound)
        self.run_roles(GateArgs(*args), entry_sync=False)

    @cute.jit
    def __call__(self, dt, out, first: Int32, last: Int32, stream: cuda.CUstream):
        bound = self.work.bind((1, 1, 1))
        self.kernel((dt, out, first, last), bound).launch(
            **self.launch_config(bound), stream=stream
        )


@jit_cache
def compile_probe(op):
    return compile_tvm_ffi(
        op,
        make_fake_compact_tensor(Float32, (cute.sym_int(), 1), assumed_align=4),
        make_fake_compact_tensor(Float32, (TRAIN_B_T, 3), assumed_align=4),
        Int32(0),
        Int32(0),
    )


@pytest.mark.parametrize(
    "softplus,limits,n",
    [(False, (0.0, math.inf), 128), (True, (0.0, math.inf), 99), (False, (0.25, 1.0), 75)],
)
def test_gate128(softplus, limits, n):
    first = 143
    raw = torch.arange(TRAIN_B_T).remainder(7).float() - 3
    # Extrema in the third and fourth stripes; neither the last prefix nor its
    # absolute value is the span of a scan with signed steps.
    raw[4:9] = torch.tensor([-90.0, -20.0, -(2.0**-127), 1.0, -1.0])
    raw[85], raw[116] = 200.0, -250.0
    dt = torch.cat([torch.full((first,), torch.nan), raw]).cuda()[:, None]
    out = torch.empty((TRAIN_B_T, 3), device="cuda")
    compile_probe(GateProbe.get_or_build(softplus, limits))(dt, out, first, first + n)
    steps = raw[:n].double()
    if softplus:
        steps = F.softplus(steps)
    if limits != (0.0, math.inf):
        steps = steps.clamp(*limits)
    steps = F.pad(steps.float().double(), (0, TRAIN_B_T - n))
    prefix = -steps.cumsum(0) * math.log2(math.e)
    span = max(0.0, prefix.max().item()) - min(0.0, prefix.min().item())
    actual = out.cpu().double()
    torch.testing.assert_close(actual[:, 0], steps, rtol=2e-6, atol=2**-149)
    torch.testing.assert_close(actual[:, 1], prefix, rtol=3e-6, atol=2e-5)
    torch.testing.assert_close(actual[:, 2], torch.full_like(prefix, span), rtol=3e-6, atol=2e-5)
