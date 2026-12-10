"""FP32 step sizes used by the Mamba2 prefill and training kernels."""

from dataclasses import dataclass

import pytest
import torch
import torch.nn.functional as F

pytest.importorskip("cutlass")

from cuda.bindings import driver as cuda
from cutlass import Float32, cute

from attn_gym.warpdrive import Local, OneShot, WarpSpecialized, WorkStream, role
from attn_gym.warpdrive.cache import compile_tvm_ffi, jit_cache, make_fake_compact_tensor
from attn_gym.warpdrive.ssm import step_transform

pytestmark = pytest.mark.skipif(
    not torch.cuda.is_available() or torch.cuda.get_device_capability() < (9, 0),
    reason="requires an SM90 or newer GPU",
)


@dataclass(frozen=True)
class StepArgs:
    raw: cute.Tensor
    bias: cute.Tensor
    dt: cute.Tensor


class StepProbe(WarpSpecialized):
    def __init__(self, softplus: bool, limits: tuple[float, float]):
        self.softplus, self.limits = softplus, limits
        self.work = WorkStream(schedule=OneShot(grid="3d"))

    @role(warps=range(1), raw=True)
    @cute.jit
    def probe(self, p: StepArgs, me: Local):
        lane = me.lane
        p.dt[lane] = step_transform(p.raw[lane], p.bias[lane], self.softplus, self.limits)

    @cute.kernel
    def kernel(self, args, bound):
        self.begin_roles(work=bound)
        self.run_roles(StepArgs(*args), entry_sync=False)

    @cute.jit
    def __call__(self, raw, bias, dt, stream: cuda.CUstream):
        bound = self.work.bind((1, 1, 1))
        self.kernel((raw, bias, dt), bound).launch(**self.launch_config(bound), stream=stream)


@jit_cache
def compile_probe(op: StepProbe):
    def lane_vector():
        return make_fake_compact_tensor(Float32, (32,), assumed_align=4)

    return compile_tvm_ffi(
        op, lane_vector(), lane_vector(), lane_vector(), name="mamba2_step_probe"
    )


@pytest.mark.parametrize("softplus", [True, False])
@pytest.mark.parametrize("limits", [(0.0, float("inf")), (1e-12, 30.0)])
def test_step_transform(softplus, limits):
    raw = torch.linspace(-16, 20, 32, device="cuda")
    raw[:8] = torch.tensor([float("nan"), -32.0, -17.0, -1.0, 19.75, 20.0, 20.25, 50.0])
    bias = torch.linspace(-1.0, 1.0, 32, device="cuda")
    bias[:8] = 0.0
    dt = torch.empty_like(raw)
    compile_probe(StepProbe.get_or_build(softplus, limits))(raw, bias, dt)
    expected = (raw + bias).double()
    if softplus:
        expected = F.softplus(expected)
    if limits != (0.0, float("inf")):
        expected = expected.clamp(*limits)
    torch.testing.assert_close(dt.double(), expected, rtol=5e-7, atol=0, equal_nan=True)
