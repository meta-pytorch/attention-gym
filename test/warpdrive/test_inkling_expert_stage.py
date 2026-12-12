"""The four hand-issued SM100a expert MMAs vs CuTe, before either expert epilogue rounds."""

from dataclasses import dataclass

import pytest
import torch

pytest.importorskip("cutlass.cute")

import cutlass
import cutlass.utils.blackwell_helpers as sm100_utils
import cutlass.utils.blockscaled_layout as scale_layout
from cutlass import Float4E2M1FN, Float8E4M3FN, Float8E8M0FNU, Float32, Uint8, cute
from cutlass.cute.nvgpu import OperandMajorMode, tcgen05

from attn_gym.warpdrive import (
    Consumer,
    Local,
    Producer,
    Ring,
    SmemPlan,
    Threads,
    Tmem,
    TmemPlan,
    Umma,
    WarpSpecialized,
    role,
)
from attn_gym.warpdrive.cache import compile_tvm_ffi, jit_cache, make_fake_compact_tensor
from attn_gym.warpdrive.examples.inkling_megakernel.multi_tc_kernel import (
    TC_M,
    TC_N,
    copy_scales_s2t,
    issue_expert_stage,
)


@cute.jit
def cute_instruction(mma, a, b, dest, sa, sb, d: cutlass.Constexpr, accumulate):
    op = mma.with_()
    op.set(tcgen05.Field.SFA, sa[None, None, d].iterator)
    op.set(tcgen05.Field.SFB, sb[None, None, d].iterator)
    op.set(tcgen05.Field.ACCUMULATE, accumulate)
    cute.gemm(op, dest, a[None, None, d, 0], b[None, None, d, 0], dest)


@dataclass(frozen=True)
class StageParams:
    mma: cute.TiledMma
    c: cute.Tensor
    out: cute.Tensor


class ExpertStageProbe(WarpSpecialized):
    """Four CTAs share one physical operand tile: (CuTe or grouped, overwrite or add).

    The prologue fills the entire SW128 and scale footprints before entry sync. Warp 4
    seeds an accumulator then issues one test stage; warps 0-3 read its unrounded bits.
    """

    def __init__(self, nvfp4: bool):
        self.nvfp4 = nvfp4
        self.dtype = Float4E2M1FN if nvfp4 else Float8E4M3FN
        self.sf_dtype = Float8E4M3FN if nvfp4 else Float8E8M0FNU
        self.sf_vec = 16 if nvfp4 else 32
        self.tile = (TC_M, TC_N, 256 if nvfp4 else 128)
        self.scale_bytes = 2048 if nvfp4 else 512
        self.a_bytes, self.b_bytes = TC_M * 128, TC_N * 128
        self.payload_bytes = self.a_bytes + self.b_bytes + 2 * self.scale_bytes
        self.smem_plan = SmemPlan()
        self.smem_plan.buffer("stage", Uint8, align=1024)
        self.acc = Ring(1, Umma, Threads, release_fence="tmem_load")
        cols = self.scale_bytes // 128
        self.tmem_plan = TmemPlan().region("acc", TC_N).region("sa", cols).region("sb", cols)

    @role(warps=4)
    @cute.jit
    def issue(self, p: StageParams, *, acc: Producer, tmem: Tmem):
        mma, c = p.mma, p.c
        a_layout = sm100_utils.make_smem_layout_a(mma, self.tile, self.dtype, 1)
        b_layout = sm100_utils.make_smem_layout_b(mma, self.tile, self.dtype, 1)
        data = self.buffer("stage").iterator
        a = mma.make_fragment_A(
            cute.make_tensor(cute.recast_ptr(data, a_layout.inner, self.dtype), a_layout.outer)
        )
        b = mma.make_fragment_B(
            cute.make_tensor(
                cute.recast_ptr(data + self.a_bytes, b_layout.inner, self.dtype), b_layout.outer
            )
        )
        scale0 = data + self.a_bytes + self.b_bytes
        sa = cute.make_tensor(
            cute.recast_ptr(scale0, dtype=self.sf_dtype),
            scale_layout.make_smem_layout_sfa(mma, self.tile, self.sf_vec, 1),
        )[None, None, None, 0]
        sb = cute.make_tensor(
            cute.recast_ptr(scale0 + self.scale_bytes, dtype=self.sf_dtype),
            scale_layout.make_smem_layout_sfb(mma, self.tile, self.sf_vec, 1),
        )[None, None, None, 0]
        ta = cute.make_tensor(
            cute.recast_ptr(tmem.ptr("sa"), dtype=self.sf_dtype),
            scale_layout.make_tmem_layout_sfa(mma, self.tile, self.sf_vec, sa.layout),
        )
        tb = cute.make_tensor(
            cute.recast_ptr(tmem.ptr("sb"), dtype=self.sf_dtype),
            scale_layout.make_tmem_layout_sfb(mma, self.tile, self.sf_vec, sb.layout),
        )
        dest = cute.make_tensor(tmem.ptr("acc"), c.layout)
        grouped, add, _ = cute.arch.block_idx()
        with acc.produce():
            copy_scales_s2t(sa, ta, self.sf_dtype)
            copy_scales_s2t(sb, tb, self.sf_dtype)
            # Start from a known nonzero value in both modes: checking overwrite against
            # an uninitialized accumulator could pass by accident if it happened to be zero.
            cute_instruction(mma, a, b, dest, ta, tb, 3, False)
            if grouped != 0:
                issue_expert_stage(
                    mma,
                    tcgen05.smem_descriptor_to_int(a[None, None, 0, 0].iterator),
                    tcgen05.smem_descriptor_to_int(b[None, None, 0, 0].iterator),
                    dest.iterator.toint(),
                    ta.iterator.toint(),
                    tb.iterator.toint(),
                    add != 0,
                )
            else:
                for d in cutlass.range_constexpr(4):
                    cute_instruction(mma, a, b, dest, ta, tb, d, (add != 0) | (d != 0))
        return acc

    @role(warps=range(4))
    @cute.jit
    def store(self, p: StageParams, *, acc: Consumer, me: Local, tmem: Tmem):
        c, out = p.c, p.out
        copy = tcgen05.make_tmem_copy(
            cute.make_copy_atom(tcgen05.Ld32x32bOp(tcgen05.Repetition.x8), Float32), c
        ).get_slice(me.tmem_row)
        src = copy.partition_S(cute.make_tensor(tmem.ptr("acc"), c.layout))
        reg = cute.make_rmem_tensor(copy.partition_D(c).shape, Float32)
        grouped, add, _ = cute.arch.block_idx()
        with acc.consume():
            cute.copy(copy, src, reg)
            for i in cutlass.range_constexpr(TC_N):
                out[grouped, add, me.tmem_row, i] = reg[i]
        return acc

    @cute.kernel
    def kernel(self, mma, src, out):
        self.begin_roles(layouts={"stage": cute.make_layout((self.payload_bytes,))})
        stage = self.buffer("stage")
        for i in cutlass.range(cute.arch.thread_idx()[0], self.payload_bytes, self.num_threads):
            stage[i] = src[i]
        cute.arch.fence_view_async_shared()
        c = mma.make_fragment_C(mma.partition_shape_C((TC_M, TC_N)))
        self.run_roles(StageParams(mma, c, out))

    @cute.jit
    def __call__(self, src, out, stream):
        group, source = tcgen05.CtaGroup.ONE, tcgen05.OperandSource.SMEM
        if cutlass.const_expr(self.nvfp4):
            op = tcgen05.MmaMXF4NVF4Op(self.sf_dtype, (TC_M, TC_N, 64), group, source)
        else:
            op = tcgen05.MmaMXF8F6F4Op(
                self.dtype,
                self.dtype,
                (TC_M, TC_N, 32),
                group,
                source,
                OperandMajorMode.K,
                OperandMajorMode.K,
            )
        self.kernel(cute.make_tiled_mma(op), src, out).launch(
            **self.launch_config(grid=(2, 2, 1)), stream=stream
        )


@jit_cache
def compile_probe(op: ExpertStageProbe):
    return compile_tvm_ffi(
        op,
        make_fake_compact_tensor(Uint8, (op.payload_bytes,)),
        make_fake_compact_tensor(Float32, (2, 2, TC_M, TC_N)),
        name="inkling_expert_stage_probe",
        gpu_arch="sm_100a",
    )


@pytest.mark.parametrize("nvfp4", [True, False], ids=["nvfp4", "mxfp8"])
def test_expert_stage_matches_cute_bits(requires_blackwell, nvfp4):
    if torch.cuda.get_device_capability() != (10, 0):
        pytest.skip("only SM100a uses the hand-issued stage")
    op = ExpertStageProbe(nvfp4)
    gen = torch.Generator(device="cuda").manual_seed(271)
    count = op.a_bytes + op.b_bytes
    if nvfp4:
        operands = torch.randint(256, (count,), device="cuda", dtype=torch.uint8, generator=gen)
    else:
        operands = (
            torch.randn(count, device="cuda", generator=gen)
            .to(torch.float8_e4m3fn)
            .view(torch.uint8)
        )
    scales = []
    offset = torch.arange(op.scale_bytes, device="cuda")
    for exponents in ((-1, 2, 0, 1), (0, -2, 2, 3)):
        exp = torch.tensor(exponents, device="cuda")
        # NVFP4 takes a new 512-byte scale atom per K instruction; MXFP8 selects
        # one of the four exponent bytes per scale word in the same atom.
        if nvfp4:
            values = 2.0 ** exp[offset // 512] * (1 + (offset % 8) / 8)
            scales.append(values.to(torch.float8_e4m3fn).view(torch.uint8))
        else:
            scales.append((127 + exp[offset % 4] + offset // 16 % 2).to(torch.uint8))
    payload = torch.cat([operands, *scales])
    result = torch.full((2, 2, TC_M, TC_N), float("nan"), device="cuda")
    compile_probe(op)(payload, result)
    ref, grouped = result
    assert ref.isfinite().all() and not torch.equal(ref[0], ref[1])
    assert torch.equal(grouped.view(torch.int32), ref.view(torch.int32))
