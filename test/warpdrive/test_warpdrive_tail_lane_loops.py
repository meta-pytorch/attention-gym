"""A producer tail must not put another role's TMA or MMA instructions in loops over lanes.

ptxas adds such a loop, ending in ``BRA.U.ANY``, where it takes an operand as lane-varying. The loops
made a fused pair kernel take 37-50% longer. The role that drains and the role that gets the loops
differ: here ``signal`` drains and ``load`` would get them.
"""

import re
import shutil
import subprocess
from types import SimpleNamespace

import pytest

pytest.importorskip("cutlass.cute")

import cutlass
import cutlass.utils.blackwell_helpers as bw
from cuda.bindings import driver as cuda
from cutlass import BFloat16, Float32, Int32, cute
from cutlass._mlir._mlir_libs._cutlass_ir import _aot_support
from cutlass._mlir.dialects import llvm
from cutlass.cute.nvgpu import OperandMajorMode, cpasync, tcgen05

from attn_gym.warpdrive import (
    Consumer,
    CtaPair,
    Local,
    Producer,
    Ring,
    SmemPlan,
    Tma,
    Umma,
    Warps,
    WarpSpecialized,
    role,
)
from attn_gym.warpdrive.cache import make_fake_compact_tensor
from attn_gym.warpdrive.primitives.tma_tiles import tma_partition_tiles

TILE = (256, 128, 128)
STAGES = 5
STAGE_BYTES = 16384  # one 64-column half of a B tile


@cute.jit
def _pack(values, packed):
    words = cute.recast_tensor(packed, dtype=Int32)
    for i in cutlass.range_constexpr(0, 64, 2):
        pair = [values[i].ir_value(), values[i + 1].ir_value()]
        words[i // 2] = Int32(llvm.inline_asm(Int32.mlir_type, pair, "cvt.rn.bf16x2.f32 $0,$2,$1;", "=r,f,f"))


class PairLoader(WarpSpecialized):
    """A TMA role beside a ``Warps`` role that writes SMEM, signals the pair's MMA and drains at exit.

    The loops need the ``elect_one()`` under a thread-index test, the packing and the nested loop.
    Compile only: the MMA role issues nothing.
    """

    def __init__(self):
        self.cluster = CtaPair()
        self.smem_plan = SmemPlan()
        self.smem_plan.buffer("operand", BFloat16, align=1024)
        self.smem_plan.buffer("out", BFloat16, align=1024)
        self.loaded = Ring(STAGES, Tma(STAGE_BYTES), Umma)
        self.ready = Ring(1, Warps, Umma, commit_fence=("tmem_store", "smem_async"))

    @role(warps=5)
    @cute.jit
    def load(self, ctx, *, loaded: Producer):
        for item in range(ctx.items):
            base = (ctx.pair + item * ctx.pairs) // ctx.rows * ctx.steps
            loaded = self.load_tile(ctx, base, loaded)
            for j in range(ctx.steps - 1):
                loaded = self.load_tile(ctx, base + j + 1, loaded)
        return loaded

    @cute.jit
    def load_tile(self, ctx, tile, loaded):
        for half in cutlass.range_constexpr(2):
            with loaded.produce() as h:
                cute.copy(ctx.atom, ctx.tiles[None, tile, half], ctx.stages[None, h.index], tma_bar_ptr=h.barrier)
        return loaded

    @role(warps=4, cta="leader")
    @cute.jit
    def mma(self, ctx, *, loaded: Consumer, ready: Consumer):
        return loaded, ready

    @role(warps=range(4))
    @cute.jit
    def signal(self, ctx, *, ready: Producer, me: Local):
        for _ in range(ctx.items):
            for _ in range(ctx.steps):
                self.store_stage(ctx, me.tmem_row)
                with ready.produce():
                    pass
        return ready

    @cute.jit
    def store_stage(self, ctx, row):
        values = cute.make_rmem_tensor((64,), Float32)
        packed = cute.make_rmem_tensor((8, 8), BFloat16)
        out = cute.make_tensor(ctx.out, cute.make_layout((8, 8, 256)))
        if row < 32:
            with cute.arch.elect_one():
                pass
        _pack(values, packed)
        for i in cutlass.range_constexpr(8):
            cute.autovec_copy(packed[None, i], out[None, i, row])

    @cute.kernel
    def kernel(self, mma, atom, operand, layout, rows: Int32, steps: Int32):
        self.begin_roles(layouts={"operand": layout, "out": cute.make_layout(16384)})
        pair, pairs = cute.arch.block_idx()[0] // 2, cute.arch.grid_dim()[0] // 2
        tiles = mma.get_slice(self.cluster.rank()).partition_B(cute.local_tile(operand, TILE[1:], (None, None)))
        stages, tiles = tma_partition_tiles(atom, self.buffer("operand"), tiles)
        self.run_roles(
            SimpleNamespace(
                atom=atom,
                tiles=tiles,
                stages=stages,
                out=cute.recast_ptr(self.buffer("out").iterator),
                pair=pair,
                pairs=pairs,
                rows=rows,
                steps=steps,
                items=(rows + pairs - 1 - pair) // pairs,
            )
        )

    @cute.jit
    def __call__(self, operand: cute.Tensor, rows: Int32, steps: Int32, stream: cuda.CUstream):
        mma = bw.make_trivial_tiled_mma(
            BFloat16,
            BFloat16,
            OperandMajorMode.K,
            OperandMajorMode.K,
            Float32,
            tcgen05.CtaGroup.TWO,
            TILE[:2],
            tcgen05.OperandSource.TMEM,
        )
        layout = bw.make_smem_layout_b(mma, TILE, BFloat16, STAGES)
        atom, operand = cute.nvgpu.make_tiled_tma_atom_B(
            cpasync.CopyBulkTensorTileG2SOp(tcgen05.CtaGroup.TWO),
            operand,
            cute.select(layout, mode=[0, 1, 2]),
            TILE,
            mma,
            self.cluster.layout_vmnk().shape,
        )
        self.kernel(mma, atom, operand, layout, rows, steps).launch(
            **self.launch_config(grid=(rows * 2, 1, 1)), stream=stream
        )


def test_tail_adds_no_lane_loops_to_the_tma_role(requires_blackwell, tmp_path):
    disassembler = shutil.which("nvdisasm")
    if disassembler is None:
        pytest.skip("the SASS check requires nvdisasm")
    operand = make_fake_compact_tensor(BFloat16, (cute.sym_int(divisibility=128), 256))
    compiled = cute.compile(PairLoader(), operand, Int32(1), Int32(1), cuda.CUstream(0))
    obj = bytes(_aot_support.export_module_to_bytes(compiled.ir_module, format="o", opt_level=3, enable_pic=True))
    cubin = tmp_path / "pair_loader.cubin"
    cubin.write_bytes(obj[[m.start() for m in re.finditer(b"\x7fELF", obj)][1] :])
    result = subprocess.run([disassembler, str(cubin)], check=False, capture_output=True, text=True)
    if "Cannot decode architecture" in result.stderr:
        pytest.skip(f"this nvdisasm does not support the target: {result.stderr.strip()}")
    result.check_returncode()
    assert "UTMALDG" in result.stdout
    assert "BRA.U.ANY" not in result.stdout
