"""Read element (17, 5) of each successive 64 x 64 BF16 tile into a FP32 vector.

One CTA owns the vector. Its load warp transfers a whole tile per epoch; lane 0 of its
reader warp samples the tile, and all 32 lanes release it. There are two disjoint stages.
The compile-only mutants read after release, repeat source tile zero, or overwrite output slot zero.

Capture raw production PTX without launching (from the repository root):
    CUTE_DSL_ARCH=sm_100a CUTE_DSL_NO_CACHE=1 .venv/bin/python -m \
        formal.warpdrive.experiments.second formal/warpdrive/fixtures/reuse-second.ptx
"""

import argparse
import shutil
from dataclasses import dataclass
from pathlib import Path
from tempfile import TemporaryDirectory

import cutlass
from cuda.bindings import driver as cuda
from cutlass import cute
from cutlass.cute.nvgpu import cpasync, tcgen05

from attn_gym.warpdrive import (
    Consumer,
    Local,
    Producer,
    Ring,
    SmemPlan,
    StageView,
    Threads,
    Tma,
    WarpSpecialized,
    role,
)
from attn_gym.warpdrive.cache import compile_tvm_ffi, jit_cache, make_fake_compact_tensor
from attn_gym.warpdrive.ptx_check import capture_ptx

TILE = (64, 64)
SAMPLE = (17, 5)
STAGES = 2


@dataclass(frozen=True)
class TileStream:
    tma: cute.CopyAtom
    src: cute.Tensor  # (TMA, epoch)
    dst: StageView  # (TMA, stage)
    out: cute.Tensor
    n: cutlass.Int32


class InteriorSample(WarpSpecialized):
    def __init__(
        self,
        wait: str = "reuse",
        read_after_release: bool = False,
        wrong_source: bool = False,
        wrong_output: bool = False,
    ):
        self.read_after_release = read_after_release
        self.wrong_source = wrong_source
        self.wrong_output = wrong_output
        self.smem_plan = SmemPlan()
        tile = self.smem_plan.buffer("tile", cutlass.BFloat16, align=128)
        self.tiles = Ring(STAGES, Tma(TILE[0] * TILE[1] * 2), Threads, buffer=tile, wait=wait)

    @role(warps=0)
    @cute.jit
    def fill(self, params: TileStream, tiles: Producer):
        tiles = tiles.views(tile=params.dst)
        for i in cutlass.range(params.n, unroll=1):
            with tiles.produce() as h:
                dest = h.view(write=True, by="tma")
                src_tile = 0 if cutlass.const_expr(self.wrong_source) else i
                cute.copy(params.tma, params.src[None, src_tile], dest, tma_bar_ptr=h.barrier)
        return tiles

    @role(warps=1)
    @cute.jit
    def sample(self, params: TileStream, tiles: Consumer, me: Local):
        for i in cutlass.range(params.n, unroll=1):
            h = tiles.wait()
            out_slot = 0 if cutlass.const_expr(self.wrong_output) else i
            if cutlass.const_expr(self.read_after_release):
                # Retain the view across release. Its annotation cannot certify the later load.
                stage = h.view(read=True)
                h.release()
                if me.lane == 0:
                    params.out[out_slot] = stage[SAMPLE].to(cutlass.Float32)
            else:
                if me.lane == 0:
                    params.out[out_slot] = h.view(read=True)[SAMPLE].to(cutlass.Float32)
                h.release()
        return tiles

    @cute.kernel
    def kernel(self, tma, tiled_src, out, n: cutlass.Int32, layout):
        self.begin_roles(layouts={"tile": layout})
        dst, src = cpasync.tma_partition(
            tma,
            0,
            cute.make_layout(1),
            cute.group_modes(self.buffer("tile"), 0, 2),
            cute.group_modes(tiled_src, 0, 2),
        )
        self.run_roles(TileStream(tma, src, StageView(dst, axis=1), out, n))

    @cute.jit
    def __call__(
        self, src: cute.Tensor, out: cute.Tensor, n: cutlass.Int32, stream: cuda.CUstream
    ):
        layout = cute.make_ordered_layout((*TILE, STAGES), order=(1, 0, 2))
        tma, desc = cpasync.make_tiled_tma_atom(
            cpasync.CopyBulkTensorTileG2SOp(tcgen05.CtaGroup.ONE),
            src,
            cute.select(layout, mode=[0, 1]),
            TILE,
        )
        tiled_src = cute.local_tile(desc, TILE, (None, 0))
        self.kernel.set_name_prefix("warpdrive_interior_sample")
        self.kernel(tma, tiled_src, out, n, layout).launch(
            **self.launch_config(grid=(1, 1, 1)), stream=stream
        )


@jit_cache
def compile_interior_sample(op: InteriorSample):
    """Compile a low-level entry point; its caller supplies disjoint device allocations.

    ``src`` is compact BF16, 16-byte aligned, of shape ``(64 * capacity, 64)`` with
    ``0 < 64 * capacity < 2**31``. ``out`` is a compact, 4-byte-aligned FP32 vector.
    The launch requires ``0 <= n <= min(capacity, len(out))``; it does not validate inputs.
    """
    src = make_fake_compact_tensor(cutlass.BFloat16, (cute.sym_int(divisibility=64), 64))
    out = make_fake_compact_tensor(cutlass.Float32, (cute.sym_int(),), assumed_align=4)
    return compile_tvm_ffi(op, src, out, cutlass.Int32(1), name="warpdrive_interior_sample")


def main() -> None:
    parser = argparse.ArgumentParser(description="Compile InteriorSample; never launch a mutant.")
    parser.add_argument("output", type=Path)
    parser.add_argument("--wait", choices=("suspend", "reuse"), default="reuse")
    parser.add_argument("--read-after-release", action="store_true")
    parser.add_argument("--wrong-source", action="store_true", help="copy tile zero every epoch")
    parser.add_argument("--wrong-output", action="store_true", help="write out[0] every epoch")
    args = parser.parse_args()
    op = InteriorSample(
        wait=args.wait,
        read_after_release=args.read_after_release,
        wrong_source=args.wrong_source,
        wrong_output=args.wrong_output,
    )
    with TemporaryDirectory() as tmp, capture_ptx(tmp) as out:
        compile_interior_sample.__wrapped__(op)
        (ptx,) = out.glob("*.ptx")
        shutil.copyfile(ptx, args.output)
    print(op.describe(), op.checks(), sep="\n")


if __name__ == "__main__":
    main()
