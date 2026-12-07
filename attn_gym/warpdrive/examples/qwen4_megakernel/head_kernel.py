"""One-token BF16 row projections, including the untied Qwen4 LM head.

Each CTA owns 32 rows. Warp 8 streams their 32 x 256 weight tiles through the shared GEMV
engine's TMA ring; warps 0–7 consume one stage per 256 columns. The input vector is already
in global memory from the preceding launch. No instruction table, cross-CTA dependency or
persistent workspace is needed. TMA zero-fills a partial final tile; only valid rows are stored.
"""

from dataclasses import dataclass
from importlib import import_module

import torch
from cuda.bindings import driver as cuda
from cutlass import BFloat16, Float32, cute

from attn_gym.warpdrive import (
    Consumer,
    Local,
    OneShot,
    Producer,
    Ring,
    SmemPlan,
    StageView,
    Tma,
    Warps,
    WarpSpecialized,
    WorkCursor,
    WorkStream,
    role,
)
from attn_gym.warpdrive.cache import compile_tvm_ffi, jit_cache, make_fake_compact_tensor
from attn_gym.warpdrive.examples.megakernel.constants import (
    COMPUTE_WARPS,
    ROWS,
    STAGE_BYTES,
    TILE_K,
)
from attn_gym.warpdrive.examples.megakernel.gemv import gemv_tile, owns_row
from attn_gym.warpdrive.examples.megakernel.ring import (
    load_tiles,
    ring_stages,
    tma_atom,
    tma_partition,
    weight_stages,
)


def input_row(x: cute.Tensor) -> cute.Tensor:
    """Give a token vector the row axis consumed by ``gemv_tile``."""
    return cute.make_tensor(x.iterator, cute.prepend(x.layout, cute.make_layout(1)))


@dataclass(frozen=True)
class RowParams:
    atom: cute.CopyAtom
    tiles: cute.Tensor
    stages: StageView
    x: cute.Tensor
    out: cute.Tensor


class RowKernel(WarpSpecialized):
    def __init__(self, cols: int, stages: int, fp32_output: bool):
        if cols <= 0 or cols % TILE_K:
            raise ValueError(
                f"GEMV input width must be a positive multiple of {TILE_K}, got {cols}"
            )
        self.cols, self.k_tiles, self.fp32_output = cols, cols // TILE_K, fp32_output
        self.smem_plan = SmemPlan()
        weights = self.smem_plan.buffer("W", BFloat16, align=1024)
        self.w = Ring(stages, Tma(STAGE_BYTES), Warps, buffer={"W": weights})
        self.work = WorkStream(schedule=OneShot(grid="3d"))

    def get_name(self):
        return f"qwen4_rows_k{self.cols}_s{self.w.n}_f{int(self.fp32_output)}"

    @role(warps=COMPUTE_WARPS)
    @cute.jit
    def load(self, p: RowParams, *, w: Producer, work: WorkCursor):
        w = w.views(W=p.stages)
        while work.valid:
            tile, _, _ = work.item
            w = load_tiles(w, p.atom, p.tiles, tile, 0, self.k_tiles, "W")
            work.advance()
        return w, work

    @cute.jit
    def finish(self, value):
        # The LM head widens the rounded BF16 output; it is not an FP32 projection.
        return BFloat16(value)

    @role(warps=range(COMPUTE_WARPS))
    @cute.jit
    def compute(self, p: RowParams, *, w: Consumer, work: WorkCursor, me: Local):
        while work.valid:
            tile, _, _ = work.item
            value, row, w = gemv_tile(w, p.x, 0, self.k_tiles, me.warp, me.lane)
            index = tile * ROWS + row
            if owns_row(me.lane) & (index < p.out.shape[0]):
                p.out[index] = p.out.element_type(self.finish(value))
            work.advance()
        return w, work

    @cute.kernel
    def kernel(self, atom, gtensor, x, out, bound):
        self.begin_roles(work=bound, layouts={"W": weight_stages(self.w.n)})
        smem, tiles = tma_partition(atom, self.buffer("W"), gtensor, (ROWS, TILE_K))
        self.run_roles(
            RowParams(atom, tiles, StageView(smem, axis=cute.rank(smem) - 1), input_row(x), out)
        )

    @cute.jit
    def __call__(
        self, weight: cute.Tensor, x: cute.Tensor, out: cute.Tensor, stream: cuda.CUstream
    ):
        atom, gtensor = tma_atom(weight, (ROWS, TILE_K))
        bound = self.work.bind((cute.ceil_div(weight.shape[0], ROWS), 1, 1))
        self.kernel.set_name_prefix(self.get_name())
        self.kernel(atom, gtensor, x, out, bound).launch(
            **self.launch_config(bound), stream=stream
        )


@jit_cache
def compile_rows(op: RowKernel):
    rows = cute.sym_int()
    dtype = Float32 if op.fp32_output else BFloat16
    return compile_tvm_ffi(
        op,
        make_fake_compact_tensor(BFloat16, (rows, op.cols)),
        make_fake_compact_tensor(BFloat16, (op.cols,)),
        make_fake_compact_tensor(dtype, (rows,), assumed_align=dtype.width // 8),
    )


def row_stages(cols: int, device) -> int:
    # Host-only sizing: launch.py (and changes to its host schedules) is not a trace input.
    launch = import_module(".launch", "attn_gym.warpdrive.examples.megakernel")
    fit = ring_stages(0, None, smem_bytes=launch.device_smem_bytes(device), min_stages=1)
    return min(fit, cols // TILE_K)


class RowGemv:
    """Project a compact aligned BF16 vector onto weight rows. Output must be disjoint."""

    def __init__(self, cols: int, *, device="cuda", fp32_output: bool = False, checked=False):
        self.op = RowKernel.get_or_build(
            cols, row_stages(cols, device), fp32_output, checked=checked, alias_check="strict"
        )

    def kernels(self) -> list[tuple]:
        return [(compile_rows, self.op)]

    def __call__(self, weight: torch.Tensor, x: torch.Tensor, out: torch.Tensor) -> None:
        compile_rows(self.op)(weight, x, out)


class Head(RowGemv):
    """``F.linear(mixed, lm_head).float()``; the final mixer already produced the head input."""

    def __init__(self, config, *, device="cuda", checked=False):
        super().__init__(config.hidden_size, device=device, fp32_output=True, checked=checked)
