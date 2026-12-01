"""Compile-only negative control: return the A/B stage before its last K16 MMA.

From the checkout root, with an unused OUT.ptx path under agent_space/:

    gpu-run --timeout 30 auto -- timeout 60s env CUTE_DSL_ARCH=sm_100a CUTE_DSL_NO_CACHE=1 \
        .venv/bin/python -m formal.warpdrive.experiments.gemm_early_return OUT.ptx

Uses the default Gemm, its fake tensors and its normal trace checks. The process-local role
replacement preserves the kernel/parameter symbols. Never launch its compiled entry point.
To reconstruct the captured PTX without a compiler (CUTLASS DSL 4.8.1, NVVM 13.4.59):

    fx=formal/warpdrive/fixtures
    patch --batch --fuzz=0 -o OUT.ptx "$fx/gemm-default.ptx" < "$fx/gemm-early-return.patch"

SHA-256: 48de24b0f0a4067bfe97a66461d5ac097dc9c93b016682e2cdb57c07e9daafae.
"""

import argparse
import hashlib
import os
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest.mock import patch

import cutlass
from cutlass import cute
from cutlass.cute.nvgpu import tcgen05

from attn_gym.warpdrive import Consumer, Producer, Tmem, WorkCursor, role
from attn_gym.warpdrive.examples.gemm import Gemm, GemmParams, compile_gemm
from attn_gym.warpdrive.ptx_check import capture_ptx


@role(warps=5, regs=48)
@cute.jit
def early_mma(
    self, params: GemmParams, *, ab: Consumer, acc: Producer, work: WorkCursor, tmem: Tmem
):
    tiled_mma = params.tiled_mma
    tCtAcc = cute.make_tensor(tmem.ptr("acc"), params.acc_layout)
    tmem.skip_teardown_drain(reason="the MMA warp issues no tcgen05.ld or tcgen05.st")
    ab = ab.views(A=params.tCrA, B=params.tCrB)
    while work.valid:
        with acc.produce() as a:
            tiled_mma.set(tcgen05.Field.ACCUMULATE, False)
            for k in cutlass.range(params.num_k_tiles, unroll=1):
                s = ab.wait()
                for kb in cutlass.range_constexpr(cute.size(params.tCrA.tensor, mode=[2])):
                    lhs = s.view("A", None, None, kb)
                    rhs = s.view("B", None, None, kb)
                    if cutlass.const_expr(kb == 3):
                        s.release()  # A/B are still inputs to the fourth MMA below.
                    cute.gemm(
                        tiled_mma,
                        tCtAcc[None, None, None, a.index],
                        lhs,
                        rhs,
                        tCtAcc[None, None, None, a.index],
                    )
                    tiled_mma.set(tcgen05.Field.ACCUMULATE, True)
        work.advance()
    return ab, acc, work


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("output", type=Path, help="new path for the raw sm_100a PTX")
    args = parser.parse_args()
    if os.environ.get("CUTE_DSL_ARCH") != "sm_100a" or os.environ.get("CUTE_DSL_NO_CACHE") != "1":
        parser.error("set CUTE_DSL_ARCH=sm_100a and CUTE_DSL_NO_CACHE=1 for a fresh capture")
    op = Gemm()
    with (
        patch.object(Gemm, "mma", early_mma),
        TemporaryDirectory() as tmp,
        capture_ptx(tmp) as out,
    ):
        compile_gemm.__wrapped__(op)  # fake tensors; discard callable, bypass warpdrive caches
        (artifact,) = out.glob("*.ptx")
        ptx = artifact.read_bytes()
    with args.output.open("xb") as f:
        f.write(ptx)
    print(f"{len(ptx)} bytes, SHA-256 {hashlib.sha256(ptx).hexdigest()}")
    print(op.describe())


if __name__ == "__main__":
    main()
