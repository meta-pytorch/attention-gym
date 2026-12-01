"""Recapture the default Gemm's sm_100a PTX, or test a fresh native build on one GPU.

From the checkout root, set ``driver=formal/warpdrive/experiments/gemm_capture.py`` and prefix
these commands with ``gpu-run --timeout 30 auto -- timeout --signal=TERM --kill-after=5s 60s``:

    env CUTE_DSL_ARCH=sm_100a CUTE_DSL_NO_CACHE=1 .venv/bin/python "$driver"
    env -u CUTE_DSL_ARCH CUTE_DSL_NO_CACHE=1 .venv/bin/python "$driver" --run

The default compares raw bytes with the fixture; --run prints a separate native run record.
Neither mode changes the fixtures. Use --output PATH to save fresh PTX or a run record.
"""

import argparse
import hashlib
import json
import os
from collections.abc import Callable
from pathlib import Path
from tempfile import TemporaryDirectory

import cutlass
import torch

from attn_gym.warpdrive.examples.gemm import Gemm, check_gemm_args, compile_gemm
from attn_gym.warpdrive.ptx_check import capture_ptx

FIXTURE = Path(__file__).resolve().parents[1] / "fixtures" / "gemm-default.ptx"
M, N, K = 160, 288, 256


def run_native(
    kernel: Callable[[torch.Tensor, torch.Tensor, torch.Tensor], None], target: str, ptx: bytes
) -> str:
    """Compare every BF16 output value to CPU integer arithmetic, including the 32×32 corner."""
    m = torch.arange(M, dtype=torch.int32)[:, None]
    n = torch.arange(N, dtype=torch.int32)[:, None]
    k = torch.arange(K, dtype=torch.int32)
    # One nonzero per K16 makes all partial sums exact: sum |a*b| <= 4*(1+2+3+4)*2.
    a = (1 + k // 64) * (k % 16 == (m % 16 + (m // 16) * (k // 16)) % 16)
    b = ((n + 1) * (k + 1) % 293) % 5 - 2
    expected = a @ b.T

    a_cuda = a.to(device="cuda", dtype=torch.bfloat16)
    b_cuda = b.to(device="cuda", dtype=torch.bfloat16)
    out = torch.full((M, N), torch.nan, dtype=torch.bfloat16, device="cuda")
    check_gemm_args(a_cuda, b_cuda, out)
    kernel(a_cuda, b_cuda, out)
    actual = out.cpu().float()
    mismatches = int((actual != expected).sum())
    if mismatches:
        raise ValueError(f"native Gemm disagrees with the integer oracle at {mismatches} entries")

    samples = [
        (0, 0),
        (31, 31),
        (32, 32),
        (0, 256),
        (127, 255),
        (127, 256),
        (128, 0),
        (128, 255),
        (128, 256),
        (31, 287),
        (159, 31),
        (159, 287),
    ]
    captured = FIXTURE.read_bytes()
    return json.dumps(
        {
            "device": torch.cuda.get_device_name(),
            "target": target,
            "native_ptx_sha256": hashlib.sha256(ptx).hexdigest(),
            "capture_target": "sm_100a",
            "capture_sha256": hashlib.sha256(captured).hexdigest(),
            "same_ptx_except_target": ptx.replace(
                f".target {target}\n".encode(), b".target sm_100a\n"
            )
            == captured,
            "cutlass": cutlass.__version__,
            "torch": str(torch.__version__),
            "shape": [M, N, K],
            "oracle": {
                "A[m,k]": "1+k//64 if k%16 == (m%16 + (m//16)*(k//16))%16 else 0",
                "B[n,k]": "(((n+1)*(k+1))%293)%5 - 2",
                "reference": "CPU int32 A @ B.T; all partial sums in [-80,80]",
            },
            "compared_elements": actual.numel(),
            "mismatches": mismatches,
            "samples": {f"{i},{j}": int(actual[i, j]) for i, j in samples},
        },
        indent=2,
    )


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--run", action="store_true", help="launch a separate native build")
    parser.add_argument("--output", type=Path, help="save the captured PTX or native run JSON")
    args = parser.parse_args()
    if args.run:
        if os.environ.get("CUTE_DSL_ARCH"):
            parser.error("unset CUTE_DSL_ARCH for the native run")
        major, minor = torch.cuda.get_device_capability()
        if (major, minor) not in {(10, 0), (10, 3)}:
            parser.error("the native run requires SM100 or SM103")
        target = f"sm_{major}{minor}a"
    else:
        target = "sm_100a"
        if os.environ.get("CUTE_DSL_ARCH") != target:
            parser.error(f"set CUTE_DSL_ARCH={target} for a compile-only capture")

    with TemporaryDirectory() as directory, capture_ptx(directory) as dump:
        kernel = compile_gemm.__wrapped__(Gemm())
        (artifact,) = dump.glob("*.ptx")
        ptx = artifact.read_bytes()
        if f".target {target}".encode() not in ptx.splitlines():
            raise ValueError(f"unexpected PTX target: {artifact.name}")

    if args.run:
        report = run_native(kernel, target, ptx)
        if args.output:
            args.output.write_text(report + "\n")
        print(report)
    else:
        if args.output:
            args.output.write_bytes(ptx)
        elif FIXTURE.read_bytes() != ptx:
            raise ValueError("fresh PTX differs from the fixture; use --output PATH to inspect")
        print(f"{target}: {len(ptx)} bytes, SHA-256 {hashlib.sha256(ptx).hexdigest()}")


if __name__ == "__main__":
    main()
