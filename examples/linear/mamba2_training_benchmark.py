"""Benchmark warm packed Mamba2 training forwards and isolated backwards on one SM100 GPU.

Compare the public Triton and warpdrive backends. For P=64, N=128, --bwd-precision 111 001 000
times three warpdrive backward policies; the bits mean bwd_range_safe, bwd_fp32_partials,
bwd_direct_gate_grad, respectively (1 = True). The default is 111. Use --frost to include
cuDNN frontend FROST exact (P=64 only). See results.json for kernels and per-round timings.
"""

from __future__ import annotations

import argparse
import json
import math
import os
import shlex
import subprocess
import sys
from collections import defaultdict
from collections.abc import Callable
from importlib.metadata import version
from pathlib import Path
from statistics import median
from typing import NamedTuple

import torch
from torch.profiler import ProfilerActivity, profile
from triton.testing import do_bench

import attn_gym
from attn_gym.linear import chunk_mamba2, recurrent_mamba2
from attn_gym.testing.mamba2 import make_mamba2_inputs

Shape = tuple[int, int, int, int, int, int]
SHAPES = [  # total tokens, sequences, heads, groups, head dimension, state dimension
    (16384, 8, 64, 8, 64, 128),
    (8192, 4, 32, 1, 64, 128),
    (32768, 2, 8, 1, 64, 128),
    (8192, 2, 16, 1, 128, 128),
    (16384, 8, 64, 8, 128, 128),
]
DTYPES = {"bf16": torch.bfloat16, "fp16": torch.float16}
PRECISIONS = [f"{i:03b}" for i in range(8)]
PRECISION_KEYS = ("bwd_range_safe", "bwd_fp32_partials", "bwd_direct_gate_grad")
ROUTES = {
    "fused": ("mamba2_chunk_fwd", "mamba2_chunk_bwd"),
    **{f"warpdrive-{bits}": ("wd_mamba2_prefill", "wd_mamba2_bprop128_") for bits in PRECISIONS},
    "frost_exact": ("frost_mamba2_prefill", "frost_mamba2_bprop"),
}


def build(shape: Shape, dtype: torch.dtype):
    t, seqs, h, g, p, n = shape
    inputs = make_mamba2_inputs(1, t, heads=h, groups=g, head_dim=p, state_dim=n, dtype=dtype)
    cu = torch.arange(0, t + 1, t // seqs, device="cuda", dtype=torch.int32)
    generator = torch.Generator(device="cuda").manual_seed(1)
    dy = torch.randn(inputs["x"].shape, device="cuda", dtype=dtype, generator=generator)
    return inputs, cu, dy


class Passes(NamedTuple):
    forward: Callable[[], torch.Tensor]
    backward: Callable[[], tuple[torch.Tensor, ...]]
    step: Callable[[], tuple[torch.Tensor, ...]]


def passes(
    backend: str, inputs: dict[str, torch.Tensor], cu: torch.Tensor, dy: torch.Tensor
) -> Passes:
    if backend == "frost_exact":
        from cudnn.linear_attention.ops import mamba2

        # THD leaves avoid charging FROST for select-backward copies of batched leaves.
        leaves = {
            k: (v[0] if k in ("x", "dt", "B", "C", "z") else v).detach().requires_grad_()
            for k, v in inputs.items()
        }

        def forward():
            out, _ = mamba2(
                leaves["x"],
                leaves["dt"],
                leaves["A"],
                leaves["B"],
                leaves["C"],
                cu,
                D=leaves["D"],
                z=leaves["z"],
                dt_bias=leaves["dt_bias"],
                dt_softplus=True,
                dt_max=3e38,
                output_final_state=False,
                checkpoint_every_n_tokens=0,
            )
            return out.unsqueeze(0)

    else:
        leaves = {k: v.detach().requires_grad_() for k, v in inputs.items()}
        if backend == "reference":
            op, options = recurrent_mamba2, {"impl": "reference"}
        else:
            name, _, bits = backend.partition("-")
            kernel_options = {"backend": name}
            if bits:
                kernel_options.update(
                    zip(PRECISION_KEYS, (bit == "1" for bit in bits), strict=True)
                )
            op, options = chunk_mamba2, {"kernel_options": kernel_options}

        def forward():
            return op(
                **leaves, cu_seqlens=cu, dt_softplus=True, output_final_state=False, **options
            )[0]

    y = forward()
    args = tuple(leaves.values())

    def backward():
        return torch.autograd.grad(y, args, dy, retain_graph=True)

    def step():
        return torch.autograd.grad(forward(), args, dy)

    return Passes(forward, backward, step)


def parity(backends: list[str], dtype: torch.dtype, p: int, n: int) -> dict:
    """Screen all differentiable outputs on a short pack; not an adversarial range certificate."""
    inputs, cu, dy = build((260, 2, 4, 2, p, n), dtype)
    ref = passes("reference", {k: v.double() for k, v in inputs.items()}, cu, dy.double())
    expected = (ref.forward().detach(), *ref.backward())
    errors = {}
    for name in backends:
        step = passes(name, inputs, cu, dy)
        relative = {}
        for key, got, want in zip(
            ("y", *inputs), (step.forward().detach(), *step.backward()), expected, strict=True
        ):
            if name == "frost_exact" and key in ("x", "dt", "B", "C", "z"):
                got = got.unsqueeze(0)
            if got.shape != want.shape:
                raise ValueError(f"{name} {key} {got.shape} != {want.shape}")
            relative[key] = ((got.double() - want).norm() / want.norm()).item()
        # Coarse smoke bound: permit multiple operand roundings and cancelling reductions. The
        # separate numerical suite, not this screen, defines the actual training contract.
        if not all(math.isfinite(v) for v in relative.values()):
            raise ValueError(f"{dtype} P={p} {name} nonfinite FP64 smoke error: {relative}")
        passed = max(relative.values()) <= 16 * torch.finfo(dtype).eps
        if not passed and name != "frost_exact":
            raise ValueError(f"{dtype} P={p} {name} failed FP64 smoke parity: {relative}")
        # The external comparator uses a different gate derivative; expose the measured error
        # even when reporting its latency, never treat it as the numerical target.
        errors[name] = {"passed": passed, "rel_l2": relative}
    return errors


def measure(fn: Callable, iters: int, expect: str) -> dict:
    with profile(activities=[ProfilerActivity.CUDA]) as prof:
        for _ in range(iters):
            fn()
        torch.cuda.synchronize()
    by_name = defaultdict(float)
    for event in prof.events():
        if event.device_type == torch.autograd.DeviceType.CUDA:
            by_name[event.name] += event.device_time_total / iters
    if not any(expect in k for k in by_name):
        raise RuntimeError(f"missing {expect} in {list(by_name)}")
    return {
        "device_sum_us": sum(by_name.values()),
        "kernel_only_us": sum(
            v for k, v in by_name.items() if not k.startswith(("Memcpy", "Memset"))
        ),
        "do_bench_us": 1000 * do_bench(fn, warmup=25, rep=200, return_mode="mean"),
        "device_us_by_name": dict(sorted(by_name.items(), key=lambda kv: -kv[1])),
    }


def gpu_snapshot() -> str:
    gpu = f"GPU-{torch.cuda.get_device_properties(0).uuid}"
    return subprocess.check_output(
        [
            "nvidia-smi",
            "-i",
            gpu,
            "--query-gpu=uuid,driver_version,clocks.sm,power.draw,temperature.gpu",
            "--format=csv,noheader",
        ],
        text=True,
    ).strip()


def environment(frost: bool) -> dict:
    root = Path(attn_gym.__file__).resolve().parent.parent
    return {
        "commit": subprocess.check_output(
            ["git", "-C", str(root), "rev-parse", "HEAD"], text=True
        ).strip(),
        "attn_gym": str(root),
        "gpu": torch.cuda.get_device_name(),
        "torch": torch.__version__,
        "cuda": torch.version.cuda,
        "triton": version("triton"),
        "cutedsl": version("nvidia-cutlass-dsl"),
        "frost": version("nvidia-cudnn-frontend") if frost else None,
        "command": shlex.join([sys.executable, *sys.argv]),
        "inductor_cache": os.environ.get("TORCHINDUCTOR_CACHE_DIR"),
        "frost_cudart": os.environ.get("CUDNN_FRONTEND_CUDART_LIB_NAME"),
    }


def metric(rounds: list[dict], backend: str, phase: str, key: str) -> float:
    return median(row[backend][phase][key] for row in rounds)


def write_results(out: Path, results: dict) -> None:
    (out / "results.json").write_text(json.dumps(results, indent=1) + "\n")
    env = results["env"]
    done, total = len(results["cases"]), results["requested_cases"]
    lines = [
        "# Packed Mamba2 training baseline",
        "",
        f"**{'Complete' if done == total else 'Partial'}: {done} of {total} requested shape/dtype pairs.**",
        "",
        results["contract"],
        "",
        (
            f"Source `{env['commit'][:12]}`; {env['gpu']}, torch {env['torch']}, CUDA {env['cuda']}, "
            f"CuTeDSL {env['cutedsl']}, Triton {env['triton']}, FROST {env['frost'] or 'not requested'}."
        ),
        "",
        (
            "Median across rounds, µs. Only Triton trains at P=128; any FROST smoke "
            "mismatches are explicitly listed below (vendor latency only)."
        ),
        "",
        (
            "| T,seqs,H,G,P,N | dtype | backend | device sum fwd / bwd | kernel only fwd / bwd "
            "| do_bench fwd / bwd |" + (" kernel only full step |" if results["full_step"] else "")
        ),
        "|---|---|---|---:|---:|---:|" + ("---:|" if results["full_step"] else ""),
    ]
    for case in results["cases"]:
        rounds = case["rounds"]
        for name in rounds[0]:
            cells = [",".join(map(str, case["shape"])), case["dtype"], name]
            for key in ("device_sum_us", "kernel_only_us", "do_bench_us"):
                cells.append(
                    " / ".join(
                        f"{metric(rounds, name, phase, key):.0f}" for phase in ("fwd", "bwd")
                    )
                )
            if results["full_step"]:
                cells.append(f"{metric(rounds, name, 'step', 'kernel_only_us'):.0f}")
            lines.append("| " + " | ".join(cells) + " |")
    lines += [
        "",
        "### Short-pack FP64 recurrence check (260 tokens, two sequences, H=4, G=2)",
        "",
        (
            "Coarse smoke screen: relative L2 of y and each of eight gradients ≤ 16 source-dtype eps. "
            "Full per-tensor errors are in results.json. This is not range or production-shape parity."
        ),
        "",
        "| dtype, dimensions | backend | worst tensor | relative L2 | smoke |",
        "|---|---|---|---:|---|",
    ]
    for shape_dtype, checks in results["parity"].items():
        for name, check in checks.items():
            values = check["rel_l2"]
            worst = max(values, key=values.get)
            verdict = "pass" if check["passed"] else "FAIL (performance only)"
            lines.append(
                f"| {shape_dtype.replace('|', ', ')} | {name} | {worst} | {values[worst]:.4g} | {verdict} |"
            )
    (out / "table.md").write_text("\n".join(lines) + "\n")


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--out", type=Path, default=Path("agent_space/mamba2_training_bench"))
    parser.add_argument(
        "--shapes",
        type=int,
        nargs="+",
        choices=range(len(SHAPES)),
        default=list(range(len(SHAPES))),
    )
    parser.add_argument("--dtypes", nargs="+", choices=DTYPES, default=list(DTYPES))
    parser.add_argument("--rounds", type=int, default=3)
    parser.add_argument("--profile-iters", type=int, default=20)
    parser.add_argument(
        "--frost", action="store_true", help="include cuDNN frontend FROST exact, P=64 only"
    )
    parser.add_argument(
        "--bwd-precision",
        nargs="+",
        choices=PRECISIONS,
        default=["111"],
        help="P=64/N=128 warpdrive precision bits: range-safe, FP32 B/C partials, direct gate grad",
    )
    parser.add_argument(
        "--full-step",
        action="store_true",
        help="also measure forward and backward on a fresh graph",
    )
    args = parser.parse_args()
    if args.rounds < 1 or args.profile_iters < 1:
        parser.error("rounds and profile-iters must be positive")
    if len(set(args.bwd_precision)) != len(args.bwd_precision):
        parser.error("duplicate --bwd-precision value")
    args.out.mkdir(parents=True, exist_ok=True)
    results = {
        "env": environment(args.frost),
        "bwd_precision_keys": PRECISION_KEYS,
        "bwd_precision": args.bwd_precision,
        "full_step": args.full_step,
        "requested_cases": len(args.shapes) * len(args.dtypes),
        "parity": {},
        "cases": [],
    }
    results["contract"] = (
        "Eager training forward and isolated all-leaf autograd.grad backward of a retained "
        "graph (no accumulation). Equal-length packed sequences; D[H], z, dt_bias, softplus, "
        "no initial/final state. Same make_mamba2_inputs seed 0 and dy seed 1 for all backends. "
        f"{args.rounds} interleaved rounds per shape/dtype (rotating first backend); three "
        "unprofiled warmups per backend for each phase. Primary: sum of CUDA activity durations "
        f"including memcpy/memset over {args.profile_iters} calls divided by {args.profile_iters}; "
        "kernel-only excludes those two event types. Triton do_bench: mean CUDA-event elapsed "
        "time, 25 ms warmup / 200 ms measurement, default cache clear per sample. This includes "
        "host launch gaps; not synchronized CPU wall time. Profiler uses fixed inputs, no cache "
        "flush. No CUDA Graph replay, clock locking or cooldown. FROST exact: dt_max=3e38, no "
        "checkpoint. Warpdrive labels give the three P=64/N=128 backward precision flags "
        "(bwd_range_safe, bwd_fp32_partials, bwd_direct_gate_grad; 1 = True)."
    )
    if args.full_step:
        results["contract"] += " Full step directly measures a fresh forward and its backward."
    write_results(args.out, results)
    print(results["contract"], flush=True)
    for shape_id in args.shapes:
        shape = SHAPES[shape_id]
        p, n = shape[-2:]
        names = ["fused"]
        if (p, n) == (64, 128):
            names.extend(f"warpdrive-{bits}" for bits in args.bwd_precision)
        if args.frost and p == 64:
            names.append("frost_exact")
        for dtype_name in args.dtypes:
            key = f"{dtype_name}|P{p}N{n}"
            if key not in results["parity"]:
                results["parity"][key] = parity(names, DTYPES[dtype_name], p, n)
            print(f"Warming {shape} {dtype_name} {names} ...", flush=True)
            inputs, cu, dy = build(shape, DTYPES[dtype_name])
            steps = {name: passes(name, inputs, cu, dy) for name in names}
            for step in steps.values():
                for _ in range(3):
                    step.forward()
                    step.backward()
                    if args.full_step:
                        step.step()
            torch.cuda.synchronize()
            case = {
                "shape": shape,
                "dtype": dtype_name,
                "rounds": [],
                "gpu_snapshots": [gpu_snapshot()],
            }
            for i in range(args.rounds):
                start = i % len(names)
                row = {}
                for name in names[start:] + names[:start]:
                    fwd, bwd = ROUTES[name]
                    row[name] = {
                        "fwd": measure(steps[name].forward, args.profile_iters, fwd),
                        "bwd": measure(steps[name].backward, args.profile_iters, bwd),
                    }
                    if args.full_step:
                        row[name]["step"] = measure(steps[name].step, args.profile_iters, bwd)
                case["rounds"].append(row)
                case["gpu_snapshots"].append(gpu_snapshot())
                print(
                    f"Round {i + 1}/{args.rounds} bwd device µs: "
                    + " ".join(f"{k}={v['bwd']['device_sum_us']:.0f}" for k, v in row.items()),
                    flush=True,
                )
            results["cases"].append(case)
            write_results(args.out, results)


if __name__ == "__main__":
    main()
