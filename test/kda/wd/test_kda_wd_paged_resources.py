"""Register and local-memory budgets of paged KDA prefill, walk and summary kernels."""

import re
import shutil
import subprocess
from functools import partial

import pytest

pytest.importorskip("cutlass.cute")
from cutlass import BFloat16, Float16, Float32, Int32

from attn_gym._backends.arch import runs_sm100_kernels
from attn_gym.linear._delta_rule.warpdrive import kda_summary
from attn_gym.linear._delta_rule.warpdrive.bundles import kda_chain_forward, kda_warmup_forward
from attn_gym.linear._delta_rule.warpdrive.kda_common import InputPrep, operand_dtypes
from attn_gym.warpdrive.cache import compile_tvm_ffi
from attn_gym.warpdrive.cache.tvm_ffi import _export_object
from attn_gym.warpdrive.compat import cutedsl_version_matches
from attn_gym.warpdrive.kernel import REGS_PER_SM, WARP_SIZE


@pytest.fixture(params=[0, 3, 7], ids=["sm100", "sm103", "sm107"])
def minor(request) -> int:
    if not shutil.which("cuobjdump") or not runs_sm100_kernels((10, request.param)):
        pytest.skip("requires cuobjdump and a CuTeDSL supporting this target")
    return request.param


def _resources(compiled, tmp_path) -> str:
    """Read the emitted cubin, not a separate ptxas build with different compiler options."""
    cubin = tmp_path / "kernel.cubin"
    data = _export_object(compiled)
    cubin.write_bytes(data[data.index(b"\x7fELF", 4) :])  # The first ELF is the host object.
    return subprocess.check_output(["cuobjdump", "--dump-resource-usage", cubin], text=True)


def _check(report: str, prefix: str, warps: int, max_bytes: int) -> None:
    match = re.search(rf"Function {prefix}_.*\n\s+REG:(\d+) STACK:(\d+) SHARED:\d+ LOCAL:(\d+)", report)
    assert match, report
    regs, stack, local = map(int, match.groups())
    assert regs * warps * WARP_SIZE <= REGS_PER_SM, report
    # Ratchet the frames measured with CuTeDSL 4.8.1; older toolchains allocate differently.
    if cutedsl_version_matches(">=4.8.1") or (prefix == "wd_kda_summary" and not max_bytes):
        assert stack + local <= max_bytes, report


@pytest.mark.parametrize(
    "route,mode,blackwell_bytes,rubin_bytes",
    [
        ("uncut", "tf32+bf16", 40, 24),
        ("uncut", "tf32", 16, 16),
        ("chain", "tf32+bf16", 40, 32),
        ("chain", "tf32+fp16", 32, 24),
        ("chain", "bf16", 40, 56),
        ("checkpoint", "tf32+bf16", 0, 56),
    ],
)
def test_paged_kda_resources(monkeypatch, tmp_path, minor, route, mode, blackwell_bytes, rubin_bytes):
    chain = route != "uncut"
    checkpoint = route == "checkpoint"
    bundle = kda_chain_forward if chain else kda_warmup_forward
    monkeypatch.setattr(bundle, "compile_tvm_ffi", partial(compile_tvm_ffi, gpu_arch=f"sm_10{minor}a"))
    # Cover raw BF16 and prepared FP16 inputs, and the wide ABI for a checkpointed FP32 pool.
    raw = mode != "tf32+fp16"
    dtypes = (BFloat16, BFloat16, BFloat16, Int32) if raw else (Float16, Float32, Float32, Int32)
    pool = Float32 if checkpoint else BFloat16
    kwargs = {
        "precision": operand_dtypes("bf16" if raw else "fp16", mode),
        "paged_state": 2,
        "input_prep": InputPrep(raw, raw, raw),
        "use_int64_offsets": checkpoint,
        "checkpoint_dtype": BFloat16 if checkpoint else None,
    }
    if chain:
        compiled = kda_chain_forward._compile_chain_forward.__wrapped__(
            *dtypes, Float32, pool, pool, 128, 128, 16, 152, **kwargs
        )
    else:
        compiled = kda_warmup_forward._compile_warmup_forward.__wrapped__(
            None, 152, *dtypes, pool, pool, 128, 128, 1, False, **kwargs
        )
    report = _resources(compiled, tmp_path)
    _check(report, "wd_kda_prefill", 16, rubin_bytes if minor == 7 else blackwell_bytes)
    if chain:
        _check(report, "wd_state_chain", 4, 0)


@pytest.mark.parametrize(
    "io,mode,transition_only",
    [
        ("bf16", "tf32+bf16", False),
        ("bf16", "bf16", False),
        ("fp16", "tf32+fp16", False),
        ("bf16", "tf32+bf16", True),
        ("bf16", "tf32", False),
    ],
)
def test_kda_summary_resources(monkeypatch, tmp_path, minor, io, mode, transition_only):
    monkeypatch.setattr(kda_summary, "compile_tvm_ffi", partial(compile_tvm_ffi, gpu_arch=f"sm_10{minor}a"))
    fused = not transition_only and mode != "tf32"
    op = kda_summary.KdaSummary(
        io,
        io,
        128,
        128,
        148,
        precision=operand_dtypes(io, mode),
        beta_dtype=io,
        input_prep=InputPrep(beta_sigmoid=fused, qk_l2norm=fused),
        transition_only=transition_only,
    )
    compiled = kda_summary.compile_kda_summary.__wrapped__(op)
    # Only the TF32 solve keeps 32-bit Y tiles and needs a local frame.
    max_bytes = (8 if minor == 7 else 48) if mode == "tf32" else 0
    _check(_resources(compiled, tmp_path), "wd_kda_summary", 16, max_bytes)
