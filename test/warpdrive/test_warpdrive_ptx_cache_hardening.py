"""Regression tests for PTX checker .acq_rel signals, globaltimer trace saturation, and
non-sys.modules jit_cache source fingerprinting."""

import importlib.util
from pathlib import Path
from types import SimpleNamespace

import pytest
import torch

from attn_gym.warpdrive.cache import _key as cute_key
from attn_gym.warpdrive.ptx_check import check_tcgen05_sync


def _ptx_module(body: str) -> str:
    return (
        ".version 9.0\n"
        ".target sm_100a\n"
        ".address_size 64\n"
        ".visible .entry test_kernel() {\n"
        "    .reg .b32 %r<8>;\n"
        "    .reg .b64 %rd<4>;\n"
        f"{body}\n"
        "    ret;\n"
        "}\n"
    )


@pytest.mark.parametrize(
    "signal_op",
    [
        "atom.acq_rel.gpu.global.add.u32 %r0, [%rd0], %r1;",
        "atom.global.acq_rel.gpu.add.u32 %r0, [%rd0], %r1;",
        "red.acq_rel.gpu.global.add.u32 [%rd0], %r1;",
        "atom.release.gpu.global.add.u32 %r0, [%rd0], %r1;",
    ],
)
def test_ptx_check_flags_acq_rel_and_release_signals_after_tcgen05_ld(signal_op):
    """Release and acquire-release atomics/reductions after tcgen05.ld require
    tcgen05.fence::before_thread_sync."""
    missing = _ptx_module(
        "    tcgen05.ld.sync.aligned.32x32b.x1.b32 {%r2}, [%r3];\n"
        "    tcgen05.wait::ld.sync.aligned;\n"
        f"    {signal_op}\n"
    )
    findings = check_tcgen05_sync(missing)
    assert [f.rule for f in findings] == ["before"]

    fenced = _ptx_module(
        "    tcgen05.ld.sync.aligned.32x32b.x1.b32 {%r2}, [%r3];\n"
        "    tcgen05.wait::ld.sync.aligned;\n"
        "    tcgen05.fence::before_thread_sync;\n"
        f"    {signal_op}\n"
    )
    assert check_tcgen05_sync(fenced) == []


def _load_unregistered_module(name: str, path: Path):
    spec = importlib.util.spec_from_file_location(name, path)
    assert spec is not None and spec.loader is not None
    module = importlib.util.module_from_spec(spec)
    # Intentionally NOT inserted into sys.modules (the snapshot A/B pattern).
    spec.loader.exec_module(module)
    return module


def test_source_fingerprint_and_kernel_key_reject_unregistered_modules(tmp_path):
    """Unregistered importlib modules fail fast with TypeError instead of risking silent cache
    collisions."""
    pytest.importorskip("cutlass")
    mod_py = tmp_path / "snap.py"
    mod_py.write_text(
        "from cutlass import cute\n"
        "from attn_gym.warpdrive import WarpSpecialized, role\n"
        "class SnapKernel(WarpSpecialized):\n"
        "    def __init__(self):\n"
        "        self.val = 1\n"
        "    @role(warps=0, raw=True)\n"
        "    @cute.jit\n"
        "    def worker(self):\n"
        "        return 1\n"
        "def compile_snap(op):\n"
        "    return op.val\n"
    )
    mod = _load_unregistered_module("wd_unregistered_snap", mod_py)
    cute_key.source_fingerprint.cache_clear()
    cute_key.module_source_digest.cache_clear()

    with pytest.raises(TypeError, match="sys.modules"):
        cute_key.source_fingerprint(mod.compile_snap)
    with pytest.raises(TypeError, match="sys.modules"):
        mod.SnapKernel().__cute_cache_key__()
    # Built-in / C-extension modules registered in sys.modules still return None cleanly.
    assert cute_key.module_source_digest("builtins") is None


def test_source_fingerprint_rejects_exec_functions_without_file():
    """exec()-defined functions without a source file fail fast with TypeError."""
    pytest.importorskip("cutlass")
    ns: dict = {"__name__": "wd_exec_only_mod"}
    exec("def f(x):\n    return x + 1\n", ns)  # noqa: S102

    cute_key.source_fingerprint.cache_clear()
    with pytest.raises(TypeError, match="sys.modules"):
        cute_key.source_fingerprint(ns["f"])


def test_globaltimer_trace_saturates_excess_events_and_records_safely(requires_blackwell, tmp_path):
    """GlobaltimerRanges saturates its event counter at capacity and records valid events."""
    cutlass = pytest.importorskip("cutlass")
    from cutlass import cute

    from attn_gym.warpdrive import Local, WarpSpecialized, role
    from attn_gym.warpdrive.cache import compile_tvm_ffi, make_fake_compact_tensor
    from attn_gym.warpdrive.profiler import profile_session
    from attn_gym.warpdrive.ptx_check import capture_ptx
    from test.warpdrive.kernel_ptx import dumped_ptx

    class _OverfillTraceKernel(WarpSpecialized):
        def __init__(self):
            self.trace_protocol = True
            self.trace_backend = "globaltimer"
            self.trace_events_per_role = 2

        @role(warps=0, raw=True)
        @cute.jit
        def worker(self, ctx, me: Local):
            for i in cutlass.range(5, unroll=1):
                with self.trace_region("step", payload=i):
                    if me.tid == 0:
                        ctx.out[0] = ctx.out[0] + cutlass.Int32(1)

        @cute.kernel
        def kernel(self, out, trace_buf):
            self.begin_roles()
            self.run_roles(SimpleNamespace(out=out), entry_sync=False, trace_buffer=trace_buf)

        @cute.jit
        def __call__(self, out: cute.Tensor, trace_buf: cute.Tensor, stream):
            self.kernel(out, trace_buf).launch(grid=(1, 1, 1), block=(self.num_threads, 1, 1), stream=stream)

    op = _OverfillTraceKernel()
    fake_out = make_fake_compact_tensor(cutlass.Int32, (1,), assumed_align=4)
    fake_buf = make_fake_compact_tensor(cutlass.Int64, (cute.sym_int(),), assumed_align=8)
    with capture_ptx(tmp_path):
        compiled = compile_tvm_ffi(op, fake_out, fake_buf, name="wd_trace_saturate")
    ptx = dumped_ptx(tmp_path)
    # The saturation select clamps the slot counter rather than incrementing unboundedly.
    assert "selp.b32" in ptx or "min.s32" in ptx

    out = torch.zeros(1, dtype=torch.int32, device="cuda")
    # 1 CTA, 1 role, 2 events/role -> slice_size = 1 + 4 * 2 = 9 int64 words; add sentinel tail.
    guarded = torch.full((16,), -7, dtype=torch.int64, device="cuda")
    guarded[:9].zero_()
    compiled(out, guarded[:9])
    assert out.item() == 5
    # Only the 2 slots inside guarded[:9] were written; the sentinel tail is untouched.
    assert (guarded[9:] == -7).all()
    # Read back the recorded ranges and confirm exactly the first 2 payloads landed.
    with profile_session(2, (1, "CTA"), op._ws_results.trace_tags, device="cuda") as session:
        session.prof.tensor.copy_(guarded[:9])
    step_ranges = [r for r in session.ranges if r.name == "step"]
    assert [r.payload for r in step_ranges] == [0, 1]
    assert all(r.end_ns >= r.start_ns > 0 for r in step_ranges)
