"""``wdcheck`` on the compiled ``gdn_recompute``: it accepts four channels and refuses broken copies of the kernel.

CPU only. The kernel is a real one of the package, and there is no Lean about it.
"""

import json
import re
from importlib import import_module

import pytest

pytest.importorskip("cutlass.cute")

from kernel_ptx import compile_ptx
from test_formal_cert import KERNELS
from test_formal_tier2 import LANE_ZERO, PARTS, before, cut, past, pytestmark, refuses, swap, wdcheck

from attn_gym.warpdrive import tier2_export

__all__ = ["pytestmark"]


@pytest.fixture(scope="module")
def recompute(tmp_path_factory):
    """The PTX, and ``cert(*channels)``: the path of a certificate for these channels."""
    module, cls, build, args, kwargs = KERNELS["gdn_recompute"]
    module = import_module(module)
    op = getattr(module, cls)(*args, **kwargs)
    tmp = tmp_path_factory.mktemp("gdn_recompute")
    ptx = compile_ptx(tmp, getattr(module, build), op)

    def cert(*channels, steady_loads=True):
        data = tier2_export.export(op, steady_loads=steady_loads)
        if channels:
            data["channels"] = [chan for chan in data["channels"] if chan["name"] in channels]
        path = tmp / f"{'-'.join(channels)}.{steady_loads}.json"
        path.write_text(json.dumps(data))
        return path

    return ptx, cert


def test_gdn_recompute(recompute, tmp_path):
    ptx, cert = recompute
    result = wdcheck(tmp_path, ptx, cert())
    assert result.returncode == 0, result.stdout + result.stderr
    tensor_core = "assumes asyncRelay, mmaReuse, freshParity, uniformWait, steadyLoads\n"
    threads = "assumes freshParity, uniformWait, steadyLoads\n"
    for channel, assumes in {"k": tensor_core, "tinv": tensor_core, "v": threads, "gate": threads}.items():
        assert f"{channel}: verified\n  {assumes}" in result.stdout
    for channel in ("sched", "ckpt"):
        assert f"{channel}: uncovered\n  its producer side signals through Warps" in result.stdout
    assert "different instructions (layout limit or possible race)" in result.stdout
    assert "4 verified, 0 refused, 2 uncovered" in result.stdout


def test_verdict_must_cover_storage(recompute, tmp_path):
    """Without its buffer the channel would verify, and the verdict would be about its mbarriers only."""
    ptx, cert = recompute
    data = json.loads(cert("gate").read_text())
    data["channels"][0]["bufs"] = []
    path = tmp_path / "cert.json"
    path.write_text(json.dumps(data))
    result = wdcheck(tmp_path, ptx, path)
    assert result.returncode == 1, result.stdout + result.stderr
    assert "gate: refused\n  the certificate names no storage for this channel" in result.stdout


def test_steady_loads_are_asked_for(recompute, tmp_path):
    """A guard on a value from global memory keeps the warp together only if every lane reads the same one."""
    ptx, cert = recompute
    result = wdcheck(tmp_path, ptx, cert("k", steady_loads=False))
    refuses(result, ptx, "k", "bra", "cannot show that the warp's lanes go the same way here")


# The compute lanes' reads of one V stage, and the gate lanes' stores of one stage.
READ_V = r"\tldmatrix\.sync\.aligned\.\S+ \{[^}]*\}, \[%r\d+\];\n"
V_RETURN = r"\tfence\.proxy\.async\.shared::cta;\n(?=\ttcgen05\.fence::before_thread_sync;\n\tmbarrier\.arrive\.shared\.b64 %rd\d+, \[%r\d+\+112\])"
GATE_STORES = r"(\tst\.shared\.b32 \t\[%r\d+\+(?:304|560|432|688)\], %r\d+;\n)"


def first_read(head: str, tail: str = ""):
    """Put ``head`` and ``tail`` around the first read of a V stage."""

    def edit(ptx: str) -> str:
        m = re.search(READ_V, ptx)
        assert m
        return ptx[: m.start()] + "{\n" + head + m[0].lstrip() + tail + "}\n" + ptx[m.end() :]

    return edit


def gate_store(old: str, new: str):
    """Edit the address of the gate store at ``old``."""

    def edit(ptx: str) -> str:
        ptx, count = re.subn(rf"(\tst\.shared\.b32 \t)\[(%r\d+)\+{old}\]", rf"\g<1>[{new}]", ptx)
        assert count == 1
        return ptx

    return edit


def k_copy(ptx: str) -> str:
    """Move the second copy of the first K fill down by half its size, so a part of the stage never fills."""
    m = re.search(r"\tcp\.async\.bulk\.tensor\S+ \[%r\d+\+(8192)\]", ptx)
    return ptx[: m.start(1)] + "4096" + ptx[m.end(1) :]


def k_bytes(ptx: str) -> str:
    """Expect half of the first K fill."""
    m = re.search(r"\tmov\.b32 \t%r\d+, (16384);\n\tmbarrier\.arrive\.expect_tx", ptx)
    return ptx[: m.start(1)] + "8192" + ptx[m.end(1) :]


def mma_fences(ptx: str) -> str:
    """Drop the last two fences ahead of the first MMA: one follows K's wait and one a later wait, and either will do."""
    head, tail = ptx[: (at := ptx.index("tcgen05.mma"))], ptx[at:]
    return "".join(head.rsplit("\ttcgen05.fence::after_thread_sync;\n", 2)) + tail


V_WAIT = r"mbarrier\.try_wait\S+ P1, \[%r874\], %r1969, 10000000; "
MUTANTS = {
    "proxy_fence": (cut(rf"({V_RETURN})"), "v", "+112]", "an access or a completion it owes is missing"),
    "read_past_release": (
        *(past(r"ldmatrix\.", r"mbarrier\.arrive\.shared\.b64 %rd\d+, \[%r\d+\+112\]"), "v", "ldmatrix"),
        "loads the channel's stage without holding it",
    ),
    "full_wait": (cut(rf"(\t{V_WAIT}\n)"), "v", "ldmatrix", "loads the channel's stage without holding it"),
    "empty_arrive": (
        *(cut(r"(\tmbarrier\.arrive\.shared\.b64 %rd\d+, \[%r\d+\+112\], %r\d+;\n)"), "v", "try_wait"),
        "waits again while it holds a stage",
    ),
    "phase_flip": (
        swap("xor.b32 \t%r2011, %r1969, %r885;", "mov.b32 \t%r2011, %r1969;"),
        "v",
        "try_wait",
        "its next stage needs parity",
    ),
    "guarded_read": (first_read(LANE_ZERO + "@!zero "), "v", "ldmatrix", "guarded ldmatrix.sync.aligned"),
    "divergent_read": (first_read(LANE_ZERO + "@zero bra SKIP;\n", "SKIP:\n"), "v", "@zero bra", PARTS),
    "misaligned_read": (first_read("add.s32 %r875, %r875, 8;\n"), "v", "ldmatrix", "is not aligned to 16 bytes"),
    "read_of_next_stage": (first_read("add.s32 %r875, %r875, 16384;\n"), "v", "ldmatrix", "outside held stage"),
    "expected_bytes": (k_bytes, "k", "expect_tx", "expects 8192 bytes, but its copies bring 16384"),
    "copy_offset": (k_copy, "k", "try_wait", "waits again while it holds a stage"),
    "mma_after_fence": (mma_fences, "k", "tcgen05.mma", "no tcgen05.fence::after_thread_sync"),
    "gate_stores_past_release": (
        *(past(r"st\.shared\.b32 \t\[%r\d+\+688\]", r"mbarrier\.arrive\.shared"), "gate", "+688]"),
        "store at offset 688 is outside held stage 1",
    ),
    "gate_full_arrive": (
        *(cut(r"(\tmbarrier\.arrive\.shared\.b64 %rd\d+, \[%r\d+\+160\], %r\d+;\n)"), "gate", "try_wait"),
        "waits with parity 1 on an mbarrier that has completed no phase",
    ),
    "gate_outside_stage": (gate_store("688", r"\2+816"), "gate", "+816]", "outside held stage"),
    "gate_lanes_overlap": (
        gate_store("560", r"%r1952+560"),
        "gate",
        "%r1952+560]",
        "another lane also stores the bytes",
    ),
    "gate_misaligned": (gate_store("560", r"\2+562"), "gate", "+562]", "is not aligned to 4 bytes"),
    "one_line_block": (
        *(before(r"ldmatrix\.", "{ .reg .b32 x; mov.b32 x, 0; st.shared.b32 [%r1+2048], x; }"), "k", "st.shared.b32"),
        "generic store into the channel's stages",
    ),
}


@pytest.mark.parametrize("mutant", MUTANTS)
def test_broken_gdn_recompute(recompute, tmp_path, mutant):
    edit, channel, site, why = MUTANTS[mutant]
    ptx, cert = recompute
    ptx = edit(ptx)
    refuses(wdcheck(tmp_path, ptx, cert(channel)), ptx, channel, site, why)
