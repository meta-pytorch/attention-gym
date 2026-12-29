"""CPU-only controls for joined rings and non-bulk copy publication on real PTX."""

import json
import re
from copy import deepcopy

import pytest

pytest.importorskip("cutlass.cute")

from kernel_ptx import dumped_ptx
from test_formal_cert import CopyStage, trace_model, traced
from test_formal_tier2 import drop, pytestmark, refuses, swap, wdcheck

from attn_gym.warpdrive import tier2_export
from attn_gym.warpdrive.ptx_check import capture_ptx

__all__ = ["pytestmark"]


@pytest.fixture(scope="module")
def build(tmp_path_factory):
    """Compile once; keep the whole PTX and only the requested channel's claim."""
    compiled = {}

    def one(name, *channels):
        if name not in compiled:
            tmp = tmp_path_factory.mktemp(name)
            with capture_ptx(tmp):
                if name == "copy":
                    op = CopyStage("copy")
                    trace_model(op)
                else:
                    op = traced(name)
            compiled[name] = dumped_ptx(tmp), tier2_export.export(op, steady_loads=True), tmp
        ptx, data, tmp = compiled[name]
        claims = [c for c in data["channels"] if c["name"] in channels]
        assert len(claims) == len(channels)
        cert = tmp / f"{'-'.join(channels)}.json"
        cert.write_text(json.dumps(data | {"channels": claims, "uncovered": []}))
        return ptx, cert

    return one


def test_joined_credit(build, tmp_path):
    """128 Threads readers and the elected UMMA consumer contribute to the *same* EMPTY."""
    ptx, cert = build("gdn_bprop_summary", "dout")
    result = wdcheck(tmp_path, ptx, cert)
    assert result.returncode == 0 and "dout: verified" in result.stdout, result.stdout + result.stderr
    assert "EMPTY ones at 112, 120" in result.stdout


@pytest.mark.parametrize("count", [128, 130])
def test_joined_count(build, tmp_path, count):
    ptx, cert = build("gdn_bprop_summary", "dout")
    ptx = swap("%r198, 129;", f"%r198, {count};")(ptx)
    refuses(wdcheck(tmp_path, ptx, cert), ptx, "dout", "mbarrier.init", f"counts {count} arrivals, but 129 lanes")


def test_missing_role_release(build, tmp_path):
    ptx, cert = build("gdn_bprop_summary", "dout")
    ptx = drop("mbarrier.arrive.shared.b64 %rd26, [%r66+112], %r277;")(ptx)
    refuses(wdcheck(tmp_path, ptx, cert), ptx, "dout", "try_wait", "waits again while it holds a stage")


def test_consumer_writes_over_other_role(build, tmp_path):
    """The thread role may not overwrite a stage that the UMMA role also reads."""
    ptx, cert = build("gdn_bprop_summary", "dout")
    ptx = swap("mov.b32 \t%r277, 1;", "st.shared.b32 [%r1+100352], 0;\nmov.b32 %r277, 1;")(ptx)
    refuses(wdcheck(tmp_path, ptx, cert), ptx, "dout", "st.shared", "generic store into the channel")


def test_kda(build, tmp_path):
    # kk has two Warps roles and an UMMA role on EMPTY. The B operand of one MMA has short rows.
    names = {"kk", "qk", "tinv", "beta", "dscale", "a"}
    ptx, cert = build("kda_bprop_summary", *sorted(names))
    result = wdcheck(tmp_path, ptx, cert)
    assert result.returncode == 0, result.stdout + result.stderr
    assert set(re.findall(r"^(\S+): verified$", result.stdout, re.MULTILINE)) == names
    assert "with 128- and 32-byte swizzle respectively" in result.stdout


def test_kda_wrong_stage(build, tmp_path):
    ptx, cert = build("kda_bprop_summary", "tinv")
    ptx = swap("%r1231, %r1, %r1230;", "%r1231, %r1, 0;")(ptx)
    refuses(wdcheck(tmp_path, ptx, cert), ptx, "tinv", "tcgen05.mma", "outside held stage 1")


def test_tinv(build, tmp_path):
    ptx, cert = build("gdn_tinv", "gate")
    assert ".extern .func __assertfail" in ptx and ptx.count(".visible .entry") == 2
    result = wdcheck(tmp_path, ptx, cert)
    assert result.returncode == 0, result.stdout + result.stderr
    assert "selected .entry wd_gdn_tinv" in result.stdout and "gate: verified" in result.stdout
    for stage in range(8):
        assert (
            f"FULL mbarriers at SMEM offsets {128 + 8 * stage} and the EMPTY ones at {192 + 8 * stage}" in result.stdout
        )


def test_tinv_bad_stage(build, tmp_path):
    ptx, cert = build("gdn_tinv", "gate")
    ptx = swap("%r166, 128;", "%r166, 127;")(ptx)
    refuses(wdcheck(tmp_path, ptx, cert), ptx, "gate", "mbarrier.init", "counts 127 arrivals, but 128 lanes")


def test_prefill_export(build, tmp_path):
    """The compiler allocates raw SMEM ahead of the ring. The MMA footprint is still a blocker."""
    ptx, cert = build("gdn_prefill", "beta")
    parts = json.loads(cert.read_text())["channels"][0]["parts"]
    assert [part["full"] for part in parts] == [147632, 147640, 147648]
    assert all(part["producer"][0]["mech"] == "cpasync" for part in parts)
    assert "cp.async.mbarrier.arrive.noinc.shared.b64" in ptx
    refuses(wdcheck(tmp_path, ptx, cert), ptx, "beta", "tcgen05.mma", "MMA operand leaves the SMEM window")


def test_prefill_generic_store(build, tmp_path):
    """The real beta producer cannot publish an ordinary store via its async arrival."""
    ptx, cert = build("gdn_prefill", "beta")
    copy = "cp.async.ca.shared.global [%r5653+149504], [%rd317], 4, %r5654;"
    ptx = swap(copy, "st.shared.b32 [%r5653+149504], %r5654;")(ptx)
    refuses(wdcheck(tmp_path, ptx, cert), ptx, "beta", "st.shared", "generic store into the channel")


COPY = "cp.async.ca.shared.global [%r12], [%rd1], 4;"
ARRIVE = "cp.async.mbarrier.arrive.noinc.shared.b64 \t[%r16];"


@pytest.mark.parametrize("size", ["", ", 0", ", 3", ", %r17"])
def test_cp_async(build, tmp_path, size):
    ptx, cert = build("copy", "ring")
    if size:
        ptx = swap(COPY, "selp.b32 %r17, 4, 0, %p3;\n" + COPY[:-1] + size + ";")(ptx)
    result = wdcheck(tmp_path, ptx, cert)
    assert result.returncode == 0, result.stdout + result.stderr
    assert "ring: verified\n  assumes freshParity, uniformWait\n" in result.stdout


@pytest.mark.parametrize(
    "edit, site, why",
    [
        (drop(ARRIVE), "ret;", "returns without cp.async.mbarrier.arrive.noinc"),
        (
            swap(ARRIVE, "mbarrier.arrive.shared.b64 %rd2, [%r16], 1;"),
            "mbarrier.arrive",
            "signals by no mbarrier.arrive",
        ),
        (swap(COPY, COPY + "\nst.shared.b32 [%r12], 42;"), "st.shared", "generic store into the channel"),
        (swap(COPY, COPY + "\n" + COPY), "cp.async.ca", "overlapping cp.async"),
        (swap(COPY, COPY.replace("%r12", "%r12+128")), "cp.async.ca", "outside held stage"),
        (swap(COPY, COPY.replace("%r12", "%r12+2")), "cp.async.ca", "is not aligned to 4 bytes"),
        (swap(COPY, "mov.b32 %r17, 5;\n" + COPY[:-1] + ", %r17;"), "cp.async.ca", "source size 5 exceeds 4"),
        (swap(ARRIVE, ARRIVE.replace("%r16", "%r16+8")), "cp.async.mbarrier", "signals the mbarrier at 8"),
    ],
)
def test_broken_cp_async(build, tmp_path, edit, site, why):
    ptx, cert = build("copy", "ring")
    ptx = edit(ptx)
    refuses(wdcheck(tmp_path, ptx, cert), ptx, "ring", site, why)


@pytest.mark.parametrize("overlap", [False, True])
def test_two_producers(build, tmp_path, overlap):
    """Two distinct producer roles write the lower and upper halves of the same stage."""
    ptx, cert = build("copy", "ring")
    # Split the producer warp into two roles. No warp-level synchronization or election here.
    data = json.loads(cert.read_text())
    chan = data["channels"][0]
    view = chan["view"]
    for seats in (chan["producer"], view["chan"]["producers"]):
        seats.append(seats[0] | {"role": 2})
    chan["producer"][0]["lanes"] = chan["producer"][1]["lanes"] = 16
    chan["producer"][1]["first"] = 16
    view["roles"][0]["lanes"] = 16
    view["roles"].append(deepcopy(view["roles"][0]))
    path = tmp_path / "split.json"
    path.write_text(json.dumps(data))
    if overlap:
        ptx = swap(COPY, "and.b32 %r13, %r13, 15;\nmad.lo.u32 %r12, %r13, 4, %r16;\nadd.u32 %r12, %r12, 32;\n" + COPY)(
            ptx
        )
        refuses(wdcheck(tmp_path, ptx, path), ptx, "ring", "cp.async.ca", "another lane also stores")
    else:
        result = wdcheck(tmp_path, ptx, path)
        assert result.returncode == 0 and "ring: verified" in result.stdout, result.stdout + result.stderr
