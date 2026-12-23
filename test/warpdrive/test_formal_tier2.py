"""``wdcheck`` on real PTX: it accepts three compiled kernels and refuses broken copies of them.

CPU only. Each certificate comes from a fresh compile; no kernel has Lean of its own.
"""

import json
import re
import shutil
import subprocess
from collections.abc import Callable

import pytest

pytest.importorskip("cutlass.cute")

from kernel_ptx import compile_ptx
from test_warpdrive_hardening import SingleCta, compile_tma_toy, make_tma_toy

from attn_gym.warpdrive import certify, tier2_export
from attn_gym.warpdrive.examples.gemm import Gemm, compile_gemm
from formal.warpdrive.experiments.second import InteriorSample, compile_interior_sample

pytestmark = pytest.mark.skipif(
    not tier2_export.WDCHECK.is_file(), reason="requires `lake build wdcheck` in formal/warpdrive"
)

FIXTURES = certify.PACKAGE / "fixtures"
KERNELS = {
    "second": (lambda: InteriorSample(), compile_interior_sample),
    "first": (lambda: make_tma_toy(SingleCta(), wait="reuse"), compile_tma_toy),
    "gemm": (Gemm, compile_gemm),
}
FENCE = "\tfence.proxy.async.shared::cta;\n"


@pytest.fixture(scope="module")
def kernel(tmp_path_factory):
    """``kernel(name)``: the PTX to check and the path of its certificate."""
    built = {}

    def build(name):
        if name not in built:
            make, compile_ = KERNELS[name]
            tmp = tmp_path_factory.mktemp(name)
            op = make()
            ptx = compile_ptx(tmp, compile_, op)
            cert = tmp / "cert.json"
            cert.write_text(json.dumps(tier2_export.export(op)))
            built[name] = ptx if name == "gemm" else (FIXTURES / f"reuse-{name}.ptx").read_text(), cert
        return built[name]

    return build


def wdcheck(tmp_path, ptx: str, cert) -> subprocess.CompletedProcess:
    path = tmp_path / "kernel.ptx"
    path.write_text(ptx)
    return subprocess.run([tier2_export.WDCHECK, path, cert], text=True, capture_output=True, timeout=60, check=False)


def refuses(result, ptx: str, channel: str, site: str, why: str):
    """The channel is refused at a line of the module that holds ``site``."""
    assert result.returncode == 1, result.stdout + result.stderr
    found = re.search(rf"^{channel}: refused\n  line (\d+): (.*)\n  lane \d+: (.*)$", result.stdout, re.MULTILINE)
    assert found, result.stdout
    line = ptx.split("\n")[int(found[1]) - 1]
    assert site in line and "".join(found[2].split()) in "".join(line.split())
    assert why in found[3]


def drop(text: str) -> Callable[[str], str]:
    return swap(text, "")


def swap(old: str, new: str) -> Callable[[str], str]:
    def edit(ptx: str) -> str:
        assert ptx.count(old) == 1, (old, ptx.count(old))
        return ptx.replace(old, new)

    return edit


def cut(pattern: str, *, last: bool = False) -> Callable[[str], str]:
    """Drop the first (or last) match's group 1."""

    def edit(ptx: str) -> str:
        found = list(re.finditer(pattern, ptx))
        assert found, pattern
        m = found[-1 if last else 0]
        return ptx[: m.start(1)] + ptx[m.end(1) :]

    return edit


def past(access: str, signal: str) -> Callable[[str], str]:
    """Move the last ``access`` behind the first ``signal`` after it."""

    def edit(ptx: str) -> str:
        a = list(re.finditer(rf"\t{access}.*;\n", ptx))[-1]
        s = re.compile(rf"\t{signal}.*;\n").search(ptx, a.end())
        assert s
        return ptx[: a.start()] + ptx[a.end() : s.end()] + a[0] + ptx[s.end() :]

    return edit


def before(pattern: str, *lines: str) -> Callable[[str], str]:
    """Put PTX statements in front of the first line that starts with ``pattern``."""

    def edit(ptx: str) -> str:
        m = re.search(rf"^\t{pattern}", ptx, re.MULTILINE)
        assert m, pattern
        return ptx[: m.start()] + "".join(f"\t{line}\n" for line in lines) + ptx[m.start() :]

    return edit


def around_load(head: str, tail: str = "") -> Callable[[str], str]:
    """Wrap the first ``tcgen05.ld`` in a block with registers and labels of its own."""

    def edit(ptx: str) -> str:
        m = re.search(r"\t(tcgen05\.ld\.sync\.aligned\..*;\n)", ptx)
        assert m
        return ptx[: m.start()] + "{\n" + head + m[1] + tail + "}\n" + ptx[m.end() :]

    return edit


LANE_ZERO = ".reg .b32 lane;\n.reg .pred zero;\nmov.u32 lane, %laneid;\nsetp.eq.b32 zero, lane, 0;\n"
# Every lane loads once: lane 0 in the first iteration, the others in the second.
TAKE_TURNS = """.reg .b32 lane, mine, i;
.reg .pred p;
mov.u32 lane, %laneid;
setp.ne.b32 p, lane, 0;
selp.b32 mine, 1, 0, p;
mov.b32 i, 0;
AGAIN:
setp.ne.b32 p, mine, i;
@p bra SKIP;
"""
NEXT_TURN = """SKIP:
add.s32 i, i, 1;
setp.lt.u32 p, i, 2;
@p bra AGAIN;
"""


def test_reuse_kernels(kernel, tmp_path):
    for name, channel in (("second", "tiles"), ("first", "ld")):
        result = wdcheck(tmp_path, *kernel(name))
        assert result.returncode == 0, result.stdout + result.stderr
        assert f"{channel}: verified\n  assumes nothing beyond the PTX fragment\n" in result.stdout
        assert "1 verified, 0 refused, 0 uncovered" in result.stdout


def test_read_after_release(kernel, tmp_path):
    ptx = (FIXTURES / "reuse-after-release.ptx").read_text()
    result = wdcheck(tmp_path, ptx, kernel("second")[1])
    refuses(result, ptx, "tiles", "ld.shared.b16", "loads the channel's stage without holding it")


REUSE = {
    "proxy_fence": (drop(FENCE), "mbarrier.arrive.shared", "a completion it owes is missing"),
    "first_lap_guard": (
        *(cut(r"(\t@%p\d+ bra .*\n)\tadd\.s32 .*, 16;\n"), "try_wait"),
        "waits with parity 1 on an mbarrier that has completed no phase",
    ),
    "phase_flip": (cut(r"(\txor\.b32 .*\n)", last=True), "try_wait", "its next stage needs parity 1"),
    "empty_arrive": (cut(r"(\tmbarrier\.arrive\.shared\.b64 .*\n)"), "try_wait", "waits again while it holds a stage"),
    "init_in_stage": (
        *(before(r"fence\.mbarrier_init", "mbarrier.init.shared.b64 [%r1+128], 1;"), "mbarrier.init"),
        "the mbarrier at offset 128 overlaps the channel's stages",
    ),
}


@pytest.mark.parametrize("name,channel", [("second", "tiles"), ("first", "ld")])
@pytest.mark.parametrize("mutant", REUSE)
def test_broken_reuse_kernels(kernel, tmp_path, name, channel, mutant):
    edit, site, why = REUSE[mutant]
    ptx, cert = kernel(name)
    ptx = edit(ptx)
    refuses(wdcheck(tmp_path, ptx, cert), ptx, channel, site, why)


def test_misaligned_load(kernel, tmp_path):
    ptx, cert = kernel("second")
    ptx = swap("+2314]", "+2315]")(ptx)
    refuses(wdcheck(tmp_path, ptx, cert), ptx, "tiles", "ld.shared.b16", "offset 2315 is not aligned to 2 bytes")


def test_gemm(kernel, tmp_path):
    """The stop rule: every managed channel of the shipped GEMM, with no Lean about it."""
    result = wdcheck(tmp_path, *kernel("gemm"))
    assert result.returncode == 0, result.stdout + result.stderr
    assert "ab: verified\n  assumes asyncRelay, mmaReuse, freshParity, uniformWait\n" in result.stdout
    assert "acc: verified\n  assumes freshParity, uniformWait\n  one lap: " in result.stdout
    assert "2 verified, 0 refused, 0 uncovered" in result.stdout


PARTS = "the warp's lanes part here, and this branch decides whether they run an aligned instruction"
INIT = r"fence\.mbarrier_init"
GEMM = {
    "divergent_tmem_load": (around_load(LANE_ZERO + "@zero bra SKIP;\n", "SKIP:\n"), "acc", "@zero bra", PARTS),
    "tmem_loads_take_turns": (around_load(TAKE_TURNS, NEXT_TURN), "acc", "@p bra SKIP", PARTS),
    "predicated_tmem_load": (
        around_load(LANE_ZERO + "@!zero "),
        "acc",
        "tcgen05.ld",
        "guarded tcgen05.ld.sync.aligned",
    ),
    "elected_drain": (
        *(before(r"tcgen05\.wait::ld", "elect.sync %r1039|%p814, -1;", "@!%p814 bra $L__BB0_542;"), "acc"),
        *("@!%p814 bra", PARTS),
    ),
    # The grid guard around the loads: a formula over parameters and %ctaid until these change it.
    "lane_in_guard": (before(r"setp\.ge\.s32 \t%p23,", "add.s32 %r208, %r208, %r4;"), "acc", "@%p23 bra", PARTS),
    "loaded_guard": (
        *(before(r"setp\.ge\.s32 \t%p23,", "ld.global.b32 %r208, [%rd3];"), "acc", "@%p23 bra"),
        "cannot show that the warp's lanes go the same way here",
    ),
    "divergent_bar_sync": (before(r"bar\.sync \t0", "@%p15 bra $L__BB0_571;"), "ab", "@%p15 bra", PARTS),
    "predicated_dealloc": (
        *(swap("\ttcgen05.dealloc", "\t@!%p793 tcgen05.dealloc"), "acc", "tcgen05.dealloc"),
        "guarded tcgen05.dealloc",
    ),
    "misaligned_load": (
        *(swap("%r209, [%r1+64]", "%r209, [%r1+66]"), "ab", "ld.shared.b32"),
        "offset 66 is not aligned to 4 bytes",
    ),
    "misaligned_store": (
        *(before(INIT, "st.shared.b32 [%r1+74], 0;"), "ab", "st.shared.b32"),
        "offset 74 is not aligned to 4 bytes",
    ),
    "init_in_stage": (
        *(before(INIT, "mbarrier.init.shared.b64 [%r1+1024], 1;"), "ab", "mbarrier.init"),
        "the mbarrier at offset 1024 overlaps the channel's stages",
    ),
    "misaligned_init": (
        *(before(INIT, "mbarrier.init.shared.b64 [%r1+76], 1;"), "ab", "mbarrier.init"),
        "offset 76 is not aligned to 8 bytes",
    ),
    "mma_after_fence": (
        *(cut(r"(\ttcgen05\.fence::after_thread_sync;\n)", last=True), "ab", "tcgen05.mma"),
        "no tcgen05.fence::after_thread_sync since the channel's wait",
    ),
    "tmem_before_fence": (
        *(cut(r"(\ttcgen05\.fence::before_thread_sync;\n)(?=.*\n\tmbarrier\.arrive\.shared)"), "acc"),
        *("mbarrier.arrive.shared", "no tcgen05.fence::before_thread_sync since a tcgen05.ld"),
    ),
    "mma_past_release": (
        *(past(r"tcgen05\.mma\.", r"tcgen05\.commit\."), "ab", "tcgen05.mma"),
        "touches the channel without holding a stage",
    ),
    "tmem_load_past_release": (
        *(past(r"tcgen05\.ld\.", r"mbarrier\.arrive\.shared"), "acc", "tcgen05.ld"),
        "loads TMEM without holding it",
    ),
    "full_wait": (
        *(cut(r"(\tmbarrier\.try_wait.*\n)", last=True), "ab", "tcgen05.mma"),
        "touches the channel without holding a stage",
    ),
    "empty_commit": (
        *(cut(r"(\ttcgen05\.commit\..*\n)"), "ab", "try_wait"),
        "waits again while it holds a stage",
    ),
    "phase_flip": (
        *(cut(r"(\txor\.b32 .*\n)", last=True), "ab", "try_wait"),
        "its next stage needs parity 1",
    ),
    "expected_bytes": (
        *(swap(", 49152;", ", 32768;"), "ab", "expect_tx"),
        "expects 32768 bytes, but its copies bring 49152",
    ),
    "missing_copy": (
        *(cut(r"(\tcp\.async\.bulk\.tensor.*\n)", last=True), "ab", "try_wait"),
        "waits with parity 1 on an mbarrier that has completed no phase",
    ),
}


@pytest.mark.parametrize("mutant", GEMM)
def test_broken_gemm(kernel, tmp_path, mutant):
    edit, channel, site, why = GEMM[mutant]
    ptx, cert = kernel("gemm")
    ptx = edit(ptx)
    refuses(wdcheck(tmp_path, ptx, cert), ptx, channel, site, why)


GAPS = {
    "barrier_publication": drop("\tfence.mbarrier_init.release.cluster;\n"),
    "last_full_signal": cut(r"(\ttcgen05\.commit\..*\n)", last=True),  # hangs
    "teardown_drain": drop("\ttcgen05.wait::ld.sync.aligned;\n"),  # before tcgen05.dealloc
}


@pytest.mark.parametrize("gap", GAPS)
def test_what_a_verdict_leaves_out(kernel, tmp_path, gap):
    """Tier2.md lists these. A refusal here is progress: update the list."""
    ptx, cert = kernel("gemm")
    assert wdcheck(tmp_path, GAPS[gap](ptx), cert).returncode == 0


def test_unread_text_is_an_error(kernel, tmp_path):
    ptx, cert = kernel("second")
    result = wdcheck(tmp_path, ptx.replace(FENCE, "\tfence.proxy.async.shared::cta; nop;\n"), cert)
    assert result.returncode == 2 and "cannot read" in result.stderr
    result = wdcheck(tmp_path, ptx.replace(FENCE, "\tatom.shared.add.b32 %r1, [%r2], 1;\n"), cert)
    assert result.returncode == 1 and "unmodeled instruction atom.shared.add.b32" in result.stdout


@pytest.mark.skipif(not shutil.which("lake"), reason="requires Lake on PATH")
def test_soundness_axioms():
    source = "import Warpdrive.Tier2.Proof\n#print axioms Warpdrive.Tier2.wdcheck_sound\n"
    lean = ["lake", "env", "lean", "--stdin"]
    out = subprocess.run(
        lean, input=source, text=True, capture_output=True, cwd=certify.PACKAGE, timeout=120, check=False
    )
    assert out.returncode == 0, out.stdout + out.stderr
    assert "depends on axioms: [propext, Classical.choice, Quot.sound]" in out.stdout
