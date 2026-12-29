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
        assert "covers the FULL mbarriers at SMEM offsets 0, 8 and the EMPTY ones at 16, 24\n" in result.stdout
        assert "covers SMEM bytes [128, 16512), in 2 stages\n" in result.stdout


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


def early_exit(warp: str, parameter: str, end: str) -> str:
    """Warp 0, which initializes the mbarriers, returns ahead of that if a parameter is 7."""
    return f"""{{
.reg .pred first, seven;
setp.eq.b32 first, {warp}, 0;
setp.eq.b32 seven, {parameter}, 7;
and.pred first, first, seven;
@first bra {end};
}}
"""


EXIT = {
    "second": ("tiles", early_exit("%r2", "%r9", "$L__BB0_19"), "\tsetp.ne.b32 \t%p1, %r2, 0;\n"),
    "gemm": ("ab", early_exit("%r6", "%r160", "$L__BB0_571"), "\tsetp.ne.b32 \t%p13, %r6, 0;\n"),
}


@pytest.mark.parametrize("name", EXIT)
def test_exit_releases_bar_sync(kernel, tmp_path, name):
    """``bar.sync`` waits for no lane that returned, so the other warps would use mbarriers that nobody initialized."""
    channel, block, site = EXIT[name]
    ptx, cert = kernel(name)
    ptx = swap(site, block + site)(ptx)
    why = "returns before bar.sync without initializing its mbarriers"
    refuses(wdcheck(tmp_path, ptx, cert), ptx, channel, "ret;", why)


def test_exit_after_bar_sync(kernel, tmp_path):
    """The same block behind ``bar.sync`` breaks nothing."""
    ptx, cert = kernel("second")
    site = "\tbar.sync \t0;\n"
    result = wdcheck(tmp_path, swap(site, site + EXIT["second"][1])(ptx), cert)
    assert result.returncode == 0, result.stdout + result.stderr


UNMODELED = {
    "guarded": ("@%p2 shfl.sync.idx.b32 %r11, %r10, 0, 31, -1;", "guarded shfl.sync.idx.b32"),
    "other_lane": ("shfl.sync.idx.b32 %r11, %r10, 1, 31, -1;", "unmodeled instruction shfl.sync.idx.b32"),
    "other_mode": ("shfl.sync.up.b32 %r11|%p2, %r10, 1, 31, -1;", "unmodeled instruction shfl.sync.up.b32"),
    "guarded_vote": ("@%p2 vote.sync.any.pred %p2, %p1, -1;", "guarded vote.sync.any.pred"),
    "register_grant": ("setmaxnreg.try_inc.sync.aligned.u32 %p2, 64;", "unmodeled instruction setmaxnreg.try_inc"),
}


@pytest.mark.parametrize("mutant", UNMODELED)
def test_unmodeled_warp_operations(kernel, tmp_path, mutant):
    """A lane that skips a broadcast meets the others at the wrong one later, so none may pass as a register write."""
    line, why = UNMODELED[mutant]
    ptx, cert = kernel("second")
    ptx = before(r"fence\.mbarrier_init", line)(ptx)
    refuses(wdcheck(tmp_path, ptx, cert), ptx, "tiles", line, why)


def test_misaligned_load(kernel, tmp_path):
    ptx, cert = kernel("second")
    ptx = swap("+2314]", "+2315]")(ptx)
    refuses(wdcheck(tmp_path, ptx, cert), ptx, "tiles", "ld.shared.b16", "offset 2315 is not aligned to 2 bytes")


def test_gemm(kernel, tmp_path):
    """The stop rule: every managed channel of the shipped GEMM, with no Lean about it."""
    result = wdcheck(tmp_path, *kernel("gemm"))
    assert result.returncode == 0, result.stdout + result.stderr
    assert "ab: verified\n  assumes asyncRelay, mmaReuse, freshParity, uniformWait\n" in result.stdout
    assert "acc: verified\n  assumes freshParity, uniformWait\n" in result.stdout
    assert "one lap:" not in result.stdout
    assert "2 verified, 0 refused, 0 uncovered" in result.stdout
    assert "covers SMEM bytes [1024, 50176), [50176, 148480), in 3 stages\n" in result.stdout
    assert "covers the TMEM allocation\n" in result.stdout
    assert re.search(
        r"premise: the MMA at line \d+ has no MN-major operand; its instruction descriptor is", result.stdout
    )


def third_mma(start: str, units: int) -> tuple[str, str]:
    return f"\tadd.s32 \t{start}, 4;\n", f"\tadd.s32 \t{start}, {units};\n"


EMPTY_WORD = "\tadd.s32 \t%r159, %r999, 24;\n"
DESCRIPTOR = "\tor.b32 \t%r156, %r1004, %r1003;\n"


def wrong_word(repair: str) -> str:
    """Signal the EMPTY word of the next stage, then run ``repair`` in a nested block."""
    return EMPTY_WORD.replace("24", "32") + "{\n" + repair + "\n}\n"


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
    # The third MMA's A and B start 4 units (64 bytes) into their stage. 8 units are one row, 64 units one atom.
    "a_in_row_4": (swap(*third_mma("%r1024, %r154", 36)), "ab", "tcgen05.mma", "starts at byte 576 of its 1 KiB"),
    "a_in_row_7": (swap(*third_mma("%r1024, %r154", 56)), "ab", "tcgen05.mma", "starts at byte 896 of its 1 KiB"),
    "b_in_row_4": (swap(*third_mma("%r1022, %r155", 32)), "ab", "tcgen05.mma", "starts at byte 512 of its 1 KiB"),
    "a_crosses_row_0": (swap(*third_mma("%r1024, %r154", 7)), "ab", "tcgen05.mma", "starts at byte 112 of its 1 KiB"),
    # The operands of the second MMA start inside an atom, and these descriptors make one of them MN-major.
    "mn_major_register": (
        *(swap(DESCRIPTOR, "\tmov.b32 %r156, 136381584;\n"), "ab", "tcgen05.mma"),
        "the instruction descriptor may make it MN-major",
    ),
    "mn_major_computed": (
        *(swap(DESCRIPTOR, "\tmov.b32 %r156, 136316048;\n\tor.b32 %r156, %r156, 65536;\n"), "ab", "tcgen05.mma"),
        "the instruction descriptor may make it MN-major",
    ),
    # The commit signals stage i + 1. A repair in a nested block writes another register of the same name.
    "shadowed_repair": (
        swap(EMPTY_WORD, wrong_word(".reg .b32 %r159;\nadd.s32 %r159, %r1, 24;")),
        *("ab", "tcgen05.commit", "not its stage's"),
    ),
}


@pytest.mark.parametrize("mutant", GEMM)
def test_broken_gemm(kernel, tmp_path, mutant):
    edit, channel, site, why = GEMM[mutant]
    ptx, cert = kernel("gemm")
    ptx = edit(ptx)
    refuses(wdcheck(tmp_path, ptx, cert), ptx, channel, site, why)


def test_gemm_without_release_drain(kernel, tmp_path):
    """Without the first wait, the accumulator verifies only because it is never reused."""
    ptx, cert = kernel("gemm")
    ptx = cut(r"(\ttcgen05\.wait::ld\.sync\.aligned;\n)")(ptx)
    result = wdcheck(tmp_path, ptx, cert)
    assert result.returncode == 0, result.stdout + result.stderr
    assert "acc: verified\n  assumes freshParity, uniformWait\n  one lap: " in result.stdout


GAPS = {
    "barrier_publication": drop("\tfence.mbarrier_init.release.cluster;\n"),
    "last_full_signal": cut(r"(\ttcgen05\.commit\..*\n)", last=True),  # hangs
    "teardown_drain": cut(r"(\ttcgen05\.wait::ld\.sync\.aligned;\n)", last=True),  # before tcgen05.dealloc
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


COMMIT = "\ttcgen05.commit.cta_group::1.mbarrier::arrive::one.shared::cluster.b64 \t[%r159];\n"
STAGE = "\tadd.s32 \t%r29, %r1, %r28;\n"
LANE = "\tmov.u32 \t%r3, %laneid;\n"
OTHER_WINDOW = """{
.reg .b32 __dynamic_shmem__0;
add.s32 __dynamic_shmem__0, %r1, 8192;
add.s32 %r29, __dynamic_shmem__0, %r28;
}
"""
WINDOW = "\tmov.b32 \t%r10, __dynamic_shmem__0;\n"


def nested_write(outer: str, inner: str, name: str, *offsets: str) -> str:
    """Take the stage's address from ``name`` of the outer block, after a block that writes to the same name."""
    return f"""{{
.reg .b32 {outer};
add.s32 {name}, %r1, {offsets[0]};
{{
.reg .b32 {inner};
add.s32 {name}, %r1, {offsets[1]};
}}
mov.b32 %r29, {name};
}}
"""


def commit_through(name: str, *declarations: str) -> str:
    """Compute the wrong EMPTY word in %r2000 and the right one in %r02000, then commit through name."""
    lines = *declarations, "add.s32 %r2000, %r999, 32;", "add.s32 %r02000, %r999, 24;"
    return "".join(f"\t{line}\n" for line in lines) + COMMIT.replace("%r159", name)


HIDDEN = {
    # The first group signals the wrong EMPTY word.
    "register_range": (
        *("gemm", EMPTY_WORD, wrong_word(".reg .b32 %r<2000>;\nadd.s32 %r159, %r999, 24;")),
        "a parameterized register",
    ),
    "after_declaration": ("gemm", EMPTY_WORD, EMPTY_WORD + "\t.reg .b32 x; add.s32 %r159, %r159, 8;\n", "cannot read"),
    "after_pragma": (
        *("gemm", EMPTY_WORD, EMPTY_WORD + '\t.pragma "nounroll"; add.s32 %r159, %r159, 8;\n'),
        "cannot read",
    ),
    "after_comment_in_pragma": (
        *("gemm", EMPTY_WORD, EMPTY_WORD + '\t.pragma "a;//"; add.s32 %r159, %r159, 8;\n'),
        "cannot read",
    ),
    "before_label": ("gemm", EMPTY_WORD, EMPTY_WORD + "\tadd.s32 %r159, %r159, 8; HERE:\n", "cannot read"),
    "padded_twin": (
        *("gemm", COMMIT, commit_through("%r2000", ".reg .b32 %r2000;", ".reg .b32 %r02000;")),
        "the entry may declare only register ranges like %r<8>, not %r2000",
    ),
    "nested_padded_twin": (
        *("gemm", COMMIT, "{\n" + commit_through("%r2000", ".reg .b32 %r2000, %r02000;") + "}\n"),
        "a nested block may not declare %r02000",
    ),
    # The load reads 8 KiB further on.
    "nested_window": (
        *("second", STAGE),
        OTHER_WINDOW,
        "a nested block may not declare __dynamic_shmem__0",
    ),
    # To ptxas the inner a10 is register 10 of a<14>, so the wrong address lands in the outer block.
    "range_ends_in_digit": (
        *("second", STAGE, nested_write("a<14>", "a1<2>", "a10", "%r28", "8192")),
        "a parameterized register declaration in a nested block is not modeled",
    ),
    # The inner a02 and a4294967298 are register 2 of a<4>, so the right address never leaves the inner block.
    "padded_around_range": (
        *("second", STAGE, nested_write("a02", "a<4>", "a02", "8192", "%r28")),
        "a nested block may not declare a02",
    ),
    "wrapped_around_range": (
        *("second", STAGE, nested_write("a4294967298", "a<4>", "a4294967298", "8192", "%r28")),
        "a nested block may not declare a4294967298",
    ),
    # No lane initializes the barriers.
    "nested_laneid": (
        *("second", LANE, "{\n.reg .b32 %laneid;\nmov.b32 %laneid, 5;\n" + LANE + "}\n"),
        "a nested block may not declare %laneid",
    ),
    "laneid_behind_label": (
        *("second", LANE, "{\nbra NEXT;\nHERE: .reg .b32 %laneid;\nNEXT:\n" + LANE + "}\n"),
        "cannot read",
    ),
    # Every address comes from another variable than the window.
    "entry_window": (
        *("second", WINDOW, "\t.reg .b32 __dynamic_shmem__0;\n" + WINDOW),
        "the entry may declare only register ranges like %r<8>, not __dynamic_shmem__0",
    ),
    "shared_window": (
        *("second", WINDOW),
        "\tbra.uni NEXT;\n\t.shared .align 1024 .b8 __dynamic_shmem__0[16896];\nNEXT:\n" + WINDOW,
        "cannot read",
    ),
    "parameter_window": (
        *("second", ")\n.reqntid", ",\t.param .b32 __dynamic_shmem__0\n)\n.reqntid"),
        "takes the name of a register or of the SMEM window",
    ),
    "entry_laneid": (
        *("second", LANE, "\t.reg .b32 %laneid;\n" + LANE),
        "the entry may declare only register ranges like %r<8>, not %laneid",
    ),
}


@pytest.mark.parametrize("mutant", HIDDEN)
def test_declarations_hide_nothing(kernel, tmp_path, mutant):
    """Each copy is broken by a declaration, or by a statement beside one, that a line-by-line reader can miss."""
    name, old, new, why = HIDDEN[mutant]
    ptx, cert = kernel(name)
    ptx = swap(old, new)(ptx)
    result = wdcheck(tmp_path, ptx, cert)
    assert result.returncode == 2, result.stdout + result.stderr
    found = re.search(rf"line (\d+): {re.escape(why)}", result.stderr)
    assert found and int(found[1]) - 1 in range(
        ptx[: ptx.index(new)].count("\n"), ptx[: ptx.index(new) + len(new)].count("\n")
    )


REQNTID = ".reqntid 64, 1, 1\n"
SHMEM = ".extern .shared .align 1024 .b8 __dynamic_shmem__0[];\n"
HEADER = {
    # wdcheck read the first directive only, so it took the 96-lane kernel for one of 64 lanes.
    "second_reqntid": (REQNTID, REQNTID + ".reqntid 96, 1, 1\n", "expected one .reqntid, not 2"),
    "reqntid_on_two_lines": (REQNTID, REQNTID + ".reqntid\n96, 1, 1\n", "expected one .reqntid, not 2"),
    "reqntid_after_entry": (")\n" + REQNTID, ") .reqntid 96, 1, 1\n" + REQNTID, "expected one .reqntid, not 2"),
    "second_maxntid": (REQNTID, REQNTID + ".maxntid 64, 1, 1\n.maxntid 96, 1, 1\n", "expected at most one .maxntid"),
    "second_window": (SHMEM, SHMEM + SHMEM, "expected one .extern.shared, not 2"),
    "other_window": (SHMEM, SHMEM + ".extern\n.shared .align 4 .b8 other[];\n", "expected one .extern.shared, not 2"),
    "second_entry": (SHMEM, SHMEM + ".entry a() { ret; } ", "expected one .entry, not 2"),
    # In a string, // starts no comment: the rest of the line counts.
    "reqntid_behind_string": (REQNTID, REQNTID + '.pragma "//"; .reqntid 96, 1, 1\n', 'cannot read .pragma "//"'),
    "window_behind_string": (
        *(SHMEM, SHMEM + '.file 1 "//" .shared .align 1024 .b8 __dynamic_shmem__0[16];\n'),
        'cannot read .file 1 "//"',
    ),
    "behind_second_string": (REQNTID, REQNTID + '.pragma "a", "//"; .reqntid 96, 1, 1\n', 'cannot read .pragma "a"'),
    "block_comment_in_string": (REQNTID, REQNTID + '.pragma "/*"; .reqntid 96, 1, 1\n', "block comments"),
    # The only .reqntid is text of a string.
    "reqntid_in_string": (REQNTID, '.pragma "\n' + REQNTID + '";\n', 'cannot read .pragma "'),
}


@pytest.mark.parametrize("mutant", HEADER)
def test_header_hides_nothing(kernel, tmp_path, mutant):
    old, new, why = HEADER[mutant]
    ptx, cert = kernel("second")
    result = wdcheck(tmp_path, swap(old, new)(ptx), cert)
    assert result.returncode == 2, result.stdout + result.stderr
    assert why in result.stderr


def into_function(body: str, linkage: str) -> Callable[[str], str]:
    """Give the entry another body, and the one that wdcheck reads to a function with the same parameters."""

    def edit(ptx: str) -> str:
        parameters = re.search(r"\(\n(?:\t\.param .*\n)+\)\n", ptx)
        assert parameters
        return swap(REQNTID, f"{REQNTID}{body}\n{linkage} .func foo{parameters[0]}")(ptx)

    return edit


def declare(line: str) -> Callable[[str], str]:
    return swap(SHMEM, f"{SHMEM}{line}\n")


RACE = "{ .reg .b32 x; mov.b32 x, 128; st.shared.b32 [x], x; ld.shared.b32 x, [x]; st.shared.b32 [x], x; ret; }"
OUT_OF_BOUNDS = "{ .reg .b32 x; mov.b32 x, 0x7ffffff0; st.shared.b32 [x], x; ret; }"
FUNCTION = "line 24: functions are not modeled"
BRACE = "line 23: a brace ahead of the entry's body"
UNKNOWN = "line 15: cannot read ."
ALLOW_LIST = {
    # wdcheck took the function's body for the entry's.
    "race": (into_function(RACE, ".visible"), FUNCTION),
    "out_of_bounds": (into_function(OUT_OF_BOUNDS, ".visible"), FUNCTION),
    "weak_function": (into_function(RACE, ".weak"), FUNCTION),
    "function_after_form_feed": (into_function(RACE, ".visible\f"), FUNCTION),
    "function_prototype": (declare(".extern .func foo();"), "line 15: functions are not modeled"),
    "body_on_one_line": (swap(REQNTID, f"{REQNTID}{RACE}\n"), BRACE),
    "statement_behind_brace": (swap(REQNTID + "{\n", REQNTID + "{ ret;\n{\n"), BRACE),
    "closing_brace": (swap(REQNTID, REQNTID + "}\n"), BRACE),
    # The count of windows missed the second one.
    "form_feed": (declare(".extern\f.shared .align 4 .b8 other[];"), "expected one .extern.shared, not 2"),
    "vertical_tab": (declare(".extern\v.shared .align 4 .b8 other[];"), "expected one .extern.shared, not 2"),
    "shared_variable": (declare(".shared .align 4 .b8 other[4];"), UNKNOWN + "shared"),
    "global_variable": (declare(".global .align 4 .b8 other[4];"), UNKNOWN + "global"),
    "constant": (declare(".const .b32 other;"), UNKNOWN + "const"),
    "module_parameter": (declare(".param .b32 other;"), UNKNOWN + "param"),
    "behind_pragma": (declare('.pragma "nounroll"; .shared .b32 other;'), UNKNOWN + "pragma"),
    "behind_file": (declare('.file 1 "a.py" .shared .b32 other;'), UNKNOWN + "file"),
    "behind_version": (swap(".version 9.4\n", ".version 9.4 .shared .b32 other;\n"), "line 9: cannot read .version"),
}


@pytest.mark.parametrize("mutant", ALLOW_LIST)
def test_header_allow_list(kernel, tmp_path, mutant):
    edit, why = ALLOW_LIST[mutant]
    ptx, cert = kernel("second")
    result = wdcheck(tmp_path, edit(ptx), cert)
    assert result.returncode == 2, result.stdout + result.stderr
    assert why in result.stderr


def test_known_header_lines(kernel, tmp_path):
    ptx, cert = kernel("second")
    ptx = declare('.file 1 "a.py", 0, 12\n.pragma "nounroll";')(ptx)
    ptx = swap(REQNTID, REQNTID + ".maxntid 64, 1, 1\n.minnctapersm 1\n.maxnreg 128\n")(ptx)
    result = wdcheck(tmp_path, ptx, cert)
    assert result.returncode == 0, result.stdout + result.stderr


def test_form_feed_in_statement(kernel, tmp_path):
    """The first group signals the wrong EMPTY word. wdcheck took %r2 for the register that the statement writes."""
    ptx, cert = kernel("gemm")
    ptx = swap(EMPTY_WORD, EMPTY_WORD + "\tadd.s32\f%r159, %r2, 8;\n")(ptx)
    refuses(wdcheck(tmp_path, ptx, cert), ptx, "ab", "add.s32", "unreadable operands of add.s32")


@pytest.mark.parametrize("address", ["\faddr", "addr\f"])
def test_form_feed_in_parameter_address(kernel, tmp_path, address):
    """Lane 0 may skip the load. wdcheck took the register for a parameter, whose value every lane shares."""
    ptx, cert = kernel("gemm")
    head = f""".reg .b32 addr, value;
.reg .pred p;
mov.u32 addr, %laneid;
ld.param.b32 value, [{address}];
setp.eq.b32 p, value, 0;
@p bra SKIP;
"""
    ptx = around_load(head, "SKIP:\n")(ptx)
    why = "cannot show that the warp's lanes go the same way here"
    refuses(wdcheck(tmp_path, ptx, cert), ptx, "acc", "@p bra SKIP", why)


def guard_from(load: str, *declarations: str) -> Callable[[str], str]:
    """Skip the first ``tcgen05.ld`` by a value that ``load`` puts into a register."""
    head = "\n".join((".reg .b32 value;", ".reg .pred p;", *declarations, load, "setp.eq.b32 p, value, 0;"))
    return around_load(f"{head}\n@p bra SKIP;\n", "SKIP:\n")


LANE_IN_RANGE = ".reg .b32 a<4>;", "mov.u32 a2, %laneid;"


@pytest.mark.parametrize("parameter", [False, True])
@pytest.mark.parametrize("name", ["a02", "a2"])
def test_register_passes_for_no_parameter(kernel, tmp_path, name, parameter):
    """ptxas takes a02 for register a2 of a<4>, whether or not a parameter has that name. Here it holds the lane."""
    ptx, cert = kernel("gemm")
    if parameter:
        ptx = swap("\n)\n.reqntid", f",\n\t.param .b32 {name}\n)\n.reqntid")(ptx)
    ptx = guard_from(f"ld.param.b32 value, [{name}];", *LANE_IN_RANGE)(ptx)
    why = "cannot show that the warp's lanes go the same way here"
    refuses(wdcheck(tmp_path, ptx, cert), ptx, "acc", "@p bra SKIP", why)


@pytest.mark.parametrize("kind,known", [("b8", True), ("u16", True), ("s8", False), ("s16", False), ("s32", False)])
def test_parameter_types(kernel, tmp_path, kind, known):
    """A parameter keeps the warp together. A signed one may extend its sign, which is not modeled."""
    ptx, cert = kernel("gemm")
    ptx = swap("\n)\n.reqntid", ",\n\t.param .b32 flag\n)\n.reqntid")(ptx)
    result = wdcheck(tmp_path, ptx := guard_from(f"ld.param.{kind} value, [flag];")(ptx), cert)
    if known:
        assert result.returncode == 0, result.stdout + result.stderr
    else:
        refuses(result, ptx, "acc", "@p bra SKIP", "cannot show that the warp's lanes go the same way here")


def test_unknown_name_is_no_parameter(kernel, tmp_path):
    ptx, cert = kernel("gemm")
    ptx = guard_from("ld.param.b32 value, [flag];")(ptx)
    why = "cannot show that the warp's lanes go the same way here"
    refuses(wdcheck(tmp_path, ptx, cert), ptx, "acc", "@p bra SKIP", why)


def test_wrapped_register(kernel, tmp_path):
    """The first group signals the wrong EMPTY word: 4294967455 is 2**32 + 159."""
    ptx, cert = kernel("gemm")
    ptx = swap(EMPTY_WORD, EMPTY_WORD + "\tadd.s32 %r4294967455, %r999, 32;\n")(ptx)
    refuses(wdcheck(tmp_path, ptx, cert), ptx, "ab", "add.s32", "unreadable operands of add.s32")


DEALLOC = "\ttcgen05.dealloc.cta_group::1.sync.aligned.b32"
OPCODES = {
    # A guarded aligned instruction, without its .aligned.
    "blank_before_modifier": (DEALLOC, "\t@!%p793 tcgen05.dealloc.cta_group::1.sync .aligned.b32"),
    "form_feed_before_modifier": (DEALLOC, "\t@!%p793 tcgen05.dealloc.cta_group::1.sync \f.aligned.b32"),
    # The first group signals the wrong EMPTY word. wdcheck took %r2 for the register that the statement writes.
    "no_blank_before_operands": (EMPTY_WORD, EMPTY_WORD + "\tadd.s32%r159, %r2, 8;\n"),
}


@pytest.mark.parametrize("mutant", OPCODES)
def test_opcode_is_read_whole(kernel, tmp_path, mutant):
    old, new = OPCODES[mutant]
    ptx, cert = kernel("gemm")
    result = wdcheck(tmp_path, swap(old, new)(ptx), cert)
    assert result.returncode == 2, result.stdout + result.stderr
    assert "cannot tell the opcode from the operands" in result.stderr


def test_quotes_and_comments(kernel, tmp_path):
    """A comment may hold quotes, a string may stand before a comment, and a backslash escapes no quote."""
    ptx, cert = kernel("second")
    ptx = swap(SHMEM, SHMEM + '// a "b\n.file 1 "a.py" // c "//" d\n.file 2 "\\" // e " f\n')(ptx)
    result = wdcheck(tmp_path, ptx, cert)
    assert result.returncode == 0, result.stdout + result.stderr


@pytest.mark.skipif(not shutil.which("lake"), reason="requires Lake on PATH")
def test_soundness_axioms():
    source = "import Warpdrive.Tier2.Proof\n#print axioms Warpdrive.Tier2.wdcheck_sound\n"
    lean = ["lake", "env", "lean", "--stdin"]
    out = subprocess.run(
        lean, input=source, text=True, capture_output=True, cwd=certify.PACKAGE, timeout=120, check=False
    )
    assert out.returncode == 0, out.stdout + out.stderr
    assert "depends on axioms: [propext, Classical.choice, Quot.sound]" in out.stdout
