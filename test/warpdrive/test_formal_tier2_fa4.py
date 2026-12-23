"""``wdcheck`` on the compiled FA4 kernels: what it accepts, and broken copies of them that it refuses.

CPU only. The kernels are those of ``attn_gym.warpdrive.examples``, and there is no Lean about them.
"""

import json
import re
from importlib import import_module

import pytest

pytest.importorskip("cutlass.cute")
pytest.importorskip("flash_attn.cute")

from kernel_ptx import compile_ptx
from test_formal_cert import KERNELS
from test_formal_tier2 import LANE_ZERO, PARTS, cut, past, pytestmark, refuses, wdcheck

from attn_gym.warpdrive import tier2_export

__all__ = ["pytestmark"]

VERDICTS = {
    "fa4_bwd": (
        {
            "k": "asyncRelay, mmaReuse, freshParity, uniformWait",
            "v": "asyncRelay, mmaReuse, freshParity, uniformWait",
            "lse": "electedLane, freshParity, uniformWait",
            "dpsum": "electedLane, freshParity, uniformWait",
            "ds.smem": "asyncRelay, electedLane, mmaReuse, freshParity, uniformWait",
        },
        {"q", "do", "s", "dp", "dq", "ds.tmem", "dkv[0]", "dkv[1]"},
    ),
    "fa4_fwd": (
        {
            "q[0]": "asyncRelay, mmaReuse, freshParity, uniformWait",
            "q[1]": "asyncRelay, mmaReuse, freshParity, uniformWait",
            "stats[0]": "freshParity, uniformWait",
            "stats[1]": "freshParity, uniformWait",
            "epi[0]": "freshParity, uniformWait",
            "epi[1]": "freshParity, uniformWait",
        },
        {"kv", "s[0]", "s[1]", "p_last[0]", "p_last[1]"},
    ),
}


@pytest.fixture(scope="module")
def fa4(tmp_path_factory):
    """``fa4(name, *channels)``: the PTX, and the path of a certificate for these channels."""
    built = {}

    def build(name, *channels):
        if name not in built:
            module, cls, compile_, args, kwargs = KERNELS[name]
            module = import_module(module)
            op = getattr(module, cls)(*args, **kwargs)
            tmp = tmp_path_factory.mktemp(name)
            built[name] = compile_ptx(tmp, getattr(module, compile_), op), tier2_export.export(op), tmp
        ptx, data, tmp = built[name]
        if channels:
            data = data | {"channels": [chan for chan in data["channels"] if chan["name"] in channels]}
        path = tmp / f"{'-'.join(channels)}.json"
        path.write_text(json.dumps(data))
        return ptx, path

    return build


@pytest.mark.parametrize("name", VERDICTS)
def test_fa4(fa4, tmp_path, name):
    ptx, cert = fa4(name)
    result = wdcheck(tmp_path, ptx, cert)
    assert result.returncode == 0, result.stdout + result.stderr
    verified, uncovered = VERDICTS[name]
    assert dict(re.findall(r"^(\S+): verified\n  assumes (.*)$", result.stdout, re.MULTILINE)) == verified
    assert set(re.findall(r"^(\S+): uncovered$", result.stdout, re.MULTILINE)) == uncovered


def release(word: str) -> str:
    """The ``bar.warp.sync``, election, branch and signal that give a stage back at ``word``."""
    return (
        r"\tbar\.warp\.sync \t-1;\n\telect\.sync .*\n\tnot\.pred .*\n\t@.* bra .*\n\tmov\.b32 .*\n"
        rf"\tmbarrier\.arrive\.shared\.b64 %rd\d+, \[{re.escape(word)}\], %r\d+;\n"
    )


def edit(pattern: str, old: str, new: str):
    """Replace ``old`` by ``new``, both patterns, in the only match of ``pattern``."""

    def run(ptx: str) -> str:
        (m,) = re.finditer(pattern, ptx)
        text, count = re.subn(old, new, m[0], count=1, flags=re.MULTILINE)
        assert count == 1
        return ptx[: m.start()] + text + ptx[m.end() :]

    return run


def wait(barrier: str) -> str:
    """A wait on the barrier whose address ``barrier`` holds."""
    return rf"(\tmbarrier\.try_wait\S+ P1, \[{barrier}\], .*\n)"


def expects(count: str):
    """Expect half of a fill, whose size ``count`` holds."""
    return edit(rf"\tmov\.b32 \t{count}, .*\n", "32768", "16384")


SYNC, SIGNAL = r"^\tbar\.warp\.sync \t-1;\n", r"^(\tmbarrier\.arrive.*\n)"
PROXY = r"\tfence\.proxy\.async\.shared::cta;\n"
LSE, DPSUM, DS = "%r19", "%r1+120", "%r1+160"
LSE_READ = r"\tld\.shared\.v4\.b32 .*\+272\];\n"
DPSUM_READ = r"\tld\.shared\.v2\.b64 .*\+1376\];\n"
DS_WRITE = r"\tst\.shared\.v4\.b32 \t\[%r882\], .*\n"
STATS_READ = r"\tld\.shared\.b32 \t%r64, \[%r16\+224\];\n"
STATS_WRITE = r"\tst\.shared\.b32 \t\[%r16\+1760\], .*\n"
SKIP_SYNC = "{\n" + LANE_ZERO + "@zero bra SKIP;\nbar.warp.sync -1;\nSKIP:\n}\n"
GRID = r"\tld\.param\.b32 \t%r1625, .*\n"
OWED = "a signal is not the certified role's next operation; an access or a completion it owes is missing"
UNHELD = "loads the channel's stage without holding it"


def mma_fences(ptx: str) -> str:
    """Drop every fence ahead of the first MMA: any one after K's wait will do."""
    head, tail = ptx[: (at := ptx.index("tcgen05.mma"))], ptx[at:]
    return head.replace("\ttcgen05.fence::after_thread_sync;\n", "") + tail


DPSUM_LATE = past(r"ld\.shared\.v2\.b64 .*\+1376\]", r"mbarrier\.arrive\.shared\.b64 %rd\d+, \[%r1\+120\]")
STATS_LATE = past(r"ld\.shared\.b32 \t%r64, \[%r16\+224\]", r"mbarrier\.arrive\.shared")
# The bulk stores of the forward kernel's two output slots, a group each, and the wait before each signal.
COMMIT, STORES = r"\tcp\.async\.bulk\.commit_group;\n", r"(?:\tcp\.async\.bulk\.tensor.*\n)"
EPI = [
    r"\tcp\.async\.bulk\.wait_group\.read \t1;\n(?:.*\n){2}",
    r"\tcp\.async\.bulk\.wait_group\.read \t0;\n.*\+200\].*\n",
]
EPI_COMMIT = STORES + COMMIT + r"(?=\tcp\.async\.bulk\.wait_group\.read \t1)"
EPI_LATE = past(r"cp\.async\.bulk\.tensor.* \[%r1\+52224\]", r"mbarrier\.arrive\.shared\.b64 %rd\d+, \[%r1\+200\]")
K_COPY = edit(r"\tcp\.async\.bulk\.tensor.* \[%r1\+83968\]", "83968", "100352")
MUTANTS = {
    # The elected lane signals for its warp. Without its `bar.warp.sync`, an earlier one would have to do.
    "lse_no_warp_sync": ("lse", edit(release(LSE), SYNC, ""), "bar.warp.sync", OWED),
    "ds_no_warp_sync": ("ds.smem", edit(release(DS), SYNC, ""), "bar.warp.sync", OWED),
    "dpsum_half_a_warp": ("dpsum", edit(release(DPSUM), "-1;", "65535;"), "bar.warp.sync", OWED),
    "dpsum_divergent_sync": ("dpsum", edit(release(DPSUM), SYNC, SKIP_SYNC), "@zero bra", PARTS),
    "dpsum_every_lane_signals": ("dpsum", edit(release(DPSUM), r"^\t@.*\n", ""), "+120]", "without being elected"),
    "dpsum_no_signal": ("dpsum", edit(release(DPSUM), SIGNAL, ""), "try_wait", "waits again while it holds a stage"),
    "parameter_at_register": (
        "dpsum",
        edit(GRID, r"\]", "+%r388]"),
        "bra",
        "cannot show that the warp's lanes go the same way",
    ),
    # What the lanes of the warp did before that.
    "lse_proxy_fence": ("lse", edit(PROXY + ".*\\n" + release(LSE), PROXY, ""), "bar.warp.sync", OWED),
    "ds_proxy_fence": ("ds.smem", edit(PROXY + ".*\\n" + release(DS), PROXY, ""), "bar.warp.sync", OWED),
    "dpsum_read_past_release": ("dpsum", DPSUM_LATE, "+1376]", UNHELD),
    "dpsum_full_wait": ("dpsum", cut(wait("%r772")), "ld.shared", UNHELD),
    "dpsum_misaligned": ("dpsum", edit(DPSUM_READ, "1376", "1384"), "+1384]", "is not aligned to 16 bytes"),
    "lse_next_stage": ("lse", edit(LSE_READ, "272", "784"), "+784]", "outside held stage"),
    "ds_lanes_overlap": ("ds.smem", edit(DS_WRITE, "%r882", "%r1+182320"), "+182320]", "another lane also stores"),
    # A ring that a TMA fills and MMAs read.
    "k_expected_bytes": ("k", expects("%r1424"), "expect_tx", "expects 16384 bytes, but its copies bring 32768"),
    "k_copy_offset": ("k", K_COPY, "+100352]", "copy before mbarrier.arrive.expect_tx"),
    "k_mma_fences": ("k", mma_fences, "tcgen05.mma", "no tcgen05.fence::after_thread_sync"),
    # The forward kernel's rings, one slot each.
    "q_expected_bytes": ("q[0]", expects("%r3032"), "expect_tx", "expects 16384 bytes, but its copies bring 32768"),
    "stats_read_past_release": ("stats[0]", STATS_LATE, "+224]", UNHELD),
    "stats_misaligned": ("stats[0]", edit(STATS_READ, "224", "226"), "+226]", "is not aligned to 4 bytes"),
    "epi_no_group_wait": ("epi[0]", edit(EPI[0], r".*wait_group.*\n", ""), "+192]", OWED),
    "epi_wait_leaves_one": ("epi[1]", edit(EPI[1], r"\t0;", r"\t1;"), "+200]", OWED),
    "epi_no_commit": ("epi[1]", edit(EPI_COMMIT, COMMIT, ""), "+200]", OWED),
    "epi_store_past_release": ("epi[1]", EPI_LATE, "+52224]", "copies the channel's stage out without holding it"),
    "stats_lanes_overlap": ("stats[1]", edit(STATS_WRITE, "%r16", "%r1"), "+1760]", "another lane also stores"),
}


@pytest.mark.parametrize("mutant", MUTANTS)
def test_broken_fa4(fa4, tmp_path, mutant):
    channel, change, site, why = MUTANTS[mutant]
    ptx, cert = fa4("fa4_fwd" if channel in VERDICTS["fa4_fwd"][0] else "fa4_bwd", channel)
    ptx = change(ptx)
    refuses(wdcheck(tmp_path, ptx, cert), ptx, re.escape(channel), site, why)
