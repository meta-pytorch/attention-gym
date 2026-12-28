"""A thread arrive while its own cp.async copies are in flight: the PTX checker's group counting.

``cp.async.wait_group N`` leaves the N newest groups pending, so an arrive is safe only when no copy
of the thread is uncommitted or in one of them, and the hardware arrival covers copies only. ``check_cp_async_handoffs`` is exercised on
hand-written PTX and against a simulator that runs every path of small random kernels. Compiled kernels
are checked in ``test_warpdrive_cp_async.py``, ``test_wd_sync.py`` and ``test_warpdrive_sparse_mla_fwd.py``.
"""

import random

import pytest

from attn_gym.warpdrive.ptx_check import check_all, check_cp_async_handoffs

COPY = "\tcp.async.shared.global.b32 [%r4], [%rd1];"
COMMIT = "\tcp.async.commit_group;"
WAIT0, WAIT1, WAIT2 = (f"\tcp.async.wait_group \t{n};" for n in range(3))
WAIT_ALL = "\tcp.async.wait_all;"
HARDWARE = "\tcp.async.mbarrier.arrive.noinc.shared.b64 [%r2+8];"
ARRIVE = "\tmbarrier.arrive.shared.b64 _, [%r2];"
RELAXED = ARRIVE.replace("arrive", "arrive.relaxed.cluster")
STORE = "\tst.shared.b32 [%r5], %r6;"
BASE = "\tmov.u32 %r2, wd$shared;"
FOUND = ["cp-async"]


def _ptx(*lines: str, block: str = "") -> str:
    registers = "\t.reg .b32 %r<9>;\n\t.reg .b64 %rd<9>;\n\t.reg .pred %p<9>;"
    body = "\n".join((registers, *lines, "\tret;"))
    return f".shared .align 16 .b8 wd$shared[1024];\n.visible .entry k(\n\t.param .u64 p\n)\n{block}\n{{\n{body}\n}}\n"


def _rules(*lines: str, block: str = "", **kwargs) -> list[str]:
    """The rules ``lines`` break, all copies being complete at the end."""
    return _open_rules(*lines, WAIT_ALL, block=block, **kwargs)


def _open_rules(*lines: str, block: str = "", **kwargs) -> list[str]:
    return [f.rule for f in check_cp_async_handoffs(_ptx(*lines, block=block), **kwargs)]


@pytest.mark.parametrize(
    "lines, found",
    [
        ((COPY, COMMIT, WAIT0, ARRIVE), []),
        ((COPY, WAIT_ALL, ARRIVE), []),
        ((COPY, HARDWARE), []),
        ((COPY, HARDWARE.replace(".noinc", ""), ARRIVE), []),  # without .noinc the thread arrives as well
        ((COPY, HARDWARE, ARRIVE), []),  # the copies are the hardware's; this arrive is another stage's
        ((ARRIVE, COPY, COMMIT, WAIT0), []),
        ((COPY, ARRIVE), FOUND),
        ((COPY, COMMIT, ARRIVE), FOUND),
        ((COPY, WAIT0, ARRIVE), FOUND),  # the copy is in no group yet
        ((COPY, COMMIT, WAIT0, COPY, ARRIVE), FOUND),
        ((COPY, HARDWARE, COPY, ARRIVE), FOUND),
        ((COPY, COMMIT, WAIT1, ARRIVE), FOUND),
        ((COPY, COMMIT, COPY, COMMIT, WAIT1, ARRIVE), FOUND),  # the newer group
        ((COPY, COMMIT, COMMIT, WAIT1, ARRIVE), []),  # an empty group counts as the newest
        ((COPY, COMMIT, COMMIT, WAIT2, ARRIVE), FOUND),
        ((COPY, COMMIT, COMMIT, COMMIT, WAIT2, ARRIVE), []),
        ((COPY, COMMIT, WAIT1, COMMIT, WAIT1, ARRIVE), []),  # two waits, one group each
        ((COPY, ARRIVE.replace("arrive", "arrive_drop")), FOUND),
        ((COPY, ARRIVE.replace("arrive", "arrive.release.cluster")), FOUND),
        ((COPY.replace(".shared", ".cg.shared").replace(".b32", ".L2::128B"), ARRIVE), FOUND),
        ((COPY.replace(".shared", ".ca.shared::cta").replace(".b32", ".clear_l1.b128"), ARRIVE), FOUND),
        # Neither a TMA copy nor its groups are cp.async groups.
        (("\tcp.async.bulk.shared::cta.global.mbarrier::complete_tx::bytes [%r4], [%rd1], 64, [%r2];", ARRIVE), []),
        ((COPY, "\tcp.async.bulk.commit_group;", "\tcp.async.bulk.wait_group 0;", ARRIVE), FOUND),
        ((COPY, COMMIT, "\t@%p1 " + WAIT0.strip(), ARRIVE), FOUND),  # may be skipped
        ((COPY, "\t@%p1 " + COMMIT.strip(), WAIT0, ARRIVE), FOUND),
        ((COPY, "\t@%p1 " + HARDWARE.strip(), ARRIVE), FOUND),
        (("\t@%p1 " + COPY.strip(), COMMIT, WAIT0, ARRIVE), []),
    ],
)
def test_groups_in_flight(lines, found):
    assert _rules(*lines) == found


def _branch(then: tuple, other: tuple = ()) -> tuple:
    return ("\t@!%p1 bra $L_else;", *then, "\tbra $L_end;", "$L_else:", *other, "$L_end:")


def _loop(*body: str) -> tuple:
    return ("$L_loop:", *body, "\t@%p2 bra $L_loop;")


@pytest.mark.parametrize(
    "lines, found",
    [
        ((COPY, *_branch((COMMIT, WAIT0), (WAIT_ALL,)), ARRIVE), []),
        ((COPY, *_branch((COMMIT, WAIT0)), ARRIVE), FOUND),  # one path never waits
        ((COPY, COMMIT, *_branch((WAIT0,), (WAIT1,)), ARRIVE), FOUND),
        ((COPY, COMMIT, *_branch((COMMIT,)), WAIT1, ARRIVE), FOUND),  # one path has one group, the other two
        ((COPY, COMMIT, *_branch((COPY, COMMIT), (COMMIT,)), WAIT1, ARRIVE), FOUND),  # the newest is a copy's
        ((*_branch((COPY,)), COMMIT, WAIT0, ARRIVE), []),
        ((*_branch((COPY, COMMIT), (COMMIT,)), COMMIT, WAIT1, ARRIVE), []),
        (_loop(COPY, COMMIT, WAIT0, ARRIVE), []),
        (_loop(ARRIVE, COPY), FOUND),  # the previous trip's copy
        (_loop(ARRIVE, COPY, COMMIT), FOUND),
        ((*_loop(COPY, COMMIT, WAIT1), ARRIVE), FOUND),  # the last trip's group
        ((*_loop(COPY, COMMIT, WAIT1), WAIT0, ARRIVE), []),
        ((*_loop(COPY, COMMIT), COMMIT, WAIT1, ARRIVE), []),  # however many groups the loop made
        ((COPY, *_loop(COMMIT), WAIT1, ARRIVE), FOUND),  # one trip leaves it the newest group
    ],
)
def test_groups_across_branches_and_loops(lines, found):
    assert _rules(*lines) == found


def test_a_named_barrier_may_leave_the_newest_group_pending():
    """At a barrier named as publishing the previous stage's copies, only the newest group may be pending:
    an older one, a copy outside any group and every other barrier are still reported."""
    named = {0, 16}
    for barrier in ("[%r2]", "[%r2+16]"):
        arrive = f"{BASE}\n{ARRIVE.replace('[%r2]', barrier)}"
        stage = (COPY, COMMIT)
        assert _rules(*stage, arrive, in_flight_offsets=named) == []
        assert _rules(*stage, *stage, WAIT1, arrive, in_flight_offsets=named) == []
        assert _rules(*stage, *stage, arrive, in_flight_offsets=named) == FOUND
        assert _rules(*stage, *stage, WAIT2, arrive, in_flight_offsets=named) == FOUND
        assert _rules(COPY, arrive, in_flight_offsets=named) == FOUND
        assert _rules(*stage, arrive, in_flight_offsets={24}) == FOUND
        assert _rules(*stage, arrive) == FOUND


@pytest.mark.parametrize(
    "address, offset",
    [
        ("add.s32 %r7, %r2, 320;", 320),
        ("add.s32 %r3, %r2, 320;\n\tmapa.shared::cluster.u32 %r7, %r3, %r8;", 320),  # a peer CTA's
        ("shl.b32 %r3, %r8, 3;\n\tadd.s32 %r3, %r2, %r3;\n\tadd.s32 %r7, %r3, 320;", None),  # %r3 is written twice
        ("shl.b32 %r3, %r8, 3;\n\tadd.s32 %r6, %r2, %r3;\n\tadd.s32 %r7, %r6, 320;", 320),  # any stage of a ring
        ("shfl.sync.idx.b32 %r7|%p3, %r2, 0, 31, -1;", 0),
        ("add.s32 %r3, %r2, 320;\n\tmov.b32 %r7, %r3;", None),
        ("shl.b32 %r3, %r8, 4;\n\tadd.s32 %r7, %r2, %r3;", None),
        ("mad.lo.s32 %r7, %r8, 8, %r2;", None),
        ("selp.b32 %r7, %r2, %r8, %p1;", None),
        ("mov.b32 %r7, %r8;", None),
        ("mov.b32 %r7, wd$shared+16;", None),
        ("shl.b32 %r3, 40, 3;\n\tadd.s32 %r7, %r2, %r3;", 320),
        ("mov.b32 %r7, addr;", None),  # a register can have any name
    ],
)
def test_an_allowance_needs_an_address_traced_to_the_smem_base(address, offset):
    lines = (BASE, COPY, COMMIT, "\t" + address, ARRIVE.replace("%r2", "%r7"))
    for named in (0, 320):
        assert _rules(*lines, in_flight_offsets={named}) == ([] if named == offset else FOUND)


@pytest.mark.parametrize(
    "lines, leaks",
    [
        ((COPY, HARDWARE), False),
        ((COPY, COMMIT, WAIT0), False),
        ((HARDWARE, COPY), True),  # a view kept past its stage's commit
        (_loop(HARDWARE, COPY), True),  # the next trip's arrival covers all but the last trip's copy
        (_loop(COPY, HARDWARE), False),
        ((COPY, WAIT0), True),
        ((COPY, COMMIT, WAIT1), False),  # a group the kernel may track with a condition of its own
    ],
)
def test_a_copy_nothing_waits_for_is_reported(lines, leaks):
    assert _open_rules(*lines) == (["cp-async-exit"] if leaks else [])


@pytest.mark.parametrize(
    "lines, unordered",
    [
        ((STORE, COPY, HARDWARE), True),
        ((COPY, STORE, HARDWARE), True),
        (("\tstmatrix.sync.aligned.m8n8.x1.shared.b16 [%r5], {%r6};", COPY, HARDWARE), True),
        ((STORE, ARRIVE, COPY, HARDWARE), False),  # the arrive of the stage the store fills
        ((STORE, RELAXED, COPY, HARDWARE), True),
        ((STORE, "\tfence.release.sync_restrict::shared::cta.cluster;", RELAXED, COPY, HARDWARE), False),
        ((STORE, "\tbar.sync 0;", COPY, HARDWARE), False),
        ((STORE, "\t@%p1 " + ARRIVE.strip(), COPY, HARDWARE), True),
        ((COPY, HARDWARE, STORE, ARRIVE), False),
        (_loop(COPY, HARDWARE, STORE), True),
        (("\tst.global.b32 [%rd1], %r6;", COPY, HARDWARE), False),
    ],
)
def test_hardware_arrival_hands_over_no_ordinary_store(lines, unordered):
    assert _rules(*lines) == (["cp-async-store"] if unordered else [])


@pytest.mark.parametrize("other", ["other;", "other[16][2];", "other[4] /* pad */;", "other, another;"])
def test_an_allowance_needs_a_single_shared_symbol(other):
    ptx = _ptx(BASE, COPY, COMMIT, ARRIVE, WAIT0)
    assert check_cp_async_handoffs(ptx, in_flight_offsets={0}) == []
    two = f".shared .align 4 .b32 {other}\n{ptx}"
    assert [f.rule for f in check_cp_async_handoffs(two, in_flight_offsets={0})] == FOUND


def test_an_allowance_does_not_take_a_register_for_the_symbol():
    shadow = ("\t.reg .b32 wd$shared;", "\tld.param.u32 wd$shared, [p];")
    assert _rules(*shadow, BASE, COPY, COMMIT, ARRIVE, in_flight_offsets={0}) == FOUND


def test_an_offset_is_read_as_ptx_reads_it():
    octal = ARRIVE.replace("[%r2]", "[%r2+040]")
    assert _rules(BASE, COPY, COMMIT, octal, in_flight_offsets={32}) == []
    assert _rules(BASE, COPY, COMMIT, octal, in_flight_offsets={40}) == FOUND


def test_check_all_includes_the_check_and_its_allowances():
    ptx = _ptx(BASE, COPY, COMMIT, ARRIVE, WAIT0)
    assert [f.rule for f in check_all(ptx, teardown_barrier=0)] == FOUND
    assert check_all(ptx, teardown_barrier=0, in_flight_offsets={0}) == []


def test_finding_names_the_copy():
    ((finding),) = check_cp_async_handoffs(_ptx(COPY, COMMIT, WAIT0, COPY, COMMIT, ARRIVE, WAIT0))
    assert (finding.text, finding.origin_text) == (ARRIVE.strip(" \t;"), COPY.strip(" \t;"))
    assert finding.line - finding.origin == 2  # the second copy
    assert "cp.async may be in flight" in finding.describe()


def test_threads_are_checked_apart():
    """Warp 0 copies and warp 1 arrives: only a path through both roles, which no thread takes, pairs them."""
    warp = "\tmov.u32 %r1, %tid.x;\n\tshr.u32 %r3, %r1, 5;"
    roles = (
        "\tsetp.eq.b32 %p1, %r3, 0;\n\t@!%p1 bra $L_other;",
        COPY,
        "$L_other:",
        "\tsetp.eq.b32 %p2, %r3, 1;\n\t@!%p2 bra $L_done;",
        ARRIVE,
        "$L_done:",
    )
    assert _rules(warp, *roles, block=".reqntid 64, 1, 1") == []
    assert _rules(warp, *roles) == FOUND


def test_every_lane_must_wait():
    lane = "\tmov.u32 %r3, %laneid;\n\tsetp.eq.b32 %p1, %r3, 0;"
    assert _rules(lane, COPY, COMMIT, "\t@%p1 " + WAIT0.strip(), ARRIVE, block=".reqntid 32, 1, 1") == FOUND
    assert _rules(lane, "\t@%p1 " + COPY.strip(), "\t@!%p1 " + ARRIVE.strip(), block=".reqntid 32, 1, 1") == []


SYNC = "\tbar.warp.sync -1;"
ELECT = "\telect.sync %r7|%p5, -1;\n\tnot.pred %p6, %p5;"
COMMIT_UMMA = "\ttcgen05.commit.cta_group::1.mbarrier::arrive::one.shared::cluster.b64 [%r2];"


def _elected(*lines: str) -> tuple:
    return (ELECT, "\t@%p6 bra $L_skip;", *lines, "$L_skip:")


@pytest.mark.parametrize(
    "lines, found",
    [
        ((STORE, SYNC, *_elected(ARRIVE), COPY, HARDWARE), []),
        ((STORE, *_elected(ARRIVE), COPY, HARDWARE), ["cp-async-store"]),
        ((SYNC, STORE, *_elected(ARRIVE), COPY, HARDWARE), ["cp-async-store"]),
        ((STORE, SYNC, COPY, HARDWARE), ["cp-async-store"]),
        ((STORE, SYNC, ELECT, "\tbra $L_skip;", ARRIVE, "$L_skip:", COPY, HARDWARE), ["cp-async-store"]),
        ((STORE, SYNC, *_elected(COMMIT_UMMA), COPY, HARDWARE), ["cp-async-store"]),
        ((STORE, SYNC, *_elected(RELAXED), COPY, HARDWARE), ["cp-async-store"]),
        ((STORE, SYNC.replace("-1", "1"), *_elected(ARRIVE), COPY, HARDWARE), ["cp-async-store"]),
        ((COPY, COMMIT, WAIT0, SYNC, *_elected(ARRIVE)), []),
    ],
    ids=[
        "commit",
        "no-sync",
        "store-after-sync",
        "no-arrive",
        "arrive-skipped",
        "umma-commit",
        "relaxed",
        "partial-sync",
        "drained",
    ],
)
def test_a_warps_commit_hands_over_every_lanes_stores(lines, found):
    assert _rules(*lines, block=".reqntid 32, 1, 1") == found


def test_an_early_warps_commit_is_reported_once_at_its_arrive():
    ptx = _ptx(COPY, COMMIT, SYNC, *_elected(ARRIVE), WAIT_ALL, block=".reqntid 32, 1, 1")
    (finding,) = check_cp_async_handoffs(ptx)
    assert finding.rule == "cp-async" and finding.text.startswith("mbarrier.arrive")


@pytest.mark.parametrize("count", ["%r3", "-1"])
def test_group_count_must_be_a_non_negative_literal(count):
    with pytest.raises(ValueError, match="non-negative literal group count"):
        _rules(COPY, COMMIT, f"\tcp.async.wait_group {count};", ARRIVE)


# ---- against a simulator -----------------------------------------------------------------

_OPS = {"copy": COPY, "commit": COMMIT, "wait0": WAIT0, "wait1": WAIT1, "wait2": WAIT2, "all": WAIT_ALL}
_OPS |= {"hardware": HARDWARE, "arrive": ARRIVE}


def _program(rng: random.Random, size: int, depth: int = 2) -> list:
    """Nested lists of ops, ("if", then, else) and ("loop", body)."""
    out = []
    for _ in range(size):
        kind = rng.choice(["op"] * 5 + ["if", "loop"]) if depth else "op"
        if kind == "op":
            weights = (6, 6, 1, 3, 3, 1, 1, 5)
            out.append(rng.choices(list(_OPS), weights)[0])
        elif kind == "if":
            out.append(("if", _program(rng, rng.randint(1, 3), depth - 1), _program(rng, rng.randint(0, 2), depth - 1)))
        else:
            out.append(("loop", _program(rng, rng.randint(1, 3), depth - 1)))
    return out


def _emit(program: list, labels) -> list[str]:
    """The PTX lines of ``program``; each arrive writes a register of its own, which names it."""
    lines = []
    for node in program:
        n = next(labels)
        if node == "arrive":
            lines.append(ARRIVE.replace("_", f"%rd{n}", 1))
        elif isinstance(node, str):
            lines.append(_OPS[node])
        elif node[0] == "if":
            lines += [f"\t@%p1 bra $E{n};", *_emit(node[1], labels), f"\tbra $D{n};"]
            lines += [f"$E{n}:", *_emit(node[2], labels), f"$D{n}:"]
        else:
            lines += [f"$T{n}:", *_emit(node[1], labels), f"\t@%p1 bra $T{n};"]
    return lines


def _run(lines: list[str], branches: int) -> set[str]:
    """The arrives that some path of ``lines`` reaches with a copy in flight, and "ret" if one ends
    with an uncommitted copy. A path takes at most
    ``branches`` taken branches; copies are held in groups, oldest first, as the ISA describes them."""
    labels = {line[:-1]: i for i, line in enumerate(lines) if line.endswith(":")}
    early, seen = set(), set()
    work = [(0, 0, (), 0)]  # position, uncommitted copies, copies of each pending group, branches taken
    while work:
        state = work.pop()
        i, loose, groups, taken = state
        if state in seen:
            continue
        seen.add(state)
        if i == len(lines):
            early |= {"ret"} if loose else set()
            continue
        op = lines[i].strip().rstrip(";")
        if "bra " in op:
            if taken < branches:
                work.append((labels[op.split()[-1]], loose, groups, taken + 1))
            if op.startswith("bra"):
                continue
        elif op == "cp.async.wait_all" or op.startswith("cp.async.mbarrier"):
            loose, groups = 0, ()
        elif op == "cp.async.commit_group":
            loose, groups = 0, (*groups, loose)
        elif op.startswith("cp.async.wait_group"):
            groups = groups[max(len(groups) - int(op.split()[-1]), 0) :]
        elif op.startswith("cp.async"):
            loose = 1
        elif op.startswith("mbarrier.arrive") and (loose or any(groups)):
            early.add(op)
        work.append((i + 1, loose, groups, taken))
    return early


def test_matches_a_simulation_of_every_path():
    """On random branches and loops the check reports exactly what some path reaches early:
    no missed copy and no false alarm."""
    rng, outcomes = random.Random(0), {True: 0, False: 0}
    for _ in range(400):
        lines = _emit(_program(rng, rng.randint(2, 6)), iter(range(1000)))
        found = {f.text for f in check_cp_async_handoffs(_ptx(*lines))}
        assert found == _run(lines, branches=8), "\n".join(lines)
        for line in lines:
            if "\tmbarrier.arrive" in line:
                outcomes[line.strip(" \t;") in found] += 1
    assert min(outcomes.values()) > 100, outcomes  # both verdicts are exercised
