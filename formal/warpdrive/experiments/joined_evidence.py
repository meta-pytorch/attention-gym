"""Bind the default JointGemm AB-ring sites in one reviewed sm_100a PTX artifact.

This is a static operand slice, not a PTX executor or an end-to-end admission. The
profile supplies the three loop cursor registers and descriptor ABI. Site locations
and the final whole-artifact digest deliberately fail closed on unfamiliar codegen.
See JoinedEvidence.md for reproduction, assumptions and the runtime test boundary.
"""

from __future__ import annotations

import argparse
import hashlib
import re
from collections import defaultdict
from functools import cache
from pathlib import Path

from attn_gym.warpdrive import ptx_check as ptx

from .reuse import Pointer, Value, add, address, require

DIGEST = "826ca984347ecdc2ba06b8bd15fa77be564de96568839cb374657c4112f41734"
WAIT = "mbarrier.try_wait.parity.shared.b64"
INIT = "mbarrier.init.shared.b64"
ARM = "mbarrier.arrive.expect_tx.shared.b64"
TMA = "cp.async.bulk.tensor.2d.shared::cta.global.tile.mbarrier::complete_tx::bytes.L2::cache_hint"
COMMIT = "tcgen05.commit.cta_group::1.mbarrier::arrive::one.shared::cluster.b64"
FENCE = "fence.proxy.async.shared::cta"
ARRIVE = "mbarrier.arrive.shared.b64"


def check(raw: bytes) -> list[str]:
    text = raw.decode("ascii")
    ((entry, first, body, directives),) = ptx._kernels(text)
    require("JointGemm" in entry and ".reqntid 384, 1, 1" in directives, "not default JointGemm")
    code, labels = ptx._parse(body, first, {})
    pc = {ins.line: i for i, ins in enumerate(code)}
    definitions = defaultdict(list)
    for ins in code:
        for reg in ptx._results(ins):
            definitions[reg].append(ins)

    def site(line: int, opcode: str) -> ptx._Instr:
        actual = code[pc[line]].opcode if line in pc else "<missing>"
        require(actual == opcode, f"line {line}: expected {opcode}, found {actual}")
        return code[pc[line]]

    @cache
    def value(token: str, cursor: str, stage: int) -> Value:
        def resolve(operand: str) -> Value:
            return value(operand, cursor, stage)

        if token.startswith("["):
            return address(token, resolve)
        literal = ptx._integer(token)
        if literal is not None:
            return literal
        if token == cursor:
            return stage
        if token == "__dynamic_shmem__0":
            return Pointer("smem")
        for n in (1, 3):
            if token == f"{entry}_param_{n}":
                return Pointer(f"param_{n}")
        defs = definitions[token]
        require(len(defs) == 1 and not defs[0].guard, f"ambiguous definition of {token}")
        ins = defs[0]
        args = ins.operands
        if ins.opcode in ("mov.b32", "mov.u32", "mov.b64", "cvta.param.u64"):
            return resolve(args[1])
        if ins.opcode == "shfl.sync.idx.b32" and args[2:] == ("0", "31", "-1"):
            base = resolve(args[1])
            require(base == Pointer("smem"), "shuffle source is not the uniform SMEM base")
            return base
        if ins.opcode == "shl.b32":
            x, shift = resolve(args[1]), resolve(args[2])
            require(isinstance(x, int) and isinstance(shift, int), "unresolved stage scaling")
            return (x << shift) & 0xFFFFFFFF
        if ins.opcode == "add.s32":
            return add(resolve(args[1]), resolve(args[2]), 32)
        raise ValueError(f"line {ins.line}: unsupported {token} definition: {ins.text}")

    # Audited loop headers: load L850, mma L930, cuda L1049. No role's cursor
    # may substitute for another's in the operand slice. These are not epoch proofs.
    roles = (
        ((108, 110), "%laneid", range(3)),
        ((859, 869, 878, 887), "%r716", range(128, 160)),
        ((939, 1010), "%r719", range(160, 192)),
        ((1058, 1468, 1470), "%r721", range(256, 384)),
    )
    sites = {line: (cursor, threads) for lines, cursor, threads in roles for line in lines}

    def bind(line: int, token: str, expected: tuple[Value, ...]) -> None:
        cursor, _ = sites[line]
        observed = tuple(value(token, cursor, stage) for stage in range(3))
        require(
            observed == expected, f"line {line} {token}: expected {expected}, found {observed}"
        )

    def smem(base: int, stride: int) -> tuple[Pointer, ...]:
        return tuple(Pointer("smem", base + i * stride) for i in range(3))

    full, empty = smem(0, 8), smem(24, 8)
    for line, objects, count in ((108, full, 1), (110, empty, 129)):
        addr, count_operand = site(line, INIT).operands
        bind(line, addr, objects)
        bind(line, count_operand, (count,) * 3)

    for line, objects in ((859, empty), (939, full), (1058, full)):
        ins = site(line, WAIT)
        require(ptx._blocking_wait(code, labels, pc[line]), f"line {line}: not a retrying wait")
        bind(line, ins.operands[1], objects)

    def elected(line: int) -> None:
        # Nearest branch must skip the site and rejoin immediately after it. Its
        # guard must negate the predicate from a full-warp election, with no other exit.
        index = pc[line]
        branch = max(j for j in range(index) if code[j].opcode.startswith("bra"))
        elect, negate, skip = code[branch - 2 : branch + 1]
        require(
            elect.opcode == "elect.sync"
            and elect.operands[1] == "-1"
            and negate.opcode == "not.pred"
            and elect.operands[0].endswith("|" + negate.operands[1])
            and skip.guard == (negate.operands[0], True)
            and ptx._next(code, labels, branch, True) == [index + 1]
            and not code[index].guard,
            f"line {line}: missing elected-lane issue",
        )

    _, barrier, tx = site(869, ARM).operands
    bind(869, barrier, full)
    bind(869, tx, (24576,) * 3)
    elected(869)
    for line, param, base, stride in ((878, 1, 1024, 16384), (887, 3, 50176, 8192)):
        dest, source, barrier, _ = site(line, TMA).operands
        desc = re.fullmatch(r"\[(%rd\d+), \{[^{}]+\}\]", source)
        require(desc is not None, f"line {line}: unsupported tensor map operand {source}")
        bind(line, desc[1], (Pointer(f"param_{param}"),) * 3)
        bind(line, dest, smem(base, stride))
        bind(line, barrier, full)
        elected(line)

    bind(1010, site(1010, COMMIT).operands[0], empty)
    elected(1010)
    site(1468, FENCE)
    _, barrier, count = site(1470, ARRIVE).operands
    bind(1470, barrier, empty)
    bind(1470, count, (1,) * 3)
    # All CUDA loads through release form one fall-through block; exclude side entries.
    loads = [i for i, ins in enumerate(code) if ins.opcode == "ld.shared.b16"]
    lo, hi = min(loads), pc[1470]
    require(len(loads) == 64 and max(loads) < pc[1468] < hi, "CUDA load/fence/release order")
    require(not any(lo < label <= hi for label in labels.values()), "CUDA block has side entry")
    require(
        all(not ins.guard and not ins.opcode.startswith("bra") for ins in code[lo : hi + 1]),
        "CUDA load/fence/release is not straight-line",
    )

    # Resolve role dispatch from PTX. Follow both arms of data-dependent branches;
    # this gives *possible* threads for a site, not a claim that every lane executes it.
    owners: dict[int, set[int]] = {line: set() for line in sites}
    for warp in range(12):
        lanes = ptx._lane_values(code, labels, warp)
        guards = [
            (i, lanes[ins.guard[0]], ins.guard[1])
            for i, ins in enumerate(code)
            if ins.guard and lanes.get(ins.guard[0])
        ]
        groups = defaultdict(set)
        for lane in range(32):
            decisions = tuple((i, bool(v[lane]) == sense) for i, v, sense in guards)
            groups[decisions].add(32 * warp + lane)
        for decisions, threads in groups.items():
            decided = dict(decisions)
            seen, work = set(), [0]
            while work:
                i = work.pop()
                if i not in seen:
                    seen.add(i)
                    runs = decided.get(i) if code[i].guard else True
                    work.extend(ptx._next(code, labels, i, runs))
            for line, possible in owners.items():
                if pc[line] in seen:
                    possible.update(threads)
    for line, possible in owners.items():
        _, expected = sites[line]
        require(possible == set(expected), f"line {line}: unexpected role dispatch {possible}")

    digest = hashlib.sha256(raw).hexdigest()
    require(digest == DIGEST, f"unreviewed PTX SHA-256 {digest}; refusing incomplete evidence")
    return [
        f"JointGemm sm_100a SHA-256 {digest}",
        "AB FULL SMEM +0/8/16 x1 (L108); EMPTY +24/32/40 x129 (L110); init lanes 0..2",
        "warp 4: EMPTY wait L859; elected FULL arm 24576 B L869; two elected TMA issues",
        "  A desc param_1, SMEM +1024 + 16384*stage L878; B param_3, +50176 + 8192*stage L887",
        "  both complete_tx::bytes to the same stage FULL; transfer sizes rely on host maps",
        "warp 5: FULL wait L939; elected tcgen05.commit::arrive::one to EMPTY L1010",
        "warps 8..11: FULL wait L1058; 64 b16 load sites, proxy fence L1468, EMPTY arrive 1 L1470",
        "Static operand/role binding only; no epoch, progress, ordering, or numerical proof.",
    ]


def negative_controls(raw: bytes) -> list[str]:
    """Modify PTX text in memory only. A hash-only rejection does not count as detection."""
    controls = (
        (b"%r96, 129;", b"%r96, 128;", "line 110 %r96"),
        (b"[%r50], %rd81;", b"[%r700], %rd81;", "line 887 [%r700]"),
        (b"fence.proxy.async.shared::cta;", b"// missing fence", "line 1468: expected fence"),
    )
    results = []
    for old, new, diagnostic in controls:
        require(raw.count(old) == 1, f"ambiguous negative control {old!r}")
        try:
            check(raw.replace(old, new))
        except ValueError as exc:
            require(diagnostic in str(exc), f"unexpected rejection: {exc}")
            results.append(f"negative control refused: {exc}")
        else:
            raise ValueError(f"negative control accepted: {new!r}")
    return results


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("ptx", type=Path)
    parser.add_argument("--negative-controls", action="store_true")
    args = parser.parse_args()
    try:
        raw = args.ptx.read_bytes()
        report = check(raw)
        if args.negative_controls:
            report.extend(negative_controls(raw))
    except (OSError, ValueError) as exc:
        parser.exit(1, f"not bound: {exc}\n")
    print("\n".join(report))


if __name__ == "__main__":
    main()
