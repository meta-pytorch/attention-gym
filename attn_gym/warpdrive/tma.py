"""Check TMA completion scope and byte counts against channel declarations at trace time.

Tensor loads pass ``tma_bar_ptr`` to ``cute.copy``; bulk ``cp.async.bulk`` loads pass
``mbar_ptr``. A ``CtaGroup.TWO`` tensor load completes on the pair leader's barrier from
either CTA. ``CtaGroup.ONE`` and bulk loads complete on each destination CTA's barrier.
A scope or byte-count mismatch can leave a barrier hung or complete it early.

The check records SSA values of TMA full-barrier pointers from ``handle.barrier`` and
``end.full_barrier(i)``. It follows their IR uses to ``cute_nvgpu.atom.set_value<tma_bar>``,
reads the atom kind and ``copy_bits``, and checks:

* completion scope against the channel's derived scope;
* bytes arriving per acquired stage against the bytes it arms at each physical barrier:
  ``Scope.tx``, or fewer with ``acquire(bytes=n)``. A runtime ``n`` leaves the stage unverified.

Tensor copies count once per stage only when directly in the acquiring region or its
``elect_one()`` block. Bulk copies require that ``elect_one()`` block: without it, every
active lane issues a copy. Cross-CTA counts model a matched acquisition in the declared
producer CTAs; they do not prove that runtime loop trip counts match across CTAs.

Only recognized mismatches raise. Unknown IR, atoms, pointers, dynamic loops or branches
mark the channel unverified in ``describe()``; only a fresh ``checked=True`` trace warns.
IR inspection avoids DSL value casters because calling them emits ops. No user-code changes are required.
"""

from __future__ import annotations

import re
from dataclasses import dataclass, field

from cutlass._mlir import ir

from attn_gym.warpdrive.cluster import LEADER
from attn_gym.warpdrive.protocol import ProtocolError

SET_VALUE = "cute_nvgpu.atom.set_value"
MAKE_EXEC = "cute_nvgpu.atom.make_exec_tma"
MAKE_ATOM = "cute.make_atom"
BULK_G2S = "!cute_nvgpu.atom.bulk_copy_g2s<"
COPY = "cute.copy"
ELECT = "nvvm.elect.sync"
# TiledTmaLoadEnum spelling -> (CtaGroup, multicast)
KINDS = {
    "sm_90": ("ONE", False),
    "sm_100_2sm": ("TWO", False),
    "sm_90_multicast": ("ONE", True),
    "sm_100_2sm_multicast": ("TWO", True),
}


# Per-trace side tables populated by helpers during device tracing (single-threaded;
# cleared by begin_roles via clear_trace_maps):
# - _MASKS: Cluster.multicast mask SSA hash or ("const", bits) -> multicast mode.
# - _SPLITS: TiledTma device CopyAtom SSA hash -> descriptor num_multicast factor.
_MASKS: dict = {}
_SPLITS: dict[int, int] = {}


def record_multicast_mask(mask, mode: str) -> None:
    """Record a mask ``Cluster.multicast`` built for ``mode``."""
    _MASKS.setdefault(_mask_key(mask.ir_value()), mode)


def record_multicast_split(atom, split: int) -> None:
    """Record a device TMA ``CopyAtom``'s ``num_multicast`` descriptor split for byte checks."""
    if type(split) is not int or split < 1:
        raise ValueError(f"TMA multicast split must be a positive int, got {split!r}")
    for val in atom.__extract_mlir_values__():
        _SPLITS[hash(val)] = split


def _mask_key(value) -> int | tuple[str, int | None]:
    owner = value.owner
    key = hash(value)
    if getattr(owner, "name", None) == "arith.constant":
        # A constant mask is rematerialized at each use, so it is known by its bits.
        key = ("const", _constant_bits(owner))
    return key


def _constant_bits(op) -> int | None:
    val = op.attributes["value"].value if "value" in op.attributes else None
    return val & 0xFFFF if isinstance(val, int) and not isinstance(val, bool) else None


def clear_trace_maps() -> None:
    _MASKS.clear()
    _SPLITS.clear()


@dataclass
class TmaUse:
    """A full-barrier pointer handed to user code, or an armed stage with no such use."""

    chan: object
    value: object | None  # the pointer's ir.Value; None when no pointer was taken
    site: str
    handle: object | None  # the HandleRecord of the acquired stage; None for end.full_barrier
    opted_out: bool = False  # taken inside unchecked("tma"): its copies are not checked
    carried: bool = False  # taken from a handle that a loop or branch reassigned
    other_user: str | None = None  # an op besides TMA copies that takes the pointer
    # (copies, set_value ops, problem), captured at close while the region is live.
    # Walking a region after the tracer discards it is unsafe.
    result: tuple | None = None


@dataclass
class TmaReport:
    """Per-channel TMA check results shown by ``describe()``."""

    copies: set = field(default_factory=set)  # sites of verified copies
    groups: set = field(default_factory=set)
    stage_bytes: set = field(default_factory=set)
    unverified: list = field(default_factory=list)
    opted_out: bool = False

    @property
    def verdict(self) -> str:
        """TMA verdict: ``"verified"``, ``"unverified"``, ``"opted out"`` or ``"no copies"``."""
        if self.unverified:
            return "unverified"
        if self.copies:
            return "verified"
        return "opted out" if self.opted_out else "no copies"

    def status(self, fmt_sites=None) -> str:
        """Format the verdict with byte counts and copy sites, or reasons it is unverified.

        ``fmt_sites`` joins copy sites; the default sorts and comma-separates them.
        """
        match self.verdict:
            case "unverified":
                return f"unverified ({'; '.join(dict.fromkeys(self.unverified))})"
            case "opted out":
                return "opted out (unchecked)"
            case "no copies":
                return "no TMA copies traced"
        groups = "/".join(_atom_label(g) for g in sorted(self.groups))
        nbytes = ", ".join(str(b) for b in sorted(self.stage_bytes)) or "not counted"
        sites = (fmt_sites or (lambda s: ", ".join(sorted(s))))(self.copies)
        partial = "; some barriers opted out" if self.opted_out else ""
        return f"verified {groups}, {nbytes} B/stage per CTA @ {sites}{partial}"


@dataclass
class _Copy:
    site: str
    group: str  # the CTA group whose barrier the bytes complete on ("ONE" for a bulk copy)
    nbytes: int | None  # None: not countable (dynamic layout or unparsed type)
    in_stage_region: bool  # issued in the region that acquired the stage (runs once per stage)
    bulk: bool = False  # a cp.async.bulk (non-tensor) load
    whole_warp_issues: int = 0  # provable bulk issues (32 lanes x executions per acquired stage)
    # Mask mode: "m" or "n" from Cluster.multicast, "?" if unknown, None if not multicast.
    multicast: str | None = None


@dataclass
class _Stage:
    """Barrier uses of one acquired stage, for a bulk-byte lower bound or a complete byte total."""

    use: TmaUse
    copies: list = field(default_factory=list)
    incomplete: list = field(default_factory=list)  # why the byte total may be partial
    opted_out: bool = False  # a barrier of this stage was taken inside unchecked("tma")


def required_group(chan, cluster) -> str | None:
    """The CTA group a TMA load into ``chan`` must use (None: either works)."""
    if not cluster.pair:
        return "ONE"
    if chan.derived_scope.tx_ctas > 1:
        return "TWO"  # both CTAs' bytes complete on the leader's barrier
    leaders = set(cluster.ctas(LEADER))
    if all(set(cluster.ctas(ri.cta)) <= leaders for ri, _ in [*chan.producers, *chan.consumers]):
        return None  # leader-only on both sides: a 2-CTA load also lands on the leader
    return "ONE"


def stage_closed(trace, handle) -> None:
    """Analyze the barrier uses of one TMA stage when its handle closes."""
    uses = [use for use in trace.tma_bars if use.handle is handle]
    for use in uses:
        if use.result is None:
            use.result = _copies(use, trace.root)
    if not uses and handle.chan.checks_tma and handle.chan.scope.tx and handle.closed_op != "retire":
        opted_out = trace.opt_out("tma", f"{handle.what} at {handle.site}")
        trace.tma_bars.append(TmaUse(handle.chan, None, handle.site, handle, opted_out))


def check_role(trace, cluster, reports: dict) -> None:
    """Check all TMA barrier uses traced in one role.

    Check each recognized copy's CTA group. Reject a stage if its proven whole-warp bulk
    bytes exceed the arm, even when other copies are unknown. Require an exact byte match
    only when accounting is complete; otherwise mark the channel unverified.
    """
    stages: dict[object, _Stage] = {}
    partial_chans: dict[str, str] = {}  # channel -> why its per-stage totals may be partial
    opted_out_chans: set[str] = set()  # end.full_barrier() taken inside unchecked("tma")
    reached = []
    # Channels with a ``bytes=`` stage. Those without keep their verdict despite the doubts checked here.
    handles = [ev.data["handle"] for ev in trace.events if ev.kind == "open"]
    sized = {rec.chan.name for rec in handles if rec.stage_bytes is not None}
    for use in trace.tma_bars:
        report = reports.setdefault(use.chan.name, TmaReport())
        stage = None
        if use.handle is not None:
            stage = stages.setdefault(use.handle, _Stage(use))
        copies, ops, problem = use.result or _copies(use, trace.root)
        reached.extend(ops)
        elsewhere = use.carried and use.chan.name in sized  # the copies may land in another stage
        if elsewhere or (use.other_user and use.chan.name in sized):
            problem = f"the barrier taken at {use.site} " + (
                "comes from a handle that a loop or branch reassigned"
                if elsewhere
                else f"is also used by {use.other_user}"
            )
            partial_chans.setdefault(use.chan.name, problem)
        if use.opted_out:
            report.opted_out = True
            if stage is not None:
                stage.opted_out = True
            else:
                opted_out_chans.add(use.chan.name)
            continue
        if problem is None and not copies:
            problem = f"barrier taken at {use.site} reaches no recognized TMA copy"
        if problem is not None:
            report.unverified.append(problem)
            if stage is not None:
                stage.incomplete.append(problem)
            else:
                partial_chans.setdefault(use.chan.name, problem)
        need = required_group(use.chan, cluster)
        modes = use.chan.producer.multicast
        for cp in copies:
            if need is not None and cp.group != need:
                raise ProtocolError(_group_message(trace.role_name, use, cp, need, cluster))
            if cp.multicast is not None and (not modes or cp.multicast not in (*modes, "?")):
                raise ProtocolError(_multicast_message(trace.role_name, use, cp))
            if cp.multicast == "?":
                report.unverified.append(f"multicast copy at {cp.site} takes a mask not from Cluster.multicast")
            report.groups.add("bulk" if cp.bulk else cp.group)
            report.copies.add(cp.site)
        if stage is not None:
            if not elsewhere:
                stage.copies.extend(copies)
        else:  # end.full_barrier(i): stage unknown, so totals of every stage may be partial
            reason = f"end.full_barrier() copy at {use.site}"
            partial_chans.setdefault(use.chan.name, reason)
            report.unverified.append(reason)
    if not stages:
        return
    untracked = _untracked_tma_copies(trace.root, reached)
    conditional_acquires = {
        ev.data["handle"] for ev in trace.events if ev.kind == "open" and any(kind == "if" for _, kind in ev.where)
    }
    # An extra stage in one CTA also shifts the later stages of the others.
    shifted = sized & {rec.chan.name for rec in conditional_acquires}
    for rec, stage in stages.items():
        use = stage.use
        report = reports[use.chan.name]
        armed = _armed_bytes(rec)
        why = ["bytes= is known only at run time"] if armed is None else []
        why += stage.incomplete
        if use.chan.name in partial_chans:
            why.append(partial_chans[use.chan.name])
        if untracked:
            why.append(untracked)
        whole_warp = [cp for cp in stage.copies if cp.whole_warp_issues]
        if whole_warp:
            want = use.chan.scope.tx if armed is None else armed
            issued = sum(
                cp.whole_warp_issues * cp.nbytes for cp in whole_warp if cp.nbytes is not None and cp.multicast != "?"
            )
            sites = ", ".join(dict.fromkeys(cp.site for cp in whole_warp))
            if issued > want:
                raise ProtocolError(
                    f"{trace.role_name}: at {sites} every lane issues a bulk copy to channel {use.chan.name}: "
                    f"at least {issued} bytes exceeds the {want} {'allowed' if armed is None else 'armed'} per CTA; "
                    "use elect_one() for a single issuer"
                )
            why.append(f"the bulk copy at {sites} sits outside elect_one(), so every lane issues it")
        if use.chan.name in shifted:  # another CTA may multicast here even if this stage's copies do not
            multicast = bool(use.chan.producer.multicast)
        else:
            multicast = any(cp.multicast for cp in stage.copies)
        if (rec in conditional_acquires or use.chan.name in shifted) and (
            use.chan.derived_scope.tx_ctas > 1 or multicast
        ):
            why.append("a conditional acquire may omit CTAs whose copies contribute to the same barrier")
        if any(cp.multicast == "?" for cp in stage.copies):
            why.append("unknown multicast destinations")
        if any(cp.multicast and not cp.bulk and cp.nbytes is None for cp in stage.copies):
            why.append("unknown tensor multicast descriptor split or copy layout")
        if any(cp.nbytes is None or not cp.in_stage_region for cp in stage.copies):
            why.append("a copy sits in a nested loop/branch or has a dynamic layout")
        if why:
            report.unverified.append(f"bytes of {rec.what} at {rec.site}: {why[0]}")
        if why or stage.opted_out or use.chan.name in opted_out_chans:
            continue
        report.stage_bytes.update(_check_stage_bytes(trace.role_name, stage, cluster))


def _armed_bytes(rec) -> int | None:
    """The bytes a stage arms on each full barrier, or None if they are known only at run time."""
    scope = rec.chan.scope
    if rec.stage_bytes is None:
        return scope.tx
    return rec.stage_bytes * scope.tx_ctas if isinstance(rec.stage_bytes, int) else None


def _check_stage_bytes(role: str, stage: _Stage, cluster) -> set[int]:
    """Check exact credits at each armed barrier; report payload per destination CTA as in Tma(tx_bytes)."""
    use = stage.use
    placement = next(ri.cta for ri, _ in use.chan.producers if ri.role == use.handle.role)
    issuers = cluster.ctas(placement)
    armed = use.chan.scope.full_ctas or issuers
    arrivals = dict.fromkeys(armed, 0)
    landed = {}
    for cp in stage.copies:
        for src in issuers:
            destinations = cluster.line(src, cp.multicast) if cp.multicast else (src,)
            for dst in destinations:
                bar = cluster.group(dst)[0] if cp.group == "TWO" else dst
                arrivals[bar] = arrivals.get(bar, 0) + cp.nbytes
                landed[dst] = landed.get(dst, 0) + cp.nbytes
    for bar, got in arrivals.items():
        want = _armed_bytes(use.handle) if bar in armed else 0
        if got != want:
            raise ProtocolError(_bytes_message(role, use, stage.copies, bar, got, want))
    return set(landed.values())


def _whole_warp_issues(block: ir.Block, stage: ir.Block, root: ir.Block) -> int:
    """Count bulk issues per acquire; enclosing loops choose stages, not copies per stage."""
    issues = 32  # roles start on whole warps
    inside_stage = True
    while True:
        if block == stage:
            inside_stage = False
        if block == root:
            return 0 if inside_stage else issues
        op = block.owner.operation
        if op.name != "scf.for" or "unsignedCmp" in op.attributes:
            return 0
        lower, upper, step = op.operands[:3]
        if ir.Value.__eq__(lower, upper):  # DSL integer equality would emit a comparison op
            return 0
        bounds = []
        for value in (lower, upper, step):
            owner = value.owner
            if isinstance(owner, ir.Block):
                if inside_stage or owner.owner.operation.name != "cuda.kernel":
                    return 0  # unknown trips per stage, or a possibly divergent loop
                bounds.append(None)  # a kernel argument is uniform across the warp
            elif owner.operation.name == "arith.constant":
                bounds.append(owner.attributes["value"].value)
            else:
                return 0
        lo, hi, stride = bounds
        if (lo is not None and hi is not None and lo >= hi) or (stride is not None and stride <= 0):
            return 0
        if inside_stage:
            issues *= (hi - lo + stride - 1) // stride
        block = op.block


def _copies(use: TmaUse, root: ir.Block) -> tuple[list[_Copy], list, str | None]:
    """Return recognized copies, reached ``set_value`` ops, and a reason if accounting is incomplete."""
    copies, ops = [], []
    if use.value is None:
        return (
            [],
            [],
            f"no TMA copy completes on a barrier taken from the layer for {use.handle.what} at {use.site} (raw pointer?)",
        )
    try:
        operands = list(use.value.uses)
    except (AttributeError, KeyError, IndexError, ValueError, RuntimeError) as e:
        return copies, ops, f"cannot inspect barrier uses at {use.site}: {type(e).__name__}: {e}"
    problem = None
    for operand in operands:
        try:
            op = operand.owner.operation
            if not _is_tma_bar(op):
                use.other_user = op.name
                continue
            ops.append(op)
            kind = _kind(op)
            if kind is None:
                problem = f"unrecognized TMA atom {str(op.results[0].type)[:60]!r}"
                continue
            group, multicast, bulk, split = kind
            copy_bits = re.search(r"copy_bits = (\d+)", str(op.results[0].type))
            found, others = _copy_ops(op)
            if others:
                problem = f"the TMA atom of the barrier taken at {use.site} is also used by {others[0]}"
            for copy_op in found:
                mode, override = _multicast_fields(copy_op) if multicast else (None, False)
                nbytes = _copy_bytes(copy_op, copy_bits, bulk, None if override else split)
                region = use.handle.block if use.handle is not None else None
                elected = _elect_parent(copy_op)
                direct = region is not None and copy_op.block == region
                in_stage = (region is not None and elected is not None and elected == region) or (direct and not bulk)
                issues = _whole_warp_issues(copy_op.block, region, root) if bulk and region is not None else 0
                copies.append(_Copy(use.site, group, nbytes, in_stage, bulk, issues, mode))
        except (AttributeError, KeyError, IndexError, ValueError, RuntimeError) as e:
            problem = f"cannot inspect the IR at {use.site}: {type(e).__name__}: {e}"
    return copies, ops, problem


def _is_tma_bar(op) -> bool:
    return op.name == SET_VALUE and "<tma_bar>" in str(op.attributes["field"])


def _untracked_tma_copies(root, reached: list) -> str | None:
    """Report copies using barriers the layer did not supply, or None.

    Their bytes may still complete on a layer channel. Inspect only op names and attributes.
    """
    try:
        found = []

        def walk(block):
            for op in block.operations:
                op = op.operation
                if _is_tma_bar(op):
                    found.append(op)
                for region in op.regions:
                    for b in region.blocks:
                        walk(b)

        walk(root)
        extra = sum(1 for op in found if not any(op == r for r in reached))
    except (AttributeError, KeyError, ValueError, RuntimeError) as e:
        return f"cannot scan the role's TMA copies: {type(e).__name__}"
    return f"{extra} TMA copy(ies) use a barrier the layer did not hand out" if extra else None


def _kind(set_value) -> tuple[str, bool, bool, int | None] | None:
    """Return ``(CTA group, multicast, bulk, descriptor split)`` for a tensor or bulk G2S atom.

    Follow ``set_value`` to the base atom. Bulk copies complete at the barrier offset in
    the issuing CTA, or every masked CTA, like ``CtaGroup.ONE`` tensor loads.
    """
    op = set_value
    while op.name == SET_VALUE:  # earlier fields set on the same atom
        op = op.operands[0].owner.operation  # atom-typed values have no DSL caster
    if op.name == MAKE_ATOM and str(op.results[0].type).startswith(BULK_G2S):
        return "ONE", "mcast = true" in str(op.results[0].type), True, 1
    if op.name != MAKE_EXEC:
        return None
    atom = op.operands[0]
    kind = re.match(r"!cute_nvgpu\.atom\.non_exec_tiled_tma_load<(\w+),", str(atom.type))
    if not kind or kind.group(1) not in KINDS:
        return None
    group, multicast = KINDS[kind.group(1)]
    # CuTeDSL omits num_multicast from device atom types across @cute.kernel (NVIDIA/cutlass#4067).
    # Raw multicast tensor atoms stay unverified unless carried via TiledTma / wrap_tma.
    return group, multicast, False, _SPLITS.get(hash(atom)) if multicast else 1


def _atom_label(group: str) -> str:
    return "cp.async.bulk" if group == "bulk" else f"CtaGroup.{group}"


def _elect_parent(copy_op):
    """Return the enclosing block of a copy directly inside ``elect_one()``, else None.

    One lane per warp issues it once per execution of that block.
    """
    owner = copy_op.block.owner.operation
    if owner.name == "scf.if" and owner.operands[0].owner.operation.name == ELECT:
        return owner.block
    return None


def _multicast_fields(copy_op) -> tuple[str, bool]:
    """The mask mode and whether an explicit descriptor pointer replaces the atom's box."""
    mode, override = None, False
    op = copy_op.operands[0].owner.operation
    while op.name == SET_VALUE:
        field = str(op.attributes["field"])
        if mode is None and "<mcast_mask>" in field:
            mode = _MASKS.get(_mask_key(op.operands[1]), "?")
        if "<tma_descriptor_ptr>" in field:
            override = True
        op = op.operands[0].owner.operation
    return mode or "?", override


def _copy_ops(set_value) -> tuple[list, list[str]]:
    """``cute.copy`` ops consuming this exec atom, through any later ``set_value`` fields, and the
    names of its other users, such as the copy that ``unroll_factor`` lowers to."""
    out, others, frontier = [], [], [set_value]
    while frontier:
        op = frontier.pop()
        for operand in op.results[0].uses:
            user = operand.owner.operation
            if user.name == COPY:
                out.append(user)
            elif user.name == SET_VALUE:
                frontier.append(user)
            else:
                others.append(user.name)
    return out, others


def _copy_bytes(copy_op, copy_bits, bulk: bool, split: int | None) -> int | None:
    """Bytes one issuer delivers to each destination, or None if unknown.

    The SMEM destination must contain whole copy_bits boxes. A multicast tensor descriptor
    splits each box across ``split`` issuers; a bulk instruction always sends all its bytes.
    """
    if not split or (copy_bits is None and not bulk):
        return None
    if "operandSegmentSizes" not in copy_op.attributes or list(copy_op.attributes["operandSegmentSizes"]) != [
        1,
        1,
        1,
        0,
    ]:
        return None
    # Avoid copy_op.operands[2]: CuTeDSL's !cute.memref value caster emits cute.get_iter at the
    # current insertion point, breaking SSA dominance when the copy lives in a nested region.
    # Ask for the generic form the pattern reads. str() gets there by verifying the unfinished
    # kernel, failing and falling back, which took about 10 ms per copy
    # on a Grace CPU (CuTeDSL 4.8.1, 2026-12).
    text = copy_op.get_asm(print_generic_op_form=True)
    dst = re.search(r'!cute\.memref<([a-z]+)(\d+)\w*, smem[^"]*"([^"]*)">\) -> \(\)\s*$', text)
    if dst is None:
        return None
    size = _shape_size(dst.group(3).split(":")[0])
    if size is None:
        return None
    bits = int(dst.group(2)) * size
    box = int(copy_bits.group(1)) if copy_bits is not None else 8
    return bits // (8 * split) if box and bits % box == 0 and box % (8 * split) == 0 else None


def _shape_size(text: str) -> int | None:
    """Product of extents in a CuTe shape string; None if dynamic or unrecognized."""
    if "?" in text:
        return None
    tokens = re.findall(r"\(|\)|\d+", text)
    pos = 0

    def parse():
        nonlocal pos
        tok = tokens[pos]
        pos += 1
        if tok != "(":
            return int(tok)
        size = 1
        while tokens[pos] != ")":
            size *= parse()
        pos += 1
        return size

    try:
        return parse()
    except (IndexError, ValueError):
        return None


def _group_message(role: str, use: TmaUse, cp: _Copy, need: str, cluster) -> str:
    chan = use.chan
    if cp.bulk:
        where = "each masked CTA's" if cp.multicast else "the issuing CTA's"
        what = f"a cp.async.bulk copy, which completes on {where} barrier"
    else:
        what = f"a CtaGroup.{cp.group} atom"
    head = (
        f"{role}: the TMA copy at {cp.site} completes on channel {chan.name}'s full barrier with "
        f"{what}, but {chan.name} needs CtaGroup.{need}: "
    )
    if cluster.size == 1:
        why = "a 2-CTA load in a single-CTA kernel completes on a peer CTA's barrier"
    elif need == "TWO":
        why = (
            f"{chan.name} is pair-scoped, so its full barrier lives in the leader, which arms "
            "the bytes of both CTAs' copies; a copy that completes in the peer "
            "completes on the peer's own barrier, which nobody waits on, and the leader hangs"
        )
    else:
        why = (
            f"{chan.name} is CTA-local (each CTA arms its own barrier); "
            "a CtaGroup.TWO copy from the peer completes on the leader's barrier instead"
        )
    if cp.bulk:
        fix = "use a tensor TMA atom built with self.cluster.cta_group"
    elif need == "TWO" or cluster.size == 1:
        fix = "build the atom's op with self.cluster.cta_group"
    else:
        fix = "build the atom's op with CtaGroup.ONE"
    return f"{head}{why}; {fix}"


def _multicast_message(role: str, use: TmaUse, cp: _Copy) -> str:
    chan = use.chan
    modes = chan.producer.multicast
    along = "" if cp.multicast == "?" else f" along {cp.multicast}"
    declared = f"declares multicast={modes}" if modes else "declares no multicast"
    return (
        f"{role}: the TMA copy at {cp.site} is multicast{along} into channel {chan.name}, but "
        f"its Tma {declared}: consumers in the CTAs the copy reaches would not release this "
        f"CTA's stage, so it could be overwritten while they read it; declare "
        f"Tma(..., multicast=...) with the copy's mode"
    )


def _bytes_message(role: str, use: TmaUse, copies: list, bar: int, got: int, want: int) -> str:
    chan, rec = use.chan, use.handle
    sites = ", ".join(dict.fromkeys(cp.site for cp in copies))
    if want == 0:
        effect = "is never armed"
    elif got < want:
        effect = "never completes (hang)"
    else:
        effect = "completes before every copy lands"
    ctas = chan.derived_scope.tx_ctas
    per_cta, rem = divmod(got, ctas)
    overridden = chan.override and "tx" in chan.override
    detail = ""
    if ctas > 1 and not rem and want and not overridden:
        detail = f" (the copies deliver {per_cta} bytes per CTA, but the layer arms {want // ctas} per CTA)"
    if overridden:
        fix = "fix the tx override or the copies"
    elif rec.stage_bytes is not None:
        over = f"declare Tma({per_cta}) and " if per_cta > chan.producer.tx_bytes else ""
        fix = f"{over}pass bytes={per_cta} or fix the copies"
    else:
        fix = f"declare Tma({per_cta}) or fix the copies"
    return (
        f"{role}: {rec.what} opened at {rec.site}: the TMA copies at {sites} deliver {got} "
        f"bytes, but the layer arms {want} (channel {chan.name}, Tma({chan.producer.tx_bytes})), "
        f"so the stage's full barrier in CTA rank {bar} {effect}{detail}; {fix}"
    )
