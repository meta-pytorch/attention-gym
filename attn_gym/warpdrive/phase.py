"""Check that a ``Ring(..., released_by=carrier)`` reuses a stage only after its consumers close it.

The ring has no EMPTY barrier. Its return path is one FULL handoff of the carrier: each consumer
commits the carrier after closing epoch ``e``, and each producer waits for that carrier epoch
before acquiring ``e + n``. The check adds no synchronization.

It accepts straight-line exchanges or one common loop nest. A channel may run in a subset of the
rounds if all its participants select the same subset. Everything else raises. It is not a
progress check, and it sees only annotated TMEM accesses.
"""

from __future__ import annotations

from dataclasses import dataclass

from cutlass._mlir import ir
from cutlass._mlir.dialects import arith, scf

from attn_gym.warpdrive import alias
from attn_gym.warpdrive.channels import Channel, Ring, Tma, Umma
from attn_gym.warpdrive.protocol import Event, ProtocolError, RoleTrace


def carriers(channels: dict[str, Channel], cluster) -> dict[str, str]:
    """``{ring: carrier}`` for every ``released_by`` ring, with sides and participants checked."""
    found = {}
    for name, ch in channels.items():
        if ch.released_by is None:
            continue
        where = f"channel {name}: released_by={ch.released_by!r}"
        if cluster.size != 1:
            raise ProtocolError(f"{where} needs a single-CTA kernel")
        carrier = channels.get(ch.released_by)
        if carrier is None:
            raise ProtocolError(f"{where} names no channel (have {sorted(channels)})")
        if (
            not isinstance(carrier, Ring)
            or carrier.named
            or carrier.external
            or carrier.override
            or carrier.owned_epochs
            or carrier.internal
            or isinstance(carrier.producer, Tma)
        ):
            raise ProtocolError(f"{where} needs a managed JOIN mbarrier Ring without TMA or overrides")
        for side, bound, carrier_bound, does in (
            ("consumer", ch.consumers, carrier.producers, "commit"),
            ("producer", ch.producers, carrier.consumers, "wait for"),
        ):
            if missing := {r.name for r, _ in bound} - {r.name for r, _ in carrier_bound}:
                raise ProtocolError(f"{where}: {side} {sorted(missing)} does not {does} {ch.released_by}")
        found[name] = ch.released_by
    return found


# Reading one role's trace while its regions are live


def _constant(value: ir.Value) -> int | None:
    op = value.owner
    return op.attributes["value"].value if not isinstance(op, ir.Block) and op.name == "arith.constant" else None


def _same(a: ir.Value, b: ir.Value) -> bool:
    return ir.Value.__eq__(a, b) or (_constant(a) is not None and _constant(a) == _constant(b))


def _carry(
    steps: list[tuple[tuple, ir.Value, ir.Value]], blocks: dict[int, ir.Block], depth: int = 0
) -> tuple[ir.Value, ir.Value]:
    """Collapse takes to (incoming, outgoing) SSA pairs, checking every region boundary.

    Checking Python identity alone misses a pre-loop snapshot rebuilt as a new end.
    The skipped arm must preserve the cursor and the backedge must yield the advance.
    """
    first = last = None
    i = 0
    while i < len(steps):
        where, before, after = steps[i]
        i += 1
        if len(where) > depth:
            block = blocks[where[depth][0]]
            op = block.owner.operation
            start = i - 1
            while i < len(steps) and steps[i][0][: depth + 1] == where[: depth + 1]:
                i += 1
            before, after = _carry(steps[start:i], blocks, depth + 1)
            outputs = block.operations[-1].operands
            if op.name == "scf.if":
                other = op.regions[1].blocks[0].operations[-1].operands
                # Don't read arbitrary yield operands: casting a memref would emit new IR.
                j = next(
                    (
                        use.operand_number
                        for use in after.uses
                        if use.owner.operation == block.operations[-1].operation
                        and _same(other[use.operand_number], before)
                    ),
                    None,
                )
                if j is None:
                    raise ProtocolError("branch loses its advance or changes the skipped cursor")
            else:
                if before.owner != block:
                    raise ProtocolError("loop resets the cursor instead of carrying it")
                counted = op.name == "scf.for"
                j = ir.BlockArgument(before).arg_number - int(counted)
                if j < 0 or not _same(outputs[j], after):
                    raise ProtocolError("loop backedge drops the cursor advance")
                if not counted:
                    test = op.regions[0].blocks[0]
                    if not _same(test.operations[-1].operands[j + 1], test.arguments[j]):
                        raise ProtocolError("while condition changes the cursor")
                before = op.operands[j + (3 if counted else 0)]
            after = op.results[j]
        if first is None:
            first = before
        elif not _same(last, before):
            raise ProtocolError("successive takes do not carry the same cursor")
        last = after
    return first, last


def _loaded_memref(op: ir.Operation) -> ir.Value:
    """The memref ``op`` loads from. Reading the operand invokes a DSL caster that emits IR, so
    read it in a scratch region and erase that."""
    with ir.InsertionPoint(op):
        scratch = scf.ExecuteRegionOp([])
    with ir.InsertionPoint(scratch.region.blocks.append()):
        memref = op.operands[0].value
    scratch.erase()
    return memref


def _loaded_from(op: ir.Operation, trace: RoleTrace) -> tuple:
    """The broadcast stage or kernel argument ``op`` loads from, by SSA identity. A printed name
    does not identify a value: MLIR reuses ``%argN`` in sibling regions."""
    memref = _loaded_memref(op)
    for view, handle, key in trace.phase_views:
        if ir.Value.__eq__(view, memref):
            if handle.block != op.block or handle.chan.owned_epochs:
                raise ProtocolError("released_by: unsupported work broadcast")
            return ("broadcast", handle.chan.name, key, handle.slot, handle.order)
    block = memref.owner
    if isinstance(block, ir.Block) and block.owner.operation.name == "cuda.kernel":
        return ("argument", ir.BlockArgument(memref).arg_number)
    raise ProtocolError("released_by: predicate load is not directly from a kernel argument or broadcast")


def _signature(value: ir.Value, trace: RoleTrace, indices: list[ir.Value]) -> tuple:
    """Compare uniform SSA expressions across roles, not source lines or region nesting.

    Assume kernel inputs used as metadata are immutable and a consumed broadcast
    stage supplies the same word to each role. Reject lane-local and unknown values.
    """
    op = value.owner
    if isinstance(op, ir.Block):
        j = ir.BlockArgument(value).arg_number
        if op.owner.operation.name == "cuda.kernel":
            return ("argument", j)
        for i, index in enumerate(indices):
            if ir.Value.__eq__(value, index):
                return ("iv", i)
        if op == trace.item_block:
            # Only a one-shot cursor can use the initial coordinate as the item identity.
            loop = op.owner.operation
            condition = loop.regions[0].blocks[0].operations[-1].operands[0].owner
            cursor = ir.BlockArgument(condition.operands[0]).arg_number
            if condition.attributes["predicate"].value == arith.CmpIPredicate.slt and _same(
                op.operations[-1].operands[cursor], condition.operands[1]
            ):
                return ("item", _signature(loop.operands[j], trace, indices))
        raise ProtocolError("released_by: unsupported loop-carried value in predicate")
    if op.name == "cute.memref.load":
        return ("load", _loaded_from(op.operation, trace), _signature(op.operands[1], trace, indices))
    if not op.name.startswith(("arith.", "nvvm.read.ptx.sreg.ctaid.")) and op.name != "cute.make_coord":
        raise ProtocolError(f"released_by: nonuniform or unsupported predicate operation {op.name}")
    if op.name == "arith.constant":
        return ("const", _constant(value))
    operands = tuple(_signature(v, trace, indices) for v in op.operands)
    if (
        op.name == "arith.cmpi"
        and op.attributes["predicate"].value == arith.CmpIPredicate.sgt
        and operands[1] == ("const", 0)
    ):
        return ("positive", operands[0])
    return (
        op.name,
        ir.OpResult(value).result_number,
        str(value.type),
        tuple(str(op.attributes[k]) for k in op.attributes),
        operands,
    )


@dataclass(frozen=True)
class Step:
    """One open or close of a checked channel: its event index and the branches around it."""

    index: int
    name: str
    kind: str  # "acquire", "commit", "wait" or "release"
    guard: tuple


@dataclass
class Body:
    """One role's repeated round. ``rolled``: the channel whose wait for the previous
    iteration is read as a wait at the end of that iteration."""

    loops: tuple
    steps: list[Step]
    rolled: str | None = None


def record(trace: RoleTrace) -> Body:
    """Read the live regions once and keep only the common loop template and guards."""
    for ev in trace.channel_ops():
        d = ev.data
        if d["chan"] in trace.phase_channels and (d["op"] not in ("acquire", "commit", "wait", "release") or d["span"]):
            raise ProtocolError(
                f"released_by: unsupported {d['chan']}.{d['op']} at {ev.site}; "
                "use acquire()/commit() and wait()/release()"
            )
    ops = [
        (i, ev)
        for i, ev in enumerate(trace.events)
        if ev.kind in ("open", "close") and ev.data["handle"].chan.name in trace.phase_channels
    ]
    if not ops:
        return Body((), [])
    blocks = {key: block for block, key, _ in trace._blocks}
    loop_keys = max((tuple(k for k, kind in e.where if kind == "loop") for _, e in ops), key=len)
    loops, indices = [], []
    for k in loop_keys:
        block = blocks[k]
        op = block.owner.operation
        if op.name == "scf.for":
            if _constant(op.operands[0]) != 0 or _constant(op.operands[2]) != 1:
                raise ProtocolError("released_by: need a zero-based unit-step loop")
            loops.append(("for", _signature(op.operands[1], trace, indices)))
            indices.append(block.arguments[0])
        else:
            test = op.regions[0].blocks[0]
            cond = test.operations[-1].operands[0].owner
            if isinstance(cond, ir.Block) or cond.name != "arith.cmpi" or cond.operands[0].owner != test:
                raise ProtocolError("released_by: unsupported while predicate")
            j = ir.BlockArgument(cond.operands[0]).arg_number
            if not _same(test.operations[-1].operands[j + 1], test.arguments[j]):
                raise ProtocolError("released_by: while condition changes the induction variable")
            indices.append(block.arguments[j])
            loops.append(
                (
                    "while",
                    cond.attributes["predicate"].value,
                    *(
                        _signature(v, trace, indices)
                        for v in (op.operands[j], cond.operands[1], block.operations[-1].operands[j])
                    ),
                )
            )
    prefix = tuple((k, "loop") for k in loop_keys)
    steps, drains = [], []
    for i, ev in ops:
        inside = ev.where[: len(prefix)] == prefix
        base = prefix if inside else prefix[:-1]
        if ev.where[: len(base)] != base or any(kind != "if" for _, kind in ev.where[len(base) :]):
            raise ProtocolError(f"released_by: mismatched loops at {ev.site}")
        guards = []
        for key, _ in ev.where[len(base) :]:
            block = blocks[key]
            op = block.owner.operation
            if block != op.regions[0].blocks[0]:
                raise ProtocolError(f"released_by: unsupported else arm at {ev.site}")
            guards.append(_signature(op.operands[0], trace, indices))
        handle = ev.data["handle"]
        take, close = ("acquire", "commit") if handle.producer else ("wait", "release")
        (steps if inside else drains).append(
            Step(i, handle.chan.name, take if ev.kind == "open" else close, tuple(guards))
        )
    rolled = None
    if drains:
        # wait(i-1) before any exchanges in i, plus wait(n-1) after a nonempty
        # loop, is exactly one wait at the end of each projected iteration.
        rolled = drains[0].name
        exchange = [(rolled, "wait"), (rolled, "release")]
        if (
            loops[-1][0] != "for"
            or drains[0].index < steps[-1].index
            or [(s.name, s.kind) for s in steps[:2]] != exchange
            or [(s.name, s.kind) for s in drains] != exchange
            or steps[0].guard != (("positive", ("iv", len(loops) - 1)),)
            or drains[0].guard != (("positive", loops[-1][1]),)
        ):
            raise ProtocolError(f"released_by {rolled}: expected a leading i > 0 wait and a matching n > 0 drain")
        steps = steps[2:] + [Step(s.index, s.name, s.kind, ()) for s in drains]
    for name, moves in trace.phase_steps.items():
        producer = next(s.kind == "acquire" for s in steps if s.name == name)
        for field, initial in ((1, 0), (2, int(producer))):
            try:
                entry, _ = _carry([(m[0], *m[field]) for m in moves], blocks)
                if _constant(entry) != initial:
                    raise ProtocolError("incorrect initial cursor")
            except ProtocolError as error:
                raise ProtocolError(f"{trace.role_name}: released_by {name}: {error}") from error
    return Body(tuple(loops), steps, rolled)


# Comparing roles, from plain data


@dataclass
class Exchanges:
    """Event indices of one channel's operations in a round, by role, operation and local epoch."""

    sites: dict[tuple[str, str], list[int]]
    guard: tuple
    count: int  # epochs per round

    def at(self, role: str, op: str, epoch: int) -> tuple[int, int]:
        """``(round, event index)`` of an epoch counted from round 0."""
        lap, local = divmod(epoch, self.count)
        return lap, self.sites[role, op][local]

    def next_commit(self, role: str, index: int) -> int:
        """The first epoch ``role`` commits after event ``index`` of round 0."""
        return next((k for k, site in enumerate(self.sites[role, "commit"]) if site > index), self.count)


def _exchanges(ch: Channel, bodies: dict[str, Body], roles: dict[str, alias.RoleEvents]) -> Exchanges:
    sites = {}
    schedules = set()
    for bound, take, close in ((ch.producers, "acquire", "commit"), (ch.consumers, "wait", "release")):
        for ri, _ in bound:
            role = ri.name
            body = bodies[role]
            for op in (take, close):
                steps = [s for s in body.steps if s.name == ch.name and s.kind == op]
                if not steps:
                    raise ProtocolError(f"released_by {ch.name}: missing {op} by {role}")
                order = [roles[role].events[s.index].data["handle"].order for s in steps]
                if order != sorted(order):
                    raise ProtocolError(f"released_by {ch.name}: {role} must close handles in epoch order")
                sites[role, op] = [s.index for s in steps]
                schedules.update((body.loops, s.guard, len(steps)) for s in steps)
    if len(schedules) != 1:
        raise ProtocolError(f"released_by {ch.name}: unbalanced predicate, loop or epoch count; check the final drain")
    _, guard, count = schedules.pop()
    return Exchanges(sites, guard, count)


def check(kernel, events: list[alias.RoleEvents]) -> dict[str, tuple[str, ...]]:
    """Check every ``released_by`` ring; return the TMEM regions checked for each.

    Each participating role executes the same projected round an arbitrary number of times
    (including zero). A ring that skips rounds needs a carrier that runs in each round it keeps;
    extra carrier epochs only move the producer's wait earlier. Translation by one kept round
    preserves every comparison, so the epochs of one round cover all ``e -> e + n``, including
    across work items.
    """
    released, bodies = kernel._ws_carriers, kernel._ws_phase
    names = released.keys() | released.values()
    roles = {r.name: r for r in events}
    table = {name: _exchanges(kernel._ws_chans[name], bodies, roles) for name in sorted(names)}
    loops = {body.loops for body in bodies.values() if body.steps}
    if len(loops) != 1:
        raise ProtocolError("released_by: roles must have matching loop bounds and work streams")
    repeating = bool(loops.pop())
    accesses = [
        alias.Access.from_event(kernel, r, i)
        for r in events
        for i, ev in enumerate(r.events)
        if ev.kind == "access" and ev.data["storage"][0] == "tmem"
    ]
    checked = {}
    for name, key in released.items():
        ch, ring, carrier = kernel._ws_chans[name], table[name], table[key]
        if carrier.guard and carrier.guard != ring.guard:
            raise ProtocolError(f"released_by {name}: the {key} predicate can skip a needed return")
        for consumer, _ in ch.consumers:
            for e, close in enumerate(ring.sites[consumer.name, "release"]):
                if not repeating and e + ch.n >= ring.count:
                    break  # the stage is never acquired again
                paid = carrier.next_commit(consumer.name, close)
                for producer, _ in ch.producers:
                    if carrier.at(producer.name, "wait", paid) >= ring.at(producer.name, "acquire", e + ch.n):
                        raise ProtocolError(
                            f"{name}: released_by={key!r} does not order {consumer.name}'s last access "
                            f"at epoch {e} before {producer.name} reuses epoch {e + ch.n}; "
                            f"close {name} before committing {key}, and wait for {key} before reacquiring"
                        )
        checked[name] = _check_accesses(kernel, ch, table, bodies, accesses, repeating)
    return checked


def _to_signal(events: list[Event], depth: int, start: int, stop: int) -> list[int]:
    """Events from ``start`` to ``stop``, which is in the next round if it is earlier in the trace.

    Exclude a span's ``commit(i)``/``release(i)``: it signals only on the last trip. Across a
    backedge, only include events guaranteed on that iteration's branch.
    """

    def on_path(i: int, end: int) -> bool:
        where = events[i].where
        return len(where) >= depth and events[end].where[: len(where)] == where

    if start < stop:
        path = list(range(start, stop + 1))
    else:
        path = [i for i in range(start, len(events)) if on_path(i, start)]
        path += [i for i in range(stop + 1) if on_path(i, stop)]
    return [i for i in path if events[i].data.get("once") != "last"]


def _committed(kernel, a: alias.Access, body: Body, guard: tuple) -> bool:
    """Whether a ``tcgen05.commit`` that a TMEM user waits for follows MMA access ``a`` in its round.

    Every MMA needs one, whatever else touches its region: teardown drains ``tcgen05.ld/st`` but
    not MMAs, and the last round has no next one. Only checked channels count: their consumers
    wait for every epoch, so before the teardown.
    """
    return any(
        s.kind == "commit"
        and s.index > a.index
        and s.guard in ((), guard)
        and kernel._ws_chans[s.name].producer is Umma
        and any(r.uses_tmem for r, _ in kernel._ws_chans[s.name].consumers)
        for s in body.steps
    )


def _check_seed(ch: Channel, body: Body, a: alias.Access, lead: int):
    """Check a write before the loop, which precedes the ring's first wait at event ``lead``.

    It must complete where it runs, since the loop may be empty.
    """
    events, depth = a.role.events, len(body.loops)
    where = events[a.index].where
    if a.agent != "threads":
        raise ProtocolError(
            f"released_by {ch.name}: tmem.wait_store() does not complete an MMA seed: {a.describe()}; "
            "seed with thread stores"
        )
    if (
        a.read
        or where[:depth] == events[lead].where[:depth]
        or not any(
            e.kind == "fence" and e.data["kind"] == "tmem_store" and e.where == where
            for e in events[a.index + 1 : lead]
        )
    ):
        raise ProtocolError(
            f"released_by {ch.name}: missing seed completion before the first wait: {a.describe()}; "
            "call tmem.wait_store() after the seed's stores"
        )


def _check_slots(ch: Channel, table: dict[str, Exchanges], accesses: list[alias.Access], repeating: bool):
    """Check each consumer access against the next producer access that overlaps it.

    The stage order alone is not enough: a ring with more stages than its region has slots, or
    that annotates one slot in several epochs, reuses columns before epoch ``e + n``. A consumer
    may also touch the region before its first wait. Branches are not told apart: accesses in
    exclusive arms count as if both ran.
    """
    ring, carrier = table[ch.name], table[ch.released_by]
    readers = {r.name for r, _ in ch.consumers}
    writers = {r.name for r, _ in ch.producers}
    for a in accesses:
        if a.role.name not in readers:
            continue
        # A producer access up to the last epoch waited for precedes `a` through FULL.
        unseen = sum(site < a.index for site in ring.sites[a.role.name, "wait"])
        paid = carrier.next_commit(a.role.name, a.index)
        for w in accesses:
            if w.role.name not in writers or not (a.write or w.write) or not alias._conflicts(a, w):
                continue
            # The first round whose commit after `w` is past those epochs.
            behind = unseen - ring.next_commit(w.role.name, w.index)
            lap = -(-behind // ring.count)
            if lap and not repeating:
                continue  # no later epoch touches these columns
            if carrier.at(w.role.name, "wait", paid) >= (lap, w.index):
                raise ProtocolError(
                    f"released_by {ch.name}: {w.role.name} reuses TMEM {w.storage[1]}[{w.slot}] before its wait "
                    f"for {ch.released_by} orders {a.describe()}; {w.describe()}. Wait for {ch.released_by} "
                    f"before this access, or give each stage its own slot; for a slot that alternates by round, "
                    f"unroll the loop, since branches are not told apart"
                )


def _checked_regions(ch: Channel, accesses: list[alias.Access]) -> list[tuple[str, str]]:
    """The TMEM regions ``ch`` hands over: the one with its name, and those held under both ends.

    Both sides must annotate each. A ring that carries TMEM (an MMA result or a ``tmem_store``
    payload) needs at least one; for any other ring, ``describe()`` says when none matched.
    """
    named = ("tmem", ch.name)
    held, used = [], []
    for producer, bound in ((True, ch.producers), (False, ch.consumers)):
        names = {r.name for r, _ in bound}
        used.append({a.storage for a in accesses if a.role.name in names})
        held.append(
            {a.storage for a in accesses if any(h.chan is ch and h.producer == producer for h in a.open_handles)}
        )
    regions = (held[0] & held[1]) | ({named} & {a.storage for a in accesses})
    carries_tmem = ch.producer is Umma or "tmem_store" in ch.commit_fence
    if not regions <= used[0] & used[1] or (carries_tmem and not regions):
        raise ProtocolError(
            f"released_by {ch.name}: no TMEM region is annotated on both sides, so its reuse is unchecked; "
            f"annotate each side with tmem.access() inside its {ch.name} handle, or name the region {ch.name!r}"
        )
    return sorted(regions)


def _check_accesses(
    kernel,
    ch: Channel,
    table: dict[str, Exchanges],
    bodies: dict[str, Body],
    accesses: list[alias.Access],
    repeating: bool,
) -> tuple[str, ...]:
    """Check annotated accesses to the ring's TMEM regions and return the regions' names.

    Each access must complete before the signal that hands the region over: the producer's
    commit of the ring, or the consumer's commit of the carrier. The last accesses may have no
    such signal; they must complete before the TMEM is freed. This doesn't infer disjointness or
    order other aliases.
    """
    regions = _checked_regions(ch, accesses)
    carrier = ch.released_by
    writers = {r.name for r, _ in ch.producers}
    readers = {r.name for r, _ in ch.consumers}
    for a in accesses:
        role = a.role.name
        if a.storage not in regions:
            continue
        if role not in writers | readers:
            raise ProtocolError(f"released_by {ch.name}: unbound TMEM access: {a.describe()}")
        events, body = a.role.events, bodies[role]
        writing = role in writers
        signal = ch.name if writing else carrier
        positions = table[signal].sites[role, "commit"]
        if body.rolled == ch.name:
            lead = next(i for i, ev in enumerate(events) if ev.kind == "op" and ev.data["chan"] == ch.name)
            if a.index < lead:
                _check_seed(ch, body, a, lead)
            elif a.index >= positions[0]:
                raise ProtocolError(f"released_by {ch.name}: last access after {signal}.commit: {a.describe()}")
        elif not any(h.chan is ch for h in a.open_handles):
            raise ProtocolError(f"released_by {ch.name}: last access outside its lease: {a.describe()}")
        if a.agent == "umma" and not _committed(kernel, a, body, table[ch.name].guard):
            raise ProtocolError(
                f"released_by {ch.name}: no later tcgen05.commit completes the final MMA: {a.describe()}; "
                "commit an Umma ring that has or carries released_by after it, in the same round"
            )
        pos = next((p for p in positions if p > a.index), None)
        if pos is None:
            if not body.loops:
                continue  # the stage is never acquired again, and teardown drains tcgen05.ld/st
            # A next-round signal can license reuse, but its predecessor must still
            # finish its access. Use only fences on the way to that real signal.
            pos = positions[0]
        seq = _to_signal(events, len(body.loops), a.index, pos)
        for other in accesses:
            if (
                other.storage != a.storage
                or other.role.name not in (readers if writing else writers)
                or not (a.write or other.write)
            ):
                continue
            if failure := alias._completion(a, seq, 0, len(seq) - 1, other):
                raise ProtocolError(f"released_by {ch.name}: missing completion: {failure.text}")
    _check_slots(ch, table, [a for a in accesses if a.storage in regions], repeating)
    return tuple(name for _, name in regions)
