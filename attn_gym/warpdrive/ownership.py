"""Verify epoch ownership on channels whose epochs have owners.

Those are the channels with a round-robin side or exclusive consumers. Verification requires
acquires, waits and skips to be static per work item or launch. Every epoch needs one member of
its rotating group and every joined end. Exclusive consumers instead skip epochs they do not
own. A static violation raises; dynamic sequences stay unverified.

A verdict also names the first wait whose parity test is exact only behind a rendezvous. A
wait of epoch ``e`` is exact once epoch ``e - n`` was filled, which the waiter saw itself only
if its previous wait was of epoch ``e - n`` or later (``docs/warpdrive/channels.md``).
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Literal

from attn_gym.warpdrive.channels import SIDES, RoundRobin, Sharing
from attn_gym.warpdrive.protocol import ProtocolError

OwnershipStatus = Literal["verified", "requires rendezvous", "unverified"]


@dataclass(frozen=True)
class OwnershipReport:
    """Epoch-ownership verdict and detail text for one channel."""

    verdict: OwnershipStatus
    detail: str


def check(kernel, epoch_seqs: dict) -> dict[str, OwnershipReport]:
    """Each owned-epoch channel's report, by channel name. ``epoch_seqs`` maps
    ``(channel, role instance)`` to that role's ``RoleTrace.epoch_sequence``."""
    persistent = any(st.schedule.persistent for st in kernel._ws_streams.values())
    reports = {}
    for name, ch in kernel._ws_chans.items():
        if ch.owned_epochs:
            reports[name] = _epoch_ownership(name, ch, epoch_seqs, persistent)
    return reports


def _epoch_ownership(name: str, ch, epoch_seqs: dict, persistent: bool) -> OwnershipReport:
    """``check``'s report for one channel."""
    if not any(isinstance(ch.sharing(side), RoundRobin) for side in SIDES):
        joined = [side for side in SIDES if ch.sharing(side) is Sharing.JOIN]
        if not joined:
            return OwnershipReport("unverified", "unverified (both sides take turns)")
        # Legacy rings may override the barrier count and drive it from fewer joining ends.
        if len(ch.bound(joined[0])) != 1:
            return OwnershipReport("unverified", f"unverified (several joining {joined[0]}s)")
    walks = {side: [(ri.name, *ch.epoch_walk(side, ri)) for ri, _ in ch.bound(side)] for side in SIDES}
    traced = {who: epoch_seqs[(name, who)] for side in SIDES for who, _, _ in walks[side]}
    dynamic = [seq for seq in traced.values() if isinstance(seq, str)]
    if dynamic:
        return OwnershipReport("unverified", f"unverified ({dynamic[0]})")
    if len({per_item for per_item, _ in traced.values()} - {None}) > 1:
        return OwnershipReport(
            "unverified", "unverified (some roles use it once per work item, others once per launch)"
        )
    per_item = any(scope for scope, _ in traced.values())
    unit = "work item" if per_item else "launch"
    seqs = {who: seq for who, (_, seq) in traced.items()}
    continues = persistent and per_item  # each end carries on into the next work item

    producers = walks["producer"]
    acquired = {who: sum(op == "acquire" for op, _ in seqs[who]) for who, _, _ in producers}
    # Count the logical epochs once: either the rotating group or one of the joining ends.
    total = (
        sum(acquired[who] for who, _, step in producers if step > 1)
        if ch.turns("producer") > 1
        else acquired[producers[0][0]]
    )
    retired_by = {}
    for who, start, step in producers:
        epochs = range(start, total, step)
        count = acquired[who]
        if count < len(epochs):
            e = epochs[count]
            if step == 1:
                raise ProtocolError(
                    f"channel {name}: joining producer {who} does not acquire epoch {e} of {total} per {unit}"
                )
            raise ProtocolError(
                f"channel {name}: epoch {e} of {total} per {unit} is acquired by no producer; "
                "round-robin producers take epochs j, j + k, ... in turn, so their acquires "
                "must add up to every epoch once"
            )
        if step == 1 and count > total:
            raise ProtocolError(
                f"channel {name}: joining producer {who} acquires {count} epochs per {unit}, expected {total}"
            )
        # A retire records the handle's local acquire ordinal, not the channel epoch.
        retired_by[who] = {start + order * step for op, order in seqs[who] if op == "retire"}
    retired = set().union(*retired_by.values())
    for who, start, step in producers:
        if any(e % step == start and e not in retired_by[who] for e in retired):
            raise ProtocolError(
                f"channel {name}: producers must agree on which epochs are retired; "
                f"{who} does not retire every such epoch it acquires"
            )
    producer = " and ".join(acquired)

    def verb(word):  # agrees with ``producer``
        return word if len(acquired) > 1 else f"{word}s"

    if continues:
        for who, _, step in producers:
            count = acquired[who]
            if step > 1 and count * step != total:
                raise ProtocolError(
                    f"channel {name}: {who} acquires {count} of the {total} epochs per "
                    f"{unit}; a round-robin producer continues into the next item, so each "
                    f"of the {step} instances must take {total} / {step}"
                )
    shared = ch.exclusive or ch.turns("consumer") > 1
    owners: list[list[str]] = [[] for _ in range(total)] if shared else []
    waited = {who: [] for who, _, _ in walks["consumer"]}
    blind = None  # (consumer, epoch) of the first wait that needs a rendezvous
    for who, start, step in walks["consumer"]:
        e, seen = start, -1  # the next epoch; the last one this consumer waited for
        for op, count in seqs[who]:
            if op == "wait":
                if e >= total or e in retired:
                    raise ProtocolError(
                        f"channel {name}: {who} waits on epoch {e}, but {producer} "
                        + (
                            f"{verb('retire')} it unpublished"
                            if e in retired
                            else f"{verb('fill')} only {total} per {unit}"
                        )
                    )
                if ch.exclusive or step > 1:
                    owners[e].append(who)
                waited[who].append(e)
                if e - ch.n > seen and blind is None and not ch.named:
                    blind = (who, e)
                seen = e
                e += step
            else:  # a skip
                e += count
        # The next item's first wait follows this item's last one.
        mine = waited[who]
        if continues and mine and mine[0] + total - mine[-1] > ch.n and not ch.named:
            blind = blind or (who, mine[0] + total)
        # A persistent role continues into the next item: it must cover every epoch.
        if (step == 1 and e > total) or (continues and e - start != total):
            raise ProtocolError(
                f"channel {name}: {who} advances {e - start} epochs per {unit} ("
                + ("waits and skips" if step == 1 else f"{step} per wait")
                + f"), but {producer} {verb('acquire')} {total}"
            )
        if step == 1 and not ch.exclusive:
            # Each joiner owes its own wait; a rotating peer cannot supply that arrival.
            missing = next((i for i in range(e, total) if i not in retired), None)
            if missing is not None:
                raise ProtocolError(
                    f"channel {name}: joining consumer {who} does not wait on epoch {missing} of {total} per {unit}"
                )
    bad = next(((e, o) for e, o in enumerate(owners) if len(o) != 1 and e not in retired), None)
    if bad is not None:
        e, o = bad
        who = "no consumer" if not o else " and ".join(o)
        rule = (
            "each epoch of an exclusive ring has exactly one owner, which the other consumers skip()"
            if ch.exclusive
            else "round-robin consumers take epochs j, j + k, ... in turn, so their waits "
            "must add up to every epoch once"
        )
        raise ProtocolError(f"channel {name}: epoch {e} of {total} per {unit} is waited by {who}; {rule}")
    # A retire consumes an empty credit without publishing anything to release.
    # The next acquire of that physical slot is one ring lap later, possibly in a later item.
    for e in sorted(retired):
        if continues or e + ch.n < total:
            raise ProtocolError(
                f"channel {name}: retired epoch {e} has no consumer to release slot {e % ch.n}; "
                f"epoch {e + ch.n} cannot acquire it again"
            )
    counts = {}
    if ch.turns("producer") > 1:
        counts.update(acquired)
    if ch.turns("consumer") > 1 or ch.exclusive:
        counts.update((who, len(mine)) for who, mine in waited.items())
    share = ", ".join(f"{who} {count}" for who, count in counts.items())
    detail = f"verified: {total - len(retired)} epochs per {unit} ({share})"
    if blind is not None:
        who, e = blind
        detail += (
            f"; {who}'s wait of epoch {e} is exact only after epoch {e - ch.n} was "
            "filled, which it did not observe: order it with a rendezvous"
        )
        return OwnershipReport("requires rendezvous", detail)
    return OwnershipReport("verified", detail)
