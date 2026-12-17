"""Capture and decode a warpdrive globaltimer trace, write its Perfetto layout, and summarize
role ranges from either backend.

Kernel modules and package ``__init__`` do not import this module: decoding must not enter
kernel compile keys.
"""

from __future__ import annotations

import bisect
import warnings
from collections import Counter, defaultdict
from collections.abc import Callable, Iterable, Iterator
from contextlib import AbstractContextManager, contextmanager
from dataclasses import dataclass, replace
from itertools import groupby
from operator import itemgetter
from pathlib import Path

from attn_gym.warpdrive.channels import Sharing
from attn_gym.warpdrive.profiler.host import ProfileSession, profile_session
from attn_gym.warpdrive.profiler.perfetto import TraceBuilder, stable_id, write_ranges
from attn_gym.warpdrive.profiler.ranges import (
    Range,
    contained_ranges,
    is_wait_operation,
    merge_intervals,
    percentile,
)
from attn_gym.warpdrive.protocol import ProtocolError


def trace_session(
    kernel, num_ctas: int, *, trace_path: str | Path | None = None, device=None
) -> AbstractContextManager[ProfileSession]:
    """Capture one launch of a compiled kernel with ``trace_backend="globaltimer"``.

    Pass ``session.prof.tensor`` to ``run_roles(..., trace_buffer=...)``. ``num_ctas``
    sizes the capture. After exit, ``session.ranges`` contains names, ``cta=(CTA,)``,
    ``warp`` (the role's first warp) and payloads (work index or user-region payload).
    ``trace_path`` optionally writes these ranges through ``write_trace``.

    Warns if any role fills its ``events_per_role`` capacity in a CTA; later ranges drop.
    """
    if kernel.trace_backend != "globaltimer":
        raise ProtocolError(f"trace_session needs trace_backend='globaltimer', not {kernel.trace_backend!r}")
    if not kernel._ws_results.ready:
        raise ProtocolError("trace_session needs a compiled kernel: range names come from its trace")
    return capture(kernel, num_ctas, trace_path, device)


def _roles(kernel) -> list:
    """The kernel's role instances. A build restored from the compile cache carries its trace
    record but collects its roles only on demand; plain stand-ins (tests) carry them as is."""
    collect = getattr(kernel, "_collect", None)
    if collect is not None:
        collect()
    return kernel._ws_roles


def _cta_views(kernel) -> tuple | None:
    cta_view = getattr(kernel, "_cta_view", None)
    cluster = getattr(kernel, "cluster", None)
    if cta_view is None or cluster is None:
        return None
    return tuple(cta_view(rank) for rank in range(cluster.size))


def _role_lookup(kernel, *, first_warp_only: bool = False):
    """Return ``(cta, warp) -> RoleInstance | None`` for rank-aware trace lookup.

    Disjoint-CTA roles (such as ``work.scheduler`` on rank 0 and ``work.relay`` on peer ranks)
    share a hardware warp, so warp-only maps would mislabel one as the other.
    """
    views = _cta_views(kernel)
    if views is not None:
        cluster_size = len(views)
        by_rank = [{r.first_warp: r for r in view.roles} if first_warp_only else view.by_warp for view in views]

        def lookup(cta: tuple[int, ...], warp: int | None):
            if warp is None:
                return None
            return by_rank[cta[0] % cluster_size if cta else 0].get(warp)

        return lookup

    cluster = getattr(kernel, "cluster", None)
    cluster_size = cluster.size if cluster is not None else 1
    ctas_fn = getattr(cluster, "ctas", None)
    table: dict[tuple[int, int], object] = {}
    for role in _roles(kernel):
        ranks = ctas_fn(getattr(role, "cta", "all")) if ctas_fn is not None else tuple(range(cluster_size))
        warps = (role.first_warp,) if first_warp_only else getattr(role, "warps", (role.first_warp,))
        for rank in ranks:
            for warp in warps:
                table[rank, warp] = role

    def fallback_lookup(cta: tuple[int, ...], warp: int | None):
        if warp is None:
            return None
        rank = cta[0] % cluster_size if cta else 0
        return table.get((rank, warp))

    return fallback_lookup


@contextmanager
def capture(kernel, num_ctas: int, trace_path, device) -> Iterator[ProfileSession]:
    roles = _roles(kernel)
    capacity = kernel.trace_events_per_role
    with profile_session(
        max_events_per_unit=len(roles) * capacity,
        num_units=(num_ctas, "CTA"),
        tag_names=kernel._ws_results.trace_tags,
        device=device,
    ) as session:
        yield session
    role_at = _role_lookup(kernel)
    counts = Counter((item.cta, item.warp) for item in session.ranges)
    full = sorted(
        {role.name for (cta, warp), n in counts.items() if n >= capacity and (role := role_at(cta, warp)) is not None}
    )
    if full:
        warnings.warn(
            f"warpdrive trace: role(s) {full} filled their {capacity} records in some CTA; "
            "later ranges were dropped (raise trace_events_per_role)",
            stacklevel=3,
        )
    if trace_path is not None:
        write_trace(trace_path, kernel, session.ranges)


def _wait_thread_dur(item: Range) -> int | None:
    """Active thread time Perfetto fills a slice by: 1 ns (faded) for a wait, full for work."""
    return min(item.duration_ns, 1) if is_wait_operation(item.name) else None


def _cta_process_label(cta: tuple[int, ...]) -> str:
    """Process label per CTA: full ``x,y,z`` for 3D IKET grids, ``cta[0]`` for 1D captures
    and 2-tuple ``(schedule_cta, launch)`` multi-launch captures."""
    if len(cta) == 3:
        return f"CTA {cta[0]},{cta[1]},{cta[2]}"
    return f"CTA {cta[0]}"


def _label_work(
    env: Range,
    role: str,
    regions: list[Range],
    start_ns: int,
    end_ns: int,
    *,
    include_end_zero: bool = False,
) -> list[Range]:
    """Name ``[start_ns, end_ns)`` of ``env`` by user ``trace_region``s (sorted outermost first),
    preserving nested sub-regions and falling back to ``<role> work`` for uncovered gaps."""
    pieces: list[Range] = []
    cursor = start_ns
    for region in regions:
        payload = env.payload if region.payload is None else region.payload
        if region.duration_ns == 0:
            if start_ns <= region.start_ns < end_ns or (include_end_zero and region.start_ns == end_ns):
                pieces.append(replace(region, payload=payload))
            continue
        clipped_start, clipped_end = max(region.start_ns, start_ns), min(region.end_ns, end_ns)
        if clipped_end <= clipped_start:
            continue
        if clipped_start < cursor:
            # Nested inside an already-emitted outer region: preserve it as a nested child.
            if clipped_end <= cursor:
                pieces.append(replace(region, start_ns=clipped_start, end_ns=clipped_end, payload=payload))
            continue
        if clipped_start > cursor:
            pieces.append(replace(env, name=f"{role} work", start_ns=cursor, end_ns=clipped_start))
        pieces.append(replace(region, start_ns=clipped_start, end_ns=clipped_end, payload=payload))
        cursor = clipped_end
    if cursor < end_ns:
        pieces.append(replace(env, name=f"{role} work", start_ns=cursor, end_ns=end_ns))
    return pieces


@dataclass(frozen=True)
class _SplitItem:
    item: Range
    prev_wait: Range | None = None
    next_wait: Range | None = None
    folded: tuple[Range, ...] = ()


def _overlaps_interval(item: Range, start_ns: int, end_ns: int, *, include_end_zero: bool = False) -> bool:
    if item.duration_ns == 0:
        return start_ns <= item.start_ns < end_ns or (include_end_zero and item.start_ns == end_ns)
    return item.start_ns < end_ns and item.end_ns > start_ns


def _split_envelope(env: Range, role: str, inner: list[Range], min_wait_ns: int) -> list[_SplitItem]:
    """Partition ``env`` into work and blocking-wait slices from the ``inner`` ranges overlapping
    it, sorted outermost first. Waits are classified once by their original duration so a
    blocking wait straddling two envelopes is never dropped; overlapping blocking waits merge
    under the first one's name."""
    if env.duration_ns == 0:
        return [_SplitItem(env)]
    blocking: list[Range] = []
    short_waits: list[Range] = []
    regions: list[Range] = []
    for item in inner:
        if not is_wait_operation(item.name):
            regions.append(item)
            continue
        if item.duration_ns < min_wait_ns:
            if _overlaps_interval(item, env.start_ns, env.end_ns):
                short_waits.append(item)
            continue
        payload = env.payload if item.payload is None else item.payload
        if item.duration_ns == 0:
            if env.start_ns <= item.start_ns < env.end_ns:
                if not blocking or item.start_ns >= blocking[-1].end_ns:
                    blocking.append(replace(item, payload=payload))
                elif item.start_ns == blocking[-1].start_ns and blocking[-1].duration_ns > 0:
                    blocking.insert(-1, replace(item, payload=payload))
            continue
        start, end = max(item.start_ns, env.start_ns), min(item.end_ns, env.end_ns)
        if end <= start:
            continue
        if blocking and start < blocking[-1].end_ns:
            if end > blocking[-1].end_ns:
                blocking[-1] = replace(blocking[-1], end_ns=end)
        else:
            blocking.append(replace(item, start_ns=start, end_ns=end, payload=payload))
    pieces: list[_SplitItem] = []
    region_idx = 0
    active_regions: list[Range] = []
    short_idx = 0
    active_short: list[Range] = []

    def _advance_active(
        source: list[Range],
        idx: int,
        active: list[Range],
        start_ns: int,
        end_ns: int,
        include_end_zero: bool,
    ) -> tuple[int, list[Range]]:
        while idx < len(source) and (
            source[idx].start_ns < end_ns
            or (include_end_zero and source[idx].start_ns == end_ns and source[idx].duration_ns == 0)
        ):
            active.append(source[idx])
            idx += 1
        kept = [r for r in active if _overlaps_interval(r, start_ns, end_ns, include_end_zero=include_end_zero)]
        return idx, kept

    def _emit_work(
        start_ns: int,
        end_ns: int,
        prev_w: Range | None,
        next_w: Range | None,
        *,
        include_end_zero: bool = False,
    ) -> None:
        nonlocal region_idx, active_regions, short_idx, active_short
        if end_ns < start_ns or (end_ns == start_ns and not include_end_zero):
            return
        region_idx, active_regions = _advance_active(
            regions, region_idx, active_regions, start_ns, end_ns, include_end_zero
        )
        short_idx, active_short = _advance_active(
            short_waits, short_idx, active_short, start_ns, end_ns, include_end_zero
        )
        short_starts = [w.start_ns for w in active_short]
        labeled = _label_work(env, role, active_regions, start_ns, end_ns, include_end_zero=include_end_zero)
        # Sort before sweeping so 0 ns markers emitted ahead of a gap cannot advance scan_start.
        labeled.sort(key=lambda r: (r.start_ns, -r.end_ns))
        scan_start = 0
        for piece in labeled:
            piece_end_zero = include_end_zero and piece.end_ns == end_ns
            upper = (
                bisect.bisect_right(short_starts, piece.end_ns)
                if piece_end_zero or piece.duration_ns == 0
                else bisect.bisect_left(short_starts, piece.end_ns)
            )
            while scan_start < upper and not _overlaps_interval(
                active_short[scan_start], piece.start_ns, end_ns, include_end_zero=include_end_zero
            ):
                scan_start += 1
            folded = tuple(
                active_short[k]
                for k in range(scan_start, upper)
                if _overlaps_interval(active_short[k], piece.start_ns, piece.end_ns, include_end_zero=piece_end_zero)
            )
            pieces.append(_SplitItem(piece, prev_w, next_w, folded))
        if include_end_zero:
            # Drop 0 ns items consumed at end_ns so a 0 ns blocking wait cannot emit them twice.
            active_regions = [r for r in active_regions if not (r.duration_ns == 0 and r.start_ns == end_ns)]
            active_short = [w for w in active_short if not (w.duration_ns == 0 and w.start_ns == end_ns)]

    cursor = env.start_ns
    prev_w: Range | None = None
    for wait in blocking:
        _emit_work(cursor, wait.start_ns, prev_w, wait, include_end_zero=True)
        pieces.append(_SplitItem(wait))
        cursor = wait.end_ns
        prev_w = wait
    _emit_work(cursor, env.end_ns, prev_w, None)
    return pieces


def _uncovered_fragments(item: Range, envelopes: list[Range], start_index: int) -> list[Range]:
    """Return sub-intervals of ``item`` not covered by any positive-width envelope from
    ``envelopes[start_index:]`` (sorted by start)."""
    if item.duration_ns == 0:
        for env_i in range(start_index, len(envelopes)):
            env = envelopes[env_i]
            if env.start_ns > item.start_ns:
                break
            if env.start_ns <= item.start_ns < env.end_ns:
                return []
        return [item]
    fragments: list[Range] = []
    cursor = item.start_ns
    for env_i in range(start_index, len(envelopes)):
        env = envelopes[env_i]
        if env.end_ns <= cursor:
            continue
        if env.start_ns >= item.end_ns:
            break
        if env.start_ns > cursor:
            fragments.append(replace(item, start_ns=cursor, end_ns=env.start_ns))
        cursor = max(cursor, env.end_ns)
    if cursor < item.end_ns:
        fragments.append(replace(item, start_ns=cursor, end_ns=item.end_ns))
    return fragments


def _split_role_ranges(
    ranges: list[Range],
    track_roles: dict[tuple[tuple[int, ...], int | None], str],
    min_wait_ns: int,
) -> list[_SplitItem]:
    """Carve each role envelope into alternating work and wait slices on one flat track.

    Waits shorter than ``min_wait_ns`` fold into surrounding work, and are dropped outside
    envelopes, so uncontended barrier checks do not shatter work slices. Non-wait ranges and
    blocking waits outside envelopes (including uncovered tails of straddling ranges) are kept.
    """
    for item in ranges:
        if item.end_ns < item.start_ns:
            raise ValueError(f"range {item.name!r} ends at {item.end_ns} before its start {item.start_ns}")
    by_track: dict[tuple[tuple[int, ...], int | None], list[Range]] = defaultdict(list)
    for item in ranges:
        by_track[item.cta, item.warp].append(item)

    result: list[_SplitItem] = []
    for key, items in by_track.items():
        role = track_roles.get(key)
        envelopes = sorted((r for r in items if r.name == role), key=lambda r: r.start_ns)
        if not envelopes:
            result.extend(
                _SplitItem(r) for r in items if not (is_wait_operation(r.name) and r.duration_ns < min_wait_ns)
            )
            continue
        inner = sorted((r for r in items if r.name != role), key=lambda r: (r.start_ns, -r.end_ns))
        # Sweep envelopes by start; ``active`` holds inner ranges started before the current
        # envelope ends and not yet ended before it starts.
        active: list[Range] = []
        next_inner = 0
        for env in envelopes:
            while next_inner < len(inner) and inner[next_inner].start_ns < env.end_ns:
                active.append(inner[next_inner])
                next_inner += 1
            active = [
                r for r in active if r.end_ns > env.start_ns or (r.duration_ns == 0 and r.start_ns == env.start_ns)
            ]
            overlapping = [r for r in active if r.start_ns < env.end_ns]
            result.extend(_split_envelope(env, role, overlapping, min_wait_ns))
        covering = [env for env in envelopes if env.duration_ns > 0]
        env_idx = 0
        for item in inner:
            while env_idx < len(covering) and covering[env_idx].end_ns <= item.start_ns:
                env_idx += 1
            if is_wait_operation(item.name) and item.duration_ns < min_wait_ns:
                continue
            for frag in _uncovered_fragments(item, covering, env_idx):
                result.append(_SplitItem(frag))
    return result


@dataclass(frozen=True)
class _ChannelInfo:
    depth: int
    producers: tuple[str, ...]
    consumers: tuple[str, ...]
    uniform_epochs: bool
    prod_non_join: bool = False
    cons_non_join: bool = False
    cluster_size: int = 1
    producers_by_rank: dict[int, tuple[str, ...]] | None = None
    consumers_by_rank: dict[int, tuple[str, ...]] | None = None

    def producers_for(self, cta: tuple[int, ...]) -> tuple[str, ...]:
        if self.producers_by_rank is None:
            return self.producers
        rank = cta[0] % self.cluster_size if cta else 0
        return self.producers_by_rank.get(rank, self.producers)

    def consumers_for(self, cta: tuple[int, ...]) -> tuple[str, ...]:
        if self.consumers_by_rank is None:
            return self.consumers
        rank = cta[0] % self.cluster_size if cta else 0
        return self.consumers_by_rank.get(rank, self.consumers)


def _outermost_non_wait_names(track: list[Range]) -> set[str]:
    """Names of outermost non-wait ranges on a track sorted by ``(start_ns, -end_ns)``."""
    names: set[str] = set()
    outer_end: int | None = None
    for item in track:
        if outer_end is None or item.end_ns > outer_end:
            if not is_wait_operation(item.name):
                names.add(item.name)
            outer_end = item.end_ns
    return names


def _role_metadata(
    kernel, ranges: list[Range]
) -> tuple[dict[tuple[tuple[int, ...], int | None], str], dict[str, int], dict[str, int]]:
    """Return ``(track_roles, role_first_warp, role_order)`` from ``kernel`` or ``ranges``.

    When ``kernel`` is ``None``, infer one role per ``(cta, warp)`` track from outermost
    non-wait containment so a partial/truncated CTA never relabels complete CTAs.
    """
    track_roles: dict[tuple[tuple[int, ...], int | None], str] = {}
    role_first_warp: dict[str, int] = {}
    role_order: dict[str, int] = {}
    if kernel is not None:
        role_at = _role_lookup(kernel)
        for order, role in enumerate(_roles(kernel)):
            role_first_warp[role.name] = role.first_warp
            role_order[role.name] = order
        for item in ranges:
            role = role_at(item.cta, item.warp)
            if role is not None:
                track_roles[item.cta, item.warp] = role.name
        return track_roles, role_first_warp, role_order
    by_track: dict[tuple[tuple[int, ...], int], list[Range]] = defaultdict(list)
    for item in ranges:
        if item.warp is not None:
            by_track[item.cta, item.warp].append(item)
    for cta, warp in sorted(by_track):
        items = sorted(by_track[cta, warp], key=lambda r: (r.start_ns, -r.end_ns))
        outer_names = _outermost_non_wait_names(items)
        if len(outer_names) == 1:
            name = next(iter(outer_names))
            track_roles[cta, warp] = name
            role_first_warp.setdefault(name, warp)
            role_order.setdefault(name, len(role_order))
    return track_roles, role_first_warp, role_order


def _channel_metadata(kernel) -> dict[str, _ChannelInfo]:
    if kernel is None:
        return {}
    raw_chans = getattr(kernel, "_ws_chans", None) or {}
    cluster = getattr(kernel, "cluster", None)
    cluster_size = getattr(cluster, "size", 1) if cluster is not None else 1
    views = _cta_views(kernel)
    ctas_fn = getattr(cluster, "ctas", None)
    info: dict[str, _ChannelInfo] = {}
    for cname, ch in raw_chans.items():
        prods = tuple(p.name for p, _ in ch.producers)
        cons = tuple(c.name for c, _ in ch.consumers)
        scope = getattr(ch, "scope", None)
        cta_local = not scope.pair if scope is not None else cluster_size == 1
        sharing = getattr(ch, "sharing", None)
        prod_non_join = callable(sharing) and sharing("producer") != Sharing.JOIN
        cons_non_join = callable(sharing) and sharing("consumer") != Sharing.JOIN
        owned_epochs = getattr(ch, "owned_epochs", prod_non_join or cons_non_join)
        fixed = getattr(ch, "fixed", False)
        slot_bound = any(slot is not None for _, slot in (*ch.producers, *ch.consumers))
        prods_by_rank = cons_by_rank = None
        if cta_local and cluster_size > 1:
            if views is not None:
                prods_by_rank = {rank: tuple(p.name for p in views[rank].producers(ch)) for rank in range(cluster_size)}
                cons_by_rank = {rank: tuple(c.name for c in views[rank].consumers(ch)) for rank in range(cluster_size)}
            elif ctas_fn is not None:
                prods_by_rank = {
                    rank: tuple(p.name for p, _ in ch.producers if rank in ctas_fn(getattr(p, "cta", "all")))
                    for rank in range(cluster_size)
                }
                cons_by_rank = {
                    rank: tuple(c.name for c, _ in ch.consumers if rank in ctas_fn(getattr(c, "cta", "all")))
                    for rank in range(cluster_size)
                }
        if prods_by_rank is not None and cons_by_rank is not None:
            active_ranks = [r for r in range(cluster_size) if prods_by_rank[r] or cons_by_rank[r]]
            single_prod = bool(active_ranks) and all(
                len(prods_by_rank[r]) == 1 and bool(cons_by_rank[r]) for r in active_ranks
            )
        else:
            single_prod = len(prods) == 1 and bool(cons)
        uniform = cta_local and not fixed and not owned_epochs and not slot_bound and single_prod
        info[cname] = _ChannelInfo(
            ch.n,
            prods,
            cons,
            uniform,
            prod_non_join,
            cons_non_join or fixed or slot_bound,
            cluster_size,
            prods_by_rank,
            cons_by_rank,
        )
    return info


def _split_channel_op(name: str) -> tuple[str, str]:
    ch, _, op = name.rpartition(".")
    return ch, op


_DATA_WAIT_OPS = frozenset({"wait", "peek"})
_SLOT_WAIT_OPS = frozenset({"acquire", "tail"})


def _semantic_work_label(
    role: str,
    prev_wait: Range | None,
    next_wait: Range | None,
    folded: tuple[Range, ...],
    channels: dict[str, _ChannelInfo],
) -> str:
    """Derive a concise, actionable label for an unannotated work interval from the
    uncontended ops folded inside it and the blocking waits bounding it. When channel
    metadata is available, only declared channels get data/fill labels; raw signals stay
    neutral so release-permission barriers are not mislabeled as data reads."""

    def _is_known(ch: str) -> bool:
        return not channels or ch in channels

    produced: list[str] = []
    consumed: list[str] = []
    other: list[tuple[str, str]] = []
    for item in folded:
        ch, kind = _split_channel_op(item.name)
        if not ch:
            continue
        if kind == "acquire" and _is_known(ch):
            if ch not in produced:
                produced.append(ch)
        elif kind in _DATA_WAIT_OPS and _is_known(ch):
            if ch not in consumed:
                consumed.append(ch)
        else:
            other.append((ch, kind))

    if produced:
        prod_str = ", ".join(produced[:3]) + ("+" if len(produced) > 3 else "")
        if prev_wait is not None:
            prev_ch, prev_kind = _split_channel_op(prev_wait.name)
            if prev_ch and prev_kind in _DATA_WAIT_OPS and _is_known(prev_ch) and prev_ch not in produced:
                return f"{prev_ch} -> {prod_str}"
        return f"prod {prod_str}"

    if consumed:
        cons_str = ", ".join(consumed[:3]) + ("+" if len(consumed) > 3 else "")
        return f"use {cons_str}"

    if prev_wait is not None:
        prev_ch, prev_kind = _split_channel_op(prev_wait.name)
        if prev_ch:
            if not _is_known(prev_ch) and prev_kind not in ("turn", "sync"):
                return f"after {prev_ch}.{prev_kind}"
            match prev_kind:
                case "acquire":
                    return f"fill {prev_ch}"
                case "tail":
                    return f"after drain {prev_ch}"
                case "wait" | "peek":
                    return f"use {prev_ch}"
                case "commit":
                    return f"after {prev_ch}.commit"
                case "turn":
                    return f"{prev_ch} turn"
                case "sync":
                    return f"after {prev_ch}"

    if other:
        ch, kind = other[0]
        if kind == "tail":
            return f"drain {ch}"
        if kind == "turn":
            return f"{ch} turn"
        return f"{role} ({ch})"

    if next_wait is not None:
        next_ch, _ = _split_channel_op(next_wait.name)
        if next_ch:
            return f"before {next_ch}"

    return f"{role} work"


@dataclass(frozen=True)
class _TraceSlice:
    item: Range
    label: str
    args: dict[str, object]
    prev_wait: Range | None = None


def _base_slice_args(item: Range, kind: str, role: str) -> dict[str, object]:
    args: dict[str, object] = {
        "kind": kind,
        "role": role,
        "cta": ",".join(map(str, item.cta)),
        "start_ns": item.start_ns,
        "duration_ns": item.duration_ns,
    }
    for field_name in ("warp", "slot", "payload"):
        value = getattr(item, field_name)
        if value is not None:
            args[field_name] = value
    return args


def _wait_args(item: Range, role: str, channels: dict[str, _ChannelInfo]) -> dict[str, object]:
    ch, kind = _split_channel_op(item.name)
    args = _base_slice_args(item, "wait", role)
    args["channel"] = ch or item.name
    args["op"] = kind
    if kind == "turn":
        args["meaning"] = f"{role} waiting for turn on {ch or item.name}"
        return args
    if kind == "sync":
        args["meaning"] = f"barrier sync on {ch or item.name}"
        return args
    info = channels.get(ch)
    if info is not None:
        rank_prods = info.producers_for(item.cta)
        rank_cons = info.consumers_for(item.cta)
        prods, cons = ", ".join(rank_prods), ", ".join(rank_cons)
        args.update(ring_depth=info.depth, producers=prods, consumers=cons)
        if kind in _DATA_WAIT_OPS:
            if prods:
                args["waiting_on"] = f"one of {prods}" if info.prod_non_join and len(rank_prods) > 1 else prods
            src_desc = (
                f"{prods} (rotating ownership)"
                if info.prod_non_join and len(rank_prods) > 1
                else (prods or "external producer")
            )
            args["meaning"] = f"{role} waiting for data from {src_desc} on {ch} (depth={info.depth})"
        elif kind in ("acquire", "tail"):
            if cons:
                args["waiting_on"] = f"one of {cons}" if info.cons_non_join and len(rank_cons) > 1 else cons
            freed_by = f"one of {cons}" if info.cons_non_join and len(rank_cons) > 1 else cons
            freed = f", freed by {freed_by}" if cons else ""
            action = "waiting for empty slot" if kind == "acquire" else "draining outstanding slots"
            args["meaning"] = f"{role} {action} on {ch} (depth={info.depth}){freed}"
        elif kind == "commit":
            args["meaning"] = f"{role} synchronizing commit on {ch} (depth={info.depth})"
    return args


def _work_args(
    item: Range,
    role: str,
    prev_wait: Range | None,
    next_wait: Range | None,
    folded: tuple[Range, ...],
) -> dict[str, object]:
    args = _base_slice_args(item, "work", role)
    args["folded_wait_count"] = len(folded)
    clipped = [
        Range(w.name, max(w.start_ns, item.start_ns), min(w.end_ns, item.end_ns), w.cta)
        for w in folded
        if min(w.end_ns, item.end_ns) > max(w.start_ns, item.start_ns)
    ]
    args["folded_wait_ns"] = sum(end - start for start, end in merge_intervals(clipped))
    if prev_wait is not None:
        args["after"] = f"{prev_wait.name} ({prev_wait.duration_ns}ns)"
    if next_wait is not None:
        args["before"] = f"{next_wait.name} ({next_wait.duration_ns}ns)"
    if folded:
        summary = ", ".join(f"{w.name}({w.duration_ns}ns)" for w in folded[:12])
        if len(folded) > 12:
            summary += f" (+{len(folded) - 12} more)"
        args["folded_ops"] = summary
    return args


def _multi_warp_roles(ranges: list[Range], track_roles: dict[tuple[tuple[int, ...], int | None], str]) -> set[str]:
    warps_per_role: dict[str, set[int]] = defaultdict(set)
    for item in ranges:
        role = track_roles.get((item.cta, item.warp))
        if role is not None and item.warp is not None:
            warps_per_role[role].add(item.warp)
    return {role for role, warps in warps_per_role.items() if len(warps) > 1}


def _format_track_name(role: str | None, warp: int | None, multi_warp: set[str], fallback: str) -> str:
    if role is None:
        return fallback if warp is None else f"warp {warp}"
    return f"{role} w{warp}" if role in multi_warp else role


def _build_trace_slices(
    split: list[_SplitItem],
    track_roles: dict[tuple[tuple[int, ...], int | None], str],
    channels: dict[str, _ChannelInfo],
) -> tuple[list[_TraceSlice], dict[tuple[tuple[int, ...], int | None], list[int]]]:
    by_track: dict[tuple[tuple[int, ...], int | None], list[_SplitItem]] = defaultdict(list)
    for entry in split:
        by_track[entry.item.cta, entry.item.warp].append(entry)
    slices: list[_TraceSlice] = []
    slices_by_track: dict[tuple[tuple[int, ...], int | None], list[int]] = defaultdict(list)
    for key, entries in by_track.items():
        entries.sort(key=lambda e: (e.item.start_ns, -e.item.end_ns))
        _, warp = key
        role = track_roles.get(key, f"warp {warp}" if warp is not None else "")
        for entry in entries:
            item = entry.item
            if is_wait_operation(item.name):
                label, args = item.name, _wait_args(item, role, channels)
            else:
                if role and item.name == f"{role} work":
                    label = _semantic_work_label(role, entry.prev_wait, entry.next_wait, entry.folded, channels)
                else:
                    label = item.name
                args = _work_args(item, role, entry.prev_wait, entry.next_wait, entry.folded)
            slices_by_track[key].append(len(slices))
            slices.append(_TraceSlice(item, label, args, entry.prev_wait))
    return slices, slices_by_track


def _blocking_flows(
    slices: list[_TraceSlice],
    slices_by_track: dict[tuple[tuple[int, ...], int | None], list[int]],
    op_events: dict[tuple[tuple[int, ...], str, str, str], list[Range]],
    track_roles: dict[tuple[tuple[int, ...], int | None], str],
    role_first_warp: dict[str, int],
    role_num_warps: dict[str, int],
    channels: dict[str, _ChannelInfo],
) -> tuple[dict[int, list[int]], dict[int, list[int]]]:
    if not any(info.uniform_epochs for info in channels.values()):
        return {}, {}
    # Outermost (non-nested) slices per track are disjoint and sorted by start_ns, so source
    # lookup stays O(log N) regardless of how many nested sub-regions sit inside a work slice.
    outer_by_track: dict[tuple[tuple[int, ...], int | None], list[int]] = {}
    outer_starts: dict[tuple[tuple[int, ...], int | None], list[int]] = {}
    for key, idxs in slices_by_track.items():
        outer: list[int] = []
        outer_end = -1
        for idx in idxs:
            item = slices[idx].item
            if not outer or item.end_ns > outer_end:
                outer.append(idx)
                outer_end = item.end_ns
        outer_by_track[key] = outer
        outer_starts[key] = [slices[i].item.start_ns for i in outer]
    # Anchor each wait's flow onto the immediately following work slice in the same envelope
    # so src.start_ns <= dst.start_ns holds without ever jumping to a later work item.
    next_work_after: dict[int, int] = {}
    for idxs in slices_by_track.values():
        for pos, idx in enumerate(idxs[:-1]):
            item = slices[idx].item
            nxt = slices[idxs[pos + 1]]
            if (
                is_wait_operation(item.name)
                and not is_wait_operation(nxt.item.name)
                and nxt.prev_wait == item
                and nxt.item.start_ns == item.end_ns
            ):
                next_work_after[idx] = idxs[pos + 1]
    occ_lookup: dict[tuple[tuple[int, ...], str, str, str, int, int], int] = {}
    for (cta, role, ch, kind), evs in op_events.items():
        if kind == "peek":
            # A peek previews the next wait epoch without advancing it.
            wait_ends = [w.end_ns for w in op_events.get((cta, role, ch, "wait"), ())]
            for ev in evs:
                occ = bisect.bisect_right(wait_ends, ev.start_ns)
                occ_lookup.setdefault((cta, role, ch, kind, ev.start_ns, ev.end_ns), occ)
        else:
            for occ, ev in enumerate(evs):
                occ_lookup.setdefault((cta, role, ch, kind, ev.start_ns, ev.end_ns), occ)

    def _find_last_work(cta: tuple[int, ...], role: str, after_ns: int, before_ns: int, dst_start: int) -> int | None:
        # Publication/release timestamps are unrecorded, so pick the latest non-wait work
        # slice on ``role`` in ``[after_ns, before_ns]`` (capped at ``dst_start``). This
        # points past any intervening stall (e.g. ab.wait inside MMA's acc.produce) while
        # stopping before the next epoch's acquire/wait.
        warp = role_first_warp.get(role)
        key = (cta, warp)
        outer = outer_by_track.get(key)
        if warp is None or not outer:
            return None
        upper_ts = min(before_ns, dst_start)
        pos = bisect.bisect_right(outer_starts[key], upper_ts) - 1
        fallback: int | None = None
        for probe in range(pos, -1, -1):
            idx = outer[probe]
            item = slices[idx].item
            if item.end_ns < after_ns:
                break
            if is_wait_operation(item.name):
                continue
            if item.start_ns < before_ns:
                return idx
            if fallback is None:
                fallback = idx
        return fallback

    flows_out: dict[int, list[int]] = defaultdict(list)
    flows_in: dict[int, list[int]] = defaultdict(list)
    seen_pairs: set[tuple[int, int]] = set()
    for idx, entry in enumerate(slices):
        item = entry.item
        if not is_wait_operation(item.name) or item.warp is None:
            continue
        role = track_roles.get((item.cta, item.warp))
        if role is None or item.warp != role_first_warp.get(role):
            continue
        ch, kind = _split_channel_op(item.name)
        info = channels.get(ch)
        if info is None or not info.uniform_epochs:
            continue
        occ = occ_lookup.get((item.cta, role, ch, kind, item.start_ns, item.end_ns))
        if occ is None:
            continue
        dst_idx = next_work_after.get(idx, idx)
        dst_start = slices[dst_idx].item.start_ns
        rank_prods = info.producers_for(item.cta)
        rank_cons = info.consumers_for(item.cta)
        src_idx: int | None = None
        if kind in _DATA_WAIT_OPS and len(rank_prods) == 1:
            prod = rank_prods[0]
            pevs = op_events.get((item.cta, prod, ch, "acquire"), ())
            if occ < len(pevs) and pevs[occ].end_ns <= item.end_ns:
                before_ns = min(item.end_ns, pevs[occ + 1].start_ns) if occ + 1 < len(pevs) else item.end_ns
                src_idx = _find_last_work(item.cta, prod, pevs[occ].end_ns, before_ns, dst_start)
        elif (
            kind == "acquire" and occ >= info.depth and len(rank_cons) == 1 and role_num_warps.get(rank_cons[0], 1) == 1
        ):
            # Only single-warp single-consumer rings have an unambiguous slot releaser
            # without release timestamps.
            target_occ = occ - info.depth
            con = rank_cons[0]
            cevs = op_events.get((item.cta, con, ch, "wait"), ())
            if target_occ < len(cevs) and cevs[target_occ].end_ns <= item.end_ns:
                before_ns = (
                    min(item.end_ns, cevs[target_occ + 1].start_ns) if target_occ + 1 < len(cevs) else item.end_ns
                )
                src_idx = _find_last_work(item.cta, con, cevs[target_occ].end_ns, before_ns, dst_start)
        if src_idx is not None and src_idx != dst_idx and (src_idx, dst_idx) not in seen_pairs:
            fid = stable_id("wd_flow", len(seen_pairs))
            seen_pairs.add((src_idx, dst_idx))
            flows_out[src_idx].append(fid)
            flows_in[dst_idx].append(fid)
    return flows_out, flows_in


def _emit_step_counter(builder: TraceBuilder, track_uuid: int, events: list[tuple[int, int]]) -> None:
    val = 0
    for ts, group in groupby(sorted(events), key=itemgetter(0)):
        val += sum(delta for _, delta in group)
        builder.counter(track_uuid, ts, val)


def _add_trace_counters(
    builder: TraceBuilder,
    process_uuid: int,
    pname: str,
    ctas: list[tuple[int, ...]],
    proc_warps: list[int | None],
    origin: int,
    slices: list[_TraceSlice],
    slices_by_track: dict[tuple[tuple[int, ...], int | None], list[int]],
    op_events_by_warp: dict[tuple[tuple[int, ...], str, int, str, str], list[Range]],
    track_roles: dict[tuple[tuple[int, ...], int | None], str],
    role_first_warp: dict[str, int],
    channels: dict[str, _ChannelInfo],
) -> None:
    work_by_role: dict[str, list[Range]] = defaultdict(list)
    roles_seen: set[str] = set()
    wait_stalls_by_role: Counter[tuple[str, str, int]] = Counter()
    acquire_stalls_by_role: Counter[tuple[str, str, int]] = Counter()
    warps_for_role: dict[tuple[tuple[int, ...], str], list[int]] = defaultdict(list)
    for cta in ctas:
        for warp in proc_warps:
            if warp is None:
                continue
            idxs = slices_by_track.get((cta, warp))
            if not idxs:
                continue
            role = track_roles.get((cta, warp))
            if role is None:
                continue
            warps_for_role[cta, role].append(warp)
            is_first = warp == role_first_warp.get(role)
            if is_first:
                roles_seen.add(role)
            for idx in idxs:
                item = slices[idx].item
                if is_wait_operation(item.name):
                    ch, kind = _split_channel_op(item.name)
                    if ch in channels:
                        if kind in _DATA_WAIT_OPS:
                            wait_stalls_by_role[ch, role, warp] += item.duration_ns
                        elif kind in _SLOT_WAIT_OPS:
                            acquire_stalls_by_role[ch, role, warp] += item.duration_ns
                elif is_first:
                    work_by_role[role].append(item)

    # Aggregate per-channel stall time across roles using the worst-stalled warp per role
    # so channels stalled only on a non-first warp are still selected for pending counters.
    wait_stalls: Counter[str] = Counter()
    acquire_stalls: Counter[str] = Counter()
    for target, by_role in (
        (wait_stalls, wait_stalls_by_role),
        (acquire_stalls, acquire_stalls_by_role),
    ):
        per_role_max: dict[tuple[str, str], int] = {}
        for (ch, role, _), ns in by_role.items():
            per_role_max[ch, role] = max(per_role_max.get((ch, role), 0), ns)
        for (ch, _), ns in per_role_max.items():
            target[ch] += ns

    # Union work intervals per role first so nested trace_regions never double-count.
    active_events = [
        event
        for role_work in work_by_role.values()
        for start_ns, end_ns in merge_intervals(role_work)
        if end_ns > start_ns
        for event in ((start_ns - origin, 1), (end_ns - origin, -1))
    ]

    counter_rank = 1000
    if len(roles_seen) >= 2 and active_events:
        c_uuid = builder.track(
            process_uuid,
            ("counter", pname, "active_roles"),
            "Active working roles",
            rank=counter_rank,
            counter=True,
            description=(
                "Number of declared roles (first warp) outside recorded blocking waits "
                ">= min_wait_ns; uninstrumented waits appear as active."
            ),
            unit_name="roles",
        )
        counter_rank += 1
        _emit_step_counter(builder, c_uuid, active_events)

    # Matched acquire-to-pickup counters for up to 6 most-stalled uniform-epoch rings.
    uniform_stalls = Counter(
        {ch: stall for ch, stall in (wait_stalls + acquire_stalls).items() if channels[ch].uniform_epochs}
    )
    for ch, _ in uniform_stalls.most_common(6):
        info = channels[ch]
        occ_events: list[tuple[int, int]] = []
        for cta in ctas:
            rank_prods = info.producers_for(cta)
            rank_cons = info.consumers_for(cta)
            if len(rank_prods) != 1 or not rank_cons:
                continue
            prod = rank_prods[0]
            prod_warp = role_first_warp.get(prod)
            if prod_warp is None:
                continue
            prod_events = op_events_by_warp.get((cta, prod, prod_warp, ch, "acquire"), ())
            if not prod_events:
                continue
            # Use the latest matching wait across all recorded warps of each consumer role.
            consumer_warp_lists: list[list[Range]] = []
            missing_consumer = False
            for con in rank_cons:
                con_lists = [
                    op_events_by_warp[cta, con, w, ch, "wait"]
                    for w in warps_for_role.get((cta, con), ())
                    if (cta, con, w, ch, "wait") in op_events_by_warp
                ]
                if not con_lists:
                    missing_consumer = True
                    break
                consumer_warp_lists.extend(con_lists)
            if missing_consumer:
                continue
            n_epochs = min(len(prod_events), *(len(lst) for lst in consumer_warp_lists))
            for occ in range(n_epochs):
                acq_end = prod_events[occ].end_ns
                pickup_end = max(lst[occ].end_ns for lst in consumer_warp_lists)
                # Skip causally impossible pairs (e.g., dropped prefix waits) rather than
                # masking misalignment behind a zero clamp.
                if pickup_end < acq_end:
                    continue
                occ_events.append((acq_end - origin, 1))
                occ_events.append((pickup_end - origin, -1))
        if not occ_events:
            continue
        label_prods = info.producers_for(ctas[0]) if len(ctas) == 1 else info.producers
        label_cons = info.consumers_for(ctas[0]) if len(ctas) == 1 else info.consumers
        prods, cons = ",".join(label_prods), ",".join(label_cons)
        stall_parts = []
        if wait_stalls[ch]:
            stall_parts.append(f"{cons} waited {wait_stalls[ch] / 1e3:.1f}us for data")
        if acquire_stalls[ch]:
            stall_parts.append(f"{prods} waited {acquire_stalls[ch] / 1e3:.1f}us for slot")
        label = f"pending {ch} [{prods} -> {cons}] ({'; '.join(stall_parts)})"
        desc = (
            "Matched epochs between producer .acquire and final recorded consumer .wait "
            f"pickup on {ch!r} (depth={info.depth}, {prods} -> {cons}; first warp only on "
            "globaltimer). Unmatched/retired acquires are omitted; consumer release "
            "happens later."
        )
        c_uuid = builder.track(
            process_uuid,
            ("counter", pname, "ring", ch),
            label,
            rank=counter_rank,
            counter=True,
            description=desc,
            unit_name="tiles",
        )
        counter_rank += 1
        _emit_step_counter(builder, c_uuid, occ_events)


def _write_postprocessed_trace(
    path: str | Path,
    ranges: list[Range],
    track_roles: dict[tuple[tuple[int, ...], int | None], str],
    role_first_warp: dict[str, int],
    role_order: dict[str, int],
    role_num_warps: dict[str, int],
    multi_warp: set[str],
    channels: dict[str, _ChannelInfo],
    min_wait_ns: int,
) -> Path:
    origin = min((item.start_ns for item in ranges), default=0)
    split = _split_role_ranges(ranges, track_roles, min_wait_ns)
    slices, slices_by_track = _build_trace_slices(split, track_roles, channels)

    op_events_by_warp: dict[tuple[tuple[int, ...], str, int, str, str], list[Range]] = defaultdict(list)
    for item in ranges:
        if item.warp is None or not is_wait_operation(item.name):
            continue
        role = track_roles.get((item.cta, item.warp))
        if role is None:
            continue
        ch, kind = _split_channel_op(item.name)
        if ch:
            op_events_by_warp[item.cta, role, item.warp, ch, kind].append(item)
    for evs in op_events_by_warp.values():
        evs.sort(key=lambda r: (r.start_ns, r.end_ns))
    op_events = {
        (cta, role, ch, kind): evs
        for (cta, role, warp, ch, kind), evs in op_events_by_warp.items()
        if warp == role_first_warp.get(role)
    }

    flows_out, flows_in = _blocking_flows(
        slices,
        slices_by_track,
        op_events,
        track_roles,
        role_first_warp,
        role_num_warps,
        channels,
    )

    ctas_by_process: dict[str, list[tuple[int, ...]]] = defaultdict(list)
    warps_by_process: dict[str, set[int | None]] = defaultdict(set)
    for cta, warp in sorted(slices_by_track, key=lambda kw: (kw[0], kw[1] is None, -1 if kw[1] is None else kw[1])):
        pname = _cta_process_label(cta)
        if cta not in ctas_by_process[pname]:
            ctas_by_process[pname].append(cta)
        warps_by_process[pname].add(warp)

    builder = TraceBuilder()
    for proc_rank, (pname, ctas) in enumerate(sorted(ctas_by_process.items(), key=lambda kv: kv[1][0])):
        p_uuid = builder.process(pname, pname, rank=proc_rank)
        warp_roles: dict[int | None, str | None] = {
            w: next((track_roles[cta, w] for cta in ctas if (cta, w) in track_roles), None)
            for w in warps_by_process[pname]
        }
        proc_warps = sorted(
            warps_by_process[pname],
            key=lambda w: (
                role_order.get(warp_roles[w] or "", 1_000_000) if w is not None else 1_000_001,
                -1 if w is None else w,
            ),
        )
        for track_rank, warp in enumerate(proc_warps):
            role = warp_roles[warp]
            tname = _format_track_name(role, warp, multi_warp, "unknown")
            desc = (
                f"Role {role}, warp {warp}. Solid slices = work (or uninstrumented waits); "
                f"faded slices = recorded blocked waits (>= {min_wait_ns} ns)."
                if role is not None
                else ""
            )
            t_uuid = builder.track(
                p_uuid,
                ("warp", pname, warp),
                tname,
                rank=track_rank,
                description=desc,
            )
            for cta in ctas:
                for idx in slices_by_track.get((cta, warp), ()):
                    entry = slices[idx]
                    builder.slice(
                        t_uuid,
                        entry.item.start_ns - origin,
                        entry.item.end_ns - origin,
                        entry.label,
                        args=entry.args,
                        flows_out=flows_out.get(idx, ()),
                        flows_in=flows_in.get(idx, ()),
                        thread_dur_ns=_wait_thread_dur(entry.item),
                    )
        _add_trace_counters(
            builder,
            p_uuid,
            pname,
            ctas,
            proc_warps,
            origin,
            slices,
            slices_by_track,
            op_events_by_warp,
            track_roles,
            role_first_warp,
            channels,
        )
    return builder.write(path)


def write_trace(
    path: str | Path,
    kernel,
    ranges: list[Range],
    *,
    split_waits: bool | None = None,
    min_wait_ns: int = 128,
    name: Callable[[Range], str] | None = None,
    args: Callable[[Range], dict] | None = None,
    flows: Iterable[tuple[Range, Range]] = (),
    thread_dur: Callable[[Range], int | None] | None = None,
    process: Callable[[Range], str] | None = None,
) -> Path:
    """Write a Perfetto trace from globaltimer or IKET ``ranges`` with one process per CTA
    and one named track per role (or ``<role> w<warp>`` when multi-warp IKET ranges are
    present). ``kernel`` may be ``None`` to infer roles from outermost ranges.

    By default (``split_waits=None``), when ``ranges`` contain wait operations and no custom
    ``name``, ``args``, ``flows``, ``thread_dur``, or ``process`` option is passed, automatic
    post-processing carves each role envelope into alternating solid work slices (named from
    user ``trace_region``s or surrounding channel ops) and faded blocking waits (folding waits
    shorter than ``min_wait_ns`` into work with ``folded_ops`` args), adds blocking-only
    channel arrows (assuming complete, non-resynchronized epoch histories), and emits
    active-role and matched acquire-to-pickup counters for stalled uniform-epoch rings. Pass
    ``split_waits=False`` or custom ``write_ranges`` options to write raw ranges directly
    (wait fading still applies unless ``thread_dur`` is supplied); combining explicit
    ``split_waits=True`` with custom raw-range options raises ``ValueError``.
    """
    if min_wait_ns < 0:
        raise ValueError(f"min_wait_ns must be non-negative, got {min_wait_ns}")
    flows_tuple = tuple(flows) if flows is not None else ()
    has_custom_options = (
        name is not None or args is not None or thread_dur is not None or process is not None or bool(flows_tuple)
    )
    if split_waits is True and has_custom_options:
        raise ValueError(
            "split_waits=True cannot be combined with custom raw-range options "
            "(name, args, flows, thread_dur, process); omit them or pass split_waits=False"
        )
    track_roles, role_first_warp, role_order = _role_metadata(kernel, ranges)
    multi_warp = _multi_warp_roles(ranges, track_roles)
    role_num_warps: dict[str, int] = (
        {r.name: len(getattr(r, "warps", (r.first_warp,))) for r in _roles(kernel)}
        if kernel is not None
        else {r: (2 if r in multi_warp else 1) for r in role_first_warp}
    )
    channels = _channel_metadata(kernel)
    has_waits = any(is_wait_operation(item.name) for item in ranges)
    do_split = (not has_custom_options) if split_waits is None else split_waits
    if do_split and has_waits:
        return _write_postprocessed_trace(
            path,
            ranges,
            track_roles,
            role_first_warp,
            role_order,
            role_num_warps,
            multi_warp,
            channels,
            min_wait_ns,
        )
    if has_waits and thread_dur is None:
        thread_dur = _wait_thread_dur
    return write_ranges(
        path,
        ranges,
        process=(lambda item: _cta_process_label(item.cta)) if process is None else process,
        thread=lambda item: _format_track_name(
            track_roles.get((item.cta, item.warp)), item.warp, multi_warp, item.name
        ),
        name=name,
        args=args,
        flows=flows_tuple,
        thread_dur=thread_dur,
    )


def work_item_ranges(ranges: list[Range], role: str) -> dict[int, Range]:
    """Each work item's range on ``role``, keyed by its payload: the work index the item's
    mapping decoded (a static table's row, a tile index). Ranges without one are skipped."""
    return {r.payload: r for r in ranges if r.name == role and r.payload is not None}


def work_item_spans(ranges: list[Range], role: str) -> list[list]:
    """``[item, cta, start, end]`` per work item of ``role``, sorted by item, in us from the
    earliest start: the measured spans of one traced launch, as ``schedule_html`` draws them."""
    items = sorted(work_item_ranges(ranges, role).items())
    if not items:
        raise ValueError(f"no {role} work-item ranges: trace a launch with trace_backend='globaltimer'")
    t0 = min(item.start_ns for _, item in items)
    return [[index, item.cta[0], (item.start_ns - t0) / 1e3, (item.end_ns - t0) / 1e3] for index, item in items]


def role_tracks(ranges: list[Range], kernel, origin_ns: int) -> list[list]:
    """``[cta, track, name, payload, start, end]`` per range, in us from ``origin_ns``: each
    CTA's ranges by recording role, as ``schedule_html``'s ``tracks`` draws them. A role's
    outermost ranges (its work items) are on track ``"<role> w<warps>"``; ranges nested
    ``n`` deep inside them, such as ``trace_region``s, on ``"<role> +n"``; a range with its
    enclosing range's span nests inside it, the role's own range outermost. Ranges recorded by no
    role's first warp (compact records) are skipped."""
    role_at = _role_lookup(kernel, first_warp_only=True)
    # Ranges nest per recording unit (the whole cta tuple); rows name the CTA by cta[0].
    by_warp: dict[tuple[tuple[int, ...], int], list[Range]] = defaultdict(list)
    roles_by_track: dict[tuple[tuple[int, ...], int], object] = {}
    for item in ranges:
        if item.warp is None:
            continue
        key = (item.cta, item.warp)
        role = roles_by_track.get(key)
        if role is None:
            role = role_at(item.cta, item.warp)
            if role is None:
                continue
            roles_by_track[key] = role
        by_warp[key].append(item)
    rows = []
    for (cta, warp), items in sorted(by_warp.items()):
        role = roles_by_track[cta, warp]
        first, last = role.warps[0], role.warps[-1]
        outer = f"{role.name} w{first}" + (f"-{last}" if last != first else "")
        items.sort(key=lambda r: (r.start_ns, -r.end_ns, r.name != role.name))
        open_ends: list[int] = []  # ends of the ranges enclosing the current one
        for item in items:
            while open_ends and open_ends[-1] <= item.start_ns:
                open_ends.pop()
            track = f"{role.name} +{len(open_ends)}" if open_ends else outer
            open_ends.append(item.end_ns)
            start, end = (item.start_ns - origin_ns) / 1e3, (item.end_ns - origin_ns) / 1e3
            rows.append([cta[0], track, item.name, item.payload, start, end])
    return rows


@dataclass(frozen=True)
class RoleSummary:
    """Durations summed across CTAs on one role's recording warp."""

    name: str
    warp: int
    items: int
    p50_ns: float
    p90_ns: float
    item_ns: int
    wait_ns: int

    @property
    def wait_share(self) -> float:
        return self.wait_ns / self.item_ns if self.item_ns else 0.0

    @property
    def work_share(self) -> float:
        return 1.0 - self.wait_share if self.item_ns else 0.0


@dataclass(frozen=True)
class RoleReport:
    """Structured role statistics with a human-readable nanosecond/share table."""

    roles: tuple[RoleSummary, ...]

    def __str__(self) -> str:
        lines = ["role                 warp  items    p50 ns    p90 ns     wait     work"]
        lines.extend(
            f"{r.name:<20} {r.warp:4d} {r.items:6d} {r.p50_ns:9.1f} {r.p90_ns:9.1f} "
            f"{r.wait_share:8.1%} {r.work_share:8.1%}"
            for r in self.roles
        )
        return "\n".join(lines)


def role_summary(ranges: list[Range], op=None) -> RoleReport:
    """Summarize role/work-item ranges and contained waits on the same CTA and warp.

    Without an op, outermost non-wait range names identify roles. Wait time sums the outermost
    wait ranges inside the role's items, so the wait share is at most one. Missing or dropped
    ranges are not reconstructed. A raw role's whole-body range counts as one item.
    """

    tracks: dict[tuple[tuple[int, ...], int], list[Range]] = defaultdict(list)
    for item in ranges:
        if item.warp is not None:
            tracks[item.cta, item.warp].append(item)
    for track in tracks.values():
        track.sort(key=lambda item: (item.start_ns, -item.end_ns))

    if op is not None:
        op._collect()
        identities = [(r.name, r.first_warp) for r in op._ws_roles]
    else:
        inferred = {(name, warp) for (_, warp), track in tracks.items() for name in _outermost_non_wait_names(track)}
        identities = sorted(inferred, key=lambda identity: (identity[1], identity[0]))
    summaries = []
    for name, warp in identities:
        durations = []
        waits = 0
        for (_, track_warp), track in tracks.items():
            if track_warp != warp:
                continue
            items = [r for r in track if r.name == name]
            durations.extend(r.duration_ns for r in items)
            wait_ranges = (r for r in track if is_wait_operation(r.name))
            # A wait inside a counted wait (a channel wait inside a turn) adds no time.
            waited_until = None
            for _, wait in contained_ranges(items, wait_ranges):
                if waited_until is None or wait.end_ns > waited_until:
                    waits += wait.duration_ns
                    waited_until = wait.end_ns
        summaries.append(
            RoleSummary(
                name,
                warp,
                len(durations),
                percentile(durations, 0.5) if durations else 0.0,
                percentile(durations, 0.9) if durations else 0.0,
                sum(durations),
                waits,
            )
        )
    return RoleReport(tuple(summaries))
