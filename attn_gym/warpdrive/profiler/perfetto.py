"""The profiler's Perfetto writer: native TrackEvent traces of ranges and pipeline captures.

``TraceBuilder`` holds processes, named tracks, slices, flows, instants and counters, all in
integer nanoseconds. Slices that cross on one track rather than nest move to sibling
"overlap" lanes, which Perfetto merges back under the track's name. ``write_ranges`` lays out
decoded ``Range``s and ``pipeline.perfetto.write_pipeline_perfetto`` a joined capture, both
with this builder. The ``perfetto`` package is imported only when a trace is built.
"""

from __future__ import annotations

import hashlib
from collections import defaultdict
from collections.abc import Callable, Iterable, Iterator, Mapping
from dataclasses import dataclass, field
from graphlib import CycleError, TopologicalSorter
from pathlib import Path

from attn_gym.warpdrive.profiler.ranges import Range

__all__ = ["TraceBuilder", "stable_id", "trace_file", "write_ranges"]

SEQUENCE_ID = 2001


def stable_id(*parts: object) -> int:
    """Return a deterministic nonzero uint64 identifier."""
    payload = "\0".join(str(part) for part in parts).encode()
    return int.from_bytes(hashlib.blake2b(payload, digest_size=8).digest(), "little") or 1


def trace_file(path: str | Path) -> Path:
    """Return the native trace path for ``path``.

    ``.pftrace`` replaces a ``.json``/``.json.gz`` suffix and is appended to any other suffix
    except ``.pftrace``/``.perfetto-trace``.
    """
    path = Path(path)
    if path.suffix in {".pftrace", ".perfetto-trace"}:
        return path
    if path.suffixes[-2:] == [".json", ".gz"]:
        return path.with_suffix("").with_suffix(".pftrace")
    if path.suffix == ".json":
        return path.with_suffix(".pftrace")
    return Path(f"{path}.pftrace")


@dataclass
class _Slice:
    start_ns: int
    end_ns: int
    name: str
    args: Mapping[str, object]
    flows_out: tuple[int, ...]
    flows_in: tuple[int, ...]
    thread_dur_ns: int | None = None


@dataclass
class _Track:
    parent: int
    name: str
    rank: int
    counter: bool = False
    description: str = ""
    unit_name: str = ""
    slices: list[_Slice] = field(default_factory=list)
    instants: list[tuple[int, str, Mapping[str, object]]] = field(default_factory=list)
    samples: list[tuple[int, int | float]] = field(default_factory=list)


def nesting_lanes(slices: list[_Slice]) -> list[list[_Slice]]:
    """Split one track's slices into lanes on which every two slices nest or are disjoint.

    Slices are placed by start, longer first, except an empty slice flowing into a slice
    starting at the same tick is placed first so it closes before the target opens. A lane
    takes a slice that starts after its open slices end or fits inside its innermost open one.
    """
    incoming_at: dict[int, set[int]] = defaultdict(set)
    for item in slices:
        if item.flows_in:
            incoming_at[item.start_ns].update(item.flows_in)

    def _lane_key(item: _Slice) -> tuple[int, int, int]:
        incoming = incoming_at.get(item.start_ns)
        precedes_at_start = (
            item.start_ns == item.end_ns
            and bool(incoming)
            and any(fid in incoming for fid in item.flows_out)
        )
        return (item.start_ns, 0 if precedes_at_start else 1, -item.end_ns)

    lanes: list[list[_Slice]] = []
    open_ends: list[list[int]] = []
    for item in sorted(slices, key=_lane_key):
        for lane, ends in zip(lanes, open_ends, strict=True):
            while ends and ends[-1] <= item.start_ns:
                ends.pop()
            if not ends or item.end_ns <= ends[-1]:
                lane.append(item)
                ends.append(item.end_ns)
                break
        else:
            lanes.append([item])
            open_ends.append([item.end_ns])
    return lanes


def lane_markers(lane: list[_Slice]) -> list[tuple[int, _Slice | None]]:
    """Begin (slice) and end (None) markers of one lane in emission order.

    Timestamps never decrease. A slice ends before one starting at its end begins, and an empty
    slice ends right after its own begin.
    """
    markers: list[tuple[int, _Slice | None]] = []
    open_slices: list[_Slice] = []
    for item in lane:
        while open_slices and open_slices[-1].end_ns <= item.start_ns:
            markers.append((open_slices.pop().end_ns, None))
        markers.append((item.start_ns, item))
        open_slices.append(item)
    markers.extend((item.end_ns, None) for item in reversed(open_slices))
    return markers


def lane_thread_times(markers: list[tuple[int, _Slice | None]]) -> list[int]:
    """Monotonic ``COUNTER_THREAD_TIME_NS`` values paired with ``markers``.

    Each exposed interval advances by the innermost open slice's ``thread_dur_ns`` rate (or
    wall duration when ``None``), using cumulative integer scaling so sub-intervals never
    lose fractional nanoseconds across zero-length or nested children.
    """
    values: list[int] = []
    open_slices: list[tuple[_Slice, int]] = []
    thread_ns = previous_ns = 0
    for timestamp_ns, marker in markers:
        if open_slices and timestamp_ns > previous_ns:
            elapsed_ns = timestamp_ns - previous_ns
            top, exposed_ns = open_slices[-1]
            if top.thread_dur_ns is None:
                thread_ns += elapsed_ns
            else:
                span = top.end_ns - top.start_ns
                new_exposed = exposed_ns + elapsed_ns
                thread_ns += (
                    new_exposed * top.thread_dur_ns // span
                    - exposed_ns * top.thread_dur_ns // span
                )
                open_slices[-1] = (top, new_exposed)
        values.append(thread_ns)
        if marker is None:
            open_slices.pop()
        else:
            open_slices.append((marker, 0))
        previous_ns = timestamp_ns
    return values


def _ordered_events(
    events_by_ts: dict[int, dict[int, list[tuple]]],
) -> Iterator[tuple[int, int, tuple]]:
    """Yield ``(timestamp_ns, lane_uuid, payload)`` in timestamp order.

    At a shared timestamp, individual events are topologically ordered by both their
    intra-lane sequence (preserving begin/end nesting) and ``flows_out -> flows_in``
    dependencies (so Perfetto sees flow sources before targets, even when flows revisit a
    lane at the same timestamp). Raises ``ValueError`` on cyclic equal-timestamp flows.
    """
    for ts in sorted(events_by_ts):
        nodes: list[tuple[int, tuple]] = []
        sorter: TopologicalSorter[int] = TopologicalSorter()
        flow_src: dict[int, int] = {}
        for lane_id, lane_events in events_by_ts[ts].items():
            prev: int | None = None
            for payload in lane_events:
                node = len(nodes)
                nodes.append((lane_id, payload))
                sorter.add(node) if prev is None else sorter.add(node, prev)
                prev = node
                if payload[0] == "slice" and payload[1] is not None:
                    for fid in payload[1].flows_out:
                        flow_src[fid] = node
        for node, (_, payload) in enumerate(nodes):
            if payload[0] == "slice" and payload[1] is not None:
                for fid in payload[1].flows_in:
                    src = flow_src.get(fid)
                    if src is not None:
                        sorter.add(node, src)
        try:
            order = list(sorter.static_order())
        except CycleError as err:
            cycle_fids = sorted(
                {
                    fid
                    for node in err.args[1]
                    for payload in (nodes[node][1],)
                    if payload[0] == "slice" and payload[1] is not None
                    for fid in (*payload[1].flows_in, *payload[1].flows_out)
                }
            )
            raise ValueError(
                f"cyclic flow dependency at {ts} ns involving flows {cycle_fids}"
            ) from None
        for node in order:
            lane_id, payload = nodes[node]
            yield ts, lane_id, payload


def add_annotation(event, name: str, value: object) -> None:
    """Attach one scalar or string debug annotation to a TrackEvent."""
    annotation = event.debug_annotations.add()
    annotation.name = name
    match value:
        case bool():
            annotation.bool_value = value
        case int():
            annotation.int_value = value
        case float():
            annotation.double_value = value
        case _:
            annotation.string_value = str(value)


class TraceBuilder:
    """Collect a trace's tracks and events; ``write`` serializes them as TrackEvent packets."""

    def __init__(self) -> None:
        self.processes: dict[int, tuple[str, int]] = {}
        self.tracks: dict[int, _Track] = {}

    def process(self, key: object, name: str, *, rank: int | None = None) -> int:
        """Add (or return) the process for ``key``; processes sort by ``rank``, then order."""
        uuid = stable_id("process", key)
        self.processes.setdefault(uuid, (name, len(self.processes) if rank is None else rank))
        return uuid

    def track(
        self,
        process: int,
        key: object,
        name: str,
        *,
        rank: int | None = None,
        counter: bool = False,
        description: str = "",
        unit_name: str = "",
    ) -> int:
        """Add (or return) a track of ``process``; tracks sort by ``rank``, then order."""
        uuid = stable_id("track", process, key)
        if uuid not in self.tracks:
            siblings = sum(track.parent == process for track in self.tracks.values())
            self.tracks[uuid] = _Track(
                process,
                name,
                siblings if rank is None else rank,
                counter,
                description,
                unit_name,
            )
        return uuid

    def slice(
        self,
        track: int,
        start_ns: int,
        end_ns: int,
        name: str,
        *,
        args: Mapping[str, object] | None = None,
        flows_out: Iterable[int] = (),
        flows_in: Iterable[int] = (),
        thread_dur_ns: int | None = None,
    ) -> None:
        """Add one slice; ``flows_out``/``flows_in`` are the ids of flows leaving/ending at it.

        When ``thread_dur_ns`` is set, the track carries a ``COUNTER_THREAD_TIME_NS`` counter so
        Perfetto draws slices with ``0 < thread_dur_ns < end_ns - start_ns`` partially
        filled/faded (Perfetto leaves ``slice.thread_dur`` unset for a 0 delta, so use 1 ns to
        fade a positive-duration wait). ``thread_dur_ns`` applies to the slice's exposed time;
        an enclosing slice accumulates its children's thread time plus its own exposed share.
        """
        target = self.tracks[track]
        if target.counter:
            raise ValueError(f"cannot add slice {name!r} to counter track {target.name!r}")
        if end_ns < start_ns:
            raise ValueError(f"slice {name!r} ends at {end_ns} before its start {start_ns}")
        if thread_dur_ns is not None and not 0 <= thread_dur_ns <= end_ns - start_ns:
            raise ValueError(
                f"slice {name!r} thread_dur_ns {thread_dur_ns} outside [0, {end_ns - start_ns}]"
            )
        target.slices.append(
            _Slice(
                start_ns,
                end_ns,
                name,
                args or {},
                tuple(flows_out),
                tuple(flows_in),
                thread_dur_ns,
            )
        )

    def instant(
        self, track: int, timestamp_ns: int, name: str, args: Mapping[str, object]
    ) -> None:
        self.tracks[track].instants.append((timestamp_ns, name, args))

    def counter(self, track: int, timestamp_ns: int, value: float) -> None:
        self.tracks[track].samples.append((timestamp_ns, value))

    def serialize(self) -> bytes:
        """Build the trace: descriptors first, then events in timestamp order."""
        try:
            from perfetto.protos.perfetto.trace.perfetto_trace_pb2 import (
                CounterDescriptor,
                TrackDescriptor,
                TrackEvent,
            )
            from perfetto.trace_builder.proto_builder import TraceProtoBuilder
        except ImportError as error:
            raise ImportError("writing Perfetto traces needs the 'perfetto' package") from error

        builder = TraceProtoBuilder()
        proc_ord = getattr(TrackDescriptor, "PROCESS_ORDERING_EXPLICIT", None)
        thr_ord = getattr(TrackDescriptor, "THREAD_ORDERING_EXPLICIT", None)
        if self.processes and proc_ord is not None and thr_ord is not None:
            root = builder.add_packet().track_descriptor
            root.uuid = 0
            root.process_ordering = proc_ord
            root.thread_ordering = thr_ord
        process_pids: dict[int, int] = {}
        for pid, (uuid, (name, rank)) in enumerate(self.processes.items(), start=1):
            process_pids[uuid] = pid
            descriptor = builder.add_packet().track_descriptor
            descriptor.uuid = uuid
            descriptor.process.pid = pid
            descriptor.process.process_name = name
            descriptor.child_ordering = TrackDescriptor.EXPLICIT
            if thr_ord is not None:
                descriptor.thread_ordering = thr_ord
            descriptor.sibling_order_rank = rank

        # When any track in a process carries thread time, give every slice track in that
        # process a thread descriptor so Perfetto keeps all roles grouped above counters.
        timed_processes = {
            track.parent
            for track in self.tracks.values()
            if not track.counter and any(item.thread_dur_ns is not None for item in track.slices)
        }
        next_tid = len(process_pids) + 1
        events_by_ts: dict[int, dict[int, list[tuple]]] = defaultdict(lambda: defaultdict(list))

        def _attach_thread(desc, parent: int, name: str, description: str) -> None:
            nonlocal next_tid
            if description:
                desc.description = description
                desc.disallow_merging_with_system_tracks = True
            desc.thread.pid = process_pids[parent]
            desc.thread.tid = next_tid
            desc.thread.thread_name = name
            next_tid += 1

        for track_uuid, track in self.tracks.items():
            lanes = nesting_lanes(track.slices) or [[]]
            has_thread_time = not track.counter and any(
                item.thread_dur_ns is not None for item in track.slices
            )
            is_thread = not track.counter and track.parent in timed_processes
            multi_lane_thread = is_thread and len(lanes) > 1
            # Perfetto ignores sibling_merge_behavior on tracks with a thread descriptor,
            # so multi-lane thread tracks hang all lanes under one logical thread descriptor.
            lane_parent = track.parent
            if multi_lane_thread:
                thread_desc = builder.add_packet().track_descriptor
                thread_desc.uuid = track_uuid
                thread_desc.parent_uuid = track.parent
                thread_desc.name = track.name
                thread_desc.child_ordering = TrackDescriptor.EXPLICIT
                thread_desc.sibling_order_rank = track.rank * 100
                _attach_thread(thread_desc, track.parent, track.name, track.description)
                lane_parent = track_uuid
            lane0_uuid = track_uuid
            for lane_index, lane in enumerate(lanes):
                if multi_lane_thread:
                    uuid = stable_id(track_uuid, "lane", lane_index)
                else:
                    uuid = track_uuid if lane_index == 0 else stable_id(track_uuid, lane_index)
                if lane_index == 0:
                    lane0_uuid = uuid
                lane_name = (
                    track.name if multi_lane_thread or lane_index == 0 else f"{track.name} overlap"
                )
                descriptor = builder.add_packet().track_descriptor
                descriptor.uuid = uuid
                descriptor.parent_uuid = lane_parent
                descriptor.name = lane_name
                descriptor.sibling_order_rank = (
                    lane_index if multi_lane_thread else track.rank * 100 + lane_index
                )
                if track.counter:
                    if track.description:
                        descriptor.description = track.description
                    descriptor.counter.SetInParent()
                    if track.unit_name:
                        descriptor.counter.unit_name = track.unit_name
                elif is_thread and not multi_lane_thread:
                    _attach_thread(descriptor, track.parent, lane_name, track.description)
                elif track.description and (multi_lane_thread or lane_index == 0):
                    descriptor.description = track.description
                tt_uuid: int | None = None
                if has_thread_time:
                    tt_uuid = stable_id("thread_time", uuid)
                    tt_desc = builder.add_packet().track_descriptor
                    tt_desc.uuid = tt_uuid
                    tt_desc.parent_uuid = track_uuid
                    tt_desc.counter.type = CounterDescriptor.COUNTER_THREAD_TIME_NS
                if len(lanes) > 1:
                    descriptor.sibling_merge_behavior = (
                        TrackDescriptor.SIBLING_MERGE_BEHAVIOR_BY_SIBLING_MERGE_KEY
                    )
                    descriptor.sibling_merge_key = str(track_uuid)
                markers = lane_markers(lane)
                thread_times = (
                    [(tt_uuid, value) for value in lane_thread_times(markers)]
                    if tt_uuid is not None
                    else [None] * len(markers)
                )
                for (ts, marker), thread_time in zip(markers, thread_times, strict=True):
                    events_by_ts[ts][uuid].append(("slice", marker, thread_time))
            for ts, name, args in track.instants:
                events_by_ts[ts][lane0_uuid].append(("instant", name, args))
            for ts, value in track.samples:
                events_by_ts[ts][track_uuid].append(("counter", value))

        for timestamp_ns, uuid, payload in _ordered_events(events_by_ts):
            packet = builder.add_packet()
            packet.timestamp = timestamp_ns
            packet.trusted_packet_sequence_id = SEQUENCE_ID
            event = packet.track_event
            event.track_uuid = uuid
            if payload[0] == "slice":
                _, marker, thread_time = payload
                if marker is None:
                    event.type = TrackEvent.TYPE_SLICE_END
                else:
                    event.type = TrackEvent.TYPE_SLICE_BEGIN
                    event.name = marker.name
                    event.flow_ids.extend(marker.flows_out)
                    event.terminating_flow_ids.extend(marker.flows_in)
                    for name, value in marker.args.items():
                        add_annotation(event, name, value)
                if thread_time is not None:
                    event.extra_counter_track_uuids.append(thread_time[0])
                    event.extra_counter_values.append(thread_time[1])
            elif payload[0] == "instant":
                event.type = TrackEvent.TYPE_INSTANT
                event.name = payload[1]
                for name, value in payload[2].items():
                    add_annotation(event, name, value)
            else:
                event.type = TrackEvent.TYPE_COUNTER
                if isinstance(payload[1], int):
                    event.counter_value = payload[1]
                else:
                    event.double_counter_value = payload[1]
        return builder.serialize()

    def write(self, path: str | Path) -> Path:
        """Write the trace to ``trace_file(path)`` and return that path."""
        output = trace_file(path)
        output.parent.mkdir(parents=True, exist_ok=True)
        output.write_bytes(self.serialize())
        return output


def cta_label(item: Range) -> str:
    return "CTA " + ",".join(map(str, item.cta))


def warp_or_name(item: Range) -> str:
    return item.name if item.warp is None else f"warp {item.warp}"


def write_ranges(
    path: str | Path,
    ranges: Iterable[Range],
    *,
    process: Callable[[Range], str] = cta_label,
    thread: Callable[[Range], str] = warp_or_name,
    name: Callable[[Range], str] | None = None,
    args: Callable[[Range], Mapping[str, object]] | None = None,
    flows: Iterable[tuple[Range, Range]] = (),
    thread_dur: Callable[[Range], int | None] | None = None,
) -> Path:
    """Write ``ranges`` as a Perfetto trace, in ns from the earliest start; return its path.

    ``process`` and ``thread`` label the process and track of each range (default: one
    process per CTA, one track per warp, or per range name for records without a warp).
    ``name`` names its slice (default ``Range.name``) and ``args`` adds slice arguments to the
    range's own (CTA, warp, slot, payload, start and duration). ``flows`` are
    ``(source, target)`` pairs drawn as arrows. ``thread_dur`` maps each range to an optional
    active thread duration in ns (emitted via ``COUNTER_THREAD_TIME_NS`` so slices with
    ``0 < thread_dur < duration_ns`` render partially filled/faded in Perfetto).
    """
    ranges = list(ranges)
    origin = min((item.start_ns for item in ranges), default=0)
    flow_out: dict[Range, list[int]] = defaultdict(list)
    flow_in: dict[Range, list[int]] = defaultdict(list)
    for index, (source, target) in enumerate(flows):
        flow_id = stable_id("flow", index)
        flow_out[source].append(flow_id)
        flow_in[target].append(flow_id)

    builder = TraceBuilder()
    # Processes in CTA order, tracks by warp (records without one last) then label.
    process_rank: dict[str, tuple] = {}
    track_rank: dict[tuple[str, str], tuple] = {}
    for item in ranges:
        process_label, thread_label = process(item), thread(item)
        process_rank[process_label] = min(process_rank.get(process_label, item.cta), item.cta)
        warp = (item.warp is None, item.warp or 0, thread_label)
        key = (process_label, thread_label)
        track_rank[key] = min(track_rank.get(key, warp), warp)
    process_ids = {
        label: builder.process(label, label, rank=rank)
        for rank, label in enumerate(sorted(process_rank, key=process_rank.__getitem__))
    }
    track_ids = {
        key: builder.track(process_ids[key[0]], key[1], key[1], rank=rank)
        for rank, key in enumerate(sorted(track_rank, key=lambda key: track_rank[key]))
    }
    for item in ranges:
        item_args: dict[str, object] = {
            "cta": ",".join(map(str, item.cta)),
            "start_ns": item.start_ns,
            "duration_ns": item.duration_ns,
        }
        for field_name in ("warp", "slot", "payload"):
            if getattr(item, field_name) is not None:
                item_args[field_name] = getattr(item, field_name)
        if args is not None:
            item_args.update(args(item))
        builder.slice(
            track_ids[(process(item), thread(item))],
            item.start_ns - origin,
            item.end_ns - origin,
            item.name if name is None else name(item),
            args=item_args,
            flows_out=flow_out.get(item, ()),
            flows_in=flow_in.get(item, ()),
            thread_dur_ns=None if thread_dur is None else thread_dur(item),
        )
    return builder.write(path)
