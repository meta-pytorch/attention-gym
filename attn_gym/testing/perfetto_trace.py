"""Read native Perfetto slices with their process and track."""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path

from perfetto.protos.perfetto.trace.perfetto_trace_pb2 import (
    CounterDescriptor,
    Trace,
    TrackEvent,
)


@dataclass(frozen=True)
class Slice:
    process: str
    track: str
    name: str
    start_ns: int
    end_ns: int
    args: dict
    flows_out: tuple[int, ...]
    flows_in: tuple[int, ...]
    thread_dur_ns: int | None = None


def annotation_value(annotation):
    return getattr(annotation, annotation.WhichOneof("value"))


def read_slices(path: str | Path) -> list[Slice]:
    """Return slices in begin order, checking begin/end nesting.

    Raise on an end without a begin or a slice left open.
    """
    trace = Trace()
    trace.ParseFromString(Path(path).read_bytes())
    names: dict[int, str] = {}
    parents: dict[int, int] = {}
    thread_time_tracks: set[int] = set()
    for packet in trace.packet:
        if packet.HasField("track_descriptor"):
            descriptor = packet.track_descriptor
            if descriptor.HasField("process"):
                names[descriptor.uuid] = descriptor.process.process_name
            else:
                names[descriptor.uuid] = descriptor.name
                parents[descriptor.uuid] = descriptor.parent_uuid
                if (
                    descriptor.HasField("counter")
                    and descriptor.counter.type == CounterDescriptor.COUNTER_THREAD_TIME_NS
                ):
                    thread_time_tracks.add(descriptor.uuid)

    def root_process(uuid: int) -> str:
        seen: set[int] = set()
        while uuid in parents and parents[uuid] != uuid:
            if uuid in seen:
                raise ValueError(f"cyclic track parent_uuid chain at {uuid}")
            seen.add(uuid)
            uuid = parents[uuid]
        return names[uuid]

    def thread_time(event: TrackEvent) -> int | None:
        for uuid, value in zip(event.extra_counter_track_uuids, event.extra_counter_values):
            if uuid in thread_time_tracks:
                return value
        return None

    open_slices: dict[int, list[tuple[int, int | None, TrackEvent]]] = {}
    slices = []
    for packet in trace.packet:
        event = packet.track_event
        if not packet.HasField("track_event"):
            continue
        stack = open_slices.setdefault(event.track_uuid, [])
        if event.type == TrackEvent.TYPE_SLICE_BEGIN:
            stack.append((packet.timestamp, thread_time(event), event))
        elif event.type == TrackEvent.TYPE_SLICE_END:
            assert stack, f"slice end without a begin on {names[event.track_uuid]!r}"
            start, start_tt, begin = stack.pop()
            end_tt = thread_time(event)
            thread_dur = end_tt - start_tt if start_tt is not None and end_tt is not None else None
            slices.append(
                Slice(
                    root_process(event.track_uuid),
                    names[event.track_uuid],
                    begin.name,
                    start,
                    packet.timestamp,
                    {item.name: annotation_value(item) for item in begin.debug_annotations},
                    tuple(begin.flow_ids),
                    tuple(begin.terminating_flow_ids),
                    thread_dur,
                )
            )
    assert not any(open_slices.values()), "a slice was left open"
    return sorted(slices, key=lambda item: (item.start_ns, -item.end_ns))
