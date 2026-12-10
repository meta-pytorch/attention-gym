"""Host-only tests of the profiler's range model: decoding, statistics, joins and traces."""

from pathlib import Path

import pytest

pytest.importorskip("cutlass")  # attn_gym.warpdrive.profiler imports CuTeDSL

import torch
from perfetto.protos.perfetto.trace.perfetto_trace_pb2 import Trace, TrackEvent

from attn_gym.testing.perfetto_trace import read_slices
from attn_gym.warpdrive import profiler
from attn_gym.warpdrive.cache._key import module_closure
from attn_gym.warpdrive.profiler import (
    Range,
    TagTable,
    allocate_profile_buffer,
    decode_ranges,
    overlap_between,
    summarize_by_tag,
    write_ranges,
)
from attn_gym.warpdrive.profiler.host import check_counts
from attn_gym.warpdrive.profiler.ops import PAYLOAD_FLAG
from attn_gym.warpdrive.profiler.pipeline import (
    Dependency,
    PipelinePlan,
    Region,
    Resource,
    Role,
    analyze_pipeline,
    join,
)


def span(name: str, start_ns: int, dur_ns: int, cta: int = 0, **fields) -> Range:
    return Range(name, start_ns, start_ns + dur_ns, (cta,), **fields)


def test_summarize_by_tag_reports_duration_statistics():
    ranges = [
        span("load", 0, 10),
        span("load", 20, 20),
        span("load", 50, 30),
        span("store", 90, 5),
    ]

    summaries = summarize_by_tag(ranges)

    assert summaries["load"].count == 3
    assert summaries["load"].total_ns == 60
    assert summaries["load"].mean_ns == 20
    assert summaries["load"].min_ns == 10
    assert summaries["load"].p50_ns == 20
    assert summaries["load"].p95_ns == 29
    assert summaries["load"].max_ns == 30
    assert summaries["store"].p50_ns == 5


def test_overlap_between_merges_intervals_and_isolates_ctas():
    ranges = [
        span("load", 0, 10),
        span("load", 20, 10),
        span("compute", 5, 10),
        span("compute", 25, 10),
        span("compute", 0, 100, cta=1),
    ]

    overlap = overlap_between(ranges, "load", "compute")

    assert overlap.overlap_ns == 10
    assert overlap.left_total_ns == 20
    assert overlap.right_total_ns == 120
    assert overlap.left_fraction == 0.5
    assert overlap.right_fraction == 10 / 120

    global_overlap = overlap_between(ranges, "load", "compute", same_cta=False)
    assert global_overlap.overlap_ns == 20
    assert global_overlap.left_fraction == 1.0


def test_check_counts_reports_too_few_and_too_many():
    ranges = [span("load", 0, 10), span("load", 20, 10), span("load", 0, 10, cta=1)]

    with pytest.raises(RuntimeError, match="Expected 2 events.*unit 1: 1"):
        check_counts(ranges, num_units=2, expected_per_unit=2)
    with pytest.raises(RuntimeError, match="Expected 1 events.*unit 0: 2"):
        check_counts(ranges, num_units=2, expected_per_unit=1)


def test_decode_full_records_with_payloads():
    """PAYLOAD_FLAG marks a signed high-half payload; plain tags decode with payload None."""
    prof = allocate_profile_buffer(2, 2, device="cpu")
    buf = prof.tensor.view(2, prof.slice_size)
    buf[0, 1:5] = torch.tensor([100, 5, 1, 3])  # plain record: tag 1, warp 3
    word = 2 | PAYLOAD_FLAG | (-7 << 32)
    buf[1, 5:9] = torch.tensor([200, 6, word, 4])  # slot 1 of unit 1: tag 2, payload -7
    assert decode_ranges(prof, TagTable(["a", "plain", "item"])) == [
        Range("plain", 100, 105, (0,), warp=3, slot=0),
        Range("item", 200, 206, (1,), warp=4, slot=1, payload=-7),
    ]


def compact_record(ts_lo: int, dur_ns: int, tag: int) -> int:
    """Pack one compact record: ``tag(8) | dur_ns(24) | ts_lo32(32)``, as a signed int64."""
    word = ts_lo | dur_ns << 32 | tag << 56
    return word - (1 << 64) if word >= 1 << 63 else word


def compact_buffer(units: list[list[int]], max_events: int):
    """A CPU compact profile buffer: each unit's anchor followed by its records."""
    prof = allocate_profile_buffer(max_events, len(units), device="cpu", compact=True)
    grid = prof.tensor.view(len(units), prof.slice_size)
    for unit, words in enumerate(units):
        grid[unit, : len(words)] = torch.tensor(words)
    return prof


def test_compact_decode_reconstructs_starts_around_the_anchor():
    """Decode starts on either side of an anchor and across a 2^32 ns boundary.

    A warp can read its start before warp 0 writes the anchor.
    """
    anchor = (8 << 32) + 1_000
    wrapped_anchor = (8 << 32) - 50  # unit 1's events start past the 2^32 ns boundary
    prof = compact_buffer(
        [
            [anchor, compact_record(900, 20, 0), compact_record(1_500, 5, 1)],
            [wrapped_anchor, compact_record(30, 10, 1)],
        ],
        max_events=2,
    )

    assert decode_ranges(prof, TagTable(["early", "late"])) == [
        Range("early", anchor - 100, anchor - 80, (0,), slot=0),
        Range("late", anchor + 500, anchor + 505, (0,), slot=1),
        Range("late", wrapped_anchor + 80, wrapped_anchor + 90, (1,), slot=0),
    ]


def test_compact_decode_rejects_records_without_an_anchor():
    prof = compact_buffer([[1 << 40, compact_record(1, 2, 0)], [0, compact_record(1, 2, 0)]], 1)
    with pytest.raises(RuntimeError, match=r"units \[1\] hold 1 record\(s\) but no anchor"):
        decode_ranges(prof, TagTable(["t"]))


def test_write_ranges_lays_out_processes_tracks_and_flows(tmp_path):
    """Export one process per CTA in CTA order, with one track per warp.

    Crossing ranges split onto an overlap lane; nested ranges stay on the same lane.
    A flow joins its two slices.
    """
    producer = span("row", 0, 10, cta=0, warp=1, payload=7)
    consumer = span("row", 20, 10, cta=1, warp=1, payload=8)
    ranges = [
        consumer,
        producer,
        span("inner", 2, 3, cta=0, warp=1),  # nested in the producer
        span("crossing", 5, 10, cta=0, warp=1),  # crosses the producer's end
        span("empty", 10, 0, cta=0, warp=1),  # empty, where the producer ends
        span("other", 1, 1, cta=0, warp=0),
    ]

    path = write_ranges(
        tmp_path / "ranges.json",
        ranges,
        name=lambda r: f"{r.name} {r.payload}" if r.payload is not None else r.name,
        flows=[(producer, consumer)],
    )

    assert path.suffix == ".pftrace"
    slices = {item.name: item for item in read_slices(path)}
    assert {name: (s.process, s.track) for name, s in slices.items()} == {
        "row 7": ("CTA 0", "warp 1"),
        "row 8": ("CTA 1", "warp 1"),
        "inner": ("CTA 0", "warp 1"),
        "crossing": ("CTA 0", "warp 1 overlap"),
        "empty": ("CTA 0", "warp 1"),
        "other": ("CTA 0", "warp 0"),
    }
    assert (slices["row 7"].start_ns, slices["row 8"].end_ns) == (0, 30)
    assert slices["row 7"].args["payload"] == 7
    assert slices["row 7"].flows_out == slices["row 8"].flows_in != ()
    assert slices["row 7"].thread_dur_ns is None


def test_write_ranges_encodes_thread_dur_for_disjoint_and_nested_slices(tmp_path):
    """thread_dur populates COUNTER_THREAD_TIME_NS for solid work, faded waits, nesting, and
    overlap lanes without PID collisions or fractional-rounding loss."""
    from attn_gym.warpdrive.profiler.perfetto import TraceBuilder

    ranges = [
        span("work", 0, 500, cta=6891, warp=0),
        span("ab.wait", 500, 1000, cta=6891, warp=0),
        span("outer", 0, 1000, cta=6891, warp=1),
        span("ab.acquire", 200, 500, cta=6891, warp=1),
        # Zero-length child at midpoint of a 10 ns slice with thread_dur=1 must keep 1 ns.
        span("tiny.wait", 0, 10, cta=27908, warp=0),
        span("zero", 5, 0, cta=27908, warp=0),
        # Crossing timed slices split onto child overlap lanes under one logical thread.
        span("cross_a", 0, 20, cta=27908, warp=1),
        span("cross_b", 10, 20, cta=27908, warp=1),
    ]
    path = write_ranges(
        tmp_path / "thread_time.pftrace",
        ranges,
        thread_dur=lambda r: (
            1
            if "." in r.name
            else (None if r.name in {"outer", "zero", "cross_b"} else r.duration_ns)
        ),
    )
    slices = {item.name: item for item in read_slices(path)}
    assert slices["work"].thread_dur_ns == 500
    assert slices["ab.wait"].thread_dur_ns == 1
    assert slices["ab.acquire"].thread_dur_ns == 1
    assert slices["outer"].thread_dur_ns == 501
    assert slices["tiny.wait"].thread_dur_ns == 1
    assert slices["zero"].thread_dur_ns == 0
    assert (slices["cross_a"].process, slices["cross_a"].thread_dur_ns) == ("CTA 27908", 20)
    assert (slices["cross_b"].process, slices["cross_b"].thread_dur_ns) == ("CTA 27908", 20)

    # CTA 6891 and CTA 27908 previously collided mod 2**31; PIDs must be distinct.
    trace = Trace()
    trace.ParseFromString(path.read_bytes())
    pids = {
        p.track_descriptor.process.process_name: p.track_descriptor.process.pid
        for p in trace.packet
        if p.HasField("track_descriptor") and p.track_descriptor.HasField("process")
    }
    assert pids["CTA 6891"] != pids["CTA 27908"]
    tids = {
        p.track_descriptor.thread.tid
        for p in trace.packet
        if p.HasField("track_descriptor") and p.track_descriptor.HasField("thread")
    }
    assert tids.isdisjoint(pids.values())

    # Track description, counter unit_name, and uniform thread descriptors in timed processes.
    meta = TraceBuilder()
    p = meta.process("cta0", "CTA 0")
    timed = meta.track(p, "w0", "cg0", rank=0, description="compute role")
    untimed = meta.track(p, "w1", "gate_load", rank=1, description="loader role")
    cnt = meta.track(
        p, "c0", "ring q", rank=10, counter=True, description="slots", unit_name="slots"
    )
    meta.slice(timed, 0, 100, "q.wait", thread_dur_ns=1)
    meta.slice(untimed, 0, 100, "prod gate")
    meta.counter(cnt, 0, 1)
    meta_trace = Trace()
    meta_trace.ParseFromString(meta.serialize())
    descs = {
        p.track_descriptor.name: p.track_descriptor
        for p in meta_trace.packet
        if p.HasField("track_descriptor") and p.track_descriptor.name
    }
    assert descs["cg0"].description == "compute role"
    assert descs["gate_load"].HasField("thread")
    assert descs["ring q"].description == "slots"
    assert descs["ring q"].counter.unit_name == "slots"

    # Reverse-order tracks and same-timestamp flows that revisit a lane (A.parent ->
    # B.bridge -> A.child) must emit BEGIN packets in exact dependency order.
    chain = TraceBuilder()
    cp = chain.process("c", "CTA 0")
    t3 = chain.track(cp, "t3", "r3")
    t2 = chain.track(cp, "t2", "r2")
    t1 = chain.track(cp, "t1", "r1")
    t0 = chain.track(cp, "t0", "r0")
    chain.slice(t0, 0, 100, "parent", flows_out=(10,))
    chain.slice(t1, 0, 50, "bridge", flows_in=(10,), flows_out=(11,))
    chain.slice(t0, 0, 10, "child", flows_in=(11,), flows_out=(1,))
    chain.slice(t2, 0, 10, "hop1", flows_in=(1,), flows_out=(2,))
    chain.slice(t3, 0, 10, "hop2", flows_in=(2,))
    chain_path = chain.write(tmp_path / "chain.pftrace")
    chain_trace = Trace()
    chain_trace.ParseFromString(chain_path.read_bytes())
    begin_names = [
        p.track_event.name
        for p in chain_trace.packet
        if p.HasField("track_event")
        and p.track_event.type == TrackEvent.TYPE_SLICE_BEGIN
        and p.timestamp == 0
    ]
    assert begin_names == ["parent", "bridge", "child", "hop1", "hop2"]
    # Multi-lane timed thread: merge-group lanes keep description & display name without
    # carrying their own thread descriptor, and instants route onto lane 0 (not thread uuid).
    ml = TraceBuilder()
    mlp = ml.process("p", "CTA 0")
    mlt = ml.track(mlp, "t", "worker", description="worker help")
    ml.slice(mlt, 0, 60, "a", thread_dur_ns=60)
    ml.slice(mlt, 30, 90, "b", thread_dur_ns=1)
    ml.instant(mlt, 20, "mark", {})
    ml_trace = Trace()
    ml_trace.ParseFromString(ml.write(tmp_path / "ml.pftrace").read_bytes())
    ml_lanes = [
        p.track_descriptor
        for p in ml_trace.packet
        if p.HasField("track_descriptor") and p.track_descriptor.sibling_merge_key
    ]
    assert len(ml_lanes) == 2 and all(not d.HasField("thread") for d in ml_lanes)
    assert all(d.name == "worker" and d.description == "worker help" for d in ml_lanes)
    inst_pkt = next(
        p
        for p in ml_trace.packet
        if p.HasField("track_event") and p.track_event.type == TrackEvent.TYPE_INSTANT
    )
    assert inst_pkt.track_event.track_uuid == ml_lanes[0].uuid

    # An empty slice flowing into a longer slice starting at the same tick on one lane
    # closes before the longer slice opens (valid non-nested order, no false cycle).
    empty_flow = TraceBuilder()
    efp = empty_flow.process("p", "CTA 0")
    eft = empty_flow.track(efp, "r", "role")
    empty_flow.slice(eft, 5, 5, "a", flows_out=(7,))
    empty_flow.slice(eft, 5, 9, "b", flows_in=(7,))
    ef_path = empty_flow.write(tmp_path / "empty_flow.pftrace")
    ef_trace = Trace()
    ef_trace.ParseFromString(ef_path.read_bytes())
    ef_begins = [
        p.track_event.name
        for p in ef_trace.packet
        if p.HasField("track_event") and p.track_event.type == TrackEvent.TYPE_SLICE_BEGIN
    ]
    assert ef_begins == ["a", "b"]

    # Cyclic equal-timestamp flows raise ValueError rather than silently dropping flows.
    cyc = TraceBuilder()
    cycp = cyc.process("p", "CTA 0")
    ca = cyc.track(cycp, "a", "a")
    cb = cyc.track(cycp, "b", "b")
    cyc.slice(ca, 0, 10, "a", flows_out=(1,), flows_in=(2,))
    cyc.slice(cb, 0, 10, "b", flows_out=(2,), flows_in=(1,))
    with pytest.raises(ValueError, match="cyclic flow"):
        cyc.write(tmp_path / "cyc.pftrace")

    # Cyclic parent_uuid chain in a protobuf trace raises ValueError in read_slices.
    bad_tr = Trace()
    p1 = bad_tr.packet.add().track_descriptor
    p1.uuid, p1.parent_uuid, p1.name = 10, 20, "a"
    p2 = bad_tr.packet.add().track_descriptor
    p2.uuid, p2.parent_uuid, p2.name = 20, 10, "b"
    ev = bad_tr.packet.add()
    ev.timestamp, ev.track_event.track_uuid, ev.track_event.name = 0, 10, "s"
    ev.track_event.type = TrackEvent.TYPE_SLICE_BEGIN
    ev2 = bad_tr.packet.add()
    ev2.timestamp, ev2.track_event.track_uuid = 5, 10
    ev2.track_event.type = TrackEvent.TYPE_SLICE_END
    bad_path = tmp_path / "bad_cycle.pftrace"
    bad_path.write_bytes(bad_tr.SerializeToString())
    with pytest.raises(ValueError, match="cyclic track parent_uuid"):
        read_slices(bad_path)

    with pytest.raises(ValueError, match="outside"):
        write_ranges(tmp_path / "neg.pftrace", [span("x", 0, 10)], thread_dur=lambda _: -1)
    with pytest.raises(ValueError, match="outside"):
        write_ranges(tmp_path / "over.pftrace", [span("x", 0, 10)], thread_dur=lambda _: 11)
    builder = TraceBuilder()
    proc = builder.process("p", "p")
    cnt = builder.track(proc, "c", "c", counter=True)
    with pytest.raises(ValueError, match="counter track"):
        builder.slice(cnt, 0, 10, "bad")


def warp_plan(iteration_name: str = "item") -> PipelinePlan:
    """A producer warp and a consumer warp handing items over a two-slot ring."""
    plan = PipelinePlan("ring", iteration_name=iteration_name)
    plan.add_role(Role("prod", "Producer", 2, 3))
    plan.add_role(Role("cons", "Consumer", 0, 2))
    plan.add_resource(Resource("ring", "ring", 2))
    plan.add_region(Region("prod", "prod", "prod", 0, 1))
    plan.add_region(Region("cons", "cons", "cons", 0, 1))
    plan.add_dependency(Dependency("prod", "cons", "ring"))
    plan.add_dependency(Dependency("cons", "prod", "ring", distance=2, kind="reuse"))
    return plan


def test_join_uses_the_waits_traced_inside_a_region():
    """Use nested ``ring.wait`` ranges as measured waits, not other nested regions.

    Each role has one recording warp. Roles without traced waits keep inferred waits.
    """
    ranges = [
        span("prod", 0, 100, warp=2),
        span("wait", 10, 15, warp=2),  # only qualified waits count in a plan region
        span("prod", 100, 100, warp=2),
        span("cons", 50, 150, warp=0),
        span("ring.wait", 50, 60, warp=0),
        span("store", 120, 10, warp=0),  # a user region, not a wait
        span("cons", 200, 150, warp=0),
        span("ring.wait", 200, 10, warp=0),
        span("inner.sync", 205, 5, warp=0),  # each sample counts, even inside another wait
        span("ring.wait", 220, 5, warp=0),
        span("cons", 0, 10, cta=1, warp=0),  # another CTA
    ]
    timeline = warp_plan().schedule(iterations=2)

    measured = join(ranges, timeline)

    assert measured.cta == (0,)
    waits = {(r.name, r.iteration): r.wait_ns for r in measured.regions}
    assert waits == {("prod", 0): None, ("prod", 1): None, ("cons", 0): 60, ("cons", 1): 20}
    blockers = {(b.name, b.iteration): b for b in analyze_pipeline(timeline, measured).blockers}
    consumer = blockers[("cons", 0)]
    assert (consumer.wait_source, consumer.wait_inside_ns, consumer.busy_ns) == (
        "measured",
        60,
        90,
    )
    assert blockers[("prod", 1)].wait_source == "inferred"


def test_join_treats_compact_ranges_as_one_recorder_per_role():
    ranges = [
        span(name, 100 * i + offset, 40)
        for i in range(3)
        for name, offset in [("prod", 0), ("cons", 50)]
    ]
    measured = join(ranges, warp_plan().schedule(iterations=3))
    assert [(r.name, r.iteration, r.sample_count) for r in measured.regions][:2] == [
        ("prod", 0, 1),
        ("cons", 0, 1),
    ]
    with pytest.raises(ValueError, match="role 'cons' recorded 'cons' 3 times"):
        join(ranges, warp_plan().schedule(iterations=2))


PROFILER = Path(profiler.__file__).resolve().parent


def test_recording_kernels_key_only_the_profilers_device_code():
    """Recording ranges must key only the profiler's device code.

    The compile key follows imports, but decoding, analysis, and plans do not affect codegen.
    """
    closure = module_closure(PROFILER.parent / "tracing.py")
    assert {
        path.relative_to(PROFILER).as_posix() for path in closure if path.is_relative_to(PROFILER)
    } == {"ops.py"}


def test_package_imports_of_device_code_key_no_host_code(tmp_path):
    """A recorder imported through its package keys the package and device module.

    Lazily exported host modules stay out of the key.
    """
    kernel = tmp_path / "kernel.py"
    kernel.write_text("from attn_gym.warpdrive.profiler import compact_profile_region\n")
    closure = module_closure(kernel)
    assert {
        path.relative_to(PROFILER).as_posix() for path in closure if path.is_relative_to(PROFILER)
    } == {"__init__.py", "ops.py"}
