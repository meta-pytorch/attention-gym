"""role_summary and write_trace over IKET or globaltimer ranges."""

from types import SimpleNamespace

import pytest
from perfetto.protos.perfetto.trace.perfetto_trace_pb2 import Trace

from attn_gym.testing.perfetto_trace import read_slices
from attn_gym.warpdrive.channels import Sharing, Slots
from attn_gym.warpdrive.profiler.ranges import Range
from attn_gym.warpdrive.trace_session import role_summary, write_trace


def test_role_summary_containment():
    ranges = [
        Range("load", 0, 100, (0,), 4),
        Range("load", 100, 300, (0,), 4),
        Range("acquire", 10, 30, (0,), 4),  # bare operation names count too
        Range("turn.turn", 110, 150, (0,), 4),
        Range("inner.sync", 120, 130, (0,), 4),
        Range("user", 50, 70, (0,), 4),
        Range("ab.wait", 10, 30, (1,), 4),  # unrelated CTA
        Range("ab.peek", 10, 30, (0,), 5),  # unrelated warp
        Range("ab.tail", 290, 310, (0,), 4),  # not contained
    ]
    report = role_summary(ranges)
    (row,) = report.roles
    assert (row.name, row.warp, row.items) == ("load", 4, 2)
    # inner.sync sits inside turn.turn: counted once, through the turn.
    assert (row.p50_ns, row.p90_ns, row.item_ns, row.wait_ns) == (150, 190, 300, 60)
    assert row.wait_share == 60 / 300
    assert row.work_share == 1 - 60 / 300
    assert "p90 ns" in str(report) and "20.0%" in str(report)
    op = SimpleNamespace(
        _collect=lambda: None,
        _ws_roles=[
            SimpleNamespace(name="load", first_warp=4),
            SimpleNamespace(name="idle", first_warp=6),
        ],
    )
    empty = role_summary([], op).roles
    assert [(r.name, r.warp) for r in empty] == [("load", 4), ("idle", 6)]
    assert all(r.items == r.wait_ns == r.item_ns == r.wait_share == 0 for r in empty)
    assert role_summary([]).roles == ()


def test_role_summary_multiple_ctas():
    ranges = [
        r
        for cta in range(64)
        for r in (
            Range("load", 0, 100, (cta,), 4),
            Range("ab.acquire", 10, 30, (cta,), 4),
            Range("load", 100, 300, (cta,), 4),
            Range("ab.wait", 110, 150, (cta,), 4),
        )
    ]
    (row,) = role_summary(ranges).roles
    assert (row.items, row.item_ns, row.wait_ns) == (128, 64 * 300, 64 * 60)
    assert row.wait_share == 0.2


def _fake_op(*roles: tuple[str, int]):
    return SimpleNamespace(
        _collect=lambda: None,
        _ws_roles=[SimpleNamespace(name=name, first_warp=warp) for name, warp in roles],
    )


def test_write_trace_splits_work_regions_and_fades_blocking_waits(tmp_path):
    """Default write_trace carves blocking waits as faded slices, preserves nested trace_regions,
    merges overlapping blocking waits, and keeps uncovered fragments outside envelopes."""
    op = _fake_op(("cg0", 0))
    ranges = [
        Range("cg0", 1000, 2000, (0,), warp=0, payload=7),
        # 50 ns < 128 ns: folds into work.
        Range("gate.wait", 1050, 1100, (0,), warp=0),
        # A user trace_region spanning a blocking wait, with a nested sub-region.
        Range("da_compute", 1200, 1850, (0,), warp=0),
        Range("da_exp", 1680, 1780, (0,), warp=0),
        # 250 ns >= 128 ns wait overlapped by a crossing 200 ns wait -> merged to [1300, 1650).
        Range("da_acc_full.wait", 1300, 1550, (0,), warp=0),
        Range("inner.sync", 1450, 1650, (0,), warp=0),
        # Straddles past the envelope end: inside part folds/splits, 200 ns tail is preserved.
        Range("tail.wait", 1950, 2200, (0,), warp=0),
    ]
    path = write_trace(tmp_path / "gdn.pftrace", op, ranges)
    slices = read_slices(path)
    assert [(s.name, s.start_ns, s.end_ns, s.thread_dur_ns) for s in slices] == [
        ("use gate", 0, 200, 200),
        ("da_compute", 200, 300, 100),
        ("da_acc_full.wait", 300, 650, 1),
        ("da_compute", 650, 850, 200),
        ("da_exp", 680, 780, 100),
        ("use da_acc_full", 850, 950, 100),
        ("tail.wait", 950, 1000, 1),
        ("tail.wait", 1000, 1200, 1),
    ]
    # Carved pieces inherit the envelope's payload and record folded ops.
    assert all(s.args["payload"] == 7 for s in slices[:-1])
    assert slices[0].args["folded_wait_count"] == 1
    assert "gate.wait(50ns)" in slices[0].args["folded_ops"]


def test_write_trace_preserves_callbacks_and_raw_mode(tmp_path):
    """Caller callbacks (name/args/flows) or split_waits=False keep original ranges while still
    fading waits."""
    op = _fake_op(("load", 0), ("mma", 1))
    prod = Range("load", 0, 500, (0,), warp=0, payload=0)
    wait = Range("ab.wait", 200, 450, (0,), warp=1)
    cons = Range("mma", 200, 800, (0,), warp=1, payload=0)
    ranges = [prod, wait, cons]

    # Each caller callback independently disables splitting so original Ranges stay intact.
    meta = {prod: 1, wait: 2, cons: 3}
    args_slices = read_slices(
        write_trace(tmp_path / "args.pftrace", op, ranges, args=lambda r: {"id": meta[r]})
    )
    assert {s.name: s.args["id"] for s in args_slices} == {"load": 1, "ab.wait": 2, "mma": 3}

    name_slices = {
        s.name: s
        for s in read_slices(
            write_trace(tmp_path / "name.pftrace", op, ranges, name=lambda r: f"op:{r.name}")
        )
    }
    assert name_slices["op:ab.wait"].thread_dur_ns == 1

    flow_slices = {
        s.name: s
        for s in read_slices(
            write_trace(tmp_path / "flows.pftrace", op, ranges, flows=[(prod, cons)])
        )
    }
    assert flow_slices["load"].flows_out == flow_slices["mma"].flows_in != ()

    raw = read_slices(write_trace(tmp_path / "raw.pftrace", op, ranges, split_waits=False))
    assert [(s.name, s.thread_dur_ns) for s in raw] == [
        ("load", None),
        ("mma", 351),
        ("ab.wait", 1),
    ]

    # No waits at all -> untouched slices without thread-time counters.
    no_wait_path = write_trace(tmp_path / "nowait.pftrace", op, [prod, cons])
    no_wait_slices = read_slices(no_wait_path)
    assert [(s.name, s.thread_dur_ns) for s in no_wait_slices] == [
        ("load", None),
        ("mma", None),
    ]

    # Empty iterable for flows still splits like flows=().
    iter_flows = read_slices(
        write_trace(tmp_path / "iter_flows.pftrace", op, ranges, flows=iter(()))
    )
    assert any(s.name == "use ab" for s in iter_flows)

    # Empty envelope must not cut a straddling wait; zero-length non-wait regions survive.
    edge_ranges = [
        Range("load", 100, 100, (0,), warp=0),
        Range("ab.wait", 50, 220, (0,), warp=0),
        Range("mark", 150, 150, (0,), warp=0),
    ]
    edge_slices = read_slices(write_trace(tmp_path / "edge.pftrace", op, edge_ranges))
    assert [(s.name, s.start_ns, s.end_ns) for s in edge_slices] == [
        ("ab.wait", 0, 170),
        ("load", 50, 50),
        ("mark", 100, 100),
    ]

    with pytest.raises(ValueError, match="non-negative"):
        write_trace(tmp_path / "bad.pftrace", op, [prod], min_wait_ns=-1)


def test_write_trace_postprocessing_iket_arrows_and_counters(tmp_path):
    """Post-processed write_trace handles multi-warp IKET ranges, channel arrows, wait args,
    pending counters (including multi-consumer rings), and kernel=None inference."""

    load_role = SimpleNamespace(name="load", first_warp=0, warps=(0,))
    cg_role = SimpleNamespace(name="cg0", first_warp=1, warps=(1, 2))
    mma_role = SimpleNamespace(name="mma", first_warp=3, warps=(3,))
    ch_q = SimpleNamespace(
        n=1,
        producers=[(load_role, None)],
        consumers=[(cg_role, None), (mma_role, None)],
    )
    op = SimpleNamespace(
        _collect=lambda: None,
        _ws_roles=[load_role, cg_role, mma_role],
        _ws_chans={"q": ch_q},
    )
    ranges = [
        Range("load", 0, 1000, (0, 0, 0), warp=0),
        Range("q.acquire", 50, 90, (0, 0, 0), warp=0),  # 40 ns folded -> prod q
        Range("q.acquire", 300, 700, (0, 0, 0), warp=0),  # 400 ns blocking reuse wait
        Range("cg0", 0, 1000, (0, 0, 0), warp=1),
        Range("q.wait", 100, 350, (0, 0, 0), warp=1),  # 250 ns blocking data wait
        Range("cg0", 0, 1000, (0, 0, 0), warp=2),
        Range("q.wait", 120, 360, (0, 0, 0), warp=2),
        Range("mma", 0, 1000, (0, 0, 0), warp=3),
        Range("q.peek", 110, 420, (0, 0, 0), warp=3),  # 310 ns blocking peek -> use q
    ]
    out = write_trace(tmp_path / "iket.pftrace", op, ranges)
    slices = read_slices(out)
    by_track = {s.track for s in slices}
    assert by_track == {"load", "cg0 w1", "cg0 w2", "mma"}
    # Semantic work labels including after peek.
    mma_work = [s for s in slices if s.track == "mma" and s.name != "q.peek"]
    assert [s.name for s in mma_work] == ["before q", "use q"]
    # Wait args include waiting_on & meaning from _ws_chans.
    q_acq = next(s for s in slices if s.name == "q.acquire")
    q_wait_w1 = next(s for s in slices if s.track == "cg0 w1" and s.name == "q.wait")
    assert q_acq.args["waiting_on"] == "cg0, mma"
    assert "empty slot" in q_acq.args["meaning"]
    assert q_wait_w1.args["waiting_on"] == "load"
    assert "waiting for data" in q_wait_w1.args["meaning"]
    # Blocking data arrows land on the unblocked work slice right after the wait, sourced
    # from the producer's matching work slice, and only on role.first_warp. Multi-consumer
    # rings omit ambiguous single-blocker reuse arrows.
    cg0_w1_work = next(s for s in slices if s.track == "cg0 w1" and s.name == "use q")
    load_work_after = next(s for s in slices if s.track == "load" and s.name == "fill q")
    flow_src = {fid: s for s in slices for fid in s.flows_out}
    assert len(cg0_w1_work.flows_in) == 1
    assert flow_src[cg0_w1_work.flows_in[0]].track == "load"
    assert not load_work_after.flows_in
    cg0_w2_work = next(s for s in slices if s.track == "cg0 w2" and s.name == "use q")
    assert not cg0_w2_work.flows_in
    # Split slices preserve cta and absolute start_ns for clock alignment.
    assert q_acq.args["cta"] == "0,0,0"
    assert q_acq.args["start_ns"] == 300
    # Every emitted flow must satisfy src.start_ns <= dst.start_ns.
    for s in slices:
        for fid in s.flows_in:
            assert flow_src[fid].start_ns <= s.start_ns
    # Counter tracks include Active working roles (and skip peek-only consumer for pending).
    trace = Trace()
    trace.ParseFromString(out.read_bytes())
    counters = {
        p.track_descriptor.name: p.track_descriptor
        for p in trace.packet
        if p.HasField("track_descriptor") and p.track_descriptor.HasField("counter")
    }
    assert "Active working roles" in counters
    assert counters["Active working roles"].counter.unit_name == "roles"
    assert not any(k.startswith("pending ") for k in counters)
    # Active working roles never exceeds role count even with nested trace_regions.
    nested_ranges = [
        Range("load", 0, 1000, (0,), warp=0),
        Range("inner_a", 100, 900, (0,), warp=0),
        Range("inner_b", 200, 800, (0,), warp=0),
        Range("cg0", 0, 1000, (0,), warp=1),
        Range("q.wait", 100, 300, (0,), warp=1),
    ]
    nested_out = write_trace(tmp_path / "nested.pftrace", op, nested_ranges)
    nested_trace = Trace()
    nested_trace.ParseFromString(nested_out.read_bytes())
    active_uuid = next(
        p.track_descriptor.uuid
        for p in nested_trace.packet
        if p.HasField("track_descriptor") and p.track_descriptor.name == "Active working roles"
    )
    active_vals = [
        p.track_event.counter_value
        for p in nested_trace.packet
        if p.HasField("track_event") and p.track_event.track_uuid == active_uuid
    ]
    assert max(active_vals) == 2

    # Single-warp single-consumer ring emits exact reuse arrow from consumer to producer,
    # sums tied acquire+pickup deltas, and omits retired/unmatched final acquires.
    cg_single = SimpleNamespace(name="cg0", first_warp=1, warps=(1,))
    ch_single = SimpleNamespace(
        n=1,
        producers=[(load_role, None)],
        consumers=[(cg_single, None)],
        scope=SimpleNamespace(pair=False),
    )
    op_single = SimpleNamespace(
        _collect=lambda: None,
        _ws_roles=[load_role, cg_single],
        _ws_chans={"s": ch_single},
        cluster=SimpleNamespace(size=2),  # local ring in 2-CTA cluster stays uniform
    )
    tied_ranges = [
        Range("load", 0, 900, (0,), warp=0),
        Range("s.acquire", 0, 200, (0,), warp=0),
        Range("bar.sync", 250, 250, (0,), warp=0),  # 0 ns sync folds into work
        Range("s.acquire", 300, 600, (0,), warp=0),  # blocking reuse wait (depth=1)
        Range("s.acquire", 800, 820, (0,), warp=0),  # unmatched/retired acquire
        Range("cg0", 0, 900, (0,), warp=1),
        Range("s.wait", 0, 200, (0,), warp=1),
        Range("s.wait", 650, 820, (0,), warp=1),
    ]
    tied_out = write_trace(tmp_path / "tied.pftrace", op_single, tied_ranges)
    tied_slices = read_slices(tied_out)
    tied_src = {fid: s for s in tied_slices for fid in s.flows_out}
    load_reuse_dst = next(s for s in tied_slices if s.track == "load" and s.start_ns == 600)
    assert len(load_reuse_dst.flows_in) == 1
    assert tied_src[load_reuse_dst.flows_in[0]].track == "cg0"
    load_mid = next(s for s in tied_slices if s.track == "load" and s.start_ns == 200)
    assert load_mid.args["folded_wait_count"] == 1
    assert "bar.sync(0ns)" in load_mid.args["folded_ops"]
    tied_trace = Trace()
    tied_trace.ParseFromString(tied_out.read_bytes())
    pend_uuid = next(
        p.track_descriptor.uuid
        for p in tied_trace.packet
        if p.HasField("track_descriptor") and p.track_descriptor.name.startswith("pending s ")
    )
    pend_vals = [
        p.track_event.counter_value
        for p in tied_trace.packet
        if p.HasField("track_event") and p.track_event.track_uuid == pend_uuid
    ]
    assert pend_vals == [0, 1, 0]
    # kernel=None still infers roles and splits cleanly.
    inferred = read_slices(write_trace(tmp_path / "inferred.pftrace", None, ranges))
    assert {s.track for s in inferred} == {"load", "cg0 w1", "cg0 w2", "mma"}


def test_write_trace_guards_and_commit_wait(tmp_path):
    """Non-uniform channels emit no arrows/counters, commit counts as a wait op, 2-tuple
    (schedule_cta, launch) shares one CTA process, and unknown keywords raise TypeError."""

    # Named-channel commit(wait=True) counts as a wait in role_summary and fades.
    commit_ranges = [
        Range("epilogue", 0, 500, (0,), warp=0),
        Range("out.commit", 100, 350, (0,), warp=0),
    ]
    summary = role_summary(commit_ranges)
    assert summary.roles[0].wait_ns == 250
    commit_slices = read_slices(write_trace(tmp_path / "commit.pftrace", None, commit_ranges))
    commit_wait = next(s for s in commit_slices if s.name == "out.commit")
    assert commit_wait.thread_dur_ns == 1

    # Non-uniform channels (Slots, RoundRobin, pair-scoped) produce no arrows or pending tracks.
    prod = SimpleNamespace(name="prod", first_warp=0, warps=(0,))
    cons = SimpleNamespace(name="cons", first_warp=1, warps=(1,))
    slots_ch = Slots(2)
    slots_ch.producers.append((prod, None))
    slots_ch.consumers.append((cons, None))
    rr_ch = SimpleNamespace(
        n=2,
        producers=[(prod, None)],
        consumers=[(cons, None)],
        sharing=lambda side: Sharing.ROUND_ROBIN,
    )
    pair_ch = SimpleNamespace(
        n=2,
        producers=[(prod, None)],
        consumers=[(cons, None)],
        scope=SimpleNamespace(pair=True),
    )
    op = SimpleNamespace(
        _collect=lambda: None,
        _ws_roles=[prod, cons],
        _ws_chans={"sl": slots_ch, "rr": rr_ch, "pr": pair_ch},
    )
    nu_ranges = [
        Range("prod", 0, 600, (0,), warp=0),
        Range("sl.acquire", 50, 80, (0,), warp=0),
        Range("rr.acquire", 100, 120, (0,), warp=0),
        Range("pr.acquire", 140, 160, (0,), warp=0),
        Range("cons", 0, 600, (0,), warp=1),
        Range("sl.wait", 100, 300, (0,), warp=1),
        Range("rr.wait", 310, 450, (0,), warp=1),
        Range("pr.wait", 460, 590, (0,), warp=1),
    ]
    nu_out = write_trace(tmp_path / "nu.pftrace", op, nu_ranges)
    nu_slices = read_slices(nu_out)
    assert not any(s.flows_in or s.flows_out for s in nu_slices)
    nu_trace = Trace()
    nu_trace.ParseFromString(nu_out.read_bytes())
    pending_tracks = [
        p.track_descriptor.name
        for p in nu_trace.packet
        if p.HasField("track_descriptor") and p.track_descriptor.name.startswith("pending ")
    ]
    assert pending_tracks == []

    # Multi-launch 2-tuple (schedule_cta, launch) shares one process per schedule CTA.
    qwen_ranges = [
        Range("prod", 0, 100, (0, 0), warp=0),
        Range("prod", 200, 300, (0, 1), warp=0),
    ]
    qwen_slices = read_slices(
        write_trace(tmp_path / "qwen.pftrace", op, qwen_ranges, name=lambda r: r.name)
    )
    assert {s.process for s in qwen_slices} == {"CTA 0"}

    # Unscoped channel on a 2-CTA cluster suppresses arrows and pending counters.
    unscoped_ch = SimpleNamespace(n=2, producers=[(prod, None)], consumers=[(cons, None)])
    op_2cta = SimpleNamespace(
        _collect=lambda: None,
        _ws_roles=[prod, cons],
        _ws_chans={"u": unscoped_ch},
        cluster=SimpleNamespace(size=2),
    )
    u_ranges = [
        Range("prod", 0, 500, (0,), warp=0),
        Range("u.acquire", 50, 80, (0,), warp=0),
        Range("cons", 0, 500, (0,), warp=1),
        Range("u.wait", 100, 300, (0,), warp=1),
    ]
    u_slices = read_slices(write_trace(tmp_path / "u.pftrace", op_2cta, u_ranges))
    assert not any(s.flows_in for s in u_slices)

    # 3D grid CTAs with same x and different y get distinct CTA x,y,z processes.
    grid3d = [
        Range("prod", 0, 300, (0, 0, 0), warp=0),
        Range("sl.acquire", 50, 200, (0, 0, 0), warp=0),
        Range("prod", 0, 300, (0, 1, 0), warp=0),
        Range("sl.acquire", 50, 200, (0, 1, 0), warp=0),
    ]
    g3_slices = read_slices(write_trace(tmp_path / "g3.pftrace", op, grid3d))
    assert {s.process for s in g3_slices} == {"CTA 0,0,0", "CTA 0,1,0"}

    # Explicit split_waits=True with raw-range callbacks raises ValueError instead of
    # silently dropping splitting.
    with pytest.raises(ValueError, match="split_waits=True"):
        write_trace(
            tmp_path / "conflict.pftrace", op, nu_ranges, split_waits=True, args=lambda _: {}
        )

    # Rotating producers and exclusive consumers qualify wait text instead of blaming all.
    sm0 = SimpleNamespace(name="softmax[0]", first_warp=0, warps=(0,))
    sm1 = SimpleNamespace(name="softmax[1]", first_warp=1, warps=(1,))
    pv = SimpleNamespace(name="mma_pv", first_warp=2, warps=(2,))
    rr_prod_ch = SimpleNamespace(
        n=2,
        producers=[(sm0, None), (sm1, None)],
        consumers=[(pv, None)],
        sharing=lambda side: Sharing.ROUND_ROBIN if side == "producer" else Sharing.JOIN,
    )
    excl_cons_ch = SimpleNamespace(
        n=2,
        producers=[(pv, None)],
        consumers=[(sm0, None), (sm1, None)],
        sharing=lambda side: Sharing.EXCLUSIVE if side == "consumer" else Sharing.JOIN,
    )
    op_rot = SimpleNamespace(
        _collect=lambda: None,
        _ws_roles=[sm0, sm1, pv],
        _ws_chans={"p": rr_prod_ch, "kv": excl_cons_ch},
    )
    rot_slices = read_slices(
        write_trace(
            tmp_path / "rot.pftrace",
            op_rot,
            [
                Range("mma_pv", 0, 800, (0,), warp=2),
                Range("p.wait", 100, 300, (0,), warp=2),
                Range("kv.acquire", 400, 600, (0,), warp=2),
            ],
        )
    )
    p_wait = next(s for s in rot_slices if s.name == "p.wait")
    kv_acq = next(s for s in rot_slices if s.name == "kv.acquire")
    assert p_wait.args["waiting_on"] == "one of softmax[0], softmax[1]"
    assert "rotating ownership" in p_wait.args["meaning"]
    assert kv_acq.args["waiting_on"] == "one of softmax[0], softmax[1]"
    assert "freed by one of softmax[0], softmax[1]" in kv_acq.args["meaning"]

    # Intervening stall between acquire and publish (GEMM MMA: acc.acquire -> ab.wait ->
    # GEMMs -> acc publish) anchors epilogue arrow to the post-stall GEMM work, not pre-stall.
    mma = SimpleNamespace(name="mma", first_warp=0, warps=(0,))
    epi = SimpleNamespace(name="epilogue", first_warp=1, warps=(1,))
    acc_ch = SimpleNamespace(n=1, producers=[(mma, None)], consumers=[(epi, None)])
    op_gemm = SimpleNamespace(
        _collect=lambda: None, _ws_roles=[mma, epi], _ws_chans={"acc": acc_ch}
    )
    gemm_slices = read_slices(
        write_trace(
            tmp_path / "gemm.pftrace",
            op_gemm,
            [
                Range("mma", 0, 600, (0,), warp=0),
                Range("acc.acquire", 10, 20, (0,), warp=0),
                Range("ab.wait", 50, 300, (0,), warp=0),
                Range("epilogue", 0, 900, (0,), warp=1),
                Range("acc.wait", 0, 610, (0,), warp=1),
            ],
        )
    )
    gemm_src = {fid: s for s in gemm_slices for fid in s.flows_out}
    epi_work = next(s for s in gemm_slices if s.track == "epilogue" and s.start_ns == 610)
    assert len(epi_work.flows_in) == 1
    assert (gemm_src[epi_work.flows_in[0]].start_ns, gemm_src[epi_work.flows_in[0]].end_ns) == (
        300,
        600,
    )

    # Misspelled keyword options raise TypeError even on the post-processed path.
    with pytest.raises(TypeError, match="unexpected keyword"):
        write_trace(tmp_path / "typo.pftrace", op, nu_ranges, thred=lambda r: r.name)


def test_write_trace_edge_causality_nested_sources_and_zero_ns(tmp_path):
    """Arrows never jump across envelopes, nested sub-regions do not hide arrow sources,
    0 ns items at wait boundaries / min_wait_ns=0 survive without duplication, multi-warp
    consumer pickup and stall selection use all warps, mixed warp=None+int does not crash,
    and post-processed 2-tuple CTAs share one track per role sorted by role_order."""
    prod = SimpleNamespace(name="prod", first_warp=0, warps=(0,))
    cons = SimpleNamespace(name="cons", first_warp=1, warps=(1, 2))
    ch = SimpleNamespace(n=1, producers=[(prod, None)], consumers=[(cons, None)])
    op = SimpleNamespace(_collect=lambda: None, _ws_roles=[prod, cons], _ws_chans={"q": ch})

    # 1. Wait at end of work item 0 [0, 400) must not attach its arrow to item 1 [900, 1100).
    # 2. Six truly nested sub-regions inside outer [0, 900) still find outer as arrow source.
    ranges = [
        Range("prod", 0, 1000, (0,), warp=0),
        Range("outer", 0, 900, (0,), warp=0),
        *[Range(f"sub{i}", 10 + i * 20, 20 + i * 20, (0,), warp=0) for i in range(6)],
        Range("q.acquire", 200, 220, (0,), warp=0),
        Range("cons", 0, 400, (0,), warp=1, payload=0),
        Range("q.wait", 210, 400, (0,), warp=1),  # ends right at envelope 0 end
        Range("cons", 900, 1100, (0,), warp=1, payload=1),
        Range("cons", 0, 500, (0,), warp=2, payload=0),
        Range("q.wait", 210, 460, (0,), warp=2),  # second warp finishes later (460 vs 400)
    ]
    out = write_trace(tmp_path / "causal.pftrace", op, ranges)
    slices = read_slices(out)
    flow_src = {fid: s for s in slices for fid in s.flows_out}
    item1 = next(s for s in slices if s.track == "cons w1" and s.start_ns == 900)
    wait0 = next(s for s in slices if s.track == "cons w1" and s.name == "q.wait")
    assert not item1.flows_in
    assert len(wait0.flows_in) == 1
    assert flow_src[wait0.flows_in[0]].name == "outer"
    # Multi-warp pending counter drops at warp 2's pickup (460 ns), not warp 1's (400 ns).
    tr = Trace()
    tr.ParseFromString(out.read_bytes())
    pend_uuid = next(
        p.track_descriptor.uuid
        for p in tr.packet
        if p.HasField("track_descriptor") and p.track_descriptor.name.startswith("pending q ")
    )
    pend_pts = [
        (p.timestamp, p.track_event.counter_value)
        for p in tr.packet
        if p.HasField("track_event") and p.track_event.track_uuid == pend_uuid
    ]
    assert pend_pts == [(220, 1), (460, 0)]

    # 3. 0 ns marker before a gap does not drop short waits; 0 ns marker + wait at
    # min_wait_ns=0 neither drops the wait nor emits the marker twice.
    zero_ranges = [
        Range("prod", 0, 800, (0,), warp=0),
        Range("q.acquire", 10, 30, (0,), warp=0),  # short wait before marker at 50
        Range("early_mark", 50, 50, (0,), warp=0),
        Range("reg", 100, 200, (0,), warp=0),
        Range("mark", 300, 300, (0,), warp=0),
        Range("bar.sync", 300, 300, (0,), warp=0),
        Range("q.acquire", 300, 600, (0,), warp=0),
    ]
    z_default = read_slices(write_trace(tmp_path / "zdef.pftrace", op, zero_ranges))
    gap0 = next(s for s in z_default if s.start_ns == 0 and s.end_ns == 100)
    assert "q.acquire(20ns)" in gap0.args.get("folded_ops", "")
    assert sum(1 for s in z_default if s.name == "mark") == 1
    work_before = next(s for s in z_default if s.start_ns == 200 and s.end_ns == 300)
    assert "bar.sync(0ns)" in work_before.args.get("folded_ops", "")
    z_zero_thresh = read_slices(
        write_trace(tmp_path / "z0.pftrace", op, zero_ranges, min_wait_ns=0)
    )
    assert any(s.name == "bar.sync" and s.start_ns == 300 for s in z_zero_thresh)
    assert sum(1 for s in z_zero_thresh if s.name == "mark") == 1

    # 4. Mixed warp=None and warp=int on the same CTA works without TypeError.
    mixed_warp = [
        Range("prod", 0, 400, (0,), warp=0),
        Range("q.acquire", 100, 300, (0,), warp=0),
        Range("global_mark", 50, 150, (0,), warp=None),
    ]
    mw_slices = read_slices(write_trace(tmp_path / "mw.pftrace", op, mixed_warp))
    assert any(s.name == "global_mark" for s in mw_slices)

    # 5. Post-processed 2-tuple (schedule_cta, launch) shares one track per role and keeps
    # role_order even when a role only appears in launch 1.
    two_launch = [
        Range("cons", 0, 400, (0, 0), warp=1),
        Range("q.wait", 100, 300, (0, 0), warp=1),
        Range("prod", 500, 900, (0, 1), warp=0),
        Range("q.acquire", 600, 800, (0, 1), warp=0),
        Range("cons", 500, 900, (0, 1), warp=1),
    ]
    tl_out = write_trace(tmp_path / "tl.pftrace", op, two_launch)
    tl_tr = Trace()
    tl_tr.ParseFromString(tl_out.read_bytes())
    role_tracks = [
        (p.track_descriptor.sibling_order_rank, p.track_descriptor.name)
        for p in tl_tr.packet
        if p.HasField("track_descriptor") and p.track_descriptor.HasField("thread")
    ]
    assert [name for _, name in sorted(role_tracks)] == ["prod", "cons"]

    # 6. Non-first warp consumer stall still selects the pending counter.
    w2_stall = [
        Range("prod", 0, 600, (0,), warp=0),
        Range("q.acquire", 50, 70, (0,), warp=0),
        Range("cons", 0, 600, (0,), warp=1),
        Range("q.wait", 80, 90, (0,), warp=1),  # 10 ns (folded)
        Range("cons", 0, 600, (0,), warp=2),
        Range("q.wait", 80, 300, (0,), warp=2),  # 220 ns blocking stall on warp 2 only
    ]
    w2_tr = Trace()
    w2_tr.ParseFromString(write_trace(tmp_path / "w2.pftrace", op, w2_stall).read_bytes())
    assert any(
        p.track_descriptor.name.startswith("pending q ")
        for p in w2_tr.packet
        if p.HasField("track_descriptor")
    )
