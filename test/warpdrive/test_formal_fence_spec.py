"""CPU fidelity for the SMEM selector and its separate, caller-owned escape hatches."""

import itertools
import shutil
from types import SimpleNamespace

import pytest

pytest.importorskip("cutlass.cute")

import cutlass

from attn_gym.warpdrive import (
    CpAsync,
    Ring,
    Slots,
    SmemPlan,
    Threads,
    Tma,
    Umma,
    Warps,
    channels,
    protocol,
    thread_sync,
)
from attn_gym.warpdrive.fences import FENCE_KINDS, Access, derived_fences, required
from formal.warpdrive.experiments.lean_certificate import PACKAGE, check_module

MODEL = "Warpdrive.Fence.Spec"
KINDS = {"tmem_store": ".tmemStore", "tmem_load": ".tmemLoad", "smem_async": ".smemAsync"}
MECHS = {Threads: ".threads", Warps: ".warps", Umma: ".umma"}


def declarations():
    """One representative per selector input. Roles with the same mechanism coalesce."""
    x = SmemPlan().buffer("X", cutlass.Int32)
    groups = [dict(zip("abc", group, strict=False)) for n in range(1, 4) for group in itertools.combinations(MECHS, n)]
    for producer, consumer, buffer, external in itertools.product(
        (*MECHS, CpAsync, Tma(16), Tma(16, multicast="m")), (*MECHS, *groups), (None, x), (None, "producer", "consumer")
    ):
        if producer is CpAsync and Umma in (consumer.values() if isinstance(consumer, dict) else (consumer,)):
            continue
        if isinstance(producer, Tma) and producer.multicast and (external or isinstance(consumer, dict)):
            continue
        if external == "consumer" and isinstance(consumer, dict):
            continue
        override = None if not external else {"full_counts" if external == "producer" else "empty_counts": 1}
        yield {"producer": producer, "consumer": consumer, "buffer": buffer, "external": external, "override": override}


def kinds(values):
    return "[" + ", ".join(KINDS[v] for v in values) + "]"


def boolean(value):
    return "true" if value else "false"


@pytest.mark.skipif(
    not shutil.which("lake") or not (PACKAGE / ".lake/build/lib/lean/Warpdrive/Fence/Spec.olean").is_file(),
    reason="requires Lake on PATH and a built formal/warpdrive package",
)
def test_fence_policy_matches_lean():
    assert FENCE_KINDS == tuple(KINDS)
    claims = [f"import {MODEL}", "open Warpdrive.FencePolicy Warpdrive.Fence"]
    accesses = [Access(a, w) for a in ("threads", "tma", "umma") for w in (False, True)]
    for storage, a, b in itertools.product(("smem", "tmem"), accesses, accesses):
        mine, theirs = (f"[⟨.{x.agent}, {boolean(x.write)}⟩]" for x in (a, b))
        claims.append(f"example : required .{storage} {mine} {theirs} = {kinds(required(storage, [a], [b]))} := rfl")
    all_accesses = "[" + ", ".join(f"⟨.{a.agent}, {boolean(a.write)}⟩" for a in accesses) + "]"
    for storage in ("smem", "tmem"):
        result = kinds(required(storage, accesses, accesses))
        claims.append(f"example : required .{storage} {all_accesses} {all_accesses} = {result} := rfl")
    for i, kwargs in enumerate(declarations()):
        c = Ring(2, **kwargs)
        multicast = boolean(isinstance(c.producer, Tma) and c.producer.multicast)
        producer = ".tma" if isinstance(c.producer, Tma) else f".{c.producer.__name__.lower()}"
        roles = c.consumer if c.per_role else {"reader": c.consumer}
        consumers = ", ".join(MECHS[m] for m in roles.values())
        external = f"some .{c.external}" if c.external else "none"
        claims.append(f"def ch{i} : Channel := ⟨{producer}, [{consumers}], {boolean(c.buffers)}, {external}⟩")
        commit_kinds, release_kinds = derived_fences(c)
        assert (commit_kinds, release_kinds) == (c.derived_commit_fence, c.derived_release_fence)
        claims.append(f"example : derived ch{i} = ({kinds(commit_kinds)}, {kinds(release_kinds)}) := rfl")
        claims.append(f"example : remoteScope ch{i} {multicast} = .{c.remote_scope} := rfl")
        # Exercise the real wait selector without binding placements or issuing device operations.
        c.scope = SimpleNamespace(pair=True)
        full = channels.ConsumerEnd(c, 0, {}, None, None, None)._wait_scope()
        empty = channels.ProducerEnd(c, 0, {}, None, None, None)._wait_scope()
        for role, m in roles.items():
            commit = boolean("smem_async" in c.fences("producer", "writer"))
            release = boolean("smem_async" in c.fences("consumer", role))
            claims.append(
                f"example : select ch{i} {MECHS[m]} {multicast} = "
                f"⟨{commit}, {release}, Scope.{full}.full, .{empty}⟩ := rfl"
            )
    check_module("\n".join(claims), (MODEL,), None)


def test_replacements_do_not_change_derivation():
    """Every ordered subset, including the empty opt-out. Neither side extends defaults."""
    choices = [None, *(p for n in range(4) for p in itertools.permutations(FENCE_KINDS, n))]
    for kwargs in declarations():
        base = Ring(2, **kwargs)
        roles = base.consumer if base.per_role else {"reader": base.consumer}
        no_commit = isinstance(base.producer, Tma) or base.producer is CpAsync or base.external == "producer"
        no_release = base.external == "consumer" or (base.per_role and set(roles.values()) == {Umma})
        scopes = [None, "cta", "cluster"]
        if base.producer in (Threads, Warps) and set(roles.values()) == {Umma}:
            scopes.append("cluster_smem")
        else:
            with pytest.raises(ValueError, match="cluster_smem.*requires Threads/Warps -> Umma"):
                Slots(2, **kwargs, remote_scope="cluster_smem")
        for commit, release, scope in itertools.product(
            choices[:2] if no_commit else choices, choices[:2] if no_release else choices, scopes
        ):
            c = Slots(2, **kwargs, commit_fence=commit, release_fence=release, remote_scope=scope)
            assert c.derived_commit_fence == base.commit_fence and c.derived_release_fence == base.release_fence
            assert c.derived_remote_scope == base.remote_scope and c.remote_scope == (scope or base.remote_scope)
            assert c.fences("producer", "writer") == (base.commit_fence if commit is None else commit)
            for role, m in roles.items():
                expected = base.release_fence if release is None else release
                assert c.fences("consumer", role) == (() if c.per_role and m is Umma else expected)


def test_skip_only_removes_named_thread_sync_fences(monkeypatch):
    monkeypatch.setattr(protocol, "_SEEN", [])
    emitted = []
    monkeypatch.setattr(thread_sync, "tcgen05_before_thread_sync", lambda: emitted.append("before"))
    monkeypatch.setattr(thread_sync, "tcgen05_after_thread_sync", lambda: emitted.append("after"))
    for tcgen05, kind in itertools.product((False, True), (None, "before", "after", "both")):
        emitted.clear()
        trace = SimpleNamespace(tcgen05=tcgen05, role_name="role")
        skip = protocol.fence_skip(kind, "covered by another sync", "op")
        thread_sync.before_sync(trace, skip)
        thread_sync.after_sync(trace, skip)
        assert emitted == [s for s in ("before", "after") if tcgen05 and kind not in (s, "both")]
