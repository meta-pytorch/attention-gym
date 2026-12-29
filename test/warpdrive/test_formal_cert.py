"""Channel certificates of the shipped kernels: coverage, premises, and refusal of every mutation.

CPU only. Each kernel is traced as it compiles; the emitter and Lean then run as they do for users.
"""

import importlib
import itertools
import json
import re
import shutil
import warnings
import zlib
from collections import Counter
from dataclasses import replace
from functools import partial
from types import SimpleNamespace

import pytest

pytest.importorskip("cutlass.cute")

import cutlass
import test_wd_sync as delta_rule
from cutlass import cute
from cutlass._mlir import ir
from cutlass._mlir.dialects import arith
from cutlass.cute.arch import inline_ptx
from cutlass.cute.nvgpu import CopyUniversalOp, tcgen05
from cutlass.cute.nvgpu.warp import LdMatrix8x8x16bOp, StMatrix8x8x16bOp
from test_warpdrive_fences import Model, OtherChannelFence, RefilledRing, StoresForAsyncReader, StoresOverAccumulator
from test_warpdrive_fences import trace as trace_model

from attn_gym import warpdrive as wd
from attn_gym.warpdrive import (
    Consumer,
    CpAsync,
    Producer,
    Ring,
    Slots,
    SmemPlan,
    Threads,
    Tma,
    Tmem,
    TmemPlan,
    Umma,
    bulk_commit_group,
    bulk_wait_group,
    certify,
    fence_async_shared,
    fences,
    int_range,
    kernel_ir,
    raw_use,
    role,
)
from attn_gym.warpdrive.channels import SIDES

pytestmark = pytest.mark.skipif(
    not shutil.which("lake") or not (certify.PACKAGE / ".lake/build/lib/lean/Warpdrive/Cert/Explain.olean").is_file(),
    reason="requires Lake on PATH and a built formal/warpdrive package",
)

EXAMPLES = "attn_gym.warpdrive.examples"
CLC_PAIR = {"schedule": wd.ClusterLaunchControl(), "cluster": wd.CtaPair()}
KERNELS = {
    "gemm": (f"{EXAMPLES}.gemm", "Gemm", "compile_gemm", (), {}),
    "pgemm_clc_pair": (
        *(f"{EXAMPLES}.persistent_gemm", "PersistentGemm", "compile_persistent_gemm", ()),
        {**CLC_PAIR, "tile_n": 256},
    ),
    "fa4_fwd": (f"{EXAMPLES}.fa4_fwd", "FlashAttentionForward", "compile_fa4_fwd", (), {}),
    "fa4_fwd_clc_pair": (f"{EXAMPLES}.fa4_fwd", "FlashAttentionForward", "compile_fa4_fwd", (), CLC_PAIR),
    "fa4_bwd": (f"{EXAMPLES}.fa4_bwd", "FlashAttentionBackward", "compile_fa4_bwd", (), {}),
    "fa4_bwd_2cta": (
        *(f"{EXAMPLES}.fa4_bwd", "FlashAttentionBackward2Cta", "compile_fa4_bwd", ()),
        {"causal": False, "roles": None},
    ),
    "sparse_mla": (
        *("attn_gym.sparse.gather_attn.impl.warpdrive_mla_fwd", "SparseMlaFwdKernel", "compile_sparse_mla_fwd"),
        *((16, True, False, False, False, False, None), {}),
    ),
}
# The first configuration of each GDN and KDA kernel. kda_prep needs a CUDA context to trace.
for name, cls, args, dtypes in delta_rule.KERNELS:
    if name != "kda_prep":
        KERNELS.setdefault(name, (f"{delta_rule.PACKAGE}.{name}", cls, delta_rule.COMPILE[name], args, dtypes))

# Proved channels, conditional ones that need ``async_relay``, other conditional ones, uncovered ones. A
# channel that moves left is progress; one that moves right, or a refusal, means a kernel or the
# emitter changed what the trace shows.
CHANNELS = {
    "gemm": ("acc", "ab", "", ""),
    "pgemm_clc_pair": ("acc work_ring", "ab", "work_cluster work_clc", ""),
    "fa4_fwd": ("p_last", "q kv s", "stats epi", ""),
    "fa4_fwd_clc_pair": ("p_last work_ring", "q kv s", "stats epi work_cluster work_clc", ""),
    "fa4_bwd": ("", "k v q do s dp ds", "lse dpsum dq dkv", ""),
    "fa4_bwd_2cta": ("", "k kt v q qt do s dp", "lse dpsum dq dkv", "ds"),
    "sparse_mla": ("bitmask final_stats work_ring", "q qv p_ready o", "s stats work_cluster work_clc", "k v"),
    "gdn_bprop": ("", "v a tinv dm u z", "sched k q do state dq dk dv", "gate beta"),
    "gdn_bprop_summary": ("a_acc", "q k tinv do_prime a_tile trip dstate dstate_in", "dout gate", ""),
    "gdn_prefill": ("gate beta", "tinv a", "ticket v cg0 o", "kq state cg1 qs qs_scaled state_in slot0 slot1"),
    "gdn_recompute": ("", "k tinv", "v sched gate ckpt", ""),
    "gdn_summary": ("", "k tinv trip_m trip_h", "v gate", ""),
    "gdn_tinv": ("", "k", "acc gate tile", ""),
    "kda_bprop": (
        "da_diag dqk",
        "raw tinv a da dm",
        "state beta decay qk_raw state_in dstate dq dk dgate sched",
        "do dv",
    ),
    "kda_bprop_summary": ("", "raw dout tinv a trip", "beta dscale kk qk", ""),
    "kda_prefill": (
        "",
        "chunk_inverse causal_scores",
        "next_work_item decay_keys q_decay_k_restore output_tiles output_accum",
        "input_tiles gate_prefix beta_weights",
    ),
    "kda_prep_prefill": ("", "rec", "raw sched o_smem o_acc", ""),
    "kda_recompute": ("", "restore tinv", "sched kk", "raw exchange beta ckpt"),
    "kda_summary": ("", "kr tinv", "raw exchange beta sched kk", ""),
}


def traced(name: str):
    module, cls, build, args, kwargs = KERNELS[name]
    if "fa4" in name:
        pytest.importorskip("flash_attn.cute")
    mod = importlib.import_module(module)
    op = getattr(mod, cls)(*args, **kwargs)
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")  # the alias and fence reports have their own tests
        getattr(mod, build).__wrapped__(op)
    return op


def premises(verdict: certify.Verdict) -> tuple[set[str], list[str]]:
    """The keys of the premises that have one (``async_relay: ...``), and the other lines of ``detail``."""
    keyed = [re.match(r"([a-z]+_[a-z_]+): ", line) for line in verdict.detail]
    return {m[1] for m in keyed if m}, [d for d, m in zip(verdict.detail, keyed, strict=True) if not m]


# A reading of the fence rules that shares no code with the checker: walk one lane's operations and
# match each access against the fences after it. It decides which fences a signal really depends on.


def walks(ops):
    """Operation indices a lane runs: every loop twice, with every branch taken or one skipped."""

    def walk(span, depth, skipped):
        out, k = [], 0
        while k < len(span):
            where = ops[span[k]].where
            if len(where) == depth:
                out += [span[k]] if span[k] != skipped else []
                k += 1
                continue
            region = where[: depth + 1]
            inside = [i for i in span[k:] if ops[i].where[: depth + 1] == region]
            if region != skipped:
                out += walk(inside, depth + 1, skipped) * (1 if where[depth][1] == "if" else 2)
            k += len(inside)
        return out

    branches = {op.where[: d + 1] for op in ops for d, region in enumerate(op.where) if region[1] == "if"}
    for skipped in [None, *branches, *(i for i, op in enumerate(ops) if op.optional)]:
        yield [ops[i] for i in walk(range(len(ops)), 0, skipped)]


def owes(ops, effects) -> bool:
    """Whether some walk signals while an access of that lease is not complete."""

    def fenced(after, text):
        return any(op.kind == "fence" and op.fence == text for op in after)

    def complete(use, after):
        mine = fences.Access(use.effect.agent, use.effect.write)
        theirs = [fences.Access(e.agent, e.write) for e in effects if e.storage == use.effect.storage]
        for kind in fences.required(use.effect.storage, [mine], theirs):
            overwrites = [k for k, op in enumerate(after) if op.kind == "use" and op.effect == certify.TMEM_STORE]
            if fenced(after, certify.FENCES[kind]):
                continue
            # A later store of the lane follows its load, so waiting for the store covers both.
            if kind == "tmem_load" and any(fenced(after[k:], certify.FENCES["tmem_store"]) for k in overwrites):
                continue
            return False
        if use.effect == certify.BULK_READ:
            groups = [op.fence for op in after if op.kind == "fence" and op.fence.startswith(".bulk")]
            newer = 0  # groups committed since the one that holds this store
            for text in groups[groups.index(".bulkCommit") + 1 :] if ".bulkCommit" in groups else []:
                if text == ".bulkCommit":
                    newer += 1
                elif newer >= int(text.split()[1]):
                    return True
            return False
        return True

    for walk in walks(ops):
        for end, close in enumerate(walk):
            if close.kind != "close":
                continue
            lease = [k for k in range(end) if walk[k].handle is close.handle and walk[k].side == close.side]
            start = max((k for k in lease if walk[k].kind == "close"), default=-1)
            uses = [k for k in lease if k > start and walk[k].kind == "use"]
            if not all(complete(walk[k], walk[k + 1 : end]) for k in uses):
                return True
    return False


def mutants(view: certify.View):
    """``(what, role, operation, Lean text to put there, whether the checker must refuse it)``."""
    everything = [*view.effects("producer"), *view.effects("consumer")]
    for r, body in enumerate(view.roles):
        held = dict.fromkeys(SIDES, 0)
        for i, op in enumerate(body.ops):
            if op.kind == "take":
                held[op.side] += 1
                yield "wait", r, i, ".skip", True
            elif op.kind == "retire":
                held[op.side] -= 1
            elif op.kind == "close":
                held[op.side] -= 1
                yield "return", r, i, ".skip", True
                late = f".op (.use .{op.side} {held[op.side]} {view.effects(op.side)[0].lean()})"
                yield "access after return", r, i, f".seq ({op.lean()}) ({late})", True
            elif op.kind == "fence":
                kind = "bulk wait" if "bulk" in op.fence else op.fence.split(".")[-1]
                yield kind, r, i, ".skip", owes([*body.ops[:i], *body.ops[i + 1 :]], everything)


def survivors(views: list[certify.View]) -> tuple[list, list[set[int]]]:
    """Each view's mutants, and the positions of those the checker still accepts under every assumption."""
    edits = [list(mutants(v)) for v in views]
    data = "\n".join(v.lean() for v in views)
    evals = "\n".join(
        f"#eval {v.name}.view.survivors .all [{', '.join(f'({r}, {i}, {new})' for _, r, i, new, _ in e)}]"
        for v, e in zip(views, edits, strict=True)
    )
    lean = certify._lean(
        f"import Warpdrive.Cert.Explain\nnamespace Warpdrive.Cert.Traced\n{data}\n{evals}\nend Warpdrive.Cert.Traced\n"
    )
    assert [m["severity"] for m in lean] == ["information"] * len(views), lean
    return edits, [set(json.loads(m["data"])) for m in lean]


@pytest.mark.parametrize("name", KERNELS)
def test_shipped_kernels(name, record_property):
    """Coverage stays where it is, the module users would keep re-checks, and Lean refuses exactly
    the mutants that break the protocol."""
    cert = certify.certify(traced(name))
    report = certify.check(cert)
    relay = [n for n in report.channels("conditional") if "async_relay" in premises(report.verdicts[n])[0]]
    rest = [n for n in report.channels("conditional") if n not in relay]
    found = tuple(" ".join(names) for names in (report.channels("proved"), relay, rest, report.channels("uncovered")))
    assert found == CHANNELS[name], report.describe()
    assert not report.channels("refused"), report.describe()
    if name == "gdn_bprop":  # The MMA read between peek and wait is checked, not a raw_buffer premise.
        assert premises(report.verdicts["state"]) == ({"mma_reuse", "mma_extent", "tma_fill_unverified"}, [])
    for verdict in report.verdicts.values():
        assert (verdict.status == "proved") == (not verdict.detail), verdict

    messages = certify._lean(report.lean)
    assert not messages, messages

    views = certify.assume_policies([certify.assume_hand_fences(v) for v in cert.views])
    for flag in certify.ASSUMPTIONS:  # no theorem assumes more than its channel needs
        without = [replace(v, policy=tuple(f for f in v.policy if f != flag)) for v in views if flag in v.policy]
        assert certify.decide(without) == {v.name for v in without}, flag
    killed, wrong = Counter(), []
    for view, edits, alive in zip(views, *survivors(views), strict=True):
        for k, (what, r, i, _, refused) in enumerate(edits):
            killed[what if refused else f"redundant {what}"] += 1
            if (k in alive) == refused:
                wrong.append(f"{view.name}: {what} of {view.roles[r].name} at {view.roles[r].ops[i].site}")
    record_property("mutants", dict(killed))
    assert killed["wait"] and killed["return"] and killed["access after return"]
    assert not wrong, wrong


@pytest.mark.parametrize("name", KERNELS)
def test_shipped_words_are_wired(name):
    """`Compose.every_take_granted` applies to every view, with the counts its host programs."""
    kernel = traced(name)
    views = certify.certify(kernel).views
    data = "\n".join(v.lean() for v in views)
    wired = "\n".join(
        f"example : Compose.Wired {v.name}.view ∧ ∀ r ∈ {v.name}.view.roles, 32 ∣ r.lanes := by decide +kernel\n"
        f"#eval [FencePolicy.Side.producer, .consumer].map fun s => (List.range {kernel.cluster.size}).map fun r => "
        f"(List.range {v.name}.view.chan.depth).map fun i => (Compose.payers {v.name}.view s r i).length"
        for v in views
    )
    messages = certify._lean(
        f"import Warpdrive.Cert.Compose\nnamespace Warpdrive.Cert.Traced\n{data}\n{wired}\nend Warpdrive.Cert.Traced\n"
    )
    assert [m["severity"] for m in messages] == ["information"] * len(views), messages
    for view, message in zip(views, messages, strict=True):
        chan = kernel._ws_chans[view.channel]
        full, empty = json.loads(message["data"])
        for payers, counts in ((full, chan.scope.full_counts), (empty, chan.scope.empty_counts)):
            for rank, paid in enumerate(payers):
                if not any(paid):  # no payer: the host programs a placeholder
                    continue
                want = counts[rank] if view.slot is None else [counts[rank][view.slot]]
                if payers is full and isinstance(chan.producer, Tma):  # one ticket, and the bytes of every fill
                    assert set(want) == {1}, (view.name, rank)
                    continue
                assert paid == list(want), (view.name, rank)


@pytest.mark.parametrize("name", ["gdn_prefill", "gdn_bprop"])
def test_beta_copies(name):
    kernel = traced(name)
    uses = raw_use.scan(kernel)
    assert uses is not None
    copies = [site for site in uses.sites["Beta"] if site.access == ("cpAsync", True)]
    assert all(s.address is not None for s in copies)
    assert sum(s.extent + 1 for s in copies) == 8  # two fp32 values per lane, including zero-filled tails
    cert = certify.certify(kernel)
    if name == "gdn_bprop":
        # The producer separately waits on EMPTY to read dBeta back, outside a channel handle.
        assert "barrier pointer" in cert.uncovered["beta"]
    else:
        (beta,) = (v for v in cert.views if v.channel == "beta")
        assert beta.effects("producer") == [certify.CP_ASYNC_WRITE] and not beta.premises
        assert premises(certify.check(cert).verdicts["v"]) == ({"tma_fill_unverified"}, [])


class CopyStage(Model):
    """An unannotated non-bulk copy through h.data, with no whole-buffer tensor."""

    def __init__(self, mode):
        self.mode = mode
        self.smem_plan = SmemPlan()
        self.ring = Ring(2, CpAsync, Threads, buffer=self.smem_plan.buffer("X", cutlass.Int32))

    @role(warps=0)
    @cute.jit
    def store(self, ctx, *, ring: Producer):
        with ring.produce() as h:
            index = cute.arch.lane_idx() + (32 if cutlass.const_expr(self.mode == "past") else 0)
            address = cute.local_tile(h.data, (1,), (index,)).iterator.toint()
            inline_ptx("cp.async.ca.shared.global [$0], [$1], 4;", read_only_args=[address, cutlass.Int64(ctx.n)])
            if cutlass.const_expr(self.mode == "store"):
                raw_store(address)
        return ring

    @role(warps=1)
    @cute.jit
    def read(self, ctx, *, ring: Consumer):
        with ring.consume() as h:
            h.access(read=True)
            if cutlass.const_expr(self.mode == "overwrite"):
                h.access(write=True)
        return ring


@pytest.mark.parametrize(
    "mode, status, keys",
    [
        ("copy", "proved", set()),
        ("store", "refused", set()),
        ("past", "conditional", {"raw_buffer"}),
        ("overwrite", "conditional", {"async_relay"}),
        ("no_ir", "conditional", {"raw_buffer"}),
    ],
)
def test_copy_stage(mode, status, keys):
    op = CopyStage(mode)
    trace_model(op)
    if mode == "no_ir":
        op._ws_ir = None
    cert = certify.certify(op)
    verdict = certify.check(cert).verdicts["ring"]
    assert (verdict.status, premises(verdict)[0]) == (status, keys), verdict.describe()
    if mode == "store":
        assert "smem write by threads" in verdict.describe()
    elif mode == "copy":
        assert any(o.effect == certify.CP_ASYNC_WRITE and not o.unseen for r in cert.views[0].roles for o in r.ops)


class SmemReader(Model):
    """A role stores the stage; another uses it as ``mode`` says."""

    def __init__(self, mode, producer=Threads, consumer=Threads):
        self.mode = mode
        self.smem_plan = SmemPlan()
        x = self.smem_plan.buffer("X", cutlass.Int32, align=128)
        y = self.smem_plan.buffer("Y", cutlass.Int32, align=128, overlaps=x)
        buffer = {"x": x, "y": y} if mode == "skewed" else x
        self.ring = Ring(
            2, producer, consumer, buffer=buffer, commit_fence="smem_async" if mode == "bulk_branch" else None
        )

    def layouts(self):
        return {"X": cute.make_layout((32, 2)), "Y": cute.make_layout((16, 2))}

    @role(warps=0)
    @cute.jit
    def store(self, ctx, *, ring: Producer):
        for _ in cutlass.range(ctx.n, unroll=1):
            with ring.produce() as h:
                h.access(*(["x"] if self.mode == "skewed" else []), write=True)
        return ring

    @role(warps=1)
    @cute.jit
    def read(self, ctx, *, ring: Consumer):
        for _ in cutlass.range(ctx.n, unroll=1):
            if cutlass.const_expr("span" in self.mode):
                if cutlass.const_expr(self.mode == "peek_then_span"):
                    ring.peek()
                h = ring.span()
                for i in cutlass.range(2):
                    if cutlass.const_expr(self.mode == "read_before_span"):
                        h.access(read=True)
                    h.begin(i)
                    if cutlass.const_expr(self.mode == "read_in_span"):
                        h.access(read=True)
                    h.release(i)
                    if cutlass.const_expr(self.mode == "fence_after_span"):
                        fence_async_shared()
            else:
                with ring.consume() as h:
                    if cutlass.const_expr(self.mode == "bulk_branch"):
                        h.access(read=True, by="tma")
                        if ctx.n > 1:
                            bulk_commit_group()
                            bulk_wait_group(0)
                    elif cutlass.const_expr(self.mode == "skewed"):
                        h.access("y", read=True)
                    elif cutlass.const_expr(self.mode == "raw"):
                        h.view()
                    else:
                        h.access(read=True)
        return ring


class GuardedPeek(Model):
    """A preview, a whole-buffer read and the adopting wait in separate branches of one trip."""

    def __init__(self, mode: str):
        self.mode = mode
        self.smem_plan = SmemPlan()
        x = self.smem_plan.buffer("X", cutlass.Int32, align=128)
        self.ring = Ring(1, Threads, Threads, buffer=x)

    def layouts(self):
        return {"X": cute.make_layout((32, 1))}

    @role(warps=0)
    @cute.jit
    def store(self, ctx, *, ring: Producer):
        for i in cutlass.range(ctx.n, unroll=1):
            if i > 0:
                with ring.produce() as h:
                    h.access(write=True)
        return ring

    @role(warps=1)
    @cute.jit
    def read(self, ctx, *, ring: Consumer):
        for i in cutlass.range(ctx.n, unroll=1):
            active = i > 0
            read = i == 0 if cutlass.const_expr(self.mode == "other read") else active
            adopt = i > 1 if cutlass.const_expr(self.mode == "other wait") else active
            if active:
                ring.peek().access()
            if cutlass.const_expr(self.mode != "annotated only"):
                if read:
                    self.buffer("X")[0, 0]
            if cutlass.const_expr(self.mode == "opposite arm"):
                if active:
                    pass
                else:
                    ring.wait().release()
            elif cutlass.const_expr(self.mode == "inner loop"):
                for _ in cutlass.range(ctx.n, unroll=1):
                    if active:
                        ring.wait().release()
            elif adopt:
                ring.wait().release()
        return ring


@pytest.mark.parametrize(
    "mode",
    [
        "same guard",
        "annotated only",
        "other read",
        "other wait",
        "opposite arm",
        "inner loop",
        "missing IR",
        "drop peek",
        "drop wait",
        "drop return",
    ],
)
def test_guarded_peek(mode):
    op = GuardedPeek(mode)
    trace_model(op)
    if mode == "missing IR":
        op._ws_ir = None
    if mode.startswith("drop "):
        # Mutate the trace: the handle API won't let us release without a wait or leak a handle.
        reader = next(role for role in op._ws_role_events if role.name == "read")
        kind = {"drop peek": "peek", "drop wait": "open", "drop return": "close"}[mode]
        (event,) = (ev for ev in reader.events if (ev.data["op"] if ev.kind == "op" else ev.kind) == kind)
        reader.events.remove(event)
    cert = certify.certify(op)
    (view,) = cert.views  # the checker, not a coverage exclusion, must catch a stray preview
    if mode in ("same guard", "annotated only"):
        assert certify.check(cert).verdicts["ring"].status == "proved"
    else:
        assert certify.decide([view]) == {view.name}


class TmemReader(Model):
    """An MMA writes P under ``ring``; threads load it under the same lease, or ``late``."""

    def __init__(self, ring, late: bool = False, slots: int = 1):
        self.ring = ring
        self.late = late
        self.tmem_plan = TmemPlan().region("P", 64, slots)

    def layouts(self):
        return {}

    @role(warps=0)
    @cute.jit
    def mma(self, ctx, *, ring: Producer, tmem: Tmem):
        for i in cutlass.range_constexpr(2):
            stage = ring.produce(i) if cutlass.const_expr(self.ring.fixed) else ring.produce()
            with stage:
                tmem.access("P", write=True, by="umma")
        return ring

    @role(warps=range(4, 8))
    @cute.jit
    def load(self, ctx, *, ring: Consumer, tmem: Tmem):
        for i in cutlass.range_constexpr(2):
            stage = ring.consume(i) if cutlass.const_expr(self.ring.fixed) else ring.consume()
            with stage:
                if cutlass.const_expr(not self.late):
                    tmem.access("P", read=True)
            if cutlass.const_expr(self.late):
                tmem.access("P", read=True)
        return ring


class TwoRings(Model):
    """Two rings hand over the same buffer, and nothing orders one against the other."""

    def __init__(self):
        self.smem_plan = SmemPlan()
        x = self.smem_plan.buffer("X", cutlass.Int32, align=128)
        self.a = Ring(2, Threads, Threads, buffer=x)
        self.b = Ring(2, Threads, Threads, buffer=x)

    @role(warps=0)
    @cute.jit
    def store(self, ctx, *, a: Producer, b: Producer):
        for _ in cutlass.range(ctx.n, unroll=1):
            with a.produce() as h:
                h.access(write=True)
            with b.produce() as h:
                h.access(write=True)
        return a, b

    @role(warps=1)
    @cute.jit
    def read(self, ctx, *, a: Consumer, b: Consumer):
        for _ in cutlass.range(ctx.n, unroll=1):
            with a.consume() as h:
                h.access(read=True)
            with b.consume() as h:
                h.access(read=True)
        return a, b


# Uses of a whole-buffer tensor that the kernel's IR shows under the lease of their stage, and ones it does not.
RAW_IN_LEASE = ("no tensor", "shape", "held", "held address", "held overlap", "producer held", "late disjoint")
RAW_ANYWHERE = (
    *("late", "late index", "late helper", "late overlap", "late prologue", "producer late"),
    *("after", "after prologue", "bystander prologue"),
    *("other stage", "other stage address", "every stage", "next stage in a loop"),
)


class RawBuffer(Model):
    """Each side annotates its access and hands the stage on. ``mode`` says what also happens through the tensor of
    ``self.buffer()`` over both stages, or of Y, declared over X."""

    def __init__(self, mode: str):
        self.mode = mode
        self.smem_plan = SmemPlan()
        x = self.smem_plan.buffer("X", cutlass.Int32, align=128)
        self.smem_plan.buffer("Y", cutlass.Int32, align=128, overlaps=x)
        self.smem_plan.buffer("Z", cutlass.Int32, align=128)
        self.ring = Ring(2, Threads, Threads, buffer=x)

    def layouts(self):
        return dict.fromkeys("XYZ", cute.make_layout((32, 2)))

    def tensor(self, ctx):
        """The tensor of ``mode``: taken here, or before the roles under ``prologue``."""
        if "prologue" in self.mode:
            return ctx.x
        return self.buffer("Y" if "overlap" in self.mode else "Z" if "disjoint" in self.mode else "X")

    @role(warps=0)
    @cute.jit
    def store(self, ctx, *, ring: Producer):
        for _ in cutlass.range(ctx.n, unroll=1):
            with ring.produce() as h:
                h.access(write=True)
                if cutlass.const_expr(self.mode == "producer held"):
                    x = self.tensor(ctx)
                    x[cute.arch.thread_idx()[0], h.index] = cutlass.Int32(0)
            if cutlass.const_expr(self.mode == "producer late"):
                x = self.tensor(ctx)
                x[0, 0] = cutlass.Int32(0)
        return ring

    @role(warps=1)
    @cute.jit
    def read(self, ctx, *, ring: Consumer):
        for _ in cutlass.range(ctx.n, unroll=1):
            with ring.consume() as h:
                h.access(read=True)
                if cutlass.const_expr(self.mode == "shape"):
                    x = self.tensor(ctx)
                    assert cutlass.const_expr(cute.size(x.layout) == 64)
                if cutlass.const_expr(self.mode == "held"):
                    x = self.tensor(ctx)
                    if ctx.n > 1:
                        x[cute.arch.thread_idx()[0] % 32, h.index]
                if cutlass.const_expr(self.mode == "held address"):
                    x = self.tensor(ctx)
                    self.clear(x.iterator.toint() + h.index * 128)
                if cutlass.const_expr(self.mode == "held overlap"):
                    x = self.tensor(ctx)
                    x[0, h.index] = cutlass.Int32(0)
                if cutlass.const_expr(self.mode == "other stage"):
                    x = self.tensor(ctx)
                    x[0, 1 - h.index] = cutlass.Int32(0)
                if cutlass.const_expr(self.mode == "other stage address"):
                    x = self.tensor(ctx)
                    self.clear(x.iterator.toint() + (h.index * 128 ^ 128))
                if cutlass.const_expr(self.mode == "every stage"):
                    x = self.tensor(ctx)
                    for i in cutlass.range(2, unroll=1):
                        x[0, i] = cutlass.Int32(0)
                if cutlass.const_expr(self.mode == "next stage in a loop"):
                    x = self.tensor(ctx)
                    for i in cutlass.range(2, unroll=1):
                        x[32 * i, h.index] = cutlass.Int32(0)
            if cutlass.const_expr(self.mode in ("late", "late overlap", "late disjoint", "late prologue")):
                x = self.tensor(ctx)
                x[0, 0] = cutlass.Int32(0)
            if cutlass.const_expr(self.mode == "late helper"):
                x = self.tensor(ctx)
                self.clear(x.iterator.toint())
            if cutlass.const_expr(self.mode == "late index"):
                x = self.tensor(ctx)
                x[0, h.index] = cutlass.Int32(0)
        return ring

    @cute.jit
    def clear(self, address):
        inline_ptx("st.shared.u32 [$0], $1;", read_only_args=[address, cutlass.Int32(0)])

    @role(warps=2)
    @cute.jit
    def bystander(self, ctx):
        if cutlass.const_expr(self.mode == "bystander prologue"):
            x = self.tensor(ctx)
            x[0, 0] = cutlass.Int32(0)

    @cute.kernel
    def kernel(self, n: cutlass.Int32):
        self.begin_roles(layouts=self.layouts())
        x = self.buffer("X") if "prologue" in self.mode else None
        self.run_roles(SimpleNamespace(n=n, x=x))
        if cutlass.const_expr(self.mode == "after"):
            self.buffer("X")[0, 0] = cutlass.Int32(0)
        if cutlass.const_expr(self.mode == "after prologue"):
            x[0, 0] = cutlass.Int32(0)


def raw_store(address, code="st.shared.u32 [$0], $1;"):
    inline_ptx(code, read_only_args=[address, cutlass.Int32(0)])


def tid():
    return cute.arch.thread_idx()[0]


def cast(name, x, target=cutlass.Int64):
    """``arith.name`` as written: CuTeDSL's own conversions pick the extension by signedness."""
    return target(getattr(arith, name)(ir.IntegerType.get_signless(target.width), x.ir_value()))


def wrapped(n):
    """``n``, as the i32 sum ``2**32 + n`` that only the scan folds."""
    return cute.arch.block_dim()[1] * (1 << 30) * 4 + n


# Uses of the tensors x and z over both 128-byte stages of X and Z, while a reader holds stage h.index of X or after
# it returned it. Warp 1 of 3 runs them, so tid() is in [32, 64) and, to the scan, in [0, 96).


@cute.jit
def remainder(n, x, z, h):
    x[tid() % 32, h.index] = cutlass.Int32(0)
    x[(tid() & 31) // 4, h.index] = cutlass.Int32(0)


@cute.jit
def tab(n, x, z, h):
    raw_store(x.iterator.toint() + h.index * 128, "st.shared.u32\t[$0], $1;")


@cute.jit
def branch_bounds(n, x, z, h):
    if (n >= 0) & (n < 32):
        x[n, h.index] = cutlass.Int32(0)


@cute.jit
def seven_steps(n, x, z, h):
    p = x.iterator.toint() + h.index * 128
    for _ in cutlass.range(7, unroll=1):
        p += 16
    raw_store(p)


@cute.jit
def eight_steps(n, x, z, h):
    p = x.iterator.toint() + h.index * 128
    for _ in cutlass.range(8, unroll=1):
        p += 16
    raw_store(p)


@cute.jit
def n_steps(n, x, z, h):
    offset = cutlass.Int32(0)
    for _ in cutlass.range(n, unroll=1):
        raw_store(x.iterator.toint() + h.index * 128 + offset)
        offset += 4


@cute.jit
def stage_plus_quotient(n, x, z, h):
    if h.index == 0:
        x[0, h.index + (tid() >> 5)] = cutlass.Int32(0)


@cute.jit
def address_plus_quotient(n, x, z, h):
    raw_store(x.iterator.toint() + h.index * 128 + tid() // 32 * 128)


@cute.jit
def quotient_of_another_role(n, x, z, h):
    raw_store(x.iterator.toint() + h.index * 128 + tid() // 16 * 64)


@cute.jit
def unbounded(n, x, z, h):
    raw_store(x.iterator.toint() + h.index * 128 + tid() * 4)


@cute.jit
def sum_past_the_stage(n, x, z, h):
    t = tid() % 32
    raw_store(x.iterator.toint() + h.index * 128 + t * 4 + t * 4)


@cute.jit
def negative_remainder(n, x, z, h):
    raw_store(x.iterator.toint() + h.index * 128 + (tid() - 64) % 32 * 4)


@cute.jit
def branch_left(n, x, z, h):
    if (n >= 0) & (n < 32):
        pass
    x[n, h.index] = cutlass.Int32(0)


@cute.jit
def truncated(n, x, z, h):
    raw_store(x.iterator.toint() + cutlass.Int32(cutlass.Int8(h.index * 128)))


@cute.jit
def swizzled_then_moved(n, x, z, h):
    raw_store((x.iterator.toint() + h.index * 128 ^ (tid() & 63)) + 100)


@cute.jit
def swizzled_off_its_block(n, x, z, h):
    layout = cute.make_composed_layout(cute.make_swizzle(3, 2, 3), 0, cute.make_layout(31))
    cute.make_tensor(x.iterator + 32 * h.index + 1, layout)[tid() % 31] = cutlass.Int32(0)


@cute.jit
def vector_across_stages(n, x, z, h):
    raw_store(x.iterator.toint() + h.index * 128 + 120, "st.shared.v4.u32 [$0], {$1, $1, $1, $1};")


@cute.jit
def zero_extended_shift(n, x, z, h):
    q = cast("extui", tid() - 96) >> 31  # 1; the i32 shifts to -1
    raw_store(x.iterator.toint() + h.index * 128 + 64 + 64 * cast("trunci", q, cutlass.Int32))


@cute.jit
def zero_extended_quotient(n, x, z, h):
    q = cast("extui", tid() - 96) // (1 << 31)
    raw_store(x.iterator.toint() + h.index * 128 + 64 + 64 * cast("trunci", q, cutlass.Int32))


@cute.jit
def truncated_numerator(n, x, z, h):
    t = cast("trunci", cast("extsi", tid()) + (1 << 32) + 32, cutlass.Int32)
    raw_store(x.iterator.toint() + h.index * 128 + t // 64 * 128)


@cute.jit
def sign_extended_shift(n, x, z, h):
    q = cast("extsi", tid() - 96) >> 31  # -1
    raw_store(x.iterator.toint() + h.index * 128 + 64 + 64 * cast("trunci", q, cutlass.Int32))


@cute.jit
def zero_extended_remainder(n, x, z, h):
    t = cast("extui", tid() % 32) // 4
    raw_store(x.iterator.toint() + h.index * 128 + cast("trunci", t, cutlass.Int32) * 4)


@cute.jit
def wrapped_divisor(n, x, z, h):
    raw_store(x.iterator.toint() + h.index * 128 + tid() // wrapped(32) * 128)


@cute.jit
def wrapped_wide_divisor(n, x, z, h):
    q = cast("extsi", tid()) // cast("extui", wrapped(32))
    raw_store(x.iterator.toint() + h.index * 128 + cast("trunci", q, cutlass.Int32) * 128)


@cute.jit
def wrapped_shift(n, x, z, h):
    raw_store(x.iterator.toint() + h.index * 128 + (tid() >> wrapped(5)) * 128)


@cute.jit
def wrapped_divisor_in_stage(n, x, z, h):
    raw_store(x.iterator.toint() + h.index * 128 + tid() // wrapped(32) * 32)


@cute.jit
def byte_60(n, x, z, h):
    raw_store(x.iterator.toint() + h.index * 128 + 60)


@cute.jit
def byte_64(n, x, z, h):
    raw_store(x.iterator.toint() + h.index * 128 + 64)


@cute.jit
def byte_124(n, x, z, h):
    raw_store(x.iterator.toint() + h.index * 128 + 124)


@cute.jit
def byte_128(n, x, z, h):
    raw_store(x.iterator.toint() + h.index * 128 + 128)


@cute.jit
def byte_before(n, x, z, h):
    raw_store(x.iterator.toint() + h.index * 128 - 4)


@cute.jit
def assigned_in_a_loop(n, x, z, h):
    p = z.iterator.toint()
    for _ in cutlass.range(n, unroll=1):
        p = x.iterator.toint()
    raw_store(p)


@cute.jit
def assigned_for_the_next_trip(n, x, z, h):
    p = z.iterator.toint()
    for _ in cutlass.range(n, unroll=1):
        raw_store(p)
        p = x.iterator.toint()


@cute.jit
def assigned_in_a_while(n, x, z, h):
    p, i = z.iterator.toint(), cutlass.Int32(0)
    while i < n:
        p = x.iterator.toint()
        i += 1
    raw_store(p)


@cute.jit
def assigned_in_a_nest(n, x, z, h):
    p = z.iterator.toint()
    for _ in cutlass.range(n, unroll=1):
        for j in cutlass.range(n, unroll=1):
            if j == 3:
                p = x.iterator.toint()
    raw_store(p)


@cute.jit
def rotated(n, x, z, h):
    p, q = z.iterator.toint(), z.iterator.toint()
    for _ in cutlass.range(n, unroll=1):
        p, q = q, x.iterator.toint()
    raw_store(p)


@cute.jit
def tab_separator(n, x, z, h):
    raw_store(x.iterator.toint(), "st.shared.u32\t[$0], $1;")


@cute.jit
def newline_separator(n, x, z, h):
    raw_store(x.iterator.toint(), "st.shared.u32\n[$0], $1;")


@cute.jit
def no_separator(n, x, z, h):
    raw_store(x.iterator.toint(), "st.shared.u32[$0], $1;")


@cute.jit
def comment_separator(n, x, z, h):
    raw_store(x.iterator.toint(), "st.shared.u32/**/[$0], $1;")


@cute.jit
def predicated_move(n, x, z, h):
    code = (
        "{ .reg .pred p; .reg .u32 t; setp.ne.s32 p, $2, 0; mov.u32 t, $0; @p mov.u32 t, $1; st.shared.u32 [t], $2; }"
    )
    inline_ptx(code, read_only_args=[x.iterator.toint(), z.iterator.toint(), tid()])


@cute.jit
def unpacked(n, x, z, h):
    code = "{ .reg .u32 lo, hi; mov.b64 {lo, hi}, $0; st.shared.u32 [lo], $1; }"
    raw_store(cutlass.Int64(x.iterator.toint()), code)


def offset_in(shape, stride, coordinate):
    return cute.crd2idx(coordinate, cute.make_layout(shape, stride=stride))


@cute.jit
def digits(n, x, z, h):  # 4 * [0, 6) in base 7: up to 6 + 2 * 8, and not a multiple of 4
    x[offset_in((7, 3), (1, 8), tid() % 6 * 4) + 9, h.index] = cutlass.Int32(0)


@cute.jit
def digits_past_the_stage(n, x, z, h):
    x[offset_in((7, 3), (1, 8), tid() % 6 * 4) + 10, h.index] = cutlass.Int32(0)


def store_last(part):
    part[cute.size(part.layout) - 1] = cutlass.Int32(0)


def store_part(x, h, threads, shape, start=0):
    """Store the last element of a thread's part of a tensor of ``shape``, ``start`` elements into the stage. The
    copy's tile has one element per thread. CuTe rounds up the number of tiles that cover the tensor."""
    whole = cute.make_tensor(x.iterator + 32 * h.index + start, cute.make_layout(shape))
    atom = cute.make_copy_atom(CopyUniversalOp(), cutlass.Int32)
    values = cute.make_layout((1,) * len(threads))
    copy = cute.make_tiled_copy_tv(atom, cute.make_layout(threads), values)
    store_last(copy.get_slice(tid() % cute.size(threads)).partition_D(whole))


@cute.jit
def sixteen_threads(n, x, z, h):
    store_part(x, h, (16,), (32,))


@cute.jit
def twenty_four_threads(n, x, z, h):
    store_part(x, h, (24,), (32,))


@cute.jit
def eight_threads(n, x, z, h):
    store_part(x, h, (8,), (8,), start=24)


@cute.jit
def eight_threads_over_twelve(n, x, z, h):
    store_part(x, h, (8,), (12,), start=20)


@cute.jit
def two_columns_of_threads(n, x, z, h):
    store_part(x, h, (8, 2), (8, 4))


@cute.jit
def three_columns_of_threads(n, x, z, h):
    store_part(x, h, (8, 3), (8, 4))


@cute.jit
def two_rows_of_threads(n, x, z, h):
    store_part(x, h, (2, 8), (4, 8))


@cute.jit
def three_rows_of_threads(n, x, z, h):
    store_part(x, h, (3, 8), (4, 8))


@cute.jit
def loop_by_four(n, x, z, h):
    for i in cutlass.range(0, 32, 4, unroll=1):
        x[i, h.index] = cutlass.Int32(0)


@cute.jit
def loop_past_the_largest_integer(n, x, z, h):
    first = 2**31 - 3  # the next index wraps to a negative one, below the loop's end again
    for i in cutlass.range(first, first + 2, 4, unroll=1):
        x[i - first, h.index] = cutlass.Int32(0)


def bulk_store(n, address, h):
    h.access(read=True, by="tma")
    code = "cp.async.bulk.global.shared::cta.bulk_group [$0], [$1], 64;"
    inline_ptx(code, read_only_args=[cutlass.Int64(n), address])
    bulk_commit_group()
    bulk_wait_group(0)


@cute.jit
def bulk_from_first_half(n, x, z, h):
    bulk_store(n, x.iterator.toint() + 128 * h.index ^ (tid() & 48), h)


@cute.jit
def bulk_from_second_half(n, x, z, h):
    bulk_store(n, x.iterator.toint() + 128 * h.index + 64 ^ (tid() & 48), h)


@cute.jit
def swizzled_element(n, x, z, h):  # the tensor starts at byte 16, and its swizzle moves element 4 to 6: byte 40
    layout = cute.make_composed_layout(cute.make_swizzle(1, 1, 1), 0, cute.make_layout(8))
    cute.make_tensor(x.iterator + 32 * h.index + 4, layout)[4] = cutlass.Int32(0)


STAYS_IN_STAGE = (
    *(remainder, tab, branch_bounds, seven_steps, byte_124),
    *(sign_extended_shift, zero_extended_remainder, wrapped_divisor_in_stage),
    *(digits, sixteen_threads, eight_threads, two_columns_of_threads, two_rows_of_threads, loop_by_four),
)
MAY_LEAVE_STAGE = (
    *(eight_steps, n_steps, stage_plus_quotient, address_plus_quotient, quotient_of_another_role, unbounded),
    *(sum_past_the_stage, negative_remainder, branch_left, truncated, swizzled_then_moved, swizzled_off_its_block),
    *(vector_across_stages, byte_128, byte_before),
    *(zero_extended_shift, zero_extended_quotient, truncated_numerator),
    *(wrapped_divisor, wrapped_wide_divisor, wrapped_shift),
    *(digits_past_the_stage, loop_past_the_largest_integer),
    *(twenty_four_threads, eight_threads_over_twelve, three_columns_of_threads, three_rows_of_threads),
)
AFTER_RELEASE = (
    *(assigned_in_a_loop, assigned_for_the_next_trip, assigned_in_a_while, assigned_in_a_nest, rotated),
    *(tab_separator, newline_separator, no_separator, comment_separator, predicated_move, unpacked),
)


def padded():
    """Two 64-byte stages, 128 bytes apart. The bytes after each one may be another buffer's."""
    return cute.make_layout((16, 2), stride=(1, 32))


def nine():
    """Two 36-byte stages, 128 bytes apart."""
    return cute.make_layout((9, 2), stride=(1, 32))


def shifted():
    """One 128-byte stage, 64 bytes into its 192."""
    return cute.make_composed_layout(cute.make_swizzle(0, 0, 0), 16, cute.make_layout((32, 1)))


def backward():
    """One 128-byte stage that ends with the element its pointer is at."""
    return cute.make_composed_layout(cute.make_swizzle(0, 0, 0), 31, cute.make_layout((32, 1), stride=(-1, 32)))


def single():
    return cute.make_layout((32, 1))


# Uses at the edges of X's stage: ``(layout, depth, use, whether it is inside)``. A stage may be shorter than its stride
# or start past the buffer's first byte.
STAGE_EDGES = (
    *((padded, 2, byte_60, True), (padded, 2, byte_64, False)),
    *((None, 2, swizzled_element, True), (nine, 2, swizzled_element, False)),
    *((single, 1, byte_124, True), (single, 1, byte_128, False)),
    *((shifted, 1, byte_124, True), (shifted, 1, byte_128, False), (shifted, 1, byte_before, False)),
    *((backward, 1, byte_60, False),),
)


def whole_stage(x, h, shape, stride=None):
    return cute.make_tensor(x.iterator + cute.size(shape) * h.index, cute.make_layout(shape, stride=stride))


def mma_part(shape, operand, **permuted):
    """Store the last element of a CTA's part of an operand of a 256x128x16 MMA on two CTAs. ``permuted`` has the shape and
    stride of the permutation of a mode, M, N or K."""

    @cute.jit
    def use(n, x, z, h):
        major = tcgen05.OperandMajorMode.K
        op = tcgen05.MmaF16BF16Op(
            *(cutlass.BFloat16, cutlass.Float32, (256, 128, 16), tcgen05.CtaGroup.TWO),
            *(tcgen05.OperandSource.SMEM, major, major),
        )
        permutation = tuple(
            cute.make_layout(permuted[mode][0], stride=permuted[mode][1]) if mode in permuted else None
            for mode in "MNK"
        )
        mma = cute.make_tiled_mma(op, cute.make_layout((1, 1, 1)), permutation).get_slice(tid() % 2)
        store_last(getattr(mma, f"partition_{operand}")(whole_stage(x, h, shape)))

    return use


def copy_part(shape, side, op, threads, values, dtype=cutlass.BFloat16, **atom):
    """Store the last element of a thread's part of the source or the destination of a copy with ``values`` per thread."""

    @cute.jit
    def use(n, x, z, h):
        copy = cute.make_tiled_copy_tv(
            cute.make_copy_atom(op, dtype, **atom), cute.make_layout(threads), cute.make_layout(values)
        ).get_slice(tid() % cute.size(threads))
        store_last(getattr(copy, f"partition_{side}")(whole_stage(x, h, shape)))

    return use


def tile_part(shape, stride, tile, tv_shape, tv_stride, tile_stride=None):
    """Store the last element of a thread's part of a tensor with a ``stride``, by a copy with this layout of its threads and
    values in its ``tile``. ``tile_stride`` has the strides of each mode of the tile, or None for whole modes."""

    @cute.jit
    def use(n, x, z, h):
        tiler = tile
        if cutlass.const_expr(tile_stride is not None):
            tiler = tuple(cute.make_layout(n, stride=d) for n, d in zip(tile, tile_stride, strict=True))
        copy = cute.make_tiled_copy(
            cute.make_copy_atom(CopyUniversalOp(), cutlass.Int32), cute.make_layout(tv_shape, stride=tv_stride), tiler
        ).get_slice(tid() % cute.size(tv_shape[0]))
        store_last(copy.partition_D(whole_stage(x, h, shape, stride)))

    return use


# Parts of a tensor that fills X's stage: ``(elements, use, whether the part is inside)``. A permutation may put a value of
# an MMA outside its tile. So may an atom with more threads or values than its copy was asked for: a 128-bit copy has 4
# i32 values, and a matrix copy has 32 threads, with 2 values for each matrix. And the coordinates of a thread and of its
# value may add up past one mode of the tile, or of a mode of the tensor, with an index in the tile that is still below
# the tile's size. Threads that go on past the tile into a last mode of size 1 move by its stride, but CuTe's layout of
# threads and values in the tile says that they do not move.
PARTS = (
    (4096, mma_part((256, 16), "A"), True),
    (4096, mma_part((256, 16), "A", M=((128, 2), (1, 256))), False),
    (4096, mma_part((256, 16), "A", M=(256, 2)), False),
    (2048, mma_part((128, 16), "B"), True),
    (2048, mma_part((128, 16), "B", N=(128, 2)), False),
    (64, copy_part((64,), "D", CopyUniversalOp(), (32,), (2,), cutlass.Int32, num_bits_per_copy=64), True),
    (64, copy_part((64,), "D", CopyUniversalOp(), (32,), (2,), cutlass.Int32, num_bits_per_copy=128), False),
    (64, copy_part((64,), "S", CopyUniversalOp(), (32,), (2,), cutlass.Int32, num_bits_per_copy=128), False),
    (128, copy_part((32, 4), "D", StMatrix8x8x16bOp(), (32, 1), (1, 4)), True),
    (64, copy_part((16, 4), "D", StMatrix8x8x16bOp(), (16, 1), (1, 4)), False),
    (256, copy_part((32, 8), "S", LdMatrix8x8x16bOp(num_matrices=4), (32, 1), (1, 8)), True),
    (128, copy_part((32, 4), "S", LdMatrix8x8x16bOp(num_matrices=4), (32, 1), (1, 4)), False),
    (8, tile_part((4, 2), (2, 1), (4, 2), (4, 2), (1, 2)), False),
    (8, tile_part((4, 2), (2, 1), (4, 2), (2, 2), (3, 1)), False),
    (16, tile_part((8, 2), (2, 1), (8, 2), ((2, 2), 2), ((6, 2), 1)), False),
    (8, tile_part((4, 2), (2, 1), (4, 2), (4, 2), (1, 4)), True),
    (8, tile_part(((4, 2), 1), ((2, 1), 1), (8, 1), (2, 2), (3, 1)), False),
    (24, tile_part(((6, 4), 1), ((4, 1), 1), (4, 1), (4, 1), (1, 1)), False),
    (8, tile_part(((4, 2), 1), ((2, 1), 1), (8, 1), (4, 2), (1, 4)), True),
    (8, tile_part((8, 1), (1, 8), (8, 1), (2, 1), (8, 0), tile_stride=(1, 1)), False),
    (8, tile_part((8,), (1,), ((2, 1),), (2, 1), (2, 0), tile_stride=((4, 8),)), False),
    (8, tile_part((8, 1), (1, 8), (8, 1), (2, 1), (8, 0), tile_stride=(1, 0)), True),
)


class RawAddress(RawBuffer):
    """The reader also runs ``held`` before it returns its stage and ``late`` after. ``layout`` is X's, of ``depth``
    stages."""

    def __init__(self, held=None, late=None, layout=None, depth=2, commit_fence=None):
        super().__init__("")
        self.held, self.late, self.layout = held, late, layout
        self.ring = Ring(depth, Threads, Threads, buffer=self.smem_plan["X"], commit_fence=commit_fence)

    def layouts(self):
        if self.layout is None:
            return super().layouts()
        return {"X": self.layout(), "Y": cute.make_layout((1, 1)), "Z": cute.make_layout((32, 2))}

    @role(warps=0)
    @cute.jit
    def store(self, ctx, *, ring: Producer):
        self.buffer("Z")[tid() // 16, 0] = cutlass.Int32(0)  # the reader's own quotient is not this one
        for _ in cutlass.range(ctx.n, unroll=1):
            with ring.produce() as h:
                h.access(write=True)
        return ring

    @role(warps=1)
    @cute.jit
    def read(self, ctx, *, ring: Consumer):
        x, z = self.buffer("X"), self.buffer("Z")
        for _ in cutlass.range(ctx.n, unroll=1):
            with ring.consume() as h:
                h.access(read=True)
                if cutlass.const_expr(self.held is not None):
                    self.held(ctx.n, x, z, h)
            if cutlass.const_expr(self.late is not None):
                self.late(ctx.n, x, z, h)
        return ring


class RetiredFill(RefilledRing):
    """The producer retires its stage, whose bytes complete FULL all the same."""

    @role(warps=0)
    @cute.jit
    def load(self, ctx, *, ring: Producer):
        for _ in cutlass.range(ctx.n, unroll=1):
            ring.acquire().retire()
        return ring


class TwoSpans(Model):
    """One loop returns two spans. Only ``other``'s signal has a fence, and ``ring`` needs one."""

    def __init__(self, fence_first: bool):
        self.fence_first = fence_first
        self.smem_plan = SmemPlan()
        x = self.smem_plan.buffer("X", cutlass.Int32, align=128)
        self.ring = Ring(2, Tma(128), Threads, buffer=x, release_fence=())
        self.other = Ring(2, Tma(128), Threads)

    @role(warps=0)
    @cute.jit
    def load(self, ctx, *, ring: Producer, other: Producer):
        for _ in cutlass.range(ctx.n, unroll=1):
            with ring.produce(), other.produce():
                pass
        return ring, other

    @role(warps=1)
    @cute.jit
    def read(self, ctx, *, ring: Consumer, other: Consumer):
        for _ in cutlass.range(ctx.n, unroll=1):
            h, o = ring.span(), other.span()
            for i in cutlass.range(2):
                h.begin(i)
                o.begin(i)
                h.access(read=True)
                if cutlass.const_expr(self.fence_first):
                    o.release(i)
                h.release(i)
                if cutlass.const_expr(not self.fence_first):
                    o.release(i)
        return ring, other


def accumulator(kind=Ring, depth=1):
    return kind(depth, Umma, Threads, release_fence="tmem_load")


WARP_FILL = "elected_lane_sync tma_fill_unverified"  # RefilledRing issues no copy, and Warps read the stage
OPERAND = "async_relay mma_reuse"


@pytest.mark.parametrize(
    "model, status, keys, detail",
    [
        # No copy is issued, so nothing shows that a fill lands on FULL.
        (lambda: RefilledRing(None), "conditional", WARP_FILL, ""),
        (lambda: RefilledRing((), "hand_fenced"), "conditional", WARP_FILL, ""),
        (lambda: RefilledRing((), "fenced_in_branch"), "conditional", WARP_FILL, ""),
        (lambda: RefilledRing("smem_async", "span"), "conditional", WARP_FILL, ""),
        (lambda: RefilledRing(()), "refused", "", "compute: consumer signal at .*still owing smem_async"),
        (lambda: RefilledRing((), "span"), "refused", "", "compute: consumer signal at .*still owing smem_async"),
        # A fence that some path skips is no fence.
        (lambda: RefilledRing((), "conditional_fence"), "refused", "", "still owing smem_async"),
        (lambda: RefilledRing((), "loop_fence"), "refused", "", "still owing smem_async"),
        # What the trace cannot show becomes a named premise.
        (lambda: RefilledRing((), "unannotated"), "conditional", WARP_FILL, "compute runs fence.proxy.async before"),
        (lambda: RefilledRing((), "opted_out"), "conditional", WARP_FILL, "compute runs fence.proxy.async before"),
        (lambda: RefilledRing((), "raw_release"), "conditional", WARP_FILL, "compute signals ring itself"),
        *((partial(RawBuffer, mode), "proved", "", "") for mode in RAW_IN_LEASE),
        *((partial(RawBuffer, mode), "conditional", "raw_buffer", "") for mode in RAW_ANYWHERE),
        *((partial(RawAddress, held=use), "proved", "", "") for use in STAYS_IN_STAGE),
        *((partial(RawAddress, held=use), "conditional", "raw_buffer", "") for use in MAY_LEAVE_STAGE),
        *((partial(RawAddress, late=use), "conditional", "raw_buffer", "") for use in AFTER_RELEASE),
        *(
            (partial(RawAddress, held=use, layout=layout, depth=depth), *expected, "")
            for layout, depth, use, inside in (
                *STAGE_EDGES,
                *((partial(cute.make_layout, (n, 2)), 2, use, inside) for n, use, inside in PARTS),
            )
            for expected in [("proved", "") if inside else ("conditional", "raw_buffer")]
        ),
        *(
            (partial(RawAddress, held=use, commit_fence="smem_async"), *expected, "")
            for use, *expected in [
                (bulk_from_first_half, "proved", ""),
                (bulk_from_second_half, "conditional", "raw_buffer"),
            ]
        ),
        (lambda: StoresForAsyncReader(Umma, None), "conditional", OPERAND, ""),
        (lambda: StoresForAsyncReader(Umma, ()), "refused", "", "write: producer signal at .*still owing smem_async"),
        (
            lambda: StoresForAsyncReader(Threads, "smem_async"),
            "conditional",
            "",
            "read runs a wait for its bulk stores",
        ),
        (lambda: StoresOverAccumulator(("tmem_store", "tmem_load")), "conditional", "async_relay", ""),
        # The softmax stores after it loads, so waiting for the store completes both, by assumption.
        (lambda: StoresOverAccumulator("tmem_store"), "conditional", "async_relay wait_st", ""),
        (
            lambda: StoresOverAccumulator("tmem_load"),
            "conditional",
            "async_relay",
            "softmax runs tcgen05.wait::st before",
        ),
        # A proxy fence serves every channel, whichever one emitted it.
        (lambda: OtherChannelFence("after"), "conditional", WARP_FILL, ""),
        # An unannotated reader might be a bulk store, which would owe the producer's proxy fence.
        (
            lambda: StoresForAsyncReader(Threads, None, annotation="raw"),
            "conditional",
            "",
            "read only loads from the stages",
        ),
        (
            lambda: SmemReader("bulk_branch"),
            "conditional",
            "",
            "read issues its bulk store at .* only on paths that commit",
        ),
        (lambda: SmemReader("read_in_span"), "proved", "", ""),
        (lambda: SmemReader("empty_span"), "conditional", "", "read only loads from the stages"),
        (lambda: SmemReader("read_before_span"), "refused", "", "read: consumer smem read by threads"),
        (
            lambda: SmemReader("fence_after_span"),
            "uncovered",
            "",
            "read goes on in the loop of its span after the last",
        ),
        (lambda: SmemReader("peek_then_span"), "uncovered", "", "read peeks before the first wait of its span"),
        (lambda: TwoSpans(fence_first=True), "conditional", "tma_fill_unverified", ""),
        (lambda: TwoSpans(fence_first=False), "refused", "", "read: consumer signal at .*still owing smem_async"),
        (lambda: RetiredFill(()), "refused", "", "compute: consumer signal at .*still owing smem_async"),
        (
            lambda: SmemReader("raw", consumer=Umma),
            "conditional",
            OPERAND,
            "read passes the raw views it takes only to MMAs",
        ),
        (lambda: SmemReader("skewed"), "uncovered", "", "stage 0 of X overlaps stage 1 of Y"),
        (
            lambda: SmemReader("read", producer=Umma),
            "uncovered",
            "",
            "store loads or stores .* one elected tcgen05.commit",
        ),
        (lambda: TmemReader(accumulator()), "proved", "", ""),
        (lambda: TmemReader(accumulator(), late=True), "uncovered", "", "load touches TMEM P at .* without holding it"),
        (lambda: TmemReader(accumulator(depth=2)), "uncovered", "", "TMEM P has 1 slots for its 2 stages"),
        (
            lambda: TmemReader(accumulator(depth=2), slots=2),
            "conditional",
            "",
            "use the slot of TMEM P that belongs to",
        ),
        (lambda: TmemReader(accumulator(Slots, 2)), "uncovered", "", "slots .* hand over the same TMEM columns"),
    ],
)
def test_models(model, status, keys, detail):
    op = model()
    trace_model(op)
    verdict = certify.check_kernel(op).verdicts["ring"]
    assert verdict.status == status, verdict.describe()
    named, rest = premises(verdict)
    assert named == set(keys.split()), verdict.describe()
    assert bool(detail) == bool(rest) and re.search(detail, "\n".join(rest)), verdict.describe()


def signed(x: int, bits: int) -> int:
    return (x + (1 << bits - 1)) % (1 << bits) - (1 << bits - 1)


def quotient(x: int, y: int) -> int:
    return abs(x) // abs(y) * (1 if (x < 0) == (y < 0) else -1)


COMPUTED = {
    "addi": int.__add__,
    "subi": int.__sub__,
    "muli": int.__mul__,
    "andi": int.__and__,
    "ori": int.__or__,
    "xori": int.__xor__,
    "shli": int.__lshift__,
    "shrsi": int.__rshift__,
    "shrui": int.__rshift__,
    "floordivsi": int.__floordiv__,
    "divsi": quotient,
    "divui": int.__floordiv__,
    "remsi": lambda x, y: x - quotient(x, y) * y,
    "remui": int.__mod__,
    "minsi": min,
    "maxsi": max,
    "minui": min,
    "maxui": max,
}


@pytest.mark.parametrize("name", COMPUTED)
def test_ranges_hold_every_result(name):
    """Every pair of ranges of 3-bit integers, against each result that the hardware may compute from them."""
    bits, numbers = 3, range(-4, 4)
    results = {}
    for x, y in itertools.product(numbers, numbers):
        if "shr" in name or name == "shli":
            defined = 0 <= y < bits
        else:
            defined = not ("div" in name or "rem" in name) or y != 0
        if defined:
            a, b = (x % 8, y % 8) if name in ("divui", "remui", "minui", "maxui") else (x, y)
            results[x, y] = signed(COMPUTED[name](x % 8 if name == "shrui" else a, b), bits)
    ranges = list(itertools.combinations_with_replacement(numbers, 2))
    for x, y in itertools.product(ranges, ranges):
        lo, hi = int_range.compute(name, bits, x, y)
        assert -4 <= lo and hi <= 3
        inside = (results.get(xy, lo) for xy in itertools.product(range(x[0], x[1] + 1), range(y[0], y[1] + 1)))
        assert all(lo <= r <= hi for r in inside), (x, y, lo, hi)


@pytest.mark.parametrize("name, source, target", [("extui", 3, 5), ("extsi", 3, 5), ("trunci", 5, 3)])
def test_ranges_follow_a_change_of_width(name, source, target):
    lowest, highest = int_range.full(source)
    for lo, hi in itertools.combinations_with_replacement(range(lowest, highest + 1), 2):
        read = [x % (1 << source) if name == "extui" else x for x in range(lo, hi + 1)]
        out = int_range.cast(f"arith.{name}", source, target, (lo, hi))
        assert int_range.within(out, int_range.full(target))
        assert all(out[0] <= signed(x, target) <= out[1] for x in read), (lo, hi, out)
        assert hi > lo or out[0] == out[1]


def test_a_theorem_states_its_assumptions():
    """The policy is in the theorem, not only in the report. A fill that the TMA check verified is no premise."""
    report = certify.check_kernel(traced("gemm"))
    assert premises(report.verdicts["ab"])[0] == {"async_relay", "mma_reuse", "mma_extent"}
    assert "theorem ch_ab : Certified {asyncRelay := true, mmaReuse := true} ch_ab.view" in report.lean
    assert "theorem ch_acc : Certified {} ch_acc.view" in report.lean


@pytest.mark.parametrize("damage", ["missing", "unreadable", "unplaced"])
def test_without_the_ir_every_whole_buffer_tensor_is_a_premise(damage):
    op = RawBuffer("held")
    trace_model(op)
    assert certify.check_kernel(op).channels("proved") == ["ring"]
    if damage == "missing":
        op._ws_ir = None
    else:
        old, new = ("wd.mark", "gone") if damage == "unplaced" else ('"scf.for"', '"scf.parallel"')
        assert old in op._ws_ir.text
        op._ws_ir = kernel_ir.KernelIR(zlib.compress(op._ws_ir.text.replace(old, new).encode()))
    assert premises(certify.check_kernel(op).verdicts["ring"])[0] == {"raw_buffer"}


def test_a_refusal_leaves_the_other_channels_alone():
    """The verdicts are per channel: breaking one changes no other verdict or theorem."""
    cert = certify.certify(traced("gemm"))
    ab = next(v for v in cert.views if v.channel == "ab")
    ab.roles[0].ops = [op for op in ab.roles[0].ops if op.kind != "take"]
    report = certify.check(cert)
    assert (report.channels("refused"), report.channels("proved")) == (["ab"], ["acc"])
    assert "theorem ch_acc " in report.lean and "ch_ab" not in report.lean


def test_boundaries_name_what_no_theorem_covers():
    op = TwoRings()
    trace_model(op)
    report = certify.check_kernel(op)
    assert report.channels("proved") == ["a", "b"]
    assert report.boundaries == ["smem X ~ X: order between accesses under different channels"]
    # Raw barriers order these columns: a missing tcgen05.wait::ld there is invisible (issue 1304).
    text = "\n".join(certify.certify(traced("gdn_bprop")).boundaries)
    assert "tmem acc_a: cg1 only takes raw views" in text and "tmem acc_b: cg1 only takes raw views" in text
    text = "\n".join(certify.certify(traced("gdn_recompute")).boundaries)
    assert re.search("tmem ks: compute at .* is under no channel that hands it over", text), text


@pytest.mark.parametrize(
    "command",
    [["false"], ["true"], ["sh", "-c", "kill -9 $$"]],
    ids=["failed", "silent", "killed"],
)
def test_a_broken_lean_run_proves_nothing(monkeypatch, command):
    """The absence of errors is a proof only if Lean read the whole module."""
    op = RefilledRing(())
    trace_model(op)
    certify._lake()
    run = certify._run
    monkeypatch.setattr(certify, "_run", lambda _, source="": run(command, source))
    with pytest.raises(certify.CertificateError, match="Lean stopped"):
        certify.check_kernel(op)


def test_an_untraced_kernel_has_no_certificate():
    with pytest.raises(certify.CertificateError, match="not traced"):
        certify.certify(RefilledRing(None))


def test_contract_axioms():
    controls, coupled = (
        re.findall(r"^theorem (\w+)", (certify.PACKAGE / f"Warpdrive/Cert/{f}.lean").read_text(), re.MULTILINE)
        for f in ("Controls", "ComposeControls")
    )
    assert {"async_relay", "elected_lane", "mma_reuse", "wait_st", "contract_discriminates"} <= set(controls)
    assert {"wraps", "laps_with_accesses", "miscounted", "unheard"} <= set(coupled)
    composed = ("reach_cert", "every_take_granted", "coupled_race_free", "counted_programmed", "counted_arrivals")
    names = [
        *("certContract", "grant_of_words", "ring_grant", "ring_grant_single"),
        *(f"Controls.{c}" for c in controls),
        *(f"Compose.{c}" for c in composed),
        *(f"Compose.Controls.{c}" for c in coupled),
    ]
    source = "import Warpdrive.Cert.ComposeControls\n" + "\n".join(f"#print axioms Warpdrive.Cert.{n}" for n in names)
    messages = certify._lean(source)
    assert len(messages) == len(names), messages
    for msg in messages:
        found = re.search(r"depends on axioms: \[(.*)\]", msg["data"], re.DOTALL)
        assert found or "does not depend on any axioms" in msg["data"], msg["data"]
        used = {u.strip() for u in found[1].split(",")} if found else set()
        assert used <= {"propext", "Classical.choice", "Quot.sound"}, msg["data"]
