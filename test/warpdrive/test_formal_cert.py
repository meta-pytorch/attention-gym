"""Channel certificates of the shipped kernels: coverage, premises, and refusal of every mutation.

CPU only. Each kernel is traced as it compiles; the emitter and Lean then run as they do for users.
"""

import importlib
import json
import re
import shutil
import warnings
from collections import Counter

import pytest

pytest.importorskip("cutlass.cute")

import cutlass
import test_wd_sync as delta_rule
from cutlass import cute
from test_warpdrive_fences import Model, OtherChannelFence, RefilledRing, StoresForAsyncReader, StoresOverAccumulator
from test_warpdrive_fences import trace as trace_model

from attn_gym import warpdrive as wd
from attn_gym.warpdrive import (
    Consumer,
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

# Proved, conditional and uncovered channels. A channel that moves left is progress; one that moves
# right, or a refusal, means a kernel or the emitter changed what the trace shows.
CHANNELS = {
    "gemm": ("", "ab acc", ""),
    "pgemm_clc_pair": ("acc work_ring work_clc", "ab work_cluster", ""),
    "fa4_fwd": ("q kv s p_last epi", "stats", ""),
    "fa4_fwd_clc_pair": ("q kv s p_last epi work_ring work_clc", "stats work_cluster", ""),
    "fa4_bwd": ("k v q do lse dpsum s dp ds dq dkv", "", ""),
    "fa4_bwd_2cta": ("k kt v q qt do lse dpsum s dp dq dkv", "", "ds"),
    "sparse_mla": ("q qv bitmask p_ready o final_stats work_ring work_clc", "s stats work_cluster", "k v"),
    "gdn_bprop": ("k a tinv dm u z", "sched q v do dq dk dv", "gate beta state"),
    "gdn_bprop_summary": ("q k dout tinv a_acc do_prime a_tile trip dstate dstate_in", "gate", ""),
    "gdn_prefill": ("tinv a", "ticket v gate beta cg0 o", "kq state cg1 qs qs_scaled state_in slot0 slot1"),
    "gdn_recompute": ("k tinv v ckpt", "sched gate", ""),
    "gdn_summary": ("k tinv v trip_m trip_h", "gate", ""),
    "gdn_tinv": ("k tile", "acc gate", ""),
    "kda_bprop": ("raw state decay tinv a da dm dqk dstate", "qk_raw state_in da_diag dq dk dgate sched", "do beta dv"),
    "kda_bprop_summary": ("raw dout beta kk qk tinv a trip", "dscale", ""),
    "kda_prefill": (
        "",
        "next_work_item decay_keys q_decay_k_restore chunk_inverse causal_scores output_tiles output_accum",
        "input_tiles gate_prefix beta_weights",
    ),
    "kda_prep_prefill": ("raw", "rec sched o_smem o_acc", ""),
    "kda_recompute": ("", "sched kk restore tinv", "raw exchange beta ckpt"),
    "kda_summary": ("", "sched kk kr tinv", "raw exchange beta"),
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
    """Each view's mutants, and the positions of those the checker still accepts."""
    edits = [list(mutants(v)) for v in views]
    data = "\n".join(v.lean() for v in views)
    evals = "\n".join(
        f"#eval {v.name}.view.survivors [{', '.join(f'({r}, {i}, {new})' for _, r, i, new, _ in e)}]"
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
    found = tuple(" ".join(report.channels(s)) for s in ("proved", "conditional", "uncovered"))
    assert found == CHANNELS[name], report.describe()
    assert not report.channels("refused"), report.describe()
    for verdict in report.verdicts.values():
        assert (verdict.status == "proved") == (not verdict.detail), verdict

    messages = certify._lean(report.lean)
    assert not messages, messages

    views = [certify.assume_hand_fences(v) for v in cert.views]
    killed, wrong = Counter(), []
    for view, edits, alive in zip(views, *survivors(views), strict=True):
        for k, (what, r, i, _, refused) in enumerate(edits):
            killed[what if refused else f"redundant {what}"] += 1
            if (k in alive) == refused:
                wrong.append(f"{view.name}: {what} of {view.roles[r].name} at {view.roles[r].ops[i].site}")
    record_property("mutants", dict(killed))
    assert killed["wait"] and killed["return"] and killed["access after return"]
    assert not wrong, wrong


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


@pytest.mark.parametrize(
    "model, status, detail",
    [
        (lambda: RefilledRing(None), "proved", ""),
        (lambda: RefilledRing((), "hand_fenced"), "proved", ""),
        (lambda: RefilledRing((), "fenced_in_branch"), "proved", ""),
        (lambda: RefilledRing("smem_async", "span"), "proved", ""),
        (lambda: RefilledRing(()), "refused", "compute: consumer signal at .*still owing smem_async"),
        (lambda: RefilledRing((), "span"), "refused", "compute: consumer signal at .*still owing smem_async"),
        # A fence that some path skips is no fence.
        (lambda: RefilledRing((), "conditional_fence"), "refused", "still owing smem_async"),
        (lambda: RefilledRing((), "loop_fence"), "refused", "still owing smem_async"),
        # What the trace cannot show becomes a named premise.
        (lambda: RefilledRing((), "unannotated"), "conditional", "compute runs fence.proxy.async before"),
        (lambda: RefilledRing((), "opted_out"), "conditional", "compute runs fence.proxy.async before"),
        (lambda: RefilledRing((), "raw_release"), "conditional", "compute signals ring itself"),
        (lambda: StoresForAsyncReader(Umma, None), "proved", ""),
        (lambda: StoresForAsyncReader(Umma, ()), "refused", "write: producer signal at .*still owing smem_async"),
        (lambda: StoresForAsyncReader(Threads, "smem_async"), "conditional", "read runs a wait for its bulk stores"),
        (lambda: StoresOverAccumulator(("tmem_store", "tmem_load")), "proved", ""),
        # The softmax stores after it loads, so waiting for the store completes both.
        (lambda: StoresOverAccumulator("tmem_store"), "proved", ""),
        (lambda: StoresOverAccumulator("tmem_load"), "conditional", "softmax runs tcgen05.wait::st before"),
        # A proxy fence serves every channel, whichever one emitted it.
        (lambda: OtherChannelFence("after"), "proved", ""),
        # An unannotated reader might be a bulk store, which would owe the producer's proxy fence.
        (
            lambda: StoresForAsyncReader(Threads, None, annotation="raw"),
            "conditional",
            "read only loads from the stages",
        ),
        (
            lambda: SmemReader("bulk_branch"),
            "conditional",
            "read issues its bulk store at .* only on paths that commit",
        ),
        (lambda: SmemReader("read_in_span"), "proved", ""),
        (lambda: SmemReader("empty_span"), "conditional", "read only loads from the stages"),
        (lambda: SmemReader("read_before_span"), "refused", "read: consumer smem read by threads"),
        (lambda: SmemReader("fence_after_span"), "uncovered", "read goes on in the loop of its span after the last"),
        (lambda: SmemReader("peek_then_span"), "uncovered", "read peeks before the first wait of its span"),
        (lambda: TwoSpans(fence_first=True), "proved", ""),
        (lambda: TwoSpans(fence_first=False), "refused", "read: consumer signal at .*still owing smem_async"),
        (lambda: RetiredFill(()), "refused", "compute: consumer signal at .*still owing smem_async"),
        (lambda: SmemReader("raw", consumer=Umma), "conditional", "read passes the raw views it takes only to MMAs"),
        (lambda: SmemReader("skewed"), "uncovered", "stage 0 of X overlaps stage 1 of Y"),
        (lambda: SmemReader("read", producer=Umma), "uncovered", "store loads or stores .* one elected tcgen05.commit"),
        (lambda: TmemReader(accumulator()), "proved", ""),
        (lambda: TmemReader(accumulator(), late=True), "uncovered", "load touches TMEM P at .* without holding it"),
        (lambda: TmemReader(accumulator(depth=2)), "uncovered", "TMEM P has 1 slots for its 2 stages"),
        (lambda: TmemReader(accumulator(depth=2), slots=2), "conditional", "use the slot of TMEM P that belongs to"),
        (lambda: TmemReader(accumulator(Slots, 2)), "uncovered", "slots .* hand over the same TMEM columns"),
    ],
)
def test_models(model, status, detail):
    op = model()
    trace_model(op)
    verdict = certify.check_kernel(op).verdicts["ring"]
    assert verdict.status == status, verdict.describe()
    assert bool(detail) == bool(verdict.detail) and re.search(detail, "\n".join(verdict.detail)), verdict.describe()


def test_a_refusal_leaves_the_other_channels_alone():
    """The verdicts are per channel: breaking one changes no other verdict or theorem."""
    cert = certify.certify(traced("gemm"))
    ab = next(v for v in cert.views if v.channel == "ab")
    ab.roles[0].ops = [op for op in ab.roles[0].ops if op.kind != "take"]
    report = certify.check(cert)
    assert (report.channels("refused"), report.channels("conditional")) == (["ab"], ["acc"])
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
    assert "k: the TMA check cannot tell that its fills land" in text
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
    names = [
        "certContract",
        "grant_of_words",
        "ring_grant_single",
        "Controls.held_twice",
        "Controls.dropped_proxy_fence",
    ]
    names += ["Controls.dropped_load_wait", "Controls.narrow_scope", "Controls.contract_discriminates"]
    source = "import Warpdrive.Cert.Controls\n" + "\n".join(f"#print axioms Warpdrive.Cert.{n}" for n in names)
    messages = certify._lean(source)
    assert len(messages) == len(names), messages
    for msg in messages:
        used = set(re.search(r"\[(.*)\]", msg["data"], re.DOTALL)[1].split(", "))
        assert {u.strip() for u in used} <= {"propext", "Classical.choice", "Quot.sound"}, msg["data"]
