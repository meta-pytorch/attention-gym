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

import test_wd_sync as delta_rule
from test_warpdrive_fences import RefilledRing, StoresForAsyncReader, StoresOverAccumulator
from test_warpdrive_fences import trace as trace_model

from attn_gym import warpdrive as wd
from attn_gym.warpdrive import Threads, Umma, certify, fences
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
    "gemm": ("ab", "acc", ""),
    "pgemm_clc_pair": ("ab acc work_ring work_clc", "work_cluster", ""),
    "fa4_fwd": ("q kv s p_last stats epi", "", ""),
    "fa4_fwd_clc_pair": ("q kv s p_last stats epi work_ring work_clc", "work_cluster", ""),
    "fa4_bwd": ("k v q do lse dpsum s dp ds dq dkv", "", ""),
    "fa4_bwd_2cta": ("k kt v q qt do lse dpsum s dp dq dkv", "", "ds"),
    "sparse_mla": ("q qv bitmask s p_ready o stats final_stats work_ring work_clc", "work_cluster", "k v"),
    "gdn_bprop": ("sched k a tinv dm u z dv", "q v do dq dk", "gate beta state"),
    "gdn_bprop_summary": ("q k dout tinv gate a_acc do_prime a_tile trip dstate dstate_in", "", ""),
    "gdn_prefill": ("ticket gate tinv a cg0", "v beta o", "kq state cg1 qs qs_scaled state_in slot0 slot1"),
    "gdn_recompute": ("k tinv v sched gate ckpt", "", ""),
    "gdn_summary": ("k tinv v gate trip_m trip_h", "", ""),
    "gdn_tinv": ("k acc gate tile", "", ""),
    "kda_bprop": (
        "raw state decay qk_raw state_in tinv a da dm da_diag dqk dstate dk sched",
        "dq dgate",
        "do beta dv",
    ),
    "kda_bprop_summary": ("raw dout beta dscale kk qk tinv a trip", "", ""),
    "kda_prefill": (
        "next_work_item output_tiles",
        "decay_keys q_decay_k_restore chunk_inverse causal_scores output_accum",
        "input_tiles gate_prefix beta_weights",
    ),
    "kda_prep_prefill": ("raw sched o_smem", "rec o_acc", ""),
    "kda_recompute": ("sched", "kk restore tinv", "raw exchange beta ckpt"),
    "kda_summary": ("sched", "kk kr tinv", "raw exchange beta"),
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
    for r, role in enumerate(view.roles):
        held = dict.fromkeys(SIDES, 0)
        for i, op in enumerate(role.ops):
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
                yield kind, r, i, ".skip", owes([*role.ops[:i], *role.ops[i + 1 :]], everything)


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
        for k, (what, role, i, _, refused) in enumerate(edits):
            killed[what if refused else f"redundant {what}"] += 1
            if (k in alive) == refused:
                wrong.append(f"{view.name}: {what} of {view.roles[role].name} at {view.roles[role].ops[i].site}")
    record_property("mutants", dict(killed))
    assert killed["wait"] and killed["return"] and killed["access after return"]
    assert not wrong, wrong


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


def test_an_untraced_kernel_has_no_certificate():
    with pytest.raises(certify.CertificateError, match="not traced"):
        certify.certify(RefilledRing(None))


def test_contract_axioms():
    names = ["certContract", "grant_of_words", "ring_grant", "Controls.held_twice", "Controls.dropped_proxy_fence"]
    names += ["Controls.dropped_load_wait", "Controls.narrow_scope", "Controls.contract_discriminates"]
    source = "import Warpdrive.Cert.Controls\n" + "\n".join(f"#print axioms Warpdrive.Cert.{n}" for n in names)
    messages = certify._lean(source)
    assert len(messages) == len(names), messages
    for msg in messages:
        used = set(re.search(r"\[(.*)\]", msg["data"], re.DOTALL)[1].split(", "))
        assert {u.strip() for u in used} <= {"propext", "Classical.choice", "Quot.sound"}, msg["data"]
