"""Check PersistentGemm's collected AB return plan, without compiling or launching a kernel.

    python -m formal.warpdrive.experiments.gemm_plan --m 4 --n 2 --pair --emit-lean GemmPlan.lean

The exported theorem concerns a counted ring model; it does not verify the PTX of a launch.
"""

import argparse
from pathlib import Path
from subprocess import TimeoutExpired

from attn_gym.warpdrive import Cluster, Tma, Umma
from attn_gym.warpdrive.cluster import Scope
from attn_gym.warpdrive.examples.persistent_gemm import PersistentGemm
from formal.warpdrive.experiments.lean_certificate import check_module, module_name

DEPENDENCY = "Warpdrive.GemmRetirement"


def declaration(op: PersistentGemm, scope: Scope, namespace: str) -> str:
    """Normalize the collected managed AB endpoints, target tables and per-slot counts."""
    ab, cluster = op.ab, op.cluster
    if ab.cluster != cluster:
        raise ValueError("AB endpoint cluster must match the launch cluster")
    if ab.fixed or ab.owned_epochs or ab.named or ab.external is not None:
        raise ValueError(
            "requires a managed advancing JOIN ring, not a fixed or externally driven end"
        )
    ((load, load_slot),) = ab.producers
    ((mma, mma_slot),) = ab.consumers
    leaders = cluster.ctas(mma.cta)
    if not (
        isinstance(ab.producer, Tma)
        and ab.consumer is Umma
        and ab.override is None
        and load_slot is None
        and mma_slot is None
        and cluster.ctas(load.cta) == cluster.ctas("all")
        and leaders == cluster.ctas("leader")
    ):
        raise ValueError("requires the default all-producer, leader-MMA AB endpoints")
    if scope.empty_targets.keys() != set(leaders):
        raise ValueError("EMPTY target keys must be exactly the MMA leader ranks")
    masks = scope.empty_mask
    if isinstance(masks, dict):
        if masks.keys() != set(leaders):
            raise ValueError("EMPTY mask keys must be exactly the MMA leader ranks")
        masks = [masks[r] for r in leaders]
    else:
        masks = [masks] * len(leaders)
    ranks = range(cluster.size)
    # _End._arrive consults the target list when choosing a local vs multicast commit.
    # A correct mask sitting unused in the table does not certify that host dispatch.
    for leader, mask in zip(leaders, masks):
        targets = scope.empty_targets[leader]
        if targets != tuple(r for r in ranks if mask & (1 << r)):
            raise ValueError(f"EMPTY targets disagree with mask for leader {leader}")
    if scope.empty_counts.keys() != set(ranks):
        raise ValueError("EMPTY counts missing or adding a producer CTA")
    plan, _ = op._barrier_plan()
    (offset,) = (base for name, base, _ in plan if name == ab.name)
    runs = op._barrier_init_runs(plan)
    counts = [[] for _ in ranks]
    for word in range(offset + ab.n, offset + 2 * ab.n):
        (arrivals,) = (values for start, length, values in runs if start <= word < start + length)
        for r in ranks:
            counts[r].append(arrivals[r])
    if any(counts[r] != scope.empty_counts[r] for r in ranks):
        raise ValueError("host init runs disagree with the declared AB EMPTY counts")
    return f"""namespace {namespace}
open Warpdrive ClusterTargets GemmRetirement

def grid : Grid := ⟨{str(cluster.pair).lower()}, {cluster.m // cluster.pair_size}, {cluster.n}⟩
def stages : Nat := {ab.n}
def host : Plan := ⟨{masks}, {counts}, {str(scope.tail).lower()}⟩

theorem agrees : host = expected grid stages := by decide
abbrev retired := @returnedForCopy grid stages ⟨by decide⟩ host agrees
end {namespace}
"""


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--m", type=int, required=True, help="cluster M extent in CTAs")
    parser.add_argument("--n", type=int, required=True, help="cluster N extent in CTAs")
    parser.add_argument("--pair", action="store_true", help="consecutive CTAs form MMA pairs")
    parser.add_argument("--emit-lean", type=Path, help="create a new importable Lean module")
    args = parser.parse_args()
    try:
        cluster = Cluster(args.m, args.n, pair=args.pair)
        op = PersistentGemm(cluster=cluster)
        op.describe()  # collect roles and derive effective channel scopes, no kernel launch
        namespace = module_name(args.emit_lean, "GemmPlan")
        source = declaration(op, op.ab.scope, namespace)
        check_module(f"import {DEPENDENCY}\n\n{source}", (DEPENDENCY,), args.emit_lean)
    except (ValueError, OSError, TimeoutExpired) as exc:
        parser.exit(2, f"NOT CERTIFIED: {exc}\n")
    print(f"AB return plan checked: {cluster.size} CTAs, {op.ab.n} stages")
    print(f"EMPTY mask(s): {op.ab.scope.empty_mask}; tail: {op.ab.scope.tail}")
    print("Host plan and conditional model theorem only; no device execution or PTX binding.")


if __name__ == "__main__":
    main()
