"""Host → Lean AB return plans; no device launch or injected broken runtime code."""

import itertools
import shutil
from dataclasses import replace

import pytest

pytest.importorskip("cutlass.cute")

from attn_gym.warpdrive import Cluster, Slots
from attn_gym.warpdrive.examples.persistent_gemm import PersistentGemm
from formal.warpdrive.experiments.gemm_plan import DEPENDENCY, declaration
from formal.warpdrive.experiments.lean_certificate import PACKAGE, check_module

pytestmark = pytest.mark.skipif(
    not shutil.which("lake")
    or not (PACKAGE / ".lake/build/lib/lean/Warpdrive/GemmRetirement.olean").is_file(),
    reason="requires pinned Lake and a built Warpdrive",
)


def test_persistent_gemm_return_plans():
    modules = [f"import {DEPENDENCY}"]
    for pair, groups_m, n in itertools.product((False, True), (1, 2, 4, 8), (1, 2, 4, 8)):
        m = groups_m * (2 if pair else 1)
        if m * n > 8:
            continue
        cluster = Cluster(m, n, pair=pair)
        op = PersistentGemm(cluster=cluster)
        op.describe()
        modules.append(declaration(op, op.ab.scope, f"G{m}x{n}p{int(pair)}"))
    check_module("\n".join(modules), (DEPENDENCY,), None)


def test_equal_counts_cannot_hide_wrong_remote_group():
    cluster = Cluster(4, 2, pair=True)
    op = PersistentGemm(cluster=cluster)
    op.describe()
    scope = op.ab.scope
    wrong = scope.empty_mask.copy()
    wrong[2], wrong[6] = wrong[6], wrong[2]
    # Every single rank still receives three group commits; rank 1 lost reader 2.
    assert all(sum((x >> rank) & 1 for x in wrong.values()) == 3 for rank in range(cluster.size))
    assert scope.empty_mask[2] & 2 and not wrong[2] & 2
    targets = scope.empty_targets.copy()
    targets[2], targets[6] = targets[6], targets[2]
    source = declaration(op, replace(scope, empty_mask=wrong, empty_targets=targets), "Wrong")
    with pytest.raises(ValueError, match="is false"):
        check_module(f"import {DEPENDENCY}\n{source}", (DEPENDENCY,), None)


def test_fixed_slot_tail_is_not_an_advancing_ring_tail():
    class FixedAB(PersistentGemm):
        def __init__(self):
            super().__init__(cluster=Cluster(4, 2, pair=True))
            ab = self.ab
            self.ab = Slots(ab.n, ab.producer, ab.consumer, buffer=ab.buffer)

    op = FixedAB()
    op.describe()
    with pytest.raises(ValueError, match="advancing JOIN ring"):
        declaration(op, op.ab.scope, "Fixed")


def test_local_only_dispatch_cannot_claim_an_unused_multicast_mask():
    op = PersistentGemm(cluster=Cluster(2, 2))
    op.describe()
    scope = op.ab.scope
    private = {r: (r,) for r in scope.empty_targets}
    with pytest.raises(ValueError, match="EMPTY targets disagree with mask"):
        declaration(op, replace(scope, empty_targets=private), "Unused")
