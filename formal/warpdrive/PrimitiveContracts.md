# Who still owns this GEMM stage?

In `PersistentGemm(cluster=Cluster(4, 2, pair=True))`, producer CTA 1 loads pieces of A and B. **Whose permission does it need before it can retire those stages?** Not just “three arrivals”: the MMA leaders at hardware ranks **0, 2, and 4**. Leader 6 is not a substitute for leader 2.

```text
                  same N: share B
                  ──────────────►
              ranks 0,1    ranks 2,3
 same M:          │
 share A          ▼
              ranks 4,5    ranks 6,7
```

Rank 1's B copy reaches rank 3, which belongs to leader 2's group. Its A copy reaches rank 5, in leader 4's group. Its own pair also consumes the stage. The [real kernel](../../attn_gym/warpdrive/examples/persistent_gemm.py) declares this with `Ring(..., Tma(..., multicast=...), Umma)`, rather than specifying the return masks by hand.

## What the primitive now buys you

1. **Which readers?** [`ClusterTargets.emptyMask_bit`](Warpdrive/ClusterTargets.lean) derives the exact producer recipients for a group's return from the CTAs the A and B copies reach. The [host checker](experiments/gemm_plan.py) takes the roles, effective EMPTY masks, target lists, per-rank/per-stage counts, and tail flag from the collected production configuration. It compares the plan with the Lean specification. All 16 supported power-of-two cluster geometries, including a single CTA, are exercised in the [regression](../../test/warpdrive/test_formal_gemm_plan.py).
2. **When has everyone returned?** [`CountRing.Run.project`](Warpdrive/CountRing.lean) starts with a pending count, not a guard saying “all readers finished.” One genuine return per bound group per generation makes zero imply all the tickets were paid. This is where attributing the *right MMA completion* to each ticket matters.
3. **Did the tail wait on the last use of every stage?** [`RingTail.drains`](Warpdrive/RingTail.lean) starts with the producer cursor returned by the body. The tail clones that cursor, walks exactly one lap, and tests each stage's own EMPTY phase. Readers may still be running between polls. If the producer does not take more stages and the sweep returns, every joined reader has returned every generation taken on every stage. It does **not** say that the sweep will terminate. `advanceExact` and `advanceBit` also show why `advance_state(st,k)` must count *all* wraps when batching cursor steps; assume representable Int32 arithmetic.
   The [six-stage counted replay](Warpdrive/GemmRetirementReplay.lean) reaches a partial final lap: after seven fills, five tail polls can return but stage 0 still has count one. Group 1 (leader 2) reads, returns its last ticket, and only then does the sweep finish. This instantiates the same theorem below; it is not a GPU trace.
4. **What can a client import?** [`GemmRetirement.returnedForCopy`](Warpdrive/GemmRetirement.lean) combines all three. Pick a producer, an actual destination **in the modeled operand copy**, and the MMA group owning that destination. A checked plan plus a legal counted body and returning sweep give `returned[that group] = generations taken`, at any chosen stage. Each producer CTA has its own modeled history. Checking the host manifest does **not** provide that dynamic history or bind the modeled tickets to device effects.

### Two mistakes these proofs distinguish

- **Right count, wrong readers.** Exchange the mask table entries for leaders 2 and 6. All eight CTAs still expect and receive three modeled arrivals per stage, but producer 1 gets 6 instead of 2. The [mask control](ClusterTargets.md) and host regression reject the substitution; the count alone cannot. Leaving the correct masks in the table but making all targets local also fails the host check: the host dispatch consults the targets to decide whether to emit multicast at all.
- **Right readers, wrong generation.** Stop a two-stage ring after three fills. Stage 1 is free. Stage 0 is still held by its reader on its second use. Both EMPTY bits currently equal 1; the correct returned cursor asks for operands **0 then 1**. Keeping the first operand for both checks would let the tail exit early. In the [Lean control](Warpdrive/RingTail.lean) the real sweep waits; the reader can do its final load and return *between* the two polls. No counterexample here is a claim that production Warpdrive has the injected bug.

For a source-to-instruction spot check, compile the repository's `_TmaToy` with `mode="tail"`, not `wait="reuse"` (which rejects `tail`). In the unmodified sm_100a capture SHA-256 `b6a3d63f83ecbb369ed63668940979c6f2e359d8ee6d8c1804eb26c872604af5`, L121 waits with the returned phase `%r52`; L127–129 flip it when the starting index is 1, and L138 uses the resulting `%r31` at the other EMPTY address. This is a separate two-stage check, **not** refinement of the six-stage clustered binary. The original `@P1 bra.uni` retry and first-use phase obligations remain. On a never-filled slot an unconditional tail can ask for operand 1 at initial phase 0: `usedOperandValid` applies only to **used** slots. See [Bootstrap](Bootstrap.md).

## Run it without writing Lean

From the repo root, using the checkout's `.venv` and the pinned Lean on `PATH`:

```sh
(cd formal/warpdrive && lake build)
out=$(mktemp -d)
.venv/bin/python -m formal.warpdrive.experiments.gemm_plan --m 4 --n 2 --pair --emit-lean "$out/ABPlan.lean"
```

This runs `PersistentGemm.describe()` to collect its **host** plan and Lean to check `ABPlan.agrees`. The six-stage plan has masks `0x3f, 0xcf, 0xf3, 0xfc`, count 3 at every slot/CTA, and `tail=True`. No algorithm-specific theorem or GPU is needed. Omit `--emit-lean` for a verdict only. A single-CTA plan has `tail=False`: its equality check does not claim an exit sweep runs.

If writing more Lean, import the generated module without changing it. The library gives you `ABPlan.retired`; you supply the copy, matching destination/group and execution hypotheses for your use. For example, inspect exactly what you inherit:

```sh
(cd formal/warpdrive && lake env lean -R "$out" -o "$out/ABPlan.olean" "$out/ABPlan.lean" && \
 LEAN_PATH="$out${LEAN_PATH:+:$LEAN_PATH}" lake env lean --stdin <<'LEAN'
import ABPlan
#check ABPlan.retired
#print axioms ABPlan.retired
LEAN
)
```

**What remains unproved about this kernel?** That the emitted TMA and multicast operands match the declared copies for each instruction and that each leader's commit covers the last SMEM read of the matching MMA/phase; that the waits return in the specified PTX phase window and scope; and that no other remote operation touches a CTA after it exits. Thus this checker does **not** pronounce the clustered GEMM race-free, deadlock-free, or numerically correct. For narrower handoffs with evidence from emitted instructions, see the [single-CTA MMA reader](MmaHandoff.md) or the [two-stage thread reader](Extend.md). For other primitives, use the [API map](Primitives.md).
