# Which CTAs must an MMA leader release?

In [`PersistentGemm`](../../attn_gym/warpdrive/examples/persistent_gemm.py), every CTA loads A and B into a stage of `ab`; one MMA leader per group consumes that stage. A leader's EMPTY commit must reach **every producer in its row or column of MMA groups**, including both CTAs of each pair. It must not reach a producer in a group that differs in both coordinates. This is a recipient property, not proof that a stage is safe to reuse.

## From the channel declaration to mask bits

- `PersistentGemm.load_partitions` uses `cluster.multicast("n")` for A and `"m"` for B. `load` issues the two copies with their respective masks. In [`Cluster.line`](../../attn_gym/warpdrive/cluster.py), the hardware rank is `v + V * (mi + M * ni)` with `V = pair_size` and `M = cluster.m // V`. Both copy lines keep `v`, the rank within the MMA group. A fixes `mi`; B fixes `ni`. A singleton line is a local copy with **no** multicast operand.
- `ab` is `Tma → Umma` with the load role placed everywhere and the MMA role on leaders. Every destination is written, at least by its own producer. In `derive_scope` / `_tma_targets`, each destination completes on its group's leader; the destinations completing there and the leader's signal unit are the **same group**. An EMPTY target is a producer whose writes intersect that group. FULL is different: each leader arms its own barrier, not every producer's barrier.
- `_masks` sums one `1 << rank` per selected CTA. On release, [`_End._arrive`](../../attn_gym/warpdrive/channels.py) selects the signaling rank's mask if necessary and passes it to the elected `tcgen05.commit`. The model uses a self bit even where a single-CTA instruction needs no mask operand.

[`ClusterTargets.emptyMask_bit`](Warpdrive/ClusterTargets.lean) proves the row-or-column rule for every bit, with out-of-range bits clear. The key step (`emptyTarget_iff`) constructs the intersection witness: take the CTA **in the consumer's group** with **the producer's `v`**. Its existence does not require the producer to be the same rank as the leader. `copyMask_bit` proves the separate line rule for each operand. Theorems use the number of MMA groups along M and N, not the number of physical CTAs along M and N.

## A wrong mask that passes a count check

For `Cluster(4, 2, pair=True)` the numbers below are **hardware CTA ranks**, grouped into MMA pairs; their leaders are 0, 2, 4, 6:

| | `mi=0` | `mi=1` |
|---|---|---|
| `ni=0` | 0, 1 | 2, 3 |
| `ni=1` | 4, 5 | 6, 7 |

`pairedCross` checks the four EMPTY masks in leader order: `0x3f`, `0xcf`, `0xf3`, `0xfc`. Each producer expects three distinct leader arrivals per slot. Swap the *mask-table entries* for leaders 2 and 6: every producer still gets three arrivals, but producer 1 now counts leader 6 (diagonal) instead of leader 2 (whose group reads its B). `balancedWrongReturn` checks all eight counts **and** the wrong identities. `wrongAxis` tests a different mistake: send rank 1's A along M instead of N and the copy still has two recipients, but delivers to 3 instead of 5. On the smaller `CtaPair()`, neither copy leaves its issuing CTA; the single leader must still return the stage to both (`ctaPair`).

## Evidence and limits

This is a hand model of the indicated host rules for unoverridden `PersistentGemm.ab`, not an extraction from Python or PTX. The source comparison used `PersistentGemm(cluster=c).describe()` at `33b2f132`: all 16 admitted power-of-two group geometries of size at most 8, with and without pairs, agree on the host copy lines, leader EMPTY masks, and per-producer EMPTY counts. The kernel-checked controls are in [the module](Warpdrive/ClusterTargets.lean); existing source-side examples are in [`test_warpdrive_cluster.py`](../../test/warpdrive/test_warpdrive_cluster.py). With the pinned Lean toolchain on `PATH`, check the proof with `(cd formal/warpdrive && lean -DwarningAsError=true Warpdrive/ClusterTargets.lean)`; no GPU is required.

**Not proved:** that the lowered TMA atom or device rank computation produces these bits; that the intended bytes land or the matching MMA has finished reading them at a particular wait; that remote arrivals publish ordinary stores; or that a peer remains live until all in-flight accesses and arrivals drain. Those need descriptor and stage/phase binding, memory-order rules and an exit/lifetime argument. In particular, `remote_scope` controls the ordering of *thread* arrivals, not recipient identity, and `scope.tail` requesting a producer drain is not proof of its completion. See the [memory-scope and exit contracts](../../docs/warpdrive/clusters.md). Other role placements, the internal scheduler, raw signals, and scope overrides are outside this model.
