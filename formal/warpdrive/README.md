# Compositional race freedom for warpdrive

**Prove the protocol once; check how each kernel uses it.** A kernel should supply
its role bindings, control flow, and a conservative account of its actual memory
effects. It should not need a new proof that a correctly used ring can wrap safely.
This prototype proves that separation of responsibilities in Lean. **It does not
certify warpdrive, the emitted PTX, or a GPU execution.** It changes no kernel code.

## Run

With [elan](https://github.com/leanprover/elan) installed, from the repository root:

```sh
cd formal/warpdrive
lake build
```

The pin is Lean 4.19.0, using only its standard library. On the original aarch64
worktree an isolated release is available without changing the system toolchain:

```sh
cd formal/warpdrive
PATH="$PWD/../../agent_space/toolchains/lean-4.19.0-linux_aarch64/bin:$PATH" lake build
```

## What's proved

| Contract | Lean result | Still owed by the caller or backend |
| --- | --- | --- |
| One physical slot, any finite prefix of leases | [`Slot.raceFree`](Warpdrive/Protocol.lean): if each lease is read-only or has at most one accessor per physical cell, sound publication and return order every conflicting pair across leases. No final drain required for the last open lease. | Complete effect/participant coverage; every relevant access really falls between its bookends, including **asynchronous effects**, not merely issue sites. |
| Ring wrap | [`oneOutstanding`, `producerWaitExact`, `consumerWaitExact`](Warpdrive/Parity.lean): at most one FULL is outstanding per slot. For the two-stage advancing cursor, both local wait bits match the intended generation across any number of wraps. | Show the actual instructions refine those transitions and cursors, that waiter counts correspond to completed generations, and that the initial EMPTY credit is valid. A missing return gate breaks the argument. |
| Barrier accounting | [`fullReady`, `allArrived`](Warpdrive/Barrier.lean): with one matched transaction per FULL phase, zero pending arrivals **and** zero signed transaction bytes require both arming and completion, in either order. An EMPTY count backed by one ticket per participant cannot complete with a missing participant. | Establish matching, bounded counters, phase validity, and actual per-lane tickets. The hardware does not authenticate lane identity. |
| Storage and alias reuse | [`StageLayout.separate`](Warpdrive/Storage.lean) derives disjointness from physical extents/strides. [`compose`](Warpdrive/Protocol.lean) combines safe components with disjoint footprints **or** an ordered retirement before reuse of the same cells. | Justify physical footprints, root identity and bounds. For TMEM that includes lane/column mapping, outstanding accesses and allocation lifetime; none of those Blackwell-specific rules are proved here. |
| Kernel inheritance | [`Realizes.inheritSafety`](Warpdrive/Refinement.lean) transfers the result if extraction conservatively covers conflicting effects and the abstract order really protects their concrete endpoints. | Give this refinement for **every legal execution**, not one recorded schedule. The concrete endpoint relation is deliberately **not** assumed transitive across proxies. |

### Worked case: one producer, two stages, generic SMEM readers

[`TmaToy.payloadSafe`](Warpdrive/TmaToy.lean) models the payload in the existing
single-CTA TMA fixture. A fill touches 8,192 bytes; the consumer reads the first
and last BF16. The proof derives disjointness between the two stages and shows
that each producer lease has one fill and each consumer lease is read-only. It
then applies the shared primitive result for **any tile count**, conditional on
matching handoffs. There is no per-kernel schedule enumeration.

Two fresh compiles produced [the same PTX 9.4 witness](Witness.md). It contains
both FULL publication and EMPTY return; the consumer's proxy fence is on the
return path before refill. Compiling with an empty release-fence override removed
**only that instruction**. Warpdrive still verified the TMA byte count but said
the fence was unverified: the actual reader was missing from the annotations.
We have not proved that either handoff implements the
Lean order. The [PTX analysis](PTX.md) spells out the missing instruction rules,
including exact-phase observation and transaction completion. The
[warpdrive/CUTracer integration study](Integration.md) maps the next obligations
to the implementation.

The [negative controls](Warpdrive/Litmus.lean) distinguish missing FULL, missing
EMPTY, and intact control synchronization without the required endpoint proxy
protection. These are checked countermodels to *abstract* claims, not executions
of faulty hardware or evidence that a missing fence always changes a read's value.

## Admission rule for a kernel

1. Export the managed protocol with physical storage and effect footprints by role,
   lane, slot and generation. Unknown pointers, raw async operations and unmodeled
   branches must yield **not certified**, not an empty effect set. A role is not
   one atomic participant just because it has one name.
2. Check the kernel-specific obligations: effects stay within leases, writers
   within a lease do not collide, all aliases refer to the correct physical cells,
   and every conflicting pair lies within the composed domains. Read-only sharing
   is legal. Reuse after release requires actual completion by every prior user.
3. Prove the managed primitive's lowering in one supported PTX fragment and reuse
   that theorem for admitted instantiations. Pin target, PTX version and supported
   qualifiers; reject unsupported lowerings. CUTracer can disprove an assumed
   correspondence or expose a missing case, not prove it for all executions.

**Next acceptance test:** for the captured PTX, justify the first
FULL publication and subsequent EMPTY return to the *same* physical slot under
PTX 9.4, including write→read, read→refill and write→refill. Keep the control barriers
but remove the reader's proxy fence: certification must fail for read→refill. Do not
extend the verdict to UMMA/TMEM until its distinct completion, handoff and teardown
rules have their own proofs. Numerical correctness, liveness, address bounds and
global-memory races are separate properties.
