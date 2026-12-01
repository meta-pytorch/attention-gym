# What does `wait(j)` grant if the caller chooses slots out of order?

A successful `h = end.wait(j)` names the next publication **of slot `j` for this reader**, not the next publication of the channel. Until that reader releases `h`, other slots may be reused without changing its publication. A producer can likewise acquire an empty slot while still holding a different one. There is no `tile % depth` rule for `Slots`.

[The Lean module](Warpdrive/FixedSlots.lean) checks this for arbitrary finite interleavings of the managed, joined mbarrier protocol and `1 ≤ depth ≤ 31`. It composes one [Fanout stage](Warpdrive/Fanout.lean) per slot with one 32-bit phase mask per endpoint. It does **not** assume that the operand of a successful wait denotes the right absolute generation; it proves that from the bit update and the single-slot publication/return window.

| Theorem in `Warpdrive.FixedSlots` | What it establishes |
| --- | --- |
| `otherSlotUnchanged` | An action on `j` leaves the *entire* protocol state of `k ≠ j` unchanged. An end selecting `k` before or after captures the same index and phase, even though the word containing that phase may have changed. |
| `Run.consistent` | After every admitted prefix each slot satisfies `Fanout.Window`. An end's `k` bit is `(seed + g) % 2`, where `g` counts exactly this end's successful opens on `k`, regardless of other actions. Producer seed is 1; reader seed is 0. |
| `producerGrant`, `readerGrant` | On the producer's next successful `acquire(j)`, EMPTY has completed exactly `g` returns. On a reader's next successful `wait(j)`, FULL has completed `g + 1` publications and EMPTY exactly `g` returns. Here `g` is the respective end's prior open count for `j`; the returned handle records a bit, **not** an unbounded counter. |
| `readerHandleLease`, `heldExcludesRefill` | Start at a particular successful `wait(j)`. In any admitted continuation with no return **by this reader on this slot**, its saved `h.index` still has the same publication, a modeled read is enabled, and a modeled conflicting write is disabled. Other readers may return and other slots may wrap. |

## Source mapping and proper use

- [`WarpSpecialized._make_end`](../../attn_gym/warpdrive/kernel.py) initializes the producer word to `(1 << n) - 1` and the consumer word to zero. [`Slots`, `_End._current`, `_next`, `_take`](../../attn_gym/warpdrive/channels.py) require JOIN sharing, validate the supplied Python-integer slot (and optional binding), read `(state >> j) & 1`, and XOR `1 << j`. The wait uses the **old** bit and the barrier at `n + j` (EMPTY) or `j` (FULL). In Lean `Fin d` is an already-validated selector, `selected` reads the bit, and `advance` flips the bit on a successful open. Only returning calls are recorded: the model does not expose a separately advanced endpoint to another caller while the first wait blocks.
- `ProducerEnd.acquire` / `ConsumerEnd.wait` construct the `Handle` with the captured index and phase. `_Stage.view`, `Handle.data`, `commit` and `release` use **`self.index`**, not a new selection from an end. `Handle._close` and [`RoleTrace.closed` / `finish`](../../attn_gym/warpdrive/protocol.py) check the side, lifetime and region at trace time. Lean assumes proper use: access the selected stage under the live handle, close the same handle once, and do not use a saved view after release. It does not prove that Python aliases, mutable fields, raw tensor accesses or the trace checker enforce this for arbitrary code.
- [`fa4_fwd.py`](../../attn_gym/warpdrive/examples/fa4_fwd.py) saves `qh.append(q.wait(j))` for each selected slot, uses `qh[j].view(...)` across the KV loop, then releases each saved handle. [`fa4_bwd.py`](../../attn_gym/warpdrive/examples/fa4_bwd.py) takes `dkv.acquire(0)` and `dkv.acquire(1)` for dV and dK and commits those saved handles separately. These are examples of the selection and lifetime discipline, **not** certificates for those kernels' arithmetic, TMEM uses, hardware tickets or fences.

## A control that separates fixed slots from a shared phase bit

`noncyclicControl` checks an admitted prefix with two slots and one reader. The producer takes slot 0 and leaves it unpublished; it takes slot 1, publishes, and the reader consumes and returns slot 1. The producer can now take slot 1 **again** (`0, 1, 1`), while a reader still cannot take slot 0.

`globalPhaseFalseGrant` tests a mutant at that same return. Keep slot 0's own FULL barrier and the reader's no-outstanding-handle check, but flip **one reader bit for every wait, regardless of slot**. After the single wait on slot 1 the mutant tests FULL[0] phase 0 against bit 1 and grants slot 0, even though FULL[0] has never published. The actual selected bit is still 0 and refuses the grant. As a mutation check, replacing only the reader XOR mask `2^j` with `2^d - 1` in the model still admits the sample prefix, but Lean's `decide` now rejects the controls' claim that slot 0 cannot be read. This tests routing of a successful handoff; [probe-token freshness](Warpdrive/ProbeToken.lean) is a different question.

## Boundary of the proof

The local [Fanout model](Warpdrive/Fanout.lean) has one serialized producer, a nonempty joined reader set, a representative cell's issued/write/publish steps, one return per reader, and an EMPTY completion only after all those returns. These are obligations on the adapter: match the participants for each slot, signals and transaction completions to the actions, count only completed uses, and select that handle's barrier and payload bytes. A TMA producer's Python `commit()` is not itself the FULL completion. The proof does not derive binding, counts, addresses, disjoint physical storage, or proxy/scope ordering. The memory-level [`Slot.raceFree`](Warpdrive/Protocol.lean) theorem still needs actual effects, leases and ordering edges. Protocol-state isolation does not justify overlapping payloads.

The comparison in `ready` abstracts a successful mbarrier parity wait. In particular a virgin EMPTY at phase 0 passes the producer's initial operand 1 **in the model**. Ordinary `Slots` issues that wait; this proof does not resolve the [first-use ISA assumption](Bootstrap.md). No PTX extraction, whole-kernel conformance, fair scheduling, progress, named barriers, probes, raw state, external signals, spans, retirement or tail draining is established here.

Build only this module with the checkout's pinned Lean toolchain on `PATH`:

```sh
(cd formal/warpdrive && lake build Warpdrive.FixedSlots)
```
