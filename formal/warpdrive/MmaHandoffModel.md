# What the MMA handoff machine assumes and proves

**For every reached state of a checked TMA(A+B) → UMMA ring, an old micro-op's operand reads
are over before a later copy can overwrite the same stage slab.**
[`MmaHandoff.lean`](Warpdrive/MmaHandoff.lean) proves this for any ring depth, any number
of loop trips, any number of MMA issues and copies per trip and every interleaving of its
events. The question and the production evidence are in [MmaHandoff.md](MmaHandoff.md); the ISA
reading is in [MmaIsa.md](MmaIsa.md). This is an ordering result for a physical-event model,
not a PTX causality certificate, a progress proof or a run of a GPU.

## Events

Two program counters advance independently: the load warp and the MMA warp. Every
asynchronous effect is its own event, so issue order alone decides nothing.

| Event | Enabled when | Effect |
| --- | --- | --- |
| `producer` | at its wait: the EMPTY phase bit differs from the operand | true wait, `arrive.expect_tx`, one copy issue, or the loop back-edge |
| `consumer` | at its wait: the FULL phase bit differs from the operand | true wait, one MMA issue or the commit, or the back-edge |
| `write m c` | copy issued | payload effect of that copy |
| `land m c` | copy issued; **lands**: its payload effect happened | `complete_tx`: subtract its bytes |
| `read n q x` | micro-op issued | last shared-memory read of operand `x` |
| `finish n q` | micro-op issued; **reads**: both operand reads happened | completion of the micro-op |
| `arrive n` | commit issued; **tracks**: every tracked micro-op finished | one arrival on the commit's barrier |
| `flip b` | zero pending arrivals and zero bytes | next phase, count restored |

A false wait is a stutter and is not shown. `Program.tracked n` is computed: the issues
of trips `≤ n` that precede trip `n`'s commit chronologically and carry its issuer. Nothing
states that a commit covers its trip's last MMA.

## Laws

The three bold laws are switches of `Laws`. Each theorem names the ones it uses, and
`Control.lawsNeeded` shows the checked program violating the conclusion when one is off.

| Law | Source | Status |
| --- | --- | --- |
| **tracks** | PTX 9.4 §9.7.18.12.1: the commit tracks "all prior asynchronous tcgen05 operations … initiated by the executing thread" and signals on their completion | instruction text |
| **reads** | §9.7.18.6.5 takes MMA shared-memory reads out of the pipelining rules and gives no end point | **assumed**: a read is over when its own micro-op completes |
| **lands** | §8.9.1.1: complete-tx "is ordered only with respect to the memory operations performed by the same asynchronous instruction" | read as: after that copy's payload effect |
| effect after issue | §8.9.1.1 for a copy; taken as given for an MMA read | built into the guards |
| true wait | §9.7.15.16: parity names the current or the preceding phase | built in; see below |

## What is derived

`Sound.returned` takes a reached state in which a copy of load trip `k` may write and an MMA
trip `n < k` of the same stage. The copy was issued, so trip `k` passed its EMPTY wait. The
one-lap window pins the phase that wait saw to exactly `k`'s lap, so every earlier release of
that stage completed. A release needs the single counted arrival, which is the arrive-on of
that lap's commit. The commit tracks micro-op `q` because the checked trip issues it earlier on
the same thread. Completion then gives both reads. `Sound.readPrecedesOverwrite` restates
this on logs: the read event is an earlier entry than the write event.

`Sound.published` is the other direction: an enabled operand read implies the same-stage
copies of trips `≤ n` wrote and landed. The FULL phase of each load trip carries a
[`FullTransactions.Phase`](Warpdrive/FullTransactions.lean) inventory, and `ready_iff` turns
"armed, zero bytes" into "every copy issued and landed".

The window is the existing [`Fanout.Window`](Warpdrive/Fanout.lean) of each stage's projection
(`Sound.window`), with the EMPTY count equal to `JoinCounter.pending` of one ticket
(`Sound.register`). Stage and lap of a trip come from `JoinRing.Cursor`. The projection
instantiates Fanout's issue and write counters by the arm; payload bytes are not in it.

## Manifest and check

`Manifest d` lists physical words and bytes per trip. `check` walks both warps with the ring
cursor and requires, per trip, the matching barrier words and parities, the armed bytes equal
to the copies' sizes, A and B copied once to the slab start, exactly one commit that is last
and issued by the thread of every MMA, and descriptor starts inside the stage's slabs. It also
requires counts of one, 8-byte aligned words and pairwise disjoint A, B, FULL and EMPTY
regions. `of_check` gives `Certified`, whose byte-level theorems are
`readBeforeRefill`, `readPrecedesOverwrite` and `fillBeforeRead`.

| Control | Change | Reached |
| --- | --- | --- |
| `wraps` | none | refill enabled, both reads of the last micro-op over |
| `earlyCommit` | commit before the last issue | EMPTY phase 1, refill enabled, last micro-op unread |
| `wrongIssuer` | last issue by another thread | refill enabled, last micro-op unread |
| `wrongParity` | refill waits with the stale parity | refill enabled, no commit signalled |
| `aliased` | slab A over the EMPTY word | refused by `check` |

The three protocol mutants fail `check` and run in the same machine with every law on.

## Not covered

- **Footprints.** A read is taken to stay in the slab its descriptor starts in, and a copy
  to write exactly its slab. [`MmaBytes.inFill`](Warpdrive/MmaBytes.lean) and the host
  tensor map carry those.
- **Extraction.** That the manifest is what the PTX executes, including one thread per
  full-mask election and uniform retry of each wait.
- **First EMPTY wait.** Parity 1 on a fresh phase-0 barrier passes by bit test. PTX does not
  document that window ([Bootstrap.md](Bootstrap.md)).
- **Trips.** A manifest covers a launch with exactly its listed trips. `Sound` itself is
  stated for programs of any length.
- Clusters, multicast, the accumulator ring, barrier initialization, values and liveness.
