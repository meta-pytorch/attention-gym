# TMEM allocation lifetime: retire before release

**Result.** In a small machine for one CTA with `.cta_group::1`, a run that passes warpdrive's
managed teardown checks never performs a TMEM access outside the allocation the operation
addressed: not after `tcgen05.dealloc`, and not into columns a later owner holds. Dropping any
one check except the before fence admits a schedule that does. The proof is [`TmemRetire.safe`](Warpdrive/TmemRetire.lean);
it is a statement about that machine and the reading of PTX 9.4 below, **not** a certificate
for a compiled kernel. Nothing here decodes PTX: the FA4 section says which facts were read
from the capture by hand and which are assumed.

```sh
cd formal/warpdrive
lake build Warpdrive.TmemRetire   # about 10 s; standard axioms only, no sorry
```

The default `lake build` also checks this module through [the portfolio](Portfolio.md).

## Machine

A trace is an interleaving of events. `step` returns `none` when an instruction blocks, a
check refuses the event, or the event is outside the model.

| Event | Instruction | Enabled when | Source |
| --- | --- | --- | --- |
| `alloc` | `tcgen05.alloc` by the next owner of the columns | nothing is allocated | `begin_roles`; each CTA relinquishes its permit, so the next owner is another CTA |
| `issue t k` | `tcgen05.ld`, `st`, `mma`, `cp` | an allocation is live | role bodies |
| `effect id` | the operation's TMEM access | the operation is outstanding; never blocked by a dealloc | |
| `wait t k` | `tcgen05.wait::ld`/`::st` | `t` has no outstanding operation of kind `k` | `_teardown_drain`, `tmem_load`/`tmem_store` fences |
| `commit t s` | `tcgen05.commit` to barrier phase `s` | `s` has no commit yet | `Umma` signals |
| `observe u s` | a true wait on `s` | every MMA and copy `t` issued before the commit is done | consumers' waits |
| `fence t` | `tcgen05.fence::before_thread_sync` | always | `thread_sync.py` |
| `arrive t` | arrival of `barrier.sync TMEM_TEARDOWN_BARRIER_ID, count` | always | `_tmem_teardown` |
| `pass` | the allocator's `barrier.sync` returns, then `after_thread_sync` | the allocator arrived and `count` arrivals were made | `_free_tmem` |
| `dealloc` | `tcgen05.dealloc` | an allocation is live | `_free_tmem` |

An `effect` whose allocation is not the live one sets `stale`. That covers an access after
the release and an access into a reallocation.

### What this reads into PTX 9.4

| | Rule in the machine | ISA text ([§9.7.18][tcgen]) | Gap |
| --- | --- | --- | --- |
| **L1** | A TMEM access must happen while its allocation is live; `dealloc` neither waits for nor cancels outstanding operations | "All of the Tensor Memory that was allocated … must be explicitly deallocated … before the kernel exits." For `.cta_group::2` only: "issuing warp and peer CTA warp must synchronize Tensor Memory accesses before attempting to collectively deallocate" | The ISA states no rule for a single CTA with operations outstanding. L1 is the conservative safety criterion, not quoted behaviour |
| **L2** | `wait t k` returns only when `t`'s own operations of that kind are done | "`tcgen05.wait::st` causes the executing thread to block until all prior `tcgen05.st` operations issued by the executing thread have completed" ([wait][wait]) | "Completed" is taken to include every TMEM access. The wait is `.sync.aligned`; the model's issuer is one thread ID |
| **L3** | A commit by `t` tracks `t`'s earlier `mma`/`cp`; its barrier phase can be observed only once they are done | "makes the mbarrier object … track the completion of all the prior asynchronous tcgen05 operations, as listed in mbarrier based completion mechanism, initiated by the executing thread" | Barrier arrival and the waiter's true wait are one event; a signal ID stands for one barrier phase with one commit. Phase arithmetic ([`TmaPhase`](Warpdrive/TmaPhase.lean) for TMA) is not redone |
| **L4** | Neither mechanism covers the other's operations | [§9.7.18.6.2.1][pipe]: commit pairs with `mma`/`cp`/`shift`, wait with `ld`/`st`; "a register dependency does not imply that a dependee instruction's memory accesses will be performed" | |
| **L5** | The named barrier completes after `count` arrivals, whoever makes them | named-barrier semantics | One teardown generation per allocation |
| **L6** | Instruction order within a thread is the trace order | §9.7.18.6.3: the two fences "compose with execution ordering instructions" and are code-motion fences | An interleaving cannot test this. The before fence is tracked (`Rules.fence`) but `safe` does not use it; the after fence is folded into `pass` |

The ISA also reads as if a before fence alone might order an MMA before a later
synchronization ("An asynchronous tcgen05 operation prior to a
`tcgen05.fence::before_thread_sync` is ordered before all subsequent tcgen05 and the execution
ordering operations"). The machine does **not** take that as completion: the canonical
cross-thread pattern (§9.7.18.6.4.4) says issuers "must explicitly wait for the instructions'
completion before synchronizing", and warpdrive's own rule is that MMAs and copies "complete
through their commits, which their consumers waited for"
([guarantees](../../docs/warpdrive/guarantees.md#thread-sync)).

## Checks and where they come from

`Rules` holds the conditions under which the checker accepts an event; `managed` sets all five.

| Check | Condition | Established by | Checked on a build by |
| --- | --- | --- | --- |
| `declared` | only a declared user that has not yet arrived issues TMEM operations or arrives | every TMEM user takes `tmem: Tmem` ([guarantees](../../docs/warpdrive/guarantees.md#aliases)); the rendezvous is the role's exit | nothing: raw TMEM use outside a `Tmem` role is silent |
| `drain` | a thread arrives with none of its own loads or stores unwaited | `_teardown_drain`, or an earlier unconditional wait when the role calls `skip_teardown_drain` | `ptx_check.check_tcgen05_sync(..., teardown_barrier=…)`, rule `drain` (per-path may-analysis) |
| `fence` | a before fence follows the thread's last issue | `tcgen05_before_thread_sync()` in `_tmem_teardown` | rule `before` |
| `matched` | at the dealloc, every MMA and copy was committed by its issuer and that signal was observed by a declared user before its own arrival | channel protocol: an `Umma` commit whose consumer is a TMEM role | `copy-drain`, for `tcgen05.cp` only and as a missing-handoff diagnostic. **No check exists for MMAs** |
| `gate` | the dealloc follows the allocator's rendezvous | `_free_tmem` is called after `_named_sync` | rule `after` sees the fence, not the order |

`matched` is the only check stated at the dealloc rather than on one thread's path. The observer
must still owe its arrival: then the completion precedes the dealloc in every schedule of
the same per-thread programs. An observation by a bystander proves completion only in the
schedule where it happens to come first (the `seen`/`overtaken` pair in the Lean file).

## Results

| Theorem | Statement |
| --- | --- |
| `safe` | `Rules.Checked` (all but `fence`) and `Config.Counted`: no admitted run sets `stale` |
| `quiescent` | whenever nothing is allocated, nothing is outstanding |
| `complete` | the rendezvous has completed only if every declared user arrived |
| `reclaim` | the dealloc of owner `g` is a [`Separation.reuse`](Warpdrive/Protocol.lean) cut: all accesses of `g` precede it and all accesses of a later owner follow it, whatever cells they touch |
| `owners` | by `compose`: two owners' effects are race free if each owner's are |
| `once`, `rendezvous`, `retire` | for an `Enrolled` configuration (below) |

`reclaim` and `owners` take the caller's `Memory` with points on the machine's logical clock (the
count of accesses and deallocations so far). Each owner's own conflicts stay with its lease
proof, [`TmemLease.slotSafe`](Warpdrive/TmemLease.lean); that proof uses a different point type
and no map between the two is constructed here.

### Two configuration predicates

- `Config.Counted`, `users.length ≤ count`, is all the safety theorems need. It is a weak
  invariant: an overcount is not unsafe, and a `users` list that repeats an ID still satisfies it.
- `Config.Enrolled` is the configuration warpdrive builds: distinct IDs, `count = users.length`
  (`_tmem_teardown` sums the thread counts of the `uses_tmem` roles), and the allocator among
  the users (`_tmem_allocator` picks a warp of a `uses_tmem` role). Distinct IDs are what make a
  ticket one thread: `once` shows an arrived thread has no ticket left, so it neither arrives
  twice nor issues again. The exact count and the allocator's membership are what let the
  teardown finish: `rendezvous` shows the allocator passes once the last user arrived.
  `retire` restates the safety results for this configuration.

Controls for the difference: `[0, 0]` with count 2 is `Counted` with an exact length, yet a single
arrival of thread 0 never completes the rendezvous, and the run that does complete has thread 0
issue a store between two arrivals. A count of 4 for three users is safe and never frees. An
allocator outside the users never joins. None of the three goes stale; each is wrong in a way
`safe` does not see. Distinct IDs also carry an assumption the machine cannot state: if two
physical threads shared an ID, one's `wait` would stand for the other's operations.

The allocator is one thread ID standing for its warp. `tcgen05.alloc`/`dealloc` are
`.sync.aligned` over 32 lanes; warp convergence is not modelled.

## Mutants

Each is a concrete schedule that goes stale with one check cleared and that `managed` refuses
(`Escapes`; the short count and the reallocation are stated directly), all on three users
plus a bystander.

| Mutant | Cleared | Schedule |
| --- | --- | --- |
| Wrong wait kind | `drain` | a store, then `wait::ld` |
| Wrong issuer | `drain` | the allocator waits after the rendezvous for another thread's load |
| Commit for a load | `drain` | a load, a commit and its observation |
| Dealloc early | `gate` | the allocator drains itself and frees without the rendezvous |
| Undeclared user | `declared` | a bystander issues a load and never joins |
| Stolen ticket | `declared` | a bystander's arrival completes the count for a missing user |
| Short count | none (`Counted` fails) | count 2 for three users |
| Orphaned commit | `matched` | an MMA and its commit, nobody observes |
| Bystander observer | `matched` | the dealloc overtakes the bystander's wait |
| Wrong phase | `matched` | the observed commit precedes the last MMA |
| Wrong committer | `matched` | another thread commits for a copy |
| Wrong mechanism | `matched` | a copy, then both waits |
| Reallocation | `gate` | owner 0's store lands in owner 1's columns |

These show each check is needed **in the machine**. They are not hardware observations.

## FA4 forward

Capture: the default `FlashAttentionForward()` build of [Integration.md](Integration.md), SHA-256
`1ff4a58bc212196e41c94e0d43ba97699ee484860240aa221adafc15d21abd38`, PTX 9.4, `sm_100a`, 5,894
lines (local copy `agent_space/fa4-isolated/0.sm_100a.clean.ptx`, not checked in). Line
numbers below were read from that file by hand and with `grep`.

| Model | PTX lines | What the capture shows |
| --- | --- | --- |
| `fa4.users`, 416 IDs | 95, 144–147, 1735–1737, 3326–3330, 4617–4622 | `%r9` is the warp index. Warps 0–3 run 148–1728 (softmax[0]), 4–7 run 1738–3323 (softmax[1]), 8–11 run 3331–4610 (correction), 12 runs 4623–5599 (mma). All 48 `tcgen05.ld`, 32 `st`, 64 `mma` and 12 `commit` lie in those ranges; lines 5600–5894 (warps 13–15) hold no `tcgen05` instruction. No `cp` or `shift` |
| `alloc` | 125–129, 137–138 | under `%r9 == 1`: `tcgen05.alloc.cta_group::1 … [%r12], 512`, `relinquish_alloc_permit`; then `fence.mbarrier_init.release.cluster`, `bar.sync 0` |
| `exit t` | 1725–1728, 3320–3323, 4607–4610, 5596–5599 | four sites, each `wait::ld`, `wait::st`, `before_thread_sync`, `barrier.sync 2, 416`, unguarded. They are the only instructions on barrier 2; each is reached by fall-through or a forward branch, and control only moves forward to `ret` afterwards |
| `fa4.count` | same | 416 = 13 warps × 32 |
| `pass`, `dealloc` | 1729–1733 | `@%p14 bra` skips unless warp 1; `ld.shared.b32 [%r12]`; `after_thread_sync`; `tcgen05.dealloc.cta_group::1 … 512`. The only dealloc |
| 512 columns | 127, 1732 | [`TmemPlan.FA4.plan.allocCols`](Warpdrive/TmemPlan.lean) (`fa4Columns`) |
| `matched` | 5583–5594 | the last MMA (5583) is followed by elected commits to `[%r1+88]` (5588) and to a ring barrier at a computed stage (5594). Waits on `%r1+88` exist in softmax[1] (1762, 2524, 3309) and correction (3652, 4284) |

`fa4Enrolled` proves the configuration is enrolled. The executions in the Lean file run all 416
exits after a three-lane body, show that the teardown `wait::ld` is what completes softmax's
load (the build has no in-loop `wait::ld`), that deleting it (M4 in Integration.md) goes stale,
and that deleting the same lane's teardown `wait::st` (M3) changes nothing.

**Assumed, not shown, for this binary:**

1. `matched`. The source says the final `s.produce(j)` commit is waited by softmax[j] and
   correction ("n + 1 commits and n + 1 waits per consumer"). The capture shows waits on the
   same barrier *address* in those roles; it does not show a matching phase on every path,
   and `ptx_check` has no MMA rule. The commit at 5594 is, per the source, `kv` EMPTY, waited
   by `load`: a bystander, which counts for nothing here. warpdrive's liveness check reports
   this kernel `unverified`.
2. The same for every earlier MMA, and that MMA issue and commit are the same elected lane
   (`elect.sync … -1` twice elects the same leader, per [dropping down](../../docs/warpdrive/dropping-down.md#tmem-copy-completion-at-teardown)).
3. L1–L6, in particular that the rendezvous count is met only by these arrivals and that a
   `.sync.aligned` wait covers each lane's share of a warp-level load or store.
4. Lane granularity. `fa4Body` uses one lane per role as the issuer; it is an FA4-shaped
   execution, not an extraction.

## Not covered

- CTA pairs and clusters: `.cta_group::2`, the dealloc mbarrier handshake, a blocking
  collective dealloc, a peer's accesses. `.exclusive` allocation.
- `tcgen05.shift`; restricted commits (`sync_restrict::shared::read::mma::a`).
- The SMEM operands of `mma`/`cp` (async proxy; see [PTX.md](PTX.md)).
- In-loop handoffs and pipelined pairs within a lifetime ([`TmemLease`](Warpdrive/TmemLease.lean)).
- Liveness beyond `rendezvous`; whether hardware honours L1–L6; PTX 9.5.

[tcgen]: https://docs.nvidia.com/cuda/archive/13.4.1/parallel-thread-execution/index.html#tcgen05-memory-consistency-model
[pipe]: https://docs.nvidia.com/cuda/archive/13.4.1/parallel-thread-execution/index.html#tcgen05-memory-consistency-model-pipelined-instructions-implicit
[wait]: https://docs.nvidia.com/cuda/archive/13.4.1/parallel-thread-execution/index.html#tcgen05-instructions-tcgen05-wait
