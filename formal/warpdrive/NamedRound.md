# Named barriers as counted rounds

**Result.** In a small machine for the named barriers of one CTA, three program shapes keep
every completed barrier generation equal to the enrolled threads, once each, with freshness
**derived from the program** instead of assumed: a rendezvous where everyone syncs
(`SyncOnly.exact`), a flag used once per launch (`Bar.Reach.oneShot`), and two IDs used
alternately with no two `arrive`s in a row (`Handshake.exact`, `joins`, `window`). The last
is the shape of a `sync="named"` channel slot and of FA4's `qk_issued`/`pv_issued`. A correct
count is not enough: `flagReused` keeps the count and the enrolled set and still completes a
generation with a publisher missing.

The proofs are in [`NamedRound.lean`](Warpdrive/NamedRound.lean). They are statements about
that machine and the reading of PTX 9.4 below, **not** a refinement proof for a compiled
kernel. Nothing here decodes PTX or extracts a program from Python; the mapping to
[`named.py`](../../attn_gym/warpdrive/named.py),
[`channels.py`](../../attn_gym/warpdrive/channels.py) and the two kernels was read by hand.

```sh
cd formal/warpdrive
PATH="$PWD/../../agent_space/toolchains/lean-4.19.0-linux_aarch64/bin:$PATH" \
  lake build Warpdrive.NamedRound
```

The module has no imports. [Portfolio.lean](Warpdrive/Portfolio.lean) includes it in the
default `lake build`. `#print axioms` on the theorems below lists only `propext`,
`Classical.choice` and `Quot.sound`; there is no `sorry` and no `native_decide`.

## The machine

- **`Bar`** is one barrier ID: the arrivals of the open generation and a log of completed
  generations. `Bar.arrive n` appends an arrival; the `n`-th one closes the generation and
  reinitializes the barrier. It never asks who arrived. There is no participant set and no
  phase bit.
- **`Sys`** adds threads. Each has a `pc` counting the barrier instructions it has issued and
  a `ticket`. `arrive` adds an arrival and returns. `sync` adds an arrival, records the
  generation that arrival joined as the ticket, and can return (`Sys.ret`) only after that
  generation is in the log. A thread holding a ticket issues nothing.
- **`Prog`** is the launch: per thread, how many barrier instructions it executes, on which
  ID, `sync` or `arrive`, and one count per ID. `Reach P s` is every interleaving.

An arrival unit `T` is abstract: a thread, or a warp if that is what the hardware counts
(NB2). The count is in the same unit.

## What is proved

| Theorem | Premises | Conclusion |
| --- | --- | --- |
| `Bar.Sound.arrive`, `Bar.Reach.exact` | `Enrolled`: the count is the number of distinct enrolled units. Each arrival is `Fresh`: enrolled, and not already in the open generation | Every completed generation is the enrolled set, once each (`Exact`). This is the obligation `named.py` leaves to the author; the three results below discharge it |
| `SyncOnly.exact` | On one ID, inside a system with any other IDs: every instruction is a `sync` by an enrolled unit | Exact generations. A unit in the open generation holds a ticket for exactly that generation, so it cannot arrive in it twice |
| `Bar.Reach.oneShot` | `Unused`: the arriving unit has not arrived on this ID before in the launch | Exact, and at most one generation ever completes. `arrive`-only publishers need no acknowledgement |
| `Handshake.exact` | Two IDs with the same enrolled set and count; every unit's instructions alternate between them starting on the same one; no unit executes two `arrive`s in a row | Exact generations on both IDs |
| `Handshake.joins` | same, for a unit about to issue instruction `i` | The open generation of its ID is number `i / 2` and the unit is not in it: `sync` or `arrive`, the arrival joins the generation its index names |
| `Handshake.window` | same, for a unit that has returned from the `sync` at instruction `i` and issued nothing since | Every unit has issued at least `i + 1` instructions. Two such units are at the same instruction |

The three distinctions the API makes, in these terms:

- **Arrive versus wait.** A ticket names the generation a `sync` joined, and only its
  completion returns the `sync`. An `arrive` leaves no ticket: the unit runs on knowing
  nothing about the barrier. In `flagReused` unit 0 has passed two `arrive`s; in `shortCount`
  a late arrival silently opens the next generation.
- **Count versus enrolled participants.** `Enrolled` is what
  [`named.check`](../../attn_gym/warpdrive/named.py) can compare statically (count against the
  threads of the calling roles). It is necessary for
  every theorem and sufficient for none: `flagReused`, `unseededStuck` and `unmatchedTail` all
  have the right count and only enrolled units. What is missing in each is `Fresh`.
- **One-shot versus reusable.** Once per launch, `Fresh` is trivial (`oneShot`). In a loop it
  holds if every participant syncs (`SyncOnly`) or if each `arrive` is separated from the
  unit's next one by its own `sync` on the other ID (`Handshake`). An `arrive`-only loop on one
  ID has neither (`flagReused`).

## Controls

Each is checked by `decide` on the machine above. The first two show the premises are
satisfiable and the machine moves; the rest drop one premise.

| Control | Program | What happens |
| --- | --- | --- |
| `meet_syncOnly`, `meetTwice` | three units, count 3, all `sync`, two rounds | `SyncOnly` holds; a run completes two generations in different arrival orders, both exact |
| `mailbox_handshake`, `mailboxRuns` | one-slot named channel, producers 0 and 1, consumer 2 | `Handshake` holds for any length; seed, acquire, commit, wait, release, next acquire complete EMPTY twice and FULL once |
| `flagReused` | the [one-shot done flag](../../docs/warpdrive/channels.md#one-shot-done-flag) in a two-trip loop: 0 and 1 `arrive`, 2 `sync`s, count 3 | Trace `0 arrive, 2 sync, 0 arrive`: generation 0 is `[0, 2, 0]`. The waiter's `sync` has returned; publisher 1 has executed nothing |
| `unmatchedTail` | FA4's QK/PV shape repeated for a second item, one unit per warp | The first item is exact. PV's unmatched last `arrive` and the next item's first one complete a `pv_issued` generation `[pv, pv]` without QK; then both block for good |
| `unseededStuck` | the mailbox with the consumer's seed removed | Counts and IDs are right; after three instructions every unit is blocked and no generation ever completes |
| `shortCount` | count 2, three units able to arrive | Generation 0 is `[1, 0]`; unit 2's arrival opens generation 1. This is also two round-robin producer instances sharing a slot with one consumer, the case the channel's turnstile exists for |
| `bystander` | count 3, enrolled `[0, 1, 2]`, unit 9 arrives on the same ID | Generation 0 is `[1, 0, 9]`: an arrival counts whoever makes it |

## Where the shapes occur

Read from the sources, not extracted.

| Source | Shape | Reading |
| --- | --- | --- |
| `NamedBarrier(threads=N)` whose users all call `sync()` every trip: `read` in [`raw_interop.py`](../../attn_gym/warpdrive/examples/raw_interop.py) (64 consumer threads), `epi_sync` in [`grouped_gemm.py`](../../attn_gym/warpdrive/examples/grouped_gemm.py), the [reusable rendezvous](../../docs/warpdrive/channels.md#reusable-rendezvous) | `SyncOnly` | Other barriers and channels in the kernel are the "other IDs" and do not matter, given NB5 |
| `NamedBarriers(n, threads=N)` indexed by a shared body's `Instance` | `SyncOnly` per ID | Barrier `i` has ID `first + i` and its own enrolled set. A runtime index is not bounds-checked: one past the end is a `bystander` on the next declaration's ID |
| `done` in `raw_interop.py` (64 arrive, 32 native `bar.sync`, count 96); `max_done`, `sum_done`, `stats_ready` in [`fa4_decode_swapab.py`](../../attn_gym/warpdrive/examples/fa4_decode_swapab.py) | `oneShot` | Holds only while each thread reaches the barrier once per launch: `OneShot` scheduling, one item per CTA |
| A `sync="named"` slot with JOIN sharing: EMPTY is ID `false`, FULL is ID `true`. Producer: acquire = `sync EMPTY`, commit = `arrive FULL` (or `sync FULL` with `commit(wait=True)`). Consumer: seed = `arrive EMPTY` at role start, wait = `sync FULL`, release = `arrive EMPTY` | `Handshake` | Producer instruction `2k` is acquire `k`; consumer instruction `2k + 1` is wait `k` and `2k + 2` is release `k`. `window`: a producer past acquire `k` has every consumer's releases up to `k - 1` behind it; a consumer past wait `k` has every producer's commit `k` behind it; a producer between acquire and commit and a consumer between wait and release are never both unblocked |
| `qk_issued`/`pv_issued` in `SharedKVDecode` (count 64, two MMA warps): `pv_issued` is `false`, `qk_issued` is `true`. `mma_qk` runs `pv.sync; qk.arrive` `n_blocks + 2` times; `mma_pv` runs `pv.arrive`, then `qk.sync; pv.arrive` `n_blocks + 2` times | `Handshake` | `window` gives the two bullets of the [recipe](../../docs/warpdrive/channels.md#rendezvous-recipe-fa4s-qkissuedpvissued): past its `(m+1)`-th `qk.sync`, PV has all of QK's first `m + 1` `qk.arrive`s behind it; past its `(j+1)`-th `pv.sync`, QK has all of PV's first `j + 1` `pv.arrive`s behind it. PV's program is one `arrive` longer than a whole number of rounds: safe for one item, `unmatchedTail` for two |

## Restrictions

- **Seed.** `Handshake` needs every unit to start on the same ID. For a channel that is the
  consumer's `arrive EMPTY` before its first wait (`seed` in `channels.py`, emitted at role
  start by `kernel.py`);
  for FA4 it is `mma_pv`'s leading `pv_issued.arrive()`. Without it nothing is unsafe and
  nothing ever completes (`unseededStuck`).
- **Matching ID and count.** Both sides of a round must name the same ID with the same count,
  and nothing else may arrive on that ID. Each theorem is about the units of `members` on the
  IDs of `Prog.bar` with the count `Prog.count`; `Handshake` further requires the same enrolled
  set and count on both IDs (a channel's `named_counts` is producers plus consumers for FULL and
  EMPTY alike). A raw `cute.arch.barrier`, a hand-picked ID or an out-of-range
  `NamedBarriers` index is outside the model until it is added to the program (`bystander`).
- **Every unit, every round.** `Handshake.total` and `alternate` exclude round-robin and
  exclusive sharing, where one instance signals per epoch and the count covers one instance.
  `shortCount` is the failure; the turnstile that prevents it is not modelled.
- **One slot.** A ring with several named stages is one `Handshake` per stage only by a
  projection argument that is not formalized (blocking on another stage removes
  interleavings, it adds none).
- **Safety only.** There is no progress theorem. `window` orders issued instructions; it does
  not show that a blocked `sync` eventually returns.

## What this reads into PTX 9.4

Quotes are from [§9.7.15.1][bar]. None of these is checked against hardware or against the
PTX of a kernel in this module.

| | Rule in the machine | ISA text | Gap |
| --- | --- | --- | --- |
| **NB1** | A barrier is a per-CTA, per-ID arrival counter; the `n`-th arrival completes and reinitializes it; identities are not recorded | "Each CTA instance has sixteen barriers numbered 0..15." "The barrier{.cta} instructions signal the arrival of the executing threads at the named barrier." "When a barrier completes, the waiting threads are restarted without delay, and the barrier is reinitialized so that it can be immediately reused." | The ISA speaks of "threads participating", never of a counter. That a second arrival by one participant counts is inferred from its warning: "Care must be taken to keep a warp from executing more barrier{.cta} instructions than intended (barrier{.cta}.arrive followed by any other barrier{.cta} instruction to the same barrier) prior to the reset of the barrier" |
| **NB2** | One arrival unit per `T`, the count in the same unit | "Operand b specifies the number of threads participating in the barrier." "When specifying a thread count, the value must be a multiple of the warp size." "barrier{.cta} instruction causes executing thread to wait for all non-exited threads from its warp and marks warps' arrival at barrier." | Whether the unit is a thread or a warp is not settled by the text. The theorems hold for either if the instantiation is uniform. Lanes of one warp executing different instructions, or only some lanes executing one, are not modelled |
| **NB3** | `sync` returns only after the generation its own arrival joined completes; `arrive` returns at once; arrival and counter update are one atomic step | `sync` and `red` cause "executing thread to wait for non-exited threads of all other warps participating in the barrier to arrive. barrier{.cta}.arrive does not cause executing thread to wait for threads of other participating warps." | "Restarted without delay" is modelled as "may return at any later step" |
| **NB4** | One count per ID | "Different warps may execute different forms of the barrier{.cta} instruction using the same barrier name and thread count." | Different counts on one ID have no stated meaning and are not modelled. `NamedBarrier` passes its one `threads` value; a native call can pass anything |
| **NB5** | IDs are independent, and only the program's instructions arrive | sixteen barriers per CTA instance | No `barrier.red` ("should not be intermixed"), no exited threads ("non-exited"), no ID 0 `__syncthreads`, no cluster peer. Invisible native calls break this silently |
| **NB6** | Not in the Lean. Applied in prose to turn "issued before the generation completed" into visibility | `sync`, `red` or `arrive` "guarantees that when the barrier completes, prior memory accesses requested by this thread are performed relative to all threads participating in the barrier." `sync` and `red` "further guarantees that no new memory access is requested by this thread before the barrier completes." | Ordinary shared memory only. TMA, TMEM and other asynchronous effects need their own completion ([OrderAudit.md](OrderAudit.md)). "Participating" is taken to mean the arrivals of that generation, which is exactly why `Exact` matters: in `flagReused` publisher 1 is not a participant of generation 0 |
| **NB7** | A thread's instructions happen in `Prog` order | `sync()` emits `barrier.cta.sync` (`_named_sync`) or, with `aligned=True`, `bar.sync`; `arrive()` emits `barrier.cta.arrive`. "bar{.cta}.sync is equivalent to barrier{.cta}.sync.aligned." | The lowering, loop trip counts, branches and the aligned form's convergence requirement ("all threads in CTA will execute the same barrier{.cta} instruction") are unverified. The only named-barrier PTX in this directory is the layer's teardown, `barrier.sync 2, 160` in [`gemm-default.ptx`](fixtures/gemm-default.ptx), which is [TmemRetire](TmemRetire.md)'s subject |

## Not covered

- Extraction of `Prog` from a trace or from PTX, and any check that a kernel's operands
  match it. `describe()`'s user lists and `named.check` are not connected to these theorems.
- Memory: no store or load appears in the machine. The publication claims in the table above
  are NB6 applied by hand to the instruction order the theorems give.
- Round-robin and exclusive named channels, the turnstile, multi-stage rings, spans,
  `external=` sides, and a barrier shared between a channel and raw code.
- Liveness, scheduling fairness, and a thread that exits while others wait.
- PTX 9.5, `.target sm_6x` ("without .aligned modifier is equivalent to .aligned variant").

[bar]: https://docs.nvidia.com/cuda/archive/13.4.1/parallel-thread-execution/index.html#parallel-synchronization-and-communication-instructions-bar
