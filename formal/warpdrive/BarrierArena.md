# What does `Barriers(n)` reserve, and who programs it?

`Barriers(n, counts=None)` reserves `n` consecutive 8-byte mbarrier cells **after every channel and turnstile barrier** in the layer's single barrier array. `self.barrier_ptr(name)` and a `name: Barriers` role parameter are the same base pointer. With `counts`, the layer programs each cell once with the declared arrival count. With `counts=None` it programs none of them, and the count is whatever user code wrote. The plan can therefore turn an arrival tally into a phase only for a counted cell. For a user-programmed cell **no wait that depends on arrivals is certified**, and for either kind the layer checks no pointer.

[`Warpdrive.BarrierArena`](Warpdrive/BarrierArena.lean) is a hand model of the host planner in [`kernel.py`](../../attn_gym/warpdrive/kernel.py). It does not interpret device code.

## From the planner to cells

- **Offsets.** `_barrier_plan` walks unnamed channels (`2n` cells: FULL at `[0, n)`, EMPTY at `[n, 2n)`), enabled turnstiles (one cell per seat), then every `Barriers`, adding each size to a running offset. Named channels and disabled turnstiles take no cells. Every CTA of a cluster uses the same offsets; only counts can differ by rank, and a raw count never does.
- **Storage.** `begin_roles` allocates `max(total, 1)` Int64 words and records `bars + off` per name. `barrier_ptr(name)` returns that pointer for a channel or a turnstile as well. That is deliberate access to managed cells (an `external=` side, for example), not a reservation, and the disjointness results below do not cover it.
- **Initialization.** `_barrier_init_runs` cuts the flattened counts into runs of equal count, at most 32 long. `_init_barriers` gives each run to warp 0: lane `i < length` issues `mbarrier.init(bars + offset + i, count)`. A run of `None` is skipped. Runs follow counts, not declarations: in `SyncToy` one run covers a channel's EMPTY pair and the next channel's FULL barrier.

## The contract to use

Pass the declarations in planner order, with distinct attribute names. `channel`, `turnstile` and `barriers` build them from the resolved counts.

| If you need to show… | Use… |
|---|---|
| The cells of a `Barriers` declaration belong to no channel or turnstile. | `Arena.rawReservation`: the pointer is the base of `n` cells in `[rawBase, total)`, each raw and none managed. `managedAt_iff` and `rawAt_iff` reduce ownership to that split; `reservation_unique` separates any two declarations. |
| Managed and raw barrier effects can be composed as independent components. | `Arena.separate` gives the [`Separation`](Warpdrive/Protocol.lean) premise of `compose` from the byte layout `⟨base, 8, 8⟩` and [`StageLayout.apart`](Warpdrive/Storage.lean). You prove that each effect stays inside its own cells. |
| Which cells the layer programs, and with what. | `runs_writes`: however the runs are cut, the writes are one per counted cell, with its planned count. `Arena.layerInit_iff` and `layerInit_once` state it per index. In `rawReservation`, cell `j` is layer-programmed iff the declaration gave it a count, so no cell of `Barriers(n)` is layer-programmed. A correct kernel issues exactly one user initialization per cell. |
| A wait on a layer-counted raw barrier. | `Arena.phaseAt_layer`: the phase is `tally / count`. `firstWait`: the first wait passes iff `count ≤ tally`, **provided `tally < 2 * count`**. For a FULL/EMPTY pair, `pairWait` hands the two quotients to [`Parity.fullExact`](Warpdrive/Parity.lean). The tallies and the alternation of the user protocol remain yours to prove. |
| A wait on a `Barriers(n)` cell. | Nothing here. `Arena.phaseAt_user` returns no phase, and `noCertificate` shows why none can exist. |

## Why an unknown count certifies nothing

A cell initialized with count `c` has completed `⌊k / c⌋` phases after `k` unit arrivals (`ledger`, `phase_eq`), and `test_wait` compares that phase's parity with its operand. Take any `k ≥ 1`. A cell programmed with `k` has completed one phase; a cell programmed with `k + 1` has completed none (`unknownCount`). The plan, the pointer, the tally and the operand are identical in both cases. `noCertificate` concludes that no verdict fixed without the count is right for every positive count. The case `k = 0` is excluded for a different reason: every *initialized* cell is in phase 0, but the layer cannot tell whether the user initialization ran, or ran before dispatch.

The known-count inequality is two-sided for the same reason. With count 32, tallies 32 to 63 pass the first wait; the 64th arrival completes a second phase and the wait reads as blocked again.

[`MixedGemm`](../../test/warpdrive/test_warpdrive_hardening.py) is the real case. Its plan is `ab` at 0 (six cells of count 1) and `acc_bars = Barriers(2)` at 6, planned as `[None, None]` (`mixedPlan`). `PipelineUmmaAsync.create` programs cell 6 as FULL with count 1 and cell 7 as EMPTY with count 128, between `begin_roles()` and `run_roles()`. Those two numbers decide which arrival logs are legal, and they exist only in user code. `sameLog`: two FULL arrivals and no EMPTY arrival are one outstanding publish under a FULL count of 2, which is a `Parity.Reachable` state. Under a count of 1 they are two publishes, outside the invariant, with the parity of an empty slot.

The layer's own analysis agrees. [`liveness.py`](../../attn_gym/warpdrive/liveness.py) returns `Unsupported` for a kernel that declares `Barriers` or calls `barrier_ptr`, and `describe()` prints `user-driven (unchecked)` on every raw row.

## Right count, wrong cell

The hardware receives an address. Two mistakes keep every count correct:

- **Swapped name.** Declare `a = Barriers(1, counts=1)` and `b = Barriers(1, counts=1)`. Their `describe()` rows differ only in the name, and one init run programs both. Arrive through `b`'s pointer instead of `a`'s: the waiter on `a` stays in phase 0 and a waiter on `b` is released (`swappedName`).
- **Off by one.** In `MixedGemm`, `acc_bars + 2` is past the arena, in whatever SMEM was allocated next. `acc_bars - 1` is cell 5, the EMPTY barrier of `ab` stage 2. One stray arrival there completes an EMPTY generation with nothing published, the state `(0, 1)` that `Parity.Reachable` excludes, so the ring's wait theorems no longer apply to that stage. The same shift applied to the user initialization programs cell 5 a second time and leaves cell 7 unprogrammed (`offByOne`).

## Evidence and limits

The source comparison ran `_barrier_plan()` and `_barrier_init_runs()` at `7b427c10` on `MixedGemm`, [`SyncToy`](../../test/warpdrive/test_warpdrive_describe_graph.py), `RawCountToy`, and two classes written for the comparison only: the twins above, and `Barriers(34)`, `Barriers(40, counts=1)`, `Barriers(1, counts=1)` for the 32-lane cap. Offsets, totals and runs agree with `mixedPlan`, `syncToyPlan`, `widePlan` and `swappedName`; the model also lists the skipped `None` runs. `rawCountToy` reproduces the assertion of `test_layer_initialized_barriers_complete_after_their_count` (`[0] * 31 + [1]`) and the `raw_counts_wrong` mutant's doubled count. That test, `test_mixed_managed_and_raw_gemm` and `test_raw_role_declarations` passed on a GB300. The wrong-pointer mutants were not run on a device.

With the pinned Lean toolchain on `PATH`, check the module from `formal/warpdrive` with `lake build +Warpdrive.BarrierArena`. The theorems use only `propext`, `Classical.choice` and `Quot.sound`.

**Not proved:**

- That device code keeps `ptr + i` in bounds, or that a managed end touches only its own cells. Both are premises of `separate`. [Raw accessors validate neither bounds nor ownership](../../docs/warpdrive/guarantees.md#opt-outs).
- That a user initialization exists, is unique, and runs between `begin_roles()` and `run_roles()`, where the layer's init fence and CTA or cluster sync publish it.
- Anything about transaction bytes, remote arrivals or timeouts. The cell counts unit arrivals only, so [FA4 backward](../../attn_gym/warpdrive/examples/fa4_bwd.py)'s `xchg`, armed with `mbarrier_arrive_and_expect_tx` from the peer CTA, is outside it; see [`Barrier.fullReady`](Warpdrive/Barrier.lean) for the byte ledger.
- That the emitted PTX matches the host plan. The Lean build reads neither Python nor PTX; a planner change needs a new comparison.
