# Atomic claims: every index proposed once, under any interleaving

[DynamicWork.lean](Warpdrive/DynamicWork.lean) models `AtomicPersistent` in
[`scheduling.py`](../../attn_gym/warpdrive/scheduling.py): `min(total, max_ctas)` work units
start on their own index and then take further indices from one shared counter. Which unit gets
which index depends on timing, so the question is what holds for *every* order in which the
units' schedulers run: is each index given out exactly once, does the counter stay inside Int32,
and is the workspace zero again for the next launch?

Under the three premises below the answer is yes. The result is about **proposed** indices: the
ones a scheduler holds, whether or not a filtering map publishes them and whatever a role then
does. [CancelWork](CancelWork.md) is the companion for `ClusterLaunchControl`.

## The source being modelled

A work unit is a CTA or a cluster. Lane 0 of its scheduler warp, on cluster rank 0, is the
unit's only claimer.

| Source | Model |
| --- | --- |
| `launch_units`: `max(min(total, max_ctas), 1)` units | `grid`, with `0 < grid`; no theorem needs `grid ≤ total` |
| `first_index` is `blockIdx.x // cs` | `init`: unit `u` holds launch index `u` |
| `_claim_atomic`: `atomic_add(workspace[0], 1) + units` | `claimed`: return `old + grid`, store `old + 1`, one `step` |
| `scheduler_role` claims while `cursor.valid`; `_publish_kept` claims again past a dropped index | a unit stays `claiming` exactly while the index it last got is below `total` |
| `_report_finished`: add to `workspace[1]`; on `grid - 1` zero both words; at `grid` or more, trap | `reporting`, `resetClaims`, `resetFinished`, `trapped`: one `step` per atomic operation |
| `_publish` and `WorkCursor._receive`, then `while work.valid: …; work.advance()` | `published`, `roleLoop` |

A schedule is any list of unit numbers; `step` lets the named unit perform its next operation.
Lists that starve a unit or repeat one are included.

## Premises

None of these is derived in the module.

| Premise | Where it enters | Basis |
| --- | --- | --- |
| The fetch and the add are one indivisible operation that returns the value before its own increment | `step` on `claiming` with `atomic := true` | PTX 9.4 §8.10.3, atomicity of read-modify-write operations, for `atom.add` at `.gpu` scope |
| Operations on the two workspace words interleave in one order that respects each scheduler's program order | a schedule is one list | The two `fence.acq_rel.gpu` in `_report_finished` are the kernel's argument that the last reset follows every claim. That argument is not checked against the PTX memory model. |
| Both words are zero when the launch starts, and nothing else writes them until it ends | `faithful` has `seed = 0` and `finishedSeed = 0`; `step` is the only writer | An obligation of whoever binds the workspace. It needs every earlier launch's reset to be complete and visible, and no concurrent launch on the same words. It is not implied by which tensor `WorkStream.launch_args` returned. |

The proof shows a launch that starts from zero ends at zero. It does not show that the next
launch starts after that end: that is ordering between launches, which the host supplies.

## What is derived

**The counter is the order.** `reachable` gives an invariant for every schedule. Its core
(`Inv.logExact`): the `k`-th claim returned `grid + k`, whoever made it. `neverTwice` follows
for every prefix: the valid indices proposed so far have no repeat, and no unit has trapped.

**Exactly once.** `exactlyOnce`: when every scheduler has finished, the valid indices proposed
are `0, …, total - 1` (launch indices, then claims in counter order), and both workspace words
are zero. `Inv.oneOwner`: each of those indices was proposed to exactly one launched unit.
`Inv.completed` also gives the number of claims: exactly `total`, of which one per unit with a
valid launch index is terminal.

**Width.** Since `total` claims are made, the last returns `total + grid - 1`, which is
`IndexSchedule.index_limit`. `Inv.int32Claim`: under `total + grid - 1 ≤ INT32_MAX` the Int32
sum `old + units` equals the model's index and the signed `index < total` agrees with it at
every claim that can happen. `Inv.counters`: the stored words never exceed `total` and `grid`.

**The reset is last.** A reporter resets only when it fetches `grid - 1` from `finished`. The
invariant counts reports, so that reporter is the last unit and no claim follows the reset
(`Phase`). The trap is unreachable from a zero seed.

**Progress of the claim protocol.** `Inv.step_fuel` and `waitFree`: a scheduled unit that has
not finished always completes an operation, and over any schedule at most `total + 4 * grid`
operations happen. `canFinish`: every prefix extends to a completed launch, so `exactlyOnce`
is never vacuous. No unit waits for another here. In the kernel a claim also waits for a free
work-ring slot, which is not modelled.

## Why publication is a separate step

The counter guarantees one thing: distinct claims get distinct indices. It says nothing about
who else learns an index. `claims_per_role_disagree` lets two roles of one CTA each call the
counter, with three items. All four claims are distinct, and the first role runs `[0, 1]` while
the second runs `[0, 2]`: item 1 is loaded and never computed. So each unit has one claimer, and
the other roles must be told.

What the scheduler owes the ring is the shape of its proposals. `Inv.rolesExit`: once a unit
stops claiming, its proposals are valid indices followed by exactly one terminal index. For any
`keep` predicate, a role that receives the published ones in order runs exactly the kept work,
exits, and leaves nothing unread (`roleLoop`, `published`). Dropped indices are proposed and
run by no role. `terminal_is_published_once` shows both failures of that shape: with no terminal
index the role blocks, and with an index after it one is left unread.

That each role does receive the published indices in order and once is the ring's contract. It
is assumed by `roleLoop` and not connected to the [ring proofs](Portfolio.md).

## Controls

Each is the faithful machine with one field changed, checked by `decide` in the same file.

| Change | Result |
| --- | --- |
| None: five items, two units, two interleavings (`interleavings_agree`) | Owners differ (`[0,2,3,4,5]` and `[1,6]` against `[0,2,4,6]` and `[1,3,5]`); both cover `0…4` once and leave `[0, 0]` |
| Fetch and add as two steps (`split_fetch_add_repeats`) | Both units read 0 and get index 2; the counter ends at 1 |
| Drop `+ units` (`missing_offset_repeats`) | The first claim returns 0, unit 0's launch index |
| Workspace starts `[1, 0]`, one unit, two items (`dirty_claims_lose_work_silently`) | Item 1 is never proposed. No trap fires and the launch leaves `[0, 0]`, so the next launch is correct and nothing records the loss |
| Workspace starts `[0, 1]` (`dirty_finished_repeats_or_traps`) | Two units: the first reporter resets the counter while the other still claims, and index 2 is proposed twice. One unit: trap. The trap detects some dirty seeds, not all |
| Reset on the first report (`early_reset_repeats`) | Same repeat from a clean seed |
| `total + grid - 1 = 2^31` (`width_bound_is_tight`) | The last terminal claim wraps negative and tests as valid |
| Each role claims (`claims_per_role_disagree`) | Roles of one CTA run different items |
| No terminal index, or one published before the end (`terminal_is_published_once`) | The role blocks, or leaves an item unread |

**A real way to violate the zero seed.** Before the fix, graph A captured the zero-fill and
graph B, captured on the same stream, reused A’s workspace without recording a zero-fill.
Replay B first and that write has not happened. In the [two-graph regression](../../test/warpdrive/test_atomic_workspace_graph.py),
B observed both sentinel words `0x5EED` rather than zeros on GB300. Each capture now owns its
workspace and records its own zero-fill. The regression observes the counters directly; it
did not run an incorrectly seeded scheduler. The `[1,0]` control above shows the consequence
for work ownership, not an observed failure of GEMM numerics.

The `atomic_no_reset` mutant in
[`runtime_mutants.py`](../../test/warpdrive_fuzz/runtime_mutants.py) is the device-side
counterpart of the dirty-seed rows; it was not run for this note.

## Limits

- **Proposed, not executed.** No theorem says a role body ran, a tile was decoded correctly, or
  an output was written. [KernelContracts](KernelContracts.md) covers decoding for the static
  case.
- **The ring.** Slot acquisition before a claim, `stages`, the `st.async` fan-out to the CTAs
  of a cluster and the barrier counts are not modelled. Only the list of published indices is.
- **Memory model.** Atomicity and the single interleaving are premises. In particular the
  claim that two `fence.acq_rel.gpu` order the reset after every claim is taken from the source
  comment, not derived.
- **Between launches.** The zero seed, and the absence of a concurrent launch on the same
  words, are assumed per launch. Eager stream order, graph capture and replay are host
  behaviour outside the model.
- **Completion.** `exactlyOnce` assumes every scheduler finished. `waitFree` and `canFinish`
  are about the claim protocol's own operations; they do not show that the device schedules
  every unit or that a ring slot becomes free.
- **Mapping.** `keep` is a fixed predicate per index. Decode state and readiness hooks are
  outside the model; `PdlWait` and `TilePersistent` are not touched.
- **No PTX.** The model is read from the Python source. No listing was captured or parsed.

## Reproduce

```sh
cd formal/warpdrive
PATH="$PWD/../../agent_space/toolchains/lean-4.19.0-linux_aarch64/bin:$PATH" lake build Warpdrive.DynamicWork
```

The module imports nothing and uses the standard axioms only (`propext`, `Classical.choice`,
`Quot.sound`). [Portfolio.lean](Warpdrive/Portfolio.lean) includes it in the default build.
