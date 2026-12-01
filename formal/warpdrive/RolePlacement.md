# Which threads receive this `Producer` or `Consumer` end?

For one CTA, a role instance declared on warps `[first, first + width)` owns physical thread IDs `[32*first, 32*(first + width))`. `Local.tid` starts at zero **in each instance**. Thread 0 of the instance need not be CTA thread 0. The [`RolePlacement` theorems](Warpdrive/RolePlacement.lean) derive an end's eligible physical IDs from the resolved role intervals; a channel's arrival count is not an input.

## The contract to use

Start with a single-CTA, one-dimensional launch with 32 threads per warp, successful collection, and separately traced roles. Use the **resolved** `roles=` overrides, not the decorator defaults. Pass the real launch width, disjoint role intervals inside it, each method's channel parameter names and sides, and an in-range slot. An unbound end is eligible on any legal slot; `Producer[Instance]` and `Consumer[Instance]` on a fixed channel bind only the slot with the instance's declaration index. Eligibility is not a claim that the role body performs a wait, issues a copy, or pays an arrival.

| If you need to show… | Use… |
|---|---|
| Warp `w` enters precisely one body with this `Instance`. | `instance_at` identifies the original range by declaration index. `dispatch_singleton` proves uniqueness from nonoverlap; `no_dispatch_iff` covers holes and padding. |
| An operation indexed with `Local` stays with the same physical thread. | `local_coordinates` proves `localTid < 32*width`, reconstructs the original `tid`, and gives local warp and lane. `physical_local` proves the inverse for every legal local index. |
| A property holds for every thread bound to this channel, side and slot. | `participant_iff` characterizes membership by a bound row and its local index. Use `(allParticipants fits P).2` and prove `P (row.span.physical i)` for each such row/index. No padding thread is required. |
| An observed generation has exactly one **unit thread arrival** per expected ID, in any order. | Check `observed.isPerm (participants launch rows slot)`. `exactThreadArrivals` gives no duplicates and both directions of the physical-ID membership claim. Authenticate the log independently, including which slot/generation each arrival pays. |
| A joined `Threads` EMPTY counter can use those identities. | `threadsBinding launch rows slot` is a [`JoinCounter.Binding`](Warpdrive/JoinCounter.lean) whose members are the actual eligible IDs with membership proofs. `JoinCounter.zero_iff` now quantifies over those members. Its physical-counter interpretation still requires matching initialization, genuine single returns and no stray arrivals. |

These are different obligations. In particular, the permutation check would be **wrong** if applied directly to a TMA side: 32 lanes can enter the role but only one elected lane arms the barrier. `Warps` counts one ticket per warp; UMMA completion is an asynchronous ticket, not a lane. Likewise membership on an unbound end does not say which epoch an exclusive or round-robin body owns.

## Grounding: the default production GEMM

[`Gemm`](../../attn_gym/warpdrive/examples/gemm.py) binds two rings. The [pinned PTX](fixtures/gemm-default.ptx) has `.reqntid 256, 1, 1`; lines 90–93 form the warp ID `%r6` from `%tid.x >> 5` and warp-uniform shuffles. The epilogue is selected by the fallthrough at lines 137–139 (`w ≤ 3`). At `$L__BB0_542` the other register-budget group checks `(w & -4) == 4`, then branches on `w == 5` to `$L__BB0_554` (MMA), otherwise falls through on `w == 4` (TMA load). For all eight launched warp IDs, `Gemm.pinnedDispatch` compares these **manually transcribed** gates to interval dispatch:

| Warps | CTA thread IDs | Body | Injected ends |
|---|---|---|---|
| 0–3 | 0–127 | `epilogue` | `acc: Consumer` |
| 4 | 128–159 | `load` | `ab: Producer` |
| 5 | 160–191 | `mma` | `ab: Consumer`, `acc: Producer` |
| 6–7 | 192–255 | none | none |

`Gemm.pinnedMembers` checks two physical ID lists: the ACC `Threads` consumers and the AB TMA producer role. The former supplies 128 EMPTY tickets when the body returns once per thread; the latter has 32 eligible threads and a barrier count of **one**. Padding runs the outer budget adjustment but enters no role. That does not exempt it from CTA-wide synchronization outside dispatch. The fixture's [run record](fixtures/gemm-default-run.json) identifies the capture (`0747a2a8…`); its numerical comparison is not evidence of thread identity.

**Same-count mutant.** Give `fill` two single-warp ranges in the order `[warp 3, warp 1]` and a `Producer[Instance]` end. Correct slot 0 participants are IDs 96–127. Number after sorting by physical warp instead and slot 0 gets IDs 32–63. Both have 32 members; `slotSwap` proves that the permutation check rejects the substitution. Neither the count nor local `tid=0..31` distinguishes them.

**Independent host check.** Without compiling or launching a kernel, we compared Lean's full lists against `Gemm()._collect()` at `33b2f132`: all eight warp assignments, two padding warps, and both sides of every AB and ACC slot matched. Separately, extracting the constants from those pinned PTX guard instructions reproduced the same dispatch. An in-memory control changing only `%p796, %r6, 4` to `%p796, %r6, 6` still selected one load warp but selected padding warp 6 instead of warp 4. This was a predicate comparison, not a run of mutated PTX. We also collected the repository's [`BoundSlotsToy`](../../test/warpdrive/test_warpdrive.py) with the two range orders above and `cons` at warp 0. Both reported `[32, 32]` producer counts; their slot-0 and slot-1 thread lists exchanged places exactly as predicted. To reproduce the host roster for slot `j`, collect `op`, then enumerate `32*w + lane` for each `(r, slot)` in `channel.bound(side)` with `slot in (None, j)`, `w in r.warps`, and `lane in range(32)`. This checks host binding, not device execution.

**Where the model meets the API.** In [`kernel.py`](../../attn_gym/warpdrive/kernel.py), `_collect` enumerates declared ranges before sorting role instances; `_bind` checks the channel name and legal slot binding; `_plan_registers` can round the launch to full warpgroups. `_dispatch_group` tests warp intervals inside the budget branch, and `_role_args` constructs the named end, `Instance`, and `Local`. [`Channel.slot_counts`](../../attn_gym/warpdrive/channels.py) counts by *mechanism* after binding. The model starts after successful validation. It does not reimplement register planning, cluster rank masks, the runtime selector for `shared_body=True`, `Local.tmem_row`, divergence inside a role, or PTX execution. A new capture requires a new dispatch comparison; the Lean build does not parse the fixture or prove compiler conformance.

Check the module from `formal/warpdrive` with `lake build +Warpdrive.RolePlacement`.
