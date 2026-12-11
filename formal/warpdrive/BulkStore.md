# H-EPI: publishing and retiring a TMA store source

**`cp.async.bulk.wait_group.read 1` can release the older of two groups' SMEM sources.
It cannot release a source also used by the newer group, or establish that either group's
GMEM writes have finished.** [BulkStore.lean](Warpdrive/BulkStore.lean) proves this distinction
for arbitrary admitted finite prefixes in one CTA. It is a primitive for FA4's epilogue,
not an admission of FA4. Build it with `lake build Warpdrive.BulkStore` in `formal/warpdrive`.

## What the prefix proves

A transfer ticket records its dynamic issue position, **thread**, physical source cells, and
zero-based group number `g` (that thread's commit count at issue). The open group has number
`G`, the current commit count. A returning wait retaining `N` recent groups covers a ticket
exactly when it was already issued by this thread and `g + N < G`. This includes empty commits
in the numbering, excludes the open group even at `N = 0`, and does not serialize transfers
within a group. Individual reads and finishes are separate engine events: neither is a
program-order effect of `commit_group`.

| Question about a prefix | Checked result |
|---|---|
| What must precede an engine source read? | `sourcePublished`: an actual prior issue; for **each** source cell, its last generic write, that writer's covering proxy fence, its release, and the issuer's true matching acquire. `joinedPublication` uses [`Barrier.allArrived`](Warpdrive/Barrier.lean) to cover the bound writers, given fenced releases for the lanes that actually arrived. |
| Can the cell change between issue and read? | `pendingVersion`: until that very ticket's source read, every touched cell has exactly the version it had at issue. `reuseSafe` works backwards from any admitted overwrite to the earlier read of **every** prior overlapping ticket. |
| What does a returning wait establish? | `observedEffect`: a source credit implies that ticket's descriptor/source reads occurred; a destination credit implies it finished and its writes became visible **to its issuer**. A full wait gives both; `.read` gives only the former. Natural engine progress by itself grants neither observation. |
| Is an older stage ready for another writer? | `reuseAfterWait`: if every ticket touching that cell belongs to this issuer's covered prefix, the matched handback to the new writer permits an overwrite. Other cells may still be in use. No assumption of prior global drain. |
| Can CTA-owned source storage expire? | `exitSourceSafe`: after observations covering all issued tickets, no modeled source read remains. The terminal `exitCTA` event does not claim global completion, a host-visible result, or a PTX implicit drain on return. |

`Run cap` bounds the potentially incomplete committed-group suffix **per thread**. On the next
commit, all transfers pushed outside the configured window must already have finished. This
resource condition does not give the thread credit for a wait. The profile also accepts only
`0 ≤ N < cap` (here `cap = 2`, `N = 1, 0`). These are sufficient profile bounds, **not** a
claim that PTX mandates a two-group queue, or that an assembler rejects every larger literal.

## PTX 9.4 evidence

The [CUDA 13.4.1 archive][isa] matches the SHA-256 in [PTX.md](PTX.md).

- [§9.7.10.28.5.3, tensor copy][tensor] specifies `.global.shared::cta` with `.bulk_group`.
  [§8.9.1.1][async-po] separates the async effects from issuer program order.
  [§9.7.10.28.2][proxy] requires a proxy crossing for the same shared location. A writer's
  `fence.proxy.async.shared::cta` before release provides the model's explicit crossing;
  the implicit fence after bulk completion does not publish a prior generic write to the copy.
  The [mbarrier wait][mwait] contributes an acquire only on a true result of the matched phase.
- [§9.7.10.28.1.1][groups] specifies per-thread group completion in commit order, not order
  between accesses in one group. [§9.7.10.28.6.1][commit] commits **all** the executing
  thread's previously uncommitted bulk-group operations (possibly none), not another lane's
  work. [§9.7.10.28.6.2][wait] specifies the most-recent-`N` exception; `.read` waits for
  descriptor and source reads, while an unqualified wait additionally covers destination writes
  and their visibility to the executing thread. This section calls `N` an integer constant;
  it does not supply the model's `cap` value. PTX 9.5 adds a `.sync_restrict::proxy::async`
  form that orders prior accesses only before later *async-proxy* accesses. It would not
  credit a generic overwrite of the source, and Warpdrive does not emit it
  ([SpecVersions.md](SpecVersions.md)).
- [§5.1, state spaces][space] gives shared memory the defining CTA's lifetime. Source-retirement
  at exit and publication of the GMEM result to other agents are different obligations.

**Actual H-EPI trace shape.** The retained default [FA4 capture](Integration.md#3-production-ptx-for-h-sp-and-h-epi)
(SHA-256 `1ff4a58bc212196e41c94e0d43ba97699ee484860240aa221adafc15d21abd38`, `.version 9.4`,
`.target sm_100a`) has these sites:

| PTX line(s) | Evidence |
|---|---|
| 4223–4227; 4582–4586 | Each stage's final `st.shared.v4.b32` pair, `fence.proxy.async.shared::cta`, `tcgen05.fence::before_thread_sync`, and `mbarrier.arrive.shared.b64` on its FULL barrier. The tcgen fence is **not** the generic/async proxy crossing. |
| 5614–5625; 5630–5638 | A true parity-wait path for each stage, followed by two `cp.async.bulk.tensor.4d.global.shared::cta.tile.bulk_group.L2::cache_hint` and one `cp.async.bulk.commit_group` per stage. SMEM source offsets are `3072, 19456` and `35840, 52224` from `%r1`. |
| 5639–5644 | `cp.async.bulk.wait_group.read 1` precedes the EMPTY arrival at `%r1+192`; `.read 0` precedes the one at `%r1+200`. The role branches towards return; **no unqualified bulk wait** is present here. |

`twoOutstanding` uses two transfers per group. A younger source actually reads *first*. Even
so, `.read 1` must wait for **both older** transfers, and credits neither younger one. The older
source is handed back and overwritten before the last younger read. `.read 0` then admits a
source-safe exit with no destination finishes in the prefix. `fullDrain` checks the stronger
wait independently. `missingFence`, `mismatchedIssuer`, `uncommittedTail`, and `groupBudget`
check rejection without erasing the unrelated legal progress. These are certificate controls,
not hardware counterexecutions.

## Boundary of a kernel claim

The example's four cells and thread numbers are illustrative, **not** decoded addresses or
lane elections. An adapter must supply the complete physical byte footprints in this CTA
(including swizzles, vector elements, clipping and aliases), actual issuing threads on every
path, valid initialized descriptors, and no unmodeled bulk operations in their groups.
`signal`/`acquire` project releases and true acquisitions of the **same valid** barrier phase;
`handBack` projects that issuer's EMPTY release and the named next writer's true acquire. A
version stamp alone does not prove these matches or the full participating-lane counts. One
actual barrier event may project onto many cells. The arrival join does not recover this
mapping, successful control flow, or proxy semantics from text.

The engine event `read` means the last source read of a transfer has finished; it does not
make a tile read atomic. The contract conservatively protects the whole source until that
event and an observing wait. No generic-write/write or GMEM destination race/value theorem,
cluster path, persistent alias proof, scheduler progress, or hardware conformance follows.

[isa]: https://docs.nvidia.com/cuda/archive/13.4.1/parallel-thread-execution/index.html
[tensor]: https://docs.nvidia.com/cuda/archive/13.4.1/parallel-thread-execution/index.html#data-movement-and-conversion-instructions-cp-async-bulk-tensor
[async-po]: https://docs.nvidia.com/cuda/archive/13.4.1/parallel-thread-execution/index.html#program-order-async-operations
[proxy]: https://docs.nvidia.com/cuda/archive/13.4.1/parallel-thread-execution/index.html#async-proxy
[mwait]: https://docs.nvidia.com/cuda/archive/13.4.1/parallel-thread-execution/index.html#parallel-synchronization-and-communication-instructions-mbarrier-test-wait-try-wait
[groups]: https://docs.nvidia.com/cuda/archive/13.4.1/parallel-thread-execution/index.html#data-movement-and-conversion-instructions-asynchronous-copy-completion-mechanisms-async-group
[commit]: https://docs.nvidia.com/cuda/archive/13.4.1/parallel-thread-execution/index.html#data-movement-and-conversion-instructions-cp-async-bulk-commit-group
[wait]: https://docs.nvidia.com/cuda/archive/13.4.1/parallel-thread-execution/index.html#data-movement-and-conversion-instructions-cp-async-bulk-wait-group
[space]: https://docs.nvidia.com/cuda/archive/13.4.1/parallel-thread-execution/index.html#state-spaces
