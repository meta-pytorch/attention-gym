# The channel certificate: one theorem, instantiated by every compile

**[Grade M](Verified.md), instantiated from each kernel's trace. Review: [accepted](#final-sign-off) at `e28d4196` for the traced role-program channel model, with explicit `Policy` flags, a trusted emitter and the `Grant` binding open. The [Step 2a changes](#step-2a-pending-re-review) came later. A review of them required changes, which are made and not re-reviewed.**
[Statement](Warpdrive/Cert/Spec.lean) · [Checker](Warpdrive/Cert/Check.lean) · [Proof](Warpdrive/Cert/Proof.lean) ·
[Grant rule](Warpdrive/Cert/Grant.lean) · [Coupled words](Warpdrive/Cert/Compose.lean) ·
[Controls](Warpdrive/Cert/Controls.lean) · [Coupled controls](Warpdrive/Cert/ComposeControls.lean) ·
[Emitter](../../attn_gym/warpdrive/certify.py) · [Tests](../../test/warpdrive/test_formal_cert.py)

`Warpdrive.Cert.certContract : CertContract View.check` says: if the checker accepts a **view**, one
channel and what its roles do with it, under a **policy**, the hardware assumptions it may use, then in
every interleaving, for all loop trip counts and all branch outcomes,

- `RaceFree`: two conflicting accesses to one slot, in different epochs or on opposite sides, are ordered.
  The earlier one is also complete: its `tcgen05` waits, proxy fence, bulk-store wait or byte count come first.
- `Leased`: every access and every return names a lease its lane holds, and only a wait can block.

```python
from attn_gym.warpdrive import certify

report = certify.check_kernel(kernel)  # a kernel traced in this process (compile it uncached)
print(report.describe())
report.lean  # the generated module: one `Certified` theorem per proved or conditional channel
```

The emitter turns the trace into one `View` per channel, and Lean evaluates `View.check` in its kernel
(`decide +kernel`, no `native_decide`). Nobody writes Lean for a kernel. Nothing runs at launch or on a cache hit.
An uncached compile keeps a compressed copy of the kernel's IR for the emitter to read, which takes 40 to 110 ms.

## What a verdict means

| Status | Meaning |
| --- | --- |
| `proved` | `Certified {}` holds for the traced channel: no hardware assumption of `Policy`, only the [premises of every channel](#premises-of-every-channel). |
| `conditional` | It holds if what the verdict names is also true: a [hardware assumption](#premises-a-verdict-names), which the theorem states as its policy, or something the trace cannot show, e.g. `mma passes the raw views it takes only to MMAs`. |
| `refused` | The checker stopped at the operation named, with its role and source line. Either a bug or a shape the checker cannot follow, such as the same fence written in both arms of an `if`. |
| `uncovered` | The model does not describe the channel; the verdict says why. |

There is **no verdict for a kernel**. A view holds one channel, so a skipped channel neither weakens nor
strengthens another's theorem. `Report.boundaries` lists what no theorem speaks about: raw roles, TMEM
accesses that no channel hands over or that are only raw views, unbound buffers, and storage shared by
several channels. **Read it with the verdicts**: two rings over one buffer can both be `proved` while
nothing orders one against the other.

## What is modeled

- Any number of open leases per side, returned in any order, with loop-carried leases.
- Joined and rotating sides, spans, `peek`, `retire` and `consume_unread`.
- Clusters: who pays which word, multicast and pair fills, the word that counts each copy's bytes, and
  the scopes `cta`, `cluster` and `cluster_smem`. Generic SMEM order crosses CTAs only through a
  wide enough signal.
- The [fence rules](Warpdrive/FenceRules.lean), the table `fences.py` uses: `smem_async`, `tmem_store`,
  `tmem_load`. Bulk-store commit and wait groups are added here.

### Guarded previews

A `peek()` waits for the next full stage without advancing the cursor. Its adopting `wait()` advances
that cursor once. The emitter represents the pair by one consumer take at the peek, so reads before
the adopting wait already owe completion at release. A loop may adopt a preview and leave the next one
for the next trip or for a wait after the loop.

In `gdn_bprop.state` three branches of the MMA role touch the stage under `has_state`: peek and read,
read again, then wait, read and release. The trusted emitter groups consecutive arms in the channel
projection only when the IR shows sibling `scf.if` operations in the same parent block testing the
**same SSA value** with the **same arm**. This preserves operation order. The two outcomes are one
complete lease or no lease.
Different guards, opposite arms and branches without IR evidence stay independent.

A branch or loop must leave a preview pending exactly when it had one on entry. If the emitter cannot
establish that invariant, it keeps the preview take separate from the wait, with no handle to return it.
Lean checks both branch outcomes, every loop invariant and an empty lease list at role exit. It refuses
the unmatched take or an access or return without its lease. This is a check on the view, not a proof
of progress or of the IR translation.

### Non-bulk copies

`Ring(n, CpAsync, Threads)` publishes the issuing lane's prior `cp.async` copies to a successful acquire
`mbarrier.try_wait` in the same CTA. Each lane sends one `cp.async.mbarrier.arrive.noinc` ticket, even
if it issued no copies. The word counts lanes, not copies, warps or bytes. The arrival is asynchronous, but
its SMEM writes use the generic proxy. `Agent.cpAsync` distinguishes those writes from `st.shared`, which
this mechanism cannot publish even if the policy allows `asyncRelay`. The default policy gives no relay of
prior acquires. `Warps` readers need `electedLane` for their return; an MMA or a TMA store cannot read the
stage through the async proxy. The checker refuses such a channel (`View.copySides`), and so does the guarantee:
`pairRequires` asks for a proxy fence between the copy and an MMA read, a TMA read or a TMA write, and by `Protects.fenced` a
fence in the copying lane does not complete a copy that may still be in flight (`copy_not_proxy`). See PTX ISA 9.5 [§8.9.1.1](https://docs.nvidia.com/cuda/archive/13.5.0/parallel-thread-execution/index.html#program-order-async-operations),
[§9.7.15.16.18](https://docs.nvidia.com/cuda/archive/13.5.0/parallel-thread-execution/index.html#parallel-synchronization-and-communication-instructions-cp-async-mbarrier-arrive)
and [§9.7.15.16.19](https://docs.nvidia.com/cuda/archive/13.5.0/parallel-thread-execution/index.html#parallel-synchronization-and-communication-instructions-mbarrier-test-wait-try-wait).

## Premises

### Premises a verdict names

A channel that rests on one of these is `conditional`, and its verdict carries the name. The first four are
flags of `Policy` in [Spec.lean](Warpdrive/Cert/Spec.lean). The default policy `{}` has none of them, and the
emitted theorem states the ones it uses: `Certified {asyncRelay := true, mmaReuse := true} ch_ab.view`.
The emitter turns on only flags the checker refuses the channel without. Counts are of the 140 conditional
channels [below](#coverage).

| Premise | Status | Channels |
| --- | --- | ---: |
| `async_relay`: an asynchronous signal (a TMA byte count, `tcgen05.commit`, `cp.async.mbarrier.arrive`) also carries what its issuer had observed. | **Hardware assumption that PTX contradicts for a byte count or a non-bulk copy arrival.** §8.9.1.1: a complete-tx "is ordered only with respect to the memory operations performed by the same asynchronous instruction, and in particular it does not transitively establish ordering with respect to prior instructions from the issuing thread" ([OrderAudit.md](OrderAudit.md), X2). That sentence is not about `tcgen05.commit`, but we know of none that gives the relay for it either. | 67 |
| `elected_lane_sync`: `bar.warp.sync` orders the accesses and fences of a warp's lanes before the arrival of its one elected lane. | Assumption, for every channel with a `Warps` side. The view gives each lane its own signal, but `_End._arrive` runs `sync_warp()` and one lane arrives. PTX ISA 9.5 §8.9.4 does **not** list `bar.warp.sync` as synchronizing ([FenceContract.md](FenceContract.md), elected lane). [WarpReturn.md](WarpReturn.md) proves the return only under `Ptx94.Laws`, which assumes it too. | 53 |
| `mma_reuse`: MMA completion orders its SMEM reads before a later write, generic or TMA, and a completed fill is visible to an MMA. | Hardware assumption, wider than in [FenceContract.md](FenceContract.md), which has only the generic write. | 66 |
| `wait_st`: `tcgen05.wait::st` completes an earlier load of the same lane if a store came between them. | Hardware assumption, the one [`alias.py`](../../attn_gym/warpdrive/alias.py) makes. FA4's score slots need it. | 6 |
| `tma_fill_unverified`: a copy fills each stage and completes its FULL barrier with the declared bytes. | Named unless the TMA check verified every fill of the channel. The check does not run on the layer's own cluster and CLC rings. A producer that issues no copy lands here. | 30 |
| `raw_buffer`: a tensor from `self.buffer()` or a `CpAsync` ring is used only as the accesses under the channel's handles say. | Named when a role that binds the channel, or the kernel before its roles run, takes the tensor of a buffer that may overlap the channel's, and the IR does not show [every access inside a lease](#whole-buffer-tensors). The verdict lists the accesses not shown. | 12 |
| `mma_extent`: an MMA whose descriptor starts in a stage reads nothing outside that stage. | The author. The scan shows where the descriptor starts; the IR does not say how far the MMA reads from there. Named for every channel whose stage an MMA reads through a tensor of `self.buffer()`. | 57 |
| The others name a role and what it must do, e.g. that it only loads from a stage it does not annotate, that an MMA role passes raw views only to MMAs, or that a TMEM slot is the one of the stage held. | The author. | 48 |

**What strict PTX leaves.** Without `async_relay`, happens-before (`HB`) has no path through an asynchronous
effect: only a TMA fill's own bytes precede its count, only prior non-bulk copies precede their noinc arrival,
and only an MMA's own accesses precede its commit. So the
checker orders two accesses of one side that conflict across laps only if some lane of the other side returns
the stage with an ordinary arrival. (Two thread accesses of one lane need no such return. The checker asks for
it anyway, since every role has at least a warp.) That fails for:

- stores by readers on successive laps of a `CpAsync` ring (`copy_not_relay`);
- the stores of two lanes in `Threads → Umma` (`async_relay_operands`), and FA4's score slots, which two reader
  lanes overwrite (`async_relay`);
- every `Tma → Umma` ring, even with one lane per side: a refill follows the *completion* of the previous fill
  only through the MMA role's wait, which its commit does not carry (`async_relay_refill`).

These channels are not known to be broken. PTX does not justify them.

### Whole-buffer tensors

`self.buffer("X")` returns a tensor over every stage, and its accesses leave no event in the trace.
[`raw_use.py`](../../attn_gym/warpdrive/raw_use.py) finds them in the kernel's IR: it follows the buffer's address to
every instruction that takes it. The access is shown to be in a lease if

- the address is `h.index * stage_stride` plus an offset that keeps every byte of the access in that stage's own
  `stage_bytes`, for a handle `h` of this channel, or for one of several handles on the arms of a branch. Bytes that pad
  a stage to its stride are outside it: another buffer may use them. The stage of a single-stage channel runs from the
  tensor's pointer to its layout's end. For an MMA descriptor this covers only where it starts, and the channel names
  `mma_extent`;
- the instruction stands between that handle's wait (possibly a [preview](#guarded-previews)) and its release.
  A TMA fill must also complete on that handle's FULL barrier.

A shown access joins the operations of its handle in the view, so Lean checks its fences like those of an
annotated one. One that is not shown keeps the premise. So does anything the scan does not know: an operation outside
its tables, an address it cannot follow, or a kernel without IR. The scan is part of the trusted emitter.

On a `CpAsync` ring it also follows unannotated stage views, even if nobody calls `self.buffer()`. It recognizes
CuTe's `simt_async_copy` from GMEM, including the one-element `local_tile` destinations in GDN, and inline
non-bulk `cp.async`. It checks the full destination extent, including bytes zero-filled on a tail. A generic
producer store under the lease is refused; unknown accesses keep a premise. No proof covers the copied values.

**Offsets have to be bounded.** The scan does not assume that a coordinate is in range. It computes the exact range of
each integer ([`int_range.py`](../../attn_gym/warpdrive/int_range.py)) from constants, remainders, masks, trip counts and
the branches around the access. The offset is the sum of all terms but `h.index * stage_stride`, so `h.index + tid // 32`
or two small terms that add up past the stage are not shown. Three cases need more than a sum of ranges:

- **Swizzles.** A layout's swizzle applies to the offset from the tensor's first element, so only an offset that is a
  multiple of the swizzle's period is known to stay put. Any other address may be anywhere in its swizzle block, as may
  one that an XOR moved, and the access has to stay in the stage from the block's last byte.
- **A thread's part of a tensor** (`partition_S`, `partition_D`, an MMA's `partition`) is inside the tensor only if every
  value of every thread is inside the tile and whole tiles fill the tensor. Otherwise the part has no bound.
  - *Inside the tile.* A copy's atom may have more threads or values than the copy was asked for, and CuTe then widens the
    layout past the tile. So the scan reads the tiled layout of the side that is partitioned (`layout_src_tv_tiled` or
    `layout_dst_tv_tiled`) from CuTe, not `layout_copy_tv`. An MMA has to be one atom with no permutation
    (`permutation_MNK` is `[_;_;_]`), and its values have the layout that CuTe gives for the operand (`layout_a_tv_tiled`).
  - *Each mode by itself.* CuTe splits each mode of that layout over the modes of the tile, and those over the modes inside
    a mode of the tensor. A thread's and a value's coordinates then add up in each of them with no carry: in a tile of
    `(4, 2)`, thread 3 and value 1 of `(4, 2):(1, 2)` are at coordinate `3 + 2` of the first mode, though `5 < 8`. So the
    scan splits them as CuTe does and requires the last coordinates in every mode to add up to less than its size. A split
    that is not exact has no bound.
  - *No strided mode of size 1.* Threads that go on past the end of the tile into a last mode of size 1 move by its stride,
    but the tiled layout gives them stride 0. So a tile that has a mode of size 1 with a nonzero stride, in any position,
    has no bound. CuTe gives stride 0 to a mode of size 1 in a tile written as a shape.
  - *Whole tiles.* CuTe rounds their number up: 24 threads over 32 elements get two tiles, 48 elements. This is also
    checked for each mode inside a mode of the tensor.
- **A loop index** is below the loop's end only if one more step does not wrap. With a step above 1, an end near
  `2**31`, or an unknown one, leaves the index with no bound.

**Integers have the width and sign of their type.** A range is of the value the hardware computes: constants, divisors and
shift amounts are wrapped to their width, `extui` reads its operand as unsigned, and `trunci` drops the high bits. A result
that may wrap differently for different operands can be anything. Addresses are sums modulo 2**32, and such a sum stands in
for a dividend only where both are shown to be the same number.

**Loops are followed to a fixpoint.** A pointer that some trip may take from another buffer is lost: every buffer it may
point into gets an access that proves nothing. One that moves inside its buffer is bounded by its step and the trip count.

**Inline PTX is parsed into statements**, whatever whitespace or comments separate their parts. Code with a branch,
a predicate operand or an operand that is read and written is unknown, as is any instruction outside the tables.

**An index past the end of an unbound buffer is silent.** The scan reports the accesses of the buffers that a channel's
stages may overlap, by name. If no channel binds Z, `z[n, 0]` with `n` out of range can land in X, and X's channel is still
`proved`; `Report.boundaries` does not mention Z either. Bounds of such an access rest on its author.

The scan assumes the launch that `launch_config` does: `tid.x` is below the kernel's thread count, `tid.y` and `tid.z` are
0, and a CTA's rank is below the cluster's size. Outside the buffers scanned above, an indexed `h.data` still
rests on its author for coordinates in range.

**The 12 that remain:**

| Channel | Access not shown |
| --- | --- |
| `fa4_bwd` `q`, `do`; `fa4_bwd_2cta` `k`, `v` | A role that does not bind the channel writes a buffer that overlaps it. |
| `fa4_fwd`, `fa4_fwd_clc_pair` `epi` | The copy's layout has a stride known only at run time. |
| `kda_summary` `exchange` | Inline PTX in `cg0` outside its leases. |
| `kda_bprop_summary` `tinv`, `a` | Tile and copy addresses the scan cannot place in a held stage. |
| `kda_bprop` `decay` | Read outside every lease and by roles that do not bind it. |
| `kda_bprop_summary` `kk` | Indexed with another ring's stage, which holds only because the two advance together. |
| `kda_bprop_summary` `dout` | Read and written by a role that does not bind it. |

### Premises of every channel

These hold behind `proved` too, and no verdict repeats them.

| Premise | Discharged by |
| --- | --- |
| `Grant`: a wait that passes has observed the close of every lane it awaits. | Proved for roles coupled to their barrier words; see [below](#grant). **Still a premise:** that the emitted PTX runs that machine, and that a fill's declared bytes are the ones that land. |
| The view is what the kernel does. | The emitter, **trusted**. `test_models` checks it on small kernels, broken ones included; no proof covers it. It writes each lane of a TMA or MMA role as issuing and signalling, where one elected lane does. It reads whole-buffer accesses [from the IR](#whole-buffer-tensors). |
| Annotations are true: an annotated access has the declared direction, agent and columns. | The author. Where a role annotates nothing, the emitter assumes the accesses its mechanism and declared fences allow. |
| **No view outlives its handle.** `h.data` or `h.view()` kept past the `with` block, or a pointer taken from it, is used only while the handle is open. | The author. This is a limit of any trace: once Python has handed the tensor out, a later load or store through it leaves no event. A reader that keeps `h.view(read=True)`, releases, and then writes through it is `proved`. Only a check of the emitted PTX, where every access is an instruction, can close it. |
| A verified fill writes the stage its handle holds. | The author. The TMA check reads barriers and byte counts, not destinations. |

### Grant

`Step.take` assumes `Grant`. [Compose.lean](Warpdrive/Cert/Compose.lean) proves it for the same roles run against
explicit barrier words (and [Tier 2](Tier2.md) derives it directly from emitted PTX for channels `wdcheck` verifies).
In that machine a wait polls one word with its lane's own stage and parity (`RingFifo.advance`) and passes as
`RingFifo.Barrier` says. A close sends an arrival, which lands at any later time, in any order. A word counts
anonymous arrivals, and its phase completes at the programmed count. No step mentions an epoch or
another lane's progress.

```lean
theorem reach_cert (W : Wired V) (C : Counted V size) (r : Reach V B size st) : Cert.Reach V st.run
theorem every_take_granted (W : Wired V) (C : Counted V size) (r : Reach V B size st) :
  ∀ x ∈ st.run.tr, ∀ sd, x.act = .take sd → Grant V (st.run.tr.filter (·.time < x.time)) sd x.who x.epoch
theorem coupled_race_free (W : Wired V) (C : Counted V size) (ok : V.check P = true) (r : Reach V B size st) : …
```

They hold for every depth, seat, lane count, rank, interleaving and order of deliveries, under two hypotheses:

- `Wired V`: a finite condition on the channel's tables. Rotations divide the depth, a role has one seat per side, and
  every rank that a role signals signals it back. `unheard` shows a grant that fails without the last one.
- `Counted V size`: each word is programmed with the number of its payers. `counted_programmed` and
  `counted_arrivals` derive it from [`arrivalContract`](ArrivalContract.md); `miscounted` shows a grant that fails
  without it.

`test_shipped_words_are_wired` checks both for every view of the 19 kernels, 167 in all, against the counts that the
host programs. The exception is a TMA fill's word: the host programs one ticket and the bytes, and the machine counts
fills. Two CTAs that fill one word are two payers there, so the step from "all bytes landed" to "both fills landed" is
the byte-count premise.

**What stays outside.** The machine is a model. These links are not proved:

- The emitted PTX implements it: each poll, arrival, count and cursor. That is a check of the PTX, not of the trace.
- `bar.warp.sync` and `elect.sync` hold the elected lane until every lane of its warp arrives. This is about time only.
  That the arrival also carries the other lanes' memory order is `elected_lane_sync`.
- A view closes a TMA lease before its bytes land. The hardware may finish the copy before the lanes get there.
- Liveness: a wait that never passes satisfies every theorem here.

[Grant.lean](Warpdrive/Cert/Grant.lean) keeps the step they share, `grant_of_words`, and the lemmas for one word of
[`phaseContract`](PhaseContract.md) and one ring of [`ringContract`](RingContract.md).

## Not claimed

- Liveness. A dropped return hangs and does not race. The checker still refuses it when the loop leaks a lease;
  a producer's `retire` in its place, which signals nothing, is accepted.
- Order between accesses of **one side in one epoch**: joined roles, the lanes of a role, or one lane that stores a
  stage and then bulk-stores from it. A fence missing there is not refused.
- Loads and stores by a role that signals with `tcgen05.commit`. One elected lane commits, so they are `uncovered`.
- `tcgen05` `before`/`after_thread_sync` fences, which `ptx_check.check_tcgen05_sync` and
  [`wdcheck`](Tier2.md) check on the PTX.
- TMEM regions with fewer slots than their ring has stages, buffers of one channel whose stages overlap crosswise,
  and spans whose loop goes on after the last signal.
- Named barriers, exclusive consumers, `external=` sides, overridden counts, and channels whose barrier
  pointer leaves the layer. These, and the line above, are `uncovered`.
- Payload values, bounds and lowering to PTX.

**Issue 1304 shows the limit.** The checker refuses a missing `wait::ld` on every channel that carries TMEM.
But the three handoffs that PR fixed in `gdn_bprop` take TMEM as raw views and signal through raw barriers.
They appear under `Report.boundaries`, so reverting the PR would **not** be refused. Annotating those views
(`tmem.access`) on a managed channel would bring them in.

## Coverage

Tier 1 accepts **154/154 internal managed channels (100%)**, or **154/176** channels overall, across 19
kernel configurations traced on CPU. The 22 uncovered channels all use explicit escape hatches: 10
`external=` sides, 10 raw barrier pointers (`barrier_ptr`) and 2 count overrides.

`test_shipped_kernels` pins every channel's status and
whether it needs `async_relay`, and checks that no channel assumes a flag it does not need. Before the
assumptions were named, 93 of these channels were `proved`; 14 are now. Timings are the historical pre-rebase measurements.

| Kernel | Channels | Proved | Conditional | … on `async_relay` | Refused | Uncovered | Lean (s) |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| `gemm` | 2 | 1 | 1 | 1 | 0 | 0 | 0.38 |
| `pgemm_clc_pair` | 5 | 2 | 3 | 1 | 0 | 0 | 0.67 |
| `fa4_fwd` | 6 | 1 | 5 | 3 | 0 | 0 | 0.99 |
| `fa4_fwd_clc_pair` | 9 | 2 | 7 | 3 | 0 | 0 | 1.34 |
| `fa4_bwd` | 11 | 0 | 11 | 7 | 0 | 0 | 1.06 |
| `fa4_bwd_2cta` | 13 | 0 | 12 | 8 | 0 | 1 | 1.24 |
| `sparse_mla` | 13 | 3 | 8 | 4 | 0 | 2 | 1.18 |
| `gdn_bprop` | 16 | 0 | 14 | 6 | 0 | 2 | 1.26 |
| `gdn_bprop_summary` | 11 | 1 | 10 | 8 | 0 | 0 | 1.14 |
| `gdn_prefill` | 16 | 2 | 6 | 2 | 0 | 8 | 1.00 |
| `gdn_recompute` | 6 | 0 | 6 | 2 | 0 | 0 | 0.67 |
| `gdn_summary` | 6 | 0 | 6 | 4 | 0 | 0 | 0.77 |
| `gdn_tinv` | 4 | 0 | 4 | 1 | 0 | 0 | 0.56 |
| `kda_bprop` | 19 | 2 | 15 | 5 | 0 | 2 | 1.51 |
| `kda_bprop_summary` | 9 | 0 | 9 | 5 | 0 | 0 | 0.95 |
| `kda_prefill` | 10 | 0 | 7 | 2 | 0 | 3 | 0.92 |
| `kda_prep_prefill` | 5 | 0 | 5 | 1 | 0 | 0 | 0.69 |
| `kda_recompute` | 8 | 0 | 4 | 2 | 0 | 4 | 0.62 |
| `kda_summary` | 7 | 0 | 7 | 2 | 0 | 0 | 0.69 |
| **Total** | **176** | **14** | **140** | **67** | **0** | **22** | |

**Changes since the pre-rebase survey** (12 proved, 136 conditional, 1 refused, 27 uncovered):

- GEMM `acc` is proved: the epilogue drains loads before releasing the stage (#1351).
- GDN prefill `v` is no longer refused: readers fence before the TMA refill (#1323). It still needs
  `tma_fill_unverified`. Its `beta` ring is proved: the IR places the copies under the `CpAsync` lease (#1372).
  GDN backward uses the same copies but also waits on a raw EMPTY pointer to read dBeta, so `beta` remains uncovered.
- KDA backward `beta` (#1353) and KDA summary `raw`, `exchange` and `beta` (#1385) moved from uncovered to conditional.
- GDN backward `state` is [conditional](#guarded-previews) on `mma_reuse`, `mma_extent` and `tma_fill_unverified`.

The most common premise about a role, that it "only loads from the stages it does not annotate", goes away
once the role calls
`h.access(read=True)`. `kda_prep` needs a CUDA context to trace and is not in the table.

A wider sweep, not in the tests, ran 129 configurations: every GDN and KDA one in `test_wd_sync.KERNELS`, plus
the other GEMM and FA4 schedules, the decode kernels and the Qwen megakernel. Of 1,341 channels, 1,000 were
accepted, 341 uncovered and none refused. It ran before the assumptions were named and was not repeated, so
its split into proved and conditional no longer applies.

## Mutations

Every wait, return and fence of every proved or conditional channel is dropped in turn, and an access is
added after every return. The checker gets every assumption, so a refusal does not rest on a missing one.

| Mutation | Must refuse | Refused | Redundant, still accepted |
| --- | ---: | ---: | ---: |
| Dropped wait | 586 | 586 (100%) | – |
| Dropped return | 583 | 583 (100%) | – |
| Access after return | 583 | 583 (100%) | – |
| Dropped `fence.proxy.async` | 90 | 90 (100%) | 52 |
| Dropped `tcgen05.wait::st` | 31 | 31 (100%) | 37 |
| Dropped `tcgen05.wait::ld` | 30 | 30 (100%) | 26 |
| Dropped bulk-store commit or wait | 40 | 40 (100%) | 46 |

A redundant fence is one that this channel does not depend on: it serves another channel, or a later wait
or group commit covers the same accesses. The test decides which fences are redundant with its own walk of the operations, which shares
the fence table with the checker but no code, and requires the two to agree on every fence.

These edit the view, so they test the checker and not the emitter. `test_models` tests the emitter, on small kernels
with a missing fence, a read before the wait, a load after the release, shared TMEM columns and so on.
`test_guarded_peek` tests repeated guards with and without whole-buffer reads, changed read and wait
predicates, the opposite arm, a nested loop, missing IR and dropped previews, waits and returns.
`guarded_preview` checks the corresponding Lean branch shapes and a leak at role exit.

[Controls.lean](Warpdrive/Cert/Controls.lean) shows the statement itself can fail. Each mutant there reaches a
race or a stray access from the initial state, even with every assumption: `dropped_wait`, `late_access`, `dropped_proxy_fence`,
`dropped_load_wait`, `dropped_store_wait`, `dropped_bulk_wait`, `ownership_hole`, `narrow_scope` (issue 1227),
`wrong_target`, `wrong_word`, `elected_commit`, `copy_not_store`, `copy_not_proxy`, `issuer_reuse`, `store_then_load`, `older_group_open` and
`newer_group_open`. In `issuer_reuse` an MMA role reuses its own stage with no consumer to wait for.
`contract_discriminates` refutes the contract for a
checker that skips the fences. `held_twice` reaches a second lap with two leases held and returned out of order, and
`detours_reached` a retired lease, both arms of a branch and a bulk wait.

Each flag of `Policy` has a control on one fixed view, which checks with the flag and reaches a race without it:
`async_relay`, `async_relay_operands`, `async_relay_refill`, `copy_not_relay`, `elected_lane`, `mma_reuse`, and `wait_st` with
`load_then_store`.

[ComposeControls.lean](Warpdrive/Cert/ComposeControls.lean) runs the coupled machine: `wraps` completes three laps on two
CTAs with arrivals landing out of order. `laps_with_accesses` runs two laps of a view that checks under `{}`, with stores,
bulk stores, fences, both arms of each branch and a retired lease, and applies `coupled_race_free` to a bulk store and the
next lap's store to its stage. `copy_tickets` runs a noinc handoff; `copy_two_warps` checks 64 tickets.
`miscounted`, `copy_miscounted` and `unheard` each break one hypothesis and reach a wait that passes without its grant.

## Run

```sh
cd formal/warpdrive && PATH=$HOME/.elan/bin:$PATH lake build && cd ../..
PATH=$HOME/.elan/bin:$PATH pytest -n 6 test/warpdrive/test_formal_cert.py
```

`certContract`, the grant lemmas, the coupled theorems and every control use only `propext`, `Classical.choice` and `Quot.sound`;
`test_contract_axioms` checks this. The FA4 rows need `flash_attn`, which the `tests` extra omits on aarch64.

## Review this first

1. `Policy`, `Follows`, `HB` and `Protects` in [Spec.lean](Warpdrive/Cert/Spec.lean): are these the races that matter,
   and does `HB` under `{}` claim nothing beyond §8.9.1.1 and X2?
2. `_payload`, `_body`, `_fills`, `_raw_buffers` and `_descriptors` in the emitter, all of `raw_use.py` and
   `int_range.py`, and the layouts that `kernel_ir.tiled_layout` has CuTe compute: a missed access, or a range that
   is too narrow, is the way to a false `proved`.
3. `_unmodeled`: anything it lets through must be modeled.
4. `Step`, `Wired` and `Counted` in [Compose.lean](Warpdrive/Cert/Compose.lean): is this what the barrier words do?

## Step 2a (pending re-review)

Changed after the [final sign-off](#final-sign-off). An independent review of `b14346ee` required changes to the scan; the
[fixes](#fixes-after-the-step-2a-review) are not re-reviewed. `Spec.lean` changes only in docstrings.

- **`raw_buffer`: 81 channels before, 10 after.** The emitter reads whole-buffer accesses
  [from the IR](#whole-buffer-tensors). `RAW_ANYWHERE` in the tests lists 13 accesses outside a lease, each still
  `conditional`; the 7 of `RAW_IN_LEASE` are `proved`.
- **The first version of that scan gave false `proved` verdicts**, now closed. A review found three: a store after
  release whose PTX has a tab after the mnemonic, a stage index plus `tid >> 5`, and a pointer that a loop assigns from
  another buffer. An audit found more of each kind, e.g. predicated moves, unpacked 64-bit addresses, offsets with no
  bound, truncated integers, and stores wider than what is left of the stage. The scan now [bounds every offset and
  follows loops to a fixpoint](#whole-buffer-tensors). `MAY_LEAVE_STAGE` (13) and `AFTER_RELEASE` (11) in the tests are
  `conditional`, and the 4 of `STAYS_IN_STAGE` are `proved`. No shipped kernel's verdict or `raw_buffer` count changed.
- **A second review found three more false `proved` verdicts**, now closed: a quotient of a zero-extended negative i32, taken
  as a quotient of the i32; a divisor that wraps in i32, used unwrapped; and a store into the padding between stages, or past
  a single stage that starts at an offset. Ranges now [follow each type's width and sign](#whole-buffer-tensors), and an
  access has to end within its stage's own bytes. The tests add 8 uses to `MAY_LEAVE_STAGE`, 4 to `STAYS_IN_STAGE`, and
  the 8 of `STAGE_EDGES`. Again no shipped kernel's verdict or `raw_buffer` count changed.
- **`mma_extent`** is a new name for something the scan had assumed silently. All 56 channels were already `conditional`.
- **Verdicts moved.** `gdn_prefill` `gate` and `kda_bprop` `da_diag` are `proved`, `gdn_prefill` `v` is
  [`refused`](#coverage), and `gdn_bprop` `v` and `kda_bprop` `raw` now need `async_relay`, because their generic
  reads are visible.
- **`Grant`** is [a theorem](#grant) about roles coupled to barrier words. The sign-off's "open `Grant` binding"
  is now the step from that machine to the PTX.
- **From the sign-off's open list:** the docstrings of `Follows` and `HB`, and `issuer_reuse` in
  [Mutations](#mutations).

### Fixes after the Step 2a review

The review of `b14346ee` found four more ways to a false `proved`, each with an access that leaves its stage. All four are now
`conditional` on `raw_buffer`.

1. **A digit of a coordinate.** `4 * k % 7` was taken for a multiple of 4. It is a multiple only of the largest power of two
   that divides both 4 and 7.
2. **A thread's part of a tensor that whole tiles do not fill** was taken to be inside the tensor: 24 threads over 32
   elements, 8 over 12, `(8, 3)` over `(8, 4)` and `(3, 8)` over `(4, 8)`.
3. **An access longer than its alignment, from an XORed address.** The scan added its length to the address before the
   XOR. It now adds it to the end of the XOR's block.
4. **A swizzled tensor that starts inside a swizzle period.** The scan compared the address with the period, and not the
   offset in the tensor.

A loop index with a step above 1 may also wrap near `2**31`, which the scan did not consider. `laps_with_accesses` is new: before
it, no control applied `coupled_race_free` to a run with accesses.

`test_models` has 8 new uses that are now `conditional` and were `proved` at `b14346ee`, and 8 like them that stay in their
stage and are `proved` in both. No shipped kernel's verdict changed, and `raw_buffer` is still named by 10 channels.

### Parts that leave their tile

A review of `a817b00e` found two more ways to a false `proved`, a review of their fix, `0dd32572`, a third, and a review of
that fix, `90a53b32`, a fourth. In all four, the scan [took a part to be inside its tile](#whole-buffer-tensors) when it was
not. All are now `conditional` on `raw_buffer`.

1. **A permuted MMA.** A permutation can put an atom's values anywhere, e.g. `(128, 2):(1, 256)` or `256:2` on M of a
   256x128x16 MMA on two CTAs, whose last value of A is then past the `(256, 16)` tensor.
2. **An atom with more threads or values than its copy.** A 128-bit copy of i32 with 32 threads and 2 values each stores 4
   values per thread, past 64 elements. `stmatrix` with 16 threads over `(16, 4)`, and four-matrix `ldmatrix` with 4 values per
   thread over `(32, 4)`, leave their tensors likewise.
3. **Coordinates that add up past one mode of the tile.** The scan compared the last index in the tile with the size of the
   whole tile, as if a sum past one mode carried into the next. CuTe does not carry. Over a `(4, 2):(2, 1)` tensor of 8
   elements with the tile `[4:1;2:1]`, the layout `(4, 2):(1, 2)` reaches element 10, and `(2, 2):(3, 1)` element 8. Over
   `(8, 2):(2, 1)` with `[8:1;2:1]`, `((2, 2), 2):((6, 2), 1)` reaches element 18 of 16. The same happens in the modes inside
   a mode of the tensor: `(2, 2):(3, 1)` with the tile `[8:1;1:0]` over `((4, 2), 1):((2, 1), 1)` reaches element 8 of 8. There
   the number of tiles was also rounded up unseen: tiles of 4 over `((6, 4), 1):((4, 1), 1)` reach element 31 of 24.
4. **A tile with a strided mode of size 1.** Threads that go on past the tile move by that mode's stride, but the tiled layout
   that the scan reads gives them stride 0. Over an `(8, 1):(1, 8)` tensor of 8 elements with the tile `[8:1;1:1]`, thread 1 of
   `(2, 1):(8, 0)` is at element 8. Over `8:1` with `[(2,1):(4,8)]`, thread 1 of `(2, 1):(2, 0)` has elements 8 to 11. With the
   tile `[8:1;1:0]` both threads of the first layout are at element 0, which stays `proved`.

`PARTS` in the tests has 7 parts of the first two kinds, which were `proved` at `a817b00e`, 5 of the third, which were
`proved` at `0dd32572`, and 2 of the fourth, which were `proved` at `90a53b32`. It has 8 like them that stay inside and are
`proved` before and after. No shipped kernel's verdict changed, and `raw_buffer` is still named by 10 channels.

## Changes since the review

Each blocking item from the first review below, by number. All five are closed; see the [final sign-off](#final-sign-off).

1. `Warps` seats: `Policy.electedLane`. Without it a `warps` close orders nothing, and the verdict names
   `elected_lane_sync`.
2. `asyncRelay`: `HB` takes a `Policy`, and without the flag no path crosses an asynchronous effect. The review
   counted 45 of 112 channels with a cross-lane clash; 65 of 149 need the flag, because `Tma → Umma` refills need it
   on one lane too. `mmaReuse` and the `wait::st` rule are flags as well.
3. Unverified fills: `tma_fill_unverified` is a premise, so `RefilledRing(None)` is `conditional`.
4. `self.buffer()`: `kernel.buffer` records calls by a role that binds the channel, and calls before the roles run;
   both name `raw_buffer`. A view kept past its `with` block stays invisible and is listed above.
5. `Grant`: open for every channel at that revision; [Step 2a](#step-2a-pending-re-review) came later.

Also: `test_contract_axioms` covers every control, and controls reach `retire`, both arms of a branch and a bulk wait.

After the sign-off (accepted on independent SpecReview re-review at `b15ee2fc`): `Protects.fenced` holds of synchronous accesses only, and `pairRequires` covers
copies to the async proxy ([non-bulk copies](#non-bulk-copies)). Both make `RaceFree` stronger. The checker is unchanged.

## Review record

### Final sign-off

- **Verdict:** accepted for [traced role-program channel model; explicit `Policy` flags; trusted emitter; open
  `Grant` binding; grade M].
- **Revision:** `e28d4196`, one commit after the re-review's `3ce4b241`; Lean 4.19.0. It changes `Spec`, `Proof`
  and `Controls`, not the checker or the emitter.
- **Reviewer:** an independent agent, not the proof author, following [SpecReview.md](SpecReview.md).
- **Closed:** the re-review's one blocking item. `Follows`, `HB.po` and `HB.trans` are the ones it required: an
  asynchronous signal precedes nothing in its lane, and no path passes through an asynchronous effect, with or
  without `asyncRelay`. The control `issuer_reuse` reaches the witness's race on `solo` under `Policy.all`.
  Added to the statement of `3ce4b241`, the same control fails to build under `Policy.all` and under `{}`: the old
  `HB` ordered the pair. The checker refuses `solo` under both.
- **Checked:** `lake build` passes, also with every `Cert` module rebuilt from source. `certContract` and
  `issuer_reuse` use only `propext`, `Classical.choice` and `Quot.sound`. No `sorry`, `native_decide`, `axiom`
  or `implemented_by` under `Cert/`. `pytest -n 6 test/warpdrive/test_formal_cert.py`: 62 passed, 4 skipped, so
  the emitted theorems still build and no verdict moved for the 15 kernels traced here.
- **Not blocking:** the docstrings of `Follows` and `HB` in `Spec.lean` still describe `asyncRelay` as it was:
  with the flag, a signal is also preceded by its lane's earlier synchronous steps, and still no path passes through
  an effect. [Mutations](#mutations) does not list `issuer_reuse`. Still open from the first review: a conditional
  theorem keeps its premises about roles in the module comment, and the FA4 rows skip without `flash_attn`.
- **Not reproduced:** as in the re-review: the four FA4 rows, and so the totals of the coverage and mutation
  tables; the 129-configuration sweep; `kda_prep`.

### Re-review

- **Verdict:** changes required. Items 1, 3, 4 and 5 of the first review are closed. Item 2 is closed except
  for two edges of `HB` that this page does not name. A narrowing of `Follows` and `HB` removes both, and
  no verdict moves.
- **Revision:** `c4b17263` (statement, checker, emitter and tests); Lean 4.19.0.
- **Reviewer:** an independent agent, not the proof author, following [SpecReview.md](SpecReview.md).
- **Sources:** [OrderAudit.md](OrderAudit.md) X1a, X1b, X2, X4; `channels.py:_End._arrive`;
  `kernel.py:WarpSpecialized.buffer`; `certify.py:_fills`, `_raw_buffers`, `assume_policies`.
- **Closed:**
  1. `Warps`. `Syncs` and `View.seated` need `electedLane` for a `warps` seat, and `_arrive` elects a
     lane only for `Warps` and `Umma`. `elected_lane` checks one view with the flag and reaches a race without it.
  2. `asyncRelay` is a flag of the theorem. Without it no path enters an asynchronous signal from its lane's
     earlier operations or passes through an asynchronous effect. `async_relay`, `async_relay_operands` and
     `async_relay_refill` each vary it on one view; so do `mma_reuse` for `mmaReuse`, and `wait_st` with
     `load_then_store` for `waitSt`. §8.9.1.1 is quoted and the channels are counted.
  3. `RefilledRing(None)` is `conditional` on `elected_lane_sync` and `tma_fill_unverified`.
  4. Toy `Threads → Threads` rings, traced on CPU. `conditional` on `raw_buffer`: either side writing
     `self.buffer("X")` after its release, the same through a helper or through a declared overlap, and a
     tensor the kernel takes before or after `run_roles`. A role that binds nothing: `proved` with a boundary
     line. `h.data` kept past the `with` block: `conditional`, on a premise about that role which is then false.
     `h.view(read=True)` kept and written through after the release: `proved`, as Premises says.
  5. `Grant` is listed as open for every channel, and `ring_grant_single` as a statement about `counted`.
- **Blocking:**
  1. **`HB` orders more than this page says, with and without `asyncRelay`.**
     - *Under `{}`.* The first clause of `Follows` does not exclude an asynchronous signal as its *earlier*
       event, and `HB.trans` passes through a `close`. So an asynchronous effect precedes whatever its issuer
       does after its signal, though no wait observed the signal. X2 gives a byte count no such successor:
       it "is ordered only with respect to the memory operations performed by the same asynchronous
       instruction", and this page knows of no rule that gives one to `tcgen05.commit`. Witness, in scratch: in a reached
       trace of an MMA role with no consumer, hence with no synchronization edge, `Protects {}` holds from
       the MMA's TMEM write to the same lane's `tcgen05.st` one lap later. The checker refuses that view, and
       neither it nor its proof uses the edge.
     - *Under `asyncRelay := true`.* `HB.po` then orders any two events of a lane, and `HB.trans` passes
       through effects. The flag assumes that asynchronous effects are in program order: one `po` edge
       orders the pair above. `async_relay` says only that a signal carries what its issuer had observed.
     - *Required.* Make the first clause
       `e.async = false ∧ asyncSignal e = false ∧ (P.asyncRelay = true ∨ asyncSignal f = false)`, let `HB.po`
       take `Follows` alone and `HB.trans` take `f.async = false` alone. Tried in scratch: `certContract`,
       every control and the 112 theorems emitted for the 15 kernels traced here still build. The checker is
       untouched; 37 lines of `Spec`, `Proof` and `Controls` change. The witness then reaches a race under
       `Policy.all`; add it as a control. Otherwise name both edges under Premises, and `proved` is not PTX alone.
- **Checked, no finding:**
  - The other clauses under `{}`: `Syncs` is X4, the second clause of `Follows` and the guard of
    `HB.trans` are X2, `fenced` for `smemAsync` is X1a and `landed` is X1b. `mma` gates the two pairs that
    PTX has no rule for, and `published` every effect that its seat's signal does not complete.
  - `View.carries`. The new path needs no relay: a lane that holds the same stages every lap (`steady`,
    `same_lane`) waited for the earlier lease itself, and its two waits are in program order.
    `held_twice` and `turns 1`, whose TMA producer does not relay, check under `{}` only through it.
  - `#print axioms` on `certContract`, the 10 theorems of `Grant.lean` and all 43 of `Controls.lean`: at
    most `propext`, `Classical.choice`, `Quot.sound`. No `sorry`, `native_decide`, `axiom` or
    `implemented_by` under `Cert/`.
  - `lake build` passes. `pytest -n 8 test/warpdrive/test_formal_cert.py`: 62 passed, 4 skipped. The rows of
    the 15 kernels traced here reproduce: 7 proved, 104 conditional, 44 of them on `async_relay`, 26 uncovered.
- **Not blocking:**
  - "Changes since the review" still says "Not reviewed yet".
  - From the first review, still open: a conditional theorem keeps its premises about roles in the module
    comment, and the FA4 rows skip without `flash_attn` where they should fail.
- **Not reproduced:** the four FA4 rows (no `flash_attn` on this aarch64 host), and so the premise counts and
  the totals of the coverage and mutation tables; the 129-configuration sweep; `kda_prep`.

### First review

- **Verdict:** changes required. The Lean statement is closed and reads as this page says. The premise
  inventory and two verdict labels do not match it yet (blocking list below).
- **Statement revision:** `1ee76594` (`Spec.lean`), checker `edd359b2`, emitter `fd430c44`; Lean 4.19.0.
- **Reviewer:** an independent agent, not the proof author, following [SpecReview.md](SpecReview.md).
- **Sources:** `channels.py:_End._arrive`, `_signal`, `Handle._close`; `kernel.py:WarpSpecialized.buffer`;
  `protocol.py:Event`; [OrderAudit.md](OrderAudit.md) X2; [FenceContract.md](FenceContract.md), elected lane;
  [ArrivalContract.md](ArrivalContract.md), counts per mechanism.
- **Checked, no finding:**
  - `certContract : ∀ V, View.check V = true → Certified V` has no other hypothesis. `Local` gives every trip
    count and branch outcome, `Step` every interleaving, with `Grant` as the guard of `take`.
  - `#print axioms` on `certContract`, `ring_grant`, `ring_grant_single`, the phase and ring lemmas and all
    controls: at most `propext`, `Classical.choice`, `Quot.sound` (`grant_of_words` without choice). An emitted
    module (`gemm`) too. No `sorry`, `native_decide`, `axiom` or `implemented_by` under `Cert/`.
  - **Controls.** Nine reach `¬ RaceFree` and two `¬ Leased` from `V.init` through `play_reach`, with
    `Protects` refuted in both directions. Each is one change from an accepted view; the baselines the file
    omits (`elected` with a `threads` seat, `unwaited` with `bulkWait 0`, one-take `pairwise`) check in scratch.
  - **Emitter probes**, toy kernels traced on CPU:
    - `refused`: a read after the last proxy fence, a fence in a branch or in a loop, a read in a loop after
      the fence, a pair ring with `remote_scope="cta"` (issue 1227), a missing commit fence before an MMA or
      bulk-store reader.
    - `conditional`, premise named: a raw signal before the access or issued twice, `unchecked("fence")` with
      no declared fence, missing TMEM waits.
    - `proved` with a boundary line: two rings over one buffer or over declared-overlapping buffers, TMEM
      written by a role that does not bind the ring.
  - `lake build` passes. `pytest -n 8 test/warpdrive/test_formal_cert.py`: 58 passed, 4 skipped.
- **Blocking:**
  1. **`Warps` seats rest on a premise this page omits.** `_End._arrive` runs `sync_warp()` and one elected
     lane arrives. The view gives each of the role's lanes its own `close`, `publishes` treats `.warps` as
     `.threads`, and `Grant` and `HB.sync` use every lane's close. That is the elected-lane assumption
     (`bar.warp.sync` as memory ordering), open in FenceContract.md and proved in
     [WarpReturn.md](WarpReturn.md) only under `Ptx94.Laws`. Add it to Premises. 35 of the 112 proved or
     conditional views of the 15 kernels traced here (all but FA4) have such a seat.
  2. **`asyncRelay` is not isolated, and is understated.** It is no hypothesis of `certContract`: it is
     `HB.sync` and `HB.trans` applied to the close of a `tma` or `umma` seat, so it is part of what
     "ordered" means. §8.9.1.1 does more than omit it: a complete-tx "does not transitively establish
     ordering with respect to prior instructions from the issuing thread", and X2 says not to build such
     edges. No control varies it. In scratch, with an asynchronous signal ordering only its own payload:
     `scores` with two reader lanes and a two-lane `Threads → Umma` operand ring both pass `check` and
     leave conflicts unordered (6 of 29, 2 of 12); `pairwise returns` and `turns 1` leave none. By a
     structural count, 45 of the 112 emitted views (36 of 59 proved) have a cross-lane clash whose only
     return path is such a signal. Required: quote the ISA text, name the rule in Lean or add the control
     both ways, and state how many channels depend on it. `mmaReuse` (the consumer arm of `Chan.wide`) and
     the `wait::st` rule (the second arm of `Fenced`) are built in the same way and have static controls
     only.
  3. **`proved` with a fill that the TMA check could not verify.** The channel stays `proved` and gets a
     boundary line. But `Protects.landed` and `Grant` on FULL are premises of that channel's own theorem,
     not something "no theorem speaks about". `RefilledRing(None)`, whose producer issues no copy, is the
     first `proved` row of `test_models`; 17 of the 59 proved views are in this state. Make it
     `conditional` with the premise named.
  4. **`self.buffer()` in a role that binds the channel leaves no event.** A consumer that releases and then
     writes `self.buffer("X")` is `proved` with no boundary line; so is one that keeps `h.data` past its
     `with` block. The page says boundaries list unbound buffers, but `kernel.buffer` records one only
     for a role that does not bind the channel. Record the call as a boundary or a premise, or name both
     cases under Premises and "Review this first".
  5. **`ring_grant_single` does not leave "nothing to assume".** It proves `Grant` for `counted who s`, a
     trace built from the ring's counters. Nothing couples `Cert.Reach` to `RingFifo.Reachable`, and no
     instance of `Paid` or `Passed` exists, so `grant_of_words` has no user. Say the binding is open for every
     channel.
- **Not blocking, recommended:**
  - Reach `retire`, a `branch` and `bulkWait` in an accepted view (all three play in scratch), and a race
    behind `bulk_groups` and `load_then_store`, which show refusals only.
  - Have `test_contract_axioms` check every control, and fail instead of skipping without `flash_attn`.
  - A conditional channel's emitted theorem is about the view with the assumed fences inserted; the
    premise is only in the module comment.
- **Not reproduced:** the four FA4 rows (skipped here, no `flash_attn`) and therefore the totals of the
  coverage and mutation tables; the 129-configuration sweep; `kda_prep`.
