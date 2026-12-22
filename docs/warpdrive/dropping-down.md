# Dropping down

[Back to warpdrive](index.md)

Keep managed handoffs where they fit. Use raw CuTeDSL for the part they cannot express: one
signal, one channel side, or a whole barrier set. The layer still allocates resources;
**you own the synchronization you replace**.

```text
managed handle + signal=False   you replace one signal and its fences
channel + external=            you drive an entire unbound side
Barriers                       you drive the whole protocol
```

Start with [`raw_interop.py`](https://github.com/meta-pytorch/attention-gym/blob/main/attn_gym/warpdrive/examples/raw_interop.py):
a managed producer and raw consumer share a ring. A raw watcher joins a `NamedBarrier`
through its native ID.

## Example: managed and raw on one ring

The example keeps the producer managed and replaces the consumer side:

```text
managed producer: acquire EMPTY -> write -> commit FULL
raw consumer:     wait FULL -> 64 threads read -> read.sync() -> one EMPTY arrival
raw completion:   64 consumers publish results and arrive on done
                  32 watchers sync natively on done.id -> read results
```

This excerpt keeps all participants but omits the math and prologue. The full runnable
version is [`raw_interop.py`](https://github.com/meta-pytorch/attention-gym/blob/main/attn_gym/warpdrive/examples/raw_interop.py).

```python
self.stages = 2
self.ring = Ring(self.stages, external="consumer", override={"empty_counts": 1})
self.read = NamedBarrier(threads=64)  # consumer's two warps
self.done = NamedBarrier(threads=96)  # 64 consumers + 32 watchers


@role(warps=range(1, 3), raw=True)
@cute.jit
def consumer(self, ctx, me: Local):
    t = me.tid  # consumer-local thread 0..63
    full = self.barrier_ptr("ring")
    empty = full + self.stages
    state = pipeline.make_pipeline_state(pipeline.PipelineUserType.Consumer, self.stages)
    for e in cutlass.range(ctx.n, unroll=1):
        cute.arch.mbarrier_wait(full + state.index, state.phase)
        ...  # read stage state.index
        self.read.sync()  # all 64 threads finished reading before the one release
        if t == 0:
            cute.arch.mbarrier_arrive(empty + state.index)
        state.advance()
    ...  # store per-thread results in SMEM
    self.done.arrive()


@role(warps=3, raw=True)
@cute.jit
def watcher(self, ctx):
    cute.arch.barrier(barrier_id=self.done.id, number_of_threads=self.done.threads)
    ...  # read the results published before the consumers' arrival
```

The producer uses `ring.produce()` unchanged. `read.sync()` orders all 64 readers before the
single EMPTY arrival. **The count alone would not.**

`describe()` makes both raw boundaries visible:

```text
ring  Ring(2)  producer -> raw code
external  consumer side driven by raw code; empty counts are the override's (unverified)
done: arrive by consumer; native id by watcher;
      unverified: roles calling it have 64 of 96 threads; ...
```

`test/warpdrive/test_warpdrive_hardening.py` exercises several stage counts and epoch counts.

## Escape hatches by feature

### Replace a handle's signal

A handle exposes `h.index`, `h.phase`, `h.full_barrier` (also `h.barrier`),
`h.empty_barrier`, `h.data` and `h.view(...)`.

`h.commit(signal=False)` or `h.release(signal=False)` closes the handle without signaling.
Supply the signal, effective count and [fences](channels.md#storage-and-fences). Close the
handle after the stage's last use; the raw signal may come later (a deferred signal can follow
an iteration after the close). `h.data`, `h.view(...)` and `h.access(...)` raise once it is
closed, while its barrier pointers stay usable. See
[raw code and opt-outs](guarantees.md#opt-outs) for which checks remain.

Changing a count does not make a one-lane release safe. Conceptually:

```text
all reader threads finish their accesses and required fences
  -> synchronize those readers
  -> selected thread(s) arrive
  -> producer may reuse the stage
```

For one arrival per warp, use `Warps`, not a custom count. It runs the side's fence in all
lanes, then synchronizes the warp and elects one lane to arrive. The raw local arrival is:

```python
cute.arch.sync_warp()
with cute.arch.elect_one():
    cute.arch.mbarrier_arrive(bar)
```

This supplies **only** the local arrival, not fences or remote targets. `Threads` arrives
from every bound thread. Other sparse counts need an override and your own participation
and ordering argument.

### Raw signals across CTAs

A raw remote arrival must match the channel's [memory scope](clusters.md#memory-scope).
Where possible, have the writers signal a local barrier and let a relay perform the managed
cluster release. Lane fences and election remain yours.

`ptx_check.check_cluster_arrivals(ptx)` checks restricted fences around relaxed cluster arrivals
and waits. It flags remote arrivals and waits with different scopes in either direction, matching
SMEM bases, byte offsets and indexing modes through `mapa`. A relaxed cluster wait requires
**every** arrival (even local or transaction-arm) to be relaxed cluster. A relaxed cluster
arrival also rules out CTA waits. The checker cannot match a fixed stage to a dynamic one or
verify transaction byte counts. In [2-CTA FA4 backward](examples.md), `signal_ds` signals
locally and the managed relay publishes each CTA's operand to the leader.
A CTA pair's TMEM dealloc handshake needs no restricted fence: tcgen05 fences order it.

Even if both sides use CTA scope, `cluster-store` reports a remote arrival reachable from the
same lane's shared store without an intervening lane fence, membar or cluster release. A CTA
release alone does not drain those stores on SM100. The check follows the same thread paths as
`check_bulk_copies`; it cannot identify another lane's stores or prove async-proxy ordering.
For a barrier that publishes no SMEM (e.g. releasing a TMEM accumulator), use
`check_cluster_arrivals(ptx, count_only_offsets={op.barrier_offset("dp", "empty")})`.
`op.barrier_offset(name, "full" | "empty")` gives the first stage's byte offset. The exemption
matches that literal offset on **any** base register and indexing mode, including a whole
indexed ring. It skips only the store check and does not clear stores for later signals.

### Cross-GPU handoffs with `SysRing`

Use `link = SysRing(depth=2, slot_bytes=128, payload="bulk")` to send tiles to a peer.
Use a dedicated, unsplit PyTorch symmetric-memory allocation per directed stream.
On each rank, `slots, local, remote = link.bind(handle, peer, sender=is_sender, reset_pad=True)`
zeros that rank's signals and cursor. Quiesce prior users first, then synchronize both
ranks out of band after the resets. Keep the allocation and handle alive; don't use
PyTorch barriers on this pad or reset it on graph replay. Binding requires the default
`aliased=True` because peer addresses can differ.

Pass the three tensors to the kernel. In one stable lane per end, use a contiguous,
unswizzled SMEM stage held by a local `Ring`:

```python
# Sender: commit completes the put before publishing READY.
link.producer(slots, local, remote).acquire().commit(src.data.iterator)
# Receiver: release completes the get before returning FREE.
link.consumer(slots, local, remote, barrier=done).wait().release(dst.data.iterator)
```

Bulk copies need 16-byte alignment, an exclusive `Barriers(1, counts=1)` pointer
`done` and `"smem_async"` fences on local source commit and destination release.
The default `payload="generic"` uses 4-byte words and needs no completion barrier.
You own peer access, system-atomic signals and concurrent progress; managed liveness
checks don't cover this protocol. Run `ptx_check.check_sys_comm(ptx, aliased=link.aliased)`
on fresh PTX for signal ordering, proxy fences and bulk completion, alongside
`check_bulk_copies` for local SMEM. Neither proves peer mapping or progress.

### tcgen05 thread-sync fences on raw synchronization

Besides the standard memory-consistency mechanisms, PTX orders one thread's `tcgen05` operation
(`mma`, `cp`, `shift`, `ld`, `st`) against another thread's through a synchronization when the
signalling thread runs `tcgen05.fence::before_thread_sync` between its operations' completion
and the signal, and the waiting thread runs `tcgen05.fence::after_thread_sync` between the wait
and its next `tcgen05` operation ([ISA 9.7.18.6.3](https://docs.nvidia.com/cuda/parallel-thread-execution/index.html#tcgen05-memory-consistency-model-inter-thread-sync)).
warpdrive uses this route.
A `tcgen05.commit` performs the first fence for the MMAs it tracks, not for loads and stores.
Managed waits and signals of a role that issues `tcgen05` operations (a `tmem: Tmem` or `Umma`
role) emit both; raw ones in such a role need them by hand:

```python
from attn_gym.warpdrive import tcgen05_after_thread_sync, tcgen05_before_thread_sync

cute.arch.mbarrier_wait(full, phase)
tcgen05_after_thread_sync()
...  # tcgen05.ld, then tcgen05.wait::ld (cute.arch.fence_view_async_tmem_load())
tcgen05_before_thread_sync()
cute.arch.mbarrier_arrive(empty)
```

`attn_gym.warpdrive.ptx_check.check_tcgen05_sync(ptx)` reports every intraprocedural path of a
compiled kernel's PTX where one is missing, counting a guarded fence, commit or wait as possibly
skipped and rejecting calls other than `__assertfail` (traps) and `cudaGraphSetConditional`
(returns without changing the checked state). `capture_ptx(dir)` dumps the PTX of an uncached compile. The next
section covers TMEM loads and stores that a signal hands over.

### TMEM loads and stores before a handoff

A thread must complete its `tcgen05.ld` or `tcgen05.st` before a signal that lets another thread's
`tcgen05` operation reach the same columns ([ISA 9.7.18.6.4.4](https://docs.nvidia.com/cuda/parallel-thread-execution/index.html#tcgen05-memory-consistency-model)).
Using the loaded registers does not complete the load. Call `cute.arch.fence_view_async_tmem_load()` or
`fence_view_async_tmem_store()`, or set `release_fence="tmem_load"` or `commit_fence="tmem_store"` on the
channel. Put the wait outside a branch that guards the access, where it would split the block.

`ptx_check.check_tmem_handoffs(ptx)` reports two rules:

- `tmem-drain`: an `mbarrier.arrive` that a thread can reach with one of its own `tcgen05.ld` or
  `tcgen05.st` uncompleted. PTX does not say who waits, so every thread arrive counts. A finding is
  therefore a missing proof, **not always a bug**: most sites it first reported in shipped kernels
  handed over no TMEM or completed the access later, some only by the
  [open question](#open-question-does-a-stores-wait-complete-an-earlier-load) below.
- `tmem-waiver`: a waiver whose arrives no path reaches with such an access. Remove it.

It raises on PTX it cannot read. It does not check named barriers, `tcgen05.commit`, TMA completions, or
which columns the waiter uses.

To waive an arrive, name the later signal that completes the access:

```python
with unchecked("tmem-drain", reason="dscale frees only SMEM; the trip release waits for the stores"):
    dh.release()
```

The block emits the same instruction with a state register named `%warpdrive_tmem_drain_<n>`, which is
what the check reads. `describe()` lists the site and reason, and marks a block with no arrive as stale.

#### Open question: does a store's wait complete an earlier load?

The check accepts this sequence, and most delta-rule kernels rely on it:

```
tcgen05.ld.sync.aligned.32x32b.x16.b32 {...}, [A];
tcgen05.st.sync.aligned.32x32b.x16.b32 [B], {...};
tcgen05.wait::st.sync.aligned;
tcgen05.fence::before_thread_sync;
mbarrier.arrive.shared::cta.b64 _, [M];   // another thread waits on M, then its tcgen05.mma writes A
```

PTX ISA 9.5 does not settle it:

- [9.7.18.6.2](https://docs.nvidia.com/cuda/parallel-thread-execution/index.html#tcgen05-memory-consistency-model-pipelined-instructions) lists
  `tcgen05.ld.sync.aligned -> tcgen05.st.sync.aligned` among the pairs that "access certain operands in
  tensor memory in the same order as the instructions that issued them".
- The [`tcgen05.wait`](https://docs.nvidia.com/cuda/parallel-thread-execution/index.html#tcgen05-instructions-tcgen05-wait) section says `wait::st` blocks "until all
  prior tcgen05.st operations issued by the executing thread have completed", and gives loads their own
  `wait::ld`. 9.7.18.6.2.1.2 pairs `tcgen05.ld` only with `tcgen05.wait::ld`.

So the ISA orders the two accesses, but does not say that the load is complete once `wait::st` returns,
or whether that depends on `A` and `B` overlapping. If NVIDIA says it is not, those kernels need a
`wait::ld` as well. The check gives `tcgen05.ld.red` no such credit, because the list does not name it.
It gives a store before a load none either: the list names that pair, but `wait::ld` is documented only
for loads.

### `cp.async` copies before a handoff

A `cp.async` copy lands some time after the thread issues it, so an ordinary arrive (a managed
`commit()` or `mbarrier_arrive`) can publish a stage that is still being filled. Tried in GDN backward, that
mistake compiled and gave wrong results in every run. Either complete the thread's copies first:

```python
...  # cp.async copies of this lane
cute.arch.cp_async_commit_group()
cute.arch.cp_async_wait_group(0)  # in every lane that copied
h.commit()
```

or declare the producer [`CpAsync`](channels.md#cpasync-producers), whose commit is one hardware arrival
per thread once its copies land. The raw form of that arrival on a barrier of your own is
`cute.arch.cp_async_mbarrier_arrive_noinc(bar)`.

`ptx_check.check_cp_async_handoffs(ptx)` follows each thread's branches and loops and reports:

- `cp-async`: an `mbarrier.arrive` that a thread can reach while one of its own copies may be in flight.
  It counts groups ([ISA 9.7.10.28.3](https://docs.nvidia.com/cuda/parallel-thread-execution/index.html#data-movement-and-conversion-instructions-cp-async-wait-group-cp-async-wait-all)):
  `wait_group N` leaves the `N` newest groups pending, an empty group is one of them, and no
  `wait_group` covers a copy that no `commit_group` followed. `wait_all` covers every copy.
- `cp-async-exit`: a return with a copy that is in no group and that no hardware arrival tracks. Nothing can
  have waited for it. A copy issued after the thread's last hardware arrival, for example through a view saved before the
  commit, ends this way. One that a later arrival or group covers does not.
- `cp-async-store`: a hardware arrival that a thread can reach from its own shared-memory store without
  an ordinary signal in between. The arrival waits for the copies only; PTX gives it no release
  semantics for `st.shared`.

PTX does not say which copies an arrive publishes, so every ordinary arrive counts, and a finding can
be a **missing proof** rather than a bug. A kernel that publishes the previous stage while the next
one's copies are in flight names those barriers, where the newest group may still be pending:

```python
first = op.barrier_offset("v_cpasync")  # a channel ("full" or "empty") or a Barriers
check_cp_async_handoffs(ptx, in_flight_offsets=range(first, first + 32, 8))
```

An older pending group, or a copy in no group, is still reported. The offsets count from the start of shared memory
and `barrier_offset()` from the barrier array, so add what precedes that array when the kernel
allocates before `begin_roles()`, padding included. An offset also covers every barrier that the kernel indexes at run
time from it, listed or not, so give a ring that needs an allowance its own `Barriers` or channel. An address
that does not trace back to the module's only shared symbol gets no allowance.

A `Warps` commit (a full `bar.warp.sync`, then one elected lane arrives) hands over the stores
of every lane: the sync orders them before the arrive. What it cannot see:

- whether an allowed newest group also holds copies of the stage being published;
- a wait and a copy under two conditions that always agree (the two results of `setp p|q` included):
  each is taken both ways, a false alarm;
- another thread's copies: a `Warps` commit passes if the elected lane waited, so run the wait in every
  lane that copied;
- a group still pending at a return, and a copy handed over by a named or cluster barrier or by a
  shared-memory flag;
- which stage a store or a copy belongs to: an ordinary arrive for another stage hides a store into one
  that a hardware arrival publishes;
- a store through a generic address before a hardware arrival;
- whether the hardware arrival names the barrier of the stage its copies fill;
- the proxy fence that an MMA reader needs.

### TMEM copy completion at teardown

Run `ptx_check.check_tcgen05_sync(ptx, teardown_barrier=TMEM_TEARDOWN_BARRIER_ID)` on PTX
captured from a fresh compile (`TMEM_TEARDOWN_BARRIER_ID` is in `attn_gym.warpdrive.named`).
Its `copy-drain` finding names an S-to-T copy and a reachable teardown (or an issuing path
that returns without joining it). For example, a copy
issued before a possibly empty loop cannot rely on an accumulator publish/wait *inside* that
loop. Gate the copy on having a tile, without skipping any required channel epochs. Neither
issuing an MMA nor `tcgen05.wait::ld/st` completes an orphaned copy.

A single-CTA [`tcgen05.commit`](https://docs.nvidia.com/cuda/parallel-thread-execution/#tcgen-async-sync-operations-commit)
tracks previous async operations issued by **that thread**. The check follows both the leader
and the other lanes through full-mask [`elect.sync`](https://docs.nvidia.com/cuda/parallel-thread-execution/#parallel-synchronization-and-communication-instructions-elect-sync):
repeating the same mask elects the same leader, but its commit does not cover other lanes' copies.
A later commit on the issuer's path needs a possible observer: the issuer subsequently spin-waits
on that unchanged barrier pointer, or another participant can spin-wait on the same barrier
family on its way to teardown. A restricted commit that signals only MMA operand reads does
not track a copy. For a peer the wait must start at parity zero on forward control-flow paths: a producer can
acquire an initially EMPTY stage (parity one) *before* the copy, then return without a tail.
It recognizes PTX parity wait/test spin loops, not mere probes. It does not recognize the peeled loop
of `wait="spin"` channels and producer tails, so it can report a handoff that such a wait completes. It follows loops without a
chosen trip count and remembers repeated guard predicates until redefinition. It uses the thread-ID analysis described under [bulk copies](#hand-written-tma-stores)
to identify separate participants.

This is a missing-handoff diagnostic, **not a proof of completion**. For a peer it recognizes
direct addresses and ring addresses with a common base register, constant displacement and
8-byte stage indexing. It does **not** prove equal runtime addresses across lanes, dynamic
slots/phases, or that the peer waits for *this* commit rather than an earlier one. A wait on
the wrong epoch or on an untaken peer path can leave a real race unreported. A peer's thread-ID
class must be distinct from every possible issuer and able to observe the commit regardless
of which lane is elected. This conservative rule can miss a legal elected-only peer handoff.
Unsupported pointer
arithmetic, multicast commits, indirect handoffs (e.g. a waiter signals a third warp), and
conditions computed differently on equivalent paths can leave valid handoffs unrecognized.
Always inspect the named copy, commit and wait. If the checker cannot recognize a handoff
you have verified, enclose just its SMEM-to-TMEM `cute.copy` (or the helper issuing it) in
`with unchecked("copy-drain", reason=...):`. Name the issuing thread’s commit and the wait
that observes it before teardown. The waiver is attached to the native copy, not its role,
helper name, or teardown barrier. Capture PTX with line information (`CUTE_DSL_LINEINFO=1`
before compilation) so the checker can identify that instruction. Without an unambiguous
location it checks the copy as usual. Other copies and fence and load/store checks are
unaffected. This is a manual audit, not a synchronization primitive.

Passing `checked=True` enables index bounds checks; it does not run this PTX analysis.

### Skip a redundant thread-sync fence

Each fence costs a stall, and the layer fences every managed synchronization of a `tcgen05`
role. Where another fence of the same kind already covers every path, drop the managed one at
the call site:

```python
from attn_gym.warpdrive import AFTER_FENCE_COVERED

kh = k.wait(skip_fence="after", reason=AFTER_FENCE_COVERED)  # q's wait fences the MMAs
qh = q.wait()
...  # tcgen05.mma reading both stages
```

`skip_fence` is `"before"`, `"after"` or `"both"`; on `acquire`, `wait` and `span` the
`"before"` part is the handle's closing signal, so a `with` block takes it from the opening
call. `skip_fence=None` ignores `reason`, which keeps a configuration-dependent skip one call.
`tmem.skip_teardown_drain("load"|"store"|"both", reason=...)` drops a role's TMEM teardown
waits when it issues no access of that kind or completes the last one on every path. Run
`check_tcgen05_sync` on every configuration the skips depend on: the layer records them in
`describe()` but does not prove them ([thread-sync](guarantees.md#thread-sync)).

### Hand-written TMA stores

A role that stores to shared memory and TMA-stores it by hand needs
`cute.arch.fence_view_async_shared()` between the two and, before it returns, a
`cp_async_bulk_commit_group()` and `cp_async_bulk_wait_group(0, read=True)`.
`ptx_check.check_bulk_copies(ptx)` reports a thread that can reach a bulk copy out of its CTA's
shared memory (a TMA store, a `cp.async.bulk` or `cp.reduce.async.bulk`) from its own
shared-memory store without the fence, or can return without the commit and wait.

The check leaves out the paths that a test of the thread ID rules out, so a store in one role
and a copy in another are not paired, and a store under `if warp == 0` meets its wait under a
second `if warp == 0`. That needs a one-dimensional `.reqntid` block; a condition on data or
`elect.sync` is taken both ways, so a copy and its wait under two tests of such a condition are
reported. It does not compare the stored and the copied buffers, does not see another thread's
store or one through a generic address, and treats only the kernel's return as the end of a
role.

### Ragged TMA: clip at segment ends

TMA clips at tensor edges, not at the ends of the sequences or groups packed back to back in
one tensor. `attn_gym.warpdrive.primitives.ragged_tma` clips a box at its segment's end with one
descriptor per tensor, based at the tensor:

- `make_ragged_tma(op, tensor, box_layout, slots, keys, *, index=0, num_multicast=1)` builds
  the descriptor of the `tail_view` `(min(rows, edge), *rest, select)`, tiled by the box's
  shape, whose first extent is `edge` (`rt.edge`), and takes ragged tensor `index`'s region of
  `keys` item keys in the slot buffer.
- `tail_rows(rt, start, box_end)` is the TMA coordinate tensor whose row `i` is
  row `start + i`, for a box whose first row is at most `edge` rows before `box_end`. Pass the
  box's own valid end, `box_end = min(box_start + edge, segment_end)`: a segment end past the box
  shifts it out of the view. With `box_end >= edge`, the shared descriptor drops the rows at or
  past `box_end` (loads zero-fill them, stores drop them); an earlier end needs the clipped slot
  descriptor below.
- A box ending before row `edge` clips only at row `edge` (or the tensor's end, if earlier).
  Once per item, every lane of the issuing warp calls
  `segment_descriptors(rts, segment_end, key, moves_rows)` and issues each TMA with
  `tma_desc_ptr=` the descriptor pointer it returns for that tensor (one per entry of `rts`).
  For an item of a segment ending before `edge`, one lane copies the descriptor to slot
  `(segment_end, key)` and clips it there, then the warp fences it for the tensormap proxy.
  `key` must be unique among the launch's items that write one segment's slot; an item that
  issues no TMA through them passes `moves_rows=False` and writes no slot. The row extent must
  be dynamic or above `edge`.
- The launch takes a slot buffer of `tma_slot_rows(tensors, edge, keys)` descriptors
  (`new_tma_slots`; `make_fake_tma_slots()` in the fake signature).
- `ragged_load(rt, dst, rows, coord, barrier, desc, *, multicast=None)` and
  `ragged_store(rt, src, rows, coord, desc)` copy one SMEM box of the rows
  `rows = (start, valid)` of a 2-D to 4-D tensor, for a kernel that tiles boxes itself rather
  than through an MMA partition. `coord` has one entry per tensor mode after the tokens, in
  mode order: the box index along each further box mode (`(col_box,)` for a 2-D box), then
  the coordinate of each mode the box leaves out (`(col_box, head)` for a 2-D box of a
  `(tokens, d, heads)` view). A ragged box spans tokens and the contiguous mode: TMA needs
  16-byte global strides on every other mode, which the select mode at the token stride breaks
  when tokens are contiguous, so 1-D data takes plain `tma_load`.
  `ragged_load_boxes` and `ragged_store_boxes` copy consecutive column boxes. For multicast
  loads, pass each CTA a distinct `key` in `segment_descriptors`.

Never base a descriptor before its tensor to clip there. Such bases faulted on GB300 whenever
unmapped memory preceded the tensor, and PTX ISA 9.5 makes an out-of-bounds access through a
large-allocation-class descriptor undefined unless the device's large-class window (128 KiB)
from its base is accessible. The module docstring records the faults and the measured
alternatives. The grouped GEMM's output and the linear attention kernels
(`attn_gym/linear/_delta_rule/warpdrive/ragged.py`) use it.

`attn_gym.warpdrive.primitives` holds this module, `tma_tiles` (SMEM box layouts and views,
TMA partitioning with `tma_partition_tiles` and the copies `tma_load`, `tma_store`,
`tma_load_boxes` and `tma_store_boxes`; loads accept `multicast=`) and `graph_cond`
(`set_graph_conditional`, which sets a CUDA-graph conditional node from the device; the host
side is `attn_gym._backends.cuda_graph_if.GraphIf`). All are plain CuTeDSL: no roles, channels
or model layouts, usable from kernels not built on warpdrive.

### Override counts, bytes or masks

```python
self.ring = Ring(2, override={"empty_counts": 1})
```

The managed consumer must now supply one raw arrival and close with `release(signal=False)`.
The override does not select the arriving lane.

| Override key | Replaces | Accepted values |
|---|---|---|
| `full_counts`, `empty_counts` | Expected arrivals | Positive int, per-stage list, or rank map of either form |
| `tx` | Bytes armed on FULL | Nonnegative int; requires a TMA channel |
| `full_mask`, `empty_mask` | UMMA completion masks | Nonnegative int with bits only for CTAs in the cluster |

Count lists need one entry per stage; rank maps must cover every CTA rank. Inspect:

- `end.scope`: effective counts, masks and transaction bytes, after overrides.
- `end.channel.derived_scope`: values before overrides.
- `end.targets`: target CTAs for the end's signals.

`describe()` shows overrides beside derived values; it does not validate the raw protocol.
For example, a TMA channel accepts `tx=0` even if the copy transfers bytes.
Named-barrier channels do not accept overrides.

### Drive a channel end by state and pointer

Managed ends expose:

| Accessor | Meaning |
|---|---|
| `end.full_barrier(i)`, `end.empty_barrier(i)` | This CTA's mbarrier pointers |
| `end.state` | Ring `PipelineState`, or Slots `Int32` phase mask |
| `end.index` | Ring's next stage |
| `end.phase(slot)` | Next wait phase; omit `slot` for a Ring |
| `self.barrier_ptr(name)` | Base pointer after `begin_roles()`, also available in roles |

For `n` stages, FULL is `[0, n)` and EMPTY `[n, 2*n)` from the base. Raw code can wait with
`cute.arch.mbarrier_wait(end.full_barrier(st.index), st.phase)` and signal with
`cute.arch.mbarrier_arrive(end.empty_barrier(st.index))`. Advance the state you read and
restore it with `end.state = st` before the next managed call.

Reading **or** assigning `end.state` invalidates outstanding try tokens and unadopted
previews: even a read exposes live state that raw code may advance.

Sharing changes the state contract:

- **Exclusive consumers:** `skip(n)` is `advance_state(end.state, n)` plus trace bookkeeping
  (`advance_state` is CuTeDSL 4.8's `state.advance(n)`, on every supported version). Use a
  positive Python int or dynamic `Int32` with `n >= 0`. Raw state or dynamic skips make
  ownership unverified. `override={"empty_counts": ...}` lifts equal consumer contributions;
  each owner must supply the replacement count.
- **Round-robin sides:** instance `j` of `k` starts at epoch `j`; each managed acquire/wait
  steps `k`, exposed by `end.channel.turns(side)`. Raw advancement must also step `k`.
  Raw state makes trip-count ownership unverified; alias orderings through the ring are
  already unverified.

### Leave one side external

```python
self.ring = Ring(2, external="consumer", override={"empty_counts": 1})
```

**No role binds the external side.** Raw code drives its pointers and keeps its own state.
The managed producer still uses `ring.produce()`.

- `external="consumer"` requires `empty_counts`; `external="producer"` requires `full_counts`.
  Without bound roles, the layer cannot derive these counts. `describe()` marks them unverified.
- Managed end bindings, role names and fences on the external side raise. Supply every wait,
  completion, fence and signal yourself. No release fence is derived for external consumers
  of TMA-filled stages: ordinary readers must run `fence_async_shared()` before release.
  No commit fence is derived for external producers of SMEM stages read by MMA, either.
- Only CTA-local mbarrier channels with `Sharing.JOIN` on both sides are supported. There is
  no TMA multicast; raw code drives the side in each CTA.

Alternatively, bind a managed role and use raw code through its end's state/accessors.
If neither side is managed, use `Barriers` instead.

### Tokens and previews

- Loop-carried `Token`s are checked normally; `token=` takes no raw Boolean. If the checker
  cannot follow your protocol, probe and wait on the end's barriers yourself
  (`cute.arch.mbarrier_try_wait(bar, phase)`), then `end.state = st`.
- A `peek()` preview exposes `preview.index` and `preview.phase` for raw tensor indexing.
  The next wait on the end owns the epoch; raw accesses through those indices are outside
  the alias diagnostic.

### Named barriers and named channels

For a declared `NamedBarrier`, `.id` and `.threads` let native code join the same epoch
as managed `sync()`/`arrive()`:

```python
cute.arch.barrier(barrier_id=nb.id, number_of_threads=nb.threads)
```

Reading `.id` records `native id by ...`; see the
[named-barrier boundary](guarantees.md#named-barriers) for native participation.

A `sync="named"` channel exposes one `NamedBarrier` per stage through
`end.channel.full_barriers[s]` and `end.channel.empty_barriers[s]`.
`op.named_barrier_ids` lists the allocated consecutive IDs. Use the objects' `.sync()` and
`.arrive()`, or native `cute.arch.barrier`/`barrier_arrive` with their ID/count. Named channels
have no mbarrier pointers and take no count overrides.

`alias.named_barrier(id, n)` is for an ID no declaration owns. It checks collisions with
layer, channel and `NamedBarrier` IDs; native `cute.arch` calls do not. See
[named barriers](channels.md#named-barriers) for allocation and reuse rules.

### Own the whole protocol

`Barriers(n, counts=...)` reserves mbarriers initialized and fenced with the layer's barriers.
Access them through a `name: Barriers` role parameter or `self.barrier_ptr(name)`.
To identify raw slots in `describe()`, pass one label per pointer offset, for example
`Barriers(2, counts=[32, 1], labels=("readers_done", "tile_ready"))`. Labels do not change
initialization or add protocol checks.

With `counts=None`, initialize them yourself **between `begin_roles()` and `run_roles()`**.
For example, a CUTLASS pipeline can take the storage with
`cutlass.pipeline.PipelineUmmaAsync.create(barrier_storage=self.barrier_ptr(name), defer_sync=True)`.

A `@role(raw=True)` role receives context and may take `Instance`, `Local`, `Tmem` and
`Barriers`, or use `self.<NamedBarrier>`. It cannot take managed ends, work cursors or turnstile
seats. Returns are ignored; handle and stream-drain checks do not run. For a nonpersistent
local schedule, use `self.work.single_item()`. For persistence, use a managed role with a raw
body instead.

### Suppress one check

Use `with unchecked(check, reason=...):` only when you can justify skipping that check.
See [raw code and opt-outs](guarantees.md#opt-outs) for accepted kinds and scope.
`unchecked("liveness")` leaves the protocol unverified; the other checks stay active.
`unchecked("bounds")` keeps an index or view offset that is outside its tensor on purpose out
of a [checked build](#checked-builds)'s checks.
`unchecked("raw-buffer")` records why a role may take a channel's buffer through `self.buffer()`
without binding the channel, and takes the call off the
[unbound buffer](guarantees.md#unbound-buffers) list.
A [span](channels.md#spans), a [carried token](channels.md#try-tokens) or raw barriers may
express the protocol without suppressing a check.

### Checked builds

A CuTe layout maps any coordinate to an offset, inside its shape or not, so a wrong index
addresses other memory without an error. `MyKernel(..., checked=True)` compiles a separate,
slower build of a kernel for tests and debugging, with no change to its code:

- every read or write `tensor[...]` of a `cute.Tensor` is checked: each integer coordinate against the extent of
  its mode (the integer modes of a slice too), a single index against the tensor's size. A
  launch that runs one outside aborts with `CUDA_ERROR_ASSERT`, printing the source line
  (`gemm.py:113: index of mode 1 out of range`). An index known while tracing needs no
  comparison, but still aborts only the launch that runs it: a kernel traces branches that a
  given model or shape never takes;
- a `cute.domain_offset` by a negative constant coordinate is treated the same: the view
  starts before its tensor.

The launch function (`__call__`) always runs and cannot assert. There a mistake known while
tracing fails the compile, and so does an index that is not known, or whose extent is not:
index in the kernel instead.

Not checked: a `None` mode, a nested coordinate, a coordinate of another rank than the tensor,
an index into loaded values (`t.load()[i]`), a nonconstant offset, pointer arithmetic, or a
hand-computed TMEM column. Call `cute.domain_offset` by its qualified name: a saved reference
retains whichever implementation was installed when it was bound, checked or unchecked.
Wrap a deliberate out-of-bounds access (a tile TMA clips) in
`with unchecked("bounds", reason=...):`. Do not opt out a view based before its tensor: clip
with [ragged TMA](#ragged-tma-clip-at-segment-ends) instead.

The setting belongs to the compile. `compile_tvm_ffi` (every `@jit_cache` compile function)
traces the kernel it is given, launch function included, with that kernel's setting, and the
role code of any other kernel traced inside (a kernel launched by a host function, as in the
linear bundles) with that kernel's own; such a kernel's launch function follows the
entrypoint. A kernel without the setting is traced by the unmodified CuTeDSL. A checked kernel
does not compile through a direct `cute.compile`. The device assert poisons the CUDA context,
so a test of a failing launch runs it in its own process.

## Compiler pitfall: saved indices across loops

Optimized ptxas (reproduced with 12.8–13.5, SM90+ targets) can miscompile this valid
PTX dataflow:

```text
read tid -> role dispatch branch -> saved = tid + nonzero_constant
                                -> loop advances tid's PTX register
                                -> address after loop uses saved
```

It may fold `base + (tid + C) * scale` into `base + tid * scale + C * scale`, but use
the **loop-advanced register** instead of the original tid. The result can silently
corrupt an in-bounds location; a clean memcheck alone does not rule it out. The bug
also occurs with non-thread-index sources. Role dispatch makes the block placement
natural, but neither managed channels nor raw synchronization causes the wrong code.

Inspect kept PTX and SASS when an index survives a loop, and confirm a suspect with a
numerical or sentinel check against a ptxas `-O0` build. Minimal repro and NVIDIA report:
[gist](https://gist.github.com/drisspg/8ec9afe991ae22c1d6e6edaed8e046a6).

Verified PTX workarounds include computing the address before the loop, keeping a
separate induction register, or defining the saved index in the same basic block as
its source read. A post-loop fresh `%tid.x` read also works at PTX level, but another
`cute.arch.thread_idx()` call can be removed by NVVM's common-subexpression elimination.
Check the emitted PTX rather than trusting the Python spelling. `cute.PtxasOptions("-O0")`
is a diagnostic/workaround for the whole kernel, not a cheap performance-neutral fix.
There is no universal layer-level thread-index guard for arbitrary role bodies.

## Rules that still apply

The [safety contract](guarantees.md) still applies to mixed managed/raw kernels. Document raw
counts, completion waits, target CTAs and memory ordering at the call site; local pointers
alone do not select a peer CTA.
