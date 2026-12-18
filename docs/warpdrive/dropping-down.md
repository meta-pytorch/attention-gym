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
Supply the signal, effective count and [fences](channels.md#storage-and-fences). See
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
skipped and rejecting calls; `capture_ptx(dir)` dumps the PTX of an uncached compile. Every
check but `copy-drain` reads kernel bodies through one lexer (`ptx_check.statements`) and raises on
code it cannot classify rather than skipping it; `copy-drain` keeps the PTX reader it was validated
with ([below](#tmem-copy-completion-at-teardown)). The
[TMEM handoff check](#tmem-loads-and-stores-before-a-handoff) covers in-loop load and store
completion before a signal.

### TMEM loads and stores before a handoff

A `tcgen05.ld` returns its registers asynchronously: using them waits for them, but orders no
memory. Before a signal lets another thread's `tcgen05` write (or the deallocation) reach the
loaded columns, complete the load with `tcgen05.wait::ld`
(`cute.arch.fence_view_async_tmem_load()`, or `release_fence="tmem_load"` on a managed
release) ([ISA 9.7.18.6.4.4-5](https://docs.nvidia.com/cuda/parallel-thread-execution/index.html#tcgen05-memory-consistency-model)).
A store needs `wait::st` likewise. A load followed by a store from the same thread completes
with the store's wait: `tcgen05.ld.sync.aligned -> tcgen05.st.sync.aligned`, from one warp, is
pipelined, so the two access TMEM in issue order
([ISA 9.7.18.6.2](https://docs.nvidia.com/cuda/parallel-thread-execution/index.html#tcgen05-memory-consistency-model-pipelined-instructions)).
That the store's `wait::st` therefore completes the load is our reading, assumption
[H4](guarantees.md#assumptions): PTX states the order of the accesses, and that `wait::st` waits for the thread's prior stores
([ISA 9.7.18.8.5](https://docs.nvidia.com/cuda/parallel-thread-execution/index.html#tcgen05-instructions-tcgen05-wait)),
not that one wait covers both. Shipped kernels rely on it: most delta-rule kernels and FA4's
forward complete in-loop loads through a later store's `wait::st` (`store_checkpoint` among
them). A store followed by a pipelined load, which 9.7.18.6.2 also lists, still needs its own
`wait::st` here: `wait::ld` waits for prior loads, and the same-thread example of
[ISA 9.7.18.6.4.2](https://docs.nvidia.com/cuda/parallel-thread-execution/index.html#tcgen05-memory-consistency-model-canonical-sync-patterns-non-pipelined-same-thread)
waits for the store before the load. The checks report that order, a false alarm if the load's
wait does complete the store; no shipped kernel relies on it. The pairings of 9.7.18.6.2 name
neither `tcgen05.ld.red` nor the `spcompress` loads: they complete only with
their own `wait::ld`.

`ptx_check.check_tmem_handoffs(ptx)` reports, per thread and on every intraprocedural path, an
`mbarrier.arrive` reached from that thread's own `tcgen05.ld`/`st` without the completing
wait (rule `tmem-drain`). The PTX does not say who waits on a barrier, and a waiter with no
`tcgen05` operation of its own (a scheduler, a ticket or SMEM consumer) may pass the handoff
on to a role that has one, so it checks every thread mbarrier arrive (`arrive`, `arrive_drop`,
with `expect_tx` and remote forms): managed `Threads`/`Warps` signals, raw `Barriers` arrives
and turnstile passes. It does not check named-barrier handoffs (`sync="named"` rings,
`NamedBarrier` syncs), which need the same completion, other signals
(`cp.async.mbarrier.arrive`, `barrier.cluster.arrive`, `mbarrier.complete_tx`, `st.async`
and `red.async` with `mbarrier::complete_tx`, release stores, `tcgen05.commit`), nor which
columns a waiter accesses. The arrive of a managed signal, a turnstile pass or a TMA stage's
arming carries the location of the role's call, so its finding names that line.

Complete the access: PTX requires the thread's `wait::ld` (or `wait::st`) between its last
access and the arrive, whatever ptxas emits for it. Put it just before the signal, outside a branch that guards the access:
inside, it splits a basic block and can change register allocation. Keep the waiver for an arrive where completing is not wanted and no `tcgen05`
operation can reach the cells before a later completed signal from the loader; name that chain
in the reason:

`kda_bprop_summary` waives its two `dscale` releases this way: CG1 releases `dscale` right
after storing D and D16, but that release only frees CG0's SMEM slot, and the MMA warp reaches
D and D16 only after CG1's next `trip` release, whose `release_fence` waits for the stores:

```python
with unchecked("tmem-drain", reason=DSCALE_HANDS_NO_TMEM), dscale.consume() as dh:
    ...  # tcgen05.st of D and D16
th.release()  # trip: wait::st, then the arrive the MMA warp waits on
```

`kda_bprop` waives cg2's `dstate` release, which follows its `state_in` loads: that release only
lets cg1 acquire `dstate` and write regions cg2 has not loaded, and only cg0 writes the
`state_in` columns, after acquiring the stage that cg2's `state_in` release frees; that release's
`release_fence` waits for the loads right after the waived arrive.

The waiver tags each native thread mbarrier arrive inside its block in the PTX itself: it emits
the same instruction as inline assembly whose state register, declared in a scope of its own, is
named `%warpdrive_tmem_drain`:

```
{
	.reg .b64 %warpdrive_tmem_drain;
	mbarrier.arrive.shared.b64 %warpdrive_tmem_drain, [%r1], %r2;
}
```

ptxas compiles it to the code of the arrive it replaces, since the state is unused. The asm has
side effects and clobbers memory, so LLVM moves no memory access, fence or other side effect
across it, as the arrive's release needs. `check_tmem_handoffs` skips every arrive so tagged. The
tag is the waiver, as the `unchecked` block is in the source: production and line-info builds
carry the same tags, so check production PTX, and the PTX alone decides, also for a build
restored from the compile cache. Each copy the compiler leaves of a waived arrive (an unrolled
or duplicated one) is skipped; one it eliminates leaves nothing to check.

The block tags only a native CTA-scope release arrive on the CTA's own barrier
(`cute.arch.mbarrier_arrive` without a peer rank, or a managed `Threads`/`Warps` signal), and
raises for another form (a relaxed, cluster-scope, remote or multicast arrive). An arrive written
as inline PTX (`cute.arch.inline_ptx`) keeps its spelling, so the check still reads it. The block
may enclose any traced code, in a role or after `run_roles()`. `describe()` lists the site, its
role, the reason and the number of arrives it tagged, and reports a block that tagged none as a
stale opt-out. In a compile of several kernels, a block after one kernel's `run_roles()` and before
the next one's `begin_roles()` is listed for the first. Blocks after `run_roles()` are listed only
for a compile through `compile_tvm_ffi` (a `@jit_cache` compile function), whose end closes the
last kernel's epilogue; a direct `cute.compile` lists only the blocks up to `run_roles()`, and a
later cache hit on a `compile_tvm_ffi` build gives the kernel that build's full list. The tags,
and so the check's verdict, are the same either way.

PTX names starting `%warpdrive_` are reserved for these tags, as is the source file of the
`copy-drain` waiver (`<warpdrive-unchecked-copy-drain>`, [below](#tmem-copy-completion-at-teardown)):
no compiler emits them, so the checks read one as the waiver. Code that spells one by hand (a
register in inline PTX, an explicit `ir.Location`) opts out of the check as the block would.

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
It recognizes PTX parity wait/test spin loops, not mere probes. It follows loops without a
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
helper name, or teardown barrier: it gives the copy a location in the reserved source file
`<warpdrive-unchecked-copy-drain>`. Capture PTX with line information (`CUTE_DSL_LINEINFO=1`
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
waits when it issues no access of that kind or completes the last one on every path. The drain
rule counts an access completed as `check_tmem_handoffs` does
([above](#tmem-loads-and-stores-before-a-handoff)): a `tcgen05.ld` followed by a pipelined
`tcgen05.st` of the same thread completes with that store's `wait::st`. Run
`check_tcgen05_sync` on every configuration the skips depend on: the layer records them in
`describe()` but does not prove them ([thread-sync](guarantees.md#thread-sync)).

### Hand-written TMA stores

A role that stores to shared memory and TMA-stores it by hand needs
`cute.arch.fence_view_async_shared()` between the two and, before it returns, a
`cp_async_bulk_commit_group()` and `cp_async_bulk_wait_group(0, read=True)`.
`ptx_check.check_bulk_copies(ptx)` reports a thread that can reach a bulk copy out of its CTA's
shared memory (a TMA store, a `cp.async.bulk` or `cp.reduce.async.bulk`) from its own
shared-memory store without the fence, or can return without the commit and wait.
`ptx_check.bulk_copy(opcode)` classifies a bulk copy by its qualifiers, in any order, into its
destination and source state spaces and its completion; the check raises on a bulk copy it
cannot classify that way (an unqualified `.shared`, say).

The check leaves out the paths that a test of the thread ID rules out, so a store in one role
and a copy in another are not paired, and a store under `if warp == 0` meets its wait under a
second `if warp == 0`. That needs a one-dimensional `.reqntid` block (read as its whole
dimension list, across lines too), where `%tid.y` and `%tid.z` are 0 and `%ntid` is `(N, 1, 1)`, so
a warp index computed from the linear thread ID is decided too; a condition on data or
`elect.sync` is taken both ways, so a copy and its wait under two tests of such a condition are
reported. Values follow each path, so a register that a later loop reuses keeps its value on the
paths before. A register declared inside a brace block (an inline-asm `.reg`) is its own
register, apart from any outer one of the same name; one declared with a special register's name
(`%laneid`, `%tid`) is an ordinary register, not the hardware one. A predicate constant is true
when nonzero, and a signed narrow result is sign-extended into its wider destination.
`check_tmem_handoffs` decides guards the same way. A declaration
or statement the check cannot parse raises. It does not compare the stored and the copied
buffers, does not see another thread's
store or one through a generic address, and treats only the kernel's return as the end of a
role.

### A protocol of your own: does an instruction always execute?

For an ordering protocol the layer does not model (a `griddepcontrol` chain, a raw proxy fence
before a hand-issued copy), `ptx_check.check_executes(ptx, required, end=..., start=None,
threads=None, ctaid=None, params=None)` reports each instruction matching `end` that a thread
can reach from one matching `start` (the kernel entry by default) on a path where no
instruction matching `required` executes. The patterns are regular expressions matched at the
start of an instruction without its guard, such as `r"fence\.proxy\.async\.global"`, or
predicates on that text, such as `ptx_check.global_bulk_copy`, which matches a bulk copy out of
global memory through `bulk_copy`, whatever the order of its qualifiers. For a proxy fence's
reach use `ptx_check.global_async_read`, which also matches a bulk prefetch, tensor or not: a
prefetch completes nothing, but it reads global memory through the async proxy. When writes
must be ordered too, use `ptx_check.global_async_access`, which adds bulk copies into global
memory (TMA stores, `cp.async.bulk` and `cp.reduce.async.bulk` out of shared memory).

It decides branches and guards from each thread's `%tid.x` and lane with the evaluation that
`check_bulk_copies` and `check_tmem_handoffs` use, and also from
`ctaid` (`%ctaid.x`) and `params` (values of scalar integer kernel parameters by
index, negative from the end, read with an `ld.param` no wider than the parameter), through the
integer instructions it models; a value any other instruction writes is unknown. A required
instruction counts only where it surely runs: a guard that turns it off, or a branch on data
around it, leaves a path without it. Registers resolve as for `check_bulk_copies`, and a signed
narrow parameter load (`ld.param.s16`) is sign-extended into its wider destination. A kernel
with an empty body still reaches its return, and its threads are still checked against its
block. A declaration or statement it cannot parse raises, as do an empty `threads` and a
parameter index that names no scalar integer parameter. `threads` must lie inside each kernel's
`.reqntid` block; `op.role_warps(name)` gives a role's warps. To ask whether a thread reaches an instruction at
all, pass a `required` pattern that matches nothing (`"(?!)"`). `ptx_check.SHARED_STORE`
matches the generic shared-memory stores that `check_bulk_copies` sees, for use as a pattern.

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

`attn_gym.warpdrive.primitives` holds this module and `tma_tiles` (SMEM box layouts and views,
TMA partitioning with `tma_partition_tiles` and the copies `tma_load`, `tma_store`,
`tma_load_boxes` and `tma_store_boxes`; loads accept `multicast=`). Both are plain CuTeDSL:
no roles, channels or model layouts, usable from kernels not built on warpdrive.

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
| `full_mask`, `empty_mask` | UMMA completion masks | Nonnegative int |

Count lists need one entry per stage; rank maps must cover every CTA rank. Inspect:

- `end.scope`: effective counts, masks and transaction bytes, after overrides.
- `end.channel.derived_scope`: values before overrides.
- `end.targets`: target CTAs for the end's signals.

`describe()` shows overrides beside derived values; it does not validate the raw protocol.
For example, `tx=0` and a well-typed mask naming a nonexistent rank are accepted.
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
