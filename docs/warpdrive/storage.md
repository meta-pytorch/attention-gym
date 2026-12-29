# Storage

[Back to warpdrive](index.md)

Use `SmemPlan` to declare the shared-memory buffers behind a channel, as in the built-in
[GEMM](https://github.com/meta-pytorch/attention-gym/blob/main/attn_gym/warpdrive/examples/gemm.py).
The plan allocates storage; channel handles select the stage you can use. You still supply
the layouts and TMA/MMA partitions.

```python
self.smem_plan = SmemPlan()
a = self.smem_plan.buffer("A", cutlass.BFloat16, align=1024)
b = self.smem_plan.buffer("B", cutlass.BFloat16, align=1024)
self.ab = Ring(4, Tma(stage_bytes), Umma, buffer={"A": a, "B": b})
```

```text
SmemPlan      declares A/B types, alignment and stage axes
begin_roles   binds layouts and allocates the whole buffers
handle        selects A/B at its own h.index
channel       orders publication and reuse; stores no A/B data in its barriers
```

You can also allocate tensors yourself and index them with `h.index`.

## Allocate in the prologue

```python
# Inside the kernel; a_layout and b_layout include all four stages.
smem = self.begin_roles(work=bound, layouts={"A": a_layout, "B": b_layout})
sA = self.buffer("A")
sB = self.buffer("B")
...  # partition sA/sB for TMA and MMA, build params
self.run_roles(params)
```

`SmemPlan.buffer(name, dtype, *, align=16, stage_axis=-1, overlaps=None)` declares a buffer.
Layouts bind later because they often depend on the entry point's tiled MMA.

- Supply a layout for **every** plan buffer, including overlaps. Plain and swizzled layouts
  work; allocation preserves dtype, alignment and swizzle. Static negative strides must not
  reach before the allocation. Aliases need natural element alignment, and a pointer swizzle
  must preserve it.
- Allocation follows declaration order, after barriers, TMEM bookkeeping and any
  scheduler buffers. You can continue allocating through the returned `smem` allocator.
- `self.buffer(name)` returns the whole tensor after `begin_roles()`. These tensors bypass
  handle stage selection and acquire no channel ownership, and their accesses are not
  related to the channels that bind the buffer. A role body's call that does not bind all of
  those channels, and those of every buffer that may overlap it, is listed as an
  [unbound buffer](guarantees.md#unbound-buffers).
- `stage_axis` defaults to the last layout mode. For a bound buffer, that mode's extent must
  be static and equal the channel's stage count. A rank-1 layout is all stage mode: a buffer
  no channel binds may use one, but a bound buffer needs a per-stage mode, e.g. `(1, n)`.
- `buffer=` takes one buffer or a nonempty dictionary of named buffers from this kernel's
  plan.

### Capacity

One CTA can use 232,448 bytes (227 KiB) of SMEM on SM100 and SM103, and 334,848 bytes (327 KiB)
on SM107. `begin_roles()` raises `ValueError` when the plan's buffers and the layer's barriers
exceed the limit of the architecture being compiled for. It does not count alignment padding or
what you allocate through the returned `smem`, so a kernel close to the limit can still fail at
launch with `CUDA_ERROR_INVALID_VALUE`.

Above 227 KiB, SM107 runs the kernel in CUDA's oversized shared memory mode, which leaves 8 KiB
of L1 cache. CuTeDSL selects the mode from the kernel's size. Torch's
`shared_memory_per_block_optin` reports 227 KiB on SM107 as well, so do not size an oversized plan
from it.

## The handle selects the stage

With one bound buffer, `h.data` is a tensor; with several, it is a dictionary:

```python
with ab.produce() as h:
    stage_a = h.data["A"]
    stage_b = h.data["B"]
    ...  # A and B at h.index, each with its stage mode removed
```

This **canonical view** selects the stage in the original layout. For TMA/MMA, build a
partitioned view and register its stage axis with `StageView`:

```python
ab = ab.views(A=StageView(tAsA, axis=1), B=StageView(tBsB, axis=1))
with ab.produce() as h:
    cute.copy(tma_a, tAgA[None, m, k], h.view("A"), tma_bar_ptr=h.barrier)
    cute.copy(tma_b, tBgB[None, n, k], h.view("B"), tma_bar_ptr=h.barrier)
```

```text
h.data["A"]  -> canonical A at h.index
h.view("A")  -> registered tAsA at h.index (canonical A if none registered)
```

Reassign the result of `views()` and return that end from the role. It keeps the same
state and checks the stage extent, **not** whether the tensor addresses the named buffer.
Use a view registered in a loop only in that region; it holds the loop's values.

`h.view()` selects the handle's stage, never the end's next one. Omit the name only
for a single buffer. Registered partitions do not change `h.data`.

To select other modes too, supply one coordinate per nonstage mode (`None` keeps a mode):

```python
ab = ab.views(A=StageView(tCrA, axis=3))
# Inside an acquired handle:
a_fragment = h.view("A", None, None, kb)  # tCrA[None, None, kb, h.index]
```

These excerpts assume the GEMM examples' TMA/MMA partitions; storage binding does not build
the partitions for you.

## Overlapping buffers

Pass a buffer from the same plan to `overlaps=` to give its bytes another layout or dtype:

```python
k = self.smem_plan.buffer("K", cutlass.BFloat16, align=1024)
v = self.smem_plan.buffer("V", cutlass.BFloat16, align=1024, overlaps=k)
self.kv = Ring(kv_stages, Tma(stage_bytes), Umma, buffer={"K": k, "V": v})
```

V reuses the root allocation from its first byte, with V's dtype, swizzle and layout.
It adds no storage, must fit, and cannot require stricter alignment. Allocation checks
static byte sizes, not dynamic ones. Multiple channels can bind a buffer without reallocating;
the alias diagnostic then compares accesses through different channels (`X ~ X`) and reports
those that no channel path orders as unverified.

The alias checker can separate rotating roles by their stages only when the stage spans are
known in *physical bytes*. If a pointer swizzle could move an address into a neighboring stage,
the outer-layout stride alone cannot establish that the stages are disjoint.

**Sharing bytes does not order accesses.** Keep K reads separate from V writes through
channel epochs. Ordinary ring reuse is not enough when different stages overlap:

```text
ring orders:       read stage 0 -> release stage 0 -> overwrite stage 0
ring does not add: read stage 0 -> overwrite overlapping bytes in stage 1
```

For `Slots`, the diagnostic compares the literal slots used by annotated accesses. A
cross-slot overlap needs ordering only if both sides are used and at least one writes.
An unannotated `h.data` use is unverified; overlapping slot layouts alone don't raise in
strict mode. For a rotating `Ring`, the diagnostic checks every pair of distinct stages.

Each CTA in a cluster allocates its own copy at the same offset. Pair-scoped channels can
bind buffers, but `h.data` still selects local SMEM. Binding derives `commit_fence="smem_async"` for
`Threads`/`Warps` → `Umma` ([Storage and fences](channels.md#storage-and-fences)); it adds
no DSMEM addressing. That handoff defaults to `remote_scope="cluster_smem"` so a pair's MMA
issuer sees both CTAs' writes. For ordinary memory read
by a peer, follow the [pair memory-scope rules](clusters.md#memory-scope).

## Check declared aliases

Annotate overlapping accesses so the alias diagnostic can compare their lifetimes and
ordering. See [alias checks](guarantees.md#aliases) for what a result establishes.

```python
op = MyKernel(alias_check="warn")  # the default; "strict" raises, "off" skips
compile_kernel(op)  # your kernel's compile helper
print(op.describe())
```

`alias_check` controls both alias analysis and the
[fence check](channels.md#checking-explicit-fences).

Analysis runs during tracing. `alias_check` is part of `op.__cute_cache_key__()`, so
`jit_cache` cannot reuse warn/off builds for strict requests. Cache hits restore reports
and warnings ([compile keys](roles.md#compile-keys)).

Annotate **at the operation**, not merely when obtaining a pointer:

```python
with kv.produce() as h:
    dst = h.view("K", write=True, by="tma")
    cute.copy(tma_k, src, dst, tma_bar_ptr=h.barrier)
```

If a helper already has the tensor, `h.access("K", write=True, by="tma")` records the access
without returning a view. Set `read=True`, `write=True`, or both. `by=` names the agent:
`"threads"` for ordinary SMEM loads/stores, `"tma"` for TMA, or `"umma"` for MMA operand reads.

TMEM offers the same two forms:

```python
# At the MMA writing S, inside its producer handle:
s_ptr = tmem.view("S", stage, write=True, by="umma")
...  # build/use the tensor for this MMA

# At an access through a tensor built earlier:
tmem.access("P", stage, read=True, by="umma")
```

`tmem.view()` returns an fp32 pointer, **not a CuTe tensor**. `tmem.access()` only records.
Pass a Python int [TMEM plan index](channels.md#tmem), not a dynamic ring index.
Use `"threads"` for `tcgen05.ld/st` and `"umma"` for MMA.

For a narrower TMEM footprint, declare `warps`, `lanes` and `cols`:

- `lanes`/`cols` are ranges or callables of the warp index; columns are relative to the region.
- Default thread accesses cover that warp's 32-lane TMEM subpartition; MMA covers all 128 lanes.
- Both default to the whole region width. These are your declarations, not inferred addresses.

### Make ordering visible

Use recording wrappers when the diagnostic needs to see a raw instruction's ordering:

```python
from attn_gym.warpdrive import (
    bulk_commit_group,
    bulk_wait_group,
    fence_async_shared,
    named_barrier,
)

fence_async_shared()  # cute.arch.fence_view_async_shared()
bulk_commit_group()  # cute.arch.cp_async_bulk_commit_group()
bulk_wait_group(0, read=True)  # cute.arch.cp_async_bulk_wait_group(...)
named_barrier(barrier_id, number_of_threads=128)  # cute.arch.barrier(...)
```

These are separate examples, **not a synchronization recipe**. IDs 0, 1 and 2 are reserved;
avoid allocated channel/barrier IDs too. Prefer a declared
[`NamedBarrier`](channels.md#named-barriers), whose `sync()` records the same event, or
choose an available ID with the correct participant count.

Wrappers emit the underlying instruction plus a host trace event; annotations emit no device
code. Managed signals and declared fences are recorded automatically. See
[raw code and opt-outs](guarantees.md#opt-outs) before replacing them.

### Read the result

Inspect `describe()` even without a warning: some unverified cases appear only there.
See [alias checks](guarantees.md#aliases) for verdicts and modeled handoffs.

When a report says "unknown epoch correspondence", prologues, peeled tiles or different
loops may have given roles different traced counts. Balance the counts or inspect the
overlap by hand; the diagnostic does not choose loop counts to make them balance.

See [alias.py](https://github.com/meta-pytorch/attention-gym/blob/main/attn_gym/warpdrive/alias.py)
for the ordering rules and their PTX references.
