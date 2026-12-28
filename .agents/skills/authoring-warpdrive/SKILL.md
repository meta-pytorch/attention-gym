---
name: authoring-warpdrive
description: Authors and ports CuTeDSL kernels on warpdrive, warp-specialized or one uniform role. Use when writing any new CuTeDSL kernel in this repository, building one from roles, channels and work streams, or adapting an existing kernel to that API.
---

# Authoring warpdrive kernels

This skill ships in the repository that holds the library (`attn_gym/warpdrive/`). Resolve its
relative paths from this directory, using the same checkout for docs, examples and imported code. The repository docs and implementation
are the API authority; do not substitute another checkout's newer API.

Use this for every new CuTeDSL kernel in this repository and for ports to warpdrive. A kernel
that is not warp-specialized still uses warpdrive, as one uniform role over all its warps:
follow [kernels without warp specialization](../../../docs/warpdrive/writing-kernels.md#kernels-without-warp-specialization)
and keep unsupported operations raw inside the role. Using the authoring interface is not the
same as adding warp specialization; introduce separate roles and channels only when the
algorithm hands data between warps. Layer-internal changes also need the relevant topic
contracts and the repository's layer validation tiers.

## Read the authoring path

Read [Write a kernel](../../../docs/warpdrive/writing-kernels.md) and the [safety contract](../../../docs/warpdrive/guarantees.md).
Then read the closest complete example, including its host wrapper, launch and compile helper:

- [GEMM](../../../attn_gym/warpdrive/examples/gemm.py): single-CTA TMA → MMA → epilogue.
- [Persistent GEMM](../../../attn_gym/warpdrive/examples/persistent_gemm.py): repeated work, schedules and clusters.
- [Grouped GEMM](../../../attn_gym/warpdrive/examples/grouped_gemm.py): a custom `WorkMap` decoding device-side group
  sizes, per-item TMA addressing and a ragged TMA store.
- [FA4 forward](../../../attn_gym/warpdrive/examples/fa4_fwd.py): slots, fan-out and overlapping lifetimes.
- [Swap-AB decode](../../../attn_gym/warpdrive/examples/fa4_decode_swapab.py): round-robin and named channels, and in
  `SharedKVDecode` (`shared_kv=True` in the wrappers) exclusive consumers plus a named-barrier
  rendezvous; not a persistent template.
- [Packed work](../../../attn_gym/warpdrive/examples/packed_work.py): mapping a device-built list, not a complete kernel.
- [Qwen3-0.6B decode megakernel](../../../attn_gym/warpdrive/examples/qwen_megakernel/core.py): one persistent
  launch per layer for a single token; host instruction table, static schedule and raw cross-CTA dependencies.

Read the linked topic guide when using that feature. If investigating a fuzz report, resolve
its labels in `test/warpdrive_fuzz/static.py` and `mutate.py`, where each case states the
rejection it expects. They are not library error codes or an authoring checklist.

## Establish the protocol before implementing

State the input/output contract, numerical reference and supported shapes. Use the
[design and optimization playbook](../../../docs/warpdrive/playbook.md) to count waves for
candidate tiles and compare what a unit could reuse across items. For each work
item, record which CTA/cluster owns the result, the roles and their warps, and each channel's
producer, consumers, epoch count and storage lifetime. A short diagram or table is enough.
Include feedback edges: identify the initial available value or capacity that allows progress.

Keep role math and tensor layouts explicit. Choose managed channels when they express the
handoff, not an additional abstraction around the CuTeDSL math. Begin without storage aliases
unless the algorithm requires them. Preserve the ability to use raw code where necessary.

When adapting an existing kernel, compare both protocols before replacing synchronization:
which operation completes the access, which threads signal, which CTA's barrier is targeted,
and when the stage may be overwritten. Similar-looking acquire/commit calls are not evidence
of equivalent semantics.

## Implement against the contract

Follow the guide's lifecycle, prologue and launch sections. In particular:

- Return current endpoints, cursors and turnstile seats; helpers return and callers reassign
  state. Do not restore a saved pre-loop snapshot.
- Reuse the plain CuTeDSL building blocks in
  [`primitives/`](../../../attn_gym/warpdrive/primitives/) (TMA tile copies, ragged TMA) rather
  than hand-rolling them, and `attn_gym/warpdrive/compat.py` for APIs that differ between
  CuTeDSL versions.
- Take role-local thread/warp indices from `me: Local`, not raw `thread_idx()`/`warp_idx()`,
  so `roles=` overrides keep them right; TMEM rows use `me.tmem_row`.
- Keep the declared participants in each handoff; predicate data accesses, not lane-dependent
  participation. Account for epochs across work items, including odd trip counts.
- Bind views to the buffers they actually partition. Handle stage projection is not a proof
  of storage identity, layout validity or safe aliasing.
- Use the current example's compile helper and fake runtime ABI (the
  [compile cache](../../../docs/warpdrive/cache.md) explains keys). Put static choices in the
  constructor so they reach the cache key; assigning a public attribute afterwards raises.
  Validate runtime alignment/compactness before relying on them, and keep scheduler
  workspaces disjoint across concurrent launches.
- Launch with `compile_fn(Kernel.get_or_build(...))` on every call
  ([hot path](../../../docs/warpdrive/cache.md#launch-from-a-hot-path)); do not hand-build keys,
  keep dictionaries of kernels, or cache the compiled function yourself.
- Write the host wrapper with the
  [launch-path spellings](../../../docs/developers/host-overhead.md#write-a-launch-path): `select(0, 0)` views,
  the device guards in `attn_gym/_backends/device.py` and no caching on tensors. A backward launcher
  needs `initialized_cuda_device`.
- For short cluster kernels, consider `exit_release = False` to avoid a GPU-wide memory barrier.
  Keep the default unless the [three exit conditions](../../../docs/warpdrive/clusters.md#relax-the-exit-barrier)
  hold, including for any raw remote accesses.
- Fill a stage with non-bulk `cp.async` through a `CpAsync` producer when threads of the same CTA read
  it, and put nothing but those copies in the stage
  ([`cp.async` producers](../../../docs/warpdrive/channels.md#cpasync-producers)). For an MMA
  or TMA reader, drain the copies in every lane before an ordinary commit with an `smem_async` fence.
- For raw synchronization, overrides or opt-outs, explain the exact ordering supplied instead.
  Never suppress a check just to obtain a successful compile. Inspect unverified TMA/alias
  sites rather than interpreting silence as proof.
- Raw waits and signals in a TMEM or MMA role need the tcgen05 thread-sync fences that managed
  ones emit ([dropping down](../../../docs/warpdrive/dropping-down.md#tcgen05-thread-sync-fences-on-raw-synchronization));
  run `ptx_check.check_tcgen05_sync` on the kernel's PTX to find a missing one, and
  `check_tmem_handoffs` to find a signal before a TMEM load or store completed. Run
  `check_cp_async_handoffs` on a kernel with `cp.async` copies to find a signal before they landed
  ([rules and limits](../../../docs/warpdrive/dropping-down.md#cpasync-copies-before-a-handoff)). Drop a
  redundant managed fence only with `skip_fence=..., reason=...`
  ([skip a fence](../../../docs/warpdrive/dropping-down.md#skip-a-redundant-thread-sync-fence)),
  and rerun that check over every configuration the skip depends on.
- A stage whose copies vary (ragged edges, an operand loaded once) takes `produce(bytes=n)`. Compute the
  count once, clamp it, and use it for both `bytes=` and the branches. The TMA check reports a runtime
  count as `unverified`, so test empty, partial and full stages on the GPU
  ([variable bytes](../../../docs/warpdrive/channels.md#variable-bytes)).
- A role that TMA-stores shared memory it wrote needs the proxy fence before the store and a
  commit and wait before it returns
  ([hand-written TMA stores](../../../docs/warpdrive/dropping-down.md#hand-written-tma-stores));
  run `ptx_check.check_bulk_copies` on the kernel's PTX to find a missing one. A TMEM ring
  whose stage is reused declares `release_fence="tmem_load"` when its consumer loads from it.

## Validate and hand back

Use the repository's [testing tiers](../../../docs/warpdrive/testing.md) and its GPU
reservation rules. Verify imports point at this checkout before running tests. Keep launches
bounded by a process timeout; a timeout is a failure requiring diagnosis, not a performance
measurement or permission to extend the run.

Test the operation's numerical and lifecycle contract: one item, stage/phase wraparound,
supported empty/ragged work, multiple persistent items, repeated launches, and the advertised
schedule/cluster variants. For newly introduced async or alias lifetimes, add targeted
ordering tests and appropriate sanitizer checks. Don't run long campaigns merely because the
maintainer catalog lists them; follow the repository's scope and authorization rules.

[Check the design](../../../docs/warpdrive/playbook.md#check-the-design-against-the-kernel)
against `op.describe()` before and after compilation. Change inputs between dependent launches.
[Pass fresh PTX and SASS](../../../docs/warpdrive/tracing.md#check-ptx-and-sass) to `describe()`
for synchronization findings and possible `BRA.U.ANY` loops around MMA or TMA.

Establish correctness before benchmarking. The example `bench_*.py` scripts next to each
kernel show the interleaved CUDA-graph timing pattern; [tracing](../../../docs/warpdrive/tracing.md)
and the [profiler](../../../docs/warpdrive/profiler.md) show where role time goes. Compare a fixed
workload and reference, keep
buffers alive throughout timed/replayed work, and report codegen/resource changes when they
are relevant. A compile-only check or a profiler plan is not a correctness or speed result.

Deliver the runnable kernel and wrapper, tests and reproduction commands, the role/channel
sketch, and any remaining limitations or raw/unverified sites. Report tests that couldn't run
as validation gaps. Finish the authorized implementation and checks; don't stop at a skeleton
or silently broaden the supported input domain.
