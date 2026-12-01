# When may the default GEMM overwrite an MMA operand?

**The default GEMM waits for whole-MMA completion to establish that an A/B slot has no
remaining readers before reuse.** PTX does not say that the fourth MMA issued is the
last to read shared memory. The argument below
applies to the three-stage, one-CTA-per-tile [default GEMM capture][fixture], not to
multicast, paired CTAs, the accumulator's lifetime, or the numerical result.

For `K=256`, four K64 slabs visit slots `0, 1, 2, 0`. Consider any A or B byte that a
K16 MMA in slab 0 may read and a copy in slab 3 may overwrite. The required order is:

```text
old MMA's operand read → that MMA complete → count-one signal on EMPTY[0], phase 0
    → producer observes that completed phase → its later TMA writes the byte
```

The arrows are *not* all program order. Here is which part comes from the instructions,
which from matching them in this kernel, and which from interpreting ISA prose.

## Which operations does the EMPTY commit cover?

1. **One physical issuer.** Both `.mma` and `.commit` with `.cta_group::1` take an
   “issue from a single thread in the current CTA” ([§9.7.18.5, Table 55][granularity]).
   In warp 5 the elections at PTX lines 2819, 2830, 2844, 2860 and 2873 use `-1`
   (all 32 lanes). Each nonleader skips only the local operation; both paths meet at
   the next election. On a defined path on which all named lanes participate,
   [§9.7.15.15][elect] gives “the same leader thread is elected for the same `membermask`
   every time”; `.sync` waits for all named threads. Thus the four MMAs and the A/B
   commit are issued in order by the **same thread**, without assuming lane 0. Mask
   equality in two different warps would not establish that. The final predicate
   *operand* of each MMA controls accumulator input, not execution of the MMA.
2. **All prior matching issues.** The unrestricted
   `tcgen05.commit.cta_group::1.mbarrier::arrive::one.shared::cluster.b64` at line 2876
   tracks “all prior asynchronous `tcgen05` operations with `.cta_group::1` issued by
   the current thread” ([§9.7.18.12.1][commit]). The [tracked set][tracked] is `mma`,
   `cp`, `shift`, not `ld`/`st`. Thus *each* of lines 2828, 2842, 2856 and 2870 is
   covered; the rule does not say “since the last commit.” The hardware signals once
   **upon completion of the tracked operations**, not once per MMA or when the issuer
   reaches the commit. The [category table][category] lists `.commit` as synchronous;
   the [instruction entry][commit] calls it asynchronous. The argument uses only the
   specified deferred signal, not a stall of the issuing thread. The accumulator commit
   at line 2890 points elsewhere (`base+48`); it cannot satisfy an A/B EMPTY wait.
3. **What completion means for inputs.** The two descriptor operands “represent the
   matrices A and B in shared memory respectively” ([§9.7.18.10.10.1][mma]). The
   emitted `collector::a::discard` means collector contents “can be discarded”; omitted
   B usage defaults to discard. It is not `::use` of a prior fill, an instruction to
   discard the SMEM operand, or a signal that reads ended at issue. Bound the
   *architecturally possible* reads by each decoded descriptor and instruction shape;
   no physical transaction per byte or fixed read sequence is specified. [§9.7.18.6.5][smem]
   explicitly says SMEM accesses are asynchronous and “not subject to the pipelining
   rules above.” The refinement used here is local to one operation: **at its overall
   completion, none of its architectural A/B operand reads remain outstanding**. The ISA
   does not specify an event for each individual read. Its separate *A-read-only* completion
   qualifier expressly “does not signal the overall completion”; that form is absent
   and not supported on `sm_100a` ([§9.7.18.12.1][commit]).

## FULL and EMPTY do different jobs

**FULL: the data is ready for MMA.** Warp 4 arms `base+8s` for 49,152 bytes at line
2736 (`s` is the slot). [`arrive.expect_tx`][arrive] adds the expectation before counting
its one arrival. The A and B copies at 2745 and 2753 name that word. Their expected BF16
destination sizes are 16,384 and 32,768 bytes; the actual tensor maps must agree. Each
`complete_tx` occurs “upon the completion of the asynchronous copy operation,” credits
the amount copied in bytes, and has cluster-release semantics ([§9.7.10.28.5.3][tensor]).
With no other credits, both copies must finish for pending arrivals and transactions
both to reach zero ([§9.7.15.16.8][phase]). The MMA issuer itself passes the true FULL
wait at 2805 and `tcgen05.fence::after_thread_sync` at 2811. A matched [bulk completion
wait][bulk-wait] permits access to the result; the [tcgen05 fence][tc-fence] orders the
later MMA after that wait. The *earlier* arm cannot publish either copy's data.

**EMPTY: the prior readers are done.** Line 2876 targets `base+24+8s`; its signal is
the slot's only counted arrival. [`commit`][commit] accesses its barrier via generic
proxy and specifies cluster scope for the signal. `.shared::cluster` denotes an address
window, not multicast: local CTA addresses “also fall within” that window ([§5.1.7][shared]).
Warp 4 waits on the same local word at 2726; absent qualifiers give `.acquire.cta`
([§9.7.15.16.19][wait]). A true wait on the matching phase observes the counted return.
The later copy issuer itself executed that wait. [§8.9.1.1][async-po] orders bulk-copy
effects “after prior instructions in the same thread” without putting them in that
thread's program order. This supplies the wait-to-overwrite edge. No
`tcgen05.fence::after_thread_sync` is needed to order a subsequent **TMA** this way.

For the four slabs the producer polls EMPTY with parity `1,1,1,0`; the consumer polls
FULL with `0,0,0,1`. The fourth producer wait must observe EMPTY[0]'s completed **phase
0**. The bit alone cannot identify a generation: check initial counts, exclusive signals
and the current/previous-phase window, including a true observation before the next
phase's arrival ([§9.7.15.16.5.1][phases]). Matching these events and the actual
overlapping bytes yields read-before-refill; it need not be a premise.

## Limits of the ISA claim

- **First-use credit is not a completed phase.** Initialization at lines 102 and 107,
  followed by `fence.mbarrier_init.release.cluster; bar.sync 0`, starts the objects at
  phase **0** ([§9.7.15.16.12][init]). On a virgin slot the producer nevertheless asks
  for parity **1** at 2726. The MMA warp also asks for **1** on the virgin accumulator
  EMPTY at 2783, before it even reaches its A/B loop. Neither has an actual preceding
  completed phase. The [wait specification][wait] supplies no initial phase −1.
  Admit that first-use convention explicitly; it carries no earlier reader's release.
- **A timeout is not permission.** `try_wait` can resume “before the phase completes
  following a system-dependent time limit.” Only true exits the loop. `@P1 bra.uni DONE`
  requires “identical values for the guard predicate and branch target” for co-executing
  active lanes ([§9.7.14.3][branch]); identical addresses/time hints do not establish
  identical results on every retry. Neither a guaranteed successful wait nor uniform
  observations on all possible executions follow from this PTX. See [Bootstrap](Bootstrap.md).
- **Completion order is not automatically chapter-8 causality.** Both payload accesses
  use the *same async proxy* ([MMA][smem], [TMA][bulk-proxy]); the barrier uses a
  different location. No generic payload access needs to be bridged here. Unlike the
  TMA `complete_tx`, the commit's specified cluster-scope `arrive-on` is not explicitly
  given generic `.release` semantics. Use its instruction-specific completion signal,
  not a supposed release of everything before it. [§9.7.18.6.4.2][implicit-before] says
  commit implicitly performs `before_thread_sync`; its [cross-thread example][example]
  ends in a tcgen05 load, **not** a TMA overwrite. [§8.9.5][causality] preserves base
  causality for the same address, proxy and thread block *if base causality has been
  established*. Chapter 8 does not define MMA byte events or supply all the links from
  instruction-specific completion and observation to that relation. A formal model
  must state its event interpretation, including attribution to the issuing CTA and
  matching physical bytes. A subsequent bulk `complete_tx` does not transitively
  publish the copy issuer's prior work ([§8.9.1.1][async-po]).

This is an operand-lifetime argument for well-defined returning paths under the stated
first-use convention, not unconditional ISA race freedom, liveness, or an account of
microarchitectural memory traffic. It presupposes live, published, nonaliased barrier
objects and correctly bound, immutable tensor maps; the opcodes alone do not certify these.

**Sources.** [PTX ISA 9.4, CUDA 13.4.1 archive][isa], verified byte-identical to
`agent_space/ptx94.html` (SHA-256 `e9e398f342f2882e816c76b62a93cfc1ce7321234e0bf9c74f298f318063517f`).
Fixture line numbers are for [the `sm_100a` PTX][fixture], SHA-256
`0747a2a8d5471ceabff3879bd888f071b75723b3a3c84cd51b4e91e2a509e33d`.

[fixture]: fixtures/gemm-default.ptx
[isa]: https://docs.nvidia.com/cuda/archive/13.4.1/parallel-thread-execution/index.html
[elect]: https://docs.nvidia.com/cuda/archive/13.4.1/parallel-thread-execution/index.html#parallel-synchronization-and-communication-instructions-elect-sync
[granularity]: https://docs.nvidia.com/cuda/archive/13.4.1/parallel-thread-execution/index.html#tcgen05-ops-execution-granularity
[commit]: https://docs.nvidia.com/cuda/archive/13.4.1/parallel-thread-execution/index.html#tcgen-async-sync-operations-commit
[category]: https://docs.nvidia.com/cuda/archive/13.4.1/parallel-thread-execution/index.html#tcgen05-memory-consistency-model-async-operations
[implicit-before]: https://docs.nvidia.com/cuda/archive/13.4.1/parallel-thread-execution/index.html#tcgen05-memory-consistency-model-canonical-sync-patterns-non-pipelined-same-thread
[tracked]: https://docs.nvidia.com/cuda/archive/13.4.1/parallel-thread-execution/index.html#tcgen05-memory-consistency-model-mbarrier-completion
[mma]: https://docs.nvidia.com/cuda/archive/13.4.1/parallel-thread-execution/index.html#tcgen05-mma-instructions-mma
[smem]: https://docs.nvidia.com/cuda/archive/13.4.1/parallel-thread-execution/index.html#tcgen05-memory-consistency-model-smem-access
[arrive]: https://docs.nvidia.com/cuda/archive/13.4.1/parallel-thread-execution/index.html#parallel-synchronization-and-communication-instructions-mbarrier-arrive
[tensor]: https://docs.nvidia.com/cuda/archive/13.4.1/parallel-thread-execution/index.html#data-movement-and-conversion-instructions-cp-async-bulk-tensor
[phase]: https://docs.nvidia.com/cuda/archive/13.4.1/parallel-thread-execution/index.html#parallel-synchronization-and-communication-instructions-mbarrier-phase-completion
[bulk-wait]: https://docs.nvidia.com/cuda/archive/13.4.1/parallel-thread-execution/index.html#data-movement-and-conversion-instructions-asynchronous-copy-completion-mechanisms-mbarrier
[tc-fence]: https://docs.nvidia.com/cuda/archive/13.4.1/parallel-thread-execution/index.html#tcgen05-special-sync-operations-fence
[shared]: https://docs.nvidia.com/cuda/archive/13.4.1/parallel-thread-execution/index.html#shared-state-space
[wait]: https://docs.nvidia.com/cuda/archive/13.4.1/parallel-thread-execution/index.html#parallel-synchronization-and-communication-instructions-mbarrier-test-wait-try-wait
[async-po]: https://docs.nvidia.com/cuda/archive/13.4.1/parallel-thread-execution/index.html#program-order-async-operations
[phases]: https://docs.nvidia.com/cuda/archive/13.4.1/parallel-thread-execution/index.html#parallel-synchronization-and-communication-instructions-mbarrier-primary-phase
[init]: https://docs.nvidia.com/cuda/archive/13.4.1/parallel-thread-execution/index.html#parallel-synchronization-and-communication-instructions-mbarrier-init
[branch]: https://docs.nvidia.com/cuda/archive/13.4.1/parallel-thread-execution/index.html#control-flow-instructions-bra
[bulk-proxy]: https://docs.nvidia.com/cuda/archive/13.4.1/parallel-thread-execution/index.html#async-proxy
[example]: https://docs.nvidia.com/cuda/archive/13.4.1/parallel-thread-execution/index.html#tcgen05-memory-consistency-model-canonical-sync-patterns-non-pipelined-diff-thread
[causality]: https://docs.nvidia.com/cuda/archive/13.4.1/parallel-thread-execution/index.html#causality-order
