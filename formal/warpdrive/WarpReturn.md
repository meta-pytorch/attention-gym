# A warp-aggregated EMPTY return

[`WarpReturn.lean`](Warpdrive/WarpReturn.lean) models one CTA-local, v0 EMPTY generation
of a physical stage. The next generation's matching acquire, issue and refill write
are its endpoints. For each bound warp `w`, each lane `l` and each listed generic
SMEM read occurrence `k`, `readToRefill` recovers this path from any admitted prefix
that contains the refill effect:

```text
read(w,l,k) → lane done → same-lane proxy fence → enter bar.warp.sync
    → all lanes entered under 0xffffffff → elected arrive(w)
    → all bound warps counted → matching successful EMPTY acquire
    → issuer's next TMA issue → that copy's refill effect
```

The reader need not be the leader. Each bound warp gets one ghost ticket and an
arrival spends it exactly once. `counterExact` equates the pre-reset pending units
with the initialized warp count minus the number of admitted arrivals; `releaseReady`
and `releaseExactlyOnce` express the single phase flip. The explicit release marker
names the zero-count cut; hardware resets the register as part of the last arrival,
not as a later instruction. EMPTY has zero transaction count. A run can end anywhere;
there is no progress assumption or right to treat an unfinished generation as released.

## Source and interpretation

- In [`channels.py`](../../attn_gym/warpdrive/channels.py), `Handle.release` calls
  `_End._signal`, and `_End._arrive` runs `_fence` and `before_sync` before the `Warps`
  branch executes `cute.arch.sync_warp()` outside `elect_one()`. Only the elected thread
  calls `_thread_arrive`. CTA-local arrivals use `mbarrier_arrive` with one unit and
  CTA release semantics. `arrivals(Warps, threads)` is `threads // 32`;
  `Channel.slot_counts` and the local branch of `derive_scope` in
  [`cluster.py`](../../attn_gym/warpdrive/cluster.py) derive the count for the bound
  senders. CUTLASS DSL 4.8.1's `sync_warp()` defaults to `FULL_MASK = 0xffffffff`.
- [`fences.py`](../../attn_gym/warpdrive/fences.py) derives `smem_async` for generic
  readers of a TMA-filled stage. `fence_view_async_shared()` lowers to
  `fence.proxy.async.shared::cta`; a skipped or opted-out fence needs independent evidence
  for the accessing lane. [`test_warpdrive_warps.py`](../../test/warpdrive/test_warpdrive_warps.py)
  exercises two bound reader warps; [`test_warpdrive_fences.py`](../../test/warpdrive/test_warpdrive_fences.py)
  checks the explicit fence opt-out before TMA refill. Those source tests are not a
  decoder or proof of binary refinement.
- PTX ISA 9.4 [§9.7.15.2][warp] waits for all member lanes at the same mask and
  separately guarantees memory ordering among them. The model uses a single dynamic
  rendezvous with entries from all 32 lanes; it does not combine different loop
  iterations or masks. [§9.7.15.15][elect] also waits for the election mask and
  picks one leader, but gives no corresponding memory-ordering clause. Chapter 8
  [§8.9.4][sync] lists CTA and cluster barriers, not `bar.warp.sync`;
  `Ptx94.Laws.warpMemory` explicitly lifts the warp instruction's prose guarantee
  into the control path between the reader fence and elected arrival. Election or
  compiler reconvergence alone cannot justify that lifting.
- [§9.7.15.16.8–9][phase] requires zero pending and tx counts and describes the
  v0 phase reset and unit arrival. [§9.7.15.16.19][wait] gives the semantics of a
  successful acquire for the completed phase. `Ptx94.Laws.observe` explicitly
  interprets it as synchronization from each counted release arrival. The caller
  must establish the same object and CTA, a valid initialized count, and a successful
  acquire for this generation in the legal parity window. The acquire is by the
  actual issuing lane; a relaxed poll provides no ordering.
- [§9.7.15.4][fence] gives a bidirectional proxy fence within the issuing thread and
  limits it to the covered state space. Chapter 8 [§8.9.5][causality] does not supply
  the generic→async endpoint rule by itself. `Ptx94.Laws.explicitProxy` is the
  conditional X1a interpretation in [OrderAudit.md](OrderAudit.md), after a real
  same-lane fence and a control path built from program order and synchronization.
  `issueEffect` is X2's endpoint rule, not a transitive control edge. `covers` is
  evidence for the physical cell and scope, not an address fact inferred from a trace.

`refillNeedsRead` proves strict trace precedence even without a fence;
`Ptx94.interpret` proves the conditional payload ordering from the stronger
certificate. The model assumes complete extraction of accesses, real per-lane
completion and fence placement, a converged release site, truthful physical warp
bindings, and verified producer acquire→issue and issue→write mappings. A `done`
marker does not make an asynchronous read complete: any extension to such readers
must show their actual completion independently. First-use credit, wrap/parity,
FULL publication, cross-CTA barriers, mixed `Threads`/`Warps`/`Umma` side accounting,
and numerical correctness are outside this one-generation return primitive.

The Lean controls reach a refill with two warps and non-elected readers. They
reject an unfinished lane, a missing lane or inconsistent mask, a missing warp,
and a duplicate election; they also distinguish a bare counted election or a
leader-only fence from a protected read→refill path. These are model checks, not
GPU counterexecutions.

[warp]: https://docs.nvidia.com/cuda/archive/13.4.1/parallel-thread-execution/index.html#parallel-synchronization-and-communication-instructions-bar-warp-sync
[elect]: https://docs.nvidia.com/cuda/archive/13.4.1/parallel-thread-execution/index.html#parallel-synchronization-and-communication-instructions-elect-sync
[phase]: https://docs.nvidia.com/cuda/archive/13.4.1/parallel-thread-execution/index.html#parallel-synchronization-and-communication-instructions-mbarrier-phase-completion
[wait]: https://docs.nvidia.com/cuda/archive/13.4.1/parallel-thread-execution/index.html#parallel-synchronization-and-communication-instructions-mbarrier-test-wait-try-wait
[fence]: https://docs.nvidia.com/cuda/archive/13.4.1/parallel-thread-execution/index.html#parallel-synchronization-and-communication-instructions-membar
[sync]: https://docs.nvidia.com/cuda/archive/13.4.1/parallel-thread-execution/index.html#memory-synchronization
[causality]: https://docs.nvidia.com/cuda/archive/13.4.1/parallel-thread-execution/index.html#causality-order
