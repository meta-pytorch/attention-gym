# PTX evidence for warpdrive handoffs

**Recommendation:** Prove the CTA-local TMA load → generic shared-memory read → refill
of one slot first. Use separate issue, asynchronous effect, completion, barrier phase
transition, and successful wait events. Do not treat `Slot.raceFree` as a PTX theorem
until the concrete effect and order premises have been discharged. The published Lean
work is a close Hopper precedent, not an available Blackwell TMEM proof library.

## Sources and versions

- **Normative for the witness:** [NVIDIA PTX ISA 9.4][ptx94], CUDA 13.4.1 archived HTML
  (SHA-256 `e9e398f342f2882e816c76b62a93cfc1ce7321234e0bf9c74f298f318063517f`).
  [ISA 9.5][ptx] is newer and is the version to cite for semantics. Every section
  cited here has identical normalized text in 9.5, apart from the four changes reviewed in
  [SpecVersions.md](SpecVersions.md), none of which alters a derivation. Use the archived
  section links below, and only qualifiers supported by the emitted `.version 9.4` and
  `.target sm_100a`.
- **Machine-checked precedent:** Koska, Koska & Koska, [*Formalizing PTX in Lean to
  Prove GPU Kernel Correctness*][paper], 2026-11-03 PDF metadata (SHA-256
  `8865ac7f85b9792b48f51435972d720f5d46066a4c489c7c2087f0c70bfea633`). The paper cites
  PTX ISA **9.4** and reports Lean **4.35.0** with Mathlib. It gives no downloadable
  source revision or build instructions; the author site and targeted GitHub lookup
  did not yield a verifiable copy of this development. A public [scalar ReLU companion
  repository][relu] links a broader `ptxlean` repo that returned 404; the companion
  does not make the paper's TMA proofs importable. Treat the proofs as author-reported,
  not independently reproduced.
- **Available but different:** NVIDIA authors' [ASPLOS 2019 Alloy/Coq artifact][alloy]
  (`ptx.als`, `src11_ptx.v`, Coq 8.4pl6) models the older axiomatic PTX model and
  proves a Scoped RC11 mapping. It is not the Lean development or a model of
  Hopper/Blackwell instruction protocols.
- **Local context:** repo base [`0e9735e9`][repo]. Current
  [`thread_sync.py`](../../attn_gym/warpdrive/thread_sync.py) emits specialized fences at managed
  tcgen05 handoffs unless opted out.

## What the weak model supplies

- [§8.1–8.2][mm]: the model applies to PTX on `sm_70+` (not texture, `ld.global.nc`, or
  surface accesses). Resolve physical byte locations including address space and
  instance (e.g. owner CTA for SMEM), not buffer names. A vector access splits into
  scalar elements; virtual aliases are not automatically interchangeable in causality.
- [§8.7][strong] defines **morally strong** pairwise: program-ordered, or both strong
  with scopes that include each other's thread; also same proxy and, for two memory
  operations, complete overlap. A conflicting pair is a PTX race when neither causally
  ordered nor morally strong. [Mixed-size races][mixed] can invalidate the axioms;
  do not use a read-value proof that simply assumes the missing race away. The first
  bridge can be stricter and require ordering for every conflicting pair.
- [§8.9][sync]: `po` is per-thread; synchronization adds edges (matching barrier
  generations or matching release/acquire patterns, not any two operations of those
  names). Base causality is transitive; **PTX causality is not general reachability**.
  Proxy-preserved base causality has address/proxy conditions, and observation order
  can contribute additional edges. [§8.10.6][causality] constrains reads-from against
  those edges and coherence; it does not make all reads sequentially consistent.
- [§8.9.1.1][async-po]: bulk transfer effects are not in issuer `po`. The implicit
  `complete_tx` orders that copy's effects, **not** arbitrary earlier work of the
  issuer. [§9.7.10.28.2][async-proxy] supplies an implicit generic/async fence for
  bulk operation results once completion is observed. It does not publish unrelated
  generic accesses, nor does a release/acquire signal itself bridge proxies.
  [§9.7.15.4][fence] specifies the separate `fence.proxy.async` (choose a state
  space that covers the accesses). The [tensor copy instruction][tensor] uses the
  tensormap proxy for the descriptor, treats the copy as weak, and assigns
  cluster-release semantics to the associated `complete_tx`. The barrier operand
  and tile payload are different locations. Keep descriptor initialization/publication
  a launch premise for the first theorem.
- [§9.7.15.16][mbar]: a v0 phase completes only when pending arrivals **and** tx-count
  reach zero; tx-count is signed. `arrive.expect_tx` and `complete_tx` are different
  transitions. Attribute bytes to the actual completed transaction, not to a copy
  merely issued. At least one true wait for each phase must occur before an arrival
  in the next phase. A [wait][wait] returning false grants nothing; a true acquire
  wait observes its matched completed phase. A relaxed wait supplies no generic
  release/acquire visibility. Both parity and state-token waits are valid only for
  current/previous phases. Address-space spelling (`.shared::cta` or `.shared::cluster`)
  is not synchronization scope; no remote CTA-scope assumption enters the first theorem.

### Blackwell boundary

[Tensor Memory][tmem] has separate allocation/addressing; do not map TMEM overlap to
SMEM byte offsets. [§9.7.18.6][tcgen] supplies instruction-family rules: `tcgen05.commit`
signals completion of tracked `mma`/`cp`/`shift` of its issuer and CTA group, not
`ld`/`st`; `tcgen05.wait::ld`/`::st` track the respective loads/stores. Pipelined pairings,
warp/CTA participation, and allocation lifetime are separate from handoff ordering.
A true same-thread register dependency on `tcgen05.ld` is respected without
`wait::ld`; it does **not** order the TMEM access against a later overwrite. The
canonical cross-thread examples use the specialized before/after-thread-sync route;
the spec also says standard memory-model synchronization applies. Model the emitted
instructions and their concrete edges, not a universal claim about these fences.

In particular, [§9.7.18.6.5][tcgen-smem] calls `tcgen05.mma`/`cp` SMEM accesses
async-proxy and calls for a cross-proxy fence when locations are shared with generic
accesses. It does **not** give `tcgen05.commit` the implicit generic/async fence
sentence that the bulk-copy and [WGMMA][wgmma] sections contain. Do not generalize
`bulk done → generic access` to `UMMA done → generic overwrite`; that proxy edge
needs its own justification. Likewise, do not reuse SMEM `fence.proxy.async` as a
TMEM completion wait or generalize a [bulk wait][bulk-wait] beyond its documented effects.

## What the published Lean model covers

[Paper §§3–5][paper]: per-thread, deterministic small-step execution given arbitrary
oracle replies (including loads); accept candidates only with compatible bytewise
reads-from, coherence, and construct-specific matching. Async engine effects are
separate from issuer events. Barriers have separate arrivals and returns. Proxy tags,
matching fences, and instruction-specific completion rules constrain cross-proxy
visibility. The checked demonstration closest to this work is the 98-instruction,
two-stage Hopper TMA + mbarrier + WGMMA matmul (16,973 proof lines reported). It is
handwritten PTX, not CuTeDSL/ptxas translation validation.

The paper explicitly leaves **tcgen05/TMEM** and cluster/DSMEM coverage for future
work. Its 81 modeled forms have fixed qualifier combinations. It reports omission
of No-Thin-Air and the Fence-SC axiom (admitting more executions), exact-real float
semantics, an external ISA UB-freedom assumption, and compiler/hardware conformance
assumptions. It proves outputs for consistent *complete* executions and constructs
one complete execution per admissible launch, not progress of all schedules. If
source becomes available, pin its revision and check the exact qualifier cases
before relying on any theorem.

## Concrete boundary and next proof

Start from the single-CTA, plain, `CtaGroup.ONE` path of
[`_TmaToy`](../../test/warpdrive/test_warpdrive_hardening.py) (64×64 BF16, **8,192
bytes** per transfer, `Ring(2, Tma(tx), Threads)`). One physical stage is reused at
work iterations 0 and 2. The fixture allocates SMEM separately from the channel,
so binding alone cannot certify the footprint. The [captured PTX](Witness.md) does
emit the release proxy fence; no kernel modification was necessary. A production analogue for later
extraction is the buffered `lse` channel in
[`fa4_bwd.py`](../../attn_gym/warpdrive/examples/fa4_bwd.py), restricted first to its
one-CTA path. The GEMM `ab` channel hands off directly to UMMA and is not the first case.

| Edge to extract or prove | Justification / guard |
| --- | --- |
| Initialize disjoint `FULL`, `EMPTY` and publish init → first barrier use | Check emitted CTA init synchronization, arrival counts, and first-use parity convention. Initial empty credit is not a release/acquire from a fictitious previous consumer. |
| `arm(FULL,g,8192)` and issue `I_g`; async write `W_g` → `complete_tx(FULL,g,8192)` | Match barrier address, phase, destination footprint and byte count. Arming and copy issue have separate elections; do not assume identical lanes or a per-thread edge from one to the other. Use signed transaction accounting. `I_g` is **not** `W_g` or completion. TMA handle commit is not the signal. |
| `complete_tx(FULL,g)` → `FULL` phase transition → consumer's true acquire of `FULL,g` → generic load `R_g` | Counts and exact wait match provide completion observation. Use bulk's instruction-specific implicit proxy fence to carry `W_g` to `R_g`. Do not rely on the wait section's bullet for bulk operations issued **before** a release arrive: the arm site is statically **before** the issue site; this edge is via the copy's own completion. |
| `R_g` → reader's SMEM `fence.proxy.async` → release arrive on `EMPTY,g` | Per accessing lane, not just a designated signaling lane. With `Threads`, count all participating arrivals; `Warps` would need its own lane-to-signaler argument. Neither the old copy's implicit fence nor a later fence in the producer substitutes for this edge. |
| `EMPTY` phase transition → issuer's true acquire of `EMPTY,g` → next issue `I_(g+1)` → next async write `W_(g+1)` | This return path protects the overlapping read→overwrite, not only publish→read. Issue may follow a valid wait; it cannot create a completion edge to some other waiter. |

**Status of this proof slice:** the [exact textual recognizer](Warpdrive/WitnessDecode.lean),
[inductive phase machine](Warpdrive/TmaPhase.lean), [all-prefix payload theorem](Warpdrive/BulkModel.lean)
and [audit of PTX ordering rules](OrderAudit.md) implement the restricted model. The
model proves all three endpoint directions and has a nonvacuous wrap with two outstanding
copies and reverse completion order. The compiled unfenced profile fails the read→refill
certificate. The [README](README.md) separates machine-checked deductions from remaining
conformance obligations. The typed cursor/address instructions now execute with fixed-width
arithmetic, and the [physical execution theorem](Warpdrive/Admission.lean) projects per-lane
and per-element actions into the abstract proof. The [launch](Launch.md) and [first-wait](Bootstrap.md)
checks give a precise verdict: even for valid positive launch metadata, the first EMPTY
operand is outside the two documented cases. Initialization visibility, guard uniformity,
actual descriptor binding and ISA conformance are not inferred from the CFG.

[ptx]: https://docs.nvidia.com/cuda/parallel-thread-execution/index.html#ptx-isa-version-9-5
[ptx94]: https://docs.nvidia.com/cuda/archive/13.4.1/parallel-thread-execution/index.html
[paper]: https://sf-tensor.com/papers/formalizing-ptx.pdf
[relu]: https://github.com/lschiemanowski/ptxlean_relu_layer/tree/c1f360b9091c241b17e845a5d69d58d7a7844a16
[alloy]: https://github.com/NVlabs/ptxmemorymodel/tree/f0dc6b7f85f34fc19fb76e7495864656276fa002
[repo]: https://github.com/meta-pytorch/attention-gym/tree/0e9735e9935d503aaf9f5620a1abdb2bd9ec4bc8
[mm]: https://docs.nvidia.com/cuda/archive/13.4.1/parallel-thread-execution/index.html#memory-consistency-model
[strong]: https://docs.nvidia.com/cuda/archive/13.4.1/parallel-thread-execution/index.html#morally-strong-operations
[mixed]: https://docs.nvidia.com/cuda/archive/13.4.1/parallel-thread-execution/index.html#mixed-size-limitations
[sync]: https://docs.nvidia.com/cuda/archive/13.4.1/parallel-thread-execution/index.html#memory-synchronization
[causality]: https://docs.nvidia.com/cuda/archive/13.4.1/parallel-thread-execution/index.html#causality-axiom
[async-po]: https://docs.nvidia.com/cuda/archive/13.4.1/parallel-thread-execution/index.html#program-order-async-operations
[async-proxy]: https://docs.nvidia.com/cuda/archive/13.4.1/parallel-thread-execution/index.html#async-proxy
[fence]: https://docs.nvidia.com/cuda/archive/13.4.1/parallel-thread-execution/index.html#parallel-synchronization-and-communication-instructions-membar
[tensor]: https://docs.nvidia.com/cuda/archive/13.4.1/parallel-thread-execution/index.html#data-movement-and-conversion-instructions-cp-async-bulk-tensor
[mbar]: https://docs.nvidia.com/cuda/archive/13.4.1/parallel-thread-execution/index.html#parallel-synchronization-and-communication-instructions-mbarrier
[wait]: https://docs.nvidia.com/cuda/archive/13.4.1/parallel-thread-execution/index.html#parallel-synchronization-and-communication-instructions-mbarrier-test-wait-try-wait
[tmem]: https://docs.nvidia.com/cuda/archive/13.4.1/parallel-thread-execution/index.html#tensor-memory
[tcgen]: https://docs.nvidia.com/cuda/archive/13.4.1/parallel-thread-execution/index.html#tcgen05-memory-consistency-model
[tcgen-smem]: https://docs.nvidia.com/cuda/archive/13.4.1/parallel-thread-execution/index.html#tcgen05-memory-consistency-model-smem-access
[wgmma]: https://docs.nvidia.com/cuda/archive/13.4.1/parallel-thread-execution/index.html#asynchronous-warpgroup-level-matrix-async-proxy
[bulk-wait]: https://docs.nvidia.com/cuda/archive/13.4.1/parallel-thread-execution/index.html#data-movement-and-conversion-instructions-cp-async-bulk-wait-group
