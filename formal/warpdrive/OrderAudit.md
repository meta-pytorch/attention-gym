# Order audit: what PTX 9.4 lets us derive for matched TMA FULL/EMPTY

**Verdict.** The ISA text supports the three payload orderings of the
[captured witness](Witness.md) only with **seven interpretation obligations**, not all specified as chapter 8 relations
(X1a, X1b, X2–X6 below). Write→refill is native [§8.9.5][causality] clause 2 once the base path
exists. Write→read and read→refill cross proxies, and §8.9.5 has **no generic↔async
clause at all**: both need an instruction-prose rule promoted to an axiom. Encode X1–X6
as named hypotheses; a Lean proof then shows "ordered under PTX 9.4 **plus** X1–X6", not
"ordered under PTX 9.4".

**PTX 9.5.** Every section this audit quotes has identical normalized text in the 9.5
release, and 9.5 adds no generic↔async clause. The verdict and X1–X6 carry over unchanged;
see [SpecVersions.md](SpecVersions.md).

Source: archived [PTX ISA 9.4][ptx94] HTML, local copy `agent_space/ptx94.html`, SHA-256
`e9e398f342f2882e816c76b62a93cfc1ce7321234e0bf9c74f298f318063517f`. Only this archive and
the witness PTX were read (no web lookups). Quotes are verbatim from it. Scope: one CTA,
`.layout::v0`, weak payload accesses, the qualifiers the witness emits.

## What §8 states, exactly

- **Base causality** ([§8.9.5][causality]): program order, "X synchronizes with Y", and
  their transitive closure. Nothing else enters.
- **Proxy-preserved base causality** (ppbc): X before Y in base causality **and** one of
  1. "X and Y are performed to the same address, using the generic proxy, or"
  2. "X and Y are performed to the same address, using the same proxy, and by the same
     thread block, or"
  3. "X and Y are aliases and there is an alias proxy fence along the base causality path
     from X to Y."
- **Causality**: ppbc, or observation order followed by ppbc. Not transitive.
- **Race** ([§8.7.1][strong]): conflicting, "not related in causality order and … not
  morally strong". Moral strength needs the same proxy and, across threads, both strong.
  The payload accesses are weak (`ld.shared.b16`; the tensor copy "is treated as a weak
  memory operation"), so **every cross-thread payload conflict needs causality**.
- **Synchronizes** ([§8.9.4][sync]): for release/acquire, "a write operation in X precedes
  a read operation in Y in observation order, and the first operation in X and the last
  operation in Y are morally strong". Observation order is "R reads the value written by
  W", possibly through atomic operations ([§8.9.2][obs]).
- **Pattern reach** ([§8.8][patterns]): a release pattern "only affects operations
  occurring in program order before the first instruction in that pattern"; an acquire
  pattern only those "in program order after the last instruction in that pattern".

A generic read and an async write of one location in different threads do not directly
satisfy clauses 1–3 merely because a `fence.proxy.async` is present. For the read→write
pair, the read cannot lead an observation-order edge either. Chapter 8 alone therefore
does not justify the required protection. This is a limitation of that derivation, not
a claim that NVIDIA prescribes a fence that fails in hardware. §8 contains no async-proxy litmus test; the only
proxy litmus (CoWR) is the alias case.

## Rules the derivation needs but the ISA does not state

| | Missing rule | What the ISA does say | Rule to assume |
| --- | --- | --- | --- |
| **X1a** | Generic→async through an explicit fence | [§9.7.15.4][fence]: a proxy ordering "establishes ordering between a prior memory access performed via the from-proxykind and a subsequent memory access performed via the to-proxykind"; bi-directional fences "take effect within a single thread" and their effect "composes with other forms of synchronization according to the rules of the Memory Consistency Model"; with a state space, "limited only to operations performed on objects in the state space specified". The relation and "prior/subsequent" are unnamed. | X generic, X before F in **program order of the same thread**, F a `fence.proxy.async` whose state space covers the byte, F before Y (async) in base causality ⇒ X ppbc Y. |
| **X1b** | Async→generic through bulk completion | [§9.7.10.28.2][async-proxy]: completion "is followed by an implicit generic-async proxy fence. So the result of the asynchronous operation is made visible to the generic proxy as soon as its completion is observed." No thread owns this fence; "observed" is undefined. | W (async write of copy k), k's complete-tx synchronizes with a True **acquire** wait A, A before R (generic) in base causality ⇒ W ppbc R. Result→generic only. |
| **X2** | Async effects in base causality | [§8.9.1.1][async-po]: effects "are ordered after prior instructions in the same thread … but they are not part of the program order"; complete-tx "is ordered only with respect to the memory operations performed by the same asynchronous instruction, and in particular it does not transitively establish ordering with respect to prior instructions from the issuing thread". "Ordered" names no relation. | Use issue→effect and effect→own complete-tx only at payload endpoints. Do **not** make them edges of a transitive graph that could publish the issuer’s earlier work. |
| **X3** | Who performs an async operation | Clause 2 says "by the same thread block"; moral strength says "a scope that includes the thread executing the other operation"; the copy "accesses its mbarrier operand using generic-proxy" and its complete-tx "has .release semantics at the .cluster scope". An async write or complete-tx has no executing thread. | Attribute both to the issuing thread's CTA. |
| **X4** | Which signals a True wait observes | Table 20 makes memory operations `ld`/`st`/`atom`/`red`; mbarrier contents are opaque, so "reads the value written by" is undefined for them. [§9.7.15.16.19][wait] gives prose instead: accesses "requested prior, in program order, to mbarrier.arrive having release semantics during the completed phase by the participating threads of the CTA are performed and are visible to the executing thread". | A True acquire wait on phase p of barrier M is synchronized-with by every release arrive-on and every release complete-tx counted in phase p of M. |
| **X5** | Phase identity of a parity wait | Waits "are valid only for the current incomplete phase, for which waitComplete returns False [and] the immediately preceding phase, for which waitComplete returns True". "At least one test_wait or try_wait … must be performed which returns True … before an arrive-on operation in the subsequent primary phase." Outside the window, and on violating the "must", nothing is specified. No statement that barrier operations form one order consistent with causality. | Barrier operations on one object are totally ordered, consistently with base causality; the operational invariant ([`TmaPhase`](Warpdrive/TmaPhase.lean)) places each wait in its window. Out-of-window is rejected, not modelled. |
| **X6** | "Same address" for the payload | The tensor copy is one "weak memory operation" with no element type; [§8.2.4][vector] decomposes only vector and packed types. A 2-byte load at `B+128` and an 8,192-byte write at `B+128`: "performed to the same address" is undefined for unequal extents. | Scalarize this particular tensor transfer into aligned BF16 effects, each covering two bytes; prove that every overlapping pair has the same element index. This is not a general mixed-size decomposition theorem. |

Consequences worth stating in any verdict:

- The wait bullet for bulk copies ("All cp.async.bulk asynchronous operations using the
  same mbarrier object requested prior, in program order, to mbarrier.arrive having
  release semantics …") **does not apply**: the witness arms (`arrive.expect_tx`, line 86)
  before it issues (line 98), under separate elections. FULL publication rests on the
  copy's own complete-tx release plus X2, X3, X4.
- [§9.7.10.28.1][completion]: "reading from the destination memory location before the
  asynchronous operation completes, exhibits undefined behavior". "Before" names no
  relation, and overwriting the destination by a second copy is not mentioned. Treat
  UB-freedom as: every read is after the completion observation in the X1b sense.
- [§8.7.2][mixed]: the axioms "do not apply if a PTX program contains one or more
  mixed-size data-races". The payload pairs overlap partially, so an unordered pair voids
  the model rather than weakening it. The ISA does not say over which executions "contains"
  is judged; we prove ordering for every execution admitted by the encoding.
- [§8.6.1][strong-proxy] (strong accesses "eventually become observable" across proxies)
  is irrelevant: the payload is weak.

## Derivations for the witness

Events for stage `j`, generation `g`: issue `I`, async write `W`, complete-tx `C`, reader
lane's True FULL wait `AF`, loads `R`, reader lane's fence `F` and EMPTY arrive `E`, issuer
lane's True EMPTY wait `AE`.

| Pair | Base path | Proxy step | External rules |
| --- | --- | --- | --- |
| `W_g` → `W_h`, g < h | `W_g` →X2 `C_g` →X4 `AF_g` →po `E_(h−1)` →X4 `AE_h` →po `I_h` →X2 `W_h` | clause 2 | X2, X3, X4, X5, X6 |
| `W_g` → `R_h`, g ≤ h | `W_g` →X2 `C_g` →X4 `AF_g` →po `R_g` (for h > g, go directly from the observing wait to the later read in that same lane’s po) | **X1b** | X1b, X2, X3, X4, X5, X6 |
| `R_g` → `W_h`, g < h | `R_g` →po `F_g` →po `E_(h−1)` →X4 `AE_h` →po `I_h` →X2 `W_h` | **X1a** | X1a, X2, X4, X5, X6 |

Endpoint premises (stated by §8.8, so obligations rather than gaps):

- The **reading lane itself** has a True acquire FULL wait before its loads, and its own
  fence and release arrive after them, all in its program order. Witness: lane 0 of warp 1,
  lines 133, 142, 144, 153, 155.
- The **issuing lane itself** has a True acquire EMPTY wait before the issue. Witness: the
  wait at line 76 is unguarded, so all 32 lanes run it; `elect.sync` then waits "until all
  threads in the membermask execute the elect instruction" ([§9.7.15.15][elect]).
- The arming lane is not on any payload path; it matters only for phase completion.
- Default qualifiers are the ones used: `arrive` is `.release.cta`, `try_wait` is
  `.acquire.cta`. A `.relaxed` wait "does not provide any memory ordering semantics and
  visibility guarantees" and yields no edge.
- A single signalling lane for a whole warp would not cover other lanes' loads: "the warp
  is not a scope", and PTX gives no order between lanes of a warp.

## Where these rules enter Lean

- [TmaPhase](Warpdrive/TmaPhase.lean) matches the barrier object, counted transaction,
  absolute generation and successful waiter (X4/X5). A wait with matching parity alone
  supplies no edge. The first EMPTY test has an explicit bootstrap convention; it does
  not acquire a previous release.
- [TmaWitness](Warpdrive/TmaWitness.lean) builds positive path certificates *backwards*
  from a reached instruction, locating each predecessor in the admitted prefix. The
  fenced release expands to two microsteps on the arrival path. These are protocol
  dependencies, **not yet §8 base causality**.
- [Ptx94](Warpdrive/Ptx94.lean) interprets the paths for one CTA and one physical BF16
  element. Its `Control` relation composes **only** per-thread program order and matched
  synchronization. X2's issue/effect and effect/completion relations cap the path, never
  enter its transitive closure. Across multiple laps, the reader lane goes directly in
  program order to the last relevant EMPTY arrival. `explicitProxy` requires that the
  fence cover the shared cell as well as follow that read in that thread. `implicitProxy`
  requires observation of the producing copy’s own completion before the consuming read.
- [BulkModel](Warpdrive/BulkModel.lean) instantiates these rules; `baseline` proves
  ordered conflicts for all admitted prefixes without taking an ordering oracle as an
  argument. Withhold bulk completion visibility and `noPublication` rules out write→read;
  disable the return fence and `noReturn` rules out read→refill. These are negative
  results about positive derivations in this fragment, **not** hardware counterexamples.

## Not covered

- The [first EMPTY bootstrap](Bootstrap.md) cannot be justified by the documented window.
  This audit does not prove `mbarrier.init` publication (`fence.mbarrier_init.release.cluster;
  bar.sync`), tensormap-proxy acquisition of the descriptor, and global-memory accesses.
- Clusters, remote barriers, `.cta_group::2`, multicast, `.layout::v1` and report-on.
- tcgen05/TMEM. The bulk-specific X1b does not transfer: the UMMA SMEM section has no corresponding implicit-fence sentence.
- Whether hardware or ptxas honours X1–X6; the 9.5 re-read is in [SpecVersions.md](SpecVersions.md).
- Value visibility (reads-from) and liveness.

[ptx94]: https://docs.nvidia.com/cuda/archive/13.4.1/parallel-thread-execution/index.html
[causality]: https://docs.nvidia.com/cuda/archive/13.4.1/parallel-thread-execution/index.html#causality-order
[strong]: https://docs.nvidia.com/cuda/archive/13.4.1/parallel-thread-execution/index.html#conflict-and-data-races
[mixed]: https://docs.nvidia.com/cuda/archive/13.4.1/parallel-thread-execution/index.html#mixed-size-limitations
[sync]: https://docs.nvidia.com/cuda/archive/13.4.1/parallel-thread-execution/index.html#memory-synchronization
[obs]: https://docs.nvidia.com/cuda/archive/13.4.1/parallel-thread-execution/index.html#observation-order
[patterns]: https://docs.nvidia.com/cuda/archive/13.4.1/parallel-thread-execution/index.html#release-acquire-patterns
[vector]: https://docs.nvidia.com/cuda/archive/13.4.1/parallel-thread-execution/index.html#memory-operations-on-vector-data-types
[strong-proxy]: https://docs.nvidia.com/cuda/archive/13.4.1/parallel-thread-execution/index.html#strong-proxy-accesses
[async-po]: https://docs.nvidia.com/cuda/archive/13.4.1/parallel-thread-execution/index.html#program-order-async-operations
[async-proxy]: https://docs.nvidia.com/cuda/archive/13.4.1/parallel-thread-execution/index.html#async-proxy
[completion]: https://docs.nvidia.com/cuda/archive/13.4.1/parallel-thread-execution/index.html#data-movement-and-conversion-instructions-asynchronous-copy-completion-mechanisms
[fence]: https://docs.nvidia.com/cuda/archive/13.4.1/parallel-thread-execution/index.html#parallel-synchronization-and-communication-instructions-membar
[wait]: https://docs.nvidia.com/cuda/archive/13.4.1/parallel-thread-execution/index.html#parallel-synchronization-and-communication-instructions-mbarrier-test-wait-try-wait
[elect]: https://docs.nvidia.com/cuda/archive/13.4.1/parallel-thread-execution/index.html#parallel-synchronization-and-communication-instructions-elect-sync
