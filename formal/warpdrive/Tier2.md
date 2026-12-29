# Tier 2: `wdcheck`, a compiled PTX translation validator

`wdcheck kernel.ptx kernel.cert.json` decodes one PTX module and checks each channel of its
[certificate](CertContract.md) against every lane of the decoded program. A `verified` channel has no
undefined step (V1) and no unordered conflict on its storage (V2), for every launch in the domain below,
every interleaving and every trip count. No kernel has Lean of its own.

**The [19-kernel survey](#beyond-the-kernels-above) verifies 30 channels in eight kernels, up from 22 in six.**
Six are in KDA. The two new GDN results are a ring whose consumers signal in different ways and a ring whose
consumer depends on the physical stage. None of these results claims an entire attention kernel. Read the printed
assumptions and storage ranges for each verdict.

```sh
cd formal/warpdrive && lake build wdcheck   # the default `lake build` does not include it
CUTE_DSL_ARCH=sm_100a CUDA_VISIBLE_DEVICES= pytest test/warpdrive/test_formal_tier2*.py  # from the root
```

`tier2_export.run(ptx, op)` writes the certificate and runs the binary. Exit 0 means that no channel is
refused; an `uncovered` channel is not verified and may even have a race, so read the count line. Exit 1 is a refusal and exit 2 an
unreadable input.

`run(ptx, op, steady_loads=True)` lets a verdict assume [`steadyLoads`](#assumptions). A kernel whose work schedule sits in
global memory needs it. Without it such a kernel is refused.

### What it reads

The decoder splits the text into tokens, parses them by a grammar, and gives a meaning to the syntax tree only. Before it uses
the tree, it prints it and compares the result with the tokens of the text, one by one. Any difference is exit 2, so no
rule of the grammar can drop or misread a token. Only the lexer can lose text, and it leaves out blanks and `//` comments.
An operand with a form feed in it is kept as raw tokens, which no instruction can match.

The comparison covers spelling only. It does not cover name resolution: which register or parameter a name stands for is a
separate, trusted step. It follows what `ptxas` 13.3 does. A register belongs to the innermost block that declares it. A name
that ends in digits may be a register of a range: `ptxas` splits off all the digits and reads them as a number that wraps, so
`a02` and `a4294967298` are register `a2` of `a<4>`, and `a10` is never a register of `a1<2>`.

What the grammar does not know is exit 2. That covers block comments, `,,`, a missing comma, sums, a blank inside an
opcode such as `bar.sync .aligned`, no blank behind one such as `add.s32%r1, ...`, and any character outside ASCII that is not
in a comment or a string. A statement must end its line, except in a block that opens on the same line, such as
`{ .reg .b16 l, h; mov.b32 {l, h}, %r280; }`.

The decoder reads `__dynamic_shmem__0`, the special registers and `%r7` by name in every scope, so a declaration may not give
such a name another meaning:

- In the entry it accepts only ranges such as `.reg .b32 %r<41>;`, with a prefix that NVVM uses.
- In a nested block it accepts single registers and short ranges such as `a<4>` with a plain name, or single ones with such
  a prefix and a number. An inner `%r7` is a register of its own. The numbered `%warpdrive_tmem_drain_N` registers
  that FA4 uses for arrival state are also ordinary scoped locals: the tag waives no check here.
  The window's name is refused, and so is every other `%` name. So are a range whose prefix ends in a digit, such as `a1<2>`, and a name whose last digits have a leading zero
  or are more than nine.
- Any other declaration in the body, such as `.shared` or `.param`, is unreadable. So is a parameter that takes one
  of these names.

An `ld.param` reads a value that every lane shares only if its address is the name of a declared parameter of the entry, with
or without an offset, and no register in scope can take that name. A register can if it has the same name, or if the
name is the prefix of a range in scope with digits behind it, such as `a02` or `a7` next to `a<4>`. From any other
address the load reads an unknown value. So does a load of type `.s8`, `.s16` or `.s32`, which may extend the sign.

The module must have one SMEM window, `.extern .shared .align 1024 .b8 __dynamic_shmem__0[];`, and a
one-dimensional `.reqntid` for the kernel. A bundled module may have several entries. The decoder parses and reprints
**all** of them. By default there must be exactly one. If the certificate's thread count identifies a unique entry,
`wdcheck` can select that entry by name. It prints the name, which is also an argument of the theorem. Nothing is
claimed of the other entries.

Before the entries, the grammar accepts function declarations (`.extern .func` or `.func` ending in a semicolon)
and initialized global byte arrays such as assertion strings. No function definition is accepted, even if unused.
A call may have block-local `.param` variables for its arguments, without shadowing entry parameters, the SMEM window
or registers. A reachable `call` is still an unmodeled instruction (V1 refusal). In `gdn_tinv` only the 32-thread helper
calls `__assertfail`; the verdict names the 384-thread entry.

## The theorem

[`wdcheck_sound`](Warpdrive/Tier2/Proof.lean):

```lean
theorem wdcheck_sound (read : Ptx.decode text entry = .ok k)
    (script : S.ok k C.steady = true) (shared : C.shared.all (S.shares k) = true)
    (sane : C.sane = true) (lay : C.ok k = true)
    (closed : ∀ t < k.threads, ∀ lead, ∃ T, C.closed k t lead split T = true) :
    ptx entry text = some k ∧ (∃ l, Domain C.size C.steady C.bytes C.spans l) ∧
      Verified.Defined  k (contract (ptx entry) C.profile C.bytes C.spans) ∧
      Verified.RaceFree k (contract (ptx entry) C.profile C.bytes C.spans)
```

`#print axioms`: `[propext, Classical.choice, Quot.sound]`. There is no `sorry` and no `native_decide`.
[Main.lean](Warpdrive/Tier2/Main.lean) can print `verified` only for an `Accepted` channel, a structure that holds the
conclusion of this theorem for the text it read.

| Step | Where |
| --- | --- |
| `Script.ok`: the lanes of each warp take the same turns, that is, run the same aligned instructions and go the same way at each branch that decides about one. It looks at the program alone, at no channel. | [Script](Warpdrive/Tier2/Script.lean), [Warp](Warpdrive/Tier2/Warp.lean) |
| `Plan.ok` checks the layout and re-runs the Tier 1 checker `Cert.View.check`. `Plan.closed` checks, for each lane, a table of abstract lane states closed under `Plan.step`. | [Check](Warpdrive/Tier2/Check.lean) |
| The search finds the script, the plan's tables and the lane states. It is untrusted. | [Search](Warpdrive/Tier2/Search.lean) |
| Every reachable machine state has each lane in its table and a Tier 1 execution behind the whole CTA. | [Core](Warpdrive/Tier2/Core.lean), [Inv](Warpdrive/Tier2/Inv.lean), [Proof](Warpdrive/Tier2/Proof.lean) |
| No accepted step is a fault (V1). | `step_safe` in [Lane](Warpdrive/Tier2/Lane.lean), `Script.sound` in [Warp](Warpdrive/Tier2/Warp.lean) |
| Tier 1 order becomes PTX order; `certContract` orders the conflicts. No two producer lanes own the same word; ordinary stores by one lane are ordered, whereas its copies must be disjoint within each lease. A one-lap channel may skip the completion before its return, so its case shows that only accesses of one epoch conflict and orders them by the lemmas behind that theorem (`Cert.inv`, `Cert.linked`, `Cert.opposite`) directly. | [Race](Warpdrive/Tier2/Race.lean) |
| Tier 1's waits for bulk-store groups are waits in the PTX run that cover the same stores. | `Grouped.next` in [Groups](Warpdrive/Tier2/Groups.lean) |
| Cell-level conflicts give `Verified.RaceFree`. | `raceFree_of_cells` in [Bridge](Warpdrive/Tier2/Bridge.lean) |

**Channels it can check.** Each side of a single-CTA ring may have several roles, each joining every epoch.
[Crews](Warpdrive/Tier2/Crews.lean) matches each role to a distinct range of lanes and its Tier 1 seat. The programmed
arrival count is the **sum** of their credits: one per thread for Threads and CpAsync, one per warp for Warps and
one per elected engine issuer for UMMA or TMA. The producer has one mechanism; a TMA or UMMA producer is a single
warp. TMA also owes the bytes of its fill, possibly in several copies. Consumer roles may mix Threads, Warps and UMMA.
For example, the EMPTY words of `gdn_bprop_summary.dout` count 128 thread arrivals plus one UMMA commit.
[Ring](Warpdrive/Tier2/Ring.lean) counts a delayed signal as issued before it arrives, but grants the stage only
on the **actual phase advance**. Joining the same side gives no order between two roles' accesses. Every PTX
access to a covered stage must fit its role: only the producer writes, only the consumer reads, and the checker
rejects overlapping producers even across roles. Tier 1 alone is not a byte-disjointness proof.

For simple SMEM handoffs with one effect per side, the exporter can also check each physical stage as a depth-one
ring. This handles overlapping leases or rotating roles when each stage has the same participants every lap (the
stride divides the depth). Each part has its own checked view, barrier pair and byte ranges; **every** part must
pass on the complete PTX for a single verified verdict. The verdict is the conjunction of the listed claims, not a
proof that the exporter chose the intended partition. The exporter also looks for raw SMEM allocations ahead of
`begin_roles` in the captured IR. As with other proposed offsets, check the printed ranges.

### Non-bulk copies

`cp.async.ca.shared.global` writes 4, 8 or 16 naturally aligned bytes in SMEM; `.cg` writes 16. A source size must not
exceed the copy size. A shorter or ignored source still writes the whole destination, with zero padding. Global
source addresses and data are outside the claim. The write is an asynchronous **generic-proxy** effect, not a
`st.shared`. A lane's `cp.async.mbarrier.arrive.noinc` contributes one credit after that lane's earlier copies land.
Only those copies get the completion edge. It does not publish ordinary stores; the checker rejects a generic store
into a CpAsync ring. Order cannot pass through the copy effect to relay an earlier acquire. A separate relay edge
requires `asyncRelay` (PTX ISA 9.5 §§8.9.1.1, 9.7.15.16.18–19). There is no support for the count-incrementing arrival
or non-bulk group commit/wait. An outstanding covered copy at return is refused.

A copy into a stage that an MMA or the TMA reads through the async proxy is never ordered: `Orders` wants the `smem_async`
completion that `pairRequires` asks for from the copying lane, after a step of that lane, and a copy's landing is no step.
So the semantics itself excludes the pair. It does not rely on the checker, whose `copySides` refuses such a channel.

A channel that hands over SMEM and TMEM at once is judged in two parts. `ds.smem` is its rendezvous with the SMEM alone, and
a verdict on it says nothing about `ds.tmem`, which stays uncovered.

### One signal per warp

FA4 gives a stage back with `bar.warp.sync -1`, an `elect.sync` and one arrival by the elected lane. The semantics splits the
`bar.warp.sync` of a warp into two events per lane: it comes (`rally`) and it goes on (`disperse`), which it may only when
every lane of the warp has come. What each lane did before the first is ordered ahead of what any of them does
behind the second. PTX gives the instruction this order; a verdict that uses it names `electedLane`.

To Tier 1 every lane gives its stage back at that `bar.warp.sync`. So each lane, not only the elected one, must have made its
last access and its completions by then, and the elected lane then owes exactly one arrival before it waits again. The mask
counts by its value, so `0xffffffff` and `4294967295` are `-1`. With any other mask, or one in a register, the instruction is
[refused](#what-counts-as-undefined-v1). Which `bar.warp.sync` belongs to an arrival is found by the search and
checked, for each lane.

### Bulk-store groups

A bulk store out of SMEM reads its source at some later time. `cp.async.bulk.commit_group` closes the group of those that
the lane issued since the last one, and `cp.async.bulk.wait_group[.read] n` returns once all but the lane's `n` newest
groups are done. The semantics counts the groups in the lane's own history: the wait is ordered behind each store
with more than `n` groups closed since it. The lane must have reached the wait that covers its stores before it gives the stage
back. A wait whose `n` is not the certificate's covers nothing, even if it is smaller. Copies into global memory have no
effect there.

For a verified channel this also discharges the [grant premise](CertContract.md#grant) that Tier 1 leaves
open: `Core.grant` derives it from the barrier words of the run.

### What counts as undefined (V1)

Beside barrier misuse and accesses outside the window:

- **Aligned instructions.** Every lane of a warp must run a `.sync.aligned` instruction, or `bar.sync`, together.
  Lanes interleave freely here, so `Astray` states it on histories: the lanes of a warp run the same aligned
  instructions in the same order, and go the same way at each branch that decides whether one runs. A branch
  decides when one side can return without the instruction and the other cannot (control dependence, closed
  under itself; `steer` in the decoder). So does a branch that picks which instruction computes a value that such a guard
  is made of. A guard `@p` on an aligned instruction is refused outright. On CTA barriers (`bar.sync` / `barrier.sync.aligned`), §9.7.15.1 states CTA-wide agreement on the condition while allowing different warps to use distinct barrier ids with thread counts (as `fa4_bwd` does with `bar.sync 4, 128`), so `Astray` enforces the per-warp reading here.
- **Mbarriers that nobody initialized.** A wait, arrival or commit on such an mbarrier is undefined. `bar.sync` alone does
  not rule it out: "Barriers exclusively waiting on arrivals from exited threads are always released" (PTX ISA 9.5
  §9.7.14.7, `exit`), and `ret` in an entry ends the thread too. So `bar.sync` passes when every lane of the CTA has reached
  it or has returned, and a lane that still owes an `mbarrier.init` may neither pass it nor return ahead of it.
- **Part of a warp at `bar.warp.sync`.** It "is undefined if the executing thread is not in the membermask" (§9.7.15.2). The
  check knows the lanes of a whole warp only, so any mask but a literal whose value is -1 is undefined to reach.
- **Barriers of the CTA.** They are `bar.sync` and `barrier.sync`, with or without `.cta` and, for `barrier`, `.aligned`. The
  barrier counts by its value: `0x0` is barrier 0, where all lanes of the CTA wait. With a register ID the checker requires a
  literal positive thread count divisible by 32 and proves the ID is in 1..15 at each visit. Unknown IDs, numbers above
  15, barrier 0 with a thread count, and dynamic thread counts are undefined to reach.
- **Size of a bulk copy.** The size operand of `cp.async.bulk` and `cp.reduce.async.bulk` must be a multiple of 16
  (§9.7.10.28.4.1 and .2). This holds for every copy a lane runs, whichever channel it belongs to.
- **Natural alignment.** An `ld.shared` or `st.shared` of `n` bytes needs an address that `n` divides, and an
  mbarrier one that 8 divides.
- **MMA operands in row 0.** For 128-byte rows a K-major operand's 32-byte K slice must start at most 96 bytes
  into the first 1 KiB swizzle atom ([GemmOperand.md](GemmOperand.md)). An MN-major operand or one with 32-byte
  rows must start at the beginning of its atom. Instruction descriptor bits 15 and 16 select MN-major for A and B
  separately. The footprint is counted from the beginning of the first atom.
- **Barrier words in a stage.** `mbarrier.init` writes the 8 bytes at its address. Those bytes, and the operand of
  every other barrier instruction, must miss each stage the channel covers.

To verify, a deciding guard must have a formula that is the same for the whole warp: over parameters, `%ctaid`, what lane 0
broadcast, registers that were already equal at the last turn, and, with `steadyLoads`, loads from an equal address.
A loop of unknown length may hold aligned instructions if its guard is such a formula.

## What you trust

1. **The semantics**, [Spec.lean](Warpdrive/Tier2/Spec.lean): the instruction effects, barrier accounting,
   happens-before edges and faults. It is one reading of PTX ISA 9.5.
2. **The decoder**, [Ptx.lean](Warpdrive/Tier2/Ptx.lean). An instruction it does not model is undefined to reach.
   It also finds the branches that decide about aligned instructions, and rejects code from which no path returns.
   Lanes that part at any other branch are taken to rejoin before the next aligned instruction, as they do
   after an `elect.sync` block; PTX does not promise where. `shfl.sync.idx.b32 d, a, 0, 31, -1` (also clamp 0) is lane 0's broadcast to its
   warp; the other `shfl.sync` forms it knows give an arbitrary value. `vote.sync` in its `.all`, `.any`, `.uni` and `.ballot` forms
   with mask -1 gives every lane of the warp the same value, and nothing says which. PTX says so for the first three, and that
   `.ballot` copies each lane's predicate into its bit. `mapa.shared::cluster.u32 d, a, r` gives `a` itself, the same number, if `r` is
   the CTA's own `%cluster_ctarank`, and else an unknown function of `a` and `r`. PTX says only that `d` is the address in
   CTA `r` that corresponds to `a`. A `cvt` may write a register wider than its result type. `ptxas` then extends the sign of
   a signed result to the **declared width of the register**, and fills with zeros for any other type (§9.7.10.24, §9.4.1).
   The decoder does the same for the signed forms it computes (`s8.s32`, `s16.s8`, `s32.s8`, `s32.s16`), with the
   width from the entry's `.reg`. It keeps no width for a register of a nested block, so there the result is an unknown
   function of the operand, as for every other signed `cvt`. The comparison of the tree with the text does not cover
   the lexer.
3. **The Lean kernel** (4.19.0) and the three axioms.
4. **The Lean compiler and runtime**, with the C compiler that builds the binary. The premises are
   evaluated by compiled code, not by the kernel. No Lean proof object exists for one PTX file.
5. **The premises each verdict prints:** the bytes a copy moves, a bound on each MMA's operand extents, and the size
   of the SMEM window. The search takes a copy's bytes to be the part of a stage from its address to where another copy
   starts, or to the end of the stage, and an operand's extent to reach the end of its stage. The buffers and the window size
   come from the certificate; for a ring that names no buffer, that is its declared bytes per stage, placed by its first copy.
   Nothing compares the bytes with the copy's tensor map, or an extent with the M, N and K of the MMA's instruction
   descriptor. The major-ness comes from the instruction descriptor if the check can derive its value. If it cannot and an
   operand starts inside an atom, the MMA is taken to have no MN-major operand, and the verdict prints that as a premise
   of its own (`Profile.kMajor`). Both alternatives of GEMM's descriptor select K-major operands; the checker now
   tracks both values. The **swizzle is a premise**, not proved from size or decoded from the high descriptor bits.
   For each operand with a span below 1 KiB, the premise specifies 32-byte rows (256-byte atoms); otherwise it specifies
   128-byte rows (1 KiB atoms). A verdict prints the assumed layout for each operand.
6. **The launch domain:** a 1 KiB-aligned SMEM window in the first 256 KiB; lanes numbered so that a lane's warp is
   `%tid.x / 32` and its `%laneid` is `%tid.x % 32`, which PTX does not promise; an `elect.sync` that always picks
   the same lane of a warp; and parameters and `%ctaid` that read the same in every lane.
7. **ptxas, the driver and the GPU** implement PTX.

Some instructions have no effect in the semantics:

| Instructions | Why they may be ignored |
| --- | --- |
| `membar`, `fence.acq_rel`, `fence.sc`, `fence.mbarrier_init`, other `fence.proxy` forms | They only add order. Without them the check sees more races, never fewer. |
| `bar.sync` and `barrier.sync` on barriers 1 to 15, literal or proved in range | They only make lanes wait and add order. Nobody waits there, so lanes interleave more freely than on the GPU. A rendezvous that hangs is a liveness failure, which is [not claimed](#not-claimed). Barrier 0 is modeled, and every other form is [undefined](#what-counts-as-undefined-v1), as is a `bar.warp.sync` with a mask other than -1. |
| `setmaxnreg.dec`, `setmaxnreg.inc` | They move registers between warps. That no live register is given up is up to the compiler; `wdcheck` does not check it. `setmaxnreg.try_inc` writes a predicate and is refused. |
| `tcgen05.relinquish_alloc_permit`, `tcgen05.dealloc` | They concern the TMEM allocation's lifetime, which is [not claimed](#not-claimed). |
| `st.param` | It writes a call argument, not SMEM. Reaching the call itself is a fault. |
| `st.global`, `tensormap.replace` on a descriptor in global memory | Global memory is not claimed. |
| `griddepcontrol` | It orders grids, and one launch is claimed. |

Those that are `.aligned` must still be run by a whole warp together.

The certificate, the exporter and the search are not trusted. An error there can cause a refusal, or a
verdict about different storage than intended: `Profile` takes the channel's offsets from the certificate. Each verdict
therefore prints what it covers: the offsets of the mbarriers, and the byte ranges of the stages or the TMEM allocation. A
channel for which the certificate names no storage is refused.

### Assumptions

Verdicts name these when they use them:

| Name | Meaning |
| --- | --- |
| `asyncRelay` | An engine's barrier signal carries what its issuer did before. PTX §8.9.1.1 does not give this for a transaction count. |
| `electedLane` | `bar.warp.sync -1` orders what the lanes of the warp did before it ahead of what any of them does after it, so one lane may signal for all. |
| `mmaReuse` | An MMA's SMEM operand reads are done when its commit signals. |
| `freshParity` | A parity-1 wait on a barrier with no completed phase is defined and passes. |
| `uniformWait` | The guard of a `bra.uni` is uniform. |
| `steadyLoads` | The lanes of a warp that run the same load from the same address after the same turns read the same value, in global memory and in SMEM. It holds if nobody writes the kernel's work schedule while it runs. The caller must allow it (`steady_loads=True`), and a verdict uses it only if the script needs it. In `gdn_recompute` it also stands for the refused `sched` channel: the compute lanes load the next row from its stage (L3568) and loop on it. |

## Results

PTX from CuTeDSL 4.8.1 for `sm_100a`, compiled offline. The verdicts and instruction counts use the rebased kernels.
Timings in this detail table only are historical (before the rebase): median of five runs on a 144-core Neoverse-V2 host, with
process start and decoding. The channels run in parallel, and so do each channel's lanes, in 32 tasks.

| Module | Verdict | Assumes | Wall | CPU |
| --- | --- | --- | --- | --- |
| `reuse-second.ptx`, 97 instructions, 64 lanes | `tiles` verified | nothing beyond the fragment | 0.05 s | 0.1 s |
| `reuse-first.ptx`, 111 instructions, 64 lanes | `ld` verified | nothing beyond the fragment | 0.05 s | 0.1 s |
| `Gemm()`, 2,688 instructions, 256 lanes | `ab` verified | `asyncRelay`, `mmaReuse`, `freshParity`, `uniformWait` | 0.5 s for both | 5.7 s for both |
| | `acc` verified, including the return | `freshParity`, `uniformWait` | | |
| `fa4_bwd`, 2,797 instructions, 512 lanes | `k`, `v` verified | `asyncRelay`, `mmaReuse`, `freshParity`, `uniformWait` | 0.7 s each | 54 s for all |
| | `lse`, `dpsum` verified | `electedLane`, `freshParity`, `uniformWait` | 1.1 s, 0.8 s | |
| | `ds.smem` verified | `asyncRelay`, `electedLane`, `mmaReuse`, `freshParity`, `uniformWait` | 3.1 s | |
| | 8 others uncovered | | | |
| `fa4_fwd`, 6,337 instructions, 512 lanes | `q[0]`, `q[1]` verified | `asyncRelay`, `mmaReuse`, `freshParity`, `uniformWait` | 0.8 s, 1.0 s | 62 s for all |
| | `stats[0]`, `stats[1]`, `epi[0]`, `epi[1]` verified | `freshParity`, `uniformWait` | 1.4 to 1.7 s each | |
| | 5 others uncovered | | | |
| `gdn_recompute`, 2,975 instructions, 256 lanes | `k`, `tinv` verified | `asyncRelay`, `mmaReuse`, `freshParity`, `uniformWait`, `steadyLoads` | 1.5 s each | 353 s for all |
| | `v` verified | `freshParity`, `uniformWait`, `steadyLoads` | 8.6 s | |
| | `gate` verified | `freshParity`, `uniformWait`, `steadyLoads` | 9.9 s | |
| | `sched` refused, `ckpt` uncovered | | | |

`v` goes from the TMA to 128 compute lanes, and `gate` from 32 lanes that store it to the same 128. The joined
`sched` ring is now checked: lanes of the load warp write the same word at offset 288, which V2 counts as a race.
The compute lanes write `ckpt` in two layouts, zeros at L293 and the state at L1032, in
different epochs. The check gives each byte one lane for all epochs, so it cannot say that the two never meet. Its signals and its
bulk-store group are of the kinds that pass elsewhere.

**What stays uncovered in FA4**, each for a reason that `wdcheck` prints:

| Channels | Reason |
| --- | --- |
| `q`, `s` (bwd), `kv` (fwd) | A lane holds two stages, or drops one without a signal. The lane state has one held stage. |
| `dp`, `dq`, `dkv[0]`, `dkv[1]`, `ds.tmem` (bwd) | They hand over TMEM. It is one cell here, and lanes that are not elected read it. |
| `do` (bwd) | Its stages share bytes with `dVepi`, which the channel does not hand over. |
| `s[0]`, `s[1]` (fwd) | TMEM is one cell here; the channel has two stages. |
| `p_last[0]`, `p_last[1]` (fwd) | The certificate names no storage. |

**GEMM's two drains.** A fresh compile now has a `tcgen05.wait::ld` before the epilogue releases `acc`
(#1351), as well as the teardown drain before deallocation. The ordinary proof checks the return. Drop only the
first wait and the checker falls back to the one-lap proof: the MMA warp never takes the stage again, so no return
is awaited. That is the case in [the older fixture](fixtures/gemm-default.ptx); its race proof does not go through
`certContract` ([above](#the-theorem)). Dropping only the second wait tests the [lifetime gap](#not-claimed).

A vector `ld.param` counts once per register. From scratch, the default `lake build` takes 101 s and `wdcheck` 59 s more. Each takes 0.13 s with nothing to do.

### Refused mutations

Each row names what the diagnostic says; the tests check the PTX line it points at.

| Change to `reuse-second` and `reuse-first` | Refused at | Reason |
| --- | --- | --- |
| Read after release (`reuse-after-release.ptx`; `second` only) | the late `ld.shared` | loads the stage without holding it |
| No `fence.proxy.async.shared::cta` | the EMPTY arrive | a completion it owes is missing |
| No first-lap guard | the producer's wait | parity 1 on a barrier with no completed phase |
| No phase flip | the consumer's second-lap wait | its next stage needs parity 1 |
| No EMPTY arrive | the consumer's next wait | waits again while it holds a stage |
| `mbarrier.init` at offset 128, in stage 0 | that init | overlaps the channel's stages |
| `ld.shared.b16` at an odd offset (`second` only) | the `ld.shared` | not aligned to 2 bytes |
| One more `shfl.sync` that is guarded, from lane 1 or in `.up` mode (`second` only) | that `shfl.sync` | guarded, or unmodeled instruction |
| A guarded `vote.sync`, or `setmaxnreg.try_inc` (`second` only) | that instruction | guarded, or unmodeled instruction |
| Warp 0 returns before its `mbarrier.init` if a parameter is 7 (`second` only) | the `ret` | returns before `bar.sync` without initializing its mbarriers |
| Warp 0 waits at barrier 0 once more, ahead of its inits: `bar.sync 0x0`, `barrier.sync.aligned 0`, `barrier.cta.sync.aligned 0` (`second` only) | the `mbarrier.init` | initializes an mbarrier after `bar.sync` |
| The same with `bar.sync %r16` where `%r16` is 0, `bar.sync 0, 64`, `bar.sync 16` or `bar.sync 1, 5` (`second` only) | that `bar.sync` | no literal, barrier 0 with a thread count, no such barrier, or a wrong thread count |
| `.multicast::cluster` on the copy (`second` only) | the copy | unmodeled instruction |
| The load's address plus bit 13 of what `cvt.s16.s8` leaves above bit 15 of a `.b32` register, of the entry or of a nested block, or of what `cvt.s32.s8` or `cvt.s32.s16` leaves above bit 31 of a `.b64` one, for a negative value (`second` only) | the `ld.shared` | outside the held stage |

| Change to `Gemm()` | Channel | Reason |
| --- | --- | --- |
| No `tcgen05.fence::after_thread_sync` before the MMAs | `ab` | none since the channel's wait |
| No `tcgen05.fence::before_thread_sync` before the EMPTY arrive | `acc` | none since a `tcgen05.ld` |
| Last MMA moved past the commit | `ab` | touches the channel without holding a stage |
| Last `tcgen05.ld` moved past the release | `acc` | loads TMEM without holding it |
| No FULL wait | `ab` | touches the channel without holding a stage |
| No EMPTY commit | `ab` | waits again while it holds a stage |
| No phase flip | `ab` | its next stage needs parity 1 |
| `expect_tx` of 32,768 bytes instead of 49,152 | `ab` | its copies bring 49152 |
| No B copy | `ab` | the stage's phase never completes |
| Lane 0 branches around the first `tcgen05.ld.sync.aligned` | both | the warp's lanes part |
| Lane 0 runs that load in one loop iteration, the others in the next | both | the warp's lanes part |
| `@p` on that load, or on `tcgen05.dealloc` | both | guarded aligned instruction |
| Only the elected lane drains with `tcgen05.wait::ld` | both | the warp's lanes part |
| Only lane 0 of warp 0 reaches `bar.sync` | both | the warp's lanes part |
| The guard around the loads depends on `%tid` | both | the warp's lanes part |
| That guard comes from `ld.global` | both | cannot show that the lanes agree |
| `ld.shared.b32` at offset 66, `st.shared.b32` at 74, `mbarrier.init` at 76 | both | not aligned |
| `mbarrier.init` at offset 1024, in the first A stage | `ab` | overlaps the channel's stages |
| Third MMA's A at +36, +56 or +7 descriptor units instead of +4, or its B at +32 (one unit is 16 bytes) | both | its 32-byte K slice is not in row 0 |
| Warp 0 returns before its `mbarrier.init` if a parameter is 7 | both | returns before `bar.sync` without initializing its mbarriers |
| The instruction descriptor is 136381584, from a `mov.b32` or from `mov.b32` and `or.b32` | both | an operand starts inside its atom, and may be MN-major |
| Lane 0 branches around the first `tcgen05.ld.sync.aligned`, by an `ld.param` from `[a02]` or `[a2]` next to `a<4>`, where `a2` holds `%laneid`, also if a parameter has that name | both | cannot show that the lanes agree |
| That branch depends on an `ld.param` from a name that is no parameter, or of type `.s8`, `.s16` or `.s32` | both | cannot show that the lanes agree |
| A write to `%r4294967455`, which is `%r159` to `ptxas` | both | unreadable operands |
| Commit to the next stage's EMPTY word, "repaired" in a nested block that declares its own `%r159` | `ab` | signals another mbarrier than its stage's |
| The same with `.reg .b32 %r<2000>` in the nested block | module | parameterized declaration in a nested block |
| The wrong word computed by a statement behind `.reg` or `.pragma`, or before a label, on one line | module | cannot read the line |
| A write to the EMPTY word's register, with a form feed for the blank behind `add.s32` | both | unreadable operands |
| Lane 0 branches around the first `tcgen05.ld.sync.aligned`, by an `ld.param` from `[\faddr]` or `[addr\f]`, where `addr` is a register that holds `%laneid` | both | cannot show that the lanes agree |
| `@p` on `tcgen05.dealloc`, with a blank ahead of its `.aligned` | module | cannot tell the opcode from the operands |
| A write to the EMPTY word's register with no blank behind `add.s32` | module | cannot tell the opcode from the operands |
| Commit through `%r2000`, with `%r2000` and `%r02000` declared one by one in the entry | module | the entry may declare only ranges |

| Change to `gdn_recompute` | Channel | Refused at | Reason |
| --- | --- | --- | --- |
| No `fence.proxy.async` before V's EMPTY arrive | `v` | that arrive | a completion it owes is missing |
| Last V read moved past that arrive | `v` | the `ldmatrix` | loads the stage without holding it |
| No FULL wait before the V reads | `v` | the first `ldmatrix` | loads the stage without holding it |
| No EMPTY arrive for V | `v` | the next wait | waits again while it holds a stage |
| No phase flip in V's consumer | `v` | its second-lap wait | its next stage needs another parity |
| No buffer for the gate in the certificate | `gate` | | the certificate names no storage |
| `@p` on a V read | `v` | the `ldmatrix` | guarded aligned instruction |
| Lane 0 branches around a V read | `v` | that branch | the warp's lanes part |
| A V read 8 bytes further | `v` | the `ldmatrix` | not aligned to 16 bytes |
| A V read one stage further | `v` | the `ldmatrix` | outside the held stage |
| `expect_tx` of 8,192 bytes instead of 16,384 | `k` | the `expect_tx` | its copies bring 16384 |
| The second half of a K fill lands 4 KiB early | `k` | the next wait | waits again while it holds a stage, which is never full |
| No `after_thread_sync` between K's wait and the MMAs | `k` | the MMA | none since the channel's wait |
| Last gate store moved past the FULL arrive | `gate` | the `st.shared` | outside the next stage |
| No FULL arrive for the gate | `gate` | the next wait | waits for a phase that never completes |
| A gate store past its stage, or at an address that is not a multiple of 4 | `gate` | the `st.shared` | outside the held stage; not aligned |
| All 32 gate lanes store to one word | `gate` | the `st.shared` | another lane also stores these bytes |
| `{ .reg .b32 x; mov.b32 x, 0; st.shared.b32 [%r1+2048], x; }` on one line in a compute lane | `k` | that line | generic store into the channel's stages |
| No `steady_loads=True` | all | the first branch on a loaded value | cannot show that the lanes agree |

The lines are those of the compiled `fa4_bwd` and `fa4_fwd`.

| Change to `fa4_bwd` | Channel | Refused at | Reason |
| --- | --- | --- | --- |
| No `bar.warp.sync` before the release | `lse`, `ds.smem` | the `bar.warp.sync` before it, L993, L1403 | an access or a completion it owes is missing |
| That `bar.warp.sync` has mask 65535 | `dpsum` | the one before it, L1394 | the same |
| One more `bar.warp.sync` with mask 65535, 0, 1, `0xfffffffe` or a register that holds -1 | `dpsum` | that one | a mask other than -1 |
| One more with mask `0xffffffff` or 4294967295, which lane 0 branches around | `dpsum` | that branch | the warp's lanes part |
| A `cp.async.bulk` of 511 or 520 bytes instead of 512, or a `cp.reduce.async.bulk` of 16,383 instead of 16,384 | `k`, `dpsum` | that copy | no multiple of 16 |
| Lane 0 branches around it | `dpsum` | that branch, L1408 | the warp's lanes part |
| Every lane signals, not the elected one | `dpsum` | the arrive, L1407 | signals without being elected |
| No signal | `dpsum` | the next wait, L1067 | waits again while it holds a stage |
| The `ld.param` of a loop bound reads `[param+%r388]` | `dpsum` | the first branch on it, L520 | cannot show that the lanes agree |
| No `fence.proxy.async` before the release | `lse`, `ds.smem` | its `bar.warp.sync`, L1002, L1412 | a completion it owes is missing |
| Last read moved past the release | `dpsum` | the `ld.shared`, L1408 | loads the stage without holding it |
| No FULL wait | `dpsum` | the first `ld.shared`, L1087 | loads the stage without holding it |
| A read 8 bytes further | `dpsum` | the `ld.shared`, L1095 | not aligned to 16 bytes |
| A read one stage further | `lse` | the `ld.shared`, L649 | outside the held stage |
| All lanes store to one address | `ds.smem` | the `st.shared`, L1391 | another lane also stores these bytes |
| `expect_tx` of half a fill | `k` | the `expect_tx`, L2929 | its copies bring 32768 |
| A K copy lands one stage further | `k` | the copy, L2945 | copy before its `expect_tx` |
| No `after_thread_sync` ahead of the first MMA | `k` | the MMA, L1972 | none since the channel's wait |

| Change to `fa4_fwd` | Channel | Refused at | Reason |
| --- | --- | --- | --- |
| `expect_tx` of half a fill | `q[0]` | the `expect_tx`, L5703 | its copies bring 32768 |
| A read moved past the release | `stats[0]` | the `ld.shared`, L3399 | loads the stage without holding it |
| A read 2 bytes further | `stats[0]` | the `ld.shared`, L3396 | not aligned to 4 bytes |
| All lanes store to one address | `stats[1]` | the `st.shared`, L3301 | another lane also stores these bytes |
| No `wait_group.read 1` before the release | `epi[0]` | the arrive, L5640 | a completion it owes is missing |
| `wait_group.read 1` instead of 0, which leaves its group open | `epi[1]` | the arrive, L5643 | the same |
| No `commit_group` behind its stores | `epi[1]` | the arrive, L5642 | the same |
| Its last store moved past the release | `epi[1]` | the store, L5643 | copies the stage out without holding it |

K's wait has two `after_thread_sync` behind it, its own and that of the wait after it. Dropping one alone is accepted, and
rightly so.

[`test_formal_tier2_ptx.py`](../../test/warpdrive/test_formal_tier2_ptx.py) adds 48 modules with odd syntax that must be
exit 2, and seven layouts that must change nothing. `#guard` commands in [Ptx.lean](Warpdrive/Tier2/Ptx.lean) drop statements,
operands and guards from a tree and check that the comparison with the text notices.

| Declaration added to `reuse-second` (exit 2) | Reason |
| --- | --- |
| `__dynamic_shmem__0` or `%laneid` as a register of a nested block | a nested block may not declare it |
| The wrong stage address in `a10`, in a block with `a1<2>` inside one with `a<14>`, where it is `a10` of `a<14>` | parameterized declaration in a nested block |
| The wrong stage address in `a02` or `a4294967298`, "repaired" in a block with `a<4>`, where it is `a2` | a nested block may not declare it |
| `__dynamic_shmem__0` as a register of the entry | the entry may declare only ranges |
| `__dynamic_shmem__0` as a `.shared` variable of the entry, or `%laneid` behind a label, where no lane passes | cannot read the line |
| `__dynamic_shmem__0` as a parameter | takes the name of the SMEM window |
| A second `.reqntid`, `.maxntid`, `.extern .shared` or ambiguous `.entry` | expected one |
| The checked body given to a `.visible .func` or `.weak .func`, behind an entry whose one-line body races or stores out of bounds | functions are not modeled |
| A one-line body, or a line with a brace, ahead of the entry's `{` | a brace ahead of the entry's body |
| A second window written `.extern\f.shared` | expected one |
| `.shared`, `.global`, `.const` or `.param` at module scope, alone or behind `.version`, `.pragma` or `.file` | cannot read the line in the module header |
| `.reqntid` or `.shared` behind `.pragma "//";` or `.file 1 "//"` on one line | cannot read the line |

## Not claimed

- **Barrier publication.** `fence.mbarrier_init` has no effect here, and dropping it is accepted.
- **Liveness.** Dropping the last signal of a channel hangs the kernel and is accepted.
- **The uncovered channels.** No claim about `fa4_bwd` or `fa4_fwd` as a whole follows from the verdicts on their parts.
- **Bytes whose lane changes between epochs.** The check gives each byte of a stage that threads fill one lane for all
  epochs. Two lanes that store it at one instruction are refused. If they store it at different ones, the channel is uncovered
  and the exit status stays 0. The two stores may race in one epoch, and the message says that this is possible.
- **TMEM lifetime.** `tcgen05.alloc` and `dealloc` have no TMEM effect, so dropping the teardown `wait::ld` or
  rendezvous is accepted. [TmemRetire.md](TmemRetire.md) covers it.
- **Global memory, output values, tile coordinates** and the rest of V3–V5. A copy of the wrong source tile passes.
- **Storage outside the channel.** V2 covers the channel's stages, or the TMEM allocation as one cell. An
  `mbarrier.init` over another channel's stage is refused for that channel, not for this one.
- **Alignment of a bulk copy's SMEM address.** PTX asks more of it than this semantics does.
- **MMA operands beyond their address field.** The upper descriptor bits are the extent premise.

A missing `tcgen05` thread-sync fence is a fault here (V1), where PTX only leaves the pair unordered.

## Beyond the kernels above

Other GEMM configurations, with no change to Lean: `ab_stages=2` and `ab_stages=4, tile_n=64` verify in full.
With `acc_stages=2`, `ab` verifies and `acc` is uncovered, because TMEM is one cell.

All 19 configurations in [test_formal_cert.py](../../test/warpdrive/test_formal_cert.py) now decode. The survey
compiled each offline for `sm_100a` and exported it with `steady_loads=True`. FA4 and MLA need `flash_attn`.
Before is the verified count at `982c6ee8`; there was no verdict on the unreadable module. Wall time is one CPU
run of the executable per module, including process startup and decoding but not PTX capture or export. The
sum of the times rounded to hundredths is 130.89 s. A refusal means the checker did not find a proof, not that
the kernel is wrong. As before, separate slots and SMEM/TMEM verdicts count separately.

| Kernel | Before | Verified now | Refused | Uncovered | Wall |
| --- | ---: | --- | ---: | ---: | ---: |
| `gemm` | 2 | 2: `ab`, `acc` | 0 | 0 | 0.80 s |
| `pgemm_clc_pair` | 0 | 0 | 0 | 5 | 0.10 s |
| `fa4_fwd` | 6 | 6: `q`, `stats`, `epi`, two slots each | 0 | 5 | 2.15 s |
| `fa4_fwd_clc_pair` | 0 | 0 | 0 | 14 | 0.45 s |
| `fa4_bwd` | 5 | 5: `k`, `v`, `lse`, `dpsum`, `ds.smem` | 0 | 8 | 3.39 s |
| `fa4_bwd_2cta` | 0 | 0 | 0 | 14 | 0.18 s |
| `sparse_mla` | 0 | 0 | 0 | 14 | 0.66 s |
| `gdn_bprop` | 0 | 0 | 11 | 5 | 35.56 s |
| `gdn_bprop_summary` | 2 | **3**: `dout`, `tinv`, `a_tile` | 7 | 1 | 3.88 s |
| `gdn_prefill` | 0 | 0 | 4 | 12 | 18.00 s |
| `gdn_recompute` | 4 | 4: `k`, `tinv`, `v`, `gate` | 1 | 1 | 10.81 s |
| `gdn_summary` | 3 | 3: `k`, `tinv`, `v` | 3 | 0 | 3.16 s |
| `gdn_tinv` | unreadable | **1**: `gate` (all eight stages) | 1 | 2 | 20.79 s |
| `kda_bprop` | 0 | 0 | 11 | 8 | 7.45 s |
| `kda_bprop_summary` | 0 | **6**: `beta`, `dscale`, `kk`, `qk`, `tinv`, `a` | 3 | 0 | 13.14 s |
| `kda_prefill` | 0 | 0 | 3 | 7 | 5.30 s |
| `kda_prep_prefill` | 0 | 0 | 4 | 1 | 0.86 s |
| `kda_recompute` | 0 | 0 | 2 | 6 | 3.36 s |
| `kda_summary` | 0 | 0 | 6 | 1 | 0.85 s |
| **Total** | **22** | **30** | **56** | **104** | **130.89 s** |

`kda_bprop_summary.kk` has two Warps consumers and an UMMA consumer. Its module uses both 128-byte and 32-byte
swizzle. In addition to the shorter atom, the checker needs to track an unknown value masked to a single bit
as two alternatives, and to preserve the correlation between the guard and the offsets in a bounded loop.

`gdn_prefill.beta` is **exported, not verified**. The three one-stage claims locate the FULL words at 147632,
147640 and 147648 after the two leading raw allocations. The producer uses register source sizes and a non-bulk
arrival. The whole-program walk refuses an MMA at L16232 in another warp: the conservative footprint can hit a
barrier or leave the window. A successful check of the producer alone would not suffice. In `gdn_bprop` an
unbounded signed counter feeds the barrier address at L23517; no bound on its value is assumed. In `gdn_tinv`
`k` has variable fill sizes rather than the checker's fixed list of pieces. Cluster configurations remain outside
the single-CTA model.

[Joined-ring controls](../../test/warpdrive/test_formal_tier2_join.py) change a 129-credit init to 128 or 130,
drop the thread role's release, add a consumer store, misaddress a KDA operand, and break a stage's init in the
two-entry module. They also replace a real prefill copy with an ordinary store. The compiled `CopyStage` control
verifies with no relay assumption. Two producers may write disjoint halves, not overlapping bytes. Removing the
hardware arrival, changing it to a thread arrival, moving a copy outside its stage, misaligning it or exceeding
its source-size bound all cause refusals. [Decoder controls](../../test/warpdrive/test_formal_tier2_ptx.py)
cover reachable and unreachable calls, function bodies, argument shadowing, ambiguous entries, copy syntax and the width of
`cvt` results.

The value domain knows the arithmetic that CuTe uses for tcgen05 SMEM descriptors (`>> 4`, `& 0x3fc0` or a wider mask,
`| c·2^14` and the 32-bit halves), so another encoding is refused. The one-lap fallback still applies to the old GEMM `acc` protocol.
