# Tier 2: `wdcheck`, a compiled PTX translation validator

`wdcheck kernel.ptx kernel.cert.json` decodes one PTX module and checks each channel of its
[certificate](CertContract.md) against every lane of the decoded program. A `verified` channel has no
undefined step (V1) and no unordered conflict on its storage (V2), for every launch in the domain below,
every interleaving and every trip count. No kernel has Lean of its own.

**Verdict: it carries over from `Gemm()` to a GDN kernel.** Four of the six channels of `gdn_recompute` (`k`, `tinv`, `v`
and `gate`) pass in 12.5 s with zero lines of kernel-specific Lean. The other two, `sched` and `ckpt`, stay uncovered. Both
channels of the shipped GEMM pass in 0.4 s. Of the 19 kernels in the survey [below](#beyond-the-three-kernels), four
have verified channels, 11 in all. Every result is conditional on the named assumptions it prints.

```sh
cd formal/warpdrive && lake build wdcheck   # the default `lake build` does not include it
CUTE_DSL_ARCH=sm_100a CUDA_VISIBLE_DEVICES= pytest test/warpdrive/test_formal_tier2*.py  # from the root
```

`tier2_export.run(ptx, op)` writes the certificate and runs the binary. Exit 0 means that no channel is
refused; an `uncovered` channel is not verified, so read the count line. Exit 1 is a refusal and exit 2 an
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
  a prefix and a number. An inner `%r7` is a register of its own. The window's name is refused, and so is every other `%`
  name. So are a range whose prefix ends in a digit, such as `a1<2>`, and a name whose last digits have a leading zero
  or are more than nine.
- Any other declaration in the body, such as `.shared` or `.param`, is unreadable. So is a parameter that takes one
  of these names.

An `ld.param` reads a value that every lane shares only if its address is the name of a declared parameter of the entry, with
or without an offset, and no register in scope can take that name. A register can if it has the same name, or if the
name is the prefix of a range in scope with digits behind it, such as `a02` or `a7` next to `a<4>`. From any other
address the load reads an unknown value. So does a load of type `.s8`, `.s16` or `.s32`, which may extend the sign.

The module may hold one entry and nothing else that matters to it:

- One `.entry`, one `.reqntid`, one SMEM window `.extern .shared .align 1024 .b8 __dynamic_shmem__0[];` and at most one
  `.maxntid`. `.func` stands nowhere, not even as a prototype such as `.extern .func __assertfail`.
- Ahead of the entry's body only `.version`, `.target`, `.address_size`, `.reqntid`, `.maxntid`, `.minnctapersm`,
  `.maxnreg`, `.file` and `.pragma`, and the entry's `.param` list. A `.global`, `.const` or second `.shared` is
  unreadable, and so is text behind the entry's body.

## The theorem

[`wdcheck_sound`](Warpdrive/Tier2/Proof.lean):

```lean
theorem wdcheck_sound (read : Ptx.decode text = .ok k)
    (script : S.ok k C.steady = true) (sane : C.sane = true) (lay : C.ok k = true)
    (closed : ∀ t < k.threads, ∀ lead, ∃ T, C.closed k t lead split T = true) :
    ptx text = some k ∧ (∃ l, Domain C.size C.steady C.bytes C.spans l) ∧
      Verified.Defined  k (contract ptx C.profile C.bytes C.spans) ∧
      Verified.RaceFree k (contract ptx C.profile C.bytes C.spans)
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
| Tier 1 order becomes PTX order; `certContract` orders the conflicts. Two producer lanes never store the same bytes, and one lane's stores are in program order. A one-lap channel may skip the completion before its return, so its case shows that only accesses of one epoch conflict and orders them by the lemmas behind that theorem (`Cert.inv`, `Cert.linked`, `Cert.opposite`) directly. | [Race](Warpdrive/Tier2/Race.lean) |
| Cell-level conflicts give `Verified.RaceFree`. | `raceFree_of_cells` in [Bridge](Warpdrive/Tier2/Bridge.lean) |

**Channels it can check.** A ring in one CTA, each side one role that joins every epoch. The producer is a TMA warp, a
tcgen05 warp, or a crew of threads that store into the stage they hold. The consumer is a tcgen05 warp or a crew of threads.
Several copies may fill one stage, each with its own part.

For a verified channel this also discharges the [grant premise](CertContract.md#grant) that Tier 1 leaves
open: `Core.grant` derives it from the barrier words of the run.

### What counts as undefined (V1)

Beside barrier misuse and accesses outside the window:

- **Aligned instructions.** Every lane of a warp must run a `.sync.aligned` instruction, or `bar.sync`, together.
  Lanes interleave freely here, so `Astray` states it on histories: the lanes of a warp run the same aligned
  instructions in the same order, and go the same way at each branch that decides whether one runs. A branch
  decides when one side can return without the instruction and the other cannot (control dependence, closed
  under itself; `steer` in the decoder). So does a branch that picks which instruction computes a value that such a guard
  is made of. A guard `@p` on an aligned instruction is refused outright.
- **Mbarriers that nobody initialized.** A wait, arrival or commit on such an mbarrier is undefined. `bar.sync` alone does
  not rule it out: "Barriers exclusively waiting on arrivals from exited threads are always released" (PTX ISA 9.5
  §9.7.14.7, `exit`), and `ret` in an entry ends the thread too. So `bar.sync` passes when every lane of the CTA has reached
  it or has returned, and a lane that still owes an `mbarrier.init` may neither pass it nor return ahead of it.
- **Natural alignment.** An `ld.shared` or `st.shared` of `n` bytes needs an address that `n` divides, and an
  mbarrier one that 8 divides.
- **MMA operands in row 0.** One MMA reads 32 bytes along K of each 128-byte row, from 1 KiB swizzle atoms
  ([GemmOperand.md](GemmOperand.md)). Its operand must start at most 96 bytes into an atom. From any later start its
  rows would spill into the atom after the extent, which the check counts from the atom's first byte. If the
  instruction descriptor makes an operand MN-major, both must start with their atom. The descriptor may be a literal or a
  register whose value the check derives, such as one set by `mov.b32`. This takes 128-byte swizzle.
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
   after an `elect.sync` block; PTX does not promise where. `shfl.sync.idx.b32 d, a, 0, 31, -1` is lane 0's broadcast to its
   warp; the other `shfl.sync` forms it knows give an arbitrary value. The comparison of the tree with the text does not cover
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
   of its own (`Profile.kMajor`). `Gemm()` needs this: it picks the descriptor by two flags among its parameters. Nothing
   reads the swizzle mode from the operand descriptors; it is taken to be 128 bytes.
6. **The launch domain:** a 1 KiB-aligned SMEM window in the first 256 KiB; lanes numbered so that a lane's warp is
   `%tid.x / 32` and its `%laneid` is `%tid.x % 32`, which PTX does not promise; an `elect.sync` that always picks
   the same lane of a warp; and parameters and `%ctaid` that read the same in every lane.
7. **ptxas, the driver and the GPU** implement PTX.

Some instructions have no effect in the semantics:

| Instructions | Why they may be ignored |
| --- | --- |
| `membar`, `fence.acq_rel`, `fence.sc`, `fence.mbarrier_init`, other `fence.proxy` forms | They only add order. Without them the check sees more races, never fewer. |
| `bar.warp.sync`, `barrier.sync` on a barrier other than 0 | The same, and nobody waits there: lanes interleave more freely than on the GPU. A rendezvous that hangs is a liveness failure, which is [not claimed](#not-claimed). |
| `setmaxnreg.dec`, `setmaxnreg.inc` | They move registers between warps. That no live register is given up is up to the compiler; `wdcheck` does not check it. `setmaxnreg.try_inc` writes a predicate and is refused. |
| `tcgen05.relinquish_alloc_permit`, `tcgen05.dealloc` | They concern the TMEM allocation's lifetime, which is [not claimed](#not-claimed). |
| `st.global`, `tensormap.replace` on a descriptor in global memory | Global memory is not claimed. |
| `griddepcontrol` | It orders grids, and one launch is claimed. |
| `cp.async.bulk.commit_group`, `cp.async.bulk.wait_group` | They only order bulk copies out of SMEM. Such a copy from a covered stage is refused. |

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
| `mmaReuse` | An MMA's SMEM operand reads are done when its commit signals. |
| `freshParity` | A parity-1 wait on a barrier with no completed phase is defined and passes. |
| `uniformWait` | The guard of a `bra.uni` is uniform. |
| `steadyLoads` | The lanes of a warp that run the same load from the same address after the same turns read the same value, in global memory and in SMEM. It holds if nobody writes the kernel's work schedule while it runs. The caller must allow it (`steady_loads=True`), and a verdict uses it only if the script needs it. In `gdn_recompute` it also stands for the uncovered `sched` channel: the compute lanes load the next row from its stage (L3568) and loop on it. |

## Results

PTX from CuTeDSL 4.8.1 for `sm_100a`, compiled offline. Median of five runs on a 144-core Neoverse-V2 host, with
process start and decoding. The channels run in parallel, and so do each channel's lanes, in 32 tasks.

| Module | Verdict | Assumes | Wall | CPU |
| --- | --- | --- | --- | --- |
| `reuse-second.ptx`, 97 instructions, 64 lanes | `tiles` verified | nothing beyond the fragment | 0.05 s | 0.1 s |
| `reuse-first.ptx`, 111 instructions, 64 lanes | `ld` verified | nothing beyond the fragment | 0.05 s | 0.1 s |
| `Gemm()`, 2,687 instructions, 256 lanes | `ab` verified | `asyncRelay`, `mmaReuse`, `freshParity`, `uniformWait` | 0.4 s for both | 4.8 s for both |
| | `acc` verified, one lap | `freshParity`, `uniformWait` | | |
| `gdn_recompute`, 2,975 instructions, 256 lanes | `k`, `tinv` verified | all five | 1.5 s each | 366 s for all |
| | `v` verified | `freshParity`, `uniformWait`, `steadyLoads` | 8.6 s | |
| | `gate` verified | `freshParity`, `uniformWait`, `steadyLoads` | 9.9 s | |
| | `sched`, `ckpt` uncovered | | | |

All of `gdn_recompute` takes 12.5 s and 4 GB. On 8 cores it takes 46 s.

`v` goes from the TMA to 128 compute lanes, and `gate` from 32 lanes that store it to the same 128. Why the last two
stay uncovered: both signal once per warp, after a `bar.warp.sync`, which has no effect in this semantics. `sched` is also
written by all 32 lanes of the load warp, each the same word, which V2 counts as a race. `ckpt` is read by bulk-store
groups, which would need an order of their own.

**One lap.** GEMM's epilogue releases `acc` before its `tcgen05.wait::ld` (L2684 and L2687 of
[the fixture](fixtures/gemm-default.ptx), which a fresh compile still matches byte for byte). That would race
if the MMA warp took the stage again. It never does, and the checker proves that, so no return is awaited.
The race proof for this case does not go through `certContract` ([above](#the-theorem)).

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
| A second `.reqntid`, `.maxntid`, `.extern .shared` or `.entry` | expected one |
| The checked body given to a `.visible .func` or `.weak .func`, behind an entry whose one-line body races or stores out of bounds | functions are not modeled |
| A one-line body, or a line with a brace, ahead of the entry's `{` | a brace ahead of the entry's body |
| A second window written `.extern\f.shared` | expected one |
| `.shared`, `.global`, `.const` or `.param` at module scope, alone or behind `.version`, `.pragma` or `.file` | cannot read the line in the module header |
| `.reqntid` or `.shared` behind `.pragma "//";` or `.file 1 "//"` on one line | cannot read the line |

## Not claimed

- **Barrier publication.** `fence.mbarrier_init` has no effect here, and dropping it is accepted.
- **Liveness.** Dropping the last signal of a channel hangs the kernel and is accepted.
- **The order of a warp's lanes.** `bar.warp.sync` gives none here, so a channel that relies on it is not verified.
- **TMEM lifetime.** `tcgen05.alloc` and `dealloc` have no TMEM effect, so dropping the teardown `wait::ld` or
  rendezvous is accepted. [TmemRetire.md](TmemRetire.md) covers it.
- **Global memory, output values, tile coordinates** and the rest of V3–V5. A copy of the wrong source tile passes.
- **Storage outside the channel.** V2 covers the channel's stages, or the TMEM allocation as one cell. An
  `mbarrier.init` over another channel's stage is refused for that channel, not for this one.
- **Alignment of a bulk copy's SMEM address.** PTX asks more of it than this semantics does.
- **MMA operands beyond their address field.** The upper descriptor bits are the extent premise.

A missing `tcgen05` thread-sync fence is a fault here (V1), where PTX only leaves the pair unordered.

## Beyond the three kernels

Other GEMM configurations, with no change to Lean: `ab_stages=2` and `ab_stages=4, tile_n=64` verify in full.
With `acc_stages=2`, `ab` verifies and `acc` is uncovered, because TMEM is one cell.

The 19 kernels in `test_formal_cert.py`, with `steady_loads=True`. All but `gdn_tinv` and the four that did not run decode, and
no kernel takes longer than 13 s.

| Kernel | Verified | Refused | Uncovered | What stops the rest |
| --- | --- | --- | --- | --- |
| `gemm` | 2: `ab`, `acc` | 0 | 0 | |
| `gdn_recompute` | 4: `k`, `tinv`, `v`, `gate` | 0 | 2 | One signal per warp. |
| `gdn_summary` | 3: `k`, `tinv`, `v` | 2 | 1 | `trip_m`, `trip_h`: the MMAs of its loop do not follow the certified role on some abstract path. |
| `gdn_bprop_summary` | 2: `tinv`, `a_tile` | 6 | 3 | Phases that depend on how two loop counts relate; threads that write the TMEM they hand over. |
| `gdn_bprop` | 0 | 5 | 11 | Three channels without named storage; SMEM addresses the value domain cannot derive; three unmodeled instructions (`cp.async.ca`, `cp.async.mbarrier.arrive.noinc`, an `shfl.sync.idx` form). |
| `gdn_prefill` | 0 | 2 | 14 | Raw code that drives an end of eight rings; barrier addresses from a loaded count. |
| `kda_bprop` | 0 | 6 | 13 | Four channels without named storage; ring cursors computed as a loaded count mod the depth; too many states. |
| `kda_bprop_summary` | 0 | 2 | 7 | One signal per warp; an MN-major operand that starts in the middle of a 1 KiB atom. |
| `kda_prep_prefill` | 0 | 1 | 4 | Too many states. |
| `kda_recompute`, `kda_prefill`, `kda_summary` | 0 | 0 | 25 | One signal per warp, sides of more than one role, barrier pointers handed out. |
| `gdn_tinv` | | | | Unreadable: a `.func` prototype. |
| `pgemm_clc_pair`, `sparse_mla` | 0 | 0 | 18 | Clusters. The semantics has one CTA. |
| 4 FA4 kernels | | | | Not run: `flash_attn` is not installed in this environment. |

A refusal here says that the checker found no proof, not that the kernel is wrong. The largest next steps are an order
for `bar.warp.sync`, so that one lane may signal for its warp, and rings with several roles on a side.

The value domain knows the arithmetic that CuTe uses for tcgen05 SMEM descriptors (`>> 4`, `& 0x3fc0` or a wider mask,
`| c·2^14` and the 32-bit halves), so another encoding is refused. The one-lap rule exists because GEMM's `acc` is used once
per CTA.
