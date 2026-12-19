# What does the captured ring cursor compute?

For both ends of the two-stage `reuse-second.ptx` ring and the three-stage operand ring in
`gemm-default.ptx`, **executing the selected instructions computes [`advance`](Warpdrive/RingFifo/Spec.lean)**.
[`PtxCursor.cursorAdvance`](Warpdrive/RingFifo/PtxCursor.lean) quantifies over *every*
register file whose index is below the captured depth and whose phase is 0 or 1. All other
words and predicates are arbitrary. This is one local iteration, not replay of a few trip
counts. It is not a theorem that execution of the entire PTX module realizes `RingFifo.Step`.

| Fixture / side | Loop-carried index, phase | Decoded def-use slice (physical lines, 1-based) |
| --- | --- | --- |
| [`reuse-second.ptx`](fixtures/reuse-second.ptx), producer | `%r37`, `%r36`; `%p19` is `wrapped` | 94–95, 99–104 |
| same, consumer | `%r40`, `%r39` | 135–136, 143–145 |
| [`gemm-default.ptx`](fixtures/gemm-default.ptx), TMA producer | `%r1056`, `%r1055` | 2755–2756, 2760–2762 |
| same, MMA consumer | `%r1059`, `%r1058` | 2798, 2878, 2881–2883 |

`reuseStarts` checks the decoded initialization slices: producer `(0,1,false)`, consumer
`(0,0)`. `reuseWrapped` proves the next producer iteration sees the old flag OR the old
index being the last stage. This compares states **at loop boundaries**. The abstract
index is the held-or-next slot. Source `_End._take` can already have advanced the cursor
while a handle still holds that slot; equality at every instruction is neither needed
nor proved. In particular, the flag update is in `Step.acquire` in the model, but is
materialized at the backedge in these bytes.

## Artifact link and semantics

`reuseText`, `gemmText` and `physicalLines` check that the reified physical lines contain
no embedded LF and rejoin to the entire respective `include_str` literal, including its
final LF. Line splitting in the elaborator is only an optimization. `program` selects
numbered lines from those lists and **parses each selected line in Lean**. Missing and
undecodable sites fail rather than running as no-ops. The proof reduces the parsed
instructions under [`PtxInt.exec`](Warpdrive/RingFifo/PtxInt.lean); it does not accept
a Python summary or assume the parse equals a supplied instruction sequence.

The PTX 9.4 fragment has a separate 32-bit word and predicate register bank. The decoder
accepts unpredicated `add/sub.{s32,u32}`, bitwise `.b32` operations, `shl.b32`, signed,
unsigned and bitwise `shr`, word `selp`, `setp` comparisons (signed or unsigned order;
bit types only for equality), word `mov` and predicate `mov/not/and/or/xor`. Word arithmetic
wraps modulo 2³². Shift distance is clamped to 32, not masked to five bits. This is not a
PTX assembler: only `%rN`/`%pN`, canonical decimal literals, one instruction per line and
the widths and forms spelled out in the decoder are in domain. Register declarations and
the unselected instructions are not validated by this decoder.

**Controls.** `wrongAtWrap` changes real producer lines to well-typed PTX. Starting from
`(index,phase)=(1,1)`, dropping the phase flip returns `(0,1)`; comparing with 3 instead
of 2 returns `(2,1)`; the spec requires `(0,0)`. The counterexamples use the same decoder
and interpreter as the positive theorem. Other controls reject wrong operand classes,
widths, predicates on instructions, concatenated statements and octal-looking literals.

## Which physical barriers are named?

[`PtxEvents.reuseInventory`](Warpdrive/RingFifo/PtxEvents.lean) accounts for every line
containing `mbarrier` in the entire reuse capture, including the init fence and the TMA
copy. `reuseSiteOperands` executes the decoded prelude and reads each decoded site's
operands for arbitrary values of the registers. For stage `i < 2` and a 32-byte arena
that fits a 32-bit address, FULL is `%r1 + 8*i`, EMPTY is `%r1 + 8*i + 16`, as natural
byte addresses **without modular wrap**. The roles of the sites are:

| Line | Local operation | Relation to the FIFO step |
| --- | --- | --- |
| 46, 48, 50 | initialize FULL to count 1, EMPTY to count 32; init publication fence | Setup, not a FIFO step. The index here is the initializing lane register. |
| 73 | poll EMPTY, producer phase `%r36` | A successful observation can admit `acquire`; a timeout cannot. |
| 82, 92 | arm FULL for 8192 bytes; name that FULL in the TMA copy | `commit` is **FULL phase completion**, not either issue or handle close. |
| 124 | poll FULL, consumer phase `%r39` | Successful observation is the consumer `wait`. |
| 139 | contribute one arrival to EMPTY | The aggregate `release` requires **all** counted arrivals. |

`wrongPollOperands` distinguishes a validly decoded poll of the wrong physical side and
a validly decoded poll using the index register as parity. These are operand facts, not
proofs that a descriptor delivers 8192 bytes or that every counted lane arrives.

## Which paths issue them?

[`PtxLoop.reuseTurn`](Warpdrive/RingFifo/PtxLoop.lean) interprets **every line** from the
producer header through its backedge (62–105), or the consumer header through its backedge
(115–146). Unlike the arithmetic slice, the local-turn theorem checks that code *between*
selected sites does not change the result. All word and predicate inputs are arbitrary,
subject only to the index, phase and arena bounds above. Every completed turn has the
following trace; both continue and exit edges get the actual countdown predicate.

| Lane | Local ring trace, in order |
| --- | --- |
| Producer | EMPTY poll packet **iff the old `wrapped` bit is true**; arm FULL iff this lane wins election 1; issue the copy to FULL iff it wins election 2. The proof lets the two winners differ. PTX guarantees one leader for the same warp and mask (§9.7.15.15), so this over-approximates and does not rely on that guarantee. |
| Consumer | FULL poll packet; proxy fence; one EMPTY arrival. Both paths through the lane-zero payload read rejoin before the fence. |

[`PtxTrace.prefixReplay`](Warpdrive/RingFifo/PtxTrace.lean) composes those turns. For a
prefix of **any length** that takes the intervening backedges, replay on only the initial
base, `(index,phase)`, wrapped bit and lane choices produces *exactly* the issued traces
and final cursor. The arena base is preserved, not supplied anew on each iteration.

A packet means any finite number of failed polls followed by one successful poll, all on
the same address and parity. `completedPolls` proves this characterization from probe and
branch microsteps. It does **not** assert there is a successful poll. `tokenize` folds the
wait gadget only when the braces, local declaration, local label, poll, ordinary `@!P1`
retry and end of scope match. `link` accepts forward jumps to unique labels and a final
conditional backedge to the header. Unsupported lines or targets reject the region.

The semantics projects onto one lane's integer registers and ring issues. It treats
`elect.sync` results as independent choices, captures a conversion from a shared load as
an arbitrary destination word, and pins the forms of the other non-ring instructions
that do not write these register banks. It does not make potentially faulting accesses
safe or supply the memory effects of a TMA copy. These choices, the instruction decoder,
the tiny forward linker and their interpretation are the parts to review against PTX 9.4.
The normalizer used *in the proof* is not an oracle: Lean checks definitional equality
with `decodeTurn`.

[`PtxAdmission.ringAdmission`](Warpdrive/RingFifo/PtxAdmission.lean) connects the local path
to the actual `Step.acquire` or `Step.wait` constructor. Its premises are explicit: the
held-or-next cursor matches at the header, the end is free, and a successful poll at the
computed physical address means `B.passes` for the abstract barrier at admission. First
use needs no EMPTY observation. `commit` and `release` are **not** derived from per-lane
issues: the missing refinement is from elected transactions and joined arrivals, including
asynchronous completion, to the counts the FIFO model observes.

**Path controls.** `wrongSkip` replaces `not.pred` with `mov.pred`: valid PTX now polls
parity 1 on the very first acquire. `hiddenClobber` leaves the cursor slice unchanged but
clobbers its phase on the elected copy path; only that whole-turn path fails. Inverting
the scoped retry polarity or branching outside the checked region rejects the region.

## Evidence and trust

[`WitnessDecode`](Warpdrive/WitnessDecode.lean) already pins both whole `tma-toy` variants
to a typed rendering. [`CursorLowering`](Warpdrive/CursorLowering.lean) executes its
selected arithmetic, and `Admission.firstWaitOutsideWindow` locates the default first
EMPTY operand. [`Ptx94`](Warpdrive/Ptx94.lean) and [`TmaWitness`](Warpdrive/TmaWitness.lean)
prove ordering from an admitted **phase-model run** and explicit interpretation laws,
not from every execution of these different reuse bytes. `ringAdmission` does not import
those conclusions as an ISA semantics.

- **Proved for the decoded slices:** the byte/line identity, successful decode, arithmetic,
  and reuse flag equalities above are closed Lean facts, not a grade-C checker verdict.
  These are all-input correctness proofs for the decoded fragments. Under the strict
  [Verified.md](Verified.md) grading of **kernel clauses**, do not report them as F:
  they do not quantify over all reachable traces of either entire module.
- **Local path evidence:** for the two reuse header-to-backedge intervals, the same
  artifact-linked fragment reasoning covers every completed path and every finite
  prefix of completed turns under the per-lane issue semantics. The choice of role intervals, entry into the headers from
  dispatch, arena provenance (`%r1`), and the treatment of memory and async operations
  are not proved by the decoder. For GEMM, selection/noninterference of the arithmetic
  sites is still by inspection. The abstract ring/queue and conditional barrier
  interpretation remain M; the existing bounded all-lane PTX extraction in
  [Reuse.md](Reuse.md) is C. No host-plan (H) or observed (O) result is needed here.
- Trust Lean 4.19.0 and its kernel, the file input to `include_str`, the identification of
  those files with the assembler input, and the transcription of the supported opcode
  meanings from PTX 9.4. No `native_decide`, Python, PTX toolchain, GPU run or hardware
  progress assumption is used in the proof. Running it on hardware additionally trusts
  the compiler/driver/device implementation. The GEMM proof does **not** justify its
  standard first EMPTY wait or uniform retry ([Bootstrap.md](Bootstrap.md)).

From the checkout root, run `cd formal/warpdrive && PATH=$HOME/.elan/bin:$PATH lake build`.
After editing fixture bytes, use `lake clean` first to force re-elaboration of `include_str`.
The default build checks the controls and prints the axioms of the headline theorems.
