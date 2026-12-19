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

## Evidence and trust

- **Proved for the decoded slices:** the byte/line identity, successful decode, arithmetic,
  and reuse flag equalities above are closed Lean facts. They have the artifact link of
  grade F **for that fragment property only**. Under the strict [Verified.md](Verified.md)
  definition there is **no grade-F kernel clause**: the quantifier is over inputs to a
  local straight-line fragment, not all reachable traces of the module.
- **Still a reviewed slice selection:** the endpoints and live-ins/outs in the table are
  identified by inspection. Other code could clobber them, skip a selected line, or never
  enter the loop. The arithmetic theorem alone cannot exclude that. The ring/queue model
  remains M; the existing bounded all-lane extraction in [Reuse.md](Reuse.md) is C.
- Trust Lean 4.19.0 and its kernel, the file input to `include_str`, the identification of
  those files with the assembler input, and the transcription of the supported opcode
  meanings from PTX 9.4. No `native_decide`, Python, PTX toolchain, GPU run or hardware
  progress assumption is used in the proof. Running it on hardware additionally trusts
  the compiler/driver/device implementation. The GEMM proof does **not** justify its
  standard first EMPTY wait or uniform retry ([Bootstrap.md](Bootstrap.md)).

From the checkout root, run `cd formal/warpdrive && PATH=$HOME/.elan/bin:$PATH lake build`.
After editing fixture bytes, use `lake clean` first to force re-elaboration of `include_str`.
The default build checks the controls and prints the axioms of the headline theorems.
