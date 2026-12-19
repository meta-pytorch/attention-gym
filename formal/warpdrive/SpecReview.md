# Reviewing a Warpdrive contract

Review the **statement** before accepting its proof. A passing build answers “does it follow?”;
the spec review answers “is that what this artifact is meant to do?” Record the evidence grade
from [Verified.md](Verified.md). Tests of source objects do not turn a model theorem into an
artifact theorem.

## Checklist

- [ ] **Freeze the claim.** Name the artifact or model, source revision, ISA/toolchain versions,
  accepted inputs, observable events, and exclusions. State quantifiers, initial state and what
  counts as progress. “An abstract step has a concrete successor” is not “it eventually runs.”
  Keep specs to definitions and statements. Put invariants used only by the proof, proof scripts,
  executable drivers, witnesses and mutants in other modules.
- [ ] **Trace every definition.** Beside the definition or in a review ledger, name its source:
  `file:symbol` for code, version + section + the controlling quotation for an ISA rule. For an
  abstract contract, cite its independent API requirement. Mark ghost fields, observations and
  abstractions as such; say what real event supplies each and which distinctions they erase.
  Check both directions: every modeled event has a source, and every in-scope source path has a
  modeled event or an explicit reason to stutter. Check guards, update order and initialization,
  not just matching names.
- [ ] **Inventory the premises.** Isolate each environmental law as a named `structure` or `Prop`;
  list its owner, where it is needed, and what discharges it. List restrictions built into the
  state machine too. Separate ISA guarantees, lowering conventions, host obligations and unresolved
  obligations. Do not assume the conclusion or assign a convenient result to an undocumented case.
- [ ] **Show satisfiability.** Construct an instance of the assumptions and reachable traces from
  `init` covering every event constructor, both sides of meaningful guards, and a wrap/reset/reuse
  boundary for cyclic protocols. Exercise concurrent ownership where allowed. Check observable
  postconditions; a hand-picked final record or a trace of a second simulator alone does not count.
- [ ] **Show the statement can fail.** For each independently risky clause, make a plausible,
  single-change mutant (including a wrong *contract*). From the same initialization, prove an
  observable violation or an enabled abstract action with **no** matching concrete successor.
  Mutating only an unreachable state, changing two faults at once, or merely proving that a proof
  script no longer elaborates does not discriminate the claim. Vary underspecified behavior both
  ways: show where a premise matters and where the result is independent of it.
- [ ] **Compare against the implementation.** Drive the real host/DSL objects or emitted artifact
  where possible; compare inputs, decisions and outputs with the Lean definitions. Cross wraps,
  branch points and unsupported profiles deliberately. Name the version, test command, substitutions
  (e.g. CPU control flow instead of device execution), and parts not compared. Two copies of the
  same Python formula are not independent evidence. Require the comparisons to run, not skip.

## Sign-off

A reviewer other than the proof author records the spec revision, source/ISA references, premise
inventory, named witnesses and killed mutants, build and fidelity results, remaining exclusions,
reviewer and verdict in the change's review record. Use **accepted for [profile, grade]**, **changes
required**, or **not reviewed**. Unresolved mismatches block acceptance unless the claim is narrowed
to exclude them. A code/ISA/profile/statement change reopens the affected rows; do not carry a
sign-off forward on the strength of a still-green proof.
