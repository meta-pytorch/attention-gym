# The phase contract: no waiter can be lapped

**Grade M, model only. Review: accepted for the fixed-ticket single-word model profile at
`984d50d1` (re-review 2026-12-19). `Gdn.safe` and `Kda.safe` remain conditional on open premises.**
[Statement](Warpdrive/Phase/Spec.lean) ·
[Proof](Warpdrive/Phase/Proof.lean) · [Executions](Warpdrive/Phase/Execution.lean) ·
[Plans](Warpdrive/Phase/Plans.lean) · [Controls](Warpdrive/Phase/Controls.lean).

`Warpdrive.Phase.phaseContract : PhaseContract` quantifies over finite plans for one
initialized word (destination, allocation, side, stage) and **all reachable prefixes**.
For depth `d`, generation `g` means epoch `stage + g*d`. Each fixed unit ticket can
issue once and land in any order. `land` resets when all **payer identities** are present;
hardware counts anonymous arrivals (PTX ISA 9.5 §9.7.15.16.8, zero transaction debt).
Ghost generation tags do not steer the join. `CountsAndTargetsExact.exactDelivery`
excludes a repeat payer before reset on certified prefixes, so the two counts agree
there. A multi-payer mutant can under-count completions in the model.

For every attempt, including retries, `RingFifo.Targets` holds: failure sees `g`
completions, success `g+1`. Every next issue, not just the first delivery, follows
**all** declared waits on the previous generation. This strengthens §9.7.15.16.5.1:
“at least one … operation must be performed which returns `True` for `waitComplete`
before an … arrive-on operation in the subsequent primary phase.” `Safe.exit` establishes
`completed = phases` at retirement. Separately, `AtExit.unobserved` derives the final-credit
exception from the role cut, `balance` and `suffix` alone, without a delivery invariant.

## Premises and boundary

- `PlanWitness`: finite acyclic graph, live dependencies and exact operands. Every
  reused generation has a waiter and a path from each pass to every next issue. A
  later probe needs a path from a prior-generation pass into **entry**. This sufficient
  profile is stricter than merely knowing the prior completion. Join edges belong to
  the intended graph, not the probe guard. Prefix induction justifies them after a pass.
  `inputs` and `dag` support schedule construction, not prefix safety. `depth`, `stage`
  and `epoch` are indexing metadata used by `Kda.stage_epoch` and `Kda.live_epoch`;
  the safety induction works in generations. There is no generic stage-bound premise.
- `ScopeCompatible`: same participant for program order; covering scopes for external
  transfers. The scope of this word's own arrivals is outside the theorem. In closed
  `Reachable`, a properly scoped external receive already requires its matching send.
  In `OpenRun`, an external system can also report a successful wait **without** that
  guard. `Matched` requires the corresponding send in the prefix for each reported
  contribution. The two `safe` theorems use the obligations below to close such runs.
  Projection of physical lanes, event binding and convergence are not proved.
- `IsaLaws` wraps `RingFifo.Barrier` (§9.7.15.16.19). `Safe.bootstrap` says only that
  a ready fresh wait sees zero completions. `phaseContract` does not require that it
  passes. `retirement_reachable` uses `Bootstrap` (`FreshPasses` if there are fresh
  waits) to construct one retiring schedule per closed projection. Fresh successes are
  not observations. Existence is not fairness, progress or enabled-step correspondence.
- `AtExit` requires all role events and synchronous payments. `AtRetirement` also
  discharges **each** deferred commit; `async` matters for the cut but cannot exempt
  a payment at retirement. Item end is not exit.

## Two projections of `6542a1ec`

`Gdn.certified` and `Kda.certified` cover arbitrary lists of chunk counts and seed flags,
including intervening empty items. `Item.seeded` models static `use_dstate_in` (`:1776`),
not per-item `seed` (`:1783`); mixed flags overapproximate real CTA configurations.
`gdn_stream` and `kda_stream` are list arithmetic only: plans use totals, with no theorem
binding the sites to plan nodes. Both use 128 individual issuer and waiter lanes. Paths below are under
`attn_gym/linear/_delta_rule/warpdrive/` at that revision.

- `Gdn.safe`: `state_dot_done` EMPTY, depth one. cg2 waits fresh then on the preceding
  release before each seed/nonfinal write → `dstate_smem_full` → cg0 waits and releases
  only with incoming dS (`gdn_bprop.py:1065–1075,1673,1798–1800,1891–1893`). Last credit unused.
  **Open: `Gdn.FullAfterEmpty`.** cg0's FULL wait (`:1067`) must cover all matching cg2
  sends. That guarantee depends on cg2 waiting for EMPTY (`:1891`) before the next FULL
  publication; EMPTY in turn depends on cg0's FULL wait. Discharging the premise needs
  a joint induction including the cg1 (`:1379`) and MMA (`:810`) FULL waiters. Neither
  is modeled by this projection; the premise states the needed cg0 consequence only.
- `Kda.safe`: SCALE, depth two. cg1 waits at item start or capture → NBDY_IN → MMA wait
  → MMA decay release → cg0 acquire two chunks later → SCALE issue
  (`kda_bprop.py:935–939,1122,1375,1438,2469,2548`). No unused SCALE credit.
  **Open: `Kda.ReturnPath`.** `nbdyIn` requires the MMA wait (`:2469`) to cover every
  cg1 NBDY_IN payment for chunk `j+2*g`, after its SCALE wait. `decayEmpty` requires
  cg0's acquire for the next lap to cover that MMA release, not just the earlier
  epilogue payment. Neither external word's generation discipline follows from SCALE.

## What the controls distinguish

The closed-model controls start from `init`. Rejection by a sufficient certificate is
secondary evidence, not the failure criterion.

- `LapHole` witnesses a ready second issue, no completion, no prior observation and
  `¬ Safe` via `reuse`. `chunk_odone_item_wait`, `unconditional_wait_without_return`
  (also `ungated_scope` and `lap_hole_observable`), `gdn_flip_through` and
  `unseeded_scale_through` reach it. The last two bypass the missing wait while
  retaining cg2 send order or all 128 NBDY_IN contributions and the decay hop.
  For SCALE, cg1 bypasses the skipped wait before both NBDY_IN and its next live
  wait (`skipThrough_inputs` proves no local predecessor dangles).
  `weak_remote_scope` puts a remote release on that return path: weakening only its
  scope opens the hole. The original isolated transfer could not affect word safety
  and is not counted as a kill.
- `FalsePass` exhibits an enabled passing step and `¬ Safe` via `probe`: `early_probe`
  at zero completions on the fresh-passing barrier, `per_item_reset` (128 lanes) and
  `wrong_shift` at one completion instead of two.
- `CannotExit` rules out **every** reachable exit, hence retirement. `gdn_flip` and
  `unseeded_scale_skip` retain edges to deleted waits, unlike the bypass variants.
  `release_without_acquire` and `missing_nbdy_or_joined_payer` likewise leave an
  enforced dependency dead. `fresh_premise_needed` blocks exit on the non-passing
  fresh barrier without falsifying safety.
- Both SCALE controls skip the first unseeded chunk on its own word. On `[3]` and
  `[1,1,1]`, word 0 is reused. On `[1,1,1]`, word 1 retires with its sole phase
  unobserved (`unseeded_scale_stage_one`). This fails the plan's balance check but
  breaks no PTX phase rule: no next arrive follows. Reading SCALE without waiting
  risks a payload data race, outside this contract. Word 1 first shows `LapHole`
  (bypass) or `CannotExit` (retained edge) on `[1,1,1,1]`.
- `item_label_safe` proves that changing only the terminal label is **not** a safety
  kill. `item_end_not_exit` instead exhibits the completed first item where retiring
  early would violate `TerminalSafe`; `AtExit` correctly excludes that cut.
  `pending_terminal_commit` exhibits a role exit that is not retirement.
- `gdn_wrap`, `kda_wrap` and `commit_order_false` exercise wraps, reverse delivery and
  a real failed retry. They are positive executions, not premise-rejection tests.

Excludes dynamic TMA byte debt (`TmaBytesExact`),
physical initialization, aliasing, payload visibility, schedule extraction, template
soundness, host/DSL fidelity and PTX lowering. Re-run with Lean 4.19:
`cd formal/warpdrive && PATH=$HOME/.elan/bin:$PATH lake build`.

## Device fidelity

t2c7's GB200 per-thread traces of `9eb406f3` matched `Gdn.plan` and `Kda.plan` in
56/56 runs (14 item tables, seeded and unseeded, plus multi-CTA) at `3721b021`,
`520a074d` and `9854bddc`. `240512c5` mismatched in 36/56 runs because of the GDN
`state_dot_done` bug and the unseeded KDA SCALE skip. On `240512c5`, `skipThrough xs 0`
and `skipThrough xs 1` together match every node, parity and total on five unseeded
tables, including `[1,1,1]` and `[1,1,1,1]`. `gdn_flip_through` matches except for
the fresh wait, because main's seed write never waited. On the repair, the per-thread
orders required by `Matched` held, with zero late receives among 22,224 cross-thread
checks. This is necessary evidence only: the trace does not observe completion of the
asynchronous MMA decay release or the epilogue EMPTY payment.

Report: `~/meta/attention-gym-rawphase/agent_space/fidelity/REPORT.md`. In that
directory, run `./run_all.zsh` or compare saved traces with
`.venv/bin/python compare.py <SHA> results-<SHA>` for the revisions above.

## Review record

### Re-review, 2026-12-19

- **Verdict:** accepted for [fixed-ticket single-word model profile, grade M]. `Gdn.safe` and
  `Kda.safe` are accepted as **conditional** on the open obligations `Gdn.FullAfterEmpty` and
  `Kda.ReturnPath`; this is not a claim that either kernel is safe. No fidelity run exists.
- **Revision:** `984d50d1`; statement `02833fc6` (`Spec.lean`), controls `a42fcde6`. Fixes reviewed:
  `02833fc6`, `5553aa61`, `b40b07f1`, `a42fcde6`, `984d50d1`. Lean 4.19 build green.
  `phaseContract`, `retirement_reachable`, `Gdn.safe`, `Kda.safe` and all 21 control theorems use
  at most `propext`, `Classical.choice`, `Quot.sound`; `AtExit.unobserved` uses none.
- **Reviewer:** an independent agent, not the proof author, following [SpecReview.md](SpecReview.md).
- **Per item (numbers from the original review below):**
  1. Resolved. `LapHole` and `FalsePass` are reachable from `init` and conclude `¬ Safe` through
     `reuse` and `probe`: `unconditional_wait_without_return`, `gdn_flip_through`,
     `unseeded_scale_through` (128 lanes), `chunk_odone_item_wait`, `weak_remote_scope`,
     `early_probe`, `per_item_reset` (128 lanes) and `wrong_shift`. `gdn_flip` and
     `unseeded_scale_skip` prove `CannotExit`, a deadlock and not a safety kill; the document says
     so. `item_label_safe` proves the terminal relabel is safe, so no violation was owed for it;
     `item_end_not_exit` shows only that the item boundary is not an exit cut.
  2. Resolved. `Bootstrap` is defined in `Execution.lean` and is a premise of
     `retirement_reachable` only. `Safe.bootstrap` is now `completed = 0`, derived from
     `PlanWitness.first`. `fresh_premise_needed` is described as blocked exit with safety intact.
  3. Resolved as scoped. `OpenRun.external` admits a reported success without its send, and the
     two `safe` theorems take `Matched` as a named premise with the cg1/MMA waiters and the
     two-word induction stated as open. The reviewer checked in a scratch file, at width 1 and two
     generations, that the premise is satisfiable (`reports s h := send h ∈ s.done`) and necessary
     (`reports := True` gives an `OpenRun` state with `Ready (.issue 1 0)`, `completed = 0` and
     `¬ Safe`). Neither check is in the tree.
  4. Resolved (`land` docstring and the opening paragraph).
  5. Resolved. `join`, `wordRelease`, `wordAcquire` and `PlanWitness.stage` are deleted; `inputs`,
     `dag`, `depth`, `stage` and `epoch` are marked as outside prefix safety.
  6. Resolved. `TerminalSafe` is `completed = phases`; the credit exception is `AtExit.unobserved`.
  7. Resolved in the projections section.
- **Not blocking, recommended:**
  - Add the two `Matched` checks from item 3 to `Controls.lean`; today no committed control shows
    the open premises matter.
  - `PlanWitness.balance` and `suffix` (and `Plan.terminal`) are not used by `phaseContract`, only by
    `AtExit.unobserved`. The premise list should say so, as it does for `inputs` and `dag`.
  - `flipThrough` and `skipThrough` change two fields each (delete the wait, rewire its successor).
    That is one source-level change, but `gdn_flip_through`, `wrong_shift`, `early_probe` and
    `weak_remote_scope` run at width 1, not 128. The `Controls.lean` module docstring still calls
    them all "rejection controls".
  - `early_probe` is shown only on the fresh-passing barrier. On the other barrier the same state
    violates `Safe.retry`; this is not proved in the tree.
- **Still excluded:** fidelity to the real role loops (recipe below, not run), the joint-word
  inductions behind `FullAfterEmpty` and `ReturnPath`, binding of `gdn_stream`/`kda_stream` sites
  to plan nodes, and everything in the exclusions above. A change to `Spec.lean`, either plan or
  the source revision `6542a1ec` reopens this sign-off.

### Original review (before the fixes)

- **Verdict:** changes required. Not accepted for the fixed-ticket single-word profile, grade M,
  until items 1–3 are resolved; items 4–7 need wording only.
- **Statement revision:** `8da7372d` (`Spec.lean`), reviewed at `24c72d68`. Build green; `phaseContract` and
  `retirement_reachable` use only `propext`, `Classical.choice`, `Quot.sound`.
- **Reviewer:** an independent agent, not the proof author, following [SpecReview.md](SpecReview.md).
- **Sources:** `6542a1ec` (the rawphase checkout is one fence-only line past it, `kda_bprop.py:1122`).
  - GDN: `gdn_bprop.py:325–327` (cg0 warps 0–3, cg2 8–11), `:402–403` (128 arrivals), `:891`, `:962`,
    `:1065–1075`, `:1673`, `:1776–1800`, `:1882–1893`; `raw_signals.py:34–48`; `work_item.py:51`.
  - KDA: `kda_bprop.py:234`, `:281` (NBDY_IN and SCALE count 128), `:521–532`, `:935–939`, `:1072`,
    `:1112–1159`, `:1375` before `:1438`, `:2288`, `:2364–2368`, `:2469`, `:2548`.
  - PTX 9.5 §9.7.15.16.5.1, .8 and .19; `RingFifo.Targets`, `Barrier`, `FreshPasses` are reused, not copied.
- **Checked and agreed:**
  - `PhaseContract` is closed and quantifies over every plan, barrier and reachable prefix.
  - `Step.deliver` is guarded by `Pending` alone, so delivery order is arbitrary.
  - `PlanWitness` is a static graph check. It does not mention `completed`, and `retirement_reachable`
    shows no certified plan is vacuous through deadlock. A zero-phase plan satisfies it trivially.
  - Every hop of both plans matches the role loops above: operands, 128 lanes, owners, empty items,
    carried cursors and several items per CTA.
- **Changes required:**
  1. Twelve of fourteen mutants prove only `¬ PlanWitness`, `¬ ScopeCompatible` or `¬ Bootstrap`. Because
     `PlanWitness` is sufficient, not necessary, rejection does not show that `Safe` fails. Each needs
     a reachable violation from `init`. For `unconditional_wait_without_return` the reviewer proved
     one: the mutant is `ScopeCompatible` and reaches `Ready (.issue 1 0)` with `completed = 0` and
     generation 0 unobserved. The same is owed for `gdn_flip`, `early_probe`, `unseeded_scale_skip`,
     the two parity mutants and `item_end_not_exit`.
  2. `Bootstrap` is not a safety premise. Its only use is the second conjunct of `Safe.bootstrap`, which
     restates it. Move `FreshPasses` to `retirement_reachable` or say that safety is independent of it;
     `fresh_premise_needed` shows nothing failing.
  3. The GDN external premise is not independent. cg0's `dstate_smem_full` wait (`:1067`) names the right
     phase only because cg2 publishes the next one after its `state_dot_done` wait (`:1891`). Name this
     two-word induction, with the cg1 (`:1379`) and mma (`:810`) waiters, as an open obligation of
     `Gdn.safe`, and likewise NBDY_IN (`:2469`) and decay EMPTY for `Kda.safe`.
  4. `land` joins a set of payer identities; hardware counts anonymous arrivals. They agree on certified
     reachable states (`exactDelivery` gives `i ∉ paid`), but a mutant with several payers under-counts
     completions. Say so.
  5. `ScopeCompatible.join`, `wordRelease`, `wordAcquire`, `PlanWitness.stage`, `depth` and `epoch` are
     unused by the proof; `inputs` serves only `retirement_reachable`. Mark them as bookkeeping.
  6. The second conjunct of `TerminalSafe` follows from `balance`, `suffix` and `AtExit` alone, and `async`
     is inert once `AtRetirement` holds. Only `completed = phases` is dynamic.
  7. Both plans depend on the item list only through a total. `gdn_stream` and `kda_stream` are list
     arithmetic with no theorem tying them to plan nodes. `Item.seeded` is the static `use_dstate_in`
     (`:1776`), not the per-item `seed` (`:1783`); mixed lists are a superset of real configurations.
- **Fidelity:** none run. A test should drive the real `cg0`, `cg1`, `cg2` and `mma` loops at `6542a1ec` with
  CPU control flow, recording `RawSignals.wait`/`arrive`, `decay.acquire`/`release` and barrier counts.
  Over empty, one- to four-chunk, seeded, unseeded and multi-item tables it should compare each lane's
  event order with `Plan.prior`, each wait's parity with `Plan.operand`, and the totals with `phases`,
  `waiters`, `bootstrap` and `payers`. Run on `240512c5`, it should reproduce `gdn_flip` and
  `unseeded_scale_skip`. The commit's synccheck repro is the device-side check.
- **Excluded:** as listed above, plus liveness, exactness of every external word, and scope of this
  word's own arrivals.
