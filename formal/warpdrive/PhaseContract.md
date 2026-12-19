# The phase contract: no waiter can be lapped

**Grade M, model only; not independently reviewed.** [Statement](Warpdrive/Phase/Spec.lean) ·
[Proof](Warpdrive/Phase/Proof.lean) · [Executions](Warpdrive/Phase/Execution.lean) ·
[Plans](Warpdrive/Phase/Plans.lean) · [Controls](Warpdrive/Phase/Controls.lean).

`Warpdrive.Phase.phaseContract : PhaseContract` quantifies over finite plans for one
initialized word (destination, allocation, side, stage) and **all reachable prefixes**.
For depth `d`, generation `g` means epoch `stage + g*d`. Each fixed unit ticket issues
once and may land in any order. `land` joins the current payer set and resets it on
completion (PTX ISA 9.5 §9.7.15.16.8, zero transaction debt). Ghost generation tags do
not steer the join. `CountsAndTargetsExact` shows no payment crosses a generation.

For every attempt, including retries, `RingFifo.Targets` holds: failure sees `g`
completions, success `g+1`. Every next issue, not just the first delivery, follows
**all** declared waits on the previous generation. This strengthens §9.7.15.16.5.1:
“at least one … operation must be performed which returns `True` for `waitComplete`
before an … arrive-on operation in the subsequent primary phase.” At storage retirement
only a declared final credit on this word may be unobserved.

## Premises and boundary

- `PlanWitness`: finite acyclic graph, live dependencies and exact operands. Every
  reused generation has a waiter and a path from each pass to every next issue. A
  later probe needs a path from a prior-generation pass into **entry**. This sufficient
  profile is stricter than merely knowing the prior completion. Join edges belong to
  the intended graph, not the probe guard. Prefix induction justifies them after a pass.
- `ScopeCompatible`: same participant for program order; covering scopes for transfers.
  External `send → receive` pairs project a particular contribution and matching passing
  wait. Their binding, convergence and independent exactness are assumed, not inferred
  from role labels or issue order. No proof of composition across dependent words.
- `IsaLaws` wraps `RingFifo.Barrier` (§9.7.15.16.19). `Bootstrap` requires `FreshPasses`
  only for fresh parity-one waits; these are not observations. `AtRetirement` requires
  all role events and synchronous payments, plus separate evidence for **each** deferred
  commit. Item end is not exit. `retirement_reachable` constructs one retiring schedule
  per certified projection; this is not fairness, progress or enabled-step correspondence.

## Two projections of `6542a1ec`

`Gdn.certified` and `Kda.certified` cover arbitrary lists of chunk counts and seed flags,
including intervening empty items. `gdn_stream` and `kda_stream` check carried indices.
Both use 128 individual issuer and waiter lanes. Paths below are under
`attn_gym/linear/_delta_rule/warpdrive/` at that revision.

- `Gdn.safe`: `state_dot_done` EMPTY, depth one. cg2 waits fresh then on the preceding
  release before each seed/nonfinal write → `dstate_smem_full` → cg0 waits and releases
  only with incoming dS (`gdn_bprop.py:1065–1075,1673,1798–1800,1891–1893`). Last credit unused.
- `Kda.safe`: SCALE, depth two. cg1 waits at item start or capture → NBDY_IN → MMA wait
  → MMA decay release → cg0 acquire two chunks later → SCALE issue
  (`kda_bprop.py:935–939,1122,1375,1438,2469,2548`). No unused SCALE credit.

Controls cover wraps, reversed commit delivery, a failed retry, missing/ungated waits,
wrong parity, scope and retirement. Excludes dynamic TMA byte debt (`TmaBytesExact`),
physical initialization, aliasing, payload visibility, schedule extraction, template
soundness, host/DSL fidelity and PTX lowering. Re-run with Lean 4.19:
`cd formal/warpdrive && PATH=$HOME/.elan/bin:$PATH lake build`.

## Review record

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
