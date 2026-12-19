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
