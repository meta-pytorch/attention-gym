# Who may be inside `with seat.turn():`?

**Any two threads inside an enabled turn belong to the same seat and the same local turn
number.** Threads of that seat may enter and leave at different times. The next seat cannot
enter just because the first warp has left. [`holdersAgree`](Warpdrive/TurnHandoff.lean)
proves this for every finite interleaving in one CTA, with any number of seats ≥ 2, any
positive per-seat thread counts and no bound on the number of turns. This is a control-flow
safety result under the parity and participation contract below, not a PTX memory-order
certificate or a guarantee that a waiting thread runs.

## What actually hands off the turn

[`kernel.py`](../../attn_gym/warpdrive/kernel.py) binds `Turn` parameters to instances of one
role, sorts seats by instance index and checks matching CTA placement. `_barrier_plan` allocates
one local mbarrier per **enabled** seat. Barrier `p` starts at phase 0 with the number of
threads in the **predecessor** seat, not the number of waiters at `p`. Initialization must
be visible before dispatch. [`TurnEnd` / `_TurnScope`](../../attn_gym/warpdrive/channels.py)
implement the following protocol per participating thread:

| Operation | Device action |
| --- | --- |
| Initialize the wait operand | Seat 0 starts at bit 1; every other seat starts at 0. |
| Enter `turn()` | Wait for parity on `bar[p]`; begin the body after success. |
| Exit normally | After the body, arrive **once** at `bar[(p + 1) % seats]`; XOR the thread's loop-carried wait bit with 1. |

The proof assumes fresh loop-carried seat state, no nested or duplicated uses of the same
seat by one thread, and no raw arrivals, count changes or aliases of these barriers.
`_returned_state` checks turnstile **ownership**, not the freshness of a saved copy. Each
normal exit must contribute exactly one ordinary thread arrival, not one elected arrival per
warp. A thread may stop calling `turn()`; its missing arrival can stall a handoff. The proof
does not require all seats to have equal loop bounds, simultaneous arrivals, a fair scheduler,
or termination. `Turnstile(enabled=False)` emits neither the wait nor the pass: the bodies
still execute and **no exclusion is promised**.

In [FA4 decode](../../attn_gym/warpdrive/examples/fa4_decode_swapab.py), the two softmax
warpgroups take blocks `stage, stage+2, …`. The turn encloses `row_max.acquire()`, the
predicated atomic max, `commit(wait=True)` and the copy from `sRowMax`. The predicate selects
atomic writers, **not** the turnstile participants. The theorem rules out overlap of the two
warpgroups' scopes. It does not establish which max the copy reads: the named channel with
correction and its `commit(wait=True)` inside the body are separate obligations. In
[FA4 forward](../../attn_gym/warpdrive/examples/fa4_fwd.py) the optional turn encloses only
`apply_exp2_convert`; `softmax_step` returns the updated `mufu` and its caller reassigns it.
Forward disables this turn by default.

## How the proof gets exclusion without assuming it

In the [Lean machine](Warpdrive/TurnHandoff.lean), register `p` denotes the **outgoing**
edge of seat `p`, i.e. physical `bar[next p]`. An `enter` checks the local thread is outside,
bound to that seat, and its bit differs from the incoming register's phase. A `leave`
checks the thread is inside and decrements the numeric pending count. A separate `flip`
checks only zero, toggles parity and restores the programmed count. This separates arrival
from handoff without treating zero as an instruction that some thread is guaranteed to execute.
The device needs only parity; the model counts generations to name distinct uses after wrap.

The inductive invariant adds a *proof-only* list of unpaid threads for each register. Its
length is the pending count, and a thread's local epoch records whether it has already paid
this phase. Let `g(p)` count completed outgoing phases and `f` be seat 0 advanced once per
flip. The proof derives `g(prev p) + [p = 0] = g(p) + [p = f]`, with brackets worth 0 or 1.
The extra initial credit and each subsequent flip therefore select exactly one seat. The
lane's own bit distinguishes lanes still owed from those already done. Three consequences:

- `entrySeat`: after `n` counted phase transitions, a successful wait must be at `next`
  iterated `n` times from seat 0. No entry guard checks this index. A lane that has already
  passed cannot use the same parity mismatch for its next turn.
- `countedHandoff`: at zero pending arrivals, **every** bound lane of the predecessor is
  outside and has completed exactly `generation + 1` turns. Combined with `holdersAgree`,
  this distinguishes a handoff between seats from a barrier that merely counts instructions.
- `wraps` exhibits a legal two-lap interleaving with unequal abstract widths (2 and 1): seat
  0 enters again at local epoch 2, when its operand has returned to its initial bit. It is a
  nonempty witness, not a liveness theorem.

**Mutant.** Program each barrier with the *destination* width. Seat 0 has 64 threads, seat 1
has 32. In `shortCountOverlaps`, all 64 enter seat 0. Lanes 0–31 leave, exhausting the
wrong count. That register flips and seat 1 lane 0 enters while seat 0 lane 32 is still in
its body. Lean checks the guards of this trace, rejects the same trace with correct counts,
and proves its overlapping final state unreachable with correct counts. The example deliberately uses unequal widths: swapping two equal counts in
the FA4 binding would hide this defect.

## Where the result stops

`operandValid` checks the [PTX 9.4 current/previous-phase window](Bootstrap.md) for all
bound lanes except the first wait of seat 0. `virginOperand` uses `Bootstrap.firstEmptyUncovered`:
operand 1 at initial phase 0 has no preceding completed phase. The model grants the first turn
by the opposite-parity convention used by the source; it does **not** derive that convention,
a successful retry, or any specific malfunction from the ISA. No emitted PTX or SASS is
validated here.

`inside` brackets the lane's semantic body, not the lifespan or visibility of effects it
issues. The implementation calls [`after_sync` / `before_sync`](../../attn_gym/warpdrive/thread_sync.py)
around the wait/pass; actual `tcgen05` fence emission depends on the role and any explicit
`skip_fence`. This proof neither certifies those instructions nor supplies release/acquire,
proxy crossings, async completion or payload read-from edges. Other roles outside the
turnstile are not excluded. See [OrderAudit.md](OrderAudit.md) for the distinct evidence a
memory-order claim requires.

From `formal/warpdrive`, check the proof with `lake build Warpdrive.TurnHandoff`.
