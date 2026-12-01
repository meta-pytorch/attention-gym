# When a CLC unit steals work, and when it stops

[CancelWork.lean](Warpdrive/CancelWork.lean) models `ClusterLaunchControl` in
[`scheduling.py`](../../attn_gym/warpdrive/scheduling.py): the launch grid holds one cluster per
work index, and a running cluster's rank-0 scheduler warp cancels clusters that have not started
and takes their indices. The question is whether each index ends up with exactly one unit, and
whether a unit can mistake a failed request for a steal or a steal for a stop.

The answer under the stated hardware premises: no index is a candidate of two units or twice of
one; in a launch that has settled every index is a candidate of exactly one unit; a unit stops
exactly when it has read a failed response; and it never requests again after that. The hardware
premises are assumptions read from PTX ISA 9.4, not theorems. The device regression below
checks one important lowering assumption independently.

## The source being modelled

| Source | Model |
| --- | --- |
| `index_limit` returns `total * cs` and `uses_max_ctas = False`: the grid is `max(total, 1)` clusters of `cs` CTAs | `Grid.launched` |
| `first_index` is `blockIdx.x // cs`, the unit's own cluster index | `Step.launch`, `firstUnit` |
| `claim_next`: `prod.acquire(0)`, `issue_clc_query(..., multicast=False)`, `h.commit()` | `Step.issue` |
| `cons.wait(0)`, `_canceled_cta_x(slot, total * cs)`, `r.release()`, `_in_units(x)` | `Step.observe`, `Grid.guarded`, `Grid.guardedRead` |
| `scheduler_role` claims while `cursor.valid`; `_publish_kept` claims again while the mapping drops the candidate | the guard of `Step.issue`: the last candidate is below `total` |
| A dropped candidate is not published; a kept one goes to every CTA of the cluster | `State.published`, `State.ctaReceives` |

## Hardware premises

These are the only facts about the device. Each is a constructor or a definition, so a reader
can see exactly what is assumed.

| Premise | Where | PTX 9.4 text it is read from |
| --- | --- | --- |
| A cluster starts only while pending, and a canceled cluster never starts | `Step.launch` | 9.7.15.18: cancels "a cluster that has not started running yet". That a canceled cluster stays canceled is the reading of "cancel", not a quoted sentence. |
| A successful response names the first CTA of an in-grid cluster that was pending; no later success names it | `Step.grant` | "no other successful response from other `try_cancel` operations from the same grid will contain that id" |
| A failed response changes no launch and may come at any time | `Step.deny` | No condition for failure is specified, so none is assumed. |
| `is_canceled` is defined for every response; `get_first_ctaid` only after a success | `Query.run` | 9.7.15.19: "If the request fails the behavior of `get_first_ctaid` is undefined." |
| A request after an observed failure is undefined | not a transition: `noRequestAfterFailure` shows the scheduler never makes one | "If the executing CTA has already observed the completion … as failed, then the behavior of issuing a subsequent `try_cancel` instruction is undefined." |

Two more premises sit outside PTX. The response is complete before it is read (`Phase.completed`
before `Step.observe`): that is the `Slots(1, Tma(16), Threads)` handoff of the `clc` channel,
not re-proved here. And the grid is one-dimensional with launch cluster `(cs, 1, 1)`, so the x
coordinate of a cluster's first CTA is `v * cs`.

## What is derived

**Reading a response.** `_canceled_cta_x` is four instructions on one loaded response: set the
register to `total * cs`, compute `is_canceled`, and run `get_first_ctaid::x` under that
predicate. `guardedRead_defined`: every instruction is defined and the divided register is
`decode`, the canceled cluster's index or `total`. `guardedWord` and `failureReadsTerminal`
give the same in Int32 words under the launch bound `total * cs ≤ INT32_MAX`: a failure reads as
exactly `total`, which the signed `index < total` rejects; a steal of cluster `v` reads as
exactly `v`, which it accepts.

**Stopping and stealing** (`observeContract`, `stopReason`, `noRequestAfterFailure`,
`stoppedStays`). When a unit reads a completed response the bytes belong to the request it just
issued. A success decodes to an index below `total` whose cluster is canceled for this unit,
never started, and is not yet among the unit's candidates. A failure decodes to `total`. A unit
whose last candidate is terminal has read a failure, unless the space is empty and its single
unit never asked. After a failure the unit takes part in no transition.

**One holder per index.** `atMostOnce` needs no progress assumption: an index below `total` is a
candidate of at most one unit, and no unit's history repeats one. `holder` and
`eachCandidateOnce` add `Settled`: once every cluster has started or been canceled and every
scheduler has left its loop, each index is a candidate of exactly one unit, exactly once. That
unit is the index's own cluster, whose first candidate it is, or the unit that canceled that
cluster. `stealNamesFirstIndex` is the link between the two cases: the decoded steal is the
index every CTA of the canceled cluster would have started with.

**Published items and clusters.** `eachKeptOnce`: an index the mapping keeps is published by one
unit, once; a dropped index is published by none. `oneClusterPerWork`: the CTAs that receive a
kept index are exactly the `cs` CTAs of one launched cluster.

**Retired clusters and the response slot** (`canceledRetired`, `canceledStays`,
`idleHoldsNothing`, `staleUntilComplete`). A canceled cluster stays canceled and has no
scheduler state. Its index exists only with its stealer: in the unread response slot, or among
the stealer's candidates. Between claims the slot holds nothing undelivered, so a scheduler that
leaves its loop leaves nothing in flight, which is why `close_claims` is empty for CLC. While a
request is outstanding the slot still holds the previous request's bytes.

## Controls

Each changes one premise or one line and is checked in the same file.

| Change | Result |
| --- | --- |
| Run the coordinate query for every response (`historical`, CuTeDSL 4.8.1 `clc_response`) | Refused on a failed response (`historical_failed`). `everyUnitReadsAFailure`: in a settled nonempty launch every started unit reads one, so this was the normal exit path. `select_failed` shows the old `x * ok + total * (1 - ok)` returns `total` for any word; that is a fact about words and does not make the query defined. |
| `total * cs = 2^31` | The fallback coordinate wraps negative and a failure reads as a valid index. |
| Drop `// cs` in a pair, three clusters | A steal of cluster 1 becomes index 2, whose own cluster can still start; index 1 has no holder. |
| Drop `// cs` in a pair, two clusters | The steal reads as `total`: the unit stops with no failure observed and index 1 is lost. |
| Hardware grants a canceled cluster a second time | Index 2 is a candidate of two units, with both schedulers following the protocol. |
| A canceled cluster starts anyway | Index 2 is a candidate of the stealer and of its own cluster. |
| Read before the completion | The previous grant is decoded again: index 1 twice in one unit. |
| Return with a request in flight | Cluster 1 is canceled, and its index is in nobody's history. |
| Cap the grid below `total` (`cappedGridLosesWork`) | Index `units` is never a candidate, for any hardware behavior. |
| A mapping that drops every index | The unit's candidates are `[2, 1, 0]` and it publishes no eligible work. The runtime still sends a terminal marker; that marker is not in the model. |

## Conformance boundary

Before the fix (`7b427c10`), `claim_next` used `cute.arch.clc_response` and selected the
terminal value afterwards. `historical` and `select` describe why that is too late. The new
`_canceled_cta_x` guards the coordinate instruction itself. Here are the fresh `sm_100a`
compiles of `PersistentGemm(schedule=ClusterLaunchControl())` with CuTeDSL 4.8.1:

| Listing | SHA-256 | PTX lines |
| --- | --- | --- |
| Before, single CTA | `1077f920db31c6ff0c93adb6bfd1f949a86cd053729b3fc1b37583779f59f402` | 1189 `is_canceled`, 1194 unconditional `get_first_ctaid::x`, 1199 `selp` |
| After, single CTA | `5908148fcf022c9f568b263345fd8ea42353d4a53894dc8f8c732f145caa546f` | 1189–1192: one loaded response, the coordinate query itself predicated |
| After, pair | `62477b28e97319901638da5f231f3faed27b2a059799fc98a96aecb81d2738cd` | 1323–1326, the same sequence |

The [compiled-PTX regression](../../test/warpdrive/test_warpdrive_scheduling.py) requires
every coordinate query to be predicated by `is_canceled` on the **same response**. It failed
on both old listings and passed for both fixes, including on the supported CuTeDSL 4.6.2
floor. Numerical CLC tests on GB300 exercised the fixed code. The Lean `Grid.guarded`
program is nevertheless a transcription, not a verified decoder of either binary or a proof
that the slot holds the right response.

## Limits

- **No progress.** `Settled` is assumed. Nothing shows that pending clusters start, that requests
  are answered, or that failures arrive only when no cluster is pending.
- **One grid.** PTX scopes the exclusion to "the same grid". Concurrent grids are not modelled.
- **Memory order.** The read, the release fence and the next request's asynchronous write to the
  same 16 bytes are one atomic `observe` followed by `issue`. The mbarrier phase, the byte count
  and the proxy fence of the `clc` slot are not connected to the
  [slot proofs](Warpdrive/Protocol.lean).
- **Publication.** `published` and `ctaReceives` define what the work ring should deliver. The
  ring itself, its `st.async` fan-out to other CTAs, ring depth and the terminal marker are not
  modelled. A candidate is claimed, not computed.
- **Mapping.** `keep` is a fixed predicate per index. Decode state, readiness hooks and
  data-dependent drops are outside the model, as is which tile an index names.
- **Coordinates.** Only x is read. A response with nonzero y or z, or an x that is not a
  multiple of `cs`, is excluded by premise.
- **Words.** `quotient` uses signed division on values proved nonnegative. `Int32(total * cs)` is
  taken as exact under the launch bound, which `BoundWork.grid` enforces by launching a
  zero-wide grid; a hand-built grid is the caller's responsibility.

## Reproduce

```sh
cd formal/warpdrive
PATH="$PWD/../../agent_space/toolchains/lean-4.19.0-linux_aarch64/bin:$PATH" lake build Warpdrive.CancelWork
```

The module imports nothing. [Portfolio.lean](Warpdrive/Portfolio.lean) lists it, so the default
`lake build` checks it with the rest.
