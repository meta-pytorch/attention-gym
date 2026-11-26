# One owner does not identify a FULL generation

[ExclusiveEpoch.lean](Warpdrive/ExclusiveEpoch.lean) models the consumer `walk` in
[`ownership.py`](../../attn_gym/warpdrive/ownership.py) and the advancing mbarrier ends in
[`channels.py`](../../attn_gym/warpdrive/channels.py). Tiles here are published logical epochs;
there are no retired acquisitions. The counts below are **waits**, not barrier arrivals. The
default EMPTY count is one owner's contribution, not the sum over consumers.

- **Round-robin.** Instance `j` starts at `j` and strides by `k`. Tile `e` belongs to instance
  `e % k` on its local wait `e / k` (`ownerAndTurn`). In `T` tiles each instance takes `T / k`
  waits, plus one if `j < T % k` (`prefixCount`). Thus an uneven last round is fine for one
  launch, but not for a persistent item that must advance every cursor by exactly `T`.
  The mbarrier depth is a multiple of `k`, so a stage's previous tile had the same owner.
- **Exclusive.** The author chooses the owner for each tile. All ends start at zero. Only
  its owner waits; a nonowner's `skip(n)` advances by `n` without polling or arriving.
  `exclusiveOwner` and `exclusiveCount` recover each role's tiles and wait count from the
  schedule projected onto its end. Neither theorem orders different ends.

**Counterexample (`wideBlindWait`).** The [`Wide` test](../../test/warpdrive/test_warpdrive_exclusive.py)
checks the static verdict for three stages and six tiles: `a a a a a b`. Before any producer
step, `b` can skip five tiles and poll for tile 5 (stage 2, generation 1). Stage 2's initial
FULL bit is 0, different from the wait bit 1, although **neither tile 2 nor tile 5 has been
filled**. This refutes exactness of the raw bit comparison, not a prediction that PTX must
return success for an out-of-window operand. The static checker warns about precisely this wait.

**What a matched rendezvous buys (`matchedWait`).** For stage generation `g`, the peer must
have observed at least `g` FULL completions *on that stage* before its signal, and that very
signal must precede the poll. Then at least `g` completions are still visible in the stage's
monotone completion count. If the current generation hasn't been returned and the producer
honors EMPTY, at most `g+1` are possible. In that window the bit differs **iff** generation
`g` has completed. The [grouped-owners test](../../test/warpdrive/test_warpdrive_exclusive.py)
orders the handoff in both directions. Static ownership alone proves neither that matching,
eventual progress, nor payload memory ordering. No kernel or PTX is admitted here.
