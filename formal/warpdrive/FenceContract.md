# The fence contract: default SMEM handoffs

[`FenceContract`](Warpdrive/Fence/Spec.lean) is one closed proposition, proved by
[`Warpdrive.Fence.fenceContract`](Warpdrive/Fence/Proof.lean). **[Grade H](Verified.md):**
the selector is a host plan. For every declaration and consumer mechanism in it, the
default plan discharges the following cross-proxy obligations under `ProxyLaws`. The proof
uses [`FencePolicy.derived`, `mem_required` and `release_iff`](FencePolicy.md). No ban on
TMA consumers is needed: one MMA reader suffices for publication. Source:
`fences.py:derived_fences` and `channels.py:Channel.__post_init__`, `Channel.fences` at `b9aa2415`.

| Same-cell conflict | What orders the proxy crossing | PTX ISA 9.5 interpretation |
| --- | --- | --- |
| Generic store → MMA operand read | Each writer fences before **commit** | `explicitProxy`, [X1a](OrderAudit.md): §§8.6, 9.7.15.4, 9.7.18.6.5; proxy fences “take effect within a single thread” |
| MMA read → generic overwrite | Observe the elected commit before reuse | `mmaReuse`: **hardware assumption**, not promised by §9.7.18.6.5 |
| TMA fill → generic read | Observe that copy's completion | `bulkCompletion`, X1b: §9.7.10.28.2, “followed by an implicit generic-async proxy fence” |
| Generic read → TMA refill | Each reader fences before **release** | `explicitProxy`, X1a, including a TMA channel without `buffer=` |

`Threads` and `Warps` are generic. MMA operands require bound SMEM. Mixed consumers are
checked role by role; an MMA role does not inherit thread readers' release fences.
`clusterDefault` selects cluster release/acquire for peer operand publication and multicast
refill (§9.7.15.16.19 example 4). This is a **scope selection**, not evidence about emitted
instructions. Local operations need no upgrade. Same-proxy and read/read pairs have no
cross-proxy obligation. An external signal is raw; completion assumptions for the reverse
direction are claimed only with both sides managed.

**Boundary.** This is a static function, not an event trace. The profile presupposes the
access modes above, lane participation and placement, coverage of the same bytes, completion,
and correctly matched synchronization ([X2–X6](OrderAudit.md)); it proves none of them.
It does not extend X1b to MMA, prove any PTX execution safe, or certify TMEM waits, raw
access, explicit overrides, `skip_fence`, or `signal=False`. In particular, an accepted
`release_fence=()` can remove the only refill fence. [HandleUse](HandleUse.md) and
[the bulk witness](FencePolicy.md#the-ring-result) address different, dynamic questions.

**Controls and fidelity.** [Controls](Warpdrive/Fence/Controls.lean) supplies a nontrivial
interpretation and witnesses. `dropCommit`, `swapSides` and `ctaOnly` fail its obligations,
not necessarily on hardware. External producers and consumers can omit the needed fence;
`missingMmaReuse` shows X1a and X1b alone do not order reuse. [The CPU test](../../test/warpdrive/test_formal_fence_spec.py)
checks 72 ordered access pairs, two all-pairs kind orders, 190 `Ring` declarations and 270
role plans by Lean reduction. It separately checks 59,250 `Slots` replacement/scope cases
and the role/skip truth table in Python. Equivalent buffer names, sizes, placements, roles,
wait modes and multicast modes collapse to the selector inputs; no GPU is involved.

```sh
(cd formal/warpdrive && PATH=$HOME/.elan/bin:$PATH lake build)
PATH=$HOME/.elan/bin:$PATH .venv/bin/python -m pytest -n 6 test/warpdrive/test_formal_fence_spec.py
```

## Review record

- **Verdict:** changes required, addressed in `98bd9e8f`, re-review pending.
- **Statement revision:** `6cf98438`; reviewed by an independent agent, not the proof
  author, following [SpecReview.md](SpecReview.md). `98bd9e8f` removed the TMA exclusion.
- **Sources:** host selector at `b9aa2415`; PTX 9.5 interpretations above, not an ISA audit.
- **Evidence:** build and CPU enumeration passed. The grade and `mmaReuse` disclosure now
  match the selector claim. The new premise controls do not test hardware ordering.
