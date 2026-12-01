# Fence inference for managed channels

**Result.** [`FencePolicy.lean`](Warpdrive/FencePolicy.lean) transcribes the SMEM fence
selection of [`fences.py`](../../attn_gym/warpdrive/fences.py) and proves, for the checked
`Ring(2, Tma(8192), Threads)`, that the derived fences are the ones the existing
[`Ptx94`](Warpdrive/Ptx94.lean) interpretation needs: none to publish a fill to a reader, and
the reading lane's `fence.proxy.async` to order a read before a later refill of the same
cell. Without that fence the read → refill pair has no derivation in the bulk fragment on
any admitted run. Other mechanism combinations are selected but not interpreted here; see
[Combinations](#combinations).

The default `lake build` checks this module and its controls through `Warpdrive.Portfolio`.
To check only the fence policy:

```sh
cd formal/warpdrive
PATH="$PWD/../../agent_space/toolchains/lean-4.19.0-linux_aarch64/bin:$PATH" \
  lake build Warpdrive.FencePolicy
```

`#print axioms` on `commit_iff`, `release_iff`, `derived_smem` reports `propext`, `Quot.sound`;
`Ring.ordered`, `Ring.fenceDecides`, `Ring.skipped`, `Warps.returned` add `Classical.choice`.

## Three kinds of statement

| Kind | What it is | Where |
| --- | --- | --- |
| **Code binding** | A hand transcription of Python. Lean proves facts about the transcription, not about the Python. | `rules`, `pairRequires`, `required`, `defaultAccess`, `derived`, `Channel.fences` |
| **Model** | The phase machine and positive ordering certificates the repo already has. | [`TmaPhase`](Warpdrive/TmaPhase.lean), [`TmaWitness`](Warpdrive/TmaWitness.lean), [`BulkModel`](Warpdrive/BulkModel.lean) |
| **ISA assumption** | Interpretations of PTX 9.4 prose that chapter 8 does not state. They enter as hypotheses. | `Ptx94.Interpretation` (including `sharedFence`: the fence's state space covers the cell) and `Ptx94.ProxyLaws` (X1a, X1b of [OrderAudit.md](OrderAudit.md)) |

## Rule selection

| Lean | Python |
| --- | --- |
| `rules` | `RULES` (all four, in source order) |
| `pairRequires s k m t` | some rule of `matching_rules(s, m, t)` has kind `k` |
| `required` | `required`, in `FENCE_KINDS` order |
| `defaultAccess` | `default_access` |
| `derived` | `derived_fences`; `Channel.smem` stands for `payload=` or `buffer=` |
| `Channel.fences` | `Channel.fences` in [`channels.py`](../../attn_gym/warpdrive/channels.py), derived values only |

The transcription was compared once against the Python by enumeration: 72 single-pair
`required` results over both storages, 2 all-pairs results for kind order, and 168
`derived_fences` results (4 producers × 7 consumer sets × storage declared or not × 3
`external` settings, with `payload=` and `buffer=` agreeing). The 242 lines were identical.
The two scratch scripts live in the gitignored `agent_space/fence_policy/`, so this is not a
regression test. `fences.check` (the trace-time check of explicit overrides) is not modelled.

Proved about the transcription:

- `pairRequires_smem`: a pair asks for `smem_async` exactly when a generic access is followed
  by a conflicting async-proxy access that is not a UMMA write.
- `commit_iff`: a commit fence is derived iff the producer is not external, storage is
  declared, the producer is `Threads` or `Warps`, and some consumer is `Umma`. It assumes
  no `Tma` consumer, which the `Channel` constructor rejects.
- `release_iff`: a release fence is derived iff the consumer is not external, the producer
  is `Tma`, and some consumer is `Threads` or `Warps`. Declared storage does not matter.
- `derived_smem`: no TMEM fence kind is ever derived.

## The ring result

`Ring.channel` is the witness channel; `Ring.policy` evaluates the transcription on it:
`derived = ([], [smem_async])`, the producer emits no fence, the `Threads` consumer emits one.

For any admitted `TmaPhase` run, stage, generations `g ≤ h` and reader site `r`:

- `publishEdges` (given the read of generation `h` occurred) recovers the copy's completion
  `write_g → complete_g`, its observation `complete_g → fullWait_g`, and the reading lane's
  program order `fullWait_g → read_h`. No thread fence appears.
- `returnEdges` (given the fill of generation `h+1` occurred) recovers `read_g → fence_g` in
  the reading lane, coverage of the cell by that fence, `fence_g → arrive_h` in the same lane,
  the matched `arrive_h → emptyWait_(h+1)`, the issuer's `emptyWait_(h+1) → issue_(h+1)`, and
  the endpoint `issue_(h+1) → write_(h+1)`.

Both walk backwards from the reached endpoint through `TmaWitness.stepAt`; no progress or
future event is assumed. The edges hold in every `Ptx94.Interpretation` of the run.

- `Ring.ordered`: under `ProxyLaws`, for a reader of cell `i`,
  `causal write_g read_h` and `causal read_g write_(h+1)`. The direction is fixed, which
  `Ptx94.admitted` does not expose: it concludes a disjunction for each conflicting pair.
  Its `recognized` premise states the PTX profile through the policy value
  (`channel.emits .consumer .threads`); it only pins the PTX text. Relating that text to
  the run is [`Admission`](Warpdrive/Admission.lean)'s job and is not used here.
- `Ring.fenceDecides`: in `BulkModel.Protected` with profile flag `f`, publication holds
  for both values of `f`, and a reached read → refill pair is protected **iff** `f = true`.
- `Ring.skipped`: for any `release_fence` override without `smem_async`, the compiled
  no-fence PTX decodes to that profile, and on one executed wrap of stage zero (the
  `TmaPhase.reuseNonvacuous` trace) the read of element 4095 and the refill are protected
  under the derived fence and not under the override.

The refusals are about derivations in the bulk fragment. They do not exhibit a GPU
execution with a stale read. Of the six return edges, only the fence is shown necessary.

## Combinations

| Producer → consumer | Derived (commit, release) | Status in Lean |
| --- | --- | --- |
| `Tma → Threads` | none, `smem_async` | Proved above for the two-stage, one-reading-lane witness. |
| `Tma → Warps` | none, `smem_async` | `Warps.returned` feeds the policy value to `WarpReturn.readToRefill`: every listed read reaches the refill through its own fence, for one EMPTY generation. Ordering then needs `WarpReturn.Ptx94.Laws`, including the `bar.warp.sync` memory-ordering interpretation. Publication to a warp is not restated here. The leader-only-fence control is `WarpReturn.Controls.readerFenceNotLeaderFence`. |
| `Threads`/`Warps → Umma` with SMEM storage | `smem_async`, none | Selection only (`commit_iff`). [`JointGemm`](Warpdrive/JointGemm.lean) counts an MMA completion as an EMPTY participant, but nothing interprets `tcgen05.mma` reading SMEM through the async proxy, so the commit fence is not interpreted. |
| `Umma` consumer, then a generic refill | none | Not proved and not fixable by a channel fence: the generic write comes after the async read. [guarantees.md](../../docs/warpdrive/guarantees.md#hardware-assumptions) lists this as a hardware assumption. |
| `Tma → Umma`, including the `Umma` role of a per-role consumer | none | Not interpreted (async → async). |
| `Threads`/`Warps → Threads`/`Warps` | none | Not restated (generic → generic). |
| External side | none for that side | Raw code fences and signals itself. |

## Observations from the transcription

- `RULES` has no SMEM rule whose counterpart is a UMMA write (`threads R/W → umma W`). No
  default access produces one, so it can only matter for an annotated access that
  `check` matches against the rules.
- A `Tma` producer gets the release fence even with `external="producer"` and with no
  declared storage; a thread producer gets the commit fence even with `external="consumer"`
  when `Umma` is the declared consumer.

Neither is a change request; both are what `commit_iff` and `release_iff` state.
