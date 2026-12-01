# Spans, previews and unread passes inside one held interval

[`HandleUse.lean`](Warpdrive/HandleUse.lean) models the consumer `Span`, `Preview` (`peek()`)
and `consume_unread()` of [`channels.py`](../../attn_gym/warpdrive/channels.py) on one
physical stage of a CTA-local mbarrier `JOIN` channel. A kernel supplies, per consumer end,
the calls it makes and how many loads each one covers. In every interleaving with the
producer and the other joined ends:

- Each load, in any trip of a span, through a preview or through a handle, runs while its
  end holds the stage. It reads the generation its handle or preview names; that fill is
  complete and published; no later fill is taken or issued (`Safe.load`, `managed`).
- With a release fence, no refill can be in flight while a lane has a load its own fence did
  not follow before its arrival (`Clean.refill`, `managedRefill`).
- `peek()` blocks exactly like `wait()` but owns nothing. On a one-stage ring, previewing the
  next epoch while holding the current one never returns (`parked_forever`).
- `consume_unread()` may drop its release fence only if no load of the epoch it passes over
  precedes it. Two rules decide that, and they are proved separately:
  - **Historical trace-order rule** (`4f964a85`): fence iff a preview is outstanding
    when the pass is traced. Sound for straight-line code, and for a loop when the preview
    state after the body equals the state at entry (sufficient, `Loop.fenced`). Two loop
    shapes outside that condition lose a needed fence, and the tracer accepted both
    (`carried_preview_loop`, `skipped_adoption_loop`).
  - **Current rule** (`ae631507`): fence every pass of an end that
    peeks anywhere in its role. Sound for any executed sequence of proper-use statements,
    with no condition on loops (`uniform_fenced`, `Loop.conservative_fenced`); an end that
    never peeks emits exactly what it did before (`uniform_eq_annotate`).

  [Tracer evidence for both](#two-rules-for-the-pass-fence).

These are statements about counters and program order. Memory ordering needs the
[PTX assumptions below](#external-assumptions), none of which is proved or stated as a Lean
axiom. No kernel or PTX is admitted here.

## What the calls emit

The wait and signal calls below are common to both versions; the unread-fence decision changed. `g` is the number of times the
end took this stage before; the device sees `g % 2`.

| Call | Source | Ops on the stage | Cursor after |
| --- | --- | --- | --- |
| `h = end.wait()` … `h.release()` | `_take`, `Handle.release`, `_signal` | `poll g`, loads, fences, `arrive` | `g + 1` |
| `p = end.peek()` | `ConsumerEnd.peek`: `_current`, then `_parity_wait` | `poll g`, loads | `g` |
| `s = end.span()`, `s.begin(i)`, `s.release(i)` | `_span` advances; `begin` waits under `i == 0`; `_finish` signals under `i == trips - 1` | `poll g` in trip 0, loads per trip, fences and `arrive` in the last trip | `g + 1` |
| … closed by `s.release()` | `_finish` with `i is None` | the same, with the close after the loop | `g + 1` |
| `end.consume_unread()` | `wait`, then `_signal(fenced=flag)`; `flag` is `previewed` from `_rec.previews` at `4f964a85`, and `slot in _rec.peeked_slots` at role exit in the fix | `poll g`, fences if `flag`, `arrive` | `g + 1` |

`Stmt.ops` is this table. `peek` polls, so it blocks; it emits no arrival and leaves the cursor
alone. A load is an executed read, not the creation of a view. The thread-sync
(`tcgen05.fence`) fences selected by `skip_fence=` are not modelled.

## What is proved

**Lowering (role-local).**

- `span_eq_handle`: with at least one trip, a span emits exactly a handle's ops, with the
  loads of all trips (and those before an after-loop close) in between. `_counted_loop`
  requires `upper >= 1`, which is the hypothesis.
- `lower_bracketed`, `Loop.bracketed`: any statement list, and any loop for any trip count, is
  `bracketed`. Every load lies between a poll of its own generation and the end's arrival,
  and every poll names the generation the stage is at for this end. Grants do not depend on
  the fence decision.
- `lower_fenced`: on a fenced channel, straight-line code is `fenced`: each arrival follows a
  fence that follows all the lane's loads.
- `unread_fence_iff`: the pass after a preview with `k` loads is `fenced` iff `k = 0` or it
  fences. The code fences whenever a preview is outstanding, which is that plus one fence for
  a preview nobody loaded from.
- `Loop.traced_eq`, `Loop.fenced`: if the outstanding-preview flag after the traced body
  equals the flag at loop entry, the flags recorded by the single trace are the true ones for
  every trip count including zero, and the loop is `fenced`. The condition is sufficient, not
  necessary (a body without `consume_unread()` needs none).
- `uniform_fenced`: give every pass one flag that is true whenever the executed sequence
  contains a `peek`. Then any sequence of proper-use statements is `fenced`, whatever loops or
  branches produced it. `Loop.conservative_fenced` instantiates the flag as "some traced
  statement of the role is a `peek`" for every trip count, and `conservative_repairs` applies it
  to the two failing loops. `uniform_eq_annotate`: with no `peek` traced, the flags, and so the
  emitted ops, are those of the trace-order rule.

**Composition (stage machine).** Only polls and the producer wait. Loads, fences and
arrivals always run, and EMPTY flips when a numeric count reaches zero
([`JoinCounter`](Warpdrive/JoinCounter.lean)). The reader guards of
[`Fanout`](Warpdrive/Fanout.lean) are not assumed; `Safe.step` derives them from the scripts.

- `managed`: with a `bracketed` script per end, every run satisfies `Safe` and projects to a
  `Fanout.Joined` run. An end's first poll of a generation is its acquire, whichever call
  issued it. `Fanout.handoff`, `heldExcludesWrite` and `refillWitness` then apply unchanged.
- `Safe.load`, `Safe.noHazard`: the held interval, as stated at the top.
- `Safe.pollExact`: a poll passes iff the generation it names is published, never on an
  older phase with the same bit. `Safe.ownerPasses`: the `wait` that owns a previewed epoch
  finds its poll already satisfied.
- `managedFenced`, `Clean.refill`, `managedRefill`: with `fenced` scripts as well, while the
  producer owns the stage no end holds it and no lane is dirty. Before a refill writes, each
  end's arrival for the previous generation, the EMPTY flip, the take and the issue occur in
  that order in the trace.
- `mixed_managed` applies both to two ends: spans closed in and after their loops beside a
  peer that previews, passes, previews and reads. `mixed_completes` and `skipper_completes`
  (the `unread` mode of [the test](../../test/warpdrive/test_warpdrive_consume_unread.py))
  replay complete schedules, so the hypotheses are not vacuous.

**Two checkers, deliberately.** `bracketed` is strict and examines the whole list; every
lowering theorem proves it. The machine invariant uses `admissible`, which additionally
admits a poll of `g + 1` while holding `g` and does not examine what follows. That escape is
justified by `parked_forever`: on one physical stage such a poll never passes in any run, so
the suffix never executes, and the stage is never refilled. `one_stage_peek_parks` is the
instance from FA4 backward's docstring ("One Q stage would deadlock"), and the script is
rejected by `bracketed`. The same theorem covers a preview or handle that nothing closes.

## Controls

Each mutant fails the checker and reaches the bad state on a replayed schedule
(`Reaches`, checked by `decide`). `hazard` reads device counters only: a load is next while a
fill may be writing, or the last completed fill is another generation.

| Theorem | Mutant | Caught as |
| --- | --- | --- |
| `premature_close` | two-trip span signals in trip 0 (same `spanBody`, guard `i == 0`) | not `bracketed`; trip 1 loads during the refill |
| `speculative_peek` | preview loads before its poll | not `bracketed`; load during the first fill |
| `stale_preview` | preview used after the pass that owned its epoch | not `bracketed`; load during the refill |
| `zero_trip_span` | span whose loop never runs | next handle polls generation 1 of an unpublished stage and passes at once |
| `unread_no_wait` | [`runtime_mutants.unread_no_wait`](../../test/warpdrive_fuzz/runtime_mutants.py): pass arrives without waiting | the **other**, correct end loads during the refill; visible only because EMPTY is a count |
| `unfenced_preview_pass` | pass over a loaded preview without the fence | `bracketed`, not `fenced`; refill in flight with a dirty lane |
| `carried_preview_loop`, `skipped_adoption_loop` | the trace-order rule itself, in a loop | `bracketed`, not `fenced`; the first reaches a refill in flight with a dirty lane |

`peek_then_pass_loop` is the passing counterpart for every trip count (the test's `peek` mode).

## Two rules for the pass fence

**Historical trace-order rule.** `consume_unread` reads `_rec.previews` when it
is traced. A loop body is traced once, so the value is fixed for every trip, and a wait
traced inside a loop adopts a preview whether or not the loop runs.

**Current conservative rule.** `peek`
records its slot in `_EndRecord.peeked_slots`; a pass keeps the release fences unless, at role
exit, that end never peeked at the ring or slot. In the model this is `uniform` with the flag
`previews`. The Lean theorem is about that flag, not about the IR-erasing implementation.

Compile-only probe, CuTeDSL 4.8.1,
`Ring(2, Threads, Threads, release_fence="smem_async", payload=(Int32, (32,)))`, counting
`fence.proxy.async` in the PTX of an uncached compile under each rule:

| Consumer body | Trace-order | Conservative |
| --- | --- | --- |
| `for: consume_unread()` | 0 | 0 |
| `for: peek().view()[lane]; consume_unread()` | 1 | 1 |
| `for: with consume(): pass; peek().view()[lane]`, then `with consume(): pass` | 2 | 2 |
| `for: consume_unread(); peek().view()[lane]`, then `with consume(): pass` | **1** | 2 |
| `peek().view()[lane]; for n: with consume(): pass`, then `with consume(): pass` | 2 | 2 |
| `peek().view()[lane]; for n: with consume(): pass`, then `consume_unread()` | **1** | 2 |

Row 4 is `carried_preview_loop`: from the second trip on, the unfenced pass owns the epoch the
previous trip loaded through its preview. Row 6 is `skipped_adoption_loop`: with `n == 0` the
unfenced pass owns the previewed epoch. Under the trace-order rule tracing raised nothing in
either case. The fence check printed `unverified` for every row under both rules (payload
accesses are unrecorded). The `raw` ring in KDA prefill and recompute does not peek; it
keeps the no-fence fast path.

The [PTX regression](../../test/warpdrive/test_preview_pass_fence.py) uses a real two-stage
**TMA → Threads** producer. It follows control flow from the preview load to the consumer’s
EMPTY arrival, rather than just counting fences. Both the backedge and zero-trip cases failed
before the fix; both and the straight-line control passed under CuTeDSL 4.8.1 and 4.6.2
afterwards. On GB300 the fixed checked and production kernels matched the output oracle on
18/18 cases (including untouched output slots). Nine PTX-matched CUTracer traces had no race
findings, with its race, completion, counter and init checks active. This is evidence for
those paths, not proof of the compiler. No unfenced mutant was launched.

## Real uses read against the model

- **FA4 backward** (`examples/fa4_bwd.py`), `q = Ring(2, Tma, Umma)`: S(t+1) reads Q(t+1)
  through `q.peek()` while Q(t)'s handle is open; the next tile's `q.wait()` owns it. Per
  stage this is `peek` then `handle`. The loads are MMA operand reads and the arrival is a
  `tcgen05.commit`, so `Safe.load` applies only under assumption U below.
- **GDN backward** (`gdn_bprop.py`), `state = Ring(1, Tma, {"mma": Umma, "cg0": Threads})`:
  `state.peek()` is used purely as a blocking wait; the MMA reads the stage by descriptor and
  `state.wait()` owns it later. Those reads are not annotated, so the load list must come
  from an extractor. `gdn_bprop_summary.py` annotates its `q.peek()`/`k.peek()` reads.
- **KDA prefill and recompute**, `raw = Ring(n, Tma, {"cg0": Warps, "cg1": Warps})`: each
  `cg0` instance passes over the other's chunk with `raw.consume_unread()` inside a branch,
  with no preview. `lower_fenced` covers the unfenced pass under either rule. The per-lane fence and warp
  rendezvous of a `Warps` release are [`WarpReturn`](WarpReturn.md)'s, not modelled here.
- **Spans**: no kernel under `attn_gym/` calls `.span(` in this checkout, although
  [the guide](../../docs/warpdrive/channels.md#spans) cites KDA's WY backward. The evidence is
  [`test_warpdrive_spans.py`](../../test/warpdrive/test_warpdrive_spans.py).

## External assumptions

1. **Parity wait.** A poll returns only when the FULL phase bit differs from its operand,
   and its operand is inside the valid phase window (X5 in [`OrderAudit.md`](OrderAudit.md)).
2. **EMPTY count.** Each `arrive` is one arrival, the barrier flips at zero and re-arms with
   the number of bound ends. Lane identity is not authenticated.
3. **Producer.** It obeys `Fanout`'s take, issue, write and publish guards: EMPTY parity before
   reuse, one fill per take, FULL only after the fill completes.
4. **Stage projection.** `g` equals this end's earlier visits to the stage, which is
   [`JoinRing`](Warpdrive/JoinRing.lean)'s `Aligned` for a ring; the order of one end's ops
   across different stages is not represented.
5. **Loads.** The load counts are the executed reads of this stage by this end, including
   reads through a view kept in a local, and nothing else touches the stage.
6. **Memory order.** A FULL observation publishes the fill to the polling lane (X1b). A
   lane's covering `fence.proxy.async` after its generic load and before its arrival orders the
   load before the next fill, given the control path `managedRefill` exhibits (X1a).
   **U:** for an `Umma` end, an MMA issued before the releasing `tcgen05.commit` has finished
   reading its SMEM operand when that arrival counts
   ([hardware assumptions](../../docs/warpdrive/guarantees.md#hardware-assumptions)).

## Not covered

Producer spans beyond `span_eq_handle` (`Fanout`'s producer is one asynchronous fill per
generation, so accumulating writes under a producer span have no machine theorem);
`ROUND_ROBIN` and `EXCLUSIVE` consumers; named channels (which reject `peek` and `span`);
try tokens ([`ProbeToken`](Warpdrive/ProbeToken.lean)); raw `end.state` access; `signal=False`
closes; thread-sync fences; clusters; progress of any enabled step.

## Build

```sh
cd formal/warpdrive
PATH="$PWD/../../agent_space/toolchains/lean-4.19.0-linux_aarch64/bin:$PATH" lake build Warpdrive.HandleUse
```

Lean 4.19.0, standard library only; [Portfolio.lean](Warpdrive/Portfolio.lean) includes it in the default build. Its
theorems use `propext`, `Quot.sound` and `Classical.choice`, with no `sorry` or `native_decide`.
