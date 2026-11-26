# Integration study: warpdrive checks, CUTracer, and the Lean contracts

What the implementation exports today, what a kernel admission would still need, and
which negative controls already discriminate. Everything under "Checked" was run for this
document on the commit and toolchain below. **No kernel was launched and no runtime code was
changed.** A clean diagnostic below is never a safety verdict.

- attention-gym `0e9735e9935d503aaf9f5620a1abdb2bd9ec4bc8` (worktree `research/warpdrive-formal`), aarch64,
  Python 3.13.13, torch `2.16.0.dev20261126+cu134`, `nvidia-cutlass-dsl 4.8.1`, `CUTE_DSL_ARCH=sm_100a`.
- CUTracer fork `~/meta/CUTracer` at `911dba6e902a132fd5092d0c2f7b5ef888db2166` (clean tree), run
  from the checkout with `PYTHONPATH=$PWD/python` (the installed CLI is stale).
- Isolated replay: `quack-kernels==0.6.5` and `einops==0.8.2` are in the worktree `.venv`;
  `flash_attn.cute` is supplied from a separate flash-attention source checkout at `db085f4e`.
  `attn_gym` resolves to this worktree from `/tmp`. The replay reproduced the PTX digest,
  role-event dump and 134 passing tests without importing a sibling virtualenv.

## Kernel and handoffs

[TmaToy](Warpdrive/TmaToy.lean) (the [witness](Witness.md)) is a test fixture with a generic
reader. The first *production* target should be
`FlashAttentionForward()` in [`fa4_fwd.py`](../../attn_gym/warpdrive/examples/fa4_fwd.py), default
constructor, kernel name `warpdrive_fa4_fwd_cta1_kv3_oneshot0_m1`: one CTA and 16 warps.
Its default build declares both an SMEM overlap and a TMEM alias. Its traced plan:

| Storage | Declared | Physical extent (from `describe()`) |
| --- | --- | --- |
| SMEM `K`, `V` | `V` `overlaps=K`, both bound to ring `kv` | 98,304 B, 3 stages of 32,768 B; `V` is the same bytes |
| TMEM `S`, `P` | `P` aliases the upper half of each `S` slot | `S` [0,128), [128,256); `P` [64,128), [192,256); 128 lanes |
| SMEM `O` | bound to `epi` | 65,536 B, 2 stages |

Three handoffs, in increasing distance from what [`Slot.raceFree`](Warpdrive/Protocol.lean) covers:

1. **H-KV: `kv`, `Ring(3, Tma(32768), Umma)`, `load` (warp 14) → `mma` (warp 12).** K and V
   tiles alternate through the same three stages. The fill is a TMA write, the reads are
   `tcgen05.mma` B operands (two per stage, one per Q tile), and EMPTY is a `tcgen05.commit`
   arrival. Abstractly this *is* the TmaToy shape: one fill per producer lease, a read-only
   consumer lease, stage separation by [`StageLayout`](Warpdrive/Storage.lean) with
   stride = width = 32,768. Every concrete endpoint differs: both sides are async-proxy, and
   the read → refill edge rests on warpdrive's stated
   [hardware assumption](../../docs/warpdrive/guarantees.md#hardware-assumptions) that
   `tcgen05` completion orders the MMA's SMEM reads, which PTX states for `wgmma`, not
   `tcgen05` (see [PTX.md](PTX.md)).
2. **H-SP: `s[j]`, `Slots(2, Umma, Threads, release_fence="tmem_store")`,
   `mma` → `softmax[j]` (4 warps) + `correction` (4 warps); EMPTY is a 256-arrival join.** Per
   KV block: QK writes `S_j` (MMA D), commit; softmax `tcgen05.ld`s `S_j`, `tcgen05.st`s
   `P_j` into the aliased columns, `tcgen05.wait::st`, arrives; the next `s.acquire(j)` in `mma`
   is followed by PV reading `P_j` (MMA A) and then QK overwriting `S_j` from the same thread.
3. **H-EPI: `epi[j]`, `Slots(2, Threads, Threads, commit_fence="smem_async")`,
   `correction` → `epilogue`.** Generic `st.shared` of O, `fence.proxy.async`, arrive; the
   epilogue's TMA *store* reads the stage. Write → async read across threads.

H-KV is the right next step after TmaToy; H-SP is where the abstract contract itself
has to grow.

## What each layer exposes for these handoffs

| Layer | Evidence it produces | What it cannot say |
| --- | --- | --- |
| Trace events (`RoleTrace.event`, [`protocol.py`](../../attn_gym/warpdrive/protocol.py)) | Per role instance: `op` (channel, slot, wait/acquire/commit/release, per-end `order`), `open`/`close` (signal, fenced), `access` (storage name, slot, read/write, agent, optional warps/lanes/cols), `raw` acquisitions, bulk commit/wait, named barriers; each with Python site, enclosing loop/if regions and open handles | Annotations emit no IR and are not checked against the instructions. A missing annotation is silence |
| Alias diagnostic ([`alias.py`](../../attn_gym/warpdrive/alias.py)) | Conflicting annotated pairs of *declared* overlaps, ordered by a same-channel handoff or a happens-before graph (loops unrolled twice; two items if persistent) | "never proves safety" (its own header); single CTA; role = one SMEM thread set |
| Fence check ([`fences.py`](../../attn_gym/warpdrive/fences.py)) | Explicit fence overrides against accesses recorded while a handle was open | TMEM completion fences are `visible=False`: absence is `unverified` |
| Liveness ([`liveness.py`](../../attn_gym/warpdrive/liveness.py)) | Balanced acyclic straight-line protocol, bounded loop repetition | Unequal per-side loop counts, branches, raw state |
| `ptx_check` ([`ptx_check.py`](../../attn_gym/warpdrive/ptx_check.py)) | Path-sensitive may-analysis of the compiled PTX: thread-sync fences, teardown drain, bulk-copy proxy/exit | In-loop TMEM completion, buffer identity, cross-thread stores, epochs |
| `cutracer lint` | Per-thread PTX rules (TMEM completion before release, proxy fences, bulk-store completion) | Candidates/gaps only; no consumer or buffer identification |
| `cutracer races` | Happens-before over one complete GPU capture, PTX matched to the traced cubin | One execution; adds ordering on ambiguity (precision-first), so clean ≠ certificate |

## Checked

### 1. Trace-time verdicts on the unmodified kernel

Fresh uncached compile (`compile_fa4_fwd.__wrapped__(op)` inside `ptx_check.capture_ptx`); no
warnings. `op.checks()`:

| Check | Verdict | Stated reason |
| --- | --- | --- |
| TMA `q`, `kv` | `verified` | recognized copies only |
| Alias `P ~ S` | `no hazard found` among 24 conflicting annotated pairs | |
| Alias `V ~ K` | `no hazard found` among 20 conflicting annotated pairs | |
| Fence `s` `release_fence` | **`unverified`** | no recorded access by `correction` while holding `s`; `tmem_load` for softmax's `S` read before the producer's MMA write is invisible to the trace |
| Fence `p_last` `commit_fence` | `unverified` | no recorded access (channel unused without `split_p`) |
| Fence `epi` `commit_fence` | `covered` | |
| Liveness | **`unverified`** | loop counts on `stats` do not line up (epoch 2 at `fa4_fwd.py:495`) |

So on the chosen kernel the layer's own strongest statements are "no hazard found among
annotated pairs" for both aliases and `unverified` for the H-SP fence and for liveness. The
alias and fence checks disagree on the same event, softmax's `tcgen05.ld` of `S_j` before QK
overwrites it: the alias model credits the later same-warp `tcgen05.st` plus `tmem_store`
(`ld → st` is pipelined), the fence check does not. A certificate needs one rule here, with
its premise (every loading lane stores afterwards on every path) checked.

### 2. The event stream is real, deterministic, and not exported

Dumping `op._ws_role_events` gave 6 role instances and 231 events (`softmax[j]` 30 each,
`correction` 44, `mma` 77, `epilogue` 14, `load` 36). For H-SP the `softmax[0]` loop body is exactly
`s[0] wait → access S[0] read threads → access P[0] write threads cols [0,64) → s[0] release`,
and `mma` shows `s[0] acquire → access P[0] read umma → access S[0] write umma → s[0] commit`.
Two compiles produced byte-identical PTX (SHA-256
`1ff4a58bc212196e41c94e0d43ba97699ee484860240aa221adafc15d21abd38`, 232,171 bytes, 5,894 lines,
`.version 9.4`, `.target sm_100a`, NVVM 23.0.0, CUDA tools 13.4 V13.4.59) and an identical
event dump.

### 3. Production PTX for H-SP and H-EPI

- H-SP release (softmax[0], PTX lines 821–850): `tcgen05.st … x16` ×N, `tcgen05.wait::st` (849),
  `tcgen05.fence::before_thread_sync`, `mbarrier.arrive.shared.b64 … [%r1+96]`.
- The module has 4 `tcgen05.wait::ld`, all immediately before a teardown `barrier.sync 2, 416`.
  **No in-loop `wait::ld` exists**: the alias model relies on the pipelined store and its
  `wait::st` for softmax’s `S` load. The instruction pattern is present, but the artifact
  does not establish its ordering semantics.
- H-EPI commit (correction, 4223–4230): two `st.shared.v4.b32`, `fence.proxy.async.shared::cta`,
  `before_thread_sync`, arrive (`epi`); then `tcgen05.wait::st`, `before_thread_sync`, arrive
  (the `s` release after `rescale_o`).
- `check_tcgen05_sync(ptx, teardown_barrier=TMEM_TEARDOWN_BARRIER_ID)` and `check_bulk_copies(ptx)`:
  no findings.
- `cutracer lint --min-severity gap` on the same file: **906 findings on the unmodified
  kernel** (544 `generic-async-same-thread`, 64 `generic-read-async-reuse`, 2
  `bulk-store-source-release` candidates; 296 `tmem-ld-release-regdep` gaps). These were not
  triaged. Lint has no clean baseline for this kernel; only deltas discriminate.

### 4. Negative controls

Source mutants (existing tests, compile-only; `test_ordered_overlap_runs_correctly` deselected
because it launches):
`pytest -n 6 test/warpdrive/test_warpdrive_alias.py test/warpdrive/test_warpdrive_alias_models.py test/warpdrive/test_warpdrive_fences.py -k 'not runs_correctly'`
→ 134 passed. Those on this kernel:

| Control | Expected and observed |
| --- | --- |
| `QkBeforePv`: QK (writes `S_j`) issued before the PV that reads `P_j` | `P ~ S` `potential hazard`, rule `pipelined` (MMA D write → A read is not pipelined); `V ~ K` unchanged; `strict` raises |
| Same mutant with annotations removed, or `alias_check="off"` | **No finding.** The unsafe order passes silently |
| `RawSoftmaxRead`: unannotated acquisition of `S` | `unverified`, names the role and site |
| `PersistentOverlapOQ(ordered=False)`: O over Q without the epilogue → load edge | `O ~ Q` `potential hazard`: no channel path between work item 0's O store and item 1's Q load |
| `cluster=CtaPair()` | `unverified` (clusters not modeled), not "no hazard" |

PTX text mutants of the captured production PTX (one line deleted each; static checkers only,
nothing assembled or run):

| Mutant (deleted line) | `ptx_check` | `cutracer lint` delta vs. baseline |
| --- | --- | --- |
| M1: in-loop `tcgen05.wait::st` before softmax[0]'s `s` release (849) | **none** (documented: in-loop completion is not its job) | +12 `tmem-st-release` candidates, each naming the store and the arrive |
| M2: `before_thread_sync` at that release (850) | `before` ×1 | none |
| M3: teardown `wait::st` of softmax[0] (1726) | none | none |
| M4: teardown `wait::ld` of softmax[0] (1725) | `drain` ×1 | +296 `tmem-ld-release-regdep` gaps |
| M5: `fence.proxy.async` before correction's `epi` commit (4225) | **none** (cross-thread store → TMA read is outside `check_bulk_copies`) | +24 `generic-read-async-reuse` candidates (the reuse rule, not a write → async-read rule) |
| M6: first `after_thread_sync` (389) | `after` ×4 | none |

M3 is an equivalent mutant as far as these rules go: an in-loop `wait::st` already follows the
role's last store on every path, and the path-sensitive drain check correctly stays quiet.
M1 and M5 delete the expected H-SP and H-EPI protections. Each changes findings in only
one of these two static tools, and for M5 only as a count change under a neighbouring rule. No tool here
reports M1 or M5 as an *established* missing order.

### 5. CUTracer checker self-tests

`python -m unittest discover -s tests -p 'test_check*.py'` → 318 passed; `test_lint*.py` → 43
passed (CPU fixtures of the checker's inference, not hardware conformance).

### Not checked

- No `cutracer races-run` capture of this kernel, so nothing dynamic: no observed addresses,
  phases, successful waits, completion, or TMEM footprint decode for this binary.
- No `checked=True` build, no numerical run, no assembled mutant, no cluster variant.
- Lint's 906 baseline findings and its rule semantics were not audited; neither was the
  correspondence between the `fa4_fwd.py` annotations and the instructions they describe.

## Gaps between the export and [`Realizes`](Warpdrive/Refinement.lean)

Ordered by how early they block an admission of H-KV, then H-SP.

1. **No effect export.** `_ws_role_events` is not in `_TRACE_RESULTS`
   ([`kernel.py`](../../attn_gym/warpdrive/kernel.py)), so `jit_cache` persists verdicts but not
   the events they came from; a cached kernel has no effect log at all. Events hold live
   objects (channel instances, `lanes=`/`cols=` callables such as the lambdas in `fa4_bwd.py`) and
   have no schema. The dump above needed private attributes and a forced uncached compile.
2. **Coverage is by annotation.** `covered` in `Realizes` needs every concrete effect to
   map to a plan effect. Here `access` events are author statements; `tmem.ptr`/`tmem.base`
   record only a `raw` acquisition (`mma` has 9), and `correction`'s ld/st of `O_j` inside its
   `s` lease is not recorded because `O` has no declared alias. The unannotated `QkBeforePv`
   control shows the consequence. An exporter must emit *unknown* for a role that acquires
   storage without accounting for it, and the accounting must be cross-checked against the
   PTX (operand kinds and counts per role at least).
3. **No join key between event and instruction.** The production PTX has no `.loc` lines;
   an event's `site` is `fa4_fwd.py:534`, the instruction is PTX line 850. Matching them above
   was by hand (role dispatch, barrier offset `[%r1+96]`). CUTracer pairs PTX with the cubin
   byte-for-byte but knows no roles, channels or declared storage. The missing artifact is a
   per-channel barrier-offset and per-buffer SMEM/TMEM offset table emitted with the trace
   record (`_barrier_plan()`, `ResolvedBuffer.stage_span` and `TmemPlan.col` already hold it).
4. **Footprints are names, not cells.** `Memory.touches` needs physical cells. SMEM accesses
   carry a buffer name and, for a ring, `slot=None` (the stage is `h.index` at run time);
   bytes within a stage and the swizzle are not modeled, and `stage_span` is `None` when the
   layout is not static. TMEM accesses carry region, slot and optional per-warp lanes/cols
   relative to the region; `P`'s bf16-pairs-per-column view (`tmem.cols("P", j) * 2`) is in
   the kernel body, not the plan. [`StageLayout`](Warpdrive/Storage.lean) can state the K/V
   stage and S/P column intervals; nothing yet proves the accesses stay inside them
   (a `checked=True` build bounds only executed tensor indices).
5. **Generations are a loop template.** `Handoffs.epoch` is a natural number per effect for any
   lease count. The trace has one pass over each loop with a per-end `order` counter and
   region nesting; trip counts (`n_blocks`) are runtime. The alias graph unrolls twice, the
   liveness check assumes equal trip counts and returns `unverified` on this kernel. An
   admission needs the per-channel count argument as an explicit obligation (prologue, body,
   epilogue ops per side and the shared trip expression), not an unrolling depth.
6. **Async effects have issue sites only.** `Handoffs.starts`/`ends` are about the effect's
   point. The trace places a TMA fill where the role reads `handle.barrier`, an MMA where the
   annotation sits, and treats `tcgen05.commit` as the signal. Completion is a rule about
   the lowering ([PTX.md](PTX.md)), supplied once per mechanism pair: `Tma → Umma` for H-KV,
   `Umma → Threads` with `tmem_store` for H-SP, `Threads → Threads` with `smem_async` and
   a TMA store for H-EPI.
7. **The original read-only/exclusive `Lease` is too strong for H-SP.** It allows a read-only lease or at most one effect
   per cell. In one consumer lease softmax loads `S_j` columns [64,128) and stores `P_j` to
   the same cells; in one producer lease `mma` reads `P_j` (PV) and then overwrites it (QK).
   Both are safe only by an *intra-lease* order: same-thread issue order plus the PTX
   pipelining table (`ld → st`, MMA A read → MMA D write). The [general handoff theorem](Warpdrive/Protocol.lean) now accepts an intra-lease
   conflict proof. [TmemLease](Warpdrive/TmemLease.lean) supplies it for the two supported
   operand pairs; the D-write → A-read direction of `QkBeforePv` has no certificate.
   Mapping every actual instruction into these abstract occurrences remains open.
8. **A role is not a participant.** `s[j]`'s EMPTY joins 256 arrivals from two roles and
   eight warps; one cell of `S_j` is loaded by one lane (`me.tmem_row`). The alias model
   treats a role's SMEM accesses as one thread set and TMEM lanes as `32 * (warp % 4)` by
   default. The exported effect needs lane granularity, and the count check ("every bound
   thread arrived") is a separate obligation from "the thread that touched this cell
   completed before *its* arrival".
9. **Tool verdict directions differ.** warpdrive's diagnostics and CUTracer `races` both add
   ordering or go quiet on ambiguity; lint over-reports. None is a conservative
   over-approximation of races, so none can discharge `Realizes.sound`. They are refuters
   and coverage reporters for an assumed correspondence.

## Route from the model to a production certificate

1. **Export, read-only.** A function next to `describe()` that serializes, for a traced
   instance: roles (warps, raw), channels (mechanisms, counts, fences, barrier offsets),
   storage (SMEM root/offset/stage stride/width, TMEM column intervals, alias parents), and
   the event list with stable ids. Unknown values are explicit. Acceptance: the H-KV and
   H-SP sequences in "Checked" §2 appear in it, and the same file is produced on a cache hit.
2. **Admit H-KV abstractly.** Instantiate `Slot` per stage from the export (one fill per
   producer lease, read-only consumer lease), `StageLayout` ⟨0, 32768, 32768⟩ for the three
   stages, `K`/`V` as two names for one root. Negative control: a layout with width > stride
   and a consumer that reads after `release`.
3. **Refine real H-SP effects** into the ordered intra-lease contract, using
   `QkBeforePv` and PTX mutant M1 as the two controls that must fail (wrong pipelining order;
   missing store completion before the release).
4. **One dynamic conformance run** (needs a GPU, request-only): `cutracer races-run` on the
   default kernel with `n_blocks ≥ 4` so `kv` wraps, plus `races-coverage`; compare observed
   barrier addresses and TMEM/SMEM footprints with the exported table. A mismatch refutes the
   export; a match is one execution.

## Reproduce

From the repository root; outputs go to the ignored `agent_space/`. `DEPS` is a directory
exposing only `flash_attn/cute` from the pinned flash-attention source checkout (the
aarch64 `[tests]` extra skips flash-attn). Install quack and einops in the worktree environment.

```sh
export CUTE_DSL_ARCH=sm_100a WARPDRIVE_CACHE_DIR=$PWD/agent_space/cache
export PYTHONPATH="${DEPS:?point DEPS at the directory exposing flash_attn/cute}"
.venv/bin/python - <<'EOF'
from attn_gym.warpdrive import ptx_check
from attn_gym.warpdrive.named import TMEM_TEARDOWN_BARRIER_ID
from attn_gym.warpdrive.examples.fa4_fwd import FlashAttentionForward, compile_fa4_fwd
op = FlashAttentionForward()
with ptx_check.capture_ptx("agent_space/fa4_ptx") as d:
    compile_fa4_fwd.__wrapped__(op)          # traced, uncached, never called
print(op.describe()); print(op.checks())
for role in op._ws_role_events:              # private: the gap in item 1
    print(role.name, role.warps, [(e.kind, e.site) for e in role.events][:8])
ptx = ptx_check.read_ptx(next(d.glob("*.ptx")))
print(ptx_check.check_tcgen05_sync(ptx, teardown_barrier=TMEM_TEARDOWN_BARRIER_ID))
print(ptx_check.check_bulk_copies(ptx))
EOF
(cd ~/meta/CUTracer/python && PYTHONPATH=$PWD ~/.venvs/cutracer-cli/bin/python -m cutracer \
  lint --json --min-severity gap --fail-on never "$OLDPWD"/agent_space/fa4_ptx/0.sm_100a.ptx)
```

PTX mutants: delete the one-based line given in the table from that file and rerun the three
static checks. The line numbers are valid only for the SHA-256 above.
