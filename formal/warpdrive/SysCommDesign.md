# SysRing: one directed tile stream over symmetric memory (proposal)

**Keep the NVLink handoff separate from local staging.** Add a `SysRing` declaration with
one producer and one consumer per directed (rank pair, persistent CTA lane, channel). Its
scope is always system; don't extend `Channel.remote_scope`, which selects cross-CTA
mbarrier lowering. Reuse the handle lifecycle, not the barrier arena. Unlike
[CopyEngineChannel](../../attn_gym/distributed/copy_engine.py), this runs on SMs inside
each rank's persistent kernel, not on a CUDA copy stream.

```python
link = SysRing(depth=2, transport="bulk", storage=peer_slots, signals=pad)
# Sender comm role: src is a held local Ring stage filled by compute.
tx = link.producer.acquire()        # FREE; returns slot + epoch
link.producer.commit(tx, src)       # put, observe completion, READY; now return src
# Receiver comm role: dst is a reserved local Ring stage.
rx = link.consumer.wait()           # READY
link.consumer.release(rx, dst)      # get into dst, observe completion, FREE
# Publish dst to the local Ring; MMA/compute can still be using its previous stage.
```

Bind payload storage on the receiver for a remote put/local get, or the sender for a
local store/remote get. Start with one stable issuer per end; a full drain blocks that
issuer, **not** the other warps. For concurrent outstanding puts use independent issuers
per slot, dispatch in cursor order and retire in order. Never have one lane wait on
another's bulk group. Keep the local `Ring`'s joins, proxy fences and stage lifetime checks.

## Signal pad and progress

Rendezvous once, pin mappings and reserve **private**, aligned `u64` READY (receiver-local)
and FREE (sender-local) per slot. Check pad capacity or allocate a separate symmetric
control buffer; don't alias PyTorch `put_signal`/`wait_signal` words. Require peer access,
system-atomic signal loads/stores, one synchronization domain or system-scope bridging,
and a common PTX program/address interpretation. **Gate on alias safety**: rendezvous
alone doesn't prove identical virtual addresses. Require non-aliased accesses for this
profile; distinct aliases need separate validation of alias fencing *and* signal observation
(§§8.2.2, 8.6–8.7, 8.9.5). An async fence is not an alias fence.

Zero both pads before launch, synchronized across ranks. Item `k` uses `i=k%d`, `g=k//d`:
acquire FREE[i] == g (skip first use), commit READY[i] = g+1, wait READY[i] == g+1,
release FREE[i] = g+1 **after the last read**. Both polls local; two remote stores per item.
Compared to reusable bits this costs wider words but no clear/RMW or ambiguous old success.
The two-way credit limits skew to one per slot. Forbid counter overflow; across graph
replays continue epochs or reset collectively after quiescence, never independently.

**V4 is a launch obligation.** Size each persistent grid to simultaneous residency on
its own GPU (actual registers, SMEM, clusters and competing work); require concurrent
peer launch/progress and an acyclic wait plan. Occupancy alone isn't a guarantee: a
resident CTA can spin on an unscheduled peer CTA, or both peers can wait for READY first.
Use guaranteed resident launches or fall back to stream transfers. Bound polling from
wait entry (e.g. `%globaltimer`, `ATTN_GYM_SYMM_TIMEOUT_MS`, 0 disables); record rank,
peer, channel, slot, side, expected/seen and `trap;` on expiry. Abort the group; never
manufacture credit. Keep an external watchdog for stalled kernels or drains.

## Lowering — [PTX ISA 9.5](SpecVersions.md)

| Site | Required sequence, in issuer order |
| --- | --- |
| Release S = READY or FREE | `st.release.sys.global.u64 [S], v;` or `fence.acq_rel.sys; st.relaxed.sys.global.u64 [S], v;` |
| Acquire S | Loop `ld.acquire.sys.global.u64 v, [S];` until equal, or loop `ld.relaxed.sys.global.u64 v, [S];` then `fence.acq_rel.sys;` **on success** |
| Generic | FREE acquire → `st.global.u32` per word → READY release; READY acquire → `ld.global.u32` per word → FREE release. If striped, fan out acquire and join all lanes before release. |
| Bulk put | FREE acquire (end of acquire pattern) → `fence.proxy.async.global;` → `cp.async.bulk.global.shared::cta.bulk_group [slot], [src], bytes; cp.async.bulk.commit_group; cp.async.bulk.wait_group 0;` → READY release |
| Bulk get | READY acquire (end of acquire pattern) → `fence.proxy.async.global;` → `mbarrier.arrive.expect_tx.release.cta.shared::cta.b64 state, [bar], bytes; cp.async.bulk.shared::cta.global.mbarrier::complete_tx::bytes [dst], [slot], bytes, [bar];` → loop `mbarrier.try_wait.acquire.cta.shared::cta.b64 done, [bar], state;` until true → FREE release |

- §§9.7.10.8, .11 and 9.7.15.4 give the signal forms. §§8.5, 8.7–8.9 require mutually
  inclusive scopes on **both** the observed strong pair and pattern endpoints. Base
  causality is cumulative; a narrower poll isn't repaired by a system fence.
- §§9.7.10.28.1–.2, .4.1, .6.1–.6.2 and 9.7.15.16.16/.19: aligned, in-bounds 16-byte
  multiples; initialized local one-arrival barrier with correct phase and byte debt.
  Fence generic SMEM accesses in their own lanes (`fence.proxy.async.shared::cta;`)
  before handing off to async. Full wait includes destination visibility **to the issuer**;
  completion supplies an **implicit** generic–async fence, not a second explicit fence
  before READY. Neither `.read` nor `.sync_restrict::proxy::async` suffices. The local
  complete-tx release isn't system synchronization. Cross-GPU composition of observed
  effects, system signaling and the subsequent explicit proxy fence is a
  [model assumption](SysCommContract.md), not a derivation from §8.9.5 alone.
- **Virtual-address aliasing (PyTorch `symm_mem`):** `map_block` (`CUDASymmetricMemoryUtils.cpp:346`)
  reserves each peer mapping with no address hint, so two ranks access the same physical cell
  through different virtual addresses. Under PTX 9.5 §§8.6–8.7, aliased generic/signal accesses
  are not morally strong and §8.9.5 clause 1 does not order the payload; use
  `fence.proxy.alias.release.sys` / `fence.proxy.alias.acquire.sys` (PTX 9.4+, §9.7.15.4, §8.6.1)
  around aliased cross-GPU handoffs, or prove identical virtual addresses.
- **Ownership, first use, and CUDA graphs:** async-groups are per-thread, so the same elected
  lane must issue, commit, wait, and release. Treat first use as epoch 0 after a collective reset
  (no unmodeled skip exemptions). For CUDA-graph replay, store the running epoch cursor in device
  state or reset the signal pad collectively between replays rather than capturing a scalar kernel
  argument.

## Proposed `ptx_check.check_sys_comm(ptx, sites)`

Bind signal and payload sites to channel/slot families and roles from lowering metadata;
reject ambiguous binding. Use `_parse`, `_threads` and per-issuer CFG may-analysis,
including predicates and backedges. Report a `Finding` at the sink with offending origin:

- `sys-scope`: allow only the table's exact signal widths/opcodes; reject default,
  volatile, `.cta`, `.cluster` or `.gpu`. `sys-pattern`: a relaxed store needs the system
  fence **after** last payload/completion; a successful relaxed poll needs it **before**
  first dependent access. A failed poll or fence from another iteration cannot count.
- `sys-drain`: track issued → grouped → fully waited. Reject READY/exit with any debt;
  only same-issuer commit then unmodified `wait_group 0` clears it. Require matching
  load phase/bytes and a successful acquire `try_wait` **after** the current iteration's bulk-load issue before FREE. Existing `exit` accepts
  `.read` for SMEM reuse; don't reuse its clearance for publication.
- `sys-proxy`: require global or unqualified async fence **after the end of the acquire pattern** (after `fence.acq_rel.sys` on a relaxed poll) and before bulk issue on both directions; SMEM-only doesn't count. Keep
  existing SMEM `proxy` checks. No explicit post-drain global fence required. This is a
  conservative template check, not proof of peer mapping, reads-from, or scheduling.
