# The channel certificate: one theorem, instantiated by every compile

**[Grade M](Verified.md), instantiated from each kernel's trace. Review: not reviewed.**
[Statement](Warpdrive/Cert/Spec.lean) · [Checker](Warpdrive/Cert/Check.lean) · [Proof](Warpdrive/Cert/Proof.lean) ·
[Grant rule](Warpdrive/Cert/Grant.lean) · [Controls](Warpdrive/Cert/Controls.lean) ·
[Emitter](../../attn_gym/warpdrive/certify.py) · [Tests](../../test/warpdrive/test_formal_cert.py)

`Warpdrive.Cert.certContract : CertContract View.check` says: if the checker accepts a **view**, one
channel and what its roles do with it, then in every interleaving, for all loop trip counts and all
branch outcomes,

- `RaceFree`: two conflicting accesses to one slot from different leases are ordered. The earlier one
  is also complete: its `tcgen05` waits, proxy fence, bulk-store wait or byte count come first.
- `Leased`: every access and every return names a lease its lane holds, and only a wait can block.

```python
from attn_gym.warpdrive import certify

report = certify.check_kernel(kernel)  # a kernel traced in this process (compile it uncached)
print(report.describe())
report.lean  # the generated module: one `Certified` theorem per proved or conditional channel
```

The emitter turns the trace into one `View` per channel, and Lean evaluates `View.check` in its kernel
(`decide +kernel`, no `native_decide`). Nobody writes Lean for a kernel. Nothing runs at launch, at
compile time or on a cache hit.

## What a verdict means

| Status | Meaning |
| --- | --- |
| `proved` | `Certified` holds for the traced channel, under the premises below. |
| `conditional` | It holds if the roles also do what the verdict names, e.g. `mma runs tcgen05.wait::ld before its signal at gemm.py:162`. The trace cannot show it. |
| `refused` | The checker stopped at the operation named, with its role and source line. Treat it as a bug. |
| `uncovered` | The model does not describe the channel; the verdict says why. |

There is **no verdict for a kernel**. A view holds one channel, so a skipped channel neither weakens nor
strengthens another's theorem. `Report.boundaries` lists accesses that no theorem speaks about: raw
roles, TMEM taken only as raw views, unbound buffers, and aliases handed over by different channels.

## What is modeled

- Any number of open leases per side, returned in any order, with loop-carried leases.
- Joined and rotating sides, spans, `peek`, `retire` and `consume_unread`.
- Clusters: who pays which word, multicast and pair fills, the word that counts each copy's bytes, and
  the scopes `cta`, `cluster` and `cluster_smem`. Generic SMEM order crosses CTAs only through a
  wide enough signal.
- The [fence rules](Warpdrive/FenceRules.lean), the table `fences.py` uses: `smem_async`, `tmem_store`,
  `tmem_load`. Bulk-store commit and wait groups are added here.

## Premises

| Premise | Discharged by |
| --- | --- |
| `Grant`: a wait that passes has observed the close of every lane it awaits. | `grant_of_words` reduces it to `Paid` and `Passed`, two facts about each barrier word. `phase_paid` and `phase_passed` get them from [`phaseContract`](PhaseContract.md); `ring_full_passed` and `ring_empty_passed` get `Passed` from [`ringContract`](RingContract.md). `ring_grant` proves `Grant` for the single-word ring model. **Open:** that a kernel's words are instances of those models, with the arrival counts of [`arrivalContract`](ArrivalContract.md). |
| The view is what the kernel does. | The emitter, **trusted**. Mutation tests exercise it; no proof covers it. |
| Annotations are complete: each role accesses a stage only while it holds the lease, and an annotated access has the declared direction and agent. | The author. Where a role annotates nothing, the emitter assumes every access its mechanism allows. |
| `mmaReuse`: MMA completion orders its SMEM reads before a later generic write. | Hardware assumption, as in [FenceContract.md](FenceContract.md). |
| `tcgen05.wait::st` completes an earlier load of the same lane if a store came between them. | Hardware assumption, the one [`alias.py`](../../attn_gym/warpdrive/alias.py) makes. FA4's score slots need it. |
| All lanes of a warp finish before its elected lane commits. | `Channel` emits that synchronization; not modeled. |

## Not claimed

- Liveness. A dropped return hangs and does not race. The checker still refuses it, because the loop leaks a lease.
- Order **within** one side of one lease. Splitting a stage among lanes is a footprint obligation.
- `tcgen05` `before`/`after_thread_sync` fences, which `ptx_check.check_tcgen05_sync` checks on the PTX.
- Named barriers, exclusive consumers, `external=` sides, overridden counts, and channels whose barrier
  pointer leaves the layer. These are `uncovered`.
- Payload values, bounds and lowering to PTX.

**Issue 1304 shows the limit.** The checker refuses a missing `wait::ld` on every channel that carries TMEM.
But the three handoffs that PR fixed in `gdn_bprop` take TMEM as raw views and signal through raw barriers.
They appear under `Report.boundaries`, so reverting the PR would **not** be refused. Annotating those views
(`tmem.access`) on a managed channel would bring them in.

## Coverage

One configuration per kernel, traced on CPU. `test_shipped_kernels` pins every channel's status.

| Kernel | Channels | Proved | Conditional | Uncovered | Lean (s) |
| --- | ---: | ---: | ---: | ---: | ---: |
| `gemm` | 2 | 1 | 1 | 0 | 0.29 |
| `pgemm_clc_pair` | 5 | 4 | 1 | 0 | 0.43 |
| `fa4_fwd` | 6 | 6 | 0 | 0 | 0.55 |
| `fa4_fwd_clc_pair` | 9 | 8 | 1 | 0 | 0.77 |
| `fa4_bwd` | 11 | 11 | 0 | 0 | 0.76 |
| `fa4_bwd_2cta` | 13 | 12 | 0 | 1 | 0.76 |
| `sparse_mla` | 13 | 10 | 1 | 2 | 0.74 |
| `gdn_bprop` | 16 | 8 | 5 | 3 | 0.92 |
| `gdn_bprop_summary` | 11 | 11 | 0 | 0 | 0.66 |
| `gdn_prefill` | 16 | 5 | 3 | 8 | 0.70 |
| `gdn_recompute` | 6 | 6 | 0 | 0 | 0.38 |
| `gdn_summary` | 6 | 6 | 0 | 0 | 0.47 |
| `gdn_tinv` | 4 | 4 | 0 | 0 | 0.33 |
| `kda_bprop` | 19 | 14 | 2 | 3 | 1.11 |
| `kda_bprop_summary` | 9 | 9 | 0 | 0 | 0.58 |
| `kda_prefill` | 10 | 2 | 5 | 3 | 0.54 |
| `kda_prep_prefill` | 5 | 3 | 2 | 0 | 0.37 |
| `kda_recompute` | 8 | 1 | 3 | 4 | 0.42 |
| `kda_summary` | 7 | 1 | 3 | 3 | 0.39 |
| **Total** | **176** | **122** | **27** | **27** | |

Of the uncovered channels, most hand out a barrier pointer that could be used to wait. The rest have
overridden counts, an `external=` side, or a `peek` whose wait runs on different paths. `kda_prep` needs a
CUDA context to trace and is not in the table.

A wider sweep, not in the tests, ran 129 configurations: every GDN and KDA one in `test_wd_sync.KERNELS`, plus
the other GEMM and FA4 schedules, the decode kernels and the Qwen megakernel. Of 1,341 channels, 712 were proved,
288 conditional, 341 uncovered and none refused.

## Mutations

Every wait, return and fence of every proved or conditional channel is dropped in turn, and an access is
added after every return.

| Mutation | Must refuse | Refused | Redundant, still accepted |
| --- | ---: | ---: | ---: |
| Dropped wait | 566 | 566 (100%) | – |
| Dropped return | 563 | 563 (100%) | – |
| Access after return | 563 | 563 (100%) | – |
| Dropped `fence.proxy.async` | 87 | 87 (100%) | 5 |
| Dropped `tcgen05.wait::st` | 32 | 32 (100%) | 18 |
| Dropped `tcgen05.wait::ld` | 30 | 30 (100%) | 12 |
| Dropped bulk-store commit or wait | 34 | 34 (100%) | 46 |

A redundant fence is one that no signal depends on: a second store's group commit already covers it, or
a later wait does. The test decides which fences are redundant with a separate walk of the operations that
shares no code with the checker, and requires the two to agree on every fence.

[Controls.lean](Warpdrive/Cert/Controls.lean) shows the statement itself can fail. Each mutant there reaches a
race or a stray access from the initial state: `dropped_wait`, `late_access`, `dropped_proxy_fence`,
`dropped_load_wait`, `dropped_store_wait`, `dropped_bulk_wait`, `ownership_hole`, `narrow_scope` (issue 1227),
`wrong_target` and `wrong_word`. `contract_discriminates` refutes the contract for a checker that skips the
fences. `held_twice` reaches a second lap with two leases held and returned out of order.

## Run

```sh
cd formal/warpdrive && PATH=$HOME/.elan/bin:$PATH lake build && cd ../..
PATH=$HOME/.elan/bin:$PATH pytest -n 6 test/warpdrive/test_formal_cert.py
```

`certContract` uses only `propext`, `Classical.choice` and `Quot.sound`; `test_contract_axioms` checks this.

## Review this first

1. `Protects` and `Conflict` in [Spec.lean](Warpdrive/Cert/Spec.lean): are these the races that matter?
2. `_payload` and `_body` in the emitter: a missed access is the way to a false `proved`.
3. `_unmodeled`: anything it lets through must be modeled.
