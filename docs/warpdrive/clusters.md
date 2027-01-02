# Clusters and CTA pairs

[Back to warpdrive](index.md)

Use `CtaPair()` to let two CTAs cooperate on one work item. In the built-in GEMM, both
CTAs load operands and store results; rank 0 issues the group-TWO MMA:

```text
one work item
  rank 0 (leader): load its A/B half -> issue MMA -> epilogue its result half
  rank 1 (peer):   load its A/B half -------------> epilogue its result half
                                      MMA reads/writes both CTAs
```

```python
self.cluster = CtaPair()  # cluster (2, 1, 1), tcgen05 CtaGroup.TWO


@role(warps=5, regs=40, cta="leader")
@cute.jit
def mma(self, params, *, ab: Consumer, acc: Producer, tmem: Tmem):
    ...
    return ab, acc
```

The pair shares **one work item**, not one per CTA. The declaration does not convert
single-CTA atoms or layouts. To write the two-CTA path:

- Double the MMA tile's M dimension.
- Build atoms with `self.cluster.cta_group` and `self.cluster.layout_vmnk()`;
  partition with `self.cluster.rank()`.
- Call `rank()` from converged warp code, never a lane-0 branch.
- Call `begin_roles()` and `run_roles()` from converged CTA/cluster code; use
  `launch_config()` for the declared block and cluster shape.

The [persistent GEMM](https://github.com/meta-pytorch/attention-gym/blob/main/attn_gym/warpdrive/examples/persistent_gemm.py)
and [FA4](https://github.com/meta-pytorch/attention-gym/blob/main/attn_gym/warpdrive/examples/fa4_fwd.py)
implement both single-CTA and pair paths. GEMM also supports [larger clusters](#larger-clusters).

## Which channels cross CTAs?

Placement decides where roles run; channel scope decides which barriers their signals reach.

| Participants and copies | Channel scope |
|---|---|
| Same placement, no multicast | Independent CTA-local channels |
| Mixed placement | Cross-CTA; pair-scoped in a `CtaPair` |
| [Multicast](#multicast) reaches another CTA | Cross-CTA even with the same placement |

With no multicast, all/all gives one local channel per CTA; leader/leader gives
one per pair leader. Pair GEMM's two main channels cross CTAs:

```text
ab:   both CTAs issue TMA -> leader's FULL barrier -> leader issues MMA
      both CTAs reuse A/B <- leader's UMMA release

acc:  leader's UMMA completion -> FULL in both CTAs -> both epilogues read
      leader reuses TMEM      <- both epilogues release
```

For `ab`, use group-TWO copies. The leader arms **twice** the declared per-CTA TMA bytes.
For `acc`, the layer counts both epilogues and derives their masks; do not double the thread
counts yourself. Every UMMA signaler in a `CtaPair` must be leader-only, even on a local channel.

`print(op.describe())` shows the counts, targets, masks and bytes. The
[placement rules](#placement-rules) give the full derivation.

### One-way MMA publications

A [one-way channel](channels.md#one-way-channels) can be CTA-local or publish from a pair
leader to both CTAs with `Umma -> Threads` or `Umma -> Warps`. Each leader's commit signals
only its pair. Keep the derived counts and masks and use a managed commit, not `signal=False`.
The reverse direction still needs EMPTY: a leader's FULL wait does not finish its MMA reads
of the peer's operands.

In [sparse MLA forward](https://github.com/meta-pytorch/attention-gym/blob/main/attn_gym/sparse/gather_attn/impl/warpdrive_mla_fwd.py),
the leader can issue two scores before it needs the first slot back:

```text
leader:    S0 -> S1 ----------------------> wait P0 -> PV0 -> S2 (slot 0)
           |                                   ^
both CTAs: wait S0 -> finish TMEM loads -> publish P0
```

Both softmax groups publish P only after finishing their S loads. The leader already waits
for both groups on `p_ready`, so `s` needs no EMPTY. The last PV consumes the last P before
the next work item. The reader's `commit(releases=s)` checks the load completion, not the
leader's schedule. Cluster liveness stays `unverified`.

Every target CTA must wait for every FULL, including the last one, before teardown. Those
waits observe the asynchronous multicast arrivals; the exit barrier alone cannot drain them.
There is no return arrival and no producer tail, even with `exit_release = False`.

## Work and exit

Local schedules compute the same sequence in every CTA of the cluster. `AtomicPersistent`
and `ClusterLaunchControl` claim on rank 0 and broadcast items to every CTA. CLC cancels
whole clusters.

If the kernel uses TMEM, at least one TMEM-using role must run in all CTAs. The first such
role allocates after cluster synchronization in `run_roles()`. All declared users, including
raw roles, join teardown before free. Pair allocation/free handshakes with the peer, `rank XOR 1`.

A producer automatically tails if a remote UMMA consumer can still read its storage,
including a multicast partner outside its pair. Return the final end state:

- Ring tails drain from the returned stage and phase.
- Slots tails wait only on that end's acquired slots, using their final phase bits.
- Retired acquires are rejected on these channels: they cannot be tailed.

All threads reach the exit cluster barrier after dispatch and TMEM teardown. See the
[exit obligations](guarantees.md#what-a-successful-check-means) for work outside that protocol.

### Relax the exit barrier

By default the exit barrier is a release, because a thread's last remote arrival may still be in
flight. A release costs a GPU-wide memory barrier, which shows in kernels that run for a few tens of
microseconds. Set `exit_release = False` on the kernel class to relax it:

```python
class PairKernel(WarpSpecialized):
    exit_release = False  # the only remote accesses are the channels' own
```

The layer then drains every two-way cross-CTA channel with a tail, so that each CTA waits for the
arrivals sent to it. A single CTA has no exit barrier and ignores the option, so a kernel
that supports both can always set it. [Persistent GEMM](examples.md) does.

Set it when all three hold, and keep the default if you are not sure:

- The kernel's own remote accesses complete before the roles of the CTA they target return. These
  are raw arrivals, asynchronous copies, and loads, stores or atomics through `mapa`. The layer
  does not see them. A kernel whose only cross-CTA traffic is its channels has none.
- No code after `run_roles` relies on the barrier to order memory. For example, a role that stores
  into a peer's shared memory for the peer to read after `run_roles` needs the release.
- Consumers release every filled stage on the cross-CTA channels the layer drains, or the tail
  hangs. `retire()` raises as on other tailed channels. `describe()` marks each channel that has a tail.

## Larger clusters

```python
self.cluster = Cluster(2, 2, pair=True)  # two MMA pairs side by side along N
self.ab = Ring(stages, Tma(stage_bytes, multicast="n"), Umma, buffer={"A": a, "B": b})
```

`Cluster(m, n, pair=...)` groups up to 8 CTAs around one item. With `pair=True`, M must be
even: consecutive CTAs along M form MMA pairs. `CtaPair()` is `Cluster(2, 1, pair=True)`;
`SingleCta()` is `Cluster(1, 1)`.

```text
Cluster(2, 2, pair=True)       N ->
                         pair 0     pair 1
  M / pair member 0      rank 0     rank 2     <- leaders issue MMA
  M / pair member 1      rank 1     rank 3
```

`cta="leader"` selects even ranks (every CTA without pairs). `coords(rank)` returns `(v, mi, ni)`, with the pair member fastest, matching the
CUTLASS `(V, M, N, K)` `layout_vmnk()`. The launch cluster is `(m * n, 1, 1)`, so a work
unit remains consecutive `blockIdx.x` values.

### Multicast

Pairs along N need the same A rows; pairs along M need the same B rows. Multicast splits the
load among CTAs sharing those rows, then delivers each part to its partners.

In the 2x2 pair cluster above, only A is multicast: rank 0 shares with 2, rank 1 with 3.
B is already split across the two CTAs of each pair, and there is only one pair along M.

```python
share_a = self.cluster.multicast("n")  # coord, layout, mask, ctas
tAsA, tAgA = cpasync.tma_partition(tma_a, share_a.coord, share_a.layout, sA, gA)
...
cute.copy(tma_a, tAgA[None, k], s.view("A"), tma_bar_ptr=s.barrier, mcast_mask=share_a.mask)
```

Build the atom with `CopyBulkTensorTileG2SMulticastOp(self.cluster.cta_group)` and pass
`layout_vmnk().shape` to `make_tiled_tma_atom_A`/`_B`. Declare `Tma(bytes, multicast="n")`;
`bytes` remains the per-CTA SMEM bytes per stage, the same as without sharing.

Multicast also changes when storage can be reused. Each CTA's A/B stage waits for both
pair leaders: the next multicast from either pair could overwrite it.

```text
leader 0 finishes reading --+--> EMPTY in ranks 0, 1, 2, 3
leader 2 finishes reading --+
                            each EMPTY waits for both releases
```

Releasing only your own pair can race with the other pair's MMA reads.

Get partitions and masks from `Cluster.multicast` after `begin_roles()`, in converged code;
see [TMA checks](guarantees.md#tma). Persistent GEMM requires power-of-two counts of MMA
tiles along both modes because a 3-way descriptor partition can compile and fault.

### Work items and the scheduler

[Persistent GEMM](https://github.com/meta-pytorch/attention-gym/blob/main/attn_gym/warpdrive/examples/persistent_gemm.py) runs one MMA tile per pair. At `tile_n=224`,
the 2x2 work item is a **256 x 448 cluster tile**. Each pair offsets the item's tile indices
by its position: `m * pairs_m + mi`, `n * pairs_n + ni`. On a ragged edge, entire pairs can
be out of bounds; TMA zero-fills loads and clips stores.

The rank-0 scheduler writes rank 0's CTA-local `work_ring` and broadcasts each item over
`work_cluster` to the three peer CTAs, where `work.relay` republishes into each peer's local
`work_ring` and issues the cluster-scope release back to rank 0. Rank 0's `work_cluster` EMPTY
barrier counts one elected arrival per peer relay (3), while each CTA's `work_ring` EMPTY barrier
counts only its own local consumers. `launch_args()` caps a persistent grid at the estimated
resident cluster capacity ([grid cap](scheduling.md#grid-cap)).

### What the 2x2 GEMM derives

```python
op = PersistentGemm(schedule=ClusterLaunchControl(), cluster=Cluster(2, 2, pair=True), tile_n=224)
compile_persistent_gemm(op)
print(op.describe())
```

Representative excerpt; print your build for current placement, stages and source lines:

```text
PersistentGemm: 8 warps, 256 threads
  cluster  cluster 2 x 2 (M x N), tcgen05 CtaGroup.TWO, leaders = even ranks
  params   PersistentGemmParams

Roles
  warps  role            regs  cta     raw
  0-3    epilogue         160  all
  4      load              40  all
  5      mma               40  leader
  6      work.scheduler    40  rank0
  6      work.relay        40  peers
  7      (padding)         40

Channels
  ab            Ring(6)  load -> mma
                signal    Tma(30720 B) -> Umma
                full      rank 0 1 x6, rank 2 1 x6, tx 61440 B (leader-armed)
                empty     rank 0 2 x6, rank 1 2 x6, rank 2 2 x6, rank 3 2 x6
                scope     cross-CTA, multicast n, release_mask 0b1111, tail
                storage   buffer A, B
                tma       verified CtaGroup.TWO, 30720 B/stage per CTA @ persistent_gemm.py:194,195
  acc           Ring(2)  mma -> epilogue
                signal    Umma -> Threads
                full      rank 0 1 x2, rank 1 1 x2, rank 2 1 x2, rank 3 1 x2
                empty     rank 0 256 x2, rank 2 256 x2
                scope     cross-CTA, commit_mask rank 0 0b0011, rank 2 0b1100, remote_scope cta, tail
  work_ring     Ring(2)  work.scheduler, work.relay -> epilogue, load, mma, work.scheduler
                signal    Threads -> Threads
                full      32 x2
                empty     rank 0 224 x2, rank 1 160 x2, rank 2 192 x2, rank 3 160 x2
                scope     CTA-local
                storage   buffer work_ring
  work_cluster  Ring(2)  work.scheduler -> work.relay
                signal    Tma(16 B) -> Warps
                full      rank 1 1 x2, rank 2 1 x2, rank 3 1 x2, tx 16 B (leader-armed)
                empty     rank 0 3 x2
                scope     cross-CTA, remote_scope cluster, tail
                storage   buffer work_cluster
  ...
```

- `ab`: each leader arms 60 KiB for its pair; every CTA waits for two leaders' releases.
- `acc`: ownership stays inside each pair—rank 0 commits to 0–1, rank 2 to 2–3.
- `work_cluster` / `work_ring`: rank 0's scheduler writes rank 0's CTA-local `work_ring`
  directly and `st.async`s peers 1–3 via `work_cluster`. Each peer's idle scheduler warp
  (`work.relay`) copies the item into that CTA's local `work_ring`, then sends one elected
  cluster-scope release to rank 0 (`empty rank 0 3 x2`), keeping `MEMBAR.ALL.GPU` off the
  epilogue, load, and MMA roles.

## Memory scope

`remote_scope` controls the memory scope of cross-CTA remote arrivals and waits, not which CTA's
memory a load reads. CTA-local channels stay CTA-scoped.

- `"cta"` (default): count only across CTAs. TMA/UMMA handoffs use their own completion mechanisms.
- `"cluster_smem"` (buffered `Threads/Warps -> Umma`): publish the signalling CTA's local shared
  memory to the pair's MMA issuer. In addition to each writer's proxy fence, **both local and
  remote** signallers run `fence.release.sync_restrict::shared::cta.cluster` before `mbarrier.arrive.relaxed.cluster`.
  The FULL waiter runs `fence.acquire.sync_restrict::shared::cluster.cluster` after each
  `mbarrier.try_wait.parity.relaxed.cluster` (PTX ISA 9.5 §§8.8, 9.7.15.4). This does not publish
  global memory or order accesses to a peer's SMEM by the signaller. Even the local acquire
  covers only SMEM. Only `Threads/Warps -> Umma` channels accept this scope.

  EMPTY needs only MMA completion, not a thread's SMEM publication. `tcgen05.commit`
  multicasts a cluster-scope arrive-on to each target CTA's own barrier **after** the tracked
  MMAs complete (PTX 9.5 §9.7.18.12.1). As on other commit-only barriers, each producer waits
  locally at CTA scope. This relies on the [MMA reuse assumption](guarantees.md#hardware-assumptions),
  not on CTA scope ordering generic accesses between CTAs.
- `"cluster"` (multicast `Tma -> Threads/Warps`, `work_cluster`, and buffered thread producers
  with both `Umma` and thread consumers): `.release.cluster` on remote
  arrivals and `.acquire.cluster` on waits. Use this full form for global memory or peer writes.
  Local arrivals retain `.release.cta` to avoid a `MEMBAR.ALL.GPU` on SM100. When both kinds
  contribute to one phase, this relies on hardware preserving a peer release through a later
  local arrival. Unlike the restricted handoff, the mixed scopes do not establish a chain of
  mutually strong RMWs under PTX §§8.7, 8.9.2 (compare §9.7.15.16.19 Example 4).

Prefer `Warps` over `Threads` on cluster-scoped consumer rings so one elected lane per warp
issues the remote arrival.

Each CTA allocates its own copy of every `SmemPlan` buffer at matching offsets. A consumer's
`h.data` and canonical `h.view()` select **its own copy**, even with cluster scope.
A leader-only thread producer cannot fill a bound buffer for consumers in both CTAs.
For explicit DSMEM access, use a storage-free channel and address the peer yourself.
A producer in every CTA can feed a leader-only consumer; two-CTA MMA reads its operands
from both CTAs. [Proxy fences](channels.md#storage-and-fences) still apply.

TMA channels check the CTAs reached by the copies. The broadcast scheduler instead writes each
peer CTA's `work_cluster` relay buffer with `st.async`. The bytes complete its FULL barrier; each
peer's `work.relay` warp copies into its CTA-local `work_ring` and releases rank 0's `work_cluster`
EMPTY barrier with `remote_scope="cluster"`, ordering peer reads before rank 0's next `st.async`
refill while keeping worker roles on a CTA-local ring.

See [alias checks](guarantees.md#aliases) before relying on cluster storage overlaps.

## Placement rules

<details>
<summary>Exact derivation: participants → targets/counts → TMA completion, with PTX basis</summary>

### 1. Find the participants and written storage

Let `C(role)` be the ranks where a role runs:

| Placement | Ranks |
|---|---|
| `all` | Every CTA |
| `leader` | Even ranks with MMA pairs; every rank without pairs |
| `rank0` | Rank 0 only: the broadcast scheduler in a cluster larger than a pair, not declarable |

For producer rank `p`:

- `reach(p)` is `p` plus `Cluster.line(p, mode)` for each multicast mode. With both modes,
  this is a **union of lines**, not a Cartesian product.
- `W(p) = reach(p)`: the CTAs whose SMEM `p`'s copies write.

Same `C` for every participant, with no multicast, means CTA-local: ordinary
per-stage counts, unscaled bytes, self-targets and no producer tail. Masks are 1, except a
UMMA commit to its own CTA uses `1 << rank`.

### 2. Find the synchronization unit and counts

Every slot must have the same set of producer CTAs and the same set of consumer CTAs.
The arrival counts can vary by slot, but all slots share the same signal targets.

For a cross-CTA channel, rank `r`'s unit is:

1. `r` alone if all participants have the same `C` (only copies cross CTAs).
2. `r`'s MMA pair if each participant runs somewhere in every pair.
3. The whole cluster otherwise, when a participant is restricted to rank 0.

A producer targets the consumer CTAs in its unit with FULL signals. On a two-way channel,
a consumer targets the producer CTAs in its unit with EMPTY signals. **User TMA channels use the next subsection
instead.** In a `CtaPair`, mixed placement therefore targets the consumer/producer union.

For each target and stage, count the signaling instances and CTAs:

| Mechanism | Arrival contribution |
|---|---|
| `Threads` | `32 * role.num_warps` per signaling instance and CTA |
| `Warps` | `role.num_warps` per signaling instance and CTA; all lanes participate, one elected arrival per warp |
| `CpAsync` | `32 * role.num_warps`; producers and consumers must run in the same CTAs |
| TMA / UMMA | One per signaling CTA |

Nontarget ranks have placeholder count 1 and no promised waiter. A mask has one bit per
target: one integer if all signalers agree, otherwise a per-rank mapping.

With pairs, UMMA signalers must be pair leaders (`cta="leader"`) using group TWO: each CTA's
operands and accumulator belong to its own leader's MMAs.

### 3. Route TMA completion and reuse

Let `W` be all written CTAs (the union of `W(p)`), and `F` the consumer CTAs.

| Written CTAs and consumers | Where bytes complete | Copy group |
|---|---|---|
| `W` is a subset of `F` | Each destination's own FULL barrier | ONE |
| Otherwise, pairs exist and `F` contains only pair leaders | Each destination's pair leader, which must be in `F` | TWO |
| Any other shape, or a consumer with no completing copy | Rejected | — |

Exactly one CTA arms each FULL barrier: its own CTA. It arms `k * Tma.tx_bytes`
(`k * n` for a stage taken with [`bytes=n`](channels.md#variable-bytes)), where `k` is the number of CTAs completing there
(2 for group TWO, otherwise 1). Each FULL barrier expects **one arrival**.

Consumer `c` releases every producer `p` whose `W(p)` intersects either:

- the destinations completing on `c`'s barrier, or
- `c`'s synchronization unit.

Examples and limits:

- GEMM's all-CTA producers feeding pair leaders: each leader arms `2 * Tma.tx_bytes`.
- Same-placement TMA: each CTA arms its own barrier with unscaled bytes.
- All/all requires group ONE. With pairs, leader/leader accepts either group in the channel
  check; descriptor legality remains yours.
- `Tma.tx_bytes` bounds the bytes landing in **each CTA's SMEM per stage**. A copy delivers
  its box to every CTA in its mask. For [unequal loads](channels.md#variable-bytes) completing on
  one leader, pass half the pair's total to `bytes=`. The declaration derives releases; it does not issue copies.
- The internal scheduler is separate: rank 0 explicitly fills each target's work buffer and
  arms unscaled work-item bytes, not ordinary multicast TMA.

### Why remote arming is safe

These rules use PTX ISA 9.5:

- `cp.async.bulk.tensor` (§9.7.10.28.5.3) with `.shared::cluster` may write any cluster CTA.
  A `.multicast::cluster` `ctaMask` selects destinations, not necessarily the issuer; data
  lands at the same offset in each.
- With `.cta_group::1`, each destination's mbarrier at `mbar`'s offset is signaled. With
  `.cta_group::2`, the signal targets the destination or its peer according to the parity
  of the CTA holding `mbar`. A leader's barrier therefore collects its pair's bytes.
  CUTLASS `SM100_TMA_2SM_LOAD*` clears the barrier address's peer bit for the same effect.
- `mbarrier.arrive.expect_tx.shared::cluster` (§9.7.15.16.16) arms a remote barrier. The
  tx-count spans `±(2^20 - 1)` (§9.7.15.16.3), so copies may complete before the arm. A barrier
  completes only when pending arrivals and tx-count are both zero (§9.7.15.16.8).
- A wait must observe completion before the next epoch's arrival (§9.7.15.16.5.1).
  The producer rearms only after EMPTY reports the consumers' release, which follows their
  FULL wait. This is why a filled stage cannot have no waiter.

At exit, consumers have waited on every stage filled for them: copies and remote arms have
landed before the exit cluster barrier. Thread releases precede those threads' arrival at
that barrier, a release by default; with `exit_release = False` producer tails wait for them.
Remote UMMA releases always need the producer tails.

</details>

## Limits

- Copies may land only in CTAs with a consumer, or whose pair leader has one.
- Multicast needs a producer in each destination to arm there.
- `external=` channels are CTA-local: no multicast, and one placement on the managed
  side. Raw code drives the external side independently in each participating CTA.

See the [safety contract](guarantees.md) for target and analysis limits.
