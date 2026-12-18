# Safety contract

[Write a kernel](writing-kernels.md) · [API guides](index.md#more-examples-and-details)

warpdrive manages synchronization for declared roles and channels. You supply the math and
memory accesses. **A kernel that compiles can still race or deadlock.** Every check result
also depends on the [assumptions](#assumptions) no check verifies. See
[channels](channels.md#stages-and-phases) for the vocabulary used here.

The supported targets are Blackwell SM100/SM103 with CuTeDSL 4.6.2 through 4.8 and Rubin SM107
with CuTeDSL 4.8, using one CTA, a CTA pair or a cluster of at most eight CTAs. Example wrappers have their own input contracts.

## What a successful check means

What the layer supplies, checks and leaves to you:

1. **Declarations and launch.** The layer assigns warps, redistributes declared register
    budgets, allocates barriers and storage, initializes barriers and dispatches roles.
    Collection rejects invalid bindings, overlapping roles, incompatible mechanisms and
    register budgets that exceed the launch's starting pool. Mechanisms are `Tma`, `Umma`,
    `Threads` and `Warps`; non-bulk `cp.async` needs raw synchronization. Use `launch_config(bound)` for
    the declared block/cluster shape and work-index bounds. You must enter `begin_roles()`
    and `run_roles()` convergently, initialize `Barriers(counts=None)` before dispatch, and
    respect CUDA resource limits. User indices, pointer arithmetic, layouts, numerical results
    and arbitrary async work at exit are not validated, except TMEM: every TMEM user completes
    its `tcgen05.ld`/`st` at role exit ([teardown](#thread-sync)). A
    [checked build](dropping-down.md#checked-builds) (`checked=True`) does compare each tensor
    index with its extent, and rejects a `cute.domain_offset` by a negative constant.

2. <a id="lifetimes"></a>**Ends and lifetimes.** Return every managed end, work cursor and
    turnstile seat. Helpers return updated state; callers reassign it. The lineage check
    rejects stale ends/cursors and an end advanced in a loop or branch that did not carry it
    in, including an in-place helper call whose result was discarded. It does not establish
    freshness of reconstructed snapshots, raw state or turnstile seats.

    Close each handle once in its opening region; a [span](channels.md#spans) may close in
    its counted loop's last iteration. The next wait in trace order adopts a preview, even
    across regions. No handle, span or preview may remain live at role exit. Tokens are bound
    to their end, slot, epoch and region; loop carries are checked at entry and back-edge.
    `token=` accepts only a `Token`, not a Boolean.
    These checks do not prove runtime preview matching or catch every access before a span's
    wait or after a handle closes. Stop using storage when you hand it back.

3. <a id="participation"></a>**Participation and reuse.** Managed channels track stages and
    phases, derive arrival counts, and publish/reuse stages through the declared mechanisms.
    `Threads` counts all bound threads; `Warps` synchronizes every participating lane before
    one elected arrival per warp. Predicate data accesses, not handoffs. Counts do not elect
    lanes or establish that the intended threads arrived.

    The local held-stage check rejects a wait at least one ring lap beyond a handle the same
    end still holds (one epoch for a `Slots` slot), using statically known advances in enclosing
    regions. It does not count later loop trips and permits TMA commits, raw signals and
    external sides that could complete earlier. Static exclusive/round-robin ownership checks
    require one owner per published epoch in the rotating or exclusive group, every joining
    end to participate, and compatible per-item advancement. Dynamic skips,
    raw state and unmatched sequences remain unverified. After skipping past a stage's previous
    use, an exclusive consumer may need a [rendezvous](channels.md#static-ownership-check):
    ownership alone does not make its phase wait exact.

4. <a id="liveness"></a>**Liveness.** `verified` means every role's managed channel ops form
    a balanced, acyclic, straight-line protocol in one CTA. Compile-time loops are already
    expanded. The check matches channel, slot, epoch and all bound participants; it includes
    ring reuse, acquired-slot tails and named-channel rendezvous on both sides. A
    `tcgen05.commit` completes on its own once issued, so the commit or release that issues it
    stands for the signal. A named barrier that exactly one role syncs on, outside any branch,
    with that role's thread count and no native use of its ID, waits on no other role and is
    ignored.

    Two things are taken on trust, and with either the verdict is `no deadlock found` (not a
    proof) or `possible deadlock` (a warning that names the ops, never a raise):

    - **TMA.** A copy completes on its own once issued, but the trace does not show where it
      is issued. The fill is placed where the producer reads `handle.barrier`, which is where
      the copy is written in practice. Every committed stage must have that read, and the
      channel's [TMA check](#tma) must be `verified`.
    - **Runtime loops.** Every loop body is repeated once, twice and one more time than the
      deepest looped channel has stages. No loop bound is read, so a channel's producers
      and consumers are assumed to loop the same number of times, and a cycle may need trips
      that never run. Counts that do not line up under that assumption (one side loops `n`
      times, the other `n - 1` plus one op outside) are `unverified`.

    Runtime branches, raw roles/state/barrier pointers/signals, external sides, overrides,
    skips, spans, retire, unknown epoch correspondence, scheduler channels and cross-CTA
    placement are `unverified`. So are named barriers shared between roles, turnstiles,
    `unchecked("liveness")`, node/edge limits and analysis failures. The report names the
    reason and, for unsupported ops, the role and site.

    Cycles, starved waits or imbalances in a straight-line protocol without TMA are `error`.
    `liveness_check="strict"` (default) raises with sites and an override; `"warn"` warns and
    `"off"` skips this independent check. User work and readiness waits must terminate.

5. <a id="named-barriers"></a>**Named barriers.** Declarations check counts and the shared ID
    budget. Recorded calls check available participating threads per CTA;
    `alias.named_barrier` also checks static IDs for collisions. Native calls are invisible:
    reading `.id` can make missing participation unverified, but cannot justify a count above
    the available threads. Raw IDs must avoid 0, 1, 2 and all allocated IDs.

    A named barrier shared between roles leaves liveness unverified. Supply an acknowledgement for a
    reusable arrive/sync protocol. The alias model credits an intervening sync covering exactly
    the calling role only if its enclosing regions also enclose at least one access. A sync
    inside a branch or possibly zero-trip loop enclosing neither access supplies no ordering
    in the model; an arrive alone supplies none.

6. <a id="tma"></a>**TMA.** The layer arms declared transaction bytes. The check follows
    channel barrier pointers to recognized
    tensor/bulk copies. Wrong CTA groups, undeclared multicast and complete byte-count
    mismatches raise. Tensor copies count in the handle's region or its `elect_one()` block;
    bulk copies require that block for single-issuer accounting. If known whole-warp bulk
    copies together exceed the bytes armed for one acquire, the check raises even if other
    copies are unverified. It counts constant-trip loops inside the stage, not iterations
    of the loop that acquires it. Empty loops contribute nothing; unknown per-stage trip
    counts and lane-dependent control flow do not establish an over-issue.
    Unknown atoms, masks, pointers or incomplete totals leave uses unverified. `verified` covers recognized uses only; some
    barriers may be opted out. `no copies` is not validation.

    You supply valid descriptors, partitions, disjoint writes and legal bulk transfer sizes.
    `attn_gym.warpdrive.primitives.ragged_tma` builds descriptors that clip at the ends of
    packed segments ([ragged TMA](dropping-down.md#ragged-tma-clip-at-segment-ends)).
    A separate context check inspects direct fields for MMA CTA span and unsupported
    group-TWO/multicast G2S atoms; it neither walks nested objects nor obeys `unchecked("tma")`.
    See [TMA checks](tracing.md#tma-checks) for pointer/atom spellings.

    TMA stores are yours: fence the shared-memory writes they read and wait for them before the
    role returns. `ptx_check.check_bulk_copies` checks both on a compiled kernel's PTX
    ([dropping down](dropping-down.md#hand-written-tma-stores)); nothing runs it at compile
    time.

7. <a id="fences"></a>**Fences.** Managed signals emit the declared fences, except the release
    of `consume_unread()` on a ring (or fixed slot) this end never peeks at. Otherwise the
    pass keeps its release fences, including across loop trips and skipped branches
    ([storage and fences](channels.md#storage-and-fences)). Defaults order
    generic SMEM reads before a TMA refill and generic SMEM writes before an UMMA read;
    [explicit values replace defaults](channels.md#storage-and-fences). The fence check compares
    explicit overrides against annotated accesses while handles were open, including a ring
    refilling itself. TMA fills and UMMA reads imply accesses to bound SMEM.

    `covered` means no missing or uncertain requirement for the accesses examined, not all
    accesses. Missing annotations (including plain `h.data` uses), raw roles/signals,
    external peers and uncertain conditional or cross-channel ordering can be `unverified`.
    A required `tmem_store` or `tmem_load` fence absent from the trace is `unverified`, not
    `missing fence`: manual `tcgen05.wait` calls are invisible. Recorded fences between access
    and signal count only when they run on that path.
    Missing fences warn, or raise with `alias_check="strict"`; `"off"` skips analysis.
    The check inserts no fences. Complete TMA stores, raw async copies and TMEM accesses before
    reuse. Ordinary writes read by another CTA need the correct peer address and
    `remote_scope="cluster"`; neither is inferred.

8. <a id="aliases"></a>**Aliases.** The alias diagnostic examines annotated conflicting pairs
    of declared SMEM overlaps and TMEM aliases, not arbitrary kernel accesses. A
    `potential hazard` has a missing modeled ordering edge; `unverified` lacks enough
    information; `no hazard found` is not proof of safe aliasing. `alias_check="warn"` reports
    findings, `"strict"` raises on hazards, and `"off"` skips analysis.

    The model covers single-CTA handoffs and cross-channel paths, unrolling dynamic loops
    twice and persistent work for two items. Ring reuse orders only its own statically disjoint
    stage spans. Ring-stage SMEM across channels, round-robin matching, cross-channel paths
    through exclusive rings and unequal traced counts can remain unverified. Ring reuse inside
    an inner work-item loop adds no modeled edge. Fan-out readers and fan-in writers are not
    ordered with each other. SMEM accesses of a role are one thread set, so there is no
    cross-warp SMEM check. Clusters are unverified.

    Annotations must cover actual accesses; raw pointers and `h.data` do not annotate later
    uses. A signal hands a `tcgen05.ld` to a later writer only after `tmem_load`, or after a
    later `tcgen05.st` by each loading warp and then `tmem_store` (a same-warp `ld -> st` is
    pipelined, [H4](#assumptions)); otherwise the pair is `unverified`, since a manual
    `tcgen05.wait::ld` is invisible. An access annotated as both a read and a write
    (`read=True, write=True`) records no order between the two, so its own write does not
    complete its read: a separate later store must. When a shared channel handoff fails only on such an unverified completion, the
    pair stays `unverified` even if the cross-channel graph finds no other path. The teardown
    drain covers role exit. The model assumes raw synchronization carries the
    [thread-sync fences](#thread-sync) that managed synchronization emits. Declare every TMEM
    user with `tmem: Tmem` for allocation and teardown. Layouts, partitions, storage lifetimes
    and alias ordering remain yours.

9. <a id="work"></a>**Work and configuration.** A correctly launched, drained built-in stream
    assigns each kept index to exactly one work unit and gives that unit's roles the same
    sequence. A unit is one CTA or cluster. Follow the [work loop](scheduling.md#the-role-loop); checks recognize
    its structure and reject item reads after advance, but do not prove useful work happened,
    advance is lexically last, or custom mappings/schedules agree, cover all items and terminate.
    Keep mapping tables stable after readiness and scheduler workspaces private to concurrent
    launches. Use `launch_args()` for the current device and stream.

    Put static choices in the constructor and follow the [compile-key contract](roles.md#compile-keys).
    Collection freezes declarations; unsupported public attribute assignments raise at cache
    lookup. In-place mutations of declarations are neither checked nor keyed.

10. <a id="opt-outs"></a>**Raw code and opt-outs.** `signal=False` closes a handle without its
    signal or fences; it does not relax the lifetime rule. `external=` leaves one side to raw
    code; `Barriers` leaves the whole protocol to you. Raw roles retain placement,
    initialization and declared TMEM teardown, but have no managed end/cursor checks.
    Raw accessors do not validate pointer bounds or ownership; restoring old `end.state`
    can silently break the protocol.

    `skip_fence=...` and `skip_teardown_drain(...)` drop redundant `tcgen05` thread-sync work
    ([thread-sync](#thread-sync)); they need a reason and change no check.

    `unchecked(check, reason=...)` accepts `"tma"`, `"fence"`, `"liveness"`, `"bounds"`,
    `"copy-drain"` and `"tmem-drain"`. The first four respectively exclude copies through barrier pointers obtained inside the
    block, annotated accesses from the fence check, channel/barrier ops from liveness (making
    the kernel unverified), or the indices and view offsets inside the block from a checked
    build's checks. `"copy-drain"` waives the PTX copy-completion diagnostic for one SMEM-to-TMEM
    copy whose handoff was verified separately; `"tmem-drain"` waives the PTX
    [TMEM handoff](dropping-down.md#tmem-loads-and-stores-before-a-handoff) check for the
    native thread mbarrier arrives inside the block, which it tags in the PTX (it raises for one
    other than a CTA-scope release on the CTA's own barrier). PTX register names starting
    `%warpdrive_` and the source file `<warpdrive-unchecked-copy-drain>` are reserved for these
    two waivers: code that spells one by hand opts out of the check, as the block would.
    `describe()` records the reason and site.
    Other checks stay active. Leave an access unannotated to exclude it from alias analysis;
    use a span, carried token or raw protocol where the managed form does not fit. None of
    these adds ordering. Trace bookkeeping is process-global: compile in isolated processes,
    not concurrent threads.

11. <a id="thread-sync"></a>**tcgen05 thread-sync fences.** Besides the standard
    memory-consistency mechanisms, PTX orders `tcgen05` operations of different threads through
    a synchronization with `tcgen05.fence::before_thread_sync` between the signaller's
    operations and its signal and `::after_thread_sync` between the waiter's wait and its
    operations
    ([ISA 9.7.18.6.3](https://docs.nvidia.com/cuda/parallel-thread-execution/index.html#tcgen05-memory-consistency-model-inter-thread-sync));
    warpdrive uses this route. The fences are also compiler code-motion fences. A role issues
    `tcgen05` operations when it takes `tmem: Tmem` or signals a channel side as `Umma`. In
    such a role the layer emits `after_thread_sync` at role entry (after the CTA sync
    publishing the TMEM address) and after every managed wait: acquire, wait, span begin, peek,
    tail, turnstile turn, named channel wait, `NamedBarrier.sync()` and `alias.named_barrier`.
    It emits
    `before_thread_sync` before every managed thread signal: `Threads`/`Warps` arrivals, TMA
    arming, named arrivals and syncs, turnstile passes. A `tcgen05.commit` (`Umma` signal)
    performs it itself. Whether one synchronization carries `tcgen05` ordering depends on what
    other roles do after theirs, so every one of these roles' synchronizations is fenced,
    including waits for TMA fills. At role exit every TMEM user completes its loads and stores
    (`tcgen05.wait::ld`/`::st`: neither a register dependency nor a barrier does) and fences
    before the teardown rendezvous; the allocator warp fences after it (after a pair's dealloc
    handshake) before `tcgen05.dealloc`. MMAs and copies are not drained there: they complete
    through their commits, which their consumers waited for. In-loop handoffs still need their
    own completion before the signal (`release_fence="tmem_load"`, or
    `cute.arch.fence_view_async_tmem_load()` by hand). Raw waits and signals (`Barriers`, external sides, barrier pointers,
    native named barriers) need `tcgen05_before_thread_sync()`/`tcgen05_after_thread_sync()`
    by hand ([dropping down](dropping-down.md#tcgen05-thread-sync-fences-on-raw-synchronization)).
    Each fence can constrain instruction scheduling or introduce stalls even when redundant. A
    fence is redundant
    where another of its kind already provides its ordering on every path: a before fence
    orders the thread's earlier `tcgen05` operations before all its later synchronizations,
    an after fence its later operations after all earlier ones. A managed wait or signal opts
    out of such a fence with `skip_fence="before"|"after"|"both"` and `reason=...`
    (`AFTER_FENCE_COVERED`, `BEFORE_FENCE_COVERED`, `BOTH_FENCES_COVERED`); on `acquire`,
    `wait` or `span` it also covers the handle's closing signal. The synchronization, the
    channel's declared fences and every check stay. Likewise
    `tmem.skip_teardown_drain("load"|"store"|"both", reason=...)` drops a role's teardown
    waits when every path already completed its accesses of that kind or it issues none:
    ptxas reads the `.sync.aligned` wait as a convergence point and may regenerate the roles
    dispatched after it even when it waits for nothing. `describe()` lists each skip with its
    reason, site and the instructions it dropped; the layer does not prove the skip safe.
    `ptx_check.check_tcgen05_sync` checks every
    intraprocedural PTX path of a compiled kernel for both fences and the teardown drain; it
    counts a guarded instruction as possibly skipped and rejects calls.
    `ptx_check.check_tmem_handoffs` checks in-loop completion: it reports a thread
    `mbarrier.arrive` reachable from that thread's own `tcgen05.ld`/`st` without the matching
    `tcgen05.wait::ld`/`::st`. It checks every such arrive, managed or raw, whoever waits (a
    waiter without `tcgen05` operations may pass the handoff on), except
    the arrives that `unchecked("tmem-drain")` sites tagged; not named-barrier handoffs, nor
    which columns the waiter accesses. With `teardown_barrier=TMEM_TEARDOWN_BARRIER_ID`, `check_tcgen05_sync` also
    reports a `copy-drain` finding if a `tcgen05.cp` (SMEM to TMEM) has an issuer path to that
    rendezvous with no identifiable completion handoff. A `tcgen05.commit` by itself is not
    an observation of completion. See [what the PTX check recognizes](dropping-down.md#tmem-copy-completion-at-teardown);
    a clean result is not a proof of matched epochs across warps.

12. <a id="assumptions"></a><a id="hardware-assumptions"></a>**Assumptions.** The results above,
    and the kernels named here, also rest on the statements below, which no check verifies.
    Each names its basis and what relies on it. Code that relies on an entry cites its label
    at the site; E3 covers every kernel and needs no citation, and H4, which the checks grant
    every kernel, is cited at its representative sites. Each entry says exactly what NVIDIA
    confirmed. The rest (H3, H4, E2, E4, E5 and the unconfirmed cases of H1 and H2) is an open
    question, not a permission: the sites listed are the known reliance, and new reliance on
    an unconfirmed case needs NVIDIA's confirmation or a fix that follows PTX. Every result
    also assumes you meet the obligations in items 1–11.

    Hardware behavior PTX does not guarantee, either because PTX is silent or because it asks
    for something else:

    - **H1. Writes after a waited MMA commit.** After a successful wait on a `tcgen05.commit`'s
      arrival, a thread writes with the generic proxy over shared memory that an MMA tracked by
      that commit (any earlier `tcgen05.mma` of the committing thread) read, with no
      `fence.proxy.async` between the wait and the write. The two accesses may belong to
      different channels: the commit that frees the bytes need not return their stage. In the
      transitive case the waited commit does not track the reading MMA: its thread issued its
      MMAs after waiting, through a chain of other synchronizations, for a commit that does.
      PTX asks for the fence between generic and async-proxy accesses
      ([tcgen05 shared memory](https://docs.nvidia.com/cuda/parallel-thread-execution/index.html#tcgen05-memory-consistency-model-smem-access)) and
      states an implicit one only at `wgmma` and `cp{.reduce}.async.bulk` completion
      ([async proxy](https://docs.nvidia.com/cuda/parallel-thread-execution/index.html#async-proxy)).
      NVIDIA ([answer](https://gist.github.com/drisspg/fa3918a5354388c1280f4b94618c4d11))
      confirms the ordering on Blackwell for a `cta_group::1` MMA reading B, committed by its
      issuing lane to a barrier in its own CTA and overwritten by another warp after an
      `.acquire.cta` wait, and on Rubin for A in shared memory after the matching A-read commit
      (our reading: the `.sync_restrict::shared::read::mma::a` commit, which the H2 answer
      names). It calls the omission a gap in PTX and keeps the fence for strict alignment. The
      layer and the kernels here issue only the plain `tcgen05.commit`
      (`cute.nvgpu.tcgen05.commit`, on SM107 as well), never the A-read commit, so the Rubin
      answer covers none of the sites below: on Rubin every case is open. Not confirmed on
      Blackwell: operand A (the stated reason, that the commit arrives only after the MMA has
      read its operands, does not depend on which operand), the transitive case, `cta_group::2`
      commits observed in the peer CTA, and `tcgen05.cp` reads (the MXFP8 indexers fence before
      rewriting their scale stages; see K4). The delta-rule kernels, `fa4_decode_swapab` and the
      single-CTA FA4 kernels issue only `cta_group::1` MMAs. Relied on by:
      - the confirmed case on Blackwell, operand B with `cta_group::1`: stages that an `Umma`
        consumer reads as an MMA's B operand and a `Threads` or `Warps` producer then rewrites,
        through the layer's commit (among them `fa4_decode_swapab`'s P and the delta-rule
        kernels' solve and score stages); `fa4_bwd`'s single-CTA epilogue tiles over Q and dO
        after the `dkv` commit; and every raw commit (`umma_commit` in `kda_common`,
        `RawSignals.commit`) that frees a B operand for generic stores:
        - `KdaBprop`: K_restore after `KRESTORE_FREE` (TF32 solve) and sU after the next
          chunk's `U_ACC`;
        - `GdnBprop`: sDm, which the final dM-terms MMAs read as B and `cg0` overwrites after
          the next chunk's `kk_full` commit, and which holds T for the Z GEMM, also read as B,
          until `cg0` stores dM over it after the `dm_acc_full` commit;
        - `KdaPrefill.recurrent_mma`: the stage returns of `decay_keys`, `q_decay_k_restore`,
          `chunk_inverse` and `causal_scores`;
        - `KdaRecompute.mma` and `KdaSummary`'s MMA role: the stage returns of `kk`, `restore`
          (`kr` in `KdaSummary`) and `tinv`;
      - operand A with `cta_group::1`, unconfirmed on Blackwell: through the layer's commit,
        `fa4_decode_swapab`'s O over V with shared K/V, `fa4_fwd`'s O over Q, `fa4_bwd`'s
        single-CTA sdS, `kda_bprop`'s `decay` stages (Q decay, K inverse, K decay) and its
        `dstate` stage, and `gdn_bprop`'s Z (the `z` stage, over sdQ); through raw commits,
        `kda_bprop`'s sdY tile (scaled dO, then dY) after `DY_ACC`, and `gdn_bprop`'s dQ over Z
        after `dq_total_full`; and through another channel's
        commit, `KdaBpropSummary`'s in-place scaling of dO (without the TF32 solve), which the dU MMA
        reads before its `trip` commit;
      - the transitive case, unconfirmed: `fa4_decode_swapab`'s O over K (`SwapABDecode` and
        `SharedKVDecode`). `mma_qk` reads K as A and commits S; softmax waits for S and
        publishes P; `mma_pv` waits for P, issues PV and commits O; correction writes O after
        waiting only for O;
      - operand A with `cta_group::2`, observed in the peer CTA: `fa4_bwd`'s pair rewrite of
        sdS after the leader's release and its epilogue tiles over K and V after the `dkv`
        commit, and `fa4_fwd`'s O over Q in a pair, which the constructor accepts but no test
        builds.
    - **H2. Exit waits for the CTA's own commits.** A CTA does not finish exiting while its own
      `tcgen05.commit` arrivals are pending; exit does not wait for arrivals that another
      CTA's commits send it. PTX is silent. NVIDIA
      ([answer](https://gist.github.com/drisspg/432df41753f97f7c419223a541d6d074)) confirms it
      as hardware behavior on Blackwell and Rubin for a `cta_group::1` commit to the CTA's own
      barriers, including `.sync_restrict::shared::read::mma::a` commits on Rubin, and requires
      a drain whenever the commit crosses CTAs. Relied on by:
      - CTA-local `Umma` releases, which get no producer tail (cross-CTA ones tail), including
        the raw stage returns of `KdaPrefill` (`decay_keys`, `q_decay_k_restore`,
        `chunk_inverse`, `causal_scores`), `KdaRecompute` (`kk`, `restore`, `tinv`),
        `KdaSummary` (`kk`, `kr`, `tinv`) and `KdaPrepPrefill` (`rec`);
      - raw signals whose last arrival nothing waits for before exit: `GdnPrefill`'s returns of
        `kq` stages (an external consumer), `KdaBprop`'s `KRESTORE_FREE` (TF32 solve),
        `GdnBprop`'s `dstate_in_free` (CG2's next-chunk wait skips each item's final chunk, and
        only the next item's seed waits for that arrival), and the left state-update commit of
        the CTA's last chunk, which only a next chunk waits for: `KdaPrefill`'s
        `left_state_updated_*` and `SACC_L` in `KdaRecompute`, `KdaSummary` (each chain) and
        `KdaPrepPrefill`.

      Not confirmed: a CTA-local `cta_group::2` commit in a pair kernel would take the same path;
      no shipped channel does this.
    - **H3. Remote arrival at CTA scope.** With the default `remote_scope="cta"`, a thread's
      arrival on another CTA's barrier orders its earlier accesses for the waiting CTA: its
      reads (shared memory or TMEM) before the refill that follows the wait, and its writes
      (proxy-fenced shared-memory stores, or TMEM stores completed with `tcgen05.wait::st`)
      before the `cta_group::2` MMA that the waiting CTA then issues on them. For generic
      shared memory, PTX orders this only through a release and an acquire whose scopes both
      include the two CTAs: a CTA-scope release is not [morally strong](https://docs.nvidia.com/cuda/parallel-thread-execution/index.html#morally-strong-operations) with a thread of another CTA.
      `remote_scope="cluster"` forms that synchronization: remote arrivals release at cluster
      scope (`mbarrier.arrive.release.cluster.shared::cluster`) and waits acquire at cluster scope
      (`mbarrier.try_wait.parity.acquire.cluster.shared::cta`), so channels with it (multicast
      `Tma -> Threads/Warps`, which derive it, a clustered broadcast schedule's `work_cluster`
      relay ring and any channel that sets it) and the pair TMEM deallocation handshake do not
      rely on this entry. The CTA-local `work_ring` that rank 0's scheduler warp and each peer
      CTA's `work.relay` role fill crosses no CTA. `entry_sync=True`
      emits `barrier.cluster.arrive.relaxed` and `wait`, which pair with
      `fence.mbarrier_init.release.cluster` to publish barrier initialization, not ordinary user
      SMEM written before `run_roles()`. For TMEM, PTX
      orders `tcgen05` operations of two threads through `tcgen05.fence::before_thread_sync`, a
      thread synchronization and `tcgen05.fence::after_thread_sync`, and its cross-thread
      example synchronizes with
      relaxed cluster-scope mbarrier arrivals and waits
      ([non-pipelined, different thread](https://docs.nvidia.com/cuda/parallel-thread-execution/index.html#tcgen05-memory-consistency-model-canonical-sync-patterns-non-pipelined-diff-thread));
      the layer's fences match it, and the open question is whether a CTA-scope remote arrival
      with a CTA-scope wait counts as that synchronization. CuTeDSL's `mbarrier_arrive` keeps
      CTA scope as its default for remote arrivals while noting that formal cross-CTA ordering
      needs cluster scope, and CUTLASS's `PipelineTmaAsync` consumer release arrives the same
      way. NVIDIA has not been asked. Relied on by:
      - pair- and cluster-scoped `Threads`/`Warps` releases that keep `remote_scope="cta"` and
        return a stage that another CTA refills ([memory scope](clusters.md#memory-scope));
      - `fa4_bwd`'s pair `ds` full arrival, a CTA-scope arrival on rank 0's barrier
        (`signal_ds`) with two obligations: it publishes the peer's sdS stores (generic shared
        memory) to the leader's dQ MMA, and it orders the peer's TMEM loads of `S_m` before that
        MMA writes `dQ_{m-1}` over S's tail;
      - pair handoffs of TMEM to the leader's MMA, through full-stage publications and through
        empty-stage returns alike: `fa4_fwd`'s `p_last` (the rest of P with `split_p`) and the
        returns of its `s` stage by softmax (P, or its first segment) and by correction (the
        rescaled O), and `fa4_bwd`'s returns of `s` (P over S, read by dV) and `dp` (dS over
        dP, read by dK).
    - **H4. A later store's wait completes a pipelined load.** A thread's `tcgen05.wait::st`
      completes an earlier `tcgen05.ld.sync.aligned` of the same thread that a later
      `tcgen05.st.sync.aligned` of that thread pipelines with (`ld -> st`). PTX states only that
      such a pair accesses TMEM in issue order
      ([pipelined instructions](https://docs.nvidia.com/cuda/parallel-thread-execution/index.html#tcgen05-memory-consistency-model-pipelined-instructions))
      and that `wait::st` waits for the thread's prior stores
      ([tcgen05.wait](https://docs.nvidia.com/cuda/parallel-thread-execution/index.html#tcgen05-instructions-tcgen05-wait)). NVIDIA has not been asked.
      The reverse order is not assumed: a store followed by a pipelined load, which the same PTX
      section lists, still needs its own `wait::st`, since `wait::ld` waits for prior loads
      and the same-thread example of
      [non-pipelined instructions](https://docs.nvidia.com/cuda/parallel-thread-execution/index.html#tcgen05-memory-consistency-model-canonical-sync-patterns-non-pipelined-same-thread)
      waits for the store before the load. The checks report that order, a false alarm if the
      load's wait does complete the store; no shipped kernel meets it.
      What relies on H4 is a class: TMEM loads completed only through a later same-warp store's
      `wait::st`, with no `wait::ld` before the signal that hands their columns to a writer. The
      checks grant H4 to every kernel: `ptx_check`'s TMEM completion rule (`check_tmem_handoffs`
      and the teardown drain) and the alias model's same-warp `ld -> st` ([aliases](#aliases))
      report no load completed this way, whichever kernel issues it. H4 also covers what the
      alias model assumes of an annotation: it takes every thread read of TMEM that an
      annotation records (`tmem.view(..., read=True)`, `tmem.access`) to be a pipelined load,
      since the annotation does not say whether the PTX is a plain `tcgen05.ld` or a
      `tcgen05.ld.red` or spcompress load, which complete only with their own `wait::ld`. For
      those the alias pair can report no hazard. `check_tmem_handoffs` on the PTX is the
      backstop that reports them before an unwaived thread mbarrier arrive, cluster-scope ones
      included (`test_alias_model_takes_annotated_reads_for_pipelined_loads` in
      `test_warpdrive_thread_sync.py`), but not before the signals it does not check, which
      [dropping down](dropping-down.md#tmem-loads-and-stores-before-a-handoff) lists, among them
      named-barrier handoffs (`barrier.arrive`, as `Ring(sync="named")` emits; K3,
      `test_named_barrier_handoffs_have_no_ptx_backstop`) and `barrier.cluster.arrive`.
      Representative sites: the signal notes of `kda_prefill.py` (its KS, U, state and O
      chains) and `gdn_recompute.py`, whose `compute` completes its KS and U loads through the
      Y and dU stores; `fa4_fwd`'s in-loop `rescale_o`,
      which loads O and stores it back before the `s` release's `tmem_store` fence;
      `store_checkpoint`'s in-loop loads, which the state operand's `tcgen05.st` and its
      `wait::st` complete; and the linear kernels' `tmem_ld` docstring (`ptx.py`), which teaches
      the pattern. With the credit removed, the PTX checks report such loads in these shipped
      kernels, among the 150 production configurations and 31 bundle files the compile tests
      build, and in the three GDN bundles below that they do not build; the other kernels
      (`GdnBpropSummary`, `GdnSummary`, `GdnTinv`, `KdaBpropSummary`, `KdaPrep`, FA4's backward,
      the GEMM, the decode kernels, the indexers and the Qwen megakernel) do not rely on it:
      - KDA: `KdaPrefill`, `KdaLoadPairPrefill`, `KdaPrepPrefill`, `KdaRecompute`,
        `KdaSummary` and `KdaBprop`, and the bundles that run them (`kda_chain_forward`,
        `kda_warmup_forward`, `kda_chain_backward`, `kda_warmup_backward`);
      - GDN: `GdnPrefillCompute`, `GdnPrefillGmem`, `GdnRecompute` and `GdnBprop`, and the
        bundles that run them (`gdn_chain_forward`, `gdn_warmup_forward`, `gdn_chain_backward`,
        `gdn_warmup_backward`);
      - FA4's forward (`fa4_fwd`).

    NVIDIA also says that on Blackwell one thread's `tcgen05.commit` arrivals land in issue
    order (per destination CTA for multicast), as implementation behavior. Nothing here relies
    on it.

    Execution environment:

    - **E1. Co-residency.** CTAs of one launch that wait for each other outside a cluster are
      resident at the same time. CUDA co-schedules only the CTAs of one cluster, and
      `launch_args()` estimates capacity, not residency. Relied on by the
      [Qwen3 decode megakernel](examples.md#qwen3-decode-megakernel)'s cross-CTA polling
      (reserve the GPU). Clusters, channels and the built-in schedulers need none: atomic work
      claims never wait for another CTA.
    - **E2. Programmatic dependent launch.** The Qwen3 megakernel's launches after the first
      of a step read their inputs before their `griddepcontrol.wait`, which one idle lane of
      every CTA executes just before exit; launch 0 waits at entry. Within a step, launches
      exchange data only through tagged words: tag and value share one word, read with
      relaxed `.gpu` loads. Every other input a later launch reads (weights, tables, norms,
      rope, `step_info`, K/V rows below `pos`) is written before the step, is ordered before
      the fencing lane, and stays stable while read. Each launch reads only its own epoch
      word, which its last CTA to finish rewrites after every reader: each CTA's compute
      warps synchronize before thread 0 counts the CTA with an `acq_rel` atomic. Each launch
      tags what it publishes, and polls, with its own epoch, so the launches' epochs must stay
      equal; they do only because every step runs every launch once. A step that stops partway
      (an aborted launch or a partial replay) leaves the later launches an epoch behind, and the
      next step's polls never match. The last KV
      block's TMA load also covers rows at and past `pos`, which attention masks; it stores
      row `pos` only after that load. In every launch lane 0 of CTA 0's last warp runs
      `fence.release.gpu` and then CTA 0's only `launch_dependents`;
      PTX says such a fence synchronizes with the dependent grid's start when both grids share
      a memory synchronization domain (all launches use the default one)
      ([griddepcontrol](https://docs.nvidia.com/cuda/parallel-thread-execution/index.html#parallel-synchronization-and-communication-instructions-griddepcontrol)).
      Every launch's TMA-issuing warp runs `fence.proxy.async.global` before its first load.
      The exit waits make each launch complete only after its predecessor, so the next step's
      launch 0 waits for the whole step. This relies on two readings PTX does not state. The
      chain starts at launch 0's wait, whose effect PTX states as making the earlier writes
      "visible to the current grid"; it is taken here as ordering them before launch 0's fence
      (E4).
      PTX states the fence rule per fence, and it is applied here while the other CTAs trigger
      unfenced. NVIDIA has not been asked.
    - **E3. Toolchain.** The trace checks verify the traced program and assume CuTeDSL and NVVM
      lowering keep its operations and their order. `ptx_check` reads PTX and assumes ptxas
      compiles it faithfully, including fence and wait order and the addresses they guard. A
      [ptxas miscompile](dropping-down.md#compiler-pitfall-saved-indices-across-loops) is
      invisible to both.

    - **E4. Waiting for earlier grids before async-proxy accesses.** A thread of a kernel
      launched with programmatic dependent launch runs `griddepcontrol.wait` and then
      `fence.proxy.async.global` before its TMA loads and stores (`wait_for_earlier_grids`),
      taking this to order whatever the earlier grids wrote before those loads, and before the
      stores that overwrite it. PTX states that the wait
      makes the prerequisite grids' memory operations "visible to the current grid"
      ([griddepcontrol](https://docs.nvidia.com/cuda/parallel-thread-execution/index.html#parallel-synchronization-and-communication-instructions-griddepcontrol)).
      It does not list `griddepcontrol` among the synchronizations that carry proxy ordering,
      which are CUDA API synchronization only
      ([memory synchronization](https://docs.nvidia.com/cuda/parallel-thread-execution/index.html#memory-synchronization)),
      and it orders async-proxy accesses of one address only within a thread block (generic-proxy
      accesses of one address without that restriction,
      [causality order](https://docs.nvidia.com/cuda/parallel-thread-execution/index.html#causality-order)),
      so a TMA store in an earlier grid needs the fence before a TMA load as much as a generic
      store does, and a generic store in an earlier grid needs it before a TMA store to the
      same bytes, which would otherwise be unordered with it. The reading taken here, that the
      wait orders those writes before the waiting thread's fence, which then orders them before
      its async-proxy accesses, is one PTX does not state; E2's first reading is this one for
      the Qwen3 megakernel. A proxy fence acts in its own thread, and no handoff inside the grid
      is stated to carry the earlier grids' writes, so each thread that loads or stores waits
      and fences itself: `PdlWait(async_proxy=True)` runs both in every role that takes a
      cursor, in a broadcast schedule after its first item (`Readiness.received`). There the
      handoffs from the scheduler warp, which waited, are not relied on: the CTA-local
      `work_ring`, which in a peer CTA of a cluster the `work.relay` role fills from the
      cluster-scoped `work_cluster`. `PdlWait(async_proxy=False)` runs only the wait, for a
      kernel that accesses global memory only with generic loads and stores. NVIDIA has not
      been asked. Relied on by:
      - handoffs within one launch chain, where the later kernel TMA-loads what an earlier one
        wrote: `KdaPrep`'s generic stores of the diagonal blocks and A records, loaded by
        `KdaPrepPrefill` (the shared prep path); `KdaRecompute`'s TMA stores of the state
        checkpoints (`store_row`, after it triggers its dependents), loaded by `KdaBprop`,
        launched right behind it (`kda_warmup_backward`); and `GdnTinv`'s TMA stores of the
        inverse tiles, loaded by `GdnRecompute`, `GdnBpropSummary` and `GdnPrefillGmem`;
      - destination overwrites, where a kernel's TMA store writes over bytes an earlier grid
        wrote generically: `KdaRecompute`'s checkpoint stores (`store_row`) over a buffer the
        caller may have filled, as `test/kda/test_wd_kda_recompute.py` fills it before the
        launch, and every other TMA store after the wait in the kernels below, whose output
        memory the caching allocator may hand over from a buffer an earlier kernel wrote;
      - every other TMA load after the wait in a kernel launched with programmatic dependent
        launch (`KdaPrep`, `KdaPrefill`, `KdaSummary`, `KdaRecompute`, `KdaBprop`,
        `KdaBpropSummary`, `GdnPrefillCompute`, `GdnRecompute`, `GdnBpropSummary`, and
        `fa4_decode_swapab` with `per_sequence`), which reads inputs the caller wrote before
        the launch. Fencing these, and the overwrites above, is policy: PTX does not say whether stream order before a
        dependent launch counts as the CUDA API synchronization that carries proxy ordering,
        and NVIDIA has not confirmed that it does not. `GdnBprop` waits and fences too but is
        not launched with programmatic dependent launch: stream order, which is CUDA API
        synchronization, covers its TMA loads of the checkpoints `GdnRecompute` stores, and a
        caller that launched it with programmatic dependent launch would make that a handoff
        within one launch chain, like `KdaRecompute`'s to `KdaBprop`.
        `piece_chain.StateChain` (non-bulk `cp.async`) and `work_tables.SplitWalk` (no TMA)
        also wait through `PdlWait(async_proxy=True)` but issue no async-proxy access. The
        programmatic short-convolution decode (`CausalConv1dSiluDecode`) waits through
        `PdlWait(async_proxy=False)`: it accesses global memory only with generic loads and
        stores, so it relies on no part of this entry.
    - **E5. Rewriting ragged TMA descriptor slots after a PDL wait.** `segment_descriptors`
      (`warpdrive/primitives/ragged_tma.py`) writes a clipped tensor map into a slot of a
      buffer with generic-proxy stores, then fences it into the tensormap proxy for its own
      TMAs. Kernels launched one after another share one slot buffer, and a later kernel
      rewrites the slot `(segment_end, key)` that the earlier kernel's TMAs read through the
      tensormap proxy, for its own tensors. With programmatic dependent launch the only
      ordering between those reads and the rewrite is the later kernel's
      `griddepcontrol.wait`, which runs before any item. PTX states that the wait waits for the
      prerequisite grids to complete and makes their memory operations visible
      ([griddepcontrol](https://docs.nvidia.com/cuda/parallel-thread-execution/index.html#parallel-synchronization-and-communication-instructions-griddepcontrol));
      the reading taken here, that this orders the earlier grid's tensormap-proxy reads of a
      slot before the waiting thread's generic writes to it, is one PTX does not state: it
      does not list `griddepcontrol` among the synchronizations that carry proxy ordering
      (see E4). Under stream order, which is CUDA API synchronization, no assumption is needed.
      Each call allocates its slot buffer (`tma_slots` in `drivers/plan.py`), but the caching
      allocator or a CUDA graph replay can give it memory whose slots earlier work's TMAs read;
      when the bundle's first kernel is launched with programmatic dependent launch, only stream
      order before that dependent launch orders those reads before its rewrite, and PTX does not
      say whether that order carries proxy ordering (E4). NVIDIA has not been asked. Relied on
      by the launch bundles that pass one `tma_slots` buffer to kernels chained with
      programmatic dependent launch: the KDA chain and warmup bundles (`kda_chain_forward`,
      `kda_chain_backward`, `kda_warmup_forward`, `kda_warmup_backward`, where `KdaBprop`
      rewrites the slots `KdaRecompute`'s K, V and gate loads read) and the GDN chain and warmup
      bundles sharing `tma_slots` (`gdn_chain_forward`, `gdn_chain_backward`,
      `gdn_warmup_backward`), and, through the allocator reuse alone, every standalone wrapper
      that allocates its own slot buffer (`new_tma_slots`) for a kernel launched with
      programmatic dependent launch, such as `kda_recompute.kda_recompute` and
      `drivers/staged.py`'s `forward_from_pieces`.

    What the checks assume beyond those obligations:

    - **K1.** Liveness places each TMA copy where the producer reads `handle.barrier`, and
      assumes a channel's producers and consumers run each runtime loop equally often
      ([liveness](#liveness)).
    - **K2.** The alias model assumes raw synchronization carries the thread-sync fences that
      managed synchronization emits ([aliases](#aliases)).
    - **K3.** The alias model credits a role-wide barrier between two warps' TMEM accesses
      without checking that the issuing warps completed their `tcgen05.ld`/`st`
      (`tcgen05.wait::ld`/`::st`) before it ([aliases](#aliases)). `check_tmem_handoffs`
      checks that completion only before thread mbarrier arrives, not before named barriers.
    - **K4.** The alias model records a `tcgen05.cp` read (`by="umma"`) as an MMA read, so an
      `Umma` commit completes it before a later generic write with no `fence.proxy.async`,
      a case H1 leaves unconfirmed: the check does not report that fence missing
      ([aliases](#aliases)). The MXFP8 indexers' scale copies (`Qsf` and `Ksf` in
      `cute_score_mxfp8` and `paged_score_mxfp8`) are the known sites; they fence before
      rewriting (`fence_before_scale_rewrite`), and only their PTX tests check that.

13. **Reports and tests.** `describe()` checks declarations before compilation; body reports
    appear after tracing or [cache restoration](cache.md#cached-builds-were-never-traced).
    Every trace starts from no reports, so an instance whose retrace fails shows none from an
    earlier trace.
    Kernels built inside compile functions restore no reports on a hit. Tests cover only the
    inputs and toolchain exercised.
    Protocol logs record trace sites; profiling plans and timings prove neither safety nor
    liveness. Inspect every unverified reason before relying on a result.

Invalid configurations generally raise `ValueError`; invalid bindings and traced protocols
raise `ProtocolError`. Read any nested compiler cause. There is no numbered error-code API:
E/R/U/G labels in the [fuzz harness](https://github.com/meta-pytorch/attention-gym/blob/main/test/warpdrive_fuzz/README.md)
name cases, not exception attributes.
