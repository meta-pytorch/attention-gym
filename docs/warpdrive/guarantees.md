# Safety contract

[Write a kernel](writing-kernels.md) · [API guides](index.md#more-examples-and-details)

warpdrive manages synchronization for declared roles and channels. You supply the math and
memory accesses. **A kernel that compiles can still race or deadlock.** See
[channels](channels.md#stages-and-phases) for the vocabulary used here.

The supported targets are Blackwell SM100/SM103 with CuTeDSL 4.6.2 through 4.8 and Rubin SM107
with CuTeDSL 4.8, using one CTA, a CTA pair or a cluster of at most eight CTAs. Example wrappers have their own input contracts.

## What a successful check means

What the layer supplies, checks and leaves to you:

1. **Declarations and launch.** The layer assigns warps, redistributes declared register
    budgets, allocates barriers and storage, initializes barriers and dispatches roles.
    Collection rejects invalid bindings, overlapping roles, incompatible mechanisms and
    register budgets that exceed the launch's starting pool. Mechanisms are `Tma`, `Umma`,
    `Threads`, `Warps` and `CpAsync` (a producer whose readers are threads in the same CTA; a
    `cp.async` stage that an MMA reads needs a wait before the commit). Use
    `launch_config(bound)` for the declared block/cluster shape and work-index bounds. You must
    enter `begin_roles()` and `run_roles()` convergently, initialize `Barriers(counts=None)` before dispatch, and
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
    `h.data`, `h.view(...)` or `h.access(...)` on a closed handle raises, naming where it was
    opened, used and closed, even before the raw signal of a `signal=False` close and after
    `retire()`, whose stage no peer receives; a preview
    raises once the handle owning its epoch closes. A span's `commit(i)`/`release(i)` signals
    only in the loop's last trip: a use traced after it directly in the loop body (or after the
    loop) raises, since that trip runs it after the signal, but a use nested in a branch or
    inner loop of the body may run only on earlier trips (never, in a one-trip loop) and is
    not checked. After a named channel's `commit(wait=True)` the stage stays readable: its next
    fill waits for this producer's next acquire or, when producers take the stage in turn, for
    the next turn, so a read after the turn raises. A write annotation still raises; `h.data`
    is accepted, and consumers are assumed to only read the stage.
    These checks do not prove runtime preview matching, catch accesses before a span's wait,
    or track tensors and pointers taken before the close (for `cp.async` copies,
    [`check_cp_async_handoffs`](dropping-down.md#cpasync-copies-before-a-handoff) finds some). Stop using a stage once its handle
    closes (`commit`, `release` or `retire`).

3. <a id="participation"></a>**Participation and reuse.** Managed channels track stages and
    phases, derive arrival counts, and publish/reuse stages through the declared mechanisms.
    `Threads` counts all bound threads; `Warps` synchronizes every participating lane before
    one elected arrival per warp; `CpAsync` counts all bound threads and publishes only the
    `cp.async` copies each issued before its commit. Predicate data accesses, not handoffs. Counts do not elect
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

    A [one-way channel](channels.md#one-way-channels) adds no release-to-acquire edge.
    Every wait must pass before the next publication to that stage, and a later wait must
    not start before the preceding phase completes. A missing order is a `phase lap` error
    (`possible phase lap`, a warning, if TMA placement is assumed). A runtime loop in a
    protocol using a one-way channel makes it `unverified` instead of sampling trips.
    This checks the barrier, not whether a later write races an outstanding read.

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
    For a stage taken with [`bytes=n`](channels.md#variable-bytes), a Python int `n` replaces the declared bytes in
    these checks. An `Int32` leaves a filled stage unverified: the check does not relate it to the copies, and
    nothing checks on the device that it stays within the declared maximum.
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
    [explicit values replace defaults](channels.md#storage-and-fences).

    A one-way release runs its local fences but has no peer. `commit(releases=end)` checks
    this role's latest annotated read of that end, even with `alias_check="off"`. It requires
    completion against an async-proxy overwrite, including a proxy fence for generic SMEM.
    For TMEM it matches reads to annotated producer writes by overlapping lanes and columns,
    even through an alias. An annotated read through a saved pointer invalidates the claim
    between close and publication, as does a raw use of the same name. After publication
    the check scans forward in trace order, not across the loop backedge. It rejects an
    annotated read outside every handle unless it is in the opposite arm
    of the same conditional or a possible handoff runs on the path to the read. Taking a span
    is not a wait; `begin(i)` waits only on trip zero. Reads under another handle or after a possible
    handoff (including a preview, two-way acquire or tail) need the [alias check](#aliases).
    The claim matches the exact producer ordinal in straight-line
    non-rotating code without raw resets. Otherwise it checks the footprint only, not which
    dynamic publication supplied the value. The assertion cannot match across loop boundaries, raw end state or skips. It adds no
    edge, does not infer unannotated loads, and does not establish matching guards or that a writer
    waits before reusing the bytes.

    The fence check compares
    explicit overrides against annotated accesses while handles were open, including a ring
    refilling itself. TMA fills and UMMA reads imply accesses to bound SMEM. On a side with an
    explicit `commit_fence` or `release_fence`, an `Umma` role's MMA access is implied, but its
    generic accesses that may overlap the channel's stages, anywhere in the role's trace, leave
    the side `unverified`, never `covered`: annotated SMEM accesses to a buffer that may share
    bytes with one the channel binds (an MMA role that also loads per-stage scale factors, say),
    its plain `h.data` uses of such a buffer, and every annotated `tcgen05.ld/st`, since no
    channel binds TMEM. Overlap is physical, not by handle: an `overlaps=` alias, another
    channel's handle and a use after a span's `release(i)` all count. A raw TMEM view
    (`tmem.cols`, `tmem.ptr`), which may only address MMA operands, counts only where the role
    may hold the channel: inside its handle, or anywhere in a span's loop (below).
    Before the elected `tcgen05.commit`, each accessing lane must run `fence_async_shared()` (or
    wait for its `tcgen05.ld/st`, then run `tcgen05_before_thread_sync()`, which the commit
    supplies only for its MMAs) and the warp synchronize (`cute.arch.sync_warp()`); the check
    sees neither. A declared fence on an `Umma` side runs in every lane, then the warp
    synchronizes, before the elected commit, but a per-role ring's `Umma` role runs no release
    fence.

    In any role, a span's `begin(i)` waits only in its loop's first trip and its
    `commit(i)`/`release(i)` signals only in the last (or the span closes after the loop), so the
    span holds the stage across the whole loop. A TMEM access, annotated or raw, in that loop but
    before `begin(i)` or after the close in the trace may run while the span holds the stage (on a
    later or an earlier trip), and leaves both sides of the channel `unverified`. A raw stage use
    (`h.data`) of the channel leaves it `unverified` wherever it is traced.

    `covered` means no missing or uncertain requirement for the accesses examined, not all
    accesses. Missing annotations (including plain `h.data` uses), raw roles/signals,
    external peers and uncertain conditional or cross-channel ordering can be `unverified`.
    A required `tmem_store` or `tmem_load` fence absent from the trace is `unverified`, not
    `missing fence`: manual `tcgen05.wait` calls are invisible. Recorded fences between access
    and signal count only when they run on that path.
    Missing fences warn, or raise with `alias_check="strict"`; `"off"` skips analysis.
    The check inserts no fences. Complete TMA stores, raw async copies and TMEM accesses before
    reuse. Ordinary writes read by another CTA need the correct peer address and
    `remote_scope="cluster"`. The [scope defaults](clusters.md#memory-scope) cover some managed
    handoffs; the layer never supplies peer addressing or sets the scope of raw signals.

8. <a id="aliases"></a>**Aliases.** The alias diagnostic examines annotated conflicting pairs
    of declared SMEM overlaps and TMEM aliases, and of storage reused under one name (below), not
    arbitrary kernel accesses. An SMEM buffer bound by several channels is an overlap of itself
    (`X ~ X`). For that buffer, two accesses through different channels with no ordering path are
    `unverified`, never a hazard, since what
    the model does not order (barriers, branches, sub-stage footprints) may separate them. A
    `potential hazard` has a missing modeled ordering edge; `unverified` lacks enough
    information; `no hazard found` is not proof of safe aliasing. `alias_check="warn"` reports
    findings, `"strict"` raises on hazards, and `"off"` skips analysis.

    A TMEM region reached through different channels, by several consumers or producers of one
    channel, or outside every handle is examined under its own name (`X ~ X`), as if the second
    use had a declared alias. Two pairs are not: opposite ends, or one role's successive handles, of
    one two-way one-stage `Ring` or `Slots` slot, whose signals order them once their fences run,
    and accesses that one thread's issue order keeps apart. A CpAsync refill cannot relay one
    consumer's release to the next. The single-handoff exclusion assumes the required fences:
    the separate fence check covers explicit overrides, not omitted TMEM fences. The diagnostic
    compares distinct annotations, not a store with itself across warps or trips.
    Annotate an accumulating MMA with
    `read=True, write=True` together: a separate read counts as an operand read, which needs the
    earlier write to complete. Two MMAs that write one region with no completion between them are
    `unverified`: they are pipelined only with one accumulator shape, which annotations do not give.

    A barrier over a role orders a TMEM load or store before another warp's conflicting access
    only if the trace also shows completion before that barrier. A manual wait is invisible,
    so a barrier alone leaves the pair `unverified`. A barrier cannot complete an MMA.

    For a one-way channel the model never assumes a return edge, so conflicting accesses under
    its producer and consumer handles, SMEM or TMEM, are examined too. Commit-to-wait edges assume
    matching phases; an unverified liveness result leaves that assumption unchecked.
    In clusters a missing edge for a straight-line one-way refill still reports a hazard, but
    an ordered pair stays `unverified` because the path may cross CTAs.

    Under one name, a missing path is a `potential hazard` only in a straight-line trace. With a
    handoff or access in a runtime loop or branch it is `unverified`, and if the kernel also has
    a one-way channel every such reuse is `unverified` without being compared, ordered or not.
    So are pairs under a rotating or exclusive one-way channel, and a missing path between
    channels when either access holds an external one or either role joins a barrier shared with
    other roles or runs a `tail()` before its access. Storage that no annotated pair reaches is
    not reported at all.

    The model covers single-CTA handoffs and cross-channel paths, unrolling dynamic loops twice
    and persistent work for two items. Ring reuse orders only its own statically disjoint stage
    spans (a one-stage ring has no other stage). Ring-stage SMEM across channels, round-robin
    matching, cross-channel paths through exclusive rings and unequal traced counts can remain
    unverified. Epochs follow the order in which each role takes stages. A preview can wait
    before a take, a span can wait after it, and stages can close out of order. Commit k orders
    wait k, and two-way release k orders the acquire a ring depth (one for a fixed slot) later.
    In straight-line code the first preview counts as the wait. A TMA commit signals nothing:
    the copy passes on waits up to and including its acquire, never those after its commit.
    A wait in between is `unverified` because the trace does not show when the copy issues.

    A branch or loop holding an earlier exchange but not a later one may shift the later epoch (a
    skipped optional acquire leaves a later one the initial credit), and so may an exchange's
    own branch when a loop repeats it. Such an edge is unverified unless both roles reach the
    channel through the same region shapes and every shifting region is a loop. Matching loops
    are assumed to run the same trips, as liveness assumes; loop bounds are not read, so two
    loops whose trips split differently between the roles (`n` then `4 - n` exchanges against
    `4 - n` then `n`) can give `no hazard found` on a race. A branch never keeps a shifted edge,
    even one mirrored under complementary predicates, and a commit or release in a branch or
    loop that a later one of its channel and slot lies outside keeps no edge (in a loop, unless
    both roles mirror it): when the region is skipped, the later one takes its epoch. When a
    work item's traced counts differ, its commits are linked only to its last wait, and a
    `Slots` item's releases only to the next item's first acquire, and only when the item's last
    commit or release runs on every run of the item (no branch or loop encloses it inside the
    item); this assumes each item's exchanges balance at run time. Ring reuse inside an inner
    work-item loop adds no modeled edge. Fan-out readers and fan-in writers are not ordered with
    each other. SMEM accesses of a role are one thread set, so there is no cross-warp SMEM
    check. Clusters are unverified.

    Annotations must cover actual accesses; raw pointers and `h.data` do not annotate later
    uses. A role's unannotated stage use (`h.data`, or `h.view()` without `read`/`write`)
    leaves the pair `unverified` unless the role annotates an access through the same handle;
    an annotation through another epoch's handle or elsewhere in the role does not cover
    it. A raw TMEM view (`tmem.cols`, `tmem.ptr`) has no handle, so any annotation of the
    region by its role covers it. `self.buffer()` tensors belong to no channel. <a id="unbound-buffers"></a>A role body
    (or a helper it calls) that takes a buffer through `self.buffer()` without binding every
    channel that binds it or a buffer that may overlap it (an `overlaps=` alias bound elsewhere
    counts whether or not the buffer itself is bound, and so does an extent that cannot rule an
    overlap out) is listed in
    `describe()` as an `unbound buffer`, an inspection finding that never warns or raises
    (`"off"` skips it): the channels it does not bind neither wait for nor count the role, so a
    refill can overwrite a stage the role still reads unless something the model does not see
    orders them, and a lookup (`cute.size(self.buffer("X"))`) need not access the buffer at
    all. Binding one of two channels is not enough, as for `X ~ X` pairs. Bind the role, or
    record the ordering with `unchecked("raw-buffer", reason=...)`, which takes the call off
    the list; a raw role cannot bind. A raw role, which may drive a channel's `external` side,
    is not listed for that channel; a managed role is. Tensors taken in the prologue, where no
    role is known, and views passed to roles through the context are invisible to this check.
    A signal hands a `tcgen05.ld` to a later writer only after `tmem_load`, or after a later
    `tcgen05.st` by each loading warp and then `tmem_store` (a same-warp `ld -> st` is
    pipelined); otherwise the pair is `unverified`, since a manual `tcgen05.wait::ld` is
    invisible. A thread's SMEM or TMEM access published by an `Umma` signal is `unverified`,
    never a hazard: the elected `tcgen05.commit` publishes it only after each lane fences (or
    waits for its `tcgen05.ld/st` and runs `tcgen05_before_thread_sync()`) and the warp
    synchronizes, which the trace does not see.
    When a shared channel handoff fails only on such an unverified completion, the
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
    `"copy-drain"`, `"tmem-drain"` and `"raw-buffer"`. The first four respectively exclude copies through barrier pointers obtained inside the
    block, annotated accesses from the fence check, channel/barrier ops from liveness (making
    the kernel unverified), or the indices and view offsets inside the block from a checked
    build's checks. `"copy-drain"` waives the PTX copy-completion diagnostic for one SMEM-to-TMEM
    copy whose handoff was verified separately. `"tmem-drain"` waives the
    [TMEM handoff check](dropping-down.md#tmem-loads-and-stores-before-a-handoff) for the thread
    mbarrier arrives inside the block; it raises for one other than a CTA-scope release on the CTA's own
    barrier. `"raw-buffer"` takes `self.buffer()` calls
    inside the block off the [unbound buffer](#unbound-buffers) list; `describe()` marks a
    block that waives no call in any role `(stale opt-out?)`. `describe()` records the reason
    and site.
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
    performs it for the MMAs it tracks, not for the lanes' TMEM loads or stores. An `Umma`
    signal with `tmem_load` or `tmem_store` also fences each lane before the warp sync.
    Whether one synchronization carries `tcgen05` ordering depends on what
    other roles do after theirs, so every one of these roles' synchronizations is fenced,
    including waits for TMA fills. At role exit every TMEM user completes its loads and stores
    (`tcgen05.wait::ld`/`::st`: neither a register dependency nor a barrier does) and fences
    before the teardown rendezvous; the allocator warp fences after it before
    `tcgen05.dealloc`. In a pair it also fences around a relaxed cluster-scope handshake with the
    peer's allocator warp. MMAs and copies are not drained there: they complete
    through their commits, which their consumers waited for. In-loop handoffs still need their
    own completion before the signal (`release_fence="tmem_load"`). Raw waits and signals (`Barriers`, external sides, barrier pointers,
    native named barriers) need `tcgen05_before_thread_sync()`/`tcgen05_after_thread_sync()`
    by hand ([dropping down](dropping-down.md#tcgen05-thread-sync-fences-on-raw-synchronization)).
    Each fence can constrain instruction scheduling or introduce stalls even when redundant. A
    fence is redundant
    where another of its kind already provides its ordering on every path: a before fence
    orders the thread's earlier `tcgen05` operations before all its later synchronizations,
    an after fence its later operations after all earlier ones. A managed wait or signal opts
    out of such a fence with `skip_fence="before"|"after"|"both"` and `reason=...`
    (`AFTER_FENCE_COVERED`, `BEFORE_FENCE_COVERED`, `BOTH_FENCES_COVERED`); on `acquire`,
    `wait` or `span` only the `before` skip carries over to the handle's closing signal.
    A named `commit(wait=True)` needs its own `after` skip. The synchronization, the
    channel's declared fences and every check stay. Likewise
    `tmem.skip_teardown_drain("load"|"store"|"both", reason=...)` drops a role's teardown
    waits when every path already completed its accesses of that kind or it issues none:
    ptxas reads the `.sync.aligned` wait as a convergence point and may regenerate the roles
    dispatched after it even when it waits for nothing. `describe()` lists each skip with its
    reason, site and the instructions it dropped; the layer does not prove the skip safe.
    `ptx_check.check_tcgen05_sync` checks every
    intraprocedural PTX path of a compiled kernel for both fences and the teardown drain; it
    counts a guarded instruction as possibly skipped, and rejects calls without a summary.
    [`check_tmem_handoffs`](dropping-down.md#tmem-loads-and-stores-before-a-handoff) checks in-loop TMEM
    completion before a thread's mbarrier arrives, and
    [`check_cp_async_handoffs`](dropping-down.md#cpasync-copies-before-a-handoff) does so for `cp.async` copies. With `teardown_barrier=TMEM_TEARDOWN_BARRIER_ID` it also
    reports a `copy-drain` finding if a `tcgen05.cp` (SMEM to TMEM) has an issuer path to that
    rendezvous with no identifiable completion handoff. A `tcgen05.commit` by itself is not
    an observation of completion. See [what the PTX check recognizes](dropping-down.md#tmem-copy-completion-at-teardown);
    a clean result is not a proof of matched epochs across warps.

12. <a id="hardware-assumptions"></a>**Hardware assumptions.** Channels assume `tcgen05`
    completion orders MMA SMEM reads before later generic writes (PTX states this proxy ordering
    for `cp.async.bulk` and `wgmma`, not `tcgen05`). Cross-CTA generic-memory reuse (`work_cluster`
    `st.async` refills, multicast `Tma -> Threads/Warps`, and any channel with
    `remote_scope="cluster"`) uses paired cluster-scope remote releases
    (`mbarrier.arrive.release.cluster.shared::cluster`) and cluster-scope acquire waits
    (`mbarrier.try_wait.parity.acquire.cluster.shared::cta`). Buffered `Threads/Warps -> Umma`
    uses [SMEM-restricted cluster ordering](clusters.md#memory-scope) on FULL by default; it
    publishes only each writer CTA's own SMEM, not global memory. Its commit-only EMPTY side
    waits at CTA scope under the MMA reuse assumption. Cross-CTA channels that keep
    `remote_scope="cta"` (e.g. `Umma`/count-only handoffs) do not establish cross-CTA generic
    memory ordering and assume no generic read/write ordering is needed across CTAs.
    A producer tail on one relies on its wait only to observe that the arrival landed.
    `entry_sync=True` emits `barrier.cluster.arrive.relaxed` + `wait`, which pairs with
    `fence.mbarrier_init.release.cluster` to publish barrier initialization, not ordinary user
    SMEM written before `run_roles()`.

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
