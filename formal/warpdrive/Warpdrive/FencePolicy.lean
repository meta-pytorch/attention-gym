import Warpdrive.BulkModel
import Warpdrive.WarpReturn

/-! Which SMEM fences a managed channel derives, and what the derived fence buys on
the checked `Tma → Threads` ring.

* **Code binding.** `rules`, `defaultAccess`, `required`, `derived` transcribe
  `attn_gym/warpdrive/fences.py`; `Channel.fences` transcribes the method of that name in
  `channels.py` for derived (not overridden) values. Lean does not check the
  transcription; `FencePolicy.md` records an enumeration against the Python.
* **Model and ISA assumptions.** `Ring` reuses `TmaPhase` runs and the `Ptx94` interpretation.
  `ProxyLaws` (X1a, X1b of `OrderAudit.md`) stay hypotheses about PTX.

A refusal is a pair with no derivation in the bulk fragment, never a hardware execution.
Commit fences for `Umma` consumers are selected here but not interpreted. -/
namespace Warpdrive.FencePolicy

/-! ### Rule selection (`fences.py`) -/

inductive Agent where
  | threads | tma | umma
  deriving DecidableEq

structure Access where
  agent : Agent
  write : Bool
  deriving DecidableEq

inductive Storage where
  | smem | tmem
  deriving DecidableEq

/-- `FENCE_KINDS`, in order. -/
inductive Kind where
  | tmemStore | tmemLoad | smemAsync
  deriving DecidableEq

structure Rule where
  storage : Storage
  mine : List Access
  theirs : List Access
  kind : Kind

def rd : Access := ⟨.threads, false⟩
def wr : Access := ⟨.threads, true⟩

/-- `RULES`, in source order. -/
def rules : List Rule := [
  ⟨.smem, [wr], [⟨.umma, false⟩, ⟨.tma, false⟩], .smemAsync⟩,
  ⟨.smem, [rd, wr], [⟨.tma, true⟩], .smemAsync⟩,
  ⟨.tmem, [wr], [rd, wr, ⟨.umma, false⟩, ⟨.umma, true⟩], .tmemStore⟩,
  ⟨.tmem, [rd], [wr, ⟨.umma, true⟩], .tmemLoad⟩]

/-- Some rule of `matching_rules(storage, mine, theirs)` asks for `kind`. -/
def pairRequires (s : Storage) (k : Kind) (m t : Access) : Bool :=
  rules.any fun r => r.storage == s && r.mine.contains m && r.theirs.contains t && r.kind == k

/-- `required`: the kinds some pair asks for, in `FENCE_KINDS` order. -/
def required (s : Storage) (mine theirs : List Access) : List Kind :=
  [Kind.tmemStore, .tmemLoad, .smemAsync].filter fun k =>
    mine.any fun m => theirs.any fun t => pairRequires s k m t

inductive Mech where
  | threads | warps | tma | umma
  deriving DecidableEq

inductive Side where
  | producer | consumer
  deriving DecidableEq

/-- `default_access`. -/
def defaultAccess : Mech → Side → Access
  | .tma, _ => ⟨.tma, true⟩
  | .umma, _ => ⟨.umma, false⟩
  | _, .producer => wr
  | _, .consumer => rd

/-- What `derived_fences` reads from a channel. `consumers` lists the side's distinct
mechanisms; `smem` records a nonempty `buffers` mapping from `buffer=`. -/
structure Channel where
  producer : Mech
  consumers : List Mech
  smem : Bool
  external : Option Side := none

/-- `derived_fences`: `(commit_fence, release_fence)`. -/
def derived (c : Channel) : List Kind × List Kind :=
  let producer := [defaultAccess c.producer .producer]
  let consumers := c.consumers.map (defaultAccess · .consumer)
  if c.producer ≠ .tma ∧ c.smem = false then ([], []) else
    (if c.external = some .producer then [] else required .smem producer consumers,
     if c.external = some .consumer then [] else required .smem consumers producer)

/-- `Channel.fences` without overrides: an `Umma` consumer emits none. -/
def Channel.fences (c : Channel) : Side → Mech → List Kind
  | .producer, _ => (derived c).1
  | .consumer, .umma => []
  | .consumer, _ => (derived c).2

/-- The side's managed signal runs `fence.proxy.async` first. -/
def Channel.emits (c : Channel) (side : Side) (m : Mech) : Bool :=
  (c.fences side m).contains .smemAsync

/-- A generic access followed by a conflicting async-proxy access of the same SMEM.
`RULES` lists no UMMA write of SMEM: `tcgen05.mma` reads its SMEM operands. -/
def Crosses (m t : Access) : Prop :=
  m.agent = .threads ∧ t.agent ≠ .threads ∧ (m.write = true ∨ t.write = true) ∧ t ≠ ⟨.umma, true⟩

instance (m t : Access) : Decidable (Crosses m t) := by unfold Crosses; infer_instance

theorem mem_required {s : Storage} {k : Kind} {mine theirs : List Access} :
    k ∈ required s mine theirs ↔ ∃ m ∈ mine, ∃ t ∈ theirs, pairRequires s k m t = true := by
  cases k <;> simp [required]

/-- The SMEM rules are the generic → async conflicts, a UMMA write excepted. -/
theorem pairRequires_smem (m t : Access) :
    pairRequires .smem .smemAsync m t = true ↔ Crosses m t := by
  rcases m with ⟨_ | _ | _, _ | _⟩ <;> rcases t with ⟨_ | _ | _, _ | _⟩ <;> decide

theorem smem_kind {k : Kind} {m t : Access} (h : pairRequires .smem k m t = true) :
    k = .smemAsync := by
  cases k <;> first | rfl | (revert h; rcases m with ⟨_ | _ | _, _ | _⟩ <;>
    rcases t with ⟨_ | _ | _, _ | _⟩ <;> decide)

private theorem crosses_commit (p x : Mech) :
    Crosses (defaultAccess p .producer) (defaultAccess x .consumer) ↔
      (p = .threads ∨ p = .warps) ∧ (x = .umma ∨ x = .tma) := by
  cases p <;> cases x <;> decide

private theorem crosses_release (x p : Mech) :
    Crosses (defaultAccess x .consumer) (defaultAccess p .producer) ↔
      (x = .threads ∨ x = .warps) ∧ p = .tma := by
  cases p <;> cases x <;> decide

private theorem commit_core (p : Mech) (cs : List Mech) (valid : .tma ∉ cs) :
    .smemAsync ∈ required .smem [defaultAccess p .producer] (cs.map (defaultAccess · .consumer)) ↔
      (p = .threads ∨ p = .warps) ∧ .umma ∈ cs := by
  rw [mem_required]
  constructor
  · rintro ⟨m, hm, t, ht, req⟩
    obtain rfl := List.mem_singleton.mp hm
    obtain ⟨x, hx, rfl⟩ := List.mem_map.mp ht
    obtain ⟨hp, eq | eq⟩ := (crosses_commit p x).mp ((pairRequires_smem _ _).mp req)
    · exact ⟨hp, eq ▸ hx⟩
    · exact absurd (eq ▸ hx) valid
  · rintro ⟨hp, hx⟩
    exact ⟨_, List.mem_singleton.mpr rfl, _, List.mem_map.mpr ⟨_, hx, rfl⟩,
      (pairRequires_smem _ _).mpr ((crosses_commit p .umma).mpr ⟨hp, .inl rfl⟩)⟩

private theorem release_core (p : Mech) (cs : List Mech) :
    .smemAsync ∈ required .smem (cs.map (defaultAccess · .consumer)) [defaultAccess p .producer] ↔
      p = .tma ∧ (.threads ∈ cs ∨ .warps ∈ cs) := by
  rw [mem_required]
  constructor
  · rintro ⟨m, hm, t, ht, req⟩
    obtain rfl := List.mem_singleton.mp ht
    obtain ⟨x, hx, rfl⟩ := List.mem_map.mp hm
    obtain ⟨eq | eq, tma⟩ := (crosses_release x p).mp ((pairRequires_smem _ _).mp req)
    · exact ⟨tma, .inl (eq ▸ hx)⟩
    · exact ⟨tma, .inr (eq ▸ hx)⟩
  · rintro ⟨tma, hx | hx⟩
    · exact ⟨_, List.mem_map.mpr ⟨_, hx, rfl⟩, _, List.mem_singleton.mpr rfl,
        (pairRequires_smem _ _).mpr ((crosses_release .threads p).mpr ⟨.inl rfl, tma⟩)⟩
    · exact ⟨_, List.mem_map.mpr ⟨_, hx, rfl⟩, _, List.mem_singleton.mpr rfl,
        (pairRequires_smem _ _).mpr ((crosses_release .warps p).mpr ⟨.inr rfl, tma⟩)⟩

/-- A commit fence is derived exactly for generic writers publishing SMEM to an MMA.
`valid` is the constructor's "TMA is a producer mechanism" check. -/
theorem commit_iff (c : Channel) (valid : .tma ∉ c.consumers) :
    .smemAsync ∈ (derived c).1 ↔ c.external ≠ some .producer ∧ c.smem = true ∧
      (c.producer = .threads ∨ c.producer = .warps) ∧ .umma ∈ c.consumers := by
  simp only [derived]
  split
  · rename_i early; simp [early.2]
  · rename_i late
    dsimp only
    split
    · rename_i ext; simp [ext]
    · rename_i ext
      rw [commit_core _ _ valid]
      refine ⟨fun ⟨hp, hx⟩ => ⟨ext, ?_, hp, hx⟩, fun ⟨_, _, hp, hx⟩ => ⟨hp, hx⟩⟩
      cases stored : c.smem with
      | true => rfl
      | false => exact absurd ⟨by rcases hp with hp | hp <;> simp [hp], stored⟩ late

/-- A release fence is derived exactly for generic readers of a TMA-filled stage,
whether or not the channel declares SMEM storage. -/
theorem release_iff (c : Channel) :
    .smemAsync ∈ (derived c).2 ↔ c.external ≠ some .consumer ∧ c.producer = .tma ∧
      (.threads ∈ c.consumers ∨ .warps ∈ c.consumers) := by
  simp only [derived]
  split
  · rename_i early; simp [early.1]
  · dsimp only
    split
    · rename_i ext; simp [ext]
    · rename_i ext
      rw [release_core]
      exact ⟨fun h => ⟨ext, h⟩, fun h => h.2⟩

/-- No TMEM fence is ever derived: both defaults are SMEM proxy fences. -/
theorem derived_smem (c : Channel) {k : Kind} (h : k ∈ (derived c).1 ∨ k ∈ (derived c).2) :
    k = .smemAsync := by
  have pick {mine theirs} (mem : k ∈ required .smem mine theirs) : k = .smemAsync := by
    obtain ⟨_, _, _, _, req⟩ := mem_required.mp mem
    exact smem_kind req
  simp only [derived] at h
  split at h
  · simp at h
  · rcases h with h | h <;> dsimp only at h <;> split at h <;> first | exact pick h | simp at h

/-! ### The checked `Ring(2, Tma(8192), Threads)`

The policy derives no commit fence and one release fence. Both halves are tied to
edges of the existing `Ptx94` interpretation: publication is carried by the copy's own
completion (X1b) with no thread fence, and return needs the reading lane's fence (X1a).
The edges are recovered backwards from the reached endpoint of an admitted run. -/
namespace Ring
open TmaOrder TmaWitness Ptx94

/-- The witness channel. A TMA fill implies SMEM even without declared storage. -/
def channel : Channel := ⟨.tma, [.threads], false, none⟩

theorem policy : derived channel = ([], [.smemAsync]) ∧
    channel.emits .producer .tma = false ∧ channel.emits .consumer .threads = true := by decide

variable {es : List TmaPhase.Event} {state : TmaPhase.State} {stage : Fin 2}

private theorem fullOfArrive {g} (run : TmaPhase.Steps TmaPhase.initial es state)
    (seen : Seen stage es ⟨g,.arrive⟩) :
    Seen stage es ⟨g,.first⟩ ∧ Seen stage es ⟨g,.last⟩ ∧ Seen stage es ⟨g,.fullWait⟩ := by
  have last := (stepAt run (.readerArrives (fenced := true) g) seen).1
  have first := (stepAt run (.readLast (fenced := true) g) last).1
  exact ⟨first, last, (stepAt run (.readFirst (fenced := true) g) first).1⟩

/-- A reached fill names the issue, the issuer's EMPTY wait and the matched arrival. -/
private theorem refill {g} (run : TmaPhase.Steps TmaPhase.initial es state)
    (fill : Seen stage es ⟨g+1,.write⟩) : Seen stage es ⟨g,.arrive⟩ ∧
      SupportedStep true stage es ⟨g,.arrive⟩ ⟨g+1,.emptyWait⟩ ∧
      SupportedStep true stage es ⟨g+1,.emptyWait⟩ ⟨g+1,.issue⟩ ∧
      SupportedStep true stage es ⟨g+1,.issue⟩ ⟨g+1,.write⟩ := by
  obtain ⟨issue, effect⟩ := stepAt run (.issueWrite (fenced := true) _) fill
  obtain ⟨empty, wait⟩ := stepAt run (.refill _) issue
  obtain ⟨arrival, sync⟩ := stepAt run (.observeEmpty _) empty
  exact ⟨arrival, sync, wait, effect⟩

/-- A reached FULL wait names the observed completion and that copy's effect. -/
private theorem filled {f : Bool} {g} (run : TmaPhase.Steps TmaPhase.initial es state)
    (full : Seen stage es ⟨g,.fullWait⟩) : Seen stage es ⟨g,.write⟩ ∧
      SupportedStep f stage es ⟨g,.write⟩ ⟨g,.complete⟩ ∧
      SupportedStep f stage es ⟨g,.complete⟩ ⟨g,.fullWait⟩ := by
  obtain ⟨done, observed⟩ := stepAt run (.observeFull (fenced := f) _) full
  obtain ⟨write, completed⟩ := stepAt run (.writeComplete _) done
  exact ⟨write, completed, observed⟩

private theorem fullMono {g h} (run : TmaPhase.Steps TmaPhase.initial es state) (le : g ≤ h)
    (full : Seen stage es ⟨h,.fullWait⟩) : Seen stage es ⟨g,.fullWait⟩ := by
  induction le with
  | refl => exact full
  | step _ ih => exact ih (fullOfArrive run (refill run (filled (f := true) run full).1).1).2.2

private theorem arriveMono {g h} (run : TmaPhase.Steps TmaPhase.initial es state) (le : g ≤ h)
    (arrival : Seen stage es ⟨h,.arrive⟩) : Seen stage es ⟨g,.arrive⟩ := by
  rcases Nat.eq_or_lt_of_le le with rfl | lt
  · exact arrival
  · exact (refill run (filled (f := true) run (fullMono run lt (fullOfArrive run arrival).2.2)).1).1

private theorem readSeen {g} (r : Reader) (run : TmaPhase.Steps TmaPhase.initial es state)
    (arrival : Seen stage es ⟨g,.arrive⟩) : Seen stage es ⟨g,r.site⟩ := by
  obtain ⟨first, last, _⟩ := fullOfArrive run arrival
  cases r with | first => exact first | last => exact last

/-- The edges a reader → refill pair is ordered by. The fence is the reading lane's own,
after its read; the control path is program order and matched synchronization only. -/
structure ReturnEdges {i : Nat} (m : Interpretation es stage i) (g h : Nat) (r : Reader) :
    Prop where
  fenced : m.po ⟨g,r.site⟩ ⟨g,.fence⟩
  covers : m.covers ⟨g,.fence⟩
  leave : m.po ⟨g,.fence⟩ ⟨h,.arrive⟩
  observed : m.sync ⟨h,.arrive⟩ ⟨h+1,.emptyWait⟩
  issuer : m.po ⟨h+1,.emptyWait⟩ ⟨h+1,.issue⟩
  effect : m.issued ⟨h+1,.issue⟩ ⟨h+1,.write⟩

/-- The edges a fill → read pair is ordered by. No thread fence appears. -/
structure PublishEdges {i : Nat} (m : Interpretation es stage i) (g h : Nat) (r : Reader) :
    Prop where
  completed : m.completed ⟨g,.write⟩ ⟨g,.complete⟩
  observed : m.sync ⟨g,.complete⟩ ⟨g,.fullWait⟩
  reads : m.po ⟨g,.fullWait⟩ ⟨h,r.site⟩

/-- Every reached refill of generation `h+1` has the return edges from every earlier
read of the stage, not only the previous lap's. -/
theorem returnEdges {i g h} (r : Reader) (run : TmaPhase.Steps TmaPhase.initial es state)
    (m : Interpretation es stage i) (fill : Seen stage es ⟨h+1,.write⟩) (le : g ≤ h) :
    ReturnEdges m g h r := by
  obtain ⟨arrival, sync, wait, effect⟩ := refill run fill
  have returned := arriveMono run le arrival
  have fence : Seen stage es ⟨g,.fence⟩ := returned
  have read := readSeen r run returned
  have later : ReaderPO ⟨g,.fence⟩ ⟨h,.arrive⟩ := ⟨3, 4, rfl, rfl,
    (Nat.eq_or_lt_of_le le).elim (fun eq => .inr ⟨eq, by decide⟩) .inl⟩
  have own : ReaderPO ⟨g,r.site⟩ ⟨g,.fence⟩ := by
    cases r
    · exact ⟨1, 3, rfl, rfl, .inr ⟨rfl, by decide⟩⟩
    · exact ⟨2, 3, rfl, rfl, .inr ⟨rfl, by decide⟩⟩
  exact ⟨m.reader read fence own, m.sharedFence fence, m.reader fence arrival later,
    m.observeEmpty sync, m.issuer wait, m.issueEffect effect⟩

/-- A reached read is after the reading lane's own FULL wait of every generation up to
its own, in that lane's program order. -/
private theorem waited {g h} {r : Reader} (run : TmaPhase.Steps TmaPhase.initial es state)
    (read : Seen stage es ⟨h,r.site⟩) (le : g ≤ h) :
    Seen stage es ⟨g,.fullWait⟩ ∧ ReaderPO ⟨g,.fullWait⟩ ⟨h,r.site⟩ := by
  have first : Seen stage es ⟨h,.first⟩ := by
    cases r with
    | first => exact read
    | last => exact (stepAt run (.readLast (fenced := true) h) read).1
  refine ⟨fullMono run le (stepAt run (.readFirst (fenced := true) h) first).1, ?_⟩
  cases r
  · exact ⟨0, 1, rfl, rfl, (Nat.eq_or_lt_of_le le).elim (fun eq => .inr ⟨eq, by decide⟩) .inl⟩
  · exact ⟨0, 2, rfl, rfl, (Nat.eq_or_lt_of_le le).elim (fun eq => .inr ⟨eq, by decide⟩) .inl⟩

/-- Every reached read has the publication edges from every fill of the stage up to its own. -/
theorem publishEdges {i g h} {r : Reader} (run : TmaPhase.Steps TmaPhase.initial es state)
    (m : Interpretation es stage i) (read : Seen stage es ⟨h,r.site⟩) (le : g ≤ h) :
    PublishEdges m g h r := by
  obtain ⟨full, after⟩ := waited run read le
  obtain ⟨_, completed, observed⟩ := filled run full
  exact ⟨m.effectComplete completed, m.observeFull observed, m.reader full read after⟩

theorem ReturnEdges.causal {i g h r} {m : Interpretation es stage i} (e : ReturnEdges m g h r)
    (laws : ProxyLaws m) (cell : readsCell r i) : m.causal ⟨g,r.site⟩ ⟨h+1,.write⟩ :=
  laws.explicitProxy cell e.fenced e.covers
    (.tail (.tail (.single (.inl e.leave)) (.inr e.observed)) (.inl e.issuer)) e.effect

theorem PublishEdges.causal {i g h r} {m : Interpretation es stage i} (e : PublishEdges m g h r)
    (laws : ProxyLaws m) (cell : readsCell r i) : m.causal ⟨g,.write⟩ ⟨h,r.site⟩ :=
  laws.implicitProxy cell e.completed e.observed e.reads

/-- The inferred fences are enough, in both directions and with the direction fixed:
a read sees every fill up to its own generation, and precedes every later fill of the
cell. `recognized` binds the emitted PTX to the profile the policy derives. -/
theorem ordered {ptx i g h} {r : Reader}
    (recognized : WitnessDecode.decode ptx = some ⟨channel.emits .consumer .threads⟩)
    (run : TmaPhase.Steps TmaPhase.initial es state) (m : Interpretation es stage i)
    (laws : ProxyLaws m) (cell : readsCell r i) (le : g ≤ h) :
    ptx = WitnessDecode.render ⟨true⟩ ∧
    (Seen stage es ⟨h,r.site⟩ → m.causal ⟨g,.write⟩ ⟨h,r.site⟩) ∧
    (Seen stage es ⟨h+1,.write⟩ → m.causal ⟨g,r.site⟩ ⟨h+1,.write⟩) :=
  ⟨WitnessDecode.exact recognized,
    fun read => (publishEdges run m read le).causal laws cell,
    fun fill => (returnEdges r run m fill le).causal laws cell⟩

/-- What the release fence decides in the bulk fragment, with `f` the emitted profile.
Publication holds either way, so no commit fence is owed. The return direction holds
exactly when the reading lane fences: dropping the derived fence leaves every reached
read → refill pair of the cell without a derivation, on every admitted run. -/
theorem fenceDecides {i g h} {r : Reader} (f : Bool)
    (run : TmaPhase.Steps TmaPhase.initial es state) (cell : readsCell r i) (le : g ≤ h) :
    (Seen stage es ⟨h,r.site⟩ → BulkModel.Protected f stage es true i ⟨g,.write⟩ ⟨h,r.site⟩) ∧
    (Seen stage es ⟨h+1,.write⟩ →
      (BulkModel.Protected f stage es true i ⟨g,r.site⟩ ⟨h+1,.write⟩ ↔ f = true)) := by
  refine ⟨fun read => ?_, fun fill => ⟨fun p => ?_, fun on => ?_⟩⟩
  · obtain ⟨full, after⟩ := waited run read le
    obtain ⟨_, completed, observed⟩ := filled (f := f) run full
    exact .published rfl cell completed (.full observed) (.reader full read after)
  · have guard {a b} (p : BulkModel.Protected f stage es true i a b) :
        a.site ≠ .write → f = true := by
      cases p with | sameAsync | published => simp | returned on => exact fun _ => on
    exact guard p (by cases r <;> simp [Reader.site])
  · subst on
    exact (returnEdges r run (BulkModel.interpretation stage es i) fill le).causal
      (BulkModel.laws stage es i) cell

/-- `release_fence=()` on the same channel. The compiled override is recognized as the
unfenced profile. One executed wrap of stage zero contains the read of its last cell and
the refill; the pair is protected under the derived fence and has no derivation without it. -/
theorem skipped (override : List Kind) (dropped : .smemAsync ∉ override) :
    WitnessDecode.decode WitnessDecode.noFence = some ⟨override.contains .smemAsync⟩ ∧
    ∃ es state, TmaPhase.Steps TmaPhase.initial es state ∧ .readLast 0 ∈ es ∧ .write 2 ∈ es ∧
      BulkModel.Protected (channel.emits .consumer .threads) 0 es true 4095 ⟨0,.last⟩ ⟨1,.write⟩ ∧
      ¬ BulkModel.Protected (override.contains .smemAsync) 0 es true 4095 ⟨0,.last⟩ ⟨1,.write⟩ := by
  have off : override.contains .smemAsync = false := by simpa using dropped
  obtain ⟨es, state, run, _, last, refill, _⟩ := TmaPhase.reuseNonvacuous
  have fill : Seen 0 es ⟨1,.write⟩ := ⟨0, refill⟩
  have verdict (f : Bool) :=
    (fenceDecides (r := .last) (i := 4095) (g := 0) f run rfl (Nat.le_refl 0)).2 fill
  exact ⟨off ▸ WitnessDecode.noFenceDecoded, es, state, run, last, refill,
    (verdict _).mpr policy.2.2, off ▸ fun p => absurd ((verdict false).mp p) (by decide)⟩

end Ring

/-! ### `Tma → Warps`

The same derived release fence is the `fenced` premise of the warp-aggregated return.
Every lane fences before the full-mask `bar.warp.sync`; only the elected lane arrives. -/
namespace Warps

def channel : Channel := ⟨.tma, [.warps], false, none⟩

theorem policy : derived channel = ([], [.smemAsync]) ∧
    channel.emits .consumer .warps = true := by decide

/-- Every listed read of every lane, elected or not, reaches the refill through its own
fence. `WarpReturn.Ptx94.interpret` turns the certificate into an ordering under its laws. -/
theorem returned {warps : Nat} {reads : Fin warps → WarpReturn.Lane → Nat}
    {es : List (WarpReturn.Event warps)} {w l k}
    (run : WarpReturn.Run ⟨reads, channel.emits .consumer .warps⟩ es)
    (written : WarpReturn.Event.write ∈ es) (listed : k < reads w l) :
    WarpReturn.Certificate es w l k :=
  WarpReturn.readToRefill run policy.2 written listed

end Warps

end Warpdrive.FencePolicy
