import Warpdrive.TmemPlan

/-! Lifetime of one TMEM allocation under warpdrive's managed teardown
(`WarpSpecialized._tmem_teardown`, `_free_tmem` in `attn_gym/warpdrive/kernel.py`).

The machine interleaves events of one CTA with `.cta_group::1`. Its enabling conditions are
a reading of PTX 9.4 §9.7.18 (see ../TmemRetire.md): an asynchronous operation performs its
TMEM access at an unconstrained later point; `tcgen05.wait` returns only once the executing
thread's own loads (stores) are done; a commit's signal can be observed only once the
committer's earlier MMAs and copies are done; the named barrier counts arrivals, not names;
`tcgen05.dealloc` neither waits for nor cancels anything. `Rules` adds the checks warpdrive
is meant to establish. `safe` shows that a run passing them never performs an access outside
its own allocation; each mutant below drops one check and reaches such an access.

Not covered: pairs and clusters (`.cta_group::2`, the dealloc mbarrier), `tcgen05.shift`,
restricted commits, mbarrier phase matching (a signal ID stands for one barrier phase), the
SMEM operands of `mma`/`cp`, in-loop handoffs (`TmemLease`), and the extraction of events
from PTX. Instruction order within a thread is the trace order, so the thread-sync fences
have no force here. -/
namespace Warpdrive.TmemRetire

/-- An issuer of tcgen05 operations and one arrival at the rendezvous. -/
abbrev Thread := Nat

inductive Kind where
  | ld | st | mma | cp
  deriving DecidableEq, Repr

/-- Completion is tracked by `tcgen05.wait::ld`/`::st` (true) or by `tcgen05.commit` (false);
neither mechanism tracks the other's operations (§9.7.18.6.2.1). -/
def Kind.waited : Kind → Bool
  | .ld | .st => true
  | .mma | .cp => false

/-- `gen` is the allocation the operation addressed when it was issued. -/
structure Op where
  id : Nat
  gen : Nat
  issuer : Thread
  kind : Kind
  deriving DecidableEq, Repr

inductive Event where
  /-- `tcgen05.alloc` by the next owner of the columns: another CTA, since each relinquishes
  its permit after allocating. -/
  | alloc
  /-- Issue of an asynchronous operation; the machine numbers operations from 0. -/
  | issue (t : Thread) (k : Kind)
  /-- The operation's TMEM access, at any point after its issue. -/
  | effect (id : Nat)
  /-- `tcgen05.wait::ld`/`::st` by `t`. -/
  | wait (t : Thread) (k : Kind)
  /-- `tcgen05.commit` by `t` to one barrier phase. -/
  | commit (t : Thread) (signal : Nat)
  /-- A true wait by `t` on that barrier phase. -/
  | observe (t : Thread) (signal : Nat)
  /-- `tcgen05.fence::before_thread_sync`. -/
  | fence (t : Thread)
  /-- The arrival of `barrier.sync TMEM_TEARDOWN_BARRIER_ID, count`. -/
  | arrive (t : Thread)
  /-- The allocator's `barrier.sync` returns (followed by its `after_thread_sync`). -/
  | pass
  /-- `tcgen05.dealloc`. -/
  | dealloc
  deriving DecidableEq, Repr

/-- `users`: threads of the roles declared with `tmem: Tmem`. `count`: the rendezvous count. -/
structure Config where
  users : List Thread
  count : Nat
  allocator : Thread

/-- All that `safe` needs: the rendezvous cannot complete with a declared user missing. A
larger count is not unsafe, it only never completes, and `users` may repeat an ID. -/
abbrev Config.Counted (c : Config) : Prop := c.users.length ≤ c.count

/-- The configuration warpdrive builds. `distinct`: an ID names one physical thread, so one
ticket is one arrival (repeated IDs would also let one thread's wait stand for another's
operations). `exact`: `count` is the sum of the users' thread counts. `host`: `_tmem_allocator`
picks a warp of a `tmem: Tmem` role; one of its lanes stands for the warp. -/
structure Config.Enrolled (c : Config) : Prop where
  distinct : c.users.Nodup
  exact : c.count = c.users.length
  host : c.allocator ∈ c.users

theorem Config.Enrolled.counted {c : Config} (en : c.Enrolled) : c.Counted :=
  Nat.le_of_eq en.exact.symm

/-- The checks of the managed teardown; a mutant clears one. -/
structure Rules where
  /-- Only a declared user that has not yet arrived issues operations or arrives. -/
  declared : Bool
  /-- A thread arrives with none of its own loads or stores unwaited (`drain` in `ptx_check`). -/
  drain : Bool
  /-- A thread arrives with a before fence after its last issue (`before` in `ptx_check`). -/
  fence : Bool
  /-- At the dealloc every MMA and copy was committed by its issuer and that signal was
  observed by a declared user before its own arrival. -/
  matched : Bool
  /-- The dealloc follows the allocator's rendezvous. -/
  gate : Bool

def managed : Rules := ⟨true, true, true, true, true⟩

/-- `fence` is absent: the interleaving gives it no force, so `safe` cannot depend on it. -/
abbrev Rules.Checked (r : Rules) : Prop :=
  r.declared = true ∧ r.drain = true ∧ r.matched = true ∧ r.gate = true

/-- A performed access. `time` counts the accesses and deallocations before it. -/
structure Stamp where
  gen : Nat
  id : Nat
  time : Nat
  deriving DecidableEq, Repr

/-- `pending`, `signals`, `arrivals` and `live` are the modelled hardware. `unsettled`
(operations no check has yet placed before the rendezvous), `todo` (one ticket per declared
user) and `unfenced` belong to the checker. `stale`, `log` and `freed` record the outcome. -/
structure State where
  live : Option Nat
  next : Nat
  ops : Nat
  pending : List Op
  unsettled : List Op
  signals : List (Nat × Thread × Nat)
  todo : List Thread
  unfenced : List Thread
  arrivals : Nat
  joined : Bool
  passed : Bool
  stale : Bool
  log : List Stamp
  freed : List (Nat × Nat)
  deriving DecidableEq, Repr

def State.now (s : State) : Nat := s.log.length + s.freed.length

def start (c : Config) : State :=
  ⟨none, 0, 0, [], [], [], c.users, [], 0, false, false, false, [], []⟩

def owes (t : Thread) (k : Kind) (op : Op) : Bool := op.issuer == t && op.kind == k

def ownAccess (t : Thread) (op : Op) : Bool := op.issuer == t && op.kind.waited

/-- What a commit by `t` tracks: its MMAs and copies issued before it, not loads or stores
and not another thread's operations (§9.7.18.12.1). -/
def tracked (t : Thread) (cut : Nat) (op : Op) : Bool :=
  op.issuer == t && !op.kind.waited && decide (op.id < cut)

/-- `none`: the instruction blocks here, a check rejects the event, or the event is outside
the model (issue without an allocation, a second commit to one barrier phase). An access
outside its allocation is never blocked; it sets `stale`. -/
def step (r : Rules) (c : Config) (s : State) : Event → Option State
  | .alloc =>
    if s.live.isSome then none else
    some { s with live := some s.next, next := s.next + 1, todo := c.users, unfenced := [],
                  arrivals := 0, joined := false, passed := false }
  | .issue t k =>
    match s.live with
    | none => none
    | some g =>
      if r.declared = true ∧ t ∉ s.todo then none else
      some { s with ops := s.ops + 1, pending := ⟨s.ops, g, t, k⟩ :: s.pending,
                    unsettled := ⟨s.ops, g, t, k⟩ :: s.unsettled, unfenced := t :: s.unfenced }
  | .effect id =>
    match s.pending.find? (·.id == id) with
    | none => none
    | some op =>
      some { s with pending := s.pending.erase op, stale := s.stale || s.live != some op.gen,
                    log := ⟨op.gen, op.id, s.now⟩ :: s.log }
  | .wait t k =>
    if k.waited = false ∨ s.pending.any (owes t k) = true then none else
    some { s with unsettled := s.unsettled.filter (!owes t k ·) }
  | .commit t signal =>
    if s.signals.any (·.1 == signal) then none else
    some { s with signals := (signal, t, s.ops) :: s.signals }
  | .observe u signal =>
    match s.signals.find? (·.1 == signal) with
    | none => none
    | some (_, t, cut) =>
      if s.pending.any (tracked t cut) then none else
      -- Only a user that still owes its arrival places the completion before the rendezvous.
      some (if u ∈ s.todo then { s with unsettled := s.unsettled.filter (!tracked t cut ·) } else s)
  | .fence t => some { s with unfenced := s.unfenced.filter (· != t) }
  | .arrive t =>
    if (r.declared = true ∧ t ∉ s.todo) ∨ (r.drain = true ∧ s.unsettled.any (ownAccess t) = true)
        ∨ (r.fence = true ∧ t ∈ s.unfenced) then none else
    some { s with todo := s.todo.erase t, arrivals := s.arrivals + 1,
                  joined := s.joined || t == c.allocator }
  | .pass =>
    if s.joined = true ∧ c.count ≤ s.arrivals then some { s with passed := true } else none
  | .dealloc =>
    match s.live with
    | none => none
    | some g =>
      if (r.gate = true ∧ s.passed = false)
          ∨ (r.matched = true ∧ s.unsettled.any (!·.kind.waited) = true) then none else
      some { s with live := none, freed := (g, s.now) :: s.freed }

def run (r : Rules) (c : Config) : State → List Event → Option State
  | s, [] => some s
  | s, e :: es => (step r c s e).bind (run r c · es)

/-- `covered` holds under any rules: a wait or an observation removes only finished operations.
The rest needs the checks. `tickets` is the arrival accounting of `Barrier.Arrivals`; `distinct`
and `host` only matter for an `Enrolled` configuration. -/
structure Inv (c : Config) (s : State) : Prop where
  covered : ∀ op ∈ s.pending, op ∈ s.unsettled
  current : ∀ op ∈ s.unsettled, s.live = some op.gen
  owner : ∀ op ∈ s.unsettled, op.kind.waited = true → op.issuer ∈ s.todo
  tickets : s.todo.length + s.arrivals = c.users.length
  quorum : s.passed = true → c.count ≤ s.arrivals
  fresh : s.stale = false
  newest : ∀ g, s.live = some g → g + 1 = s.next
  past : ∀ e ∈ s.log, e.time < s.now ∧ e.gen < s.next
  retired : ∀ p ∈ s.freed, p.2 < s.now ∧ p.1 < s.next ∧ ∀ g, s.live = some g → p.1 < g
  apart : ∀ e ∈ s.log, ∀ p ∈ s.freed, (e.gen ≤ p.1 → e.time < p.2) ∧ (p.1 < e.gen → p.2 < e.time)
  distinct : c.users.Nodup → s.todo.Nodup
  host : c.allocator ∈ c.users → c.allocator ∈ s.todo ∨ s.joined = true

theorem start_inv (c : Config) : Inv c (start c) := by
  constructor <;> simp [start, State.now]

theorem step_inv {r : Rules} {c : Config} {s s' : State} {e : Event} (ok : r.Checked)
    (wf : c.Counted) (inv : Inv c s) (h : step r c s e = some s') : Inv c s' := by
  obtain ⟨declared, drain, matched, gate⟩ := ok
  cases e with
  | alloc =>
    simp only [step] at h
    split at h
    · cases h
    · rename_i dead
      cases h
      have none : s.live = none := by simpa using dead
      have empty : ∀ op, op ∉ s.unsettled := fun op mem => by
        have := inv.current op mem; rw [none] at this; cases this
      exact { inv with
        current := fun op mem => (empty op mem).elim
        owner := fun op mem => (empty op mem).elim
        tickets := by simp
        quorum := by simp
        newest := by simp
        past := fun e mem => ⟨(inv.past e mem).1, Nat.lt_succ_of_lt (inv.past e mem).2⟩
        retired := fun p mem => ⟨(inv.retired p mem).1, Nat.lt_succ_of_lt (inv.retired p mem).2.1,
          fun g eq => by cases eq; exact (inv.retired p mem).2.1⟩
        distinct := fun h => h
        host := Or.inl }
  | issue t k =>
    simp only [step] at h
    split at h
    · cases h
    · rename_i g live
      split at h
      · cases h
      · rename_i allowed
        cases h
        have member : t ∈ s.todo := by simpa [declared] using allowed
        exact { inv with
          covered := fun op mem => by
            rcases List.mem_cons.mp mem with rfl | old
            · exact List.mem_cons_self ..
            · exact List.mem_cons_of_mem _ (inv.covered op old)
          current := fun op mem => by
            rcases List.mem_cons.mp mem with rfl | old
            · exact live
            · exact inv.current op old
          owner := fun op mem w => by
            rcases List.mem_cons.mp mem with rfl | old
            · exact member
            · exact inv.owner op old w }
  | effect id =>
    simp only [step] at h
    split at h
    · cases h
    · rename_i op found
      cases h
      have live := inv.current op (inv.covered op (List.mem_of_find?_eq_some found))
      have top := inv.newest _ live
      exact { inv with
        covered := fun x mem => inv.covered x (List.mem_of_mem_erase mem)
        fresh := by simp [inv.fresh, live]
        past := fun e mem => by
          rcases List.mem_cons.mp mem with rfl | old
          · exact ⟨by simp [State.now], by show op.gen < s.next; omega⟩
          · have := inv.past e old
            exact ⟨by simp [State.now] at *; omega, this.2⟩
        retired := fun p mem => by
          have := inv.retired p mem
          exact ⟨by simp [State.now] at *; omega, this.2⟩
        apart := fun e mem p free => by
          rcases List.mem_cons.mp mem with rfl | old
          · have gone := inv.retired p free
            have := gone.2.2 _ live
            exact ⟨fun le => by simp at le; omega, fun _ => gone.1⟩
          · exact inv.apart e old p free }
  | wait t k =>
    simp only [step] at h
    split at h
    · cases h
    · rename_i idle
      cases h
      have idle : ∀ op ∈ s.pending, owes t k op = false := by
        intro op mem
        cases owed : owes t k op
        · rfl
        · exact (idle (Or.inr (List.any_eq_true.mpr ⟨op, mem, owed⟩))).elim
      exact { inv with
        covered := fun op mem => List.mem_filter.mpr ⟨inv.covered op mem, by simp [idle op mem]⟩
        current := fun op mem => inv.current op (List.mem_filter.mp mem).1
        owner := fun op mem => inv.owner op (List.mem_filter.mp mem).1 }
  | commit t signal =>
    simp only [step] at h
    split at h
    · cases h
    · cases h; exact { inv with }
  | observe u signal =>
    simp only [step] at h
    split at h
    · cases h
    · rename_i t cut found
      split at h
      · cases h
      · rename_i done
        cases h
        split
        · have done : ∀ op ∈ s.pending, tracked t cut op = false := by
            intro op mem
            cases busy : tracked t cut op
            · rfl
            · exact (done (List.any_eq_true.mpr ⟨op, mem, busy⟩)).elim
          exact { inv with
            covered := fun op mem =>
              List.mem_filter.mpr ⟨inv.covered op mem, by simp [done op mem]⟩
            current := fun op mem => inv.current op (List.mem_filter.mp mem).1
            owner := fun op mem => inv.owner op (List.mem_filter.mp mem).1 }
        · exact inv
  | fence t => simp only [step] at h; cases h; exact { inv with }
  | arrive t =>
    simp only [step] at h
    split at h
    · cases h
    · rename_i allowed
      cases h
      have member : t ∈ s.todo := by
        apply Classical.byContradiction; intro out; exact allowed (Or.inl ⟨declared, out⟩)
      have clean : ∀ op ∈ s.unsettled, ownAccess t op = false := by
        intro op mem
        cases own : ownAccess t op
        · rfl
        · exact (allowed (Or.inr (Or.inl ⟨drain, List.any_eq_true.mpr ⟨op, mem, own⟩⟩))).elim
      exact { inv with
        owner := fun op mem w => by
          have ne : op.issuer ≠ t := fun eq => by
            have := clean op mem; simp [ownAccess, eq, w] at this
          exact (List.mem_erase_of_ne ne).mpr (inv.owner op mem w)
        tickets := by
          have := inv.tickets
          have := List.length_pos_of_mem member
          simp only [List.length_erase_of_mem member]; omega
        quorum := fun p => Nat.le_succ_of_le (inv.quorum p)
        distinct := fun h => (inv.distinct h).erase t
        host := fun h => by
          by_cases eq : c.allocator = t
          · exact Or.inr (by simp [eq])
          · rcases inv.host h with mem | joined
            · exact Or.inl ((List.mem_erase_of_ne eq).mpr mem)
            · exact Or.inr (by simp [joined]) }
  | pass =>
    simp only [step] at h
    split at h
    · rename_i reached
      cases h; exact { inv with quorum := fun _ => reached.2 }
    · cases h
  | dealloc =>
    simp only [step] at h
    split at h
    · cases h
    · rename_i g live
      split at h
      · cases h
      · rename_i allowed
        cases h
        have passed : s.passed = true := by
          cases p : s.passed
          · exact (allowed (Or.inl ⟨gate, p⟩)).elim
          · rfl
        have access : ∀ op ∈ s.unsettled, op.kind.waited = true := by
          intro op mem
          cases w : op.kind.waited
          · exact (allowed (Or.inr ⟨matched, List.any_eq_true.mpr ⟨op, mem, by simp [w]⟩⟩)).elim
          · rfl
        have nobody : s.todo = [] := by
          have := inv.quorum passed
          have := inv.tickets
          unfold Config.Counted at wf
          exact List.length_eq_zero_iff.mp (by omega)
        have empty : ∀ op, op ∉ s.unsettled := fun op mem => by
          have := inv.owner op mem (access op mem); simp [nobody] at this
        have top := inv.newest g live
        exact { inv with
          current := fun op mem => (empty op mem).elim
          newest := by simp
          past := fun e mem => by
            have := inv.past e mem
            exact ⟨by simp [State.now] at *; omega, this.2⟩
          retired := fun p mem => by
            rcases List.mem_cons.mp mem with rfl | old
            · exact ⟨by simp [State.now], by show g < s.next; omega, by simp⟩
            · have := inv.retired p old
              exact ⟨by simp [State.now] at *; omega, this.2.1, by simp⟩
          apart := fun e mem p free => by
            rcases List.mem_cons.mp free with rfl | old
            · have := inv.past e mem
              exact ⟨fun _ => this.1, fun lt => by simp at lt; omega⟩
            · exact inv.apart e mem p old }

theorem run_inv {r : Rules} {c : Config} (ok : r.Checked) (wf : c.Counted) :
    ∀ {es : List Event} {s s' : State}, Inv c s → run r c s es = some s' → Inv c s' := by
  intro es
  induction es with
  | nil => intro s s' inv h; cases h; exact inv
  | cons e es ih =>
    intro s s' inv h
    simp only [run] at h
    cases next : step r c s e with
    | none => simp [next] at h
    | some mid => rw [next] at h; exact ih (step_inv ok wf inv next) h

/-- A run that passes the checks never performs a TMEM access outside its own allocation:
neither after the dealloc nor into the next owner's columns. -/
theorem safe {r : Rules} {c : Config} {es : List Event} {s : State} (ok : r.Checked)
    (wf : c.Counted) (h : run r c (start c) es = some s) : s.stale = false :=
  (run_inv ok wf (start_inv c) h).fresh

/-- Whenever the columns are free, in particular right after a checked dealloc and at
every later alloc, no operation is outstanding. -/
theorem quiescent {r : Rules} {c : Config} {es : List Event} {s : State} (ok : r.Checked)
    (wf : c.Counted) (h : run r c (start c) es = some s) (dead : s.live = none) :
    s.pending = [] := by
  have inv := run_inv ok wf (start_inv c) h
  apply List.eq_nil_iff_forall_not_mem.mpr
  intro op mem
  have := inv.current op (inv.covered op mem)
  rw [dead] at this; cases this

def timeline : Order Nat := ⟨(· < ·), Nat.lt_trans, Nat.lt_irrefl⟩

/-- The dealloc of owner `g` is the retirement cut that `Separation.reuse` asks for: every access
of `g` precedes it and every access of a later owner follows it, whatever cells they touch.
`stamp` names the performed access behind each effect of the caller's memory model. -/
theorem reclaim {E C : Type} (m : Memory E C Nat) (stamp : E → Stamp)
    (timed : ∀ e, m.point e = (stamp e).time) {r : Rules} {c : Config} {es : List Event}
    {s : State} (ok : r.Checked) (wf : c.Counted) (h : run r c (start c) es = some s)
    {g g' d : Nat} (lt : g < g') (cut : (g, d) ∈ s.freed) :
    Separation (m := m) (o := timeline) (fun e => stamp e ∈ s.log ∧ (stamp e).gen = g)
      (fun e => stamp e ∈ s.log ∧ (stamp e).gen = g') := by
  have inv := run_inv ok wf (start_inv c) h
  refine .reuse d (fun a ⟨mem, eq⟩ => ?_) (fun b ⟨mem, eq⟩ => ?_)
  · show m.point a < d
    rw [timed]; exact (inv.apart _ mem _ cut).1 (Nat.le_of_eq eq)
  · show d < m.point b
    rw [timed]; exact (inv.apart _ mem _ cut).2 (by show g < (stamp b).gen; omega)

/-- Two owners of the same columns compose: each owner's own conflicts are its lease proof's
business (`TmemLease.slotSafe`), and the cut orders every pair across the reallocation. -/
theorem owners {E C : Type} (m : Memory E C Nat) (stamp : E → Stamp)
    (timed : ∀ e, m.point e = (stamp e).time) {r : Rules} {c : Config} {es : List Event}
    {s : State} (ok : r.Checked) (wf : c.Counted) (h : run r c (start c) es = some s)
    {g g' d : Nat} (lt : g < g') (cut : (g, d) ∈ s.freed)
    (old : RaceFree m timeline (fun e => stamp e ∈ s.log ∧ (stamp e).gen = g))
    (new : RaceFree m timeline (fun e => stamp e ∈ s.log ∧ (stamp e).gen = g')) :
    RaceFree m timeline (fun e => (stamp e ∈ s.log ∧ (stamp e).gen = g) ∨
      (stamp e ∈ s.log ∧ (stamp e).gen = g')) :=
  compose old new (reclaim m stamp timed ok wf h lt cut)

/-- The rendezvous completes only after every declared user has arrived. -/
theorem complete {r : Rules} {c : Config} {es : List Event} {s : State} (ok : r.Checked)
    (wf : c.Counted) (h : run r c (start c) es = some s) (passed : s.passed = true) :
    s.todo = [] := by
  have inv := run_inv ok wf (start_inv c) h
  have := inv.quorum passed
  have := inv.tickets
  unfold Config.Counted at wf
  exact List.length_eq_zero_iff.mp (by omega)

/-- With distinct IDs a thread arrives once per owner: its ticket is gone, so `declared` admits
neither a second arrival nor a later issue from it. -/
theorem once {r : Rules} {c : Config} {es : List Event} {s s' : State} {t : Thread}
    (ok : r.Checked) (en : c.Enrolled) (h : run r c (start c) es = some s)
    (arrived : step r c s (.arrive t) = some s') : t ∉ s'.todo := by
  have inv := run_inv ok en.counted (start_inv c) h
  simp only [step] at arrived
  split at arrived
  · cases arrived
  · cases arrived; exact (inv.distinct en.distinct).not_mem_erase

/-- With the exact count and the allocator among the users, the last arrival is what lets
the allocator through: nothing else is owed before the dealloc's own checks. -/
theorem rendezvous {r : Rules} {c : Config} {es : List Event} {s : State} (ok : r.Checked)
    (en : c.Enrolled) (h : run r c (start c) es = some s) (all : s.todo = []) :
    step r c s .pass = some { s with passed := true } := by
  have inv := run_inv ok en.counted (start_inv c) h
  have joined : s.joined = true := by simpa [all] using inv.host en.host
  have count : c.count ≤ s.arrivals := by
    have := inv.tickets; have := en.exact; simp [all] at *; omega
  simp [step, joined, count]

/-- `safe`, `quiescent` and `complete` for the configuration warpdrive builds. -/
theorem retire {r : Rules} {c : Config} {es : List Event} {s : State} (ok : r.Checked)
    (en : c.Enrolled) (h : run r c (start c) es = some s) :
    s.stale = false ∧ (s.live = none → s.pending = []) ∧ (s.passed = true → s.todo = []) :=
  ⟨safe ok en.counted h, quiescent ok en.counted h, complete ok en.counted h⟩

/-! ## Executions -/

/-- `some true`: admitted, and an access landed outside its allocation. `none`: not admitted. -/
def verdict (r : Rules) (c : Config) (es : List Event) : Option Bool :=
  (run r c (start c) es).map (·.stale)

/-- With one check dropped the schedule is admitted and goes stale; the managed checks
refuse it. A statement about this machine, not an observed hardware failure. -/
def Escapes (r : Rules) (c : Config) (es : List Event) : Prop :=
  verdict r c es = some true ∧ verdict managed c es = none

instance (r : Rules) (c : Config) (es : List Event) : Decidable (Escapes r c es) :=
  inferInstanceAs (Decidable (_ ∧ _))

/-- Thread 0 allocates and loads, 1 issues MMAs, 2 consumes them. Thread 9 is a bystander
(FA4's `load` or `epilogue`: no `tmem: Tmem`, not counted). -/
def demo : Config := ⟨[0, 1, 2], 3, 0⟩

theorem demoEnrolled : demo.Enrolled := ⟨by decide, rfl, by decide⟩

/-- Two owners of the columns. Operations 0 to 2 finish in reverse issue order and operation 3
only after two other threads have arrived. Thread 1 issues no load or store and skips both
waits (`skip_teardown_drain`); thread 2 observes the commit before it arrives. -/
def twoOwners : List Event :=
  [.alloc, .issue 0 .ld, .issue 0 .st, .issue 1 .mma, .issue 2 .ld, .commit 1 7,
   .effect 2, .effect 1, .effect 0, .observe 2 7,
   .wait 0 .ld, .wait 0 .st, .fence 0, .arrive 0, .fence 1, .arrive 1,
   .effect 3, .wait 2 .ld, .fence 2, .arrive 2, .pass, .dealloc,
   .alloc, .issue 2 .st, .effect 4, .wait 2 .st, .fence 2, .arrive 2, .arrive 0, .arrive 1,
   .pass, .dealloc]

/-- Both owners retire with nothing outstanding; owner 0's accesses (times 0 to 3) precede its
dealloc (4), which precedes owner 1's access (5). -/
example : (run managed demo (start demo) twoOwners).map
      (fun s => (s.live, s.pending, s.stale)) = some (none, [], false) ∧
    (run managed demo (start demo) twoOwners).map (fun s => (s.log, s.freed)) =
      some ([⟨1, 4, 5⟩, ⟨0, 3, 3⟩, ⟨0, 0, 2⟩, ⟨0, 1, 1⟩, ⟨0, 2, 0⟩], [(1, 6), (0, 4)]) := by
  decide

/-- The completion mechanisms block: a wait while the thread's load is outstanding, and an
observation while the committer's MMA is. -/
example : verdict managed demo [.alloc, .issue 2 .ld, .wait 2 .ld] = none ∧
    verdict managed demo [.alloc, .issue 1 .mma, .commit 1 7, .observe 2 7] = none ∧
    verdict managed demo [.alloc, .issue 1 .mma, .commit 1 7, .effect 0, .observe 2 7] =
      some false := by decide

/-- `fence` is checked by `managed` but carries no weight in this machine. -/
example : ({ managed with fence := false } : Rules).Checked ∧
    verdict { managed with fence := false } demo
      [.alloc, .issue 2 .st, .effect 0, .wait 2 .st, .arrive 2, .arrive 0, .arrive 1, .pass,
       .dealloc] = some false := by decide

/-! ### Mutants: one check dropped, one stale access -/

/-- Wrong wait kind: `wait::ld` does not complete a store. -/
example : Escapes { managed with drain := false } demo
    [.alloc, .issue 2 .st, .wait 2 .ld, .fence 2, .arrive 2, .arrive 0, .arrive 1, .pass,
     .dealloc, .effect 0] := by decide

/-- Wrong issuer: the allocator cannot complete another thread's load after the rendezvous. -/
example : Escapes { managed with drain := false } demo
    [.alloc, .issue 2 .ld, .fence 2, .arrive 2, .arrive 1, .arrive 0, .pass, .wait 0 .ld,
     .wait 0 .st, .dealloc, .effect 0] := by decide

/-- A commit and its observation do not complete a load. -/
example : Escapes { managed with drain := false } demo
    [.alloc, .issue 1 .ld, .commit 1 7, .observe 2 7, .fence 1, .arrive 1, .arrive 0, .arrive 2,
     .pass, .dealloc, .effect 0] := by decide

/-- Early dealloc: the allocator drained itself and did not wait for the rendezvous. -/
example : Escapes { managed with gate := false } demo
    [.alloc, .issue 2 .st, .wait 0 .ld, .wait 0 .st, .fence 0, .arrive 0, .dealloc,
     .effect 0] := by decide

/-- Missing participant: a thread that uses TMEM without being declared never joins. -/
example : Escapes { managed with declared := false } demo
    [.alloc, .issue 9 .ld, .arrive 0, .arrive 1, .arrive 2, .pass, .dealloc, .effect 0] := by
  decide

/-- Missing participant: the barrier counts, so a bystander's arrival stands in for user 2. -/
example : Escapes { managed with declared := false } demo
    [.alloc, .issue 2 .st, .arrive 9, .arrive 0, .arrive 1, .pass, .dealloc, .effect 0] := by
  decide

/-- Missing participant: a count one short passes every check of `managed`, so `Counted` is a
premise of `safe` in its own right. With the right count the rendezvous does not complete. -/
example : let short : Config := ⟨[0, 1, 2], 2, 0⟩
    let es : List Event :=
      [.alloc, .issue 2 .st, .arrive 0, .arrive 1, .pass, .dealloc, .effect 0]
    ¬ short.Counted ∧ verdict managed short es = some true ∧ verdict managed demo es = none := by
  decide

/-! ### Configurations that are `Counted` but not `Enrolled`: safe, and wrong -/

/-- Repeated ID: the length matches the count, so `safe` applies, but the two tickets are one
thread. With one arrival per thread the rendezvous never completes; the run that does
complete has thread 0 arrive, issue a store and arrive again. -/
example : let twice : Config := ⟨[0, 0], 2, 0⟩
    twice.Counted ∧ twice.count = twice.users.length ∧ ¬ twice.users.Nodup ∧
      verdict managed twice [.alloc, .arrive 0, .pass] = none ∧
      verdict managed twice [.alloc, .arrive 0, .issue 0 .st, .effect 0, .wait 0 .st, .fence 0,
        .arrive 0, .pass, .dealloc] = some false := by decide

/-- Overcount: every user has arrived and the allocator still waits, so the columns are
never freed. The exact count lets it through. -/
example : let over : Config := ⟨[0, 1, 2], 4, 0⟩
    let es : List Event := [.alloc, .arrive 0, .arrive 1, .arrive 2, .pass]
    over.Counted ∧ over.count ≠ over.users.length ∧ verdict managed over es = none ∧
      verdict managed demo es = some false := by decide

/-- An allocator outside the users never joins the rendezvous it waits on. -/
example : let outside : Config := ⟨[0, 1, 2], 3, 9⟩
    outside.Counted ∧ outside.allocator ∉ outside.users ∧
      verdict managed outside [.alloc, .arrive 9] = none ∧
      verdict managed outside [.alloc, .arrive 0, .arrive 1, .arrive 2, .pass] = none := by decide

/-- Orphaned commit: nobody observes the signal (`copy-drain` in `ptx_check`, for copies). -/
example : Escapes { managed with matched := false } demo
    [.alloc, .issue 1 .mma, .commit 1 7, .fence 1, .arrive 1, .arrive 0, .arrive 2, .pass,
     .dealloc, .effect 0] := by decide

/-- A bystander's observation proves completion in the schedule where it happens to come
first, and nothing in the schedule where the dealloc overtakes it: each thread runs the same
program in both. The managed checks refuse both. -/
example : let seen : List Event :=
      [.alloc, .issue 1 .mma, .commit 1 7, .effect 0, .observe 9 7, .fence 1, .arrive 1,
       .arrive 0, .arrive 2, .pass, .dealloc]
    let overtaken : List Event :=
      [.alloc, .issue 1 .mma, .commit 1 7, .fence 1, .arrive 1, .arrive 0, .arrive 2, .pass,
       .dealloc, .effect 0, .observe 9 7]
    verdict { managed with matched := false } demo seen = some false ∧
      verdict managed demo seen = none ∧
      Escapes { managed with matched := false } demo overtaken := by decide

/-- Wrong phase: user 2 observed the commit before the last MMA, not the one after it. -/
example : Escapes { managed with matched := false } demo
    [.alloc, .issue 1 .mma, .commit 1 7, .effect 0, .observe 2 7, .issue 1 .mma, .commit 1 8,
     .fence 1, .arrive 1, .arrive 0, .arrive 2, .pass, .dealloc, .effect 1] := by decide

/-- Wrong committer: a commit tracks the operations of the thread that executes it. -/
example : Escapes { managed with matched := false } demo
    [.alloc, .issue 1 .cp, .commit 0 7, .observe 2 7, .fence 1, .arrive 1, .arrive 0, .arrive 2,
     .pass, .dealloc, .effect 0] := by decide

/-- Wrong mechanism: neither wait completes a copy. -/
example : Escapes { managed with matched := false } demo
    [.alloc, .issue 1 .cp, .wait 1 .ld, .wait 1 .st, .fence 1, .arrive 1, .arrive 0, .arrive 2,
     .pass, .dealloc, .effect 0] := by decide

/-- Reallocation: owner 0's store lands at time 1, after its release at time 0, in columns
that owner 1 now holds. This is the pair `reclaim` orders. -/
example : (run { managed with gate := false } demo (start demo)
    [.alloc, .issue 2 .st, .dealloc, .alloc, .effect 0]).map
    (fun s => (s.live, s.stale, s.log, s.freed)) = some (some 1, true, [⟨0, 0, 1⟩], [(0, 0)]) := by
  decide

/-! ## FA4 forward, default build

Counts and instruction order are those of the captured PTX (../TmemRetire.md). That its MMA
commits are observed as `fa4Body` assumes is taken from the source, not from the binary. -/

/-- The exit of every `tmem: Tmem` role: `wait::ld`, `wait::st`, `before_thread_sync`,
`barrier.sync 2, count`. -/
def exit (t : Thread) : List Event := [.wait t .ld, .wait t .st, .fence t, .arrive t]

def teardown (c : Config) : List Event := c.users.flatMap exit ++ [.pass, .dealloc]

/-- Warps 0 to 12 (softmax[0], softmax[1], correction, mma) are the TMEM users: 416 threads,
the count of `barrier.sync 2, 416`. Warp 1 allocates and frees. -/
def fa4 : Config := ⟨List.range 416, 416, 32⟩

private theorem rangeEnrolled (n a : Nat) (h : a < n) : Config.Enrolled ⟨List.range n, n, a⟩ :=
  ⟨List.nodup_range, List.length_range.symm, List.mem_range.mpr h⟩

theorem fa4Enrolled : fa4.Enrolled := rangeEnrolled 416 32 (by decide)

/-- The 512 columns of `tcgen05.alloc` and `tcgen05.dealloc` are the plan's. -/
theorem fa4Columns : TmemPlan.FA4.plan.allocCols = some 512 := TmemPlan.FA4.resolves.2.2.2

/-- One lane each of mma (384), softmax[0] (0) and correction (256). The softmax lane's store
is completed in the loop (`release_fence="tmem_store"`); its load (operation 1) is not. -/
def fa4Body : List Event :=
  [.alloc, .issue 384 .mma, .commit 384 0, .effect 0, .observe 0 0, .issue 0 .ld, .issue 0 .st,
   .effect 2, .wait 0 .st, .fence 0, .issue 384 .mma, .commit 384 1, .effect 3, .observe 256 1,
   .issue 256 .st, .effect 4, .wait 256 .st, .fence 256]

/-- All 416 exits, then the dealloc. The teardown `wait::ld` is what completes the softmax
load: it blocks until the access is done. -/
example : (run managed fa4 (start fa4) (fa4Body ++ .effect 1 :: teardown fa4)).map
      (fun s => (s.live, s.pending, s.stale, s.freed)) = some (none, [], false, [(0, 5)]) ∧
    verdict managed fa4 (fa4Body ++ teardown fa4) = none := by
  decide +kernel

/-- Deleting that `wait::ld` lets the load land after the dealloc. Deleting the same lane's
teardown `wait::st` changes nothing: the in-loop wait already follows its last store. -/
example : Escapes { managed with drain := false } fa4
      (fa4Body ++ (teardown fa4).erase (.wait 0 .ld) ++ [.effect 1]) ∧
    verdict managed fa4 (fa4Body ++ .effect 1 :: (teardown fa4).erase (.wait 0 .st)) =
      some false := by
  decide +kernel

end Warpdrive.TmemRetire
