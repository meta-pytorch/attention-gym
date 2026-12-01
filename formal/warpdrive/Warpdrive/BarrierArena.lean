import Warpdrive.Storage
import Warpdrive.Parity

/-! The mbarrier arena of one CTA rank, as planned on the host: which Int64 cells
a declaration reserves (`_barrier_plan`), which of them the layer programs
(`_barrier_init_runs`, `_init_barriers`), and what the base pointer handed out for a
name reaches (`barrier_ptr`, a `name: Barriers` role parameter). Raw device code is not
interpreted: the hardware sees an index, never a declaration. See `BarrierArena.md`. -/
namespace Warpdrive.BarrierArena

/-- One arena-backed declaration. `some c`: the layer programs arrival count `c`;
`none`: a `Barriers(n)` cell left to user code. `γ` is a count, or the tuple of
per-rank counts in a cluster (offsets are the same on every rank). -/
structure Decl (γ : Type) where
  name : String
  counts : List (Option γ)

variable {γ : Type}

abbrev Decl.size (d : Decl γ) := d.counts.length

/-- A mbarrier channel of `n` stages: FULL at `[0, n)`, EMPTY at `[n, 2n)`. -/
def channel (name : String) (full empty : List γ) : Decl γ := ⟨name, (full ++ empty).map some⟩

/-- An enabled turnstile: barrier `p` counts the threads of seat `p - 1`. -/
def turnstile (name : String) (seats : List γ) : Decl γ := ⟨name, (seats.rotateRight 1).map some⟩

/-- `Barriers(n, counts)` after `__post_init__` replicates an int and checks the length. -/
def barriers (name : String) (n : Nat) : Option (List γ) → Decl γ
  | none => ⟨name, .replicate n none⟩
  | some counts => ⟨name, counts.map some⟩

/-- `per_rank` in `_barrier_init_runs`: every planned count in allocation order. -/
def cells (ds : List (Decl γ)) : List (Option γ) := ds.flatMap (·.counts)

/-- The running `off` of `_barrier_plan`. -/
def layout (off : Nat) : List (Decl γ) → List (Decl γ × Nat)
  | [] => []
  | d :: ds => (d, off) :: layout (off + d.size) ds

/-- `_ws_bars[name]` relative to the array base. Attribute names are distinct. -/
def ptr (off : Nat) : List (Decl γ) → String → Option Nat
  | [], _ => none
  | d :: ds, name => if d.name = name then some off else ptr (off + d.size) ds name

/-- Planner order: unnamed channels, enabled turnstiles (both `managed`), then every
`Barriers`. Named channels and disabled turnstiles reserve nothing and have no pointer. -/
structure Arena (γ : Type) where
  managed : List (Decl γ)
  raw : List (Decl γ)

namespace Arena

def decls (a : Arena γ) := a.managed ++ a.raw
def cells (a : Arena γ) := BarrierArena.cells a.decls
def plan (a : Arena γ) := layout 0 a.decls
def total (a : Arena γ) := a.cells.length
def rawBase (a : Arena γ) := (BarrierArena.cells a.managed).length
def ptr (a : Arena γ) (name : String) := BarrierArena.ptr 0 a.decls name

/-- The index belongs to a managed declaration, or to a `Barriers` declaration. -/
def managedAt (a : Arena γ) (i : Nat) : Prop :=
  ∃ d o, (d, o) ∈ layout 0 a.managed ∧ o ≤ i ∧ i < o + d.size
def rawAt (a : Arena γ) (i : Nat) : Prop :=
  ∃ d o, (d, o) ∈ layout a.rawBase a.raw ∧ o ≤ i ∧ i < o + d.size

end Arena

@[simp] private theorem cells_cons (d : Decl γ) (ds : List (Decl γ)) :
    (cells (d :: ds)).length = d.size + (cells ds).length := by simp [cells]

private theorem layout_append (off : Nat) (xs ys : List (Decl γ)) :
    layout off (xs ++ ys) = layout off xs ++ layout (off + (cells xs).length) ys := by
  induction xs generalizing off with
  | nil => simp [layout, cells]
  | cons d xs ih => simp [layout, ih, Nat.add_assoc]

private theorem layout_bounds {off : Nat} {ds : List (Decl γ)} {d o}
    (h : (d, o) ∈ layout off ds) : off ≤ o ∧ o + d.size ≤ off + (cells ds).length ∧ d ∈ ds := by
  induction ds generalizing off with
  | nil => simp [layout] at h
  | cons x xs ih =>
    simp only [layout, List.mem_cons, Prod.mk.injEq] at h
    rcases h with ⟨rfl, rfl⟩ | h
    · simp
    · have := ih h
      simp only [cells_cons, List.mem_cons]
      exact ⟨by omega, by omega, Or.inr this.2.2⟩

private theorem layout_mem {off : Nat} {ds : List (Decl γ)} {d} (h : d ∈ ds) :
    ∃ o, (d, o) ∈ layout off ds := by
  induction ds generalizing off with
  | nil => simp at h
  | cons x xs ih =>
    rcases List.mem_cons.mp h with rfl | h
    · exact ⟨off, by simp [layout]⟩
    · obtain ⟨o, mem⟩ := ih (off := off + x.size) h
      exact ⟨o, by simp [layout, mem]⟩

private theorem layout_cover {off : Nat} {ds : List (Decl γ)} {i} (lo : off ≤ i)
    (hi : i < off + (cells ds).length) :
    ∃ d o, (d, o) ∈ layout off ds ∧ o ≤ i ∧ i < o + d.size := by
  induction ds generalizing off with
  | nil => simp [cells] at hi; omega
  | cons x xs ih =>
    rw [cells_cons] at hi
    by_cases here : i < off + x.size
    · exact ⟨x, off, by simp [layout], lo, here⟩
    · obtain ⟨d, o, mem, bound⟩ := ih (off := off + x.size) (by omega) (by omega)
      exact ⟨d, o, by simp [layout, mem], bound⟩

private theorem layout_unique {off : Nat} {ds : List (Decl γ)} {d o d' o' i}
    (h : (d, o) ∈ layout off ds) (h' : (d', o') ∈ layout off ds)
    (a : o ≤ i ∧ i < o + d.size) (b : o' ≤ i ∧ i < o' + d'.size) : (d, o) = (d', o') := by
  induction ds generalizing off with
  | nil => simp [layout] at h
  | cons x xs ih =>
    simp only [layout, List.mem_cons] at h h'
    rcases h with h | h <;> rcases h' with h' | h'
    · rw [h, h']
    · cases h; have := layout_bounds h'; omega
    · cases h'; have := layout_bounds h; omega
    · exact ih h h'

private theorem layout_cell {off : Nat} {ds : List (Decl γ)} {d o} (h : (d, o) ∈ layout off ds)
    {j : Nat} (lt : j < d.size) : (cells ds)[o - off + j]? = d.counts[j]? := by
  induction ds generalizing off with
  | nil => simp [layout] at h
  | cons x xs ih =>
    simp only [layout, List.mem_cons, Prod.mk.injEq] at h
    rcases h with ⟨rfl, rfl⟩ | h
    · simp [cells, List.getElem?_append_left lt]
    · have lo := (layout_bounds h).1
      have size : x.size = x.counts.length := rfl
      have := ih h
      simp only [cells, List.flatMap_cons] at this ⊢
      rw [List.getElem?_append_right (by omega), ← this]
      congr 1; omega

private theorem ptr_of_mem {off : Nat} {ds : List (Decl γ)} {d o}
    (names : (ds.map (·.name)).Nodup) (h : (d, o) ∈ layout off ds) :
    ptr off ds d.name = some o := by
  induction ds generalizing off with
  | nil => simp [layout] at h
  | cons x xs ih =>
    simp only [List.map_cons, List.nodup_cons, List.mem_map, not_exists, not_and] at names
    simp only [layout, List.mem_cons, Prod.mk.injEq] at h
    rcases h with ⟨rfl, rfl⟩ | h
    · simp [ptr]
    · have ne : x.name ≠ d.name := fun eq => names.1 d (layout_bounds h).2.2 eq.symm
      simpa [ptr, ne] using ih names.2 h

namespace Arena

theorem plan_eq (a : Arena γ) : a.plan = layout 0 a.managed ++ layout a.rawBase a.raw := by
  simp [plan, decls, rawBase, layout_append]

/-- Managed barriers are the prefix `[0, rawBase)`; `Barriers` fill `[rawBase, total)`. -/
theorem managedAt_iff (a : Arena γ) {i : Nat} : a.managedAt i ↔ i < a.rawBase :=
  ⟨fun ⟨_, _, mem, _, hi⟩ => by have := layout_bounds mem; simp only [rawBase]; omega,
   fun lt => layout_cover (Nat.zero_le i) (by simpa [rawBase] using lt)⟩

theorem rawAt_iff (a : Arena γ) {i : Nat} : a.rawAt i ↔ a.rawBase ≤ i ∧ i < a.total := by
  have sum : a.total = a.rawBase + (BarrierArena.cells a.raw).length := by
    simp [total, cells, decls, rawBase, BarrierArena.cells]
  exact ⟨fun ⟨_, _, mem, lo, hi⟩ => by have := layout_bounds mem; omega,
    fun ⟨lo, hi⟩ => layout_cover lo (by omega)⟩

/-- Two plan entries that both contain an index are the same entry. -/
theorem reservation_unique (a : Arena γ) {d o d' o' i} (h : (d, o) ∈ a.plan)
    (h' : (d', o') ∈ a.plan) (inside : o ≤ i ∧ i < o + d.size)
    (inside' : o' ≤ i ∧ i < o' + d'.size) : (d, o) = (d', o') :=
  layout_unique h h' inside inside'

/-- The byte footprint of cell `i` in `smem.allocate_array(Int64, …)` at `base`. -/
def word (base : Nat) : StageLayout := ⟨base, 8, 8⟩

/-- Spatial premise for `compose`: effects confined to managed cells and effects confined
to in-bounds `Barriers` cells never touch a common byte. Confinement is the caller's. -/
theorem separate {E C P : Type} {m : Memory E C P} {o : Order P} (a : Arena γ) (base : Nat)
    (addr : C → Nat) {left right : E → Prop}
    (managed : ∀ e c, left e → m.touches e c →
      ∃ i, a.managedAt i ∧ (word base).contains i (addr c))
    (raw : ∀ e c, right e → m.touches e c → ∃ j, a.rawAt j ∧ (word base).contains j (addr c)) :
    Separation (m := m) (o := o) left right :=
  .disjoint fun x y c hx hy xc yc => by
    obtain ⟨i, mi, ci⟩ := managed x c hx xc
    obtain ⟨j, rj, cj⟩ := raw y c hy yc
    have := a.managedAt_iff.mp mi
    have := a.rawAt_iff.mp rj
    exact (word base).apart (Nat.le_refl 8) (by omega) ci cj

end Arena

/-! ### Initialization -/

/-- The specification: one write per counted cell and none for a user-owned cell. -/
def counted (off : Nat) : List (Option γ) → List (Nat × γ)
  | [] => []
  | none :: cs => counted (off + 1) cs
  | some v :: cs => (off, v) :: counted (off + 1) cs

/-- `_init_barriers` on one run `(start, len, count)`: each lane of warp 0 with `lane < len`
programs one barrier. Python drops the runs whose count is `None` beforehand. -/
def writes : Nat × Nat × Option γ → List (Nat × γ)
  | (start, len, some v) => ((List.range 32).filter (· < len)).map fun lane => (start + lane, v)
  | (_, _, none) => []

private theorem counted_replicate (start len : Nat) (c : Option γ) (rest : List (Option γ)) :
    counted start (List.replicate len c ++ rest) =
      (match c with | none => [] | some v => (List.range' start len).map (·, v)) ++
        counted (start + len) rest := by
  induction len generalizing start with
  | zero => cases c <;> simp
  | succ n ih =>
    cases c <;>
      simp [List.replicate_succ, counted, ih, List.range'_succ, Nat.add_assoc, Nat.add_comm 1 n]

private theorem lanes : ∀ len : Fin 33, (List.range 32).filter (· < len.val) = List.range len := by
  decide

/-- A run of at most 32 equal counts is programmed, or skipped, in full. -/
private theorem writes_append (start len : Nat) (c : Option γ) (cap : len ≤ 32)
    (rest : List (Option γ)) : writes (start, len, c) ++ counted (start + len) rest =
      counted start (List.replicate len c ++ rest) := by
  rw [counted_replicate]
  cases c with
  | none => rfl
  | some v =>
    have := lanes ⟨len, by omega⟩
    simp only at this
    simp [writes, this, List.range'_eq_map_range]

private theorem mem_counted {cs : List (Option γ)} {off i : Nat} {v : γ} :
    (i, v) ∈ counted off cs ↔ off ≤ i ∧ cs[i - off]? = some (some v) := by
  induction cs generalizing off with
  | nil => simp [counted]
  | cons c cs ih =>
    by_cases eq : i = off
    · subst eq
      have no : ¬ i + 1 ≤ i := by omega
      cases c <;> simp [counted, ih, no, eq_comm]
    · by_cases lt : i < off
      · cases c <;> simp [counted, ih] <;> omega
      · have step : i - off = (i - (off + 1)) + 1 := by omega
        cases c <;> simp [counted, ih, step, eq] <;> omega

private theorem counted_nodup (off : Nat) (cs : List (Option γ)) :
    ((counted off cs).map (·.1)).Nodup := by
  induction cs generalizing off with
  | nil => simp [counted]
  | cons c cs ih =>
    cases c with
    | none => exact ih _
    | some v =>
      simp only [counted, List.map_cons, List.nodup_cons, List.mem_map, Prod.exists]
      refine ⟨?_, ih _⟩
      rintro ⟨i, w, mem, rfl⟩
      have := (mem_counted.mp mem).1
      omega

section Runs
variable [DecidableEq γ]

/-- The `while` loop of `_barrier_init_runs`: extend the run while the next count is equal
and fewer than `WARP_SIZE` barriers are in it. Runs follow counts, not declarations. -/
def scan (start len : Nat) (c : Option γ) : List (Option γ) → List (Nat × Nat × Option γ)
  | [] => [(start, len, c)]
  | x :: xs => if x = c ∧ len < 32 then scan start (len + 1) c xs
      else (start, len, c) :: scan (start + len) 1 x xs

def runs : List (Option γ) → List (Nat × Nat × Option γ)
  | [] => []
  | c :: cs => scan 0 1 c cs

/-- Every `mbarrier.init` the layer issues, as (index, count). -/
def Arena.layerInits (a : Arena γ) : List (Nat × γ) := (runs a.cells).flatMap writes

private theorem scan_writes (start len : Nat) (c : Option γ) (xs : List (Option γ))
    (cap : len ≤ 32) : (scan start len c xs).flatMap writes =
      counted start (List.replicate len c ++ xs) := by
  induction xs generalizing start len c with
  | nil => simpa [scan, counted] using writes_append start len c cap []
  | cons x xs ih =>
    unfold scan
    split
    · rename_i h
      obtain ⟨rfl, lt⟩ := h
      rw [ih _ _ _ (by omega)]
      simp [List.replicate_succ']
    · rw [List.flatMap_cons, ih _ _ _ (by omega)]
      exact writes_append start len c cap (x :: xs)

/-- However the runs are cut, the layer programs each counted cell with its planned count
and leaves each `None` cell alone. -/
theorem runs_writes (cs : List (Option γ)) : (runs cs).flatMap writes = counted 0 cs := by
  cases cs with
  | nil => rfl
  | cons c cs => simpa using scan_writes 0 1 c cs (by omega)

theorem Arena.layerInit_iff (a : Arena γ) {i : Nat} {v : γ} :
    (i, v) ∈ a.layerInits ↔ a.cells[i]? = some (some v) := by
  simp [Arena.layerInits, runs_writes, mem_counted]

theorem Arena.layerInit_once (a : Arena γ) : (a.layerInits.map (·.1)).Nodup := by
  simpa [Arena.layerInits, runs_writes] using counted_nodup 0 a.cells

/-- What a `Barriers` declaration gets: its pointer is the base of `size` cells past every
managed barrier, and the layer programs cell `j` iff the declaration gave it a count.
For `Barriers(n)` the right side is false: all `n` initializations are the user's. -/
theorem Arena.rawReservation (a : Arena γ) (names : (a.decls.map (·.name)).Nodup) {d : Decl γ}
    (declared : d ∈ a.raw) :
    ∃ o, a.ptr d.name = some o ∧ a.rawBase ≤ o ∧ o + d.size ≤ a.total ∧
      ∀ j, j < d.size → a.rawAt (o + j) ∧ ¬ a.managedAt (o + j) ∧
        ∀ v, (o + j, v) ∈ a.layerInits ↔ d.counts[j]? = some (some v) := by
  obtain ⟨o, mem⟩ := layout_mem (off := a.rawBase) declared
  have inPlan : (d, o) ∈ a.plan := by rw [a.plan_eq]; exact List.mem_append_right _ mem
  have lo := (layout_bounds mem).1
  have hi : o + d.size ≤ a.total := by
    have := (layout_bounds inPlan).2.1; simpa [Arena.total, Arena.cells] using this
  refine ⟨o, ptr_of_mem names inPlan, lo, hi, fun j lt =>
    ⟨a.rawAt_iff.mpr (by omega), ?_, fun v => ?_⟩⟩
  · rw [a.managedAt_iff]; omega
  · rw [a.layerInit_iff, ← layout_cell inPlan lt]; rfl

end Runs

/-! ### What a count certifies -/

/-- One mbarrier: an arrival decrements `pending`; the arrival that reaches zero completes
the phase and reloads the programmed `count`. Transactions and timeouts are not modeled. -/
structure Cell where
  pending : Nat
  phase : Nat

def Cell.arrive (count : Nat) (s : Cell) : Cell :=
  if s.pending ≤ 1 then ⟨count, s.phase + 1⟩ else ⟨s.pending - 1, s.phase⟩

/-- The cell after `mbarrier.init(count)` and `k` unit arrivals. -/
def after (count : Nat) : Nat → Cell
  | 0 => ⟨count, 0⟩
  | k + 1 => (after count k).arrive count

/-- `mbarrier.test_wait(bar, parity)`: the phase of that parity has completed. -/
def passes (s : Cell) (parity : Nat) : Prop := s.phase % 2 ≠ parity % 2

/-- Arrivals are conserved: completed phases times the count, plus those of the open phase. -/
theorem ledger {c : Nat} (pos : 0 < c) (k : Nat) :
    (after c k).phase * c + (c - (after c k).pending) = k ∧
      0 < (after c k).pending ∧ (after c k).pending ≤ c := by
  induction k with
  | zero => simp [after, pos]
  | succ k ih =>
    obtain ⟨sum, lo, hi⟩ := ih
    simp only [after, Cell.arrive]
    split
    · simp only [Nat.succ_mul]; omega
    · simp only; omega

theorem phase_eq {c : Nat} (pos : 0 < c) (k : Nat) : (after c k).phase = k / c := by
  obtain ⟨sum, lo, hi⟩ := ledger pos k
  exact (Nat.div_eq_of_lt_le (by omega) (by rw [Nat.succ_mul]; omega)).symm

/-- With the programmed count known, a tally decides the first wait. The bound matters:
`c` surplus arrivals complete a second phase and restore the old parity. -/
theorem firstWait {c k : Nat} (pos : 0 < c) (bound : k < 2 * c) :
    passes (after c k) 0 ↔ c ≤ k := by
  rw [passes, phase_eq pos]
  by_cases le : c ≤ k
  · have : k / c = 1 := Nat.div_eq_of_lt_le (by omega) (by omega)
    simp [this, le]
  · have : k / c = 0 := Nat.div_eq_of_lt (by omega)
    simp [this, le]

/-- The same nonzero tally completes exactly one phase or none, depending on a count that
`Barriers(n)` never tells the planner. -/
theorem unknownCount {k : Nat} (pos : 0 < k) :
    (after k k).phase = 1 ∧ (after (k + 1) k).phase = 0 := by
  rw [phase_eq pos, phase_eq (Nat.succ_pos k), Nat.div_self pos]
  exact ⟨rfl, Nat.div_eq_of_lt (Nat.lt_succ_self k)⟩

/-- No verdict computed without the programmed count is right for every count the user may
program: not from the plan, the pointer, the tally, or the operand. -/
theorem noCertificate {k : Nat} (pos : 0 < k) (parity : Nat) (verdict : Prop) :
    ¬ ∀ c, 0 < c → (verdict ↔ passes (after c k) parity) := by
  intro all
  have one := all k pos
  have none := all (k + 1) (Nat.succ_pos k)
  rw [passes, (unknownCount pos).1] at one
  rw [passes, (unknownCount pos).2] at none
  have := one.symm.trans none
  omega

/-- What the plan says about cell `i` after a log of unit arrivals, each recorded by the
index it reached. `none`: programmed by the user, or not a barrier of this arena. -/
def phaseAt (cs : List (Option Nat)) (log : List Nat) (i : Nat) : Option Nat :=
  cs[i]?.join.map fun c => (after c (log.count i)).phase

theorem Arena.phaseAt_layer (a : Arena Nat) {i c : Nat} (init : (i, c) ∈ a.layerInits)
    (pos : 0 < c) (log : List Nat) : phaseAt a.cells log i = some (log.count i / c) := by
  simp [phaseAt, a.layerInit_iff.mp init, phase_eq pos]

theorem Arena.phaseAt_user (a : Arena Nat) {i : Nat} (user : ∀ c, (i, c) ∉ a.layerInits)
    (log : List Nat) : phaseAt a.cells log i = none := by
  cases h : a.cells[i]? with
  | none => simp [phaseAt, h]
  | some x =>
    cases x with
    | none => simp [phaseAt, h]
    | some c => exact absurd (a.layerInit_iff.mpr h) (user c)

/-- Layer-programmed counts turn the tallies of a FULL/EMPTY pair into `Parity` generations;
if the user protocol alternates, `fullExact` decides the consumer's wait. -/
theorem pairWait {cf ce kf ke : Nat} (hf : 0 < cf) (he : 0 < ce)
    (serial : Reachable (kf / cf) (ke / ce)) :
    (after cf kf).phase % 2 ≠ (after ce ke).phase % 2 ↔ kf / cf = ke / ce + 1 := by
  rw [phase_eq hf, phase_eq he]; exact fullExact serial

/-- Two FULL arrivals, no EMPTY arrival. With a FULL count of 2 one publish is outstanding.
With 1 there are two: outside `Reachable`, yet with the parity of an empty slot. -/
theorem sameLog : Reachable (2 / 2) (0 / 128) ∧ ¬ Reachable (2 / 1) (0 / 128) ∧
    (after 1 2).phase % 2 = (after 128 0).phase % 2 := by
  refine ⟨.publish .init rfl, fun h => ?_, by decide⟩
  have := oneOutstanding h; omega

/-! ### Host plans at `7b427c10` and their mutants -/

/-- `test_warpdrive_hardening.MixedGemm`: the managed `ab` ring, then `Barriers(2)` that user
code hands to `PipelineUmmaAsync.create` (FULL count 1 at `+0`, EMPTY count 128 at `+1`). -/
def mixed : Arena Nat := ⟨[channel "ab" [1, 1, 1] [1, 1, 1]], [barriers "acc_bars" 2 none]⟩

theorem mixedPlan :
    mixed.plan.map (fun e => (e.1.name, e.2)) = [("ab", 0), ("acc_bars", 6)] ∧ mixed.total = 8 ∧
    runs mixed.cells = [(0, 6, some 1), (6, 2, none)] ∧
    mixed.layerInits = [(0, 1), (1, 1), (2, 1), (3, 1), (4, 1), (5, 1)] ∧
    mixed.ptr "acc_bars" = some 6 ∧ ∀ log, phaseAt mixed.cells log 6 = none :=
  ⟨by decide, by decide, by decide, by decide, by decide, fun _ => rfl⟩

/-- `acc_bars + 2` is past the arena. `acc_bars - 1` is the EMPTY barrier of `ab` stage 2: one
stray arrival completes a generation there with nothing published, outside `Reachable`.
A user initialization shifted down by one reprograms that cell and never programs cell 7. -/
theorem offByOne : mixed.cells[6 + 2]? = none ∧ ¬ mixed.rawAt (6 + 2) ∧ mixed.managedAt (6 - 1) ∧
    phaseAt mixed.cells [5] 5 = some 1 ∧ ¬ Reachable 0 1 ∧
    6 - 1 ∈ mixed.layerInits.map (·.1) ∧ 7 ∉ mixed.layerInits.map (·.1) := by
  refine ⟨by decide, ?_, mixed.managedAt_iff.mpr (by decide), by decide, fun h => ?_,
    by decide, by decide⟩
  · rw [Arena.rawAt_iff]; decide
  · have := oneOutstanding h; omega

/-- `test_warpdrive_describe_graph.SyncToy`: two channels, a turnstile, `Barriers(2, counts=1)`.
One run covers `out`'s EMPTY pair and `inbox`'s FULL; another `inbox`'s EMPTY and both seats. -/
def syncToy : Arena Nat :=
  ⟨[channel "out" [64, 64] [1, 1], channel "inbox" [1] [32], turnstile "order" [32, 32]],
   [barriers "flags" 2 (some [1, 1])]⟩

theorem syncToyPlan :
    syncToy.plan.map (fun e => (e.1.name, e.2)) =
      [("out", 0), ("inbox", 4), ("order", 6), ("flags", 8)] ∧
    runs syncToy.cells = [(0, 2, some 64), (2, 3, some 1), (5, 3, some 32), (8, 2, some 1)] := by
  decide

/-- 34 user cells, then 41 cells of count 1 in two declarations: the 32-lane cap splits
both kinds of run, and the second counted run crosses from `b` into `c`. -/
def wide : Arena Nat :=
  ⟨[], [barriers "a" 34 none, barriers "b" 40 (some (.replicate 40 1)), barriers "c" 1 (some [1])]⟩

set_option maxRecDepth 4096 in
theorem widePlan :
    runs wide.cells = [(0, 32, none), (32, 2, none), (34, 32, some 1), (66, 9, some 1)] ∧
    wide.ptr "c" = some 74 := by decide

/-- Two `Barriers(1, counts=1)`: equal counts, one init run, identical `describe()` rows.
An arrival through the other name's pointer has the right count and the wrong cell: the
intended waiter stays blocked and a waiter on `b` is released. -/
def twins : Arena Nat := ⟨[], [barriers "a" 1 (some [1]), barriers "b" 1 (some [1])]⟩

theorem swappedName : twins.cells[0]? = twins.cells[1]? ∧ runs twins.cells = [(0, 2, some 1)] ∧
    twins.ptr "a" = some 0 ∧ twins.ptr "b" = some 1 ∧ phaseAt twins.cells [0] 0 = some 1 ∧
    phaseAt twins.cells [1] 0 = some 0 ∧ phaseAt twins.cells [1] 1 = some 1 := by decide

set_option maxRecDepth 4096 in
/-- `RawCountToy`, `Barriers(1, counts=32)`: the device test reads `[0] * 31 + [1]` after the
32 lane arrivals. The `raw_counts_wrong` mutant programs 64, and no phase completes. -/
theorem rawCountToy : (List.range 32).map (fun i => (after 32 (i + 1)).phase) =
    List.replicate 31 0 ++ [1] ∧ (after 64 32).phase = 0 := by decide

end Warpdrive.BarrierArena
