import Warpdrive.JoinCounter

/-! Single-CTA role dispatch. Start with resolved `RoleConfig` ranges in *declaration*
order and the channel annotations on each method. A participant ID is a physical CTA
thread ID, not a local lane number or a barrier count. The body and the instructions
that implement dispatch are outside the model; see `RolePlacement.md`. -/
namespace Warpdrive.RolePlacement

structure Span where
  first : Nat
  warps : Nat
  deriving DecidableEq, Repr

def Span.contains (s : Span) (w : Nat) : Bool := s.first ≤ w && w < s.first + s.warps

abbrev Span.apart (s t : Span) : Prop := s.first + s.warps ≤ t.first ∨ t.first + t.warps ≤ s.first

inductive Side where | producer | consumer deriving DecidableEq, Repr

structure End where
  channel : String
  side : Side
  byInstance : Bool := false
  deriving DecidableEq, Repr

structure Row where
  method : String
  index : Nat
  span : Span
  ends : List End
  deriving DecidableEq, Repr

/-- `_collect` enumerates before sorting by `first_warp`; index is *not* physical rank. -/
def instances (method : String) (ranges : List Span) (ends : List End) : List Row :=
  ranges.zipIdx.map fun (span, i) => ⟨method, i, span, ends⟩

theorem instance_at {method ranges ends i span} :
    (⟨method, i, span, ends⟩ : Row) ∈ instances method ranges ends ↔ ranges[i]? = some span := by
  simp [instances, List.mem_map, Prod.exists, List.mk_mem_zipIdx_iff_getElem?]
  exact ⟨fun ⟨_, _, hit, rfl, rfl⟩ => hit, fun hit => ⟨span, i, hit, rfl, rfl⟩⟩

/-- A legal physical slot of the named channel. An unbound end is eligible for any such
slot; `[Instance]` is legal only on a fixed channel and selects the declaration index. -/
structure Slot where
  channel : String
  side : Side
  slot : Nat
  deriving DecidableEq, Repr

def Row.binds (r : Row) (s : Slot) : Bool := r.ends.any fun e =>
  e.channel == s.channel && e.side == s.side && (!e.byInstance || r.index == s.slot)

/-- `_dispatch_group` tests each role interval. A hole (including launch padding)
selects no row. Inputs are ordinary, separately traced instances in one CTA. -/
def dispatch (rows : List Row) (warp : Nat) := rows.filter (fun r => r.span.contains warp)

abbrev Disjoint (rows : List Row) := rows.Pairwise (fun r q => r.span.apart q.span)

private theorem apart_not_both {a b : Span} {w} (apart : a.apart b)
    (left : a.contains w = true) : b.contains w = false := by
  simp [Span.contains] at left ⊢
  rcases apart with h | h <;> omega

/-- The dispatched row is the unique owner, even if dispatch tests rows in a different
order from the one in which instance indices were assigned. -/
theorem dispatch_singleton {rows : List Row} (separate : Disjoint rows) {r w}
    (listed : r ∈ rows) (inside : r.span.contains w = true) : dispatch rows w = [r] := by
  induction rows with
  | nil => simp at listed
  | cons a rows ih =>
    obtain ⟨apart, tail⟩ := List.pairwise_cons.mp separate
    rcases List.mem_cons.mp listed with rfl | mem
    · have empty : dispatch rows w = [] := List.filter_eq_nil_iff.mpr (by
        intro b hb; simp [apart_not_both (apart b hb) inside])
      simp [dispatch, inside, show rows.filter (fun r => r.span.contains w) = [] from empty]
    · have skip : a.span.contains w = false := by
        cases h : a.span.contains w <;> first | rfl | simp [apart_not_both (apart r mem) h] at inside
      simpa [dispatch, skip] using ih tail mem

theorem no_dispatch_iff {rows : List Row} {w} :
    dispatch rows w = [] ↔ ∀ r ∈ rows, r.span.contains w = false := by simp [dispatch]

/-- `Local.tid`, `.warp`, `.lane` relative to the resolved row; subtraction is only
interpreted inside that row. `.tmem_row` uses a different hardware rule. -/
def Span.localTid (s : Span) (t : Nat) := t - 32 * s.first

def Span.physical (s : Span) (i : Fin (32 * s.warps)) := 32 * s.first + i.val

theorem local_coordinates {s : Span} {tid : Nat} (hit : s.contains (tid / 32) = true) :
    s.localTid tid < 32 * s.warps ∧ 32 * s.first + s.localTid tid = tid ∧
    s.localTid tid / 32 = tid / 32 - s.first ∧ s.localTid tid % 32 = tid % 32 := by
  simp [Span.contains] at hit
  dsimp [Span.localTid]; omega

/-- Inverse at every valid local ID: no missing lanes, even for a relocated instance. -/
theorem physical_local (s : Span) (i : Fin (32 * s.warps)) :
    s.contains (s.physical i / 32) = true ∧ s.localTid (s.physical i) = i.val := by
  have := i.isLt
  simp [Span.contains, Span.localTid, Span.physical]; omega

/-- Physical thread IDs whose dispatched role receives this end. For a `Threads` JOIN
side these are its tickets, conditional on one genuine arrival each per generation. -/
def participants (launchWarps : Nat) (rows : List Row) (s : Slot) : List Nat :=
  (List.range (32 * launchWarps)).filter fun tid => (dispatch rows (tid / 32)).any (·.binds s)

/-- The executable dispatch roster is precisely the image of the bound local intervals.
Launch size includes any padding; a `fits` proof keeps it from truncating a real role. -/
theorem participant_iff {launch rows s tid}
    (fits : ∀ r ∈ rows, r.span.first + r.span.warps ≤ launch) :
    tid ∈ participants launch rows s ↔
      ∃ r ∈ rows, r.binds s = true ∧ ∃ i : Fin (32 * r.span.warps), r.span.physical i = tid := by
  simp only [participants, List.mem_filter, List.mem_range, List.any_eq_true, dispatch]
  constructor
  · rintro ⟨_, r, ⟨mem, hit⟩, bound⟩
    obtain ⟨lt, eq, _⟩ := local_coordinates hit
    exact ⟨r, mem, bound, ⟨_, lt⟩, eq⟩
  · rintro ⟨r, mem, bound, i, rfl⟩
    have ok := fits r mem
    have := i.isLt
    exact ⟨by dsimp [Span.physical]; omega, r, ⟨mem, (physical_local _ _).1⟩, bound⟩

/-- The check on a log of *unit thread arrivals at one slot/generation* accepts any
order. A matching count alone, duplicate payer, or substitution of a padding lane is
not enough. Authenticating the log and assigning it to that generation are external. -/
theorem exactThreadArrivals {launch rows s} (fits : ∀ r ∈ rows, r.span.first + r.span.warps ≤ launch)
    {observed : List Nat} (checked : observed.isPerm (participants launch rows s) = true) :
    observed.Nodup ∧ ∀ tid, tid ∈ observed ↔
      ∃ r ∈ rows, r.binds s = true ∧ ∃ i : Fin (32 * r.span.warps), r.span.physical i = tid := by
  have perm := List.isPerm_iff.mp checked
  exact ⟨perm.nodup_iff.mpr (List.nodup_range.filter _), fun _ => perm.mem_iff.trans (participant_iff fits)⟩

/-- A client can prove a property of *every bound physical thread* in the local coordinate
system of each bound instance, without assigning any duty to a padding warp. -/
theorem allParticipants {launch rows s} (fits : ∀ r ∈ rows, r.span.first + r.span.warps ≤ launch)
    (P : Nat → Prop) : (∀ t ∈ participants launch rows s, P t) ↔
    ∀ r ∈ rows, r.binds s = true → ∀ i : Fin (32 * r.span.warps), P (r.span.physical i) := by
  constructor
  · intro all r hr hb i; exact all _ ((participant_iff fits).mpr ⟨r, hr, hb, i, rfl⟩)
  · intro body t ht
    obtain ⟨r, hr, hb, i, rfl⟩ := (participant_iff fits).mp ht
    exact body r hr hb i

/-- A joined `Threads` counter can use physical IDs as its member type. Its `zero_iff`
then quantifies over exactly these threads, rather than over an unrelated `Fin count`. -/
def threadsBinding (launch : Nat) (rows : List Row) (s : Slot) :
    JoinCounter.Binding {t // t ∈ participants launch rows s} where
  members := (participants launch rows s).attach
  total := List.mem_attach _
  unique := by
    let ids := participants launch rows s
    have nd : ids.Nodup := List.nodup_range.filter _
    have nd' : (ids.attach.map Subtype.val).Nodup := by simpa using nd
    exact (List.pairwise_map.mp nd').imp fun ne eq => ne (congrArg Subtype.val eq)

namespace Gemm

/-- Default `examples/gemm.py` (the 8-warp launch is in `fixtures/gemm-default.ptx`). -/
def rows := instances "epilogue" [⟨0,4⟩] [⟨"acc", .consumer, false⟩] ++
  instances "load" [⟨4,1⟩] [⟨"ab", .producer, false⟩] ++
  instances "mma" [⟨5,1⟩] [⟨"ab", .consumer, false⟩, ⟨"acc", .producer, false⟩]

theorem placement : Disjoint rows ∧ ∀ r ∈ rows, r.span.first + r.span.warps ≤ 8 := by decide

/-- Independently transcribed body-entry guards, not an interpreter: compare `%r6` to 3,
then test the warpgroup, branch on 5 for MMA and fall through on 4 for the TMA load. -/
def ptxBodies (w : Nat) : List String :=
  if w ≤ 3 then ["epilogue"] else if w / 4 != 1 then [] else if w = 5 then ["mma"]
  else if w != 4 then [] else ["load"]

theorem pinnedDispatch : ∀ w : Fin 8, (dispatch rows w).map (·.method) = ptxBodies w := by decide

set_option maxRecDepth 4096 in
/-- Of 256 launched threads, the ACC EMPTY `Threads` side belongs to 0..127; the
32 eligible AB producer lanes belong to warp 4, *not* 32 TMA barrier arrivals. -/
theorem pinnedMembers :
    participants 8 rows ⟨"acc", .consumer, 0⟩ = List.range 128 ∧
    participants 8 rows ⟨"ab", .producer, 0⟩ = List.range' 128 32 := by decide

end Gemm

/-- Two fixed-slot producer instances are declared in descending physical order. Swapping
the two instance slots preserves both 32-thread counts but changes *every* producer ID. -/
private def slotProducers (ranges : List Span) := instances "fill" ranges [⟨"s", .producer, true⟩]

private def slot0 := (⟨"s", .producer, 0⟩ : Slot)

theorem slotSwap :
    let correct := participants 4 (slotProducers [⟨3,1⟩, ⟨1,1⟩]) slot0
    let sortedFirst := participants 4 (slotProducers [⟨1,1⟩, ⟨3,1⟩]) slot0
    correct = List.range' 96 32 ∧ sortedFirst = List.range' 32 32 ∧
      correct.length = sortedFirst.length ∧ correct.isPerm sortedFirst = false ∧
      96 ∈ correct ∧ 96 ∉ sortedFirst := by decide

end Warpdrive.RolePlacement
