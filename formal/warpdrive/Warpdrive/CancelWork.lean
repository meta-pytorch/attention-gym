/-! # `ClusterLaunchControl`: a stopped unit versus a successful steal

`ClusterLaunchControl.claim_next` in `attn_gym/warpdrive/scheduling.py` issues one
`clusterlaunchcontrol.try_cancel`, waits for its 16 response bytes, and reads them with
`_canceled_cta_x`: the canceled cluster's first CTA, or `total * cs` after a failure.
`_in_units` divides that by `cs`. `scheduler_role` and `_publish_kept` claim again only
while the last candidate is valid, so a unit either takes over the canceled cluster's
index or stops at the terminal index `total`.

The hardware side is a set of explicit premises: the transitions `launch`, `grant` and
`deny` of `Step`, and `Query.run`, which refuses a coordinate query on a failed response.
They are read from PTX ISA 9.4 sections 9.7.15.18 and 9.7.15.19, not derived from PTX
semantics, a captured listing or a device run. Everything else is derived from them. -/
namespace Warpdrive.CancelWork

/-- `BoundWork.total`, `BoundWork.cs`, and the clusters the launch grid holds. -/
structure Grid where
  total : Nat
  cs : Nat
  units : Nat

/-- `uses_max_ctas = False`: `launch_units(total, None) = max(total, 1)` clusters, so the
grid is `total * cs` CTAs (`index_limit`), or one idle cluster for an empty space. -/
def Grid.launched (total cs : Nat) : Grid := ⟨total, cs, max total 1⟩

/-- The 16 response bytes. A failed response carries no coordinate. -/
inductive Response where
  | failed
  | canceled (x : Nat)
  deriving DecidableEq, Repr

/-- `query_cancel.is_canceled`: defined for every response. -/
def Response.ok : Response → Bool
  | .failed => false
  | .canceled _ => true

/-- `query_cancel.get_first_ctaid::x`. PTX leaves its behavior undefined after a failed
request; `none` is that refusal, not a word the program may go on to use. -/
def Response.firstCtaX : Response → Option Nat
  | .failed => none
  | .canceled x => some x

/-- The index a defined read yields: the canceled cluster's, or the terminal index. -/
def Grid.decode (g : Grid) : Response → Nat
  | .failed => g.total
  | .canceled x => x / g.cs

/-- One instruction of the read. All of them use the one `ld.shared.b128` of the slot. -/
inductive Query where
  | fallback (x : Nat)          -- `mov.b32 dst, x`
  | isCanceled                  -- `query_cancel.is_canceled canceled, response`
  | firstCtaX (guarded : Bool)  -- `[@canceled] query_cancel.get_first_ctaid::x dst, response`

structure Registers where
  dst : Nat := 0
  canceled : Bool := false

/-- `none` is undefined behavior: a coordinate query that executes on a failed response.
A guarded query whose predicate is false does not execute. -/
def Query.run (r : Response) (regs : Registers) : Query → Option Registers
  | .fallback x => some { regs with dst := x }
  | .isCanceled => some { regs with canceled := r.ok }
  | .firstCtaX guarded =>
    if guarded && !regs.canceled then some regs
    else r.firstCtaX.map fun x => { regs with dst := x }

/-- The coordinate register after a read program, if every instruction was defined. -/
def Response.run (r : Response) (program : List Query) : Option Nat :=
  (program.foldlM (fun regs (query : Query) => query.run r regs) {}).map (·.dst)

/-- `_canceled_cta_x(slot, total * cs)`: the register starts at the first CTA one cluster
past the grid, and the coordinate query is itself predicated on `is_canceled`. -/
def Grid.guarded (g : Grid) : List Query :=
  [.fallback (g.total * g.cs), .isCanceled, .firstCtaX true]

/-- `clc_response` of CuTeDSL 4.8.1, the read before the guard: the coordinate query runs
for every response, and `x * ok + total * (1 - ok)` selected afterwards. -/
def historical : List Query := [.isCanceled, .firstCtaX false]

def Grid.coordinate (g : Grid) (r : Response) : Option Nat := r.run g.guarded

theorem coordinate_failed (g : Grid) : g.coordinate .failed = some (g.total * g.cs) := rfl

theorem coordinate_canceled (g : Grid) (x : Nat) : g.coordinate (.canceled x) = some x := rfl

/-- The historical read of a failed response is refused at its coordinate query. The
select after it would have returned `total` for any word, but no defined word reaches it. -/
theorem historical_failed : Response.failed.run historical = none := rfl

theorem historical_canceled (x : Nat) : (Response.canceled x).run historical = some x := rfl

/-- `_in_units` of the guarded coordinate. -/
def Grid.guardedRead (g : Grid) (r : Response) : Option Nat := (g.coordinate r).map (· / g.cs)

/-- The guarded read executes only defined instructions and computes `decode`: a failure
reads as the terminal index, a steal as the canceled cluster's index. -/
theorem guardedRead_defined (g : Grid) (pos : 0 < g.cs) (r : Response) :
    g.guardedRead r = some (g.decode r) := by
  cases r with
  | failed => simp [Grid.guardedRead, coordinate_failed, Grid.decode, Nat.mul_div_cancel _ pos]
  | canceled x => simp [Grid.guardedRead, coordinate_canceled, Grid.decode]

/-- `BoundWork.first_unit` on the 1-D grid: `blockIdx.x // cs`. -/
def firstUnit (cs cta : Nat) : Nat := cta / cs

theorem decode_canceled (g : Grid) (pos : 0 < g.cs) (v : Nat) :
    g.decode (.canceled (v * g.cs)) = v := by
  simp [Grid.decode, Nat.mul_div_cancel v pos]

theorem decode_stop (g : Grid) {r : Response} (bad : r.ok = false) : g.decode r = g.total := by
  cases r <;> simp_all [Grid.decode, Response.ok]

/-- Every CTA of a cluster starts at the cluster's index. -/
theorem firstUnit_rank {cs rank : Nat} (v : Nat) (inside : rank < cs) :
    firstUnit cs (v * cs + rank) = v := by
  have pos : 0 < cs := Nat.zero_lt_of_lt inside
  rw [firstUnit, Nat.add_comm, Nat.add_mul_div_right _ _ pos, Nat.div_eq_of_lt inside, Nat.zero_add]

/-- First-wave relation: a steal names exactly the index every CTA of the canceled cluster
would have started with. -/
theorem stealNamesFirstIndex (g : Grid) {rank : Nat} (v : Nat) (inside : rank < g.cs) :
    g.decode (.canceled (v * g.cs)) = firstUnit g.cs (v * g.cs + rank) := by
  rw [decode_canceled g (Nat.zero_lt_of_lt inside), firstUnit_rank v inside]

/-! ## Int32 words -/

/-- `_in_units`: `x // cs`; `cs == 1` compiles no division. -/
def quotient (cs : Nat) (x : BitVec 32) : BitVec 32 :=
  if cs = 1 then x else x.sdiv (BitVec.ofNat 32 cs)

private theorem signedWord {n : Nat} (h : n < 2^31) : (BitVec.ofNat 32 n).toInt = (n : Int) := by
  have exact : (BitVec.ofNat 32 n).toNat = n := by
    rw [BitVec.toNat_ofNat, Nat.mod_eq_of_lt (show n < 2^32 by omega)]
  rw [BitVec.toInt_eq_toNat_of_lt (by rw [exact]; omega), exact]

private theorem quotientWord {v cs : Nat} (pos : 0 < cs) (fits : v * cs < 2^31)
    (small : cs < 2^31) :
    (BitVec.ofNat 32 (v * cs)).sdiv (BitVec.ofNat 32 cs) = BitVec.ofNat 32 v := by
  have positive {n : Nat} (h : n < 2^31) : (BitVec.ofNat 32 n).msb = false := by
    rw [BitVec.msb_eq_false_iff_two_mul_lt, BitVec.toNat_ofNat]
    have := Nat.mod_le n (2^32)
    omega
  rw [BitVec.sdiv_eq, positive fits, positive small]
  apply BitVec.eq_of_toNat_eq
  show (BitVec.ofNat 32 (v * cs) / BitVec.ofNat 32 cs).toNat = _
  have bound : v < 2^32 := by
    have := Nat.le_mul_of_pos_right v pos
    omega
  rw [BitVec.toNat_udiv, BitVec.toNat_ofNat, BitVec.toNat_ofNat, BitVec.toNat_ofNat,
    Nat.mod_eq_of_lt (show v * cs < 2^32 by omega), Nat.mod_eq_of_lt (show cs < 2^32 by omega),
    Nat.mul_div_cancel v pos, Nat.mod_eq_of_lt bound]

/-- Under the launch bound `total * cs ≤ INT32_MAX` (`index_limit`) the first CTA of
cluster `v ≤ total` divides to exactly `v`, and the signed `index < total` comparison
accepts it exactly when it is a cluster of the grid. `v = total` is the guarded read's
initial coordinate. -/
theorem quotient_exact {total cs v : Nat} (fits : total * cs < 2^31) (inside : v ≤ total)
    (nonempty : 0 < total) (pos : 0 < cs) :
    quotient cs (BitVec.ofNat 32 (v * cs)) = BitVec.ofNat 32 v ∧
      ((BitVec.ofNat 32 v).toInt < (BitVec.ofNat 32 total).toInt ↔ v < total) := by
  have steps : v * cs ≤ total * cs := Nat.mul_le_mul_right cs inside
  have wide : total ≤ total * cs := Nat.le_mul_of_pos_right total pos
  have small : cs ≤ total * cs := Nat.le_mul_of_pos_left cs nonempty
  refine ⟨?_, ?_⟩
  · by_cases one : cs = 1
    · subst one; simp [quotient]
    · simp [quotient, one, quotientWord pos (show v * cs < 2^31 by omega) (show cs < 2^31 by omega)]
  · rw [signedWord (show v < 2^31 by omega), signedWord (show total < 2^31 by omega)]
    exact Int.ofNat_lt

/-- The words of the guarded read: for every response the hardware premises allow, the
divided coordinate is `decode` and `cursor.valid` holds exactly for a steal. -/
theorem guardedWord (g : Grid) (pos : 0 < g.cs) (nonempty : 0 < g.total)
    (fits : g.total * g.cs < 2^31) (r : Response)
    (named : ∀ x, r = .canceled x → ∃ v, x = v * g.cs ∧ v < g.total) :
    ∃ c, g.coordinate r = some c ∧
      quotient g.cs (BitVec.ofNat 32 c) = BitVec.ofNat 32 (g.decode r) ∧
      ((BitVec.ofNat 32 (g.decode r)).toInt < (BitVec.ofNat 32 g.total).toInt ↔ r.ok = true) := by
  cases r with
  | failed =>
    exact ⟨g.total * g.cs, rfl, (quotient_exact fits (Nat.le_refl _) nonempty pos).1,
      by simp [Grid.decode, Response.ok]⟩
  | canceled x =>
    obtain ⟨v, rfl, inside⟩ := named x rfl
    have exact := quotient_exact fits (Nat.le_of_lt inside) nonempty pos
    exact ⟨v * g.cs, rfl, by simpa [decode_canceled g pos v] using exact.1,
      by simpa [decode_canceled g pos v, Response.ok, inside] using exact.2⟩

/-- The matched failure decode in words: the fallback coordinate `total * cs` divides to
`total`, which the signed comparison rejects, so the unit stops. -/
theorem failureReadsTerminal (g : Grid) (pos : 0 < g.cs) (nonempty : 0 < g.total)
    (fits : g.total * g.cs < 2^31) :
    g.coordinate .failed = some (g.total * g.cs) ∧
      quotient g.cs (BitVec.ofNat 32 (g.total * g.cs)) = BitVec.ofNat 32 g.total ∧
      ¬ (BitVec.ofNat 32 g.total).toInt < (BitVec.ofNat 32 g.total).toInt :=
  ⟨rfl, (quotient_exact fits (Nat.le_refl _) nonempty pos).1, Int.lt_irrefl _⟩

/-- The bound is needed at the endpoint: with `total * cs = 2^31` the initial coordinate
wraps negative, and a failed response reads as a valid index. -/
example : (quotient 2 (BitVec.ofNat 32 (2^30 * 2))).toInt < (BitVec.ofNat 32 (2^30)).toInt := by
  decide

/-- Historical contrast only: the arithmetic select `q * ok + total * (1 - ok)`. -/
def select (q ok total : BitVec 32) : BitVec 32 := q * ok + total * (1 - ok)

theorem select_canceled (q total : BitVec 32) : select q 1 total = q := by simp [select]

/-- A statement about words, not about execution: it discards any `q`, but computing `q`
after a failed request is the undefined step (`historical_failed`), which multiplying by
zero does not repair. -/
theorem select_failed (q total : BitVec 32) : select q 0 total = total := by simp [select]

/-- The select also needed `Int32(pred)` to be 0 or 1: a sign-extended predicate reads a
steal of work 5 as index 9 of 7, a false stop. -/
example : select 5#32 (-1) 7#32 = 9#32 ∧
    ¬ (9#32 : BitVec 32).toInt < (7#32 : BitVec 32).toInt := by decide

/-! ## Hardware premises and the scheduler loop -/

/-- The launch of one cluster. A cancellation records the requesting unit. -/
inductive Launch where
  | pending
  | running
  | canceled (stealer : Nat)
  deriving DecidableEq, Repr

/-- The scheduler warp of a cluster's rank 0 around its one-stage response slot. -/
inductive Phase where
  | off        -- the cluster has not started
  | idle       -- no request outstanding
  | issued     -- `issue_clc_query` and `commit` done, response bytes not complete
  | completed  -- the 16 bytes and the full barrier are complete, not yet read
  deriving DecidableEq, Repr

/-- One unit's scheduler. `last` is the most recent candidate index: the unit's first
index or the latest decoded response. `candidates` (newest first), `failed`, `epoch` and
`stamp` are ghost history: every candidate, whether a failed completion was observed, the
requests issued, and the request whose response the slot bytes hold. A candidate is not
yet a published item: see `State.published`. -/
structure Leader where
  phase : Phase := .off
  slot : Response := .failed
  last : Nat := 0
  candidates : List Nat := []
  failed : Bool := false
  epoch : Nat := 0
  stamp : Nat := 0

/-- `first_index`: the unit's own cluster index, its candidate before any claim. -/
def Leader.start (u : Nat) (x : Leader) : Leader :=
  { x with phase := .idle, last := u, candidates := [u] }

/-- `prod.acquire(0)`, `issue_clc_query`, `h.commit()`. -/
def Leader.issue (x : Leader) : Leader := { x with phase := .issued, epoch := x.epoch + 1 }

/-- The asynchronous response write and its `complete_tx`. -/
def Leader.respond (r : Response) (x : Leader) : Leader :=
  { x with phase := .completed, slot := r, stamp := x.epoch }

/-- `cons.wait(0)`, the read of the response, `r.release()`. -/
def Leader.observeWith (decode : Response → Nat) (x : Leader) : Leader :=
  { x with phase := .idle, last := decode x.slot, candidates := decode x.slot :: x.candidates,
           failed := x.failed || !x.slot.ok }

structure State where
  launch : Nat → Launch
  unit : Nat → Leader

def State.init : State := ⟨fun _ => .pending, fun _ => {}⟩

def State.put (s : State) (u : Nat) (x : Leader) : State :=
  { s with unit := fun k => if k = u then x else s.unit k }

def State.mark (s : State) (v : Nat) (l : Launch) : State :=
  { s with launch := fun k => if k = v then l else s.launch k }

@[simp] theorem put_unit (s : State) (u : Nat) (x : Leader) (k : Nat) :
    (s.put u x).unit k = if k = u then x else s.unit k := rfl
@[simp] theorem put_launch (s : State) (u : Nat) (x : Leader) : (s.put u x).launch = s.launch := rfl
@[simp] theorem mark_launch (s : State) (v : Nat) (l : Launch) (k : Nat) :
    (s.mark v l).launch k = if k = v then l else s.launch k := rfl
@[simp] theorem mark_unit (s : State) (v : Nat) (l : Launch) : (s.mark v l).unit = s.unit := rfl

/-- The states the five transitions produce. -/
def State.launched (s : State) (u : Nat) : State := (s.mark u .running).put u ((s.unit u).start u)
def State.asked (s : State) (u : Nat) : State := s.put u (s.unit u).issue
def State.answered (s : State) (u : Nat) (r : Response) : State := s.put u ((s.unit u).respond r)
def State.stole (g : Grid) (s : State) (u v : Nat) : State :=
  (s.mark v (.canceled u)).answered u (.canceled (v * g.cs))
def State.readWith (decode : Response → Nat) (s : State) (u : Nat) : State :=
  s.put u ((s.unit u).observeWith decode)

/-- `launch`, `grant` and `deny` are the hardware premises: a cluster starts only while
pending; a successful response names the first CTA of an in-grid cluster that was pending
and is canceled from then on; a failed response changes no launch.
`issue` and `observe` are the scheduler: `scheduler_role` (`while cursor.valid`) and the
skip loop of `_publish_kept` (`while dropped`) both request only after a valid candidate,
and `claim_next` reads the response after its completion, by the guarded read
(`guardedRead_defined`). -/
inductive Step (g : Grid) : State → State → Prop
  | launch {s : State} (u : Nat) : u < g.units → s.launch u = .pending → Step g s (s.launched u)
  | issue {s : State} (u : Nat) : (s.unit u).phase = .idle → (s.unit u).last < g.total →
      Step g s (s.asked u)
  | grant {s : State} (u v : Nat) : (s.unit u).phase = .issued → v < g.units →
      s.launch v = .pending → Step g s (s.stole g u v)
  | deny {s : State} (u : Nat) : (s.unit u).phase = .issued → Step g s (s.answered u .failed)
  | observe {s : State} (u : Nat) : (s.unit u).phase = .completed →
      Step g s (s.readWith g.decode u)

inductive Reach (g : Grid) : State → Prop
  | init : Reach g State.init
  | step {s t : State} : Reach g s → Step g s t → Reach g t

/-- What every reachable state satisfies; the theorems below read it field by field. -/
structure Inv (g : Grid) (s : State) : Prop where
  outside : ∀ k, g.units ≤ k → s.launch k = .pending
  dormant : ∀ k, s.launch k ≠ .running →
    (s.unit k).phase = .off ∧ (s.unit k).candidates = [] ∧ (s.unit k).failed = false
  awake : ∀ k, s.launch k = .running →
    (s.unit k).phase ≠ .off ∧ ∃ rest, (s.unit k).candidates = rest ++ [k]
  head : ∀ k, (s.unit k).phase = .idle → ∃ rest, (s.unit k).candidates = (s.unit k).last :: rest
  terminal : ∀ k x, x ∈ (s.unit k).candidates → g.total ≤ x →
    (s.unit k).phase = .idle ∧ (s.unit k).last = x
  nodup : ∀ k, (s.unit k).candidates.Nodup
  owner : ∀ k w, w ∈ (s.unit k).candidates → w < g.total →
    (s.launch w = .running ∧ k = w) ∨ s.launch w = .canceled k
  granted : ∀ k, (s.unit k).phase = .completed → (s.unit k).slot.ok = true →
    ∃ v, (s.unit k).slot = .canceled (v * g.cs) ∧ v < g.units ∧ s.launch v = .canceled k ∧
      v ∉ (s.unit k).candidates
  held : ∀ k w, s.launch w = .canceled k →
    w ∈ (s.unit k).candidates ∨
      ((s.unit k).phase = .completed ∧ (s.unit k).slot = .canceled (w * g.cs))
  stopped : ∀ k, (s.unit k).failed = true → (s.unit k).phase = .idle ∧ g.total ≤ (s.unit k).last
  inGrid : ∀ k, (s.unit k).failed = false → ∀ x, x ∈ (s.unit k).candidates → x < g.units
  epochs : ∀ k, (s.unit k).stamp ≤ (s.unit k).epoch ∧
    ((s.unit k).phase = .issued → (s.unit k).stamp < (s.unit k).epoch) ∧
    ((s.unit k).phase = .completed → (s.unit k).stamp = (s.unit k).epoch)

private theorem Inv.init (g : Grid) : Inv g State.init := by
  refine ⟨?_, ?_, ?_, ?_, ?_, ?_, ?_, ?_, ?_, ?_, ?_, ?_⟩ <;> simp [State.init]

private theorem Inv.launch {g : Grid} {s : State} (inv : Inv g s) {u : Nat} (inGrid : u < g.units)
    (pending : s.launch u = .pending) : Inv g (s.launched u) := by
  obtain ⟨off, empty, clean⟩ := inv.dormant u (by simp [pending])
  unfold State.launched
  refine ⟨?_, ?_, ?_, ?_, ?_, ?_, ?_, ?_, ?_, ?_, ?_, ?_⟩
  · intro k far
    have : k ≠ u := by omega
    simpa [this] using inv.outside k far
  · intro k quiet
    by_cases e : k = u
    · simp [e] at quiet
    · simp [e] at quiet ⊢; exact inv.dormant k quiet
  · intro k run
    by_cases e : k = u
    · subst e; simp [Leader.start]
    · simp [e] at run ⊢; exact inv.awake k run
  · intro k idle
    by_cases e : k = u
    · subst e; exact ⟨[], by simp [Leader.start]⟩
    · simp [e] at idle ⊢; exact inv.head k idle
  · intro k x mem past
    by_cases e : k = u
    · subst e; simp [Leader.start] at mem ⊢; exact mem.symm
    · simp [e] at mem ⊢; exact inv.terminal k x mem past
  · intro k
    by_cases e : k = u
    · subst e; simp [Leader.start]
    · simpa [e] using inv.nodup k
  · intro k w mem work
    by_cases e : k = u
    · subst e; simp [Leader.start] at mem; subst mem; simp
    · simp [e] at mem
      have old := inv.owner k w mem work
      have : w ≠ u := by rintro rfl; simp [pending] at old
      simpa [this] using old
  · intro k done ok
    by_cases e : k = u
    · subst e; simp [Leader.start] at done
    · simp [e] at done ok ⊢
      obtain ⟨v, slot, inside, mine, fresh⟩ := inv.granted k done ok
      have : v ≠ u := by rintro rfl; simp [pending] at mine
      exact ⟨v, slot, inside, by simpa [this] using mine, fresh⟩
  · intro k w canceled
    have wu : w ≠ u := by rintro rfl; simp at canceled
    simp [wu] at canceled
    have old := inv.held k w canceled
    by_cases e : k = u
    · subst e; simp [off, empty] at old
    · simpa [e] using old
  · intro k failed
    by_cases e : k = u
    · subst e; simp [Leader.start, clean] at failed
    · simp [e] at failed ⊢; exact inv.stopped k failed
  · intro k ok x mem
    by_cases e : k = u
    · subst e; simp [Leader.start] at mem; omega
    · simp [e] at ok mem; exact inv.inGrid k ok x mem
  · intro k
    by_cases e : k = u
    · subst e; simpa [Leader.start] using (inv.epochs k).1
    · simpa [e] using inv.epochs k

private theorem Inv.issue {g : Grid} {s : State} (inv : Inv g s) {u : Nat}
    (idle : (s.unit u).phase = .idle) (valid : (s.unit u).last < g.total) : Inv g (s.asked u) := by
  unfold State.asked
  refine ⟨inv.outside, ?_, ?_, ?_, ?_, ?_, ?_, ?_, ?_, ?_, ?_, ?_⟩
  · intro k quiet
    by_cases e : k = u
    · subst e; have := (inv.dormant k quiet).1; simp [idle] at this
    · simpa [e] using inv.dormant k quiet
  · intro k run
    by_cases e : k = u
    · subst e; simpa [Leader.issue] using (inv.awake k run).2
    · simpa [e] using inv.awake k run
  · intro k idle'
    by_cases e : k = u
    · subst e; simp [Leader.issue] at idle'
    · simp [e] at idle' ⊢; exact inv.head k idle'
  · intro k x mem past
    by_cases e : k = u
    · subst e; simp [Leader.issue] at mem
      have := (inv.terminal k x mem past).2; omega
    · simp [e] at mem ⊢; exact inv.terminal k x mem past
  · intro k
    by_cases e : k = u
    · subst e; simpa [Leader.issue] using inv.nodup k
    · simpa [e] using inv.nodup k
  · intro k w mem work
    by_cases e : k = u
    · subst e; simp [Leader.issue] at mem; exact inv.owner k w mem work
    · simp [e] at mem; exact inv.owner k w mem work
  · intro k done ok
    by_cases e : k = u
    · subst e; simp [Leader.issue] at done
    · simp [e] at done ok ⊢; exact inv.granted k done ok
  · intro k w canceled
    have old := inv.held k w canceled
    by_cases e : k = u
    · subst e; simp [Leader.issue]
      rcases old with mem | ⟨done, _⟩
      · exact mem
      · simp [idle] at done
    · simpa [e] using old
  · intro k failed
    by_cases e : k = u
    · subst e; simp [Leader.issue] at failed
      have := (inv.stopped k failed).2; omega
    · simp [e] at failed ⊢; exact inv.stopped k failed
  · intro k ok x mem
    by_cases e : k = u
    · subst e; simp [Leader.issue] at ok mem; exact inv.inGrid k ok x mem
    · simp [e] at ok mem; exact inv.inGrid k ok x mem
  · intro k
    by_cases e : k = u
    · subst e; have := (inv.epochs k).1; simp [Leader.issue]; omega
    · simpa [e] using inv.epochs k

private theorem Inv.started {g : Grid} {s : State} (inv : Inv g s) {u : Nat}
    (on : (s.unit u).phase ≠ .off) : s.launch u = .running := by
  by_cases run : s.launch u = .running
  · exact run
  · exact absurd (inv.dormant u run).1 on

private theorem Inv.grant {g : Grid} {s : State} (inv : Inv g s) {u v : Nat}
    (issued : (s.unit u).phase = .issued) (inside : v < g.units) (pending : s.launch v = .pending) :
    Inv g (s.stole g u v) := by
  have running := inv.started (u := u) (by simp [issued])
  have uv : u ≠ v := by rintro rfl; simp [pending] at running
  unfold State.stole State.answered
  refine ⟨?_, ?_, ?_, ?_, ?_, ?_, ?_, ?_, ?_, ?_, ?_, ?_⟩
  · intro k far
    have : k ≠ v := by omega
    simpa [this] using inv.outside k far
  · intro k quiet
    simp at quiet
    by_cases e : k = u
    · subst e; simp [uv, running] at quiet
    · by_cases kv : k = v
      · subst kv; simpa [e] using inv.dormant k (by simp [pending])
      · simp [kv] at quiet; simpa [e] using inv.dormant k quiet
  · intro k run
    have kv : k ≠ v := by rintro rfl; simp at run
    simp [kv] at run
    by_cases e : k = u
    · subst e; simpa [Leader.respond] using (inv.awake k run).2
    · simpa [e] using inv.awake k run
  · intro k idle
    by_cases e : k = u
    · subst e; simp [Leader.respond] at idle
    · simp [e] at idle ⊢; exact inv.head k idle
  · intro k x mem past
    by_cases e : k = u
    · subst e; simp [Leader.respond] at mem
      have := (inv.terminal k x mem past).1; simp [issued] at this
    · simp [e] at mem ⊢; exact inv.terminal k x mem past
  · intro k
    by_cases e : k = u
    · subst e; simpa [Leader.respond] using inv.nodup k
    · simpa [e] using inv.nodup k
  · intro k w mem work
    have mem' : w ∈ (s.unit k).candidates := by
      by_cases e : k = u
      · subst e; simpa [Leader.respond] using mem
      · simpa [e] using mem
    have old := inv.owner k w mem' work
    have wv : w ≠ v := by rintro rfl; simp [pending] at old
    simpa [wv] using old
  · intro k done ok
    by_cases e : k = u
    · subst e
      refine ⟨v, by simp [Leader.respond], inside, by simp, ?_⟩
      simp only [put_unit, mark_unit, if_true, Leader.respond]
      intro mem
      by_cases work : v < g.total
      · have := inv.owner k v mem work; simp [pending] at this
      · have := (inv.terminal k v mem (by omega)).1; simp [issued] at this
    · simp [e] at done ok ⊢
      obtain ⟨v', slot, inside', mine, fresh⟩ := inv.granted k done ok
      have : v' ≠ v := by rintro rfl; simp [pending] at mine
      exact ⟨v', slot, inside', by simpa [this] using mine, fresh⟩
  · intro k w canceled
    simp at canceled
    by_cases wv : w = v
    · subst wv; simp at canceled; subst canceled
      right; simp [Leader.respond]
    · simp [wv] at canceled
      have old := inv.held k w canceled
      by_cases e : k = u
      · subst e; left; simp [Leader.respond]
        rcases old with mem | ⟨done, _⟩
        · exact mem
        · simp [issued] at done
      · simpa [e] using old
  · intro k failed
    by_cases e : k = u
    · subst e; simp [Leader.respond] at failed
      have := (inv.stopped k failed).1; simp [issued] at this
    · simp [e] at failed ⊢; exact inv.stopped k failed
  · intro k ok x mem
    by_cases e : k = u
    · subst e; simp [Leader.respond] at ok mem; exact inv.inGrid k ok x mem
    · simp [e] at ok mem; exact inv.inGrid k ok x mem
  · intro k
    by_cases e : k = u
    · subst e; simp [Leader.respond]
    · simpa [e] using inv.epochs k

private theorem Inv.deny {g : Grid} {s : State} (inv : Inv g s) {u : Nat}
    (issued : (s.unit u).phase = .issued) : Inv g (s.answered u .failed) := by
  have running := inv.started (u := u) (by simp [issued])
  unfold State.answered
  refine ⟨inv.outside, ?_, ?_, ?_, ?_, ?_, ?_, ?_, ?_, ?_, ?_, ?_⟩
  · intro k quiet
    by_cases e : k = u
    · subst e; exact absurd running quiet
    · simpa [e] using inv.dormant k quiet
  · intro k run
    by_cases e : k = u
    · subst e; simpa [Leader.respond] using (inv.awake k run).2
    · simpa [e] using inv.awake k run
  · intro k idle
    by_cases e : k = u
    · subst e; simp [Leader.respond] at idle
    · simp [e] at idle ⊢; exact inv.head k idle
  · intro k y mem past
    by_cases e : k = u
    · subst e; simp [Leader.respond] at mem
      have := (inv.terminal k y mem past).1; simp [issued] at this
    · simp [e] at mem ⊢; exact inv.terminal k y mem past
  · intro k
    by_cases e : k = u
    · subst e; simpa [Leader.respond] using inv.nodup k
    · simpa [e] using inv.nodup k
  · intro k w mem work
    by_cases e : k = u
    · subst e; simp [Leader.respond] at mem; exact inv.owner k w mem work
    · simp [e] at mem; exact inv.owner k w mem work
  · intro k done ok
    by_cases e : k = u
    · subst e; simp [Leader.respond, Response.ok] at ok
    · simp [e] at done ok ⊢; exact inv.granted k done ok
  · intro k w canceled
    have old := inv.held k w canceled
    by_cases e : k = u
    · subst e; left; simp [Leader.respond]
      rcases old with mem | ⟨done, _⟩
      · exact mem
      · simp [issued] at done
    · simpa [e] using old
  · intro k failed
    by_cases e : k = u
    · subst e; simp [Leader.respond] at failed
      have := (inv.stopped k failed).1; simp [issued] at this
    · simp [e] at failed ⊢; exact inv.stopped k failed
  · intro k ok y mem
    by_cases e : k = u
    · subst e; simp [Leader.respond] at ok mem; exact inv.inGrid k ok y mem
    · simp [e] at ok mem; exact inv.inGrid k ok y mem
  · intro k
    by_cases e : k = u
    · subst e; simp [Leader.respond]
    · simpa [e] using inv.epochs k

private theorem Inv.observe {g : Grid} {s : State} (pos : 0 < g.cs) (inv : Inv g s) {u : Nat}
    (done : (s.unit u).phase = .completed) : Inv g (s.readWith g.decode u) := by
  have fresh : g.decode (s.unit u).slot ∉ (s.unit u).candidates := by
    intro mem
    cases ok : (s.unit u).slot.ok with
    | true =>
      obtain ⟨v, slot, _, _, absent⟩ := inv.granted u done ok
      rw [slot, decode_canceled g pos] at mem
      exact absent mem
    | false =>
      rw [decode_stop g ok] at mem
      have := (inv.terminal u g.total mem (Nat.le_refl _)).1
      simp [done] at this
  unfold State.readWith
  refine ⟨inv.outside, ?_, ?_, ?_, ?_, ?_, ?_, ?_, ?_, ?_, ?_, ?_⟩
  · intro k quiet
    by_cases e : k = u
    · subst e; have := (inv.dormant k quiet).1; simp [done] at this
    · simpa [e] using inv.dormant k quiet
  · intro k run
    by_cases e : k = u
    · subst e
      obtain ⟨_, rest, eq⟩ := inv.awake k run
      simp only [put_unit, if_true, Leader.observeWith]
      exact ⟨by simp, g.decode (s.unit k).slot :: rest, by simp [eq]⟩
    · simpa [e] using inv.awake k run
  · intro k _
    by_cases e : k = u
    · subst e; exact ⟨(s.unit k).candidates, by simp [Leader.observeWith]⟩
    · simp [e] at *; exact inv.head k (by assumption)
  · intro k x mem past
    by_cases e : k = u
    · subst e; simp [Leader.observeWith] at mem ⊢
      rcases mem with rfl | mem
      · rfl
      · have := (inv.terminal k x mem past).1; simp [done] at this
    · simp [e] at mem ⊢; exact inv.terminal k x mem past
  · intro k
    by_cases e : k = u
    · subst e; simpa [Leader.observeWith] using ⟨fresh, inv.nodup k⟩
    · simpa [e] using inv.nodup k
  · intro k w mem work
    by_cases e : k = u
    · subst e; simp [Leader.observeWith] at mem
      rcases mem with rfl | mem
      · cases ok : (s.unit k).slot.ok with
        | true =>
          obtain ⟨v, slot, _, mine, _⟩ := inv.granted k done ok
          right; rw [slot, decode_canceled g pos]; exact mine
        | false => rw [decode_stop g ok] at work; omega
      · exact inv.owner k w mem work
    · simp [e] at mem; exact inv.owner k w mem work
  · intro k done' ok
    by_cases e : k = u
    · subst e; simp [Leader.observeWith] at done'
    · simp [e] at done' ok ⊢; exact inv.granted k done' ok
  · intro k w canceled
    have old := inv.held k w canceled
    by_cases e : k = u
    · subst e; left; simp [Leader.observeWith]
      rcases old with mem | ⟨_, slot⟩
      · exact .inr mem
      · left; rw [slot, decode_canceled g pos]
    · simpa [e] using old
  · intro k failed
    by_cases e : k = u
    · subst e; simp [Leader.observeWith] at failed ⊢
      rcases failed with bad | bad
      · have := (inv.stopped k bad).1; simp [done] at this
      · simp [decode_stop g bad]
    · simp [e] at failed ⊢; exact inv.stopped k failed
  · intro k ok x mem
    by_cases e : k = u
    · subst e; simp [Leader.observeWith] at ok mem
      rcases mem with rfl | mem
      · obtain ⟨v, slot, inside, _, _⟩ := inv.granted k done ok.2
        rw [slot, decode_canceled g pos]; exact inside
      · exact inv.inGrid k ok.1 x mem
    · simp [e] at ok mem; exact inv.inGrid k ok x mem
  · intro k
    by_cases e : k = u
    · subst e; simpa [Leader.observeWith] using (inv.epochs k).1
    · simpa [e] using inv.epochs k

theorem Reach.inv {g : Grid} {s : State} (pos : 0 < g.cs) (reach : Reach g s) : Inv g s := by
  induction reach with
  | init => exact Inv.init g
  | step _ step ih =>
    cases step with
    | launch u inGrid pending => exact ih.launch inGrid pending
    | issue u idle valid => exact ih.issue idle valid
    | grant u v issued inside pending => exact ih.grant issued inside pending
    | deny u issued => exact ih.deny issued
    | observe u done => exact ih.observe pos done

/-! ## Unique candidates -/

/-- Safety, with no progress premise: one work index is a candidate of one unit only, and
no unit's history repeats an index. -/
theorem atMostOnce {g : Grid} {s : State} (pos : 0 < g.cs) (reach : Reach g s) {w a b : Nat}
    (work : w < g.total) (left : w ∈ (s.unit a).candidates) (right : w ∈ (s.unit b).candidates) :
    a = b ∧ (s.unit a).candidates.Nodup := by
  have inv := reach.inv pos
  refine ⟨?_, inv.nodup a⟩
  rcases inv.owner a w left work with ⟨run, ea⟩ | byA <;>
    rcases inv.owner b w right work with ⟨run', eb⟩ | byB
  · exact ea.trans eb.symm
  · simp [run] at byB
  · simp [run'] at byA
  · rw [byA] at byB; injection byB

/-- A canceled cluster is retired: it never starts and publishes nothing. Its stealer is a
different, running unit, which holds the index in its response slot or in its history. -/
theorem canceledRetired {g : Grid} {s : State} (pos : 0 < g.cs) (reach : Reach g s) {u w : Nat}
    (canceled : s.launch w = .canceled u) :
    (s.unit w).phase = .off ∧ (s.unit w).candidates = [] ∧ s.launch u = .running ∧ u ≠ w ∧
      (w ∈ (s.unit u).candidates ∨
        ((s.unit u).phase = .completed ∧ (s.unit u).slot = .canceled (w * g.cs))) := by
  have inv := reach.inv pos
  have held := inv.held u w canceled
  have running : s.launch u = .running := by
    by_cases run : s.launch u = .running
    · exact run
    · obtain ⟨off, empty, _⟩ := inv.dormant u run
      simp [off, empty] at held
  obtain ⟨off, empty, _⟩ := inv.dormant w (by simp [canceled])
  exact ⟨off, empty, running, by rintro rfl; simp [canceled] at running, held⟩

/-- A cancellation is permanent. -/
theorem canceledStays {g : Grid} {s t : State} (step : Step g s t) {u w : Nat}
    (canceled : s.launch w = .canceled u) : t.launch w = .canceled u := by
  cases step with
  | launch k _ pending =>
    have : w ≠ k := by rintro rfl; simp [pending] at canceled
    simpa [State.launched, this] using canceled
  | issue k _ _ => exact canceled
  | grant k v _ _ pending =>
    have : w ≠ v := by rintro rfl; simp [pending] at canceled
    simpa [State.stole, State.answered, this] using canceled
  | deny k _ => exact canceled
  | observe k _ => exact canceled

/-- Between claims a scheduler holds no undelivered grant, so nothing is in flight when it
returns: `close_claims` has nothing to do. -/
theorem idleHoldsNothing {g : Grid} {s : State} (pos : 0 < g.cs) (reach : Reach g s) {u w : Nat}
    (idle : (s.unit u).phase = .idle) (canceled : s.launch w = .canceled u) :
    w ∈ (s.unit u).candidates := by
  rcases (reach.inv pos).held u w canceled with mem | ⟨done, _⟩
  · exact mem
  · simp [idle] at done

/-- The coverage premise, not derived here: every cluster started or was canceled, and
every started scheduler left its claim loop. -/
structure Settled (g : Grid) (s : State) : Prop where
  resolved : ∀ k, k < g.units → s.launch k ≠ .pending
  exited : ∀ k, s.launch k = .running → (s.unit k).phase = .idle ∧ g.total ≤ (s.unit k).last

/-- In a settled launch each work index has exactly one holder: its own cluster, whose
first candidate it is, or the unit that canceled that cluster. -/
theorem holder {g : Grid} {s : State} (pos : 0 < g.cs) (grid : g.total ≤ g.units)
    (reach : Reach g s) (done : Settled g s) {w : Nat} (work : w < g.total) :
    ∃ u, u < g.units ∧ s.launch u = .running ∧ w ∈ (s.unit u).candidates ∧
      (u = w ∨ s.launch w = .canceled u) ∧ ∀ other, w ∈ (s.unit other).candidates → other = u := by
  have inv := reach.inv pos
  have started {u : Nat} (run : s.launch u = .running) : u < g.units := by
    apply Nat.lt_of_not_le
    intro far
    simp [inv.outside u far] at run
  have only {u : Nat} (mem : w ∈ (s.unit u).candidates) (other : Nat)
      (also : w ∈ (s.unit other).candidates) : other = u := (atMostOnce pos reach work also mem).1
  cases launch : s.launch w with
  | pending => exact absurd launch (done.resolved w (by omega))
  | running =>
    obtain ⟨_, rest, eq⟩ := inv.awake w launch
    have mem : w ∈ (s.unit w).candidates := by simp [eq]
    exact ⟨w, started launch, launch, mem, .inl rfl, only mem⟩
  | canceled u =>
    obtain ⟨_, _, run, _, _⟩ := canceledRetired pos reach launch
    have mem := idleHoldsNothing pos reach (done.exited u run).1 launch
    exact ⟨u, started run, run, mem, .inr rfl, only mem⟩

private theorem countOne {l : List Nat} {a : Nat} (nodup : l.Nodup) (mem : a ∈ l) :
    l.count a = 1 := by
  induction l with
  | nil => simp at mem
  | cons b rest ih =>
    obtain ⟨absent, tail⟩ := List.nodup_cons.mp nodup
    rcases List.mem_cons.mp mem with rfl | later
    · simp [List.count_eq_zero.mpr absent]
    · have : b ≠ a := by rintro rfl; exact absent later
      simp [List.count_cons, this, ih tail later]

/-- Exactly once: the index is a candidate of one unit, once, and of no other unit. -/
theorem eachCandidateOnce {g : Grid} {s : State} (pos : 0 < g.cs) (grid : g.total ≤ g.units)
    (reach : Reach g s) (done : Settled g s) {w : Nat} (work : w < g.total) :
    ∃ u, (s.unit u).candidates.count w = 1 ∧
      ∀ other, other ≠ u → (s.unit other).candidates.count w = 0 := by
  obtain ⟨u, _, _, mem, _, only⟩ := holder pos grid reach done work
  exact ⟨u, countOne ((reach.inv pos).nodup u) mem,
    fun other differs => List.count_eq_zero.mpr fun also => differs (only other also)⟩

/-! ## Published work

`_publish_kept` claims past a candidate the mapping drops while the same ring stage stays
open, so a candidate is published only if the mapping keeps it. -/

/-- What a unit's roles receive, newest first; `keep` is the mapping's verdict per index. -/
def State.published (g : Grid) (keep : Nat → Bool) (s : State) (u : Nat) : List Nat :=
  (s.unit u).candidates.filter fun w => decide (w < g.total) && keep w

theorem mem_published {g : Grid} {keep : Nat → Bool} {s : State} {u w : Nat} :
    w ∈ s.published g keep u ↔ w ∈ (s.unit u).candidates ∧ w < g.total ∧ keep w = true := by
  simp [State.published]

/-- Each kept index is published by exactly one unit, once. A dropped index is a candidate
of one unit (`eachCandidateOnce`) and published by none. -/
theorem eachKeptOnce {g : Grid} {s : State} (pos : 0 < g.cs) (grid : g.total ≤ g.units)
    (reach : Reach g s) (done : Settled g s) (keep : Nat → Bool) {w : Nat} (work : w < g.total) :
    (keep w = true → ∃ u, (s.published g keep u).count w = 1 ∧
      ∀ other, other ≠ u → (s.published g keep other).count w = 0) ∧
    (keep w = false → ∀ u, w ∉ s.published g keep u) := by
  refine ⟨fun kept => ?_, fun dropped u mem => by simp [(mem_published.mp mem).2.2] at dropped⟩
  obtain ⟨u, _, _, mem, _, only⟩ := holder pos grid reach done work
  have nodup : (s.published g keep u).Nodup :=
    ((reach.inv pos).nodup u).sublist List.filter_sublist
  exact ⟨u, countOne nodup (mem_published.mpr ⟨mem, work, kept⟩), fun other differs =>
    List.count_eq_zero.mpr fun also => differs (only other (mem_published.mp also).1)⟩

/-- The leader publishes to every CTA of its cluster. That broadcast is part of this
definition, not a result about the work ring. -/
def State.ctaReceives (g : Grid) (keep : Nat → Bool) (s : State) (cta w : Nat) : Prop :=
  w ∈ s.published g keep (firstUnit g.cs cta)

/-- The CTAs that receive a kept index are exactly the `cs` CTAs of one launched cluster. -/
theorem oneClusterPerWork {g : Grid} {s : State} (pos : 0 < g.cs) (grid : g.total ≤ g.units)
    (reach : Reach g s) (done : Settled g s) {keep : Nat → Bool} {w : Nat} (work : w < g.total)
    (kept : keep w = true) :
    ∃ u, u < g.units ∧
      ∀ cta, s.ctaReceives g keep cta w ↔ u * g.cs ≤ cta ∧ cta < (u + 1) * g.cs := by
  obtain ⟨u, inside, _, mem, _, only⟩ := holder pos grid reach done work
  refine ⟨u, inside, fun cta => ?_⟩
  have cluster : firstUnit g.cs cta = u ↔ u * g.cs ≤ cta ∧ cta < (u + 1) * g.cs := by
    rw [firstUnit, Nat.div_eq_iff pos, Nat.succ_mul]
    omega
  rw [← cluster]
  exact ⟨fun got => only _ (mem_published.mp got).1,
    fun eq => by simpa [State.ctaReceives, eq] using mem_published.mpr ⟨mem, work, kept⟩⟩

/-! ## The proper-use contract -/

/-- At the read of a completed response: the bytes belong to the request just issued; a
success decodes to a valid index naming a retired cluster that is not yet among this
unit's candidates; a failure decodes to the terminal index. -/
theorem observeContract {g : Grid} {s : State} (pos : 0 < g.cs) (grid : g.units = max g.total 1)
    (reach : Reach g s) {u : Nat} (done : (s.unit u).phase = .completed) :
    (s.unit u).stamp = (s.unit u).epoch ∧
      ((s.unit u).slot.ok = true → ∃ v, g.decode (s.unit u).slot = v ∧ v < g.total ∧
        s.launch v = .canceled u ∧ (s.unit v).candidates = [] ∧ v ∉ (s.unit u).candidates) ∧
      ((s.unit u).slot.ok = false → g.decode (s.unit u).slot = g.total) := by
  have inv := reach.inv pos
  refine ⟨(inv.epochs u).2.2 done, fun ok => ?_, decode_stop g⟩
  obtain ⟨v, slot, inside, mine, absent⟩ := inv.granted u done ok
  obtain ⟨_, rest, eq⟩ := inv.awake u (inv.started (by simp [done]))
  have own : u < g.total := by
    apply Nat.lt_of_not_le
    intro past
    have := (inv.terminal u u (by simp [eq]) past).1
    simp [done] at this
  refine ⟨v, by rw [slot, decode_canceled g pos], ?_, mine, (canceledRetired pos reach mine).2.1,
    absent⟩
  rw [grid] at inside
  omega

/-- No request follows an observed failure: the loop guard `cursor.valid` is false from
then on, which is what PTX requires of the requesting CTA. -/
theorem noRequestAfterFailure {g : Grid} {s : State} (pos : 0 < g.cs) (reach : Reach g s) {u : Nat}
    (valid : (s.unit u).last < g.total) :
    (s.unit u).failed = false := by
  cases failed : (s.unit u).failed with
  | false => rfl
  | true => have := ((reach.inv pos).stopped u failed).2; omega

/-- No false stop: a scheduler whose last candidate is terminal observed a failed response,
unless the space is empty and its one unit never asked. -/
theorem stopReason {g : Grid} {s : State} (pos : 0 < g.cs) (grid : g.units = max g.total 1)
    (reach : Reach g s) {u : Nat} (idle : (s.unit u).phase = .idle)
    (past : g.total ≤ (s.unit u).last) : (s.unit u).failed = true ∨ g.total = 0 := by
  have inv := reach.inv pos
  cases failed : (s.unit u).failed with
  | true => exact .inl rfl
  | false =>
    obtain ⟨rest, eq⟩ := inv.head u idle
    have := inv.inGrid u failed (s.unit u).last (by simp [eq])
    rw [grid] at this
    exact .inr (by omega)

/-- A stopped unit takes part in no later transition: no request, no response, no read,
and no cancellation of its own cluster. -/
theorem stoppedStays {g : Grid} {s t : State} (pos : 0 < g.cs) (reach : Reach g s)
    (step : Step g s t) {u : Nat} (failed : (s.unit u).failed = true) :
    t.unit u = s.unit u ∧ t.launch u = s.launch u := by
  have inv := reach.inv pos
  obtain ⟨idle, past⟩ := inv.stopped u failed
  have run := inv.started (u := u) (by simp [idle])
  cases step with
  | launch k _ pending =>
    have : u ≠ k := by rintro rfl; simp [pending] at run
    simp [State.launched, this]
  | issue k _ valid =>
    have : u ≠ k := by rintro rfl; omega
    simp [State.asked, this]
  | grant k v issued _ pending =>
    have uk : u ≠ k := by rintro rfl; simp [idle] at issued
    have uv : u ≠ v := by rintro rfl; simp [pending] at run
    simp [State.stole, State.answered, uk, uv]
  | deny k issued =>
    have : u ≠ k := by rintro rfl; simp [idle] at issued
    simp [State.answered, this]
  | observe k done =>
    have : u ≠ k := by rintro rfl; simp [idle] at done
    simp [State.readWith, this]

/-- Every started unit of a settled nonempty launch read a failed response: the refused
query of `historical` was on each unit's path, not in a corner. -/
theorem everyUnitReadsAFailure {g : Grid} {s : State} (pos : 0 < g.cs)
    (grid : g.units = max g.total 1) (reach : Reach g s) (done : Settled g s)
    (nonempty : 0 < g.total) {u : Nat} (run : s.launch u = .running) :
    (s.unit u).failed = true := by
  obtain ⟨idle, past⟩ := done.exited u run
  rcases stopReason pos grid reach idle past with failed | empty
  · exact failed
  · omega

/-- While a request is outstanding the slot still holds the previous request's bytes. -/
theorem staleUntilComplete {g : Grid} {s : State} (pos : 0 < g.cs) (reach : Reach g s) {u : Nat}
    (issued : (s.unit u).phase = .issued) : (s.unit u).stamp < (s.unit u).epoch :=
  ((reach.inv pos).epochs u).2.1 issued

/-- Control for `grid = total`: on a grid capped below the item count, work `g.units` is
never a candidate, whatever the hardware answers. -/
theorem cappedGridLosesWork {g : Grid} {s : State} (pos : 0 < g.cs) (capped : g.units < g.total)
    (reach : Reach g s) (u : Nat) : g.units ∉ (s.unit u).candidates := by
  intro mem
  have inv := reach.inv pos
  have out := inv.outside g.units (Nat.le_refl _)
  rcases inv.owner u _ mem capped with ⟨run, _⟩ | stolen
  · simp [out] at run
  · simp [out] at stolen

/-! ## Controls: one changed premise or one changed line each -/

private def three : Grid := Grid.launched 3 1

/-- Unit 0 runs, has asked once, and the hardware canceled cluster 1 for it. -/
private def inFlight : State := ((State.init.launched 0).asked 0).stole three 0 1

private theorem inFlight_reach : Reach three inFlight :=
  ((Reach.init.step (.launch 0 (by decide) rfl)).step (.issue 0 rfl (by decide))).step
    (.grant 0 1 rfl (by decide) rfl)

/-- A scheduler that returned here, without waiting for its request, would lose work 1:
its cluster is retired and only unit 0's unread slot names it. -/
example : Reach three inFlight ∧ inFlight.launch 1 = .canceled 0 ∧
    1 ∉ (inFlight.unit 0).candidates ∧ (inFlight.unit 1).candidates = [] :=
  ⟨inFlight_reach, by decide⟩

/-- Unit 0 read that response and asked again; the slot still holds the old bytes. -/
private def asking : State := (inFlight.readWith three.decode 0).asked 0

private theorem asking_reach : Reach three asking :=
  (inFlight_reach.step (.observe 0 rfl)).step (.issue 0 rfl (by decide))

/-- Reading before the completion decodes the previous grant again: work 1 twice. -/
example : Reach three asking ∧ (asking.unit 0).phase = .issued ∧
    ((asking.readWith three.decode 0).unit 0).candidates = [1, 1, 0] :=
  ⟨asking_reach, by decide⟩

/-- Units 0 and 1 run and both have a request outstanding; unit 0 was granted cluster 2. -/
private def twoAsk : State :=
  ((((State.init.launched 0).launched 1).asked 0).asked 1).stole three 0 2

private theorem twoAsk_reach : Reach three twoAsk :=
  ((((Reach.init.step (.launch 0 (by decide) rfl)).step (.launch 1 (by decide) rfl)).step
    (.issue 0 rfl (by decide))).step (.issue 1 rfl (by decide))).step
    (.grant 0 2 rfl (by decide) rfl)

/-- Without grant exclusion, a second successful response naming cluster 2 makes work 2 a
candidate of both units, although each scheduler follows the protocol. -/
example : Reach three twoAsk ∧
    let t := ((twoAsk.answered 1 (.canceled 2)).readWith three.decode 0).readWith three.decode 1
    (t.unit 0).candidates = [2, 0] ∧ (t.unit 1).candidates = [2, 1] :=
  ⟨twoAsk_reach, by decide⟩

/-- Without launch exclusion, the canceled cluster 2 starts anyway and repeats work 2. -/
example : let t := (twoAsk.readWith three.decode 0).launched 2
    (t.unit 0).candidates = [2, 0] ∧ (t.unit 2).candidates = [2] := by decide

/-- `claim_next` without `// cs`. -/
private def undivided (g : Grid) : Response → Nat
  | .failed => g.total
  | .canceled x => x

private def pairs : Grid := Grid.launched 3 2
private def pairSteal : State := ((State.init.launched 0).asked 0).stole pairs 0 1

private theorem pairSteal_reach : Reach pairs pairSteal :=
  ((Reach.init.step (.launch 0 (by decide) rfl)).step (.issue 0 rfl (by decide))).step
    (.grant 0 1 rfl (by decide) rfl)

/-- In a pair, the first CTA of cluster 1 is CTA 2. Undivided, unit 0 takes work 2, whose
own cluster can still start, and never work 1. The divided decode takes work 1. -/
example : Reach pairs pairSteal ∧
    ((pairSteal.readWith (undivided pairs) 0).unit 0).candidates = [2, 0] ∧
    pairSteal.launch 1 = .canceled 0 ∧ pairSteal.launch 2 = .pending ∧
    ((pairSteal.readWith pairs.decode 0).unit 0).candidates = [1, 0] :=
  ⟨pairSteal_reach, by decide⟩

private def twoPairs : Grid := Grid.launched 2 2
private def lastSteal : State := ((State.init.launched 0).asked 0).stole twoPairs 0 1

/-- With two pairs the undivided coordinate equals `total`: a successful steal is read as
the terminal index, so the unit stops without a failure and work 1 is lost. -/
example : let t := lastSteal.readWith (undivided twoPairs) 0
    (t.unit 0).last = twoPairs.total ∧ (t.unit 0).failed = false ∧
    t.launch 1 = .canceled 0 ∧ 1 ∉ (t.unit 0).candidates := by decide

/-- Unit 0 asked and the hardware answered with a failure. -/
private def denied : State := ((State.init.launched 0).asked 0).answered 0 .failed

/-- The stop itself: the guarded read yields the terminal index, the historical read is
refused at its coordinate query. -/
example : Reach three denied ∧ (denied.unit 0).phase = .completed ∧
    three.guardedRead (denied.unit 0).slot = some three.total ∧
    (denied.unit 0).slot.run historical = none :=
  ⟨(Reach.init.step (.launch 0 (by decide) rfl)).step (.issue 0 rfl (by decide)) |>.step
    (.deny 0 rfl), by decide⟩

private def two : Grid := Grid.launched 2 1

/-- One unit runs both indices: it steals cluster 1, then is refused. -/
private def alone : State :=
  (((((State.init.launched 0).asked 0).stole two 0 1).readWith two.decode 0).asked 0).answered
    0 .failed |>.readWith two.decode 0

private theorem alone_reach : Reach two alone :=
  (((((Reach.init.step (.launch 0 (by decide) rfl)).step (.issue 0 rfl (by decide))).step
    (.grant 0 1 rfl (by decide) rfl)).step (.observe 0 rfl)).step (.issue 0 rfl (by decide))).step
    (.deny 0 rfl) |>.step (.observe 0 rfl)

/-- Candidates are not published items: a mapping that drops both indices leaves the same
three candidates and publishes nothing; one that keeps both publishes 1 and 0. -/
example : Reach two alone ∧ (alone.unit 0).candidates = [2, 1, 0] ∧
    alone.published two (fun _ => false) 0 = [] ∧ alone.published two (fun _ => true) 0 = [1, 0] :=
  ⟨alone_reach, by decide⟩

end Warpdrive.CancelWork
