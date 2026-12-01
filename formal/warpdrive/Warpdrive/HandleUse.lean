import Warpdrive.FanoutPaths
import Warpdrive.JoinCounter

/-! Consumer `Span`, `Preview` (`peek`) and `consume_unread()` of `attn_gym/warpdrive/channels.py`,
on one physical stage of a CTA-local mbarrier `JOIN` channel.

Three layers. (1) What one consumer end emits for the stage, as a list of `Op`s, from a list of
statements; a loop is traced once and run `n` times. (2) Two checkers on that list: `bracketed`
(every load lies between a FULL poll of its own generation and the end's EMPTY arrival) and
`fenced` (no arrival with an unfenced load). (3) A machine in which only polls and the
producer wait; loads, fences and arrivals are unguarded and EMPTY is a number. Its stage
component is `Fanout.State`, and under `bracketed` scripts every run projects onto a
`Fanout.Joined` run, so the existing handoff theorems apply to span, preview and handle loads.

Not modelled or assumed here: PTX memory order (see `../HandleUse.md`), the producer's own
discipline (`Fanout`'s guards), the ring-to-stage projection, `ROUND_ROBIN`/`EXCLUSIVE` sides,
named channels, try tokens, raw `end.state`, producer spans beyond their local lowering, and
progress of any enabled step. -/
namespace Warpdrive.HandleUse
open Fanout (State Action Window)
open JoinCounter (Binding)

/-- What one consumer end does to one physical stage. `g` is a proof-side label: the number of
times this end took the stage before (its cursor), of which the device sees only `g % 2`.
`poll`: a blocking mbarrier parity wait on FULL (`_parity_wait`). `load`: one executed read of
the stage, not the creation of a view. `fence`: the channel's release fences. `arrive`: one
EMPTY arrival. -/
inductive Op where
  | poll (g : Nat)
  | load (g : Nat)
  | fence
  | arrive
  deriving DecidableEq, Repr

/-- Strict proper use, examining the whole list. `seen`: the end polled FULL of generation `g`
and has not arrived since. Every poll names `g`; a load needs `seen` and names `g`; an arrival
needs `seen` and moves to `g + 1`. A list may stop anywhere (the last lease need not close). -/
def bracketed : Bool → Nat → List Op → Bool
  | _, _, [] => true
  | _, g, .poll h :: rest => h == g && bracketed true g rest
  | seen, g, .load h :: rest => seen && h == g && bracketed seen g rest
  | seen, g, .fence :: rest => bracketed seen g rest
  | seen, g, .arrive :: rest => seen && bracketed false (g + 1) rest

/-- The machine's invariant, weaker than `bracketed` in one place: a poll of `g + 1` while
holding `g` is admitted and the ops after it are **not examined**. `parked_forever` is the
justification: on one physical stage that poll never passes, so the suffix never runs. It exists
to state that deadlock (`_check_hold`); no lowering theorem below uses the escape. -/
def admissible : Bool → Nat → List Op → Bool
  | _, _, [] => true
  | seen, g, .poll h :: rest => (h == g && admissible true g rest) || (seen && h == g + 1)
  | seen, g, .load h :: rest => seen && h == g && admissible seen g rest
  | seen, g, .fence :: rest => admissible seen g rest
  | seen, g, .arrive :: rest => seen && admissible false (g + 1) rest

theorem bracketed_admissible : ∀ (ops : List Op) (seen : Bool) (g : Nat),
    bracketed seen g ops = true → admissible seen g ops = true
  | [], _, _, _ => rfl
  | .poll h :: rest, seen, g, ok => by
    simp only [bracketed, Bool.and_eq_true] at ok
    simp [admissible, ok.1, bracketed_admissible rest true g ok.2]
  | .load h :: rest, seen, g, ok => by
    simp only [bracketed, Bool.and_eq_true] at ok
    obtain ⟨⟨rfl, same⟩, tail⟩ := ok
    simp [admissible, same, bracketed_admissible rest true g tail]
  | .fence :: rest, seen, g, ok => by
    simpa [admissible] using bracketed_admissible rest seen g (by simpa [bracketed] using ok)
  | .arrive :: rest, seen, g, ok => by
    simp only [bracketed, Bool.and_eq_true] at ok
    simp [admissible, ok.1, bracketed_admissible rest false (g + 1) ok.2]

/-- Program order of one lane only. `dirty`: a load since the lane's last fence. An arrival
needs `dirty = false`: the fence comes after the lane's loads and before its arrival. -/
def fenced : Bool → List Op → Bool
  | _, [] => true
  | dirty, .poll _ :: rest => fenced dirty rest
  | _, .load _ :: rest => fenced true rest
  | _, .fence :: rest => fenced false rest
  | dirty, .arrive :: rest => !dirty && fenced false rest

def loads (g : Nat) : Nat → List Op
  | 0 => []
  | k + 1 => .load g :: loads g k

/-- `_End._signal`: the channel fences, when the close runs them, then the arrival. -/
def close (fence : Bool) : List Op := if fence then [.fence, .arrive] else [.arrive]

/-- The counted loop of a span, one entry of `trips` per iteration (its load count). `begin(i)`
polls where `waitAt i`, `release(i)` signals where `closeAt i`. `Span.begin` and `_finish` use
`i == 0` and `i == trips - 1`; the controls pass other guards to the same function. -/
def spanBody (waitAt closeAt : Nat → Bool) (g : Nat) (signal : List Op) : Nat → List Nat → List Op
  | _, [] => []
  | i, k :: more => (if waitAt i then [.poll g] else []) ++ loads g k ++
      (if closeAt i then signal else []) ++ spanBody waitAt closeAt g signal (i + 1) more

/-- One consumer call on the stage, with the loads made through what it returns.
`peek k`: `p = end.peek()` and `k` loads through `p` before the next statement.
`handle k`: `h = end.wait()`, `k` loads, `h.release()`.
`span trips after`: `s = end.span()` and a loop of `trips.length` iterations; `none` closes with
`release(i)` in the loop, `some k` with `release()` after it and `k` more loads.
`unread`: `end.consume_unread()`. -/
inductive Stmt where
  | peek (reads : Nat)
  | handle (reads : Nat)
  | span (trips : List Nat) (after : Option Nat)
  | unread
  deriving DecidableEq, Repr

/-- `fence`: the channel declares release fences for this role. `previewed`: the flag
`consume_unread` was lowered with (`annotate` for the trace-order rule, `uniform` for the
conservative one). `peek` polls (it blocks) but neither arrives nor advances. -/
def Stmt.ops (fence : Bool) (g : Nat) (previewed : Bool) : Stmt → List Op
  | .peek k => .poll g :: loads g k
  | .handle k => .poll g :: loads g k ++ close fence
  | .span trips none => spanBody (· == 0) (· + 1 == trips.length) g (close fence) 0 trips
  | .span trips (some k) =>
      spanBody (· == 0) (fun _ => false) g [] 0 trips ++ loads g k ++ close fence
  | .unread => .poll g :: close (fence && previewed)

/-- The statement takes the epoch: it advances the end (`_next`) and adopts its previews. -/
def Stmt.owns : Stmt → Bool
  | .peek _ => false
  | _ => true

def Stmt.next (g : Nat) (s : Stmt) : Nat := if s.owns then g + 1 else g

/-- `_counted_loop` accepts only `upper >= 1`: a span's loop has at least one trip. -/
def Stmt.WF : Stmt → Prop
  | .span trips _ => trips ≠ []
  | _ => True

theorem loads_add (g a b : Nat) : loads g (a + b) = loads g a ++ loads g b := by
  induction a with
  | zero => simp [loads]
  | succ a ih => rw [Nat.add_right_comm]; simp [loads, ih]

private theorem spanTail (g : Nat) (signal : List Op) (n : Nat) :
    ∀ (trips : List Nat) (i : Nat), trips ≠ [] → 0 < i → i + trips.length = n →
      spanBody (· == 0) (· + 1 == n) g signal i trips = loads g trips.sum ++ signal
  | [], _, ne, _, _ => absurd rfl ne
  | [k], i, _, pos, len => by
    have first : (i == 0) = false := by simp; omega
    have last : (i + 1 == n) = true := by simp at len ⊢; omega
    simp [spanBody, first, last]
  | k :: k' :: more, i, _, pos, len => by
    have ih := spanTail g signal n (k' :: more) (i + 1) (by simp) (by omega)
      (by simp at len ⊢; omega)
    have first : (i == 0) = false := by simp; omega
    have last : (i + 1 == n) = false := by simp at len ⊢; omega
    rw [spanBody, ih]
    simp [first, last, loads_add]

theorem span_in_loop (g : Nat) (signal : List Op) {trips : List Nat} (some : trips ≠ []) :
    spanBody (· == 0) (· + 1 == trips.length) g signal 0 trips =
      .poll g :: loads g trips.sum ++ signal := by
  match trips, some with
  | [k], _ => simp [spanBody]
  | k :: k' :: more, _ =>
    rw [spanBody, spanTail g signal _ (k' :: more) 1 (by simp) (by omega) (by simp; omega)]
    simp [loads_add]

private theorem spanOpen (g : Nat) : ∀ (trips : List Nat) (i : Nat), 0 < i →
    spanBody (· == 0) (fun _ => false) g [] i trips = loads g trips.sum
  | [], _, _ => by simp [spanBody, loads]
  | k :: more, i, pos => by
    have first : (i == 0) = false := by simp; omega
    rw [spanBody, spanOpen g more (i + 1) (by omega)]
    simp [first, loads_add]

theorem span_after_loop (g : Nat) {trips : List Nat} (some : trips ≠ []) :
    spanBody (· == 0) (fun _ => false) g [] 0 trips = .poll g :: loads g trips.sum := by
  match trips, some with
  | k :: more, _ =>
    rw [spanBody, spanOpen g more 1 (by omega)]
    simp [loads_add]

/-- A span is the handle whose body is the whole loop: one poll, every trip's loads, one close.
Whatever holds of a handle's ops therefore holds of the loads in every trip. -/
theorem span_eq_handle (fence : Bool) (g : Nat) (p : Bool) {trips : List Nat} (after : Option Nat)
    (some : trips ≠ []) : (Stmt.span trips after).ops fence g p =
      (Stmt.handle (trips.sum + after.getD 0)).ops fence g p := by
  cases after with
  | none => simp [Stmt.ops, span_in_loop g _ some]
  | some k => simp [Stmt.ops, span_after_loop g some, loads_add]

private theorem bracketed_loads (g : Nat) (rest : List Op) :
    ∀ k, bracketed true g (loads g k ++ rest) = bracketed true g rest
  | 0 => rfl
  | k + 1 => by simp [loads, bracketed, bracketed_loads g rest k]

private theorem bracketed_close (fence : Bool) (g : Nat) (rest : List Op) :
    bracketed true g (close fence ++ rest) = bracketed false (g + 1) rest := by
  cases fence <;> simp [close, bracketed]

theorem bracketed_ops {s : Stmt} (wf : s.WF) (fence : Bool) (g : Nat) (p seen : Bool)
    {rest : List Op} (tail : bracketed (!s.owns) (s.next g) rest = true) :
    bracketed seen g (s.ops fence g p ++ rest) = true := by
  have handle (k : Nat) (tail : bracketed false (g + 1) rest = true) :
      bracketed seen g ((Stmt.handle k).ops fence g p ++ rest) = true := by
    simp [Stmt.ops, bracketed, bracketed_loads, bracketed_close, tail]
  cases s with
  | peek k => simpa [Stmt.ops, bracketed, bracketed_loads, Stmt.owns, Stmt.next] using tail
  | handle k => exact handle k tail
  | span trips after => rw [span_eq_handle fence g p after wf]; exact handle _ tail
  | unread => simpa [Stmt.ops, bracketed, bracketed_close, Stmt.owns, Stmt.next] using tail

/-- Whether a preview is outstanding after the statement: `peek` appends to `_rec.previews`,
every owning call adopts them. -/
def Stmt.flag : Stmt → Bool
  | .peek _ => true
  | _ => false

/-- The trace-order rule (`_rec.previews` at `4f964a85`): one tracing pass in source order,
each statement with the flag it was traced under. -/
def annotate (previewed : Bool) : List Stmt → List (Stmt × Bool)
  | [] => []
  | s :: rest => (s, previewed) :: annotate s.flag rest

def outstanding (previewed : Bool) : List Stmt → Bool
  | [] => previewed
  | s :: rest => outstanding s.flag rest

/-- Run traced statements. The cursor `g` is runtime state; the flags are fixed by the trace. -/
def emit (fence : Bool) : Nat → List (Stmt × Bool) → List Op
  | _, [] => []
  | g, (s, p) :: rest => s.ops fence g p ++ emit fence (s.next g) rest

/-- Straight-line code: trace order is execution order, so the traced flags are the true ones. -/
abbrev lower (fence : Bool) (g : Nat) (previewed : Bool) (stmts : List Stmt) : List Op :=
  emit fence g (annotate previewed stmts)

/-- Whatever flags the trace recorded: grants do not depend on the fence decision. -/
theorem bracketed_emit (fence : Bool) : ∀ (traced : List (Stmt × Bool)) (seen : Bool) (g : Nat),
    (∀ x ∈ traced, x.1.WF) → bracketed seen g (emit fence g traced) = true
  | [], _, _, _ => by simp [emit, bracketed]
  | (s, p) :: rest, seen, g, wf => by
    have here : s.WF := wf (s, p) (by simp)
    have ih := bracketed_emit fence rest (!s.owns) (s.next g) fun x mem => wf x (by simp [mem])
    simpa [emit] using bracketed_ops here fence g p seen (by simpa using ih)

private theorem mem_annotate {x : Stmt × Bool} : ∀ {stmts : List Stmt} {p : Bool},
    x ∈ annotate p stmts → x.1 ∈ stmts
  | [], _, h => by simp [annotate] at h
  | s :: rest, p, h => by
    simp only [annotate, List.mem_cons] at h
    rcases h with rfl | h
    · simp
    · exact List.mem_cons_of_mem _ (mem_annotate h)

theorem lower_bracketed (fence : Bool) (g : Nat) (p seen : Bool) {stmts : List Stmt}
    (wf : ∀ s ∈ stmts, s.WF) : bracketed seen g (lower fence g p stmts) = true :=
  bracketed_emit fence _ seen g fun x mem => wf x.1 (mem_annotate mem)

private theorem fenced_loads_fence (g : Nat) (rest : List Op) :
    ∀ (k : Nat) (d : Bool), fenced d (loads g k ++ .fence :: rest) = fenced false rest
  | 0, d => by simp [loads, fenced]
  | k + 1, d => by simp [loads, fenced, fenced_loads_fence g rest k]

private theorem fenced_loads (g : Nat) (rest : List Op) :
    ∀ (k : Nat) (d : Bool), ∃ d', fenced d (loads g k ++ rest) = fenced d' rest
  | 0, d => ⟨d, rfl⟩
  | k + 1, _ => by simpa [loads, fenced] using fenced_loads g rest k true

/-- On a fenced channel, straight-line code never arrives with an unfenced load. `d → p`: an
unfenced load at entry was made through a preview that is still outstanding. -/
theorem lower_fenced : ∀ (stmts : List Stmt) (g : Nat) (p d : Bool), (∀ s ∈ stmts, s.WF) →
    (d = true → p = true) → fenced d (lower true g p stmts) = true
  | [], _, _, _, _, _ => by simp [lower, annotate, emit, fenced]
  | s :: rest, g, p, d, wf, known => by
    have here : s.WF := wf s (by simp)
    have tail (d' : Bool) (ok : d' = true → s.flag = true) :=
      lower_fenced rest (s.next g) s.flag d' (fun x mem => wf x (by simp [mem])) ok
    have handle (k : Nat) : fenced d ((Stmt.handle k).ops true g p ++
        lower true (g + 1) false rest) = true := by
      have := lower_fenced rest (g + 1) false false (fun x mem => wf x (by simp [mem])) (by simp)
      simpa [Stmt.ops, close, fenced, fenced_loads_fence] using this
    cases s with
    | peek k =>
      obtain ⟨d', eq⟩ := fenced_loads g (lower true g true rest) k d
      have := tail d' (by simp [Stmt.flag])
      simpa [lower, annotate, emit, Stmt.ops, fenced, Stmt.next, Stmt.owns, Stmt.flag, eq]
        using this
    | handle k => simpa [lower, annotate, emit, Stmt.next, Stmt.owns, Stmt.flag] using handle k
    | span trips after =>
      have := handle (trips.sum + after.getD 0)
      rw [← span_eq_handle true g p after here] at this
      simpa [lower, annotate, emit, Stmt.next, Stmt.owns, Stmt.flag] using this
    | unread =>
      have := tail false (by simp)
      cases p
      · have clean : d = false := by cases d <;> simp_all
        subst clean
        simpa [lower, annotate, emit, Stmt.ops, close, fenced, Stmt.next, Stmt.owns, Stmt.flag]
          using this
      · simpa [lower, annotate, emit, Stmt.ops, close, fenced, Stmt.next, Stmt.owns, Stmt.flag]
          using this

private theorem fenced_preview (g : Nat) (tail : List Op) : ∀ (k : Nat) (d : Bool),
    fenced d (loads g k ++ .poll g :: tail) = fenced (d || decide (0 < k)) tail
  | 0, d => by simp [loads, fenced]
  | k + 1, d => by simp [loads, fenced, fenced_preview g tail k]

/-- The pass after a preview needs its fence exactly when the preview was loaded from. The
code's rule (fence iff a preview is outstanding) is that, plus a fence for an unread preview. -/
theorem unread_fence_iff (g k : Nat) (fence : Bool) (rest : List Op) :
    fenced false ((Stmt.peek k).ops true g false ++ .poll g :: close fence ++ rest) = true ↔
      (k = 0 ∨ fence = true) ∧ fenced false rest = true := by
  have step := fenced_preview g (close fence ++ rest) k false
  simp only [Stmt.ops, List.cons_append, List.append_assoc, fenced, Bool.false_or] at step ⊢
  rw [step]
  cases fence <;> cases k <;> simp [close, fenced]

def rep {α : Type} : Nat → List α → List α
  | 0, _ => []
  | n + 1, xs => xs ++ rep n xs

/-- `pre; for _ in range(n): body; post` on one end. Tracing visits `body` once, whatever `n`. -/
structure Loop where
  pre : List Stmt
  body : List Stmt
  post : List Stmt

def Loop.entry (l : Loop) : Bool := outstanding false l.pre
def Loop.exit (l : Loop) : Bool := outstanding l.entry l.body

/-- What runs: `n` copies of the body, each with the flags of the single traced copy, and `post`
with the flags left by that copy. -/
def Loop.traced (l : Loop) (n : Nat) : List (Stmt × Bool) :=
  annotate false l.pre ++ rep n (annotate l.entry l.body) ++ annotate l.exit l.post

def Loop.unrolled (l : Loop) (n : Nat) : List Stmt := l.pre ++ rep n l.body ++ l.post

def Loop.emit (fence : Bool) (l : Loop) (n : Nat) : List Op := HandleUse.emit fence 0 (l.traced n)

def Loop.WF (l : Loop) : Prop := ∀ s ∈ l.pre ++ l.body ++ l.post, s.WF

private theorem annotate_append (ys : List Stmt) : ∀ (xs : List Stmt) (p : Bool),
    annotate p (xs ++ ys) = annotate p xs ++ annotate (outstanding p xs) ys
  | [], _ => rfl
  | x :: xs, _ => by simp [annotate, outstanding, annotate_append ys xs]

private theorem outstanding_append (ys : List Stmt) : ∀ (xs : List Stmt) (p : Bool),
    outstanding p (xs ++ ys) = outstanding (outstanding p xs) ys
  | [], _ => rfl
  | x :: xs, _ => by simp [outstanding, outstanding_append ys xs]

private theorem rep_invariant {body : List Stmt} {p : Bool} (inv : outstanding p body = p) :
    ∀ n, outstanding p (rep n body) = p ∧ annotate p (rep n body) = rep n (annotate p body)
  | 0 => ⟨rfl, rfl⟩
  | n + 1 => by
    obtain ⟨flag, list⟩ := rep_invariant inv n
    simp [rep, outstanding_append, annotate_append, inv, flag, list]

/-- If the outstanding-preview flag is the same after the body as at loop entry, the traced
flags are the true ones for every trip count, zero included. -/
theorem Loop.traced_eq (l : Loop) (inv : l.exit = l.entry) (n : Nat) :
    l.traced n = annotate false (l.unrolled n) := by
  obtain ⟨flag, list⟩ := rep_invariant (p := l.entry) inv n
  have entry : outstanding false l.pre = l.entry := rfl
  simp [Loop.traced, Loop.unrolled, annotate_append, outstanding_append, entry, flag, list, inv]

private theorem mem_rep {α : Type} {x : α} {xs : List α} : ∀ {n : Nat}, x ∈ rep n xs → x ∈ xs
  | 0, h => by simp [rep] at h
  | n + 1, h => by
    simp only [rep, List.mem_append] at h
    exact h.elim id mem_rep

theorem Loop.bracketed (fence : Bool) {l : Loop} (wf : l.WF) (n : Nat) :
    HandleUse.bracketed false 0 (l.emit fence n) = true := by
  apply bracketed_emit
  intro x mem
  apply wf
  simp only [Loop.traced, List.mem_append] at mem ⊢
  rcases mem with (pre | body) | post
  · exact .inl (.inl (mem_annotate pre))
  · exact .inl (.inr (mem_annotate (mem_rep body)))
  · exact .inr (mem_annotate post)

theorem Loop.fenced {l : Loop} (wf : l.WF) (inv : l.exit = l.entry) (n : Nat) :
    HandleUse.fenced false (l.emit true n) = true := by
  rw [Loop.emit, l.traced_eq inv n]
  apply lower_fenced _ 0 false false _ (by simp)
  intro s mem
  apply wf
  simp only [Loop.unrolled, List.mem_append] at mem ⊢
  rcases mem with (pre | body) | post
  · exact .inl (.inl pre)
  · exact .inl (.inr (mem_rep body))
  · exact .inr post

variable {R : Type}

/-! ### The conservative rule

Instead of the trace-order flag, every pass of an end gets one role-wide flag `p` that is true
whenever a `peek` of that end (and slot) is traced anywhere in the role. -/

/-- Every statement traced under the same flag. -/
def uniform (p : Bool) (stmts : List Stmt) : List (Stmt × Bool) := stmts.map fun s => (s, p)

/-- The role-wide flag: some traced statement is a `peek`. -/
def previews (stmts : List Stmt) : Bool := stmts.any Stmt.flag

/-- For **any** executed sequence of proper-use statements (whatever loops or branches
produced it), a flag that is true whenever the sequence contains a `peek` keeps every arrival
behind a fence that follows the lane's loads. -/
theorem uniform_fenced : ∀ (stmts : List Stmt) (g : Nat) (p d : Bool), (∀ s ∈ stmts, s.WF) →
    (∀ s ∈ stmts, s.flag = true → p = true) → (d = true → p = true) →
    fenced d (emit true g (uniform p stmts)) = true
  | [], _, _, _, _, _, _ => by simp [uniform, emit, fenced]
  | s :: rest, g, p, d, wf, saw, known => by
    have here : s.WF := wf s (by simp)
    have tail (d' : Bool) (ok : d' = true → p = true) :=
      uniform_fenced rest (s.next g) p d' (fun x mem => wf x (by simp [mem]))
        (fun x mem => saw x (by simp [mem])) ok
    have handle (k : Nat) : fenced d ((Stmt.handle k).ops true g p ++
        emit true (g + 1) (uniform p rest)) = true := by
      have := uniform_fenced rest (g + 1) p false (fun x mem => wf x (by simp [mem]))
        (fun x mem => saw x (by simp [mem])) (by simp)
      simpa [Stmt.ops, close, fenced, fenced_loads_fence] using this
    cases s with
    | peek k =>
      have on : p = true := saw (.peek k) (by simp) rfl
      obtain ⟨d', eq⟩ := fenced_loads g (emit true g (rest.map fun s => (s, p))) k d
      simpa [uniform, emit, Stmt.ops, fenced, Stmt.next, Stmt.owns, eq] using tail d' fun _ => on
    | handle k => simpa [uniform, emit, Stmt.next, Stmt.owns] using handle k
    | span trips after =>
      have := handle (trips.sum + after.getD 0)
      rw [← span_eq_handle true g p after here] at this
      simpa [uniform, emit, Stmt.next, Stmt.owns] using this
    | unread =>
      have := tail false (by simp)
      cases p
      · have clean : d = false := by cases d <;> simp_all
        subst clean
        simpa [uniform, emit, Stmt.ops, close, fenced, Stmt.next, Stmt.owns] using this
      · simpa [uniform, emit, Stmt.ops, close, fenced, Stmt.next, Stmt.owns] using this

/-- With no `peek` traced the rule changes nothing: every flag is false, as in trace order, so
a pass still emits no fence. -/
theorem uniform_eq_annotate : ∀ {stmts : List Stmt}, (∀ s ∈ stmts, s.flag = false) →
    uniform false stmts = annotate false stmts
  | [], _ => rfl
  | s :: rest, quiet => by
    have here : s.flag = false := quiet s (by simp)
    have ih := uniform_eq_annotate fun x mem => quiet x (List.mem_cons_of_mem _ mem)
    simpa [uniform, annotate, here] using ih

/-- A loop under the conservative rule: the flag comes from the whole traced role. -/
def Loop.conservative (fence : Bool) (l : Loop) (n : Nat) : List Op :=
  HandleUse.emit fence 0 (uniform (previews (l.pre ++ l.body ++ l.post)) (l.unrolled n))

/-- Every trip count, zero included, with no condition on the body. -/
theorem Loop.conservative_fenced {l : Loop} (wf : l.WF) (n : Nat) :
    HandleUse.fenced false (l.conservative true n) = true ∧
      HandleUse.bracketed false 0 (l.conservative true n) = true := by
  have traced : ∀ s ∈ l.unrolled n, s ∈ l.pre ++ l.body ++ l.post := by
    intro s mem
    simp only [Loop.unrolled, List.mem_append] at mem ⊢
    rcases mem with (pre | body) | post
    · exact .inl (.inl pre)
    · exact .inl (.inr (mem_rep body))
    · exact .inr post
  refine ⟨uniform_fenced _ 0 _ false (fun s mem => wf s (traced s mem)) ?_ (by simp), ?_⟩
  · intro s mem peek
    exact List.any_eq_true.mpr ⟨s, traced s mem, peek⟩
  · apply bracketed_emit
    intro x mem
    simp only [uniform, List.mem_map] at mem
    obtain ⟨s, mem, rfl⟩ := mem
    exact wf s (traced s mem)

/-! ### The stage machine

`R` indexes the consumer ends (one EMPTY arrival ticket each). `stage` reuses `Fanout.State`:
`taken … released` are the producer's and barriers' counters, `returned r` counts `r`'s arrivals,
and `acquired r` is a ghost (first successful poll since `r`'s last arrival) that no guard reads.
`pending` is the EMPTY barrier's arrival count. `dirty` is a ghost. -/
structure Sys (R : Type) where
  stage : State R
  pending : Nat
  todo : R → List Op
  dirty : R → Bool

def start (members : Nat) (scripts : R → List Op) : Sys R :=
  ⟨Fanout.initial, members, scripts, fun _ => false⟩

inductive Dev where
  | take | issue | write | publish | release
  deriving DecidableEq, Repr

def Dev.action : Dev → Action R
  | .take => .take
  | .issue => .issue
  | .write => .write
  | .publish => .publish
  | .release => .release

inductive Act (R : Type) where
  | dev (d : Dev)
  | lane (r : R)
  deriving DecidableEq

def pollOK (s : State R) (g : Nat) : Prop := s.published % 2 ≠ g % 2

/-- Only a poll can block, on the FULL parity bit alone. A load, fence or arrival always runs. -/
def laneOK (s : State R) : List Op → Prop
  | [] => False
  | .poll g :: _ => pollOK s g
  | _ :: _ => True

/-- Producer and barrier steps keep `JoinCounter`'s guards: `Fanout`'s for the producer (assumed
discipline), `pending = 0` for the EMPTY flip. -/
def enabled (sys : Sys R) : Act R → Prop
  | .dev d => JoinCounter.enabled sys.pending sys.stage d.action
  | .lane r => laneOK sys.stage (sys.todo r)

def exec [DecidableEq R] (sys : Sys R) (r : R) : Op → Sys R
  | .poll _ => if sys.stage.acquired r = sys.stage.returned r
      then {sys with stage := Fanout.advance sys.stage (.acquire r)} else sys
  | .load _ => {sys with dirty := fun q => if q = r then true else sys.dirty q}
  | .fence => {sys with dirty := fun q => if q = r then false else sys.dirty q}
  | .arrive => {sys with stage := Fanout.advance sys.stage (.give r), pending := sys.pending - 1}

def advance [DecidableEq R] (members : Nat) (sys : Sys R) : Act R → Sys R
  | .dev d => {sys with stage := Fanout.advance sys.stage d.action,
                        pending := JoinCounter.update members sys.pending (d.action : Action R)}
  | .lane r => match sys.todo r with
    | [] => sys
    | op :: rest => exec {sys with todo := fun q => if q = r then rest else sys.todo q} r op

/-- The `Fanout` event a step stands for: an end's first poll of a generation is its acquire,
whether `peek`, `wait` or `begin(0)` issued it; a repeated poll and a fence are silent. -/
def shadow (sys : Sys R) : Act R → List (Fanout.Event R)
  | .dev d => [Fanout.label sys.stage d.action]
  | .lane r => match sys.todo r with
    | .poll _ :: _ => if sys.stage.acquired r = sys.stage.returned r
        then [Fanout.label sys.stage (.acquire r)] else []
    | .load _ :: _ => [Fanout.label sys.stage (.read r)]
    | .arrive :: _ => [Fanout.label sys.stage (.give r)]
    | _ => []

inductive Run [DecidableEq R] (members : Nat) : Sys R → List (Act R) → Sys R → Prop where
  | stop (sys) : Run members sys [] sys
  | step {sys a rest final} : enabled sys a → Run members (advance members sys a) rest final →
      Run members sys (a :: rest) final

def trace [DecidableEq R] (members : Nat) : Sys R → List (Act R) → List (Fanout.Event R)
  | _, [] => []
  | sys, a :: rest => shadow sys a ++ trace members (advance members sys a) rest

def held (s : State R) (r : R) : Bool := decide (s.returned r < s.acquired r)

structure Safe (b : Binding R) (sys : Sys R) : Prop where
  window : Window sys.stage
  count : sys.pending = JoinCounter.pending b sys.stage
  script : ∀ r, admissible (held sys.stage r) (sys.stage.returned r) (sys.todo r) = true

theorem Safe.start [DecidableEq R] [Inhabited R] (b : Binding R) {scripts : R → List Op}
    (grant : ∀ r, admissible false 0 (scripts r) = true) :
    Safe b (start b.members.length scripts) :=
  ⟨Fanout.invariant (Fanout.Run.stop _), (JoinCounter.Run.projects (JoinCounter.Run.stop _ _)).2,
    by simpa [start, held, Fanout.initial] using grant⟩

/-- Each step is zero or one `Fanout` step, enabled by `Fanout`'s own guards: the reader guards
the machine does not check follow from the scripts. -/
theorem Safe.step [DecidableEq R] [Inhabited R] {b : Binding R} {sys : Sys R} {a : Act R}
    (safe : Safe b sys) (ok : enabled sys a) :
    Fanout.Joined sys.stage (shadow sys a) (advance b.members.length sys a).stage ∧
      Safe b (advance b.members.length sys a) := by
  have w := safe.window
  cases a with
  | dev d =>
    have allow : Fanout.enabled (fun _ => True) sys.stage (d.action : Action R) :=
      (JoinCounter.guards safe.count).mp ok
    have one : Fanout.Joined sys.stage [Fanout.label sys.stage d.action]
        (Fanout.advance sys.stage d.action) := .step allow (.stop _)
    refine ⟨one, one.window w, JoinCounter.preserves b w safe.count ok, fun r => ?_⟩
    have := safe.script r
    cases d <;> simpa [advance, Dev.action, Fanout.advance, held] using this
  | lane r =>
    have scr := safe.script r
    have := w.joined r; have := w.ticket r; have := w.granted r
    have := w.oneLap; have := w.fullWrite; have := w.writeTake
    cases todo : sys.todo r with
    | nil => simp [enabled, todo, laneOK] at ok
    | cons op rest =>
      rw [todo] at scr
      cases op with
      | poll g =>
        have pass : sys.stage.published % 2 ≠ g % 2 := by
          simpa [enabled, todo, laneOK, pollOK] using ok
        simp only [admissible, Bool.or_eq_true, Bool.and_eq_true, beq_iff_eq, held,
          decide_eq_true_eq] at scr
        rcases scr with ⟨rfl, tail⟩ | ⟨holds, rfl⟩
        · by_cases fresh : sys.stage.acquired r = sys.stage.returned r
          · have allow : Fanout.enabled (fun _ => True) sys.stage (.acquire r) :=
              ⟨fresh, by rw [fresh]; exact pass⟩
            have one : Fanout.Joined sys.stage [Fanout.label sys.stage (.acquire r)]
                (Fanout.advance sys.stage (.acquire r)) := .step allow (.stop _)
            have cnt := JoinCounter.preserves b w safe.count
              ((JoinCounter.guards safe.count).mpr allow)
            refine ⟨by simpa [shadow, advance, todo, exec, fresh] using one, ?_, ?_, fun q => ?_⟩
            · simpa [advance, todo, exec, fresh] using one.window w
            · simpa [advance, todo, exec, fresh, JoinCounter.update] using cnt
            · by_cases same : q = r
              · rw [same]; simpa [advance, todo, exec, fresh, held, Fanout.advance] using tail
              · simpa [advance, todo, exec, fresh, held, Fanout.advance, same] using safe.script q
          · have holds : sys.stage.returned r < sys.stage.acquired r := by omega
            refine ⟨by simpa [shadow, advance, todo, exec, fresh] using Fanout.Run.stop _,
              ?_, ?_, fun q => ?_⟩
            · simpa [advance, todo, exec, fresh] using w
            · simpa [advance, todo, exec, fresh] using safe.count
            · by_cases same : q = r
              · rw [same]; simpa [advance, todo, exec, fresh, held, holds] using tail
              · simpa [advance, todo, exec, fresh, held, same] using safe.script q
        · exact absurd pass (by omega)
      | load g =>
        simp only [admissible, Bool.and_eq_true, beq_iff_eq, held, decide_eq_true_eq] at scr
        obtain ⟨⟨holds, rfl⟩, tail⟩ := scr
        have one : Fanout.Joined sys.stage [Fanout.label sys.stage (.read r)]
            (Fanout.advance sys.stage (.read r)) :=
          .step (show Fanout.enabled (fun _ => True) sys.stage (.read r) from holds) (.stop _)
        refine ⟨by simpa [shadow, advance, todo, exec, Fanout.advance] using one, ?_, ?_,
          fun q => ?_⟩
        · simpa [advance, todo, exec] using w
        · simpa [advance, todo, exec] using safe.count
        · by_cases same : q = r
          · rw [same]; simpa [advance, todo, exec, held] using tail
          · simpa [advance, todo, exec, held, same] using safe.script q
      | fence =>
        simp only [admissible] at scr
        refine ⟨by simpa [shadow, advance, todo, exec] using Fanout.Run.stop _, ?_, ?_,
          fun q => ?_⟩
        · simpa [advance, todo, exec] using w
        · simpa [advance, todo, exec] using safe.count
        · by_cases same : q = r
          · rw [same]; simpa [advance, todo, exec, held] using scr
          · simpa [advance, todo, exec, held, same] using safe.script q
      | arrive =>
        simp only [admissible, Bool.and_eq_true, held, decide_eq_true_eq] at scr
        obtain ⟨holds, tail⟩ := scr
        have allow : Fanout.enabled (fun _ => True) sys.stage (.give r) := holds
        have one : Fanout.Joined sys.stage [Fanout.label sys.stage (.give r)]
            (Fanout.advance sys.stage (.give r)) := .step allow (.stop _)
        have cnt := JoinCounter.preserves b w safe.count
          ((JoinCounter.guards safe.count).mpr allow)
        refine ⟨by simpa [shadow, advance, todo, exec] using one, ?_, ?_, fun q => ?_⟩
        · simpa [advance, todo, exec] using one.window w
        · simpa [advance, todo, exec, JoinCounter.update] using cnt
        · by_cases same : q = r
          · have gone : ¬ sys.stage.returned r + 1 < sys.stage.acquired r := by omega
            rw [same]; simpa [advance, todo, exec, held, Fanout.advance, gone] using tail
          · simpa [advance, todo, exec, held, Fanout.advance, same] using safe.script q

private theorem joined_append [DecidableEq R] {s m t : State R} {xs ys : List (Fanout.Event R)}
    (first : Fanout.Joined s xs m) (second : Fanout.Joined m ys t) :
    Fanout.Joined s (xs ++ ys) t := by
  induction first with
  | stop => exact second
  | step h _ ih => exact .step h (ih second)

theorem Run.safe [DecidableEq R] [Inhabited R] {b : Binding R} {sys final : Sys R}
    {acts : List (Act R)} (run : Run b.members.length sys acts final) (safe : Safe b sys) :
    Safe b final ∧ Fanout.Joined sys.stage (trace b.members.length sys acts) final.stage := by
  induction run with
  | stop => exact ⟨safe, .stop _⟩
  | step ok _ ih =>
    obtain ⟨one, next⟩ := safe.step ok
    obtain ⟨last, rest⟩ := ih next
    exact ⟨last, joined_append one rest⟩

/-- The held interval. Whenever an end's next op is a load, in any trip of a span, through a
preview or through a handle: it reads the generation it names, that fill is complete and
published, and the producer has neither taken nor issued a later one. -/
theorem Safe.load {b : Binding R} {sys : Sys R} (safe : Safe b sys) {r : R} {g : Nat}
    {rest : List Op} (next : sys.todo r = .load g :: rest) :
    g = sys.stage.returned r ∧ sys.stage.returned r < sys.stage.acquired r ∧
      sys.stage.published = g + 1 ∧ sys.stage.written = g + 1 ∧ sys.stage.issued = g + 1 ∧
      sys.stage.taken = g + 1 ∧ sys.stage.released = g := by
  have scr := safe.script r
  have w := safe.window
  have := w.joined r; have := w.ticket r; have := w.granted r; have := w.oneLap
  have := w.fullWrite; have := w.writeIssue; have := w.issueTake; have := w.emptyFull
  simp only [next, admissible, Bool.and_eq_true, beq_iff_eq, held, decide_eq_true_eq] at scr
  omega

/-- On device counters only (no ghost): `r`'s next op is a load while a fill may be writing the
stage, or the last completed fill is not the generation the load names. -/
def hazard (sys : Sys R) (r : R) : Bool :=
  match sys.todo r with
  | .load g :: _ => decide (sys.stage.written < sys.stage.issued) ||
      decide (sys.stage.written ≠ g + 1)
  | _ => false

theorem Safe.noHazard {b : Binding R} {sys : Sys R} (safe : Safe b sys) (r : R) :
    hazard sys r = false := by
  unfold hazard
  split
  · rename_i g rest next
    have := safe.load next
    simp; omega
  · rfl

/-- A poll with the end's current operand passes exactly when that generation is published,
never on an older phase with the same bit. `peek`, `wait` and `begin` all emit this poll. -/
theorem Safe.pollExact {b : Binding R} {sys : Sys R} (safe : Safe b sys) (r : R) :
    pollOK sys.stage (sys.stage.returned r) ↔
      sys.stage.published = sys.stage.returned r + 1 := by
  have w := safe.window
  have := w.joined r; have := w.ticket r; have := w.granted r; have := w.oneLap
  have := w.fullWrite; have := w.writeTake
  unfold pollOK; omega

/-- After a `peek`, the owning `wait`'s poll is already satisfied: the peek did the blocking. -/
theorem Safe.ownerPasses {b : Binding R} {sys : Sys R} (safe : Safe b sys) {r : R}
    (holds : held sys.stage r = true) : pollOK sys.stage (sys.stage.returned r) := by
  have w := safe.window
  have := w.joined r; have := w.granted r; have := w.oneLap
  have := w.fullWrite; have := w.writeTake
  simp only [held, decide_eq_true_eq] at holds
  exact (safe.pollExact r).mpr (by omega)

theorem Safe.nextBlocked {b : Binding R} {sys : Sys R} (safe : Safe b sys) {r : R}
    (holds : held sys.stage r = true) : ¬ pollOK sys.stage (sys.stage.returned r + 1) := by
  have w := safe.window
  have := w.joined r; have := w.granted r; have := w.oneLap
  have := w.fullWrite; have := w.writeTake
  simp only [held, decide_eq_true_eq] at holds
  unfold pollOK; omega

/-- `r` holds the stage and either has nothing left to run (a preview or handle never closed)
or next polls the following generation of this same stage (`_check_hold` with a lap of one). -/
def Parked (sys : Sys R) (r : R) : Prop :=
  held sys.stage r = true ∧
    (sys.todo r = [] ∨ ∃ rest, sys.todo r = .poll (sys.stage.returned r + 1) :: rest)

theorem Parked.blocked {b : Binding R} {sys : Sys R} {r : R} (safe : Safe b sys)
    (parked : Parked sys r) : ¬ enabled sys (.lane r) ∧ ¬ enabled sys (.dev .write) ∧
      ¬ enabled sys (.dev .release) := by
  obtain ⟨holds, next⟩ := parked
  refine ⟨?_, ?_, ?_⟩
  · rcases next with none | ⟨rest, poll⟩
    · simp [enabled, none, laneOK]
    · simpa [enabled, poll, laneOK] using safe.nextBlocked holds
  · exact Fanout.heldExcludesWrite safe.window (by simpa [held] using holds)
  · intro ok
    have zero : JoinCounter.pending b sys.stage = 0 := safe.count ▸ ok
    have paid := (JoinCounter.zero_iff b sys.stage).mp zero r
    have w := safe.window
    have := w.granted r; have := w.oneLap; have := w.fullWrite; have := w.writeTake
    simp only [held, decide_eq_true_eq] at holds
    omega

private theorem foreign [DecidableEq R] (n : Nat) (sys : Sys R) {a : Act R} {r : R}
    (ne : a ≠ .lane r) : (advance n sys a).todo r = sys.todo r ∧
      (advance n sys a).stage.acquired r = sys.stage.acquired r ∧
      (advance n sys a).stage.returned r = sys.stage.returned r := by
  cases a with
  | dev d => cases d <;> simp [advance, Dev.action, Fanout.advance]
  | lane q =>
    have diff : r ≠ q := fun h => ne (by rw [h])
    cases todo : sys.todo q with
    | nil => simp [advance, todo]
    | cons op rest =>
      cases op with
      | poll g =>
        simp only [advance, todo, exec]
        split <;> simp [Fanout.advance, diff]
      | _ => simp [advance, todo, exec, Fanout.advance, diff]

/-- In every continuation `r` takes no step, its remaining ops are never run and the stage is
never refilled. Safe, and stuck: a deadlock, not a progress claim about anything else. -/
theorem parked_forever [DecidableEq R] [Inhabited R] {b : Binding R} {sys final : Sys R}
    {acts : List (Act R)} {r : R} (run : Run b.members.length sys acts final)
    (safe : Safe b sys) (parked : Parked sys r) :
    Act.lane r ∉ acts ∧ Parked final r ∧ final.todo r = sys.todo r ∧
      final.stage.written = sys.stage.written := by
  induction run with
  | stop => exact ⟨by simp, parked, rfl, rfl⟩
  | @step sys a rest final ok _ ih =>
    obtain ⟨stuck, noWrite, _⟩ := parked.blocked safe
    have other : a ≠ .lane r := fun h => stuck (h ▸ ok)
    obtain ⟨todo, acquired, returned⟩ := foreign b.members.length sys other
    have still : Parked (advance b.members.length sys a) r := by
      simpa [Parked, held, todo, acquired, returned] using parked
    have written : (advance b.members.length sys a).stage.written = sys.stage.written := by
      cases a with
      | dev d =>
        cases d with
        | write => exact absurd ok noWrite
        | _ => simp [advance, Dev.action, Fanout.advance]
      | lane q =>
        cases todo : sys.todo q with
        | nil => simp [advance, todo]
        | cons op rest =>
          cases op with
          | poll g => simp only [advance, todo, exec]; split <;> simp [Fanout.advance]
          | _ => simp [advance, todo, exec, Fanout.advance]
    obtain ⟨never, last, same, fill⟩ := ih (safe.step ok).2 still
    exact ⟨by simp [never, Ne.symm other], last, same.trans todo, fill.trans written⟩

structure Clean (sys : Sys R) : Prop where
  script : ∀ r, fenced (sys.dirty r) (sys.todo r) = true
  idle : ∀ r, held sys.stage r = false → sys.dirty r = false

theorem Clean.start (members : Nat) {scripts : R → List Op}
    (fence : ∀ r, fenced false (scripts r) = true) : Clean (start members scripts) :=
  ⟨fence, fun _ _ => rfl⟩

theorem Clean.step [DecidableEq R] [Inhabited R] {b : Binding R} {sys : Sys R} {a : Act R}
    (safe : Safe b sys) (clean : Clean sys) (ok : enabled sys a) :
    Clean (advance b.members.length sys a) := by
  cases a with
  | dev d =>
    exact ⟨by simpa [advance] using clean.script,
      by cases d <;> simpa [advance, Dev.action, Fanout.advance, held] using clean.idle⟩
  | lane r =>
    have scr := safe.script r
    have fen := clean.script r
    cases todo : sys.todo r with
    | nil => simp [enabled, todo, laneOK] at ok
    | cons op rest =>
      rw [todo] at scr fen
      cases op with
      | poll g =>
        simp only [fenced] at fen
        refine ⟨fun q => ?_, fun q idle => ?_⟩
        · by_cases same : q = r
          · rw [same]; simp only [advance, todo, exec]; split <;> simpa using fen
          · simp only [advance, todo, exec]; split <;> simpa [same] using clean.script q
        · have kept : (advance b.members.length sys (.lane r)).dirty q = sys.dirty q := by
            simp only [advance, todo, exec]; split <;> rfl
          rw [kept]
          apply clean.idle q
          simp only [advance, todo, exec] at idle
          split at idle
          · simp only [held, Fanout.advance, decide_eq_false_iff_not] at idle ⊢
            by_cases same : q = r <;> simp [same] at idle ⊢ <;> omega
          · simpa [held] using idle
      | load g =>
        simp only [admissible, Bool.and_eq_true] at scr
        simp only [fenced] at fen
        refine ⟨fun q => ?_, fun q idle => ?_⟩
        · by_cases same : q = r
          · rw [same]; simpa [advance, todo, exec] using fen
          · simpa [advance, todo, exec, same] using clean.script q
        · by_cases same : q = r
          · rw [same] at idle
            have : held sys.stage r = false := by simpa [advance, todo, exec, held] using idle
            simp [this] at scr
          · have := clean.idle q (by simpa [advance, todo, exec, held] using idle)
            simpa [advance, todo, exec, same] using this
      | fence =>
        simp only [fenced] at fen
        refine ⟨fun q => ?_, fun q idle => ?_⟩
        · by_cases same : q = r
          · rw [same]; simpa [advance, todo, exec] using fen
          · simpa [advance, todo, exec, same] using clean.script q
        · by_cases same : q = r
          · simp [advance, todo, exec, same]
          · have := clean.idle q (by simpa [advance, todo, exec, held] using idle)
            simpa [advance, todo, exec, same] using this
      | arrive =>
        simp only [fenced, Bool.and_eq_true, Bool.not_eq_true'] at fen
        refine ⟨fun q => ?_, fun q idle => ?_⟩
        · by_cases same : q = r
          · rw [same]; simpa [advance, todo, exec, fen.1] using fen.2
          · simpa [advance, todo, exec, same] using clean.script q
        · by_cases same : q = r
          · rw [same]; simpa [advance, todo, exec] using fen.1
          · have := clean.idle q
              (by simpa [advance, todo, exec, held, Fanout.advance, same] using idle)
            simpa [advance, todo, exec] using this

theorem Run.clean [DecidableEq R] [Inhabited R] {b : Binding R} {sys final : Sys R}
    {acts : List (Act R)} (run : Run b.members.length sys acts final) (safe : Safe b sys)
    (clean : Clean sys) : Clean final := by
  induction run with
  | stop => exact clean
  | step ok _ ih => exact ih (safe.step ok).2 (clean.step safe ok)

/-- While the producer owns the stage (taken, fill not yet complete), no end holds it and no
lane has a load of it that its own fence did not follow before its arrival. -/
theorem Clean.refill {b : Binding R} {sys : Sys R} (safe : Safe b sys) (clean : Clean sys)
    (owned : sys.stage.written < sys.stage.taken) (r : R) :
    held sys.stage r = false ∧ sys.dirty r = false := by
  have w := safe.window
  have := w.joined r; have := w.granted r; have := w.oneLap; have := w.fullWrite
  have idle : held sys.stage r = false := by
    simp only [held, decide_eq_false_iff_not]; omega
  exact ⟨idle, clean.idle r idle⟩

/-- What a kernel supplies is one `bracketed` script per end (`lower_bracketed`,
`Loop.bracketed`). Every run then satisfies `Safe` and projects to a `Fanout.Joined` run. -/
theorem managed [DecidableEq R] [Inhabited R] (b : Binding R) {scripts : R → List Op}
    (grant : ∀ r, bracketed false 0 (scripts r) = true) {acts : List (Act R)} {final : Sys R}
    (run : Run b.members.length (start b.members.length scripts) acts final) :
    Safe b final ∧ Fanout.Joined Fanout.initial
      (trace b.members.length (start b.members.length scripts) acts) final.stage :=
  run.safe (Safe.start b fun r => bracketed_admissible _ _ _ (grant r))

theorem managedFenced [DecidableEq R] [Inhabited R] (b : Binding R) {scripts : R → List Op}
    (grant : ∀ r, bracketed false 0 (scripts r) = true)
    (fence : ∀ r, fenced false (scripts r) = true) {acts : List (Act R)} {final : Sys R}
    (run : Run b.members.length (start b.members.length scripts) acts final) : Clean final :=
  run.clean (Safe.start b fun r => bracketed_admissible _ _ _ (grant r)) (Clean.start _ fence)

/-- Occurrence evidence for the reader fence rule (X1a in `../OrderAudit.md`): before a refill
can write, every end's arrival for the previous generation, the EMPTY flip, the take and the
issue occurred in that order, and each lane fenced after its loads before arriving. -/
theorem managedRefill [DecidableEq R] [Inhabited R] (b : Binding R) {scripts : R → List Op}
    (grant : ∀ r, bracketed false 0 (scripts r) = true)
    (fence : ∀ r, fenced false (scripts r) = true) {acts : List (Act R)} {final : Sys R}
    (run : Run b.members.length (start b.members.length scripts) acts final) {g : Nat}
    (write : final.stage.written < final.stage.issued) (gen : final.stage.written = g + 1)
    (r : R) :
    [⟨.give r, g⟩, ⟨.release, g⟩, ⟨.take, g + 1⟩, ⟨.issue, g + 1⟩].Sublist
        (trace b.members.length (start b.members.length scripts) acts) ∧
      final.dirty r = false := by
  obtain ⟨safe, joined⟩ := managed b grant run
  have := safe.window.issueTake
  exact ⟨Fanout.refillWitness joined write gen r,
    (Clean.refill safe (managedFenced b grant fence run) (by omega) r).2⟩

instance (s : State R) : (ops : List Op) → Decidable (laneOK s ops)
  | [] => inferInstanceAs (Decidable False)
  | .poll g :: _ => inferInstanceAs (Decidable (s.published % 2 ≠ g % 2))
  | .load _ :: _ => inferInstanceAs (Decidable True)
  | .fence :: _ => inferInstanceAs (Decidable True)
  | .arrive :: _ => inferInstanceAs (Decidable True)

instance (sys : Sys R) : (a : Act R) → Decidable (enabled sys a)
  | .dev .take => inferInstanceAs (Decidable (sys.stage.taken = sys.stage.published ∧
      (sys.stage.taken = 0 ∨ sys.stage.released % 2 ≠ (sys.stage.taken + 1) % 2)))
  | .dev .issue => inferInstanceAs (Decidable (sys.stage.issued < sys.stage.taken))
  | .dev .write => inferInstanceAs (Decidable (sys.stage.written < sys.stage.issued))
  | .dev .publish => inferInstanceAs (Decidable (sys.stage.published < sys.stage.written))
  | .dev .release => inferInstanceAs (Decidable (sys.pending = 0))
  | .lane r => inferInstanceAs (Decidable (laneOK sys.stage (sys.todo r)))

/-! ### Controls: one concrete schedule each, replayed by the kernel -/

def replay [DecidableEq R] (members : Nat) (sys : Sys R) : List (Act R) → Option (Sys R)
  | [] => some sys
  | a :: rest => if enabled sys a then replay members (advance members sys a) rest else none

theorem replay_run [DecidableEq R] {members : Nat} : ∀ {acts : List (Act R)} {sys final : Sys R},
    replay members sys acts = some final → Run members sys acts final
  | [], _, _, h => by cases h; exact .stop _
  | a :: rest, sys, final, h => by
    simp only [replay] at h
    split at h
    · exact .step ‹_› (replay_run h)
    · cases h

def Reaches [DecidableEq R] (members : Nat) (scripts : R → List Op) (acts : List (Act R))
    (test : Sys R → Bool) : Prop :=
  ∃ final, Run members (start members scripts) acts final ∧ test final = true

theorem reaches [DecidableEq R] {members : Nat} {scripts : R → List Op} {acts : List (Act R)}
    {test : Sys R → Bool} (h : (replay members (start members scripts) acts).any test = true) :
    Reaches members scripts acts test := by
  cases found : replay members (start members scripts) acts with
  | none => simp [found] at h
  | some final => exact ⟨final, replay_run found, by simpa [found] using h⟩

/-- A fill may be writing the stage while lane `r` has a load no fence of its own followed. -/
def unfencedRefill (sys : Sys R) (r : R) : Bool :=
  decide (sys.stage.written < sys.stage.issued) && sys.dirty r

def fill : List (Act R) := [.dev .take, .dev .issue, .dev .write, .dev .publish]
def refill : List (Act R) := [.dev .release, .dev .take, .dev .issue]
def steps (r : R) (n : Nat) : List (Act R) := List.replicate n (.lane r)

/-- A two-trip span that signals in its first trip (`closeAt = (· == 0)`), loads in its second. -/
def prematureClose : List Op := spanBody (· == 0) (· == 0) 0 (close true) 0 [1, 1]

theorem premature_close :
    prematureClose = [.poll 0, .load 0, .fence, .arrive, .load 0] ∧
      bracketed false 0 prematureClose = false ∧
      Reaches 1 (fun _ : Unit => prematureClose) (fill ++ steps () 4 ++ refill)
        (hazard · ()) :=
  ⟨rfl, rfl, reaches (by decide)⟩

/-- A preview that does not wait: the load precedes the poll. -/
def speculativePeek : List Op := [.load 0, .poll 0, .fence, .arrive]

theorem speculative_peek :
    bracketed false 0 speculativePeek = false ∧
      Reaches 1 (fun _ : Unit => speculativePeek) [.dev .take, .dev .issue] (hazard · ()) :=
  ⟨rfl, reaches (by decide)⟩

/-- A preview loaded from after the pass that owned its epoch (`preview_stale` in the tests). -/
def stalePreview : List Op :=
  (Stmt.peek 1).ops true 0 false ++ Stmt.unread.ops true 0 true ++ loads 0 1

theorem stale_preview :
    stalePreview = [.poll 0, .load 0, .poll 0, .fence, .arrive, .load 0] ∧
      bracketed false 0 stalePreview = false ∧
      Reaches 1 (fun _ : Unit => stalePreview) (fill ++ steps () 5 ++ refill) (hazard · ()) :=
  ⟨rfl, rfl, reaches (by decide)⟩

/-- A span whose loop never runs: the end advanced without a poll or an arrival, so the next
handle polls generation 1 of a stage that has published nothing, and passes at once. -/
def zeroTripSpan : List Op := lower true 0 false [.span [] none, .handle 1]

theorem zero_trip_span :
    zeroTripSpan = [.poll 1, .load 1, .fence, .arrive] ∧
      bracketed false 0 zeroTripSpan = false ∧
      Reaches 1 (fun _ : Unit => zeroTripSpan) [.dev .take, .dev .issue, .lane ()]
        (hazard · ()) :=
  ⟨rfl, rfl, reaches (by decide)⟩

/-- `unread_no_wait` of `test/warpdrive_fuzz/runtime_mutants.py`: `false` passes epoch 1 by
arriving without the wait. The race is the correct reader's (`true`), and shows only because
EMPTY is a count. -/
def unreadNoWait : Bool → List Op
  | true => lower true 0 false [.handle 1]
  | false => [.poll 0, .arrive, .arrive]

theorem unread_no_wait :
    bracketed false 0 (unreadNoWait true) = true ∧
      bracketed false 0 (unreadNoWait false) = false ∧
      Reaches 2 unreadNoWait (fill ++ steps false 3 ++ refill ++ steps true 1)
        (hazard · true) :=
  ⟨rfl, rfl, reaches (by decide)⟩

/-- A pass over an epoch that was loaded through a preview, traced as not previewed. -/
def unfencedPreviewPass : List Op :=
  (Stmt.peek 1).ops true 0 false ++ Stmt.unread.ops true 0 false

theorem unfenced_preview_pass :
    bracketed false 0 unfencedPreviewPass = true ∧ fenced false unfencedPreviewPass = false ∧
      Reaches 1 (fun _ : Unit => unfencedPreviewPass) (fill ++ steps () 4 ++ refill)
        (unfencedRefill · ()) :=
  ⟨rfl, rfl, reaches (by decide)⟩

/-- `for: consume_unread(); peek().view()[…]` then a handle. Traced, the pass sees no preview;
from the second trip on it owns the epoch the previous trip loaded. Accepted at `4f964a85`. -/
def carriedPreview : Loop := ⟨[], [.unread, .peek 1], [.handle 0]⟩

theorem carried_preview_loop :
    carriedPreview.exit ≠ carriedPreview.entry ∧
      bracketed false 0 (carriedPreview.emit true 2) = true ∧
      fenced false (carriedPreview.emit true 1) = true ∧
      fenced false (carriedPreview.emit true 2) = false ∧
      Reaches 1 (fun _ : Unit => carriedPreview.emit true 2)
        (fill ++ steps () 2 ++ [.dev .release] ++ fill ++ steps () 4 ++ refill)
        (unfencedRefill · ()) :=
  ⟨by decide, rfl, rfl, rfl, reaches (by decide)⟩

/-- `peek().view()[…]; for: wait/release` then `consume_unread()`. Traced, the loop's wait adopts
the preview; with zero trips the pass owns it. -/
def skippedAdoption : Loop := ⟨[.peek 1], [.handle 0], [.unread]⟩

theorem skipped_adoption_loop :
    skippedAdoption.exit ≠ skippedAdoption.entry ∧
      fenced false (skippedAdoption.emit true 1) = true ∧
      skippedAdoption.emit true 0 = unfencedPreviewPass :=
  ⟨by decide, rfl, rfl⟩

/-- The conservative rule fences both loops above for every trip count. -/
theorem conservative_repairs (n : Nat) :
    fenced false (carriedPreview.conservative true n) = true ∧
      fenced false (skippedAdoption.conservative true n) = true := by
  have carried : carriedPreview.WF := by
    intro s mem
    simp only [carriedPreview, List.append_nil, List.nil_append, List.cons_append,
      List.mem_cons, List.not_mem_nil, or_false] at mem
    rcases mem with rfl | rfl | rfl <;> trivial
  have skipped : skippedAdoption.WF := by
    intro s mem
    simp only [skippedAdoption, List.nil_append, List.cons_append, List.mem_cons,
      List.not_mem_nil, or_false] at mem
    rcases mem with rfl | rfl | rfl <;> trivial
  exact ⟨(Loop.conservative_fenced carried n).1, (Loop.conservative_fenced skipped n).1⟩

/-- The `peek` mode of `test_warpdrive_consume_unread.py`: the flag is loop-invariant. -/
def peekThenPass : Loop := ⟨[], [.handle 1, .peek 1, .unread], []⟩

theorem peek_then_pass_loop (n : Nat) :
    bracketed false 0 (peekThenPass.emit true n) = true ∧
      fenced false (peekThenPass.emit true n) = true := by
  have wf : peekThenPass.WF := by
    intro s mem
    simp only [peekThenPass, List.append_nil, List.nil_append, List.mem_cons,
      List.not_mem_nil, or_false] at mem
    rcases mem with rfl | rfl | rfl <;> trivial
  exact ⟨Loop.bracketed true wf n, Loop.fenced wf rfl n⟩

def finished (sys : Sys Bool) : Bool :=
  (sys.todo true).isEmpty && (sys.todo false).isEmpty && !sys.dirty true && !sys.dirty false

/-- The `unread` mode of that test for two epochs: `true` reads both, `false` passes the second. -/
def skipper : Bool → List Stmt
  | true => [.handle 1, .handle 1]
  | false => [.handle 1, .unread]

theorem skipper_completes :
    Reaches 2 (fun r => lower true 0 false (skipper r))
      (fill ++ steps true 4 ++ steps false 4 ++ [.dev .release] ++ fill ++ steps false 2 ++
        steps true 4 ++ [.dev .release])
      (fun sys => finished sys && sys.stage.released == 2) :=
  reaches (by decide)

/-- Spans closed in and after their loops beside a peer that previews, passes, previews and
reads; the schedule interleaves the peer's preview load with the span's first trip. -/
def mixed : Bool → List Stmt
  | true => [.span [1, 2] none, .span [2] (some 1)]
  | false => [.peek 1, .unread, .peek 0, .handle 1]

theorem mixed_completes :
    Reaches 2 (fun r => lower true 0 false (mixed r))
      (fill ++ steps false 2 ++ steps true 2 ++ steps false 3 ++ steps true 4 ++
        [.dev .release] ++ fill ++ steps true 6 ++ steps false 5 ++ [.dev .release])
      (fun sys => finished sys && sys.stage.released == 2) :=
  reaches (by decide)

def pair : Binding Bool := ⟨[true, false], by decide, by intro r; cases r <;> simp⟩

theorem mixed_managed {acts : List (Act Bool)} {final : Sys Bool}
    (run : Run 2 (start 2 fun r => lower true 0 false (mixed r)) acts final) :
    Safe pair final ∧ Clean final := by
  have wf : ∀ r, ∀ s ∈ mixed r, s.WF := by
    intro r s mem
    cases r <;> simp only [mixed, List.mem_cons, List.not_mem_nil, or_false] at mem <;>
      rcases mem with rfl | rfl | rfl | rfl <;> simp [Stmt.WF]
  have grant (r : Bool) := lower_bracketed true 0 false false (wf r)
  have fence (r : Bool) := lower_fenced (mixed r) 0 false false (wf r) (by simp)
  exact ⟨(managed pair grant run).1, managedFenced pair grant fence run⟩

theorem Run.split [DecidableEq R] {members : Nat} : ∀ {xs ys : List (Act R)} {sys final : Sys R},
    Run members sys (xs ++ ys) final →
      Run members sys xs (xs.foldl (advance members) sys) ∧
        Run members (xs.foldl (advance members) sys) ys final
  | [], _, _, _, run => ⟨.stop _, run⟩
  | _ :: _, _, _, _, .step ok rest => ⟨.step ok (Run.split rest).1, (Run.split rest).2⟩

/-- FA4 backward's S(t+1) on a one-stage Q ring: hold Q(0), then `peek` Q(1) on the same stage. -/
def oneStagePeek : List Op := [.poll 0, .poll 1, .load 1, .fence, .arrive]

def single : Binding Unit := ⟨[()], by decide, by intro r; simp⟩

theorem one_stage_peek_parks {acts : List (Act Unit)} {final : Sys Unit}
    (run : Run 1 (start 1 fun _ => oneStagePeek) (fill ++ [.lane ()] ++ acts) final) :
    bracketed false 0 oneStagePeek = false ∧ Act.lane () ∉ acts ∧
      final.todo () = [.poll 1, .load 1, .fence, .arrive] ∧ final.stage.written = 1 := by
  obtain ⟨before, after⟩ := run.split
  have safe := (Run.safe (b := single) before
    (Safe.start single (scripts := fun _ => oneStagePeek) fun _ => rfl)).1
  obtain ⟨never, _, todo, written⟩ :=
    parked_forever (b := single) (r := ()) after safe ⟨rfl, .inr ⟨_, rfl⟩⟩
  exact ⟨rfl, never, todo, written⟩

end Warpdrive.HandleUse
