import Warpdrive.GradeF.Evidence
import Warpdrive.GradeF.Contract

/-! Reduce physical byte conflicts to barrier initialization and shared tile reuse.
The classification does not assume that trace order implies memory order. -/
namespace Warpdrive.GradeF

inductive Overlap (a : Args) : Node → Node → Prop where
  | init {x y} : initializes x → atomic y → Overlap a x y
  | load (t u : Nat) (k : Fin 4096) : t < a.n → u < a.n → t%2 = u%2 →
      Overlap a (cp a t (some k)) (ld a u)
  | refill (t u : Nat) (k : Fin 4096) : t < u → u < a.n → t%2 = u%2 →
      Overlap a (cp a t (some k)) (cp a u (some k))

/-- Index by whether a write is required. Barrier atomics include unsuccessful polls. -/
private inductive Access (a : Args) (inputBase : Nat) : Bool → Node → Cell → Prop where
  | fi {i : Thread} {j} : i.val < 2 → span (full a i.val) 8 j → Access a inputBase true (GradeF.fi a i) (.shared j)
  | ei {i : Thread} {j} : i.val < 2 → span (empty a i.val) 8 j → Access a inputBase true (GradeF.ei a i) (.shared j)
  | atom {w x s j} : Named .good a x → atomic x → s < 4 → barrierAddr x.op = some (a.base + 8*s) →
      span (a.base + 8*s) 8 j → Access a inputBase w x (.shared j)
  | beat {t j} {k : Fin 4096} : t < a.n → span (dest a t + 2*k.val) 2 j →
      Access a inputBase true (cp a t (some k)) (.shared j)
  | load {t j} : t < a.n → span (dest a t + 2186) 2 j → Access a inputBase false (ld a t) (.shared j)
  | store {t j} : t < a.n → span (a.out + 4*t) 4 j → Access a inputBase true (st a t) (.global j)
  | input {x j} : span inputBase (8192*a.n) j → Access a inputBase false x (.global j)

variable {inputBase : Nat} {a : Args} {tr : Trace} {l : Launch} {i j : Nat} {e f : Event} {c : Cell} {x y : Node}

private theorem atomAccess {w : Bool} (hn : Named .good a x) (hx : atomic x) (hc : word x c) :
    Access a inputBase w x c := by
  obtain ⟨b,j,hb,rfl,hs⟩ := hc
  suffices ∃ s, s < 4 ∧ b = a.base + 8*s by
    obtain ⟨s,hs',rfl⟩ := this
    exact .atom hn hx hs' hb hs
  cases hn <;> simp [sh, fi, ei, pub, join, pw, el, arm, cp, cw, ld, st, fx, ar, barrierAddr, empty, full] at hb
  all_goals exact ⟨(b - a.base)/8, by omega, by omega⟩

private theorem access (h : Evidence .good a tr) (he : tr[i]? = some e) (w : Bool)
    (hc : if w then writes e c else reads inputBase e c) : Access a inputBase w e.node c := by
  cases w
  · rcases hc with ⟨hx,hc⟩ | ⟨addr,j,hop,rfl,hs⟩ | ⟨dst,b,u,y,k,j,hop,_,rfl,hs⟩
    · exact atomAccess (h.attempt he (by intro eq; simp [atomic,eq] at hx)).1.name hx hc
    all_goals
      have hn := (h.attempt he (by unfold Node.vis; simp [hop])).1.name
      generalize e.node = x at hn hop ⊢
      cases hn <;> simp [sh, fi, ei, pub, join, pw, el, arm, cp, cw, ld, st, fx, ar] at hop
    · subst addr; exact .load (by assumption) hs
    · obtain ⟨_,_,rfl,rfl⟩ := hop
      apply Access.input
      unfold span at *; constructor <;> omega
  · rcases hc with ⟨⟨b,n,hop⟩ | ⟨hx,_⟩,hc⟩ | ⟨addr,j,⟨dst,b,u,y,k,hop,hk,rfl⟩,rfl,hs⟩ | ⟨addr,j,hop,rfl,hs⟩
    all_goals first
      | exact atomAccess (h.attempt he (by intro eq; simp [atomic,eq] at hx)).1.name hx hc
      | have hn := (h.attempt he (by unfold Node.vis; simp [hop])).1.name
        generalize e.node = x at *
        cases hn <;> simp [sh, fi, ei, pub, join, pw, el, arm, cp, cw, ld, st, fx, ar] at hop
    case fi | ei =>
      obtain ⟨b',j,hb,rfl,hs⟩ := hc
      simp [fi,ei,barrierAddr] at hb
      subst b'
      first | exact .fi (by assumption) hs | exact .ei (by assumption) hs
    case cp =>
      obtain ⟨rfl,_⟩ := hop
      simp [cp] at hk
      subst_vars
      exact .beat (by assumption) hs
    case st => subst addr; exact .store (by assumption) hs

theorem confined {a : Args} {tr : Trace} {l : Launch} {i : Nat} {e : Event} {c : Cell}
    (h : Evidence .good a tr) (hd : Domain l) (ha : Conforms l a)
    (he : tr[i]? = some e) (hw : writes e c) : MayWrite l c := by
  obtain ⟨_,_,_,_⟩ := hd
  obtain ⟨_,hn,hb,ho,_⟩ := ha
  have hw' := access (inputBase := l.input) h he true hw
  generalize e.node = x at hw'
  cases hw' <;> simp only [MayWrite, span, empty, full, dest] at * <;> constructor <;> omega

private theorem engineWord {p : Nat} (hx : Named .good a x) (hp : beatAt x p) :
    ∃ t k, t < a.n ∧ x = cp a t (some k) ∧ p = dest a t + 2*k.val := by
  obtain ⟨dst,b,u,y,k,op,hk,rfl⟩ := hp
  cases hx <;> simp [sh,fi,ei,pub,join,pw,el,arm,cp,cw,ld,st,fx,ar] at op
  case cp t beat ht =>
    obtain ⟨rfl,_⟩ := op
    change beat = some k at hk
    exact ⟨t,k,ht,by rw [hk],rfl⟩

private theorem refill {t u j : Nat} {k m : Fin 4096} (ht : t < a.n) (hu : u < a.n)
    (hs : span (dest a t + 2*k.val) 2 j) (hr : span (dest a u + 2*m.val) 2 j)
    (hne : cp a t (some k) ≠ cp a u (some m)) :
    Overlap a (cp a t (some k)) (cp a u (some m)) ∨ Overlap a (cp a u (some m)) (cp a t (some k)) := by
  unfold span dest at hs hr
  have eq : k = m := by omega
  subst m
  rcases Nat.lt_trichotomy t u with lt | eq | gt
  · exact .inl (.refill _ _ _ lt hu (by omega))
  · exact (hne (by rw [eq])).elim
  · exact .inr (.refill _ _ _ gt ht (by omega))

private theorem conflict {w : Bool} (hd : Domain l) (ha : Conforms l a)
    (hne : x ≠ y) (hx : Access a l.input true x c) (hy : Access a l.input w y c) :
    Exempt x y ∨ Overlap a x y ∨ Overlap a y x := by
  have disj : a.out + 4*a.n ≤ l.input ∨ l.input + 8192*a.n ≤ a.out := by
    obtain ⟨_,_,_,_,_,_,_,_,_,disj⟩ := hd
    obtain ⟨_,hn,_,ho,_⟩ := ha
    rwa [hn,ho] at disj
  cases hx <;> cases hy <;> simp only [span, empty, full, dest] at * <;> try omega
  case fi.fi => exact (hne (congrArg (fi a) (Fin.ext (by omega)))).elim
  case ei.ei => exact (hne (congrArg (ei a) (Fin.ext (by omega)))).elim
  case fi.atom | ei.atom => exact .inr (.inl (.init ⟨_,_,rfl⟩ (by assumption)))
  case atom.fi | atom.ei => exact .inr (.inr (.init ⟨_,_,rfl⟩ (by assumption)))
  case atom.atom s _ _ _ nx ax bx r _ ny ay by' _ =>
    by_cases hazard : sharedPayload x y
    · obtain ⟨p,q,j,hp,hq,sp,sq⟩ := hazard
      obtain ⟨t,k,ht,rfl,rfl⟩ := engineWord nx hp
      obtain ⟨u,m,hu,rfl,rfl⟩ := engineWord ny hq
      exact .inr (refill ht hu sp sq hne)
    · exact .inl (.inl ⟨ax,ay,by rw [bx,by',show s = r by omega],hazard⟩)
  case beat.load => exact .inr (.inl (.load _ _ _ (by assumption) (by assumption) (by omega)))
  case beat.beat t j k ht hs u m hu hr => exact .inr (refill (j := j) ht hu hs hr hne)
  case store.store => exact (hne (congrArg (st a) (by omega))).elim

theorem classify {a : Args} {tr : Trace} {l : Launch} {i j : Nat} {e f : Event} {c : Cell}
    (h : Evidence .good a tr) (hd : Domain l) (ha : Conforms l a)
    (he : tr[i]? = some e) (hf : tr[j]? = some f) (hne : i ≠ j)
    (hx : writes e c) (hy : reads l.input f c ∨ writes f c) :
    Exempt e.node f.node ∨ Overlap a e.node f.node ∨ Overlap a f.node e.node := by
  have nw : ¬ ∃ b p, e.node.op = .wait b p := by
    rintro ⟨b,p,eq⟩
    simp [writes, initializes, beatAt, eq] at hx
  have ne : e.node ≠ f.node := by
    intro eq
    have ti := (h.done he nw).2.2
    rw [eq] at ti nw
    exact hne (ti.symm.trans (h.done hf nw).2.2)
  have hw := access (inputBase := l.input) h he true hx
  rcases hy with hr | hw'
  · exact conflict hd ha ne hw (access h hf false hr)
  · exact conflict hd ha ne hw (access h hf true hw')

end Warpdrive.GradeF
