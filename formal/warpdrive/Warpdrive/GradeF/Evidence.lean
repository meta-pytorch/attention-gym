import Warpdrive.GradeF.Prefix
import Warpdrive.GradeF.Memory
import Warpdrive.GradeF.History

namespace Warpdrive.GradeF

structure Evidence (v : Variant) (a : Args) (tr : Trace) : Prop where
  book : ∃ b, Bound b v a ∧ History b tr

variable {v : Variant} {a : Args} {tr : Trace} {x y : Node} {i : Nat} {e : Event}

theorem Closed.project {b : Book} {d : Done} (hc : Closed b d) (h : Bound b v a) : Prefix v a d := by
  refine ⟨fun {x} hx hv => ?_⟩
  obtain ⟨hl,hp,hr⟩ := hc.fired x hx
  exact ⟨h.front hl hv hp,hr⟩

theorem Evidence.all (h : Evidence v a tr) : Prefix v a (retired tr) := by
  obtain ⟨b,hb,hh⟩ := h.book; exact hh.all.project hb

theorem Evidence.cut (h : Evidence v a tr) (i : Nat) : Prefix v a (past tr i) := by
  obtain ⟨b,hb,hh⟩ := h.book; exact (hh.closed i).project hb

theorem Evidence.attempt (h : Evidence v a tr) (he : tr[i]? = some e) (hv : e.node.vis) :
    Front v a (past tr i) e.node ∧ ¬ past tr i e.node := by
  obtain ⟨b,hb,hh⟩ := h.book
  obtain ⟨hl,hn,hp⟩ := (hh.step i e he).1
  exact ⟨hb.front hl hv hp,hn⟩

theorem Evidence.done (h : Evidence v a tr) (he : tr[i]? = some e)
    (hn : ¬ ∃ b p, e.node.op = .wait b p) : e = .done e.node ∧ retired tr e.node ∧ time tr e.node = i := by
  obtain ⟨b,hb,hh⟩ := h.book
  cases e with
  | done x => exact ⟨rfl,List.mem_iff_getElem?.mpr ⟨i,he⟩,hh.unique i x he⟩
  | timeout x => exact (hn ((hh.step i _ he).2.2 rfl)).elim

theorem Evidence.at_time (h : Evidence v a tr) (hx : retired tr x) : tr[time tr x]? = some (.done x) := by
  obtain ⟨b,_,hh⟩ := h.book; exact hh.at_time hx

theorem Evidence.ready (h : Evidence v a tr) (hx : retired tr x) : Ready (past tr (time tr x)) x := by
  obtain ⟨b,_,hh⟩ := h.book; exact (hh.retire hx).2

theorem Named.vis (hx : Named v a x) : x.vis := by cases hx <;> intro e <;> cases e

theorem Evidence.front (h : Evidence v a tr) (hx : retired tr x) (hv : x.vis) :
    Front v a (past tr (time tr x)) x := (h.attempt (h.at_time hx) hv).1

theorem Evidence.po (h : Evidence v a tr) (hy : retired tr y) (vy : y.vis) (nx : Named v a x)
    (ht : x.tid = y.tid) (bx : x.beat = none) (by' : y.beat = none)
    (hlt : tick v a x < tick v a y) : PO tr x y := by
  obtain ⟨hx,hlt'⟩ := (h.front hy vy).po nx ht bx by' hlt
  exact ⟨ht,bx,by',hx,hy,hlt'⟩

theorem Evidence.increasing (h : Evidence v a tr) (hp : PO tr x y) (vx : x.vis) (vy : y.vis) :
    tick v a x < tick v a y := by
  obtain ⟨ht,bx,by',hx,hy,hlt⟩ := hp
  have mx := mem_names (h.all.name hx vx) bx
  have my := mem_names (h.all.name hy vy) by'
  rw [ht] at mx
  have split : x = y ∨ Before (names v a) x y ∨ Before (names v a) y x := by
    obtain ⟨pre,tail,eq⟩ := List.append_of_mem mx
    rw [eq,List.mem_append,List.mem_cons] at my
    rcases my with my|rfl|my
    · obtain ⟨p,q,rfl⟩ := List.append_of_mem my
      exact .inr (.inr ⟨_,p,q,tail,eq⟩)
    · exact .inl rfl
    · obtain ⟨p,q,rfl⟩ := List.append_of_mem my
      exact .inr (.inl ⟨_,pre,p,q,by simpa using eq⟩)
  rcases split with rfl|ha|ha
  · omega
  · exact names_sorted ha
  · exact (Nat.lt_asymm hlt ((h.front hx vx).prior y (.inr ⟨bx,.inl ha⟩)).2).elim

end Warpdrive.GradeF
