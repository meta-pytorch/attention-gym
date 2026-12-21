import Warpdrive.GradeF.Verification
import Warpdrive.GradeF.Misordered

namespace Warpdrive.GradeF
open Warpdrive.Verified

variable {P : Type} {parser : String → Option P} {run : P → Script} {k : P} {v : Variant}

private abbrev a₃ := exampleLaunch.args 0

theorem race (hm : Matches (run k) v a₃) (hv : v = .late ∨ v = .noFence) :
    ¬ Verified.RaceFree k (contract parser run) := by
  have hb := matches_bound hm
  have hc : Clean v := by rcases hv with rfl|rfl <;> unfold Clean <;> decide
  obtain ⟨s,hp,hf⟩ := Ranked.complete (s := start (run k) exampleLaunch 0) (hb.ranked hc)
  obtain ⟨hh,hg,_⟩ := History.path hp
  have h : Evidence v a₃ s.tr := ⟨_,hb,hh⟩
  have fin : ∀ x, Named v a₃ x → retired s.tr x := by
    intro x hx
    have hn := live_names.mpr hx
    rw [← hb.2,live_erase] at hn
    exact hf x (hg.symm ▸ hn.1)
  obtain ⟨i,j,e,f,c,hi,hj,ne,r,w,nx,no,nr⟩ := misordered exampleLaunch.input h hv rfl fin
  intro safe
  have conflict : Conflict (S := semantics parser run) (located exampleLaunch s.tr) i j := by
    obtain ⟨bi,rfl⟩ := List.getElem?_eq_some_iff.mp hi
    obtain ⟨bj,rfl⟩ := List.getElem?_eq_some_iff.mp hj
    rw [located_conflict]
    exact ⟨bi,bj,ne,c,.inl r,.inr w,.inr w⟩
  have safe' := safe _ _ _ accepted (follows 0 hp) i j conflict
  change exempt ((located exampleLaunch s.tr).map Located.event) i j ∨
    orders ((located exampleLaunch s.tr).map Located.event) i j ∨
    orders ((located exampleLaunch s.tr).map Located.event) j i at safe'
  rw [unlocate] at safe'
  rcases safe' with ex|o|o
  · obtain ⟨e',f',x,y,p⟩ := ex; rw [hi] at x; rw [hj] at y
    cases x; cases y; exact nx p
  · obtain ⟨e',f',x,y,p⟩ := o; rw [hi] at x; rw [hj] at y
    cases x; cases y; exact no p
  · obtain ⟨f',e',y,x,p⟩ := o; rw [hi] at x; rw [hj] at y
    cases x; cases y; exact nr p

/-- Even after both first-lap copies have issued, the producer can get to
its reuse wait while *no* consumer has arrived. Both bad operands are 1. -/
def freshPoll : Node := ⟨0,.wait 16 1,0,none⟩

theorem fresh (hm : Matches (run k) v a₃) (hv : v = .noGuard ∨ v = .noFlip) :
    ∃ s, Reach (semantics parser run) k exampleLaunch s (located exampleLaunch s.tr) ∧
      Init (retired s.tr) 16 32 ∧ ¬ Complete (retired s.tr) 16 0 ∧
      Step s (.timeout freshPoll) {s with tr := s.tr ++ [.timeout freshPoll]} := by
  have hb := matches_bound hm
  obtain ⟨s,hp,rank,enabled⟩ := hb.atCut exampleLaunch
  obtain ⟨hh,hg,_⟩ := History.path hp
  have h : Evidence v a₃ s.tr := ⟨_,hb,hh⟩
  have name : Named v a₃ freshPoll := by
    rcases hv with rfl|rfl
    · exact .pw 0 0 (by decide) (by decide) (.inr rfl)
    · exact .pw 0 2 (by decide) (by decide) (.inl (by decide))
  have pos : tick v a₃ freshPoll = cut v a₃ := by rcases hv with rfl|rfl <;> rfl
  refine ⟨s,follows 0 hp,⟨0,?_⟩,?_,.poll (addr := 16) (p := 1) rfl ?_ ?_⟩
  · apply (rank (ei a₃ 0) (by intro e; cases e)).mpr
    exact ⟨.ei 0 (by decide),by rcases hv with rfl|rfl <;> decide⟩
  · intro done
    have ret := h.all.empty (t := 0) done readLane (by decide)
    have lt := ((rank _ (by intro e; cases e)).mp ret).2
    rcases hv with rfl|rfl <;> exact (by decide : ¬ _ ) lt
  · rw [hg]; exact enabled _ name pos rfl
  · rw [hg]; exact fun ready => (by decide : (1 : Nat) ≠ 0) ready.1

theorem undefined (hm : Matches (run k) v a₃) (hv : v = .noGuard ∨ v = .noFlip) :
    ¬ Defined k (contract parser run) := by
  obtain ⟨s,hr,_,_,st⟩ := fresh (parser := parser) hm hv
  intro ok
  refine ok _ _ _ accepted (Reach.step (S := semantics parser run) (e := Located.mk s.launch.input (.timeout freshPoll)) hr ⟨rfl,st⟩) ?_
  intro legal
  have h := legal.1 s.tr.length (.timeout freshPoll) (by simp)
  exact (by decide : (1 : Nat) ≠ 0) h.2.1

end Warpdrive.GradeF
