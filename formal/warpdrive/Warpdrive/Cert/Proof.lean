import Warpdrive.Cert.Check

/-! # Soundness of the certificate checker

A global invariant relates each lane's open leases to the checker's abstract ones; race freedom
then walks backwards from the later access, lap by lap, through the passing waits. -/
namespace Warpdrive.Cert
open FencePolicy (Agent Access Storage Kind Mech Side pairRequires)

variable {P : Policy}

@[simp] theorem flip_flip (s : Side) : s.flip.flip = s := by cases s <;> rfl
theorem flip_ne (s : Side) : s.flip ≠ s := by cases s <;> decide

/-! ## Checker lemmas -/

theorem Lease.le_refl (a : Lease) : a.le a = true := by
  rcases a with ⟨a, b, c, _ | d⟩ <;> cases a <;> cases b <;> simp [Lease.le]

theorem Lease.le_trans {a b c : Lease} (h : a.le b = true) (k : b.le c = true) : a.le c = true := by
  rcases a with ⟨a1, a2, a3, a4⟩; rcases b with ⟨b1, b2, b3, b4⟩; rcases c with ⟨c1, c2, c3, c4⟩
  simp only [Lease.le, Bool.and_eq_true, decide_eq_true_eq] at *
  refine ⟨⟨⟨?_, ?_⟩, Nat.le_trans h.1.2 k.1.2⟩, ?_⟩
  · revert h k; cases a1 <;> cases b1 <;> cases c1 <;> simp
  · revert h k; cases a2 <;> cases b2 <;> cases c2 <;> simp
  · have := h.2; have := k.2
    cases a4 <;> cases b4 <;> cases c4 <;> simp_all; omega

theorem lesl_iff {s t : List Lease} : lesl s t = true ↔ s.length = t.length ∧
    ∀ (i : Nat) (a b : Lease), s[i]? = some a → t[i]? = some b → a.le b = true := by
  induction s generalizing t with
  | nil => cases t <;> simp [lesl]
  | cons x s ih => cases t with
    | nil => simp [lesl]
    | cons y t =>
      simp only [lesl, Bool.and_eq_true, ih, List.length_cons, Nat.add_right_cancel_iff]
      constructor
      · rintro ⟨xy, l, w⟩
        refine ⟨l, fun i a b ha hb => ?_⟩
        cases i with
        | zero => simp at ha hb; subst ha hb; exact xy
        | succ i => exact w i a b (by simpa using ha) (by simpa using hb)
      · rintro ⟨l, w⟩
        exact ⟨w 0 x y (by simp) (by simp), l, fun i a b ha hb => w (i + 1) a b (by simpa using ha) (by simpa using hb)⟩

theorem Held.le_iff {h k : Held} : h.le k = true ↔ ∀ s, lesl (h.at s) (k.at s) = true := by
  simp only [Held.le, Bool.and_eq_true]
  exact ⟨fun ⟨a, b⟩ s => by cases s <;> assumption, fun w => ⟨w .producer, w .consumer⟩⟩

theorem Held.le_refl (h : Held) : h.le h = true :=
  Held.le_iff.mpr fun _ => lesl_iff.mpr ⟨rfl, fun _ a b x y => by rw [x] at y; cases y; exact a.le_refl⟩

theorem Held.le_trans {h k l : Held} (a : h.le k = true) (b : k.le l = true) : h.le l = true := by
  rw [Held.le_iff] at *
  intro s
  obtain ⟨n1, w1⟩ := lesl_iff.mp (a s)
  obtain ⟨n2, w2⟩ := lesl_iff.mp (b s)
  refine lesl_iff.mpr ⟨n1.trans n2, fun i x z hx hz => ?_⟩
  have : i < (k.at s).length := by rw [← n1]; exact (List.getElem?_eq_some_iff.mp hx).1
  exact Lease.le_trans (w1 i x _ hx (List.getElem?_eq_getElem this)) (w2 i _ z (List.getElem?_eq_getElem this) hz)

/-- A continuation the checker accepts from held leases `h`. -/
inductive Ok (P : Policy) (c : Chan) (r : Nat) : Held → List Stmt → Prop
  | nil {h} : Ok P c r h []
  | cons {h h0 h1 s k} : h.le h0 = true → Held.run P c r s h0 = some h1 → Ok P c r h1 k → Ok P c r h (s :: k)

theorem Ok.weaken {c r h h' k} (l : h.le h' = true) : Ok P c r h' k → Ok P c r h k
  | .nil => .nil
  | .cons a b d => .cons (Held.le_trans l a) b d

theorem settles_iff {f h j} : settles f h j = true ↔ h.le j = true ∧ ∃ k, f j = some k ∧ k.le j = true := by
  simp only [settles, Bool.and_eq_true]
  cases f j <;> simp

theorem run_loop {c r b h j} (ck : Held.run P c r (.loop b) h = some j) : settles (Held.run P c r b) h j = true := by
  simp only [Held.run] at ck
  split at ck
  · rename_i g; cases ck; exact g
  · split at ck
    · rename_i g; cases ck; exact g
    · split at ck
      · rename_i g; cases ck; exact g
      · cases ck

theorem run_branch {c r a b h j} (ck : Held.run P c r (.branch a b) h = some j) :
    (∃ x, Held.run P c r a h = some x ∧ x.le j = true) ∧ ∃ y, Held.run P c r b h = some y ∧ y.le j = true := by
  simp only [Held.run] at ck
  split at ck
  · rename_i x y ca cb
    split at ck
    · rename_i z; cases ck; simp only [Bool.and_eq_true] at z
      exact ⟨⟨x, ca, z.1⟩, ⟨y, cb, z.2⟩⟩
    · cases ck
  · cases ck

theorem Ok.tau {c r h k k'} (o : Ok P c r h k) (l : Local k none k') : ∃ h', h.le h' = true ∧ Ok P c r h' k' := by
  cases l with
  | skip => cases o with | cons l0 ck rest => cases ck; exact ⟨_, l0, rest⟩
  | seq => cases o with
    | cons l0 ck rest =>
      simp only [Held.run] at ck
      split at ck
      · rename_i ca; exact ⟨_, l0, .cons (Held.le_refl _) ca (.cons (Held.le_refl _) ck rest)⟩
      · cases ck
  | exit => cases o with
    | cons l0 ck rest => exact ⟨_, Held.le_trans l0 (settles_iff.mp (run_loop ck)).1, rest⟩
  | iter => cases o with
    | @cons _ h0 j _ _ l0 ck rest =>
      obtain ⟨lj, k', cb, back⟩ := settles_iff.mp (run_loop ck)
      refine ⟨j, Held.le_trans l0 lj, .cons (Held.le_refl _) cb (.cons back ?_ rest)⟩
      simp only [Held.run]
      rw [if_pos (settles_iff.mpr ⟨Held.le_refl _, k', cb, back⟩)]
  | left => cases o with
    | cons l0 ck rest => obtain ⟨⟨x, w, l⟩, _⟩ := run_branch ck
                         exact ⟨_, l0, .cons (Held.le_refl _) w (rest.weaken l)⟩
  | right => cases o with
    | cons l0 ck rest => obtain ⟨_, ⟨x, w, l⟩⟩ := run_branch ck
                         exact ⟨_, l0, .cons (Held.le_refl _) w (rest.weaken l)⟩

theorem Ok.op {c r h k k' o} (g : Ok P c r h k) (l : Local k (some o) k') :
    ∃ h0 h1, h.le h0 = true ∧ h0.op P c r o = some h1 ∧ Ok P c r h1 k' := by
  cases l; cases g with | cons l0 ck rest => exact ⟨_, _, l0, by simpa [Held.run] using ck, rest⟩

@[simp] theorem at_set (h : Held) (s t : Side) (l : List Lease) :
    (h.set s l).at t = if t = s then l else h.at t := by cases s <;> cases t <;> rfl
@[simp] theorem at_map (h : Held) (f : Lease → Lease) (t : Side) : (h.map f).at t = (h.at t).map f := by
  cases t <;> rfl

theorem clear_iff {o : Option Lease} (h : o.any (·.clear) = true) : o = some {} := by
  cases o with
  | none => cases h
  | some l => rcases l with ⟨_, _, _, _⟩; simp_all [Lease.clear]

/-! ## What an abstract lease owes -/

theorem groups_mono {tr tr' : List Event} {u : Event} {t t' : Nat} (l : t ≤ t')
    (e : tr' = tr ∨ ∃ a, tr' = a :: tr) : groups tr u t ≤ groups tr' u t' := by
  have base : groups tr u t ≤ groups tr u t' := by
    simp only [groups, ← List.countP_eq_length_filter]
    refine List.countP_mono_left fun x _ h => ?_
    simp only [decide_eq_true_eq] at *
    exact ⟨h.1, h.2.1, h.2.2.1, Nat.lt_of_lt_of_le h.2.2.2 l⟩
  rcases e with rfl | ⟨a, rfl⟩
  · exact base
  · refine Nat.le_trans base ?_
    simp only [groups, ← List.countP_eq_length_filter, List.countP_cons]; omega

theorem Fenced.mono {tr k u f} (a : Event) : Fenced P tr k u f → Fenced P (a :: tr) k u f
  | ⟨w, .inl h⟩ => ⟨w, .inl h⟩
  | ⟨w, .inr ⟨z, e, g, x, m, r⟩⟩ => ⟨w, .inr ⟨z, e, g, x, .tail _ m, r⟩⟩

theorem Drained.mono {tr u f} (a : Event) : Drained tr u f → Drained (a :: tr) u f
  | ⟨w, t, n, e, g⟩ => ⟨w, t, n, e, Nat.lt_of_lt_of_le g (groups_mono (Nat.le_refl _) (.inr ⟨a, rfl⟩))⟩

def Stores (tr : List Event) (u : Event) : Prop :=
  ∃ w ∈ tr, w.who = u.who ∧ (∃ s, w.act = .use s ⟨.tmem, .threads, true⟩) ∧ u.time < w.time

def Owes (P : Policy) (tr : List Event) (l : Lease) (u : Event) : Kind → Prop
  | .smemAsync => l.async = true
  | .tmemStore => l.store = true
  | .tmemLoad => 2 ≤ l.load ∨ (l.load = 1 ∧ P.waitSt = true ∧ Stores tr u)

theorem Owes.mono {tr l u k} (a : Event) (o : Owes P tr l u k) : Owes P (a :: tr) l u k := by
  cases k with
  | tmemLoad => exact o.imp id fun ⟨x, z, w, m, r⟩ => ⟨x, z, w, .tail _ m, r⟩
  | _ => exact o

/-- Every use of epoch `n` by `p` is complete, or `l` still owes its completion. -/
structure Covers (P : Policy) (V : View) (tr : List Event) (p : Part) (sd : Side) (n : Nat) (l : Lease) : Prop where
  kinds : ∀ u ∈ tr, u.who = p → ∀ e, u.act = .use sd e → u.epoch = n → ∀ k, V.chan.asks e k = true →
    Owes P tr l u k ∨ ∃ f ∈ tr, Fenced P tr k u f
  bulk : ∀ u ∈ tr, u.who = p → ∀ e, u.act = .use sd e → u.epoch = n → e.isBulkRead = true →
    (∃ g, l.bulk = some g ∧ g ≤ groups tr u tr.length) ∨ ∃ f ∈ tr, Drained tr u f

theorem Covers.weaken {V tr p sd n} {a c' : Lease} (c : Covers P V tr p sd n a) (l : a.le c' = true) :
    Covers P V tr p sd n c' := by
  simp only [Lease.le, Bool.and_eq_true, decide_eq_true_eq] at l
  obtain ⟨⟨⟨l1, l2⟩, l3⟩, l4⟩ := l
  refine ⟨fun u um uw e ue un k ak => (c.kinds u um uw e ue un k ak).imp ?_ id,
    fun u um uw e ue un b => (c.bulk u um uw e ue un b).imp ?_ id⟩
  · intro o
    cases k with
    | smemAsync => simp only [Owes] at *; simpa [o] using l1
    | tmemStore => simp only [Owes] at *; simpa [o] using l2
    | tmemLoad =>
      simp only [Owes] at *
      rcases o with o | ⟨o, w⟩
      · exact .inl (by omega)
      · rcases Nat.lt_or_ge c'.load 2 with z | z
        · exact .inr ⟨by omega, w⟩
        · exact .inl z
  · rintro ⟨g, hg, le⟩
    rw [hg] at l4
    cases h : c'.bulk with
    | none => simp [h] at l4
    | some y => simp only [h, decide_eq_true_eq] at l4; exact ⟨y, rfl, Nat.le_trans l4 le⟩

/-- A logged event other than a use of this lease leaves its debts unchanged. -/
theorem Covers.log {V tr p sd n l} (c : Covers P V tr p sd n l) (a : Event)
    (other : a.who = p → a.epoch = n → ∀ e, a.act ≠ .use sd e) : Covers P V (a :: tr) p sd n l := by
  constructor
  · intro u um uw e ue un k ak
    rcases List.mem_cons.mp um with rfl | um
    · exact absurd ue (other uw un e)
    · exact (c.kinds u um uw e ue un k ak).imp (.mono a) fun ⟨f, m, w⟩ => ⟨f, .tail _ m, w.mono a⟩
  · intro u um uw e ue un b
    rcases List.mem_cons.mp um with rfl | um
    · exact absurd ue (other uw un e)
    · refine (c.bulk u um uw e ue un b).imp (fun ⟨g, x, le⟩ => ⟨g, x, ?_⟩) fun ⟨f, m, w⟩ => ⟨f, .tail _ m, w.mono a⟩
      exact Nat.le_trans le (groups_mono (by simp) (.inr ⟨a, rfl⟩))

theorem Covers.fence {V tr p sd n l} (c : Covers P V tr p sd n l) (tm : ∀ e ∈ tr, e.time < tr.length) (f : Fence) :
    Covers P V (⟨tr.length, p, .fence f, 0⟩ :: tr) p sd n (l.fence f) := by
  have base := c.log ⟨tr.length, p, .fence f, 0⟩ (by simp)
  constructor
  · intro u um uw e ue un k ak
    rcases List.mem_cons.mp um with rfl | um'
    · simp at ue
    have lt := tm u um'
    have here : ∀ k', f = .run k' → k = k' → ∃ f' ∈ (⟨tr.length, p, .fence f, 0⟩ :: tr : List Event),
        Fenced P (⟨tr.length, p, .fence f, 0⟩ :: tr) k u f' := by
      rintro k' rfl rfl; exact ⟨_, .head _, uw.symm, .inl ⟨rfl, lt⟩⟩
    rcases base.kinds u um uw e ue un k ak with o | d
    · cases f with
      | run k' =>
        by_cases kk : k = k'
        · exact .inr (here k' rfl kk)
        · cases k' <;> cases k <;> first
            | exact absurd rfl kk
            | exact .inl o
            | (simp only [Owes, Lease.fence] at o ⊢
               rcases o with o | ⟨o, z, w, wm, ww, ws, wt⟩
               · exact .inl (.inl (by rw [if_neg (by omega)]; exact o))
               · rcases List.mem_cons.mp wm with rfl | wm'
                 · obtain ⟨_, ws⟩ := ws; simp at ws
                 · exact .inr ⟨_, .head _, uw.symm, .inr ⟨z, rfl, rfl, w, wm, ww, ws, wt, tm w wm'⟩⟩)
      | bulkCommit => exact .inl (by cases k <;> exact o)
      | bulkWait m => exact .inl (by cases k <;> exact o)
    · exact .inr d
  · intro u um uw e ue un b
    rcases List.mem_cons.mp um with rfl | um'
    · simp at ue
    have lt := tm u um'
    rcases c.bulk u um' uw e ue un b with ⟨g, x, le⟩ | ⟨f', m, w⟩
    · have le' : g ≤ groups (⟨tr.length, p, .fence f, 0⟩ :: tr) u (tr.length + 1) :=
        Nat.le_trans le (groups_mono (by simp) (.inr ⟨_, rfl⟩))
      cases f with
      | run k => exact .inl ⟨g, by cases k <;> exact x, le'⟩
      | bulkCommit =>
        refine .inl ⟨g + 1, by simp [Lease.fence, x], ?_⟩
        have := groups_mono (u := u) (tr := tr) (Nat.le_succ tr.length) (.inl rfl)
        simp only [groups, ← List.countP_eq_length_filter, List.countP_cons, List.length_cons] at le this ⊢
        rw [if_pos (by simp [uw, lt])]
        exact Nat.succ_le_succ (Nat.le_trans le this)
      | bulkWait m =>
        by_cases gm : g ≤ m
        · exact .inl ⟨g, by simp [Lease.fence, x, Option.filter, gm], le'⟩
        · refine .inr ⟨_, .head _, uw.symm, lt, m, rfl, ?_⟩
          have := groups_mono (u := u) (tr := tr) (Nat.le_refl tr.length)
            (.inr ⟨⟨tr.length, p, .fence (.bulkWait m), 0⟩, rfl⟩)
          simp only; omega
    · exact .inr ⟨f', .tail _ m, w.mono _⟩

theorem Covers.stored {V tr p sd n l} (c : Covers P V tr p sd n l) (tm : ∀ e ∈ tr, e.time < tr.length)
    (sd' : Side) (e' : Effect) (m : Nat) (other : m = n → sd' ≠ sd) :
    Covers P V (⟨tr.length, p, .use sd' e', m⟩ :: tr) p sd n (l.stored P e') := by
  have base := c.log ⟨tr.length, p, .use sd' e', m⟩ (fun _ x e z => by simp at z; exact other x z.1)
  by_cases h : P.waitSt = true ∧ e' = ⟨.tmem, .threads, true⟩
  · simp only [Lease.stored, if_pos h] at base ⊢
    refine ⟨fun u um uw e ue un k ak => ?_, base.bulk⟩
    rcases List.mem_cons.mp um with rfl | um'
    · simp only [Act.use.injEq] at ue; exact absurd ue.1 (other un)
    refine (base.kinds u um uw e ue un k ak).imp (fun o => ?_) id
    cases k with
    | tmemLoad =>
      have : 1 ≤ l.load := by simp only [Owes] at o; omega
      exact .inr ⟨by simp only; omega, h.1, _, .head _, uw.symm, ⟨_, by rw [h.2]⟩, tm u um'⟩
    | _ => exact o
  · simpa only [Lease.stored, if_neg h] using base

theorem Covers.add {V tr p sd n l} (c : Covers P V tr p sd n l) (tm : ∀ e ∈ tr, e.time < tr.length) (e' : Effect) :
    Covers P V (⟨tr.length, p, .use sd e', n⟩ :: tr) p sd n ((l.stored P e').add V.chan e') := by
  -- debts of the earlier uses, as if the new event were a use of some other lease
  have old : ∀ u ∈ tr, u.who = p → ∀ e, u.act = .use sd e → u.epoch = n → ∀ k, V.chan.asks e k = true →
      Owes P (⟨tr.length, p, .use sd e', n⟩ :: tr) (l.stored P e') u k ∨
        ∃ f ∈ (⟨tr.length, p, .use sd e', n⟩ :: tr : List Event), Fenced P (⟨tr.length, p, .use sd e', n⟩ :: tr) k u f := by
    intro u um uw e ue un k ak
    refine (c.kinds u um uw e ue un k ak).imp (fun o => ?_) fun ⟨f, m, w⟩ => ⟨f, .tail _ m, w.mono _⟩
    by_cases h : P.waitSt = true ∧ e' = ⟨.tmem, .threads, true⟩
    · cases k with
      | tmemLoad =>
        simp only [Owes] at o
        exact .inr ⟨by simp only [Lease.stored, if_pos h]; omega, h.1, _, .head _, uw.symm,
          ⟨sd, by simp [h.2]⟩, tm u um⟩
      | _ => simpa only [Lease.stored, if_pos h] using o
    · simpa only [Lease.stored, if_neg h] using o.mono _
  constructor
  · intro u um uw e ue un k ak
    rcases List.mem_cons.mp um with rfl | um'
    · simp only [Act.use.injEq, true_and] at ue; subst ue
      left; cases k <;> simp [Owes, Lease.add, ak]
    · refine (old u um' uw e ue un k ak).imp (fun o => ?_) id
      cases k with
      | smemAsync => simp only [Owes, Lease.add] at *; simp [o]
      | tmemStore => simp only [Owes, Lease.add] at *; simp [o]
      | tmemLoad =>
        simp only [Owes, Lease.add] at *
        split
        · exact .inl (Nat.le_refl _)
        · exact o
  · intro u um uw e ue un b
    rcases List.mem_cons.mp um with rfl | um'
    · simp only [Act.use.injEq, true_and] at ue; subst ue
      exact .inl ⟨0, by simp [Lease.add, b], Nat.zero_le _⟩
    · refine (c.bulk u um' uw e ue un b).imp (fun ⟨g, x, le⟩ => ?_) fun ⟨f, m, w⟩ => ⟨f, .tail _ m, w.mono _⟩
      have le' := Nat.le_trans le (groups_mono (tr' := ⟨tr.length, p, .use sd e', n⟩ :: tr)
        (Nat.le_succ tr.length) (.inr ⟨_, rfl⟩))
      by_cases z : e'.isBulkRead = true
      · exact ⟨0, by simp [Lease.add, z], Nat.zero_le _⟩
      · refine ⟨g, ?_, le'⟩
        have : ((l.stored P e').add V.chan e').bulk = l.bulk := by
          simp only [Lease.add, z, Lease.stored]; repeat' split
          all_goals first | rfl | contradiction
        rw [this]; exact x

/-! ## The global invariant -/

structure Rel (P : Policy) (V : View) (s : State) (p : Part) (h : Held) : Prop where
  size : ∀ sd, (s.held sd p).length = (h.at sd).length
  owed : ∀ (sd : Side) (i n : Nat) (l : Lease), (s.held sd p)[i]? = some n → (h.at sd)[i]? = some l → Covers P V s.tr p sd n l

theorem Rel.weaken {V s p h k} (r : Rel P V s p h) (l : h.le k = true) : Rel P V s p k := by
  rw [Held.le_iff] at l
  refine ⟨fun sd => (r.size sd).trans (lesl_iff.mp (l sd)).1, fun sd i n b hn hb => ?_⟩
  obtain ⟨len, w⟩ := lesl_iff.mp (l sd)
  have : i < (h.at sd).length := by rw [len]; exact (List.getElem?_eq_some_iff.mp hb).1
  exact (r.owed sd i n _ hn (List.getElem?_eq_getElem this)).weaken (w i _ b (List.getElem?_eq_getElem this) hb)

def Taken (tr : List Event) (sd : Side) (p : Part) (n t : Nat) : Prop :=
  ∃ e ∈ tr, e.act = .take sd ∧ e.who = p ∧ e.epoch = n ∧ e.time < t

structure Inv (P : Policy) (V : View) (s : State) : Prop where
  time : ∀ e ∈ s.tr, e.time < s.tr.length
  takes : ∀ t ∈ s.tr, ∀ sd, t.act = .take sd → V.owns sd t.who t.epoch ∧ Grant V s.tr sd t.who t.epoch ∧
    ∀ seat ∈ V.chan.seats sd, seat.role = t.who.role →
      ∃ j, j < s.taken sd t.who ∧ t.epoch = seat.first + seat.stride * j
  held : ∀ (sd : Side) (p : Part) (i n : Nat), (s.held sd p)[i]? = some n → Taken s.tr sd p n s.tr.length ∧
    ∀ x ∈ s.tr, x.act = .close sd → x.who = p → x.epoch ≠ n
  nodup : ∀ (sd : Side) (p : Part) (i j n : Nat), (s.held sd p)[i]? = some n → (s.held sd p)[j]? = some n → i = j
  closes : ∀ x ∈ s.tr, ∀ sd, x.act = .close sd → Taken s.tr sd x.who x.epoch x.time
  uses : ∀ u ∈ s.tr, ∀ sd e, u.act = .use sd e → V.chan.admits u.who.role sd e = true ∧
    Taken s.tr sd u.who u.epoch u.time ∧
    ∀ x ∈ s.tr, x.act = .close sd → x.who = u.who → x.epoch = u.epoch → u.time < x.time ∧
      (∀ k, V.chan.asks e k = true → ∃ f ∈ s.tr, Fenced P s.tr k u f ∧ f.time < x.time) ∧
      (e.isBulkRead = true → ∃ f ∈ s.tr, Drained s.tr u f ∧ f.time < x.time)
  past : ∀ sd p, ∀ seat ∈ V.chan.seats sd, seat.role = p.role → ∀ i, i < s.taken sd p →
    Taken s.tr sd p (seat.first + seat.stride * i) s.tr.length
  order : ∀ t ∈ s.tr, ∀ sd, t.act = .take sd → ∀ seat ∈ V.chan.seats sd, seat.role = t.who.role → ∀ i j,
    t.epoch = seat.first + seat.stride * j → i < j → Taken s.tr sd t.who (seat.first + seat.stride * i) t.time
  idle : ∀ p, ¬ V.live p → s.cont p = []
  code : ∀ p, ∃ h, Ok P V.chan p.role h (s.cont p) ∧ Rel P V s p h

theorem Taken.mono {tr sd p n t t'} (a : Event) (l : t ≤ t') : Taken tr sd p n t → Taken (a :: tr) sd p n t'
  | ⟨e, m, x, y, z, w⟩ => ⟨e, .tail _ m, x, y, z, Nat.lt_of_lt_of_le w l⟩

theorem Grant.mono {V tr sd p n} (a : Event) (g : Grant V tr sd p n) : Grant V (a :: tr) sd p n :=
  fun q m x y z => (g q m x y z).imp fun _ ⟨m, w⟩ => ⟨.tail _ m, w⟩

theorem distinct_eq {l : List Seat} (d : distinct l = true) : ∀ x ∈ l, ∀ y ∈ l, x.role = y.role → x = y := by
  induction l with
  | nil => simp
  | cons a l ih =>
    simp only [distinct, Bool.and_eq_true, List.all_eq_true, bne_iff_ne] at d
    intro x hx y hy e
    rcases List.mem_cons.mp hx with rfl | hx <;> rcases List.mem_cons.mp hy with rfl | hy
    · rfl
    · exact absurd e.symm (d.1 y hy)
    · exact absurd e (d.1 x ‹_›)
    · exact ih d.2 x hx y hy e

structure Seated (P : Policy) (V : View) : Prop where
  depth : 0 < V.chan.depth
  same : ∀ s, ∀ x ∈ V.chan.seats s, ∀ y ∈ V.chan.seats s, x.role = y.role → x = y
  phase : ∀ s, ∀ x ∈ V.chan.seats s, 0 < x.stride ∧ x.first < x.stride
  elect : ∀ s, ∀ x ∈ V.chan.seats s, x.mech = .warps → P.electedLane = true
  copies : ∀ s, ∀ x ∈ V.chan.seats s, x.mech = .cpasync →
    s = .producer ∧ (∀ y ∈ V.chan.producers, y.mech = .cpasync) ∧ ∀ e ∈ V.chan.reads, e.access.agent = .threads

theorem copies {V : View} (c : V.copySides = true) : ∀ s, ∀ x ∈ V.chan.seats s, x.mech = .cpasync →
    s = .producer ∧ (∀ y ∈ V.chan.producers, y.mech = .cpasync) ∧ ∀ e ∈ V.chan.reads, e.access.agent = .threads := by
  intro s x m h
  unfold View.copySides at c
  split at c
  · rename_i none
    simp only [Bool.not_eq_true', List.any_eq_false, beq_iff_eq] at none
    simp only [List.all_eq_true, bne_iff_ne] at c
    cases s
    · exact absurd h (none x m)
    · exact absurd h (c x m)
  · simp only [Bool.and_eq_true, List.all_eq_true, beq_iff_eq, Bool.or_eq_true] at c
    refine ⟨?_, c.1.1.1, fun e m => (c.1.2 e m).2⟩
    cases s
    · rfl
    · have := c.1.1.2 x m; simp [h] at this

theorem seated {V : View} (c : V.seated P = true) : Seated P V := by
  have cs := copies (by simp only [View.seated, Bool.and_eq_true] at c; exact c.1.1)
  simp only [View.seated, sides, List.all_cons, List.all_nil, Bool.and_eq_true, decide_eq_true_eq,
    List.all_eq_true, Bool.and_true, Bool.or_eq_true, bne_iff_ne] at c
  exact ⟨c.1.2, fun | .producer => distinct_eq c.2.1.1 | .consumer => distinct_eq c.2.2.1,
    fun | .producer => fun x m => (c.2.1.2 x m).1 | .consumer => fun x m => (c.2.2.2 x m).1,
    fun | .producer => fun x m w => (c.2.1.2 x m).2.resolve_right (· w)
        | .consumer => fun x m w => (c.2.2.2 x m).2.resolve_right (· w), cs⟩

theorem init {V : View} (ok : V.check P = true) : Inv P V V.init := by
  refine ⟨by simp [View.init], by simp [View.init], by simp [View.init], by simp [View.init], by simp [View.init],
    by simp [View.init], by simp [View.init], by simp [View.init], fun p d => by simp [View.init, d], fun p => ⟨{}, ?_, fun s => by cases s <;> rfl, by simp [View.init]⟩⟩
  simp only [View.init]
  split
  · rename_i live
    simp only [View.check, Bool.and_eq_true, List.all_eq_true, List.mem_range] at ok
    have l : p.role < V.roles.length := by
      rcases Nat.lt_or_ge p.role V.roles.length with l | l
      · exact l
      · simp [View.live, View.role, List.getD, List.getElem?_eq_none l] at live
    exact .cons (Held.le_refl _) (of_decide_eq_true (ok.2 p.role l)) .nil
  · exact .nil

/-- One step that logs at most one event and touches only `p`'s leases of side `sd`. -/
theorem others {V s} (i : Inv P V s) (p : Part) (k : List Stmt) (tk : Side → Part → Nat) (hd : Side → Part → List Nat)
    (tr : List Event) (same : ∀ sd q, q ≠ p → hd sd q = s.held sd q)
    (grow : tr = s.tr ∨ ∃ a, tr = a :: s.tr ∧ a.who = p)
    (me : ∃ h, Ok P V.chan p.role h k ∧ Rel P V ⟨(s.goto p k).cont, tk, hd, tr⟩ p h) :
    ∀ q, ∃ h, Ok P V.chan q.role h ((s.goto p k).cont q) ∧ Rel P V ⟨(s.goto p k).cont, tk, hd, tr⟩ q h := by
  intro q
  by_cases e : q = p
  · subst e; simpa [State.goto] using me
  · obtain ⟨h, o, r⟩ := i.code q
    refine ⟨h, by simpa [State.goto, e] using o, fun sd => by simpa [same sd q e] using r.size sd, ?_⟩
    intro sd j n l hn hl
    have c := r.owed sd j n l (by simpa [same sd q e] using hn) hl
    rcases grow with rfl | ⟨a, rfl, aw⟩
    · exact c
    · exact c.log a fun w => absurd (w.symm.trans aw) e

theorem idle {V s} (i : Inv P V s) {p k o k'} (l : Local (s.cont p) o k') (_ : k = k') :
    ∀ q, ¬ V.live q → (s.goto p k).cont q = [] := by
  intro q d
  by_cases h : q = p
  · subst h; rw [i.idle q d] at l; cases l
  · simpa [State.goto, h] using i.idle q d

/-- Logging a fence or an access of an open lease preserves everything but `code`. -/
theorem quiet {V s} (i : Inv P V s) (p : Part) (k : List Stmt) (a : Act) (n : Nat) (nt : ∀ sd, a ≠ .take sd)
    (nc : ∀ sd, a ≠ .close sd)
    (use : ∀ sd e, a = .use sd e → V.chan.admits p.role sd e = true ∧ ∃ j : Nat, (s.held sd p)[j]? = some n)
    (idle : ∀ q, ¬ V.live q → (s.goto p k).cont q = [])
    (code : ∀ q, ∃ h, Ok P V.chan q.role h ((s.goto p k).cont q) ∧ Rel P V ((s.goto p k).log p a n) q h) :
    Inv P V ((s.goto p k).log p a n) := by
  have tm := i.time
  refine ⟨?_, ?_, ?_, i.nodup, ?_, ?_, fun sd q x xm xr j lt => (i.past sd q x xm xr j lt).mono _ (Nat.le_succ _),
    ?_, idle, code⟩ <;> simp only [State.log, State.goto]
  · intro e m; rcases List.mem_cons.mp m with rfl | m
    · simp
    · exact Nat.lt_succ_of_lt (tm e m)
  · intro t m sd z; rcases List.mem_cons.mp m with rfl | m
    · exact absurd z (nt sd)
    · exact ⟨(i.takes t m sd z).1, (i.takes t m sd z).2.1.mono _, (i.takes t m sd z).2.2⟩
  · intro sd q j n' h
    refine ⟨(i.held sd q j n' h).1.mono _ (by simp), fun x m z => ?_⟩
    rcases List.mem_cons.mp m with rfl | m
    · exact absurd z (nc sd)
    · exact (i.held sd q j n' h).2 x m z
  · intro x m sd z; rcases List.mem_cons.mp m with rfl | m
    · exact absurd z (nc sd)
    · exact (i.closes x m sd z).mono _ (Nat.le_refl _)
  · intro u m sd e z; rcases List.mem_cons.mp m with rfl | m
    · obtain ⟨ad, j, h⟩ := use sd e z
      refine ⟨ad, (i.held sd p j n h).1.mono _ (Nat.le_refl _), fun x xm xc xw xe => ?_⟩
      rcases List.mem_cons.mp xm with rfl | xm
      · exact absurd xc (nc sd)
      · exact absurd xe ((i.held sd p j n h).2 x xm xc xw)
    · obtain ⟨ad, t, w⟩ := i.uses u m sd e z
      refine ⟨ad, t.mono _ (Nat.le_refl _), fun x xm xc xw xe => ?_⟩
      rcases List.mem_cons.mp xm with rfl | xm
      · exact absurd xc (nc sd)
      · obtain ⟨a, b, c⟩ := w x xm xc xw xe
        exact ⟨a, fun k ak => (b k ak).imp fun f ⟨m, x, y⟩ => ⟨.tail _ m, x.mono _, y⟩,
          fun bk => (c bk).imp fun f ⟨m, x, y⟩ => ⟨.tail _ m, x.mono _, y⟩⟩
  · intro t m sd z x xm xr j j' e lt; rcases List.mem_cons.mp m with rfl | m
    · exact absurd z (nt sd)
    · exact (i.order t m sd z x xm xr j j' e lt).mono _ (Nat.le_refl _)

theorem erase_get {l : List Nat} {i j n : Nat} (h : (l.eraseIdx i)[j]? = some n) :
    ∃ j', l[j']? = some n ∧ j' ≠ i ∧ (∀ m : List Lease, m.length = l.length → (m.eraseIdx i)[j]? = m[j']?) := by
  rw [List.getElem?_eraseIdx] at h
  split at h
  · rename_i lt; exact ⟨j, h, by omega, fun m _ => by rw [List.getElem?_eraseIdx, if_pos lt]⟩
  · rename_i lt; exact ⟨j + 1, h, by omega, fun m _ => by rw [List.getElem?_eraseIdx, if_neg lt]⟩

theorem erase_inj {l : List Nat} (nd : ∀ i j n : Nat, l[i]? = some n → l[j]? = some n → i = j) (i : Nat) :
    ∀ a b n : Nat, (l.eraseIdx i)[a]? = some n → (l.eraseIdx i)[b]? = some n → a = b := by
  intro a b n ha hb
  rw [List.getElem?_eraseIdx] at ha hb
  split at ha <;> split at hb <;> have := nd _ _ _ ha hb <;> omega

theorem step {V s t} (S : Seated P V) (i : Inv P V s) (st : Step V s t) : Inv P V t := by
  have tm := i.time
  cases st with
  | @tau p k l =>
    refine ⟨i.time, i.takes, i.held, i.nodup, i.closes, i.uses, i.past, i.order, idle i l rfl, ?_⟩
    obtain ⟨h, o, r⟩ := i.code p
    obtain ⟨h', l', o'⟩ := o.tau l
    exact others i p k s.taken s.held s.tr (fun _ _ _ => rfl) (.inl rfl) ⟨h', o', (r.weaken l').size, (r.weaken l').owed⟩
  | @take p k sd seat l sm sr grant =>
    obtain ⟨h, ok, r0⟩ := i.code p
    obtain ⟨h0, h1, l0, ck, ok'⟩ := ok.op l
    have r := r0.weaken l0
    simp only [Held.op] at ck
    split at ck <;> simp only [Option.some.injEq, reduceCtorEq] at ck
    subst ck
    have live : V.live p := by
      by_cases lv : V.live p
      · exact lv
      · rw [i.idle p lv] at l; cases l
    generalize hn : seat.first + seat.stride * s.taken sd p = n at *
    -- no earlier take of this lane had epoch `n`
    have fresh : ∀ t, ¬ Taken s.tr sd p n t := by
      rintro t ⟨e, m, x, y, z, _⟩
      obtain ⟨j, lt, ej⟩ := (i.takes e m sd x).2.2 seat sm (by rw [y]; exact sr)
      have := (S.phase sd seat sm).1
      rw [z, ← hn, y] at *
      have : seat.stride * j < seat.stride * s.taken sd p := Nat.mul_lt_mul_of_pos_left lt this
      omega
    refine ⟨?_, ?_, ?_, ?_, ?_, ?_, ?_, ?_, idle i l rfl, ?_⟩ <;> simp only [State.log, State.goto]
    · intro e m; rcases List.mem_cons.mp m with rfl | m
      · simp
      · exact Nat.lt_succ_of_lt (tm e m)
    · intro t m sd' z; rcases List.mem_cons.mp m with rfl | m
      · simp only [Act.take.injEq] at z; subst z
        refine ⟨⟨live, seat, sm, sr, s.taken sd p, hn.symm⟩, grant.mono _, fun x xm xr => ?_⟩
        rw [S.same sd x xm seat sm (xr.trans sr.symm)]
        exact ⟨s.taken sd p, by simp [upd], hn.symm⟩
      · obtain ⟨a, b, c⟩ := i.takes t m sd' z
        refine ⟨a, b.mono _, fun x xm xr => (c x xm xr).imp fun j ⟨lt, e⟩ => ⟨?_, e⟩⟩
        simp only [upd]; split
        · rename_i w; rw [w.1, w.2] at lt; omega
        · exact lt
    · intro sd' q j n' g
      simp only [upd] at g
      split at g
      · rename_i w; obtain ⟨rfl, rfl⟩ := w
        rw [List.getElem?_append] at g
        split at g
        · refine ⟨(i.held _ _ j n' g).1.mono _ (by simp), fun x m z => ?_⟩
          rcases List.mem_cons.mp m with rfl | m
          · simp at z
          · exact (i.held _ _ j n' g).2 x m z
        · have : n = n' := by
            rw [List.getElem?_singleton] at g; split at g <;> simp_all
          subst this
          refine ⟨⟨_, .head _, rfl, rfl, rfl, by simp⟩, fun x m z xw xe => ?_⟩
          rcases List.mem_cons.mp m with rfl | m
          · simp at z
          · exact fresh _ (by rw [← xw, ← xe]; exact i.closes x m _ z)
      · refine ⟨(i.held _ _ j n' g).1.mono _ (by simp), fun x m z => ?_⟩
        rcases List.mem_cons.mp m with rfl | m
        · simp at z
        · exact (i.held _ _ j n' g).2 x m z
    · intro sd' q a b n' ga gb
      simp only [upd] at ga gb
      split at ga
      · rename_i w; obtain ⟨rfl, rfl⟩ := w
        simp only [true_and, if_true] at gb
        have old : ∀ c, (s.held sd' q)[c]? = some n → False := fun c h => fresh _ (i.held _ _ c n h).1
        rw [List.getElem?_append] at ga gb
        split at ga <;> split at gb
        · exact i.nodup _ _ a b n' ga gb
        · rw [List.getElem?_singleton] at gb; split at gb <;> simp at gb
          subst gb; exact absurd ga (old a)
        · rw [List.getElem?_singleton] at ga; split at ga <;> simp at ga
          subst ga; exact absurd gb (old b)
        · rw [List.getElem?_singleton] at ga gb; split at ga <;> split at gb <;> simp at ga gb; omega
      · rename_i w; rw [if_neg w] at gb; exact i.nodup _ _ a b n' ga gb
    · intro x m sd' z; rcases List.mem_cons.mp m with rfl | m
      · simp at z
      · exact (i.closes x m sd' z).mono _ (Nat.le_refl _)
    · intro u m sd' e z; rcases List.mem_cons.mp m with rfl | m
      · simp at z
      · obtain ⟨ad, t, w⟩ := i.uses u m sd' e z
        refine ⟨ad, t.mono _ (Nat.le_refl _), fun x xm xc xw xe => ?_⟩
        rcases List.mem_cons.mp xm with rfl | xm
        · simp at xc
        · obtain ⟨a, b, c⟩ := w x xm xc xw xe
          exact ⟨a, fun k ak => (b k ak).imp fun f ⟨m, x, y⟩ => ⟨.tail _ m, x.mono _, y⟩,
            fun bk => (c bk).imp fun f ⟨m, x, y⟩ => ⟨.tail _ m, x.mono _, y⟩⟩
    · intro sd' q x xm xr j lt
      simp only [upd] at lt
      split at lt
      · rename_i w; obtain ⟨rfl, rfl⟩ := w
        rcases Nat.lt_succ_iff_lt_or_eq.mp lt with lt | rfl
        · exact (i.past _ _ x xm xr j lt).mono _ (by simp)
        · rw [S.same _ x xm seat sm (xr.trans sr.symm)]
          exact ⟨_, .head _, rfl, rfl, hn.symm, by simp⟩
      · exact (i.past _ _ x xm xr j lt).mono _ (by simp)
    · intro t m sd' z x xm xr j j' e lt
      rcases List.mem_cons.mp m with rfl | m
      · simp only [Act.take.injEq] at z; subst z
        rw [S.same _ x xm seat sm (xr.trans sr.symm)] at e ⊢
        have : j' = s.taken sd p :=
          Nat.eq_of_mul_eq_mul_left (S.phase _ seat sm).1 (by simp only at e; omega)
        exact (i.past _ _ seat sm sr j (this ▸ lt)).mono _ (Nat.le_refl _)
      · exact (i.order t m sd' z x xm xr j j' e lt).mono _ (Nat.le_refl _)
    · refine others i p k _ _ _ (fun sd' q e => by simp [upd, e]) (.inr ⟨_, rfl, rfl⟩) ⟨_, ok', ?_, ?_⟩
      · intro sd'; by_cases e : sd' = sd
        · subst e; simp [upd, r.size]
        · simp [upd, e, r.size]
      · intro sd' j n' l' g g'
        simp only [upd, and_true, at_set] at g g'
        have old : ∀ {sd' l'}, (s.held sd' p)[j]? = some n' → (h0.at sd')[j]? = some l' →
            Covers P V (⟨s.tr.length, p, .take sd, n⟩ :: s.tr) p sd' n' l' :=
          fun g g' => (r.owed _ j n' _ g g').log _ (by simp)
        split at g
        · rename_i e; subst e
          simp only [if_true] at g'
          rw [List.getElem?_append] at g g'
          rw [← r.size] at g'
          split at g <;> rename_i lt
          · rw [if_pos lt] at g'; exact old g g'
          · have : n = n' := by rw [List.getElem?_singleton] at g; split at g <;> simp_all
            subst this
            constructor <;>
            · intro u um uw e ue un
              rcases List.mem_cons.mp um with rfl | um
              · simp at ue
              · exact absurd (by rw [← uw, ← un]; exact (i.uses u um _ e ue).2.1) (fresh u.time)
        · rename_i e; rw [if_neg e] at g'; exact old g g'
  | @close p k sd ix n l get =>
    obtain ⟨h, ok, r0⟩ := i.code p
    obtain ⟨h0, h1, l0, ck, ok'⟩ := ok.op l
    have r := r0.weaken l0
    simp only [Held.op] at ck
    split at ck <;> simp only [Option.some.injEq, reduceCtorEq] at ck
    subst ck; rename_i free
    have done := r.owed sd ix n {} get (clear_iff free)
    obtain ⟨tkn, unclosed⟩ := i.held sd p ix n get
    refine ⟨?_, ?_, ?_, ?_, ?_, ?_, ?_, ?_, idle i l rfl, ?_⟩ <;> simp only [State.log, State.goto]
    · intro e m; rcases List.mem_cons.mp m with rfl | m
      · simp
      · exact Nat.lt_succ_of_lt (tm e m)
    · intro t m sd' z; rcases List.mem_cons.mp m with rfl | m
      · simp at z
      · exact ⟨(i.takes t m sd' z).1, (i.takes t m sd' z).2.1.mono _, (i.takes t m sd' z).2.2⟩
    · intro sd' q j n' g
      simp only [upd] at g
      split at g
      · rename_i w; obtain ⟨rfl, rfl⟩ := w
        obtain ⟨j', g', ne, _⟩ := erase_get g
        refine ⟨(i.held _ _ j' n' g').1.mono _ (by simp), fun x m z xw xe => ?_⟩
        rcases List.mem_cons.mp m with rfl | m
        · simp only at xe; subst xe; exact ne (i.nodup _ _ _ _ _ g' get)
        · exact (i.held _ _ j' n' g').2 x m z xw xe
      · rename_i w
        refine ⟨(i.held _ _ j n' g).1.mono _ (by simp), fun x m z xw xe => ?_⟩
        rcases List.mem_cons.mp m with rfl | m
        · simp only [Act.close.injEq] at z; exact w ⟨z.symm, xw.symm⟩
        · exact (i.held _ _ j n' g).2 x m z xw xe
    · intro sd' q a b n' ga gb
      simp only [upd] at ga gb
      split at ga
      · rename_i w; rw [if_pos w] at gb; obtain ⟨rfl, rfl⟩ := w
        exact erase_inj (fun a b n => i.nodup _ _ a b n) ix a b n' ga gb
      · rename_i w; rw [if_neg w] at gb; exact i.nodup _ _ a b n' ga gb
    · intro x m sd' z; rcases List.mem_cons.mp m with rfl | m
      · simp only [Act.close.injEq] at z; subst z; exact tkn.mono _ (Nat.le_refl _)
      · exact (i.closes x m sd' z).mono _ (Nat.le_refl _)
    · intro u m sd' e z; rcases List.mem_cons.mp m with rfl | m
      · simp at z
      · obtain ⟨ad, t, w⟩ := i.uses u m sd' e z
        refine ⟨ad, t.mono _ (Nat.le_refl _), fun x xm xc xw xe => ?_⟩
        rcases List.mem_cons.mp xm with rfl | xm
        · simp only [Act.close.injEq] at xc xw xe; subst xc
          refine ⟨tm u m, fun k ak => ?_, fun bk => ?_⟩
          · rcases done.kinds u m xw.symm e z xe.symm k ak with o | ⟨f, fm, w⟩
            · cases k <;> simp [Owes] at o
            · exact ⟨f, .tail _ fm, w.mono _, tm f fm⟩
          · rcases done.bulk u m xw.symm e z xe.symm bk with ⟨g, o, _⟩ | ⟨f, fm, w⟩
            · simp at o
            · exact ⟨f, .tail _ fm, w.mono _, tm f fm⟩
        · obtain ⟨a, b, c⟩ := w x xm xc xw xe
          exact ⟨a, fun k ak => (b k ak).imp fun f ⟨m, x, y⟩ => ⟨.tail _ m, x.mono _, y⟩,
            fun bk => (c bk).imp fun f ⟨m, x, y⟩ => ⟨.tail _ m, x.mono _, y⟩⟩
    · exact fun sd' q x xm xr j lt => (i.past sd' q x xm xr j lt).mono _ (by simp)
    · intro t m sd' z x xm xr j j' e lt
      rcases List.mem_cons.mp m with rfl | m
      · simp at z
      · exact (i.order t m sd' z x xm xr j j' e lt).mono _ (Nat.le_refl _)
    · refine others i p k _ _ _ (fun sd' q e => by simp [upd, e]) (.inr ⟨_, rfl, rfl⟩) ⟨_, ok', ?_, ?_⟩
      · intro sd'; by_cases e : sd' = sd
        · subst e; simp [upd, List.length_eraseIdx, r.size]
        · simp [upd, e, r.size]
      · intro sd' j n' l' g g'
        simp only [upd, and_true, at_set] at g g'
        split at g
        · rename_i e; subst e
          simp only [if_true] at g'
          obtain ⟨j', gg, _, tr⟩ := erase_get g
          rw [tr _ (r.size _).symm] at g'
          exact (r.owed _ j' n' _ gg g').log _ (by simp)
        · rename_i e; rw [if_neg e] at g'; exact (r.owed _ j n' _ g g').log _ (by simp)
  | @retire p k sd ix l lt =>
    obtain ⟨h, ok, r0⟩ := i.code p
    obtain ⟨h0, h1, l0, ck, ok'⟩ := ok.op l
    have r := r0.weaken l0
    simp only [Held.op] at ck
    split at ck <;> simp only [Option.some.injEq, reduceCtorEq] at ck
    subst ck
    refine ⟨i.time, i.takes, ?_, ?_, i.closes, i.uses, i.past, i.order, idle i l rfl, ?_⟩
    · intro sd' q j n' g
      simp only [upd] at g
      split at g
      · rename_i w; obtain ⟨rfl, rfl⟩ := w
        obtain ⟨j', g', _, _⟩ := erase_get g
        exact i.held _ _ j' n' g'
      · exact i.held _ _ j n' g
    · intro sd' q a b n' ga gb
      simp only [upd] at ga gb
      split at ga
      · rename_i w; rw [if_pos w] at gb; obtain ⟨rfl, rfl⟩ := w
        exact erase_inj (fun a b n => i.nodup _ _ a b n) ix a b n' ga gb
      · rename_i w; rw [if_neg w] at gb; exact i.nodup _ _ a b n' ga gb
    · refine others i p k _ _ _ (fun sd' q e => by simp [upd, e]) (.inl rfl) ⟨_, ok', ?_, ?_⟩
      · intro sd'; by_cases e : sd' = sd
        · subst e; simp [upd, List.length_eraseIdx, r.size]
        · simp [upd, e, r.size]
      · intro sd' j n' l' g g'
        simp only [upd, and_true, at_set] at g g'
        split at g
        · rename_i e; subst e
          simp only [if_true] at g'
          obtain ⟨j', gg, _, tr⟩ := erase_get g
          rw [tr _ (r.size _).symm] at g'
          exact r.owed _ j' n' _ gg g'
        · rename_i e; rw [if_neg e] at g'; exact r.owed _ j n' _ g g'
  | @use p k sd ix e n l get =>
    obtain ⟨h, ok, r0⟩ := i.code p
    obtain ⟨h0, h1, l0, ck, ok'⟩ := ok.op l
    have r := r0.weaken l0
    simp only [Held.op] at ck
    split at ck
    · rename_i lease gl
      split at ck <;> simp only [Option.some.injEq, reduceCtorEq] at ck
      subst ck; rename_i ad
      refine quiet i p k _ n (by simp) (by simp) (fun sd' e' z => ?_) ?_ ?_
      · simp only [Act.use.injEq] at z; obtain ⟨rfl, rfl⟩ := z; exact ⟨ad, ix, get⟩
      · exact idle i l rfl
      refine others i p k _ _ _ (fun _ _ _ => rfl) (.inr ⟨_, rfl, rfl⟩) ⟨_, ok', ?_, ?_⟩
      · intro sd'; by_cases e : sd' = sd
        · subst e; simp [State.goto, r.size]
        · simp [State.goto, e, r.size]
      · intro sd' j n' l' g g'
        simp only [at_map, List.getElem?_map, Option.map_eq_some'] at gl
        obtain ⟨l1, gl1, rfl⟩ := gl
        simp only [at_set, at_map] at g'
        split at g'
        · rename_i e; subst e
          rw [List.getElem?_set] at g'
          split at g'
          · rename_i e; subst e
            split at g' <;> simp only [Option.some.injEq, reduceCtorEq] at g'
            subst g'
            have : n = n' := by have := get.symm.trans g; simpa using this
            subst this
            exact (r.owed _ _ n _ get gl1).add tm e
          · rename_i ne
            simp only [List.getElem?_map, Option.map_eq_some'] at g'
            obtain ⟨l2, g2, rfl⟩ := g'
            exact (r.owed _ j n' _ g g2).stored tm _ e n fun x => absurd (i.nodup _ _ _ _ _ get (x ▸ g)) ne
        · rename_i ne
          simp only [List.getElem?_map, Option.map_eq_some'] at g'
          obtain ⟨l2, g2, rfl⟩ := g'
          exact (r.owed _ j n' _ g g2).stored tm _ e n fun _ => Ne.symm ne
    · cases ck
  | @fence p k f l =>
    obtain ⟨h, ok, r0⟩ := i.code p
    obtain ⟨h0, h1, l0, ck, ok'⟩ := ok.op l
    have r := r0.weaken l0
    simp only [Held.op, Option.some.injEq] at ck
    subst ck
    refine quiet i p k _ 0 (by simp) (by simp) (by simp) (idle i l rfl) ?_
    refine others i p k _ _ _ (fun _ _ _ => rfl) (.inr ⟨_, rfl, rfl⟩) ⟨_, ok', fun sd => by simp [State.goto, r.size], ?_⟩
    intro sd' j n' l' g g'
    simp only [at_map, List.getElem?_map, Option.map_eq_some'] at g'
    obtain ⟨l2, g2, rfl⟩ := g'
    exact (r.owed _ j n' _ g g2).fence tm f

theorem inv {V s} (ok : V.check P = true) (r : Reach V s) : Inv P V s := by
  have S : Seated P V := by
    simp only [View.check, Bool.and_eq_true] at ok; exact seated ok.1.1
  induction r with
  | init => exact init ok
  | step _ st ih => exact step S ih st

/-! ## Laps -/

/-- Side `s`'s wait for epoch `n` comes `k` laps after the first wait that awaits epoch `m`. -/
def Lag (d : Nat) (s : Side) (k m n : Nat) : Prop :=
  match s with
  | .consumer => m + k * d = n
  | .producer => m + (k + 1) * d = n

theorem lag_zero {d s m n} : Lag d s 0 m n ↔ Awaits d s m n := by cases s <;> simp [Lag, Awaits]

theorem lag_succ {d s k m n} (h : Lag d s (k + 1) m n) :
    ∃ m1 m2, Awaits d s m1 n ∧ Awaits d s.flip m2 m1 ∧ Lag d s k m m2 := by
  cases s <;> simp only [Lag, Awaits, Side.flip, FencePolicy.Side.flip, Nat.add_mul, Nat.one_mul] at *
  · exact ⟨m + k * d + d, m + k * d + d, by omega, rfl, by omega⟩
  · exact ⟨n, m + k * d, rfl, by omega, rfl⟩

theorem laps {a b d : Nat} (lt : a < b) (e : a % d = b % d) : ∃ k, a + (k + 1) * d = b := by
  have h1 := Nat.div_add_mod a d
  have h2 := Nat.div_add_mod b d
  have q : a / d < b / d := by
    rcases Nat.lt_or_ge (a / d) (b / d) with h | h
    · exact h
    · have := Nat.mul_le_mul_left d h; omega
  refine ⟨b / d - a / d - 1, ?_⟩
  have : b / d - a / d - 1 + 1 = b / d - a / d := by omega
  have le := Nat.mul_le_mul_left d (Nat.le_of_lt q)
  rw [this, Nat.mul_comm, Nat.mul_sub]; omega

theorem period_dvd {l : List Seat} : ∀ {n}, n ∣ l.foldl (fun n x => n * x.stride) n ∧
    ∀ x ∈ l, x.stride ∣ l.foldl (fun n x => n * x.stride) n := by
  induction l with
  | nil => intro n; exact ⟨Nat.dvd_refl _, by simp⟩
  | cons a l ih =>
    intro n
    refine ⟨Nat.dvd_trans (Nat.dvd_mul_right ..) ih.1, fun x m => ?_⟩
    rcases List.mem_cons.mp m with rfl | m
    · exact Nat.dvd_trans (Nat.dvd_mul_left ..) ih.1
    · exact ih.2 x m

theorem period_pos {l : List Seat} (h : ∀ x ∈ l, 0 < x.stride) : ∀ {n}, 0 < n →
    0 < l.foldl (fun n x => n * x.stride) n := by
  induction l with
  | nil => exact id
  | cons a l ih => exact fun p => ih (fun x m => h x (.tail _ m)) (Nat.mul_pos p (h a (.head _)))

/-- What a passing lane's signal carries on: always a synchronous one, others by `asyncRelay`. -/
def Relays (P : Policy) (c : Chan) (s : Side) (role : Nat) : Prop :=
  P.asyncRelay = true ∨ c.signals s role (·.async) = false

theorem signals_seat {V : View} (S : Seated P V) {s x} (m : x ∈ V.chan.seats s) (f : Mech → Bool) :
    V.chan.signals s x.role f = f x.mech := by
  rw [Bool.eq_iff_iff]
  simp only [Chan.signals, List.any_eq_true, Bool.and_eq_true, beq_iff_eq]
  exact ⟨fun ⟨y, ym, yr, h⟩ => S.same s y ym x m yr ▸ h, fun h => ⟨x, m, rfl, h⟩⟩

theorem owner {V : View} (S : Seated P V) {s r} (c : V.covered P s r = true) (n : Nat) :
    ∃ q, q.cta = r ∧ V.owns s q n ∧ Relays P V.chan s q.role := by
  simp only [View.covered, List.all_eq_true, List.mem_range, List.any_eq_true, Bool.and_eq_true, beq_iff_eq,
    decide_eq_true_eq, List.contains_iff_mem] at c
  obtain ⟨x, xm, ⟨⟨e, rl⟩, rm⟩, l⟩ := c _ (Nat.mod_lt n (period_pos (fun x m => (S.phase s x m).1) Nat.one_pos))
  rw [Nat.mod_mod_of_dvd _ (period_dvd.2 x xm)] at e
  refine ⟨⟨x.role, r, 0⟩, rfl, ⟨⟨rm, l⟩, x, xm, rfl, n / x.stride, by rw [← e, Nat.mod_add_div]⟩, ?_⟩
  simp only [Policy.relays, Bool.or_eq_true, Bool.not_eq_true'] at rl
  exact rl.imp id (signals_seat S xm _).trans

structure Heard (P : Policy) (V : View) (g : Bool) (s : Side) (a b : Nat) : Prop where
  go : b ∈ V.chan.sent s a
  wide : g = true → a = b ∨ V.chan.wide P s = true

theorem heard {V : View} {g s a b} (h : V.heard P g s a b = true) : Heard P V g s a b := by
  simp only [View.heard, Bool.and_eq_true, List.contains_iff_mem, Bool.or_eq_true, Bool.not_eq_true',
    beq_iff_eq] at h
  refine ⟨h.1, fun g => ?_⟩
  rcases h.2 with (h | h) | h
  · simp [g] at h
  · exact .inl h
  · exact .inr h

/-! ## Edges -/

theorem act_sync {e : Event} (h : ∀ s x, e.act ≠ .use s x) : e.async = false := by
  unfold Event.async; split
  · rename_i a; exact absurd a (h _ _)
  · rfl

theorem not_signal {c : Chan} {f : Event} (h : ∀ s, f.act ≠ .close s) : c.asyncSignal f = false := by
  unfold Chan.asyncSignal; split
  · rename_i a; exact absurd a (h _)
  · rfl

theorem close_signal {c : Chan} {f : Event} {s} (h : f.act = .close s) :
    c.asyncSignal f = c.signals s f.who.role (·.async) := by simp [Chan.asyncSignal, h]

/-- Program order out of a wait, a signal or a fence. -/
theorem HB.next {V g tr e f} (em : e ∈ tr) (fm : f ∈ tr) (w : e.who = f.who) (t : e.time < f.time)
    (a : ∀ s x, e.act ≠ .use s x) (c : ∀ s, e.act ≠ .close s) (b : P.asyncRelay = true ∨ V.chan.asyncSignal f = false) : HB P V g tr e f :=
  .po em fm w t (.inl ⟨act_sync a, not_signal c, b⟩)

theorem HB.via {V g tr e f h} (x : HB P V g tr e f) (a : ∀ s x, f.act ≠ .use s x) (y : HB P V g tr f h) :
    HB P V g tr e h := .trans x (act_sync a) y

/-- A signal awaited by the logged wait `t`, with the edge between them. -/
theorem granted {V s} (S : Seated P V) (i : Inv P V s) {g sd} {t : Event} (tm : t ∈ s.tr) (ta : t.act = .take sd.flip)
    {q m} (aw : Awaits V.chan.depth sd.flip m t.epoch) (own : V.owns sd q m)
    (H : Heard P V g sd q.cta t.who.cta) :
    ∃ x ∈ s.tr, x.act = .close sd ∧ x.who = q ∧ x.epoch = m ∧ HB P V g s.tr x t := by
  obtain ⟨x, xm, xa, xw, xe⟩ := (i.takes t tm _ ta).2.1 q m aw (by simpa using own) (by simpa using H.go)
  simp only [flip_flip] at xa
  refine ⟨x, xm, xa, xw, xe, .sync xm tm ⟨sd.flip, by simpa using xa, ta, by rw [xe]; exact aw,
    by simpa [xw] using H.go, by simpa [xw] using H.wide, fun w => ?_⟩⟩
  simp only [Chan.signals, List.any_eq_true, Bool.and_eq_true, beq_iff_eq] at w
  obtain ⟨y, ym, _, yw⟩ := w
  exact S.elect _ y ym yw

/-- A lane that holds the same stages every lap waited for this one `k` laps ago too. -/
theorem same_lane {V s} (S : Seated P V) (i : Inv P V s) {sd k n0} {t : Event} (tm : t ∈ s.tr) (ta : t.act = .take sd)
    (st : V.chan.steady sd = true) (e : n0 + (k + 1) * V.chan.depth = t.epoch) :
    ∃ t0 ∈ s.tr, t0.act = .take sd ∧ t0.who = t.who ∧ t0.epoch = n0 ∧ t0.time < t.time := by
  obtain ⟨_, y, ym, yr, j, ej⟩ := (i.takes t tm _ ta).1
  simp only [Chan.steady, List.all_eq_true, beq_iff_eq] at st
  obtain ⟨c, hc⟩ := Nat.dvd_of_mod_eq_zero (st y ym)
  have ph := S.phase _ y ym
  have pos := S.depth
  have shift : (k + 1) * V.chan.depth = y.stride * ((k + 1) * c) := by rw [hc]; exact Nat.mul_left_comm ..
  have some : 0 < (k + 1) * c := by
    rcases Nat.eq_zero_or_pos c with z | z
    · rw [z] at hc; omega
    · exact Nat.mul_pos (Nat.succ_pos k) z
  have le : (k + 1) * c ≤ j := by
    rcases Nat.lt_or_ge j ((k + 1) * c) with lt | ge
    · have := Nat.mul_le_mul_left y.stride (Nat.succ_le_of_lt lt)
      rw [Nat.mul_succ] at this; omega
    · exact ge
  have e0 : n0 = y.first + y.stride * (j - (k + 1) * c) := by
    have := Nat.mul_le_mul_left y.stride le
    rw [Nat.mul_sub]; omega
  rw [e0]
  exact i.order t tm _ ta y ym yr _ j ej (by omega)

/-- Walk back from a wait on rank `b` to any opposite close on rank `a`, `k` laps earlier. The
walk ends at the first wait on `b` that awaited that close. -/
theorem walk {V s} (S : Seated P V) (i : Inv P V s) {g sd a b} (C : V.carries P g sd a b = true) (k : Nat) :
    ∀ t ∈ s.tr, t.act = .take sd.flip → t.who.cta = b → ∀ q m, V.owns sd q m → q.cta = a →
      Lag V.chan.depth sd.flip k m t.epoch →
      ∃ x ∈ s.tr, x.act = .close sd ∧ x.who = q ∧ x.epoch = m ∧ HB P V g s.tr x t ∧
        ∃ t0 ∈ s.tr, t0.act = .take sd.flip ∧ t0.who.cta = b ∧ Awaits V.chan.depth sd.flip m t0.epoch ∧
          (t0 = t ∨ HB P V g s.tr t0 t) := by
  simp only [View.carries, Bool.and_eq_true, Bool.or_eq_true] at C
  obtain ⟨there, back⟩ := C
  have there := heard there
  have direct : ∀ t ∈ s.tr, t.act = .take sd.flip → t.who.cta = b → ∀ q m, V.owns sd q m → q.cta = a →
      Awaits V.chan.depth sd.flip m t.epoch →
      ∃ x ∈ s.tr, x.act = .close sd ∧ x.who = q ∧ x.epoch = m ∧ HB P V g s.tr x t :=
    fun t tm ta tb q m own qa aw => granted S i tm ta aw own (by rw [tb, qa]; exact there)
  rcases back with st | ⟨⟨here, far⟩, back⟩
  · intro t tm ta tb q m own qa lag
    cases k with
    | zero =>
      obtain ⟨x, xm, xa, xw, xe, hb⟩ := direct t tm ta tb q m own qa (lag_zero.mp lag)
      exact ⟨x, xm, xa, xw, xe, hb, t, tm, ta, tb, lag_zero.mp lag, .inl rfl⟩
    | succ k =>
      obtain ⟨n0, aw, e⟩ : ∃ n0, Awaits V.chan.depth sd.flip m n0 ∧ n0 + (k + 1) * V.chan.depth = t.epoch := by
        revert lag
        cases sd <;> simp only [Lag, Awaits, FencePolicy.Side.flip] <;> intro lag
        · exact ⟨m, rfl, lag⟩
        · exact ⟨m + V.chan.depth, rfl, by rw [← lag, Nat.succ_mul (k + 1)]; omega⟩
      obtain ⟨t0, tm0, ta0, tw0, te0, tt0⟩ := same_lane S i tm ta st e
      obtain ⟨x, xm, xa, xw, xe, hb⟩ := direct t0 tm0 ta0 (by rw [tw0, tb]) q m own qa (by rw [te0]; exact aw)
      have hop : HB P V g s.tr t0 t := .next tm0 tm tw0 tt0 (by simp [ta0]) (by simp [ta0]) (.inr (not_signal (by simp [ta])))
      exact ⟨x, xm, xa, xw, xe, hb.via (by simp [ta0]) hop, t0, tm0, ta0, by rw [tw0, tb], by rw [te0]; exact aw, .inr hop⟩
  have back := heard back
  induction k with
  | zero =>
    intro t tm ta tb q m own qa lag
    obtain ⟨x, xm, xa, xw, xe, hb⟩ := direct t tm ta tb q m own qa (lag_zero.mp lag)
    exact ⟨x, xm, xa, xw, xe, hb, t, tm, ta, tb, lag_zero.mp lag, .inl rfl⟩
  | succ k ih =>
    intro t tm ta tb q m own qa lag
    obtain ⟨m1, m2, a1, a2, lag⟩ := lag_succ lag
    obtain ⟨q1, qa1, own1, r1⟩ := owner S here m1
    obtain ⟨x1, xm1, xa1, xw1, xe1, hb1⟩ := direct t tm ta tb q1 m1 own1 qa1 a1
    obtain ⟨t1, tm1, ta1, tw1, te1, tt1⟩ := i.closes x1 xm1 _ xa1
    obtain ⟨q2, qb2, own2, r2⟩ := owner S far m2
    have ta1' : t1.act = .take sd.flip.flip := by simpa using ta1
    have at1 : t1.who.cta = a := by rw [tw1, xw1, qa1]
    obtain ⟨x2, xm2, xa2, xw2, xe2, hb2⟩ := granted S i (g := g) tm1 ta1' (by rw [te1, xe1]; exact a2) own2
      (by rw [at1, qb2]; exact back)
    obtain ⟨t2, tm2, ta2, tw2, te2, tt2⟩ := i.closes x2 xm2 _ xa2
    have hop1 : HB P V g s.tr t1 x1 := .next tm1 xm1 tw1 tt1 (by simp [ta1]) (by simp [ta1]) (by rw [close_signal xa1, xw1]; exact r1)
    have hop2 : HB P V g s.tr t2 x2 := .next tm2 xm2 tw2 tt2 (by simp [ta2]) (by simp [ta2]) (by rw [close_signal xa2, xw2]; exact r2)
    have hop : HB P V g s.tr t2 t :=
      hop2.via (by simp [xa2]) (hb2.via (by simp [ta1]) (hop1.via (by simp [xa1]) hb1))
    obtain ⟨x, xm, xa, xw, xe, hb, t0, tm0, ta0, tb0, aw0, z⟩ :=
      ih t2 tm2 ta2 (by rw [tw2, xw2, qb2]) q m own qa (by rw [te2, xe2]; exact lag)
    exact ⟨x, xm, xa, xw, xe, hb.via (by simp [ta2]) hop, t0, tm0, ta0, tb0, aw0,
      .inr (z.elim (· ▸ hop) (·.via (by simp [ta2]) hop))⟩

/-! ## Race freedom -/

theorem clash_iff {e f : Effect} : clash e f = true ↔ Clash e f := by
  simp [clash, Clash]

theorem mem_all {c : Chan} {s e} (h : e ∈ c.effects s) : e ∈ c.all := by
  cases s <;> simp_all [Chan.effects, Chan.all]

theorem asks_agents {s k m t} (h : pairRequires s k m t = true) :
    m.agent = .threads ∨ m.agent = .cpAsync ∧ t.agent ≠ .threads ∧ t.agent ≠ .cpAsync := by
  rcases m with ⟨a, w⟩; rcases t with ⟨b, x⟩
  revert h; cases s <;> cases k <;> cases a <;> cases w <;> cases b <;> cases x <;> decide

/-- Whoever accesses the stage has a seat, whose signal publishes the access. -/
theorem use_seat {V s} (i : Inv P V s) {u : Event} {su eu} (um : u ∈ s.tr) (ua : u.act = .use su eu) :
    eu ∈ V.chan.effects su ∧ ∃ x ∈ V.chan.seats su, publishes x.mech eu = true := by
  obtain ⟨ad, ⟨t, tm, ta, tw, _⟩, _⟩ := i.uses u um _ _ ua
  simp only [Chan.admits, Bool.and_eq_true, List.all_eq_true, Bool.or_eq_true, bne_iff_ne, List.contains_iff_mem] at ad
  obtain ⟨_, x, xm, xr, _⟩ := (i.takes t tm _ ta).1
  exact ⟨ad.1, x, xm, (ad.2 x xm).resolve_left (absurd (xr.trans (by rw [tw])))⟩

/-- In a checked channel only accesses of threads need a fence: one with non-bulk copies has no async-proxy access. -/
theorem asks_threads {V s} (S : Seated P V) (i : Inv P V s) {u v : Event} {su sv eu ev k} (um : u ∈ s.tr) (vm : v ∈ s.tr)
    (ua : u.act = .use su eu) (va : v.act = .use sv ev) (h : pairRequires eu.storage k eu.access ev.access = true) :
    eu.access.agent = .threads := by
  refine (asks_agents h).resolve_right fun ⟨cp, nt, nc⟩ => ?_
  obtain ⟨_, x, xm, xp⟩ := use_seat i um ua
  obtain ⟨evm, y, ym, yp⟩ := use_seat i vm va
  have xc : x.mech = .cpasync := by simp only [publishes, cp] at xp; simp_all
  obtain ⟨_, all, reads⟩ := S.copies su x xm xc
  cases sv
  · simp only [publishes, all y ym] at yp
    revert yp nt nc; cases ev.access.agent <;> simp
  · exact nt (reads ev evm)

theorem Fenced.act {tr k u f} (h : Fenced P tr k u f) : ∀ s x, f.act ≠ .use s x := by
  rcases h.2 with ⟨a, _⟩ | ⟨_, _, a, _⟩ <;> simp [a]

/-- The return of an access's own lease completes it and precedes whatever follows. -/
theorem protect {V s} (S : Seated P V) (i : Inv P V s) {u v x : Event} {r su sv eu ev} (um : u ∈ s.tr)
    (ua : u.act = .use su eu) (vm : v ∈ s.tr) (va : v.act = .use sv ev) (cl : Clash eu ev) (xm : x ∈ s.tr)
    (xa : x.act = .close su) (xw : x.who = u.who) (xe : x.epoch = u.epoch)
    (xv : HB P V (eu.generic || ev.generic) s.tr x v)
    (landed : eu.isFill = true → ∃ t ∈ s.tr, t.act = .take .consumer ∧ t.epoch = u.epoch ∧
      V.chan.word[r]? = some t.who.cta ∧ HB P V (eu.generic || ev.generic) s.tr t v)
    (mma : mmaPair eu ev = true → P.mmaReuse = true) : Protects P V s.tr r su eu ev u v := by
  obtain ⟨ad, ⟨tu, tum, tua, tuw, _⟩, w⟩ := i.uses u um su eu ua
  obtain ⟨lt, fence, drain⟩ := w x xm xa xw xe
  simp only [Chan.admits, Bool.and_eq_true, List.all_eq_true, Bool.or_eq_true, bne_iff_ne,
    List.contains_iff_mem] at ad
  have published : ∀ y ∈ V.chan.seats su, y.role = u.who.role → publishes y.mech eu = true :=
    fun y ym yr => (ad.2 y ym).resolve_left (absurd yr)
  -- how the lane's own signal is delivered
  obtain ⟨_, y, ym, yr, _⟩ := (i.takes tu tum _ tua).1
  have pub := published y ym (yr.trans (by rw [tuw]))
  have sig : V.chan.asyncSignal x = y.mech.async := by
    rw [close_signal xa, xw, ← tuw, ← yr]; exact signals_seat S ym _
  have after : ∀ {f : Event}, f ∈ s.tr → f.who = u.who → f.time < x.time → (∀ s x, f.act ≠ .use s x) → (∀ s, f.act ≠ .close s) →
      eu.access.agent = .threads ∨ eu.isBulkRead = true → HB P V (eu.generic || ev.generic) s.tr f v := by
    intro f fm fw ft fa fc mine
    refine (HB.next fm xm (fw.trans xw.symm) ft fa fc (.inr (sig.trans ?_))).via (by simp [xa]) xv
    rcases mine with h | h
    · simp only [publishes, h] at pub; revert pub; cases y.mech <;> decide
    · simp only [Effect.isBulkRead, beq_iff_eq] at h; subst h; revert pub; cases y.mech <;> decide
  refine ⟨?_, published, fun k rk => ?_, fun b => ?_, landed, mma⟩
  · have here : u.async = (eu.access.agent != .threads) := by simp [Event.async, ua]
    by_cases b : eu.isBulkRead = true
    · obtain ⟨f, fm, fu, fx⟩ := drain b
      have fa : ∀ s x, f.act ≠ .use s x := by obtain ⟨_, _, n, a, _⟩ := fu; simp [a]
      exact (HB.po um fm fu.1.symm fu.2.1 (.inr (.inr ⟨⟨su, eu, ua, b⟩, fu⟩))).via fa (after fm fu.1 fx fa (by obtain ⟨_, _, n, a, _⟩ := fu; simp [a]) (.inr b))
    · refine (HB.po um xm xw.symm lt ?_).via (by simp [xa]) xv
      by_cases h : eu.access.agent = .threads
      · refine .inl ⟨by simp [here, h], not_signal (by simp [ua]), .inr (sig.trans ?_)⟩
        simp only [publishes, h] at pub; revert pub; cases y.mech <;> decide
      · refine .inr (.inl ⟨by simp [here, h], sig.trans ?_, xe, su, eu, ua, xa⟩)
        rcases eu with ⟨st, ⟨ag, wr⟩⟩
        revert pub b h; cases st <;> cases ag <;> cases wr <;> cases y.mech <;> decide
  · have : V.chan.asks eu k = true := by
      simp only [Chan.asks, List.any_eq_true, Bool.and_eq_true]
      exact ⟨ev, mem_all (use_seat i vm va).1, clash_iff.mpr cl, rk⟩
    obtain ⟨f, fm, fu, fx⟩ := fence k this
    have ag := asks_threads S i um vm ua va rk
    exact ⟨by simp [Event.async, ua, ag], f, fm, fu,
      after fm fu.1 fx fu.act (by rcases fu.2 with ⟨a, _⟩ | ⟨_, _, a, _⟩ <;> simp [a]) (.inl ag)⟩
  · obtain ⟨f, fm, fu, fx⟩ := drain b
    exact ⟨f, fm, fu, after fm fu.1 fx (by obtain ⟨_, _, n, a, _⟩ := fu; simp [a]) (by obtain ⟨_, _, n, a, _⟩ := fu; simp [a]) (.inr b)⟩

theorem opposite {V s} (S : Seated P V) (i : Inv P V s) {u v : Event} {r su eu ev k} (um : u ∈ s.tr) (vm : v ∈ s.tr)
    (ua : u.act = .use su eu) (va : v.act = .use su.flip ev) (cl : Clash eu ev)
    (L : V.linked P su su.flip eu ev u.who.cta v.who.cta r = true)
    (lag : Lag V.chan.depth su.flip k u.epoch v.epoch) : Protects P V s.tr r su eu ev u v := by
  simp only [View.linked, if_neg (flip_ne su).symm, Bool.and_eq_true, Bool.or_eq_true, Bool.not_eq_true',
    beq_iff_eq] at L
  obtain ⟨mma, C, lands⟩ := L
  obtain ⟨_, ⟨tu, tum, tua, tuw, tue, _⟩, _⟩ := i.uses u um _ _ ua
  obtain ⟨_, ⟨t, tm, ta, tw, te, tt⟩, _⟩ := i.uses v vm _ _ va
  have own := (i.takes tu tum _ tua).1
  rw [tuw, tue] at own
  obtain ⟨x, xm, xa, xw, xe, hb, t0, tm0, ta0, tb0, aw, z⟩ :=
    walk S i C k t tm ta (by rw [tw]) u.who u.epoch own rfl (by rw [te]; exact lag)
  have tv : HB P V (eu.generic || ev.generic) s.tr t v :=
    .next tm vm tw tt (by simp [ta]) (by simp [ta]) (.inr (not_signal (by simp [va])))
  refine protect S i um ua vm va cl xm xa xw xe (hb.via (by simp [ta]) tv) (fun f => ?_)
    fun m => mma.resolve_right (by simp [m])
  obtain ⟨rfl, w⟩ := lands.resolve_left (by simp [f])
  exact ⟨t0, tm0, ta0, aw.symm, by rw [w, tb0], z.elim (· ▸ tv) (·.via (by simp [ta]) tv)⟩

theorem joint {V s} (S : Seated P V) (i : Inv P V s) {u v : Event} {r su eu ev k} (um : u ∈ s.tr) (vm : v ∈ s.tr)
    (ua : u.act = .use su eu) (va : v.act = .use su ev) (cl : Clash eu ev)
    (L : V.linked P su su eu ev u.who.cta v.who.cta r = true)
    (lag : u.epoch + (k + 1) * V.chan.depth = v.epoch) : Protects P V s.tr r su eu ev u v := by
  simp only [View.linked, if_true, List.any_eq_true, Bool.and_eq_true, Bool.or_eq_true, Bool.not_eq_true',
    beq_iff_eq] at L
  obtain ⟨mma, c, _, ⟨⟨C, far⟩, back⟩, lands⟩ := L
  obtain ⟨_, ⟨tu, tum, tua, tuw, tue, _⟩, _⟩ := i.uses u um _ _ ua
  obtain ⟨_, ⟨t, tm, ta, tw, te, tt⟩, _⟩ := i.uses v vm _ _ va
  have own := (i.takes tu tum _ tua).1
  rw [tuw, tue] at own
  obtain ⟨m, aw, lag⟩ : ∃ m, Awaits V.chan.depth su m v.epoch ∧ Lag V.chan.depth su.flip k u.epoch m := by
    cases su <;> simp only [Awaits, Lag, FencePolicy.Side.flip, Nat.add_mul, Nat.one_mul] at *
    · exact ⟨u.epoch + k * V.chan.depth, by omega, rfl⟩
    · exact ⟨v.epoch, rfl, by omega⟩
  obtain ⟨q, qc, ownq, rq⟩ := owner S far m
  obtain ⟨y, ym, ya, yw, ye, hby⟩ := granted S i (g := eu.generic || ev.generic) (sd := su.flip) tm
    (by simpa using ta) (by rw [te]; simpa using aw) ownq (by rw [tw, qc]; exact heard back)
  obtain ⟨ty, tym, tya, tyw, tye, tyt⟩ := i.closes y ym _ ya
  obtain ⟨x, xm, xa, xw, xe, hb, t0, tm0, ta0, tb0, aw0, z⟩ :=
    walk S i C k ty tym tya (by rw [tyw, yw, qc]) u.who u.epoch own rfl (by rw [tye, ye]; exact lag)
  have tv : HB P V (eu.generic || ev.generic) s.tr ty v :=
    (HB.next tym ym tyw tyt (by simp [tya]) (by simp [tya]) (by rw [close_signal ya, yw]; exact rq)).via (by simp [ya])
      (hby.via (by simp [ta]) (.next tm vm tw tt (by simp [ta]) (by simp [ta]) (.inr (not_signal (by simp [va])))))
  refine protect S i um ua vm va cl xm xa xw xe (hb.via (by simp [tya]) tv) (fun f => ?_)
    fun m => mma.resolve_right (by simp [m])
  obtain ⟨rfl, w⟩ := lands.resolve_left (by simp [f])
  exact ⟨t0, tm0, ta0, aw0.symm, by rw [w, tb0], z.elim (· ▸ tv) (·.via (by simp [tya]) tv)⟩

theorem linked {V : View} (ok : V.check P = true) {su sv eu ev a b r} (eum : eu ∈ V.chan.effects su)
    (evm : ev ∈ V.chan.effects sv) (cl : Clash eu ev) (am : a ∈ V.ranks su) (bm : b ∈ V.ranks sv)
    (ra : r ∈ V.chan.touches eu a) (rb : r ∈ V.chan.touches ev b) : V.linked P su sv eu ev a b r = true := by
  simp only [View.check, Bool.and_eq_true] at ok
  have L := ok.1.2
  simp only [View.links, List.all_eq_true, Bool.or_eq_true, Bool.not_eq_true'] at L
  have side : ∀ s : Side, s ∈ sides := fun s => by cases s <;> simp [sides]
  have := (L su (side su) sv (side sv) eu eum ev evm).resolve_left (by simp [clash_iff.mpr cl])
  exact (this a am b bm r ra).resolve_left (by simpa using rb)

/-- **One theorem for every kernel**: any lanes, ranks, loop trips, branches and interleavings. -/
theorem raceFree {V : View} (ok : V.check P = true) : RaceFree P V := by
  intro s reach u um v vm r su sv eu ev ⟨ua, va, cl, slot, ne, ru, rv⟩
  have i := inv ok reach
  have S : Seated P V := by
    have ok := ok; simp only [View.check, Bool.and_eq_true] at ok; exact seated ok.1.1
  have rank : ∀ {w : Event} {sw ew}, w ∈ s.tr → w.act = .use sw ew →
      ew ∈ V.chan.effects sw ∧ w.who.cta ∈ V.ranks sw := by
    intro w sw ew wm wa
    obtain ⟨ad, ⟨t, tm, ta, tw, _⟩, _⟩ := i.uses w wm _ _ wa
    simp only [Chan.admits, Bool.and_eq_true, List.contains_iff_mem] at ad
    obtain ⟨live, x, xm, xr, _⟩ := (i.takes t tm _ ta).1
    refine ⟨ad.1, List.mem_flatMap.mpr ⟨x, xm, ?_⟩⟩
    rw [xr, ← tw]; exact live.1
  have cl' : Clash ev eu := ⟨cl.1.symm, cl.2.symm⟩
  obtain ⟨eum, au⟩ := rank um ua
  obtain ⟨evm, av⟩ := rank vm va
  have L := linked ok eum evm cl au av ru rv
  have L' := linked ok evm eum cl' av au rv ru
  have cross : ∀ {u v : Event} {eu ev}, u ∈ s.tr → v ∈ s.tr → u.act = .use .producer eu → v.act = .use .consumer ev →
      Clash eu ev → u.epoch % V.chan.depth = v.epoch % V.chan.depth →
      V.linked P .producer .consumer eu ev u.who.cta v.who.cta r = true →
      V.linked P .consumer .producer ev eu v.who.cta u.who.cta r = true →
      Protects P V s.tr r .producer eu ev u v ∨ Protects P V s.tr r .consumer ev eu v u := by
    intro u v eu ev um vm ua va cl slot L L'
    rcases Nat.lt_trichotomy u.epoch v.epoch with lt | e | lt
    · obtain ⟨k, e⟩ := laps lt slot
      exact .inl (opposite S i (k := k + 1) um vm ua va cl L e)
    · exact .inl (opposite S i (k := 0) um vm ua va cl L (by simpa [Lag, FencePolicy.Side.flip] using e))
    · obtain ⟨k, e⟩ := laps lt slot.symm
      exact .inr (opposite S i (k := k) vm um va ua ⟨cl.1.symm, cl.2.symm⟩ L' e)
  by_cases h : su = sv
  · subst h
    rcases Nat.lt_trichotomy u.epoch v.epoch with lt | e | lt
    · obtain ⟨k, e⟩ := laps lt slot; exact .inl (joint S i um vm ua va cl L e)
    · exact absurd ⟨rfl, e⟩ ne
    · obtain ⟨k, e⟩ := laps lt slot.symm; exact .inr (joint S i vm um va ua cl' L' e)
  · cases su <;> cases sv <;> first | exact absurd rfl h | skip
    · exact cross um vm ua va cl slot L L'
    · exact (cross vm um va ua cl' slot.symm L' L).symm

theorem leased {V : View} (ok : V.check P = true) : Leased V := by
  intro s reach p o k l
  obtain ⟨h, o', r0⟩ := (inv ok reach).code p
  obtain ⟨h0, h1, l0, ck, _⟩ := o'.op l
  have r := r0.weaken l0
  cases o with
  | take | fence => trivial
  | close sd i =>
    simp only [Held.op] at ck
    split at ck
    · rename_i e; simp only [r.size]; exact (List.getElem?_eq_some_iff.mp (clear_iff e)).1
    · cases ck
  | retire sd i =>
    simp only [Held.op] at ck
    split at ck
    · rename_i e; simpa only [r.size] using e
    · cases ck
  | use sd i e =>
    simp only [Held.op, at_map] at ck
    split at ck
    · rename_i e; simp only [r.size]; simpa using (List.getElem?_eq_some_iff.mp e).1
    · cases ck

theorem certified {V : View} (ok : V.check P = true) : Certified P V := ⟨raceFree ok, leased ok⟩

/-- **The certificate contract holds for `View.check`.** -/
theorem certContract : CertContract View.check := fun _ _ ok => certified ok

#print axioms certContract

end Warpdrive.Cert
