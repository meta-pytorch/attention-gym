import Warpdrive.FenceRules

/-! # The kernel certificate contract

This module is the **statement**: definitions only. `Cert/Proof.lean` proves it once;
`attn_gym/warpdrive/certify.py` then instantiates it for a traced kernel by emitting one `View`
per channel and evaluating `View.check`. No proof is written per kernel.

Three layers, each reviewable alone:

1. `View`: a kernel as **one** channel sees it, as data: the channel's description and what the
   roles bound to it do with it. Operations on other channels do not appear, so a result about a
   channel depends on no other channel being modeled, checked or even correct.
2. `Step`: any interleaving of all lanes, any loop trip counts, any branch outcomes. The only
   environmental law is `Grant`, what a passing barrier wait has observed.
3. `RaceFree` and `Leased`: what a checked channel guarantees, under a `Policy` that names each
   hardware assumption the theorem uses. The default policy is PTX alone.

`Cert/Check.lean` holds the checker, `Cert/Grant.lean` reduces `Grant` to single-word facts,
and `CertContract.md` lists the premises and exclusions. -/
namespace Warpdrive.Cert
open FencePolicy (Agent Access Storage Kind Mech Side pairRequires)

/-! ## Hardware assumptions -/

/-- What a theorem assumes beyond PTX, one flag per assumption; `{}` assumes none of them.
`CertContract.md` gives each one's source, and `certify.py` turns on only what a channel needs. -/
structure Policy where
  /-- An asynchronous signal also carries what its issuer had observed. PTX §8.9.1.1 rules this out
  for a transaction count and a `cp.async.mbarrier.arrive` and gives no such rule for `tcgen05.commit`. -/
  asyncRelay : Bool := false
  /-- `bar.warp.sync` orders the accesses of a warp's lanes before the arrival of its elected lane. -/
  electedLane : Bool := false
  /-- MMA completion orders its SMEM reads before a later write, and a completed fill is visible to
  an MMA. -/
  mmaReuse : Bool := false
  /-- `tcgen05.wait::st` completes an earlier `tcgen05.ld` of its lane once a `tcgen05.st` came between. -/
  waitSt : Bool := false
  deriving DecidableEq, Repr

/-- Every assumption at once: the weakest guarantee. -/
def Policy.all : Policy := ⟨true, true, true, true⟩

/-- Signals of these mechanisms are effects of an asynchronous instruction, not instructions of the lane. -/
def _root_.Warpdrive.FencePolicy.Mech.async : Mech → Bool
  | .tma | .umma | .cpasync => true
  | .threads | .warps => false

/-! ## 1. One channel's view, as data -/

def _root_.Warpdrive.FencePolicy.Side.flip : Side → Side
  | .producer => .consumer
  | .consumer => .producer

/-- One kind of access to a channel's storage. A `threads` TMEM access is `tcgen05.ld/st`; a
`tma` SMEM read is the source of a bulk store, a `tma` write the fill of a stage.
`cpAsync` is the SMEM destination write of a non-bulk `cp.async`: asynchronous, but generic proxy. -/
structure Effect where
  storage : Storage
  access : Access
  deriving DecidableEq

/-- Completion events that are not channel signals. `run` covers the three `FENCE_KINDS`:
`fence.proxy.async`, `tcgen05.wait::st` and `tcgen05.wait::ld`. -/
inductive Fence where
  | run (k : Kind)
  | bulkCommit
  /-- `cp.async.bulk.wait_group[.read] n`: all but the newest `n` groups are done. -/
  | bulkWait (n : Nat)
  deriving DecidableEq

/-- One operation on the channel. A lane may hold several leases per side; `i` names the `i`-th
oldest still open. `retire` closes a lease without its signal. -/
inductive Op where
  | take (s : Side)
  | close (s : Side) (i : Nat)
  | retire (s : Side) (i : Nat)
  | use (s : Side) (i : Nat) (e : Effect)
  | fence (f : Fence)
  deriving DecidableEq

inductive Stmt where
  | skip
  | op (o : Op)
  | seq (a b : Stmt)
  | loop (body : Stmt)
  | branch (a b : Stmt)

def Stmt.block : List Stmt → Stmt := List.foldr .seq .skip

/-- A role bound to one side: it owns epochs `first, first + stride, …` (`Channel.epoch_walk`;
a joining role has `(0, 1)`) and signals through `mech`. -/
structure Seat where
  role : Nat
  first : Nat := 0
  stride : Nat := 1
  mech : Mech

/-- `Channel.remote_scope`: what a cross-CTA signal publishes. -/
inductive Scope where
  | cta | clusterSmem | cluster
  deriving DecidableEq

/-- Tables are indexed by CTA rank in the cluster. -/
structure Chan where
  depth : Nat
  producers : List Seat
  consumers : List Seat
  /-- Every access the roles of a side make to a stage; the checker rejects any other. -/
  writes : List Effect
  reads : List Effect
  /-- `fullTo[r]`: ranks whose FULL word a producer in rank `r` pays. `emptyTo` likewise. -/
  fullTo : List (List Nat) := [[0]]
  emptyTo : List (List Nat) := [[0]]
  /-- `fill[r]`: ranks whose copy of the stage a TMA fill issued in rank `r` writes. -/
  fill : List (List Nat) := [[0]]
  /-- `word[r]`: the rank whose FULL word counts the bytes landing in rank `r`'s copy. -/
  word : List Nat := [0]
  /-- `pair[r]`: ranks whose copies an MMA issued in rank `r` touches. -/
  pair : List (List Nat) := [[0]]
  scope : Scope := .cta

/-- A role that takes the channel: every lane of every rank in `ranks` runs `body`. -/
structure Role where
  ranks : List Nat := [0]
  lanes : Nat
  body : Stmt

structure View where
  chan : Chan
  roles : List Role

def Chan.seats (c : Chan) : Side → List Seat
  | .producer => c.producers
  | .consumer => c.consumers

def Chan.effects (c : Chan) : Side → List Effect
  | .producer => c.writes
  | .consumer => c.reads

/-- Ranks whose word a signal of side `s` from rank `r` pays. -/
def Chan.sent (c : Chan) (s : Side) (r : Nat) : List Nat :=
  match s with
  | .producer => c.fullTo.getD r []
  | .consumer => c.emptyTo.getD r []

structure Part where
  role : Nat
  cta : Nat
  lane : Nat
  deriving DecidableEq

def View.role (V : View) (r : Nat) : Role := V.roles.getD r ⟨[], 0, .skip⟩

def View.live (V : View) (p : Part) : Prop :=
  p.cta ∈ (V.role p.role).ranks ∧ p.lane < (V.role p.role).lanes

/-- `p` takes epoch `n` of side `s`. -/
def View.owns (V : View) (s : Side) (p : Part) (n : Nat) : Prop :=
  V.live p ∧ ∃ seat ∈ V.chan.seats s, seat.role = p.role ∧ ∃ j, n = seat.first + seat.stride * j

/-! ## 2. Executions -/

inductive Act where
  | take (s : Side)
  | close (s : Side)
  | use (s : Side) (e : Effect)
  | fence (f : Fence)
  deriving DecidableEq

/-- `time` and `epoch` are ghost: the code sees only stage indices and phase bits. -/
structure Event where
  time : Nat
  who : Part
  act : Act
  epoch : Nat
  deriving DecidableEq

structure State where
  cont : Part → List Stmt
  taken : Side → Part → Nat := fun _ _ => 0
  held : Side → Part → List Nat := fun _ _ => []
  tr : List Event := []

/-- One control step of a lane; an operation is exposed, not run. -/
inductive Local : List Stmt → Option Op → List Stmt → Prop where
  | skip {k} : Local (.skip :: k) none k
  | op {o k} : Local (.op o :: k) (some o) k
  | seq {a b k} : Local (.seq a b :: k) none (a :: b :: k)
  | exit {b k} : Local (.loop b :: k) none k
  | iter {b k} : Local (.loop b :: k) none (b :: .loop b :: k)
  | left {a b k} : Local (.branch a b :: k) none (a :: k)
  | right {a b k} : Local (.branch a b :: k) none (b :: k)

/-- A side-`s` wait for epoch `n` awaits the other side's epoch `m`: a consumer the fill of the
same epoch, a producer the return one lap (`d` epochs) earlier. The first lap awaits none. -/
def Awaits (d : Nat) (s : Side) (m n : Nat) : Prop :=
  match s with
  | .consumer => m = n
  | .producer => m + d = n

/-- **The grant premise**, the one fact taken from the barrier primitive: when `p`'s wait for
epoch `n` passes, every opposite lane that owns the awaited epoch and signals `p`'s CTA has
closed it. `Cert/Compose.lean` proves it for roles coupled to their barrier words. -/
def Grant (V : View) (tr : List Event) (s : Side) (p : Part) (n : Nat) : Prop :=
  ∀ q m, Awaits V.chan.depth s m n → V.owns s.flip q m → p.cta ∈ V.chan.sent s.flip q.cta →
    ∃ x ∈ tr, x.act = .close s.flip ∧ x.who = q ∧ x.epoch = m

def upd {α} (f : Side → Part → α) (s : Side) (p : Part) (a : α) : Side → Part → α :=
  fun t q => if t = s ∧ q = p then a else f t q

def State.goto (s : State) (p : Part) (k : List Stmt) : State :=
  { s with cont := fun q => if q = p then k else s.cont q }

def State.log (s : State) (p : Part) (a : Act) (n : Nat) : State :=
  { s with tr := ⟨s.tr.length, p, a, n⟩ :: s.tr }

inductive Step (V : View) : State → State → Prop where
  | tau {s p k} : Local (s.cont p) none k → Step V s (s.goto p k)
  | take {s p k sd seat} : Local (s.cont p) (some (.take sd)) k →
      seat ∈ V.chan.seats sd → seat.role = p.role →
      Grant V s.tr sd p (seat.first + seat.stride * s.taken sd p) →
      Step V s { (s.goto p k).log p (.take sd) (seat.first + seat.stride * s.taken sd p) with
        taken := upd s.taken sd p (s.taken sd p + 1)
        held := upd s.held sd p (s.held sd p ++ [seat.first + seat.stride * s.taken sd p]) }
  | close {s p k sd i n} : Local (s.cont p) (some (.close sd i)) k → (s.held sd p)[i]? = some n →
      Step V s { (s.goto p k).log p (.close sd) n with held := upd s.held sd p ((s.held sd p).eraseIdx i) }
  | retire {s p k sd i} : Local (s.cont p) (some (.retire sd i)) k → i < (s.held sd p).length →
      Step V s { s.goto p k with held := upd s.held sd p ((s.held sd p).eraseIdx i) }
  | use {s p k sd i e n} : Local (s.cont p) (some (.use sd i e)) k → (s.held sd p)[i]? = some n →
      Step V s ((s.goto p k).log p (.use sd e) n)
  | fence {s p k f} : Local (s.cont p) (some (.fence f)) k → Step V s ((s.goto p k).log p (.fence f) 0)

open Classical in
noncomputable def View.init (V : View) : State where
  cont p := if V.live p then [(V.role p.role).body] else []

inductive Reach (V : View) : State → Prop where
  | init : Reach V V.init
  | step {s t} : Reach V s → Step V s t → Reach V t

/-! ## 3. The guarantee -/

/-- Generic-proxy SMEM accesses are the ones whose cross-CTA order needs a wide signal. -/
def Effect.generic (e : Effect) : Bool :=
  e.storage == .smem && (e.access.agent == .threads || e.access.agent == .cpAsync)
def Effect.isFill (e : Effect) : Bool := e == ⟨.smem, .tma, true⟩
def Effect.isBulkRead (e : Effect) : Bool := e == ⟨.smem, .tma, false⟩

/-- The pairs that `Policy.mmaReuse` orders: an MMA's SMEM read before a write, a fill before an MMA. -/
def mmaPair (e f : Effect) : Bool :=
  e.storage == .smem && ((e.access.agent == .umma && f.access.write) || (e.isFill && f.access.agent == .umma))

/-- Ranks whose copy of the stage an access issued in rank `r` touches: its own unless a table
says otherwise. -/
def Chan.touches (c : Chan) (e : Effect) (r : Nat) : List Nat :=
  if e.isFill then c.fill.getD r [r] else if e.access.agent = .umma then c.pair.getD r [r] else [r]

/-- A side's signal carries generic SMEM order to another CTA. `clusterSmem` publishes the
signaller's own SMEM on FULL; its EMPTY side is commit-only and rests on `mmaReuse`
(`FenceContract.md`). -/
def Chan.wide (P : Policy) (c : Chan) (s : Side) : Bool :=
  match c.scope, s with
  | .cta, _ => false
  | .cluster, _ => true
  | .clusterSmem, .producer => true
  | .clusterSmem, .consumer => P.mmaReuse && c.consumers.all (·.mech == .umma)

/-- Some seat of `role` on side `s` signals through a mechanism that satisfies `p`. -/
def Chan.signals (c : Chan) (s : Side) (role : Nat) (p : Mech → Bool) : Bool :=
  (c.seats s).any fun x => x.role == role && p x.mech

/-- A signal and the passing wait that awaited it. With `generic`, only signals that also order
generic SMEM count. Each lane of a `warps` seat closes, but one elected lane arrives for all: the
others' closes order nothing without `electedLane`, and any lane may be one of the others. -/
def Syncs (P : Policy) (V : View) (generic : Bool) (e f : Event) : Prop :=
  ∃ s : Side, e.act = .close s.flip ∧ f.act = .take s ∧ Awaits V.chan.depth s e.epoch f.epoch ∧
    f.who.cta ∈ V.chan.sent s.flip e.who.cta ∧
    (generic = true → e.who.cta = f.who.cta ∨ V.chan.wide P s.flip = true) ∧
    (V.chan.signals s.flip e.who.role (· == .warps) = true → P.electedLane = true)

/-- Bulk groups `u`'s lane closed after `u` and before `t`. The first contains `u`. -/
def groups (tr : List Event) (u : Event) (t : Nat) : Nat :=
  (tr.filter fun c => c.act = .fence .bulkCommit ∧ c.who = u.who ∧ u.time < c.time ∧ c.time < t).length

def Drained (tr : List Event) (u f : Event) : Prop :=
  f.who = u.who ∧ u.time < f.time ∧ ∃ n, f.act = .fence (.bulkWait n) ∧ n < groups tr u f.time

/-- An access made by `cp.async`, the TMA or an MMA: an effect of an instruction of its lane. -/
def Event.async (e : Event) : Bool :=
  match e.act with
  | .use _ x => x.access.agent != .threads
  | _ => false

/-- A hardware arrival, including `cp.async.mbarrier.arrive.noinc`. -/
def Chan.asyncSignal (c : Chan) (f : Event) : Bool :=
  match f.act with
  | .close s => c.signals s f.who.role (·.async)
  | _ => false

/-- Whether the order of a lane's operations orders `e` before `f` in PTX. Asynchronous effects are
"not part of the program order" (§8.9.1.1). One is followed only by its completion: the signal of
its own lease, or a bulk wait for its group. An asynchronous signal precedes nothing in its lane. It is preceded by
those effects and, with `asyncRelay`, by its lane's earlier synchronous steps. -/
def Follows (P : Policy) (V : View) (tr : List Event) (e f : Event) : Prop :=
  (e.async = false ∧ V.chan.asyncSignal e = false ∧ (P.asyncRelay = true ∨ V.chan.asyncSignal f = false)) ∨
  (e.async = true ∧ V.chan.asyncSignal f = true ∧ f.epoch = e.epoch ∧ ∃ s x, e.act = .use s x ∧ f.act = .close s) ∨
  ((∃ s x, e.act = .use s x ∧ x.isBulkRead = true) ∧ Drained tr e f)

/-- Happens-before through this channel alone. No path passes through an asynchronous effect: §8.9.1.1
orders the effect after its issuer's earlier instructions, and its completion after the effect, but the
completion "does not transitively establish ordering with respect to prior instructions from the
issuing thread". `asyncRelay` assumes that order for the signal alone: a wait that observes an asynchronous
signal is then also after what its lane did before signalling. -/
inductive HB (P : Policy) (V : View) (generic : Bool) (tr : List Event) : Event → Event → Prop where
  | po {e f} : e ∈ tr → f ∈ tr → e.who = f.who → e.time < f.time → Follows P V tr e f →
      HB P V generic tr e f
  | sync {e f} : e ∈ tr → f ∈ tr → Syncs P V generic e f → HB P V generic tr e f
  | trans {e f g} : HB P V generic tr e f → f.async = false → HB P V generic tr f g →
      HB P V generic tr e g

/-- `f` completes `u` for the rule `k`, in `u`'s own lane. With `waitSt`, a `tcgen05.ld` also completes
at a `wait::st` that follows a later `tcgen05.st` of the lane: same-lane `ld → st` is pipelined. -/
def Fenced (P : Policy) (tr : List Event) (k : Kind) (u f : Event) : Prop :=
  f.who = u.who ∧ (
    (f.act = .fence (.run k) ∧ u.time < f.time) ∨
    (P.waitSt = true ∧ k = .tmemLoad ∧ f.act = .fence (.run .tmemStore) ∧ ∃ w ∈ tr, w.who = u.who ∧
      (∃ s, w.act = .use s ⟨.tmem, .threads, true⟩) ∧ u.time < w.time ∧ w.time < f.time))

/-- Which accesses a signal of mechanism `m` can publish: MMAs complete only through
`tcgen05.commit`, which says nothing about the other lanes' loads and stores. TMA fills reach only
SMEM and complete through the transaction count. PTX ISA 9.5 §§8.9.1.1, 9.7.15.16.18–19:
`cp.async.mbarrier.arrive.noinc` publishes only the issuing lane's prior non-bulk copies. -/
def publishes (m : Mech) (e : Effect) : Bool :=
  match e.access.agent with
  | .threads => m == .threads || m == .warps
  | .umma => m == .umma
  | .cpAsync => m == .cpasync && e.storage == .smem && e.access.write
  | .tma => e.storage == .smem && if e.access.write then m == .tma else m == .threads || m == .warps

/-- `u` is complete, and ordered before `v`, on rank `r`'s copy of the stage. -/
structure Protects (P : Policy) (V : View) (tr : List Event) (r : Nat) (su : Side) (eu ev : Effect) (u v : Event) :
    Prop where
  ordered : HB P V (eu.generic || ev.generic) tr u v
  published : ∀ seat ∈ V.chan.seats su, seat.role = u.who.role → publishes seat.mech eu = true
  /-- A fence completes what its lane did before it, and no asynchronous effect is part of that. -/
  fenced : ∀ k, pairRequires eu.storage k eu.access ev.access = true → u.async = false ∧
    ∃ f ∈ tr, Fenced P tr k u f ∧ HB P V (eu.generic || ev.generic) tr f v
  drained : eu.isBulkRead = true → ∃ f ∈ tr, Drained tr u f ∧ HB P V (eu.generic || ev.generic) tr f v
  /-- A fill is complete only on the word counting the bytes of the copy `v` touches. -/
  landed : eu.isFill = true → ∃ t ∈ tr, t.act = .take .consumer ∧ t.epoch = u.epoch ∧
    V.chan.word[r]? = some t.who.cta ∧ HB P V (eu.generic || ev.generic) tr t v
  /-- PTX has no rule that orders the MMA side of these pairs. -/
  mma : mmaPair eu ev = true → P.mmaReuse = true

def Clash (e f : Effect) : Prop := e.storage = f.storage ∧ (e.access.write = true ∨ f.access.write = true)

/-- Two accesses to the same slot of rank `r`'s copy, in different epochs or on opposite sides.
Accesses of one side in one epoch are excluded, whoever makes them: joined roles, the lanes of a
role, or one lane that needs a fence between its own two accesses. -/
def Conflict (V : View) (r : Nat) (su sv : Side) (eu ev : Effect) (u v : Event) : Prop :=
  u.act = .use su eu ∧ v.act = .use sv ev ∧ Clash eu ev ∧
  u.epoch % V.chan.depth = v.epoch % V.chan.depth ∧ ¬(su = sv ∧ u.epoch = v.epoch) ∧
  r ∈ V.chan.touches eu u.who.cta ∧ r ∈ V.chan.touches ev v.who.cta

def RaceFree (P : Policy) (V : View) : Prop := ∀ s, Reach V s → ∀ u ∈ s.tr, ∀ v ∈ s.tr, ∀ r su sv eu ev,
  Conflict V r su sv eu ev u v → Protects P V s.tr r su eu ev u v ∨ Protects P V s.tr r sv ev eu v u

/-- Every access and return names a lease its lane holds. Without this, `RaceFree` could hold
because an execution got stuck. Only a wait may block. -/
def Leased (V : View) : Prop := ∀ s, Reach V s → ∀ p o k, Local (s.cont p) (some o) k →
  match o with
  | .close sd i | .retire sd i | .use sd i _ => i < (s.held sd p).length
  | .take _ | .fence _ => True

structure Certified (P : Policy) (V : View) : Prop where
  raceFree : RaceFree P V
  leased : Leased V

/-- **The contract**: under each policy, `check` is sound for every channel of every kernel. -/
def CertContract (check : Policy → View → Bool) : Prop := ∀ P V, check P V = true → Certified P V

end Warpdrive.Cert
