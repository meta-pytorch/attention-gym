import Warpdrive.FencePolicy

/-! Default SMEM proxy obligations, PTX ISA 9.5. This is a selector contract, not a
proof about executions. Each edge stands for a conflicting access pair to one cell,
with a matched signal/wait, completed async operations and the accessing lane's own
fence site before its signal. See `FenceContract.md` for the boundary. -/
namespace Warpdrive.Fence
open FencePolicy

/-- Channel.__post_init__: scope requested for paired channels. -/
inductive Scope where
  | cta | cluster | cluster_smem
  deriving DecidableEq

def commitOnly (c : Channel) : Bool := c.consumers.all (· == .umma)

def remoteScope (c : Channel) (multicast : Bool) : Scope :=
  let mmaOnly := (c.producer == .threads || c.producer == .warps) &&
    !c.consumers.isEmpty && commitOnly c
  if !(derived c).1.isEmpty then (if mmaOnly then .cluster_smem else .cluster)
  else if multicast && !(derived c).2.isEmpty then .cluster else .cta

/-- compat.mbarrier_arrive and mbarrier_try_wait. The two flags on the relaxed
cluster pair are the restricted release *before* arrive and acquire *after* try_wait,
not the lane-local proxy fences. -/
inductive Full where
  | cta | cluster | relaxedCluster (restrictedRelease restrictedAcquire : Bool)
  deriving DecidableEq

def Scope.full : Scope → Full
  | .cta => .cta
  | .cluster => .cluster
  | .cluster_smem => .relaxedCluster true true

/-- _End._wait_scope: only FULL publishes SMEM on a restricted channel. -/
def Scope.empty : Scope → Scope
  | .cluster_smem => .cta
  | other => other

/-- Channel.fences at both signal sites, plus the paired FULL and EMPTY plans.
CTA-local channels ignore the remote plan. -/
structure Plan where
  commit : Bool
  release : Bool
  full : Full
  empty : Scope
  deriving DecidableEq

def select (c : Channel) (m : Mech) (multicast : Bool) : Plan :=
  let scope := remoteScope c multicast
  ⟨c.emits .producer c.producer, c.emits .consumer m, scope.full, scope.empty⟩

def generic (m : Mech) : Prop := m = .threads ∨ m = .warps

def fill : Access := ⟨.tma, true⟩
def mma : Access := ⟨.umma, false⟩

/-- `ordered earlier later laneFence sufficientScope` abstracts the proxy step only.
The laws do not mention channels, sides or selection. X1a/b are interpretations of
instruction prose, not consequences of §8.9.5. -/
structure ProxyLaws where
  ordered : Access → Access → Bool → Bool → Prop
  /-- X1a: §§8.6, 9.7.15.4, 9.7.18.6.5. The generic lane fences before handoff. -/
  explicitProxy : ∀ a b, a.agent = .threads → (b.agent = .tma ∨ b.agent = .umma) → ordered a b true true
  /-- X1b: §9.7.10.28.2. Observing this copy's completion publishes its result. -/
  bulkCompletion : ∀ f, ordered fill rd f true
  /-- Extra hardware assumption, NOT stated in §9.7.18.6.5: observing the MMA's
  commit orders its SMEM read before the subsequent generic overwrite. -/
  mmaReuse : ∀ f, ordered mma wr f true

/-- PTX §§8.8, 9.7.15.4: restricted fences cover only the signaller's own SMEM.
GMEM, peer writes and channels with generic readers need the unrestricted form. -/
def Full.sufficient (full : Full) (remote localSmemOnly : Bool) : Bool :=
  !remote || match full with
    | .cta => false
    | .cluster => true
    | .relaxedCluster rel acq => localSmemOnly && rel && acq

/-- §9.7.18.12.1: a commit-only EMPTY observes completion on each target's own
barrier. Only mmaReuse gives this observation its proxy-order interpretation. -/
def emptySufficient (p : Plan) (remote onlyCommits : Bool) : Bool :=
  !remote || p.empty == .cluster || (onlyCommits && p.empty == .cta)

/-- Independent obligation table. Only the signalling side can supply its fence.
An external signal and custom accesses are the caller's responsibility. -/
structure Covers (l : ProxyLaws) (c : Channel) (m : Mech) (pair multicast : Bool) (p : Plan) : Prop where
  publish : c.smem = true → generic c.producer → m = .umma → c.external ≠ some .producer →
    l.ordered wr mma p.commit (p.full.sufficient pair (commitOnly c))
  reuse : c.smem = true → generic c.producer → m = .umma → c.external = none →
    l.ordered mma wr p.release (emptySufficient p pair (commitOnly c))
  observe : c.producer = .tma → generic m → c.external = none →
    l.ordered fill rd p.commit (p.full.sufficient multicast false)
  refill : c.producer = .tma → generic m → c.external ≠ some .consumer →
    l.ordered rd fill p.release (emptySufficient p multicast false)

/-- All accepted declarations project into this domain. The theorem also permits
repeated consumer mechanisms and placements the binder rejects. -/
def FenceContract : Prop :=
  ∀ (l : ProxyLaws) (c : Channel) (m : Mech) (pair multicast : Bool),
    m ∈ c.consumers →
    Covers l c m pair multicast (select c m multicast)

end Warpdrive.Fence
