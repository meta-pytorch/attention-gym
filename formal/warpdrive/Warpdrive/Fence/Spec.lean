import Warpdrive.FencePolicy

/-! Default SMEM proxy obligations, PTX ISA 9.5. This is a selector contract, not a
proof about executions. Each edge stands for a conflicting access pair to one cell,
with a matched signal/wait, completed async operations and the accessing lane's own
fence site before its signal. See `FenceContract.md` for the boundary. -/
namespace Warpdrive.Fence
open FencePolicy

/-- `Channel.__post_init__`: the default for remote arrivals and waits. Local operations
need no scope upgrade. `multicast` represents nonempty `Tma.multicast`. -/
def clusterDefault (c : Channel) (multicast : Bool) : Bool :=
  !(derived c).1.isEmpty || (multicast && !(derived c).2.isEmpty)

/-- Channel.fences at the two actual signal sites of one producer/consumer pair. -/
structure Plan where
  commit : Bool
  release : Bool
  cluster : Bool
  deriving DecidableEq

def select (c : Channel) (m : Mech) (multicast : Bool) : Plan :=
  ⟨c.emits .producer c.producer, c.emits .consumer m, clusterDefault c multicast⟩

def generic (m : Mech) : Prop := m = .threads ∨ m = .warps

def fill : Access := ⟨.tma, true⟩
def mma : Access := ⟨.umma, false⟩

/-- `ordered earlier later laneFence sufficientScope` abstracts the proxy step only.
The laws do not mention channels, sides or selection. X1a/b are interpretations of
instruction prose, not consequences of §8.9.5. -/
structure ProxyLaws where
  ordered : Access → Access → Bool → Bool → Prop
  /-- X1a: §§8.6, 9.7.15.4, 9.7.18.6.5. The generic lane fences before handoff. -/
  explicitProxy : ∀ a b, a.agent = .threads → b.agent ≠ .threads → ordered a b true true
  /-- X1b: §9.7.10.28.2. Observing this copy's completion publishes its result. -/
  bulkCompletion : ∀ f, ordered fill rd f true
  /-- Extra hardware assumption, NOT stated in §9.7.18.6.5: observing the MMA's
  commit orders its SMEM read before the subsequent generic overwrite. -/
  mmaReuse : ∀ f, ordered mma wr f true

/-- PTX §9.7.15.16.19 example 4: a remote handoff needs cluster release/acquire.
`pair` means a peer supplies an MMA operand. Only multicast TMA writes peer SMEM;
explicit peer addressing outside a channel's bound storage is not inferred. -/
def sufficient (p : Plan) (remote : Bool) : Bool := !remote || p.cluster

/-- Independent obligation table. Only the signalling side can supply its fence.
An external signal and custom accesses are the caller's responsibility. -/
structure Covers (l : ProxyLaws) (c : Channel) (m : Mech) (pair multicast : Bool) (p : Plan) : Prop where
  publish : c.smem = true → generic c.producer → m = .umma → c.external ≠ some .producer →
    l.ordered wr mma p.commit (sufficient p pair)
  reuse : c.smem = true → generic c.producer → m = .umma → c.external = none →
    l.ordered mma wr p.release (sufficient p pair)
  observe : c.producer = .tma → generic m → c.external = none →
    l.ordered fill rd p.commit (sufficient p multicast)
  refill : c.producer = .tma → generic m → c.external ≠ some .consumer →
    l.ordered rd fill p.release (sufficient p multicast)

/-- All accepted declarations project into this domain. The theorem also permits
repeated consumer mechanisms and placements the binder rejects. -/
def FenceContract : Prop :=
  ∀ (l : ProxyLaws) (c : Channel) (m : Mech) (pair multicast : Bool),
    .tma ∉ c.consumers → m ∈ c.consumers →
    Covers l c m pair multicast (select c m multicast)

end Warpdrive.Fence
