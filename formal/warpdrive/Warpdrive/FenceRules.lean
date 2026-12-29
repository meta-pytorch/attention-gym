/-! The rule table of `attn_gym/warpdrive/fences.py`, apart from the theorems about it
(`FencePolicy`) so that a certificate can import it without the PTX model. -/
namespace Warpdrive.FencePolicy

/-- `cpAsync` is a distinct issuer, not an async proxy: its copies write through the generic one, and
only the noinc arrival can publish them. -/
inductive Agent where
  | threads | tma | umma | cpAsync
  deriving DecidableEq

structure Access where
  agent : Agent
  write : Bool
  deriving DecidableEq

inductive Storage where
  | smem | tmem
  deriving DecidableEq

/-- `FENCE_KINDS`, in order. -/
inductive Kind where
  | tmemStore | tmemLoad | smemAsync
  deriving DecidableEq

structure Rule where
  storage : Storage
  mine : List Access
  theirs : List Access
  kind : Kind

def rd : Access := ⟨.threads, false⟩
def wr : Access := ⟨.threads, true⟩

/-- `RULES`, in source order. -/
def rules : List Rule := [
  ⟨.smem, [wr], [⟨.umma, false⟩, ⟨.tma, false⟩], .smemAsync⟩,
  ⟨.smem, [rd, wr], [⟨.tma, true⟩], .smemAsync⟩,
  ⟨.tmem, [wr], [rd, wr, ⟨.umma, false⟩, ⟨.umma, true⟩], .tmemStore⟩,
  ⟨.tmem, [rd], [wr, ⟨.umma, true⟩], .tmemLoad⟩]

/-- What `RULES` need not say, since `Channel` rejects such pairs: a copy is a generic write to the async proxy too. A
fence in its lane does not wait for it to land, so nothing meets this rule (`Cert.Protects`, `Tier2.Orders`). -/
def copyRule : Rule := ⟨.smem, [⟨.cpAsync, true⟩], [⟨.umma, false⟩, ⟨.tma, false⟩, ⟨.tma, true⟩], .smemAsync⟩

/-- Some rule of `matching_rules(storage, mine, theirs)`, or `copyRule`, asks for `kind`. -/
def pairRequires (s : Storage) (k : Kind) (m t : Access) : Bool :=
  (copyRule :: rules).any fun r => r.storage == s && r.mine.contains m && r.theirs.contains t && r.kind == k

/-- `required`: the kinds some pair asks for, in `FENCE_KINDS` order. -/
def required (s : Storage) (mine theirs : List Access) : List Kind :=
  [Kind.tmemStore, .tmemLoad, .smemAsync].filter fun k =>
    mine.any fun m => theirs.any fun t => pairRequires s k m t

inductive Mech where
  | threads | warps | tma | umma | cpasync
  deriving DecidableEq

inductive Side where
  | producer | consumer
  deriving DecidableEq

end Warpdrive.FencePolicy
