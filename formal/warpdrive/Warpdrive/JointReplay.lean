import Warpdrive.JointGemm

/-! Executable controls for JointGemm's declared 3-stage/129-ticket AB ring.
The 128 CUDA participants and single MMA completion are distinct. The model
need not run their row sums or matmul: only fill, ownership and reuse matter. -/
namespace Warpdrive.JointGemm.Replay
open JointGemm (Member Stage binding)

abbrev Command := JoinRing.Command Member 3
abbrev Logical := JoinRing.State Member 3
abbrev File := Stage → Nat

private instance (p : File) (s : Logical) (c : Command) : Decidable (CountRing.enabled p s c) := by
  obtain ⟨j,a⟩ := c; cases a <;> simp only [CountRing.enabled,JoinCounter.enabled,Fanout.enabled] <;> infer_instance

private def exec (p : File) (s : Logical) : List Command → Option (File × Logical)
  | [] => some (p,s)
  | c :: cmds => if CountRing.enabled p s c then exec (CountRing.tick binding.members.length p c) (JoinRing.advance s c) cmds else none

private theorem sound {p s cmds q t} (ok : exec p s cmds = some (q,t)) :
    ∃ es, CountRing.Run binding p s es q t := by
  induction cmds generalizing p s with
  | nil => obtain ⟨rfl,rfl⟩ := Prod.mk.inj (Option.some.inj ok); exact ⟨[],.stop _ _⟩
  | cons c cmds ih =>
    unfold exec at ok; split at ok
    · rename_i allow; obtain ⟨es,tail⟩ := ih ok; exact ⟨_,.step allow tail⟩
    · contradiction

private def fill (j : Stage) : List Command := [⟨j,.take⟩,⟨j,.issue⟩,⟨j,.write⟩,⟨j,.publish⟩]
private def last : Member := some 127

/-- Fill all three slots; the last lane takes slot zero first and delays its
read. The MMA and every other lane return zero. The MMA advances to slot
one, so the two endpoints are provably at different ring cursors. -/
private def beforeSlow := fill 0 ++ fill 1 ++ fill 2 ++ [⟨0,.acquire last⟩] ++
  (binding.members.filter (· != last)).flatMap (fun r =>
    [JoinRing.Command.mk 0 (.acquire r),⟨0,.read r⟩,⟨0,.give r⟩]) ++ [⟨1,.acquire none⟩]

private def good := beforeSlow ++ [⟨0,.read last⟩,⟨0,.give last⟩,⟨0,.release⟩] ++ fill 0
private def bad := beforeSlow ++ [⟨0,.release⟩] ++ fill 0 ++ [⟨0,.read last⟩]

/-- Full program counters and numeric guard, not an assertion about a hardware
interleaving. At the earlier cut the withheld ticket is exactly the one that
prevents release. With count 128 the very same delayed load can follow a refill. -/
def controls : Bool := Id.run do
  let some (p,s) := exec (fun _ => 129) JoinRing.initial beforeSlow | return false
  let some (q,t) := exec (fun _ => 129) JoinRing.initial good | return false
  let some (_,wrong) := exec (fun _ => 128) JoinRing.initial bad | return false
  return p 0 == 1 && p 1 == 129 && p 2 == 129 && (s.reader none).tile == 2 && (s.reader last).tile == 1 &&
    (exec (fun _ => 129) JoinRing.initial bad).isNone && t.producer.tile == 4 &&
    (t.slots 0).written == 2 && q 0 == 129 && (wrong.slots 0).written == 2 && (wrong.slots 0).returned last == 0

#guard controls

end Warpdrive.JointGemm.Replay
