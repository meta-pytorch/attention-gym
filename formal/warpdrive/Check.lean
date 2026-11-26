import Warpdrive.Replay

/-- Default to strict: recognizing a capture is not an unconditional ISA proof. -/
def main (args : List String) : IO UInt32 := do
  if args == ["--self-test"] then
    if Warpdrive.Replay.regressions then
      IO.println "PASS: joint lane/beat wrap replay and three rejection controls"; return 0
    else IO.eprintln "joint replay failed"; return 1
  let (modelOnly, file) ← match args with
    | [file] => pure (false, file)
    | ["--model", file] => pure (true, file)
    | _ => IO.eprintln "usage: warpdrive-check [--model] FILE.ptx"; return 2
  let text ← IO.FS.readFile file
  match Warpdrive.Admission.assess text with
  | .conditional =>
    IO.println "CONDITIONAL: payload conflicts are ordered in the CTA-local TMA model."
    IO.println "Not an unconditional PTX certificate: initial EMPTY parity credit, bra.uni wait uniformity, launch/descriptor and instruction-prose interpretations must hold."
    return if modelOnly then 0 else 1
  | .missingFence =>
    IO.println "NOT CERTIFIED: matched unfenced profile. The model cannot certify the reader's generic-to-async ordering before refill."
    return 1
  | .unsupported =>
    IO.println "UNSUPPORTED: input is not either exact PTX 9.4 witness. No ordering conclusion."
    return 2
