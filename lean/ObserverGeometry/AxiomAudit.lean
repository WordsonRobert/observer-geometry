import ObserverGeometry

/-!
# Axiom audit

Checks every declaration of the `ObserverGeometry` modules and fails if any of them depends
on an axiom other than `propext`, `Classical.choice` and `Quot.sound`. In particular it fails
on `sorryAx` (an unfinished proof) and on any axiom introduced by this project.

Run from this directory after `lake build`:

    lake env lean AxiomAudit.lean
-/

open Lean Elab Command

run_cmd do
  let env ← getEnv
  let allowed : List Name := [``propext, ``Classical.choice, ``Quot.sound]
  let mut checked : Nat := 0
  let mut bad : Array String := #[]
  for (n, _) in env.constants.map₁.toList do
    let some idx := env.getModuleIdxFor? n | continue
    let mod := env.header.moduleNames[idx.toNat]!
    unless (`ObserverGeometry).isPrefixOf mod do continue
    if n.isInternal then continue
    let axs ← collectAxioms n
    checked := checked + 1
    for a in axs do
      unless allowed.contains a do
        bad := bad.push s!"{n}: {a}"
  if bad.isEmpty then
    logInfo m!"axiom audit passed: {checked} declarations; axioms used are among propext, Classical.choice, Quot.sound"
  else
    throwError m!"axiom audit failed:\n{String.intercalate "\n" bad.toList}"
