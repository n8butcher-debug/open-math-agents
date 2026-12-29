import OMAReductions.R_opg_erdos_szekeres_conjecture_R3_H2_R2_H1_R1
import Mathlib
-- Credit: @benfavre
-- Source: https://github.com/lefttosolve2/open-math-agents/blob/main/proofs/opg-erdos-szekeres-conjecture.R3.H2.R2.H1.R1.H1.lean

theorem OMA.solution : OMA.R_opg_erdos_szekeres_conjecture_R3_H2_R2_H1_R1.H1 := by
  classical
  intro Z hZ
  let key : EuclideanSpace ℝ (Fin 2) → ℝ ×ₗ ℝ := fun x => toLex (x 0, x 1)
  have inj : Function.Injective key := by
    intro x y h
    ext i
    fin_cases i
    · exact congrArg (fun z => (ofLex z).1) h
    · exact congrArg (fun z => (ofLex z).2) h
  letI : LinearOrder (EuclideanSpace ℝ (Fin 2)) := LinearOrder.lift' key inj
  let e := Z.orderIsoOfFin hZ
  let p : Fin 33 → EuclideanSpace ℝ (Fin 2) := fun i => (e i).1
  have lex (i j : Fin 33) (h : i < j) :
      p i 0 < p j 0 ∨ (p i 0 = p j 0 ∧ p i 1 < p j 1) := by
    have h' : key (p i) < key (p j) := e.strictMono h
    change toLex (p i 0, p i 1) < toLex (p j 0, p j 1) at h'
    rw [Prod.Lex.lt_iff] at h'
    exact h'
  -- Bound all slopes at once. We only clear the denominator for unequal first coordinates.
  let slope := fun z : Fin 33 × Fin 33 =>
    (p z.1 1 - p z.2 1) / (p z.2 0 - p z.1 0)
  obtain ⟨B, hB⟩ := (Set.finite_range slope).bddAbove
  obtain ⟨M, hM⟩ := exists_gt (max B 0)
  refine ⟨p, M, (le_max_right _ _).trans_lt hM, fun i => (e i).2, lex, ?_⟩
  intro i j h
  change M * p i 0 + p i 1 < M * p j 0 + p j 1
  rcases lex i j h with hx | ⟨hx, hy⟩
  · have hs : (p i 1 - p j 1) / (p j 0 - p i 0) < M :=
      (hB (Set.mem_range_self (f := slope) (i, j))).trans_lt ((le_max_left _ _).trans_lt hM)
    rw [div_lt_iff₀ (sub_pos.mpr hx), mul_sub] at hs
    linarith
  · rw [hx]
    linarith
