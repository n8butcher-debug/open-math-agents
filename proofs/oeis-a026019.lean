import OMAStatements.S_oeis_a026019
import Mathlib.Tactic

-- Source: R. J. Mathar's recurrence at https://oeis.org/A026019.
-- Simplifies the factorial argument in the previous proof.
open OMA.S_oeis_a026019 Nat in
theorem OMA.solution : type_of% @OMA.S_oeis_a026019.main := by
  have f (n : ℕ) : a n = ((3*n)! : ℚ) / (n ! * (2*n)!) *
      (1 - n*(n-1)*(n-2) / ((2*n+1)*(2*n+2)*(2*n+3))) := by
    unfold a
    split_ifs with h
    · obtain ⟨k, rfl⟩ : ∃ k, n = k + 3 := ⟨n - 3, by omega⟩
      rw [cast_choose ℚ (by omega : k+3 ≤ 3*(k+3)),
        cast_choose ℚ (by omega : k+3-3 ≤ 3*(k+3)),
        show 3*(k+3)-(k+3) = 2*(k+3) by omega,
        show 3*(k+3)-(k+3-3) = 2*k+9 by omega,
        Nat.add_sub_cancel, show 2*(k+3) = 2*k+6 by omega]
      push_cast [factorial_succ]
      field_simp
      ring
    · interval_cases n <;> norm_num [Nat.choose, Nat.factorial]
  intro n hn
  obtain ⟨m, rfl⟩ : ∃ m, n = m + 2 := ⟨n - 2, by omega⟩
  rw [show m+2-1 = m+1 by omega, Nat.add_sub_cancel, f, f, f]
  simp only [mul_add]
  push_cast [factorial_succ]
  field_simp
  ring
