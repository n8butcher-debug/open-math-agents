import OMAReductions.R_mse_5094186_R1

-- Source: https://math.stackexchange.com/questions/5094186
-- Applying the proposed linear rule twice forces this particular jump to equal two.
theorem OMA.solution : OMA.R_mse_5094186_R1.H1 := by
  rintro unbounded ⟨N, step⟩
  obtain ⟨n, hn, jump⟩ := unbounded 2 N
  obtain ⟨k, rfl⟩ := Nat.exists_eq_add_of_le hn
  rw [Nat.add_assoc, step (k + 1), step k] at jump
  omega
