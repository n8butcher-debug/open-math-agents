import OMAReductions.R_mse_5094186_R1

-- Source: https://math.stackexchange.com/questions/5094186 (Adam Rubinson)
open OMA.S_mse_5094186

-- The first prime after F + 1 skips all F + d for 2 ≤ d ≤ B + 2.
lemma gapsAbove (B : ℕ) : ∃ n, B < primeGap n := by
  let F := Nat.factorial (B + 2)
  have hF : 0 < F := Nat.factorial_pos _
  let S := {i : ℕ | F + 1 < Nat.nth Nat.Prime i}
  have hs : S.Nonempty := ⟨F, Nat.add_two_le_nth_prime F⟩
  have ht : F + 1 < Nat.nth Nat.Prime (sInf S) := Nat.sInf_mem hs
  have hpos : 0 < sInf S := by
    by_contra! h
    rw [show sInf S = 0 by omega, Nat.nth_prime_zero_eq_two] at ht
    omega
  obtain ⟨n, hn⟩ : ∃ n, sInf S = n + 1 := ⟨sInf S - 1, by omega⟩
  rw [hn] at ht
  have hprev : Nat.nth Nat.Prime n ≤ F + 1 := by
    by_contra! h
    have hle : sInf S ≤ n := Nat.sInf_le (show n ∈ S from h)
    omega
  refine ⟨n, ?_⟩
  unfold primeGap
  by_contra! hsmall
  let q := Nat.nth Nat.Prime (n + 1)
  let d := q - F
  have hd : 2 ≤ d := by unfold d q; omega
  have hbound : d ≤ B + 2 := by unfold d q; omega
  have hdF : d ∣ F := Nat.dvd_factorial (by omega) hbound
  have hdq : d ∣ q := by
    have hsum : F + d = q := by unfold d q; omega
    have hsumdiv : d ∣ F + d := dvd_add hdF (dvd_refl d)
    rw [hsum] at hsumdiv
    exact hsumdiv
  have hprime : q.Prime := Nat.prime_nth_prime _
  have heq := (hprime.eq_one_or_self_of_dvd d hdq).resolve_left (by omega)
  unfold d q at heq
  omega

theorem OMA.solution : OMA.R_mse_5094186_R1.H2 := by
  intro hf
  obtain ⟨B, hB⟩ := (hf.image primeGap).bddAbove
  let T := {n : ℕ | B < primeGap n}
  have ht : T.Nonempty := gapsAbove B
  have hgap : B < primeGap (sInf T) := Nat.sInf_mem ht
  have hr : IsRecord (sInf T) := by
    intro m hm
    have hm' : primeGap m ≤ B := by
      by_contra! h
      exact (not_le_of_gt hm) (Nat.sInf_le (show m ∈ T from h))
    exact hm'.trans_lt hgap
  exact (not_le_of_gt hgap) (hB ⟨sInf T, hr, rfl⟩)
