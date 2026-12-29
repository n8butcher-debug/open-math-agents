import OMAReductions.R_mo_106394_R1

-- Source: https://mathoverflow.net/questions/106394
lemma nextPrimeOfPrimorial (m k : ℕ)
    (h : m + primorial k = sInf {q : ℕ | q.Prime ∧ primorial k + 1 < q}) :
    (m + primorial k).Prime ∧ primorial k + 1 < m + primorial k := by
  have hne : {q : ℕ | q.Prime ∧ primorial k + 1 < q}.Nonempty := by
    obtain ⟨q, hq, hp⟩ := Nat.exists_infinite_primes (primorial k + 2)
    exact ⟨q, hp, by omega⟩
  rw [h]
  exact Nat.sInf_mem hne

theorem OMA.solution : OMA.R_mo_106394_R1.H2 := by
  intro m hm k h
  by_contra! hk
  have hp := Nat.minFac_prime (show m ≠ 1 by omega)
  have hdiv := dvd_add (Nat.minFac_dvd m) (hp.dvd_primorial_iff.mpr hk)
  have hq := (nextPrimeOfPrimorial m k h).1
  have heq := (hq.eq_one_or_self_of_dvd _ hdiv).resolve_left hp.ne_one
  have hle := Nat.minFac_le (show 0 < m by omega)
  have hpos := primorial_pos k
  omega
