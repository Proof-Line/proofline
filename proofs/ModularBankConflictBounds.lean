import Std

namespace ModularBankConflictBounds

set_option autoImplicit false
set_option maxHeartbeats 4000000

/-!
# Shared-Memory Modular Bank-Conflict Injectivity Bounds

Self-contained Lean 4.37.1 (`import Std` ONLY, zero Mathlib, zero `sorry`, zero custom axioms,
zero `native_decide`, zero `unsafe`) formalization of affine shared-memory bank conflicts:

1. `coprime_stride_bank_conflict_free`: if `Nat.gcd s B = 1`, distinct lanes `l₁ < l₂ < B`
   satisfy `(l₁ * s) % B ≠ (l₂ * s) % B` (1-way conflict-free access).
2. `composite_stride_collides`: if `d = Nat.gcd s B > 1`, lanes `0` and `B / d` collide on bank `0`.
3. `rtx5090_32bank_stride_witness`: concrete 32-bank witness (`stride = 33` vs `stride = 32`).
-/

theorem dvd_of_coprime_mul {s B d : Nat} (hcop : Nat.gcd s B = 1) (hdvd : B ∣ d * s) : B ∣ d := by
  have hcop' : Nat.Coprime B s := by
    rw [Nat.Coprime, Nat.gcd_comm]
    exact hcop
  exact hcop'.dvd_of_dvd_mul_right hdvd

theorem coprime_stride_bank_conflict_free {s B l₁ l₂ : Nat}
    (hcop : Nat.gcd s B = 1) (_hl₁ : l₁ < B) (hl₂ : l₂ < B) (hlt : l₁ < l₂) :
    (l₁ * s) % B ≠ (l₂ * s) % B := by
  intro heq
  have hdiff_mod : ((l₂ - l₁) * s) % B = 0 := by
    have hsub : l₂ * s = l₁ * s + (l₂ - l₁) * s := by
      rw [← Nat.add_mul]
      have : l₁ + (l₂ - l₁) = l₂ := by omega
      rw [this]
    have h1 := Nat.div_add_mod (l₁ * s) B
    have h2 := Nat.div_add_mod (l₂ * s) B
    have hmul : (l₂ - l₁) * s = B * ((l₂ * s) / B - (l₁ * s) / B) := by
      rw [Nat.mul_sub_left_distrib]
      omega
    rw [hmul]
    exact Nat.mul_mod_right B _
  have hdvd_prod : B ∣ (l₂ - l₁) * s := Nat.dvd_of_mod_eq_zero hdiff_mod
  have hdvd_diff : B ∣ (l₂ - l₁) := dvd_of_coprime_mul hcop hdvd_prod
  have hpos_diff : 0 < l₂ - l₁ := by omega
  have hle : B ≤ l₂ - l₁ := Nat.le_of_dvd hpos_diff hdvd_diff
  omega

theorem composite_stride_collides {s B : Nat} (hB : 0 < B) (hd : 1 < Nat.gcd s B) :
    let d := Nat.gcd s B
    0 < B / d ∧ B / d < B ∧ (0 * s) % B = ((B / d) * s) % B := by
  intro d
  have hd_pos : 0 < d := by omega
  have hd_dvd_B : d ∣ B := Nat.gcd_dvd_right s B
  have hd_dvd_s : d ∣ s := Nat.gcd_dvd_left s B
  rcases hd_dvd_B with ⟨q, hq⟩
  rcases hd_dvd_s with ⟨r, hr⟩
  have hq_eq : B / d = q := by
    rw [hq, Nat.mul_div_cancel_left q hd_pos]
  have hq_pos : 0 < q := by
    cases q with
    | zero => simp at hq; omega
    | succ _ => omega
  have hq_lt : q < B := by
    have : q * 2 ≤ q * d := Nat.mul_le_mul_left q hd
    rw [hq, Nat.mul_comm] at *
    omega
  refine ⟨by omega, by omega, ?_⟩
  rw [hq_eq, Nat.zero_mul, Nat.zero_mod, hr]
  have heq : q * (d * r) = B * r := by
    rw [hq]
    calc
      q * (d * r) = (q * d) * r := (Nat.mul_assoc q d r).symm
      _ = (d * q) * r := by rw [Nat.mul_comm q d]
  rw [heq, Nat.mul_mod_right]

theorem rtx5090_32bank_stride_witness :
    (∀ l₁ l₂, l₁ < 32 → l₂ < 32 → l₁ < l₂ → (l₁ * 33) % 32 ≠ (l₂ * 33) % 32) ∧
    (0 * 32) % 32 = (1 * 32) % 32 := by
  refine ⟨?_, by decide⟩
  intro l₁ l₂ h1 h2 hlt
  exact coprime_stride_bank_conflict_free (s := 33) (B := 32) (by decide) h1 h2 hlt

#print axioms coprime_stride_bank_conflict_free
#print axioms composite_stride_collides
#print axioms rtx5090_32bank_stride_witness

end ModularBankConflictBounds
