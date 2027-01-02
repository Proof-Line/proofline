import Std

namespace SparseAdjointAndLocality

set_option autoImplicit false
set_option maxHeartbeats 4000000

/-!
# Sparse Pullback-Pushforward Adjointness, Support Locality, & Write-Fiber Contention

Self-contained Lean 4.37.1 (`import Std` ONLY, zero Mathlib, zero `sorry`, zero custom axioms,
zero `native_decide`, zero `unsafe`) formalization of three core sparse-kernel properties:

1. **Exact Discrete Adjointness (`pullback_pushforward_adjoint`)**:
   Over any finite support `Ω`, index maps `φ_in, φ_out`, and weights `w`:
     `∑_{u < U} fwdSum(x)(u) * g(u) = ∑_{v < V} x(v) * bwdSum(g)(v)`.
2. **Support Locality (`fwdSum_support_locality`)**:
   Values of `x` outside `φ_in(Ω)` (empty experts, empty rows, out-of-bounds cells) never
   affect `fwdSum`.
3. **Write-Fiber Pigeonhole Contention Wall (`pigeonhole_write_fiber_wall`)**:
   `Ω.length ≤ U * max_{u < U} |φ_out⁻¹(u)|` whenever `φ_out(Ω) ⊆ [0, U)`.
-/

def sumInt (f : Nat → Int) : Nat → Int
  | 0 => 0
  | n + 1 => sumInt f n + f n

theorem sumInt_zero_fn (n : Nat) : sumInt (fun _ => 0) n = 0 := by
  induction n with
  | zero => rfl
  | succ k ih => simp [sumInt, ih]

theorem sumInt_add (f g : Nat → Int) (n : Nat) :
    sumInt (fun i => f i + g i) n = sumInt f n + sumInt g n := by
  induction n with
  | zero => rfl
  | succ k ih =>
    simp only [sumInt, ih]
    omega

theorem sumInt_indicator (U k : Nat) (val : Int) (hk : k < U) :
    sumInt (fun u => if k = u then val else 0) U = val := by
  induction U with
  | zero => omega
  | succ n ih =>
    simp only [sumInt]
    by_cases h : k = n
    · subst h
      have hzero : sumInt (fun u => if k = u then val else 0) k = 0 := by
        have hEq : ∀ m, m ≤ k → sumInt (fun u => if k = u then val else 0) m = 0 := by
          intro m hm
          induction m with
          | zero => rfl
          | succ j ihj =>
            have hne : k ≠ j := by omega
            simp [sumInt, hne, ihj (by omega)]
        exact hEq k (Nat.le_refl k)
      simp [hzero]
    · have hlt : k < n := by omega
      simp [h, ih hlt]

def fwdSum {α : Type} (Ω : List α) (φ_in φ_out : α → Nat) (w : α → Int) (x : Nat → Int) (u : Nat) : Int :=
  match Ω with
  | [] => 0
  | ω :: rest => (if φ_out ω = u then w ω * x (φ_in ω) else 0) + fwdSum rest φ_in φ_out w x u

def bwdSum {α : Type} (Ω : List α) (φ_in φ_out : α → Nat) (w : α → Int) (g : Nat → Int) (v : Nat) : Int :=
  match Ω with
  | [] => 0
  | ω :: rest => (if φ_in ω = v then w ω * g (φ_out ω) else 0) + bwdSum rest φ_in φ_out w g v

def bilinearSupportSum {α : Type} (Ω : List α) (φ_in φ_out : α → Nat) (w : α → Int)
    (x g : Nat → Int) : Int :=
  match Ω with
  | [] => 0
  | ω :: rest => w ω * x (φ_in ω) * g (φ_out ω) + bilinearSupportSum rest φ_in φ_out w x g

theorem fwdInner_eq_support {α : Type} (Ω : List α) (φ_in φ_out : α → Nat) (w : α → Int)
    (x g : Nat → Int) (U : Nat) (hOut : ∀ ω ∈ Ω, φ_out ω < U) :
    sumInt (fun u => fwdSum Ω φ_in φ_out w x u * g u) U =
      bilinearSupportSum Ω φ_in φ_out w x g := by
  induction Ω with
  | nil =>
    simp only [fwdSum, bilinearSupportSum]
    have h0 : (fun u => (0 : Int) * g u) = (fun _ => 0) := by funext u; simp
    rw [h0]
    exact sumInt_zero_fn U
  | cons ω rest ih =>
    have hHead : φ_out ω < U := hOut ω (by simp)
    have hTail : ∀ ω' ∈ rest, φ_out ω' < U := fun ω' h => hOut ω' (by simp [h])
    simp only [fwdSum, bilinearSupportSum]
    have hsplit :
        (fun u => ((if φ_out ω = u then w ω * x (φ_in ω) else 0) + fwdSum rest φ_in φ_out w x u) * g u) =
        (fun u => (if φ_out ω = u then w ω * x (φ_in ω) * g (φ_out ω) else 0) + fwdSum rest φ_in φ_out w x u * g u) := by
      funext u
      by_cases h : φ_out ω = u
      · subst h; simp [Int.add_mul]
      · simp [h]
    rw [hsplit, sumInt_add, sumInt_indicator U (φ_out ω) (w ω * x (φ_in ω) * g (φ_out ω)) hHead, ih hTail]

theorem bwdInner_eq_support {α : Type} (Ω : List α) (φ_in φ_out : α → Nat) (w : α → Int)
    (x g : Nat → Int) (V : Nat) (hIn : ∀ ω ∈ Ω, φ_in ω < V) :
    sumInt (fun v => x v * bwdSum Ω φ_in φ_out w g v) V =
      bilinearSupportSum Ω φ_in φ_out w x g := by
  induction Ω with
  | nil =>
    simp only [bwdSum, bilinearSupportSum]
    have h0 : (fun v => x v * (0 : Int)) = (fun _ => 0) := by funext v; simp
    rw [h0]
    exact sumInt_zero_fn V
  | cons ω rest ih =>
    have hHead : φ_in ω < V := hIn ω (by simp)
    have hTail : ∀ ω' ∈ rest, φ_in ω' < V := fun ω' h => hIn ω' (by simp [h])
    simp only [bwdSum, bilinearSupportSum]
    have hsplit :
        (fun v => x v * ((if φ_in ω = v then w ω * g (φ_out ω) else 0) + bwdSum rest φ_in φ_out w g v)) =
        (fun v => (if φ_in ω = v then w ω * x (φ_in ω) * g (φ_out ω) else 0) + x v * bwdSum rest φ_in φ_out w g v) := by
      funext v
      by_cases h : φ_in ω = v
      · subst h
        simp only [ite_true, Int.mul_add]
        have hcomm : x (φ_in ω) * (w ω * g (φ_out ω)) = w ω * x (φ_in ω) * g (φ_out ω) := by
          rw [← Int.mul_assoc, Int.mul_comm (x (φ_in ω)) (w ω)]
        rw [hcomm]
      · simp [h]
    rw [hsplit, sumInt_add, sumInt_indicator V (φ_in ω) (w ω * x (φ_in ω) * g (φ_out ω)) hHead, ih hTail]

theorem pullback_pushforward_adjoint {α : Type} (Ω : List α) (φ_in φ_out : α → Nat) (w : α → Int)
    (x g : Nat → Int) (U V : Nat)
    (hOut : ∀ ω ∈ Ω, φ_out ω < U) (hIn : ∀ ω ∈ Ω, φ_in ω < V) :
    sumInt (fun u => fwdSum Ω φ_in φ_out w x u * g u) U =
      sumInt (fun v => x v * bwdSum Ω φ_in φ_out w g v) V := by
  rw [fwdInner_eq_support Ω φ_in φ_out w x g U hOut, bwdInner_eq_support Ω φ_in φ_out w x g V hIn]

theorem fwdSum_support_locality {α : Type} (Ω : List α) (φ_in φ_out : α → Nat) (w : α → Int)
    (x₁ x₂ : Nat → Int) (hAgree : ∀ ω ∈ Ω, x₁ (φ_in ω) = x₂ (φ_in ω)) (u : Nat) :
    fwdSum Ω φ_in φ_out w x₁ u = fwdSum Ω φ_in φ_out w x₂ u := by
  induction Ω with
  | nil => rfl
  | cons ω rest ih =>
    simp only [fwdSum]
    have hHead : x₁ (φ_in ω) = x₂ (φ_in ω) := hAgree ω (by simp)
    have hTail : ∀ ω' ∈ rest, x₁ (φ_in ω') = x₂ (φ_in ω') := fun ω' h => hAgree ω' (by simp [h])
    rw [hHead, ih hTail]

def fiberSize {α : Type} (Ω : List α) (φ : α → Nat) (u : Nat) : Nat :=
  match Ω with
  | [] => 0
  | ω :: rest => (if φ ω = u then 1 else 0) + fiberSize rest φ u

def sumNat (f : Nat → Nat) : Nat → Nat
  | 0 => 0
  | n + 1 => sumNat f n + f n

def maxNat (f : Nat → Nat) : Nat → Nat
  | 0 => 0
  | n + 1 => max (maxNat f n) (f n)

theorem sumNat_add (f g : Nat → Nat) (n : Nat) :
    sumNat (fun i => f i + g i) n = sumNat f n + sumNat g n := by
  induction n with
  | zero => rfl
  | succ k ih => simp only [sumNat, ih]; omega

theorem sumNat_indicator (U k : Nat) (hk : k < U) :
    sumNat (fun u => if k = u then 1 else 0) U = 1 := by
  induction U with
  | zero => omega
  | succ n ih =>
    simp only [sumNat]
    by_cases h : k = n
    · subst h
      have hz : ∀ m, m ≤ k → sumNat (fun u => if k = u then 1 else 0) m = 0 := by
        intro m hm
        induction m with
        | zero => rfl
        | succ j ihj =>
          have hne : k ≠ j := by omega
          simp [sumNat, hne, ihj (by omega)]
      simp [hz k (Nat.le_refl k)]
    · simp [h, ih (by omega)]

theorem sumNat_le_mul_maxNat (f : Nat → Nat) (U : Nat) :
    sumNat f U ≤ U * maxNat f U := by
  induction U with
  | zero => simp [sumNat, maxNat]
  | succ n ih =>
    simp only [sumNat, maxNat]
    have h1 : n * maxNat f n ≤ n * max (maxNat f n) (f n) := Nat.mul_le_mul_left n (Nat.le_max_left _ _)
    have h2 : f n ≤ max (maxNat f n) (f n) := Nat.le_max_right _ _
    rw [Nat.succ_mul]
    omega

theorem sum_fiberSizes_eq_length {α : Type} (Ω : List α) (φ : α → Nat) (U : Nat)
    (hImg : ∀ ω ∈ Ω, φ ω < U) :
    sumNat (fun u => fiberSize Ω φ u) U = Ω.length := by
  induction Ω with
  | nil =>
    simp only [fiberSize, List.length_nil]
    induction U with
    | zero => rfl
    | succ k ih => simp [sumNat, ih]
  | cons ω rest ih =>
    have hHead : φ ω < U := hImg ω (by simp)
    have hTail : ∀ ω' ∈ rest, φ ω' < U := fun ω' h => hImg ω' (by simp [h])
    simp only [fiberSize, List.length_cons]
    rw [sumNat_add, sumNat_indicator U (φ ω) hHead, ih hTail]
    omega

theorem pigeonhole_write_fiber_wall {α : Type} (Ω : List α) (φ : α → Nat) (U : Nat)
    (hImg : ∀ ω ∈ Ω, φ ω < U) :
    Ω.length ≤ U * maxNat (fun u => fiberSize Ω φ u) U := by
  rw [← sum_fiberSizes_eq_length Ω φ U hImg]
  exact sumNat_le_mul_maxNat (fun u => fiberSize Ω φ u) U

#print axioms pullback_pushforward_adjoint
#print axioms fwdSum_support_locality
#print axioms pigeonhole_write_fiber_wall

end SparseAdjointAndLocality
