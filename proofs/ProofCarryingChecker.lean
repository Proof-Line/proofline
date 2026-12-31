import Std

/-!
# ProofCarryingChecker.lean

Standalone, verified & executable Lean 4 Proof-Carrying Certificate Checker
for Proofline Pillar 5 (`import Std` ONLY, zero Mathlib, zero `sorry`/`axiom`/
`native_decide`/`unsafe`/`implemented_by`).

Provides:
1. `ExactRat` (`num : Int`, `den : Nat`, `0 < den`) with exact cross-multiplied
   arithmetic, order relations, decidable Boolean checkers, and proven exact
   homomorphisms to Lean's kernel `Rat`.
2. Decidable Boolean checkers AND machine-checked soundness + completeness
   theorems (`checkX w = true ↔ SpecX w`) plus domain theorems for all 6
   Proofline certificate families:
   - `BoundLadderWitness`: 4-tier monotonicity `0 ≤ uncond ≤ alg ≤ sched ≤ measured`
     and exact 3-part gap identity (`alg_tax + sched_tax + headroom = measured - uncond`).
   - `FarkasWallWitness`: 8-wall Farkas dual optimality (`∀ i, y_i ≥ 0`, `∑ y_i = 1`,
     `∀ i, w_i ≤ T*`, `∑ y_i * w_i = T*`), weak duality proving NO schedule can
     beat `T*`, complementary slackness, inactive-wall zero shadow price, and
     existence of an attaining dominant wall.
   - `ParetoSeparationWitness`: same-tier strict interval separation
     `0 ≤ L_A ≤ U_A < L_B ≤ U_B` proving implementation-independent dominance
     `∀ x_A ∈ [L_A, U_A], ∀ x_B ∈ [L_B, U_B], x_A < x_B`.
   - `QueuingStabilityWitness`: arrival stability `0 ≤ λ < μ` (`ρ = λ/μ < 1`)
     and deterministic SNC delay bound `T_srv + σ / R ≤ D_slo` when `λ ≤ R`,
     plus Network Calculus arrival/service envelope dominance.
   - `ErrorBudgetWitness`: accuracy bound `0 ≤ ε_achieved ≤ ε_tol` and
     dynamic-range containment `0 ≤ peak_mag ≤ max_normal` (`0 < max_normal`).
   - `ScheduleGapWitness`: schedule optimality gap `0 < lb ≤ ub`, `0 ≤ max_gap_frac`,
     and `(ub - lb) / lb ≤ max_gap_frac` (implying both approximation ratio
     `ub / lb ≤ 1 + max_gap_frac` and MIP gap `(ub - lb) / ub ≤ max_gap_frac`).
3. Executable CLI (`lean --run proofs/ProofCarryingChecker.lean <cert_file>`)
   parsing canonical line-based witnesses and invoking the exact proven-sound
   checkers (`VERIFIED: <kind>` exit 0, `REJECTED: <reason>` exit 1).
-/

set_option autoImplicit false
set_option maxRecDepth 8192
set_option maxHeartbeats 200000

namespace Proofline.PCC

/-! ## Section 1: Elementary `Rat` Helpers -/

private theorem rat_inv_mul_cancel {x : Rat} (hx : x ≠ 0) : x⁻¹ * x = 1 :=
  Rat.inv_mul_cancel x hx

private theorem rat_mul_inv_cancel {x : Rat} (hx : x ≠ 0) : x * x⁻¹ = 1 := by
  rw [Rat.mul_comm]
  exact Rat.inv_mul_cancel x hx

private theorem rat_mul_nonneg {a b : Rat} (ha : 0 ≤ a) (hb : 0 ≤ b) : 0 ≤ a * b := by
  have h := Rat.mul_le_mul_of_nonneg_right ha hb
  simpa only [Rat.zero_mul] using h

private theorem rat_mul_pos {a b : Rat} (ha : 0 < a) (hb : 0 < b) : 0 < a * b := by
  have hnn : 0 ≤ a * b := rat_mul_nonneg (by grind) (by grind)
  have hne : a * b ≠ 0 := by
    intro h0
    have ha0 : a ≠ 0 := by grind
    have hb0 : b ≠ 0 := by grind
    have e := congrArg (fun t : Rat => a⁻¹ * t) h0
    change a⁻¹ * (a * b) = a⁻¹ * 0 at e
    rw [← Rat.mul_assoc, rat_inv_mul_cancel ha0, Rat.one_mul, Rat.mul_zero] at e
    exact hb0 e
  grind

private theorem rat_mul_le_mul_left {a b c : Rat} (ha : 0 ≤ a) (hbc : b ≤ c) :
    a * b ≤ a * c := by
  rw [Rat.mul_comm a b, Rat.mul_comm a c]
  exact Rat.mul_le_mul_of_nonneg_right hbc ha

private theorem rat_mul_lt_mul_right {a b c : Rat} (hab : a < b) (hc : 0 < c) :
    a * c < b * c := by
  have hp : 0 < (b - a) * c := rat_mul_pos (by grind) hc
  grind

private theorem rat_scale_le_iff (a b : Rat) {d : Rat} (hd : 0 < d) :
    a * d ≤ b * d ↔ a ≤ b := by
  constructor
  · intro h
    by_cases hle : a ≤ b
    · exact hle
    · have hlt := rat_mul_lt_mul_right (show b < a by grind) hd
      grind
  · intro h
    exact Rat.mul_le_mul_of_nonneg_right h (by grind)

private theorem rat_scale_lt_iff (a b : Rat) {d : Rat} (hd : 0 < d) :
    a * d < b * d ↔ a < b := by
  constructor
  · intro h
    by_cases hlt : a < b
    · exact hlt
    · have hle := Rat.mul_le_mul_of_nonneg_right (show b ≤ a by grind) (show 0 ≤ d by grind)
      grind
  · intro h
    exact rat_mul_lt_mul_right h hd

private theorem rat_scale_eq_iff (a b : Rat) {d : Rat} (hd : 0 < d) :
    a * d = b * d ↔ a = b := by
  constructor
  · intro h
    have h1 : a ≤ b := (rat_scale_le_iff a b hd).mp (by grind)
    have h2 : b ≤ a := (rat_scale_le_iff b a hd).mp (by grind)
    grind
  · intro h
    rw [h]

private theorem rat_div_mul_cancel (a : Rat) {d : Rat} (hd : d ≠ 0) :
    (a / d) * d = a := by
  rw [Rat.div_def, Rat.mul_assoc, rat_inv_mul_cancel hd, Rat.mul_one]

private theorem rat_div_le_iff (a b : Rat) {d : Rat} (hd : 0 < d) :
    a / d ≤ b ↔ a ≤ b * d := by
  have h := rat_scale_le_iff (a / d) b hd
  rw [rat_div_mul_cancel a (by grind)] at h
  exact h.symm

private theorem rat_div_lt_iff (a b : Rat) {d : Rat} (hd : 0 < d) :
    a / d < b ↔ a < b * d := by
  have h := rat_scale_lt_iff (a / d) b hd
  rw [rat_div_mul_cancel a (by grind)] at h
  exact h.symm

private theorem rat_div_nonneg {a d : Rat} (ha : 0 ≤ a) (hd : 0 < d) : 0 ≤ a / d := by
  have h := rat_scale_le_iff 0 (a / d) hd
  rw [Rat.zero_mul, rat_div_mul_cancel a (by grind)] at h
  exact h.mp ha

private theorem rat_div_le_div_of_denom_le {a d1 d2 : Rat}
    (ha : 0 ≤ a) (hd1 : 0 < d1) (h12 : d1 ≤ d2) : a / d2 ≤ a / d1 := by
  have hd2 : 0 < d2 := by grind
  have hprod : 0 < d1 * d2 := rat_mul_pos hd1 hd2
  apply (rat_scale_le_iff (a / d2) (a / d1) hprod).mp
  have lhs : (a / d2) * (d1 * d2) = a * d1 := by
    calc (a / d2) * (d1 * d2) = ((a / d2) * d2) * d1 := by grind
    _ = a * d1 := by rw [rat_div_mul_cancel a (by grind)]
  have rhs : (a / d1) * (d1 * d2) = a * d2 := by
    calc (a / d1) * (d1 * d2) = ((a / d1) * d1) * d2 := by grind
    _ = a * d2 := by rw [rat_div_mul_cancel a (by grind)]
  rw [lhs, rhs]
  exact rat_mul_le_mul_left ha h12

private theorem rat_add_le_add {a b c d : Rat} (h1 : a ≤ b) (h2 : c ≤ d) :
    a + c ≤ b + d := by grind

private theorem rat_add_nonneg {a b : Rat} (ha : 0 ≤ a) (hb : 0 ≤ b) :
    0 ≤ a + b := by grind

private theorem rat_sum_eq_zero_left {a b : Rat} (ha : 0 ≤ a) (hb : 0 ≤ b) (h : a + b = 0) :
    a = 0 := by grind

private theorem rat_sum_eq_zero_right {a b : Rat} (ha : 0 ≤ a) (hb : 0 ≤ b) (h : a + b = 0) :
    b = 0 := by grind

private theorem rat_mul_sub (a b c : Rat) : a * (b - c) = a * b - a * c := by grind

private theorem rat_sub_add_sub (a b c d : Rat) :
    (a - b) + (c - d) = (a + c) - (b + d) := by grind

private theorem rat_one_ne_zero : (1 : Rat) ≠ 0 := by
  intro h
  have hnum : (1 : Rat).num = (0 : Rat).num := congrArg Rat.num h
  change (1 : Int) = (0 : Int) at hnum
  omega

private theorem rat_inv_one : (1 : Rat)⁻¹ = 1 := by
  have h := rat_inv_mul_cancel rat_one_ne_zero
  rw [Rat.mul_one] at h
  exact h

private theorem rat_div_one (a : Rat) : a / 1 = a := by
  rw [Rat.div_def, rat_inv_one, Rat.mul_one]

private theorem rat_ofInt_eq (x y : Int) :
    ((x : Rat) = (y : Rat)) ↔ x = y := by
  constructor
  · intro h
    have := congrArg Rat.num h
    simpa using this
  · intro h
    rw [h]

private theorem rat_ofInt_le (x y : Int) :
    ((x : Rat) ≤ (y : Rat)) ↔ x ≤ y := by
  rw [Rat.le_iff]
  change x * (1 : Int) ≤ y * (1 : Int) ↔ x ≤ y
  omega

private theorem rat_ofInt_lt (x y : Int) :
    ((x : Rat) < (y : Rat)) ↔ x < y := by
  have h1 := rat_ofInt_le x y
  have h2 := rat_ofInt_eq x y
  constructor
  · intro hlt
    have hle : x ≤ y := h1.mp (by grind)
    have hne : x ≠ y := fun heq => by
      have : (x : Rat) = (y : Rat) := h2.mpr heq
      grind
    omega
  · intro hlt
    have hle : (x : Rat) ≤ (y : Rat) := h1.mpr (by omega)
    have hne : (x : Rat) ≠ (y : Rat) := fun heq => by
      have : x = y := h2.mp heq
      omega
    grind

private theorem rat_ofInt_add (x y : Int) :
    (((x + y : Int) : Rat)) = (x : Rat) + (y : Rat) :=
  Rat.intCast_add x y

private theorem rat_ofInt_sub (x y : Int) :
    (((x - y : Int) : Rat)) = (x : Rat) - (y : Rat) :=
  Rat.intCast_sub x y

private theorem rat_ofInt_mul (x y : Int) :
    (((x * y : Int) : Rat)) = (x : Rat) * (y : Rat) :=
  Rat.intCast_mul x y

private theorem rat_ofInt_neg (x : Int) :
    (((-x : Int) : Rat)) = -((x : Rat)) :=
  Rat.intCast_neg x

/-! ## Section 2: `ExactRat` — Exact Rational Numbers with Proven Soundness -/

/-- Exact rational pair `num / den` carrying an explicit positivity proof `0 < den`. -/
structure ExactRat where
  num : Int
  den : Nat
  denPos : 0 < den
  deriving Repr

namespace ExactRat

def zero : ExactRat := ⟨0, 1, Nat.zero_lt_one⟩
def one : ExactRat := ⟨1, 1, Nat.zero_lt_one⟩

def ofInt (n : Int) : ExactRat := ⟨n, 1, Nat.zero_lt_one⟩

/-- Safe dynamic constructor rejecting non-positive denominators (`den = 0`). -/
def ofIntNat? (n : Int) (d : Nat) : Option ExactRat :=
  if h : 0 < d then some ⟨n, d, h⟩ else none

theorem ofIntNat?_some_iff (n : Int) (d : Nat) (q : ExactRat) :
    ofIntNat? n d = some q ↔ ∃ h : 0 < d, q = ⟨n, d, h⟩ := by
  unfold ofIntNat?
  split
  · rename_i h
    constructor
    · intro heq
      cases heq
      exact ⟨h, rfl⟩
    · rintro ⟨_, rfl⟩
      rfl
  · rename_i h
    constructor
    · intro heq; cases heq
    · rintro ⟨hpos, _⟩; exact False.elim (h hpos)

def neg (a : ExactRat) : ExactRat :=
  ⟨-a.num, a.den, a.denPos⟩

def add (a b : ExactRat) : ExactRat :=
  ⟨a.num * (b.den : Int) + b.num * (a.den : Int), a.den * b.den,
    Nat.mul_pos a.denPos b.denPos⟩

def sub (a b : ExactRat) : ExactRat :=
  ⟨a.num * (b.den : Int) - b.num * (a.den : Int), a.den * b.den,
    Nat.mul_pos a.denPos b.denPos⟩

def mul (a b : ExactRat) : ExactRat :=
  ⟨a.num * b.num, a.den * b.den, Nat.mul_pos a.denPos b.denPos⟩

def pow (a : ExactRat) : Nat → ExactRat
  | 0 => ExactRat.one
  | n + 1 => a.mul (a.pow n)

/-- Exact rational equality via integer cross-multiplication. -/
def eqv (a b : ExactRat) : Prop :=
  a.num * (b.den : Int) = b.num * (a.den : Int)

/-- Exact rational non-strict order via integer cross-multiplication. -/
def le (a b : ExactRat) : Prop :=
  a.num * (b.den : Int) ≤ b.num * (a.den : Int)

/-- Exact rational strict order via integer cross-multiplication. -/
def lt (a b : ExactRat) : Prop :=
  a.num * (b.den : Int) < b.num * (a.den : Int)

/-- Decidable executable checkers for `eqv`, `le`, `lt`. -/
def eqb (a b : ExactRat) : Bool :=
  decide (a.num * (b.den : Int) = b.num * (a.den : Int))

def leb (a b : ExactRat) : Bool :=
  decide (a.num * (b.den : Int) ≤ b.num * (a.den : Int))

def ltb (a b : ExactRat) : Bool :=
  decide (a.num * (b.den : Int) < b.num * (a.den : Int))

theorem eqb_iff_eqv (a b : ExactRat) : a.eqb b = true ↔ a.eqv b := by
  simp [eqb, eqv]

theorem leb_iff_le (a b : ExactRat) : a.leb b = true ↔ a.le b := by
  simp [leb, le]

theorem ltb_iff_lt (a b : ExactRat) : a.ltb b = true ↔ a.lt b := by
  simp [ltb, lt]

/-- Semantic interpretation of `ExactRat` in Lean's kernel `Rat`. -/
def toRat (q : ExactRat) : Rat :=
  (q.num : Rat) / ((q.den : Int) : Rat)

theorem den_int_pos (q : ExactRat) : (0 : Int) < (q.den : Int) := by
  have h := q.denPos
  omega

theorem den_rat_pos (q : ExactRat) : (0 : Rat) < ((q.den : Int) : Rat) := by
  exact (rat_ofInt_lt 0 (q.den : Int)).mpr q.den_int_pos

theorem den_rat_ne_zero (q : ExactRat) : ((q.den : Int) : Rat) ≠ 0 := by
  have h := q.den_rat_pos
  grind

theorem toRat_mul_den (q : ExactRat) : q.toRat * ((q.den : Int) : Rat) = (q.num : Rat) :=
  rat_div_mul_cancel (q.num : Rat) q.den_rat_ne_zero

theorem toRat_zero : zero.toRat = 0 := by
  unfold toRat zero
  change (0 : Rat) / (1 : Rat) = 0
  exact rat_div_one 0

theorem toRat_one : one.toRat = 1 := by
  unfold toRat one
  change (1 : Rat) / (1 : Rat) = 1
  exact rat_div_one 1

theorem toRat_ofInt (n : Int) : (ofInt n).toRat = (n : Rat) := by
  unfold toRat ofInt
  change (n : Rat) / (1 : Rat) = (n : Rat)
  exact rat_div_one (n : Rat)

theorem toRat_neg (a : ExactRat) : a.neg.toRat = -a.toRat := by
  apply (rat_scale_eq_iff a.neg.toRat (-a.toRat) a.den_rat_pos).mp
  have h1 : a.neg.toRat * ((a.den : Int) : Rat) = ((-a.num : Int) : Rat) := by
    exact a.neg.toRat_mul_den
  have h2 : (-a.toRat) * ((a.den : Int) : Rat) = -(a.toRat * ((a.den : Int) : Rat)) := by grind
  rw [h1, h2, a.toRat_mul_den, rat_ofInt_neg]

theorem toRat_add (a b : ExactRat) : (a.add b).toRat = a.toRat + b.toRat := by
  have hd : (0 : Rat) < ((a.den : Int) : Rat) * ((b.den : Int) : Rat) :=
    rat_mul_pos a.den_rat_pos b.den_rat_pos
  apply (rat_scale_eq_iff (a.add b).toRat (a.toRat + b.toRat) hd).mp
  have hden : ((((a.den * b.den : Nat) : Int)) : Rat) =
      ((a.den : Int) : Rat) * ((b.den : Int) : Rat) := by
    rw [Int.natCast_mul, rat_ofInt_mul]
  have hlhs : (a.add b).toRat * (((a.den : Int) : Rat) * ((b.den : Int) : Rat)) =
      (((a.num * (b.den : Int) + b.num * (a.den : Int) : Int)) : Rat) := by
    rw [← hden]
    exact (a.add b).toRat_mul_den
  rw [hlhs, rat_ofInt_add, rat_ofInt_mul, rat_ofInt_mul]
  have ha := a.toRat_mul_den
  have hb := b.toRat_mul_den
  calc
    (a.num : Rat) * ((b.den : Int) : Rat) + (b.num : Rat) * ((a.den : Int) : Rat)
        = (a.toRat * ((a.den : Int) : Rat)) * ((b.den : Int) : Rat) +
          (b.toRat * ((b.den : Int) : Rat)) * ((a.den : Int) : Rat) := by rw [ha, hb]
    _ = (a.toRat + b.toRat) * (((a.den : Int) : Rat) * ((b.den : Int) : Rat)) := by grind

theorem toRat_sub (a b : ExactRat) : (a.sub b).toRat = a.toRat - b.toRat := by
  have hd : (0 : Rat) < ((a.den : Int) : Rat) * ((b.den : Int) : Rat) :=
    rat_mul_pos a.den_rat_pos b.den_rat_pos
  apply (rat_scale_eq_iff (a.sub b).toRat (a.toRat - b.toRat) hd).mp
  have hden : ((((a.den * b.den : Nat) : Int)) : Rat) =
      ((a.den : Int) : Rat) * ((b.den : Int) : Rat) := by
    rw [Int.natCast_mul, rat_ofInt_mul]
  have hlhs : (a.sub b).toRat * (((a.den : Int) : Rat) * ((b.den : Int) : Rat)) =
      (((a.num * (b.den : Int) - b.num * (a.den : Int) : Int)) : Rat) := by
    rw [← hden]
    exact (a.sub b).toRat_mul_den
  rw [hlhs, rat_ofInt_sub, rat_ofInt_mul, rat_ofInt_mul]
  have ha := a.toRat_mul_den
  have hb := b.toRat_mul_den
  calc
    (a.num : Rat) * ((b.den : Int) : Rat) - (b.num : Rat) * ((a.den : Int) : Rat)
        = (a.toRat * ((a.den : Int) : Rat)) * ((b.den : Int) : Rat) -
          (b.toRat * ((b.den : Int) : Rat)) * ((a.den : Int) : Rat) := by rw [ha, hb]
    _ = (a.toRat - b.toRat) * (((a.den : Int) : Rat) * ((b.den : Int) : Rat)) := by grind

theorem toRat_mul (a b : ExactRat) : (a.mul b).toRat = a.toRat * b.toRat := by
  have hd : (0 : Rat) < ((a.den : Int) : Rat) * ((b.den : Int) : Rat) :=
    rat_mul_pos a.den_rat_pos b.den_rat_pos
  apply (rat_scale_eq_iff (a.mul b).toRat (a.toRat * b.toRat) hd).mp
  have hden : ((((a.den * b.den : Nat) : Int)) : Rat) =
      ((a.den : Int) : Rat) * ((b.den : Int) : Rat) := by
    rw [Int.natCast_mul, rat_ofInt_mul]
  have hlhs : (a.mul b).toRat * (((a.den : Int) : Rat) * ((b.den : Int) : Rat)) =
      (((a.num * b.num : Int)) : Rat) := by
    rw [← hden]
    exact (a.mul b).toRat_mul_den
  rw [hlhs, rat_ofInt_mul]
  have ha := a.toRat_mul_den
  have hb := b.toRat_mul_den
  calc
    (a.num : Rat) * (b.num : Rat)
        = (a.toRat * ((a.den : Int) : Rat)) * (b.toRat * ((b.den : Int) : Rat)) := by rw [ha, hb]
    _ = (a.toRat * b.toRat) * (((a.den : Int) : Rat) * ((b.den : Int) : Rat)) := by grind

theorem toRat_eqv_iff (a b : ExactRat) : a.eqv b ↔ a.toRat = b.toRat := by
  have hd : (0 : Rat) < ((a.den : Int) : Rat) * ((b.den : Int) : Rat) :=
    rat_mul_pos a.den_rat_pos b.den_rat_pos
  have h1 : a.toRat * (((a.den : Int) : Rat) * ((b.den : Int) : Rat)) =
      (((a.num * (b.den : Int) : Int)) : Rat) := by
    rw [rat_ofInt_mul, ← a.toRat_mul_den]; grind
  have h2 : b.toRat * (((a.den : Int) : Rat) * ((b.den : Int) : Rat)) =
      (((b.num * (a.den : Int) : Int)) : Rat) := by
    rw [rat_ofInt_mul, ← b.toRat_mul_den]; grind
  unfold eqv
  rw [← rat_scale_eq_iff a.toRat b.toRat hd, h1, h2, rat_ofInt_eq]

theorem toRat_le_iff (a b : ExactRat) : a.le b ↔ a.toRat ≤ b.toRat := by
  have hd : (0 : Rat) < ((a.den : Int) : Rat) * ((b.den : Int) : Rat) :=
    rat_mul_pos a.den_rat_pos b.den_rat_pos
  have h1 : a.toRat * (((a.den : Int) : Rat) * ((b.den : Int) : Rat)) =
      (((a.num * (b.den : Int) : Int)) : Rat) := by
    rw [rat_ofInt_mul, ← a.toRat_mul_den]; grind
  have h2 : b.toRat * (((a.den : Int) : Rat) * ((b.den : Int) : Rat)) =
      (((b.num * (a.den : Int) : Int)) : Rat) := by
    rw [rat_ofInt_mul, ← b.toRat_mul_den]; grind
  unfold le
  rw [← rat_scale_le_iff a.toRat b.toRat hd, h1, h2, rat_ofInt_le]

theorem toRat_lt_iff (a b : ExactRat) : a.lt b ↔ a.toRat < b.toRat := by
  have hd : (0 : Rat) < ((a.den : Int) : Rat) * ((b.den : Int) : Rat) :=
    rat_mul_pos a.den_rat_pos b.den_rat_pos
  have h1 : a.toRat * (((a.den : Int) : Rat) * ((b.den : Int) : Rat)) =
      (((a.num * (b.den : Int) : Int)) : Rat) := by
    rw [rat_ofInt_mul, ← a.toRat_mul_den]; grind
  have h2 : b.toRat * (((a.den : Int) : Rat) * ((b.den : Int) : Rat)) =
      (((b.num * (a.den : Int) : Int)) : Rat) := by
    rw [rat_ofInt_mul, ← b.toRat_mul_den]; grind
  unfold lt
  rw [← rat_scale_lt_iff a.toRat b.toRat hd, h1, h2, rat_ofInt_lt]

theorem eqb_iff_toRat (a b : ExactRat) : a.eqb b = true ↔ a.toRat = b.toRat :=
  (eqb_iff_eqv a b).trans (toRat_eqv_iff a b)

theorem leb_iff_toRat (a b : ExactRat) : a.leb b = true ↔ a.toRat ≤ b.toRat :=
  (leb_iff_le a b).trans (toRat_le_iff a b)

theorem ltb_iff_toRat (a b : ExactRat) : a.ltb b = true ↔ a.toRat < b.toRat :=
  (ltb_iff_lt a b).trans (toRat_lt_iff a b)

/-! ### Direct `ExactRat` Order & Algebraic Laws -/

theorem eqv_refl (a : ExactRat) : a.eqv a :=
  (toRat_eqv_iff a a).mpr rfl

theorem eqv_symm {a b : ExactRat} (h : a.eqv b) : b.eqv a :=
  (toRat_eqv_iff b a).mpr ((toRat_eqv_iff a b).mp h).symm

theorem eqv_trans {a b c : ExactRat} (h1 : a.eqv b) (h2 : b.eqv c) : a.eqv c :=
  (toRat_eqv_iff a c).mpr (((toRat_eqv_iff a b).mp h1).trans ((toRat_eqv_iff b c).mp h2))

theorem le_refl (a : ExactRat) : a.le a :=
  (toRat_le_iff a a).mpr (by grind)

theorem le_trans {a b c : ExactRat} (h1 : a.le b) (h2 : b.le c) : a.le c := by
  have r1 := (toRat_le_iff a b).mp h1
  have r2 := (toRat_le_iff b c).mp h2
  exact (toRat_le_iff a c).mpr (by grind)

theorem le_antisymm_eqv {a b : ExactRat} (h1 : a.le b) (h2 : b.le a) : a.eqv b := by
  have r1 := (toRat_le_iff a b).mp h1
  have r2 := (toRat_le_iff b a).mp h2
  exact (toRat_eqv_iff a b).mpr (by grind)

theorem le_of_lt {a b : ExactRat} (h : a.lt b) : a.le b := by
  have r := (toRat_lt_iff a b).mp h
  exact (toRat_le_iff a b).mpr (by grind)

theorem lt_of_lt_of_le {a b c : ExactRat} (h1 : a.lt b) (h2 : b.le c) : a.lt c := by
  have r1 := (toRat_lt_iff a b).mp h1
  have r2 := (toRat_le_iff b c).mp h2
  exact (toRat_lt_iff a c).mpr (by grind)

theorem lt_of_le_of_lt {a b c : ExactRat} (h1 : a.le b) (h2 : b.lt c) : a.lt c := by
  have r1 := (toRat_le_iff a b).mp h1
  have r2 := (toRat_lt_iff b c).mp h2
  exact (toRat_lt_iff a c).mpr (by grind)

theorem add_comm_eqv (a b : ExactRat) : (a.add b).eqv (b.add a) := by
  rw [toRat_eqv_iff, toRat_add, toRat_add]; grind

theorem add_assoc_eqv (a b c : ExactRat) : ((a.add b).add c).eqv (a.add (b.add c)) := by
  rw [toRat_eqv_iff, toRat_add, toRat_add, toRat_add, toRat_add]; grind

theorem mul_comm_eqv (a b : ExactRat) : (a.mul b).eqv (b.mul a) := by
  rw [toRat_eqv_iff, toRat_mul, toRat_mul]; grind

theorem mul_assoc_eqv (a b c : ExactRat) : ((a.mul b).mul c).eqv (a.mul (b.mul c)) := by
  rw [toRat_eqv_iff, toRat_mul, toRat_mul, toRat_mul, toRat_mul]; grind

theorem left_distrib_eqv (a b c : ExactRat) :
    (a.mul (b.add c)).eqv ((a.mul b).add (a.mul c)) := by
  rw [toRat_eqv_iff, toRat_mul, toRat_add, toRat_add, toRat_mul, toRat_mul]; grind

theorem mul_nonneg_exact {a b : ExactRat} (ha : zero.le a) (hb : zero.le b) :
    zero.le (a.mul b) := by
  rw [toRat_le_iff, toRat_zero, toRat_mul]
  have ra : 0 ≤ a.toRat := by rw [← toRat_zero]; exact (toRat_le_iff zero a).mp ha
  have rb : 0 ≤ b.toRat := by rw [← toRat_zero]; exact (toRat_le_iff zero b).mp hb
  exact rat_mul_nonneg ra rb

end ExactRat

/-! ## Section 3: Canonical 8-Wall Exact Rational Vector (`Vec8`) -/

/-- Exact 8-wall vector matching Proofline's canonical wall ordering:
    `0: TC, 1: FMA, 2: SFU, 3: HBM, 4: L2_SMEM, 5: Comm, 6: Pipe, 7: Launch`. -/
structure Vec8 where
  x0 : ExactRat
  x1 : ExactRat
  x2 : ExactRat
  x3 : ExactRat
  x4 : ExactRat
  x5 : ExactRat
  x6 : ExactRat
  x7 : ExactRat
  deriving Repr

namespace Vec8

def get (v : Vec8) (i : Fin 8) : ExactRat :=
  match i.val with
  | 0 => v.x0
  | 1 => v.x1
  | 2 => v.x2
  | 3 => v.x3
  | 4 => v.x4
  | 5 => v.x5
  | 6 => v.x6
  | _ => v.x7

def sum (v : Vec8) : ExactRat :=
  ((v.x0.add v.x1).add (v.x2.add v.x3)).add ((v.x4.add v.x5).add (v.x6.add v.x7))

def dot (u v : Vec8) : ExactRat :=
  (((u.x0.mul v.x0).add (u.x1.mul v.x1)).add ((u.x2.mul v.x2).add (u.x3.mul v.x3))).add
  (((u.x4.mul v.x4).add (u.x5.mul v.x5)).add ((u.x6.mul v.x6).add (u.x7.mul v.x7)))

def allNonnegb (v : Vec8) : Bool :=
  ExactRat.zero.leb v.x0 && ExactRat.zero.leb v.x1 &&
  ExactRat.zero.leb v.x2 && ExactRat.zero.leb v.x3 &&
  ExactRat.zero.leb v.x4 && ExactRat.zero.leb v.x5 &&
  ExactRat.zero.leb v.x6 && ExactRat.zero.leb v.x7

def allLeb (v : Vec8) (bound : ExactRat) : Bool :=
  v.x0.leb bound && v.x1.leb bound &&
  v.x2.leb bound && v.x3.leb bound &&
  v.x4.leb bound && v.x5.leb bound &&
  v.x6.leb bound && v.x7.leb bound

theorem sum_toRat (v : Vec8) :
    v.sum.toRat =
      ((v.x0.toRat + v.x1.toRat) + (v.x2.toRat + v.x3.toRat)) +
      ((v.x4.toRat + v.x5.toRat) + (v.x6.toRat + v.x7.toRat)) := by
  simp [sum, ExactRat.toRat_add]

theorem dot_toRat (u v : Vec8) :
    (dot u v).toRat =
      ((u.x0.toRat * v.x0.toRat + u.x1.toRat * v.x1.toRat) +
       (u.x2.toRat * v.x2.toRat + u.x3.toRat * v.x3.toRat)) +
      ((u.x4.toRat * v.x4.toRat + u.x5.toRat * v.x5.toRat) +
       (u.x6.toRat * v.x6.toRat + u.x7.toRat * v.x7.toRat)) := by
  simp [dot, ExactRat.toRat_add, ExactRat.toRat_mul]

theorem allNonnegb_iff (v : Vec8) :
    v.allNonnegb = true ↔ ∀ i : Fin 8, 0 ≤ (v.get i).toRat := by
  constructor
  · intro h i
    simp only [allNonnegb, Bool.and_eq_true, ExactRat.leb_iff_toRat, ExactRat.toRat_zero] at h
    rcases h with ⟨⟨⟨⟨⟨⟨⟨h0, h1⟩, h2⟩, h3⟩, h4⟩, h5⟩, h6⟩, h7⟩
    rcases i with ⟨n, hn⟩
    match n, hn with
    | 0, _ => exact h0
    | 1, _ => exact h1
    | 2, _ => exact h2
    | 3, _ => exact h3
    | 4, _ => exact h4
    | 5, _ => exact h5
    | 6, _ => exact h6
    | 7, _ => exact h7
    | _ + 8, hn => omega
  · intro h
    have h0 : 0 ≤ v.x0.toRat := by simpa [Vec8.get] using h ⟨0, by omega⟩
    have h1 : 0 ≤ v.x1.toRat := by simpa [Vec8.get] using h ⟨1, by omega⟩
    have h2 : 0 ≤ v.x2.toRat := by simpa [Vec8.get] using h ⟨2, by omega⟩
    have h3 : 0 ≤ v.x3.toRat := by simpa [Vec8.get] using h ⟨3, by omega⟩
    have h4 : 0 ≤ v.x4.toRat := by simpa [Vec8.get] using h ⟨4, by omega⟩
    have h5 : 0 ≤ v.x5.toRat := by simpa [Vec8.get] using h ⟨5, by omega⟩
    have h6 : 0 ≤ v.x6.toRat := by simpa [Vec8.get] using h ⟨6, by omega⟩
    have h7 : 0 ≤ v.x7.toRat := by simpa [Vec8.get] using h ⟨7, by omega⟩
    simp only [allNonnegb, Bool.and_eq_true, ExactRat.leb_iff_toRat, ExactRat.toRat_zero]
    exact ⟨⟨⟨⟨⟨⟨⟨h0, h1⟩, h2⟩, h3⟩, h4⟩, h5⟩, h6⟩, h7⟩

theorem allLeb_iff (v : Vec8) (bound : ExactRat) :
    v.allLeb bound = true ↔ ∀ i : Fin 8, (v.get i).toRat ≤ bound.toRat := by
  constructor
  · intro h i
    simp only [allLeb, Bool.and_eq_true, ExactRat.leb_iff_toRat] at h
    rcases h with ⟨⟨⟨⟨⟨⟨⟨h0, h1⟩, h2⟩, h3⟩, h4⟩, h5⟩, h6⟩, h7⟩
    rcases i with ⟨n, hn⟩
    match n, hn with
    | 0, _ => exact h0
    | 1, _ => exact h1
    | 2, _ => exact h2
    | 3, _ => exact h3
    | 4, _ => exact h4
    | 5, _ => exact h5
    | 6, _ => exact h6
    | 7, _ => exact h7
    | _ + 8, hn => omega
  · intro h
    have h0 : v.x0.toRat ≤ bound.toRat := by simpa [Vec8.get] using h ⟨0, by omega⟩
    have h1 : v.x1.toRat ≤ bound.toRat := by simpa [Vec8.get] using h ⟨1, by omega⟩
    have h2 : v.x2.toRat ≤ bound.toRat := by simpa [Vec8.get] using h ⟨2, by omega⟩
    have h3 : v.x3.toRat ≤ bound.toRat := by simpa [Vec8.get] using h ⟨3, by omega⟩
    have h4 : v.x4.toRat ≤ bound.toRat := by simpa [Vec8.get] using h ⟨4, by omega⟩
    have h5 : v.x5.toRat ≤ bound.toRat := by simpa [Vec8.get] using h ⟨5, by omega⟩
    have h6 : v.x6.toRat ≤ bound.toRat := by simpa [Vec8.get] using h ⟨6, by omega⟩
    have h7 : v.x7.toRat ≤ bound.toRat := by simpa [Vec8.get] using h ⟨7, by omega⟩
    simp only [allLeb, Bool.and_eq_true, ExactRat.leb_iff_toRat]
    exact ⟨⟨⟨⟨⟨⟨⟨h0, h1⟩, h2⟩, h3⟩, h4⟩, h5⟩, h6⟩, h7⟩

end Vec8

/-- Optional derived witness field checker: holds vacuously when omitted, or checks `p v`. -/
def optCheck (o : Option ExactRat) (p : ExactRat → Bool) : Bool :=
  match o with
  | none => true
  | some v => p v

theorem optCheck_eq_true_iff (o : Option ExactRat) (p : ExactRat → Bool) :
    optCheck o p = true ↔ ∀ v : ExactRat, o = some v → p v = true := by
  cases o with
  | none => simp [optCheck]
  | some x => simp [optCheck]

private theorem rat_eq_div_iff (v a : Rat) {d : Rat} (hd : 0 < d) :
    v = a / d ↔ v * d = a := by
  have h := rat_scale_eq_iff v (a / d) hd
  rw [rat_div_mul_cancel a (by grind)] at h
  exact h.symm

/-! ## Section 4: Certificate 1 — 4-Tier Monotonic `BoundLadderWitness` -/

structure BoundLadderWitness where
  uncond : ExactRat
  alg : ExactRat
  sched : ExactRat
  measured : ExactRat
  algTax : ExactRat
  schedTax : ExactRat
  headroom : ExactRat
  totalGap : Option ExactRat := none
  deriving Repr

/-- Mathematical specification for a valid 4-tier bound ladder certificate. -/
def SpecBoundLadder (w : BoundLadderWitness) : Prop :=
  0 ≤ w.uncond.toRat ∧
  w.uncond.toRat ≤ w.alg.toRat ∧
  w.alg.toRat ≤ w.sched.toRat ∧
  w.sched.toRat ≤ w.measured.toRat ∧
  w.algTax.toRat = w.alg.toRat - w.uncond.toRat ∧
  w.schedTax.toRat = w.sched.toRat - w.alg.toRat ∧
  w.headroom.toRat = w.measured.toRat - w.sched.toRat ∧
  w.algTax.toRat + w.schedTax.toRat + w.headroom.toRat = w.measured.toRat - w.uncond.toRat ∧
  (∀ g : ExactRat, w.totalGap = some g → g.toRat = w.measured.toRat - w.uncond.toRat)

/-- Decidable executable checker for `BoundLadderWitness`. -/
def checkBoundLadder (w : BoundLadderWitness) : Bool :=
  ExactRat.zero.leb w.uncond &&
  w.uncond.leb w.alg &&
  w.alg.leb w.sched &&
  w.sched.leb w.measured &&
  w.algTax.eqb (w.alg.sub w.uncond) &&
  w.schedTax.eqb (w.sched.sub w.alg) &&
  w.headroom.eqb (w.measured.sub w.sched) &&
  ((w.algTax.add w.schedTax).add w.headroom).eqb (w.measured.sub w.uncond) &&
  optCheck w.totalGap (fun g => g.eqb (w.measured.sub w.uncond))

/-- **Soundness Theorem 1 (`BoundLadder`)**: accepted witnesses satisfy the full
    monotonicity chain, exact 3-part gap identity, and optional `totalGap` parity. -/
theorem checkBoundLadder_sound (w : BoundLadderWitness)
    (h : checkBoundLadder w = true) : SpecBoundLadder w := by
  simp only [checkBoundLadder, Bool.and_eq_true, optCheck_eq_true_iff, ExactRat.leb_iff_toRat,
    ExactRat.eqb_iff_toRat, ExactRat.toRat_zero, ExactRat.toRat_sub, ExactRat.toRat_add] at h
  rcases h with ⟨⟨⟨⟨⟨⟨⟨⟨h1, h2⟩, h3⟩, h4⟩, h5⟩, h6⟩, h7⟩, h8⟩, h9⟩
  exact ⟨h1, h2, h3, h4, h5, h6, h7, h8, h9⟩

/-- Completeness of `checkBoundLadder`. -/
theorem checkBoundLadder_complete (w : BoundLadderWitness)
    (h : SpecBoundLadder w) : checkBoundLadder w = true := by
  rcases h with ⟨h1, h2, h3, h4, h5, h6, h7, h8, h9⟩
  simp only [checkBoundLadder, Bool.and_eq_true, optCheck_eq_true_iff, ExactRat.leb_iff_toRat,
    ExactRat.eqb_iff_toRat, ExactRat.toRat_zero, ExactRat.toRat_sub, ExactRat.toRat_add]
  exact ⟨⟨⟨⟨⟨⟨⟨⟨h1, h2⟩, h3⟩, h4⟩, h5⟩, h6⟩, h7⟩, h8⟩, h9⟩

/-- Transitivity and non-negativity of all 3 additive gap components. -/
theorem boundLadder_transitivity_and_gaps (w : BoundLadderWitness)
    (h : checkBoundLadder w = true) :
    w.uncond.toRat ≤ w.measured.toRat ∧
    w.alg.toRat ≤ w.measured.toRat ∧
    0 ≤ w.algTax.toRat ∧
    0 ≤ w.schedTax.toRat ∧
    0 ≤ w.headroom.toRat ∧
    w.algTax.toRat + w.schedTax.toRat + w.headroom.toRat = w.measured.toRat - w.uncond.toRat := by
  rcases checkBoundLadder_sound w h with ⟨h1, h2, h3, h4, h5, h6, h7, h8, _⟩
  refine ⟨by grind, by grind, by grind, by grind, by grind, h8⟩

/-- Soundness falsifier rejection: any bound exceeding measured runtime is rejected. -/
theorem boundLadder_rejects_inversion (w : BoundLadderWitness)
    (hBad : w.measured.toRat < w.sched.toRat) : checkBoundLadder w = false := by
  cases h : checkBoundLadder w
  · rfl
  · exfalso
    have hs := checkBoundLadder_sound w h
    have hle := hs.2.2.2.1
    grind

/-! ## Section 5: Certificate 2 — 8-Wall `FarkasWallWitness` & Weak Duality -/

structure FarkasWallWitness where
  tStar : ExactRat
  walls : Vec8
  dual : Vec8
  deriving Repr

/-- Mathematical specification for an exact 8-wall Farkas optimality certificate. -/
def SpecFarkasWall (w : FarkasWallWitness) : Prop :=
  (∀ i : Fin 8, 0 ≤ (w.walls.get i).toRat) ∧
  (∀ i : Fin 8, 0 ≤ (w.dual.get i).toRat) ∧
  w.dual.sum.toRat = 1 ∧
  (∀ i : Fin 8, (w.walls.get i).toRat ≤ w.tStar.toRat) ∧
  (Vec8.dot w.dual w.walls).toRat = w.tStar.toRat

/-- Decidable executable checker for `FarkasWallWitness`. -/
def checkFarkasWall (w : FarkasWallWitness) : Bool :=
  w.walls.allNonnegb &&
  w.dual.allNonnegb &&
  w.dual.sum.eqb ExactRat.one &&
  w.walls.allLeb w.tStar &&
  (Vec8.dot w.dual w.walls).eqb w.tStar

/-- **Soundness Theorem 2 (`FarkasWall`)**: accepted witnesses satisfy primal
    wall feasibility, dual simplex membership, and zero duality gap. -/
theorem checkFarkasWall_sound (w : FarkasWallWitness)
    (h : checkFarkasWall w = true) : SpecFarkasWall w := by
  simp only [checkFarkasWall, Bool.and_eq_true, Vec8.allNonnegb_iff, Vec8.allLeb_iff,
    ExactRat.eqb_iff_toRat, ExactRat.toRat_one] at h
  rcases h with ⟨⟨⟨⟨h1, h2⟩, h3⟩, h4⟩, h5⟩
  exact ⟨h1, h2, h3, h4, h5⟩

/-- Completeness of `checkFarkasWall`. -/
theorem checkFarkasWall_complete (w : FarkasWallWitness)
    (h : SpecFarkasWall w) : checkFarkasWall w = true := by
  rcases h with ⟨h1, h2, h3, h4, h5⟩
  simp only [checkFarkasWall, Bool.and_eq_true, Vec8.allNonnegb_iff, Vec8.allLeb_iff,
    ExactRat.eqb_iff_toRat, ExactRat.toRat_one]
  exact ⟨⟨⟨⟨h1, h2⟩, h3⟩, h4⟩, h5⟩

/-- **Weak Duality / Makespan Optimality Theorem**: if `checkFarkasWall w = true`,
    then EVERY feasible schedule obeying all 8 physical walls (`∀ i, w_i ≤ T`)
    must satisfy `T* ≤ T`. No schedule can beat `T*`. -/
theorem farkas_weak_duality_no_schedule_beats_tStar (w : FarkasWallWitness)
    (h : checkFarkasWall w = true) (T : Rat)
    (hFeas : ∀ i : Fin 8, (w.walls.get i).toRat ≤ T) :
    w.tStar.toRat ≤ T := by
  rcases checkFarkasWall_sound w h with ⟨_, hDualNN, hSum1, _, hDotEq⟩
  have h0 := rat_mul_le_mul_left (hDualNN ⟨0, by omega⟩) (hFeas ⟨0, by omega⟩)
  have h1 := rat_mul_le_mul_left (hDualNN ⟨1, by omega⟩) (hFeas ⟨1, by omega⟩)
  have h2 := rat_mul_le_mul_left (hDualNN ⟨2, by omega⟩) (hFeas ⟨2, by omega⟩)
  have h3 := rat_mul_le_mul_left (hDualNN ⟨3, by omega⟩) (hFeas ⟨3, by omega⟩)
  have h4 := rat_mul_le_mul_left (hDualNN ⟨4, by omega⟩) (hFeas ⟨4, by omega⟩)
  have h5 := rat_mul_le_mul_left (hDualNN ⟨5, by omega⟩) (hFeas ⟨5, by omega⟩)
  have h6 := rat_mul_le_mul_left (hDualNN ⟨6, by omega⟩) (hFeas ⟨6, by omega⟩)
  have h7 := rat_mul_le_mul_left (hDualNN ⟨7, by omega⟩) (hFeas ⟨7, by omega⟩)
  simp only [Vec8.get] at h0 h1 h2 h3 h4 h5 h6 h7
  rw [Vec8.sum_toRat] at hSum1
  rw [Vec8.dot_toRat] at hDotEq
  have h01 := rat_add_le_add h0 h1
  have h23 := rat_add_le_add h2 h3
  have h45 := rat_add_le_add h4 h5
  have h67 := rat_add_le_add h6 h7
  have h03 := rat_add_le_add h01 h23
  have h47 := rat_add_le_add h45 h67
  have hSumLe := rat_add_le_add h03 h47
  simp only [← Rat.add_mul] at hSumLe
  rw [hDotEq, hSum1, Rat.one_mul] at hSumLe
  exact hSumLe

/-- **UNSAT Refutation Corollary**: no feasible schedule can achieve `T < T*`. -/
theorem farkas_refutes_strictly_faster_schedule (w : FarkasWallWitness)
    (h : checkFarkasWall w = true) :
    ¬ ∃ T : Rat, (∀ i : Fin 8, (w.walls.get i).toRat ≤ T) ∧ T < w.tStar.toRat := by
  rintro ⟨T, hFeas, hBeat⟩
  have hlb := farkas_weak_duality_no_schedule_beats_tStar w h T hFeas
  grind

/-- **Exact Complementary Slackness**: for every wall `i ∈ Fin 8`,
    `y_i * (T* - w_i) = 0`. -/
theorem farkas_complementary_slackness (w : FarkasWallWitness)
    (h : checkFarkasWall w = true) (i : Fin 8) :
    (w.dual.get i).toRat * (w.tStar.toRat - (w.walls.get i).toRat) = 0 := by
  rcases checkFarkasWall_sound w h with ⟨_, hDualNN, hSum1, hWallsLe, hDotEq⟩
  have hnn : ∀ j : Fin 8,
      0 ≤ (w.dual.get j).toRat * (w.tStar.toRat - (w.walls.get j).toRat) := fun j =>
    rat_mul_nonneg (hDualNN j) (by have := hWallsLe j; grind)
  have p0 := hnn ⟨0, by omega⟩
  have p1 := hnn ⟨1, by omega⟩
  have p2 := hnn ⟨2, by omega⟩
  have p3 := hnn ⟨3, by omega⟩
  have p4 := hnn ⟨4, by omega⟩
  have p5 := hnn ⟨5, by omega⟩
  have p6 := hnn ⟨6, by omega⟩
  have p7 := hnn ⟨7, by omega⟩
  simp only [Vec8.get] at p0 p1 p2 p3 p4 p5 p6 p7
  rw [Vec8.sum_toRat] at hSum1
  rw [Vec8.dot_toRat] at hDotEq
  have p01 := rat_add_nonneg p0 p1
  have p23 := rat_add_nonneg p2 p3
  have p45 := rat_add_nonneg p4 p5
  have p67 := rat_add_nonneg p6 p7
  have p03 := rat_add_nonneg p01 p23
  have p47 := rat_add_nonneg p45 p67
  have hTotZero :
      ((w.dual.x0.toRat * (w.tStar.toRat - w.walls.x0.toRat) +
        w.dual.x1.toRat * (w.tStar.toRat - w.walls.x1.toRat)) +
       (w.dual.x2.toRat * (w.tStar.toRat - w.walls.x2.toRat) +
        w.dual.x3.toRat * (w.tStar.toRat - w.walls.x3.toRat))) +
      ((w.dual.x4.toRat * (w.tStar.toRat - w.walls.x4.toRat) +
        w.dual.x5.toRat * (w.tStar.toRat - w.walls.x5.toRat)) +
       (w.dual.x6.toRat * (w.tStar.toRat - w.walls.x6.toRat) +
        w.dual.x7.toRat * (w.tStar.toRat - w.walls.x7.toRat))) = 0 := by
    simp only [rat_mul_sub, rat_sub_add_sub, ← Rat.add_mul]
    rw [hSum1, hDotEq]
    grind
  have z03 := rat_sum_eq_zero_left p03 p47 hTotZero
  have z47 := rat_sum_eq_zero_right p03 p47 hTotZero
  have z01 := rat_sum_eq_zero_left p01 p23 z03
  have z23 := rat_sum_eq_zero_right p01 p23 z03
  have z45 := rat_sum_eq_zero_left p45 p67 z47
  have z67 := rat_sum_eq_zero_right p45 p67 z47
  rcases i with ⟨n, hn⟩
  match n, hn with
  | 0, _ => exact rat_sum_eq_zero_left p0 p1 z01
  | 1, _ => exact rat_sum_eq_zero_right p0 p1 z01
  | 2, _ => exact rat_sum_eq_zero_left p2 p3 z23
  | 3, _ => exact rat_sum_eq_zero_right p2 p3 z23
  | 4, _ => exact rat_sum_eq_zero_left p4 p5 z45
  | 5, _ => exact rat_sum_eq_zero_right p4 p5 z45
  | 6, _ => exact rat_sum_eq_zero_left p6 p7 z67
  | 7, _ => exact rat_sum_eq_zero_right p6 p7 z67
  | _ + 8, hn => omega

/-- **Inactive-Wall Zero Shadow Price**: any wall strictly below `T*` MUST have `y_i = 0`. -/
theorem farkas_inactive_wall_zero_dual (w : FarkasWallWitness)
    (h : checkFarkasWall w = true) (i : Fin 8)
    (hInactive : (w.walls.get i).toRat < w.tStar.toRat) :
    (w.dual.get i).toRat = 0 := by
  have hcs := farkas_complementary_slackness w h i
  have hpos : 0 < w.tStar.toRat - (w.walls.get i).toRat := by grind
  have h0 : (w.dual.get i).toRat * (w.tStar.toRat - (w.walls.get i).toRat) =
      0 * (w.tStar.toRat - (w.walls.get i).toRat) := by
    rw [hcs, Rat.zero_mul]
  exact (rat_scale_eq_iff (w.dual.get i).toRat 0 hpos).mp h0

/-- **Attaining Dominant Wall Theorem**: there exists a wall `i ∈ Fin 8` with
    strictly positive Farkas dual weight `y_i > 0` attaining `w_i = T*`. -/
theorem farkas_exists_attaining_dominant_wall (w : FarkasWallWitness)
    (h : checkFarkasWall w = true) :
    ∃ i : Fin 8, 0 < (w.dual.get i).toRat ∧ (w.walls.get i).toRat = w.tStar.toRat := by
  rcases checkFarkasWall_sound w h with ⟨_, _, hSum1, hWallsLe, _⟩
  rw [Vec8.sum_toRat] at hSum1
  have hPosEx : ∃ i : Fin 8, 0 < (w.dual.get i).toRat := by
    by_cases h0 : 0 < w.dual.x0.toRat
    · exact ⟨⟨0, by omega⟩, by simpa [Vec8.get] using h0⟩
    by_cases h1 : 0 < w.dual.x1.toRat
    · exact ⟨⟨1, by omega⟩, by simpa [Vec8.get] using h1⟩
    by_cases h2 : 0 < w.dual.x2.toRat
    · exact ⟨⟨2, by omega⟩, by simpa [Vec8.get] using h2⟩
    by_cases h3 : 0 < w.dual.x3.toRat
    · exact ⟨⟨3, by omega⟩, by simpa [Vec8.get] using h3⟩
    by_cases h4 : 0 < w.dual.x4.toRat
    · exact ⟨⟨4, by omega⟩, by simpa [Vec8.get] using h4⟩
    by_cases h5 : 0 < w.dual.x5.toRat
    · exact ⟨⟨5, by omega⟩, by simpa [Vec8.get] using h5⟩
    by_cases h6 : 0 < w.dual.x6.toRat
    · exact ⟨⟨6, by omega⟩, by simpa [Vec8.get] using h6⟩
    by_cases h7 : 0 < w.dual.x7.toRat
    · exact ⟨⟨7, by omega⟩, by simpa [Vec8.get] using h7⟩
    exfalso
    have d0 : w.dual.x0.toRat ≤ 0 := by grind
    have d1 : w.dual.x1.toRat ≤ 0 := by grind
    have d2 : w.dual.x2.toRat ≤ 0 := by grind
    have d3 : w.dual.x3.toRat ≤ 0 := by grind
    have d4 : w.dual.x4.toRat ≤ 0 := by grind
    have d5 : w.dual.x5.toRat ≤ 0 := by grind
    have d6 : w.dual.x6.toRat ≤ 0 := by grind
    have d7 : w.dual.x7.toRat ≤ 0 := by grind
    have d01 : w.dual.x0.toRat + w.dual.x1.toRat ≤ 0 := by
      have ha := rat_add_le_add d0 d1; grind
    have d23 : w.dual.x2.toRat + w.dual.x3.toRat ≤ 0 := by
      have ha := rat_add_le_add d2 d3; grind
    have d45 : w.dual.x4.toRat + w.dual.x5.toRat ≤ 0 := by
      have ha := rat_add_le_add d4 d5; grind
    have d67 : w.dual.x6.toRat + w.dual.x7.toRat ≤ 0 := by
      have ha := rat_add_le_add d6 d7; grind
    have d03 : (w.dual.x0.toRat + w.dual.x1.toRat) + (w.dual.x2.toRat + w.dual.x3.toRat) ≤ 0 := by
      have ha := rat_add_le_add d01 d23; grind
    have d47 : (w.dual.x4.toRat + w.dual.x5.toRat) + (w.dual.x6.toRat + w.dual.x7.toRat) ≤ 0 := by
      have ha := rat_add_le_add d45 d67; grind
    have dAll := rat_add_le_add d03 d47
    rw [hSum1] at dAll
    grind
  rcases hPosEx with ⟨i, hiPos⟩
  refine ⟨i, hiPos, ?_⟩
  have hle := hWallsLe i
  by_cases heq : (w.walls.get i).toRat = w.tStar.toRat
  · exact heq
  · exfalso
    have hlt : (w.walls.get i).toRat < w.tStar.toRat := by grind
    have h0 := farkas_inactive_wall_zero_dual w h i hlt
    grind

/-! ## Section 6: Certificate 3 — `ParetoSeparationWitness` -/

structure ParetoSeparationWitness where
  tierA : Nat
  tierB : Nat
  lA : ExactRat
  uA : ExactRat
  lB : ExactRat
  uB : ExactRat
  sepMargin : Option ExactRat := none
  deriving Repr

/-- Mathematical specification for strict same-tier interval separation. -/
def SpecParetoSeparation (w : ParetoSeparationWitness) : Prop :=
  w.tierA = w.tierB ∧
  0 ≤ w.lA.toRat ∧
  w.lA.toRat ≤ w.uA.toRat ∧
  w.uA.toRat < w.lB.toRat ∧
  w.lB.toRat ≤ w.uB.toRat ∧
  (∀ m : ExactRat, w.sepMargin = some m → m.toRat = w.lB.toRat - w.uA.toRat)

/-- Decidable executable checker for `ParetoSeparationWitness`. -/
def checkParetoSeparation (w : ParetoSeparationWitness) : Bool :=
  decide (w.tierA = w.tierB) &&
  ExactRat.zero.leb w.lA &&
  w.lA.leb w.uA &&
  w.uA.ltb w.lB &&
  w.lB.leb w.uB &&
  optCheck w.sepMargin (fun m => m.eqb (w.lB.sub w.uA))

/-- **Soundness Theorem 3 (`ParetoSeparation`)**: accepted witnesses satisfy
    same-tier alignment, `0 ≤ L_A ≤ U_A < L_B ≤ U_B`, and exact `sepMargin` parity. -/
theorem checkParetoSeparation_sound (w : ParetoSeparationWitness)
    (h : checkParetoSeparation w = true) : SpecParetoSeparation w := by
  simp only [checkParetoSeparation, Bool.and_eq_true, decide_eq_true_eq, optCheck_eq_true_iff,
    ExactRat.leb_iff_toRat, ExactRat.ltb_iff_toRat, ExactRat.eqb_iff_toRat,
    ExactRat.toRat_zero, ExactRat.toRat_sub] at h
  rcases h with ⟨⟨⟨⟨⟨h1, h2⟩, h3⟩, h4⟩, h5⟩, h6⟩
  exact ⟨h1, h2, h3, h4, h5, h6⟩

/-- Completeness of `checkParetoSeparation`. -/
theorem checkParetoSeparation_complete (w : ParetoSeparationWitness)
    (h : SpecParetoSeparation w) : checkParetoSeparation w = true := by
  rcases h with ⟨h1, h2, h3, h4, h5, h6⟩
  simp only [checkParetoSeparation, Bool.and_eq_true, decide_eq_true_eq, optCheck_eq_true_iff,
    ExactRat.leb_iff_toRat, ExactRat.ltb_iff_toRat, ExactRat.eqb_iff_toRat,
    ExactRat.toRat_zero, ExactRat.toRat_sub]
  exact ⟨⟨⟨⟨⟨h1, h2⟩, h3⟩, h4⟩, h5⟩, h6⟩

/-- **Implementation-Independent Dominance Theorem**: EVERY realization
    `x_A ∈ [L_A, U_A]` strictly beats EVERY realization `x_B ∈ [L_B, U_B]`. -/
theorem pareto_implementation_independent_dominance (w : ParetoSeparationWitness)
    (h : checkParetoSeparation w = true) (xA xB : Rat)
    (_hA1 : w.lA.toRat ≤ xA) (hA2 : xA ≤ w.uA.toRat)
    (hB1 : w.lB.toRat ≤ xB) (_hB2 : xB ≤ w.uB.toRat) :
    xA < xB := by
  rcases checkParetoSeparation_sound w h with ⟨_, _, _, hSep, _, _⟩
  grind

/-- Overlap rejection: any overlapping intervals (`L_B ≤ U_A`) are rejected. -/
theorem pareto_rejects_overlap (w : ParetoSeparationWitness)
    (hOverlap : w.lB.toRat ≤ w.uA.toRat) : checkParetoSeparation w = false := by
  cases h : checkParetoSeparation w
  · rfl
  · exfalso
    have hs := checkParetoSeparation_sound w h
    have hSep := hs.2.2.2.1
    grind

/-! ## Section 7: Certificate 4 — `QueuingStabilityWitness` (Stability + SNC) -/

structure QueuingStabilityWitness where
  arrivalRate : ExactRat    -- λ (arrival_rps, req/s)
  serviceCap : ExactRat     -- μ (service_cap_rps, req/s)
  sncArrivalRate : ExactRat -- ρ_arr (snc_arrival_rate, same units as sncBurst/sncRate, e.g. tok/s)
  tSrv : ExactRat           -- T_srv (snc_latency_s)
  sncBurst : ExactRat       -- σ (snc_burst)
  sncRate : ExactRat        -- R (snc_rate)
  sloDelay : ExactRat       -- D_slo (slo_delay_s)
  utilRho : Option ExactRat := none
  sncDelayBound : Option ExactRat := none
  sloHeadroom : Option ExactRat := none
  deriving Repr

/-- Mathematical specification for queuing stability (`ρ = λ/μ < 1`) and
    deterministic SNC delay bound (`T_srv + σ / R ≤ D_slo` with `0 ≤ ρ_arr ≤ R`
    in dimensionally matched SNC units), plus optional witness summary parity. -/
def SpecQueuingStability (w : QueuingStabilityWitness) : Prop :=
  0 ≤ w.arrivalRate.toRat ∧
  0 < w.serviceCap.toRat ∧
  w.arrivalRate.toRat < w.serviceCap.toRat ∧
  0 ≤ w.sncArrivalRate.toRat ∧
  0 ≤ w.tSrv.toRat ∧
  0 ≤ w.sncBurst.toRat ∧
  0 < w.sncRate.toRat ∧
  w.sncArrivalRate.toRat ≤ w.sncRate.toRat ∧
  w.tSrv.toRat + w.sncBurst.toRat / w.sncRate.toRat ≤ w.sloDelay.toRat ∧
  (∀ v : ExactRat, w.utilRho = some v → v.toRat = w.arrivalRate.toRat / w.serviceCap.toRat) ∧
  (∀ v : ExactRat, w.sncDelayBound = some v →
    v.toRat = w.tSrv.toRat + w.sncBurst.toRat / w.sncRate.toRat) ∧
  (∀ v : ExactRat, w.sloHeadroom = some v →
    v.toRat = w.sloDelay.toRat - (w.tSrv.toRat + w.sncBurst.toRat / w.sncRate.toRat))

/-- Decidable executable checker for `QueuingStabilityWitness`.
    Uses exact cross-multiplied inequalities with zero division in the checker. -/
def checkQueuingStability (w : QueuingStabilityWitness) : Bool :=
  ExactRat.zero.leb w.arrivalRate &&
  ExactRat.zero.ltb w.serviceCap &&
  w.arrivalRate.ltb w.serviceCap &&
  ExactRat.zero.leb w.sncArrivalRate &&
  ExactRat.zero.leb w.tSrv &&
  ExactRat.zero.leb w.sncBurst &&
  ExactRat.zero.ltb w.sncRate &&
  w.sncArrivalRate.leb w.sncRate &&
  ((w.tSrv.mul w.sncRate).add w.sncBurst).leb (w.sloDelay.mul w.sncRate) &&
  optCheck w.utilRho (fun v => (v.mul w.serviceCap).eqb w.arrivalRate) &&
  optCheck w.sncDelayBound (fun v => (v.mul w.sncRate).eqb ((w.tSrv.mul w.sncRate).add w.sncBurst)) &&
  optCheck w.sloHeadroom (fun v =>
    (((v.add w.tSrv).mul w.sncRate).add w.sncBurst).eqb (w.sloDelay.mul w.sncRate))

/-- **Soundness Theorem 4 (`QueuingStability`)**: accepted witnesses prove
    sub-unity queuing load, dimensionally exact SNC rate stability (`ρ_arr ≤ R`),
    exact deterministic SNC delay containment, and optional witness summary parity. -/
theorem checkQueuingStability_sound (w : QueuingStabilityWitness)
    (h : checkQueuingStability w = true) : SpecQueuingStability w := by
  simp only [checkQueuingStability, Bool.and_eq_true, optCheck_eq_true_iff,
    ExactRat.leb_iff_toRat, ExactRat.ltb_iff_toRat, ExactRat.eqb_iff_toRat,
    ExactRat.toRat_zero, ExactRat.toRat_add, ExactRat.toRat_mul] at h
  rcases h with ⟨⟨⟨⟨⟨⟨⟨⟨⟨⟨⟨h1, h2⟩, h3⟩, h4⟩, h5⟩, h6⟩, h7⟩, h8⟩, h9⟩, h10⟩, h11⟩, h12⟩
  have hDiv : w.sncBurst.toRat / w.sncRate.toRat ≤ w.sloDelay.toRat - w.tSrv.toRat := by
    apply (rat_div_le_iff w.sncBurst.toRat (w.sloDelay.toRat - w.tSrv.toRat) h7).mpr
    grind
  have hRho : ∀ v : ExactRat, w.utilRho = some v →
      v.toRat = w.arrivalRate.toRat / w.serviceCap.toRat := fun v hv =>
    (rat_eq_div_iff v.toRat w.arrivalRate.toRat h2).mpr (h10 v hv)
  have hDel : ∀ v : ExactRat, w.sncDelayBound = some v →
      v.toRat = w.tSrv.toRat + w.sncBurst.toRat / w.sncRate.toRat := fun v hv => by
    have heq := h11 v hv
    have hs : (v.toRat - w.tSrv.toRat) * w.sncRate.toRat = w.sncBurst.toRat := by grind
    have hd := (rat_eq_div_iff (v.toRat - w.tSrv.toRat) w.sncBurst.toRat h7).mpr hs
    grind
  have hHead : ∀ v : ExactRat, w.sloHeadroom = some v →
      v.toRat = w.sloDelay.toRat - (w.tSrv.toRat + w.sncBurst.toRat / w.sncRate.toRat) := fun v hv => by
    have heq := h12 v hv
    have hs : (w.sloDelay.toRat - v.toRat - w.tSrv.toRat) * w.sncRate.toRat = w.sncBurst.toRat := by
      grind
    have hd := (rat_eq_div_iff (w.sloDelay.toRat - v.toRat - w.tSrv.toRat) w.sncBurst.toRat h7).mpr hs
    grind
  exact ⟨h1, h2, h3, h4, h5, h6, h7, h8, by grind, hRho, hDel, hHead⟩

/-- Completeness of `checkQueuingStability`. -/
theorem checkQueuingStability_complete (w : QueuingStabilityWitness)
    (h : SpecQueuingStability w) : checkQueuingStability w = true := by
  rcases h with ⟨h1, h2, h3, h4, h5, h6, h7, h8, h9, h10, h11, h12⟩
  have hMul : w.tSrv.toRat * w.sncRate.toRat + w.sncBurst.toRat ≤
      w.sloDelay.toRat * w.sncRate.toRat := by
    have hDiv : w.sncBurst.toRat / w.sncRate.toRat ≤ w.sloDelay.toRat - w.tSrv.toRat := by grind
    have hScaled := (rat_div_le_iff w.sncBurst.toRat (w.sloDelay.toRat - w.tSrv.toRat) h7).mp hDiv
    grind
  have hRho : ∀ v : ExactRat, w.utilRho = some v →
      v.toRat * w.serviceCap.toRat = w.arrivalRate.toRat := fun v hv =>
    (rat_eq_div_iff v.toRat w.arrivalRate.toRat h2).mp (h10 v hv)
  have hDel : ∀ v : ExactRat, w.sncDelayBound = some v →
      v.toRat * w.sncRate.toRat = w.tSrv.toRat * w.sncRate.toRat + w.sncBurst.toRat := fun v hv => by
    have hEq := h11 v hv
    have hs : (v.toRat - w.tSrv.toRat) * w.sncRate.toRat = w.sncBurst.toRat :=
      (rat_eq_div_iff (v.toRat - w.tSrv.toRat) w.sncBurst.toRat h7).mp (by grind)
    grind
  have hHead : ∀ v : ExactRat, w.sloHeadroom = some v →
      (v.toRat + w.tSrv.toRat) * w.sncRate.toRat + w.sncBurst.toRat =
        w.sloDelay.toRat * w.sncRate.toRat := fun v hv => by
    have hEq := h12 v hv
    have hs : (w.sloDelay.toRat - v.toRat - w.tSrv.toRat) * w.sncRate.toRat = w.sncBurst.toRat :=
      (rat_eq_div_iff (w.sloDelay.toRat - v.toRat - w.tSrv.toRat) w.sncBurst.toRat h7).mp (by grind)
    grind
  simp only [checkQueuingStability, Bool.and_eq_true, optCheck_eq_true_iff,
    ExactRat.leb_iff_toRat, ExactRat.ltb_iff_toRat, ExactRat.eqb_iff_toRat,
    ExactRat.toRat_zero, ExactRat.toRat_add, ExactRat.toRat_mul]
  exact ⟨⟨⟨⟨⟨⟨⟨⟨⟨⟨⟨h1, h2⟩, h3⟩, h4⟩, h5⟩, h6⟩, h7⟩, h8⟩, hMul⟩, hRho⟩, hDel⟩, hHead⟩

/-- Utilization stability corollary: `0 ≤ ρ < 1` where `ρ = λ / μ`. -/
theorem queuing_utilization_sub_unity (w : QueuingStabilityWitness)
    (h : checkQueuingStability w = true) :
    0 ≤ w.arrivalRate.toRat / w.serviceCap.toRat ∧
    w.arrivalRate.toRat / w.serviceCap.toRat < 1 := by
  rcases checkQueuingStability_sound w h with ⟨hLam, hMu, hStab, _, _, _, _, _, _, _, _, _⟩
  refine ⟨rat_div_nonneg hLam hMu, ?_⟩
  apply (rat_div_lt_iff w.arrivalRate.toRat 1 hMu).mpr
  grind

/-- Network Calculus horizontal-deviation envelope theorem: for every time `t ≥ 0`,
    token-bucket arrival curve `α(t) = σ + ρ_arr * t` is dominated by the shifted
    rate-latency service curve `β(t + D_slo) = R * (t + D_slo - T_srv)`. -/
theorem queuing_snc_envelope_dominates (w : QueuingStabilityWitness)
    (h : checkQueuingStability w = true) (t : Rat) (ht : 0 ≤ t) :
    w.sncBurst.toRat + w.sncArrivalRate.toRat * t ≤
      w.sncRate.toRat * (t + w.sloDelay.toRat - w.tSrv.toRat) := by
  rcases checkQueuingStability_sound w h with ⟨_, _, _, _, _, _, hR, hArrR, hDelay, _, _, _⟩
  have h1 : w.sncArrivalRate.toRat * t ≤ w.sncRate.toRat * t :=
    Rat.mul_le_mul_of_nonneg_right hArrR ht
  have h2 : w.sncBurst.toRat ≤ (w.sloDelay.toRat - w.tSrv.toRat) * w.sncRate.toRat :=
    (rat_div_le_iff w.sncBurst.toRat (w.sloDelay.toRat - w.tSrv.toRat) hR).mp (by grind)
  grind

/-- Unstable queue rejection (`λ ≥ μ` is always rejected). -/
theorem queuing_rejects_unstable (w : QueuingStabilityWitness)
    (hUnstable : w.serviceCap.toRat ≤ w.arrivalRate.toRat) :
    checkQueuingStability w = false := by
  cases h : checkQueuingStability w
  · rfl
  · exfalso
    have hs := checkQueuingStability_sound w h
    have hlt := hs.2.2.1
    grind

/-- SNC rate instability rejection (`ρ_arr > R` is always rejected). -/
theorem queuing_rejects_snc_rate_exceeded (w : QueuingStabilityWitness)
    (hExceed : w.sncRate.toRat < w.sncArrivalRate.toRat) :
    checkQueuingStability w = false := by
  cases h : checkQueuingStability w
  · rfl
  · exfalso
    rcases checkQueuingStability_sound w h with ⟨_, _, _, _, _, _, _, hArrR, _, _, _, _⟩
    grind

/-! ## Section 8: Certificate 5 — `ErrorBudgetWitness` -/

structure ErrorBudgetWitness where
  achievedEps : ExactRat
  tolEps : ExactRat
  peakMag : ExactRat
  maxNormal : ExactRat
  epsMargin : Option ExactRat := none
  rangeMargin : Option ExactRat := none
  deriving Repr

/-- Mathematical specification for numerical error budget & dynamic-range containment. -/
def SpecErrorBudget (w : ErrorBudgetWitness) : Prop :=
  0 ≤ w.achievedEps.toRat ∧
  w.achievedEps.toRat ≤ w.tolEps.toRat ∧
  0 ≤ w.peakMag.toRat ∧
  0 < w.maxNormal.toRat ∧
  w.peakMag.toRat ≤ w.maxNormal.toRat ∧
  (∀ v : ExactRat, w.epsMargin = some v → v.toRat = w.tolEps.toRat - w.achievedEps.toRat) ∧
  (∀ v : ExactRat, w.rangeMargin = some v → v.toRat = w.maxNormal.toRat - w.peakMag.toRat)

/-- Decidable executable checker for `ErrorBudgetWitness`. -/
def checkErrorBudget (w : ErrorBudgetWitness) : Bool :=
  ExactRat.zero.leb w.achievedEps &&
  w.achievedEps.leb w.tolEps &&
  ExactRat.zero.leb w.peakMag &&
  ExactRat.zero.ltb w.maxNormal &&
  w.peakMag.leb w.maxNormal &&
  optCheck w.epsMargin (fun v => v.eqb (w.tolEps.sub w.achievedEps)) &&
  optCheck w.rangeMargin (fun v => v.eqb (w.maxNormal.sub w.peakMag))

/-- **Soundness Theorem 5 (`ErrorBudget`)**: accepted witnesses satisfy error
    tolerance, overflow-free dynamic-range containment, and optional margin parity. -/
theorem checkErrorBudget_sound (w : ErrorBudgetWitness)
    (h : checkErrorBudget w = true) : SpecErrorBudget w := by
  simp only [checkErrorBudget, Bool.and_eq_true, optCheck_eq_true_iff, ExactRat.leb_iff_toRat,
    ExactRat.ltb_iff_toRat, ExactRat.eqb_iff_toRat, ExactRat.toRat_zero, ExactRat.toRat_sub] at h
  rcases h with ⟨⟨⟨⟨⟨⟨h1, h2⟩, h3⟩, h4⟩, h5⟩, h6⟩, h7⟩
  exact ⟨h1, h2, h3, h4, h5, h6, h7⟩

/-- Completeness of `checkErrorBudget`. -/
theorem checkErrorBudget_complete (w : ErrorBudgetWitness)
    (h : SpecErrorBudget w) : checkErrorBudget w = true := by
  rcases h with ⟨h1, h2, h3, h4, h5, h6, h7⟩
  simp only [checkErrorBudget, Bool.and_eq_true, optCheck_eq_true_iff, ExactRat.leb_iff_toRat,
    ExactRat.ltb_iff_toRat, ExactRat.eqb_iff_toRat, ExactRat.toRat_zero, ExactRat.toRat_sub]
  exact ⟨⟨⟨⟨⟨⟨h1, h2⟩, h3⟩, h4⟩, h5⟩, h6⟩, h7⟩

/-- Safety margins and dynamic-range containment corollary: any value within
    `peak_mag` stays strictly inside finite normal range `max_normal`. -/
theorem errorBudget_margins_and_containment (w : ErrorBudgetWitness)
    (h : checkErrorBudget w = true) :
    0 ≤ w.tolEps.toRat - w.achievedEps.toRat ∧
    0 ≤ w.maxNormal.toRat - w.peakMag.toRat ∧
    ∀ v : Rat, v.abs ≤ w.peakMag.toRat → v.abs ≤ w.maxNormal.toRat := by
  rcases checkErrorBudget_sound w h with ⟨_, hEps, _, _, hMag, _, _⟩
  exact ⟨by grind, by grind, fun _ hv => by grind⟩

/-! ## Section 9: Certificate 6 — `ScheduleGapWitness` -/

structure ScheduleGapWitness where
  ub : ExactRat
  lb : ExactRat
  maxGapFrac : ExactRat
  absGap : Option ExactRat := none
  relGapFrac : Option ExactRat := none
  deriving Repr

/-- Mathematical specification for a certified schedule optimality gap:
    `0 < lb ≤ ub`, `0 ≤ max_gap_frac`, `(ub - lb) / lb ≤ max_gap_frac`, and
    optional `absGap` / `relGapFrac` witness summary parity. -/
def SpecScheduleGap (w : ScheduleGapWitness) : Prop :=
  0 < w.lb.toRat ∧
  w.lb.toRat ≤ w.ub.toRat ∧
  0 ≤ w.maxGapFrac.toRat ∧
  (w.ub.toRat - w.lb.toRat) / w.lb.toRat ≤ w.maxGapFrac.toRat ∧
  (∀ v : ExactRat, w.absGap = some v → v.toRat = w.ub.toRat - w.lb.toRat) ∧
  (∀ v : ExactRat, w.relGapFrac = some v → v.toRat = (w.ub.toRat - w.lb.toRat) / w.lb.toRat)

/-- Decidable executable checker for `ScheduleGapWitness`. -/
def checkScheduleGap (w : ScheduleGapWitness) : Bool :=
  ExactRat.zero.ltb w.lb &&
  w.lb.leb w.ub &&
  ExactRat.zero.leb w.maxGapFrac &&
  (w.ub.sub w.lb).leb (w.maxGapFrac.mul w.lb) &&
  optCheck w.absGap (fun v => v.eqb (w.ub.sub w.lb)) &&
  optCheck w.relGapFrac (fun v => (v.mul w.lb).eqb (w.ub.sub w.lb))

/-- **Soundness Theorem 6 (`ScheduleGap`)**: accepted witnesses certify sound
    `lb ≤ ub`, exact relative gap bound `(ub - lb) / lb ≤ max_gap_frac`, and
    optional witness summary parity. -/
theorem checkScheduleGap_sound (w : ScheduleGapWitness)
    (h : checkScheduleGap w = true) : SpecScheduleGap w := by
  simp only [checkScheduleGap, Bool.and_eq_true, optCheck_eq_true_iff, ExactRat.leb_iff_toRat,
    ExactRat.ltb_iff_toRat, ExactRat.eqb_iff_toRat, ExactRat.toRat_zero,
    ExactRat.toRat_sub, ExactRat.toRat_mul] at h
  rcases h with ⟨⟨⟨⟨⟨h1, h2⟩, h3⟩, h4⟩, h5⟩, h6⟩
  have hDiv : (w.ub.toRat - w.lb.toRat) / w.lb.toRat ≤ w.maxGapFrac.toRat :=
    (rat_div_le_iff (w.ub.toRat - w.lb.toRat) w.maxGapFrac.toRat h1).mpr h4
  have hRel : ∀ v : ExactRat, w.relGapFrac = some v →
      v.toRat = (w.ub.toRat - w.lb.toRat) / w.lb.toRat := fun v hv =>
    (rat_eq_div_iff v.toRat (w.ub.toRat - w.lb.toRat) h1).mpr (h6 v hv)
  exact ⟨h1, h2, h3, hDiv, h5, hRel⟩

/-- Completeness of `checkScheduleGap`. -/
theorem checkScheduleGap_complete (w : ScheduleGapWitness)
    (h : SpecScheduleGap w) : checkScheduleGap w = true := by
  rcases h with ⟨h1, h2, h3, h4, h5, h6⟩
  have hMul : w.ub.toRat - w.lb.toRat ≤ w.maxGapFrac.toRat * w.lb.toRat :=
    (rat_div_le_iff (w.ub.toRat - w.lb.toRat) w.maxGapFrac.toRat h1).mp h4
  have hRel : ∀ v : ExactRat, w.relGapFrac = some v →
      v.toRat * w.lb.toRat = w.ub.toRat - w.lb.toRat := fun v hv =>
    (rat_eq_div_iff v.toRat (w.ub.toRat - w.lb.toRat) h1).mp (h6 v hv)
  simp only [checkScheduleGap, Bool.and_eq_true, optCheck_eq_true_iff, ExactRat.leb_iff_toRat,
    ExactRat.ltb_iff_toRat, ExactRat.eqb_iff_toRat, ExactRat.toRat_zero,
    ExactRat.toRat_sub, ExactRat.toRat_mul]
  exact ⟨⟨⟨⟨⟨h1, h2⟩, h3⟩, hMul⟩, h5⟩, hRel⟩

/-- Approximation ratio (`ub / lb ≤ 1 + max_gap_frac`) and MIP gap
    (`(ub - lb) / ub ≤ max_gap_frac`) corollary. -/
theorem scheduleGap_ratio_and_mip_bounds (w : ScheduleGapWitness)
    (h : checkScheduleGap w = true) :
    w.ub.toRat / w.lb.toRat ≤ 1 + w.maxGapFrac.toRat ∧
    (w.ub.toRat - w.lb.toRat) / w.ub.toRat ≤ w.maxGapFrac.toRat := by
  rcases checkScheduleGap_sound w h with ⟨hLbPos, hLbUb, _, hRelGap, _, _⟩
  have hRatio : w.ub.toRat / w.lb.toRat ≤ 1 + w.maxGapFrac.toRat := by
    apply (rat_div_le_iff w.ub.toRat (1 + w.maxGapFrac.toRat) hLbPos).mpr
    have hMul := (rat_div_le_iff (w.ub.toRat - w.lb.toRat) w.maxGapFrac.toRat hLbPos).mp hRelGap
    grind
  have hMip : (w.ub.toRat - w.lb.toRat) / w.ub.toRat ≤ w.maxGapFrac.toRat := by
    have hDiffNN : 0 ≤ w.ub.toRat - w.lb.toRat := by grind
    have hMono := rat_div_le_div_of_denom_le hDiffNN hLbPos hLbUb
    grind
  exact ⟨hRatio, hMip⟩

/-! ## Section 9B: Certificate Kinds 7–9 (Exact-Rational Lower-Bound Floors) -/

private theorem natCast_intCast_rat (n : Nat) : (((n : Int) : Rat)) = (n : Rat) :=
  rfl

/-! ### Kind 7: `gemm_hk_floor` (Zero-`sqrt` Loomis-Whitney / Hong-Kung Square-Law Floor) -/

structure GemmHkFloorWitness where
  mMem : ExactRat
  work : ExactRat
  bA : ExactRat
  bB : ExactRat
  bC : ExactRat
  qComp : ExactRat
  qHk : ExactRat
  qClaim : ExactRat
  bw : ExactRat
  tClaim : ExactRat
  dimM : Option Nat := none
  dimN : Option Nat := none
  dimK : Option Nat := none
  batch : Option Nat := none
  aSharedBatch : Bool := false
  bSharedBatch : Bool := false
  outputMaterialized : Bool := true
  aliasedAb : Bool := false
  coldStart : Bool := true
  deriving Repr

private def gemmDoubleBcast (w : GemmHkFloorWitness) : Bool :=
  w.aSharedBatch && w.bSharedBatch && decide (1 < w.batch.getD 1)

def SpecGemmPreconditions (w : GemmHkFloorWitness) : Prop :=
  w.outputMaterialized = true ∧
  w.aliasedAb = false ∧
  w.coldStart = true ∧
  (if gemmDoubleBcast w = true then
    match w.dimM, w.dimN, w.dimK with
    | some m, some n, some k => w.work.toRat ≤ ((m * n * k : Nat) : Rat)
    | _, _, _ => False
   else
    match w.dimM, w.dimN, w.dimK with
    | some m, some n, some k => w.work.toRat ≤ ((w.batch.getD 1 * m * n * k : Nat) : Rat)
    | _, _, _ => True)

def checkGemmPreconditions (w : GemmHkFloorWitness) : Bool :=
  let workOk :=
    if gemmDoubleBcast w then
      match w.dimM, w.dimN, w.dimK with
      | some m, some n, some k => w.work.leb (ExactRat.ofInt ((m * n * k : Nat) : Int))
      | _, _, _ => false
    else
      match w.dimM, w.dimN, w.dimK with
      | some m, some n, some k =>
        w.work.leb (ExactRat.ofInt ((w.batch.getD 1 * m * n * k : Nat) : Int))
      | _, _, _ => true
  w.outputMaterialized && (!w.aliasedAb) && w.coldStart && workOk

private theorem checkGemmPreconditions_iff (w : GemmHkFloorWitness) :
    checkGemmPreconditions w = true ↔ SpecGemmPreconditions w := by
  unfold checkGemmPreconditions SpecGemmPreconditions
  cases hD : gemmDoubleBcast w <;> cases w.dimM <;> cases w.dimN <;> cases w.dimK <;>
    simp [Bool.and_eq_true, ExactRat.leb_iff_toRat,
      ExactRat.toRat_ofInt, natCast_intCast_rat, and_assoc]

/-- Mathematical specification for `gemm_hk_floor`:
    certifies both compulsory (`qComp`), zero-`sqrt` cold-start Loomis-Whitney
    (`M * qHk^2 ≤ 4 * bA * bB * bC * W^2`), optional contraction preconditions
    (rejecting double-broadcast batch overcounts, unmaterialized/aliased/warm violations),
    and `tClaim ≤ qClaim / bw`. -/
def SpecGemmHkFloor (w : GemmHkFloorWitness) : Prop :=
  0 < w.mMem.toRat ∧
  0 ≤ w.work.toRat ∧
  0 < w.bA.toRat ∧
  0 < w.bB.toRat ∧
  0 < w.bC.toRat ∧
  0 ≤ w.qComp.toRat ∧
  0 ≤ w.qHk.toRat ∧
  0 ≤ w.qClaim.toRat ∧
  0 < w.bw.toRat ∧
  0 ≤ w.tClaim.toRat ∧
  w.mMem.toRat * (w.qHk.toRat * w.qHk.toRat) ≤
    4 * (w.bA.toRat * w.bB.toRat * w.bC.toRat) * (w.work.toRat * w.work.toRat) ∧
  (w.qClaim.toRat ≤ w.qComp.toRat ∨ w.qClaim.toRat ≤ w.qHk.toRat) ∧
  w.tClaim.toRat ≤ w.qClaim.toRat / w.bw.toRat ∧
  SpecGemmPreconditions w

def checkGemmHkFloor (w : GemmHkFloorWitness) : Bool :=
  let lhs := w.mMem.mul (w.qHk.mul w.qHk)
  let rhs := (ExactRat.ofInt 4).mul (((w.bA.mul w.bB).mul w.bC).mul (w.work.mul w.work))
  ExactRat.zero.ltb w.mMem &&
  ExactRat.zero.leb w.work &&
  ExactRat.zero.ltb w.bA &&
  ExactRat.zero.ltb w.bB &&
  ExactRat.zero.ltb w.bC &&
  ExactRat.zero.leb w.qComp &&
  ExactRat.zero.leb w.qHk &&
  ExactRat.zero.leb w.qClaim &&
  ExactRat.zero.ltb w.bw &&
  ExactRat.zero.leb w.tClaim &&
  lhs.leb rhs &&
  (w.qClaim.leb w.qComp || w.qClaim.leb w.qHk) &&
  (w.tClaim.mul w.bw).leb w.qClaim &&
  checkGemmPreconditions w

theorem checkGemmHkFloor_sound (w : GemmHkFloorWitness)
    (h : checkGemmHkFloor w = true) : SpecGemmHkFloor w := by
  simp only [checkGemmHkFloor, Bool.and_eq_true, Bool.or_eq_true, ExactRat.leb_iff_toRat,
    ExactRat.ltb_iff_toRat, ExactRat.toRat_zero, ExactRat.toRat_ofInt, ExactRat.toRat_mul] at h
  rcases h with ⟨⟨⟨⟨⟨⟨⟨⟨⟨⟨⟨⟨⟨h1, h2⟩, h3⟩, h4⟩, h5⟩, h6⟩, h7⟩, h8⟩, h9⟩, h10⟩, h11⟩, h12⟩, h13⟩, h14⟩
  have hTime : w.tClaim.toRat ≤ w.qClaim.toRat / w.bw.toRat :=
    (rat_div_le_iff w.tClaim.toRat (w.qClaim.toRat / w.bw.toRat) h9) |> fun _ => by
      have := (rat_scale_le_iff w.tClaim.toRat (w.qClaim.toRat / w.bw.toRat) h9).mp
      rw [rat_div_mul_cancel w.qClaim.toRat (by grind)] at this
      exact this h13
  have hSq : w.mMem.toRat * (w.qHk.toRat * w.qHk.toRat) ≤
      4 * (w.bA.toRat * w.bB.toRat * w.bC.toRat) * (w.work.toRat * w.work.toRat) := by
    have h4 : ((4 : Int) : Rat) = (4 : Rat) := rfl
    rw [h4] at h11
    grind
  exact ⟨h1, h2, h3, h4, h5, h6, h7, h8, h9, h10, hSq, h12, hTime, (checkGemmPreconditions_iff w).mp h14⟩

theorem checkGemmHkFloor_complete (w : GemmHkFloorWitness)
    (h : SpecGemmHkFloor w) : checkGemmHkFloor w = true := by
  rcases h with ⟨h1, h2, h3, h4, h5, h6, h7, h8, h9, h10, h11, h12, h13, h14⟩
  have hTimeMul : w.tClaim.toRat * w.bw.toRat ≤ w.qClaim.toRat := by
    have := (rat_scale_le_iff w.tClaim.toRat (w.qClaim.toRat / w.bw.toRat) h9).mpr h13
    rw [rat_div_mul_cancel w.qClaim.toRat (by grind)] at this
    exact this
  have hSq : w.mMem.toRat * (w.qHk.toRat * w.qHk.toRat) ≤
      ((4 : Int) : Rat) * (w.bA.toRat * w.bB.toRat * w.bC.toRat * (w.work.toRat * w.work.toRat)) := by
    have h4 : ((4 : Int) : Rat) = (4 : Rat) := rfl
    rw [h4]
    grind
  have hPre : checkGemmPreconditions w = true := (checkGemmPreconditions_iff w).mpr h14
  simp only [checkGemmHkFloor, Bool.and_eq_true, Bool.or_eq_true, ExactRat.leb_iff_toRat,
    ExactRat.ltb_iff_toRat, ExactRat.toRat_zero, ExactRat.toRat_ofInt, ExactRat.toRat_mul]
  exact ⟨⟨⟨⟨⟨⟨⟨⟨⟨⟨⟨⟨⟨h1, h2⟩, h3⟩, h4⟩, h5⟩, h6⟩, h7⟩, h8⟩, h9⟩, h10⟩, hSq⟩, h12⟩, hTimeMul⟩, hPre⟩

/-- **Physical Soundness Corollary (`gemmHkFloor_physical_sound`)**:
    Any schedule moving `qTrue ≥ 0` bytes obeying both compulsory and Loomis-Whitney
    square-law bounds and taking `tTrue ≥ qTrue / bw` cannot beat `w.tClaim`. -/
theorem gemmHkFloor_physical_sound (w : GemmHkFloorWitness)
    (h : checkGemmHkFloor w = true) {qTrue tTrue : Rat}
    (hqNN : 0 ≤ qTrue) (hComp : w.qComp.toRat ≤ qTrue)
    (hLW : 4 * (w.bA.toRat * w.bB.toRat * w.bC.toRat) * (w.work.toRat * w.work.toRat) ≤
           w.mMem.toRat * (qTrue * qTrue))
    (hTime : qTrue / w.bw.toRat ≤ tTrue) :
    w.tClaim.toRat ≤ tTrue := by
  rcases checkGemmHkFloor_sound w h with ⟨hM, _, _, _, _, _, hqHkNN, _, hBw, _, hSq, hOr, hT, _⟩
  have hQle : w.qClaim.toRat ≤ qTrue := by
    cases hOr with
    | inl hc => grind
    | inr hhk =>
      have hMsq : w.mMem.toRat * (w.qHk.toRat * w.qHk.toRat) ≤ w.mMem.toRat * (qTrue * qTrue) := by
        grind
      have hSqLe : w.qHk.toRat * w.qHk.toRat ≤ qTrue * qTrue := by
        have h1 : (w.qHk.toRat * w.qHk.toRat) * w.mMem.toRat ≤ (qTrue * qTrue) * w.mMem.toRat := by
          grind
        exact (rat_scale_le_iff _ _ hM).mp h1
      have hHkLe : w.qHk.toRat ≤ qTrue := by
        by_cases hle : w.qHk.toRat ≤ qTrue
        · exact hle
        · have hlt : qTrue < w.qHk.toRat := by grind
          have hpos : 0 < w.qHk.toRat - qTrue := by grind
          have hsum : 0 < w.qHk.toRat + qTrue := by grind
          have hdiff : 0 < (w.qHk.toRat - qTrue) * (w.qHk.toRat + qTrue) := rat_mul_pos hpos hsum
          grind
      grind
  have hDivLe : w.qClaim.toRat / w.bw.toRat ≤ qTrue / w.bw.toRat := by
    apply (rat_scale_le_iff _ _ hBw).mp
    rw [rat_div_mul_cancel _ (by grind), rat_div_mul_cancel _ (by grind)]
    exact hQle
  grind

/-! ### Kind 8: `ktier_aligned_floor` (Cache-Line-Aligned K-Tier Floor) -/

structure KTierAlignedFloorWitness where
  qRaw : ExactRat
  lineBytes : ExactRat
  kLines : Nat
  qAligned : ExactRat
  bw : ExactRat
  tClaim : ExactRat
  deriving Repr

def SpecKTierAlignedFloor (w : KTierAlignedFloorWitness) : Prop :=
  0 ≤ w.qRaw.toRat ∧
  0 < w.lineBytes.toRat ∧
  0 < w.bw.toRat ∧
  0 ≤ w.tClaim.toRat ∧
  ((w.qRaw.toRat = 0 ∧ w.kLines = 0) ∨
   (0 < w.qRaw.toRat ∧ 0 < w.kLines ∧
    ((w.kLines - 1 : Nat) : Rat) * w.lineBytes.toRat < w.qRaw.toRat ∧
    w.qRaw.toRat ≤ (w.kLines : Rat) * w.lineBytes.toRat)) ∧
  w.qAligned.toRat = (w.kLines : Rat) * w.lineBytes.toRat ∧
  w.tClaim.toRat ≤ w.qAligned.toRat / w.bw.toRat

def checkKTierAlignedFloor (w : KTierAlignedFloorWitness) : Bool :=
  let kRat := ExactRat.ofInt (w.kLines : Int)
  let kPrevRat := ExactRat.ofInt ((w.kLines - 1 : Nat) : Int)
  let ceilOk :=
    (w.qRaw.eqb ExactRat.zero && decide (w.kLines = 0)) ||
    (ExactRat.zero.ltb w.qRaw && decide (0 < w.kLines) &&
      (kPrevRat.mul w.lineBytes).ltb w.qRaw && w.qRaw.leb (kRat.mul w.lineBytes))
  ExactRat.zero.leb w.qRaw &&
  ExactRat.zero.ltb w.lineBytes &&
  ExactRat.zero.ltb w.bw &&
  ExactRat.zero.leb w.tClaim &&
  ceilOk &&
  w.qAligned.eqb (kRat.mul w.lineBytes) &&
  (w.tClaim.mul w.bw).leb w.qAligned

theorem checkKTierAlignedFloor_sound (w : KTierAlignedFloorWitness)
    (h : checkKTierAlignedFloor w = true) : SpecKTierAlignedFloor w := by
  simp only [checkKTierAlignedFloor, Bool.and_eq_true, Bool.or_eq_true, decide_eq_true_eq,
    ExactRat.leb_iff_toRat, ExactRat.ltb_iff_toRat, ExactRat.eqb_iff_toRat, ExactRat.toRat_zero,
    ExactRat.toRat_ofInt, ExactRat.toRat_mul, natCast_intCast_rat] at h
  rcases h with ⟨⟨⟨⟨⟨⟨h1, h2⟩, h3⟩, h4⟩, h5⟩, h6⟩, h7⟩
  have hCeil :
      (w.qRaw.toRat = 0 ∧ w.kLines = 0) ∨
      (0 < w.qRaw.toRat ∧ 0 < w.kLines ∧
       ((w.kLines - 1 : Nat) : Rat) * w.lineBytes.toRat < w.qRaw.toRat ∧
       w.qRaw.toRat ≤ (w.kLines : Rat) * w.lineBytes.toRat) := by
    cases h5 with
    | inl h0 => exact Or.inl h0
    | inr hp => rcases hp with ⟨⟨⟨ha, hb⟩, hc⟩, hd⟩; exact Or.inr ⟨ha, hb, hc, hd⟩
  have hTime : w.tClaim.toRat ≤ w.qAligned.toRat / w.bw.toRat := by
    have := (rat_scale_le_iff w.tClaim.toRat (w.qAligned.toRat / w.bw.toRat) h3).mp
    rw [rat_div_mul_cancel w.qAligned.toRat (by grind)] at this
    exact this h7
  exact ⟨h1, h2, h3, h4, hCeil, h6, hTime⟩

theorem checkKTierAlignedFloor_complete (w : KTierAlignedFloorWitness)
    (h : SpecKTierAlignedFloor w) : checkKTierAlignedFloor w = true := by
  rcases h with ⟨h1, h2, h3, h4, h5, h6, h7⟩
  have hTimeMul : w.tClaim.toRat * w.bw.toRat ≤ w.qAligned.toRat := by
    have := (rat_scale_le_iff w.tClaim.toRat (w.qAligned.toRat / w.bw.toRat) h3).mpr h7
    rw [rat_div_mul_cancel w.qAligned.toRat (by grind)] at this
    exact this
  simp only [checkKTierAlignedFloor, Bool.and_eq_true, Bool.or_eq_true, decide_eq_true_eq,
    ExactRat.leb_iff_toRat, ExactRat.ltb_iff_toRat, ExactRat.eqb_iff_toRat, ExactRat.toRat_zero,
    ExactRat.toRat_ofInt, ExactRat.toRat_mul, natCast_intCast_rat]
  refine ⟨⟨⟨⟨⟨⟨h1, h2⟩, h3⟩, h4⟩, ?_⟩, h6⟩, hTimeMul⟩
  cases h5 with
  | inl h0 => exact Or.inl h0
  | inr hp => rcases hp with ⟨ha, hb, hc, hd⟩; exact Or.inr ⟨⟨⟨ha, hb⟩, hc⟩, hd⟩

/-- **Physical Soundness Corollary (`ktierAlignedFloor_physical_sound`)**:
    Any physical trace transferring `nLines` cache lines of width `L` covering `qRaw`
    cannot transfer fewer than `kLines` lines nor beat `w.tClaim`. -/
theorem ktierAlignedFloor_physical_sound (w : KTierAlignedFloorWitness)
    (h : checkKTierAlignedFloor w = true) {nLines : Nat} {tTrue : Rat}
    (hCover : w.qRaw.toRat ≤ (nLines : Rat) * w.lineBytes.toRat)
    (hTime : ((nLines : Rat) * w.lineBytes.toRat) / w.bw.toRat ≤ tTrue) :
    w.kLines ≤ nLines ∧ w.tClaim.toRat ≤ tTrue := by
  rcases checkKTierAlignedFloor_sound w h with ⟨_, hL, hBw, _, hCeil, hAlign, hT⟩
  have hkLe : w.kLines ≤ nLines := by
    cases hCeil with
    | inl h0 => omega
    | inr hp =>
      rcases hp with ⟨_, hkPos, hPrevLt, _⟩
      by_cases hle : w.kLines ≤ nLines
      · exact hle
      · have hNat : nLines ≤ w.kLines - 1 := by omega
        have hRat : (nLines : Rat) ≤ ((w.kLines - 1 : Nat) : Rat) := by
          rw [← natCast_intCast_rat, ← natCast_intCast_rat, rat_ofInt_le]
          omega
        have hMul : (nLines : Rat) * w.lineBytes.toRat ≤
            ((w.kLines - 1 : Nat) : Rat) * w.lineBytes.toRat :=
          Rat.mul_le_mul_of_nonneg_right hRat (by grind)
        grind
  have hkRat : (w.kLines : Rat) ≤ (nLines : Rat) := by
    rw [← natCast_intCast_rat, ← natCast_intCast_rat, rat_ofInt_le]
    omega
  have hBytesLe : w.qAligned.toRat ≤ (nLines : Rat) * w.lineBytes.toRat := by
    rw [hAlign]
    exact Rat.mul_le_mul_of_nonneg_right hkRat (by grind)
  have hDivLe : w.qAligned.toRat / w.bw.toRat ≤ ((nLines : Rat) * w.lineBytes.toRat) / w.bw.toRat := by
    apply (rat_scale_le_iff _ _ hBw).mp
    rw [rat_div_mul_cancel _ (by grind), rat_div_mul_cancel _ (by grind)]
    exact hBytesLe
  exact ⟨hkLe, by grind⟩

/-! ### Kind 9: `revolve_remat_floor` (Binomial Griewank-Walther Recomputation Floor) -/

/-- Exact binomial coefficient matching `BinomialRematerialization.lean`. -/
def binom : Nat → Nat → Nat
  | _, 0 => 1
  | 0, _ + 1 => 0
  | n + 1, k + 1 => binom n k + binom n (k + 1)

structure RevolveRematFloorWitness where
  layers : Nat
  slots : Nat
  repCount : Nat
  rClaim : Nat
  tFwdUnit : ExactRat
  tClaim : ExactRat
  deriving Repr

def SpecRevolveRematFloor (w : RevolveRematFloorWitness) : Prop :=
  1 ≤ w.layers ∧
  0 < w.tFwdUnit.toRat ∧
  0 ≤ w.tClaim.toRat ∧
  ((w.repCount = 0 ∧ w.layers ≤ 1) ∨
   (1 ≤ w.repCount ∧
    binom (w.slots + (w.repCount - 1)) w.slots < w.layers ∧
    w.layers ≤ binom (w.slots + w.repCount) w.slots)) ∧
  w.rClaim ≤ w.repCount * w.layers - binom (w.slots + w.repCount) (w.slots + 1) ∧
  w.tClaim.toRat ≤ (w.rClaim : Rat) * w.tFwdUnit.toRat

def checkRevolveRematFloor (w : RevolveRematFloorWitness) : Bool :=
  let shellOk :=
    (decide (w.repCount = 0) && decide (w.layers ≤ 1)) ||
    (decide (1 ≤ w.repCount) &&
     decide (binom (w.slots + (w.repCount - 1)) w.slots < w.layers) &&
     decide (w.layers ≤ binom (w.slots + w.repCount) w.slots))
  let rExact := w.repCount * w.layers - binom (w.slots + w.repCount) (w.slots + 1)
  decide (1 ≤ w.layers) &&
  ExactRat.zero.ltb w.tFwdUnit &&
  ExactRat.zero.leb w.tClaim &&
  shellOk &&
  decide (w.rClaim ≤ rExact) &&
  w.tClaim.leb ((ExactRat.ofInt (w.rClaim : Int)).mul w.tFwdUnit)

theorem checkRevolveRematFloor_sound (w : RevolveRematFloorWitness)
    (h : checkRevolveRematFloor w = true) : SpecRevolveRematFloor w := by
  simp only [checkRevolveRematFloor, Bool.and_eq_true, Bool.or_eq_true, decide_eq_true_eq,
    ExactRat.leb_iff_toRat, ExactRat.ltb_iff_toRat, ExactRat.toRat_zero,
    ExactRat.toRat_ofInt, ExactRat.toRat_mul, natCast_intCast_rat] at h
  rcases h with ⟨⟨⟨⟨⟨h1, h2⟩, h3⟩, h4⟩, h5⟩, h6⟩
  have hShell :
      (w.repCount = 0 ∧ w.layers ≤ 1) ∨
      (1 ≤ w.repCount ∧
       binom (w.slots + (w.repCount - 1)) w.slots < w.layers ∧
       w.layers ≤ binom (w.slots + w.repCount) w.slots) := by
    cases h4 with
    | inl h0 => exact Or.inl h0
    | inr hp => rcases hp with ⟨⟨ha, hb⟩, hc⟩; exact Or.inr ⟨ha, hb, hc⟩
  exact ⟨h1, h2, h3, hShell, h5, h6⟩

theorem checkRevolveRematFloor_complete (w : RevolveRematFloorWitness)
    (h : SpecRevolveRematFloor w) : checkRevolveRematFloor w = true := by
  rcases h with ⟨h1, h2, h3, h4, h5, h6⟩
  simp only [checkRevolveRematFloor, Bool.and_eq_true, Bool.or_eq_true, decide_eq_true_eq,
    ExactRat.leb_iff_toRat, ExactRat.ltb_iff_toRat, ExactRat.toRat_zero,
    ExactRat.toRat_ofInt, ExactRat.toRat_mul, natCast_intCast_rat]
  refine ⟨⟨⟨⟨⟨h1, h2⟩, h3⟩, ?_⟩, h5⟩, h6⟩
  cases h4 with
  | inl h0 => exact Or.inl h0
  | inr hp => rcases hp with ⟨ha, hb, hc⟩; exact Or.inr ⟨⟨ha, hb⟩, hc⟩

def ratPow (x : Rat) : Nat → Rat
  | 0 => 1
  | n + 1 => x * ratPow x n

theorem ratPow_pos {x : Rat} (hx : 0 < x) : ∀ n : Nat, 0 < ratPow x n
  | 0 => by simp [ratPow]; decide
  | k + 1 => rat_mul_pos hx (ratPow_pos hx k)

theorem ratPow_nonneg {x : Rat} (hx : 0 ≤ x) : ∀ n : Nat, 0 ≤ ratPow x n
  | 0 => by simp [ratPow]; decide
  | k + 1 => rat_mul_nonneg hx (ratPow_nonneg hx k)

theorem ratPow_strict_mono {a b : Rat} (ha : 0 ≤ a) (hab : a < b) :
    ∀ n : Nat, 1 ≤ n → ratPow a n < ratPow b n
  | 0, h => by omega
  | 1, _ => by simp only [ratPow, Rat.mul_one]; exact hab
  | k + 2, _ => by
    have hk := ratPow_strict_mono ha hab (k + 1) (by omega)
    have hbPos : 0 < b := by grind
    have h1 : a * ratPow a (k + 1) ≤ b * ratPow a (k + 1) :=
      Rat.mul_le_mul_of_nonneg_right (by grind) (ratPow_nonneg ha (k + 1))
    have h2 : b * ratPow a (k + 1) < b * ratPow b (k + 1) := by
      rw [Rat.mul_comm b (ratPow a (k + 1)), Rat.mul_comm b (ratPow b (k + 1))]
      exact rat_mul_lt_mul_right hk hbPos
    change a * ratPow a (k + 1) < b * ratPow b (k + 1)
    grind

theorem ExactRat.toRat_pow (a : ExactRat) : ∀ n : Nat, (a.pow n).toRat = ratPow a.toRat n
  | 0 => ExactRat.toRat_one
  | n + 1 => by simp [ExactRat.pow, ratPow, ExactRat.toRat_mul, ExactRat.toRat_pow a n]

/-! ### Kind 10: `hbl_contraction_floor` (General Rational-Exponent HBL Contraction Floor) -/

def maxHblExp : Nat := 64
def maxFftLog2 : Nat := 256

structure HblContractionFloorWitness where
  mMem : ExactRat
  work : ExactRat
  coeffNum : ExactRat
  coeffDen : ExactRat
  expQ : Nat
  expM : Nat
  expW : Nat
  qComp : ExactRat
  qHbl : ExactRat
  qClaim : ExactRat
  bw : ExactRat
  tClaim : ExactRat
  deriving Repr

def SpecHblContractionFloor (w : HblContractionFloorWitness) : Prop :=
  0 < w.mMem.toRat ∧
  0 < w.coeffNum.toRat ∧
  0 < w.coeffDen.toRat ∧
  0 < w.bw.toRat ∧
  1 ≤ w.expQ ∧ w.expQ ≤ maxHblExp ∧
  1 ≤ w.expM ∧ w.expM ≤ maxHblExp ∧
  1 ≤ w.expW ∧ w.expW ≤ maxHblExp ∧
  0 ≤ w.work.toRat ∧
  0 ≤ w.qComp.toRat ∧
  0 ≤ w.qHbl.toRat ∧
  0 ≤ w.qClaim.toRat ∧
  0 ≤ w.tClaim.toRat ∧
  w.coeffDen.toRat * ratPow w.mMem.toRat w.expM * ratPow w.qHbl.toRat w.expQ ≤
    w.coeffNum.toRat * ratPow w.work.toRat w.expW ∧
  (w.qClaim.toRat ≤ w.qComp.toRat ∨ w.qClaim.toRat ≤ w.qHbl.toRat) ∧
  w.tClaim.toRat ≤ w.qClaim.toRat / w.bw.toRat

def checkHblContractionFloor (w : HblContractionFloorWitness) : Bool :=
  -- Guard exponents strictly BEFORE any `ExactRat.pow` to prevent unbounded big-int DoS.
  if !(decide (1 ≤ w.expQ) && decide (w.expQ ≤ maxHblExp) &&
       decide (1 ≤ w.expM) && decide (w.expM ≤ maxHblExp) &&
       decide (1 ≤ w.expW) && decide (w.expW ≤ maxHblExp)) then
    false
  else
    let lhs := (w.coeffDen.mul (w.mMem.pow w.expM)).mul (w.qHbl.pow w.expQ)
    let rhs := w.coeffNum.mul (w.work.pow w.expW)
    ExactRat.zero.ltb w.mMem &&
    ExactRat.zero.ltb w.coeffNum &&
    ExactRat.zero.ltb w.coeffDen &&
    ExactRat.zero.ltb w.bw &&
    ExactRat.zero.leb w.work &&
    ExactRat.zero.leb w.qComp &&
    ExactRat.zero.leb w.qHbl &&
    ExactRat.zero.leb w.qClaim &&
    ExactRat.zero.leb w.tClaim &&
    lhs.leb rhs &&
    (w.qClaim.leb w.qComp || w.qClaim.leb w.qHbl) &&
    (w.tClaim.mul w.bw).leb w.qClaim

theorem checkHblContractionFloor_sound (w : HblContractionFloorWitness)
    (h : checkHblContractionFloor w = true) : SpecHblContractionFloor w := by
  unfold checkHblContractionFloor at h
  split at h
  · contradiction
  · rename_i hExpNot
    have hExp : 1 ≤ w.expQ ∧ w.expQ ≤ maxHblExp ∧ 1 ≤ w.expM ∧ w.expM ≤ maxHblExp ∧
        1 ≤ w.expW ∧ w.expW ≤ maxHblExp := by
      simp only [Bool.not_eq_true', Bool.and_eq_false_iff, decide_eq_false_iff_not, not_or] at hExpNot
      omega
    simp only [Bool.and_eq_true, Bool.or_eq_true,
      ExactRat.leb_iff_toRat, ExactRat.ltb_iff_toRat, ExactRat.toRat_zero, ExactRat.toRat_mul,
      ExactRat.toRat_pow] at h
    rcases h with ⟨⟨⟨⟨⟨⟨⟨⟨⟨⟨⟨h1, h2⟩, h3⟩, h4⟩, h8⟩, h9⟩, h10⟩, h11⟩, h12⟩, h13⟩, h14⟩, h15⟩
    have hTime : w.tClaim.toRat ≤ w.qClaim.toRat / w.bw.toRat := by
      have := (rat_scale_le_iff w.tClaim.toRat (w.qClaim.toRat / w.bw.toRat) h4).mp
      rw [rat_div_mul_cancel w.qClaim.toRat (by grind)] at this
      exact this h15
    exact ⟨h1, h2, h3, h4, hExp.1, hExp.2.1, hExp.2.2.1, hExp.2.2.2.1, hExp.2.2.2.2.1,
      hExp.2.2.2.2.2, h8, h9, h10, h11, h12, h13, h14, hTime⟩

theorem checkHblContractionFloor_complete (w : HblContractionFloorWitness)
    (h : SpecHblContractionFloor w) : checkHblContractionFloor w = true := by
  rcases h with ⟨h1, h2, h3, h4, h5a, h5b, h6a, h6b, h7a, h7b, h8, h9, h10, h11, h12, h13, h14, h15⟩
  have hTimeMul : w.tClaim.toRat * w.bw.toRat ≤ w.qClaim.toRat := by
    have := (rat_scale_le_iff w.tClaim.toRat (w.qClaim.toRat / w.bw.toRat) h4).mpr h15
    rw [rat_div_mul_cancel w.qClaim.toRat (by grind)] at this
    exact this
  unfold checkHblContractionFloor
  have hGuard :
      (!(decide (1 ≤ w.expQ) && decide (w.expQ ≤ maxHblExp) &&
         decide (1 ≤ w.expM) && decide (w.expM ≤ maxHblExp) &&
         decide (1 ≤ w.expW) && decide (w.expW ≤ maxHblExp))) = false := by
    simp [h5a, h5b, h6a, h6b, h7a, h7b]
  rw [hGuard]
  simp only [Bool.false_eq_true, ↓reduceIte, Bool.and_eq_true, Bool.or_eq_true,
    ExactRat.leb_iff_toRat, ExactRat.ltb_iff_toRat, ExactRat.toRat_zero, ExactRat.toRat_mul,
    ExactRat.toRat_pow]
  exact ⟨⟨⟨⟨⟨⟨⟨⟨⟨⟨⟨h1, h2⟩, h3⟩, h4⟩, h8⟩, h9⟩, h10⟩, h11⟩, h12⟩, h13⟩, h14⟩, hTimeMul⟩

theorem hblContractionFloor_physical_sound (w : HblContractionFloorWitness)
    (h : checkHblContractionFloor w = true) {qTrue tTrue : Rat}
    (hQnn : 0 ≤ qTrue)
    (hComp : w.qComp.toRat ≤ qTrue)
    (hHbl : w.coeffNum.toRat * ratPow w.work.toRat w.expW ≤
            w.coeffDen.toRat * ratPow w.mMem.toRat w.expM * ratPow qTrue w.expQ)
    (hTime : qTrue / w.bw.toRat ≤ tTrue) :
    w.tClaim.toRat ≤ tTrue := by
  rcases checkHblContractionFloor_sound w h with
    ⟨hM, _, hDen, hBw, hExpQ, _, _, _, _, _, _, _, hQHblNN, _, _, hPowLe, hClaim, hT⟩
  have hQle : w.qClaim.toRat ≤ qTrue := by
    cases hClaim with
    | inl hC => grind
    | inr hH =>
      have hFactor : 0 < w.coeffDen.toRat * ratPow w.mMem.toRat w.expM :=
        rat_mul_pos hDen (ratPow_pos hM w.expM)
      have hChain :
          (w.coeffDen.toRat * ratPow w.mMem.toRat w.expM) * ratPow w.qHbl.toRat w.expQ ≤
          (w.coeffDen.toRat * ratPow w.mMem.toRat w.expM) * ratPow qTrue w.expQ := by grind
      have hPow : ratPow w.qHbl.toRat w.expQ ≤ ratPow qTrue w.expQ := by
        rw [Rat.mul_comm _ (ratPow w.qHbl.toRat w.expQ),
            Rat.mul_comm _ (ratPow qTrue w.expQ)] at hChain
        exact (rat_scale_le_iff _ _ hFactor).mp hChain
      have hHblLe : w.qHbl.toRat ≤ qTrue := by
        by_cases hle : w.qHbl.toRat ≤ qTrue
        · exact hle
        · have hlt := ratPow_strict_mono hQnn (show qTrue < w.qHbl.toRat by grind) w.expQ hExpQ
          grind
      grind
  have hDivLe : w.qClaim.toRat / w.bw.toRat ≤ qTrue / w.bw.toRat := by
    apply (rat_scale_le_iff _ _ hBw).mp
    rw [rat_div_mul_cancel _ (by grind), rat_div_mul_cancel _ (by grind)]
    exact hQle
  grind

/-! ### Kind 11: `fft_io_floor` (Hong–Kung FFT Butterfly Exact Integer-Bracket Floor) -/

structure FftIoFloorWitness where
  nSize : Nat
  batch : Nat
  elemBytes : ExactRat
  mMem : ExactRat
  log2NFloor : Nat
  log2TwoMCeil : Nat
  qComp : ExactRat
  qFft : ExactRat
  qClaim : ExactRat
  bw : ExactRat
  tClaim : ExactRat
  isRealFft : Bool := false
  deriving Repr

private def fftEffectiveN (w : FftIoFloorWitness) : Nat :=
  if w.isRealFft then w.nSize / 2 else w.nSize

/-- Exact integer-scaled compulsory traffic upper bound:
    - Complex FFT: `2 * qComp ≤ 4 * batch * nSize * elemBytes` (i.e. `qComp ≤ 2 * batch * nSize * eb`)
    - Real/Hermitian FFT (rfft/irfft): `2 * qComp ≤ batch * (nSize + 2 * (nSize / 2 + 1)) * elemBytes`
      (i.e. `qComp ≤ batch * (nSize * (eb/2) + (nSize/2 + 1) * eb)`, e.g. 520 B for N=64 FP32). -/
private def fftCompScaleNum (w : FftIoFloorWitness) : Nat :=
  if w.isRealFft then w.batch * (w.nSize + 2 * (w.nSize / 2 + 1))
  else 4 * w.batch * w.nSize

def SpecFftIoFloor (w : FftIoFloorWitness) : Prop :=
  2 ≤ w.nSize ∧
  1 ≤ w.batch ∧
  w.log2NFloor ≤ maxFftLog2 ∧
  1 ≤ w.log2TwoMCeil ∧ w.log2TwoMCeil ≤ maxFftLog2 ∧
  0 < w.elemBytes.toRat ∧
  0 < w.mMem.toRat ∧
  0 < w.bw.toRat ∧
  0 ≤ w.qComp.toRat ∧
  0 ≤ w.qFft.toRat ∧
  0 ≤ w.qClaim.toRat ∧
  0 ≤ w.tClaim.toRat ∧
  ((2 : Int) : Rat) * w.qComp.toRat ≤ ((fftCompScaleNum w : Nat) : Rat) * w.elemBytes.toRat ∧
  Nat.pow 2 w.log2NFloor ≤ fftEffectiveN w ∧
  ((2 : Int) : Rat) * w.mMem.toRat ≤ ((Nat.pow 2 w.log2TwoMCeil : Nat) : Rat) * w.elemBytes.toRat ∧
  (w.qFft.toRat = 0 ∨
    (1 ≤ w.log2NFloor ∧
     ((2 * w.log2TwoMCeil : Nat) : Rat) * (w.qFft.toRat + w.mMem.toRat) ≤
       ((w.log2NFloor * (w.batch * fftEffectiveN w) : Nat) : Rat) * w.elemBytes.toRat)) ∧
  (w.qClaim.toRat ≤ w.qComp.toRat ∨ w.qClaim.toRat ≤ w.qFft.toRat) ∧
  w.tClaim.toRat ≤ w.qClaim.toRat / w.bw.toRat

def checkFftIoFloor (w : FftIoFloorWitness) : Bool :=
  -- Guard shift exponents strictly BEFORE any `Nat.pow 2` to prevent unbounded big-int DoS.
  if !(decide (w.log2NFloor ≤ maxFftLog2) &&
       decide (1 ≤ w.log2TwoMCeil) && decide (w.log2TwoMCeil ≤ maxFftLog2)) then
    false
  else
    let two := ExactRat.ofInt 2
    let nEff := fftEffectiveN w
    let compCap := ExactRat.ofInt ((fftCompScaleNum w : Nat) : Int)
    let pow2M := ExactRat.ofInt ((Nat.pow 2 w.log2TwoMCeil : Nat) : Int)
    let twoKm := ExactRat.ofInt ((2 * w.log2TwoMCeil : Nat) : Int)
    let knBN := ExactRat.ofInt ((w.log2NFloor * (w.batch * nEff) : Nat) : Int)
    let fftOk :=
      w.qFft.eqb ExactRat.zero ||
      (decide (1 ≤ w.log2NFloor) && (twoKm.mul (w.qFft.add w.mMem)).leb (knBN.mul w.elemBytes))
    decide (2 ≤ w.nSize) &&
    decide (1 ≤ w.batch) &&
    ExactRat.zero.ltb w.elemBytes &&
    ExactRat.zero.ltb w.mMem &&
    ExactRat.zero.ltb w.bw &&
    ExactRat.zero.leb w.qComp &&
    ExactRat.zero.leb w.qFft &&
    ExactRat.zero.leb w.qClaim &&
    ExactRat.zero.leb w.tClaim &&
    (two.mul w.qComp).leb (compCap.mul w.elemBytes) &&
    decide (Nat.pow 2 w.log2NFloor ≤ nEff) &&
    (two.mul w.mMem).leb (pow2M.mul w.elemBytes) &&
    fftOk &&
    (w.qClaim.leb w.qComp || w.qClaim.leb w.qFft) &&
    (w.tClaim.mul w.bw).leb w.qClaim

theorem checkFftIoFloor_sound (w : FftIoFloorWitness)
    (h : checkFftIoFloor w = true) : SpecFftIoFloor w := by
  unfold checkFftIoFloor at h
  split at h
  · contradiction
  · rename_i hLogNot
    have hLog : w.log2NFloor ≤ maxFftLog2 ∧ 1 ≤ w.log2TwoMCeil ∧ w.log2TwoMCeil ≤ maxFftLog2 := by
      simp only [Bool.not_eq_true', Bool.and_eq_false_iff, decide_eq_false_iff_not, not_or] at hLogNot
      omega
    simp only [Bool.and_eq_true, Bool.or_eq_true, decide_eq_true_eq,
      ExactRat.leb_iff_toRat, ExactRat.ltb_iff_toRat, ExactRat.eqb_iff_toRat, ExactRat.toRat_zero,
      ExactRat.toRat_ofInt, ExactRat.toRat_mul, ExactRat.toRat_add, natCast_intCast_rat] at h
    rcases h with ⟨⟨⟨⟨⟨⟨⟨⟨⟨⟨⟨⟨⟨⟨h1, h2⟩, h5⟩, h6⟩, h7⟩, h8⟩, h9⟩, h10⟩, h11⟩, hCompCap⟩, h12⟩, h13⟩, h14⟩, h15⟩, h16⟩
    have hTime : w.tClaim.toRat ≤ w.qClaim.toRat / w.bw.toRat := by
      have := (rat_scale_le_iff w.tClaim.toRat (w.qClaim.toRat / w.bw.toRat) h7).mp
      rw [rat_div_mul_cancel w.qClaim.toRat (by grind)] at this
      exact this h16
    exact ⟨h1, h2, hLog.1, hLog.2.1, hLog.2.2, h5, h6, h7, h8, h9, h10, h11, hCompCap, h12, h13, h14, h15, hTime⟩

theorem checkFftIoFloor_complete (w : FftIoFloorWitness)
    (h : SpecFftIoFloor w) : checkFftIoFloor w = true := by
  rcases h with ⟨h1, h2, h3b, h4a, h4b, h5, h6, h7, h8, h9, h10, h11, hCompCap, h12, h13, h14, h15, h16⟩
  have hTimeMul : w.tClaim.toRat * w.bw.toRat ≤ w.qClaim.toRat := by
    have := (rat_scale_le_iff w.tClaim.toRat (w.qClaim.toRat / w.bw.toRat) h7).mpr h16
    rw [rat_div_mul_cancel w.qClaim.toRat (by grind)] at this
    exact this
  unfold checkFftIoFloor
  have hGuard :
      (!(decide (w.log2NFloor ≤ maxFftLog2) &&
         decide (1 ≤ w.log2TwoMCeil) && decide (w.log2TwoMCeil ≤ maxFftLog2))) = false := by
    simp [h3b, h4a, h4b]
  rw [hGuard]
  simp only [Bool.false_eq_true, ↓reduceIte, Bool.and_eq_true, Bool.or_eq_true, decide_eq_true_eq,
    ExactRat.leb_iff_toRat, ExactRat.ltb_iff_toRat, ExactRat.eqb_iff_toRat, ExactRat.toRat_zero,
    ExactRat.toRat_ofInt, ExactRat.toRat_mul, ExactRat.toRat_add, natCast_intCast_rat]
  exact ⟨⟨⟨⟨⟨⟨⟨⟨⟨⟨⟨⟨⟨⟨h1, h2⟩, h5⟩, h6⟩, h7⟩, h8⟩, h9⟩, h10⟩, h11⟩, hCompCap⟩, h12⟩, h13⟩, h14⟩, h15⟩, hTimeMul⟩

theorem fftIoFloor_physical_sound (w : FftIoFloorWitness)
    (h : checkFftIoFloor w = true) {qTrue tTrue : Rat}
    (hQnn : 0 ≤ qTrue)
    (hComp : w.qComp.toRat ≤ qTrue)
    (hBfly : ((w.log2NFloor * (w.batch * fftEffectiveN w) : Nat) : Rat) * w.elemBytes.toRat ≤
             ((2 * w.log2TwoMCeil : Nat) : Rat) * (qTrue + w.mMem.toRat))
    (hTime : qTrue / w.bw.toRat ≤ tTrue) :
    w.tClaim.toRat ≤ tTrue := by
  rcases checkFftIoFloor_sound w h with
    ⟨_, _, _, hKm, _, _, _, hBw, _, _, _, _, _, _, _, hFft, hClaim, hT⟩
  have hQle : w.qClaim.toRat ≤ qTrue := by
    cases hClaim with
    | inl hC => grind
    | inr hF =>
      cases hFft with
      | inl h0 => grind
      | inr hIneqPair =>
        have hIneq := hIneqPair.2
        have h2KmPos : (0 : Rat) < ((2 * w.log2TwoMCeil : Nat) : Rat) := by
          rw [← natCast_intCast_rat]
          exact (rat_ofInt_lt 0 ((2 * w.log2TwoMCeil : Nat) : Int)).mpr (by omega)
        have hChain :
            ((2 * w.log2TwoMCeil : Nat) : Rat) * (w.qFft.toRat + w.mMem.toRat) ≤
            ((2 * w.log2TwoMCeil : Nat) : Rat) * (qTrue + w.mMem.toRat) := by grind
        rw [Rat.mul_comm _ (w.qFft.toRat + w.mMem.toRat),
            Rat.mul_comm _ (qTrue + w.mMem.toRat)] at hChain
        have hSumLe : w.qFft.toRat + w.mMem.toRat ≤ qTrue + w.mMem.toRat :=
          (rat_scale_le_iff _ _ h2KmPos).mp hChain
        grind
  have hDivLe : w.qClaim.toRat / w.bw.toRat ≤ qTrue / w.bw.toRat := by
    apply (rat_scale_le_iff _ _ hBw).mp
    rw [rat_div_mul_cancel _ (by grind), rat_div_mul_cancel _ (by grind)]
    exact hQle
  grind

/-! ## Section 10: Unified Certificate Sum Type & Master Soundness Theorem -/

inductive CertificateWitness where
  | boundLadder (w : BoundLadderWitness)
  | farkasWall (w : FarkasWallWitness)
  | paretoSeparation (w : ParetoSeparationWitness)
  | queuingStability (w : QueuingStabilityWitness)
  | errorBudget (w : ErrorBudgetWitness)
  | scheduleGap (w : ScheduleGapWitness)
  | gemmHkFloor (w : GemmHkFloorWitness)
  | ktierAlignedFloor (w : KTierAlignedFloorWitness)
  | revolveRematFloor (w : RevolveRematFloorWitness)
  | hblContractionFloor (w : HblContractionFloorWitness)
  | fftIoFloor (w : FftIoFloorWitness)
  deriving Repr

def CertificateWitness.kindName : CertificateWitness → String
  | .boundLadder _         => "bound_ladder"
  | .farkasWall _          => "farkas_wall"
  | .paretoSeparation _    => "pareto_separation"
  | .queuingStability _    => "queuing_stability"
  | .errorBudget _         => "error_budget"
  | .scheduleGap _         => "schedule_gap"
  | .gemmHkFloor _         => "gemm_hk_floor"
  | .ktierAlignedFloor _   => "ktier_aligned_floor"
  | .revolveRematFloor _   => "revolve_remat_floor"
  | .hblContractionFloor _ => "hbl_contraction_floor"
  | .fftIoFloor _          => "fft_io_floor"

def SpecCertificate : CertificateWitness → Prop
  | .boundLadder w         => SpecBoundLadder w
  | .farkasWall w          => SpecFarkasWall w
  | .paretoSeparation w    => SpecParetoSeparation w
  | .queuingStability w    => SpecQueuingStability w
  | .errorBudget w         => SpecErrorBudget w
  | .scheduleGap w         => SpecScheduleGap w
  | .gemmHkFloor w         => SpecGemmHkFloor w
  | .ktierAlignedFloor w   => SpecKTierAlignedFloor w
  | .revolveRematFloor w   => SpecRevolveRematFloor w
  | .hblContractionFloor w => SpecHblContractionFloor w
  | .fftIoFloor w          => SpecFftIoFloor w

def checkCertificate : CertificateWitness → Bool
  | .boundLadder w         => checkBoundLadder w
  | .farkasWall w          => checkFarkasWall w
  | .paretoSeparation w    => checkParetoSeparation w
  | .queuingStability w    => checkQueuingStability w
  | .errorBudget w         => checkErrorBudget w
  | .scheduleGap w         => checkScheduleGap w
  | .gemmHkFloor w         => checkGemmHkFloor w
  | .ktierAlignedFloor w   => checkKTierAlignedFloor w
  | .revolveRematFloor w   => checkRevolveRematFloor w
  | .hblContractionFloor w => checkHblContractionFloor w
  | .fftIoFloor w          => checkFftIoFloor w

/-- **Master Certificate Checker Soundness Theorem**:
    for EVERY certificate kind, `checkCertificate c = true` implies `SpecCertificate c`. -/
theorem checkCertificate_sound (c : CertificateWitness)
    (h : checkCertificate c = true) : SpecCertificate c := by
  cases c with
  | boundLadder w         => exact checkBoundLadder_sound w h
  | farkasWall w          => exact checkFarkasWall_sound w h
  | paretoSeparation w    => exact checkParetoSeparation_sound w h
  | queuingStability w    => exact checkQueuingStability_sound w h
  | errorBudget w         => exact checkErrorBudget_sound w h
  | scheduleGap w         => exact checkScheduleGap_sound w h
  | gemmHkFloor w         => exact checkGemmHkFloor_sound w h
  | ktierAlignedFloor w   => exact checkKTierAlignedFloor_sound w h
  | revolveRematFloor w   => exact checkRevolveRematFloor_sound w h
  | hblContractionFloor w => exact checkHblContractionFloor_sound w h
  | fftIoFloor w          => exact checkFftIoFloor_sound w h

/-- Master Certificate Checker Completeness Theorem. -/
theorem checkCertificate_complete (c : CertificateWitness)
    (h : SpecCertificate c) : checkCertificate c = true := by
  cases c with
  | boundLadder w         => exact checkBoundLadder_complete w h
  | farkasWall w          => exact checkFarkasWall_complete w h
  | paretoSeparation w    => exact checkParetoSeparation_complete w h
  | queuingStability w    => exact checkQueuingStability_complete w h
  | errorBudget w         => exact checkErrorBudget_complete w h
  | scheduleGap w         => exact checkScheduleGap_complete w h
  | gemmHkFloor w         => exact checkGemmHkFloor_complete w h
  | ktierAlignedFloor w   => exact checkKTierAlignedFloor_complete w h
  | revolveRematFloor w   => exact checkRevolveRematFloor_complete w h
  | hblContractionFloor w => exact checkHblContractionFloor_complete w h
  | fftIoFloor w          => exact checkFftIoFloor_complete w h

/-! ## Section 11: Canonical Line-Based Witness Parser & Executable Verifier -/

private def parseExactRatTokens (numStr denStr field : String) : Except String ExactRat := do
  let num ← match numStr.toInt? with
    | some n => Except.ok n
    | none   => Except.error s!"invalid integer numerator for {field}: {numStr}"
  let denInt ← match denStr.toInt? with
    | some d => Except.ok d
    | none   => Except.error s!"invalid integer denominator for {field}: {denStr}"
  if denInt ≤ 0 then
    Except.error s!"non-positive denominator for {field}: {denStr}"
  else
    match ExactRat.ofIntNat? num denInt.toNat with
    | some q => Except.ok q
    | none   => Except.error s!"non-positive denominator for {field}: {denStr}"

private def parseNatToken (tok field : String) : Except String Nat := do
  match tok.toNat? with
  | some n => Except.ok n
  | none   => Except.error s!"invalid natural integer for {field}: {tok}"

private def tokenizeLine (line : String) : List String :=
  (line.splitOn " ").filter (fun s => !s.isEmpty)

private def stripCarriage (s : String) : String :=
  if s.endsWith "\r" then (s.dropEnd 1).toString else s

private def parseNonEmptyLines (text : String) : List (List String) :=
  let rawLines := text.splitOn "\n"
  rawLines.filterMap fun raw =>
    let trimmed := (stripCarriage raw).trimAscii.toString
    if trimmed.isEmpty || trimmed.startsWith "#" then
      none
    else
      let toks := tokenizeLine trimmed
      if toks.isEmpty then none else some toks

private def insertUnique {α : Type} (entries : List (String × α)) (k : String) (v : α) :
    Except String (List (String × α)) :=
  if entries.any (fun p => p.1 == k) then
    Except.error s!"duplicate key: {k}"
  else
    Except.ok ((k, v) :: entries)

private def requireField {α : Type} (entries : List (String × α)) (k : String) :
    Except String α :=
  match entries.find? (fun p => p.1 == k) with
  | some (_, v) => Except.ok v
  | none        => Except.error s!"missing required field: {k}"

private def lookupField {α : Type} (entries : List (String × α)) (k : String) : Option α :=
  (entries.find? (fun p => p.1 == k)).map (·.2)

private def parseBoundLadderLines (lines : List (List String)) :
    Except String BoundLadderWitness := do
  let mut kvs : List (String × ExactRat) := []
  for toks in lines do
    match toks with
    | [k, n, d] =>
      if k ∈ ["UNCOND", "ALG", "SCHED", "MEASURED", "ALG_TAX", "SCHED_TAX", "HEADROOM", "TOTAL_GAP"] then
        let q ← parseExactRatTokens n d k
        kvs ← insertUnique kvs k q
      else
        throw s!"unknown bound_ladder key: {k}"
    | _ => throw s!"malformed bound_ladder line: {toks}"
  let uncond ← requireField kvs "UNCOND"
  let alg ← requireField kvs "ALG"
  let sched ← requireField kvs "SCHED"
  let measured ← requireField kvs "MEASURED"
  let algTax ← requireField kvs "ALG_TAX"
  let schedTax ← requireField kvs "SCHED_TAX"
  let headroom ← requireField kvs "HEADROOM"
  let totalGap := lookupField kvs "TOTAL_GAP"
  return { uncond, alg, sched, measured, algTax, schedTax, headroom, totalGap }

private def parseFarkasWallLines (lines : List (List String)) :
    Except String FarkasWallWitness := do
  let mut kvs : List (String × ExactRat) := []
  for toks in lines do
    match toks with
    | ["T_STAR", n, d] =>
      let q ← parseExactRatTokens n d "T_STAR"
      kvs ← insertUnique kvs "T_STAR" q
    | ["W", idxStr, n, d] =>
      let idx ← parseNatToken idxStr "W_index"
      if idx ≥ 8 then
        throw s!"wall index out of range 0..7: {idx}"
      let key := s!"W_{idx}"
      let q ← parseExactRatTokens n d key
      kvs ← insertUnique kvs key q
    | ["Y", idxStr, n, d] =>
      let idx ← parseNatToken idxStr "Y_index"
      if idx ≥ 8 then
        throw s!"dual index out of range 0..7: {idx}"
      let key := s!"Y_{idx}"
      let q ← parseExactRatTokens n d key
      kvs ← insertUnique kvs key q
    | _ => throw s!"malformed farkas_wall line: {toks}"
  let tStar ← requireField kvs "T_STAR"
  let w0 ← requireField kvs "W_0"; let w1 ← requireField kvs "W_1"
  let w2 ← requireField kvs "W_2"; let w3 ← requireField kvs "W_3"
  let w4 ← requireField kvs "W_4"; let w5 ← requireField kvs "W_5"
  let w6 ← requireField kvs "W_6"; let w7 ← requireField kvs "W_7"
  let y0 ← requireField kvs "Y_0"; let y1 ← requireField kvs "Y_1"
  let y2 ← requireField kvs "Y_2"; let y3 ← requireField kvs "Y_3"
  let y4 ← requireField kvs "Y_4"; let y5 ← requireField kvs "Y_5"
  let y6 ← requireField kvs "Y_6"; let y7 ← requireField kvs "Y_7"
  return {
    tStar
    walls := { x0 := w0, x1 := w1, x2 := w2, x3 := w3, x4 := w4, x5 := w5, x6 := w6, x7 := w7 }
    dual  := { x0 := y0, x1 := y1, x2 := y2, x3 := y3, x4 := y4, x5 := y5, x6 := y6, x7 := y7 }
  }

private def parseParetoLines (lines : List (List String)) :
    Except String ParetoSeparationWitness := do
  let mut rats : List (String × ExactRat) := []
  let mut tiers : List (String × Nat) := []
  for toks in lines do
    match toks with
    | [k, n, d] =>
      if k ∈ ["L_A", "U_A", "L_B", "U_B", "SEP_MARGIN"] then
        let q ← parseExactRatTokens n d k
        rats ← insertUnique rats k q
      else
        throw s!"unknown pareto_separation key: {k}"
    | [k, v] =>
      if k ∈ ["TIER_A", "TIER_B"] then
        let t ← parseNatToken v k
        tiers ← insertUnique tiers k t
      else
        throw s!"unknown pareto_separation key: {k}"
    | _ => throw s!"malformed pareto_separation line: {toks}"
  let tierA := (tiers.find? (fun p => p.1 == "TIER_A")).map (·.2) |>.getD 0
  let tierB := (tiers.find? (fun p => p.1 == "TIER_B")).map (·.2) |>.getD 0
  let lA ← requireField rats "L_A"
  let uA ← requireField rats "U_A"
  let lB ← requireField rats "L_B"
  let uB ← requireField rats "U_B"
  let sepMargin := lookupField rats "SEP_MARGIN"
  return { tierA, tierB, lA, uA, lB, uB, sepMargin }

private def parseQueuingLines (lines : List (List String)) :
    Except String QueuingStabilityWitness := do
  let mut kvs : List (String × ExactRat) := []
  for toks in lines do
    match toks with
    | [k, n, d] =>
      if k ∈ ["LAMBDA", "MU", "SNC_ARRIVAL_RATE", "T_SRV", "SIGMA", "RATE", "D_SLO",
              "UTIL_RHO", "SNC_DELAY_BOUND", "SLO_HEADROOM"] then
        let q ← parseExactRatTokens n d k
        kvs ← insertUnique kvs k q
      else
        throw s!"unknown queuing_stability key: {k}"
    | _ => throw s!"malformed queuing_stability line: {toks}"
  let arrivalRate ← requireField kvs "LAMBDA"
  let serviceCap ← requireField kvs "MU"
  let sncArrivalRate ← requireField kvs "SNC_ARRIVAL_RATE"
  let tSrv ← requireField kvs "T_SRV"
  let sncBurst ← requireField kvs "SIGMA"
  let sncRate ← requireField kvs "RATE"
  let sloDelay ← requireField kvs "D_SLO"
  let utilRho := lookupField kvs "UTIL_RHO"
  let sncDelayBound := lookupField kvs "SNC_DELAY_BOUND"
  let sloHeadroom := lookupField kvs "SLO_HEADROOM"
  return {
    arrivalRate, serviceCap, sncArrivalRate, tSrv, sncBurst, sncRate, sloDelay,
    utilRho, sncDelayBound, sloHeadroom
  }

private def parseErrorBudgetLines (lines : List (List String)) :
    Except String ErrorBudgetWitness := do
  let mut kvs : List (String × ExactRat) := []
  for toks in lines do
    match toks with
    | [k, n, d] =>
      if k ∈ ["ACHIEVED_EPS", "TOL_EPS", "PEAK_MAG", "MAX_NORMAL", "EPS_MARGIN", "RANGE_MARGIN"] then
        let q ← parseExactRatTokens n d k
        kvs ← insertUnique kvs k q
      else
        throw s!"unknown error_budget key: {k}"
    | _ => throw s!"malformed error_budget line: {toks}"
  let achievedEps ← requireField kvs "ACHIEVED_EPS"
  let tolEps ← requireField kvs "TOL_EPS"
  let peakMag ← requireField kvs "PEAK_MAG"
  let maxNormal ← requireField kvs "MAX_NORMAL"
  let epsMargin := lookupField kvs "EPS_MARGIN"
  let rangeMargin := lookupField kvs "RANGE_MARGIN"
  return { achievedEps, tolEps, peakMag, maxNormal, epsMargin, rangeMargin }

private def parseScheduleGapLines (lines : List (List String)) :
    Except String ScheduleGapWitness := do
  let mut kvs : List (String × ExactRat) := []
  for toks in lines do
    match toks with
    | [k, n, d] =>
      if k ∈ ["UB", "LB", "MAX_GAP_FRAC", "ABS_GAP", "REL_GAP_FRAC"] then
        let q ← parseExactRatTokens n d k
        kvs ← insertUnique kvs k q
      else
        throw s!"unknown schedule_gap key: {k}"
    | _ => throw s!"malformed schedule_gap line: {toks}"
  let ub ← requireField kvs "UB"
  let lb ← requireField kvs "LB"
  let maxGapFrac ← requireField kvs "MAX_GAP_FRAC"
  let absGap := lookupField kvs "ABS_GAP"
  let relGapFrac := lookupField kvs "REL_GAP_FRAC"
  return { ub, lb, maxGapFrac, absGap, relGapFrac }

private def parseBoolFlag (s : String) (label : String) : Except String Bool :=
  match s with
  | "0" => Except.ok false
  | "1" => Except.ok true
  | _ => throw s!"invalid boolean flag '{s}' for {label} (expected 0 or 1)"

private def parseGemmHkFloorLines (lines : List (List String)) :
    Except String GemmHkFloorWitness := do
  let mut kvs : List (String × ExactRat) := []
  let mut nats : List (String × Nat) := []
  let mut flags : List (String × Bool) := []
  for toks in lines do
    match toks with
    | [k, n, d] =>
      if k ∈ ["M_MEM", "WORK", "B_A", "B_B", "B_C", "Q_COMP", "Q_HK", "Q_CLAIM", "BW", "T_CLAIM"] then
        let q ← parseExactRatTokens n d k
        kvs ← insertUnique kvs k q
      else
        throw s!"unknown gemm_hk_floor key: {k}"
    | [k, v] =>
      if k ∈ ["DIM_M", "DIM_N", "DIM_K", "BATCH"] then
        let n ← parseNatToken v k
        nats ← insertUnique nats k n
      else if k ∈ ["A_SHARED_BATCH", "B_SHARED_BATCH", "OUTPUT_MATERIALIZED", "ALIASED_AB", "COLD_START"] then
        let b ← parseBoolFlag v k
        flags ← insertUnique flags k b
      else
        throw s!"unknown gemm_hk_floor key: {k}"
    | _ => throw s!"malformed gemm_hk_floor line: {toks}"
  let mMem ← requireField kvs "M_MEM"
  let work ← requireField kvs "WORK"
  let bA ← requireField kvs "B_A"
  let bB ← requireField kvs "B_B"
  let bC ← requireField kvs "B_C"
  let qComp ← requireField kvs "Q_COMP"
  let qHk ← requireField kvs "Q_HK"
  let qClaim ← requireField kvs "Q_CLAIM"
  let bw ← requireField kvs "BW"
  let tClaim ← requireField kvs "T_CLAIM"
  return {
    mMem, work, bA, bB, bC, qComp, qHk, qClaim, bw, tClaim
    dimM := lookupField nats "DIM_M"
    dimN := lookupField nats "DIM_N"
    dimK := lookupField nats "DIM_K"
    batch := lookupField nats "BATCH"
    aSharedBatch := (lookupField flags "A_SHARED_BATCH").getD false
    bSharedBatch := (lookupField flags "B_SHARED_BATCH").getD false
    outputMaterialized := (lookupField flags "OUTPUT_MATERIALIZED").getD true
    aliasedAb := (lookupField flags "ALIASED_AB").getD false
    coldStart := (lookupField flags "COLD_START").getD true
  }

private def parseKTierAlignedFloorLines (lines : List (List String)) :
    Except String KTierAlignedFloorWitness := do
  let mut rats : List (String × ExactRat) := []
  let mut nats : List (String × Nat) := []
  for toks in lines do
    match toks with
    | [k, n, d] =>
      if k ∈ ["Q_RAW", "LINE_BYTES", "Q_ALIGNED", "BW", "T_CLAIM"] then
        let q ← parseExactRatTokens n d k
        rats ← insertUnique rats k q
      else
        throw s!"unknown ktier_aligned_floor key: {k}"
    | [k, v] =>
      if k == "K_LINES" then
        let n ← parseNatToken v k
        nats ← insertUnique nats k n
      else
        throw s!"unknown ktier_aligned_floor key: {k}"
    | _ => throw s!"malformed ktier_aligned_floor line: {toks}"
  let qRaw ← requireField rats "Q_RAW"
  let lineBytes ← requireField rats "LINE_BYTES"
  let kLines ← requireField nats "K_LINES"
  let qAligned ← requireField rats "Q_ALIGNED"
  let bw ← requireField rats "BW"
  let tClaim ← requireField rats "T_CLAIM"
  return { qRaw, lineBytes, kLines, qAligned, bw, tClaim }

private def parseRevolveRematFloorLines (lines : List (List String)) :
    Except String RevolveRematFloorWitness := do
  let mut rats : List (String × ExactRat) := []
  let mut nats : List (String × Nat) := []
  for toks in lines do
    match toks with
    | [k, n, d] =>
      if k ∈ ["T_FWD_UNIT", "T_CLAIM"] then
        let q ← parseExactRatTokens n d k
        rats ← insertUnique rats k q
      else
        throw s!"unknown revolve_remat_floor key: {k}"
    | [k, v] =>
      if k ∈ ["LAYERS", "SLOTS", "REP_COUNT", "R_CLAIM"] then
        let n ← parseNatToken v k
        nats ← insertUnique nats k n
      else
        throw s!"unknown revolve_remat_floor key: {k}"
    | _ => throw s!"malformed revolve_remat_floor line: {toks}"
  let layers ← requireField nats "LAYERS"
  let slots ← requireField nats "SLOTS"
  let repCount ← requireField nats "REP_COUNT"
  let rClaim ← requireField nats "R_CLAIM"
  let tFwdUnit ← requireField rats "T_FWD_UNIT"
  let tClaim ← requireField rats "T_CLAIM"
  return { layers, slots, repCount, rClaim, tFwdUnit, tClaim }

private def parseHblContractionFloorLines (lines : List (List String)) :
    Except String HblContractionFloorWitness := do
  let mut rats : List (String × ExactRat) := []
  let mut nats : List (String × Nat) := []
  for toks in lines do
    match toks with
    | [k, n, d] =>
      if k ∈ ["M_MEM", "WORK", "COEFF_NUM", "COEFF_DEN", "Q_COMP", "Q_HBL", "Q_CLAIM", "BW", "T_CLAIM"] then
        if n.length > 160 || d.length > 160 then
          throw s!"hbl_contraction_floor rational token exceeds 160-digit DoS bound for {k}"
        let q ← parseExactRatTokens n d k
        rats ← insertUnique rats k q
      else
        throw s!"unknown hbl_contraction_floor key: {k}"
    | [k, v] =>
      if k ∈ ["EXP_Q", "EXP_M", "EXP_W"] then
        if v.length > 16 then
          throw s!"hbl_contraction_floor exponent token exceeds digit bound for {k}"
        let n ← parseNatToken v k
        nats ← insertUnique nats k n
      else
        throw s!"unknown hbl_contraction_floor key: {k}"
    | _ => throw s!"malformed hbl_contraction_floor line: {toks}"
  let mMem ← requireField rats "M_MEM"
  let work ← requireField rats "WORK"
  let coeffNum ← requireField rats "COEFF_NUM"
  let coeffDen ← requireField rats "COEFF_DEN"
  let expQ ← requireField nats "EXP_Q"
  let expM ← requireField nats "EXP_M"
  let expW ← requireField nats "EXP_W"
  let qComp ← requireField rats "Q_COMP"
  let qHbl ← requireField rats "Q_HBL"
  let qClaim ← requireField rats "Q_CLAIM"
  let bw ← requireField rats "BW"
  let tClaim ← requireField rats "T_CLAIM"
  return { mMem, work, coeffNum, coeffDen, expQ, expM, expW, qComp, qHbl, qClaim, bw, tClaim }

private def parseFftIoFloorLines (lines : List (List String)) :
    Except String FftIoFloorWitness := do
  let mut rats : List (String × ExactRat) := []
  let mut nats : List (String × Nat) := []
  let mut flags : List (String × Bool) := []
  for toks in lines do
    match toks with
    | [k, n, d] =>
      if k ∈ ["ELEM_BYTES", "M_MEM", "Q_COMP", "Q_FFT", "Q_CLAIM", "BW", "T_CLAIM"] then
        if n.length > 160 || d.length > 160 then
          throw s!"fft_io_floor rational token exceeds 160-digit DoS bound for {k}"
        let q ← parseExactRatTokens n d k
        rats ← insertUnique rats k q
      else
        throw s!"unknown fft_io_floor key: {k}"
    | [k, v] =>
      if k ∈ ["N_SIZE", "BATCH", "LOG2_N_FLOOR", "LOG2_2M_CEIL"] then
        if v.length > 80 then
          throw s!"fft_io_floor integer token exceeds digit bound for {k}"
        let n ← parseNatToken v k
        nats ← insertUnique nats k n
      else if k == "IS_REAL_FFT" then
        let b ← parseBoolFlag v k
        flags ← insertUnique flags k b
      else
        throw s!"unknown fft_io_floor key: {k}"
    | _ => throw s!"malformed fft_io_floor line: {toks}"
  let nSize ← requireField nats "N_SIZE"
  let batch ← requireField nats "BATCH"
  let elemBytes ← requireField rats "ELEM_BYTES"
  let mMem ← requireField rats "M_MEM"
  let log2NFloor ← requireField nats "LOG2_N_FLOOR"
  let log2TwoMCeil ← requireField nats "LOG2_2M_CEIL"
  let qComp ← requireField rats "Q_COMP"
  let qFft ← requireField rats "Q_FFT"
  let qClaim ← requireField rats "Q_CLAIM"
  let bw ← requireField rats "BW"
  let tClaim ← requireField rats "T_CLAIM"
  let isRealFft := (lookupField flags "IS_REAL_FFT").getD false
  return { nSize, batch, elemBytes, mMem, log2NFloor, log2TwoMCeil, qComp, qFft, qClaim, bw, tClaim, isRealFft }

/-- Parse a canonical line-based certificate witness file into a typed `CertificateWitness`. -/
def parseCertificateText (text : String) : Except String CertificateWitness := do
  match parseNonEmptyLines text with
  | [] => throw "empty certificate file"
  | ["KIND", kind] :: rest =>
    match kind with
    | "bound_ladder"          => return .boundLadder (← parseBoundLadderLines rest)
    | "farkas_wall"           => return .farkasWall (← parseFarkasWallLines rest)
    | "pareto_separation"     => return .paretoSeparation (← parseParetoLines rest)
    | "queuing_stability"     => return .queuingStability (← parseQueuingLines rest)
    | "error_budget"          => return .errorBudget (← parseErrorBudgetLines rest)
    | "schedule_gap"          => return .scheduleGap (← parseScheduleGapLines rest)
    | "gemm_hk_floor"         => return .gemmHkFloor (← parseGemmHkFloorLines rest)
    | "ktier_aligned_floor"   => return .ktierAlignedFloor (← parseKTierAlignedFloorLines rest)
    | "revolve_remat_floor"   => return .revolveRematFloor (← parseRevolveRematFloorLines rest)
    | "hbl_contraction_floor" => return .hblContractionFloor (← parseHblContractionFloorLines rest)
    | "fft_io_floor"          => return .fftIoFloor (← parseFftIoFloorLines rest)
    | other                   => throw s!"unknown certificate kind: {other}"
  | first :: _ =>
    throw s!"first directive must be 'KIND <kind>', got: {first}"

/-- Parse and verify a canonical witness text using the proven-sound `checkCertificate`. -/
def verifyCertificateText (text : String) : Except String String := do
  let cert ← parseCertificateText text
  if checkCertificate cert then
    Except.ok cert.kindName
  else
    Except.error s!"certificate mathematical axioms failed for {cert.kindName}"

/-! ## Section 12: Kernel-Checked Concrete Witness Examples -/

theorem sample_farkas_wall_verified :
    let w : FarkasWallWitness := {
      tStar := ⟨10, 1, Nat.zero_lt_one⟩
      walls := {
        x0 := ⟨6, 1, Nat.zero_lt_one⟩,  x1 := ⟨2, 1, Nat.zero_lt_one⟩
        x2 := ⟨1, 1, Nat.zero_lt_one⟩,  x3 := ⟨10, 1, Nat.zero_lt_one⟩
        x4 := ⟨4, 1, Nat.zero_lt_one⟩,  x5 := ⟨3, 1, Nat.zero_lt_one⟩
        x6 := ⟨0, 1, Nat.zero_lt_one⟩,  x7 := ⟨1, 2, by omega⟩
      }
      dual := {
        x0 := ExactRat.zero, x1 := ExactRat.zero
        x2 := ExactRat.zero, x3 := ExactRat.one
        x4 := ExactRat.zero, x5 := ExactRat.zero
        x6 := ExactRat.zero, x7 := ExactRat.zero
      }
    }
    checkFarkasWall w = true ∧ SpecFarkasWall w := by
  dsimp only
  have h : checkFarkasWall {
      tStar := ⟨10, 1, Nat.zero_lt_one⟩
      walls := {
        x0 := ⟨6, 1, Nat.zero_lt_one⟩,  x1 := ⟨2, 1, Nat.zero_lt_one⟩
        x2 := ⟨1, 1, Nat.zero_lt_one⟩,  x3 := ⟨10, 1, Nat.zero_lt_one⟩
        x4 := ⟨4, 1, Nat.zero_lt_one⟩,  x5 := ⟨3, 1, Nat.zero_lt_one⟩
        x6 := ⟨0, 1, Nat.zero_lt_one⟩,  x7 := ⟨1, 2, by omega⟩
      }
      dual := {
        x0 := ExactRat.zero, x1 := ExactRat.zero
        x2 := ExactRat.zero, x3 := ExactRat.one
        x4 := ExactRat.zero, x5 := ExactRat.zero
        x6 := ExactRat.zero, x7 := ExactRat.zero
      }
    } = true := rfl
  exact ⟨h, checkFarkasWall_sound _ h⟩

end Proofline.PCC

/-! ## Executable CLI Entry Point (`lean --run proofs/ProofCarryingChecker.lean <cert_file>`) -/

def main (args : List String) : IO UInt32 := do
  match args with
  | [filePath] =>
    try
      let content ← IO.FS.readFile filePath
      match Proofline.PCC.verifyCertificateText content with
      | .ok kind =>
        IO.println s!"VERIFIED: {kind}"
        return 0
      | .error reason =>
        IO.println s!"REJECTED: {reason}"
        return 1
    catch err =>
      IO.println s!"REJECTED: failed to read file '{filePath}': {err}"
      return 1
  | _ =>
    IO.println "REJECTED: usage: ProofCarryingChecker.lean <cert_file>"
    return 1
