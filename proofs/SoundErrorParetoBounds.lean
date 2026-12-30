import Std

/-!
# SoundErrorParetoBounds.lean

Standalone Lean 4 (`import Std`, zero Mathlib, zero external dependencies).
Formalizes Pillar 2 of Proofline's Formal Five Pillars:
**Sound Error-Bound & Precision-Speedup Pareto Frontier**, building strictly
beyond `NumericalRoundoffLaunchBounds.lean` without duplicating its `SumTree`
summation or single-scalar midpoint bounds:

1. **Higham `γ_n = n·u / (1 - n·u)` Recurrence, Composition, Mixed-Precision
   Dot-Product Bound & Accumulator-Width Dominance**:
   - Exact Higham recurrence `(1 + γ_n)(1 + u) - 1 ≤ γ_{n+1}` and inductive
     derivation of `(1 + u)^n - 1 ≤ γ_n`.
   - Higham Lemma 3.3 composition law `γ_m + γ_n + γ_m·γ_n ≤ γ_{m+n}`.
   - Mixed-precision inner-product forward error bound separating input/weight
     quantization `u_in` from accumulator roundoff `u_acc`.
   - Accumulator-width dominance (`u_2 = c·u_1` ⇒ `c·γ_n(u_1) ≤ γ_n(u_2)`),
     with concrete IEEE 754 theorems proving FP32 accumulation beats FP16
     accumulation by at least `2^{13} = 8192×` (and BF16 by `2^{16} = 65536×`),
     plus exact breakdown of FP16 accumulation at `n = 2048`.

2. **Affine Arithmetic Enclosure Soundness, Attainability & Strict Tightness
   vs. Naive Interval Arithmetic**:
   - Soundness of `AffineForm m` over all noise valuations `|ε_i| ≤ 1`,
     exact preservation of linear combinations, and constructive sharpness
     (attaining noise vectors hitting `center ± radius`).
   - Exact cancellation `(x - x).radius = 0` vs. naive interval arithmetic's
     radius doubling `(I - I).radius = 2 · I.radius`.
   - Universal non-worsening on linear operations and strict tightness on
     correlated contractive residual skips `y = x + (-α)x`.

3. **Depth & Recurrent-Step Lipschitz Error Propagation**:
   - General unrolling `e_{k+1} ≤ L·e_k + δ` ⇒ `e_K ≤ L^K·e_0 + δ·∑_{j<K} L^j`.
   - Exact geometric identity `(1 - L)·∑_{j<K} L^j = 1 - L^K` yielding:
     - Neutral (`L = 1`): linear growth `e_0 + K·δ`;
     - Contractive (`0 ≤ L < 1`): uniform depth-independent ceiling `e_0 + δ/(1 - L)`
       and invariant error ball `e_0 ≤ δ/(1 - L) → ∀ K, e_K ≤ δ/(1 - L)`;
     - Expansive (`L > 1`): exponential blowup `L^K·e_0 + δ·(L^K - 1)/(L - 1)`
       with explicit contractive-vs-expansive separation witness.
   - Exact affine decomposition of sequential multi-layer and `K`-step recurrent
     networks (`propError e0 layers = prodLip layers * e0 + weightedLocalError layers`),
     certifying exact linearity of end-to-end error in per-layer local errors.

4. **Block-Scaled Low-Bit Dynamic Range Safety & Pareto Non-Dominance**:
   - Exact necessary and sufficient containment criteria for block-scaled formats
     (`MXFP8` / `NVFP4`): no overflow iff `max_abs ≤ max_normal * scale`,
     no underflow iff `min_normal * scale ≤ min_sig`, scale existence iff
     `max_abs * min_normal ≤ min_sig * max_normal`, bounded-scale characterization,
     and an explicit `NVFP4`-vs-`MXFP8` dynamic-range separation witness.
   - Strict partial order of Pareto dominance, preservation of minimum feasible
     latency under dominance pruning, strict latency-vs-error tradeoff along the
     non-dominated frontier, and monotonicity of optimal latency `T*(ε_tol)` in `ε_tol`.
-/

namespace Proofline.ErrorPareto

set_option autoImplicit false
set_option maxRecDepth 16384
set_option maxHeartbeats 4000000

/-! ## Elementary Rational Arithmetic & Finite Sum Helpers -/

theorem rat_inv_mul_cancel {x : Rat} (hx : x ≠ 0) : x⁻¹ * x = 1 :=
  Rat.inv_mul_cancel x hx

theorem rat_mul_inv_cancel {x : Rat} (hx : x ≠ 0) : x * x⁻¹ = 1 := by
  rw [Rat.mul_comm]
  exact Rat.inv_mul_cancel x hx

theorem rat_inv_pos {x : Rat} (hx : 0 < x) : 0 < x⁻¹ :=
  Rat.inv_pos.mpr hx

theorem rat_mul_nonneg {a b : Rat} (ha : 0 ≤ a) (hb : 0 ≤ b) : 0 ≤ a * b := by
  have h := Rat.mul_le_mul_of_nonneg_right ha hb
  simpa only [Rat.zero_mul] using h

theorem rat_mul_pos {a b : Rat} (ha : 0 < a) (hb : 0 < b) : 0 < a * b := by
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

theorem rat_mul_le_mul_nonneg_right {a b c : Rat} (hab : a ≤ b) (hc : 0 ≤ c) :
    a * c ≤ b * c :=
  Rat.mul_le_mul_of_nonneg_right hab hc

theorem rat_mul_le_mul_nonneg_left {a b c : Rat} (ha : 0 ≤ a) (hbc : b ≤ c) :
    a * b ≤ a * c := by
  rw [Rat.mul_comm a b, Rat.mul_comm a c]
  exact Rat.mul_le_mul_of_nonneg_right hbc ha

theorem rat_mul_lt_mul_pos_right {a b c : Rat} (hab : a < b) (hc : 0 < c) :
    a * c < b * c := by
  have hp := rat_mul_pos (show 0 < b - a by grind) hc
  grind

theorem rat_mul_lt_mul_pos_left {a b c : Rat} (ha : 0 < a) (hbc : b < c) :
    a * b < a * c := by
  rw [Rat.mul_comm a b, Rat.mul_comm a c]
  exact rat_mul_lt_mul_pos_right hbc ha

theorem rat_cancel_pos_right {a b c : Rat} (hc : 0 < c) (h : a * c ≤ b * c) :
    a ≤ b := by
  by_cases hle : a ≤ b
  · exact hle
  · have hp := rat_mul_pos (show 0 < a - b by grind) hc
    grind

theorem rat_cancel_lt_pos_right {a b c : Rat} (hc : 0 < c) (h : a * c < b * c) :
    a < b := by
  by_cases hlt : a < b
  · exact hlt
  · have hle := rat_mul_le_mul_nonneg_right (show b ≤ a by grind) (show 0 ≤ c by grind)
    grind

theorem rat_div_mul_cancel {a b : Rat} (hb : b ≠ 0) : (a / b) * b = a := by
  rw [Rat.div_def, Rat.mul_assoc, rat_inv_mul_cancel hb, Rat.mul_one]

theorem rat_mul_div_cancel {a b : Rat} (hb : b ≠ 0) : (a * b) / b = a := by
  rw [Rat.div_def, Rat.mul_assoc, rat_mul_inv_cancel hb, Rat.mul_one]

theorem rat_div_nonneg {a b : Rat} (ha : 0 ≤ a) (hb : 0 < b) : 0 ≤ a / b := by
  rw [Rat.div_def]
  exact rat_mul_nonneg ha (by have := rat_inv_pos hb; grind)

theorem rat_div_pos {a b : Rat} (ha : 0 < a) (hb : 0 < b) : 0 < a / b := by
  rw [Rat.div_def]
  exact rat_mul_pos ha (rat_inv_pos hb)

theorem rat_div_le_div_right {a b c : Rat} (hab : a ≤ b) (hc : 0 < c) :
    a / c ≤ b / c := by
  rw [Rat.div_def, Rat.div_def]
  exact rat_mul_le_mul_nonneg_right hab (by have := rat_inv_pos hc; grind)

theorem rat_div_lt_div_right {a b c : Rat} (hab : a < b) (hc : 0 < c) :
    a / c < b / c := by
  rw [Rat.div_def, Rat.div_def]
  exact rat_mul_lt_mul_pos_right hab (rat_inv_pos hc)

theorem rat_div_le_iff {a b c : Rat} (hb : 0 < b) : a / b ≤ c ↔ a ≤ c * b := by
  have hne : b ≠ 0 := by grind
  constructor
  · intro h
    have hm := rat_mul_le_mul_nonneg_right h (show 0 ≤ b by grind)
    rw [rat_div_mul_cancel hne] at hm
    exact hm
  · intro h
    apply rat_cancel_pos_right hb
    rw [rat_div_mul_cancel hne]
    exact h

theorem rat_le_div_iff {a b c : Rat} (hc : 0 < c) : a ≤ b / c ↔ a * c ≤ b := by
  have hne : c ≠ 0 := by grind
  constructor
  · intro h
    have hm := rat_mul_le_mul_nonneg_right h (show 0 ≤ c by grind)
    rw [rat_div_mul_cancel hne] at hm
    exact hm
  · intro h
    apply rat_cancel_pos_right hc
    rw [rat_div_mul_cancel hne]
    exact h

theorem rat_div_anti_denom {q r1 r2 : Rat} (hq : 0 ≤ q) (hr1 : 0 < r1) (h12 : r1 ≤ r2) :
    q / r2 ≤ q / r1 := by
  have hr2 : 0 < r2 := by grind
  have h1ne : r1 ≠ 0 := by grind
  have h2ne : r2 ≠ 0 := by grind
  apply rat_cancel_pos_right (rat_mul_pos hr1 hr2)
  have hlhs : (q / r2) * (r1 * r2) = q * r1 := by
    calc
      (q / r2) * (r1 * r2) = ((q / r2) * r2) * r1 := by grind
      _ = q * r1 := by rw [rat_div_mul_cancel h2ne]
  have hrhs : (q / r1) * (r1 * r2) = q * r2 := by
    calc
      (q / r1) * (r1 * r2) = ((q / r1) * r1) * r2 := by grind
      _ = q * r2 := by rw [rat_div_mul_cancel h1ne]
  rw [hlhs, hrhs]
  exact rat_mul_le_mul_nonneg_left hq h12

theorem rat_abs_of_nonneg {x : Rat} (h : 0 ≤ x) : x.abs = x :=
  Rat.abs_of_nonneg h

theorem rat_abs_of_neg {x : Rat} (h : x < 0) : x.abs = -x := by
  have hle : x ≤ 0 := by grind
  exact Rat.abs_of_nonpos hle

theorem rat_abs_bounds (x : Rat) : -x.abs ≤ x ∧ x ≤ x.abs := by
  by_cases h : 0 ≤ x
  · rw [rat_abs_of_nonneg h]; grind
  · rw [rat_abs_of_neg (show x < 0 by grind)]; grind

theorem rat_abs_nonneg (x : Rat) : 0 ≤ x.abs := by
  have h := rat_abs_bounds x
  grind

theorem rat_abs_le_iff {x a : Rat} : x.abs ≤ a ↔ -a ≤ x ∧ x ≤ a := by
  by_cases h : 0 ≤ x
  · rw [rat_abs_of_nonneg h]; grind
  · rw [rat_abs_of_neg (show x < 0 by grind)]; grind

theorem rat_abs_zero : (0 : Rat).abs = 0 :=
  rat_abs_of_nonneg (by decide)

theorem rat_abs_neg (x : Rat) : (-x).abs = x.abs := by
  by_cases h : 0 ≤ x
  · by_cases h0 : x = 0
    · subst h0; simp
    · rw [rat_abs_of_nonneg h, rat_abs_of_neg (show -x < 0 by grind)]; grind
  · rw [rat_abs_of_neg (show x < 0 by grind), rat_abs_of_nonneg (show 0 ≤ -x by grind)]

theorem rat_abs_add (x y : Rat) : (x + y).abs ≤ x.abs + y.abs := by
  have hx := rat_abs_bounds x
  have hy := rat_abs_bounds y
  exact rat_abs_le_iff.mpr ⟨by grind, by grind⟩

theorem rat_abs_sub (x y : Rat) : (x - y).abs ≤ x.abs + y.abs := by
  have h : x - y = x + (-y) := by grind
  rw [h, ← rat_abs_neg y]
  exact rat_abs_add x (-y)

theorem rat_abs_mul (x y : Rat) : (x * y).abs = x.abs * y.abs := by
  by_cases hx : 0 ≤ x
  · by_cases hy : 0 ≤ y
    · rw [rat_abs_of_nonneg hx, rat_abs_of_nonneg hy,
          rat_abs_of_nonneg (rat_mul_nonneg hx hy)]
    · have hyn : 0 ≤ -y := by grind
      have hp : 0 ≤ x * (-y) := rat_mul_nonneg hx hyn
      rw [rat_abs_of_nonneg hx, rat_abs_of_neg (show y < 0 by grind)]
      have hxy : x * y ≤ 0 := by grind
      rw [Rat.abs_of_nonpos hxy]
      grind
  · by_cases hy : 0 ≤ y
    · have hxn : 0 ≤ -x := by grind
      have hp : 0 ≤ (-x) * y := rat_mul_nonneg hxn hy
      rw [rat_abs_of_neg (show x < 0 by grind), rat_abs_of_nonneg hy]
      have hxy : x * y ≤ 0 := by grind
      rw [Rat.abs_of_nonpos hxy]
      grind
    · have hxn : 0 ≤ -x := by grind
      have hyn : 0 ≤ -y := by grind
      have hp : 0 ≤ (-x) * (-y) := rat_mul_nonneg hxn hyn
      rw [rat_abs_of_neg (show x < 0 by grind), rat_abs_of_neg (show y < 0 by grind)]
      have hxy : 0 ≤ x * y := by grind
      rw [rat_abs_of_nonneg hxy]
      grind

/-- Exact integer-exponent power on `Rat`. -/
def ratPow (x : Rat) : Nat → Rat
  | 0 => 1
  | n + 1 => ratPow x n * x

theorem ratPow_nonneg {x : Rat} (hx : 0 ≤ x) (n : Nat) : 0 ≤ ratPow x n := by
  induction n with
  | zero => simp [ratPow]; grind
  | succ n ih => exact rat_mul_nonneg ih hx

theorem ratPow_pos {x : Rat} (hx : 0 < x) (n : Nat) : 0 < ratPow x n := by
  induction n with
  | zero => simp [ratPow]; grind
  | succ n ih => exact rat_mul_pos ih hx

theorem ratPow_one (n : Nat) : ratPow 1 n = 1 := by
  induction n with
  | zero => rfl
  | succ n ih => simp [ratPow, ih]

theorem ratPow_le_one {x : Rat} (hx0 : 0 ≤ x) (hx1 : x ≤ 1) (n : Nat) :
    ratPow x n ≤ 1 := by
  induction n with
  | zero => simp [ratPow]
  | succ n ih =>
    have h1 := rat_mul_le_mul_nonneg_right ih hx0
    have h2 : (1 : Rat) * x ≤ 1 := by grind
    change ratPow x n * x ≤ 1
    grind

theorem ratPow_mono_exp {x : Rat} (hx : 1 ≤ x) {a b : Nat} (hab : a ≤ b) :
    ratPow x a ≤ ratPow x b := by
  obtain ⟨k, rfl⟩ : ∃ k, b = a + k := ⟨b - a, by omega⟩
  induction k with
  | zero => simp
  | succ k ih =>
    have hnn := ratPow_nonneg (show 0 ≤ x by grind) (a + k)
    have hstep : ratPow x (a + k) ≤ ratPow x (a + k) * x := by
      have hm := rat_mul_le_mul_nonneg_left hnn hx
      grind
    change ratPow x a ≤ ratPow x (a + k) * x
    grind

theorem ratPow_anti_exp {x : Rat} (hx0 : 0 ≤ x) (hx1 : x ≤ 1) {a b : Nat} (hab : a ≤ b) :
    ratPow x b ≤ ratPow x a := by
  obtain ⟨k, rfl⟩ : ∃ k, b = a + k := ⟨b - a, by omega⟩
  induction k with
  | zero => simp
  | succ k ih =>
    have hnn := ratPow_nonneg hx0 (a + k)
    have hstep : ratPow x (a + k) * x ≤ ratPow x (a + k) := by
      have hm := rat_mul_le_mul_nonneg_left hnn hx1
      grind
    change ratPow x (a + k) * x ≤ ratPow x a
    grind

theorem ratPow_add (x : Rat) (m n : Nat) :
    ratPow x (m + n) = ratPow x m * ratPow x n := by
  induction n with
  | zero => simp [ratPow]
  | succ n ih =>
    have heq : m + (n + 1) = (m + n) + 1 := by omega
    rw [heq, ratPow, ratPow, ih, Rat.mul_assoc]

/-- Finite rational sum `∑_{i : Fin m} f i`. -/
def sumFin : (m : Nat) → (Fin m → Rat) → Rat
  | 0, _ => 0
  | m + 1, f => sumFin m (fun i => f i.castSucc) + f (Fin.last m)

theorem sumFin_zero (m : Nat) : sumFin m (fun _ => 0) = 0 := by
  induction m with
  | zero => rfl
  | succ m ih => simp [sumFin, ih]; grind

theorem sumFin_congr {m : Nat} {f g : Fin m → Rat} (h : ∀ i, f i = g i) :
    sumFin m f = sumFin m g := by
  induction m with
  | zero => rfl
  | succ m ih =>
    simp only [sumFin]
    rw [ih (fun i => h i.castSucc), h (Fin.last m)]

theorem sumFin_add (m : Nat) (f g : Fin m → Rat) :
    sumFin m (fun i => f i + g i) = sumFin m f + sumFin m g := by
  induction m with
  | zero => simp [sumFin]; grind
  | succ m ih =>
    simp only [sumFin]
    rw [ih]
    grind

theorem sumFin_sub (m : Nat) (f g : Fin m → Rat) :
    sumFin m (fun i => f i - g i) = sumFin m f - sumFin m g := by
  induction m with
  | zero => simp [sumFin]; grind
  | succ m ih =>
    simp only [sumFin]
    rw [ih]
    grind

theorem sumFin_scale (m : Nat) (c : Rat) (f : Fin m → Rat) :
    sumFin m (fun i => c * f i) = c * sumFin m f := by
  induction m with
  | zero => simp [sumFin]
  | succ m ih =>
    simp only [sumFin]
    rw [ih]
    grind

theorem sumFin_le {m : Nat} {f g : Fin m → Rat} (h : ∀ i, f i ≤ g i) :
    sumFin m f ≤ sumFin m g := by
  induction m with
  | zero => simp [sumFin]
  | succ m ih =>
    simp only [sumFin]
    have h1 := ih (fun i => h i.castSucc)
    have h2 := h (Fin.last m)
    grind

theorem sumFin_nonneg {m : Nat} {f : Fin m → Rat} (h : ∀ i, 0 ≤ f i) :
    0 ≤ sumFin m f := by
  have hle := sumFin_le (f := fun _ => (0 : Rat)) (g := f) h
  rw [sumFin_zero] at hle
  exact hle

theorem sumFin_abs_le (m : Nat) (f : Fin m → Rat) :
    (sumFin m f).abs ≤ sumFin m (fun i => (f i).abs) := by
  induction m with
  | zero =>
    simp only [sumFin, rat_abs_zero]
    exact Rat.le_refl
  | succ m ih =>
    simp only [sumFin]
    have ha := rat_abs_add (sumFin m (fun i => f i.castSucc)) (f (Fin.last m))
    have hi := ih (fun i => f i.castSucc)
    grind

/-! ## Section 1: Higham `γ_n` Recurrence, Composition, Mixed-Precision Dot Product & Accumulator Dominance -/

/-- Exact Higham roundoff factor `γ_n(u) = (n · u) / (1 - n · u)`. -/
def highamGamma (u : Rat) (n : Nat) : Rat :=
  ((n : Rat) * u) / (1 - (n : Rat) * u)

theorem higham_gamma_zero (u : Rat) : highamGamma u 0 = 0 := by
  unfold highamGamma
  grind

theorem higham_gamma_nonneg {u : Rat} {n : Nat} (hu : 0 ≤ u) (hnu : (n : Rat) * u < 1) :
    0 ≤ highamGamma u n := by
  unfold highamGamma
  exact rat_div_nonneg (rat_mul_nonneg (by grind) hu) (by grind)

theorem higham_one_add_gamma {u : Rat} {n : Nat} (hnu : (n : Rat) * u < 1) :
    1 + highamGamma u n = 1 / (1 - (n : Rat) * u) := by
  unfold highamGamma
  have hne : 1 - (n : Rat) * u ≠ 0 := by grind
  have hpos : 0 < 1 - (n : Rat) * u := by grind
  have hmul : (1 + ((n : Rat) * u) / (1 - (n : Rat) * u)) * (1 - (n : Rat) * u) = 1 := by
    have hd := rat_div_mul_cancel (a := (n : Rat) * u) hne
    grind
  have h1 : (1 / (1 - (n : Rat) * u)) * (1 - (n : Rat) * u) = 1 := rat_div_mul_cancel hne
  have heq : (1 + ((n : Rat) * u) / (1 - (n : Rat) * u)) * (1 - (n : Rat) * u) =
      (1 / (1 - (n : Rat) * u)) * (1 - (n : Rat) * u) := by
    rw [hmul, h1]
  have e := congrArg (fun t : Rat => t * (1 - (n : Rat) * u)⁻¹) heq
  simp only [Rat.mul_assoc, rat_mul_inv_cancel hne, Rat.mul_one] at e
  exact e

/-- **Theorem 1.1 (Exact Rational Higham Recurrence)**:
    For `0 ≤ u` and `(n + 1) · u < 1`,
    `(1 + γ_n(u)) · (1 + u) - 1 ≤ γ_{n+1}(u)`. -/
theorem higham_gamma_recurrence_step {u : Rat} {n : Nat}
    (hu : 0 ≤ u) (hnu : ((n + 1 : Nat) : Rat) * u < 1) :
    (1 + highamGamma u n) * (1 + u) - 1 ≤ highamGamma u (n + 1) := by
  have hc : ((n + 1 : Nat) : Rat) = (n : Rat) + 1 := by grind
  have hnu_n : (n : Rat) * u < 1 := by grind
  have hd1 : 0 < 1 - ((n + 1 : Nat) : Rat) * u := by grind
  have hd0 : 0 < 1 - (n : Rat) * u := by grind
  have hle_d : 1 - ((n + 1 : Nat) : Rat) * u ≤ 1 - (n : Rat) * u := by grind
  rw [higham_one_add_gamma hnu_n]
  unfold highamGamma
  have hstep : (1 / (1 - (n : Rat) * u)) * (1 + u) - 1 =
      (((n + 1 : Nat) : Rat) * u) / (1 - (n : Rat) * u) := by
    have hne : 1 - (n : Rat) * u ≠ 0 := by grind
    have hl : ((1 / (1 - (n : Rat) * u)) * (1 + u) - 1) * (1 - (n : Rat) * u) =
        ((n + 1 : Nat) : Rat) * u := by
      have h1 := rat_div_mul_cancel (a := (1 : Rat)) hne
      calc
        ((1 / (1 - (n : Rat) * u)) * (1 + u) - 1) * (1 - (n : Rat) * u)
            = ((1 / (1 - (n : Rat) * u)) * (1 - (n : Rat) * u)) * (1 + u)
              - (1 - (n : Rat) * u) := by grind
        _ = 1 * (1 + u) - (1 - (n : Rat) * u) := by rw [h1]
        _ = ((n + 1 : Nat) : Rat) * u := by grind
    have hr : ((((n + 1 : Nat) : Rat) * u) / (1 - (n : Rat) * u)) * (1 - (n : Rat) * u) =
        ((n + 1 : Nat) : Rat) * u := rat_div_mul_cancel hne
    have heq := hl.trans hr.symm
    have e := congrArg (fun t : Rat => t * (1 - (n : Rat) * u)⁻¹) heq
    simp only [Rat.mul_assoc, rat_mul_inv_cancel hne, Rat.mul_one] at e
    exact e
  rw [hstep]
  exact rat_div_anti_denom (rat_mul_nonneg (by grind) hu) hd1 hle_d

/-- **Corollary 1.2 (Higham Lemma 3.1 via Recurrence Induction)**:
    `(1 + u)^n - 1 ≤ γ_n(u)` whenever `0 ≤ u` and `n · u < 1`. -/
theorem higham_pow_le_gamma {u : Rat} {n : Nat}
    (hu : 0 ≤ u) (hnu : (n : Rat) * u < 1) :
    ratPow (1 + u) n - 1 ≤ highamGamma u n := by
  induction n with
  | zero =>
    simp [ratPow, higham_gamma_zero]; grind
  | succ n ih =>
    have hc : ((n + 1 : Nat) : Rat) = (n : Rat) + 1 := by grind
    have hnu_n : (n : Rat) * u < 1 := by grind
    have hprev := ih hnu_n
    have hstep := higham_gamma_recurrence_step hu hnu
    have hmul : ratPow (1 + u) n * (1 + u) ≤ (1 + highamGamma u n) * (1 + u) :=
      rat_mul_le_mul_nonneg_right (by grind) (by grind)
    change ratPow (1 + u) n * (1 + u) - 1 ≤ highamGamma u (n + 1)
    grind

/-- **Theorem 1.3 (Higham Lemma 3.3 Composition Law)**:
    `γ_m(u) + γ_n(u) + γ_m(u) · γ_n(u) ≤ γ_{m+n}(u)` whenever `0 ≤ u` and `(m + n) · u < 1`. -/
theorem higham_gamma_compose {u : Rat} {m n : Nat}
    (hu : 0 ≤ u) (hmn : ((m + n : Nat) : Rat) * u < 1) :
    highamGamma u m + highamGamma u n + highamGamma u m * highamGamma u n ≤
      highamGamma u (m + n) := by
  have hcast : ((m + n : Nat) : Rat) = (m : Rat) + (n : Rat) := by grind
  have hm_nn : 0 ≤ (m : Rat) * u := rat_mul_nonneg (by grind) hu
  have hn_nn : 0 ≤ (n : Rat) * u := rat_mul_nonneg (by grind) hu
  have hmu : (m : Rat) * u < 1 := by grind
  have hnu : (n : Rat) * u < 1 := by grind
  have hdm : 0 < 1 - (m : Rat) * u := by grind
  have hdn : 0 < 1 - (n : Rat) * u := by grind
  have hdmn : 0 < 1 - ((m + n : Nat) : Rat) * u := by grind
  have hprod : 0 ≤ ((m : Rat) * u) * ((n : Rat) * u) := rat_mul_nonneg hm_nn hn_nn
  have h1m := higham_one_add_gamma hmu
  have h1n := higham_one_add_gamma hnu
  have h1mn := higham_one_add_gamma hmn
  have hlhs_id : highamGamma u m + highamGamma u n + highamGamma u m * highamGamma u n =
      (1 + highamGamma u m) * (1 + highamGamma u n) - 1 := by grind
  rw [hlhs_id, h1m, h1n]
  have hrhs_id : highamGamma u (m + n) = 1 / (1 - ((m + n : Nat) : Rat) * u) - 1 := by grind
  rw [hrhs_id]
  have hprod_eq : (1 / (1 - (m : Rat) * u)) * (1 / (1 - (n : Rat) * u)) =
      1 / ((1 - (m : Rat) * u) * (1 - (n : Rat) * u)) := by
    have hne1 : 1 - (m : Rat) * u ≠ 0 := by grind
    have hne2 : 1 - (n : Rat) * u ≠ 0 := by grind
    have hne12 : (1 - (m : Rat) * u) * (1 - (n : Rat) * u) ≠ 0 := by
      have hp := rat_mul_pos hdm hdn; grind
    have hl : ((1 / (1 - (m : Rat) * u)) * (1 / (1 - (n : Rat) * u))) *
        ((1 - (m : Rat) * u) * (1 - (n : Rat) * u)) = 1 := by
      calc
        ((1 / (1 - (m : Rat) * u)) * (1 / (1 - (n : Rat) * u))) *
            ((1 - (m : Rat) * u) * (1 - (n : Rat) * u))
            = ((1 / (1 - (m : Rat) * u)) * (1 - (m : Rat) * u)) *
              ((1 / (1 - (n : Rat) * u)) * (1 - (n : Rat) * u)) := by grind
        _ = 1 * 1 := by rw [rat_div_mul_cancel hne1, rat_div_mul_cancel hne2]
        _ = 1 := by grind
    have hr : (1 / ((1 - (m : Rat) * u) * (1 - (n : Rat) * u))) *
        ((1 - (m : Rat) * u) * (1 - (n : Rat) * u)) = 1 := rat_div_mul_cancel hne12
    have heq := hl.trans hr.symm
    have e := congrArg (fun t : Rat => t * ((1 - (m : Rat) * u) * (1 - (n : Rat) * u))⁻¹) heq
    simp only [Rat.mul_assoc, rat_mul_inv_cancel hne12, Rat.mul_one] at e
    exact e
  rw [hprod_eq]
  have hden_le : 1 - ((m + n : Nat) : Rat) * u ≤ (1 - (m : Rat) * u) * (1 - (n : Rat) * u) := by
    grind
  have hfrac := rat_div_anti_denom (show (0 : Rat) ≤ 1 by decide) hdmn hden_le
  grind

/-- **Theorem 1.4 (Monotonicity & Exact Scaling Dominance of `γ_n` in `u`)**:
    Reducing unit roundoff `u` by a factor `c ≥ 1` reduces `γ_n` by **at least** `c×`. -/
theorem higham_gamma_monotone_in_u {u1 u2 : Rat} {n : Nat}
    (hu1 : 0 ≤ u1) (h12 : u1 ≤ u2) (hnu2 : (n : Rat) * u2 < 1) :
    highamGamma u1 n ≤ highamGamma u2 n := by
  have hnu1 : (n : Rat) * u1 ≤ (n : Rat) * u2 := rat_mul_le_mul_nonneg_left (by grind) h12
  have hd2 : 0 < 1 - (n : Rat) * u2 := by grind
  have hd1 : 0 < 1 - (n : Rat) * u1 := by grind
  unfold highamGamma
  have h1 : ((n : Rat) * u1) / (1 - (n : Rat) * u1) ≤ ((n : Rat) * u2) / (1 - (n : Rat) * u1) :=
    rat_div_le_div_right hnu1 hd1
  have h2 : ((n : Rat) * u2) / (1 - (n : Rat) * u1) ≤ ((n : Rat) * u2) / (1 - (n : Rat) * u2) :=
    rat_div_anti_denom (rat_mul_nonneg (by grind) (by grind)) hd2 (by grind)
  grind

theorem higham_gamma_ratio_improvement {u1 u2 c : Rat} {n : Nat}
    (hu1 : 0 ≤ u1) (hc : 1 ≤ c) (hscale : u2 = c * u1) (hnu2 : (n : Rat) * u2 < 1) :
    c * highamGamma u1 n ≤ highamGamma u2 n := by
  have hu2 : 0 ≤ u2 := by rw [hscale]; exact rat_mul_nonneg (by grind) hu1
  have h12 : u1 ≤ u2 := by
    have hm := rat_mul_le_mul_nonneg_right hc hu1
    grind
  have hnu1 : (n : Rat) * u1 ≤ (n : Rat) * u2 := rat_mul_le_mul_nonneg_left (by grind) h12
  have hd2 : 0 < 1 - (n : Rat) * u2 := by grind
  have hd1 : 0 < 1 - (n : Rat) * u1 := by grind
  unfold highamGamma
  have hmul_num : c * (((n : Rat) * u1) / (1 - (n : Rat) * u1)) =
      ((n : Rat) * u2) / (1 - (n : Rat) * u1) := by
    rw [Rat.div_def, Rat.div_def, hscale]
    grind
  rw [hmul_num]
  exact rat_div_anti_denom (rat_mul_nonneg (by grind) hu2) hd2 (by grind)

/-! ### Mixed-Precision Inner Product (Separate Input Quantization `u_in` and Accumulator `u_acc`) -/

/-- One perturbed term in a mixed-precision inner product:
    exact factors `(a, b)`, input quantization perturbations `(da, db)`,
    product rounding `dm`, and accumulation addition rounding `ds`. -/
structure DotTerm where
  a : Rat
  b : Rat
  da : Rat
  db : Rat
  dm : Rat
  ds : Rat

def DotTerm.valid (uIn uAcc : Rat) (t : DotTerm) : Prop :=
  t.da.abs ≤ uIn ∧ t.db.abs ≤ uIn ∧ t.dm.abs ≤ uAcc ∧ t.ds.abs ≤ uAcc

def DotTerm.flProd (t : DotTerm) : Rat :=
  (t.a * (1 + t.da)) * (t.b * (1 + t.db)) * (1 + t.dm)

def dotExact : List DotTerm → Rat
  | [] => 0
  | t :: ts => t.a * t.b + dotExact ts

def dotAbs : List DotTerm → Rat
  | [] => 0
  | t :: ts => (t.a * t.b).abs + dotAbs ts

/-- Floating-point evaluation of a mixed-precision dot product:
    single term needs only product rounding; adding to a non-empty partial sum
    applies one accumulator rounding `(1 + t.ds)`. -/
def dotEval : List DotTerm → Rat
  | [] => 0
  | [t] => t.flProd
  | t :: t2 :: ts => (t.flProd + dotEval (t2 :: ts)) * (1 + t.ds)

def ValidDot (uIn uAcc : Rat) : List DotTerm → Prop
  | [] => True
  | t :: ts => t.valid uIn uAcc ∧ ValidDot uIn uAcc ts

private theorem dotAbs_nonneg (ts : List DotTerm) : 0 ≤ dotAbs ts := by
  induction ts with
  | nil => simp [dotAbs]
  | cons t ts ih =>
    simp only [dotAbs]
    have ha := rat_abs_nonneg (t.a * t.b)
    grind

private theorem dotExact_abs_le (ts : List DotTerm) : (dotExact ts).abs ≤ dotAbs ts := by
  induction ts with
  | nil => simp [dotExact, dotAbs]
  | cons t ts ih =>
    simp only [dotExact, dotAbs]
    have ha := rat_abs_add (t.a * t.b) (dotExact ts)
    grind

private theorem one_add_perturb_err {uIn uAcc : Rat} (huIn : 0 ≤ uIn)
    (t : DotTerm) (hv : t.valid uIn uAcc) :
    (t.flProd - t.a * t.b).abs ≤
      (ratPow (1 + uIn) 2 * (1 + uAcc) - 1) * (t.a * t.b).abs := by
  obtain ⟨hda, hdb, hdm, _⟩ := hv
  have hfactor : t.flProd - t.a * t.b =
      (t.a * t.b) * ((1 + t.da) * (1 + t.db) * (1 + t.dm) - 1) := by
    unfold DotTerm.flProd
    grind
  rw [hfactor, rat_abs_mul]
  have herr_expand : (1 + t.da) * (1 + t.db) * (1 + t.dm) - 1 =
      t.da + t.db + t.dm + t.da * t.db + t.da * t.dm + t.db * t.dm + t.da * t.db * t.dm := by
    grind
  have h1 : (t.da * t.db).abs ≤ uIn * uIn := by
    rw [rat_abs_mul]
    have m1 := rat_mul_le_mul_nonneg_right hda (rat_abs_nonneg t.db)
    have m2 := rat_mul_le_mul_nonneg_left huIn hdb
    grind
  have h2 : (t.da * t.dm).abs ≤ uIn * uAcc := by
    rw [rat_abs_mul]
    have m1 := rat_mul_le_mul_nonneg_right hda (rat_abs_nonneg t.dm)
    have m2 := rat_mul_le_mul_nonneg_left huIn hdm
    grind
  have h3 : (t.db * t.dm).abs ≤ uIn * uAcc := by
    rw [rat_abs_mul]
    have m1 := rat_mul_le_mul_nonneg_right hdb (rat_abs_nonneg t.dm)
    have m2 := rat_mul_le_mul_nonneg_left huIn hdm
    grind
  have h4 : (t.da * t.db * t.dm).abs ≤ uIn * uIn * uAcc := by
    rw [rat_abs_mul, rat_abs_mul]
    have m1 := rat_mul_le_mul_nonneg_right hda (rat_abs_nonneg t.db)
    have m2 := rat_mul_le_mul_nonneg_left huIn hdb
    have hab : t.da.abs * t.db.abs ≤ uIn * uIn := by grind
    have m3 := rat_mul_le_mul_nonneg_right hab (rat_abs_nonneg t.dm)
    have m4 := rat_mul_le_mul_nonneg_left (rat_mul_nonneg huIn huIn) hdm
    grind
  have hsum : ((1 + t.da) * (1 + t.db) * (1 + t.dm) - 1).abs ≤
      ratPow (1 + uIn) 2 * (1 + uAcc) - 1 := by
    rw [herr_expand]
    have t1 := rat_abs_add (t.da + t.db + t.dm + t.da * t.db + t.da * t.dm + t.db * t.dm)
      (t.da * t.db * t.dm)
    have t2 := rat_abs_add (t.da + t.db + t.dm + t.da * t.db + t.da * t.dm) (t.db * t.dm)
    have t3 := rat_abs_add (t.da + t.db + t.dm + t.da * t.db) (t.da * t.dm)
    have t4 := rat_abs_add (t.da + t.db + t.dm) (t.da * t.db)
    have t5 := rat_abs_add (t.da + t.db) t.dm
    have t6 := rat_abs_add t.da t.db
    have hexp : ratPow (1 + uIn) 2 * (1 + uAcc) - 1 =
        uIn + uIn + uAcc + uIn * uIn + uIn * uAcc + uIn * uAcc + uIn * uIn * uAcc := by
      simp [ratPow]
      grind
    grind
  rw [Rat.mul_comm]
  exact rat_mul_le_mul_nonneg_right hsum (rat_abs_nonneg (t.a * t.b))

theorem mixed_precision_dot_pow_bound (ts : List DotTerm) {uIn uAcc : Rat}
    (huIn : 0 ≤ uIn) (huAcc : 0 ≤ uAcc) (hv : ValidDot uIn uAcc ts) :
    (dotEval ts - dotExact ts).abs ≤
      (ratPow (1 + uIn) 2 * ratPow (1 + uAcc) ts.length - 1) * dotAbs ts := by
  induction ts with
  | nil =>
    simp only [dotEval, dotExact, dotAbs]
    have h0 : (0 : Rat) - 0 = 0 := by grind
    rw [h0, rat_abs_zero]
    grind
  | cons t rest ih =>
    cases rest with
    | nil =>
      obtain ⟨hvt, _⟩ := hv
      have hp := one_add_perturb_err huIn t hvt
      simp only [dotEval, dotExact, dotAbs, List.length, Rat.add_zero]
      have h1 : ratPow (1 + uAcc) 1 = 1 + uAcc := by simp [ratPow]
      rw [h1]
      exact hp
    | cons t2 tail =>
      obtain ⟨hvt, hvrest⟩ := hv
      have hih := ih hvrest
      have hp := one_add_perturb_err huIn t hvt
      let restL := t2 :: tail
      let e1 := t.flProd - t.a * t.b
      let e2 := dotEval restL - dotExact restL
      let s := t.a * t.b + dotExact restL
      have hdecomp : dotEval (t :: restL) - dotExact (t :: restL) =
          (e1 + e2) * (1 + t.ds) + s * t.ds := by
        simp only [dotEval, dotExact, restL, e1, e2, s]
        grind
      rw [hdecomp]
      have h1ds : (1 + t.ds).abs ≤ 1 + uAcc := by
        have ha := rat_abs_add 1 t.ds
        have h1 : (1 : Rat).abs = 1 := rat_abs_of_nonneg (by decide)
        have hds := hvt.2.2.2
        grind
      have hlen : 1 ≤ restL.length := by simp [restL]
      have hpow_ge : ratPow (1 + uAcc) 1 ≤ ratPow (1 + uAcc) restL.length :=
        ratPow_mono_exp (show 1 ≤ 1 + uAcc by grind) hlen
      have hpow1 : ratPow (1 + uAcc) 1 = 1 + uAcc := by simp [ratPow]
      have hpow_ge' : 1 + uAcc ≤ ratPow (1 + uAcc) restL.length := by
        rw [hpow1] at hpow_ge
        exact hpow_ge
      have huIn2 : 0 ≤ ratPow (1 + uIn) 2 := ratPow_nonneg (by grind) 2
      have hp_lifted : e1.abs ≤
          (ratPow (1 + uIn) 2 * ratPow (1 + uAcc) restL.length - 1) * (t.a * t.b).abs := by
        have hcoef : ratPow (1 + uIn) 2 * (1 + uAcc) - 1 ≤
            ratPow (1 + uIn) 2 * ratPow (1 + uAcc) restL.length - 1 := by
          have hm := rat_mul_le_mul_nonneg_left huIn2 hpow_ge'
          grind
        have hm2 := rat_mul_le_mul_nonneg_right hcoef (rat_abs_nonneg (t.a * t.b))
        dsimp [e1]
        grind
      have he12 : (e1 + e2).abs ≤
          (ratPow (1 + uIn) 2 * ratPow (1 + uAcc) restL.length - 1) *
            ((t.a * t.b).abs + dotAbs restL) := by
        have ha := rat_abs_add e1 e2
        dsimp [e2, restL] at *
        grind
      have hs : s.abs ≤ (t.a * t.b).abs + dotAbs restL := by
        have ha := rat_abs_add (t.a * t.b) (dotExact restL)
        have hr := dotExact_abs_le restL
        dsimp [s]
        grind
      have hterm1 : ((e1 + e2) * (1 + t.ds)).abs ≤
          (ratPow (1 + uIn) 2 * ratPow (1 + uAcc) restL.length - 1) *
            ((t.a * t.b).abs + dotAbs restL) * (1 + uAcc) := by
        rw [rat_abs_mul]
        have m1 := rat_mul_le_mul_nonneg_left (rat_abs_nonneg (e1 + e2)) h1ds
        have m2 := rat_mul_le_mul_nonneg_right he12 (show 0 ≤ 1 + uAcc by grind)
        grind
      have hterm2 : (s * t.ds).abs ≤ ((t.a * t.b).abs + dotAbs restL) * uAcc := by
        rw [rat_abs_mul]
        have hds := hvt.2.2.2
        have m1 := rat_mul_le_mul_nonneg_left (rat_abs_nonneg s) hds
        have m2 := rat_mul_le_mul_nonneg_right hs huAcc
        grind
      have htot := rat_abs_add ((e1 + e2) * (1 + t.ds)) (s * t.ds)
      have hcomb : ((e1 + e2) * (1 + t.ds) + s * t.ds).abs ≤
          (ratPow (1 + uIn) 2 * (ratPow (1 + uAcc) restL.length * (1 + uAcc)) - 1) *
            ((t.a * t.b).abs + dotAbs restL) := by
        calc
          ((e1 + e2) * (1 + t.ds) + s * t.ds).abs
              ≤ ((e1 + e2) * (1 + t.ds)).abs + (s * t.ds).abs := htot
          _ ≤ (ratPow (1 + uIn) 2 * ratPow (1 + uAcc) restL.length - 1) *
                ((t.a * t.b).abs + dotAbs restL) * (1 + uAcc) +
                ((t.a * t.b).abs + dotAbs restL) * uAcc := by grind
          _ = (ratPow (1 + uIn) 2 * (ratPow (1 + uAcc) restL.length * (1 + uAcc)) - 1) *
                ((t.a * t.b).abs + dotAbs restL) := by grind
      have hlen_succ : (t :: restL).length = restL.length + 1 := rfl
      have hdotabs : dotAbs (t :: restL) = (t.a * t.b).abs + dotAbs restL := rfl
      change ((e1 + e2) * (1 + t.ds) + s * t.ds).abs ≤
        (ratPow (1 + uIn) 2 * ratPow (1 + uAcc) (t :: restL).length - 1) * dotAbs (t :: restL)
      rw [hlen_succ, hdotabs]
      simpa only [ratPow] using hcomb

/-- **Theorem 1.5 (Mixed-Precision Inner-Product Higham Bound)**:
    Separates input/weight quantization `u_in` from accumulator Higham factor `γ_n(u_acc)`. -/
theorem mixed_precision_dot_higham_bound (ts : List DotTerm) {uIn uAcc : Rat}
    (huIn : 0 ≤ uIn) (huAcc : 0 ≤ uAcc) (hnu : (ts.length : Rat) * uAcc < 1)
    (hv : ValidDot uIn uAcc ts) :
    (dotEval ts - dotExact ts).abs ≤
      (ratPow (1 + uIn) 2 * (1 + highamGamma uAcc ts.length) - 1) * dotAbs ts := by
  have hpow := mixed_precision_dot_pow_bound ts huIn huAcc hv
  have hgam := higham_pow_le_gamma huAcc hnu
  have huIn2 : 0 ≤ ratPow (1 + uIn) 2 := ratPow_nonneg (by grind) 2
  have hcoef : ratPow (1 + uIn) 2 * ratPow (1 + uAcc) ts.length - 1 ≤
      ratPow (1 + uIn) 2 * (1 + highamGamma uAcc ts.length) - 1 := by
    have hm := rat_mul_le_mul_nonneg_left huIn2 (by grind : ratPow (1 + uAcc) ts.length ≤ 1 + highamGamma uAcc ts.length)
    grind
  have hm2 := rat_mul_le_mul_nonneg_right hcoef (dotAbs_nonneg ts)
  grind

/-! ### Concrete IEEE 754 Accumulator-Width Dominance Witnesses -/

def uFP64 : Rat := 1 / 9007199254740992
def uFP32 : Rat := 1 / 16777216
def uFP16 : Rat := 1 / 2048
def uBF16 : Rat := 1 / 256

private theorem nat_lt_rat {a b : Nat} (h : a < b) : (a : Rat) < (b : Rat) := by
  obtain ⟨k, rfl⟩ : ∃ k, b = a + (k + 1) := ⟨b - a - 1, by omega⟩
  have hcast : ((a + (k + 1) : Nat) : Rat) = (a : Rat) + ((k : Rat) + 1) := by grind
  have hnn : (0 : Rat) ≤ (k : Rat) := by grind
  grind

/-- **Theorem 1.6 (FP32 Accumulator Dominates FP16 Accumulator by ≥ 2^{13} = 8192×)**:
    For every reduction length `n < 2048`, `8192 · γ_n(u_FP32) ≤ γ_n(u_FP16)`. -/
theorem fp32_accum_dominates_fp16_accum {n : Nat} (hn : n < 2048) :
    8192 * highamGamma uFP32 n ≤ highamGamma uFP16 n := by
  have hu : 0 ≤ uFP32 := by unfold uFP32; grind
  have hscale : uFP16 = 8192 * uFP32 := by unfold uFP16 uFP32; grind
  have hnu : (n : Rat) * uFP16 < 1 := by
    have hlt : (n : Rat) < (2048 : Nat) := nat_lt_rat hn
    unfold uFP16
    grind
  exact higham_gamma_ratio_improvement hu (by grind) hscale hnu

/-- **Theorem 1.7 (FP16 Accumulation Breakdown vs. FP32 Safety at K = 2048)**:
    At standard hidden dimension `K = 2048`, FP16 accumulation violates the Higham
    condition `K · u_FP16 = 1`, while FP32 accumulation stays below `1 / 8000`. -/
theorem fp16_accum_breaks_at_2048_while_fp32_safe :
    (2048 : Rat) * uFP16 = 1 ∧ highamGamma uFP32 2048 < 1 / 8000 := by
  unfold uFP16 uFP32 highamGamma
  grind

/-- **Theorem 1.8 (FP32 Accumulator Dominates BF16 Accumulator by ≥ 2^{16} = 65536×)**: -/
theorem fp32_accum_dominates_bf16_accum {n : Nat} (hn : n < 256) :
    65536 * highamGamma uFP32 n ≤ highamGamma uBF16 n := by
  have hu32 : 0 ≤ uFP32 := by unfold uFP32; grind
  have hscale : uBF16 = 65536 * uFP32 := by unfold uBF16 uFP32; grind
  have hnu : (n : Rat) * uBF16 < 1 := by
    have hlt : (n : Rat) < (256 : Nat) := nat_lt_rat hn
    unfold uBF16
    grind
  exact higham_gamma_ratio_improvement hu32 (by grind) hscale hnu

/-! ## Section 2: Affine Arithmetic Enclosure Soundness, Sharpness & Strict Tightness vs. Interval Arithmetic -/

/-- Closed rational interval `[lo, hi]`. -/
structure Interval where
  lo : Rat
  hi : Rat

def Interval.Valid (I : Interval) : Prop := I.lo ≤ I.hi

def Interval.Contains (I : Interval) (x : Rat) : Prop := I.lo ≤ x ∧ x ≤ I.hi

def Interval.radius (I : Interval) : Rat := (I.hi - I.lo) / 2

def iAdd (A B : Interval) : Interval := ⟨A.lo + B.lo, A.hi + B.hi⟩

def iSub (A B : Interval) : Interval := ⟨A.lo - B.hi, A.hi - B.lo⟩

def iScale (c : Rat) (A : Interval) : Interval :=
  if 0 ≤ c then ⟨c * A.lo, c * A.hi⟩ else ⟨c * A.hi, c * A.lo⟩

theorem iAdd_sound {A B : Interval} {x y : Rat}
    (hx : A.Contains x) (hy : B.Contains y) : (iAdd A B).Contains (x + y) := by
  obtain ⟨hx1, hx2⟩ := hx
  obtain ⟨hy1, hy2⟩ := hy
  unfold iAdd Interval.Contains
  exact ⟨by grind, by grind⟩

theorem iSub_sound {A B : Interval} {x y : Rat}
    (hx : A.Contains x) (hy : B.Contains y) : (iSub A B).Contains (x - y) := by
  obtain ⟨hx1, hx2⟩ := hx
  obtain ⟨hy1, hy2⟩ := hy
  unfold iSub Interval.Contains
  exact ⟨by grind, by grind⟩

theorem iScale_sound {A : Interval} {x : Rat} (c : Rat) (hx : A.Contains x) :
    (iScale c A).Contains (c * x) := by
  obtain ⟨hx1, hx2⟩ := hx
  unfold iScale Interval.Contains
  split
  · rename_i hc
    exact ⟨rat_mul_le_mul_nonneg_left hc hx1, rat_mul_le_mul_nonneg_left hc hx2⟩
  · rename_i hc
    have hnc : 0 ≤ -c := by grind
    have h1 := rat_mul_le_mul_nonneg_left hnc hx2
    have h2 := rat_mul_le_mul_nonneg_left hnc hx1
    exact ⟨by grind, by grind⟩

theorem iAdd_radius (A B : Interval) : (iAdd A B).radius = A.radius + B.radius := by
  simp only [iAdd, Interval.radius, Rat.div_def]
  grind

theorem iSub_radius (A B : Interval) : (iSub A B).radius = A.radius + B.radius := by
  simp only [iSub, Interval.radius, Rat.div_def]
  grind

theorem iScale_radius (c : Rat) (A : Interval) : (iScale c A).radius = c.abs * A.radius := by
  unfold iScale Interval.radius
  split
  · rename_i hc
    rw [rat_abs_of_nonneg hc, Rat.div_def, Rat.div_def]
    grind
  · rename_i hc
    rw [rat_abs_of_neg (show c < 0 by grind), Rat.div_def, Rat.div_def]
    grind

/-- **Theorem 2.1 (Naive Interval Cancellation Doubles Radius)**:
    Evaluating `x - x` in naive interval arithmetic loses correlation and yields radius `2 · r`. -/
theorem interval_sub_self_doubles_radius (I : Interval) :
    (iSub I I).radius = 2 * I.radius := by
  rw [iSub_radius]
  grind

/-- Exact rational Affine Form `x_0 + ∑_{i : Fin m} x_i · ε_i` over `m` shared noise symbols. -/
structure AffineForm (m : Nat) where
  center : Rat
  coeffs : Fin m → Rat

/-- Valid noise valuation: every noise symbol satisfies `|ε_i| ≤ 1`. -/
def ValidNoise {m : Nat} (ε : Fin m → Rat) : Prop :=
  ∀ i : Fin m, (ε i).abs ≤ 1

def AffineForm.eval {m : Nat} (a : AffineForm m) (ε : Fin m → Rat) : Rat :=
  a.center + sumFin m (fun i => a.coeffs i * ε i)

def AffineForm.radius {m : Nat} (a : AffineForm m) : Rat :=
  sumFin m (fun i => (a.coeffs i).abs)

def AffineForm.toInterval {m : Nat} (a : AffineForm m) : Interval :=
  ⟨a.center - a.radius, a.center + a.radius⟩

def aConst (m : Nat) (c : Rat) : AffineForm m :=
  ⟨c, fun _ => 0⟩

def aAdd {m : Nat} (x y : AffineForm m) : AffineForm m :=
  ⟨x.center + y.center, fun i => x.coeffs i + y.coeffs i⟩

def aSub {m : Nat} (x y : AffineForm m) : AffineForm m :=
  ⟨x.center - y.center, fun i => x.coeffs i - y.coeffs i⟩

def aScale {m : Nat} (c : Rat) (x : AffineForm m) : AffineForm m :=
  ⟨c * x.center, fun i => c * x.coeffs i⟩

theorem affine_radius_nonneg {m : Nat} (a : AffineForm m) : 0 ≤ a.radius :=
  sumFin_nonneg (fun i => rat_abs_nonneg (a.coeffs i))

theorem affine_toInterval_radius {m : Nat} (a : AffineForm m) :
    a.toInterval.radius = a.radius := by
  simp only [AffineForm.toInterval, Interval.radius, Rat.div_def]
  grind

/-- **Theorem 2.2 (Affine Arithmetic Enclosure Soundness)**:
    For every valid noise assignment `|ε_i| ≤ 1`, `a.eval ε ∈ [center - radius, center + radius]`. -/
theorem affine_eval_sound {m : Nat} (a : AffineForm m) {ε : Fin m → Rat} (hε : ValidNoise ε) :
    a.toInterval.Contains (a.eval ε) := by
  have habs : (sumFin m (fun i => a.coeffs i * ε i)).abs ≤ a.radius := by
    have h1 := sumFin_abs_le m (fun i => a.coeffs i * ε i)
    have h2 : sumFin m (fun i => (a.coeffs i * ε i).abs) ≤ sumFin m (fun i => (a.coeffs i).abs) := by
      apply sumFin_le
      intro i
      rw [rat_abs_mul]
      have hm := rat_mul_le_mul_nonneg_left (rat_abs_nonneg (a.coeffs i)) (hε i)
      grind
    unfold AffineForm.radius
    grind
  have hb := rat_abs_le_iff.mp habs
  unfold AffineForm.toInterval Interval.Contains AffineForm.eval
  exact ⟨by grind, by grind⟩

/-- **Theorem 2.3 (Exact Sharpness / Attainability of Affine Interval Projection)**:
    The enclosure `[center - radius, center + radius]` is exact for a single affine form:
    explicit sign-aligned noise vectors `ε_hi, ε_lo ∈ {-1, 1}^m` attain both endpoints. -/
theorem affine_interval_sharp {m : Nat} (a : AffineForm m) :
    (∃ εHi : Fin m → Rat, ValidNoise εHi ∧ a.eval εHi = a.center + a.radius) ∧
    (∃ εLo : Fin m → Rat, ValidNoise εLo ∧ a.eval εLo = a.center - a.radius) := by
  let sgn : Fin m → Rat := fun i => if 0 ≤ a.coeffs i then 1 else -1
  have hsgn_valid : ValidNoise sgn := by
    intro i
    dsimp [sgn]
    split
    · rw [rat_abs_of_nonneg (by decide)]; exact Rat.le_refl
    · rw [rat_abs_of_neg (by decide)]; decide
  have hneg_valid : ValidNoise (fun i => -sgn i) := by
    intro i
    rw [rat_abs_neg]
    exact hsgn_valid i
  constructor
  · refine ⟨sgn, hsgn_valid, ?_⟩
    unfold AffineForm.eval AffineForm.radius
    have heq : sumFin m (fun i => a.coeffs i * sgn i) = sumFin m (fun i => (a.coeffs i).abs) := by
      apply sumFin_congr
      intro i
      dsimp [sgn]
      split
      · rename_i h; rw [rat_abs_of_nonneg h]; grind
      · rename_i h; rw [rat_abs_of_neg (show a.coeffs i < 0 by grind)]; grind
    rw [heq]
  · refine ⟨fun i => -sgn i, hneg_valid, ?_⟩
    unfold AffineForm.eval AffineForm.radius
    have heq : sumFin m (fun i => a.coeffs i * (-sgn i)) =
        (-1) * sumFin m (fun i => (a.coeffs i).abs) := by
      rw [← sumFin_scale]
      apply sumFin_congr
      intro i
      dsimp [sgn]
      split
      · rename_i h; rw [rat_abs_of_nonneg h]; grind
      · rename_i h; rw [rat_abs_of_neg (show a.coeffs i < 0 by grind)]; grind
    rw [heq]
    grind

/-- **Theorem 2.4 (Exact Preservation of Linear Combinations)**: -/
theorem affine_add_eval {m : Nat} (x y : AffineForm m) (ε : Fin m → Rat) :
    (aAdd x y).eval ε = x.eval ε + y.eval ε := by
  unfold aAdd AffineForm.eval
  have h : sumFin m (fun i => (x.coeffs i + y.coeffs i) * ε i) =
      sumFin m (fun i => x.coeffs i * ε i + y.coeffs i * ε i) :=
    sumFin_congr (fun i => by grind)
  rw [h, sumFin_add]
  grind

theorem affine_sub_eval {m : Nat} (x y : AffineForm m) (ε : Fin m → Rat) :
    (aSub x y).eval ε = x.eval ε - y.eval ε := by
  unfold aSub AffineForm.eval
  have h : sumFin m (fun i => (x.coeffs i - y.coeffs i) * ε i) =
      sumFin m (fun i => x.coeffs i * ε i - y.coeffs i * ε i) :=
    sumFin_congr (fun i => by grind)
  rw [h, sumFin_sub]
  grind

theorem affine_scale_eval {m : Nat} (c : Rat) (x : AffineForm m) (ε : Fin m → Rat) :
    (aScale c x).eval ε = c * x.eval ε := by
  unfold aScale AffineForm.eval
  have h : sumFin m (fun i => c * x.coeffs i * ε i) =
      sumFin m (fun i => c * (x.coeffs i * ε i)) :=
    sumFin_congr (fun i => by grind)
  rw [h, sumFin_scale]
  grind

theorem affine_lincomb_eval {m : Nat} (α β : Rat) (x y : AffineForm m) (ε : Fin m → Rat) :
    (aAdd (aScale α x) (aScale β y)).eval ε = α * x.eval ε + β * y.eval ε := by
  rw [affine_add_eval, affine_scale_eval, affine_scale_eval]

/-- **Theorem 2.5 (Exact Cancellation with Zero Radius)**:
    `x - x` has identically zero center, zero noise coefficients, and zero radius. -/
theorem affine_sub_self_exact_zero {m : Nat} (x : AffineForm m) :
    (aSub x x).center = 0 ∧
    (aSub x x).radius = 0 ∧
    (aSub x x).toInterval = ⟨0, 0⟩ := by
  have hc : (aSub x x).center = 0 := by unfold aSub; grind
  have hr : (aSub x x).radius = 0 := by
    unfold aSub AffineForm.radius
    have h : sumFin m (fun i => (x.coeffs i - x.coeffs i).abs) = sumFin m (fun _ => 0) :=
      sumFin_congr (fun i => by
        have h0 : x.coeffs i - x.coeffs i = 0 := by grind
        rw [h0, rat_abs_zero])
    rw [h, sumFin_zero]
  refine ⟨hc, hr, ?_⟩
  unfold AffineForm.toInterval
  rw [hc, hr]
  have h1 : (0 : Rat) - 0 = 0 := by grind
  have h2 : (0 : Rat) + 0 = 0 := by grind
  rw [h1, h2]

/-- **Theorem 2.6 (Strict Tightness of Affine Arithmetic over Interval Arithmetic on Cancellation)**:
    Whenever `x.radius > 0`, `(aSub x x).radius = 0 < 2 * x.radius = (iSub x.toInterval x.toInterval).radius`. -/
theorem affine_strictly_tighter_than_interval_cancel {m : Nat} (x : AffineForm m)
    (hpos : 0 < x.radius) :
    (aSub x x).radius < (iSub x.toInterval x.toInterval).radius := by
  have hz := (affine_sub_self_exact_zero x).2.1
  rw [hz, interval_sub_self_doubles_radius, affine_toInterval_radius]
  grind

/-- **Theorem 2.7 (Universal Non-Worsening on Linear Operations)**:
    Affine arithmetic radius is ALWAYS `≤` naive interval radius for addition and subtraction. -/
theorem affine_add_radius_le_interval {m : Nat} (x y : AffineForm m) :
    (aAdd x y).radius ≤ (iAdd x.toInterval y.toInterval).radius := by
  rw [iAdd_radius, affine_toInterval_radius, affine_toInterval_radius]
  unfold aAdd AffineForm.radius
  rw [← sumFin_add]
  exact sumFin_le (fun i => rat_abs_add (x.coeffs i) (y.coeffs i))

theorem affine_sub_radius_le_interval {m : Nat} (x y : AffineForm m) :
    (aSub x y).radius ≤ (iSub x.toInterval y.toInterval).radius := by
  rw [iSub_radius, affine_toInterval_radius, affine_toInterval_radius]
  unfold aSub AffineForm.radius
  rw [← sumFin_add]
  exact sumFin_le (fun i => rat_abs_sub (x.coeffs i) (y.coeffs i))

/-- **Theorem 2.8 (Strict Tightness on Correlated Damped Residual Skip `y = x + (-α)·x`)**:
    For `0 < α ≤ 1` and `x.radius > 0`, Affine Arithmetic contracts the error radius to
    `(1 - α) · r`, whereas naive Interval Arithmetic inflates it to `(1 + α) · r`. -/
theorem affine_correlated_residual_strictly_tighter {m : Nat} (x : AffineForm m) {α : Rat}
    (hα0 : 0 < α) (hα1 : α ≤ 1) (hpos : 0 < x.radius) :
    (aAdd x (aScale (-α) x)).radius = (1 - α) * x.radius ∧
    (iAdd x.toInterval (iScale (-α) x.toInterval)).radius = (1 + α) * x.radius ∧
    (aAdd x (aScale (-α) x)).radius < (iAdd x.toInterval (iScale (-α) x.toInterval)).radius := by
  have ha : (aAdd x (aScale (-α) x)).radius = (1 - α) * x.radius := by
    unfold aAdd aScale AffineForm.radius
    rw [← sumFin_scale]
    apply sumFin_congr
    intro i
    dsimp only
    have hf : x.coeffs i + -α * x.coeffs i = (1 - α) * x.coeffs i := by grind
    rw [hf, rat_abs_mul, rat_abs_of_nonneg (show 0 ≤ 1 - α by grind)]
  have hi : (iAdd x.toInterval (iScale (-α) x.toInterval)).radius = (1 + α) * x.radius := by
    rw [iAdd_radius, iScale_radius, affine_toInterval_radius, rat_abs_neg,
        rat_abs_of_nonneg (show 0 ≤ α by grind)]
    grind
  refine ⟨ha, hi, ?_⟩
  rw [ha, hi]
  exact rat_mul_lt_mul_pos_right (by grind) hpos

/-! ## Section 3: Depth & Recurrent-Step Lipschitz Error Propagation -/

/-- Finite geometric series `geomSum L K = ∑_{j=0}^{K-1} L^j`. -/
def geomSum (L : Rat) : Nat → Rat
  | 0 => 0
  | k + 1 => geomSum L k + ratPow L k

theorem geomSum_nonneg {L : Rat} (hL : 0 ≤ L) (K : Nat) : 0 ≤ geomSum L K := by
  induction K with
  | zero => simp [geomSum]
  | succ k ih =>
    simp only [geomSum]
    have hp := ratPow_nonneg hL k
    grind

theorem geomSum_shift (L : Rat) (k : Nat) :
    L * geomSum L k + 1 = geomSum L (k + 1) := by
  induction k with
  | zero => simp [geomSum, ratPow]
  | succ k ih =>
    simp only [geomSum, ratPow] at *
    grind

/-- **Theorem 3.1 (Exact Geometric Series Identity)**:
    `(1 - L) · ∑_{j=0}^{K-1} L^j = 1 - L^K` for all `L : Rat` and `K : Nat`. -/
theorem geomSum_closed_form (L : Rat) (K : Nat) :
    (1 - L) * geomSum L K = 1 - ratPow L K := by
  induction K with
  | zero => simp [geomSum, ratPow]; grind
  | succ k ih =>
    simp only [geomSum, ratPow]
    grind

theorem geomSum_one (K : Nat) : geomSum 1 K = (K : Rat) := by
  induction K with
  | zero => simp [geomSum]
  | succ k ih =>
    simp only [geomSum, ratPow_one, ih]
    grind

/-- **Theorem 3.2 (General Depth / Recurrent-Step Lipschitz Error Unrolling)**:
    If `e_{k+1} ≤ L · e_k + δ` for all `k` with `L ≥ 0`, then for all `K`:
    `e_K ≤ L^K · e_0 + δ · ∑_{j=0}^{K-1} L^j`. -/
theorem lipschitz_recurrence_unroll (e : Nat → Rat) {L δ : Rat} (hL : 0 ≤ L)
    (hstep : ∀ k, e (k + 1) ≤ L * e k + δ) (K : Nat) :
    e K ≤ ratPow L K * e 0 + δ * geomSum L K := by
  induction K with
  | zero =>
    simp [ratPow, geomSum]; grind
  | succ k ih =>
    have h1 := hstep k
    have h2 := rat_mul_le_mul_nonneg_left hL ih
    have hshift := geomSum_shift L k
    have hpow : ratPow L (k + 1) = L * ratPow L k := by
      simp [ratPow, Rat.mul_comm]
    rw [hpow]
    calc
      e (k + 1) ≤ L * e k + δ := h1
      _ ≤ L * (ratPow L k * e 0 + δ * geomSum L k) + δ := by grind
      _ = (L * ratPow L k) * e 0 + δ * (L * geomSum L k + 1) := by grind
      _ = (L * ratPow L k) * e 0 + δ * geomSum L (k + 1) := by rw [hshift]

/-- **Theorem 3.3 (Neutral Regime `L = 1` Linear Error Growth)**: -/
theorem neutral_linear_error_growth (e : Nat → Rat) {δ : Rat}
    (hstep : ∀ k, e (k + 1) ≤ e k + δ) (K : Nat) :
    e K ≤ e 0 + (K : Rat) * δ := by
  have h := lipschitz_recurrence_unroll e (L := 1) (δ := δ) (by decide)
    (fun k => by simpa only [Rat.one_mul] using hstep k) K
  rw [ratPow_one, geomSum_one] at h
  grind

/-- **Theorem 3.4 (Contractive Regime `0 ≤ L < 1`: Uniform Depth-Independent Error Ceiling)**:
    When `0 ≤ L < 1`, the recurrent error is uniformly bounded for ALL depths `K` by
    `L^K · e_0 + δ / (1 - L) ≤ e_0 + δ / (1 - L)`. -/
theorem contractive_geomSum_le {L : Rat} (hL0 : 0 ≤ L) (hL1 : L < 1) (K : Nat) :
    geomSum L K ≤ 1 / (1 - L) := by
  have hpos : 0 < 1 - L := by grind
  rw [rat_le_div_iff hpos]
  have hcf := geomSum_closed_form L K
  have hpow := ratPow_nonneg hL0 K
  grind

theorem contractive_uniform_error_ceiling (e : Nat → Rat) {L δ : Rat}
    (hL0 : 0 ≤ L) (hL1 : L < 1) (hδ : 0 ≤ δ) (he0 : 0 ≤ e 0)
    (hstep : ∀ k, e (k + 1) ≤ L * e k + δ) (K : Nat) :
    e K ≤ ratPow L K * e 0 + δ / (1 - L) ∧ e K ≤ e 0 + δ / (1 - L) := by
  have hu := lipschitz_recurrence_unroll e hL0 hstep K
  have hg := contractive_geomSum_le hL0 hL1 K
  have h1 : δ * geomSum L K ≤ δ / (1 - L) := by
    have hm := rat_mul_le_mul_nonneg_left hδ hg
    rw [Rat.div_def] at hm
    rw [Rat.div_def]
    grind
  have hpow_le : ratPow L K ≤ 1 := ratPow_le_one hL0 (by grind) K
  have h2 : ratPow L K * e 0 ≤ e 0 := by
    have hm := rat_mul_le_mul_nonneg_right hpow_le he0
    grind
  exact ⟨by grind, by grind⟩

/-- **Theorem 3.5 (Contractive Invariant Error Ball)**:
    If `e_0 ≤ δ / (1 - L)` under `0 ≤ L < 1`, then `e_K ≤ δ / (1 - L)` for ALL `K`. -/
theorem contractive_invariant_ball (e : Nat → Rat) {L δ : Rat}
    (hL0 : 0 ≤ L) (hL1 : L < 1) (he0 : e 0 ≤ δ / (1 - L))
    (hstep : ∀ k, e (k + 1) ≤ L * e k + δ) (K : Nat) :
    e K ≤ δ / (1 - L) := by
  have hu := lipschitz_recurrence_unroll e hL0 hstep K
  have hpos : 0 < 1 - L := by grind
  have hne : 1 - L ≠ 0 := by grind
  have hgeom_eq : geomSum L K = (1 - ratPow L K) / (1 - L) := by
    have hcf := geomSum_closed_form L K
    have hr := rat_div_mul_cancel (a := 1 - ratPow L K) hne
    have heq : geomSum L K * (1 - L) = ((1 - ratPow L K) / (1 - L)) * (1 - L) := by
      rw [hr]; grind
    have e' := congrArg (fun t : Rat => t * (1 - L)⁻¹) heq
    simp only [Rat.mul_assoc, rat_mul_inv_cancel hne, Rat.mul_one] at e'
    exact e'
  have hpow_nn := ratPow_nonneg hL0 K
  have hm := rat_mul_le_mul_nonneg_left hpow_nn he0
  have hcomb : ratPow L K * (δ / (1 - L)) + δ * ((1 - ratPow L K) / (1 - L)) = δ / (1 - L) := by
    rw [Rat.div_def, Rat.div_def]
    grind
  rw [hgeom_eq] at hu
  grind

/-- **Theorem 3.6 (Expansive Regime `L > 1`: Exact Exponential Amplification & Lower Bound)**:
    When `L > 1`, `geomSum L K = (L^K - 1)/(L - 1)`, `L^K ≥ 1 + K·(L - 1)`, and any
    exact worst-case recurrence `e_{k+1} = L·e_k + δ` grows strictly exponentially. -/
theorem expansive_geomSum_eq {L : Rat} (hL : 1 < L) (K : Nat) :
    geomSum L K = (ratPow L K - 1) / (L - 1) := by
  have hne : L - 1 ≠ 0 := by grind
  have hcf := geomSum_closed_form L K
  have hr := rat_div_mul_cancel (a := ratPow L K - 1) hne
  have heq : geomSum L K * (L - 1) = ((ratPow L K - 1) / (L - 1)) * (L - 1) := by
    rw [hr]; grind
  have e' := congrArg (fun t : Rat => t * (L - 1)⁻¹) heq
  simp only [Rat.mul_assoc, rat_mul_inv_cancel hne, Rat.mul_one] at e'
  exact e'

theorem bernoulli_expansive_lower_bound {L : Rat} (hL : 1 ≤ L) (K : Nat) :
    1 + (K : Rat) * (L - 1) ≤ ratPow L K := by
  induction K with
  | zero => simp [ratPow]; grind
  | succ k ih =>
    have hc : ((k + 1 : Nat) : Rat) = (k : Rat) + 1 := by grind
    have h1 := rat_mul_le_mul_nonneg_right ih (show 0 ≤ L by grind)
    have h2 : 0 ≤ (k : Rat) * (L - 1) * (L - 1) :=
      rat_mul_nonneg (rat_mul_nonneg (by grind) (by grind)) (by grind)
    change 1 + ((k + 1 : Nat) : Rat) * (L - 1) ≤ ratPow L k * L
    grind

theorem lipschitz_recurrence_exact (e : Nat → Rat) (L δ : Rat)
    (hstep : ∀ k, e (k + 1) = L * e k + δ) (K : Nat) :
    e K = ratPow L K * e 0 + δ * geomSum L K := by
  induction K with
  | zero => simp [ratPow, geomSum]; grind
  | succ k ih =>
    rw [hstep k, ih]
    have hshift := geomSum_shift L k
    have hpow : ratPow L (k + 1) = L * ratPow L k := by simp [ratPow, Rat.mul_comm]
    rw [hpow, ← hshift]
    grind

/-- **Witness 3.7 (Contractive vs. Expansive Separation at Recurrent Depth K = 10)**:
    With identical local rounding error `δ = 1` and `e_0 = 0`, contractive `L = 1/2`
    stays strictly `< 2` at `K = 10`, whereas expansive `L = 2` explodes to `1023`. -/
theorem contractive_vs_expansive_depth10_witness :
    geomSum (1 / 2) 10 < 2 ∧ geomSum 2 10 = 1023 := by
  simp only [geomSum, ratPow]
  grind

/-! ### Exact Affine Decomposition of Sequential & K-Step Recurrent Layer Stacks -/

/-- Forward error propagation through a list of `(L_i, δ_i)` layers starting from `e0`. -/
def propError (e0 : Rat) : List (Rat × Rat) → Rat
  | [] => e0
  | (L, δ) :: rest => propError (L * e0 + δ) rest

/-- Product of layer Lipschitz constants `∏ L_i`. -/
def prodLip : List (Rat × Rat) → Rat
  | [] => 1
  | (L, _) :: rest => L * prodLip rest

/-- Exact suffix-weighted local error `∑_i (∏_{j > i} L_j) · δ_i`. -/
def weightedLocalError : List (Rat × Rat) → Rat
  | [] => 0
  | (_, δ) :: rest => prodLip rest * δ + weightedLocalError rest

/-- **Theorem 3.8 (Exact Affine Decomposition of Sequential Multi-Layer Propagation)**:
    End-to-end error of any sequential layer stack is an exact affine function of `e0`
    and an exact linear combination of per-layer local errors `δ_i`:
    `propError e0 layers = prodLip layers * e0 + weightedLocalError layers`. -/
theorem sequential_layers_affine_decomposition (layers : List (Rat × Rat)) (e0 : Rat) :
    propError e0 layers = prodLip layers * e0 + weightedLocalError layers := by
  induction layers generalizing e0 with
  | nil => simp [propError, prodLip, weightedLocalError]; grind
  | cons hd rest ih =>
    rcases hd with ⟨L, δ⟩
    simp only [propError, prodLip, weightedLocalError]
    rw [ih (L * e0 + δ)]
    grind

/-- Iterating a multi-layer block `K` recurrent steps. -/
def propRecurrent (layers : List (Rat × Rat)) (e0 : Rat) : Nat → Rat
  | 0 => e0
  | k + 1 => propError (propRecurrent layers e0 k) layers

/-- **Theorem 3.9 (Exact Linearity of K-Step Recurrent Multi-Layer Error in Local Errors)**:
    Justifies exact rational MILP and Pareto DP over mixed-precision layer assignments:
    `propRecurrent layers e0 K = L_blk^K * e0 + geomSum L_blk K * weightedLocalError layers`. -/
theorem recurrent_block_error_linear_decomposition (layers : List (Rat × Rat)) (e0 : Rat) (K : Nat) :
    propRecurrent layers e0 K =
      ratPow (prodLip layers) K * e0 +
      geomSum (prodLip layers) K * weightedLocalError layers := by
  have h := lipschitz_recurrence_exact (propRecurrent layers e0) (prodLip layers)
    (weightedLocalError layers)
    (fun k => by
      simp only [propRecurrent]
      exact sequential_layers_affine_decomposition layers (propRecurrent layers e0 k))
    K
  simpa only [propRecurrent, Rat.mul_comm (weightedLocalError layers)] using h

/-! ## Section 4: Block-Scaled Low-Bit Dynamic Range Safety & Pareto Non-Dominance -/

/-- **Theorem 4.1 (Block-Scaled No-Overflow Characterization)**:
    Scaling a block by `scale > 0` avoids overflow iff `maxAbs ≤ maxNormal * scale`. -/
theorem block_scale_no_overflow_iff {maxAbs maxNormal scale : Rat} (hs : 0 < scale) :
    maxAbs / scale ≤ maxNormal ↔ maxAbs ≤ maxNormal * scale :=
  rat_div_le_iff hs

/-- **Theorem 4.2 (Block-Scaled No-Underflow Characterization)**:
    Scaling a block by `scale > 0` avoids underflow iff `minNormal * scale ≤ minSig`. -/
theorem block_scale_no_underflow_iff {minSig minNormal scale : Rat} (hs : 0 < scale) :
    minNormal ≤ minSig / scale ↔ minNormal * scale ≤ minSig :=
  rat_le_div_iff hs

/-- **Theorem 4.3 (Block-Scale Existence iff Dynamic-Range Containment)**:
    For a format with normal range `[minNormal, maxNormal]` (`0 < minNormal ≤ maxNormal`)
    and a block with signal range `[minSig, maxAbs]` (`0 < minSig ≤ maxAbs`),
    there exists a positive block scale avoiding both overflow and underflow
    **if and only if** `maxAbs * minNormal ≤ minSig * maxNormal`
    (equivalently `maxAbs / minSig ≤ maxNormal / minNormal`). -/
theorem block_scale_exists_iff_dynamic_range
    {minNormal maxNormal minSig maxAbs : Rat}
    (hminN : 0 < minNormal) (hmaxN : 0 < maxNormal)
    (hmaxS : 0 < maxAbs) :
    (∃ scale : Rat, 0 < scale ∧ maxAbs ≤ maxNormal * scale ∧ minNormal * scale ≤ minSig) ↔
      maxAbs * minNormal ≤ minSig * maxNormal := by
  constructor
  · rintro ⟨scale, hs, hov, hun⟩
    have h1 := rat_mul_le_mul_nonneg_right hov (show 0 ≤ minNormal by grind)
    have h2 := rat_mul_le_mul_nonneg_right hun (show 0 ≤ maxNormal by grind)
    have hmid : (maxNormal * scale) * minNormal = (minNormal * scale) * maxNormal := by grind
    grind
  · intro hdr
    refine ⟨maxAbs / maxNormal, rat_div_pos hmaxS hmaxN, ?_, ?_⟩
    · have hne : maxNormal ≠ 0 := by grind
      have hmul : maxNormal * (maxAbs / maxNormal) = maxAbs := by
        rw [Rat.mul_comm, rat_div_mul_cancel hne]
      rw [hmul]
      exact Rat.le_refl
    · have hne : maxNormal ≠ 0 := by grind
      apply rat_cancel_pos_right hmaxN
      have hl : (minNormal * (maxAbs / maxNormal)) * maxNormal = maxAbs * minNormal := by
        calc
          (minNormal * (maxAbs / maxNormal)) * maxNormal
              = minNormal * ((maxAbs / maxNormal) * maxNormal) := by grind
          _ = minNormal * maxAbs := by rw [rat_div_mul_cancel hne]
          _ = maxAbs * minNormal := by grind
      rw [hl]
      exact hdr

/-- **Theorem 4.4 (Bounded-Exponent Block Scale Safety Characterization)**:
    When the shared scale factor itself must lie in `[scaleMin, scaleMax]`
    (e.g., E8M0 `[2^{-127}, 2^{127}]` for MXFP8 or FP8 E4M3 `[2^{-6}, 448]` for NVFP4),
    a safe bounded scale exists iff:
    (1) `maxAbs ≤ maxNormal * scaleMax`,
    (2) `minNormal * scaleMin ≤ minSig`, and
    (3) `maxAbs * minNormal ≤ minSig * maxNormal`. -/
theorem bounded_block_scale_exists_iff
    {minNormal maxNormal minSig maxAbs scaleMin scaleMax : Rat}
    (hminN : 0 < minNormal) (hmaxN : 0 < maxNormal)
    (hmaxS : 0 < maxAbs)
    (hsMin : 0 < scaleMin) (hsLe : scaleMin ≤ scaleMax) :
    (∃ scale : Rat, scaleMin ≤ scale ∧ scale ≤ scaleMax ∧
        maxAbs ≤ maxNormal * scale ∧ minNormal * scale ≤ minSig) ↔
      (maxAbs ≤ maxNormal * scaleMax ∧
       minNormal * scaleMin ≤ minSig ∧
       maxAbs * minNormal ≤ minSig * maxNormal) := by
  constructor
  · rintro ⟨scale, hs1, hs2, hov, hun⟩
    have hsPos : 0 < scale := by grind
    have c1 : maxAbs ≤ maxNormal * scaleMax := by
      have hm := rat_mul_le_mul_nonneg_left (show 0 ≤ maxNormal by grind) hs2
      grind
    have c2 : minNormal * scaleMin ≤ minSig := by
      have hm := rat_mul_le_mul_nonneg_left (show 0 ≤ minNormal by grind) hs1
      grind
    have c3 : maxAbs * minNormal ≤ minSig * maxNormal :=
      (block_scale_exists_iff_dynamic_range hminN hmaxN hmaxS).mp ⟨scale, hsPos, hov, hun⟩
    exact ⟨c1, c2, c3⟩
  · rintro ⟨c1, c2, c3⟩
    let sNeed := maxAbs / maxNormal
    let scale := if scaleMin ≤ sNeed then sNeed else scaleMin
    have hne : maxNormal ≠ 0 := by grind
    have hsNeed_le_max : sNeed ≤ scaleMax := (rat_div_le_iff hmaxN).mpr (by grind)
    refine ⟨scale, ?_, ?_, ?_, ?_⟩
    · dsimp [scale]; split <;> grind
    · dsimp [scale]; split <;> grind
    · dsimp [scale]
      split
      · have hm : maxNormal * sNeed = maxAbs := by
          dsimp [sNeed]; rw [Rat.mul_comm, rat_div_mul_cancel hne]
        rw [hm]; exact Rat.le_refl
      · rename_i hlt
        have hsle : sNeed ≤ scaleMin := by grind
        have h1 : maxAbs ≤ maxNormal * scaleMin := by
          have hdiv := (rat_div_le_iff hmaxN).mp hsle
          grind
        exact h1
    · dsimp [scale]
      split
      · apply rat_cancel_pos_right hmaxN
        have hl : (minNormal * sNeed) * maxNormal = maxAbs * minNormal := by
          dsimp [sNeed]
          calc
            (minNormal * (maxAbs / maxNormal)) * maxNormal
                = minNormal * ((maxAbs / maxNormal) * maxNormal) := by grind
            _ = minNormal * maxAbs := by rw [rat_div_mul_cancel hne]
            _ = maxAbs * minNormal := by grind
        rw [hl]
        exact c3
      · exact c2

/-- **Witness 4.5 (NVFP4 vs. MXFP8 Dynamic-Range Separation)**:
    A block with `maxAbs = 12, minSig = 1` (dynamic range ratio `12`):
    - Cannot fit in NVFP4 (`minNormal = 1, maxNormal = 6`, ratio `6`) for ANY positive scale;
    - Fits safely in MXFP8 (`minNormal = 1/64, maxNormal = 448`, ratio `28672`) with `scale = 1`. -/
theorem nvfp4_vs_mxfp8_dynamic_range_witness :
    (¬ ∃ scale : Rat, 0 < scale ∧ (12 : Rat) ≤ 6 * scale ∧ 1 * scale ≤ 1) ∧
    (∃ scale : Rat, (1 / 64 : Rat) ≤ scale ∧ scale ≤ 448 ∧
        (12 : Rat) ≤ 448 * scale ∧ (1 / 64 : Rat) * scale ≤ 1) := by
  constructor
  · intro h
    have hdr := (block_scale_exists_iff_dynamic_range
      (minNormal := 1) (maxNormal := 6) (minSig := 1) (maxAbs := 12)
      (by grind) (by grind) (by grind)).mp h
    grind
  · refine ⟨1, by grind, by grind, by grind, by grind⟩

/-! ### Pareto Frontier Optimality & Monotonicity -/

/-- A mixed-precision configuration evaluated for hardware latency floor,
    sound error upper bound, and dynamic-range safety. -/
structure ConfigPoint where
  lat : Rat
  err : Rat
  safe : Bool

/-- Strict Pareto dominance between range-safe configurations. -/
def Dominates (a b : ConfigPoint) : Prop :=
  a.safe = true ∧ b.safe = true ∧
  a.lat ≤ b.lat ∧ a.err ≤ b.err ∧ (a.lat < b.lat ∨ a.err < b.err)

theorem dominates_irrefl (a : ConfigPoint) : ¬ Dominates a a := by
  intro ⟨_, _, _, _, hstrict⟩
  rcases hstrict with h | h <;> grind

theorem dominates_trans {a b c : ConfigPoint}
    (hab : Dominates a b) (hbc : Dominates b c) : Dominates a c := by
  obtain ⟨ha, _, hla, hea, hsa⟩ := hab
  obtain ⟨_, hc, hlb, heb, hsb⟩ := hbc
  refine ⟨ha, hc, by grind, by grind, ?_⟩
  rcases hsa with h | h
  · exact Or.inl (by grind)
  · exact Or.inr (by grind)

/-- Minimum latency among all range-safe configurations satisfying `err ≤ epsTol`. -/
def minOption (a b : Option Rat) : Option Rat :=
  match a, b with
  | none, y => y
  | x, none => x
  | some x, some y => some (if x ≤ y then x else y)

def minLatencyUnder (configs : List ConfigPoint) (epsTol : Rat) : Option Rat :=
  configs.foldr
    (fun c acc =>
      if c.safe && decide (c.err ≤ epsTol) then minOption (some c.lat) acc else acc)
    none

private theorem minLatencyUnder_cons (c : ConfigPoint) (rest : List ConfigPoint) (epsTol : Rat) :
    minLatencyUnder (c :: rest) epsTol =
      if c.safe && decide (c.err ≤ epsTol) then
        minOption (some c.lat) (minLatencyUnder rest epsTol)
      else
        minLatencyUnder rest epsTol := rfl

private theorem minOption_le_left {x : Rat} {b : Option Rat} :
    ∃ m, minOption (some x) b = some m ∧ m ≤ x := by
  cases b with
  | none => exact ⟨x, rfl, Rat.le_refl⟩
  | some y =>
    dsimp [minOption]
    split
    · exact ⟨x, rfl, Rat.le_refl⟩
    · rename_i h; exact ⟨y, rfl, by grind⟩

private theorem minOption_mono {a1 a2 b1 b2 : Option Rat}
    (ha : ∀ x, a1 = some x → ∃ y, a2 = some y ∧ y ≤ x)
    (hb : ∀ x, b1 = some x → ∃ y, b2 = some y ∧ y ≤ x) :
    ∀ x, minOption a1 b1 = some x → ∃ y, minOption a2 b2 = some y ∧ y ≤ x := by
  cases a1 with
  | none =>
    cases b1 with
    | none => intro x h; simp [minOption] at h
    | some v =>
      intro x h
      dsimp [minOption] at h
      injection h with hxv; subst hxv
      obtain ⟨y, hy, hyle⟩ := hb v rfl
      cases a2 with
      | none => exact ⟨y, by simp [minOption, hy], hyle⟩
      | some w =>
        rw [hy]
        dsimp [minOption]
        split
        · exact ⟨w, rfl, by grind⟩
        · exact ⟨y, rfl, hyle⟩
  | some u =>
    cases b1 with
    | none =>
      intro x h
      dsimp [minOption] at h
      injection h with hxu; subst hxu
      obtain ⟨y, hy, hyle⟩ := ha u rfl
      cases b2 with
      | none => exact ⟨y, by simp [minOption, hy], hyle⟩
      | some w =>
        rw [hy]
        dsimp [minOption]
        split
        · exact ⟨y, rfl, hyle⟩
        · exact ⟨w, rfl, by grind⟩
    | some v =>
      intro x h
      obtain ⟨yu, hyu, hyule⟩ := ha u rfl
      obtain ⟨yv, hyv, hyvle⟩ := hb v rfl
      dsimp [minOption] at h
      rw [hyu, hyv]
      dsimp [minOption]
      split at h
      · injection h with hx; subst hx
        split
        · exact ⟨yu, rfl, hyule⟩
        · exact ⟨yv, rfl, by grind⟩
      · injection h with hx; subst hx
        split
        · exact ⟨yu, rfl, by grind⟩
        · exact ⟨yv, rfl, hyvle⟩

/-- **Theorem 4.6 (Pareto Frontier Monotonicity in `ε_tol`)**:
    Loosening the error tolerance (`eps1 ≤ eps2`) never worsens feasibility and
    never increases the minimum achievable latency:
    if `minLatencyUnder configs eps1 = some t1`, then `∃ t2 ≤ t1` attaining `minLatencyUnder configs eps2`. -/
theorem min_latency_monotone_in_eps_tol (configs : List ConfigPoint) {eps1 eps2 : Rat}
    (heps : eps1 ≤ eps2) {t1 : Rat}
    (h1 : minLatencyUnder configs eps1 = some t1) :
    ∃ t2 : Rat, minLatencyUnder configs eps2 = some t2 ∧ t2 ≤ t1 := by
  induction configs generalizing t1 with
  | nil =>
    simp [minLatencyUnder] at h1
  | cons c rest ih =>
    rw [minLatencyUnder_cons] at h1 ⊢
    by_cases hok1 : c.safe && decide (c.err ≤ eps1)
    · have hok2 : (c.safe && decide (c.err ≤ eps2)) = true := by
        simp only [Bool.and_eq_true, decide_eq_true_eq] at hok1 ⊢
        exact ⟨hok1.1, by grind⟩
      simp only [hok1, ↓reduceIte] at h1
      simp only [hok2, ↓reduceIte]
      exact minOption_mono
        (fun x hx => ⟨x, hx, Rat.le_refl⟩)
        (fun x hx => ih hx)
        t1 h1
    · simp only [hok1] at h1
      obtain ⟨t2, ht2, hle⟩ := ih h1
      by_cases hok2 : c.safe && decide (c.err ≤ eps2)
      · simp only [hok2, ↓reduceIte, ht2]
        dsimp [minOption]
        split
        · exact ⟨c.lat, rfl, by grind⟩
        · exact ⟨t2, rfl, hle⟩
      · simp only [hok2]
        exact ⟨t2, ht2, hle⟩

/-- **Corollary 4.7 (Monotonicity of Infeasibility / UNSAT)**:
    If even a looser tolerance `eps2` is UNSAT, every tighter tolerance `eps1 ≤ eps2` is UNSAT. -/
theorem infeasible_monotone_in_eps_tol (configs : List ConfigPoint) {eps1 eps2 : Rat}
    (heps : eps1 ≤ eps2) (h2 : minLatencyUnder configs eps2 = none) :
    minLatencyUnder configs eps1 = none := by
  cases h1 : minLatencyUnder configs eps1 with
  | none => rfl
  | some t1 =>
    obtain ⟨t2, ht2, _⟩ := min_latency_monotone_in_eps_tol configs heps h1
    rw [h2] at ht2
    cases ht2

private theorem minLatencyUnder_le_mem {configs : List ConfigPoint} {epsTol : Rat} {c : ConfigPoint}
    (hmem : c ∈ configs) (hsafe : c.safe = true) (herr : c.err ≤ epsTol) :
    ∃ t, minLatencyUnder configs epsTol = some t ∧ t ≤ c.lat := by
  induction configs with
  | nil => cases hmem
  | cons d rest ih =>
    rw [minLatencyUnder_cons]
    rcases List.mem_cons.mp hmem with rfl | hrest
    · have hok : (c.safe && decide (c.err ≤ epsTol)) = true := by
        simp [hsafe, herr]
      simp only [hok, ↓reduceIte]
      exact minOption_le_left
    · obtain ⟨t, ht, hle⟩ := ih hrest
      by_cases hok : d.safe && decide (d.err ≤ epsTol)
      · simp only [hok, ↓reduceIte, ht]
        dsimp [minOption]
        split
        · exact ⟨d.lat, rfl, by grind⟩
        · exact ⟨t, rfl, hle⟩
      · simp only [hok]
        exact ⟨t, ht, hle⟩

/-- **Theorem 4.8 (Dominance Pruning Preserves Optimal Latency)**:
    If `a ∈ configs` dominates `b`, then including or dropping `b` leaves
    `minLatencyUnder` identically unchanged for EVERY tolerance `epsTol`. -/
theorem dominated_config_redundant_for_min_latency
    (configs : List ConfigPoint) {a b : ConfigPoint}
    (ha : a ∈ configs) (hdom : Dominates a b) (epsTol : Rat) :
    minLatencyUnder (b :: configs) epsTol = minLatencyUnder configs epsTol := by
  obtain ⟨has, _, hla, hea, _⟩ := hdom
  rw [minLatencyUnder_cons]
  by_cases hok : b.safe && decide (b.err ≤ epsTol)
  · simp only [hok, ↓reduceIte]
    have hberr : b.err ≤ epsTol := by
      simp only [Bool.and_eq_true, decide_eq_true_eq] at hok
      exact hok.2
    have haerr : a.err ≤ epsTol := by grind
    obtain ⟨t, ht, htle⟩ := minLatencyUnder_le_mem ha has haerr
    rw [ht]
    dsimp [minOption]
    split
    · rename_i hbl
      have heq : b.lat = t := by grind
      rw [heq]
    · rfl
  · simp [hok]

/-- **Theorem 4.9 (Strict Tradeoff on Non-Dominated Pareto Frontier)**:
    Between any two safe configurations where `a` does not dominate `b`, strictly lower
    latency implies strictly higher error (and symmetrically). -/
theorem nondominated_frontier_strict_tradeoff {a b : ConfigPoint}
    (has : a.safe = true) (hbs : b.safe = true)
    (hnab : ¬ Dominates a b) :
    (a.lat < b.lat → b.err < a.err) ∧ (a.err < b.err → b.lat < a.lat) := by
  constructor
  · intro hlat
    by_cases herr : b.err < a.err
    · exact herr
    · exfalso
      exact hnab ⟨has, hbs, by grind, by grind, Or.inl hlat⟩
  · intro herr
    by_cases hlat : b.lat < a.lat
    · exact hlat
    · exfalso
      exact hnab ⟨has, hbs, by grind, by grind, Or.inr herr⟩

end Proofline.ErrorPareto

/-! ## Kernel Axiom Verification Ledger -/

#print axioms Proofline.ErrorPareto.higham_gamma_recurrence_step
#print axioms Proofline.ErrorPareto.higham_pow_le_gamma
#print axioms Proofline.ErrorPareto.higham_gamma_compose
#print axioms Proofline.ErrorPareto.higham_gamma_monotone_in_u
#print axioms Proofline.ErrorPareto.higham_gamma_ratio_improvement
#print axioms Proofline.ErrorPareto.mixed_precision_dot_higham_bound
#print axioms Proofline.ErrorPareto.fp32_accum_dominates_fp16_accum
#print axioms Proofline.ErrorPareto.fp16_accum_breaks_at_2048_while_fp32_safe
#print axioms Proofline.ErrorPareto.fp32_accum_dominates_bf16_accum
#print axioms Proofline.ErrorPareto.interval_sub_self_doubles_radius
#print axioms Proofline.ErrorPareto.affine_eval_sound
#print axioms Proofline.ErrorPareto.affine_interval_sharp
#print axioms Proofline.ErrorPareto.affine_lincomb_eval
#print axioms Proofline.ErrorPareto.affine_sub_self_exact_zero
#print axioms Proofline.ErrorPareto.affine_strictly_tighter_than_interval_cancel
#print axioms Proofline.ErrorPareto.affine_add_radius_le_interval
#print axioms Proofline.ErrorPareto.affine_sub_radius_le_interval
#print axioms Proofline.ErrorPareto.affine_correlated_residual_strictly_tighter
#print axioms Proofline.ErrorPareto.lipschitz_recurrence_unroll
#print axioms Proofline.ErrorPareto.geomSum_closed_form
#print axioms Proofline.ErrorPareto.neutral_linear_error_growth
#print axioms Proofline.ErrorPareto.contractive_uniform_error_ceiling
#print axioms Proofline.ErrorPareto.contractive_invariant_ball
#print axioms Proofline.ErrorPareto.expansive_geomSum_eq
#print axioms Proofline.ErrorPareto.bernoulli_expansive_lower_bound
#print axioms Proofline.ErrorPareto.contractive_vs_expansive_depth10_witness
#print axioms Proofline.ErrorPareto.sequential_layers_affine_decomposition
#print axioms Proofline.ErrorPareto.recurrent_block_error_linear_decomposition
#print axioms Proofline.ErrorPareto.block_scale_no_overflow_iff
#print axioms Proofline.ErrorPareto.block_scale_no_underflow_iff
#print axioms Proofline.ErrorPareto.block_scale_exists_iff_dynamic_range
#print axioms Proofline.ErrorPareto.bounded_block_scale_exists_iff
#print axioms Proofline.ErrorPareto.nvfp4_vs_mxfp8_dynamic_range_witness
#print axioms Proofline.ErrorPareto.dominates_irrefl
#print axioms Proofline.ErrorPareto.dominates_trans
#print axioms Proofline.ErrorPareto.min_latency_monotone_in_eps_tol
#print axioms Proofline.ErrorPareto.infeasible_monotone_in_eps_tol
#print axioms Proofline.ErrorPareto.dominated_config_redundant_for_min_latency
#print axioms Proofline.ErrorPareto.nondominated_frontier_strict_tradeoff
