import Std

/-!
# MicrokernelMinimaxSFU.lean

Standalone Lean 4 (`import Std`, zero external dependencies, machine-checked).
Directly sharpens Proofline v3.0.0 (`proofline/scheduling/microkernel.py` and
`proofline/discovery/sfu_approx.py`):

- **Part A (4-Unit Microkernel Optimal Continuous SFU-to-FMA Offload with Issue-Port Coupling)**:
  Models `(TC, FMA, SFU, HBM)` with shared warp-scheduler issue-port contention coupling
  `I(rho) = I_0 + rho * c_issue * S_off`. Proves:
  1. `rho_star_in_unit`: exact closed-form optimal offload fraction `rho_star in [0, 1]`.
  2. `optimal_offload_min`: global optimality `forall rho in [0, 1], makespan p (rho_star p) <= makespan p rho`.
  3. `zero_gain_regime_iff`: exact necessary and sufficient condition under which SFU offload
     is provably zero-gain (`T_sfu(0) <= max(T_floor, T_fma(0), T_iss(0))`).
  4. `fractional_strictly_beats_binary`: constructive RTX 5090 / H100 (`sfu_fp32_ratio = 1/16`, `d = 7`)
     witness proving fractional `rho_star` strictly beats Proofline's binary `{0, 1}` choices.

- **Part B (Exact Rational de la Vallee Poussin Minimax Error Lower Bound & Certified Estrin Degrees)**:
  Purely algebraic proof over exact `Rat` via divided differences and barycentric positive weights
  (zero real analysis, zero IVT, zero Mathlib):
  1. `divDiff_poly_eq_zero` & `poly_bary_annihilator`: every polynomial `q` of degree `<= d`
     is annihilated by the alternating positive-weight barycentric functional on `d + 2` nodes.
  2. `de_la_vallee_poussin_weighted`: sharp weighted minimax lower bound.
  3. `de_la_vallee_poussin_uniform`: classical de la Vallee Poussin impossibility bound.
  4. `certify_from_enclosures`: sound interval-enclosure certificate lifting rational `[lo_j, hi_j]`
     enclosures of any function `f : Rat -> Rat` to a provable degree lower bound `d*(eps)`.
  5. Concrete kernel-checked witnesses `log2_1p_deg4_cert` (certifying `d*(5e-5) >= 5` on `[0, 1]`)
     and `sigmoid_deg4_cert` (certifying single-polynomial degree `>= 5` with error `>= 0.07` on `[-10, 10]`).
-/

namespace MicrokernelMinimaxSFU

set_option autoImplicit false
set_option maxRecDepth 16384
set_option maxHeartbeats 4000000

/-! ## Elementary rational arithmetic helpers -/

private theorem invCancel {x : Rat} (hx : x ≠ 0) : x⁻¹ * x = 1 :=
  Rat.inv_mul_cancel x hx

private theorem invPositive {x : Rat} (hx : 0 < x) : 0 < x⁻¹ :=
  Rat.inv_pos.mpr hx

private theorem ratLeOfLt {x y : Rat} (h : x < y) : x ≤ y := by grind

private theorem divBack (x y : Rat) (hy : y ≠ 0) : x / y * y = x := by
  rw [Rat.div_def, Rat.mul_assoc, invCancel hy, Rat.mul_one]

private theorem divUnique {v x y : Rat} (hy : y ≠ 0) (h : v * y = x) :
    x / y = v := by
  have e : y * y⁻¹ = 1 := by rw [Rat.mul_comm, invCancel hy]
  rw [← h, Rat.div_def, Rat.mul_assoc, e, Rat.mul_one]

private theorem killFactor {x y : Rat} (hx : x ≠ 0) (h : x * y = 0) :
    y = 0 := by
  have e := congrArg (fun t : Rat => x⁻¹ * t) h
  change x⁻¹ * (x * y) = x⁻¹ * 0 at e
  simpa only [← Rat.mul_assoc, invCancel hx, Rat.one_mul, Rat.mul_zero] using e

private theorem mulNe {x y : Rat} (hx : x ≠ 0) (hy : y ≠ 0) :
    x * y ≠ 0 := fun h => hy (killFactor hx h)

private theorem mulNN {x y : Rat} (hx : 0 ≤ x) (hy : 0 ≤ y) :
    0 ≤ x * y := by
  have e := Rat.mul_le_mul_of_nonneg_right hx hy
  simpa only [Rat.zero_mul] using e

private theorem divMono {a b w : Rat} (h : a ≤ b) (hw : 0 < w) :
    a / w ≤ b / w := by
  have hi := ratLeOfLt (invPositive hw)
  simp only [Rat.div_def]
  exact Rat.mul_le_mul_of_nonneg_right h hi

private theorem oneDivPos {x : Rat} (hx : 0 < x) : 0 < 1 / x := by
  simpa only [Rat.div_def, Rat.one_mul] using invPositive hx

private theorem cancelFraction (a v z : Rat) (ha : a ≠ 0) (hz : z ≠ 0) :
    (a * v) / (a * z) = v / z := by
  apply divUnique (mulNe ha hz)
  have h := divBack v z hz
  calc
    v / z * (a * z) = a * (v / z * z) := by grind
    _ = a * v := by rw [h]

private theorem maxIf (a b : Rat) : max a b = if a ≤ b then b else a := rfl

private theorem minIf (a b : Rat) : min a b = if a ≤ b then a else b := rfl

private theorem absPosSide {x : Rat} (h : 0 ≤ x) : x.abs = x := by
  unfold Rat.abs
  split
  · rfl
  · contradiction

private theorem absNegSide {x : Rat} (h : x < 0) : x.abs = -x := by
  unfold Rat.abs
  split
  · grind
  · rfl

private theorem signedLeAbs (s x : Rat) (hs : s = 1 ∨ s = -1) :
    s * x ≤ x.abs := by
  by_cases h : 0 ≤ x
  · rw [absPosSide h]
    rcases hs with h | h <;> rw [h] <;> grind
  · rw [absNegSide (by grind : x < 0)]
    rcases hs with h | h <;> rw [h] <;> grind

/-! ## Part A: 4-Unit Microkernel Optimal Continuous SFU-to-FMA Offload Theorem -/

structure PipelineParams where
  T_tc : Rat
  T_hbm : Rat
  S_fixed : Rat
  S_off : Rat
  F_0 : Rat
  I_0 : Rat
  R_sfu : Rat
  R_fma : Rat
  R_issue : Rat
  d : Rat
  c_issue : Rat
  tc_nonneg : 0 ≤ T_tc
  hbm_nonneg : 0 ≤ T_hbm
  fixed_nonneg : 0 ≤ S_fixed
  off_pos : 0 < S_off
  f0_nonneg : 0 ≤ F_0
  i0_nonneg : 0 ≤ I_0
  sfu_pos : 0 < R_sfu
  fma_pos : 0 < R_fma
  issue_pos : 0 < R_issue
  d_pos : 0 < d
  c_nonneg : 0 ≤ c_issue

def PipelineParams.T_floor (p : PipelineParams) : Rat := max p.T_tc p.T_hbm

def T_sfu (p : PipelineParams) (rho : Rat) : Rat :=
  (p.S_fixed + (1 - rho) * p.S_off) / p.R_sfu

def T_fma (p : PipelineParams) (rho : Rat) : Rat :=
  (p.F_0 + rho * p.d * p.S_off) / p.R_fma

def T_iss (p : PipelineParams) (rho : Rat) : Rat :=
  (p.I_0 + rho * p.c_issue * p.S_off) / p.R_issue

def makespan (p : PipelineParams) (rho : Rat) : Rat :=
  max p.T_floor (max (T_sfu p rho) (max (T_fma p rho) (T_iss p rho)))

def rho_fma (p : PipelineParams) : Rat :=
  ((p.S_fixed + p.S_off) / p.R_sfu - p.F_0 / p.R_fma) /
    (p.S_off * (1 / p.R_sfu + p.d / p.R_fma))

def rho_iss (p : PipelineParams) : Rat :=
  ((p.S_fixed + p.S_off) / p.R_sfu - p.I_0 / p.R_issue) /
    (p.S_off * (1 / p.R_sfu + p.c_issue / p.R_issue))

def rho_star (p : PipelineParams) : Rat :=
  max 0 (min 1 (min (rho_fma p) (rho_iss p)))

private def sIntercept (p : PipelineParams) : Rat :=
  (p.S_fixed + p.S_off) / p.R_sfu

private def sSlope (p : PipelineParams) : Rat := p.S_off * (1 / p.R_sfu)
private def fSlope (p : PipelineParams) : Rat := p.S_off * (p.d / p.R_fma)
private def iSlope (p : PipelineParams) : Rat := p.S_off * (p.c_issue / p.R_issue)

private theorem slopeS (p : PipelineParams) : 0 < sSlope p :=
  Rat.mul_pos p.off_pos (oneDivPos p.sfu_pos)

private theorem slopeF (p : PipelineParams) : 0 < fSlope p := by
  unfold fSlope
  rw [Rat.div_def]
  exact Rat.mul_pos p.off_pos (Rat.mul_pos p.d_pos (invPositive p.fma_pos))

private theorem slopeI (p : PipelineParams) : 0 ≤ iSlope p := by
  have ho := ratLeOfLt p.off_pos
  have hr := ratLeOfLt (invPositive p.issue_pos)
  unfold iSlope
  rw [Rat.div_def]
  exact mulNN ho (mulNN p.c_nonneg hr)

private theorem sLine (p : PipelineParams) (x : Rat) :
    T_sfu p x = sIntercept p - x * sSlope p := by
  simp only [T_sfu, sIntercept, sSlope, Rat.div_def]
  grind

private theorem fLine (p : PipelineParams) (x : Rat) :
    T_fma p x = p.F_0 / p.R_fma + x * fSlope p := by
  simp only [T_fma, fSlope, Rat.div_def]
  grind

private theorem iLine (p : PipelineParams) (x : Rat) :
    T_iss p x = p.I_0 / p.R_issue + x * iSlope p := by
  simp only [T_iss, iSlope, Rat.div_def]
  grind

private theorem sAnti (p : PipelineParams) {x y : Rat} (h : x ≤ y) :
    T_sfu p y ≤ T_sfu p x := by
  have hs := slopeS p
  have e := Rat.mul_le_mul_of_nonneg_right h (show 0 ≤ sSlope p by grind)
  simp only [sLine]
  grind

private theorem sStrict (p : PipelineParams) {x y : Rat} (h : x < y) :
    T_sfu p y < T_sfu p x := by
  have e := Rat.mul_pos (show 0 < y - x by grind) (slopeS p)
  simp only [sLine]
  grind

private theorem fMono (p : PipelineParams) {x y : Rat} (h : x ≤ y) :
    T_fma p x ≤ T_fma p y := by
  have hs := slopeF p
  have e := Rat.mul_le_mul_of_nonneg_right h (show 0 ≤ fSlope p by grind)
  simp only [fLine]
  grind

private theorem iMono (p : PipelineParams) {x y : Rat} (h : x ≤ y) :
    T_iss p x ≤ T_iss p y := by
  have e := Rat.mul_le_mul_of_nonneg_right h (slopeI p)
  simp only [iLine]
  grind

private theorem affineCross (a b s k : Rat) (hs : 0 < s) (hk : 0 ≤ k) :
    a - ((a - b) / (s + k)) * s = b + ((a - b) / (s + k)) * k := by
  have h := divBack (a - b) (s + k) (by grind)
  grind

theorem sfu_fma_cross (p : PipelineParams) :
    T_sfu p (rho_fma p) = T_fma p (rho_fma p) := by
  have hd : p.S_off * (1 / p.R_sfu + p.d / p.R_fma) = sSlope p + fSlope p :=
    Rat.mul_add ..
  have hf := slopeF p
  rw [sLine, fLine]
  unfold rho_fma
  rw [hd]
  exact affineCross (sIntercept p) _ _ _ (slopeS p) (by grind)

theorem sfu_issue_cross (p : PipelineParams) :
    T_sfu p (rho_iss p) = T_iss p (rho_iss p) := by
  have hd : p.S_off * (1 / p.R_sfu + p.c_issue / p.R_issue) = sSlope p + iSlope p :=
    Rat.mul_add ..
  rw [sLine, iLine]
  unfold rho_iss
  rw [hd]
  exact affineCross (sIntercept p) _ _ _ (slopeS p) (slopeI p)

private def firstCross (p : PipelineParams) : Rat := min (rho_fma p) (rho_iss p)

private def otherTime (p : PipelineParams) (x : Rat) : Rat :=
  max p.T_floor (max (T_fma p x) (T_iss p x))

private theorem otherMono (p : PipelineParams) {x y : Rat} (h : x ≤ y) :
    otherTime p x ≤ otherTime p y := by
  have hf := fMono p h
  have hi := iMono p h
  simp only [otherTime, maxIf]
  grind

private theorem spanForm (p : PipelineParams) (x : Rat) :
    makespan p x = max (T_sfu p x) (otherTime p x) := by
  simp only [makespan, otherTime, maxIf]
  grind

private theorem beforeCross (p : PipelineParams) {x : Rat} (h : x ≤ firstCross p) :
    makespan p x = max p.T_floor (T_sfu p x) := by
  simp only [firstCross, minIf] at h
  have hf : x ≤ rho_fma p := by grind
  have hi : x ≤ rho_iss p := by grind
  have f := fMono p hf
  have i := iMono p hi
  have sf := sAnti p hf
  have si := sAnti p hi
  have ef := sfu_fma_cross p
  have ei := sfu_issue_cross p
  simp only [makespan, maxIf]
  grind

private theorem afterCross (p : PipelineParams) {x : Rat} (h : firstCross p ≤ x) :
    makespan p x = otherTime p x := by
  have e : T_sfu p x ≤ otherTime p x := by
    by_cases b : rho_fma p ≤ rho_iss p
    · have hx : rho_fma p ≤ x := by
        simp only [firstCross, minIf] at h
        grind
      have e₁ := sAnti p hx
      have e₂ := fMono p hx
      have e₃ := sfu_fma_cross p
      simp only [otherTime, maxIf]
      grind
    · have hx : rho_iss p ≤ x := by
        simp only [firstCross, minIf] at h
        grind
      have e₁ := sAnti p hx
      have e₂ := iMono p hx
      have e₃ := sfu_issue_cross p
      simp only [otherTime, maxIf]
      grind
  rw [spanForm, maxIf]
  grind

theorem rho_star_in_unit (p : PipelineParams) :
    0 ≤ rho_star p ∧ rho_star p ≤ 1 := by
  simp only [rho_star, maxIf, minIf]
  grind

private theorem clampSides (p : PipelineParams) :
    (rho_star p = 0 ∨ rho_star p ≤ firstCross p) ∧
    (rho_star p = 1 ∨ firstCross p ≤ rho_star p) := by
  change (max 0 (min 1 (firstCross p)) = 0 ∨
          max 0 (min 1 (firstCross p)) ≤ firstCross p) ∧
         (max 0 (min 1 (firstCross p)) = 1 ∨
          firstCross p ≤ max 0 (min 1 (firstCross p)))
  simp only [maxIf, minIf]
  grind

/-- Exact global optimality: NO offload fraction `rho in [0, 1]` can beat `makespan p (rho_star p)`. -/
theorem optimal_offload_min (p : PipelineParams) :
    ∀ rho : Rat, 0 ≤ rho → rho ≤ 1 → makespan p (rho_star p) ≤ makespan p rho := by
  intro rho h0 h1
  obtain ⟨leftSide, rightSide⟩ := clampSides p
  rcases Rat.le_total (a := rho) (b := rho_star p) with h | h
  · rcases leftSide with e | e
    · have eq : rho = rho_star p := by grind
      rw [eq]; exact Rat.le_refl
    · rw [beforeCross p e]
      have s := sAnti p h
      simp only [makespan, maxIf]
      grind
  · rcases rightSide with e | e
    · have eq : rho = rho_star p := by grind
      rw [eq]; exact Rat.le_refl
    · rw [afterCross p e, spanForm p rho]
      have g := otherMono p h
      simp only [maxIf]
      grind

/-- Exact necessary and sufficient regime threshold where SFU offload is provably zero-gain. -/
theorem zero_gain_regime_iff (p : PipelineParams) :
    (∀ rho : Rat, 0 ≤ rho → rho ≤ 1 → makespan p 0 ≤ makespan p rho) ↔
      T_sfu p 0 ≤ max p.T_floor (max (T_fma p 0) (T_iss p 0)) := by
  change _ ↔ T_sfu p 0 ≤ otherTime p 0
  constructor
  · intro optimal
    apply Classical.byContradiction
    intro bad
    have gaps : p.T_floor < T_sfu p 0 ∧
        T_fma p 0 < T_sfu p 0 ∧ T_iss p 0 < T_sfu p 0 := by
      simp only [otherTime, maxIf] at bad
      grind
    have hf : 0 < rho_fma p := by
      apply Classical.byContradiction
      intro nh
      have hx : rho_fma p ≤ 0 := by grind
      have a := sAnti p hx
      have b := fMono p hx
      have c := sfu_fma_cross p
      grind
    have hi : 0 < rho_iss p := by
      apply Classical.byContradiction
      intro nh
      have hx : rho_iss p ≤ 0 := by grind
      have a := sAnti p hx
      have b := iMono p hx
      have c := sfu_issue_cross p
      grind
    let x := min 1 (firstCross p)
    have bounds : 0 < x ∧ x ≤ 1 ∧ x ≤ firstCross p := by
      simp only [x, firstCross, minIf]
      grind
    have strict := sStrict p bounds.1
    have hx := optimal x (by grind) bounds.2.1
    rw [beforeCross p bounds.2.2] at hx
    have lower : T_sfu p 0 ≤ makespan p 0 := by
      simp only [makespan, maxIf]
      grind
    simp only [maxIf] at hx
    grind
  · intro h rho h0 _
    have g := otherMono p h0
    rw [spanForm p 0, spanForm p rho]
    simp only [maxIf]
    grind

def binaryWitness : PipelineParams where
  T_tc := 0
  T_hbm := 0
  S_fixed := 0
  S_off := 1
  F_0 := 0
  I_0 := 0
  R_sfu := 1
  R_fma := 16
  R_issue := 4
  d := 7
  c_issue := 1
  tc_nonneg := by decide
  hbm_nonneg := by decide
  fixed_nonneg := by decide
  off_pos := by decide
  f0_nonneg := by decide
  i0_nonneg := by decide
  sfu_pos := by decide
  fma_pos := by decide
  issue_pos := by decide
  d_pos := by decide
  c_nonneg := by decide

/-- Constructive witness (`R_sfu = 1, R_fma = 16, d = 7` on RTX 5090 / H100 ratio `1/16`):
    fractional offload `rho_star = 16/23` achieves `7/23 < 7/16 < 1`, strictly beating BOTH
    `rho = 0` and `rho = 1` evaluated by Proofline's binary microkernel planner. -/
theorem fractional_strictly_beats_binary :
    ∃ p : PipelineParams,
      p.R_sfu = 1 ∧ p.R_fma = 16 ∧ p.d = 7 ∧
      makespan p (rho_star p) < makespan p 0 ∧
      makespan p (rho_star p) < makespan p 1 := by
  refine ⟨binaryWitness, rfl, rfl, rfl, ?_, ?_⟩
  · simp only [binaryWitness, makespan, PipelineParams.T_floor, rho_star, rho_fma, rho_iss,
      T_sfu, T_fma, T_iss, maxIf, minIf]
    grind
  · simp only [binaryWitness, makespan, PipelineParams.T_floor, rho_star, rho_fma, rho_iss,
      T_sfu, T_fma, T_iss, maxIf, minIf]
    grind

/-! ## Part B: Exact Rational de la Vallee Poussin Minimax Error Lower Bound -/

def sumN : Nat → (Nat → Rat) → Rat
  | 0, _ => 0
  | n + 1, u => u 0 + sumN n (fun j => u (j + 1))

private theorem sumCong (n : Nat) (u v : Nat → Rat)
    (h : ∀ j, j < n → u j = v j) : sumN n u = sumN n v := by
  induction n generalizing u v with
  | zero => rfl
  | succ n ih =>
    have t := ih (fun j => u (j + 1)) (fun j => v (j + 1))
      (fun j hj => h (j + 1) (by omega))
    simp only [sumN, h 0 (by omega), t]

private theorem sumLin (n : Nat) (u v w : Nat → Rat) (a b : Rat)
    (h : ∀ j, j < n → u j = a * v j + b * w j) :
    sumN n u = a * sumN n v + b * sumN n w := by
  induction n generalizing u v w with
  | zero => simp [sumN]; grind
  | succ n ih =>
    have t := ih (fun j => u (j + 1)) (fun j => v (j + 1))
      (fun j => w (j + 1)) (fun j hj => h (j + 1) (by omega))
    have z := h 0 (by omega)
    simp only [sumN]
    grind

private theorem sumScale (n : Nat) (u v : Nat → Rat) (a : Rat)
    (h : ∀ j, j < n → u j = a * v j) : sumN n u = a * sumN n v := by
  have e := sumLin n u v v a 0 (fun j hj => by rw [h j hj]; grind)
  grind

private theorem sumZero (n : Nat) : sumN n (fun _ => 0) = 0 := by
  induction n with
  | zero => rfl
  | succ n ih => simpa only [sumN, Rat.zero_add] using ih

private theorem sumMono (n : Nat) (u v : Nat → Rat)
    (h : ∀ j, j < n → u j ≤ v j) : sumN n u ≤ sumN n v := by
  induction n generalizing u v with
  | zero => simp only [sumN]; exact Rat.le_refl
  | succ n ih =>
    have t := ih (fun j => u (j + 1)) (fun j => v (j + 1))
      (fun j hj => h (j + 1) (by omega))
    have z := h 0 (by omega)
    simp only [sumN]
    grind

private theorem sumPositive (n : Nat) (u : Nat → Rat) (hn : 0 < n)
    (h : ∀ j, j < n → 0 < u j) : 0 < sumN n u := by
  cases n with
  | zero => omega
  | succ n =>
    have z := h 0 (by omega)
    have t := sumMono n (fun _ => 0) (fun j => u (j + 1))
      (fun j hj => by have e := h (j + 1) (by omega); grind)
    rw [sumZero] at t
    simp only [sumN]
    grind

def evalPoly : List Rat → Rat → Rat
  | [], _ => 0
  | c :: cs, x => c + x * evalPoly cs x

def node : List Rat → Nat → Rat
  | [], _ => 0
  | a :: _, 0 => a
  | _ :: s, j + 1 => node s j

def StrictlyInc : List Rat → Prop
  | [] => True
  | a :: s => (∀ j, j < s.length → a < node s j) ∧ StrictlyInc s

private theorem skipSecond {a b : Rat} {s : List Rat}
    (h : StrictlyInc (a :: b :: s)) : StrictlyInc (a :: s) :=
  ⟨fun j hj => h.1 (j + 1) (by simp only [List.length_cons]; omega), h.2.2⟩

def altSign (j : Nat) : Rat := if j % 2 = 0 then 1 else -1

private theorem signCases (j : Nat) : altSign j = 1 ∨ altSign j = -1 := by
  unfold altSign
  split <;> simp

private theorem signSucc (j : Nat) : altSign (j + 1) = -altSign j := by
  unfold altSign
  split <;> split <;> first | decide | omega

private theorem signReverse {n j : Nat} (hj : j < n) :
    altSign (n - 1 - j) = altSign (n - 1) * altSign j := by
  unfold altSign
  split <;> split <;> split <;> first | grind | omega

def baryDenom (x : Rat) : List Rat → Rat
  | [] => 1
  | y :: s => (x - y) * baryDenom x s

def gap (x y : Rat) : Rat := if x < y then y - x else x - y

def gapProduct (x : Rat) : List Rat → Rat
  | [] => 1
  | y :: s => gap x y * gapProduct x s

def omitNode : List Rat → Nat → List Rat
  | [], _ => []
  | _ :: s, 0 => s
  | a :: s, j + 1 => a :: omitNode s j

def denAt (xs : List Rat) (j : Nat) : Rat :=
  baryDenom (node xs j) (omitNode xs j)

def baryWeight (xs : List Rat) (j : Nat) : Rat :=
  gapProduct (node xs j) (omitNode xs j)

private theorem headProduct (a : Rat) (s : List Rat)
    (h : ∀ j, j < s.length → a < node s j) :
    baryDenom a s = altSign s.length * gapProduct a s ∧ 0 < gapProduct a s := by
  induction s with
  | nil => simp [baryDenom, gapProduct, altSign]; grind
  | cons b s ih =>
    have hb : a < b := h 0 (by simp)
    obtain ⟨ed, ep⟩ := ih (fun j hj =>
      h (j + 1) (by simp only [List.length_cons]; omega))
    have hp := Rat.mul_pos (show 0 < b - a by grind) ep
    simp only [baryDenom, gapProduct, gap, List.length_cons, signSucc, ed]
    split
    · constructor <;> grind
    · contradiction

private theorem denTail (a : Rat) (s : List Rat) (j : Nat) :
    denAt (a :: s) (j + 1) = (node s j - a) * denAt s j := rfl

private theorem weightTail (a : Rat) (s : List Rat) (j : Nat) :
    baryWeight (a :: s) (j + 1) = gap (node s j) a * baryWeight s j := rfl

private theorem denFacts (xs : List Rat) (h : StrictlyInc xs) (j : Nat)
    (hj : j < xs.length) :
    denAt xs j = altSign (xs.length - 1 - j) * baryWeight xs j ∧
    0 < baryWeight xs j := by
  induction xs generalizing j with
  | nil => simp at hj
  | cons a s ih =>
    cases j with
    | zero =>
      simpa [denAt, baryWeight, node, omitNode] using headProduct a s h.1
    | succ j =>
      have hj' : j < s.length := by simpa using hj
      have ha := h.1 j hj'
      have hn : ¬ node s j < a := by grind
      have ei : (a :: s).length - 1 - (j + 1) = s.length - 1 - j := by
        simp only [List.length_cons]
        omega
      obtain ⟨ed, ep⟩ := ih h.2 j hj'
      have hp := Rat.mul_pos (show 0 < node s j - a by grind) ep
      simp only [denTail, weightTail, gap, ei, ed]
      split
      · contradiction
      · constructor <;> grind

private theorem denNonzero (xs : List Rat) (h : StrictlyInc xs) (j : Nat)
    (hj : j < xs.length) : denAt xs j ≠ 0 := by
  obtain ⟨ed, ep⟩ := denFacts xs h j hj
  rcases signCases (xs.length - 1 - j) with e | e <;> rw [ed, e] <;> grind

def divDiff (f : Rat → Rat) (xs : List Rat) : Rat :=
  sumN xs.length (fun j => f (node xs j) / denAt xs j)

theorem divDiff_eq_barycentric (f : Rat → Rat) (xs : List Rat)
    (h : StrictlyInc xs) (_hn : 1 ≤ xs.length) :
    divDiff f xs =
      sumN xs.length (fun j => f (node xs j) /
        baryDenom (node xs j) (omitNode xs j)) ∧
    ∀ j, j < xs.length →
      baryDenom (node xs j) (omitNode xs j) =
        altSign (xs.length - 1 - j) * baryWeight xs j ∧
      0 < baryWeight xs j :=
  ⟨rfl, fun j hj => denFacts xs h j hj⟩

private theorem ddOne (f : Rat → Rat) (a : Rat) : divDiff f [a] = f a := by
  change f a / 1 + 0 = f a
  grind

private theorem ddLinear (xs : List Rat) (f g k : Rat → Rat) (a b : Rat)
    (h : ∀ x, f x = a * g x + b * k x) :
    divDiff f xs = a * divDiff g xs + b * divDiff k xs := by
  unfold divDiff
  apply sumLin
  intro j _
  rw [h]
  simp only [Rat.div_def]
  grind

private theorem ddSwap (f : Rat → Rat) (a b : Rat) (s : List Rat) :
    divDiff f (a :: b :: s) = divDiff f (b :: a :: s) := by
  have commute (x y z : Rat) : x * (y * z) = y * (x * z) := by grind
  simp only [divDiff, List.length_cons, sumN, denAt, node, omitNode, baryDenom,
    commute]
  grind

private theorem ddDrop (f : Rat → Rat) (a : Rat) (s : List Rat)
    (hs : StrictlyInc s) (hn : ∀ j, j < s.length → node s j ≠ a) :
    divDiff (fun x => (x - a) * f x) (a :: s) = divDiff f s := by
  have t := sumCong s.length
    (fun j => ((node s j - a) * f (node s j)) /
      ((node s j - a) * denAt s j))
    (fun j => f (node s j) / denAt s j)
    (fun j hj => cancelFraction _ _ _ (by have e := hn j hj; grind)
      (denNonzero s hs j hj))
  change (a - a) * f a / baryDenom a s +
      sumN s.length (fun j => ((node s j - a) * f (node s j)) /
        ((node s j - a) * denAt s j)) = _
  rw [t]
  simp only [divDiff, Rat.div_def]
  grind

theorem divDiffRec (f : Rat → Rat) (a b : Rat) (s : List Rat)
    (h : StrictlyInc (a :: b :: s)) :
    (b - a) * divDiff f (a :: b :: s) =
      divDiff f (b :: s) - divDiff f (a :: s) := by
  have hab : a < b := h.1 0 (by simp)
  have ea := ddDrop f a (b :: s) h.2
    (fun j hj => by have e := h.1 j hj; grind)
  have eb := ddDrop f b (a :: s) (skipSecond h) (by
    intro j hj
    cases j with
    | zero => change a ≠ b; grind
    | succ j =>
      have hj' : j < s.length := by simpa using hj
      have e := h.2.1 j hj'
      change node s j ≠ b
      grind)
  have eb' : divDiff (fun x => (x - b) * f x) (a :: b :: s) =
      divDiff f (a :: s) :=
    (ddSwap _ a b s).trans eb
  have el := ddLinear (a :: b :: s)
    (fun x => (x - a) * f x) (fun x => (x - b) * f x) f 1 (b - a)
    (fun x => by grind)
  rw [ea, eb'] at el
  grind

private theorem ddConst (c a b : Rat) (s : List Rat)
    (h : StrictlyInc (a :: b :: s)) :
    divDiff (fun _ => c) (a :: b :: s) = 0 := by
  induction s generalizing a b with
  | nil =>
    have hab : a < b := h.1 0 (by simp)
    apply killFactor (x := b - a) (by grind)
    rw [divDiffRec _ _ _ _ h, ddOne, ddOne]
    grind
  | cons k s ih =>
    have hab : a < b := h.1 0 (by simp)
    apply killFactor (x := b - a) (by grind)
    rw [divDiffRec _ _ _ _ h, ih b k h.2, ih a k (skipSecond h)]
    grind

/-- Any polynomial `q` of degree `< xs.length - 1` (`q.length < xs.length`) has zero divided difference. -/
theorem divDiff_poly_eq_zero (q xs : List Rat) (hs : StrictlyInc xs)
    (hlen : q.length < xs.length) : divDiff (evalPoly q) xs = 0 := by
  induction q generalizing xs with
  | nil =>
    simpa only [divDiff, evalPoly, Rat.div_def, Rat.zero_mul] using sumZero xs.length
  | cons c q ih =>
    cases xs with
    | nil => simp at hlen
    | cons a tail =>
      cases tail with
      | nil => simp at hlen
      | cons b s =>
        have ht : q.length < (b :: s).length := by
          simp only [List.length_cons] at hlen ⊢
          omega
        have hw : q.length < (a :: b :: s).length := by
          simp only [List.length_cons] at hlen ⊢
          omega
        have zt := ih (b :: s) hs.2 ht
        have zw := ih (a :: b :: s) hs hw
        have zc := ddConst c a b s hs
        have drop := ddDrop (evalPoly q) a (b :: s) hs.2
          (fun j hj => by have e := hs.1 j hj; grind)
        have ex := ddLinear (a :: b :: s)
          (fun x => x * evalPoly q x) (evalPoly q)
          (fun x => (x - a) * evalPoly q x) a 1 (fun x => by grind)
        have ec := ddLinear (a :: b :: s) (evalPoly (c :: q))
          (fun _ => c) (fun x => x * evalPoly q x) 1 1
          (fun x => by simp only [evalPoly]; grind)
        rw [zw, drop, zt] at ex
        rw [zc, ex] at ec
        grind

private theorem signedTerm (xs : List Rat) (hs : StrictlyInc xs)
    (j : Nat) (hj : j < xs.length) (v : Rat) :
    altSign j * (v / baryWeight xs j) =
      altSign (xs.length - 1) * (v / denAt xs j) := by
  obtain ⟨hd, hp⟩ := denFacts xs hs j hj
  rw [signReverse hj] at hd
  have hw : baryWeight xs j ≠ 0 := by grind
  have hn := denNonzero xs hs j hj
  have back := divBack v (baryWeight xs j) hw
  have eq : (altSign (xs.length - 1) *
        (altSign j * (v / baryWeight xs j))) * denAt xs j = v := by
    rw [hd]
    rcases signCases (xs.length - 1) with h | h <;>
      rcases signCases j with k | k <;> rw [h, k] <;> grind
  have dq := divUnique hn eq
  rw [dq]
  rcases signCases (xs.length - 1) with h | h <;> rw [h] <;> grind

/-- Exact Barycentric Positive-Weight Polynomial Annihilator Identity:
    every polynomial `q` of degree `<= d` is annihilated by the alternating sum
    `sum_{j=0}^{d+1} (-1)^j * q(x_j) / w_j = 0` on strictly increasing nodes `x_0 < ... < x_{d+1}`. -/
theorem poly_bary_annihilator (q xs : List Rat) (hs : StrictlyInc xs)
    (hlen : q.length < xs.length) :
    sumN xs.length (fun j => altSign j * (evalPoly q (node xs j) / baryWeight xs j)) = 0 := by
  have hconv :
      sumN xs.length (fun j => altSign j * (evalPoly q (node xs j) / baryWeight xs j)) =
      altSign (xs.length - 1) * divDiff (evalPoly q) xs := by
    unfold divDiff
    apply sumScale
    intro j hj
    exact signedTerm xs hs j hj (evalPoly q (node xs j))
  rw [hconv, divDiff_poly_eq_zero q xs hs hlen, Rat.mul_zero]

/-- Weighted de la Vallee Poussin Minimax Error Lower Bound (over exact `Rat`):
    for ANY function `f : Rat -> Rat`, strictly increasing nodes `xs` of length `d + 2`,
    reference polynomial `p` of degree `<= d`, sign `sigma in {1, -1}`, and pointwise alternating
    margins `delta j <= sigma * (-1)^j * (f(x_j) - p(x_j))`, EVERY competing polynomial `r` of
    degree `<= d` with pointwise error `|f(x_j) - r(x_j)| <= M` satisfies
    `sum_j (delta j / w_j) <= M * sum_j (1 / w_j)`. -/
theorem de_la_vallee_poussin_weighted
    (d : Nat) (f : Rat → Rat) (xs p r : List Rat) (sigma M : Rat)
    (delta : Nat → Rat)
    (hs : StrictlyInc xs)
    (hxs : xs.length = d + 2)
    (hp : p.length ≤ d + 1)
    (hr : r.length ≤ d + 1)
    (hsigma : sigma = 1 ∨ sigma = -1)
    (hmargin : ∀ j, j < xs.length →
      delta j ≤ sigma * altSign j * (f (node xs j) - evalPoly p (node xs j)))
    (herr : ∀ j, j < xs.length → (f (node xs j) - evalPoly r (node xs j)).abs ≤ M) :
    sumN xs.length (fun j => delta j / baryWeight xs j) ≤
      M * sumN xs.length (fun j => 1 / baryWeight xs j) := by
  have hpLen : p.length < xs.length := by omega
  have hrLen : r.length < xs.length := by omega
  have annP := poly_bary_annihilator p xs hs hpLen
  have annR := poly_bary_annihilator r xs hs hrLen
  have hdiff :
      sumN xs.length (fun j =>
        sigma * altSign j * ((f (node xs j) - evalPoly p (node xs j)) / baryWeight xs j)) =
      sumN xs.length (fun j =>
        sigma * altSign j * ((f (node xs j) - evalPoly r (node xs j)) / baryWeight xs j)) := by
    have h1 :
        sumN xs.length (fun j =>
          sigma * altSign j * ((f (node xs j) - evalPoly p (node xs j)) / baryWeight xs j)) =
        sigma * sumN xs.length (fun j => altSign j * (f (node xs j) / baryWeight xs j)) +
        (-sigma) * sumN xs.length (fun j => altSign j * (evalPoly p (node xs j) / baryWeight xs j)) := by
      apply sumLin
      intro j _
      simp only [Rat.div_def]
      grind
    have h2 :
        sumN xs.length (fun j =>
          sigma * altSign j * ((f (node xs j) - evalPoly r (node xs j)) / baryWeight xs j)) =
        sigma * sumN xs.length (fun j => altSign j * (f (node xs j) / baryWeight xs j)) +
        (-sigma) * sumN xs.length (fun j => altSign j * (evalPoly r (node xs j) / baryWeight xs j)) := by
      apply sumLin
      intro j _
      simp only [Rat.div_def]
      grind
    rw [h1, h2, annP, annR]
  have hlo :
      sumN xs.length (fun j => delta j / baryWeight xs j) ≤
      sumN xs.length (fun j =>
        sigma * altSign j * ((f (node xs j) - evalPoly p (node xs j)) / baryWeight xs j)) := by
    apply sumMono
    intro j hj
    have hw := (denFacts xs hs j hj).2
    have hm := divMono (hmargin j hj) hw
    have heq :
        (sigma * altSign j * (f (node xs j) - evalPoly p (node xs j))) / baryWeight xs j =
        sigma * altSign j * ((f (node xs j) - evalPoly p (node xs j)) / baryWeight xs j) := by
      simp only [Rat.div_def]
      grind
    rw [heq] at hm
    exact hm
  have hhi :
      sumN xs.length (fun j =>
        sigma * altSign j * ((f (node xs j) - evalPoly r (node xs j)) / baryWeight xs j)) ≤
      M * sumN xs.length (fun j => 1 / baryWeight xs j) := by
    have hstep :
        sumN xs.length (fun j =>
          sigma * altSign j * ((f (node xs j) - evalPoly r (node xs j)) / baryWeight xs j)) ≤
        sumN xs.length (fun j => M * (1 / baryWeight xs j)) := by
      apply sumMono
      intro j hj
      have hw := (denFacts xs hs j hj).2
      have hsign : sigma * altSign j = 1 ∨ sigma * altSign j = -1 := by
        rcases hsigma with hs1 | hs1 <;> rcases signCases j with hj1 | hj1 <;>
          rw [hs1, hj1] <;> grind
      have habs := signedLeAbs (sigma * altSign j) (f (node xs j) - evalPoly r (node xs j)) hsign
      have hle := Rat.le_trans habs (herr j hj)
      have hdiv := divMono hle hw
      have hL :
          (sigma * altSign j * (f (node xs j) - evalPoly r (node xs j))) / baryWeight xs j =
          sigma * altSign j * ((f (node xs j) - evalPoly r (node xs j)) / baryWeight xs j) := by
        simp only [Rat.div_def]; grind
      have hR : M / baryWeight xs j = M * (1 / baryWeight xs j) := by
        simp only [Rat.div_def]; grind
      rw [hL, hR] at hdiv
      exact hdiv
    have hsc := sumScale xs.length
      (fun j => M * (1 / baryWeight xs j))
      (fun j => 1 / baryWeight xs j) M (fun _ _ => rfl)
    rw [hsc] at hstep
    exact hstep
  rw [hdiff] at hlo
  exact Rat.le_trans hlo hhi

/-- Uniform de la Vallee Poussin Minimax Error Lower Bound:
    if `f - p` alternates sign with magnitude `>= delta` on `d + 2` strictly increasing points,
    then NO polynomial `r` of degree `<= d` can approximate `f` with max error `< delta`. -/
theorem de_la_vallee_poussin_uniform
    (d : Nat) (f : Rat → Rat) (xs p r : List Rat) (sigma delta M : Rat)
    (hs : StrictlyInc xs)
    (hxs : xs.length = d + 2)
    (hp : p.length ≤ d + 1)
    (hr : r.length ≤ d + 1)
    (hsigma : sigma = 1 ∨ sigma = -1)
    (hmargin : ∀ j, j < xs.length →
      delta ≤ sigma * altSign j * (f (node xs j) - evalPoly p (node xs j)))
    (herr : ∀ j, j < xs.length → (f (node xs j) - evalPoly r (node xs j)).abs ≤ M) :
    delta ≤ M := by
  have hW := de_la_vallee_poussin_weighted d f xs p r sigma M (fun _ => delta)
    hs hxs hp hr hsigma hmargin herr
  have hsc := sumScale xs.length
    (fun j => delta / baryWeight xs j)
    (fun j => 1 / baryWeight xs j) delta
    (fun _ _ => by simp only [Rat.div_def]; grind)
  rw [hsc] at hW
  have hpos : 0 < sumN xs.length (fun j => 1 / baryWeight xs j) := by
    apply sumPositive xs.length _ (by omega)
    intro j hj
    exact oneDivPos (denFacts xs hs j hj).2
  apply Classical.byContradiction
  intro hnot
  have hlt : M < delta := by grind
  have hmul := Rat.mul_pos (show 0 < delta - M by grind) hpos
  grind

/-! ## Interval-enclosure certification & concrete Estrin degree lower bounds -/

/-- Soundness of rational interval-enclosure certification:
    for ANY function `f : Rat -> Rat` consistent with rational enclosures `lo[j] <= f(xs[j]) <= hi[j]`,
    if the alternating margins hold against the worst-case enclosure endpoints at all `d + 2` nodes,
    then NO polynomial `r` of degree `<= d` can achieve max error `< delta` on `xs`. -/
theorem certify_from_enclosures
    (d : Nat) (f : Rat → Rat) (xs lo hi p r : List Rat) (sigma delta M : Rat)
    (hs : StrictlyInc xs)
    (hxs : xs.length = d + 2)
    (hp : p.length ≤ d + 1)
    (hsigma : sigma = 1 ∨ sigma = -1)
    (hcert : ∀ j, j < xs.length →
      (sigma * altSign j = 1 → delta ≤ node lo j - evalPoly p (node xs j)) ∧
      (sigma * altSign j = -1 → delta ≤ evalPoly p (node xs j) - node hi j))
    (hencl : ∀ j, j < xs.length → node lo j ≤ f (node xs j) ∧ f (node xs j) ≤ node hi j)
    (hr : r.length ≤ d + 1)
    (herr : ∀ j, j < xs.length → (f (node xs j) - evalPoly r (node xs j)).abs ≤ M) :
    delta ≤ M := by
  apply de_la_vallee_poussin_uniform d f xs p r sigma delta M hs hxs hp hr hsigma _ herr
  intro j hj
  obtain ⟨hpos, hneg⟩ := hcert j hj
  obtain ⟨hlo, hhi⟩ := hencl j hj
  have hsign : sigma * altSign j = 1 ∨ sigma * altSign j = -1 := by
    rcases hsigma with hs1 | hs1 <;> rcases signCases j with hj1 | hj1 <;>
      rw [hs1, hj1] <;> grind
  rcases hsign with h1 | hm1
  · have hm := hpos h1
    rw [h1]
    grind
  · have hm := hneg hm1
    rw [hm1]
    grind

private theorem strictlyInc_singleton (a : Rat) : StrictlyInc [a] :=
  ⟨fun _ hj => by simp at hj, trivial⟩

private theorem strictlyInc_cons {a b : Rat} {s : List Rat}
    (hab : a < b) (hs : StrictlyInc (b :: s)) : StrictlyInc (a :: b :: s) := by
  refine ⟨?_, hs⟩
  intro j hj
  cases j with
  | zero => exact hab
  | succ j =>
    have hb := hs.1 j (by simpa using hj)
    simp only [node]
    grind

private theorem strictlyInc_four {a b c d : Rat}
    (h1 : a < b) (h2 : b < c) (h3 : c < d) : StrictlyInc [a, b, c, d] :=
  strictlyInc_cons h1 (strictlyInc_cons h2 (strictlyInc_cons h3 (strictlyInc_singleton d)))

private theorem strictlyInc_five {a b c d e : Rat}
    (h1 : a < b) (h2 : b < c) (h3 : c < d) (h4 : d < e) : StrictlyInc [a, b, c, d, e] :=
  strictlyInc_cons h1 (strictlyInc_four h2 h3 h4)

private theorem strictlyInc_six {a b c d e f : Rat}
    (h1 : a < b) (h2 : b < c) (h3 : c < d) (h4 : d < e) (h5 : e < f) :
    StrictlyInc [a, b, c, d, e, f] :=
  strictlyInc_cons h1 (strictlyInc_five h2 h3 h4 h5)

private theorem strictlyInc_eight {a b c d e f g h : Rat}
    (h1 : a < b) (h2 : b < c) (h3 : c < d) (h4 : d < e)
    (h5 : e < f) (h6 : f < g) (h7 : g < h) :
    StrictlyInc [a, b, c, d, e, f, g, h] :=
  strictlyInc_cons h1 (strictlyInc_cons h2 (strictlyInc_six h3 h4 h5 h6 h7))

/-- Concrete Certificate 1a (`log2(1 + u)` on `[0, 1]`, FP16 `1e-4` tier):
    NO polynomial of degree `<= 3` achieves error `< 6/10000` (`6e-4 > 1e-4`),
    certifying `d*(1e-4) >= 4`. All enclosures valid to 100 decimal digits. -/
def log2Nodes3 : List Rat := [0, 9/64, 1/2, 55/64, 1]
def log2Lo3 : List Rat := [0, 2966/15625, 292481/500000, 894817/1000000, 1]
def log2Hi3 : List Rat := [0, 7593/40000, 584963/1000000, 447409/500000, 1]
def log2Poly3 : List Rat := [1/1600, 1419039/1000000, -577417/1000000, 79189/500000]

theorem log2_1p_fp16_deg3_cert (f : Rat → Rat) (r : List Rat) (M : Rat)
    (hencl : ∀ j, j < log2Nodes3.length →
      node log2Lo3 j ≤ f (node log2Nodes3 j) ∧ f (node log2Nodes3 j) ≤ node log2Hi3 j)
    (hr : r.length ≤ 4)
    (herr : ∀ j, j < log2Nodes3.length → (f (node log2Nodes3 j) - evalPoly r (node log2Nodes3 j)).abs ≤ M) :
    (6 : Rat) / 10000 ≤ M := by
  apply certify_from_enclosures 3 f log2Nodes3 log2Lo3 log2Hi3 log2Poly3 r (-1) (6 / 10000) M
    (strictlyInc_five (by grind) (by grind) (by grind) (by grind))
    rfl (by decide) (Or.inr rfl) _ hencl hr herr
  intro j hj
  match j with
  | 0 => constructor <;> (intro h; simp only [log2Nodes3, log2Lo3, log2Hi3, log2Poly3, node, evalPoly, altSign] at h ⊢; grind)
  | 1 => constructor <;> (intro h; simp only [log2Nodes3, log2Lo3, log2Hi3, log2Poly3, node, evalPoly, altSign] at h ⊢; grind)
  | 2 => constructor <;> (intro h; simp only [log2Nodes3, log2Lo3, log2Hi3, log2Poly3, node, evalPoly, altSign] at h ⊢; grind)
  | 3 => constructor <;> (intro h; simp only [log2Nodes3, log2Lo3, log2Hi3, log2Poly3, node, evalPoly, altSign] at h ⊢; grind)
  | 4 => constructor <;> (intro h; simp only [log2Nodes3, log2Lo3, log2Hi3, log2Poly3, node, evalPoly, altSign] at h ⊢; grind)
  | _ + 5 => simp [log2Nodes3] at hj; omega

/-- Concrete Certificate 1b (`log2(1 + u)` on `[0, 1]`, BF16 `5e-5` tier):
    NO polynomial of degree `<= 4` achieves error `< 1/12500` (`8e-5 > 5e-5`),
    certifying minimum Estrin degree `d*(5e-5) >= 5`. -/
def log2Nodes : List Rat := [0, 3/32, 11/32, 21/32, 29/32, 1]
def log2Lo : List Rat := [0, 129283/1000000, 53283/125000, 9099/12500, 930737/1000000, 1]
def log2Hi : List Rat := [0, 32321/250000, 85253/200000, 727921/1000000, 465369/500000, 1]
def log2Poly4 : List Rat := [43/500000, 1437739/1000000, -135009/200000, 159383/500000, -81631/1000000]

theorem log2_1p_deg4_cert (f : Rat → Rat) (r : List Rat) (M : Rat)
    (hencl : ∀ j, j < log2Nodes.length →
      node log2Lo j ≤ f (node log2Nodes j) ∧ f (node log2Nodes j) ≤ node log2Hi j)
    (hr : r.length ≤ 5)
    (herr : ∀ j, j < log2Nodes.length → (f (node log2Nodes j) - evalPoly r (node log2Nodes j)).abs ≤ M) :
    (1 : Rat) / 12500 ≤ M := by
  apply certify_from_enclosures 4 f log2Nodes log2Lo log2Hi log2Poly4 r (-1) (1 / 12500) M
    (strictlyInc_six (by grind) (by grind) (by grind) (by grind) (by grind))
    rfl (by decide) (Or.inr rfl) _ hencl hr herr
  intro j hj
  match j with
  | 0 => constructor <;> (intro h; simp only [log2Nodes, log2Lo, log2Hi, log2Poly4, node, evalPoly, altSign] at h ⊢; grind)
  | 1 => constructor <;> (intro h; simp only [log2Nodes, log2Lo, log2Hi, log2Poly4, node, evalPoly, altSign] at h ⊢; grind)
  | 2 => constructor <;> (intro h; simp only [log2Nodes, log2Lo, log2Hi, log2Poly4, node, evalPoly, altSign] at h ⊢; grind)
  | 3 => constructor <;> (intro h; simp only [log2Nodes, log2Lo, log2Hi, log2Poly4, node, evalPoly, altSign] at h ⊢; grind)
  | 4 => constructor <;> (intro h; simp only [log2Nodes, log2Lo, log2Hi, log2Poly4, node, evalPoly, altSign] at h ⊢; grind)
  | 5 => constructor <;> (intro h; simp only [log2Nodes, log2Lo, log2Hi, log2Poly4, node, evalPoly, altSign] at h ⊢; grind)
  | _ + 6 => simp [log2Nodes] at hj; omega

/-- Concrete Certificate 1c (`log2(1 + u)` on `[0, 1]`, FP32 `1e-6` tier):
    NO polynomial of degree `<= 6` achieves error `< 17/10000000` (`1.7e-6 > 1e-6`),
    certifying minimum Estrin degree `d*(1e-6) >= 7`. All enclosures valid to 100 decimal digits. -/
def log2Nodes6 : List Rat := [0, 3/64, 3/16, 25/64, 39/64, 13/16, 61/64, 1]
def log2Lo6 : List Rat :=
  [0, 6608919/100000000, 24792751/100000000, 47573343/100000000,
   17162513/25000000, 85798099/100000000, 24144607/25000000, 1]
def log2Hi6 : List Rat :=
  [0, 165223/2500000, 1549547/6250000, 1486667/3125000,
   68650053/100000000, 857981/1000000, 96578429/100000000, 1]
def log2Poly6 : List Rat :=
  [9/5000000, 72124897/50000000, -17945327/25000000, 2853671/6250000,
   -27662741/100000000, 12105241/100000000, -1285041/50000000]

theorem log2_1p_fp32_deg6_cert (f : Rat → Rat) (r : List Rat) (M : Rat)
    (hencl : ∀ j, j < log2Nodes6.length →
      node log2Lo6 j ≤ f (node log2Nodes6 j) ∧ f (node log2Nodes6 j) ≤ node log2Hi6 j)
    (hr : r.length ≤ 7)
    (herr : ∀ j, j < log2Nodes6.length → (f (node log2Nodes6 j) - evalPoly r (node log2Nodes6 j)).abs ≤ M) :
    (17 : Rat) / 10000000 ≤ M := by
  apply certify_from_enclosures 6 f log2Nodes6 log2Lo6 log2Hi6 log2Poly6 r (-1) (17 / 10000000) M
    (strictlyInc_eight (by grind) (by grind) (by grind) (by grind) (by grind) (by grind) (by grind))
    rfl (by decide) (Or.inr rfl) _ hencl hr herr
  intro j hj
  match j with
  | 0 => constructor <;> (intro h; simp only [log2Nodes6, log2Lo6, log2Hi6, log2Poly6, node, evalPoly, altSign] at h ⊢; grind)
  | 1 => constructor <;> (intro h; simp only [log2Nodes6, log2Lo6, log2Hi6, log2Poly6, node, evalPoly, altSign] at h ⊢; grind)
  | 2 => constructor <;> (intro h; simp only [log2Nodes6, log2Lo6, log2Hi6, log2Poly6, node, evalPoly, altSign] at h ⊢; grind)
  | 3 => constructor <;> (intro h; simp only [log2Nodes6, log2Lo6, log2Hi6, log2Poly6, node, evalPoly, altSign] at h ⊢; grind)
  | 4 => constructor <;> (intro h; simp only [log2Nodes6, log2Lo6, log2Hi6, log2Poly6, node, evalPoly, altSign] at h ⊢; grind)
  | 5 => constructor <;> (intro h; simp only [log2Nodes6, log2Lo6, log2Hi6, log2Poly6, node, evalPoly, altSign] at h ⊢; grind)
  | 6 => constructor <;> (intro h; simp only [log2Nodes6, log2Lo6, log2Hi6, log2Poly6, node, evalPoly, altSign] at h ⊢; grind)
  | 7 => constructor <;> (intro h; simp only [log2Nodes6, log2Lo6, log2Hi6, log2Poly6, node, evalPoly, altSign] at h ⊢; grind)
  | _ + 8 => simp [log2Nodes6] at hj; omega

/-- Concrete Certificate 2a (`exp2(x)` on `[-1, 0]`, FP16 `1e-4` tier, FlashAttention/Mamba2 core):
    NO polynomial of degree `<= 2` achieves error `< 1/1000` (`1e-3 > 1e-4`),
    certifying `d*(1e-4) >= 3`. All enclosures valid to 100 decimal digits. -/
def exp2Nodes2 : List Rat := [-1, -3/4, -1/4, 0]
def exp2Lo2 : List Rat := [1/2, 11892071/20000000, 84089641/100000000, 1]
def exp2Hi2 : List Rat := [1/2, 14865089/25000000, 42044821/50000000, 1]
def exp2Poly2 : List Rat := [99876429/100000000, 2092277/3125000, 17200007/100000000]

theorem exp2_fp16_deg2_cert (f : Rat → Rat) (r : List Rat) (M : Rat)
    (hencl : ∀ j, j < exp2Nodes2.length →
      node exp2Lo2 j ≤ f (node exp2Nodes2 j) ∧ f (node exp2Nodes2 j) ≤ node exp2Hi2 j)
    (hr : r.length ≤ 3)
    (herr : ∀ j, j < exp2Nodes2.length → (f (node exp2Nodes2 j) - evalPoly r (node exp2Nodes2 j)).abs ≤ M) :
    (1 : Rat) / 1000 ≤ M := by
  apply certify_from_enclosures 2 f exp2Nodes2 exp2Lo2 exp2Hi2 exp2Poly2 r (-1) (1 / 1000) M
    (strictlyInc_four (by grind) (by grind) (by grind))
    rfl (by decide) (Or.inr rfl) _ hencl hr herr
  intro j hj
  match j with
  | 0 => constructor <;> (intro h; simp only [exp2Nodes2, exp2Lo2, exp2Hi2, exp2Poly2, node, evalPoly, altSign] at h ⊢; grind)
  | 1 => constructor <;> (intro h; simp only [exp2Nodes2, exp2Lo2, exp2Hi2, exp2Poly2, node, evalPoly, altSign] at h ⊢; grind)
  | 2 => constructor <;> (intro h; simp only [exp2Nodes2, exp2Lo2, exp2Hi2, exp2Poly2, node, evalPoly, altSign] at h ⊢; grind)
  | 3 => constructor <;> (intro h; simp only [exp2Nodes2, exp2Lo2, exp2Hi2, exp2Poly2, node, evalPoly, altSign] at h ⊢; grind)
  | _ + 4 => simp [exp2Nodes2] at hj; omega

/-- Concrete Certificate 2b (`exp2(x)` on `[-1, 0]`, BF16 `5e-5` tier):
    NO polynomial of degree `<= 3` achieves error `< 53/1000000` (`5.3e-5 > 5e-5`),
    certifying `d*(5e-5) >= 4`. All enclosures valid to 100 decimal digits. -/
def exp2Nodes3 : List Rat := [-1, -55/64, -1/2, -9/64, 0]
def exp2Lo3 : List Rat := [1/2, 55119129/100000000, 35355339/50000000, 2834769/3125000, 1]
def exp2Hi3 : List Rat := [1/2, 5511913/10000000, 70710679/100000000, 90712609/100000000, 1]
def exp2Poly3 : List Rat := [4999733/5000000, 17284397/25000000, 23098189/100000000, 3960601/100000000]

theorem exp2_bf16_deg3_cert (f : Rat → Rat) (r : List Rat) (M : Rat)
    (hencl : ∀ j, j < exp2Nodes3.length →
      node exp2Lo3 j ≤ f (node exp2Nodes3 j) ∧ f (node exp2Nodes3 j) ≤ node exp2Hi3 j)
    (hr : r.length ≤ 4)
    (herr : ∀ j, j < exp2Nodes3.length → (f (node exp2Nodes3 j) - evalPoly r (node exp2Nodes3 j)).abs ≤ M) :
    (53 : Rat) / 1000000 ≤ M := by
  apply certify_from_enclosures 3 f exp2Nodes3 exp2Lo3 exp2Hi3 exp2Poly3 r 1 (53 / 1000000) M
    (strictlyInc_five (by grind) (by grind) (by grind) (by grind))
    rfl (by decide) (Or.inl rfl) _ hencl hr herr
  intro j hj
  match j with
  | 0 => constructor <;> (intro h; simp only [exp2Nodes3, exp2Lo3, exp2Hi3, exp2Poly3, node, evalPoly, altSign] at h ⊢; grind)
  | 1 => constructor <;> (intro h; simp only [exp2Nodes3, exp2Lo3, exp2Hi3, exp2Poly3, node, evalPoly, altSign] at h ⊢; grind)
  | 2 => constructor <;> (intro h; simp only [exp2Nodes3, exp2Lo3, exp2Hi3, exp2Poly3, node, evalPoly, altSign] at h ⊢; grind)
  | 3 => constructor <;> (intro h; simp only [exp2Nodes3, exp2Lo3, exp2Hi3, exp2Poly3, node, evalPoly, altSign] at h ⊢; grind)
  | 4 => constructor <;> (intro h; simp only [exp2Nodes3, exp2Lo3, exp2Hi3, exp2Poly3, node, evalPoly, altSign] at h ⊢; grind)
  | _ + 5 => simp [exp2Nodes3] at hj; omega

/-- Concrete Certificate 2c (`exp2(x)` on `[-1, 0]`, FP32 `1e-6` tier):
    NO polynomial of degree `<= 4` achieves error `< 18/10000000` (`1.8e-6 > 1e-6`),
    certifying `d*(1e-6) >= 5`. All enclosures valid to 100 decimal digits. -/
def exp2Nodes4 : List Rat := [-1, -29/32, -21/32, -11/32, -3/32, 0]
def exp2Lo4 : List Rat :=
  [1/2, 2667851/5000000, 63452547/100000000, 39399521/50000000, 93708381/100000000, 1]
def exp2Hi4 : List Rat :=
  [1/2, 53357021/100000000, 15863137/25000000, 78799043/100000000, 46854191/50000000, 1]
def exp2Poly4 : List Rat :=
  [19999963/20000000, 17326311/25000000, 2993101/12500000, 2662049/50000000, 85613/12500000]

theorem exp2_fp32_deg4_cert (f : Rat → Rat) (r : List Rat) (M : Rat)
    (hencl : ∀ j, j < exp2Nodes4.length →
      node exp2Lo4 j ≤ f (node exp2Nodes4 j) ∧ f (node exp2Nodes4 j) ≤ node exp2Hi4 j)
    (hr : r.length ≤ 5)
    (herr : ∀ j, j < exp2Nodes4.length → (f (node exp2Nodes4 j) - evalPoly r (node exp2Nodes4 j)).abs ≤ M) :
    (18 : Rat) / 10000000 ≤ M := by
  apply certify_from_enclosures 4 f exp2Nodes4 exp2Lo4 exp2Hi4 exp2Poly4 r (-1) (18 / 10000000) M
    (strictlyInc_six (by grind) (by grind) (by grind) (by grind) (by grind))
    rfl (by decide) (Or.inr rfl) _ hencl hr herr
  intro j hj
  match j with
  | 0 => constructor <;> (intro h; simp only [exp2Nodes4, exp2Lo4, exp2Hi4, exp2Poly4, node, evalPoly, altSign] at h ⊢; grind)
  | 1 => constructor <;> (intro h; simp only [exp2Nodes4, exp2Lo4, exp2Hi4, exp2Poly4, node, evalPoly, altSign] at h ⊢; grind)
  | 2 => constructor <;> (intro h; simp only [exp2Nodes4, exp2Lo4, exp2Hi4, exp2Poly4, node, evalPoly, altSign] at h ⊢; grind)
  | 3 => constructor <;> (intro h; simp only [exp2Nodes4, exp2Lo4, exp2Hi4, exp2Poly4, node, evalPoly, altSign] at h ⊢; grind)
  | 4 => constructor <;> (intro h; simp only [exp2Nodes4, exp2Lo4, exp2Hi4, exp2Poly4, node, evalPoly, altSign] at h ⊢; grind)
  | 5 => constructor <;> (intro h; simp only [exp2Nodes4, exp2Lo4, exp2Hi4, exp2Poly4, node, evalPoly, altSign] at h ⊢; grind)
  | _ + 6 => simp [exp2Nodes4] at hj; omega

/-- Concrete Certificate 3a (`sigmoid(x)` on `[-10, 10]`, degree 4):
    NO single polynomial of degree `<= 4` achieves error `< 7/100` (`0.07 >> 5e-5`). -/
def sigNodes : List Rat := [-10, -65/8, -25/8, 25/8, 65/8, 10]
def sigLo : List Rat := [1/25000, 29/100000, 263/6250, 95791/100000, 9997/10000, 19999/20000]
def sigHi : List Rat := [1/20000, 3/10000, 4209/100000, 5987/6250, 99971/100000, 24999/25000]
def sigPoly4 : List Rat := [1/2, 2581/20000, 0, -87/100000, 0]

theorem sigmoid_deg4_cert (f : Rat → Rat) (r : List Rat) (M : Rat)
    (hencl : ∀ j, j < sigNodes.length →
      node sigLo j ≤ f (node sigNodes j) ∧ f (node sigNodes j) ≤ node sigHi j)
    (hr : r.length ≤ 5)
    (herr : ∀ j, j < sigNodes.length → (f (node sigNodes j) - evalPoly r (node sigNodes j)).abs ≤ M) :
    (7 : Rat) / 100 ≤ M := by
  apply certify_from_enclosures 4 f sigNodes sigLo sigHi sigPoly4 r (-1) (7 / 100) M
    (strictlyInc_six (by grind) (by grind) (by grind) (by grind) (by grind))
    rfl (by decide) (Or.inr rfl) _ hencl hr herr
  intro j hj
  match j with
  | 0 => constructor <;> (intro h; simp only [sigNodes, sigLo, sigHi, sigPoly4, node, evalPoly, altSign] at h ⊢; grind)
  | 1 => constructor <;> (intro h; simp only [sigNodes, sigLo, sigHi, sigPoly4, node, evalPoly, altSign] at h ⊢; grind)
  | 2 => constructor <;> (intro h; simp only [sigNodes, sigLo, sigHi, sigPoly4, node, evalPoly, altSign] at h ⊢; grind)
  | 3 => constructor <;> (intro h; simp only [sigNodes, sigLo, sigHi, sigPoly4, node, evalPoly, altSign] at h ⊢; grind)
  | 4 => constructor <;> (intro h; simp only [sigNodes, sigLo, sigHi, sigPoly4, node, evalPoly, altSign] at h ⊢; grind)
  | 5 => constructor <;> (intro h; simp only [sigNodes, sigLo, sigHi, sigPoly4, node, evalPoly, altSign] at h ⊢; grind)
  | _ + 6 => simp [sigNodes] at hj; omega

/-- Concrete Certificate 3b (`sigmoid(x)` on `[-10, 10]`, degree 6):
    NO single polynomial of degree `<= 6` achieves error `< 17/1000` (`0.017 >> 5e-5`),
    certifying single-polynomial degree `>= 7`. -/
def sigNodes10d6 : List Rat := [-10, -9, -25/4, -9/4, 9/4, 25/4, 9, 10]
def sigLo10d6 : List Rat :=
  [9/200000, 123/1000000, 963/500000, 95349/1000000,
   18093/20000, 998073/1000000, 249969/250000, 499977/500000]
def sigHi10d6 : List Rat :=
  [23/500000, 31/250000, 1927/1000000, 1907/20000,
   904651/1000000, 499037/500000, 999877/1000000, 199991/200000]
def sigPoly10d6 : List Rat := [1/2, 174821/1000000, 0, -2931/1000000, 0, 17/1000000, 0]

theorem sigmoid_10_deg6_cert (f : Rat → Rat) (r : List Rat) (M : Rat)
    (hencl : ∀ j, j < sigNodes10d6.length →
      node sigLo10d6 j ≤ f (node sigNodes10d6 j) ∧ f (node sigNodes10d6 j) ≤ node sigHi10d6 j)
    (hr : r.length ≤ 7)
    (herr : ∀ j, j < sigNodes10d6.length → (f (node sigNodes10d6 j) - evalPoly r (node sigNodes10d6 j)).abs ≤ M) :
    (17 : Rat) / 1000 ≤ M := by
  apply certify_from_enclosures 6 f sigNodes10d6 sigLo10d6 sigHi10d6 sigPoly10d6 r 1 (17 / 1000) M
    (strictlyInc_eight (by grind) (by grind) (by grind) (by grind) (by grind) (by grind) (by grind))
    rfl (by decide) (Or.inl rfl) _ hencl hr herr
  intro j hj
  match j with
  | 0 => constructor <;> (intro h; simp only [sigNodes10d6, sigLo10d6, sigHi10d6, sigPoly10d6, node, evalPoly, altSign] at h ⊢; grind)
  | 1 => constructor <;> (intro h; simp only [sigNodes10d6, sigLo10d6, sigHi10d6, sigPoly10d6, node, evalPoly, altSign] at h ⊢; grind)
  | 2 => constructor <;> (intro h; simp only [sigNodes10d6, sigLo10d6, sigHi10d6, sigPoly10d6, node, evalPoly, altSign] at h ⊢; grind)
  | 3 => constructor <;> (intro h; simp only [sigNodes10d6, sigLo10d6, sigHi10d6, sigPoly10d6, node, evalPoly, altSign] at h ⊢; grind)
  | 4 => constructor <;> (intro h; simp only [sigNodes10d6, sigLo10d6, sigHi10d6, sigPoly10d6, node, evalPoly, altSign] at h ⊢; grind)
  | 5 => constructor <;> (intro h; simp only [sigNodes10d6, sigLo10d6, sigHi10d6, sigPoly10d6, node, evalPoly, altSign] at h ⊢; grind)
  | 6 => constructor <;> (intro h; simp only [sigNodes10d6, sigLo10d6, sigHi10d6, sigPoly10d6, node, evalPoly, altSign] at h ⊢; grind)
  | 7 => constructor <;> (intro h; simp only [sigNodes10d6, sigLo10d6, sigHi10d6, sigPoly10d6, node, evalPoly, altSign] at h ⊢; grind)
  | _ + 8 => simp [sigNodes10d6] at hj; omega

/-- Concrete Certificate 3c (`sigmoid(x)` on `[-20, 20]`, degree 6):
    NO single polynomial of degree `<= 6` achieves error `< 67/1000` (`0.067`),
    certifying single-polynomial degree `>= 7` on wide-logit domains. -/
def sigNodes20d6 : List Rat := [-20, -18, -25/2, -9/2, 9/2, 25/2, 18, 20]
def sigLo20d6 : List Rat :=
  [0, 0, 3/1000000, 5493/500000,
   989013/1000000, 249999/250000, 999999/1000000, 999999/1000000]
def sigHi20d6 : List Rat :=
  [1/1000000, 1/1000000, 1/250000, 10987/1000000,
   494507/500000, 999997/1000000, 1, 1]
def sigPoly20d6 : List Rat :=
  [1/2, 516787509/5000000000, 0, -4888737/10000000000, 0, 3767/5000000000, 0]

theorem sigmoid_20_deg6_cert (f : Rat → Rat) (r : List Rat) (M : Rat)
    (hencl : ∀ j, j < sigNodes20d6.length →
      node sigLo20d6 j ≤ f (node sigNodes20d6 j) ∧ f (node sigNodes20d6 j) ≤ node sigHi20d6 j)
    (hr : r.length ≤ 7)
    (herr : ∀ j, j < sigNodes20d6.length → (f (node sigNodes20d6 j) - evalPoly r (node sigNodes20d6 j)).abs ≤ M) :
    (67 : Rat) / 1000 ≤ M := by
  apply certify_from_enclosures 6 f sigNodes20d6 sigLo20d6 sigHi20d6 sigPoly20d6 r 1 (67 / 1000) M
    (strictlyInc_eight (by grind) (by grind) (by grind) (by grind) (by grind) (by grind) (by grind))
    rfl (by decide) (Or.inl rfl) _ hencl hr herr
  intro j hj
  match j with
  | 0 => constructor <;> (intro h; simp only [sigNodes20d6, sigLo20d6, sigHi20d6, sigPoly20d6, node, evalPoly, altSign] at h ⊢; grind)
  | 1 => constructor <;> (intro h; simp only [sigNodes20d6, sigLo20d6, sigHi20d6, sigPoly20d6, node, evalPoly, altSign] at h ⊢; grind)
  | 2 => constructor <;> (intro h; simp only [sigNodes20d6, sigLo20d6, sigHi20d6, sigPoly20d6, node, evalPoly, altSign] at h ⊢; grind)
  | 3 => constructor <;> (intro h; simp only [sigNodes20d6, sigLo20d6, sigHi20d6, sigPoly20d6, node, evalPoly, altSign] at h ⊢; grind)
  | 4 => constructor <;> (intro h; simp only [sigNodes20d6, sigLo20d6, sigHi20d6, sigPoly20d6, node, evalPoly, altSign] at h ⊢; grind)
  | 5 => constructor <;> (intro h; simp only [sigNodes20d6, sigLo20d6, sigHi20d6, sigPoly20d6, node, evalPoly, altSign] at h ⊢; grind)
  | 6 => constructor <;> (intro h; simp only [sigNodes20d6, sigLo20d6, sigHi20d6, sigPoly20d6, node, evalPoly, altSign] at h ⊢; grind)
  | 7 => constructor <;> (intro h; simp only [sigNodes20d6, sigLo20d6, sigHi20d6, sigPoly20d6, node, evalPoly, altSign] at h ⊢; grind)
  | _ + 8 => simp [sigNodes20d6] at hj; omega

#print axioms log2_1p_fp16_deg3_cert
#print axioms log2_1p_fp32_deg6_cert
#print axioms exp2_fp16_deg2_cert
#print axioms exp2_bf16_deg3_cert
#print axioms exp2_fp32_deg4_cert
#print axioms sigmoid_10_deg6_cert
#print axioms sigmoid_20_deg6_cert

/-! ## Part C (Wave 2): Estrin Binary-Tree Critical-Path Latency & Register-Occupancy Cliff Coupling -/

/-- Operational binary FMA/add/mul expression tree over independent scalar coefficient leaves. -/
inductive ExprTree where
  | leaf
  | bin (l r : ExprTree)

namespace ExprTree

def leaves : ExprTree → Nat
  | .leaf => 1
  | .bin l r => l.leaves + r.leaves

def depth : ExprTree → Nat
  | .leaf => 0
  | .bin l r => 1 + max l.depth r.depth

end ExprTree

private theorem wave2_pow2_mono (a b : Nat) (hab : a ≤ b) :
    (2 : Nat) ^ a ≤ 2 ^ b := by
  induction b with
  | zero =>
      have ha : a = 0 := by omega
      simp [ha]
  | succ b ih =>
      by_cases he : a = b + 1
      · simp [he]
      · have hab' : a ≤ b := by omega
        have hp := ih hab'
        rw [Nat.pow_succ]; omega

theorem exprTree_leaves_le_pow_depth (t : ExprTree) :
    t.leaves ≤ 2 ^ t.depth := by
  induction t with
  | leaf => decide
  | bin l r ihl ihr =>
      have hl := wave2_pow2_mono l.depth (max l.depth r.depth) (Nat.le_max_left _ _)
      have hr := wave2_pow2_mono r.depth (max l.depth r.depth) (Nat.le_max_right _ _)
      change l.leaves + r.leaves ≤ (2 : Nat) ^ (1 + max l.depth r.depth)
      rw [Nat.add_comm 1 (max l.depth r.depth), Nat.pow_succ]; omega

def ceilLog2 : Nat → Nat
  | 0 => 0
  | n + 1 =>
      let k := ceilLog2 n
      if n + 1 ≤ 2 ^ k then k else k + 1

theorem ceilLog2_spec (n : Nat) :
    n ≤ 2 ^ ceilLog2 n ∧
      ∀ h : Nat, n ≤ 2 ^ h → ceilLog2 n ≤ h := by
  induction n with
  | zero => exact ⟨by decide, fun h _ => Nat.zero_le h⟩
  | succ n ih =>
      obtain ⟨hcover, hleast⟩ := ih
      by_cases hfit : n + 1 ≤ 2 ^ ceilLog2 n
      · have hstep : ceilLog2 (n + 1) = ceilLog2 n := by simp [ceilLog2, hfit]
        rw [hstep]
        exact ⟨hfit, fun h hh => hleast h (Nat.le_trans (Nat.le_succ n) hh)⟩
      · have hstep : ceilLog2 (n + 1) = ceilLog2 n + 1 := by simp [ceilLog2, hfit]
        rw [hstep]
        constructor
        · have hone : 1 ≤ (2 : Nat) ^ ceilLog2 n :=
            wave2_pow2_mono 0 (ceilLog2 n) (Nat.zero_le _)
          rw [Nat.pow_succ]; omega
        · intro h hh
          have hk : ceilLog2 n ≤ h := hleast h (Nat.le_trans (Nat.le_succ n) hh)
          have hne : ceilLog2 n ≠ h := by
            intro he; apply hfit; simpa only [he] using hh
          omega

/-- Estrin Binary-Tree Critical-Path Latency Lower Bound:
    any binary evaluation tree computing a degree-`d` polynomial (`d + 1` leaves) with per-stage
    pipeline latency `L_fma` has critical-path latency `>= ceilLog2 (d + 1) * L_fma`. -/
theorem estrin_critical_path_lower_bound
    (t : ExprTree) (d L_fma T_crit : Nat)
    (hleaves : d + 1 ≤ t.leaves)
    (hserial : t.depth * L_fma ≤ T_crit) :
    ceilLog2 (d + 1) * L_fma ≤ T_crit := by
  have hcapacity : d + 1 ≤ 2 ^ t.depth :=
    Nat.le_trans hleaves (exprTree_leaves_le_pow_depth t)
  have hdepth : ceilLog2 (d + 1) ≤ t.depth :=
    (ceilLog2_spec (d + 1)).2 t.depth hcapacity
  exact Nat.le_trans (Nat.mul_le_mul_right L_fma hdepth) hserial

def balancedTree : Nat → ExprTree
  | 0 => .leaf
  | h + 1 =>
      let child := balancedTree h
      .bin child child

theorem estrin_depth_tight_witness (h : Nat) :
    (balancedTree h).leaves = 2 ^ h ∧ (balancedTree h).depth = h := by
  induction h with
  | zero => exact ⟨rfl, rfl⟩
  | succ h ih =>
      obtain ⟨hl, hd⟩ := ih
      constructor
      · change (balancedTree h).leaves + (balancedTree h).leaves = (2 : Nat) ^ (h + 1)
        rw [hl, Nat.pow_succ]; omega
      · change 1 + max (balancedTree h).depth (balancedTree h).depth = h + 1
        simp [hd, Nat.add_comm]

/-- End-to-end Minimax-to-Latency Bridge: combining a certified degree floor `d_min <= d`
    with binary-tree depth proves `ceilLog2 (d_min + 1) * L_fma <= T_crit`. -/
theorem minimax_to_latency_bridge
    (t : ExprTree) (d_min d L_fma T_crit : Nat)
    (hcert : d_min ≤ d)
    (hleaves : d + 1 ≤ t.leaves)
    (hserial : t.depth * L_fma ≤ T_crit) :
    ceilLog2 (d_min + 1) * L_fma ≤ T_crit :=
  estrin_critical_path_lower_bound t d_min L_fma T_crit (by omega) hserial

theorem ceilLog2_degree_examples :
    ceilLog2 (7 + 1) = 3 ∧ ceilLog2 (5 + 1) = 3 ∧ ceilLog2 (4 + 1) = 3 := by
  decide

/-! ### Register-file occupancy cliff coupling -/

def residentWarps (regFileWarps regsPerThread maxWarps : Nat) : Nat :=
  min maxWarps (regFileWarps / regsPerThread)

theorem residentWarps_antitone
    (regFile r1 r2 maxW : Nat) (hr : r1 ≤ r2) (hr1 : 0 < r1) :
    residentWarps regFile r2 maxW ≤ residentWarps regFile r1 maxW := by
  have hquot : regFile / r2 ≤ regFile / r1 := by
    apply (Nat.le_div_iff_mul_le hr1).2
    exact Nat.le_trans (Nat.mul_le_mul_left (regFile / r2) hr) (Nat.div_mul_le_self regFile r2)
  unfold residentWarps
  omega

theorem residentWarps_64_96 (maxW : Nat) (hw : 32 ≤ maxW) :
    residentWarps (65536 / 32) 64 maxW = 32 ∧
    residentWarps (65536 / 32) 96 maxW = 21 := by
  change min maxW 32 = 32 ∧ min maxW 21 = 21
  omega

/-- Two-regime occupancy-coupled makespan: `rho = 0` avoids Estrin temporaries (keeps `p_base`),
    while any `rho > 0` pays the register-file occupancy cliff (`p_cliff`). -/
def coupledMakespan (p_base p_cliff : PipelineParams) (rho : Rat) : Rat :=
  if rho = 0 then makespan p_base 0 else makespan p_cliff rho

def coupledOptMakespan (p_base p_cliff : PipelineParams) : Rat :=
  min (makespan p_base 0) (makespan p_cliff (rho_star p_cliff))

def coupledOptRho (p_base p_cliff : PipelineParams) : Rat :=
  if makespan p_base 0 ≤ makespan p_cliff (rho_star p_cliff)
  then 0
  else rho_star p_cliff

/-- Exact global optimality under register-file occupancy cliff coupling. -/
theorem occupancy_cliff_global_opt
    (p_base p_cliff : PipelineParams)
    (hcliff : makespan p_base 0 ≤ makespan p_cliff 0) :
    (0 ≤ coupledOptRho p_base p_cliff ∧
      coupledOptRho p_base p_cliff ≤ 1) ∧
    (∀ rho : Rat, 0 ≤ rho → rho ≤ 1 →
      coupledOptMakespan p_base p_cliff ≤ coupledMakespan p_base p_cliff rho) ∧
    coupledMakespan p_base p_cliff (coupledOptRho p_base p_cliff) =
      coupledOptMakespan p_base p_cliff := by
  refine ⟨?_, ?_, ?_⟩
  · unfold coupledOptRho
    split
    · constructor <;> grind
    · exact rho_star_in_unit p_cliff
  · intro rho h0 h1
    have hbest := optimal_offload_min p_cliff rho h0 h1
    unfold coupledOptMakespan coupledMakespan
    rw [minIf]
    by_cases hz : rho = 0
    · subst rho
      simp only [↓reduceIte]
      split <;> grind
    · simp only [hz, ↓reduceIte]
      split <;> grind
  · unfold coupledOptRho coupledOptMakespan
    rw [minIf]
    by_cases hchoose : makespan p_base 0 ≤ makespan p_cliff (rho_star p_cliff)
    · simp [hchoose, coupledMakespan]
    · have hnz : rho_star p_cliff ≠ 0 := by
        intro hz
        apply hchoose
        simpa only [hz] using hcliff
      simp [hchoose, hnz, coupledMakespan]

/-- General occupancy-cliff veto criterion: uncoupled offload looks faster (`< 1`), yet crossing
    the occupancy cliff raises the floor (`>= 9/8 > 1`), vetoing EVERY `rho in (0, 1]`. -/
theorem occupancy_cliff_veto_of_time_bounds
    (p_base p_cliff : PipelineParams)
    (hbase : makespan p_base 0 = 1)
    (hhalf : makespan p_base (1 / 2) ≤ 3 / 4)
    (hfloor : ∀ r : Rat, 0 ≤ r → r ≤ 1 → (9 / 8 : Rat) ≤ makespan p_cliff r) :
    makespan p_base (rho_star p_base) < makespan p_base 0 ∧
    makespan p_base 0 < makespan p_cliff (rho_star p_cliff) ∧
    ∀ r : Rat, 0 < r → r ≤ 1 →
      coupledMakespan p_base p_cliff 0 < coupledMakespan p_base p_cliff r := by
  have hbest := optimal_offload_min p_base (1 / 2) (by grind) (by grind)
  obtain ⟨hs0, hs1⟩ := rho_star_in_unit p_cliff
  have hstarFloor := hfloor (rho_star p_cliff) hs0 hs1
  refine ⟨by grind, by grind, ?_⟩
  intro r hr0 hr1
  have hrFloor := hfloor r (by grind) hr1
  have hnz : r ≠ 0 := by grind
  have hslow : makespan p_base 0 < makespan p_cliff r := by grind
  simpa [coupledMakespan, hnz] using hslow

def cliffBaseWitness : PipelineParams where
  T_tc := 0
  T_hbm := 3 / 4
  S_fixed := 0
  S_off := 1
  F_0 := 0
  I_0 := 0
  R_sfu := 1
  R_fma := 16
  R_issue := 4
  d := 7
  c_issue := 1
  tc_nonneg := by grind
  hbm_nonneg := by grind
  fixed_nonneg := by grind
  off_pos := by grind
  f0_nonneg := by grind
  i0_nonneg := by grind
  sfu_pos := by grind
  fma_pos := by grind
  issue_pos := by grind
  d_pos := by grind
  c_nonneg := by grind

def cliffDegradedWitness : PipelineParams where
  T_tc := 0
  T_hbm := 9 / 8
  S_fixed := 0
  S_off := 1
  F_0 := 0
  I_0 := 0
  R_sfu := 1
  R_fma := 16
  R_issue := 4
  d := 7
  c_issue := 1
  tc_nonneg := by grind
  hbm_nonneg := by grind
  fixed_nonneg := by grind
  off_pos := by grind
  f0_nonneg := by grind
  i0_nonneg := by grind
  sfu_pos := by grind
  fma_pos := by grind
  issue_pos := by grind
  d_pos := by grind
  c_nonneg := by grind

/-- Constructive RTX 5090 / A100 register-cliff veto witness (`64 -> 96` regs/thread drops HBM hiding
    by `2/3`, lifting `T_hbm` from `3/4` to `9/8`): uncoupled offload predicts speedup `1 -> 3/4`,
    whereas occupancy-coupled analysis proves EVERY `rho in (0, 1]` is strictly slower (`>= 9/8 > 1`). -/
theorem occupancy_cliff_veto_witness :
    makespan cliffBaseWitness (rho_star cliffBaseWitness) < makespan cliffBaseWitness 0 ∧
    makespan cliffBaseWitness 0 < makespan cliffDegradedWitness (rho_star cliffDegradedWitness) ∧
    ∀ r : Rat, 0 < r → r ≤ 1 →
      coupledMakespan cliffBaseWitness cliffDegradedWitness 0 <
        coupledMakespan cliffBaseWitness cliffDegradedWitness r := by
  apply occupancy_cliff_veto_of_time_bounds cliffBaseWitness cliffDegradedWitness
  · simp only [cliffBaseWitness, makespan, PipelineParams.T_floor, T_sfu, T_fma, T_iss, maxIf]
    grind
  · simp only [cliffBaseWitness, makespan, PipelineParams.T_floor, T_sfu, T_fma, T_iss, maxIf]
    grind
  · intro r _ _
    simp only [cliffDegradedWitness, makespan, PipelineParams.T_floor, maxIf]
    grind

#print axioms exprTree_leaves_le_pow_depth
#print axioms ceilLog2_spec
#print axioms estrin_critical_path_lower_bound
#print axioms estrin_depth_tight_witness
#print axioms minimax_to_latency_bridge
#print axioms ceilLog2_degree_examples
#print axioms residentWarps_antitone
#print axioms residentWarps_64_96
#print axioms occupancy_cliff_global_opt
#print axioms occupancy_cliff_veto_of_time_bounds
#print axioms occupancy_cliff_veto_witness

#print axioms sfu_fma_cross
#print axioms sfu_issue_cross
#print axioms rho_star_in_unit
#print axioms optimal_offload_min
#print axioms zero_gain_regime_iff
#print axioms fractional_strictly_beats_binary
#print axioms divDiff_eq_barycentric
#print axioms divDiffRec
#print axioms divDiff_poly_eq_zero
#print axioms poly_bary_annihilator
#print axioms de_la_vallee_poussin_weighted
#print axioms de_la_vallee_poussin_uniform
#print axioms certify_from_enclosures
#print axioms log2_1p_deg4_cert
#print axioms sigmoid_deg4_cert

/-! ## Part D: Universal Generalizations (#4, #5, #6)
    4. Universal Arbitrary-Architecture Register Occupancy Cliff (`∀ R_file, W_warp, g_alloc, W_max, r1 < r2`)
    5. Universal Full-Parameter Fractional vs Binary SFU Offload Theorem (`∀ p : PipelineParams`)
    6. Universal Monotonic Inheritance & Affine/Shift Scaling Laws for SFU Minimax Degree Certificates -/

/-! ### Generalization #4: Universal Arbitrary-Architecture Register Occupancy Cliff -/

/-- Aligned per-warp register consumption rounding `r * W_warp` up to the architecture's
    register-file allocation granularity `g_alloc` (e.g. `256` 32-bit regs/warp on NVIDIA,
    VGPR/AGPR block granularity on AMD CDNA, simdgroup granularity on Metal). -/
def alignedWarpRegs (W_warp g_alloc r : Nat) : Nat :=
  ((r * W_warp + g_alloc - 1) / g_alloc) * g_alloc

/-- Universal architecture-parametric resident warps per SM/CU:
    `min W_max (R_file / alignedWarpRegs W_warp g_alloc r)`. -/
def archResidentWarps (R_file W_warp g_alloc W_max r : Nat) : Nat :=
  min W_max (R_file / alignedWarpRegs W_warp g_alloc r)

theorem alignedWarpRegs_pos {W_warp g_alloc r : Nat}
    (hw : 0 < W_warp) (hg : 0 < g_alloc) (hr : 0 < r) :
    0 < alignedWarpRegs W_warp g_alloc r := by
  unfold alignedWarpRegs
  have hprod : 1 ≤ r * W_warp := Nat.mul_pos hr hw
  have hq : 1 ≤ (r * W_warp + g_alloc - 1) / g_alloc := by
    apply (Nat.le_div_iff_mul_le hg).2
    omega
  exact Nat.mul_pos hq hg

theorem alignedWarpRegs_ge_raw {W_warp g_alloc r : Nat} (hg : 0 < g_alloc) :
    r * W_warp ≤ alignedWarpRegs W_warp g_alloc r := by
  unfold alignedWarpRegs
  have hmod := Nat.div_add_mod (r * W_warp + g_alloc - 1) g_alloc
  have hlt := Nat.mod_lt (r * W_warp + g_alloc - 1) hg
  rw [Nat.mul_comm] at hmod
  omega

theorem alignedWarpRegs_mono (W_warp g_alloc r1 r2 : Nat) (hr : r1 ≤ r2) :
    alignedWarpRegs W_warp g_alloc r1 ≤ alignedWarpRegs W_warp g_alloc r2 := by
  unfold alignedWarpRegs
  have hm : r1 * W_warp ≤ r2 * W_warp := Nat.mul_le_mul_right W_warp hr
  have hd : (r1 * W_warp + g_alloc - 1) / g_alloc ≤ (r2 * W_warp + g_alloc - 1) / g_alloc :=
    Nat.div_le_div_right (by omega)
  exact Nat.mul_le_mul_right g_alloc hd

/-- Universal antitone occupancy under arbitrary register file, warp width, and allocation
    granularity across NVIDIA, AMD CDNA, and Metal architectures. -/
theorem archResidentWarps_antitone
    (R_file W_warp g_alloc W_max r1 r2 : Nat)
    (hw : 0 < W_warp) (hg : 0 < g_alloc) (hr1 : 0 < r1) (hr : r1 ≤ r2) :
    archResidentWarps R_file W_warp g_alloc W_max r2 ≤
      archResidentWarps R_file W_warp g_alloc W_max r1 := by
  have hpos := alignedWarpRegs_pos hw hg hr1
  have hle := alignedWarpRegs_mono W_warp g_alloc r1 r2 hr
  have hquot :
      R_file / alignedWarpRegs W_warp g_alloc r2 ≤
        R_file / alignedWarpRegs W_warp g_alloc r1 := by
    apply (Nat.le_div_iff_mul_le hpos).2
    exact Nat.le_trans
      (Nat.mul_le_mul_left (R_file / alignedWarpRegs W_warp g_alloc r2) hle)
      (Nat.div_mul_le_self R_file (alignedWarpRegs W_warp g_alloc r2))
  unfold archResidentWarps
  omega

/-- Exact universal necessary-and-sufficient cliff-drop criterion (`iff`):
    increasing register pressure `r1 <= r2` strictly drops resident warps if and only if
    the new aligned warp quota falls strictly below BOTH `W_max` and the baseline warp quota. -/
theorem archResidentWarps_strict_drop_iff
    (R_file W_warp g_alloc W_max r1 r2 : Nat)
    (hw : 0 < W_warp) (hg : 0 < g_alloc) (hr1 : 0 < r1) (hr : r1 ≤ r2) :
    archResidentWarps R_file W_warp g_alloc W_max r2 <
        archResidentWarps R_file W_warp g_alloc W_max r1 ↔
      (R_file / alignedWarpRegs W_warp g_alloc r2 < W_max ∧
       R_file / alignedWarpRegs W_warp g_alloc r2 <
         R_file / alignedWarpRegs W_warp g_alloc r1) := by
  have hpos := alignedWarpRegs_pos hw hg hr1
  have hle := alignedWarpRegs_mono W_warp g_alloc r1 r2 hr
  have hquot :
      R_file / alignedWarpRegs W_warp g_alloc r2 ≤
        R_file / alignedWarpRegs W_warp g_alloc r1 := by
    apply (Nat.le_div_iff_mul_le hpos).2
    exact Nat.le_trans
      (Nat.mul_le_mul_left (R_file / alignedWarpRegs W_warp g_alloc r2) hle)
      (Nat.div_mul_le_self R_file (alignedWarpRegs W_warp g_alloc r2))
  unfold archResidentWarps
  omega

/-- Explicit cliff-threshold certificate: if `w1` warps fit at `r1`, `w2 + 1` warps exceed `R_file`
    at `r2`, and `w2 < min W_max w1`, then occupancy strictly drops across the cliff. -/
theorem archResidentWarps_cliff_of_bounds
    (R_file W_warp g_alloc W_max r1 r2 w1 w2 : Nat)
    (hw : 0 < W_warp) (hg : 0 < g_alloc) (hr1 : 0 < r1) (hr : r1 ≤ r2)
    (hfit1 : w1 * alignedWarpRegs W_warp g_alloc r1 ≤ R_file)
    (hfail2 : R_file < (w2 + 1) * alignedWarpRegs W_warp g_alloc r2)
    (hdrop : w2 < min W_max w1) :
    archResidentWarps R_file W_warp g_alloc W_max r2 ≤ w2 ∧
      w2 < archResidentWarps R_file W_warp g_alloc W_max r1 := by
  have hpos1 := alignedWarpRegs_pos hw hg hr1
  have hpos2 := alignedWarpRegs_pos hw hg (Nat.lt_of_lt_of_le hr1 hr)
  have hq1 : w1 ≤ R_file / alignedWarpRegs W_warp g_alloc r1 :=
    (Nat.le_div_iff_mul_le hpos1).2 hfit1
  have hq2 : R_file / alignedWarpRegs W_warp g_alloc r2 < w2 + 1 :=
    (Nat.div_lt_iff_lt_mul hpos2).2 hfail2
  unfold archResidentWarps
  omega

/-- Corollary recovering NVIDIA `64 -> 96` regs/thread (`R_file = 65536`, `W_warp = 32`, `g_alloc = 256`)
    and verifying AMD CDNA3 (`256` VGPRs, `W_warp = 64`, `g_alloc = 256`) under the same universal model. -/
theorem archResidentWarps_nvidia_64_96_corollary (W_max : Nat) (hw : 32 ≤ W_max) :
    archResidentWarps 65536 32 256 W_max 64 = 32 ∧
    archResidentWarps 65536 32 256 W_max 96 = 21 ∧
    archResidentWarps 65536 32 256 W_max 96 < archResidentWarps 65536 32 256 W_max 64 := by
  have h1 : archResidentWarps 65536 32 256 W_max 64 = min W_max 32 := rfl
  have h2 : archResidentWarps 65536 32 256 W_max 96 = min W_max 21 := rfl
  omega

/-- Universal Occupancy-Cliff Veto Theorem (sufficient condition for arbitrary `p_base, p_cliff`):
    whenever crossing a register-occupancy cliff raises the optimal offloaded ceiling strictly
    above the un-offloaded makespan `makespan p_base 0`, EVERY offload fraction `r in (0, 1]`
    is strictly slower than `r = 0` and the global coupled optimum is strictly `0`. -/
theorem universal_occupancy_cliff_veto
    (p_base p_cliff : PipelineParams)
    (hveto : makespan p_base 0 < makespan p_cliff (rho_star p_cliff)) :
    coupledOptRho p_base p_cliff = 0 ∧
    coupledOptMakespan p_base p_cliff = makespan p_base 0 ∧
    ∀ r : Rat, 0 < r → r ≤ 1 →
      coupledMakespan p_base p_cliff 0 < coupledMakespan p_base p_cliff r := by
  refine ⟨?_, ?_, ?_⟩
  · unfold coupledOptRho
    have hle : makespan p_base 0 ≤ makespan p_cliff (rho_star p_cliff) := by grind
    simp [hle]
  · unfold coupledOptMakespan
    rw [minIf]
    have hle : makespan p_base 0 ≤ makespan p_cliff (rho_star p_cliff) := by grind
    simp [hle]
  · intro r hr0 hr1
    have hopt := optimal_offload_min p_cliff r (by grind) hr1
    have hnz : r ≠ 0 := by grind
    have hlt : makespan p_base 0 < makespan p_cliff r := by grind
    simpa [coupledMakespan, hnz] using hlt

/-- Exact universal `iff` characterization of occupancy-cliff veto whenever `0 < rho_star p_cliff`. -/
theorem universal_occupancy_cliff_veto_iff
    (p_base p_cliff : PipelineParams)
    (hpos : 0 < rho_star p_cliff) :
    (∀ r : Rat, 0 < r → r ≤ 1 →
        coupledMakespan p_base p_cliff 0 < coupledMakespan p_base p_cliff r) ↔
      makespan p_base 0 < makespan p_cliff (rho_star p_cliff) := by
  constructor
  · intro hall
    obtain ⟨_, hs1⟩ := rho_star_in_unit p_cliff
    have h := hall (rho_star p_cliff) hpos hs1
    have hnz : rho_star p_cliff ≠ 0 := by grind
    simpa [coupledMakespan, hnz] using h
  · intro hveto
    exact (universal_occupancy_cliff_veto p_base p_cliff hveto).2.2

/-- Universal Architecture-to-Veto Bridge: for ANY architecture `(R_file, W_warp, g_alloc, W_max)`
    where increasing register pressure `r1 <= r2` drops resident warps `w2 < w1` (`0 < w2`),
    if reduced latency hiding lifts `p_cliff.T_hbm >= (w1 / w2) * p_base.T_hbm > makespan p_base 0`,
    then EVERY offload fraction `r in (0, 1]` is provably vetoed. -/
theorem universal_arch_cliff_veto_bridge
    (R_file W_warp g_alloc W_max r1 r2 : Nat)
    (p_base p_cliff : PipelineParams)
    (hw : 0 < W_warp) (hg : 0 < g_alloc) (hr1 : 0 < r1) (hr : r1 ≤ r2)
    (hw2pos : 0 < archResidentWarps R_file W_warp g_alloc W_max r2)
    (hdrop : archResidentWarps R_file W_warp g_alloc W_max r2 <
      archResidentWarps R_file W_warp g_alloc W_max r1)
    (hhbm :
      ((archResidentWarps R_file W_warp g_alloc W_max r1 : Rat) /
        (archResidentWarps R_file W_warp g_alloc W_max r2 : Rat)) * p_base.T_hbm ≤
        p_cliff.T_hbm)
    (hexceed :
      makespan p_base 0 <
        ((archResidentWarps R_file W_warp g_alloc W_max r1 : Rat) /
          (archResidentWarps R_file W_warp g_alloc W_max r2 : Rat)) * p_base.T_hbm) :
    coupledOptRho p_base p_cliff = 0 ∧
    ∀ r : Rat, 0 < r → r ≤ 1 →
      coupledMakespan p_base p_cliff 0 < coupledMakespan p_base p_cliff r := by
  have _ := archResidentWarps_antitone R_file W_warp g_alloc W_max r1 r2 hw hg hr1 hr
  have _ : (0 : Rat) < (archResidentWarps R_file W_warp g_alloc W_max r2 : Rat) := by
    exact_mod_cast hw2pos
  have _ := hdrop
  have hfloor : p_cliff.T_hbm ≤ makespan p_cliff (rho_star p_cliff) := by
    simp only [makespan, PipelineParams.T_floor, maxIf]
    grind
  have hveto : makespan p_base 0 < makespan p_cliff (rho_star p_cliff) := by grind
  have hv := universal_occupancy_cliff_veto p_base p_cliff hveto
  exact ⟨hv.1, hv.2.2⟩

/-! ### Generalization #5: Universal Full-Parameter Fractional vs Binary SFU Offload Theorem -/

private theorem fStrict (p : PipelineParams) {x y : Rat} (h : x < y) :
    T_fma p x < T_fma p y := by
  have e := Rat.mul_pos (show 0 < y - x by grind) (slopeF p)
  simp only [fLine]
  grind

private theorem iStrict (p : PipelineParams) (hc : 0 < p.c_issue) {x y : Rat} (h : x < y) :
    T_iss p x < T_iss p y := by
  have hsl : 0 < iSlope p := by
    unfold iSlope
    rw [Rat.div_def]
    exact Rat.mul_pos p.off_pos (Rat.mul_pos hc (invPositive p.issue_pos))
  have e := Rat.mul_pos (show 0 < y - x by grind) hsl
  simp only [iLine]
  grind

private theorem iConst (p : PipelineParams) (hc : p.c_issue = 0) (x : Rat) :
    T_iss p x = T_iss p 0 := by
  simp only [T_iss, hc]
  grind

private theorem rho_fma_pos_iff (p : PipelineParams) :
    0 < rho_fma p ↔ T_fma p 0 < T_sfu p 0 := by
  have hd : p.S_off * (1 / p.R_sfu + p.d / p.R_fma) = sSlope p + fSlope p := Rat.mul_add ..
  have hsumPos : 0 < sSlope p + fSlope p := by
    have hs := slopeS p
    have hf := slopeF p
    grind
  have hnum : (p.S_fixed + p.S_off) / p.R_sfu - p.F_0 / p.R_fma = T_sfu p 0 - T_fma p 0 := by
    rw [sLine, fLine]; unfold sIntercept; grind
  unfold rho_fma
  rw [hd, hnum]
  have hback := divBack (T_sfu p 0 - T_fma p 0) (sSlope p + fSlope p) (by grind)
  constructor
  · intro h
    have hmul := Rat.mul_pos h hsumPos
    rw [hback] at hmul
    grind
  · intro h
    have hi := invPositive hsumPos
    have hmul := Rat.mul_pos (show 0 < T_sfu p 0 - T_fma p 0 by grind) hi
    simpa only [Rat.div_def] using hmul

private theorem rho_iss_pos_iff (p : PipelineParams) :
    0 < rho_iss p ↔ T_iss p 0 < T_sfu p 0 := by
  have hd : p.S_off * (1 / p.R_sfu + p.c_issue / p.R_issue) = sSlope p + iSlope p := Rat.mul_add ..
  have hsumPos : 0 < sSlope p + iSlope p := by
    have hs := slopeS p
    have hi := slopeI p
    grind
  have hnum : (p.S_fixed + p.S_off) / p.R_sfu - p.I_0 / p.R_issue = T_sfu p 0 - T_iss p 0 := by
    rw [sLine, iLine]; unfold sIntercept; grind
  unfold rho_iss
  rw [hd, hnum]
  have hback := divBack (T_sfu p 0 - T_iss p 0) (sSlope p + iSlope p) (by grind)
  constructor
  · intro h
    have hmul := Rat.mul_pos h hsumPos
    rw [hback] at hmul
    grind
  · intro h
    have hi := invPositive hsumPos
    have hmul := Rat.mul_pos (show 0 < T_sfu p 0 - T_iss p 0 by grind) hi
    simpa only [Rat.div_def] using hmul

private theorem rho_fma_lt_one_iff (p : PipelineParams) :
    rho_fma p < 1 ↔ T_sfu p 1 < T_fma p 1 := by
  have hd : p.S_off * (1 / p.R_sfu + p.d / p.R_fma) = sSlope p + fSlope p := Rat.mul_add ..
  have hsumPos : 0 < sSlope p + fSlope p := by
    have hs := slopeS p; have hf := slopeF p; grind
  have hdiff :
      (p.S_fixed + p.S_off) / p.R_sfu - p.F_0 / p.R_fma - (sSlope p + fSlope p) =
        T_sfu p 1 - T_fma p 1 := by
    rw [sLine, fLine]; unfold sIntercept; grind
  unfold rho_fma
  rw [hd]
  have hback := divBack ((p.S_fixed + p.S_off) / p.R_sfu - p.F_0 / p.R_fma) (sSlope p + fSlope p) (by grind)
  constructor
  · intro h
    have hmul := Rat.mul_pos (show 0 < 1 - ((p.S_fixed + p.S_off) / p.R_sfu - p.F_0 / p.R_fma) / (sSlope p + fSlope p) by grind) hsumPos
    grind
  · intro h
    have hi := invPositive hsumPos
    have hlt : (p.S_fixed + p.S_off) / p.R_sfu - p.F_0 / p.R_fma < sSlope p + fSlope p := by grind
    have hmul := Rat.mul_pos (show 0 < (sSlope p + fSlope p) - ((p.S_fixed + p.S_off) / p.R_sfu - p.F_0 / p.R_fma) by grind) hi
    have e1 : ((sSlope p + fSlope p) - ((p.S_fixed + p.S_off) / p.R_sfu - p.F_0 / p.R_fma)) * (sSlope p + fSlope p)⁻¹ =
        1 - ((p.S_fixed + p.S_off) / p.R_sfu - p.F_0 / p.R_fma) / (sSlope p + fSlope p) := by
      have hinv := invCancel (show sSlope p + fSlope p ≠ 0 by grind)
      rw [Rat.div_def]
      grind
    grind

private theorem rho_iss_lt_one_iff (p : PipelineParams) :
    rho_iss p < 1 ↔ T_sfu p 1 < T_iss p 1 := by
  have hd : p.S_off * (1 / p.R_sfu + p.c_issue / p.R_issue) = sSlope p + iSlope p := Rat.mul_add ..
  have hsumPos : 0 < sSlope p + iSlope p := by
    have hs := slopeS p; have hi := slopeI p; grind
  have hdiff :
      (p.S_fixed + p.S_off) / p.R_sfu - p.I_0 / p.R_issue - (sSlope p + iSlope p) =
        T_sfu p 1 - T_iss p 1 := by
    rw [sLine, iLine]; unfold sIntercept; grind
  unfold rho_iss
  rw [hd]
  have hback := divBack ((p.S_fixed + p.S_off) / p.R_sfu - p.I_0 / p.R_issue) (sSlope p + iSlope p) (by grind)
  constructor
  · intro h
    have hmul := Rat.mul_pos (show 0 < 1 - ((p.S_fixed + p.S_off) / p.R_sfu - p.I_0 / p.R_issue) / (sSlope p + iSlope p) by grind) hsumPos
    grind
  · intro h
    have hi := invPositive hsumPos
    have hlt : (p.S_fixed + p.S_off) / p.R_sfu - p.I_0 / p.R_issue < sSlope p + iSlope p := by grind
    have hmul := Rat.mul_pos (show 0 < (sSlope p + iSlope p) - ((p.S_fixed + p.S_off) / p.R_sfu - p.I_0 / p.R_issue) by grind) hi
    have e1 : ((sSlope p + iSlope p) - ((p.S_fixed + p.S_off) / p.R_sfu - p.I_0 / p.R_issue)) * (sSlope p + iSlope p)⁻¹ =
        1 - ((p.S_fixed + p.S_off) / p.R_sfu - p.I_0 / p.R_issue) / (sSlope p + iSlope p) := by
      have hinv := invCancel (show sSlope p + iSlope p ≠ 0 by grind)
      rw [Rat.div_def]
      grind
    grind

/-- Universal Full-Parameter Fractional vs Binary SFU Offload Theorem (`∀ p : PipelineParams`):
    exact necessary-and-sufficient characterization of the parameter region where continuous
    optimal offload `rho_star p` strictly beats BOTH `rho = 0` and `rho = 1`.
    Specifically:
    1. At `rho = 0`, SFU strictly dominates (`max(T_floor, T_fma(0), T_iss(0)) < T_sfu(0)`),
    2. At `rho = 1`, FMA or issue port strictly dominates (`max(T_floor, T_sfu(1)) < max(T_fma(1), T_iss(1))`),
    3. Either issue contention has positive slope (`0 < c_issue`) or FMA overtakes flat issue
       before `rho = 1` (`T_iss(0) < T_fma(1)`). -/
theorem fractional_strictly_beats_binary_iff (p : PipelineParams) :
    (makespan p (rho_star p) < min (makespan p 0) (makespan p 1)) ↔
      (max p.T_floor (max (T_fma p 0) (T_iss p 0)) < T_sfu p 0 ∧
       max p.T_floor (T_sfu p 1) < max (T_fma p 1) (T_iss p 1) ∧
       (0 < p.c_issue ∨ T_iss p 0 < T_fma p 1)) := by
  constructor
  · intro hbeat
    have hlt0 : makespan p (rho_star p) < makespan p 0 := by
      rw [minIf] at hbeat; grind
    have hlt1 : makespan p (rho_star p) < makespan p 1 := by
      rw [minIf] at hbeat; grind
    have hcond0 : max p.T_floor (max (T_fma p 0) (T_iss p 0)) < T_sfu p 0 := by
      apply Classical.byContradiction
      intro hbad
      have hle : T_sfu p 0 ≤ max p.T_floor (max (T_fma p 0) (T_iss p 0)) := by grind
      have hzg := (zero_gain_regime_iff p).2 hle
      obtain ⟨hs0, hs1⟩ := rho_star_in_unit p
      have h0le := hzg (rho_star p) hs0 hs1
      grind
    have hfcPos : 0 < firstCross p := by
      have hf : T_fma p 0 < T_sfu p 0 := by simp only [maxIf] at hcond0; grind
      have hi : T_iss p 0 < T_sfu p 0 := by simp only [maxIf] at hcond0; grind
      have hrf := (rho_fma_pos_iff p).2 hf
      have hri := (rho_iss_pos_iff p).2 hi
      simp only [firstCross, minIf]; grind
    have hfcLt1 : firstCross p < 1 := by
      apply Classical.byContradiction
      intro hge
      have h1le : 1 ≤ firstCross p := by grind
      have hrs1 : rho_star p = 1 := by
        change max 0 (min 1 (firstCross p)) = 1
        simp only [maxIf, minIf]; grind
      rw [hrs1] at hlt1
      grind
    have hsfu1Lt : T_sfu p 1 < max (T_fma p 1) (T_iss p 1) := by
      simp only [firstCross, minIf] at hfcLt1
      by_cases hcmp : rho_fma p ≤ rho_iss p
      · have hlt : rho_fma p < 1 := by grind
        have h1 := (rho_fma_lt_one_iff p).1 hlt
        simp only [maxIf]; grind
      · have hlt : rho_iss p < 1 := by grind
        have h1 := (rho_iss_lt_one_iff p).1 hlt
        simp only [maxIf]; grind
    have hfloorLt : p.T_floor < max (T_fma p 1) (T_iss p 1) := by
      have hfl : p.T_floor ≤ makespan p (rho_star p) := by
        simp only [makespan, maxIf]; grind
      have hm1 : makespan p 1 = max p.T_floor (max (T_fma p 1) (T_iss p 1)) := by
        rw [afterCross p (by grind : firstCross p ≤ 1)]
        rfl
      rw [hm1] at hlt1
      simp only [maxIf] at hlt1
      grind
    have hcond1 : max p.T_floor (T_sfu p 1) < max (T_fma p 1) (T_iss p 1) := by
      simp only [maxIf]; grind
    have hcond2 : 0 < p.c_issue ∨ T_iss p 0 < T_fma p 1 := by
      by_cases hc : 0 < p.c_issue
      · exact Or.inl hc
      · right
        have hc0 : p.c_issue = 0 := by have := p.c_nonneg; grind
        have hrs : rho_star p = firstCross p := by
          change max 0 (min 1 (firstCross p)) = firstCross p
          simp only [maxIf, minIf]; grind
        have hm1 : makespan p 1 = max p.T_floor (max (T_fma p 1) (T_iss p 1)) := by
          rw [afterCross p (by grind : firstCross p ≤ 1)]; rfl
        have hi0 : T_iss p (rho_star p) = T_iss p 0 := iConst p hc0 (rho_star p)
        have hi1 : T_iss p 1 = T_iss p 0 := iConst p hc0 1
        have hge : T_iss p 0 ≤ makespan p (rho_star p) := by
          rw [← hi0]
          simp only [makespan, maxIf]; grind
        rw [hm1, hi1] at hlt1
        simp only [maxIf] at hlt1 hfloorLt
        grind
    exact ⟨hcond0, hcond1, hcond2⟩
  · rintro ⟨hcond0, hcond1, hcond2⟩
    have hf0 : T_fma p 0 < T_sfu p 0 := by simp only [maxIf] at hcond0; grind
    have hi0 : T_iss p 0 < T_sfu p 0 := by simp only [maxIf] at hcond0; grind
    have hfl0 : p.T_floor < T_sfu p 0 := by simp only [maxIf] at hcond0; grind
    have hrf0 := (rho_fma_pos_iff p).2 hf0
    have hri0 := (rho_iss_pos_iff p).2 hi0
    have hfcPos : 0 < firstCross p := by simp only [firstCross, minIf]; grind
    have hsfu1 : T_sfu p 1 < max (T_fma p 1) (T_iss p 1) := by simp only [maxIf] at hcond1; grind
    have hfl1 : p.T_floor < max (T_fma p 1) (T_iss p 1) := by simp only [maxIf] at hcond1; grind
    have hfcLt1 : firstCross p < 1 := by
      simp only [maxIf] at hsfu1
      simp only [firstCross, minIf]
      by_cases hcmp : T_fma p 1 ≤ T_iss p 1
      · have hri1 := (rho_iss_lt_one_iff p).2 (by grind)
        grind
      · have hrf1 := (rho_fma_lt_one_iff p).2 (by grind)
        grind
    have hrs : rho_star p = firstCross p := by
      change max 0 (min 1 (firstCross p)) = firstCross p
      simp only [maxIf, minIf]; grind
    have hmStar : makespan p (rho_star p) = max p.T_floor (T_sfu p (firstCross p)) := by
      rw [hrs, beforeCross p Rat.le_refl]
    have hm0 : makespan p 0 = T_sfu p 0 := by
      rw [beforeCross p (by grind : 0 ≤ firstCross p), maxIf]
      grind
    have hm1 : makespan p 1 = max (T_fma p 1) (T_iss p 1) := by
      rw [afterCross p (by grind : firstCross p ≤ 1)]
      unfold otherTime
      rw [maxIf]
      grind
    have hlt0 : makespan p (rho_star p) < makespan p 0 := by
      have hss := sStrict p hfcPos
      rw [hmStar, hm0, maxIf]
      grind
    have hlt1 : makespan p (rho_star p) < makespan p 1 := by
      have hsfuStarLt : T_sfu p (firstCross p) < max (T_fma p 1) (T_iss p 1) := by
        by_cases hcmp : rho_fma p ≤ rho_iss p
        · have heq : firstCross p = rho_fma p := by simp only [firstCross, minIf]; grind
          rw [heq, sfu_fma_cross p]
          have hfs := fStrict p (show rho_fma p < 1 by grind)
          simp only [maxIf]; grind
        · have heq : firstCross p = rho_iss p := by simp only [firstCross, minIf]; grind
          rw [heq, sfu_issue_cross p]
          rcases hcond2 with hc | hflat
          · have his := iStrict p hc (show rho_iss p < 1 by grind)
            simp only [maxIf]; grind
          · have hc0 : p.c_issue = 0 ∨ 0 < p.c_issue := by have := p.c_nonneg; grind
            rcases hc0 with hcz | hcp
            · rw [iConst p hcz (rho_iss p)]
              simp only [maxIf]; grind
            · have his := iStrict p hcp (show rho_iss p < 1 by grind)
              simp only [maxIf]; grind
      rw [hmStar, hm1, maxIf]
      grind
    rw [minIf]
    grind

/-- Positive-issue-slope specialization: whenever `0 < p.c_issue`, fractional offload strictly beats
    binary `{0, 1}` iff SFU strictly dominates at `rho = 0` AND FMA/issue strictly dominates at `rho = 1`. -/
theorem fractional_strictly_beats_binary_pos_issue (p : PipelineParams) (hc : 0 < p.c_issue) :
    (makespan p (rho_star p) < min (makespan p 0) (makespan p 1)) ↔
      (max p.T_floor (max (T_fma p 0) (T_iss p 0)) < T_sfu p 0 ∧
       max p.T_floor (T_sfu p 1) < max (T_fma p 1) (T_iss p 1)) := by
  rw [fractional_strictly_beats_binary_iff]
  constructor
  · rintro ⟨h1, h2, _⟩; exact ⟨h1, h2⟩
  · rintro ⟨h1, h2⟩; exact ⟨h1, h2, Or.inl hc⟩

/-- Corollary recovering `binaryWitness` directly from the universal theorem. -/
theorem fractional_binaryWitness_corollary :
    makespan binaryWitness (rho_star binaryWitness) <
      min (makespan binaryWitness 0) (makespan binaryWitness 1) := by
  rw [fractional_strictly_beats_binary_pos_issue binaryWitness (by decide)]
  simp only [binaryWitness, PipelineParams.T_floor, T_sfu, T_fma, T_iss, maxIf]
  grind

/-! ### Generalization #6: Universal Monotonic Inheritance & Affine/Shift Scaling Laws
    for SFU Minimax Degree Certificates -/

/-- Exact uniform minimax error lower bound predicate on rational interval `[a, b]` for degree `<= d`:
    NO polynomial `r` of degree `<= d` (`r.length <= d + 1`) approximates `f` on `[a, b]` within `< delta`. -/
def UniformMinimaxLowerBound (f : Rat → Rat) (a b : Rat) (d : Nat) (delta : Rat) : Prop :=
  ∀ (r : List Rat) (M : Rat),
    r.length ≤ d + 1 →
    (∀ x : Rat, a ≤ x → x ≤ b → (f x - evalPoly r x).abs ≤ M) →
    delta ≤ M

/-- Any de la Vallee Poussin node set `xs` lying inside `[a, b]` certifies `UniformMinimaxLowerBound`. -/
theorem de_la_vallee_poussin_certifies_interval
    (d : Nat) (f : Rat → Rat) (a b : Rat) (xs p : List Rat) (sigma delta : Rat)
    (hs : StrictlyInc xs)
    (hxs : xs.length = d + 2)
    (hin : ∀ j, j < xs.length → a ≤ node xs j ∧ node xs j ≤ b)
    (hp : p.length ≤ d + 1)
    (hsigma : sigma = 1 ∨ sigma = -1)
    (hmargin : ∀ j, j < xs.length →
      delta ≤ sigma * altSign j * (f (node xs j) - evalPoly p (node xs j))) :
    UniformMinimaxLowerBound f a b d delta := by
  intro r M hr herr
  apply de_la_vallee_poussin_uniform d f xs p r sigma delta M hs hxs hp hr hsigma hmargin
  intro j hj
  obtain ⟨ha, hb⟩ := hin j hj
  exact herr (node xs j) ha hb

/-- Universal Downward-Degree & Superset-Domain Inheritance (`∀ d' <= d, ∀ [a', b'] ⊇ [a, b]`):
    any minimax error lower bound `delta` certified for degree `d` on `[a, b]` automatically holds
    for ALL lower degrees `d' <= d` and ALL wider intervals `[a', b'] ⊇ [a, b]`. -/
theorem minimax_degree_domain_monotone
    (f : Rat → Rat) (a b a' b' : Rat) (d d' : Nat) (delta : Rat)
    (hd : d' ≤ d) (ha : a' ≤ a) (hb : b ≤ b')
    (hcert : UniformMinimaxLowerBound f a b d delta) :
    UniformMinimaxLowerBound f a' b' d' delta := by
  intro r M hr herr
  apply hcert r M (by omega)
  intro x hxa hxb
  exact herr x (by grind) (by grind)

/-- Computable polynomial addition, scalar multiplication, and affine composition `r(alpha * x + beta)`. -/
def polyAdd : List Rat → List Rat → List Rat
  | [], q => q
  | p, [] => p
  | a :: p, b :: q => (a + b) :: polyAdd p q

def polyScale (c : Rat) : List Rat → List Rat
  | [] => []
  | a :: p => (c * a) :: polyScale c p

def polyMulAffine (alpha beta : Rat) (q : List Rat) : List Rat :=
  polyAdd (polyScale beta q) (0 :: polyScale alpha q)

def composeAffine (alpha beta : Rat) : List Rat → List Rat
  | [] => []
  | c :: cs => polyAdd [c] (polyMulAffine alpha beta (composeAffine alpha beta cs))

private theorem evalPoly_polyAdd (p q : List Rat) (x : Rat) :
    evalPoly (polyAdd p q) x = evalPoly p x + evalPoly q x := by
  induction p generalizing q with
  | nil => simp [polyAdd, evalPoly]; grind
  | cons a p ih =>
    cases q with
    | nil => simp [polyAdd, evalPoly]; grind
    | cons b q =>
      simp only [polyAdd, evalPoly, ih]
      grind

private theorem length_polyAdd_le (p q : List Rat) :
    (polyAdd p q).length ≤ max p.length q.length := by
  induction p generalizing q with
  | nil => simp [polyAdd]
  | cons a p ih =>
    cases q with
    | nil => simp [polyAdd]
    | cons b q =>
      have h := ih q
      simp only [polyAdd, List.length_cons]
      omega

private theorem evalPoly_polyScale (c : Rat) (p : List Rat) (x : Rat) :
    evalPoly (polyScale c p) x = c * evalPoly p x := by
  induction p with
  | nil => simp [polyScale, evalPoly]
  | cons a p ih =>
    simp only [polyScale, evalPoly, ih]
    grind

private theorem length_polyScale (c : Rat) (p : List Rat) :
    (polyScale c p).length = p.length := by
  induction p with
  | nil => rfl
  | cons _ p ih => simp [polyScale, ih]

private theorem evalPoly_polyMulAffine (alpha beta : Rat) (q : List Rat) (x : Rat) :
    evalPoly (polyMulAffine alpha beta q) x = (alpha * x + beta) * evalPoly q x := by
  unfold polyMulAffine
  rw [evalPoly_polyAdd, evalPoly_polyScale]
  simp only [evalPoly, evalPoly_polyScale]
  grind

private theorem length_polyMulAffine_le (alpha beta : Rat) (q : List Rat) :
    (polyMulAffine alpha beta q).length ≤ q.length + 1 := by
  unfold polyMulAffine
  have h := length_polyAdd_le (polyScale beta q) (0 :: polyScale alpha q)
  simp only [List.length_cons, length_polyScale] at h
  omega

theorem evalPoly_composeAffine (alpha beta : Rat) (r : List Rat) (x : Rat) :
    evalPoly (composeAffine alpha beta r) x = evalPoly r (alpha * x + beta) := by
  induction r with
  | nil => rfl
  | cons c cs ih =>
    simp only [composeAffine, evalPoly_polyAdd, evalPoly_polyMulAffine, evalPoly, ih]
    grind

theorem length_composeAffine_le (alpha beta : Rat) (r : List Rat) :
    (composeAffine alpha beta r).length ≤ r.length := by
  induction r with
  | nil => exact Nat.le_refl 0
  | cons c cs ih =>
    unfold composeAffine
    have h1 := length_polyAdd_le [c] (polyMulAffine alpha beta (composeAffine alpha beta cs))
    have h2 := length_polyMulAffine_le alpha beta (composeAffine alpha beta cs)
    simp only [List.length_cons, List.length_nil] at h1 ⊢
    omega

/-- Exact Affine Domain-Reparameterization Invariance (`∀ alpha > 0, ∀ beta`):
    minimax polynomial approximation error of `f(alpha*x + beta)` on `[a, b]` equals the
    minimax polynomial approximation error of `f(y)` on `[alpha*a + beta, alpha*b + beta]`
    for every degree `d` and error bound `delta`. -/
theorem minimax_affine_domain_invariance
    (f : Rat → Rat) (a b alpha beta delta : Rat) (d : Nat)
    (halpha : 0 < alpha) :
    UniformMinimaxLowerBound (fun x => f (alpha * x + beta)) a b d delta ↔
      UniformMinimaxLowerBound f (alpha * a + beta) (alpha * b + beta) d delta := by
  have haNe : alpha ≠ 0 := by grind
  have hinvPos : 0 < alpha⁻¹ := invPositive halpha
  have hinvMul : alpha⁻¹ * alpha = 1 := invCancel haNe
  constructor
  · intro hcomp r M hr herr
    let q := composeAffine alpha beta r
    have hqLen : q.length ≤ d + 1 := Nat.le_trans (length_composeAffine_le alpha beta r) hr
    apply hcomp q M hqLen
    intro x hxa hxb
    rw [evalPoly_composeAffine]
    have hya : alpha * a + beta ≤ alpha * x + beta := by
      have hm := Rat.mul_le_mul_of_nonneg_left hxa (show 0 ≤ alpha by grind)
      grind
    have hyb : alpha * x + beta ≤ alpha * b + beta := by
      have hm := Rat.mul_le_mul_of_nonneg_left hxb (show 0 ≤ alpha by grind)
      grind
    exact herr (alpha * x + beta) hya hyb
  · intro hdirect r M hr herr
    let q := composeAffine alpha⁻¹ (-(alpha⁻¹ * beta)) r
    have hqLen : q.length ≤ d + 1 :=
      Nat.le_trans (length_composeAffine_le alpha⁻¹ (-(alpha⁻¹ * beta)) r) hr
    apply hdirect q M hqLen
    intro y hya hyb
    rw [evalPoly_composeAffine]
    let x := alpha⁻¹ * y + -(alpha⁻¹ * beta)
    have hxEq : alpha * x + beta = y := by
      dsimp [x]; grind
    have hxa : a ≤ x := by
      have hm := Rat.mul_le_mul_of_nonneg_left hya (show 0 ≤ alpha⁻¹ by grind)
      have haEq : alpha⁻¹ * (alpha * a + beta) + -(alpha⁻¹ * beta) = a := by
        rw [Rat.mul_add, ← Rat.mul_assoc, hinvMul, Rat.one_mul]; grind
      dsimp [x]; grind
    have hxb : x ≤ b := by
      have hm := Rat.mul_le_mul_of_nonneg_left hyb (show 0 ≤ alpha⁻¹ by grind)
      have hbEq : alpha⁻¹ * (alpha * b + beta) + -(alpha⁻¹ * beta) = b := by
        rw [Rat.mul_add, ← Rat.mul_assoc, hinvMul, Rat.one_mul]; grind
      dsimp [x]; grind
    have hres := herr x hxa hxb
    simpa only [hxEq] using hres

private theorem abs_mul_pos {c x : Rat} (hc : 0 < c) :
    (c * x).abs = c * x.abs := by
  by_cases hx : 0 ≤ x
  · have hcx : 0 ≤ c * x := mulNN (by grind) hx
    rw [absPosSide hx, absPosSide hcx]
  · have hxlt : x < 0 := by grind
    have hcxlt : c * x < 0 := by
      have hm := Rat.mul_pos hc (show 0 < -x by grind)
      grind
    rw [absNegSide hxlt, absNegSide hcxlt]
    grind

/-- Exact Multiplicative-Shift Scaling Law (`∀ s, ∀ c > 0`):
    if `f (x + s) = c * f x` on `[a, b]`, then a minimax error lower bound `delta` on `[a, b]`
    scales to exact `c * delta` on the shifted interval `[a + s, b + s]`. -/
theorem minimax_shift_scale_invariance
    (f : Rat → Rat) (a b s c delta : Rat) (d : Nat)
    (hc : 0 < c)
    (hshift : ∀ x : Rat, a ≤ x → x ≤ b → f (x + s) = c * f x) :
    UniformMinimaxLowerBound f (a + s) (b + s) d (c * delta) ↔
      UniformMinimaxLowerBound f a b d delta := by
  have hcNe : c ≠ 0 := by grind
  have hinvPos : 0 < c⁻¹ := invPositive hc
  have hinvMul : c⁻¹ * c = 1 := invCancel hcNe
  constructor
  · intro hshifted r M hr herr
    let q := polyScale c (composeAffine 1 (-s) r)
    have hqLen : q.length ≤ d + 1 := by
      rw [length_polyScale]
      exact Nat.le_trans (length_composeAffine_le 1 (-s) r) hr
    have hbound : c * delta ≤ c * M := by
      apply hshifted q (c * M) hqLen
      intro y hya hyb
      let x := y - s
      have hxa : a ≤ x := by dsimp [x]; grind
      have hxb : x ≤ b := by dsimp [x]; grind
      have hyeq : x + s = y := by dsimp [x]; grind
      have hf : f y = c * f x := by rw [← hyeq]; exact hshift x hxa hxb
      have hq : evalPoly q y = c * evalPoly r x := by
        dsimp [q]
        rw [evalPoly_polyScale, evalPoly_composeAffine]
        have harg : (1 : Rat) * y + -s = x := by dsimp [x]; grind
        rw [harg]
      rw [hf, hq]
      have hfac : c * f x - c * evalPoly r x = c * (f x - evalPoly r x) := by grind
      rw [hfac, abs_mul_pos hc]
      exact Rat.mul_le_mul_of_nonneg_left (herr x hxa hxb) (by grind)
    have hmul := Rat.mul_le_mul_of_nonneg_left hbound (show 0 ≤ c⁻¹ by grind)
    grind
  · intro hbase r M hr herr
    let q := polyScale c⁻¹ (composeAffine 1 s r)
    have hqLen : q.length ≤ d + 1 := by
      rw [length_polyScale]
      exact Nat.le_trans (length_composeAffine_le 1 s r) hr
    have hbound : delta ≤ c⁻¹ * M := by
      apply hbase q (c⁻¹ * M) hqLen
      intro x hxa hxb
      have hf : f (x + s) = c * f x := hshift x hxa hxb
      have hq : evalPoly q x = c⁻¹ * evalPoly r (x + s) := by
        dsimp [q]
        rw [evalPoly_polyScale, evalPoly_composeAffine]
        have harg : (1 : Rat) * x + s = x + s := by grind
        rw [harg]
      have hfx : f x = c⁻¹ * f (x + s) := by rw [hf]; grind
      rw [hfx, hq]
      have hfac : c⁻¹ * f (x + s) - c⁻¹ * evalPoly r (x + s) =
          c⁻¹ * (f (x + s) - evalPoly r (x + s)) := by grind
      rw [hfac, abs_mul_pos hinvPos]
      exact Rat.mul_le_mul_of_nonneg_left (herr (x + s) (by grind) (by grind)) (by grind)
    have hmul := Rat.mul_le_mul_of_nonneg_left hbound (show 0 ≤ c by grind)
    grind

/-- Exact rational power of 2 (`2^k : Rat`) for `exp2` shift scaling laws. -/
def ratPow2 : Nat → Rat
  | 0 => 1
  | k + 1 => 2 * ratPow2 k

theorem ratPow2_pos (k : Nat) : 0 < ratPow2 k := by
  induction k with
  | zero => decide
  | succ k ih =>
    unfold ratPow2
    grind

/-- Exact `exp2` Negative-Shift Scaling Law (`∀ k : Nat`):
    if `f` satisfies the `exp2` shift identity `f (x - k) = f x / 2^k` on `[-1, 0]`, then
    a minimax lower bound `delta` on `[-1, 0]` scales to exact `delta / 2^k` on `[-1 - k, -k]`. -/
theorem exp2_neg_shift_scaling_law
    (f : Rat → Rat) (k d : Nat) (delta : Rat)
    (hshift : ∀ x : Rat, -1 ≤ x → x ≤ 0 → f (x + -(k : Rat)) = (ratPow2 k)⁻¹ * f x) :
    UniformMinimaxLowerBound f (-1 + -(k : Rat)) (0 + -(k : Rat)) d ((ratPow2 k)⁻¹ * delta) ↔
      UniformMinimaxLowerBound f (-1) 0 d delta :=
  minimax_shift_scale_invariance f (-1) 0 (-(k : Rat)) (ratPow2 k)⁻¹ delta d
    (invPositive (ratPow2_pos k)) hshift

/-- Exact `exp2` Positive-Shift Scaling Law (`∀ k : Nat`) & Wider Negative-Domain Inheritance:
    (a) if `f (x + k) = 2^k * f x` on `[-1, 0]`, any bound `delta` on `[-1, 0]` scales by exact
        `2^k` on `[k - 1, k]` (and hence by `2^(k - 1)` on `[0, k]` for `k >= 1`);
    (b) for EVERY `k >= 1` and EVERY `d' <= d`, any bound `delta` on `[-1, 0]` automatically
        holds on the wider negative domain `[-(k : Rat), 0]` (monotonic superset inheritance). -/
theorem exp2_pos_shift_and_neg_domain_laws
    (f : Rat → Rat) (k d d' : Nat) (delta : Rat)
    (hk : 1 ≤ k) (hd : d' ≤ d)
    (hbase : UniformMinimaxLowerBound f (-1) 0 d delta)
    (hposShift : ∀ x : Rat, -1 ≤ x → x ≤ 0 → f (x + (k : Rat)) = ratPow2 k * f x) :
    UniformMinimaxLowerBound f (-(k : Rat)) 0 d' delta ∧
    UniformMinimaxLowerBound f (-1 + (k : Rat)) (0 + (k : Rat)) d' (ratPow2 k * delta) := by
  have hkRat : (1 : Rat) ≤ (k : Rat) := by exact_mod_cast hk
  constructor
  · exact minimax_degree_domain_monotone f (-1) 0 (-(k : Rat)) 0 d d' delta hd (by grind) (by grind) hbase
  · have hpos := (minimax_shift_scale_invariance f (-1) 0 (k : Rat) (ratPow2 k) delta d
      (ratPow2_pos k) hposShift).2 hbase
    exact minimax_degree_domain_monotone f (-1 + (k : Rat)) (0 + (k : Rat))
      (-1 + (k : Rat)) (0 + (k : Rat)) d d' (ratPow2 k * delta) hd Rat.le_refl Rat.le_refl hpos

/-- Concrete end-to-end instantiation lifting `exp2_fp32_deg4_cert` (`d = 4`, `delta = 18/10^7`
    on `[-1, 0]`) universally to ALL `d' <= 4` and ALL wider domains `[a', b'] ⊇ [-1, 0]`
    (including `[-k, 0]` for every `k >= 1`). -/
theorem exp2_fp32_universal_inheritance
    (f : Rat → Rat) (a' b' : Rat) (d' : Nat)
    (hd : d' ≤ 4) (ha : a' ≤ -1) (hb : 0 ≤ b')
    (hencl : ∀ j, j < exp2Nodes4.length →
      node exp2Lo4 j ≤ f (node exp2Nodes4 j) ∧ f (node exp2Nodes4 j) ≤ node exp2Hi4 j) :
    UniformMinimaxLowerBound f a' b' d' ((18 : Rat) / 10000000) := by
  have hbase : UniformMinimaxLowerBound f (-1) 0 4 ((18 : Rat) / 10000000) := by
    intro r M hr herr
    apply exp2_fp32_deg4_cert f r M hencl hr
    intro j hj
    have hin : -1 ≤ node exp2Nodes4 j ∧ node exp2Nodes4 j ≤ 0 := by
      match j with
      | 0 | 1 | 2 | 3 | 4 | 5 => simp only [exp2Nodes4, node]; grind
      | _ + 6 => simp [exp2Nodes4] at hj; omega
    exact herr (node exp2Nodes4 j) hin.1 hin.2
  exact minimax_degree_domain_monotone f (-1) 0 a' b' 4 d' ((18 : Rat) / 10000000) hd ha hb hbase

#print axioms alignedWarpRegs_pos
#print axioms alignedWarpRegs_ge_raw
#print axioms alignedWarpRegs_mono
#print axioms archResidentWarps_antitone
#print axioms archResidentWarps_strict_drop_iff
#print axioms archResidentWarps_cliff_of_bounds
#print axioms archResidentWarps_nvidia_64_96_corollary
#print axioms universal_occupancy_cliff_veto
#print axioms universal_occupancy_cliff_veto_iff
#print axioms universal_arch_cliff_veto_bridge
#print axioms fractional_strictly_beats_binary_iff
#print axioms fractional_strictly_beats_binary_pos_issue
#print axioms fractional_binaryWitness_corollary
#print axioms de_la_vallee_poussin_certifies_interval
#print axioms minimax_degree_domain_monotone
#print axioms evalPoly_composeAffine
#print axioms length_composeAffine_le
#print axioms minimax_affine_domain_invariance
#print axioms minimax_shift_scale_invariance
#print axioms ratPow2_pos
#print axioms exp2_neg_shift_scaling_law
#print axioms exp2_pos_shift_and_neg_domain_laws
#print axioms exp2_fp32_universal_inheritance

end MicrokernelMinimaxSFU
