import Std

set_option autoImplicit false
set_option maxHeartbeats 4000000
set_option maxRecDepth 8192

namespace PerfRuler.StochasticQueuing

/-!
StochasticQueuingBounds.lean

Formal stochastic queuing, deterministic network calculus, and traffic-adjusted
serving-economics bounds (Pillar 3). Builds strictly beyond steady-state KV
bounds (`ServingDecodeKVCacheBounds.lean`) into:
1. Lindley backlog dynamics, queue instability (`ρ > 1`), and Little's Law
   KV-slot capacity ceiling (`λ ≤ B_max / E[R]`).
2. Deterministic Network Calculus (`(σ, ρ)` arrival envelope, `(R, T)`
   latency-rate service curve, exact backlog & delay bounds, tightness witness,
   Prefill -> Decode two-stage min-plus service-curve concatenation, and
   "Pay Bursts Only Once").
3. Pollaczek–Khinchine (M/G/1) & Kingman (G/G/1) wait-time formula,
   second-moment equivalence, strict monotonicity in `(ρ, C_a^2, C_s^2)`,
   deterministic collapse (`D/D/1 = 0`), strict ordering
   `D/D/1 < M/D/1 < M/M/1 < bursty G/G/1`, and closed-form SLO utilization cap.
4. Traffic-adjusted realized `$/1M tok` cost penalty (`1 / utilization`) and
   exact multi-replica / cluster crossover conditions with a `Llama-3-70B FP8`
   H100 analytical witness.

Uses `import Std` only (zero Mathlib, zero `sorry`, zero custom axioms).
-/

/-! ## Arithmetic helpers over `Rat` -/

private theorem mulLE {a b d : Rat} (h : a ≤ b) (hd : 0 ≤ d) :
    a * d ≤ b * d := by
  apply Rat.mul_le_mul_of_nonneg_right <;> assumption

private theorem mulLT {a b d : Rat} (h : a < b) (hd : 0 < d) :
    a * d < b * d := by
  first
  | exact Rat.mul_lt_mul_of_pos_right h hd
  | have hp : 0 < (b - a) * d := by
      apply Rat.mul_pos <;> grind
    grind

private theorem prodPos {a b : Rat} (ha : 0 < a) (hb : 0 < b) :
    0 < a * b := by
  have h := mulLT ha hb
  grind

private theorem prodNN {a b : Rat} (ha : 0 ≤ a) (hb : 0 ≤ b) :
    0 ≤ a * b := by
  have h := mulLE ha hb
  grind

private theorem scaleLE (a b : Rat) {d : Rat} (hd : 0 < d) :
    a * d ≤ b * d ↔ a ≤ b := by
  constructor
  · intro h
    by_cases e : a ≤ b
    · exact e
    · have bad := mulLT (show b < a by grind) hd
      grind
  · intro h
    exact mulLE h (by grind)

private theorem scaleLT (a b : Rat) {d : Rat} (hd : 0 < d) :
    a * d < b * d ↔ a < b := by
  constructor
  · intro h
    by_cases e : a < b
    · exact e
    · have bad := mulLE (show b ≤ a by grind) (show 0 ≤ d by grind)
      grind
  · intro h
    exact mulLT h hd

private theorem scaleEq (a b : Rat) {d : Rat} (hd : 0 < d) (h : a * d = b * d) :
    a = b := by
  have h1 : a ≤ b := (scaleLE a b hd).1 (by rw [h]; exact Rat.le_refl)
  have h2 : b ≤ a := (scaleLE b a hd).1 (by rw [h]; exact Rat.le_refl)
  grind

private theorem cancelDiv (a : Rat) {d : Rat} (hd : 0 < d) :
    (a / d) * d = a := by
  have hi : d⁻¹ * d = 1 := by
    apply Rat.inv_mul_cancel <;> grind
  rw [Rat.div_def, Rat.mul_assoc, hi]
  grind

private theorem mulCancelDiv (a : Rat) {d : Rat} (hd : 0 < d) :
    d * (a / d) = a := by
  rw [Rat.mul_comm, cancelDiv a hd]

private theorem divLE (a b : Rat) {d : Rat} (hd : 0 < d) :
    a / d ≤ b ↔ a ≤ b * d := by
  have h := scaleLE (a / d) b hd
  rw [cancelDiv a hd] at h
  exact h.symm

private theorem divLT (a b : Rat) {d : Rat} (hd : 0 < d) :
    a / d < b ↔ a < b * d := by
  have h := scaleLT (a / d) b hd
  rw [cancelDiv a hd] at h
  exact h.symm

private theorem leDiv (a b : Rat) {d : Rat} (hd : 0 < d) :
    a ≤ b / d ↔ a * d ≤ b := by
  have h := scaleLE a (b / d) hd
  rw [cancelDiv b hd] at h
  exact h.symm

private theorem ltDiv (a b : Rat) {d : Rat} (hd : 0 < d) :
    a < b / d ↔ a * d < b := by
  have h := scaleLT a (b / d) hd
  rw [cancelDiv b hd] at h
  exact h.symm

private theorem crossLE (a b : Rat) {d e : Rat} (hd : 0 < d) (he : 0 < e) :
    a / d ≤ b / e ↔ a * e ≤ b * d := by
  have h := scaleLE (a / d) (b / e) (prodPos hd he)
  have l : (a / d) * (d * e) = a * e := by
    rw [← Rat.mul_assoc, cancelDiv a hd]
  have r : (b / e) * (d * e) = b * d := by
    rw [Rat.mul_comm d e, ← Rat.mul_assoc, cancelDiv b he]
  rw [l, r] at h
  exact h.symm

private theorem crossLT (a b : Rat) {d e : Rat} (hd : 0 < d) (he : 0 < e) :
    a / d < b / e ↔ a * e < b * d := by
  have h := scaleLT (a / d) (b / e) (prodPos hd he)
  have l : (a / d) * (d * e) = a * e := by
    rw [← Rat.mul_assoc, cancelDiv a hd]
  have r : (b / e) * (d * e) = b * d := by
    rw [Rat.mul_comm d e, ← Rat.mul_assoc, cancelDiv b he]
  rw [l, r] at h
  exact h.symm

private theorem divPos {a d : Rat} (ha : 0 < a) (hd : 0 < d) : 0 < a / d := by
  apply (ltDiv 0 a hd).2
  grind

private theorem divNN {a d : Rat} (ha : 0 ≤ a) (hd : 0 < d) : 0 ≤ a / d := by
  apply (leDiv 0 a hd).2
  grind

private theorem divDivEq (a b c : Rat) {hb : 0 < b} {hc : 0 < c} :
    a / (b / c) = (a * c) / b := by
  have hbc : 0 < b / c := divPos hb hc
  have h1 : (a / (b / c)) * b = a * c := by
    have hmul : (a / (b / c)) * (b / c) = a := cancelDiv a hbc
    have hstep : ((a / (b / c)) * (b / c)) * c = a * c := by rw [hmul]
    rw [Rat.mul_assoc, cancelDiv b hc] at hstep
    exact hstep
  have h2 : ((a * c) / b) * b = a * c := cancelDiv (a * c) hb
  have h3 : (a / (b / c)) * b = ((a * c) / b) * b := by rw [h1, h2]
  have hle1 : a / (b / c) ≤ (a * c) / b := (scaleLE _ _ hb).1 (by grind)
  have hle2 : (a * c) / b ≤ a / (b / c) := (scaleLE _ _ hb).1 (by grind)
  grind

private theorem minCases (a b : Rat) :
    (min a b = a ∧ a ≤ b) ∨ (min a b = b ∧ b ≤ a) := by
  change ((if a ≤ b then a else b) = a ∧ a ≤ b) ∨
         ((if a ≤ b then a else b) = b ∧ b ≤ a)
  split <;> grind

private theorem maxCases (a b : Rat) :
    (max a b = b ∧ a ≤ b) ∨ (max a b = a ∧ b ≤ a) := by
  change ((if a ≤ b then b else a) = b ∧ a ≤ b) ∨
         ((if a ≤ b then b else a) = a ∧ b ≤ a)
  split <;> grind

private theorem intoMin {x a b : Rat} (ha : x ≤ a) (hb : x ≤ b) :
    x ≤ min a b := by
  have h := minCases a b
  grind

private theorem castSucc (n : Nat) : ((n + 1 : Nat) : Rat) = (n : Rat) + 1 := by
  grind

private theorem castMono {i j : Nat} (h : i ≤ j) : (i : Rat) ≤ (j : Rat) := by
  induction j with
  | zero =>
    have e : i = 0 := by omega
    subst e
    exact Rat.le_refl
  | succ j ih =>
    by_cases e : i = j + 1
    · subst e
      exact Rat.le_refl
    · have h1 := ih (by omega)
      rw [castSucc]
      grind

private theorem intCastLe {a b : Int} (h : a ≤ b) : (a : Rat) ≤ (b : Rat) := by
  have hsub : 0 ≤ b - a := by omega
  let d : Nat := (b - a).toNat
  have hd : (d : Int) = b - a := Int.toNat_of_nonneg hsub
  have hrat : (b : Rat) - (a : Rat) = (d : Rat) := by
    have h1 : b = a + (d : Int) := by omega
    have h2 : (b : Rat) = (a : Rat) + (d : Rat) := by
      rw [h1]
      grind
    grind
  have hdnn : (0 : Rat) ≤ (d : Rat) := castMono (Nat.zero_le d)
  grind

private theorem exists_nat_gt_rat (x : Rat) : ∃ n : Nat, x < (n : Rat) := by
  have hceil : x ≤ (x.ceil : Rat) := Rat.le_ceil
  let m : Nat := x.ceil.natAbs
  have hleInt : x.ceil ≤ (m : Int) := by omega
  have hleRat : (x.ceil : Rat) ≤ ((m : Int) : Rat) := intCastLe hleInt
  have hcast : ((m : Int) : Rat) = (m : Rat) := by grind
  refine ⟨m + 1, ?_⟩
  rw [castSucc]
  grind

/-! ## 1. Stability, Lindley Backlog Growth & Little's Law KV-Capacity Ceiling -/

/-- Discrete-time Lindley backlog recursion with arrival work `arr` and service capacity `srv` per step. -/
def lindleyBacklog (q0 arr srv : Rat) : Nat → Rat
  | 0 => q0
  | t + 1 => max 0 (lindleyBacklog q0 arr srv t + arr - srv)

theorem lindley_nonneg {q0 arr srv : Rat} (hq : 0 ≤ q0) :
    ∀ t : Nat, 0 ≤ lindleyBacklog q0 arr srv t := by
  intro t
  induction t with
  | zero => exact hq
  | succ t _ =>
    dsimp [lindleyBacklog]
    have h := maxCases 0 (lindleyBacklog q0 arr srv t + arr - srv)
    grind

theorem lindley_lower_bound (q0 arr srv : Rat) :
    ∀ t : Nat, q0 + (t : Rat) * (arr - srv) ≤ lindleyBacklog q0 arr srv t := by
  intro t
  induction t with
  | zero =>
    dsimp [lindleyBacklog]
    change q0 + (0 : Rat) * (arr - srv) ≤ q0
    grind
  | succ t ih =>
    dsimp [lindleyBacklog]
    rw [castSucc]
    have hmax := maxCases 0 (lindleyBacklog q0 arr srv t + arr - srv)
    grind

/-- Queue instability theorem: when utilization `ρ = lam * es > 1`, the Lindley backlog
exceeds every finite bound `M` in finite time. -/
theorem queue_instability_unbounded_backlog
    {q0 lam es : Rat} (hes : 0 < es) (hUnstable : 1 < lam * es) :
    ∀ M : Rat, ∃ t : Nat, M < lindleyBacklog q0 lam (1 / es) t := by
  intro M
  have hdrift : 0 < lam - 1 / es := by
    have hlt : 1 / es < lam := (divLT 1 lam hes).2 (by grind)
    grind
  obtain ⟨t, ht⟩ := exists_nat_gt_rat ((M - q0) / (lam - 1 / es))
  refine ⟨t, ?_⟩
  have hmul : M - q0 < (t : Rat) * (lam - 1 / es) := (divLT (M - q0) (t : Rat) hdrift).1 ht
  have hlb := lindley_lower_bound q0 lam (1 / es) t
  grind

/-- Bounded Lindley backlog implies utilization cannot exceed 1 (`ρ = lam * es ≤ 1`). -/
theorem queue_bounded_backlog_implies_rho_le_one
    {q0 lam es M : Rat} (hes : 0 < es)
    (hBound : ∀ t : Nat, lindleyBacklog q0 lam (1 / es) t ≤ M) :
    lam * es ≤ 1 := by
  by_cases hgt : 1 < lam * es
  · exfalso
    obtain ⟨t, ht⟩ := queue_instability_unbounded_backlog (q0 := q0) hes hgt M
    have hbt := hBound t
    grind
  · grind

/-- Draining a strictly positive initial backlog to zero requires strict stability (`ρ = lam * es < 1`). -/
theorem queue_draining_implies_strict_stability
    {q0 lam es : Rat} (hq : 0 < q0) (hes : 0 < es)
    {t : Nat} (hDrain : lindleyBacklog q0 lam (1 / es) t = 0) :
    lam * es < 1 := by
  have hlb := lindley_lower_bound q0 lam (1 / es) t
  rw [hDrain] at hlb
  by_cases h : lam * es < 1
  · exact h
  · exfalso
    have hge : 1 / es ≤ lam := (divLE 1 lam hes).2 (by grind)
    have hnn : 0 ≤ (t : Rat) * (lam - 1 / es) := prodNN (castMono (Nat.zero_le t)) (by grind)
    grind

/-- Little's Law KV-slot capacity ceiling: `E[B] = λ * E[R] ≤ B_max ↔ λ ≤ B_max / E[R]`. -/
theorem littles_law_kv_capacity_ceiling
    {lam bMax eR : Rat} (heR : 0 < eR) :
    lam * eR ≤ bMax ↔ lam ≤ bMax / eR := by
  exact (leDiv lam bMax heR).symm

/-- Strict Little's Law KV-slot admission margin: `λ * E[R] < B_max ↔ λ < B_max / E[R]`. -/
theorem littles_law_strict_kv_ceiling
    {lam bMax eR : Rat} (heR : 0 < eR) :
    lam * eR < bMax ↔ lam < bMax / eR := by
  exact (ltDiv lam bMax heR).symm

/-- Coupled sustainable arrival rate ceiling combining KV-slot Little's Law and compute stability (`ρ < 1`). -/
theorem joint_stability_and_kv_ceiling
    {lam bMax eR es : Rat} (heR : 0 < eR) (hes : 0 < es)
    (hKV : lam * eR ≤ bMax) (hRho : lam * es < 1) :
    lam ≤ min (bMax / eR) (1 / es) ∧ lam < 1 / es := by
  have h1 : lam ≤ bMax / eR := (littles_law_kv_capacity_ceiling heR).1 hKV
  have h2 : lam < 1 / es := (ltDiv lam 1 hes).2 hRho
  exact ⟨intoMin h1 (by grind), h2⟩

/-- Any positive queueing wait `wQ > 0` strictly shrinks the KV-slot sustainable arrival rate ceiling. -/
theorem littles_law_wait_shrinks_kv_ceiling
    {bMax wQ eSrv : Rat} (hb : 0 < bMax) (hw : 0 < wQ) (hs : 0 < eSrv) :
    bMax / (wQ + eSrv) < bMax / eSrv := by
  apply (crossLT bMax bMax (by grind) hs).2
  have hm := mulLT (show eSrv < wQ + eSrv by grind) hb
  grind

/-! ## 2. Deterministic Network Calculus: `(σ, ρ)` Envelope, `(R, T)` Service Curve & PD Concatenation -/

/-- Cumulative arrival function `A` is monotone and constrained by affine leaky-bucket envelope `(σ, ρ)`. -/
structure ArrivalCurve (A : Rat → Rat) (σ ρ : Rat) : Prop where
  mono : ∀ s t : Rat, 0 ≤ s → s ≤ t → A s ≤ A t
  envelope : ∀ s t : Rat, 0 ≤ s → s ≤ t → A t - A s ≤ σ + ρ * (t - s)

/-- Cumulative departure function `D` satisfies causality (`D ≤ A`) and min-plus service curve `β`. -/
structure ServiceCurve (A D : Rat → Rat) (β : Rat → Rat) : Prop where
  causal : ∀ t : Rat, 0 ≤ t → D t ≤ A t
  lower : ∀ t : Rat, 0 ≤ t → ∃ s : Rat, 0 ≤ s ∧ s ≤ t ∧ A s + β (t - s) ≤ D t

/-- Latency-rate service curve `β_{R, T}(u) = max(0, R * (u - T))`. -/
def latencyRate (R T u : Rat) : Rat :=
  max 0 (R * (u - T))

/-- Worst-case Network Calculus backlog bound `B* = σ + ρ * T`. -/
def ncBacklogBound (σ ρ T : Rat) : Rat :=
  σ + ρ * T

/-- Worst-case Network Calculus delay bound `D* = T + σ / R`. -/
def ncDelayBound (σ R T : Rat) : Rat :=
  T + σ / R

theorem latencyRate_nonneg (R T u : Rat) : 0 ≤ latencyRate R T u := by
  dsimp [latencyRate]
  have h := maxCases 0 (R * (u - T))
  grind

theorem latencyRate_mono {R T u1 u2 : Rat} (hR : 0 < R) (hu : u1 ≤ u2) :
    latencyRate R T u1 ≤ latencyRate R T u2 := by
  dsimp [latencyRate]
  have hm : R * (u1 - T) ≤ R * (u2 - T) := by
    have h := mulLE (show u1 - T ≤ u2 - T by grind) (show 0 ≤ R by grind)
    grind
  have h1 := maxCases 0 (R * (u1 - T))
  have h2 := maxCases 0 (R * (u2 - T))
  grind

/-- Exact Network Calculus worst-case backlog bound: `A(t) - D(t) ≤ σ + ρ * T` when `ρ ≤ R`. -/
theorem nc_worst_case_backlog_bound
    {A D : Rat → Rat} {σ ρ R T : Rat}
    (hArr : ArrivalCurve A σ ρ)
    (hSrv : ServiceCurve A D (latencyRate R T))
    (hRhoNN : 0 ≤ ρ) (hRhoLeR : ρ ≤ R) :
    ∀ t : Rat, 0 ≤ t → A t - D t ≤ ncBacklogBound σ ρ T := by
  intro t ht
  obtain ⟨s, hs0, hst, hD⟩ := hSrv.lower t ht
  have hEnv := hArr.envelope s t hs0 hst
  dsimp [ncBacklogBound, latencyRate] at *
  by_cases hcase : t - s ≤ T
  · have hmax : 0 ≤ max 0 (R * (t - s - T)) := latencyRate_nonneg R T (t - s)
    have hmul : ρ * (t - s) ≤ ρ * T := by
      have hm := mulLE hcase hRhoNN
      grind
    grind
  · have hge : T ≤ t - s := by grind
    have hprod : 0 ≤ (R - ρ) * (t - s - T) := prodNN (by grind) (by grind)
    have hmax := maxCases 0 (R * (t - s - T))
    grind

/-- Exact Network Calculus worst-case virtual delay bound: `A(t) ≤ D(t + T + σ / R)` when `ρ ≤ R`. -/
theorem nc_worst_case_delay_bound
    {A D : Rat → Rat} {σ ρ R T : Rat}
    (hArr : ArrivalCurve A σ ρ)
    (hSrv : ServiceCurve A D (latencyRate R T))
    (hSigNN : 0 ≤ σ) (hRPos : 0 < R) (hTNN : 0 ≤ T) (hRhoLeR : ρ ≤ R) :
    ∀ t : Rat, 0 ≤ t → A t ≤ D (t + ncDelayBound σ R T) := by
  intro t ht
  have hSigDivNN : 0 ≤ σ / R := divNN hSigNN hRPos
  have ht' : 0 ≤ t + ncDelayBound σ R T := by
    dsimp [ncDelayBound]
    grind
  obtain ⟨s, hs0, hst', hD⟩ := hSrv.lower (t + ncDelayBound σ R T) ht'
  by_cases hts : t ≤ s
  · have hAm := hArr.mono t s ht hts
    have hLR := latencyRate_nonneg R T (t + ncDelayBound σ R T - s)
    grind
  · have hst : s ≤ t := by grind
    have hEnv := hArr.envelope s t hs0 hst
    have hDiffPos : 0 ≤ t - s := by grind
    have hRate : ρ * (t - s) ≤ R * (t - s) := mulLE hRhoLeR hDiffPos
    have hArg : t + ncDelayBound σ R T - s - T = (t - s) + σ / R := by
      dsimp [ncDelayBound]
      grind
    have hLin : R * (t + ncDelayBound σ R T - s - T) = R * (t - s) + σ := by
      rw [hArg, Rat.mul_add, mulCancelDiv σ hRPos]
    have hMaxGe : R * (t + ncDelayBound σ R T - s - T) ≤
        latencyRate R T (t + ncDelayBound σ R T - s) := by
      dsimp [latencyRate]
      have h := maxCases 0 (R * (t + ncDelayBound σ R T - s - T))
      grind
    grind

/-- Tightness witness: greedy arrival `A(t) = σ + ρ t` (`t > 0`) and exact latency-rate server
attain `A(T) - D(T) = σ + ρ * T` and `D(T + σ / R) = σ` with zero slack. -/
def greedyArrival (σ ρ t : Rat) : Rat :=
  if t ≤ 0 then 0 else σ + ρ * t

/-- Exact causal latency-rate server output `D(t) = min(A(t), β_{R, T}(t))`. -/
def greedyServer (σ ρ R T t : Rat) : Rat :=
  min (greedyArrival σ ρ t) (latencyRate R T t)

theorem nc_backlog_and_delay_tight_witness
    {σ ρ R T : Rat} (hSig : 0 < σ) (hRho : 0 ≤ ρ) (hT : 0 < T) (hR : 0 < R) :
    ArrivalCurve (greedyArrival σ ρ) σ ρ ∧
    ServiceCurve (greedyArrival σ ρ) (greedyServer σ ρ R T) (latencyRate R T) ∧
    greedyArrival σ ρ T - greedyServer σ ρ R T T = ncBacklogBound σ ρ T ∧
    greedyServer σ ρ R T (ncDelayBound σ R T) = σ := by
  refine ⟨?_, ?_, ?_, ?_⟩
  · constructor
    · intro s t hs hst
      dsimp [greedyArrival]
      split
      · split
        · exact Rat.le_refl
        · have hrt : 0 ≤ ρ * t := prodNN hRho (by grind)
          grind
      · split
        · grind
        · have hm := mulLE hst hRho
          grind
    · intro s t hs hst
      dsimp [greedyArrival]
      by_cases hs0 : s ≤ 0
      · by_cases ht0 : t ≤ 0
        · simp [hs0, ht0]
          have hrt : 0 ≤ ρ * (t - s) := prodNN hRho (by grind)
          grind
        · simp [hs0, ht0]
          have hseq : s = 0 := by grind
          subst hseq
          grind
      · have htn0 : ¬ t ≤ 0 := by grind
        simp [hs0, htn0]
        have hdist : ρ * t - ρ * s = ρ * (t - s) := by grind
        grind
  · constructor
    · intro t _
      dsimp [greedyServer]
      have hmin := minCases (greedyArrival σ ρ t) (latencyRate R T t)
      grind
    · intro t ht
      dsimp [greedyServer]
      have hmin := minCases (greedyArrival σ ρ t) (latencyRate R T t)
      rcases hmin with ⟨hEq, _⟩ | ⟨hEq, _⟩
      · refine ⟨t, ht, Rat.le_refl, ?_⟩
        rw [hEq]
        dsimp [latencyRate]
        have hneg : R * (t - t - T) ≤ 0 := by
          have hm := mulLE (show t - t - T ≤ 0 by grind) (show 0 ≤ R by grind)
          grind
        have hm := maxCases 0 (R * (t - t - T))
        grind
      · refine ⟨0, Rat.le_refl, ht, ?_⟩
        rw [hEq]
        dsimp [greedyArrival]
        grind
  · dsimp [greedyServer, greedyArrival, latencyRate, ncBacklogBound]
    split
    · grind
    · have hzero : R * (T - T) = 0 := by grind
      rw [hzero]
      have hm1 := maxCases (0 : Rat) 0
      have hrt : 0 ≤ ρ * T := prodNN hRho (by grind)
      have hmin := minCases (σ + ρ * T) (max (0 : Rat) 0)
      grind
  · dsimp [greedyServer, greedyArrival, latencyRate, ncDelayBound]
    have hSigDivPos : 0 < σ / R := divPos hSig hR
    split
    · grind
    · have hsub : T + σ / R - T = σ / R := by grind
      rw [hsub, mulCancelDiv σ hR]
      have hm := maxCases 0 σ
      have hrt : 0 ≤ ρ * (T + σ / R) := prodNN hRho (by grind)
      have hmin := minCases (σ + ρ * (T + σ / R)) (max 0 σ)
      grind

/-- Network Calculus delay bound `T + σ / R` is strictly increasing in `σ` and `T`, and strictly decreasing in `R`. -/
theorem nc_delay_bound_monotonicity
    {σ1 σ2 R1 R2 T1 T2 : Rat}
    (hSigPos : 0 < σ1) (hSig : σ1 ≤ σ2) (hR1 : 0 < R1) (hR2 : 0 < R2) (hR : R2 ≤ R1) (hT : T1 ≤ T2) :
    ncDelayBound σ1 R1 T1 ≤ ncDelayBound σ2 R2 T2 ∧
    (σ1 < σ2 → ncDelayBound σ1 R1 T1 < ncDelayBound σ2 R1 T1) ∧
    (R2 < R1 → ncDelayBound σ1 R1 T1 < ncDelayBound σ1 R2 T1) := by
  dsimp [ncDelayBound]
  refine ⟨?_, ?_, ?_⟩
  · have hdiv : σ1 / R1 ≤ σ2 / R2 := by
      apply (crossLE σ1 σ2 hR1 hR2).2
      have h1 : σ1 * R2 ≤ σ1 * R1 := by
        have hm := mulLE hR (show 0 ≤ σ1 by grind)
        grind
      have h2 : σ1 * R1 ≤ σ2 * R1 := mulLE hSig (show 0 ≤ R1 by grind)
      grind
    grind
  · intro hlt
    have hdiv : σ1 / R1 < σ2 / R1 := by
      apply (crossLT σ1 σ2 hR1 hR1).2
      exact mulLT hlt hR1
    grind
  · intro hlt
    have hdiv : σ1 / R1 < σ1 / R2 := by
      apply (crossLT σ1 σ1 hR1 hR2).2
      have hm := mulLT hlt hSigPos
      grind
    grind

/-- Min-plus convolution lower bound for two latency-rate service curves:
`β_{min(R1, R2), T1 + T2}(u) ≤ β_{R1, T1}(v) + β_{R2, T2}(u - v)` for all `0 ≤ v ≤ u`. -/
theorem latencyRate_minplus_conv_lower
    {R1 R2 T1 T2 u v : Rat} (hR1 : 0 < R1) (hR2 : 0 < R2) :
    latencyRate (min R1 R2) (T1 + T2) u ≤
      latencyRate R1 T1 v + latencyRate R2 T2 (u - v) := by
  have hnn1 : 0 ≤ latencyRate R1 T1 v := latencyRate_nonneg R1 T1 v
  have hnn2 : 0 ≤ latencyRate R2 T2 (u - v) := latencyRate_nonneg R2 T2 (u - v)
  dsimp [latencyRate] at *
  have hmin := minCases R1 R2
  have hRminPos : 0 < min R1 R2 := by grind
  have hRminLe1 : min R1 R2 ≤ R1 := by grind
  have hRminLe2 : min R1 R2 ≤ R2 := by grind
  have hmaxOut := maxCases 0 (min R1 R2 * (u - (T1 + T2)))
  rcases hmaxOut with ⟨heq, _⟩ | ⟨heq, _⟩
  · rw [heq]
    have hmax1 := maxCases 0 (R1 * (v - T1))
    have hmax2 := maxCases 0 (R2 * (u - v - T2))
    by_cases hv : v ≤ T1
    · by_cases hw : u - v ≤ T2
      · have hle0 : u - (T1 + T2) ≤ 0 := by grind
        have hnp : min R1 R2 * (u - (T1 + T2)) ≤ 0 := by
          have hm := mulLE hle0 (show 0 ≤ min R1 R2 by grind)
          grind
        grind
      · have hwPos : 0 ≤ u - v - T2 := by grind
        have h1 : min R1 R2 * (u - (T1 + T2)) ≤ min R1 R2 * (u - v - T2) := by
          have hm := mulLE (show u - (T1 + T2) ≤ u - v - T2 by grind) (show 0 ≤ min R1 R2 by grind)
          grind
        have h2 : min R1 R2 * (u - v - T2) ≤ R2 * (u - v - T2) := mulLE hRminLe2 hwPos
        grind
    · have hvPos : 0 ≤ v - T1 := by grind
      by_cases hw : u - v ≤ T2
      · have h1 : min R1 R2 * (u - (T1 + T2)) ≤ min R1 R2 * (v - T1) := by
          have hm := mulLE (show u - (T1 + T2) ≤ v - T1 by grind) (show 0 ≤ min R1 R2 by grind)
          grind
        have h2 : min R1 R2 * (v - T1) ≤ R1 * (v - T1) := mulLE hRminLe1 hvPos
        grind
      · have hwPos : 0 ≤ u - v - T2 := by grind
        have h1 : min R1 R2 * (v - T1) ≤ R1 * (v - T1) := mulLE hRminLe1 hvPos
        have h2 : min R1 R2 * (u - v - T2) ≤ R2 * (u - v - T2) := mulLE hRminLe2 hwPos
        have hsum : min R1 R2 * (u - (T1 + T2)) =
            min R1 R2 * (v - T1) + min R1 R2 * (u - v - T2) := by grind
        grind
  · rw [heq]
    grind

/-- Exact attainment of the min-plus convolution `(R1, T1) ⊗ (R2, T2) = (min(R1, R2), T1 + T2)`. -/
theorem latencyRate_minplus_conv_attained
    {R1 R2 T1 T2 u : Rat} (hR1 : 0 < R1) (hR2 : 0 < R2) (hT1 : 0 ≤ T1) (hT2 : 0 ≤ T2) (hu : 0 ≤ u) :
    ∃ v : Rat, 0 ≤ v ∧ v ≤ u ∧
      latencyRate R1 T1 v + latencyRate R2 T2 (u - v) =
        latencyRate (min R1 R2) (T1 + T2) u := by
  by_cases hsmall : u ≤ T1 + T2
  · by_cases hu1 : u ≤ T1
    · refine ⟨u, hu, Rat.le_refl, ?_⟩
      dsimp [latencyRate]
      have hmin := minCases R1 R2
      have h1 : R1 * (u - T1) ≤ 0 := by
        have hm := mulLE (show u - T1 ≤ 0 by grind) (show 0 ≤ R1 by grind); grind
      have h2 : R2 * (u - u - T2) ≤ 0 := by
        have hm := mulLE (show u - u - T2 ≤ 0 by grind) (show 0 ≤ R2 by grind); grind
      have h3 : min R1 R2 * (u - (T1 + T2)) ≤ 0 := by
        have hm := mulLE (show u - (T1 + T2) ≤ 0 by grind) (show 0 ≤ min R1 R2 by grind); grind
      have m1 := maxCases 0 (R1 * (u - T1))
      have m2 := maxCases 0 (R2 * (u - u - T2))
      have m3 := maxCases 0 (min R1 R2 * (u - (T1 + T2)))
      grind
    · refine ⟨T1, hT1, by grind, ?_⟩
      dsimp [latencyRate]
      have hmin := minCases R1 R2
      have h1 : R1 * (T1 - T1) = 0 := by grind
      have h2 : R2 * (u - T1 - T2) ≤ 0 := by
        have hm := mulLE (show u - T1 - T2 ≤ 0 by grind) (show 0 ≤ R2 by grind); grind
      have h3 : min R1 R2 * (u - (T1 + T2)) ≤ 0 := by
        have hm := mulLE (show u - (T1 + T2) ≤ 0 by grind) (show 0 ≤ min R1 R2 by grind); grind
      have m1 := maxCases 0 (R1 * (T1 - T1))
      have m2 := maxCases 0 (R2 * (u - T1 - T2))
      have m3 := maxCases 0 (min R1 R2 * (u - (T1 + T2)))
      grind
  · have hmin := minCases R1 R2
    rcases hmin with ⟨hEq, hLe⟩ | ⟨hEq, hLe⟩
    · refine ⟨u - T2, by grind, by grind, ?_⟩
      dsimp [latencyRate]
      rw [hEq]
      have hpos : 0 ≤ R1 * (u - T2 - T1) := prodNN (by grind) (by grind)
      have h2 : R2 * (u - (u - T2) - T2) = 0 := by grind
      have m1 := maxCases 0 (R1 * (u - T2 - T1))
      have m2 := maxCases 0 (R2 * (u - (u - T2) - T2))
      have m3 := maxCases 0 (R1 * (u - (T1 + T2)))
      grind
    · refine ⟨T1, hT1, by grind, ?_⟩
      dsimp [latencyRate]
      rw [hEq]
      have h1 : R1 * (T1 - T1) = 0 := by grind
      have hpos : 0 ≤ R2 * (u - T1 - T2) := prodNN (by grind) (by grind)
      have m1 := maxCases 0 (R1 * (T1 - T1))
      have m2 := maxCases 0 (R2 * (u - T1 - T2))
      have m3 := maxCases 0 (R2 * (u - (T1 + T2)))
      grind

/-- Prefill -> Decode (PD) two-stage service-curve concatenation:
`(R1, T1) ⊗ (R2, T2) = (min(R1, R2), T1 + T2)` preserves `ServiceCurve` end-to-end. -/
theorem pd_pipeline_service_curve_concat
    {A M D : Rat → Rat} {R1 R2 T1 T2 : Rat}
    (hPre : ServiceCurve A M (latencyRate R1 T1))
    (hDec : ServiceCurve M D (latencyRate R2 T2))
    (hR1 : 0 < R1) (hR2 : 0 < R2) :
    ServiceCurve A D (latencyRate (min R1 R2) (T1 + T2)) := by
  constructor
  · intro t ht
    have h1 := hDec.causal t ht
    have h2 := hPre.causal t ht
    grind
  · intro t ht
    obtain ⟨u, hu0, hut, hD⟩ := hDec.lower t ht
    obtain ⟨s, hs0, hsu, hM⟩ := hPre.lower u hu0
    refine ⟨s, hs0, by grind, ?_⟩
    have hConv := latencyRate_minplus_conv_lower (T1 := T1) (T2 := T2) (u := t - s) (v := u - s) hR1 hR2
    have hdiff : t - s - (u - s) = t - u := by grind
    rw [hdiff] at hConv
    grind

/-- End-to-end PD pipeline backlog & delay bounds + "Pay Bursts Only Once" strict improvement
over naive per-stage delay summation. -/
theorem pd_pipeline_e2e_bounds_and_pay_bursts_once
    {A M D : Rat → Rat} {σ ρ R1 R2 T1 T2 : Rat}
    (hArr : ArrivalCurve A σ ρ)
    (hPre : ServiceCurve A M (latencyRate R1 T1))
    (hDec : ServiceCurve M D (latencyRate R2 T2))
    (hSig : 0 < σ) (hRhoNN : 0 ≤ ρ) (hR1 : 0 < R1) (hR2 : 0 < R2)
    (hT1 : 0 ≤ T1) (hT2 : 0 ≤ T2) (hStable : ρ ≤ min R1 R2) :
    (∀ t : Rat, 0 ≤ t → A t - D t ≤ ncBacklogBound σ ρ (T1 + T2)) ∧
    (∀ t : Rat, 0 ≤ t → A t ≤ D (t + ncDelayBound σ (min R1 R2) (T1 + T2))) ∧
    ncDelayBound σ (min R1 R2) (T1 + T2) <
      ncDelayBound σ R1 T1 + ncDelayBound σ R2 T2 := by
  have hCat := pd_pipeline_service_curve_concat hPre hDec hR1 hR2
  have hMin := minCases R1 R2
  have hRminPos : 0 < min R1 R2 := by grind
  refine ⟨?_, ?_, ?_⟩
  · exact nc_worst_case_backlog_bound hArr hCat hRhoNN hStable
  · exact nc_worst_case_delay_bound hArr hCat (by grind) hRminPos (by grind) hStable
  · dsimp [ncDelayBound]
    rcases hMin with ⟨hEq, _⟩ | ⟨hEq, _⟩
    · rw [hEq]
      have hpos : 0 < σ / R2 := divPos hSig hR2
      grind
    · rw [hEq]
      have hpos : 0 < σ / R1 := divPos hSig hR1
      grind

/-! ## 3. Pollaczek–Khinchine (M/G/1) & Kingman (G/G/1) Wait-Time Formula & Monotonicity -/

/-- Exact rational Kingman G/G/1 mean queueing wait:
`W_q = (ρ / (1 - ρ)) * ((C_a^2 + C_s^2) / 2) * E[S]`. -/
def kingmanWait (ρ ca2 cs2 es : Rat) : Rat :=
  (ρ / (1 - ρ)) * ((ca2 + cs2) / 2) * es

/-- Pollaczek–Khinchine M/G/1 mean queueing wait (`C_a^2 = 1`). -/
def pkWait (ρ cs2 es : Rat) : Rat :=
  kingmanWait ρ 1 cs2 es

/-- Deterministic D/D/1 wait (`C_a^2 = 0, C_s^2 = 0`). -/
def dd1Wait (ρ es : Rat) : Rat :=
  kingmanWait ρ 0 0 es

/-- M/D/1 wait (`C_a^2 = 1, C_s^2 = 0`). -/
def md1Wait (ρ es : Rat) : Rat :=
  kingmanWait ρ 1 0 es

/-- M/M/1 wait (`C_a^2 = 1, C_s^2 = 1`). -/
def mm1Wait (ρ es : Rat) : Rat :=
  kingmanWait ρ 1 1 es

/-- Deterministic collapse: `C_a = C_s = 0` gives identically zero queueing wait. -/
theorem kingman_deterministic_collapse (ρ es : Rat) :
    dd1Wait ρ es = 0 ∧ kingmanWait ρ 0 0 es = 0 := by
  dsimp [dd1Wait, kingmanWait]
  grind

/-- Exact Pollaczek–Khinchine second-moment identity:
when `ρ = λ * E[S]` and `C_s^2 = E[S^2] / E[S]^2 - 1`, `pkWait ρ C_s^2 E[S] = (λ * E[S^2]) / (2 * (1 - ρ))`. -/
theorem pk_second_moment_identity
    {lam es es2 : Rat} (hes : 0 < es) (hRhoLt : lam * es < 1) :
    pkWait (lam * es) (es2 / (es * es) - 1) es = (lam * es2) / (2 * (1 - lam * es)) := by
  dsimp [pkWait, kingmanWait]
  have h1m : 0 < 1 - lam * es := by grind
  have h2m : 0 < 2 * (1 - lam * es) := by grind
  have hes2pos : 0 < es * es := prodPos hes hes
  have hCancel : (1 + (es2 / (es * es) - 1)) * (es * es) = es2 := by
    have hsimp : 1 + (es2 / (es * es) - 1) = es2 / (es * es) := by grind
    rw [hsimp, cancelDiv es2 hes2pos]
  have hLHS :
      ((lam * es / (1 - lam * es)) * ((1 + (es2 / (es * es) - 1)) / 2) * es) *
        (2 * (1 - lam * es)) = lam * es2 := by
    have ha : (lam * es / (1 - lam * es)) * (1 - lam * es) = lam * es :=
      cancelDiv (lam * es) h1m
    have hb : ((1 + (es2 / (es * es) - 1)) / 2) * 2 = 1 + (es2 / (es * es) - 1) :=
      cancelDiv (1 + (es2 / (es * es) - 1)) (by grind)
    have hrearr :
        ((lam * es / (1 - lam * es)) * ((1 + (es2 / (es * es) - 1)) / 2) * es) *
          (2 * (1 - lam * es)) =
        ((lam * es / (1 - lam * es)) * (1 - lam * es)) *
          (((1 + (es2 / (es * es) - 1)) / 2) * 2) * es := by grind
    rw [hrearr, ha, hb]
    have hrearr2 : lam * es * (1 + (es2 / (es * es) - 1)) * es =
        lam * ((1 + (es2 / (es * es) - 1)) * (es * es)) := by grind
    rw [hrearr2, hCancel]
  have hRHS : ((lam * es2) / (2 * (1 - lam * es))) * (2 * (1 - lam * es)) = lam * es2 :=
    cancelDiv (lam * es2) h2m
  exact scaleEq _ _ h2m (hLHS.trans hRHS.symm)

theorem kingman_nonneg
    {ρ ca2 cs2 es : Rat} (hρ0 : 0 ≤ ρ) (hρ1 : ρ < 1)
    (hca : 0 ≤ ca2) (hcs : 0 ≤ cs2) (hes : 0 ≤ es) :
    0 ≤ kingmanWait ρ ca2 cs2 es := by
  dsimp [kingmanWait]
  have h1 : 0 ≤ ρ / (1 - ρ) := divNN hρ0 (by grind)
  have h2 : 0 ≤ (ca2 + cs2) / 2 := divNN (by grind) (by grind)
  exact prodNN (prodNN h1 h2) hes

/-- Strict monotonicity of Kingman wait in utilization `ρ ∈ [0, 1)`. -/
theorem kingman_strict_mono_rho
    {ρ1 ρ2 ca2 cs2 es : Rat} (hρ12 : ρ1 < ρ2) (hρ2 : ρ2 < 1)
    (hVar : 0 < ca2 + cs2) (hes : 0 < es) :
    kingmanWait ρ1 ca2 cs2 es < kingmanWait ρ2 ca2 cs2 es := by
  dsimp [kingmanWait]
  have hfrac : ρ1 / (1 - ρ1) < ρ2 / (1 - ρ2) := by
    apply (crossLT ρ1 ρ2 (by grind) (by grind)).2
    grind
  have hVarHalf : 0 < (ca2 + cs2) / 2 := divPos hVar (by grind)
  have h1 : (ρ1 / (1 - ρ1)) * ((ca2 + cs2) / 2) < (ρ2 / (1 - ρ2)) * ((ca2 + cs2) / 2) :=
    mulLT hfrac hVarHalf
  exact mulLT h1 hes

/-- Strict monotonicity of Kingman wait in arrival burstiness `C_a^2`. -/
theorem kingman_strict_mono_ca2
    {ρ ca2_1 ca2_2 cs2 es : Rat} (hρ0 : 0 < ρ) (hρ1 : ρ < 1)
    (hca : ca2_1 < ca2_2) (hes : 0 < es) :
    kingmanWait ρ ca2_1 cs2 es < kingmanWait ρ ca2_2 cs2 es := by
  dsimp [kingmanWait]
  have hρFac : 0 < ρ / (1 - ρ) := divPos hρ0 (by grind)
  have hMid : (ca2_1 + cs2) / 2 < (ca2_2 + cs2) / 2 := by
    apply (crossLT (ca2_1 + cs2) (ca2_2 + cs2) (by grind) (by grind)).2
    grind
  have h1 : (ρ / (1 - ρ)) * ((ca2_1 + cs2) / 2) < (ρ / (1 - ρ)) * ((ca2_2 + cs2) / 2) := by
    have hm := mulLT hMid hρFac
    grind
  exact mulLT h1 hes

/-- Strict monotonicity of Kingman wait in service variability `C_s^2`. -/
theorem kingman_strict_mono_cs2
    {ρ ca2 cs2_1 cs2_2 es : Rat} (hρ0 : 0 < ρ) (hρ1 : ρ < 1)
    (hcs : cs2_1 < cs2_2) (hes : 0 < es) :
    kingmanWait ρ ca2 cs2_1 es < kingmanWait ρ ca2 cs2_2 es := by
  dsimp [kingmanWait]
  have hρFac : 0 < ρ / (1 - ρ) := divPos hρ0 (by grind)
  have hMid : (ca2 + cs2_1) / 2 < (ca2 + cs2_2) / 2 := by
    apply (crossLT (ca2 + cs2_1) (ca2 + cs2_2) (by grind) (by grind)).2
    grind
  have h1 : (ρ / (1 - ρ)) * ((ca2 + cs2_1) / 2) < (ρ / (1 - ρ)) * ((ca2 + cs2_2) / 2) := by
    have hm := mulLT hMid hρFac
    grind
  exact mulLT h1 hes

/-- M/M/1 queueing wait is identically `2×` M/D/1 queueing wait at every utilization. -/
theorem mm1_exactly_double_md1 (ρ es : Rat) :
    mm1Wait ρ es = 2 * md1Wait ρ es := by
  dsimp [mm1Wait, md1Wait, kingmanWait]
  have h1 : ((1 : Rat) + 1) / 2 = 1 := by grind
  have h2 : ((1 : Rat) + 0) / 2 = 1 / 2 := by grind
  rw [h1, h2]
  grind

/-- Strict 4-tier queueing regime hierarchy: `D/D/1 (0) < M/D/1 < M/M/1 < bursty G/G/1` (`C_a^2 + C_s^2 > 2`). -/
theorem kingman_regime_strict_hierarchy
    {ρ ca2 cs2 es : Rat} (hρ0 : 0 < ρ) (hρ1 : ρ < 1) (hes : 0 < es)
    (hBursty : 2 < ca2 + cs2) :
    dd1Wait ρ es < md1Wait ρ es ∧
    md1Wait ρ es < mm1Wait ρ es ∧
    mm1Wait ρ es < kingmanWait ρ ca2 cs2 es := by
  refine ⟨?_, ?_, ?_⟩
  · exact kingman_strict_mono_ca2 hρ0 hρ1 (show (0 : Rat) < 1 by grind) hes
  · exact kingman_strict_mono_cs2 hρ0 hρ1 (show (0 : Rat) < 1 by grind) hes
  · dsimp [mm1Wait, kingmanWait]
    have hρFac : 0 < ρ / (1 - ρ) := divPos hρ0 (by grind)
    have hMid : ((1 : Rat) + 1) / 2 < (ca2 + cs2) / 2 := by
      apply (crossLT ((1 : Rat) + 1) (ca2 + cs2) (by grind) (by grind)).2
      grind
    have h1 : (ρ / (1 - ρ)) * (((1 : Rat) + 1) / 2) < (ρ / (1 - ρ)) * ((ca2 + cs2) / 2) := by
      have hm := mulLT hMid hρFac
      grind
    exact mulLT h1 hes

/-- Exact closed-form Kingman SLO utilization ceiling:
`W_q(ρ) ≤ W_slo ↔ ρ ≤ W_slo / (W_slo + ((C_a^2 + C_s^2)/2) * E[S])`. -/
theorem kingman_slo_utilization_ceiling_iff
    {ρ ca2 cs2 es wSlo : Rat} (hρ1 : ρ < 1)
    (hVar : 0 < ca2 + cs2) (hes : 0 < es) (hw : 0 < wSlo) :
    let v := ((ca2 + cs2) / 2) * es
    let ρCrit := wSlo / (wSlo + v)
    0 < ρCrit ∧ ρCrit < 1 ∧ (kingmanWait ρ ca2 cs2 es ≤ wSlo ↔ ρ ≤ ρCrit) := by
  intro v ρCrit
  have hvPos : 0 < v := prodPos (divPos hVar (by grind)) hes
  have hDenPos : 0 < wSlo + v := by grind
  have h1mPos : 0 < 1 - ρ := by grind
  refine ⟨divPos hw hDenPos, (divLT wSlo 1 hDenPos).2 (by grind), ?_⟩
  have hEq : kingmanWait ρ ca2 cs2 es = (ρ * v) / (1 - ρ) := by
    dsimp [kingmanWait, v]
    rw [Rat.mul_assoc, Rat.div_def, Rat.div_def]
    grind
  rw [hEq, divLE (ρ * v) wSlo h1mPos, leDiv ρ wSlo hDenPos]
  constructor <;> intro h <;> grind

/-! ## 4. Traffic-Adjusted Realized `$/1M tok` Cost Bound & Cluster Crossover -/

/-- Effective cost per output token at realized arrival rate `λ` and mean output length `G`. -/
def realizedCostPerTok (hourlyUsd lam genLen : Rat) : Rat :=
  hourlyUsd / (3600 * lam * genLen)

/-- Effective cost per 1M output tokens at realized arrival rate `λ`. -/
def realizedCostPer1M (hourlyUsd lam genLen : Rat) : Rat :=
  (1000000 * hourlyUsd) / (3600 * lam * genLen)

/-- Saturated peak-throughput cost per 1M output tokens at token capacity `capTokPerS`. -/
def saturatedCostPer1M (hourlyUsd capTokPerS : Rat) : Rat :=
  (1000000 * hourlyUsd) / (3600 * capTokPerS)

/-- Multi-replica fleet realized cost per 1M output tokens using `replicas` identical instances. -/
def fleetRealizedCostPer1M (replicas : Nat) (hourlyUsd lam genLen : Rat) : Rat :=
  realizedCostPer1M ((replicas : Rat) * hourlyUsd) lam genLen

/-- Exact `1 / utilization` penalty identity for per-token cost. -/
theorem realized_cost_per_tok_penalty_exact
    {hourlyUsd lam genLen capTokPerS : Rat}
    (hLam : 0 < lam) (hGen : 0 < genLen) (hCap : 0 < capTokPerS) :
    realizedCostPerTok hourlyUsd lam genLen =
      (hourlyUsd / (3600 * capTokPerS)) / ((lam * genLen) / capTokPerS) := by
  dsimp [realizedCostPerTok]
  have hNum : 0 < lam * genLen := prodPos hLam hGen
  have hDen1 : 0 < 3600 * lam * genLen := prodPos (prodPos (by grind) hLam) hGen
  have hDen2 : 0 < 3600 * capTokPerS := prodPos (by grind) hCap
  rw [divDivEq (hourlyUsd / (3600 * capTokPerS)) (lam * genLen) capTokPerS (hb := hNum) (hc := hCap)]
  have hCancel : (hourlyUsd / (3600 * capTokPerS)) * capTokPerS = hourlyUsd / 3600 := by
    have h1 : (hourlyUsd / (3600 * capTokPerS)) * (3600 * capTokPerS) = hourlyUsd :=
      cancelDiv hourlyUsd hDen2
    have h2 : ((hourlyUsd / (3600 * capTokPerS)) * capTokPerS) * 3600 = hourlyUsd := by
      have hr : ((hourlyUsd / (3600 * capTokPerS)) * capTokPerS) * 3600 =
          (hourlyUsd / (3600 * capTokPerS)) * (3600 * capTokPerS) := by grind
      rw [hr, h1]
    have h3 : (hourlyUsd / 3600) * 3600 = hourlyUsd := cancelDiv hourlyUsd (by grind)
    exact scaleEq _ _ (show (0 : Rat) < 3600 by grind) (h2.trans h3.symm)
  rw [hCancel]
  have hFinal : ((hourlyUsd / 3600) / (lam * genLen)) * (3600 * lam * genLen) = hourlyUsd := by
    have hr : ((hourlyUsd / 3600) / (lam * genLen)) * (3600 * lam * genLen) =
        (((hourlyUsd / 3600) / (lam * genLen)) * (lam * genLen)) * 3600 := by grind
    rw [hr, cancelDiv (hourlyUsd / 3600) hNum, cancelDiv hourlyUsd (by grind)]
  have hOrig : (hourlyUsd / (3600 * lam * genLen)) * (3600 * lam * genLen) = hourlyUsd :=
    cancelDiv hourlyUsd hDen1
  exact scaleEq _ _ hDen1 (hOrig.trans hFinal.symm)

/-- Exact `1 / utilization` penalty identity for `$/1M output tokens`. -/
theorem realized_cost_1m_penalty_exact
    {hourlyUsd lam genLen capTokPerS : Rat}
    (hLam : 0 < lam) (hGen : 0 < genLen) (hCap : 0 < capTokPerS) :
    realizedCostPer1M hourlyUsd lam genLen =
      saturatedCostPer1M hourlyUsd capTokPerS / ((lam * genLen) / capTokPerS) := by
  exact realized_cost_per_tok_penalty_exact (hourlyUsd := 1000000 * hourlyUsd) hLam hGen hCap

/-- Strictly below saturation (`λ * G < cap`), realized `$/1M tok` is strictly worse than saturated ceiling. -/
theorem realized_cost_strictly_worse_below_saturation
    {hourlyUsd lam genLen capTokPerS : Rat}
    (hP : 0 < hourlyUsd) (hLam : 0 < lam) (hGen : 0 < genLen)
    (hSubSat : lam * genLen < capTokPerS) :
    saturatedCostPer1M hourlyUsd capTokPerS < realizedCostPer1M hourlyUsd lam genLen := by
  dsimp [saturatedCostPer1M, realizedCostPer1M]
  have hCap : 0 < capTokPerS := by
    have hpos := prodPos hLam hGen
    grind
  have hD1 : 0 < 3600 * capTokPerS := prodPos (by grind) hCap
  have hD2 : 0 < 3600 * lam * genLen := prodPos (prodPos (by grind) hLam) hGen
  apply (crossLT (1000000 * hourlyUsd) (1000000 * hourlyUsd) hD1 hD2).2
  have h1 : 3600 * lam * genLen < 3600 * capTokPerS := by
    have hm := mulLT hSubSat (show (0 : Rat) < 3600 by grind)
    grind
  have hm := mulLT h1 (show 0 < 1000000 * hourlyUsd by grind)
  grind

/-- Realized `$/1M tok` strictly decreases as arrival rate `λ` increases toward saturation. -/
theorem realized_cost_strictly_decreasing_in_arrival
    {hourlyUsd lam1 lam2 genLen : Rat}
    (hP : 0 < hourlyUsd) (hL1 : 0 < lam1) (hL12 : lam1 < lam2) (hGen : 0 < genLen) :
    realizedCostPer1M hourlyUsd lam2 genLen < realizedCostPer1M hourlyUsd lam1 genLen := by
  dsimp [realizedCostPer1M]
  have hL2 : 0 < lam2 := by grind
  have hD2 : 0 < 3600 * lam2 * genLen := prodPos (prodPos (by grind) hL2) hGen
  have hD1 : 0 < 3600 * lam1 * genLen := prodPos (prodPos (by grind) hL1) hGen
  apply (crossLT (1000000 * hourlyUsd) (1000000 * hourlyUsd) hD2 hD1).2
  have hStep : 3600 * lam1 * genLen < 3600 * lam2 * genLen := by
    have h1 : 3600 * lam1 < 3600 * lam2 := by
      have hm := mulLT hL12 (show (0 : Rat) < 3600 by grind)
      grind
    exact mulLT h1 hGen
  have hm := mulLT hStep (show 0 < 1000000 * hourlyUsd by grind)
  grind

/-- Sub-crossover optimality: whenever both clusters sustain `λ`, the lower-tariff cluster strictly wins. -/
theorem smaller_cluster_wins_below_crossover
    {pA pB lam genLen : Rat}
    (hCheaper : pA < pB) (hLam : 0 < lam) (hGen : 0 < genLen) :
    realizedCostPer1M pA lam genLen < realizedCostPer1M pB lam genLen := by
  dsimp [realizedCostPer1M]
  have hD : 0 < 3600 * lam * genLen := prodPos (prodPos (by grind) hLam) hGen
  apply (crossLT (1000000 * pA) (1000000 * pB) hD hD).2
  have h1 : 1000000 * pA < 1000000 * pB := by grind
  exact mulLT h1 hD

/-- Exact multi-replica fleet cost comparison equivalence. -/
theorem fleet_crossover_iff
    {pA pB lam genLen : Rat} {kA kB : Nat}
    (hLam : 0 < lam) (hGen : 0 < genLen) :
    fleetRealizedCostPer1M kB pB lam genLen < fleetRealizedCostPer1M kA pA lam genLen ↔
      (kB : Rat) * pB < (kA : Rat) * pA := by
  dsimp [fleetRealizedCostPer1M, realizedCostPer1M]
  have hD : 0 < 3600 * lam * genLen := prodPos (prodPos (by grind) hLam) hGen
  rw [crossLT _ _ hD hD, scaleLT _ _ hD]
  constructor <;> intro h <;> grind

/-- Exact cluster crossover condition: once `λ > (P_B / P_A) * λ_cap_A`, ANY horizontally replicated
deployment of cluster `A` (`k_A * λ_cap_A ≥ λ`) is strictly more expensive per 1M tokens than
a single instance of higher-capacity cluster `B`. -/
theorem larger_cluster_beats_replicated_small_cluster
    {pA pB lamCapA lam genLen : Rat} {kA : Nat}
    (hpA : 0 < pA) (hCapA : 0 < lamCapA) (hLam : 0 < lam) (hGen : 0 < genLen)
    (hCross : (pB / pA) * lamCapA < lam)
    (hReplicasSufficient : lam ≤ (kA : Rat) * lamCapA) :
    realizedCostPer1M pB lam genLen < fleetRealizedCostPer1M kA pA lam genLen := by
  have h1 : (pB / pA) * lamCapA < (kA : Rat) * lamCapA := by grind
  have h2 : pB / pA < (kA : Rat) := (scaleLT (pB / pA) (kA : Rat) hCapA).1 h1
  have h3 : pB < (kA : Rat) * pA := (divLT pB (kA : Rat) hpA).1 h2
  have hOne : realizedCostPer1M pB lam genLen = fleetRealizedCostPer1M 1 pB lam genLen := by
    dsimp [fleetRealizedCostPer1M, realizedCostPer1M]
    change (1000000 * pB) / (3600 * lam * genLen) =
      (1000000 * ((1 : Rat) * pB)) / (3600 * lam * genLen)
    grind
  rw [hOne]
  apply (fleet_crossover_iff hLam hGen).2
  change (1 : Rat) * pB < (kA : Rat) * pA
  grind

/-- Concrete analytical witness for Proofline `Llama-3-70B FP8` (`4096 + 512`) on `H100`:
- `1×H100 @ 0.90`: `$2.8/hr`, `B_max = 7`, `cap ≈ 307 tok/s`, `λ_cap = 3/5 req/s`
- `2×H100 TP=2 @ 0.85`: `$5.6/hr`, `B_max = 96`, `cap ≈ 4415 tok/s`, `λ_cap = 8 req/s`
Proves:
(a) At low load `λ = 1/4 req/s` (`128 tok/s`), `1×H100` is strictly half the cost of `2×H100`
    and strictly worse than its own saturated ceiling;
(b) Past the crossover `λ = 2 req/s > (5.6/2.8) * (3/5) = 6/5`, any feasible fleet of `1×H100`
    replicas (`k ≥ 4`) is strictly more expensive than `1 × (2×H100 TP=2)`. -/
theorem llama3_70b_h100_crossover_witness :
    let pSmall : Rat := 28 / 10
    let pLarge : Rat := 56 / 10
    let genLen : Rat := 512
    let capSmall : Rat := 307
    let lamCapSmall : Rat := 3 / 5
    saturatedCostPer1M pSmall capSmall < realizedCostPer1M pSmall (1 / 4) genLen ∧
    realizedCostPer1M pSmall (1 / 4) genLen < realizedCostPer1M pLarge (1 / 4) genLen ∧
    ∀ kSmall : Nat, (2 : Rat) ≤ (kSmall : Rat) * lamCapSmall →
      realizedCostPer1M pLarge 2 genLen < fleetRealizedCostPer1M kSmall pSmall 2 genLen := by
  intro pSmall pLarge genLen capSmall lamCapSmall
  refine ⟨?_, ?_, ?_⟩
  · exact realized_cost_strictly_worse_below_saturation
      (by grind) (by grind) (by grind) (by grind)
  · exact smaller_cluster_wins_below_crossover (by grind) (by grind) (by grind)
  · intro kSmall hFeas
    exact larger_cluster_beats_replicated_small_cluster
      (hpA := by grind) (hCapA := by grind) (hLam := by grind) (hGen := by grind)
      (hCross := by
        dsimp [pSmall, pLarge, lamCapSmall]
        grind)
      hFeas

/-! ## Axiom Audit -/

#print axioms lindley_nonneg
#print axioms lindley_lower_bound
#print axioms queue_instability_unbounded_backlog
#print axioms queue_bounded_backlog_implies_rho_le_one
#print axioms queue_draining_implies_strict_stability
#print axioms littles_law_kv_capacity_ceiling
#print axioms littles_law_strict_kv_ceiling
#print axioms joint_stability_and_kv_ceiling
#print axioms littles_law_wait_shrinks_kv_ceiling
#print axioms latencyRate_nonneg
#print axioms latencyRate_mono
#print axioms nc_worst_case_backlog_bound
#print axioms nc_worst_case_delay_bound
#print axioms nc_backlog_and_delay_tight_witness
#print axioms nc_delay_bound_monotonicity
#print axioms latencyRate_minplus_conv_lower
#print axioms latencyRate_minplus_conv_attained
#print axioms pd_pipeline_service_curve_concat
#print axioms pd_pipeline_e2e_bounds_and_pay_bursts_once
#print axioms kingman_deterministic_collapse
#print axioms pk_second_moment_identity
#print axioms kingman_nonneg
#print axioms kingman_strict_mono_rho
#print axioms kingman_strict_mono_ca2
#print axioms kingman_strict_mono_cs2
#print axioms mm1_exactly_double_md1
#print axioms kingman_regime_strict_hierarchy
#print axioms kingman_slo_utilization_ceiling_iff
#print axioms realized_cost_per_tok_penalty_exact
#print axioms realized_cost_1m_penalty_exact
#print axioms realized_cost_strictly_worse_below_saturation
#print axioms realized_cost_strictly_decreasing_in_arrival
#print axioms smaller_cluster_wins_below_crossover
#print axioms fleet_crossover_iff
#print axioms larger_cluster_beats_replicated_small_cluster
#print axioms llama3_70b_h100_crossover_witness

end PerfRuler.StochasticQueuing
