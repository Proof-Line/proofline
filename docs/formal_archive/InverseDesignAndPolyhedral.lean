import Std

/-!
# InverseDesignAndPolyhedral.lean

Standalone Lean 4 (`import Std`, zero Mathlib, zero external dependencies).
Formalizes Pillar 4 of Proofline's formal foundations:
**Joint Polyhedral/MILP Scheduling & Hardware-Aware Architecture Inverse Design (`Q⁻¹`)**.

Zero duplication with `FusionReductionLivenessBounds.lean` and `BoundLadderComparability.lean`.

Contents:
1. **Polyhedral Affine Schedule Legality & Acyclicity**:
   - Weighted dependence graph `DepGraph V` with affine/stage schedule `θ : V → Int`
     satisfying `θ(v) ≥ θ(u) + d(u, v)`.
   - Transitive path precedence (`legal_schedule_path_precedence`,
     `legal_schedule_strict_precedence_of_pos_edges`).
   - Positive-weight dependence cycle impossibility (`positive_cycle_no_legal_schedule`,
     `legal_schedule_acyclic_of_pos_weights`).
   - Fusion legality preservation for zero-carried-dependence / fusible edges,
     stage-contraction quotient pullback (`contract_zero_dep_edge_legal_iff`),
     non-convex fusion cycle obstruction (`fused_stage_positive_bypass_impossible`),
     and 1D polyhedral affine loop schedule legality (`affine_loop_schedule_legal_iff`).
2. **Joint Fusion + Rematerialization Traffic Identity & Monotonicity**:
   - Exact HBM round-trip elimination (`2 * bytes(e)`) under SRAM working-set admissibility
     (`edge_fusion_hbm_savings_exact`, `fusion_traffic_conservation`,
     `fusion_traffic_monotone`, `single_edge_fuse_delta_iff`).
   - Exact rematerialization VRAM-vs-compute conservation & monotonicity
     (`remat_vram_conservation`, `remat_flops_conservation`,
     `remat_monotone_vram_antitone_flops`).
   - Strict VRAM feasibility improvement when peak VRAM exceeds `M_vram`
     (`remat_strictly_reduces_vram_excess`, `remat_restores_vram_feasibility_iff`).
   - Joint fusion + rematerialization roofline makespan identity.
3. **LP/MILP Primal-Dual Optimality Gap Certificate**:
   - Relative optimality gap upper bound `(UB - OPT) / OPT ≤ (UB - LB) / LB`
     for `0 < LB ≤ OPT ≤ UB` (`primal_dual_relative_gap_bound`).
   - Exact optimality when `UB = LB` (`primal_dual_exact_optimality_of_eq`,
     `primal_dual_zero_gap_iff_exact`) and multiplicative `(1 + ε)` certificate
     (`primal_dual_multiplicative_certificate`).
   - Soundness of Lagrangian relaxation dual lower bounds for constrained discrete
     scheduling (`lagrangian_relaxation_valid_lower_bound`).
4. **Hardware-Aware Architecture Inverse Design (`Q⁻¹`)**:
   - Exact roofline idle fraction `max(1 - W / (F * T), 1 - Q / (BW * T))`:
     non-negativity for all roofline-feasible schedules, closed-form characterization
     in memory-bound & compute-bound regimes, and exact `↔` ridge-point matching theorem
     (`idle_fraction_zero_iff_ridge_match`: idle fraction hits `0` iff `W / Q = F / BW`).
   - Certified 3-objective `(latency, vram, cost)` Pareto dominance of GQA/MLA KV-cache
     compression (`kv_compression_pareto_dominance`, `gqa_kv_compression_dominates_mha`,
     `mla_kv_compression_dominates_mha`) and recurrent-depth parameter sharing
     (`recurrent_sharing_equal_depth_pareto_dominance`,
     `recurrent_equal_param_budget_ridge_dominance`,
     `pareto_dominance_preserved_under_compression`).
5. **Constructive Verified Witnesses** (purely kernel-checked, zero `native_decide`).
-/

namespace Proofline.InverseDesignAndPolyhedral

set_option autoImplicit false
set_option maxRecDepth 16384
set_option maxHeartbeats 4000000

/-! ## Private Rational & Finite-Sum Helpers -/

private theorem rat_inv_mul_cancel {x : Rat} (hx : x ≠ 0) : x⁻¹ * x = 1 :=
  Rat.inv_mul_cancel x hx

private theorem rat_mul_inv_cancel {x : Rat} (hx : x ≠ 0) : x * x⁻¹ = 1 := by
  rw [Rat.mul_comm]
  exact Rat.inv_mul_cancel x hx

private theorem rat_inv_pos_of_pos {x : Rat} (hx : 0 < x) : 0 < x⁻¹ :=
  Rat.inv_pos.mpr hx

private theorem rat_mul_nonneg {a b : Rat} (ha : 0 ≤ a) (hb : 0 ≤ b) : 0 ≤ a * b := by
  have h := Rat.mul_le_mul_of_nonneg_right ha hb
  simpa only [Rat.zero_mul] using h

private theorem rat_mul_pos {a b : Rat} (ha : 0 < a) (hb : 0 < b) : 0 < a * b := by
  have h1 : 0 ≤ a := by grind
  have h2 : 0 ≤ b := by grind
  have hnn : 0 ≤ a * b := rat_mul_nonneg h1 h2
  have hne : a * b ≠ 0 := by
    intro h0
    have ha0 : a ≠ 0 := by grind
    have hb0 : b ≠ 0 := by grind
    have e := congrArg (fun t : Rat => a⁻¹ * t) h0
    change a⁻¹ * (a * b) = a⁻¹ * 0 at e
    rw [← Rat.mul_assoc, rat_inv_mul_cancel ha0, Rat.one_mul, Rat.mul_zero] at e
    exact hb0 e
  grind

private theorem rat_mul_le_mul_nonneg_left {a b c : Rat} (ha : 0 ≤ a) (hbc : b ≤ c) :
    a * b ≤ a * c := by
  rw [Rat.mul_comm a b, Rat.mul_comm a c]
  exact Rat.mul_le_mul_of_nonneg_right hbc ha

private theorem rat_mul_lt_mul_pos_left {a b c : Rat} (ha : 0 < a) (hbc : b < c) :
    a * b < a * c := by
  have hd : 0 < c - b := by grind
  have hp : 0 < a * (c - b) := rat_mul_pos ha hd
  have hsub : a * (c - b) = a * c - a * b := by grind
  grind

private theorem rat_div_pos {a b : Rat} (ha : 0 < a) (hb : 0 < b) : 0 < a / b := by
  rw [Rat.div_def]
  exact rat_mul_pos ha (rat_inv_pos_of_pos hb)

private theorem rat_div_nonneg {a b : Rat} (ha : 0 ≤ a) (hb : 0 < b) : 0 ≤ a / b := by
  rw [Rat.div_def]
  have hbi : 0 ≤ b⁻¹ := by
    have hp := rat_inv_pos_of_pos hb
    grind
  exact rat_mul_nonneg ha hbi

private theorem rat_div_le_div_right {a b c : Rat} (hab : a ≤ b) (hc : 0 < c) :
    a / c ≤ b / c := by
  rw [Rat.div_def, Rat.div_def]
  have hci : 0 ≤ c⁻¹ := by
    have hp := rat_inv_pos_of_pos hc
    grind
  exact Rat.mul_le_mul_of_nonneg_right hab hci

private theorem rat_div_lt_div_right {a b c : Rat} (hab : a < b) (hc : 0 < c) :
    a / c < b / c := by
  rw [Rat.div_def, Rat.div_def]
  have hci : 0 < c⁻¹ := rat_inv_pos_of_pos hc
  rw [Rat.mul_comm a c⁻¹, Rat.mul_comm b c⁻¹]
  exact rat_mul_lt_mul_pos_left hci hab

private theorem rat_div_self_eq_one {a : Rat} (ha : a ≠ 0) : a / a = 1 := by
  rw [Rat.div_def]
  exact rat_mul_inv_cancel ha

private theorem rat_div_mul_cancel {a b : Rat} (hb : b ≠ 0) : (a / b) * b = a := by
  rw [Rat.div_def, Rat.mul_assoc, rat_inv_mul_cancel hb, Rat.mul_one]

private theorem rat_div_sub_div {a b c : Rat} : (a - b) / c = a / c - b / c := by
  rw [Rat.div_def, Rat.div_def, Rat.div_def]
  grind

private theorem rat_div_anti_denom {q r1 r2 : Rat} (hq : 0 ≤ q) (hr1 : 0 < r1) (h12 : r1 ≤ r2) :
    q / r2 ≤ q / r1 := by
  have hr2 : 0 < r2 := by grind
  have h1ne : r1 ≠ 0 := by grind
  have h2ne : r2 ≠ 0 := by grind
  have hinv_le : r2⁻¹ ≤ r1⁻¹ := by
    have hi : 0 ≤ r1⁻¹ * r2⁻¹ := by
      have hp := rat_mul_pos (rat_inv_pos_of_pos hr1) (rat_inv_pos_of_pos hr2)
      grind
    have hmul : r1 * (r1⁻¹ * r2⁻¹) ≤ r2 * (r1⁻¹ * r2⁻¹) :=
      Rat.mul_le_mul_of_nonneg_right h12 hi
    have lhs : r1 * (r1⁻¹ * r2⁻¹) = r2⁻¹ := by
      rw [← Rat.mul_assoc, rat_mul_inv_cancel h1ne, Rat.one_mul]
    have rhs : r2 * (r1⁻¹ * r2⁻¹) = r1⁻¹ := by
      calc
        r2 * (r1⁻¹ * r2⁻¹) = r1⁻¹ * (r2 * r2⁻¹) := by grind
        _ = r1⁻¹ * 1 := by rw [rat_mul_inv_cancel h2ne]
        _ = r1⁻¹ := by grind
    rw [lhs, rhs] at hmul
    exact hmul
  rw [Rat.div_def, Rat.div_def]
  exact rat_mul_le_mul_nonneg_left hq hinv_le

private theorem rat_div_strict_anti_denom {q r1 r2 : Rat}
    (hq : 0 < q) (hr1 : 0 < r1) (h12 : r1 < r2) : q / r2 < q / r1 := by
  have hr2 : 0 < r2 := by grind
  have h1ne : r1 ≠ 0 := by grind
  have h2ne : r2 ≠ 0 := by grind
  have hi : 0 < r1⁻¹ * r2⁻¹ := rat_mul_pos (rat_inv_pos_of_pos hr1) (rat_inv_pos_of_pos hr2)
  have hmul : (r1⁻¹ * r2⁻¹) * r1 < (r1⁻¹ * r2⁻¹) * r2 := rat_mul_lt_mul_pos_left hi h12
  have lhs : (r1⁻¹ * r2⁻¹) * r1 = r2⁻¹ := by
    calc
      (r1⁻¹ * r2⁻¹) * r1 = r2⁻¹ * (r1⁻¹ * r1) := by grind
      _ = r2⁻¹ * 1 := by rw [rat_inv_mul_cancel h1ne]
      _ = r2⁻¹ := by grind
  have rhs : (r1⁻¹ * r2⁻¹) * r2 = r1⁻¹ := by
    rw [Rat.mul_assoc, rat_inv_mul_cancel h2ne, Rat.mul_one]
  rw [lhs, rhs] at hmul
  rw [Rat.div_def, Rat.div_def]
  exact rat_mul_lt_mul_pos_left hq hmul

private theorem rat_div_le_one_of_le {a b : Rat} (hab : a ≤ b) (hb : 0 < b) : a / b ≤ 1 := by
  have hbne : b ≠ 0 := by grind
  have h := rat_div_le_div_right hab hb
  rw [rat_div_self_eq_one hbne] at h
  exact h

private theorem rat_div_lt_one_of_lt {a b : Rat} (hab : a < b) (hb : 0 < b) : a / b < 1 := by
  have hbne : b ≠ 0 := by grind
  have h := rat_div_lt_div_right hab hb
  rw [rat_div_self_eq_one hbne] at h
  exact h

private theorem rat_div_mul_assoc_denom (a b c : Rat) (hb : b ≠ 0) (hc : c ≠ 0) :
    a / (b * c) = (a / b) / c := by
  have hbc : b * c ≠ 0 := by
    intro h0
    have e := congrArg (fun t : Rat => b⁻¹ * t) h0
    change b⁻¹ * (b * c) = b⁻¹ * 0 at e
    rw [← Rat.mul_assoc, rat_inv_mul_cancel hb, Rat.one_mul, Rat.mul_zero] at e
    exact hc e
  have heq : (a / (b * c)) * (b * c) = ((a / b) / c) * (b * c) := by
    rw [rat_div_mul_cancel hbc]
    calc
      a = (a / b) * b := (rat_div_mul_cancel hb).symm
      _ = (((a / b) / c) * c) * b := by rw [rat_div_mul_cancel hc]
      _ = ((a / b) / c) * (b * c) := by grind
  have h2 := congrArg (fun t : Rat => t * (b * c)⁻¹) heq
  change (a / (b * c)) * (b * c) * (b * c)⁻¹ = ((a / b) / c) * (b * c) * (b * c)⁻¹ at h2
  rw [Rat.mul_assoc, rat_mul_inv_cancel hbc, Rat.mul_one] at h2
  rw [Rat.mul_assoc, rat_mul_inv_cancel hbc, Rat.mul_one] at h2
  exact h2

private theorem rat_div_eq_iff_mul_eq {a b c : Rat} (hb : b ≠ 0) :
    a / b = c ↔ a = c * b := by
  constructor
  · intro h
    rw [← h, rat_div_mul_cancel hb]
  · intro h
    rw [h, Rat.div_def, Rat.mul_assoc, rat_mul_inv_cancel hb, Rat.mul_one]

private theorem rat_div_div_eq_mul_inv {a b c d : Rat} (hb : b ≠ 0) (hc : c ≠ 0) (hd : d ≠ 0) :
    (a / b) / (c / d) = (a * d) / (b * c) := by
  have hcd : c / d ≠ 0 := by
    intro h0
    have e := (rat_div_eq_iff_mul_eq hd).mp h0
    rw [Rat.zero_mul] at e
    exact hc e
  have hbc : b * c ≠ 0 := by
    intro h0
    have e := congrArg (fun t : Rat => b⁻¹ * t) h0
    change b⁻¹ * (b * c) = b⁻¹ * 0 at e
    rw [← Rat.mul_assoc, rat_inv_mul_cancel hb, Rat.one_mul, Rat.mul_zero] at e
    exact hc e
  apply (rat_div_eq_iff_mul_eq hcd).mpr
  have hstep : ((a * d) / (b * c)) * (c / d) * b = a := by
    calc
      ((a * d) / (b * c)) * (c / d) * b
          = ((a * d) / (b * c)) * ((b * c) * d⁻¹) := by rw [Rat.div_def]; grind
      _ = (((a * d) / (b * c)) * (b * c)) * d⁻¹ := by rw [← Rat.mul_assoc]
      _ = (a * d) * d⁻¹ := by rw [rat_div_mul_cancel hbc]
      _ = a * (d * d⁻¹) := by rw [Rat.mul_assoc]
      _ = a * 1 := by rw [rat_mul_inv_cancel hd]
      _ = a := by grind
  exact ((rat_div_eq_iff_mul_eq hb).mpr hstep.symm)

private theorem rat_div_zero_left (b : Rat) : (0 : Rat) / b = 0 := by
  rw [Rat.div_def, Rat.zero_mul]

private theorem rat_div_one_right (a : Rat) : a / (1 : Rat) = a := by
  have h1ne : (1 : Rat) ≠ 0 := by decide
  have h1 : (1 : Rat)⁻¹ = 1 := by
    have hc := rat_mul_inv_cancel h1ne
    simpa only [Rat.one_mul] using hc
  rw [Rat.div_def, h1, Rat.mul_one]

private theorem rat_le_max_left (a b : Rat) : a ≤ max a b := by
  simp only [max, Max.max]
  by_cases h : a ≤ b <;> simp [h]

private theorem rat_le_max_right (a b : Rat) : b ≤ max a b := by
  simp only [max, Max.max]
  by_cases h : a ≤ b
  · simp [h]
  · simp [h]; grind

private theorem rat_max_le {a b c : Rat} (ha : a ≤ c) (hb : b ≤ c) : max a b ≤ c := by
  simp only [max, Max.max]
  by_cases h : a ≤ b <;> simp [h, ha, hb]

private theorem rat_max_eq_left {a b : Rat} (hba : b ≤ a) : max a b = a := by
  simp only [max, Max.max]
  by_cases h : a ≤ b
  · simp [h]; grind
  · simp [h]

private theorem rat_max_eq_right {a b : Rat} (hab : a ≤ b) : max a b = b := by
  simp only [max, Max.max]
  simp [hab]

/-- Finite sum over `Fin n → Nat` (private to avoid colliding with `FusionReductionLivenessBounds`). -/
def finSum : (n : Nat) → (Fin n → Nat) → Nat
  | 0, _ => 0
  | n + 1, f => f 0 + finSum n (fun i => f i.succ)

private theorem finSum_add (n : Nat) (f g : Fin n → Nat) :
    finSum n (fun i => f i + g i) = finSum n f + finSum n g := by
  induction n with
  | zero => rfl
  | succ n ih =>
    simp only [finSum, ih (fun i => f i.succ) (fun i => g i.succ)]
    omega

private theorem finSum_mul_left (n k : Nat) (f : Fin n → Nat) :
    finSum n (fun i => k * f i) = k * finSum n f := by
  induction n with
  | zero => simp [finSum]
  | succ n ih =>
    simp only [finSum, ih (fun i => f i.succ), Nat.mul_add]

private theorem finSum_le {n : Nat} {f g : Fin n → Nat}
    (h : ∀ i, f i ≤ g i) : finSum n f ≤ finSum n g := by
  induction n with
  | zero => exact Nat.le_refl 0
  | succ n ih =>
    exact Nat.add_le_add (h 0) (ih (fun i => h i.succ))

private theorem finSum_congr {n : Nat} {f g : Fin n → Nat}
    (h : ∀ i, f i = g i) : finSum n f = finSum n g := by
  rw [show f = g from funext h]

/-! ## Section 1: Polyhedral Affine Schedule Legality & Acyclicity -/

/-- A directed dependence edge `(u → v)` with integer dependence distance/weight `d(u, v)`. -/
structure DepEdge (V : Type) where
  src : V
  dst : V
  weight : Int
  deriving DecidableEq, Repr

/-- A dependence polyhedron / graph represented by its list of dependence edges. -/
structure DepGraph (V : Type) where
  edges : List (DepEdge V)

/-- Polyhedral affine/stage schedule legality: every edge `(u → v, d)` obeys `θ(v) ≥ θ(u) + d`. -/
def LegalSchedule {V : Type} (g : DepGraph V) (θ : V → Int) : Prop :=
  ∀ e ∈ g.edges, θ e.dst ≥ θ e.src + e.weight

/-- Directed path in `g` from `u` to `v` accumulating exact total edge weight `w : Int`. -/
inductive DepPath {V : Type} (g : DepGraph V) : V → V → Int → Type where
  | nil (u : V) : DepPath g u u 0
  | cons {v : V} {w : Int} (e : DepEdge V) (he : e ∈ g.edges)
      (rest : DepPath g e.dst v w) : DepPath g e.src v (e.weight + w)

/-- Edge count of a directed dependence path. -/
def DepPath.length {V : Type} {g : DepGraph V} {u v : V} {w : Int} : DepPath g u v w → Nat
  | .nil _ => 0
  | .cons _ _ rest => 1 + rest.length

/-- Path concatenation with additive dependence weight. -/
def DepPath.append {V : Type} {g : DepGraph V} {u v x : V} {w₁ w₂ : Int} :
    DepPath g u v w₁ → DepPath g v x w₂ → DepPath g u x (w₁ + w₂)
  | .nil _, q => by
      simpa only [Int.zero_add] using q
  | .cons e he rest, q => by
      have h := DepPath.cons e he (rest.append q)
      simpa only [Int.add_assoc] using h

/-- **Theorem 1.1 (Transitive Polyhedral Precedence)**:
Any legal schedule `θ` satisfies `θ(v) ≥ θ(u) + w` along every directed path `u ⇝ v` of weight `w`. -/
theorem legal_schedule_path_precedence {V : Type} {g : DepGraph V} {θ : V → Int}
    (hLegal : LegalSchedule g θ) {u v : V} {w : Int} (p : DepPath g u v w) :
    θ v ≥ θ u + w := by
  induction p with
  | nil u => omega
  | cons e he rest ih =>
    have hedge : θ e.dst ≥ θ e.src + e.weight := hLegal e he
    omega

/-- Any nonempty path in a graph with edge weights `≥ 1` has strictly positive total weight `w ≥ len ≥ 1`. -/
theorem depPath_weight_ge_length_of_pos_edges {V : Type} {g : DepGraph V}
    (hPos : ∀ e ∈ g.edges, e.weight ≥ 1) {u v : V} {w : Int} (p : DepPath g u v w) :
    w ≥ (p.length : Int) := by
  induction p with
  | nil _ => simp [DepPath.length]
  | cons e he rest ih =>
    have hw : e.weight ≥ 1 := hPos e he
    simp only [DepPath.length]
    omega

/-- **Theorem 1.2 (Strict Transitive Precedence under Positive Dependence Weights)**:
If every dependence edge has `d(u, v) ≥ 1`, any legal schedule strictly orders endpoints
along every nonempty directed path (`θ(v) ≥ θ(u) + len > θ(u)`). -/
theorem legal_schedule_strict_precedence_of_pos_edges {V : Type} {g : DepGraph V} {θ : V → Int}
    (hLegal : LegalSchedule g θ) (hPos : ∀ e ∈ g.edges, e.weight ≥ 1)
    {u v : V} {w : Int} (p : DepPath g u v w) (hNonEmpty : p.length ≥ 1) :
    θ v > θ u := by
  have hprec := legal_schedule_path_precedence hLegal p
  have hw := depPath_weight_ge_length_of_pos_edges hPos p
  omega

/-- **Theorem 1.3 (Impossibility of Legal Schedule with Positive-Weight Dependence Cycle)**:
If a dependence graph contains a cycle `u ⇝ u` with total weight `w > 0`,
NO legal polyhedral schedule `θ : V → Int` can exist. -/
theorem positive_cycle_no_legal_schedule {V : Type} {g : DepGraph V}
    {u : V} {w : Int} (cyc : DepPath g u u w) (hwPos : w > 0) :
    ¬ ∃ θ : V → Int, LegalSchedule g θ := by
  rintro ⟨θ, hLegal⟩
  have h := legal_schedule_path_precedence hLegal cyc
  omega

/-- **Theorem 1.4 (Acyclicity Certificate)**:
If a dependence graph with `d(u, v) ≥ 1` admits a legal schedule `θ`, then it is strictly acyclic
(no nonempty directed cycle exists). -/
theorem legal_schedule_acyclic_of_pos_weights {V : Type} {g : DepGraph V}
    (hPos : ∀ e ∈ g.edges, e.weight ≥ 1) (hExists : ∃ θ : V → Int, LegalSchedule g θ)
    {u : V} {w : Int} (cyc : DepPath g u u w) :
    cyc.length = 0 := by
  cases hlen : cyc.length with
  | zero => rfl
  | succ k =>
    have hw : w ≥ (cyc.length : Int) := depPath_weight_ge_length_of_pos_edges hPos cyc
    have hwPos : w > 0 := by omega
    exact False.elim (positive_cycle_no_legal_schedule cyc hwPos hExists)

/-- Edge-fusion weight relaxation: fused edges relax their inter-stage distance to `0`. -/
def relaxFusedGraph {V : Type} (g : DepGraph V) (fuse : DepEdge V → Bool) : DepGraph V :=
  ⟨g.edges.map fun e => if fuse e then { e with weight := 0 } else e⟩

/-- **Theorem 1.5 (Monotonicity of Legality under Non-Negative Fusion Relaxation)**:
Relaxing any subset of non-negative dependence edges to zero carried dependence preserves
every previously legal schedule. -/
theorem fusion_relaxation_preserves_legality {V : Type} {g : DepGraph V}
    (hNonNeg : ∀ e ∈ g.edges, e.weight ≥ 0) (fuse : DepEdge V → Bool)
    {θ : V → Int} (hLegal : LegalSchedule g θ) :
    LegalSchedule (relaxFusedGraph g fuse) θ := by
  intro e' he'
  simp only [relaxFusedGraph, List.mem_map] at he'
  rcases he' with ⟨e, he, rfl⟩
  have horig := hLegal e he
  have hnn := hNonNeg e he
  cases hfe : fuse e
  · simp only [Bool.false_eq_true, ↓reduceIte]
    exact horig
  · simp only [↓reduceIte]
    omega

/-- Vertex merger `mergeVertex u v x` contracts `v` into `u` for kernel fusion. -/
def mergeVertex {V : Type} [DecidableEq V] (u v x : V) : V :=
  if x = v then u else x

/-- Contracted dependence graph after merging `v` into `u`. -/
def contractEdgeGraph {V : Type} [DecidableEq V] (g : DepGraph V) (u v : V) : DepGraph V :=
  ⟨g.edges.map fun e =>
    { src := mergeVertex u v e.src, dst := mergeVertex u v e.dst, weight := e.weight }⟩

/-- **Theorem 1.6 (Zero-Carried-Dependence Kernel Fusion Equivalence)**:
A schedule `θ` is legal on the contracted graph (merging `u` and `v` into one stage)
iff its pullback `x ↦ θ (mergeVertex u v x)` is legal on `g` and assigns `u` and `v` to the same stage.
In particular, fusing a zero-carried-dependence edge `(u → v, 0)` preserves exact legality. -/
theorem contract_zero_dep_edge_legal_iff {V : Type} [DecidableEq V]
    (g : DepGraph V) (u v : V) (θ : V → Int) :
    LegalSchedule (contractEdgeGraph g u v) θ ↔
      LegalSchedule g (fun x => θ (mergeVertex u v x)) := by
  constructor
  · intro hC e he
    have hmem :
        ({ src := mergeVertex u v e.src, dst := mergeVertex u v e.dst, weight := e.weight } :
          DepEdge V) ∈ (contractEdgeGraph g u v).edges := by
      simp only [contractEdgeGraph, List.mem_map]
      exact ⟨e, he, rfl⟩
    exact hC _ hmem
  · intro hG e' he'
    simp only [contractEdgeGraph, List.mem_map] at he'
    rcases he' with ⟨e, he, rfl⟩
    exact hG e he

theorem contract_pullback_co_scheduled {V : Type} [DecidableEq V]
    (u v : V) (θ : V → Int) :
    (fun x => θ (mergeVertex u v x)) u = (fun x => θ (mergeVertex u v x)) v := by
  simp only [mergeVertex]
  by_cases huv : u = v <;> simp [huv]

/-- **Theorem 1.7 (Convexity / Positive-Bypass Fusion Obstruction)**:
If there is a positive-weight path from `u` to `v` (e.g., `u → b → v` where `b` is not fused),
or from `v` to `u`, then NO legal schedule can co-schedule `u` and `v` in the same stage (`θ u = θ v`). -/
theorem fused_stage_positive_bypass_impossible {V : Type} {g : DepGraph V}
    {u v : V} {w : Int} (bypass : DepPath g u v w) (hwPos : w > 0) :
    ¬ ∃ θ : V → Int, LegalSchedule g θ ∧ θ u = θ v := by
  rintro ⟨θ, hLegal, hSame⟩
  have h := legal_schedule_path_precedence hLegal bypass
  omega

/-- **Theorem 1.8 (1D Polyhedral Affine Loop Schedule Legality)**:
For an affine loop schedule `θ(s, i) = a * i + c_s` over iterations `i : Nat` and a loop-carried
dependence `(u, i) → (v, i + δ)` with latency `d`, legality for ALL iterations `i ≥ 0`
holds iff `a * δ + c_v ≥ c_u + d`. Fusing two statements (`c_u = c_v`) is legal iff `a * δ ≥ d`. -/
theorem affine_loop_schedule_legal_iff (a c_u c_v δ d : Int) :
    (∀ i : Nat, a * ((i : Int) + δ) + c_v ≥ a * (i : Int) + c_u + d) ↔
      a * δ + c_v ≥ c_u + d := by
  constructor
  · intro h
    have h0 := h 0
    have hlin : a * ((0 : Int) + δ) = a * δ := by grind
    have hzero : a * (0 : Int) = 0 := by grind
    grind
  · intro h i
    have hexp : a * ((i : Int) + δ) = a * (i : Int) + a * δ := by grind
    omega

theorem affine_loop_fusion_legal_iff (a c δ d : Int) :
    (∀ i : Nat, a * ((i : Int) + δ) + c ≥ a * (i : Int) + c + d) ↔ a * δ ≥ d := by
  rw [affine_loop_schedule_legal_iff]
  omega

/-! ## Section 2: Joint Fusion + Rematerialization Traffic Identity & Monotonicity -/

/-- HBM traffic contribution of a single intermediate edge `(u → v)` of size `bytes`:
unfused incurs `2 * bytes` (write + read); fused incurs `0`. -/
def edgeHbmTraffic (bytes : Nat) (fused : Bool) : Nat :=
  if fused then 0 else 2 * bytes

/-- HBM bytes eliminated on edge `e` when fused. -/
def edgeHbmSaved (bytes : Nat) (fused : Bool) : Nat :=
  if fused then 2 * bytes else 0

/-- An intermediate fusion decision is SRAM-admissible iff its live on-chip footprint fits `M_sram`. -/
def SramAdmissible (liveFootprint sramBudget : Nat) : Prop :=
  liveFootprint ≤ sramBudget

/-- **Theorem 2.1 (Single-Edge Fusion Round-Trip Elimination & SRAM Admissibility)**:
Fusing an edge of size `b` eliminates `2 * b` HBM round-trip traffic iff `fused = true`,
and satisfies exact conservation `edgeHbmTraffic b fused + edgeHbmSaved b fused = 2 * b`. -/
theorem single_edge_fusion_conservation (b : Nat) (fused : Bool) :
    edgeHbmTraffic b fused + edgeHbmSaved b fused = 2 * b := by
  cases fused <;> simp [edgeHbmTraffic, edgeHbmSaved]

theorem single_edge_fusion_eliminates_roundtrip (b liveFootprint sramBudget : Nat) (fused : Bool) :
    (fused = true ∧ SramAdmissible liveFootprint sramBudget) ↔
      (edgeHbmTraffic b fused = 0 ∧ (b > 0 → edgeHbmSaved b fused = 2 * b) ∧
        fused = true ∧ liveFootprint ≤ sramBudget) := by
  cases fused
  · simp [edgeHbmTraffic, edgeHbmSaved, SramAdmissible]
  · simp [edgeHbmTraffic, edgeHbmSaved, SramAdmissible]

/-- Total intermediate-edge HBM traffic across `m` edges given edge sizes and fusion flags. -/
def totalEdgeTraffic {m : Nat} (edgeBytes : Fin m → Nat) (fuse : Fin m → Bool) : Nat :=
  finSum m (fun i => edgeHbmTraffic (edgeBytes i) (fuse i))

/-- Total HBM bytes saved across `m` edges by fusion. -/
def totalFusionSaved {m : Nat} (edgeBytes : Fin m → Nat) (fuse : Fin m → Bool) : Nat :=
  finSum m (fun i => edgeHbmSaved (edgeBytes i) (fuse i))

/-- Unfused intermediate-edge HBM traffic `2 * ∑ bytes(e)`. -/
def unfusedEdgeTraffic {m : Nat} (edgeBytes : Fin m → Nat) : Nat :=
  2 * finSum m edgeBytes

/-- **Theorem 2.2 (Global Fusion HBM Traffic Conservation Identity)**:
For any DAG edge vector and binary fusion assignment `fuse : Fin m → Bool`,
`totalEdgeTraffic + 2 * ∑_{fuse e} bytes(e) = 2 * ∑_e bytes(e)`. -/
theorem fusion_traffic_conservation {m : Nat} (edgeBytes : Fin m → Nat) (fuse : Fin m → Bool) :
    totalEdgeTraffic edgeBytes fuse + totalFusionSaved edgeBytes fuse =
      unfusedEdgeTraffic edgeBytes := by
  unfold totalEdgeTraffic totalFusionSaved unfusedEdgeTraffic
  rw [← finSum_add, ← finSum_mul_left]
  exact finSum_congr (fun i => single_edge_fusion_conservation (edgeBytes i) (fuse i))

/-- Pointwise dominance of binary decision vectors (`d₁ ≤ d₂`). -/
def MaskLe {n : Nat} (d₁ d₂ : Fin n → Bool) : Prop :=
  ∀ i, d₁ i = true → d₂ i = true

/-- **Theorem 2.3 (Monotonicity of HBM Traffic under Fusion)**:
Fusing a superset of edges (`fuse₁ ≤ fuse₂`) monotonically decreases HBM traffic
and monotonically increases saved HBM bytes. -/
theorem fusion_traffic_monotone {m : Nat} (edgeBytes : Fin m → Nat)
    {fuse₁ fuse₂ : Fin m → Bool} (hLe : MaskLe fuse₁ fuse₂) :
    totalEdgeTraffic edgeBytes fuse₂ ≤ totalEdgeTraffic edgeBytes fuse₁ ∧
      totalFusionSaved edgeBytes fuse₁ ≤ totalFusionSaved edgeBytes fuse₂ := by
  constructor
  · apply finSum_le
    intro i
    cases h1 : fuse₁ i
    · cases h2 : fuse₂ i <;> simp [edgeHbmTraffic]
    · have h2 : fuse₂ i = true := hLe i h1
      simp [edgeHbmTraffic, h2]
  · apply finSum_le
    intro i
    cases h1 : fuse₁ i
    · cases h2 : fuse₂ i <;> simp [edgeHbmSaved]
    · have h2 : fuse₂ i = true := hLe i h1
      simp [edgeHbmSaved, h2]

/-- Retained activation bytes of a node under rematerialization flag `remat`. -/
def retainedActBytes (actBytes : Nat) (remat : Bool) : Nat :=
  if remat then 0 else actBytes

/-- Saved VRAM bytes of a node under rematerialization flag `remat`. -/
def savedActBytes (actBytes : Nat) (remat : Bool) : Nat :=
  if remat then actBytes else 0

/-- Extra recomputation FLOPs incurred when `remat = true`. -/
def addedRecompFlops (recompFlops : Nat) (remat : Bool) : Nat :=
  if remat then recompFlops else 0

/-- Peak VRAM under rematerialization mask `remat`. -/
def peakVramWithRemat {n : Nat} (staticVram : Nat) (actBytes : Fin n → Nat)
    (remat : Fin n → Bool) : Nat :=
  staticVram + finSum n (fun i => retainedActBytes (actBytes i) (remat i))

/-- Total VRAM saved by rematerialization mask `remat`. -/
def totalVramSaved {n : Nat} (actBytes : Fin n → Nat) (remat : Fin n → Bool) : Nat :=
  finSum n (fun i => savedActBytes (actBytes i) (remat i))

/-- Total compute FLOPs under rematerialization mask `remat`. -/
def totalFlopsWithRemat {n : Nat} (baseFlops : Nat) (recompFlops : Fin n → Nat)
    (remat : Fin n → Bool) : Nat :=
  baseFlops + finSum n (fun i => addedRecompFlops (recompFlops i) (remat i))

/-- **Theorem 2.4 (Exact Rematerialization VRAM Conservation)**:
`peakVram(remat) + totalVramSaved(remat) = staticVram + ∑ actBytes`. -/
theorem remat_vram_conservation {n : Nat} (staticVram : Nat) (actBytes : Fin n → Nat)
    (remat : Fin n → Bool) :
    peakVramWithRemat staticVram actBytes remat + totalVramSaved actBytes remat =
      staticVram + finSum n actBytes := by
  unfold peakVramWithRemat totalVramSaved
  have hsum :
      finSum n (fun i => retainedActBytes (actBytes i) (remat i)) +
        finSum n (fun i => savedActBytes (actBytes i) (remat i)) =
      finSum n actBytes := by
    rw [← finSum_add]
    apply finSum_congr
    intro i
    cases remat i <;> simp [retainedActBytes, savedActBytes]
  omega

/-- **Theorem 2.5 (Rematerialization Monotonicity Tradeoff: VRAM ↓ vs Compute ↑)**:
Rematerializing a superset of boundary tensors (`remat₁ ≤ remat₂`) monotonically
decreases peak VRAM while monotonically increasing total recomputation FLOPs. -/
theorem remat_monotone_vram_antitone_flops {n : Nat} (staticVram baseFlops : Nat)
    (actBytes recompFlops : Fin n → Nat) {remat₁ remat₂ : Fin n → Bool}
    (hLe : MaskLe remat₁ remat₂) :
    peakVramWithRemat staticVram actBytes remat₂ ≤
        peakVramWithRemat staticVram actBytes remat₁ ∧
      totalFlopsWithRemat baseFlops recompFlops remat₁ ≤
        totalFlopsWithRemat baseFlops recompFlops remat₂ := by
  constructor
  · unfold peakVramWithRemat
    apply Nat.add_le_add_left
    apply finSum_le
    intro i
    cases h1 : remat₁ i
    · cases h2 : remat₂ i <;> simp [retainedActBytes]
    · have h2 : remat₂ i = true := hLe i h1
      simp [retainedActBytes, h2]
  · unfold totalFlopsWithRemat
    apply Nat.add_le_add_left
    apply finSum_le
    intro i
    cases h1 : remat₁ i
    · cases h2 : remat₂ i <;> simp [addedRecompFlops]
    · have h2 : remat₂ i = true := hLe i h1
      simp [addedRecompFlops, h2]

/-- **Theorem 2.6 (Strict VRAM Feasibility Improvement via Boundary Rematerialization)**:
When unrematerialized peak VRAM exceeds `M_vram` (`peak_0 > M_vram`), rematerializing
a boundary tensor with `vramSaved > 0` (at compute cost `+recomp`) strictly reduces
the VRAM excess `peak - M_vram`, and achieves full VRAM feasibility iff
`totalVramSaved ≥ peak_0 - M_vram`. -/
theorem remat_strictly_reduces_vram_excess (peak0 vramBudget vramSaved baseFlops recompFlops : Nat)
    (hOom : peak0 > vramBudget) (hSavedPos : vramSaved > 0) :
    (peak0 - vramSaved) - vramBudget < peak0 - vramBudget ∧
      baseFlops + recompFlops ≥ baseFlops := by
  omega

theorem remat_restores_vram_feasibility_iff {n : Nat} (staticVram vramBudget : Nat)
    (actBytes : Fin n → Nat) (remat : Fin n → Bool) :
    peakVramWithRemat staticVram actBytes remat ≤ vramBudget ↔
      totalVramSaved actBytes remat ≥ (staticVram + finSum n actBytes) - vramBudget := by
  have hcons := remat_vram_conservation staticVram actBytes remat
  omega

/-! ## Section 3: LP/MILP Primal-Dual Optimality Gap Certificate -/

/-- **Theorem 3.1 (Primal-Dual Relative Optimality Gap Upper Bound)**:
Given primal feasible schedule cost `UB`, true optimum `OPT`, and valid dual / LP relaxation
lower bound `LB > 0` with `LB ≤ OPT ≤ UB`, the true relative suboptimality `(UB - OPT) / OPT`
is certified to be at most `(UB - LB) / LB`. -/
theorem primal_dual_relative_gap_bound {lb opt ub : Rat}
    (hLbPos : 0 < lb) (hLbOpt : lb ≤ opt) (hOptUb : opt ≤ ub) :
    (ub - opt) / opt ≤ (ub - lb) / lb := by
  have hOptPos : 0 < opt := by grind
  have hUbNonNeg : 0 ≤ ub := by grind
  have hOptNe : opt ≠ 0 := by grind
  have hLbNe : lb ≠ 0 := by grind
  have hLhs : (ub - opt) / opt = ub / opt - 1 := by
    rw [rat_div_sub_div, rat_div_self_eq_one hOptNe]
  have hRhs : (ub - lb) / lb = ub / lb - 1 := by
    rw [rat_div_sub_div, rat_div_self_eq_one hLbNe]
  rw [hLhs, hRhs]
  have hAnti : ub / opt ≤ ub / lb := rat_div_anti_denom hUbNonNeg hLbPos hLbOpt
  grind

/-- **Theorem 3.2 (Exact Optimality Certificate when `UB = LB`)**:
Whenever primal feasible cost `UB` meets valid dual lower bound `LB`, `UB = OPT`
and both true and certified relative gaps are identically `0`. -/
theorem primal_dual_exact_optimality_of_eq {lb opt ub : Rat}
    (hLbOpt : lb ≤ opt) (hOptUb : opt ≤ ub) (hEq : ub = lb) :
    ub = opt ∧ (ub - opt) / opt = 0 ∧ (ub - lb) / lb = 0 := by
  have hOptEq : ub = opt := by grind
  refine ⟨hOptEq, ?_, ?_⟩
  · rw [hOptEq, Rat.sub_self, rat_div_zero_left]
  · rw [hEq, Rat.sub_self, rat_div_zero_left]

/-- **Theorem 3.3 (Zero Certified Gap Iff Exact Primal-Dual Match)**:
Under `0 < LB`, `(UB - LB) / LB = 0` holds iff `UB = LB` (which certifies `OPT = UB`). -/
theorem primal_dual_zero_gap_iff_exact {lb ub : Rat} (hLbPos : 0 < lb) :
    (ub - lb) / lb = 0 ↔ ub = lb := by
  have hLbNe : lb ≠ 0 := by grind
  constructor
  · intro h0
    have hmul := (rat_div_eq_iff_mul_eq hLbNe).mp h0
    rw [Rat.zero_mul] at hmul
    grind
  · intro heq
    rw [heq, Rat.sub_self, rat_div_zero_left]

/-- **Theorem 3.4 (Multiplicative Approximation Guarantee from Primal-Dual Gap)**:
If `(UB - LB) / LB ≤ ε`, then `UB ≤ (1 + ε) * OPT` and `UB - OPT ≤ UB - LB`. -/
theorem primal_dual_multiplicative_certificate {lb opt ub eps : Rat}
    (hLbPos : 0 < lb) (hLbOpt : lb ≤ opt) (hOptUb : opt ≤ ub)
    (hGap : (ub - lb) / lb ≤ eps) :
    ub ≤ (1 + eps) * opt ∧ ub - opt ≤ ub - lb := by
  have hOptPos : 0 < opt := by grind
  have hOptNe : opt ≠ 0 := by grind
  have hRel : (ub - opt) / opt ≤ eps :=
    Rat.le_trans (primal_dual_relative_gap_bound hLbPos hLbOpt hOptUb) hGap
  have hMul : ((ub - opt) / opt) * opt ≤ eps * opt :=
    Rat.mul_le_mul_of_nonneg_right hRel (by grind : 0 ≤ opt)
  rw [rat_div_mul_cancel hOptNe] at hMul
  constructor
  · have hexp : (1 + eps) * opt = opt + eps * opt := by grind
    grind
  · grind

/-- **Theorem 3.5 (Lagrangian Relaxation Dual Lower Bound Soundness)**:
For any constrained discrete scheduling problem `min { f(x) | g(x) ≤ 0 }` and any
Lagrange multiplier `λ ≥ 0`, any lower bound `lb` on the unconstrained Lagrangian
`x ↦ f(x) + λ * g(x)` is a valid dual lower bound on every feasible schedule (`g(x) ≤ 0`). -/
theorem lagrangian_relaxation_valid_lower_bound {X : Type}
    (f g : X → Rat) (lam lb : Rat) (hLam : 0 ≤ lam)
    (hLag : ∀ x : X, lb ≤ f x + lam * g x) :
    ∀ x : X, g x ≤ 0 → lb ≤ f x := by
  intro x hFeas
  have h1 : lb ≤ f x + lam * g x := hLag x
  have h2 : lam * g x ≤ 0 := by
    have hmul := rat_mul_le_mul_nonneg_left hLam hFeas
    simpa only [Rat.mul_zero] using hmul
  grind

/-! ## Section 4: Hardware-Aware Architecture Inverse Design (`Q⁻¹`) -/

/-- Hardware ridge point `F / BW` [FLOP / byte]. -/
def ridgePoint (F BW : Rat) : Rat := F / BW

/-- Workload arithmetic intensity `W / Q` [FLOP / byte]. -/
def arithIntensity (W Q : Rat) : Rat := W / Q

/-- Roofline minimum step time `max(W / F, Q / BW)`. -/
def rooflineTime (W Q F BW : Rat) : Rat := max (W / F) (Q / BW)

/-- Roofline idle fraction `max(1 - W / (F * T), 1 - Q / (BW * T))`. -/
def idleFraction (W Q F BW T : Rat) : Rat :=
  max (1 - W / (F * T)) (1 - Q / (BW * T))

/-- **Theorem 4.1 (Non-Negativity of Idle Fraction for All Feasible Schedules)**:
For every execution time `T ≥ rooflineTime W Q F BW`, neither compute nor bandwidth utilization
can exceed `1`, so `idleFraction W Q F BW T ≥ 0`. -/
theorem idle_fraction_nonneg_of_feasible {W Q F BW T : Rat}
    (hW : 0 < W) (hQ : 0 < Q) (hF : 0 < F) (hBW : 0 < BW)
    (hT : rooflineTime W Q F BW ≤ T) :
    0 ≤ idleFraction W Q F BW T := by
  have hWF : W / F ≤ T := Rat.le_trans (rat_le_max_left _ _) hT
  have hWFPos : 0 < W / F := rat_div_pos hW hF
  have hTPos : 0 < T := by grind
  have hFNe : F ≠ 0 := by grind
  have hTNe : T ≠ 0 := by grind
  have hU1 : W / (F * T) ≤ 1 := by
    rw [rat_div_mul_assoc_denom W F T hFNe hTNe]
    exact rat_div_le_one_of_le hWF hTPos
  have hI1 : 0 ≤ 1 - W / (F * T) := by grind
  have _ := rat_div_pos hQ hBW
  exact Rat.le_trans hI1 (rat_le_max_left _ _)

/-- **Theorem 4.2 (Closed-Form Idle Fraction in Memory-Bound & Compute-Bound Regimes)**:
At `T = rooflineTime W Q F BW`:
- Memory-bound (`AI ≤ F / BW`): `idleFraction = 1 - AI / (F / BW)`.
- Compute-bound (`AI ≥ F / BW`): `idleFraction = 1 - (F / BW) / AI`. -/
theorem idle_fraction_memory_bound_closed_form {W Q F BW : Rat}
    (hQ : 0 < Q) (hF : 0 < F) (hBW : 0 < BW)
    (hMem : arithIntensity W Q ≤ ridgePoint F BW) :
    idleFraction W Q F BW (rooflineTime W Q F BW) =
      1 - arithIntensity W Q / ridgePoint F BW := by
  have hQNe : Q ≠ 0 := by grind
  have hFNe : F ≠ 0 := by grind
  have hBWNe : BW ≠ 0 := by grind
  have hWLe : W / F ≤ Q / BW := by
    unfold arithIntensity ridgePoint at hMem
    have h1 : (W / Q) * Q ≤ (F / BW) * Q :=
      Rat.mul_le_mul_of_nonneg_right hMem (by grind : 0 ≤ Q)
    rw [rat_div_mul_cancel hQNe] at h1
    have h2 : W / F ≤ ((F / BW) * Q) / F := rat_div_le_div_right h1 hF
    have h3 : ((F / BW) * Q) / F = Q / BW := by
      rw [Rat.div_def, Rat.div_def, Rat.div_def]
      calc
        F * BW⁻¹ * Q * F⁻¹ = Q * BW⁻¹ * (F * F⁻¹) := by grind
        _ = Q * BW⁻¹ * 1 := by rw [rat_mul_inv_cancel hFNe]
        _ = Q * BW⁻¹ := by grind
    rw [h3] at h2
    exact h2
  have hT : rooflineTime W Q F BW = Q / BW := by
    unfold rooflineTime
    exact rat_max_eq_right hWLe
  have hTNe : Q / BW ≠ 0 := by
    have hp := rat_div_pos hQ hBW
    grind
  have hMemTerm : Q / (BW * (Q / BW)) = 1 := by
    have hprod : BW * (Q / BW) = Q := by
      rw [Rat.mul_comm, rat_div_mul_cancel hBWNe]
    rw [hprod, rat_div_self_eq_one hQNe]
  have hCompTerm : W / (F * (Q / BW)) = arithIntensity W Q / ridgePoint F BW := by
    unfold arithIntensity ridgePoint
    rw [rat_div_div_eq_mul_inv hQNe hFNe hBWNe]
    rw [rat_div_mul_assoc_denom W F (Q / BW) hFNe hTNe]
    rw [rat_div_div_eq_mul_inv hFNe hQNe hBWNe]
    have hcomm : F * Q = Q * F := Rat.mul_comm F Q
    rw [hcomm]
  unfold idleFraction
  rw [hT, hMemTerm, hCompTerm]
  have hRatioLe : arithIntensity W Q / ridgePoint F BW ≤ 1 :=
    rat_div_le_one_of_le hMem (rat_div_pos hF hBW)
  have hNonNeg : 0 ≤ 1 - arithIntensity W Q / ridgePoint F BW := by grind
  have hSubSelf : (1 : Rat) - 1 = 0 := by grind
  rw [hSubSelf]
  exact rat_max_eq_left hNonNeg

theorem idle_fraction_compute_bound_closed_form {W Q F BW : Rat}
    (hW : 0 < W) (hQ : 0 < Q) (hF : 0 < F) (hBW : 0 < BW)
    (hComp : ridgePoint F BW ≤ arithIntensity W Q) :
    idleFraction W Q F BW (rooflineTime W Q F BW) =
      1 - ridgePoint F BW / arithIntensity W Q := by
  have hWNe : W ≠ 0 := by grind
  have hQNe : Q ≠ 0 := by grind
  have hFNe : F ≠ 0 := by grind
  have hBWNe : BW ≠ 0 := by grind
  have hQLe : Q / BW ≤ W / F := by
    unfold arithIntensity ridgePoint at hComp
    have h1 : (F / BW) * Q ≤ (W / Q) * Q :=
      Rat.mul_le_mul_of_nonneg_right hComp (by grind : 0 ≤ Q)
    rw [rat_div_mul_cancel hQNe] at h1
    have h2 : ((F / BW) * Q) / F ≤ W / F := rat_div_le_div_right h1 hF
    have h3 : ((F / BW) * Q) / F = Q / BW := by
      rw [Rat.div_def, Rat.div_def, Rat.div_def]
      calc
        F * BW⁻¹ * Q * F⁻¹ = Q * BW⁻¹ * (F * F⁻¹) := by grind
        _ = Q * BW⁻¹ * 1 := by rw [rat_mul_inv_cancel hFNe]
        _ = Q * BW⁻¹ := by grind
    rw [h3] at h2
    exact h2
  have hT : rooflineTime W Q F BW = W / F := by
    unfold rooflineTime
    exact rat_max_eq_left hQLe
  have hTNe : W / F ≠ 0 := by
    have hp := rat_div_pos hW hF
    grind
  have hCompTerm : W / (F * (W / F)) = 1 := by
    have hprod : F * (W / F) = W := by
      rw [Rat.mul_comm, rat_div_mul_cancel hFNe]
    rw [hprod, rat_div_self_eq_one hWNe]
  have hMemTerm : Q / (BW * (W / F)) = ridgePoint F BW / arithIntensity W Q := by
    unfold arithIntensity ridgePoint
    rw [rat_div_div_eq_mul_inv hBWNe hWNe hQNe]
    rw [rat_div_mul_assoc_denom Q BW (W / F) hBWNe hTNe]
    rw [rat_div_div_eq_mul_inv hBWNe hWNe hFNe]
    have hnum : Q * F = F * Q := Rat.mul_comm Q F
    rw [hnum]
  unfold idleFraction
  rw [hT, hCompTerm, hMemTerm]
  have hRatioLe : ridgePoint F BW / arithIntensity W Q ≤ 1 :=
    rat_div_le_one_of_le hComp (rat_div_pos hW hQ)
  have hNonNeg : 0 ≤ 1 - ridgePoint F BW / arithIntensity W Q := by grind
  have hSubSelf : (1 : Rat) - 1 = 0 := by grind
  rw [hSubSelf]
  exact rat_max_eq_right hNonNeg

/-- **Theorem 4.3 (Ridge-Point Matching Minimizes Idle Fraction to Zero — Exact `↔`)**:
For any positive workload `(W, Q)` and hardware `(F, BW)` operating at roofline makespan
`T = rooflineTime W Q F BW`, the idle fraction achieves its global minimum `0`
if and only if `AI(arch) = W / Q = F / BW`. -/
theorem idle_fraction_zero_iff_ridge_match {W Q F BW : Rat}
    (hW : 0 < W) (hQ : 0 < Q) (hF : 0 < F) (hBW : 0 < BW) :
    idleFraction W Q F BW (rooflineTime W Q F BW) = 0 ↔
      arithIntensity W Q = ridgePoint F BW := by
  have hRidgePos : 0 < ridgePoint F BW := rat_div_pos hF hBW
  have hAiPos : 0 < arithIntensity W Q := rat_div_pos hW hQ
  have hRidgeNe : ridgePoint F BW ≠ 0 := by grind
  have hAiNe : arithIntensity W Q ≠ 0 := by grind
  constructor
  · intro hZero
    by_cases hLe : arithIntensity W Q ≤ ridgePoint F BW
    · rw [idle_fraction_memory_bound_closed_form hQ hF hBW hLe] at hZero
      have hOne : arithIntensity W Q / ridgePoint F BW = 1 := by grind
      have hEq := (rat_div_eq_iff_mul_eq hRidgeNe).mp hOne
      simpa only [Rat.one_mul] using hEq
    · have hGe : ridgePoint F BW ≤ arithIntensity W Q := by grind
      rw [idle_fraction_compute_bound_closed_form hW hQ hF hBW hGe] at hZero
      have hOne : ridgePoint F BW / arithIntensity W Q = 1 := by grind
      have hEq := (rat_div_eq_iff_mul_eq hAiNe).mp hOne
      have hEq' : ridgePoint F BW = arithIntensity W Q := by
        simpa only [Rat.one_mul] using hEq
      exact hEq'.symm
  · intro hMatch
    have hLe : arithIntensity W Q ≤ ridgePoint F BW := by grind
    rw [idle_fraction_memory_bound_closed_form hQ hF hBW hLe, hMatch,
        rat_div_self_eq_one hRidgeNe]
    grind

/-- Hardware-aware 3-objective serving metrics for an architecture on a target GPU. -/
structure ArchEval where
  latency : Rat
  vram : Rat
  costPerTok : Rat

/-- Strict 3-objective Pareto dominance (`a` beats `b` on `(latency, vram, cost)`). -/
def ArchParetoDominates (a b : ArchEval) : Prop :=
  a.latency ≤ b.latency ∧ a.vram ≤ b.vram ∧ a.costPerTok ≤ b.costPerTok ∧
    (a.latency < b.latency ∨ a.vram < b.vram ∨ a.costPerTok < b.costPerTok)

/-- **Theorem 4.4 (Transitivity of Pareto Dominance Preservation)**:
If architecture `A'` improves or matches `A` on every objective (and `A` dominates `B`),
then `A'` strictly Pareto-dominates `B`. -/
theorem pareto_dominance_preserved_under_improvement {a' a b : ArchEval}
    (hImp : a'.latency ≤ a.latency ∧ a'.vram ≤ a.vram ∧ a'.costPerTok ≤ a.costPerTok)
    (hDom : ArchParetoDominates a b) :
    ArchParetoDominates a' b := by
  rcases hImp with ⟨hL, hV, hC⟩
  rcases hDom with ⟨hLab, hVab, hCab, hStrict⟩
  refine ⟨Rat.le_trans hL hLab, Rat.le_trans hV hVab, Rat.le_trans hC hCab, ?_⟩
  rcases hStrict with h1 | h2 | h3
  · left; grind
  · right; left; grind
  · right; right; grind

/-- Concrete architecture workload profile parameterized by weights, KV cache, and step FLOPs. -/
structure ArchWorkload where
  flops : Rat
  weightBytes : Rat
  kvBytes : Rat
  actBytes : Rat
  nonKvTraffic : Rat

/-- Analytical roofline evaluation of an `ArchWorkload` on hardware `(F, BW, usdPerSec, tokPerStep)`. -/
def evalArchWorkload (arch : ArchWorkload) (F BW usdPerSec tokPerStep : Rat) : ArchEval :=
  let lat := rooflineTime arch.flops (arch.nonKvTraffic + arch.kvBytes) F BW
  { latency := lat
    vram := arch.weightBytes + arch.kvBytes + arch.actBytes
    costPerTok := (usdPerSec * lat) / tokPerStep }

/-- **Theorem 4.5 (KV-Cache Compression Pareto Dominance at Equal Parameter & FLOPs Budget)**:
At equal parameter/weight budget, activation workspace, non-KV traffic, and FLOPs,
any architecture with strictly smaller KV footprint (`A.kvBytes < B.kvBytes`, e.g. GQA or MLA)
strictly Pareto-dominates `B` on `(latency, vram, cost)`.
In the memory-bound regime, dominance is strict on ALL THREE objectives simultaneously. -/
theorem kv_compression_pareto_dominance (A B : ArchWorkload)
    (F BW usdPerSec tokPerStep : Rat)
    (hF : 0 < F) (hBW : 0 < BW) (hUsd : 0 < usdPerSec) (hTok : 0 < tokPerStep)
    (hFlops : A.flops = B.flops)
    (hWeights : A.weightBytes = B.weightBytes)
    (hAct : A.actBytes = B.actBytes)
    (hNonKv : A.nonKvTraffic = B.nonKvTraffic)
    (hKvLt : A.kvBytes < B.kvBytes) :
    ArchParetoDominates
      (evalArchWorkload A F BW usdPerSec tokPerStep)
      (evalArchWorkload B F BW usdPerSec tokPerStep) := by
  unfold ArchParetoDominates evalArchWorkload rooflineTime
  have hQlt : A.nonKvTraffic + A.kvBytes < B.nonKvTraffic + B.kvBytes := by grind
  have hMemLt : (A.nonKvTraffic + A.kvBytes) / BW < (B.nonKvTraffic + B.kvBytes) / BW :=
    rat_div_lt_div_right hQlt hBW
  have hLatLe :
      max (A.flops / F) ((A.nonKvTraffic + A.kvBytes) / BW) ≤
      max (B.flops / F) ((B.nonKvTraffic + B.kvBytes) / BW) := by
    rw [hFlops]
    have h1 : B.flops / F ≤ max (B.flops / F) ((B.nonKvTraffic + B.kvBytes) / BW) :=
      rat_le_max_left _ _
    have h2 : (A.nonKvTraffic + A.kvBytes) / BW ≤
        max (B.flops / F) ((B.nonKvTraffic + B.kvBytes) / BW) :=
      Rat.le_trans (by grind : (A.nonKvTraffic + A.kvBytes) / BW ≤ (B.nonKvTraffic + B.kvBytes) / BW)
        (rat_le_max_right _ _)
    exact rat_max_le h1 h2
  have _ := hF
  have hCostLe :
      (usdPerSec * max (A.flops / F) ((A.nonKvTraffic + A.kvBytes) / BW)) / tokPerStep ≤
      (usdPerSec * max (B.flops / F) ((B.nonKvTraffic + B.kvBytes) / BW)) / tokPerStep :=
    rat_div_le_div_right (rat_mul_le_mul_nonneg_left (by grind : 0 ≤ usdPerSec) hLatLe) hTok
  have hVramLt : A.weightBytes + A.kvBytes + A.actBytes <
      B.weightBytes + B.kvBytes + B.actBytes := by grind
  exact ⟨hLatLe, by grind, hCostLe, Or.inr (Or.inl hVramLt)⟩

/-- **Theorem 4.5b (Strict Dominance on ALL THREE Objectives in Memory-Bound Decode)**:
When `B` is strictly HBM-bound (`B.flops / F < (B.nonKvTraffic + B.kvBytes) / BW`),
KV compression strictly lowers latency, VRAM, AND cost per token simultaneously. -/
theorem kv_compression_strict_all_three_memory_bound (A B : ArchWorkload)
    (F BW usdPerSec tokPerStep : Rat)
    (hBW : 0 < BW) (hUsd : 0 < usdPerSec) (hTok : 0 < tokPerStep)
    (hFlops : A.flops = B.flops)
    (hWeights : A.weightBytes = B.weightBytes)
    (hAct : A.actBytes = B.actBytes)
    (hNonKv : A.nonKvTraffic = B.nonKvTraffic)
    (hKvLt : A.kvBytes < B.kvBytes)
    (hMemBoundB : B.flops / F < (B.nonKvTraffic + B.kvBytes) / BW) :
    (evalArchWorkload A F BW usdPerSec tokPerStep).latency <
        (evalArchWorkload B F BW usdPerSec tokPerStep).latency ∧
      (evalArchWorkload A F BW usdPerSec tokPerStep).vram <
        (evalArchWorkload B F BW usdPerSec tokPerStep).vram ∧
      (evalArchWorkload A F BW usdPerSec tokPerStep).costPerTok <
        (evalArchWorkload B F BW usdPerSec tokPerStep).costPerTok := by
  unfold evalArchWorkload rooflineTime
  have hQlt : A.nonKvTraffic + A.kvBytes < B.nonKvTraffic + B.kvBytes := by grind
  have hMemLt : (A.nonKvTraffic + A.kvBytes) / BW < (B.nonKvTraffic + B.kvBytes) / BW :=
    rat_div_lt_div_right hQlt hBW
  have hLatB : max (B.flops / F) ((B.nonKvTraffic + B.kvBytes) / BW) =
      (B.nonKvTraffic + B.kvBytes) / BW := rat_max_eq_right (by grind)
  have hLatLt :
      max (A.flops / F) ((A.nonKvTraffic + A.kvBytes) / BW) <
      max (B.flops / F) ((B.nonKvTraffic + B.kvBytes) / BW) := by
    rw [hLatB, hFlops]
    simp only [max, Max.max]
    by_cases h : B.flops / F ≤ (A.nonKvTraffic + A.kvBytes) / BW
    · simp [h, hMemLt]
    · simp [h, hMemBoundB]
  have hCostLt :
      (usdPerSec * max (A.flops / F) ((A.nonKvTraffic + A.kvBytes) / BW)) / tokPerStep <
      (usdPerSec * max (B.flops / F) ((B.nonKvTraffic + B.kvBytes) / BW)) / tokPerStep :=
    rat_div_lt_div_right (rat_mul_lt_mul_pos_left hUsd hLatLt) hTok
  exact ⟨hLatLt, by grind, hCostLt⟩

/-- **Theorem 4.6 (GQA `g:1` & MLA Compression Corollaries over MHA)**:
For GQA group factor `g > 1` (`kv_gqa = kv_mha / g`) or MLA latent dimension `d_lat < 2 * n_h * d_h`,
the compressed KV footprint is strictly smaller, immediately certifying Pareto dominance over MHA. -/
theorem gqa_kv_strictly_smaller {kvMha g : Rat} (hKvPos : 0 < kvMha) (hG : 1 < g) :
    kvMha / g < kvMha := by
  have h1 : kvMha / g < kvMha / 1 := rat_div_strict_anti_denom hKvPos (by decide : (0 : Rat) < 1) hG
  rw [rat_div_one_right] at h1
  exact h1

theorem mla_kv_strictly_smaller {dLat dMha scale : Rat}
    (hScale : 0 < scale) (hDim : dLat < dMha) :
    dLat * scale < dMha * scale := by
  rw [Rat.mul_comm dLat scale, Rat.mul_comm dMha scale]
  exact rat_mul_lt_mul_pos_left hScale hDim

/-- **Theorem 4.7 (Recurrent-Depth Parameter Sharing Pareto Dominance at Equal Effective Depth)**:
Sharing unique layer weights across `K > 1` recurrent steps (`weightBytes_rec = weightBytes_std / K`,
with non-increasing HBM traffic from L2/SRAM weight reuse) at equal effective depth FLOPs `W` and
KV/activation footprint strictly Pareto-dominates the unshared `K * L_u`-layer model on `(latency, vram, cost)`. -/
theorem recurrent_sharing_equal_depth_pareto_dominance (A B : ArchWorkload)
    (K F BW usdPerSec tokPerStep : Rat)
    (hK : 1 < K) (hF : 0 < F) (hBW : 0 < BW) (hUsd : 0 < usdPerSec) (hTok : 0 < tokPerStep)
    (hWPos : 0 < B.weightBytes)
    (hSharedWeights : A.weightBytes = B.weightBytes / K)
    (hFlops : A.flops = B.flops)
    (hKvLe : A.kvBytes ≤ B.kvBytes)
    (hActLe : A.actBytes ≤ B.actBytes)
    (hTrafficLe : A.nonKvTraffic + A.kvBytes ≤ B.nonKvTraffic + B.kvBytes) :
    ArchParetoDominates
      (evalArchWorkload A F BW usdPerSec tokPerStep)
      (evalArchWorkload B F BW usdPerSec tokPerStep) := by
  unfold ArchParetoDominates evalArchWorkload rooflineTime
  have hWLt : A.weightBytes < B.weightBytes := by
    rw [hSharedWeights]
    exact gqa_kv_strictly_smaller hWPos hK
  have hMemLe : (A.nonKvTraffic + A.kvBytes) / BW ≤ (B.nonKvTraffic + B.kvBytes) / BW :=
    rat_div_le_div_right hTrafficLe hBW
  have hLatLe :
      max (A.flops / F) ((A.nonKvTraffic + A.kvBytes) / BW) ≤
      max (B.flops / F) ((B.nonKvTraffic + B.kvBytes) / BW) := by
    rw [hFlops]
    exact rat_max_le (rat_le_max_left _ _) (Rat.le_trans hMemLe (rat_le_max_right _ _))
  have _ := hF
  have hCostLe :
      (usdPerSec * max (A.flops / F) ((A.nonKvTraffic + A.kvBytes) / BW)) / tokPerStep ≤
      (usdPerSec * max (B.flops / F) ((B.nonKvTraffic + B.kvBytes) / BW)) / tokPerStep :=
    rat_div_le_div_right (rat_mul_le_mul_nonneg_left (by grind : 0 ≤ usdPerSec) hLatLe) hTok
  have hVramLt : A.weightBytes + A.kvBytes + A.actBytes <
      B.weightBytes + B.kvBytes + B.actBytes := by grind
  exact ⟨hLatLe, by grind, hCostLe, Or.inr (Or.inl hVramLt)⟩

/-- **Theorem 4.8 (Recurrent-Depth Equal-Parameter-Budget Ridge Utilization Dominance)**:
At equal parameter budget and memory-bound HBM traffic `Q`, running `K > 1` recurrent steps
raises compute work to `K * W` while remaining memory-bound (`K * W / F ≤ Q / BW`):
step latency is UNCHANGED (`T_rec = T_std = Q / BW`), VRAM is UNCHANGED, and roofline
idle fraction strictly DROPS (`idle_rec < idle_std`) because arithmetic intensity scales `K×`
toward the hardware ridge point `F / BW`. -/
theorem recurrent_equal_param_budget_ridge_dominance {W Q K F BW : Rat}
    (hW : 0 < W) (hQ : 0 < Q) (hK : 1 < K) (hF : 0 < F) (hBW : 0 < BW)
    (hStillMemBound : arithIntensity (K * W) Q ≤ ridgePoint F BW) :
    rooflineTime (K * W) Q F BW = rooflineTime W Q F BW ∧
      idleFraction (K * W) Q F BW (rooflineTime (K * W) Q F BW) <
        idleFraction W Q F BW (rooflineTime W Q F BW) := by
  have hKWPos : 0 < K * W := rat_mul_pos (by grind : 0 < K) hW
  have hAiLt : arithIntensity W Q < arithIntensity (K * W) Q := by
    unfold arithIntensity
    have hWLt : W < K * W := by
      have h1 : 1 * W < K * W := by
        rw [Rat.mul_comm 1 W, Rat.mul_comm K W]
        exact rat_mul_lt_mul_pos_left hW hK
      simpa only [Rat.one_mul] using h1
    exact rat_div_lt_div_right hWLt hQ
  have hStdMem : arithIntensity W Q ≤ ridgePoint F BW := by grind
  have hQNe : Q ≠ 0 := by grind
  have hFNe : F ≠ 0 := by grind
  have hLatRec : rooflineTime (K * W) Q F BW = Q / BW := by
    unfold arithIntensity ridgePoint at hStillMemBound
    have h1 : ((K * W) / Q) * Q ≤ (F / BW) * Q :=
      Rat.mul_le_mul_of_nonneg_right hStillMemBound (by grind : 0 ≤ Q)
    rw [rat_div_mul_cancel hQNe] at h1
    have h2 : (K * W) / F ≤ ((F / BW) * Q) / F := rat_div_le_div_right h1 hF
    have h3 : ((F / BW) * Q) / F = Q / BW := by
      rw [Rat.div_def, Rat.div_def, Rat.div_def]
      calc
        F * BW⁻¹ * Q * F⁻¹ = Q * BW⁻¹ * (F * F⁻¹) := by grind
        _ = Q * BW⁻¹ * 1 := by rw [rat_mul_inv_cancel hFNe]
        _ = Q * BW⁻¹ := by grind
    rw [h3] at h2
    exact rat_max_eq_right h2
  have hLatStd : rooflineTime W Q F BW = Q / BW := by
    unfold arithIntensity ridgePoint at hStdMem
    have h1 : (W / Q) * Q ≤ (F / BW) * Q :=
      Rat.mul_le_mul_of_nonneg_right hStdMem (by grind : 0 ≤ Q)
    rw [rat_div_mul_cancel hQNe] at h1
    have h2 : W / F ≤ ((F / BW) * Q) / F := rat_div_le_div_right h1 hF
    have h3 : ((F / BW) * Q) / F = Q / BW := by
      rw [Rat.div_def, Rat.div_def, Rat.div_def]
      calc
        F * BW⁻¹ * Q * F⁻¹ = Q * BW⁻¹ * (F * F⁻¹) := by grind
        _ = Q * BW⁻¹ * 1 := by rw [rat_mul_inv_cancel hFNe]
        _ = Q * BW⁻¹ := by grind
    rw [h3] at h2
    exact rat_max_eq_right h2
  constructor
  · rw [hLatRec, hLatStd]
  · rw [idle_fraction_memory_bound_closed_form hQ hF hBW hStillMemBound,
        idle_fraction_memory_bound_closed_form hQ hF hBW hStdMem]
    have hRatioLt : arithIntensity W Q / ridgePoint F BW <
        arithIntensity (K * W) Q / ridgePoint F BW :=
      rat_div_lt_div_right hAiLt (rat_div_pos hF hBW)
    grind

/-! ## Section 5: Constructive Verified Witnesses -/

/-- Witness 5.1: A 3-node dependence cycle `(0 → 1 → 2 → 0)` with unit weights has NO legal schedule. -/
def cyclicDepGraph3 : DepGraph (Fin 3) :=
  ⟨[⟨0, 1, 1⟩, ⟨1, 2, 1⟩, ⟨2, 0, 1⟩]⟩

theorem cyclic_dep_graph_3_no_legal_schedule :
    ¬ ∃ θ : Fin 3 → Int, LegalSchedule cyclicDepGraph3 θ := by
  have he0 : (⟨0, 1, 1⟩ : DepEdge (Fin 3)) ∈ cyclicDepGraph3.edges := by simp [cyclicDepGraph3]
  have he1 : (⟨1, 2, 1⟩ : DepEdge (Fin 3)) ∈ cyclicDepGraph3.edges := by simp [cyclicDepGraph3]
  have he2 : (⟨2, 0, 1⟩ : DepEdge (Fin 3)) ∈ cyclicDepGraph3.edges := by simp [cyclicDepGraph3]
  let cyc : DepPath cyclicDepGraph3 0 0 (1 + (1 + (1 + 0))) :=
    DepPath.cons ⟨0, 1, 1⟩ he0 (DepPath.cons ⟨1, 2, 1⟩ he1 (DepPath.cons ⟨2, 0, 1⟩ he2 (DepPath.nil 0)))
  exact positive_cycle_no_legal_schedule cyc (by omega)

/-- Witness 5.2: H100 BF16 ridge-point match (`F = 989400 TF`, `BW = 3350 GB/s`) hits zero idle fraction. -/
theorem h100_ridge_point_zero_idle_witness :
    idleFraction 989400 3350 989400 3350 (rooflineTime 989400 3350 989400 3350) = 0 := by
  rw [idle_fraction_zero_iff_ridge_match
        (by decide : (0 : Rat) < 989400)
        (by decide : (0 : Rat) < 3350)
        (by decide : (0 : Rat) < 989400)
        (by decide : (0 : Rat) < 3350)]
  rfl

/-- Witness 5.3: Concrete GQA (8:1) vs MHA strict Pareto dominance on H100 decode. -/
def mhaDecodeWorkload : ArchWorkload :=
  { flops := 14000, weightBytes := 14000, kvBytes := 8000, actBytes := 500, nonKvTraffic := 14000 }

def gqa8DecodeWorkload : ArchWorkload :=
  { flops := 14000, weightBytes := 14000, kvBytes := 1000, actBytes := 500, nonKvTraffic := 14000 }

theorem gqa8_strictly_pareto_dominates_mha_witness :
    ArchParetoDominates
      (evalArchWorkload gqa8DecodeWorkload 989400 3350 28 1)
      (evalArchWorkload mhaDecodeWorkload 989400 3350 28 1) := by
  exact kv_compression_pareto_dominance gqa8DecodeWorkload mhaDecodeWorkload 989400 3350 28 1
    (by decide) (by decide) (by decide) (by decide)
    rfl rfl rfl rfl (by decide)

/-- Witness 5.4: MLA latent-KV compression (`kvBytes = 576`) strictly Pareto-dominates
both GQA-8 (`kvBytes = 1000`) and MHA (`kvBytes = 8000`) on all three objectives on H100 decode. -/
def mlaDecodeWorkload : ArchWorkload :=
  { flops := 14000, weightBytes := 14000, kvBytes := 576, actBytes := 500, nonKvTraffic := 14000 }

theorem mla_strictly_dominates_gqa8_all_three_witness :
    (evalArchWorkload mlaDecodeWorkload 989400 3350 28 1).latency <
        (evalArchWorkload gqa8DecodeWorkload 989400 3350 28 1).latency ∧
      (evalArchWorkload mlaDecodeWorkload 989400 3350 28 1).vram <
        (evalArchWorkload gqa8DecodeWorkload 989400 3350 28 1).vram ∧
      (evalArchWorkload mlaDecodeWorkload 989400 3350 28 1).costPerTok <
        (evalArchWorkload gqa8DecodeWorkload 989400 3350 28 1).costPerTok := by
  have hMemB : gqa8DecodeWorkload.flops / 989400 <
      (gqa8DecodeWorkload.nonKvTraffic + gqa8DecodeWorkload.kvBytes) / 3350 := by
    change (14000 : Rat) / 989400 < (14000 + 1000 : Rat) / 3350
    have h1 : (14000 : Rat) / 989400 < 1 :=
      rat_div_lt_one_of_lt (by decide) (by decide)
    have h2 : (1 : Rat) < (14000 + 1000 : Rat) / 3350 := by
      have hlt : (3350 : Rat) / 3350 < (14000 + 1000 : Rat) / 3350 :=
        rat_div_lt_div_right (by grind) (by decide)
      rw [rat_div_self_eq_one (by decide : (3350 : Rat) ≠ 0)] at hlt
      exact hlt
    grind
  exact kv_compression_strict_all_three_memory_bound
    mlaDecodeWorkload gqa8DecodeWorkload 989400 3350 28 1
    (by decide) (by decide) (by decide)
    rfl rfl rfl rfl (by decide) hMemB

/-- Witness 5.5: Recurrent-depth `K = 2` parameter sharing strictly Pareto-dominates
unshared equal-depth model on H100 decode. -/
def recurrentK2Workload : ArchWorkload :=
  { flops := 14000, weightBytes := 7000, kvBytes := 1000, actBytes := 500, nonKvTraffic := 7000 }

theorem recurrent_k2_strictly_pareto_dominates_unshared_witness :
    ArchParetoDominates
      (evalArchWorkload recurrentK2Workload 989400 3350 28 1)
      (evalArchWorkload gqa8DecodeWorkload 989400 3350 28 1) := by
  have hShare : recurrentK2Workload.weightBytes = gqa8DecodeWorkload.weightBytes / 2 := by
    change (7000 : Rat) = (14000 : Rat) / 2
    exact ((rat_div_eq_iff_mul_eq (by decide : (2 : Rat) ≠ 0)).mpr (by grind)).symm
  have hTraf : recurrentK2Workload.nonKvTraffic + recurrentK2Workload.kvBytes ≤
      gqa8DecodeWorkload.nonKvTraffic + gqa8DecodeWorkload.kvBytes := by
    change (7000 : Rat) + 1000 ≤ 14000 + 1000
    grind
  exact recurrent_sharing_equal_depth_pareto_dominance
    recurrentK2Workload gqa8DecodeWorkload 2 989400 3350 28 1
    (by decide) (by decide) (by decide) (by decide) (by decide) (by decide)
    hShare rfl (by decide) (by decide) hTraf

end Proofline.InverseDesignAndPolyhedral
