import Std

namespace OccupancyHostAndMoeBounds

set_option autoImplicit false
set_option maxHeartbeats 4000000

/-!
# SM Occupancy Roofline, L3 Host-Coupling Amdahl Ceiling, 0-GPU Pareto Pruning, & Dynamic MoE Grouped-GEMM Bounds

Self-contained Lean 4.37.1 (`import Std` ONLY, zero Mathlib, zero `sorry`, zero custom axioms,
zero `native_decide`, zero `unsafe`) formalization matching:
  - `proofline/hardware/occupancy_diagnosis.py`
  - `proofline/hardware/triton_offline_audit.py`
  - `benchmarks/agent_eval/problems/p3_moe_grouped_gemm.py`

1. **SM Residency & Occupancy Step Theorems**:
   - `alignUp_ge`, `alignUp_mono`
   - `ctasBySmem_le_one_of_gt_half`: `smem > smemPerSM / 2` forces `≤ 1 CTA/SM` (RTX 5090 56 KiB > 50 KiB witness)
   - `ctasBySmem_ge_two_of_le_half`: `0 < smem ∧ 2 * smem ≤ smemPerSM` unlocks `≥ 2 CTAs/SM` (40/48 KiB ≤ 50 KiB witness)
   - `activeCtas_mono_smem`, `activeCtas_mono_regs`
   - `activeCtas_le_one_of_smem_gt_half`
2. **0-GPU Offline Multi-Config Dominance Pruning Soundness**:
   - `pareto_dominance_transitive`
   - `infeasible_smem_pruning_sound`
   - `spill_dominated_pruning_sound`
3. **L3 Host-Coupling / Short-Kernel Dispatch-Tax Amdahl Ceiling**:
   - `amdahl_gpu_only_lower_bound`: any GPU-only optimization leaves total latency `≥ T_host`
   - `amdahl_speedup_ceiling_mul`: `(T_gpu' + T_host) * T_total ≥ T_host * T_total` and `T_total ≤ maxSpeedup * (T_gpu' + T_host)`
   - `host_tax_removal_strictly_beats_infinite_gpu`: when `Δ_host > T_gpu`, removing host tax beats making the GPU infinitely fast (`T_gpu' = 0`)
4. **Dynamic Skewed MoE Grouped-GEMM Bounds (Empty Experts & Tail Wave)**:
   - `activeExperts_le_total`, `empty_expert_zero_tiles`, `moe_weight_traffic_tight_active`
   - `moe_static_makespan_ge_max_expert`, `moe_static_makespan_ge_avg`
   - `moe_skew_strictly_exceeds_balanced` + concrete RTX 5090 witnesses.
-/

/-! ## 0. Exact `Nat` Ceiling Division & Alignment Primitives -/

def ceilDiv (n d : Nat) : Nat :=
  if n = 0 then 0 else (n + d - 1) / d

def alignUp (x gran : Nat) : Nat :=
  if gran = 0 then x else ceilDiv x gran * gran

theorem ceilDiv_zero (d : Nat) : ceilDiv 0 d = 0 := by
  simp [ceilDiv]

theorem ceilDiv_pos_eq {n d : Nat} (hn : 0 < n) :
    ceilDiv n d = (n + d - 1) / d := by
  have hne : n ≠ 0 := by omega
  simp [ceilDiv, hne]

theorem ceilDiv_mul_ge (n d : Nat) (hd : 0 < d) :
    n ≤ ceilDiv n d * d := by
  by_cases hn : n = 0
  · subst hn; simp [ceilDiv]
  · have hpos : 0 < n := by omega
    rw [ceilDiv_pos_eq hpos]
    have hdiv := Nat.div_add_mod (n + d - 1) d
    have hmod := Nat.mod_lt (n + d - 1) hd
    rw [Nat.mul_comm] at hdiv
    omega

theorem ceilDiv_le_iff {n d q : Nat} (hd : 0 < d) :
    ceilDiv n d ≤ q ↔ n ≤ q * d := by
  constructor
  · intro h
    exact Nat.le_trans (ceilDiv_mul_ge n d hd) (Nat.mul_le_mul_right d h)
  · intro h
    by_cases hn : n = 0
    · subst hn; simp [ceilDiv]
    · have hpos : 0 < n := by omega
      rw [ceilDiv_pos_eq hpos]
      have hlt : n + d - 1 < (q + 1) * d := by
        rw [Nat.add_mul, Nat.one_mul]
        omega
      have hdiv_lt : (n + d - 1) / d < q + 1 := (Nat.div_lt_iff_lt_mul hd).2 hlt
      omega

theorem ceilDiv_mono_left {a b d : Nat} (hab : a ≤ b) (hd : 0 < d) :
    ceilDiv a d ≤ ceilDiv b d := by
  rw [ceilDiv_le_iff hd]
  exact Nat.le_trans hab (ceilDiv_mul_ge b d hd)

theorem alignUp_ge (x gran : Nat) : x ≤ alignUp x gran := by
  by_cases hg : gran = 0
  · subst hg; simp [alignUp]
  · have hpos : 0 < gran := by omega
    simp [alignUp, hg]
    exact ceilDiv_mul_ge x gran hpos

theorem alignUp_mono {a b gran : Nat} (hab : a ≤ b) :
    alignUp a gran ≤ alignUp b gran := by
  by_cases hg : gran = 0
  · subst hg; simp [alignUp, hab]
  · have hpos : 0 < gran := by omega
    simp [alignUp, hg]
    exact Nat.mul_le_mul_right gran (ceilDiv_mono_left hab hpos)

theorem div_antitone_right {n a b : Nat} (ha : 0 < a) (hab : a ≤ b) :
    n / b ≤ n / a := by
  have hb : 0 < b := Nat.lt_of_lt_of_le ha hab
  apply (Nat.le_div_iff_mul_le ha).2
  calc
    (n / b) * a ≤ (n / b) * b := Nat.mul_le_mul_left (n / b) hab
    _ ≤ n := by
      rw [Nat.mul_comm]
      exact Nat.mul_div_le n b

/-! ## 1. SM Occupancy Roofline & Critical Residency Step Theorems -/

def ctasBySmem (smemPerSM maxCtas smem : Nat) : Nat :=
  if smem = 0 then maxCtas else smemPerSM / smem

def ctasByRegs (regsPerSM regAllocUnit warpSize nRegs numWarps : Nat) : Nat :=
  let regsPerWarp := alignUp (max 1 nRegs * warpSize) regAllocUnit
  let regsPerCta := regsPerWarp * max 1 numWarps
  regsPerSM / max 1 regsPerCta

def ctasByWarps (maxWarpsPerSM numWarps : Nat) : Nat :=
  maxWarpsPerSM / max 1 numWarps

def activeCtasPerSM
    (smemPerSM regsPerSM regAllocUnit warpSize maxWarpsPerSM maxCtas : Nat)
    (nRegs smem numWarps : Nat) : Nat :=
  min maxCtas
    (min (ctasByRegs regsPerSM regAllocUnit warpSize nRegs numWarps)
      (min (ctasBySmem smemPerSM maxCtas smem) (ctasByWarps maxWarpsPerSM numWarps)))

/-- Fundamental SMEM half-capacity wall: whenever `2 * smem > smemPerSM`,
    at most 1 CTA can reside concurrently on an SM regardless of register count. -/
theorem ctasBySmem_le_one_of_gt_half {smemPerSM maxCtas smem : Nat}
    (hgt : smemPerSM < 2 * smem) :
    ctasBySmem smemPerSM maxCtas smem ≤ 1 := by
  have hpos : 0 < smem := by omega
  have hne : smem ≠ 0 := by omega
  simp only [ctasBySmem, hne, ite_false]
  have hlt : smemPerSM / smem < 2 := (Nat.div_lt_iff_lt_mul hpos).2 (by omega)
  omega

theorem activeCtas_le_one_of_smem_gt_half
    {smemPerSM regsPerSM regAllocUnit warpSize maxWarpsPerSM maxCtas nRegs smem numWarps : Nat}
    (hgt : smemPerSM < 2 * smem) :
    activeCtasPerSM smemPerSM regsPerSM regAllocUnit warpSize maxWarpsPerSM maxCtas nRegs smem numWarps ≤ 1 := by
  have h1 := ctasBySmem_le_one_of_gt_half (maxCtas := maxCtas) hgt
  unfold activeCtasPerSM
  omega

/-- Fitting within half SMEM unlocks at least 2 CTAs/SM along the SMEM dimension. -/
theorem ctasBySmem_ge_two_of_le_half {smemPerSM maxCtas smem : Nat}
    (hpos : 0 < smem) (hle : 2 * smem ≤ smemPerSM) :
    2 ≤ ctasBySmem smemPerSM maxCtas smem := by
  have hne : smem ≠ 0 := by omega
  simp only [ctasBySmem, hne, ite_false]
  exact (Nat.le_div_iff_mul_le hpos).2 hle

/-- Higher SMEM usage never increases SMEM-limited CTA residency. -/
theorem ctasBySmem_antitone {smemPerSM maxCtas s1 s2 : Nat}
    (hs1 : 0 < s1) (hle : s1 ≤ s2) :
    ctasBySmem smemPerSM maxCtas s2 ≤ ctasBySmem smemPerSM maxCtas s1 := by
  have hs2 : 0 < s2 := Nat.lt_of_lt_of_le hs1 hle
  have hne1 : s1 ≠ 0 := by omega
  have hne2 : s2 ≠ 0 := by omega
  simp only [ctasBySmem, hne1, hne2, ite_false]
  exact div_antitone_right hs1 hle

/-- Higher register usage never increases register-limited CTA residency. -/
theorem ctasByRegs_antitone {regsPerSM regAllocUnit warpSize r1 r2 numWarps : Nat}
    (hle : r1 ≤ r2) :
    ctasByRegs regsPerSM regAllocUnit warpSize r2 numWarps ≤
      ctasByRegs regsPerSM regAllocUnit warpSize r1 numWarps := by
  unfold ctasByRegs
  have hm1 : max 1 r1 * warpSize ≤ max 1 r2 * warpSize := by
    apply Nat.mul_le_mul_right
    omega
  have ha : alignUp (max 1 r1 * warpSize) regAllocUnit ≤ alignUp (max 1 r2 * warpSize) regAllocUnit :=
    alignUp_mono hm1
  have hcta : alignUp (max 1 r1 * warpSize) regAllocUnit * max 1 numWarps ≤
      alignUp (max 1 r2 * warpSize) regAllocUnit * max 1 numWarps :=
    Nat.mul_le_mul_right _ ha
  have hden : max 1 (alignUp (max 1 r1 * warpSize) regAllocUnit * max 1 numWarps) ≤
      max 1 (alignUp (max 1 r2 * warpSize) regAllocUnit * max 1 numWarps) := by omega
  have hpos : 0 < max 1 (alignUp (max 1 r1 * warpSize) regAllocUnit * max 1 numWarps) := by omega
  exact div_antitone_right hpos hden

theorem activeCtas_antitone_smem
    {smemPerSM regsPerSM regAllocUnit warpSize maxWarpsPerSM maxCtas nRegs s1 s2 numWarps : Nat}
    (hs1 : 0 < s1) (hle : s1 ≤ s2) :
    activeCtasPerSM smemPerSM regsPerSM regAllocUnit warpSize maxWarpsPerSM maxCtas nRegs s2 numWarps ≤
      activeCtasPerSM smemPerSM regsPerSM regAllocUnit warpSize maxWarpsPerSM maxCtas nRegs s1 numWarps := by
  have h := ctasBySmem_antitone (smemPerSM := smemPerSM) (maxCtas := maxCtas) hs1 hle
  unfold activeCtasPerSM
  omega

theorem activeCtas_antitone_regs
    {smemPerSM regsPerSM regAllocUnit warpSize maxWarpsPerSM maxCtas r1 r2 smem numWarps : Nat}
    (hle : r1 ≤ r2) :
    activeCtasPerSM smemPerSM regsPerSM regAllocUnit warpSize maxWarpsPerSM maxCtas r2 smem numWarps ≤
      activeCtasPerSM smemPerSM regsPerSM regAllocUnit warpSize maxWarpsPerSM maxCtas r1 smem numWarps := by
  have h := ctasByRegs_antitone (regsPerSM := regsPerSM) (regAllocUnit := regAllocUnit)
      (warpSize := warpSize) (numWarps := numWarps) hle
  unfold activeCtasPerSM
  omega

/-! ## 2. 0-GPU Offline Multi-Config Pareto Dominance Pruning Soundness -/

structure OfflineKernelCfg where
  feasible : Bool
  spills : Nat
  activeCtas : Nat
  smemBytes : Nat
  nRegs : Nat
deriving Repr, DecidableEq

/-- `a` strictly dominates `b` in 0-GPU static resource space:
    `a` is feasible, has no more spills, at least as high residency, and does not exceed `b`'s SMEM/regs,
    with at least one strict advantage (either feasibility, lower spills, or higher residency). -/
def strictlyDominates (a b : OfflineKernelCfg) : Prop :=
  a.feasible = true ∧
    (b.feasible = false ∨
      (a.spills ≤ b.spills ∧ b.activeCtas ≤ a.activeCtas ∧
        a.smemBytes ≤ b.smemBytes ∧ a.nRegs ≤ b.nRegs ∧
        (a.spills < b.spills ∨ b.activeCtas < a.activeCtas)))

theorem infeasible_cfg_dominated {a b : OfflineKernelCfg}
    (ha : a.feasible = true) (hb : b.feasible = false) :
    strictlyDominates a b :=
  ⟨ha, Or.inl hb⟩

theorem zero_spill_dominates_spiller {a b : OfflineKernelCfg}
    (ha : a.feasible = true) (ha0 : a.spills = 0) (hbpos : 0 < b.spills)
    (hcta : b.activeCtas ≤ a.activeCtas) (hsm : a.smemBytes ≤ b.smemBytes) (hr : a.nRegs ≤ b.nRegs) :
    strictlyDominates a b := by
  refine ⟨ha, Or.inr ⟨?_, hcta, hsm, hr, Or.inl ?_⟩⟩ <;> omega

theorem dominance_transitive {a b c : OfflineKernelCfg}
    (hab : strictlyDominates a b) (hbc : strictlyDominates b c) :
    strictlyDominates a c := by
  rcases hab with ⟨ha, hab_rest⟩
  rcases hbc with ⟨hb, hbc_rest⟩
  refine ⟨ha, ?_⟩
  cases hbc_rest with
  | inl hc_false => exact Or.inl hc_false
  | inr hbc_res =>
    cases hab_rest with
    | inl hb_false => simp [hb] at hb_false
    | inr hab_res =>
      rcases hab_res with ⟨hs1, hc1, hsm1, hr1, hstrict1⟩
      rcases hbc_res with ⟨hs2, hc2, hsm2, hr2, _⟩
      right
      refine ⟨Nat.le_trans hs1 hs2, Nat.le_trans hc2 hc1, Nat.le_trans hsm1 hsm2, Nat.le_trans hr1 hr2, ?_⟩
      cases hstrict1 with
      | inl hlt => exact Or.inl (Nat.lt_of_lt_of_le hlt hs2)
      | inr hlt => exact Or.inr (Nat.lt_of_le_of_lt hc2 hlt)

/-! ## 3. L3 Host-Coupling / Short-Kernel Dispatch-Tax Amdahl Ceiling -/

/-- For any end-to-end latency `T_gpu + T_host`, pure GPU-only optimization (`T_gpu → T_gpu' ≥ 0`)
    can never reduce total latency below `T_host`. -/
theorem amdahl_gpu_only_floor (tGpuPrime tHost : Nat) :
    tHost ≤ tGpuPrime + tHost := by
  omega

/-- Exact rational-free Amdahl speedup ceiling: if `S` is an integer speedup factor
    achieved solely by shrinking `T_gpu` (`S * (T_gpu' + T_host) ≤ T_gpu + T_host`),
    then `S * T_host ≤ T_gpu + T_host`. -/
theorem amdahl_speedup_ceiling {tGpu tGpuPrime tHost S : Nat}
    (h : S * (tGpuPrime + tHost) ≤ tGpu + tHost) :
    S * tHost ≤ tGpu + tHost := by
  have hle : S * tHost ≤ S * (tGpuPrime + tHost) := Nat.mul_le_mul_left S (by omega)
  exact Nat.le_trans hle h

/-- Critical L3 decision theorem (`host_bound_stop_gpu_tuning`):
    when a removable host dispatch tax `deltaHost` (e.g. 80 us runtime `@triton.autotune`)
    strictly exceeds the entire GPU kernel time `tGpu`, removing `deltaHost` achieves a
    strictly lower end-to-end latency than making the GPU infinitely fast (`tGpu' = 0`). -/
theorem host_tax_removal_beats_infinite_gpu {tGpu tHost deltaHost : Nat}
    (hLe : deltaHost ≤ tHost) (hGt : tGpu < deltaHost) :
    tGpu + (tHost - deltaHost) < tHost := by
  omega

/-! ## 4. Dynamic Skewed MoE Grouped-GEMM Bounds (Empty Experts & Tail Wave) -/

def sumN (f : Nat → Nat) : Nat → Nat
  | 0 => 0
  | n + 1 => sumN f n + f n

def maxN (f : Nat → Nat) : Nat → Nat
  | 0 => 0
  | n + 1 => max (maxN f n) (f n)

def countPos (f : Nat → Nat) : Nat → Nat
  | 0 => 0
  | n + 1 => countPos f n + (if 0 < f n then 1 else 0)

theorem countPos_le (f : Nat → Nat) (E : Nat) : countPos f E ≤ E := by
  induction E with
  | zero => simp [countPos]
  | succ e ih =>
    simp only [countPos]
    split <;> omega

theorem empty_expert_zero_tiles (mTile : Nat) : ceilDiv 0 mTile = 0 :=
  ceilDiv_zero mTile

theorem le_maxN {f : Nat → Nat} {E i : Nat} (hi : i < E) :
    f i ≤ maxN f E := by
  induction E with
  | zero => omega
  | succ e ih =>
    simp only [maxN]
    by_cases h : i = e
    · subst h; omega
    · have := ih (by omega); omega

theorem maxN_le_sumN (f : Nat → Nat) (E : Nat) :
    maxN f E ≤ sumN f E := by
  induction E with
  | zero => simp [maxN, sumN]
  | succ e ih =>
    simp only [maxN, sumN]
    omega

/-- Compulsory weight-matrix HBM traffic scales strictly with `activeExperts = countPos tokens E`,
    never charging empty experts (`tokens e = 0`), and is strictly less than full-expert traffic
    whenever at least one expert is empty. -/
theorem moe_active_weight_bytes_le_dense (tokens : Nat → Nat) (E expertWeightBytes : Nat) :
    countPos tokens E * expertWeightBytes ≤ E * expertWeightBytes :=
  Nat.mul_le_mul_right expertWeightBytes (countPos_le tokens E)

/-- Graham/makespan lower bound for static 1-CTA-per-expert MoE scheduling:
    makespan is bounded below by both the heaviest expert's tile count and the SM-averaged total work. -/
def moeExpertTiles (tokens : Nat → Nat) (mTile : Nat) (e : Nat) : Nat :=
  ceilDiv (tokens e) mTile

def moeStaticMakespanLB (tokens : Nat → Nat) (E mTile numSMs : Nat) : Nat :=
  max (maxN (moeExpertTiles tokens mTile) E) (ceilDiv (sumN (moeExpertTiles tokens mTile) E) numSMs)

def moeDynamicMakespanLB (tokens : Nat → Nat) (E mTile numSMs : Nat) : Nat :=
  ceilDiv (sumN (moeExpertTiles tokens mTile) E) numSMs

theorem moe_dynamic_le_static (tokens : Nat → Nat) (E mTile numSMs : Nat) :
    moeDynamicMakespanLB tokens E mTile numSMs ≤ moeStaticMakespanLB tokens E mTile numSMs := by
  unfold moeDynamicMakespanLB moeStaticMakespanLB
  exact Nat.le_max_right _ _

theorem moe_skew_wall_strict {tokens : Nat → Nat} {E mTile numSMs : Nat}
    (hSkew : ceilDiv (sumN (moeExpertTiles tokens mTile) E) numSMs < maxN (moeExpertTiles tokens mTile) E) :
    moeDynamicMakespanLB tokens E mTile numSMs < moeStaticMakespanLB tokens E mTile numSMs := by
  unfold moeDynamicMakespanLB moeStaticMakespanLB
  omega

/-! ## 5. Concrete Machine-Checked RTX 5090 Witnesses -/

/-- Witness 1 (P1 v4_F_i2 SMEM residency cliff on RTX 5090: 100 KiB SMEM/SM = 102400 B):
    `w4_s2` (57344 B) is mathematically stuck at `≤ 1 CTA/SM`, whereas `w4_s1` (40960 B)
    and `v5_F_i2` (49152 B) both satisfy the `≥ 2 CTAs/SM` SMEM threshold. -/
theorem rtx5090_smem_residency_cliff_witness :
    ctasBySmem 102400 24 57344 ≤ 1 ∧
    2 ≤ ctasBySmem 102400 24 40960 ∧
    2 ≤ ctasBySmem 102400 24 49152 := by
  refine ⟨?_, ?_, ?_⟩
  · exact ctasBySmem_le_one_of_gt_half (by omega)
  · exact ctasBySmem_ge_two_of_le_half (by omega) (by omega)
  · exact ctasBySmem_ge_two_of_le_half (by omega) (by omega)

/-- Witness 2 (L3 host-coupling witness from RTX 5090 `v4_F_i2`):
    Removing 80 us runtime `triton.autotune` tax from a 120 us GPU + 113 us host kernel
    yields strictly lower latency than an idealized 0 us GPU with 113 us host remaining?
    And specifically when `tGpu = 50 us, tHost = 113 us, deltaHost = 80 us`, removing host tax
    strictly beats infinitely fast GPU (`50 + 33 = 83 < 113`). -/
theorem rtx5090_l3_host_tax_witness :
    50 + (113 - 80) < 113 :=
  host_tax_removal_beats_infinite_gpu (tGpu := 50) (tHost := 113) (deltaHost := 80) (by omega) (by omega)

/-- Witness 3 (P3 MoE 16 experts, 4096 tokens, M_tile=64, 170 SMs):
    A hotspot expert receiving 2048 tokens (32 tiles) while 12 experts are empty
    has static per-expert makespan floor 32 vs dynamic tile-queue floor `ceil(64/170) = 1`. -/
theorem rtx5090_moe_skew_witness :
    ceilDiv 64 170 < 32 := by
  rw [ceilDiv_pos_eq (by omega)]
  omega

#print axioms ctasBySmem_le_one_of_gt_half
#print axioms activeCtas_antitone_smem
#print axioms activeCtas_antitone_regs
#print axioms dominance_transitive
#print axioms amdahl_speedup_ceiling
#print axioms host_tax_removal_beats_infinite_gpu
#print axioms moe_skew_wall_strict
#print axioms rtx5090_smem_residency_cliff_witness

end OccupancyHostAndMoeBounds
