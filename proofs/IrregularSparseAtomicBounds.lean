import Std

namespace IrregularSparseAtomicBounds

set_option autoImplicit false
set_option maxHeartbeats 4000000

/-!
# Irregular Gather, Atomic Contention, & Skewed Block-Sparse Attention Lower Bounds

Self-contained Lean 4.37.1 (`import Std` ONLY, zero Mathlib, zero `sorry`, zero custom axioms,
zero `native_decide`, zero `unsafe`) formalization matching
`proofline/scheduling/irregular_bounds.py`:

1. **Irregular Gather Sector Amplification**:
   - `gather_sector_amp_ge_ideal` & `gather_effective_clamp_ge_ideal`
   - `gather_sector_amp_strict_mono`
2. **Atomic Contention & Block-Local Pre-Reduction**:
   - `atomic_hotspot_ge_serial`, `atomic_hotspot_ge_global`
   - `atomic_hotspot_strict_dominance`
   - `local_reduction_monotone`, `local_reduction_speedup_le_factor`
   - `atomic_collision_max_le_sum`
3. **Block-Sparse Attention & Skewed CTA Makespan**:
   - `sparse_work_le_dense`, `sparse_dense_ratio_exact`
   - `graham_makespan_ge_max`, `graham_makespan_ge_avg`, `graham_makespan_ge_static_lb`
   - `skewed_cta_strictly_beats_balanced_lb`, `skewed_cta_strictly_beats_uniform_lb`
   - `split_kv_reduces_straggler`, `split_kv_strictly_reduces_straggler`
4. **Concrete RTX 5090 Machine-Checked Witnesses**:
   - `rtx5090_8k_12p5pct_dense_overestimate` (`16384 = 8 * 2048`)
   - `rtx5090_skewed_cta_witness` (`2048` blocks, `128` Q-tiles, `170` SMs: `16 < 128`)
   - `rtx5090_dcnv4_hotspot_witness` (hotspot vs smooth collisions & 8x gather amplification)
-/

/-! ## 0. Exact `Nat` Ceiling Division & Finite Sums / Maxima -/

/-- Exact integer ceiling division `ceil(n / d)` for `n ≥ 0, d > 0` (`0` if `n = 0`). -/
def ceilDiv (n d : Nat) : Nat :=
  if n = 0 then 0 else (n + d - 1) / d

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

theorem ceilDiv_pos_of_pos {n d : Nat} (hn : 0 < n) (hd : 0 < d) :
    0 < ceilDiv n d := by
  have hge := ceilDiv_mul_ge n d hd
  cases hq : ceilDiv n d with
  | zero =>
    rw [hq, Nat.zero_mul] at hge
    omega
  | succ k =>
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

theorem ceilDiv_le_self (n r : Nat) (hr : 1 ≤ r) :
    ceilDiv n r ≤ n := by
  have hpos : 0 < r := by omega
  rw [ceilDiv_le_iff hpos]
  calc
    n = n * 1 := (Nat.mul_one n).symm
    _ ≤ n * r := Nat.mul_le_mul_left n hr

theorem ceilDiv_lt_self {n r : Nat} (hn : 2 ≤ n) (hr : 2 ≤ r) :
    ceilDiv n r < n := by
  have hpos : 0 < r := by omega
  have hle : ceilDiv n r ≤ n - 1 := by
    rw [ceilDiv_le_iff hpos]
    have h1 : (n - 1) * 2 ≤ (n - 1) * r := Nat.mul_le_mul_left (n - 1) hr
    omega
  omega

/-- Finite sum over `[0, n)`. -/
def sumN (f : Nat → Nat) : Nat → Nat
  | 0 => 0
  | n + 1 => sumN f n + f n

/-- Finite maximum over `[0, n)` (`0` when `n = 0`). -/
def maxN (f : Nat → Nat) : Nat → Nat
  | 0 => 0
  | n + 1 => max (maxN f n) (f n)

theorem sumN_ext {f g : Nat → Nat} (n : Nat)
    (he : ∀ i, i < n → f i = g i) : sumN f n = sumN g n := by
  induction n with
  | zero => rfl
  | succ n ih =>
    simp only [sumN]
    rw [ih (fun i hi => he i (by omega)), he n (by omega)]

theorem sumN_add (f g : Nat → Nat) (n : Nat) :
    sumN (fun i => f i + g i) n = sumN f n + sumN g n := by
  induction n with
  | zero => rfl
  | succ n ih =>
    simp only [sumN, ih]
    omega

theorem sumN_const (v n : Nat) : sumN (fun _ => v) n = n * v := by
  induction n with
  | zero => simp [sumN]
  | succ n ih =>
    simp only [sumN, ih, Nat.succ_mul]

theorem sumN_mono {f g : Nat → Nat} (n : Nat)
    (hle : ∀ i, i < n → f i ≤ g i) : sumN f n ≤ sumN g n := by
  induction n with
  | zero => exact Nat.le_refl 0
  | succ n ih =>
    exact Nat.add_le_add (ih (fun i hi => hle i (by omega))) (hle n (by omega))

theorem sumN_swap (f : Nat → Nat → Nat) (n m : Nat) :
    sumN (fun i => sumN (f i) m) n = sumN (fun j => sumN (fun i => f i j) n) m := by
  induction n with
  | zero => simp [sumN, sumN_const]
  | succ n ih =>
    change sumN (fun i => sumN (f i) m) n + sumN (f n) m =
      sumN (fun j => sumN (fun i => f i j) n + f n j) m
    rw [ih, sumN_add]

theorem sumN_indicator (P target v : Nat) (ht : target < P) :
    sumN (fun p => if target = p then v else 0) P = v := by
  induction P with
  | zero => omega
  | succ P ih =>
    simp only [sumN]
    by_cases hEq : target = P
    · subst hEq
      have hzero : sumN (fun p => if target = p then v else 0) target = 0 := by
        have h1 : sumN (fun p => if target = p then v else 0) target = sumN (fun _ => 0) target := by
          apply sumN_ext
          intro p hp
          have hne : target ≠ p := by omega
          simp [hne]
        rw [h1, sumN_const, Nat.mul_zero]
      rw [hzero]
      simp
    · have hlt : target < P := by omega
      rw [ih hlt]
      simp [hEq]

theorem le_sumN_at (f : Nat → Nat) (n i : Nat) (hi : i < n) :
    f i ≤ sumN f n := by
  induction n with
  | zero => omega
  | succ n ih =>
    simp only [sumN]
    by_cases hEq : i = n
    · subst hEq; omega
    · have hlt : i < n := by omega
      have := ih hlt
      omega

theorem le_maxN (f : Nat → Nat) (n i : Nat) (hi : i < n) :
    f i ≤ maxN f n := by
  induction n with
  | zero => omega
  | succ n ih =>
    simp only [maxN]
    by_cases hEq : i = n
    · subst hEq; exact Nat.le_max_right _ _
    · exact Nat.le_trans (ih (by omega)) (Nat.le_max_left _ _)

theorem maxN_le_iff (f : Nat → Nat) (n b : Nat) :
    maxN f n ≤ b ↔ ∀ i, i < n → f i ≤ b := by
  induction n with
  | zero =>
    simp [maxN]
  | succ n ih =>
    simp only [maxN, Nat.max_le, ih]
    constructor
    · intro ⟨h1, h2⟩ i hi
      by_cases hEq : i = n
      · subst hEq; exact h2
      · exact h1 i (by omega)
    · intro h
      exact ⟨fun i hi => h i (by omega), h n (by omega)⟩

theorem maxN_le_sumN (f : Nat → Nat) (n : Nat) :
    maxN f n ≤ sumN f n := by
  rw [maxN_le_iff]
  intro i hi
  exact le_sumN_at f n i hi

theorem sumN_le_mul_maxN (f : Nat → Nat) (n : Nat) :
    sumN f n ≤ n * maxN f n := by
  calc
    sumN f n ≤ sumN (fun _ => maxN f n) n := by
      apply sumN_mono
      intro i hi
      exact le_maxN f n i hi
    _ = n * maxN f n := sumN_const (maxN f n) n

theorem maxN_const (v n : Nat) (hn : 0 < n) :
    maxN (fun _ => v) n = v := by
  apply Nat.le_antisymm
  · rw [maxN_le_iff]
    intro _ _
    exact Nat.le_refl v
  · exact le_maxN (fun _ => v) n 0 hn

/-! ## 1. Irregular Gather Sector Amplification Lower Bounds -/

def nWarps (nElems lanesPerWarp : Nat) : Nat :=
  ceilDiv nElems lanesPerWarp

def minIdealSectors (lanesPerWarp elemBytes sectorBytes : Nat) : Nat :=
  ceilDiv (lanesPerWarp * elemBytes) sectorBytes

def idealGatherBytes (nElems elemBytes : Nat) : Nat :=
  nElems * elemBytes

def sectorAmplifiedBytes (nElems lanesPerWarp uniqueSectors sectorBytes : Nat) : Nat :=
  nWarps nElems lanesPerWarp * uniqueSectors * sectorBytes

/-- Sector-amplified gather traffic always dominates ideal element bytes whenever
    `uniqueSectors ≥ minIdealSectors lanesPerWarp elemBytes sectorBytes`. -/
theorem gather_sector_amp_ge_ideal
    (nElems elemBytes lanesPerWarp uniqueSectors sectorBytes : Nat)
    (hLanes : 0 < lanesPerWarp)
    (hSec : 0 < sectorBytes)
    (hMin : minIdealSectors lanesPerWarp elemBytes sectorBytes ≤ uniqueSectors) :
    idealGatherBytes nElems elemBytes ≤
      sectorAmplifiedBytes nElems lanesPerWarp uniqueSectors sectorBytes := by
  unfold idealGatherBytes sectorAmplifiedBytes nWarps
  have h1 : nElems ≤ ceilDiv nElems lanesPerWarp * lanesPerWarp :=
    ceilDiv_mul_ge nElems lanesPerWarp hLanes
  have h2 : lanesPerWarp * elemBytes ≤
      minIdealSectors lanesPerWarp elemBytes sectorBytes * sectorBytes :=
    ceilDiv_mul_ge (lanesPerWarp * elemBytes) sectorBytes hSec
  have h3 : minIdealSectors lanesPerWarp elemBytes sectorBytes * sectorBytes ≤
      uniqueSectors * sectorBytes :=
    Nat.mul_le_mul_right sectorBytes hMin
  have h4 : lanesPerWarp * elemBytes ≤ uniqueSectors * sectorBytes :=
    Nat.le_trans h2 h3
  calc
    nElems * elemBytes
        ≤ (ceilDiv nElems lanesPerWarp * lanesPerWarp) * elemBytes :=
          Nat.mul_le_mul_right elemBytes h1
    _ = ceilDiv nElems lanesPerWarp * (lanesPerWarp * elemBytes) :=
          Nat.mul_assoc _ _ _
    _ ≤ ceilDiv nElems lanesPerWarp * (uniqueSectors * sectorBytes) :=
          Nat.mul_le_mul_left _ h4
    _ = ceilDiv nElems lanesPerWarp * uniqueSectors * sectorBytes :=
          (Nat.mul_assoc _ _ _).symm

/-- Clamping `uniqueSectors` below by `minIdealSectors` unconditionally preserves the lower bound. -/
theorem gather_effective_clamp_ge_ideal
    (nElems elemBytes lanesPerWarp uniqueSectors sectorBytes : Nat)
    (hLanes : 0 < lanesPerWarp)
    (hSec : 0 < sectorBytes) :
    idealGatherBytes nElems elemBytes ≤
      sectorAmplifiedBytes nElems lanesPerWarp
        (max uniqueSectors (minIdealSectors lanesPerWarp elemBytes sectorBytes)) sectorBytes :=
  gather_sector_amp_ge_ideal nElems elemBytes lanesPerWarp _ sectorBytes hLanes hSec
    (Nat.le_max_right _ _)

/-- Sector-amplified gather bytes are strictly increasing in `uniqueSectors` for nonempty gathers. -/
theorem gather_sector_amp_strict_mono
    (nElems lanesPerWarp s₁ s₂ sectorBytes : Nat)
    (hElems : 0 < nElems)
    (hLanes : 0 < lanesPerWarp)
    (hSec : 0 < sectorBytes)
    (hLt : s₁ < s₂) :
    sectorAmplifiedBytes nElems lanesPerWarp s₁ sectorBytes <
      sectorAmplifiedBytes nElems lanesPerWarp s₂ sectorBytes := by
  unfold sectorAmplifiedBytes nWarps
  have hwPos : 0 < ceilDiv nElems lanesPerWarp := ceilDiv_pos_of_pos hElems hLanes
  have h1 : ceilDiv nElems lanesPerWarp * s₁ < ceilDiv nElems lanesPerWarp * s₂ :=
    Nat.mul_lt_mul_of_pos_left hLt hwPos
  exact Nat.mul_lt_mul_of_pos_right h1 hSec

/-- Scaled cache-tiered HBM traffic `ws * max(min(ws, sectorAmp), sectorAmp * (ws - l2Cap) / ws)`. -/
def tieredHbmBytesScaled (ws l2Cap sectorAmp : Nat) : Nat :=
  max (min ws sectorAmp * ws) (sectorAmp * (ws - l2Cap))

/-- Compulsory cold HBM traffic `min(ws, sectorAmp)` never exceeds no-cache sector traffic,
    and adding any extra compulsory writes/metadata preserves the inequality. -/
theorem compulsory_hbm_le_sector_amp (ws sectorAmp extraComp : Nat) :
    min ws sectorAmp + extraComp ≤ sectorAmp + extraComp :=
  Nat.add_le_add_right (Nat.min_le_right ws sectorAmp) extraComp

/-- Cache-tiered HBM traffic is bracketed cleanly between compulsory cold HBM traffic
    and no-cache streaming sector traffic. -/
theorem cache_tiered_hbm_sandwich (ws l2Cap sectorAmp : Nat) :
    min ws sectorAmp * ws ≤ tieredHbmBytesScaled ws l2Cap sectorAmp ∧
    tieredHbmBytesScaled ws l2Cap sectorAmp ≤ sectorAmp * ws := by
  unfold tieredHbmBytesScaled
  refine ⟨Nat.le_max_left _ _, Nat.max_le.2 ⟨?_, ?_⟩⟩
  · exact Nat.mul_le_mul_right ws (Nat.min_le_right ws sectorAmp)
  · exact Nat.mul_le_mul_left sectorAmp (Nat.sub_le ws l2Cap)

/-- When the working set fits inside L2 (`ws ≤ l2Cap`), cache-tiered HBM traffic collapses
    to exact compulsory cold fill (`min(ws, sectorAmp)`). -/
theorem cache_tiered_hbm_resident (ws l2Cap sectorAmp : Nat) (hFit : ws ≤ l2Cap) :
    tieredHbmBytesScaled ws l2Cap sectorAmp = min ws sectorAmp * ws := by
  unfold tieredHbmBytesScaled
  have hSub : ws - l2Cap = 0 := Nat.sub_eq_zero_of_le hFit
  rw [hSub, Nat.mul_zero]
  exact Nat.max_eq_left (Nat.zero_le _)

/-- When the working set overflows L2 (`l2Cap < ws`), larger sector amplification strictly
    increases the capacity-spill HBM term. -/
theorem cache_tiered_hbm_spill_strict_mono
    (ws l2Cap s₁ s₂ : Nat) (hOverflow : l2Cap < ws) (hLt : s₁ < s₂) :
    s₁ * (ws - l2Cap) < s₂ * (ws - l2Cap) :=
  Nat.mul_lt_mul_of_pos_right hLt (Nat.sub_pos_of_lt hOverflow)

/-! ## 2. Atomic Contention & Block-Local Pre-Reduction Lower Bounds -/

def serialHotspotTime (maxCollisions lat : Nat) : Nat :=
  maxCollisions * lat

def atomicFloorGeneral (maxCollisions lat globalFloor : Nat) : Nat :=
  max (serialHotspotTime maxCollisions lat) globalFloor

theorem atomic_hotspot_ge_serial (maxCollisions lat globalFloor : Nat) :
    serialHotspotTime maxCollisions lat ≤ atomicFloorGeneral maxCollisions lat globalFloor :=
  Nat.le_max_left _ _

theorem atomic_hotspot_ge_global (maxCollisions lat globalFloor : Nat) :
    globalFloor ≤ atomicFloorGeneral maxCollisions lat globalFloor :=
  Nat.le_max_right _ _

/-- When a hotspot bin's serial RMW floor dominates global throughput, any strictly larger
    hotspot collision count strictly lifts the atomic lower bound. -/
theorem atomic_hotspot_strict_dominance
    (cSmooth cHotspot lat globalFloor : Nat)
    (hLat : 0 < lat)
    (hColl : cSmooth < cHotspot)
    (hDom : globalFloor < serialHotspotTime cHotspot lat) :
    atomicFloorGeneral cSmooth lat globalFloor <
      atomicFloorGeneral cHotspot lat globalFloor := by
  unfold atomicFloorGeneral
  have hSerialLt : serialHotspotTime cSmooth lat < serialHotspotTime cHotspot lat :=
    Nat.mul_lt_mul_of_pos_right hColl hLat
  have hRhs : max (serialHotspotTime cHotspot lat) globalFloor =
      serialHotspotTime cHotspot lat :=
    Nat.max_eq_left (Nat.le_of_lt hDom)
  rw [hRhs]
  exact Nat.max_lt.2 ⟨hSerialLt, hDom⟩

/-- Block-local SMEM/register pre-reduction (`r ≥ 1`) monotonically reduces hotspot collisions. -/
theorem local_reduction_monotone (c r : Nat) (hr : 1 ≤ r) :
    ceilDiv c r ≤ c :=
  ceilDiv_le_self c r hr

/-- Pre-reduction by factor `r ≥ 1` monotonically lowers the serial hotspot time floor. -/
theorem local_reduction_serial_monotone (c r lat : Nat) (hr : 1 ≤ r) :
    serialHotspotTime (ceilDiv c r) lat ≤ serialHotspotTime c lat :=
  Nat.mul_le_mul_right lat (local_reduction_monotone c r hr)

/-- Pre-reduction by factor `r ≥ 1` cannot speed up the serial hotspot floor by more than `r×`. -/
theorem local_reduction_speedup_le_factor (c r lat : Nat) (hr : 1 ≤ r) :
    serialHotspotTime c lat ≤ r * serialHotspotTime (ceilDiv c r) lat := by
  unfold serialHotspotTime
  have hpos : 0 < r := by omega
  have hge : c ≤ ceilDiv c r * r := ceilDiv_mul_ge c r hpos
  calc
    c * lat ≤ (ceilDiv c r * r) * lat := Nat.mul_le_mul_right lat hge
    _ = r * (ceilDiv c r * lat) := by
      rw [Nat.mul_comm (ceilDiv c r) r, Nat.mul_assoc]

/-- For any collision histogram over `B` bins, peak bin collisions never exceed total atomics. -/
theorem atomic_collision_max_le_sum (counts : Nat → Nat) (numBins : Nat) :
    maxN counts numBins ≤ sumN counts numBins :=
  maxN_le_sumN counts numBins

/-! ## 3. Block-Sparse Attention & Skewed CTA Makespan Lower Bounds -/

def sparseBlocks (k : Nat → Nat) (nQ : Nat) : Nat :=
  sumN k nQ

def denseBlocks (nQ nKV : Nat) : Nat :=
  nQ * nKV

def sparseAttnFlops (activeBlocks blockM blockN headDim : Nat) : Nat :=
  4 * activeBlocks * blockM * blockN * headDim

def denseAttnFlops (nQ nKV blockM blockN headDim : Nat) : Nat :=
  4 * denseBlocks nQ nKV * blockM * blockN * headDim

/-- Sparse active blocks and sparse attention FLOPs never exceed dense totals. -/
theorem sparse_work_le_dense
    (k : Nat → Nat) (nQ nKV blockM blockN headDim : Nat)
    (hBound : ∀ i, i < nQ → k i ≤ nKV) :
    sparseBlocks k nQ ≤ denseBlocks nQ nKV ∧
    sparseAttnFlops (sparseBlocks k nQ) blockM blockN headDim ≤
      denseAttnFlops nQ nKV blockM blockN headDim := by
  have hBlk : sparseBlocks k nQ ≤ denseBlocks nQ nKV := by
    unfold sparseBlocks denseBlocks
    calc
      sumN k nQ ≤ sumN (fun _ => nKV) nQ := sumN_mono nQ hBound
      _ = nQ * nKV := sumN_const nKV nQ
  refine ⟨hBlk, ?_⟩
  unfold sparseAttnFlops denseAttnFlops
  have h1 : 4 * sparseBlocks k nQ ≤ 4 * denseBlocks nQ nKV :=
    Nat.mul_le_mul_left 4 hBlk
  have h2 : 4 * sparseBlocks k nQ * blockM ≤ 4 * denseBlocks nQ nKV * blockM :=
    Nat.mul_le_mul_right blockM h1
  have h3 : 4 * sparseBlocks k nQ * blockM * blockN ≤
      4 * denseBlocks nQ nKV * blockM * blockN :=
    Nat.mul_le_mul_right blockN h2
  exact Nat.mul_le_mul_right headDim h3

/-- Exact dense-to-sparse FLOPs overestimate ratio when `denseBlocks = ratio * activeBlocks`. -/
theorem sparse_dense_ratio_exact
    (nQ nKV activeBlocks ratio blockM blockN headDim : Nat)
    (hRatio : denseBlocks nQ nKV = ratio * activeBlocks) :
    denseAttnFlops nQ nKV blockM blockN headDim =
      ratio * sparseAttnFlops activeBlocks blockM blockN headDim := by
  unfold denseAttnFlops sparseAttnFlops
  rw [hRatio]
  ac_rfl

/-- Load assigned to processor `p` under schedule `assign : [0, n) → [0, P)`. -/
def procLoad (w assign : Nat → Nat) (n p : Nat) : Nat :=
  sumN (fun i => if assign i = p then w i else 0) n

/-- Schedule makespan across `P` processors. -/
def makespan (w assign : Nat → Nat) (n P : Nat) : Nat :=
  maxN (fun p => procLoad w assign n p) P

/-- Exact work conservation across all `P` processors for any valid task assignment. -/
theorem sum_procLoad_eq_total
    (w assign : Nat → Nat) (n P : Nat)
    (hValid : ∀ i, i < n → assign i < P) :
    sumN (fun p => procLoad w assign n p) P = sumN w n := by
  unfold procLoad
  rw [← sumN_swap (fun i p => if assign i = p then w i else 0) n P]
  apply sumN_ext
  intro i hi
  exact sumN_indicator P (assign i) (w i) (hValid i hi)

/-- Graham's straggler bound: makespan is at least the heaviest single CTA task. -/
theorem graham_makespan_ge_max
    (w assign : Nat → Nat) (n P : Nat)
    (hValid : ∀ i, i < n → assign i < P) :
    maxN w n ≤ makespan w assign n P := by
  rw [maxN_le_iff]
  intro i hi
  have hAssignLt : assign i < P := hValid i hi
  have hTaskLeProc : w i ≤ procLoad w assign n (assign i) := by
    unfold procLoad
    have hAt := le_sumN_at (fun j => if assign j = assign i then w j else 0) n i hi
    simpa using hAt
  have hProcLeMake : procLoad w assign n (assign i) ≤ makespan w assign n P :=
    le_maxN (fun p => procLoad w assign n p) P (assign i) hAssignLt
  exact Nat.le_trans hTaskLeProc hProcLeMake

/-- Graham's average-work bound: `P * makespan ≥ totalWork`, and `ceilDiv totalWork P ≤ makespan`. -/
theorem graham_makespan_ge_avg
    (w assign : Nat → Nat) (n P : Nat)
    (hP : 0 < P)
    (hValid : ∀ i, i < n → assign i < P) :
    sumN w n ≤ P * makespan w assign n P ∧
    ceilDiv (sumN w n) P ≤ makespan w assign n P := by
  have hProd : sumN w n ≤ P * makespan w assign n P := by
    rw [← sum_procLoad_eq_total w assign n P hValid]
    exact sumN_le_mul_maxN (fun p => procLoad w assign n p) P
  refine ⟨hProd, ?_⟩
  rw [ceilDiv_le_iff hP]
  simpa [Nat.mul_comm] using hProd

/-- Static Q-block CTA makespan lower bound `max(ceil(totalWork / P), maxTask)`. -/
def staticMakespanLB (w : Nat → Nat) (n P : Nat) : Nat :=
  max (ceilDiv (sumN w n) P) (maxN w n)

theorem graham_makespan_ge_static_lb
    (w assign : Nat → Nat) (n P : Nat)
    (hP : 0 < P)
    (hValid : ∀ i, i < n → assign i < P) :
    staticMakespanLB w n P ≤ makespan w assign n P := by
  unfold staticMakespanLB
  exact Nat.max_le.2
    ⟨(graham_makespan_ge_avg w assign n P hP hValid).2,
     graham_makespan_ge_max w assign n P hValid⟩

/-- For equal total work, a skewed CTA distribution (`maxTask > ceil(totalWork / P)`)
    strictly exceeds a balanced distribution's makespan lower bound. -/
theorem skewed_cta_strictly_beats_balanced_lb
    (wBal wSkew : Nat → Nat) (n P : Nat)
    (hEqTotal : sumN wBal n = sumN wSkew n)
    (hBal : maxN wBal n ≤ ceilDiv (sumN wBal n) P)
    (hSkew : ceilDiv (sumN wSkew n) P < maxN wSkew n) :
    staticMakespanLB wBal n P < staticMakespanLB wSkew n P := by
  unfold staticMakespanLB
  rw [Nat.max_eq_left hBal, hEqTotal, Nat.max_eq_right (Nat.le_of_lt hSkew)]
  exact hSkew

/-- For equal total work (even when `n < P`), a skewed distribution with strictly larger
    straggler strictly lifts the static makespan lower bound over a uniform distribution. -/
theorem skewed_cta_strictly_beats_uniform_lb
    (wUnif wSkew : Nat → Nat) (n P : Nat)
    (hEqTotal : sumN wUnif n = sumN wSkew n)
    (hMaxLt : maxN wUnif n < maxN wSkew n)
    (hSkewDom : ceilDiv (sumN wSkew n) P < maxN wSkew n) :
    staticMakespanLB wUnif n P < staticMakespanLB wSkew n P := by
  unfold staticMakespanLB
  rw [hEqTotal, Nat.max_eq_right (Nat.le_of_lt hSkewDom)]
  exact Nat.max_lt.2 ⟨hSkewDom, hMaxLt⟩

/-- Splitting a heavy Q-block across `k ≥ 1` KV chunks never increases per-CTA straggler work. -/
theorem split_kv_reduces_straggler (w k : Nat) (hk : 1 ≤ k) :
    ceilDiv w k ≤ w :=
  ceilDiv_le_self w k hk

/-- Splitting any nontrivial straggler (`w ≥ 2`) across `k ≥ 2` KV chunks strictly reduces it. -/
theorem split_kv_strictly_reduces_straggler (w k : Nat) (hw : 2 ≤ w) (hk : 2 ≤ k) :
    ceilDiv w k < w :=
  ceilDiv_lt_self hw hk

/-! ## 4. Concrete RTX 5090 Machine-Checked Witnesses -/

/-- Witness 1: 8k (`seq = 8192`, `block = 64` → `128 × 128` grid) at `12.5%` sparsity (`2048` blocks)
    yields an exact `8×` dense overcharge (`16384 = 8 * 2048`). -/
theorem rtx5090_8k_12p5pct_dense_overestimate :
    denseBlocks 128 128 = 16384 ∧
    16384 = 8 * 2048 ∧
    denseAttnFlops 128 128 64 64 128 = 8 * sparseAttnFlops 2048 64 64 128 := by
  refine ⟨by decide, by decide, ?_⟩
  exact sparse_dense_ratio_exact 128 128 2048 8 64 64 128 (by decide)

def rtx5090UniformTiles : Nat → Nat := fun _ => 16
def rtx5090HeavySkewTiles : Nat → Nat := fun i => if i < 16 then 128 else 0

theorem rtx5090_heavy_skew_sum : sumN rtx5090HeavySkewTiles 128 = 2048 := by
  have hSplit :
      ∀ m, sumN rtx5090HeavySkewTiles (16 + m) = sumN rtx5090HeavySkewTiles 16 := by
    intro m
    induction m with
    | zero => rfl
    | succ m ih =>
      change sumN rtx5090HeavySkewTiles (16 + m) + rtx5090HeavySkewTiles (16 + m) =
        sumN rtx5090HeavySkewTiles 16
      have h0 : rtx5090HeavySkewTiles (16 + m) = 0 := by
        unfold rtx5090HeavySkewTiles
        have : ¬ (16 + m < 16) := by omega
        simp [this]
      rw [h0, Nat.add_zero, ih]
  have hFirst : sumN rtx5090HeavySkewTiles 16 = 16 * 128 := by
    calc
      sumN rtx5090HeavySkewTiles 16 = sumN (fun _ => 128) 16 := by
        apply sumN_ext
        intro i hi
        simp [rtx5090HeavySkewTiles, hi]
      _ = 16 * 128 := sumN_const 128 16
  have h128 : (128 : Nat) = 16 + 112 := by decide
  rw [h128, hSplit 112, hFirst]

theorem rtx5090_heavy_skew_max : maxN rtx5090HeavySkewTiles 128 = 128 := by
  apply Nat.le_antisymm
  · rw [maxN_le_iff]
    intro i _
    unfold rtx5090HeavySkewTiles
    split <;> omega
  · have h0 := le_maxN rtx5090HeavySkewTiles 128 0 (by omega)
    simpa [rtx5090HeavySkewTiles] using h0

/-- Witness 2: RTX 5090 (`170` SMs), `2048` active blocks across `128` Q-tiles.
    Uniform (`16` blocks/tile) vs Heavy-Skew (`16` tiles × `128` blocks, `112` tiles × `0`)
    have identical total work `2048`, yet heavy skew lifts the static makespan floor `8×`
    (`16 → 128`, both strictly above average work `ceil(2048/170) = 13`). -/
theorem rtx5090_skewed_cta_witness :
    sumN rtx5090UniformTiles 128 = 2048 ∧
    sumN rtx5090HeavySkewTiles 128 = 2048 ∧
    ceilDiv 2048 170 = 13 ∧
    staticMakespanLB rtx5090UniformTiles 128 170 = 16 ∧
    staticMakespanLB rtx5090HeavySkewTiles 128 170 = 128 ∧
    staticMakespanLB rtx5090UniformTiles 128 170 <
      staticMakespanLB rtx5090HeavySkewTiles 128 170 := by
  have hUnifSum : sumN rtx5090UniformTiles 128 = 2048 := by
    unfold rtx5090UniformTiles
    rw [sumN_const]
  have hUnifMax : maxN rtx5090UniformTiles 128 = 16 :=
    maxN_const 16 128 (by omega)
  have hSkewSum : sumN rtx5090HeavySkewTiles 128 = 2048 := rtx5090_heavy_skew_sum
  have hSkewMax : maxN rtx5090HeavySkewTiles 128 = 128 := rtx5090_heavy_skew_max
  have hCeil : ceilDiv 2048 170 = 13 := by decide
  have hLbUnif : staticMakespanLB rtx5090UniformTiles 128 170 = 16 := by
    unfold staticMakespanLB
    rw [hUnifSum, hUnifMax, hCeil]
    decide
  have hLbSkew : staticMakespanLB rtx5090HeavySkewTiles 128 170 = 128 := by
    unfold staticMakespanLB
    rw [hSkewSum, hSkewMax, hCeil]
    decide
  have hLt : staticMakespanLB rtx5090UniformTiles 128 170 <
      staticMakespanLB rtx5090HeavySkewTiles 128 170 :=
    skewed_cta_strictly_beats_uniform_lb rtx5090UniformTiles rtx5090HeavySkewTiles 128 170
      (by rw [hUnifSum, hSkewSum])
      (by rw [hUnifMax, hSkewMax]; decide)
      (by rw [hSkewSum, hSkewMax, hCeil]; decide)
  exact ⟨hUnifSum, hSkewSum, hCeil, hLbUnif, hLbSkew, hLt⟩

/-- Witness 3: RTX 5090 DCNv4 (`16 × 56 × 56 × 256, K = 9`, `462,422,016` gather/atomic events).
    Hotspot collisions (`28,224`) strictly dominate smooth collisions (`36`) at `12 ns/atomic`
    even above the `43,000 ns` (`43 us`) compulsory backward HBM IO floor (`43,000 < 338,688`),
    and irregular gathers (`16` sectors/warp) strictly amplify forward bytes `8×` over ideal
    coalesced gathers (`2` sectors/warp). -/
theorem rtx5090_dcnv4_hotspot_witness :
    serialHotspotTime 36 12 = 432 ∧
    serialHotspotTime 28224 12 = 338688 ∧
    atomicFloorGeneral 36 12 43000 < atomicFloorGeneral 28224 12 43000 ∧
    minIdealSectors 32 2 32 = 2 ∧
    sectorAmplifiedBytes 462422016 32 2 32 = idealGatherBytes 462422016 2 ∧
    sectorAmplifiedBytes 462422016 32 2 32 < sectorAmplifiedBytes 462422016 32 16 32 ∧
    sectorAmplifiedBytes 462422016 32 16 32 = 8 * idealGatherBytes 462422016 2 := by
  refine ⟨by decide, by decide, ?_, by decide, by decide, ?_, by decide⟩
  · exact atomic_hotspot_strict_dominance 36 28224 12 43000
      (by decide) (by decide) (by decide)
  · exact gather_sector_amp_strict_mono 462422016 32 2 16 32
      (by decide) (by decide) (by decide) (by decide)

/-- Witness 4: RTX 5090 DCNv4 (`16 × 56 × 56 × 256, BF16`) input feature map (`25,690,112 B`)
    fits strictly inside the `96 MiB` (`100,663,296 B`) L2 cache, so cache-tiered HBM collapses
    to compulsory traffic (`51,380,224 B`), strictly below no-cache streaming (`950,534,144 B`). -/
theorem rtx5090_dcnv4_l2_resident_witness :
    25690112 ≤ 100663296 ∧
    tieredHbmBytesScaled 25690112 100663296 924844032 = 25690112 * 25690112 ∧
    min 25690112 924844032 + 25690112 < 924844032 + 25690112 := by
  refine ⟨by decide, ?_, by decide⟩
  rw [cache_tiered_hbm_resident 25690112 100663296 924844032 (by decide)]
  decide

end IrregularSparseAtomicBounds
