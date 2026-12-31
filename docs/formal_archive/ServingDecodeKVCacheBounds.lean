import Std

set_option autoImplicit false
set_option maxHeartbeats 4000000
set_option maxRecDepth 8192

namespace PerfRuler.ServingKV

/-!
ServingDecodeKVCacheBounds.lean

Times use one common unit. Bandwidth and compute rates refer to the same replica
as the byte and FLOP counts. All hardware examples are analytical witnesses.

Three qualifications affect the statements:
* At acceptance probability zero and draft length zero, the proposed strict
  universal speedup inequality is an equality.
* For acceptance probability 4/5 and round parameters (10, 1, 0), the optimal
  draft length is 6. Length 5 still admits a strictly improving step.
* A strictly positive chunking tax requires a positive fixed cost and at least
  two compulsory chunks.

The file was reasoned from the supplied excerpts without running Lean.
-/

/-! ## Arithmetic used by the resource models -/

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

private theorem cancelDiv (a : Rat) {d : Rat} (hd : 0 < d) :
    (a / d) * d = a := by
  have hi : d⁻¹ * d = 1 := by
    apply Rat.inv_mul_cancel <;> grind
  rw [Rat.div_def, Rat.mul_assoc, hi]
  grind

private theorem divLE (a b : Rat) {d : Rat} (hd : 0 < d) :
    a / d ≤ b ↔ a ≤ b * d := by
  have h := scaleLE (a / d) b hd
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

private theorem minCases (a b : Rat) :
    (min a b = a ∧ a ≤ b) ∨ (min a b = b ∧ b ≤ a) := by
  first
  | grind
  | change ((if a ≤ b then a else b) = a ∧ a ≤ b) ∨
           ((if a ≤ b then a else b) = b ∧ b ≤ a)
    split <;> grind
  | by_cases h : a ≤ b
    · exact Or.inl ⟨min_eq_left h, h⟩
    · have h' : b ≤ a := by grind
      exact Or.inr ⟨min_eq_right h', h'⟩

private theorem maxCases (a b : Rat) :
    (max a b = b ∧ a ≤ b) ∨ (max a b = a ∧ b ≤ a) := by
  first
  | grind
  | change ((if a ≤ b then b else a) = b ∧ a ≤ b) ∨
           ((if a ≤ b then b else a) = a ∧ b ≤ a)
    split <;> grind
  | by_cases h : a ≤ b
    · exact Or.inl ⟨max_eq_right h, h⟩
    · have h' : b ≤ a := by grind
      exact Or.inr ⟨max_eq_left h', h'⟩

private theorem intoMin {x a b : Rat} (ha : x ≤ a) (hb : x ≤ b) :
    x ≤ min a b := by
  have h := minCases a b
  grind

private theorem outMax {x a b : Rat} (ha : a ≤ x) (hb : b ≤ x) :
    max a b ≤ x := by
  have h := maxCases a b
  grind

private theorem castSucc (n : Nat) : ((n + 1 : Nat) : Rat) = (n : Rat) + 1 := by
  first
  | exact Rat.natCast_succ n
  | rfl
  | simp <;> grind
  | grind

private theorem walk (f : Nat → Rat) {i j : Nat} (hij : i ≤ j)
    (hs : ∀ k, i ≤ k → k < j → f k ≤ f (k + 1)) : f i ≤ f j := by
  induction j with
  | zero =>
    have e : i = 0 := by omega
    subst i
    grind
  | succ j ih =>
    by_cases e : i = j + 1
    · subst i
      grind
    · have h₁ := ih (show i ≤ j by omega)
          (fun k hk hkj => hs k hk (by omega))
      have h₂ := hs j (by omega) (by omega)
      grind

private theorem castMono {i j : Nat} (h : i ≤ j) : (i : Rat) ≤ (j : Rat) := by
  apply walk (fun n => (n : Rat)) h
  intro k _ _
  change (k : Rat) ≤ ((k + 1 : Nat) : Rat)
  rw [castSucc]
  grind

private theorem castNN (n : Nat) : (0 : Rat) ≤ (n : Rat) := by
  exact castMono (Nat.zero_le n)

private theorem castPositive {n : Nat} (h : 0 < n) : (0 : Rat) < (n : Rat) := by
  have hc := castMono (show 1 ≤ n by omega)
  change (1 : Rat) ≤ (n : Rat) at hc
  grind

/-! ## 1. Resident decode and interactive service -/

structure ServingBatchState where
  (v req batch : Nat)
  (kv weight peak flops bandwidth serial tpot : Rat)
  (vPos : 0 < v)
  (reqPos : 0 < req)
  (batchPos : 1 ≤ batch)
  (kvPos : 0 < kv)
  (weightPos : 0 < weight)
  (peakPos : 0 < peak)
  (flopsPos : 0 < flops)
  (bandwidthPos : 0 < bandwidth)
  (serialNN : 0 ≤ serial)
  (timePos : 0 < tpot)
  (resident : batch * req ≤ v)
  (reads : weight + (batch : Rat) * kv ≤ bandwidth * tpot)
  (work : (batch : Rat) * flops ≤ peak * tpot)
  (launch : serial ≤ tpot)

def batchCap (s : ServingBatchState) : Rat := ((s.v / s.req : Nat) : Rat)

def throughput (s : ServingBatchState) : Rat := (s.batch : Rat) / s.tpot

theorem vram_max_batch_bound (s : ServingBatchState) : s.batch ≤ s.v / s.req := by
  exact (Nat.le_div_iff_mul_le s.reqPos).2 s.resident

private theorem batchRange (s : ServingBatchState) :
    1 ≤ (s.batch : Rat) ∧ (s.batch : Rat) ≤ batchCap s :=
  ⟨castMono s.batchPos, castMono (vram_max_batch_bound s)⟩

theorem coupled_strictly_tightens_uncoupled_kv_bound
    {B kv W m : Rat} (hB : 0 < B) (hk : 0 < kv) (hW : 0 < W) (hm : 0 < m) :
    B / (kv + W / m) < B / kv := by
  have hp := divPos hW hm
  apply (crossLT B B (show 0 < kv + W / m by grind) hk).2
  have h := mulLT (show kv < kv + W / m by grind) hB
  grind

private theorem rateFromFloor (s : ServingBatchState) {d : Rat}
    (hd : 0 < d) (ht : d ≤ s.tpot) : throughput s ≤ batchCap s / d := by
  obtain ⟨hb, hm⟩ := batchRange s
  apply (crossLE (s.batch : Rat) (batchCap s) s.timePos hd).2
  have h₁ := mulLE ht (show 0 ≤ (s.batch : Rat) by grind)
  have h₂ := mulLE hm (show 0 ≤ s.tpot by have h := s.timePos; grind)
  grind

theorem coupled_decode_throughput_ceiling (s : ServingBatchState) {tpotMin : Rat}
    (hmin : 0 < tpotMin) (ht : tpotMin ≤ s.tpot) :
    throughput s ≤ s.bandwidth / (s.kv + s.weight / batchCap s) ∧
    throughput s ≤ s.bandwidth / s.kv ∧
    throughput s ≤ s.peak / s.flops ∧
    (0 < s.serial → throughput s ≤ batchCap s / s.serial) ∧
    throughput s ≤ batchCap s / tpotMin ∧
    throughput s ≤ min (s.bandwidth / (s.kv + s.weight / batchCap s))
      (min (s.peak / s.flops) (batchCap s / tpotMin)) := by
  obtain ⟨hb, hm⟩ := batchRange s
  have hcap : 0 < batchCap s := by grind
  have hw := divPos s.weightPos hcap
  have hden : 0 < s.kv + s.weight / batchCap s := by
    have h := s.kvPos
    grind
  have hshare := mulLE hm (show 0 ≤ s.weight / batchCap s by grind)
  have heq := cancelDiv s.weight hcap
  have hread := s.reads
  have coupled : throughput s ≤ s.bandwidth / (s.kv + s.weight / batchCap s) := by
    apply (crossLE (s.batch : Rat) s.bandwidth s.timePos hden).2
    grind
  have strict := coupled_strictly_tightens_uncoupled_kv_bound
    s.bandwidthPos s.kvPos s.weightPos hcap
  have compute : throughput s ≤ s.peak / s.flops :=
    (crossLE (s.batch : Rat) s.peak s.timePos s.flopsPos).2 s.work
  have floorCap := rateFromFloor s hmin ht
  exact ⟨coupled, by grind, compute, fun h => rateFromFloor s h s.launch,
    floorCap, intoMin coupled (intoMin compute floorCap)⟩

theorem tpot_slo_feasible_batch_cap (s : ServingBatchState) {slo : Rat}
    (hs : s.tpot ≤ slo) :
    (s.batch : Rat) ≤ min (batchCap s)
      (min ((s.bandwidth * slo - s.weight) / s.kv) (s.peak * slo / s.flops)) := by
  have hw := mulLE hs (show 0 ≤ s.bandwidth by have h := s.bandwidthPos; grind)
  have hf := mulLE hs (show 0 ≤ s.peak by have h := s.peakPos; grind)
  apply intoMin (batchRange s).2
  apply intoMin
  · apply (leDiv _ _ s.kvPos).2
    have h := s.reads
    grind
  · apply (leDiv _ _ s.flopsPos).2
    have h := s.work
    grind

def prefillFloor (s : ServingBatchState) (P kvWrite cPre tPreLat : Rat) : Rat :=
  max ((s.weight + P * kvWrite) / s.bandwidth) (max (P * cPre / s.peak) tPreLat)

def decodeFloor (s : ServingBatchState) : Rat :=
  max ((s.weight + (s.batch : Rat) * s.kv) / s.bandwidth)
    (max ((s.batch : Rat) * s.flops / s.peak) s.serial)

/-- Exact feasible half-line in the three-resource prefill model. -/
theorem ttft_floor_exact (s : ServingBatchState) (P q c lat T : Rat) :
    (s.weight + P * q ≤ s.bandwidth * T ∧ P * c ≤ s.peak * T ∧ lat ≤ T) ↔
    prefillFloor s P q c lat ≤ T := by
  have h₁ := divLE (s.weight + P * q) T s.bandwidthPos
  have h₂ := divLE (P * c) T s.peakPos
  have h₃ := maxCases (P * c / s.peak) lat
  have h₄ := maxCases ((s.weight + P * q) / s.bandwidth) (max (P * c / s.peak) lat)
  unfold prefillFloor
  grind

/-- `mix` is exposed prefill time per decode step per unit TTFT. The pure model
uses zero. For the multi-request generation-point model it is fraction / steps. -/
theorem ttft_tpot_pareto_frontier (s : ServingBatchState)
    {P q c lat ttft mix itl : Rat}
    (hmem : s.weight + P * q ≤ s.bandwidth * ttft)
    (hwork : P * c ≤ s.peak * ttft) (hlat : lat ≤ ttft)
    (hmix : 0 ≤ mix) (hcharge : s.tpot + mix * ttft ≤ itl)
    (hpre : 0 ≤ prefillFloor s P q c lat) :
    prefillFloor s P q c lat ≤ ttft ∧
    decodeFloor s + mix * prefillFloor s P q c lat ≤ itl ∧
    (s.batch : Rat) / itl ≤
      (s.batch : Rat) / (decodeFloor s + mix * prefillFloor s P q c lat) := by
  have hp := (ttft_floor_exact s P q c lat ttft).1 ⟨hmem, hwork, hlat⟩
  have h₁ : (s.weight + (s.batch : Rat) * s.kv) / s.bandwidth ≤ s.tpot := by
    apply (divLE _ _ s.bandwidthPos).2
    have h := s.reads
    grind
  have h₂ : (s.batch : Rat) * s.flops / s.peak ≤ s.tpot := by
    apply (divLE _ _ s.peakPos).2
    have h := s.work
    grind
  have hd : decodeFloor s ≤ s.tpot := outMax h₁ (outMax h₂ s.launch)
  have hb := castPositive s.batchPos
  have hc := divPos (prodPos hb s.flopsPos) s.peakPos
  have hdp : 0 < decodeFloor s := by
    have m := maxCases ((s.batch : Rat) * s.flops / s.peak) s.serial
    have n := maxCases ((s.weight + (s.batch : Rat) * s.kv) / s.bandwidth)
      (max ((s.batch : Rat) * s.flops / s.peak) s.serial)
    unfold decodeFloor
    grind
  have hn := prodNN hmix hpre
  have hm := mulLE hp hmix
  have hfloor : decodeFloor s + mix * prefillFloor s P q c lat ≤ itl := by grind
  have hpos : 0 < decodeFloor s + mix * prefillFloor s P q c lat := by grind
  refine ⟨hp, hfloor, ?_⟩
  apply (crossLE _ _ (show 0 < itl by grind) hpos).2
  have h := mulLE hfloor (show 0 ≤ (s.batch : Rat) by grind)
  grind

/-- Llama-3-family 70B GQA, a 32K-capable configuration, 80 layers, 8 KV
heads, head dimension 128, BF16 KV. One H100 SXM modeled at 80 decimal GB
and 3.35 TB/s, with 35 GB streamed weights and 5 GB reserved. -/
theorem llama70b_h100_long_context_witness :
    let kv : Nat := 32768 * 80 * 8 * 128 * 2 * 2
    let m := (80000000000 - 35000000000 - 5000000000 : Nat) / kv
    m = 3 ∧
    2 * ((3350000000000 : Rat) / ((kv : Rat) + 35000000000 / (m : Rat))) <
      (3350000000000 : Rat) / (kv : Rat) := by
  dsimp only
  refine ⟨by decide, ?_⟩
  have h1 : (80000000000 - 35000000000 - 5000000000 : Nat) / (32768 * 80 * 8 * 128 * 2 * 2) = 3 := by decide
  have h2 : 32768 * 80 * 8 * 128 * 2 * 2 = 10737418240 := by decide
  rw [h1, h2]
  grind

/-! ## 2. Page rounding and prefix sharing -/

def tally {α : Type} (f : α → Nat) : List α → Nat
  | [] => 0
  | x :: xs => f x + tally f xs

def sumList (xs : List Nat) : Nat := tally id xs
def ceilDiv (a d : Nat) : Nat := (a + d - 1) / d
def seqWaste (d x : Nat) : Nat := if x % d = 0 then 0 else d - x % d
def sumWaste (d : Nat) := tally (seqWaste d)
def sumPagedBlocks (d : Nat) := tally (fun x => ceilDiv x d)
def sumPagedAlloc (d : Nat) := tally (fun x => ceilDiv x d * d)

private theorem divAt {a d k : Nat} (hd : 0 < d)
    (lo : k * d ≤ a) (hi : a < (k + 1) * d) : a / d = k := by
  have l : k ≤ a / d := (Nat.le_div_iff_mul_le hd).2 lo
  have u : a / d < k + 1 := (Nat.div_lt_iff_lt_mul hd).2 hi
  omega

private theorem divBounds (a : Nat) {d : Nat} (hd : 0 < d) :
    (a / d) * d ≤ a ∧ a < (a / d + 1) * d := by
  exact ⟨(Nat.le_div_iff_mul_le hd).1 (Nat.le_refl _),
    (Nat.div_lt_iff_lt_mul hd).1 (Nat.lt_succ_self _)⟩

private theorem ceilLE (a k : Nat) {d : Nat} (hd : 0 < d) :
    ceilDiv a d ≤ k ↔ a ≤ k * d := by
  unfold ceilDiv
  constructor
  · intro h
    have h' : (a + d - 1) / d < k + 1 := by omega
    have hh := (Nat.div_lt_iff_lt_mul hd).1 h'
    rw [Nat.add_mul, Nat.one_mul] at hh
    omega
  · intro h
    have hh : a + d - 1 < (k + 1) * d := by
      rw [Nat.add_mul, Nat.one_mul]
      omega
    have h' := (Nat.div_lt_iff_lt_mul hd).2 hh
    omega

theorem paged_kv_sequence_residue (x : Nat) {d : Nat} (hd : 0 < d) :
    ceilDiv x d * d = x + seqWaste d x := by
  have hr := Nat.mod_lt x hd
  have he : x % d + (x / d) * d = x := by
    simpa only [Nat.mul_comm] using Nat.mod_add_div x d
  by_cases hz : x % d = 0
  · have hq : ceilDiv x d = x / d := by
      apply divAt hd
      · omega
      · rw [Nat.add_mul, Nat.one_mul]
        omega
    rw [hq]
    simp [seqWaste, hz]
    omega
  · have hq : ceilDiv x d = x / d + 1 := by
      apply divAt hd
      · rw [Nat.add_mul, Nat.one_mul]
        omega
      · simp only [Nat.add_mul, Nat.one_mul]
        omega
    rw [hq, Nat.add_mul, Nat.one_mul]
    simp [seqWaste, hz] <;> omega

theorem paged_kv_waste_exact_residue (xs : List Nat) {d : Nat} (hd : 0 < d) :
    sumPagedAlloc d xs = sumList xs + sumWaste d xs := by
  induction xs with
  | nil => rfl
  | cons x xs ih =>
    change ceilDiv x d * d + sumPagedAlloc d xs =
      (x + sumList xs) + (seqWaste d x + sumWaste d xs)
    rw [paged_kv_sequence_residue x hd, ih]
    omega

theorem paged_kv_alloc_ge_exact (xs : List Nat) {d : Nat} (hd : 0 < d) :
    sumList xs ≤ sumPagedAlloc d xs := by
  rw [paged_kv_waste_exact_residue xs hd]
  omega

private theorem tallyCap {α : Type} (f : α → Nat) (xs : List α) (cap : Nat)
    (h : ∀ x ∈ xs, f x ≤ cap) : tally f xs ≤ xs.length * cap := by
  induction xs with
  | nil => simp [tally]
  | cons x xs ih =>
    have hx := h x (by simp)
    have ht := ih (fun y hy => h y (by simp [hy]))
    change f x + tally f xs ≤ (xs.length + 1) * cap
    rw [Nat.add_mul, Nat.one_mul]
    omega

theorem paged_kv_worst_case_waste_bound (xs : List Nat) {d : Nat} (hd : 0 < d) :
    sumPagedAlloc d xs ≤ sumList xs + xs.length * (d - 1) ∧
    sumWaste d xs ≤ xs.length * (d - 1) := by
  have h : sumWaste d xs ≤ xs.length * (d - 1) := by
    apply tallyCap
    intro x _
    unfold seqWaste
    split <;> omega
  rw [paged_kv_waste_exact_residue xs hd]
  omega

theorem paged_kv_worst_case_attained (ks : List Nat) {d : Nat} (hd : 0 < d) :
    sumWaste d (ks.map (fun k => k * d + 1)) = ks.length * (d - 1) := by
  induction ks with
  | nil => simp [sumWaste, tally]
  | cons k ks ih =>
    have hc : ceilDiv (k * d + 1) d = k + 1 := by
      apply divAt hd
      · rw [Nat.add_mul, Nat.one_mul]
        omega
      · simp only [Nat.add_mul, Nat.one_mul]
        omega
    have hx := paged_kv_sequence_residue (k * d + 1) hd
    rw [hc, Nat.add_mul, Nat.one_mul] at hx
    change seqWaste d (k * d + 1) + sumWaste d (ks.map (fun j => j * d + 1)) =
      (ks.length + 1) * (d - 1)
    rw [ih, Nat.add_mul, Nat.one_mul]
    omega

/-- The first `n` lengths in the cycle are 1 through `n`, inclusive. -/
def cyclePrefix (d : Nat) : Nat → Nat
  | 0 => 0
  | n + 1 => cyclePrefix d n + seqWaste d (n + 1)

def sumWasteCycle (d : Nat) := cyclePrefix d d

private def triangular : Nat → Nat
  | 0 => 0
  | n + 1 => triangular n + n

private theorem cycleComplement {d : Nat} (_hd : 0 < d) (n : Nat) (hn : n ≤ d) :
    cyclePrefix d n + triangular (d - n) = triangular d := by
  induction n with
  | zero => simp [cyclePrefix]
  | succ n ih =>
    have hprev := ih (by omega)
    have he : d - n = (d - (n + 1)) + 1 := by omega
    have hw : seqWaste d (n + 1) = d - (n + 1) := by
      by_cases eq : n + 1 = d
      · simp [seqWaste, eq]
      · have lt : n + 1 < d := by omega
        simp [seqWaste, Nat.mod_eq_of_lt lt]
    rw [he] at hprev
    change cyclePrefix d n + (triangular (d - (n + 1)) + (d - (n + 1))) =
      triangular d at hprev
    change cyclePrefix d n + seqWaste d (n + 1) + triangular (d - (n + 1)) =
      triangular d
    omega

private theorem twiceTri (d : Nat) : 2 * triangular d = d * (d - 1) := by
  induction d with
  | zero => decide
  | succ n ih =>
    cases n with
    | zero => decide
    | succ k =>
      change 2 * (triangular (k + 1) + (k + 1)) = (k + 2) * (k + 1)
      change 2 * triangular (k + 1) = (k + 1) * k at ih
      rw [Nat.mul_add]
      simp only [Nat.add_mul, Nat.mul_add, Nat.one_mul, Nat.mul_one, Nat.two_mul] at *
      omega

theorem paged_kv_uniform_average_waste_identity {d : Nat} (hd : 0 < d) :
    2 * sumWasteCycle d = d * (d - 1) := by
  have h := cycleComplement hd d (Nat.le_refl d)
  have e : sumWasteCycle d = triangular d := by
    simpa [sumWasteCycle, triangular] using h
  rw [e, twiceTri]

theorem paged_kv_tightens_batch_capacity {pages d L slots : Nat}
    (hd : 0 < d) (hslots : pages * d = slots) (hr : L % d ≠ 0) :
    pages / ceilDiv L d ≤ slots / L := by
  have hL : 0 < L := by
    cases L with
    | zero => simp at hr
    | succ n => omega
  have alloc := (ceilLE L (ceilDiv L d) hd).1 (Nat.le_refl _)
  have hc : 0 < ceilDiv L d := by
    by_cases e : ceilDiv L d = 0
    · rw [e, Nat.zero_mul] at alloc
      omega
    · omega
  have a := Nat.mul_le_mul_left (pages / ceilDiv L d) alloc
  have b := Nat.mul_le_mul_right d (divBounds pages hc).1
  apply (Nat.le_div_iff_mul_le hL).2
  rw [Nat.mul_assoc] at b
  omega

theorem paged_kv_strict_capacity_witness :
    5 / ceilDiv 5 4 = 2 ∧ (5 * 4 : Nat) / 5 = 4 ∧ 5 / ceilDiv 5 4 < (5 * 4) / 5 := by
  decide

def uniqueTokens (p : Nat) (xs : List Nat) := p + tally (fun x => x - p) xs

private theorem tallyShift {α : Type} (f t : α → Nat) (p : Nat) (xs : List α)
    (h : ∀ x ∈ xs, p + t x = f x) :
    tally t xs + xs.length * p = tally f xs := by
  induction xs with
  | nil => simp [tally]
  | cons x xs ih =>
    have hx := h x (by simp)
    have ht := ih (fun y hy => h y (by simp [hy]))
    change t x + tally t xs + (xs.length + 1) * p = f x + tally f xs
    rw [Nat.add_mul, Nat.one_mul]
    omega

private theorem copies (n p : Nat) (hn : 1 ≤ n) :
    (n - 1) * p + p = n * p := by
  have e : n - 1 + 1 = n := by omega
  calc
    (n - 1) * p + p = (n - 1 + 1) * p := by rw [Nat.add_mul, Nat.one_mul]
    _ = n * p := by rw [e]

theorem prefix_sharing_unpaged_exact_floor (p : Nat) (xs : List Nat)
    (hn : 1 ≤ xs.length) (hp : ∀ x ∈ xs, p ≤ x) :
    uniqueTokens p xs + (xs.length - 1) * p = sumList xs := by
  have h := tallyShift id (fun x => x - p) p xs (by
    intro x hx
    have h := hp x hx
    change p + (x - p) = x
    omega)
  have hc := copies xs.length p hn
  unfold uniqueTokens sumList
  omega

theorem prefix_sharing_byte_savings (p bytes : Nat) (xs : List Nat)
    (hn : 1 ≤ xs.length) (hp : ∀ x ∈ xs, p ≤ x) :
    uniqueTokens p xs * bytes + ((xs.length - 1) * p) * bytes = sumList xs * bytes := by
  rw [← Nat.add_mul, prefix_sharing_unpaged_exact_floor p xs hn hp]

private theorem ceilTranslate (q r : Nat) {d : Nat} (hd : 0 < d) :
    ceilDiv (q * d + r) d = q + ceilDiv r d := by
  obtain ⟨hl, hu⟩ := divBounds (r + d - 1) hd
  change (q * d + r + d - 1) / d = q + (r + d - 1) / d
  apply divAt hd
  · rw [Nat.add_mul]
    omega
  · simp only [Nat.add_mul, Nat.one_mul] at hu ⊢
    omega

def pagedSharedBlocks (d p : Nat) (xs : List Nat) : Nat :=
  p / d + tally (fun x => ceilDiv (x - (p / d) * d) d) xs

theorem prefix_sharing_paged_block_floor (p : Nat) (xs : List Nat) {d : Nat}
    (hd : 0 < d) (hn : 1 ≤ xs.length) (hp : ∀ x ∈ xs, p ≤ x) :
    pagedSharedBlocks d p xs + (xs.length - 1) * (p / d) = sumPagedBlocks d xs := by
  have h := tallyShift (fun x => ceilDiv x d)
    (fun x => ceilDiv (x - (p / d) * d) d) (p / d) xs (by
      intro x hx
      have h₁ := (divBounds p hd).1
      have h₂ := hp x hx
      have e : (p / d) * d + (x - (p / d) * d) = x := by omega
      have ht := ceilTranslate (p / d) (x - (p / d) * d) hd
      rw [e] at ht
      exact ht.symm)
  have hc := copies xs.length (p / d) hn
  unfold pagedSharedBlocks sumPagedBlocks
  omega

/-- The incomplete prefix occupies exactly one private tail page per request
under full-page-only sharing. Its payload is exactly `p % d` tokens per copy. -/
theorem prefix_sharing_partial_page {p d x : Nat} (hd : 0 < d)
    (hr : p % d ≠ 0) (hp : p ≤ x) :
    p - (p / d) * d = p % d ∧ p % d ≤ d - 1 ∧
    ceilDiv (p % d) d = 1 ∧ 1 ≤ ceilDiv (x - (p / d) * d) d := by
  have hm : p % d + (p / d) * d = p := by
    simpa only [Nat.mul_comm] using Nat.mod_add_div p d
  have hl := Nat.mod_lt p hd
  have upper := (ceilLE (p % d) 1 hd).2 (by simpa using (show p % d ≤ d by omega))
  have lower (a : Nat) (ha : 0 < a) : 1 ≤ ceilDiv a d := by
    by_cases e : ceilDiv a d ≤ 0
    · have bad := (ceilLE a 0 hd).1 e
      simp at bad
      omega
    · omega
  have l := lower (p % d) (by omega)
  exact ⟨by omega, by omega, by omega, lower _ (by omega)⟩

/-! ## 3. Speculative rounds

A round emits one guaranteed token and one additional token for each accepted
prefix of the draft. Conditional acceptance probability is constant along that
prefix. The ratio is round time divided by expected output, i.e. long-run
time per emitted token under repeated rounds.
-/

def geomSum (a : Rat) : Nat → Rat
  | 0 => 1
  | g + 1 => geomSum a g + a ^ (g + 1)

def roundLat (v d c : Rat) (g : Nat) : Rat := v + (d + c) * (g : Rat)
def specLatency (a v d c : Rat) (g : Nat) : Rat := roundLat v d c g / geomSum a g
def phi (a : Rat) (g : Nat) : Rat :=
  (geomSum a g - (g : Rat) * a ^ (g + 1)) / a ^ (g + 1)

private theorem powStep (a : Rat) (n : Nat) : a ^ (n + 1) = a ^ n * a := by
  first
  | exact Rat.pow_succ a n
  | rfl
  | simp [Rat.pow_succ] <;> grind
  | grind

private theorem powNN {a : Rat} (ha : 0 ≤ a) (n : Nat) : 0 ≤ a ^ n := by
  induction n with
  | zero => simp; grind
  | succ n ih =>
    rw [powStep]
    exact prodNN ih ha

private theorem powPositive {a : Rat} (ha : 0 < a) (n : Nat) : 0 < a ^ n := by
  induction n with
  | zero => simp; grind
  | succ n ih =>
    rw [powStep]
    exact prodPos ih ha

theorem geomSum_closed_form (a : Rat) (g : Nat) :
    (1 - a) * geomSum a g = 1 - a ^ (g + 1) := by
  induction g with
  | zero => simp [geomSum] <;> grind
  | succ g ih =>
    rw [geomSum, powStep a (g + 1)]
    grind

theorem geomSum_pos {a : Rat} (ha : 0 ≤ a) (g : Nat) : 1 ≤ geomSum a g := by
  induction g with
  | zero => simp [geomSum]
  | succ g ih =>
    have h := powNN ha (g + 1)
    rw [geomSum]
    grind

private theorem geomPositive {a : Rat} (ha : 0 ≤ a) (g : Nat) : 0 < geomSum a g := by
  have h := geomSum_pos ha g
  grind

private theorem ratDivOne (x : Rat) : x / 1 = x := by
  have h := cancelDiv x (by grind : (0 : Rat) < 1)
  grind

private theorem ratioLE (x y s t : Rat) (hs : 0 < s) (ht : 0 < t) :
    x / s ≤ y / t ↔ x * t ≤ y * s :=
  crossLE x y hs ht

private theorem nextGeom (a : Rat) (n : Nat) :
    geomSum a (n + 1) = geomSum a n + a ^ (n + 1) := rfl

private theorem nextCast (n : Nat) : ((n + 1 : Nat) : Rat) = (n : Rat) + 1 :=
  castSucc n

private theorem geomGt (a : Rat) (n : Nat) (ha : 0 ≤ a) : 0 < geomSum a n :=
  geomPositive ha n

theorem specLatency_step_le_iff (a v d c : Rat) (g : Nat)
    (ha : 0 < a) (_ha₁ : a < 1) (_hv : 0 < v) (hc : 0 < d + c) :
    specLatency a v d c (g + 1) ≤ specLatency a v d c g ↔
      phi a g ≤ v / (d + c) := by
  have ha₀ : 0 ≤ a := by grind
  have hp : 0 < a ^ (g + 1) := powPositive ha (g + 1)
  unfold specLatency phi
  rw [ratioLE _ _ _ _ (geomGt a (g + 1) ha₀) (geomGt a g ha₀),
      ratioLE _ _ _ _ hp hc]
  unfold roundLat
  rw [nextGeom a g, nextCast g]
  grind

private theorem servingRatioLT (x y s t : Rat) (hs : 0 < s) (ht : 0 < t) :
    x / s < y / t ↔ x * t < y * s :=
  crossLT x y hs ht

theorem specLatency_step_lt_iff (a v d c : Rat) (g : Nat)
    (ha : 0 < a) (_ha₁ : a < 1) (_hv : 0 < v) (hc : 0 < d + c) :
    specLatency a v d c (g + 1) < specLatency a v d c g ↔
      phi a g < v / (d + c) := by
  have ha₀ : 0 ≤ a := by grind
  have hp : 0 < a ^ (g + 1) := powPositive ha (g + 1)
  unfold specLatency phi
  rw [servingRatioLT _ _ _ _ (geomGt a (g + 1) ha₀) (geomGt a g ha₀),
      servingRatioLT _ _ _ _ hp hc]
  unfold roundLat
  rw [nextGeom a g, nextCast g]
  grind

private theorem servingPowNext (a : Rat) (n : Nat) :
    a ^ (n + 1) = a ^ n * a := powStep a n

theorem phi_step_identity (a : Rat) (g : Nat) (ha : 0 < a) :
    phi a (g + 1) - phi a g =
      geomSum a (g + 1) * (1 - a) / a ^ (g + 2) := by
  have clearPhi (n : Nat) :
      phi a n * a ^ (n + 1) = geomSum a n - (n : Rat) * a ^ (n + 1) := by
    have hp : 0 < a ^ (n + 1) := powPositive ha (n + 1)
    unfold phi
    exact cancelDiv _ hp
  have hq : a ^ (g + 2) = a ^ (g + 1) * a := servingPowNext a (g + 1)
  have shifted : phi a g * a ^ (g + 2) =
      (geomSum a g - (g : Rat) * a ^ (g + 1)) * a := by
    rw [hq, ← Rat.mul_assoc, clearPhi g]
  have scaled : (phi a (g + 1) - phi a g) * a ^ (g + 2) =
      geomSum a (g + 1) * (1 - a) := by
    calc
      _ = phi a (g + 1) * a ^ (g + 2) - phi a g * a ^ (g + 2) := by grind
      _ = _ := by
        rw [clearPhi (g + 1), shifted, nextCast g, nextGeom a g, hq]
        grind
  have hp : 0 < a ^ (g + 2) := powPositive ha (g + 2)
  have h₁ := ratioLE (phi a (g + 1) - phi a g) (geomSum a (g + 1) * (1 - a))
    1 (a ^ (g + 2)) (by grind) hp
  have h₂ := ratioLE (geomSum a (g + 1) * (1 - a)) (phi a (g + 1) - phi a g)
    (a ^ (g + 2)) 1 hp (by grind)
  simp only [ratDivOne, Rat.mul_one] at h₁ h₂
  grind

theorem phi_strictly_increasing (a : Rat) (ha : 0 < a) (ha₁ : a < 1) :
    ∀ g : Nat, phi a g < phi a (g + 1) := by
  intro g
  have hs := geomGt a (g + 1) (by grind)
  have hb : 0 < 1 - a := by grind
  have hp : 0 < a ^ (g + 2) := powPositive ha (g + 2)
  have hn : 0 < geomSum a (g + 1) * (1 - a) := prodPos hs hb
  have hd : 0 < geomSum a (g + 1) * (1 - a) / a ^ (g + 2) := divPos hn hp
  rw [← phi_step_identity a g ha] at hd
  grind

private theorem servingChain (f : Nat → Rat) (i j : Nat) (hij : i ≤ j)
    (step : ∀ n : Nat, i ≤ n → n < j → f n ≤ f (n + 1)) : f i ≤ f j := by
  induction j with
  | zero =>
    have he : i = 0 := by omega
    subst i
    exact Rat.le_refl
  | succ j ih =>
    by_cases h : i ≤ j
    · have left := ih h (fun n hn hj => step n hn (by omega))
      exact Rat.le_trans left (step j h (by omega))
    · have he : i = j + 1 := by omega
      subst i
      exact Rat.le_refl

private theorem servingPhiMono (a : Rat) (ha : 0 < a) (ha₁ : a < 1)
    (i j : Nat) (h : i ≤ j) : phi a i ≤ phi a j := by
  apply servingChain (phi a) i j h
  intro n _ _
  have hs := phi_strictly_increasing a ha ha₁ n
  grind

theorem speculative_global_optimal_gamma (a v d c : Rat) (gStar : Nat)
    (ha : 0 < a) (ha₁ : a < 1) (hv : 0 < v) (hc : 0 < d + c)
    (hleft : gStar = 0 ∨ phi a (gStar - 1) ≤ v / (d + c))
    (hright : v / (d + c) ≤ phi a gStar) :
    ∀ g : Nat, specLatency a v d c gStar ≤ specLatency a v d c g := by
  intro g
  by_cases h : gStar ≤ g
  · apply servingChain (specLatency a v d c) gStar g h
    intro n hn _
    have ht := Rat.le_trans hright (servingPhiMono a ha ha₁ gStar n hn)
    have hs := (specLatency_step_lt_iff a v d c n ha ha₁ hv hc).mp
    grind
  · have back := servingChain (fun n => -specLatency a v d c n) g gStar
        (by omega) (by
          intro n _ hn
          have ht : phi a n ≤ v / (d + c) := by
            rcases hleft with hz | hp
            · omega
            · exact Rat.le_trans (servingPhiMono a ha ha₁ n (gStar - 1) (by omega)) hp
          have hs := (specLatency_step_le_iff a v d c n ha ha₁ hv hc).mpr ht
          change -specLatency a v d c n ≤ -specLatency a v d c (n + 1)
          grind)
    change -specLatency a v d c g ≤ -specLatency a v d c gStar at back
    grind

private theorem servingLatencyZero (a v d c : Rat) : specLatency a v d c 0 = v := by
  change (v + (d + c) * 0) / 1 = v
  rw [ratDivOne]
  grind

private theorem servingZeroThreshold (a v s : Rat) (ha : 0 < a) (hs : 0 < s) :
    (v / s ≤ phi a 0 ↔ a * v ≤ s) ∧ (v / s < phi a 0 ↔ a * v < s) := by
  have hz : phi a 0 = 1 / a := by
    change (1 - (0 : Rat) * a ^ 1) / a ^ 1 = 1 / a
    have h1 : a ^ 1 = a := by rw [servingPowNext a 0]; simp
    rw [h1]
    grind
  rw [hz, ratioLE v 1 s a hs ha, servingRatioLT v 1 s a hs ha]
  grind

theorem speculative_impossibility_iff (a v d c : Rat)
    (ha : 0 < a) (ha₁ : a < 1) (hv : 0 < v) (hc : 0 < d + c) :
    (∀ g : Nat, v ≤ specLatency a v d c g) ↔ a * v ≤ d + c := by
  have threshold := (servingZeroThreshold a v (d + c) ha hc).1
  constructor
  · intro hall
    have h₁ := hall 1
    have hnot : ¬ phi a 0 < v / (d + c) := by
      intro h
      have hs := (specLatency_step_lt_iff a v d c 0 ha ha₁ hv hc).mpr h
      rw [servingLatencyZero] at hs
      grind
    exact threshold.mp (by grind)
  · intro h g
    have hs := speculative_global_optimal_gamma a v d c 0 ha ha₁ hv hc
      (Or.inl rfl) (threshold.mpr h) g
    rwa [servingLatencyZero] at hs

theorem speculative_strict_impossibility (a v d c : Rat)
    (ha : 0 < a) (ha₁ : a < 1) (hv : 0 < v) (hc : 0 < d + c) :
    a * v < d + c → ∀ g : Nat, 1 ≤ g → v < specLatency a v d c g := by
  intro h g hg
  have ht := (servingZeroThreshold a v (d + c) ha hc).2.mpr h
  have inc (n : Nat) : specLatency a v d c n < specLatency a v d c (n + 1) := by
    have hm := servingPhiMono a ha ha₁ 0 n (Nat.zero_le n)
    have hs := (specLatency_step_le_iff a v d c n ha ha₁ hv hc).mp
    grind
  have firstStep := inc 0
  rw [servingLatencyZero] at firstStep
  have rest := servingChain (specLatency a v d c) 1 g hg (by
    intro n _ _
    have hs := inc n
    grind)
  grind

theorem speculative_alpha_zero (v d c : Rat) (g : Nat)
    (hc : 0 < d + c) (hg : 1 ≤ g) : v < specLatency 0 v d c g := by
  have hz (n : Nat) : geomSum 0 n = 1 := by
    induction n with
    | zero => rfl
    | succ n ih =>
      rw [nextGeom 0 n, ih, servingPowNext 0 n]
      grind
  have hn : (0 : Rat) < (g : Rat) := castPositive (by omega : 0 < g)
  have hp : 0 < (d + c) * (g : Rat) := prodPos hc hn
  unfold specLatency roundLat
  rw [hz, ratDivOne]
  grind

theorem speculative_speedup_universal_ceiling (a v d c : Rat)
    (ha : 0 ≤ a) (_ha₁ : a < 1) (hv : 0 < v) (hc : 0 < d + c) :
    ∀ g : Nat, (1 - a) * v ≤ specLatency a v d c g ∧
      ((0 < a ∨ 1 ≤ g) → (1 - a) * v < specLatency a v d c g) := by
  intro g
  have tel (n : Nat) : (1 - a) * geomSum a n = 1 - a ^ (n + 1) :=
    geomSum_closed_form a n
  have numerator : (1 - a) * v * geomSum a g = v - v * a ^ (g + 1) := by
    calc
      _ = v * ((1 - a) * geomSum a g) := by grind
      _ = _ := by rw [tel g]; grind
  have hden := geomGt a g ha
  have hle := ratioLE ((1 - a) * v) (roundLat v d c g) 1 (geomSum a g) (by grind) hden
  have hlt := servingRatioLT ((1 - a) * v) (roundLat v d c g) 1 (geomSum a g)
    (by grind) hden
  simp only [ratDivOne, Rat.mul_one, numerator, roundLat] at hle hlt
  have hn : (0 : Rat) ≤ (g : Rat) := castNN g
  have hp : 0 ≤ a ^ (g + 1) := powNN ha (g + 1)
  have hv₀ : 0 ≤ v := by grind
  have hc₀ : 0 ≤ d + c := by grind
  have hsave : 0 ≤ v * a ^ (g + 1) := prodNN hv₀ hp
  have hcost : 0 ≤ (d + c) * (g : Rat) := prodNN hc₀ hn
  constructor
  · exact hle.mpr (by grind)
  · intro h
    apply hlt.mpr
    rcases h with hpos | hchunk
    · have hpp : 0 < a ^ (g + 1) := powPositive hpos (g + 1)
      have hs : 0 < v * a ^ (g + 1) := prodPos hv hpp
      grind
    · have hcast : (0 : Rat) < (g : Rat) := castPositive (by omega : 0 < g)
      have hs : 0 < (d + c) * (g : Rat) := prodPos hc hcast
      grind

theorem spec_opt_gamma6_witness :
    (∀ g : Nat, specLatency (4/5) 10 1 0 6 ≤ specLatency (4/5) 10 1 0 g) ∧
    specLatency (4/5) 10 1 0 6 < specLatency (4/5) 10 1 0 5 ∧
    specLatency (4/5) 10 1 0 6 < 10 := by
  refine ⟨?_, ?_, ?_⟩
  · apply speculative_global_optimal_gamma (4/5) 10 1 0 6
      (by grind) (by grind) (by grind) (by grind)
    · exact Or.inr (by simp only [phi, geomSum]; grind)
    · simp only [phi, geomSum]; grind
  · simp only [specLatency, roundLat, geomSum]; grind
  · simp only [specLatency, roundLat, geomSum]; grind

theorem spec_impossibility_witness :
    ∀ g : Nat, 1 ≤ g → (10 : Rat) < specLatency (1/2) 10 5 1 g := by
  exact speculative_strict_impossibility (1/2) 10 5 1
    (by grind) (by grind) (by grind) (by grind) (by grind)

def chunkedPrefillTime (tw ttok : Nat) (cs : List Nat) : Nat :=
  tally (fun c => tw + c * ttok) cs

theorem chunked_prefill_makespan_lower_bound (cs : List Nat) (P Cmax tw ttok : Nat)
    (hC : 0 < Cmax) (hP : sumList cs = P) (hcap : ∀ c ∈ cs, c ≤ Cmax) :
    ceilDiv P Cmax ≤ cs.length ∧
    ceilDiv P Cmax * tw + P * ttok ≤ chunkedPrefillTime tw ttok cs ∧
    ((1 ≤ tw ∧ 2 ≤ ceilDiv P Cmax) →
      tw + P * ttok < chunkedPrefillTime tw ttok cs) := by
  have timeEq (xs : List Nat) :
      chunkedPrefillTime tw ttok xs = xs.length * tw + sumList xs * ttok := by
    induction xs with
    | nil => simp [chunkedPrefillTime, tally, sumList]
    | cons x xs ih =>
      change tw + x * ttok + chunkedPrefillTime tw ttok xs =
        (xs.length + 1) * tw + (x + sumList xs) * ttok
      rw [ih, Nat.succ_mul, Nat.add_mul]
      omega
  have workCap (xs : List Nat) (cap : ∀ x ∈ xs, x ≤ Cmax) :
      sumList xs ≤ xs.length * Cmax := by
    induction xs with
    | nil => change 0 ≤ 0 * Cmax; omega
    | cons x xs ih =>
      have hx := cap x (List.mem_cons_self ..)
      have hr := ih (fun y hy => cap y (List.mem_cons_of_mem x hy))
      change x + sumList xs ≤ (xs.length + 1) * Cmax
      rw [Nat.succ_mul]
      omega
  have hw := workCap cs hcap
  rw [hP] at hw
  have hlen : ceilDiv P Cmax ≤ cs.length := (ceilLE P cs.length hC).2 hw
  have ht := timeEq cs
  rw [hP] at ht
  have hsetup := Nat.mul_le_mul_right tw hlen
  refine ⟨hlen, by omega, ?_⟩
  rintro ⟨htw, htwo⟩
  have htax := Nat.mul_le_mul_right tw htwo
  omega

structure ColocatedTrace where
  F : Rat
  B : Rat
  T : Rat
  W_pre : Rat
  W_dec : Rat
  Q_pre : Rat
  Q_dec : Rat
  k : Nat
  T_pre : Rat
  t_dec_min : Rat
  decodeGapTime : Rat
  TTFT : Rat
  completed : Nat
  computeRate_pos : 0 < F
  memoryRate_pos : 0 < B
  computeBudget : W_pre + W_dec ≤ F * T
  memoryBudget : Q_pre + Q_dec ≤ B * T
  gapBudget : (((k - 1 : Nat) : Rat) * t_dec_min) ≤ decodeGapTime
  prefillTimeline : T_pre + decodeGapTime ≤ TTFT
  firstTokenWithinTrace : TTFT ≤ T

private theorem servingMaxLaw (x y : Rat) :
    x ≤ max x y ∧ y ≤ max x y ∧
      (∀ z : Rat, x ≤ z → y ≤ z → max x y ≤ z) := by
  first
  | grind [maxCases, outMax]
  | have he : max x y = (if x ≤ y then y else x) := rfl
    rw [he]
    split <;> grind
  | have he : max x y = (if x < y then y else x) := rfl
    rw [he]
    split <;> grind
  | grind [Rat.max_def]

theorem colocated_joint_conservation_bound (tr : ColocatedTrace) :
    tr.W_pre + tr.W_dec ≤ tr.F * tr.T ∧
    tr.Q_pre + tr.Q_dec ≤ tr.B * tr.T ∧
    max ((tr.W_pre + tr.W_dec) / tr.F) ((tr.Q_pre + tr.Q_dec) / tr.B) ≤ tr.T ∧
    tr.T_pre + ((tr.k - 1 : Nat) : Rat) * tr.t_dec_min ≤ tr.TTFT := by
  have hf := ratioLE (tr.W_pre + tr.W_dec) tr.T tr.F 1 tr.computeRate_pos (by grind)
  have hb := ratioLE (tr.Q_pre + tr.Q_dec) tr.T tr.B 1 tr.memoryRate_pos (by grind)
  simp only [ratDivOne, Rat.mul_one] at hf hb
  have wc := tr.computeBudget
  have qm := tr.memoryBudget
  have gap := tr.gapBudget
  have timeline := tr.prefillTimeline
  refine ⟨wc, qm, ?_, by grind⟩
  exact (servingMaxLaw _ _).2.2 tr.T (hf.mpr (by grind)) (hb.mpr (by grind))

def pdThroughput (np nd : Nat) (rp rd rkv : Rat) : Rat :=
  min ((np : Rat) * rp)
    (min ((nd : Rat) * rd) (min (np : Rat) (nd : Rat) * rkv))

private theorem servingMinLaw (x y : Rat) :
    min x y ≤ x ∧ min x y ≤ y ∧
      (x ≤ y → min x y = x) ∧ (y ≤ x → min x y = y) := by
  first
  | grind [minCases, intoMin]
  | have he : min x y = (if x ≤ y then x else y) := rfl
    rw [he]
    split <;> grind
  | have he : min x y = (if x < y then x else y) := rfl
    rw [he]
    split <;> grind
  | grind [Rat.min_def]

private theorem servingCastAdd (m n : Nat) :
    ((m + n : Nat) : Rat) = (m : Rat) + (n : Rat) := by
  induction n with
  | zero =>
    change (m : Rat) = (m : Rat) + 0
    grind
  | succ n ih =>
    rw [Nat.add_succ, nextCast (m + n), nextCast n, ih]
    grind

private theorem servingScaleRight (x y s : Rat) (h : x ≤ y) (hs : 0 < s) :
    x * s ≤ y * s := by
  have hs₀ : 0 ≤ s := by grind
  first
  | solve_by_elim only [scaleLE, mulLE]
  | exact Rat.mul_le_mul_of_nonneg_right h hs₀
  | grind [scaleLE, mulLE]

theorem pd_disagg_throughput_ceiling (np nd N : Nat) (rp rd rkv : Rat)
    (hN : np + nd ≤ N) (hp : 0 < rp) (hd : 0 < rd) (hk : 0 < rkv) :
    pdThroughput np nd rp rd rkv ≤ ((N : Rat) * rp * rd) / (rp + rd) ∧
    pdThroughput np nd rp rd rkv ≤ ((N : Rat) / 2) * rkv := by
  let t := pdThroughput np nd rp rd rkv
  let m := min (np : Rat) (nd : Rat)
  have outer := servingMinLaw ((np : Rat) * rp) (min ((nd : Rat) * rd) (m * rkv))
  have inner := servingMinLaw ((nd : Rat) * rd) (m * rkv)
  have tp : t ≤ (np : Rat) * rp := outer.1
  have td : t ≤ (nd : Rat) * rd := Rat.le_trans outer.2.1 inner.1
  have tk : t ≤ m * rkv := Rat.le_trans outer.2.1 inner.2.1
  have cap : ((np + nd : Nat) : Rat) ≤ (N : Rat) := castMono hN
  rw [servingCastAdd] at cap
  constructor
  · have a₁ := servingScaleRight _ _ rd tp hd
    have a₂ := servingScaleRight _ _ rp td hp
    have hprod : 0 < rp * rd := prodPos hp hd
    have budget := servingScaleRight _ _ (rp * rd) cap hprod
    have hs : 0 < rp + rd := by grind
    have clear := ratioLE t ((N : Rat) * rp * rd) 1 (rp + rd) (by grind) hs
    simp only [ratDivOne, Rat.mul_one] at clear
    exact clear.mpr (by grind)
  · have mp : m ≤ (np : Rat) := (servingMinLaw _ _).1
    have md : m ≤ (nd : Rat) := (servingMinLaw _ _).2.1
    have clear := ratioLE m (N : Rat) 1 2 (by grind) (by grind)
    simp only [ratDivOne, Rat.mul_one] at clear
    have half : m ≤ (N : Rat) / 2 := clear.mpr (by grind)
    exact Rat.le_trans tk (servingScaleRight _ _ rkv half hk)

def pdNoKV (np N : Nat) (rp rd : Rat) : Rat :=
  min ((np : Rat) * rp) (((N - np : Nat) : Rat) * rd)

theorem pd_disagg_integer_crossing_optimal (N : Nat) (rp rd : Rat)
    (hp : 0 < rp) (hd : 0 < rd) (_hN : 0 < N) (k0 : Nat) (hk : k0 ≤ N)
    (hcross : (k0 : Rat) * (rp + rd) ≤ (N : Rat) * rd ∧
      (N : Rat) * rd < ((k0 + 1 : Nat) : Rat) * (rp + rd)) :
    ∀ np : Nat, np ≤ N →
      pdNoKV np N rp rd ≤
        max (pdNoKV k0 N rp rd) (pdNoKV (min (k0 + 1) N) N rp rd) := by
  intro np hnp
  have remaining (j : Nat) (hj : j ≤ N) :
      ((N - j : Nat) : Rat) = (N : Rat) - (j : Rat) := by
    have he : j + (N - j) = N := by omega
    have hadd := servingCastAdd j (N - j)
    rw [he] at hadd
    grind
  obtain ⟨hl, hr⟩ := hcross
  have top := servingMaxLaw (pdNoKV k0 N rp rd) (pdNoKV (min (k0 + 1) N) N rp rd)
  by_cases left : np ≤ k0
  · have active : (k0 : Rat) * rp ≤ ((N - k0 : Nat) : Rat) * rd := by
      rw [remaining k0 hk]
      grind
    have val₀ : pdNoKV k0 N rp rd = (k0 : Rat) * rp :=
      (servingMinLaw _ _).2.2.1 active
    have hcast : (np : Rat) ≤ (k0 : Rat) := castMono left
    have hpre : pdNoKV np N rp rd ≤ (np : Rat) * rp := (servingMinLaw _ _).1
    apply Rat.le_trans _ top.1
    rw [val₀]
    exact Rat.le_trans hpre (servingScaleRight _ _ rp hcast hp)
  · have hnext : k0 + 1 ≤ np := by omega
    have hin : k0 + 1 ≤ N := by omega
    have hmin : min (k0 + 1) N = k0 + 1 := Nat.min_eq_left hin
    have active : ((N - (k0 + 1) : Nat) : Rat) * rd ≤ ((k0 + 1 : Nat) : Rat) * rp := by
      rw [remaining (k0 + 1) hin]
      grind
    have val₁ : pdNoKV (min (k0 + 1) N) N rp rd = ((N - (k0 + 1) : Nat) : Rat) * rd := by
      rw [hmin]
      exact (servingMinLaw _ _).2.2.2 active
    have hrem : N - np ≤ N - (k0 + 1) := by omega
    have hcast : ((N - np : Nat) : Rat) ≤ ((N - (k0 + 1) : Nat) : Rat) := castMono hrem
    have hdec : pdNoKV np N rp rd ≤ ((N - np : Nat) : Rat) * rd :=
      (servingMinLaw _ _).2.1
    apply Rat.le_trans _ top.2.1
    rw [val₁]
    exact Rat.le_trans hdec (servingScaleRight _ _ rd hcast hd)

-- One steady-state period on a two-worker pool with serial admission.
-- The four half-unit slots serve prefill, older decode, prefill, older decode.
-- The new request reaches its first token at 3/2 and one older request completes.
def pdHolColocatedExample : ColocatedTrace where
  F := 2
  B := 2
  T := 2
  W_pre := 1
  W_dec := 1
  Q_pre := 1
  Q_dec := 1
  k := 2
  T_pre := 1
  t_dec_min := 1/2
  decodeGapTime := 1/2
  TTFT := 3/2
  completed := 1
  computeRate_pos := by grind
  memoryRate_pos := by grind
  computeBudget := by grind
  memoryBudget := by grind
  gapBudget := by grind
  prefillTimeline := by grind
  firstTokenWithinTrace := by grind

-- The colocated completion rate is 1/2 in both comparisons.
-- With the same 1+1 PD split, changing only the KV rate gives 1 and 1/4.
theorem pd_vs_colocated_separation_witness :
    pdHolColocatedExample.TTFT = (3/2 : Rat) ∧
    (pdHolColocatedExample.completed : Rat) / pdHolColocatedExample.T <
      pdThroughput 1 1 1 1 2 ∧
    pdThroughput 1 1 1 1 (1/4) <
      (pdHolColocatedExample.completed : Rat) / pdHolColocatedExample.T := by
  have h1 : ((1 : Nat) : Rat) = 1 := rfl
  refine ⟨rfl, ?_, ?_⟩
  · dsimp only [pdHolColocatedExample, pdThroughput]
    rw [h1]
    have hm1 : min (1 : Rat) 1 = 1 := (servingMinLaw 1 1).2.2.1 Rat.le_refl
    have hm2 : min ((1 : Rat) * 1) (min (1 : Rat) 1 * 2) = 1 := by
      rw [hm1]
      have hle : (1 : Rat) * 1 ≤ 1 * 2 := by grind
      have eq := (servingMinLaw ((1 : Rat) * 1) (1 * 2)).2.2.1 hle
      grind
    have hm3 : min ((1 : Rat) * 1) (min ((1 : Rat) * 1) (min (1 : Rat) 1 * 2)) = 1 := by
      rw [hm2]
      have hle : (1 : Rat) * 1 ≤ 1 := by grind
      have eq := (servingMinLaw ((1 : Rat) * 1) 1).2.2.1 hle
      grind
    rw [hm3]
    grind
  · dsimp only [pdHolColocatedExample, pdThroughput]
    rw [h1]
    have hm1 : min (1 : Rat) 1 = 1 := (servingMinLaw 1 1).2.2.1 Rat.le_refl
    have hm2 : min ((1 : Rat) * 1) (min (1 : Rat) 1 * (1/4)) = 1/4 := by
      rw [hm1]
      have hle : (1 : Rat) * (1/4) ≤ 1 * 1 := by grind
      have eq := (servingMinLaw ((1 : Rat) * 1) (1 * (1/4))).2.2.2 hle
      grind
    have hm3 : min ((1 : Rat) * 1) (min ((1 : Rat) * 1) (min (1 : Rat) 1 * (1/4))) = 1/4 := by
      rw [hm2]
      have hle : (1/4 : Rat) ≤ (1 : Rat) * 1 := by grind
      have eq := (servingMinLaw ((1 : Rat) * 1) (1/4)).2.2.2 hle
      grind
    rw [hm3]
    grind

#print axioms specLatency_step_le_iff
#print axioms servingRatioLT
#print axioms specLatency_step_lt_iff
#print axioms servingPowNext
#print axioms phi_step_identity
#print axioms phi_strictly_increasing
#print axioms servingChain
#print axioms servingPhiMono
#print axioms speculative_global_optimal_gamma
#print axioms servingLatencyZero
#print axioms servingZeroThreshold
#print axioms speculative_impossibility_iff
#print axioms speculative_strict_impossibility
#print axioms speculative_alpha_zero
#print axioms speculative_speedup_universal_ceiling
#print axioms spec_opt_gamma6_witness
#print axioms spec_impossibility_witness
#print axioms chunked_prefill_makespan_lower_bound
#print axioms servingMaxLaw
#print axioms colocated_joint_conservation_bound
#print axioms servingMinLaw
#print axioms servingCastAdd
#print axioms servingScaleRight
#print axioms pd_disagg_throughput_ceiling
#print axioms pd_disagg_integer_crossing_optimal
#print axioms pd_vs_colocated_separation_witness


#print axioms vram_max_batch_bound
#print axioms coupled_strictly_tightens_uncoupled_kv_bound
#print axioms coupled_decode_throughput_ceiling
#print axioms tpot_slo_feasible_batch_cap
#print axioms ttft_floor_exact
#print axioms ttft_tpot_pareto_frontier
#print axioms llama70b_h100_long_context_witness
#print axioms paged_kv_sequence_residue
#print axioms paged_kv_waste_exact_residue
#print axioms paged_kv_alloc_ge_exact
#print axioms paged_kv_worst_case_waste_bound
#print axioms paged_kv_worst_case_attained
#print axioms paged_kv_uniform_average_waste_identity
#print axioms paged_kv_tightens_batch_capacity
#print axioms paged_kv_strict_capacity_witness
#print axioms prefix_sharing_unpaged_exact_floor
#print axioms prefix_sharing_byte_savings
#print axioms prefix_sharing_paged_block_floor
#print axioms prefix_sharing_partial_page
#print axioms geomSum_closed_form
#print axioms geomSum_pos

end PerfRuler.ServingKV
