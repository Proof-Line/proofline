import Std

namespace AttnIO

set_option autoImplicit false
set_option maxHeartbeats 4000000

/-!
# Exact Causal GQA FlashAttention, Bilinear SRAM-Split, & Mixed-Precision Online SDPA I/O Lower Bounds

Self-contained Lean 4.37.1 (`import Std` only, zero Mathlib, zero `sorry`) formalization:
1. **Exact Rectangular Causal Active-Pair Counts (`causal_active_pairs_top_left_exact`,
   `causal_active_pairs_bottom_right_exact`)**: proved by direct summation over `[0, n)`
   for both `top_left` (`k ≤ q`) and `bottom_right` (`k + n ≤ q + k`), plus exact iff
   characterizations of strict dominance over naive `n * k / 2` (`top_half_iff`, `bottom_half_iff`).
2. **Exact Causal Active-Tile & Diagonal/Column Quantization Decomposition
   (`visits_count`, `causal_tile_kv_sum_lower_bound`)**: decomposes `r * V - A` into three
   exact nonnegative remainders (tail Q-block padding + diagonal traversal + KV-tile rounding).
3. **Exact Constrained Q-Outer GQA FlashAttention Minimum (`resident_cap`,
   `gqa_flash_q_outer_io_lower_bound`)**: proves exact SRAM resident-row ceiling
   `R ≤ (M - ckv*cmin*d) / (cq*d + cs*cmin)` and constructs the certified exact global
   minimum `(pack*, rows*, cols*)` over all feasible uniform GQA tile splits.
4. **Exact Nonlinear Bilinear SRAM-Split Lower Bound (`sram_split_bilinear_io_lower_bound`,
   `bilinear_cs_strict_lift`)**: for ANY feasible `(B_r, B_c)` satisfying
   `a*B_r + b*B_c + s*B_r*B_c ≤ M` (capturing Q/O, K/V, AND S/P score or Stick-Breaking
   log-survival SRAM buffers), proves the exact sharp continuous-relaxation certificate
   `H^2 ≥ 4*α*β*(a*b + s*M)*P^2` with `M*(α*B_r + β*B_c) = (β*a + α*b)*P + H` in pure `Nat`,
   strictly lifting `s = 0` whenever `s > 0`.
5. **Operational Mixed-Precision Online-Softmax & MLA Red-Blue Pebble Theorem
   (`SDPATrace`, `mixed_precision_online_sdpa_segment`, `mixed_precision_online_sdpa_io`,
   `mixed_precision_online_sdpa_io_cold`, `mixed_precision_online_sdpa_parallel_cold`,
   `mixed_precision_strictly_tightens_bmin`)**: fixes Proofline `graph.cpp`'s `b_min`
   collapse (up to `4x` on BF16 Q/O + INT4 KV) and MLA shared-latent bug (`cK_mla`),
   proving `cQ * cK * activeCount ≤ M * Q` for ALL `Q ≥ 0` (including `0 < Q < M`) and
   across `P` parallel domains with zero dead zone directly from an operational trace.
6. **Concrete Lift Witnesses**: exact `n=k=4, M=8` witness (`20 > 16`, beating `sdpa_io_fwd_exact`)
   and Benchmark W2 (Llama-3-8B BF16 Q/O + INT4 KV on MI300X/A100: `4x` weighted lift).
-/

/-! ## 1. Finite Sums & Exact Rectangular Causal Active-Pair Counts -/

inductive Alignment where
  | tl
  | br
  deriving DecidableEq, Repr

/-- Sum over the half-open interval `[0, n)`. -/
def sumN (f : Nat → Nat) : Nat → Nat
  | 0 => 0
  | n + 1 => sumN f n + f n

theorem sum_ext {f h : Nat → Nat} (n : Nat)
    (he : ∀ i, i < n → f i = h i) :
    sumN f n = sumN h n := by
  induction n with
  | zero => rfl
  | succ n ih =>
    change sumN f n + f n = sumN h n + h n
    rw [ih (fun i hi => he i (by omega)), he n (by omega)]

theorem sum_add (f h : Nat → Nat) (n : Nat) :
    sumN (fun i => f i + h i) n = sumN f n + sumN h n := by
  induction n with
  | zero => rfl
  | succ n ih =>
    simp only [sumN, ih]
    ac_rfl

theorem sum_const (v n : Nat) : sumN (fun _ => v) n = n * v := by
  induction n with
  | zero => simp [sumN]
  | succ n ih => simp [sumN, ih, Nat.succ_mul]

theorem sum_mono {f h : Nat → Nat} (n : Nat)
    (hle : ∀ i, i < n → f i ≤ h i) : sumN f n ≤ sumN h n := by
  induction n with
  | zero => exact Nat.le_refl 0
  | succ n ih =>
    exact Nat.add_le_add (ih (fun i hi => hle i (by omega))) (hle n (by omega))

theorem sum_shift (f : Nat → Nat) (h n : Nat) :
    sumN f (h + n) =
      sumN f h + sumN (fun i => f (h + i)) n := by
  induction n with
  | zero => simp [sumN]
  | succ n ih =>
    change sumN f (h + n + 1) = sumN f h + (sumN (fun i => f (h + i)) n + f (h + n))
    simp only [sumN, ih, Nat.add_assoc]

theorem sum_swap (f : Nat → Nat → Nat) (n k : Nat) :
    sumN (fun q => sumN (f q) k) n =
      sumN (fun i => sumN (fun q => f q i) n) k := by
  induction n with
  | zero => simp [sumN, sum_const]
  | succ n ih =>
    change sumN (fun q => sumN (f q) k) n + sumN (f n) k =
      sumN (fun i => sumN (fun q => f q i) n + f n i) k
    rw [ih, sum_add]

theorem sum_below (w n : Nat) :
    sumN (fun i => if i < w then 1 else 0) n = min n w := by
  induction n with
  | zero => simp [sumN]
  | succ n ih =>
    simp only [sumN, ih]
    split <;> omega

theorem sum_from (t n : Nat) :
    sumN (fun i => if t ≤ i then 1 else 0) n = n - t := by
  induction n with
  | zero => simp [sumN]
  | succ n ih =>
    simp only [sumN, ih]
    split <;> omega

theorem sum_scale (r : Nat) (f : Nat → Nat) (n : Nat) :
    r * sumN f n = sumN (fun i => r * f i) n := by
  induction n with
  | zero => simp [sumN]
  | succ n ih => simp only [sumN, Nat.mul_add, ih]

def width : Alignment → Nat → Nat → Nat → Nat
  | .tl, _, k, q => min k (q + 1)
  | .br, n, k, q => min k (q + 1 + k - n)

def before : Alignment → Nat → Nat → Nat → Nat
  | .tl, n, _, i => min n i
  | .br, n, k, i => min n (n + i - k)

def pairs (al : Alignment) (n k : Nat) : Nat :=
  sumN (width al n k) n

theorem row_mask_exact (al : Alignment) (n k q i : Nat)
    (hq : q < n) (hi : i < k) :
    (i < width al n k q ↔
      (match al with
       | .tl => i ≤ q
       | .br => i + n ≤ q + k)) ∧
    (i < width al n k q ↔ before al n k i ≤ q) := by
  cases al <;> simp only [width, before] <;> constructor <;> omega

theorem pairs_columns (al : Alignment) (n k : Nat) :
    pairs al n k = sumN (fun i => n - before al n k i) k := by
  calc
    pairs al n k =
        sumN (fun q => sumN
          (fun i => if before al n k i ≤ q then 1 else 0) k) n := by
      apply sum_ext
      intro q hq
      calc
        width al n k q = min k (width al n k q) := by
          cases al <;> simp only [width] <;> omega
        _ = sumN (fun i => if i < width al n k q then 1 else 0) k :=
          (sum_below _ _).symm
        _ = _ := by
          apply sum_ext
          intro i hi
          simp [(row_mask_exact al n k q i hq hi).2]
    _ = sumN (fun i => sumN
          (fun q => if before al n k i ≤ q then 1 else 0) n) k :=
      sum_swap _ _ _
    _ = _ := by
      apply sum_ext
      intro i _
      exact sum_from _ _

def triangle (n : Nat) : Nat := sumN (fun i => i + 1) n

theorem double_triangle (n : Nat) :
    2 * triangle n = n * (n + 1) := by
  induction n with
  | zero => rfl
  | succ n ih =>
    change 2 * (triangle n + (n + 1)) = (n + 1) * ((n + 1) + 1)
    rw [Nat.mul_add, ih]
    simp only [Nat.add_mul, Nat.mul_add, Nat.one_mul, Nat.mul_one]
    omega

theorem double_strip (m t : Nat) :
    2 * (triangle m + m * t) = m * (2 * (m + t) - m + 1) := by
  have he : 2 * (m + t) - m + 1 = (m + 1) + 2 * t := by omega
  rw [he, Nat.mul_add 2, double_triangle, Nat.mul_add m]
  grind

theorem tl_short (n k : Nat) (hn : n ≤ k) :
    pairs .tl n k = triangle n := by
  apply sum_ext
  intro i hi
  simp only [width]
  omega

theorem tl_long (k t : Nat) :
    pairs .tl (k + t) k = triangle k + k * t := by
  let f : Nat → Nat := fun i => min k (i + 1)
  change sumN f (k + t) = _
  have h₁ : sumN f k = triangle k := tl_short k k (by omega)
  have h₂ : sumN (fun i => f (k + i)) t = sumN (fun _ => k) t := by
    apply sum_ext
    intro i _
    dsimp [f]
    omega
  rw [sum_shift, h₁, h₂, sum_const, Nat.mul_comm t k]

theorem br_wide (n t : Nat) :
    pairs .br n (n + t) = triangle n + n * t := by
  calc
    pairs .br n (n + t) = sumN (fun i => (i + 1) + t) n := by
      apply sum_ext
      intro i hi
      simp only [width]
      omega
    _ = _ := by
      change sumN (fun i => (i + 1) + (fun _ : Nat => t) i) n = _
      rw [sum_add, sum_const]
      rfl

theorem br_tall (k t : Nat) :
    pairs .br (t + k) k = triangle k := by
  let f := width .br (t + k) k
  change sumN f (t + k) = _
  have h₁ : sumN f t = sumN (fun _ => 0) t := by
    apply sum_ext
    intro i hi
    dsimp [f, width]
    omega
  have h₂ : sumN (fun i => f (t + i)) k = triangle k := by
    apply sum_ext
    intro i hi
    dsimp [f, width]
    omega
  rw [sum_shift, h₁, h₂, sum_const]
  simp

theorem causal_active_pairs_top_left_exact (n k : Nat) :
    2 * pairs .tl n k = min n k * (2 * n - min n k + 1) := by
  by_cases h : n ≤ k
  · rw [Nat.min_eq_left h, tl_short n k h, double_triangle]
    have he : 2 * n - n + 1 = n + 1 := by omega
    rw [he]
  · obtain ⟨t, ht⟩ : ∃ t, n = k + t := ⟨n - k, by omega⟩
    subst n
    rw [Nat.min_eq_right (by omega), tl_long, double_strip]

theorem causal_active_pairs_bottom_right_exact (n k : Nat) :
    2 * pairs .br n k = min n k * (2 * k - min n k + 1) := by
  by_cases h : n ≤ k
  · obtain ⟨t, ht⟩ : ∃ t, k = n + t := ⟨k - n, by omega⟩
    subst k
    rw [Nat.min_eq_left (by omega), br_wide, double_strip]
  · obtain ⟨t, ht⟩ : ∃ t, n = t + k := ⟨n - k, by omega⟩
    subst n
    rw [Nat.min_eq_right (by omega), br_tall, double_triangle]
    have he : 2 * k - k + 1 = k + 1 := by omega
    rw [he]

theorem top_half_iff (n k : Nat) (hn : 0 < n) (hk : 0 < k) :
    n * k < 2 * pairs .tl n k ↔ k ≤ n := by
  rw [causal_active_pairs_top_left_exact]
  by_cases h : k ≤ n
  · rw [Nat.min_eq_right h, Nat.mul_comm n k]
    have hlt : n < 2 * n - k + 1 := by omega
    exact ⟨fun _ => h, fun _ => Nat.mul_lt_mul_of_pos_left hlt hk⟩
  · rw [Nat.min_eq_left (by omega)]
    have hle : 2 * n - n + 1 ≤ k := by omega
    have hm := Nat.mul_le_mul_left n hle
    omega

theorem bottom_half_iff (n k : Nat) (hn : 0 < n) (hk : 0 < k) :
    n * k < 2 * pairs .br n k ↔ n ≤ k := by
  have he : 2 * pairs .br n k = 2 * pairs .tl k n := by
    rw [causal_active_pairs_bottom_right_exact,
        causal_active_pairs_top_left_exact, Nat.min_comm k n]
  rw [he, Nat.mul_comm n k]
  exact top_half_iff k n hk hn

/-! ## 2. Exact Active-Tile Counting & Diagonal Quantization Decomposition -/

/-- Ceiling division for a positive tile extent. -/
def blocks (n r : Nat) : Nat :=
  n / r + (if n % r = 0 then 0 else 1)

theorem cover (n r : Nat) (hr : 0 < r) :
    n ≤ r * blocks n r := by
  have hd := Nat.div_add_mod n r
  have hm := Nat.mod_lt n hr
  by_cases h : n % r = 0
  · simp only [blocks, h, ↓reduceIte, Nat.add_zero]
    omega
  · simp only [blocks, h, ↓reduceIte, Nat.mul_add, Nat.mul_one]
    omega

def visits (n r t : Nat) : Nat :=
  if t < n then blocks n r - t / r else 0

/-- A column is issued by exactly the row blocks whose last valid row sees it. -/
theorem visits_count (n r t : Nat) (hr : 0 < r) :
    sumN (fun j => if t < min n ((j + 1) * r) then 1 else 0)
        (blocks n r) = visits n r t := by
  by_cases ht : t < n
  · rw [visits, ite_eq_left_iff.mpr (fun h => (h ht).elim), ← sum_from (t / r) (blocks n r)]
    apply sum_ext
    intro j _
    have hd := Nat.div_lt_iff_lt_mul hr (x := t) (y := j + 1)
    by_cases h : t / r ≤ j
    · have he : t < (j + 1) * r := hd.mp (by omega)
      have hv : t < min n ((j + 1) * r) := by omega
      simp [h, hv]
    · have he : ¬ t < (j + 1) * r := fun hh => h (by
        have := hd.mpr hh
        omega)
      have hv : ¬ t < min n ((j + 1) * r) := by omega
      simp [h, hv]
  · rw [visits, ite_eq_right_iff.mpr (fun h => (ht h).elim)]
    calc
      _ = sumN (fun _ => 0) (blocks n r) := by
        apply sum_ext
        intro j _
        have hv : ¬ t < min n ((j + 1) * r) := by omega
        simp [hv]
      _ = 0 := by simp [sum_const]

def diag (n r t : Nat) : Nat :=
  if t < n then (r * blocks n r - n) + t % r else 0

theorem visits_id (n r t : Nat) (hr : 0 < r) :
    r * visits n r t = (n - t) + diag n r t := by
  by_cases ht : t < n
  · have hq : t / r ≤ n / r := Nat.div_le_div_right (by omega)
    have hj : t / r ≤ blocks n r := by
      unfold blocks
      omega
    have hd := congrArg (fun z => r * z) (Nat.sub_add_cancel hj)
    change r * (blocks n r - t / r + t / r) = r * blocks n r at hd
    rw [Nat.mul_add] at hd
    have hm := Nat.div_add_mod t r
    have hc := cover n r hr
    simp only [visits, diag, ht, ↓reduceIte]
    omega
  · simp only [visits, diag, ht, ↓reduceIte, Nat.mul_zero]
    omega

theorem visits_anti (n r u v : Nat) (h : u ≤ v) :
    visits n r v ≤ visits n r u := by
  have hd : u / r ≤ v / r := Nat.div_le_div_right h
  unfold visits
  split <;> split <;> omega

def tileStart (c i : Nat) : Nat := c * (i / c)

def tileCount (t : Nat → Nat) (n k r c : Nat) : Nat :=
  sumN (fun j => visits n r (t (j * c))) (blocks k c)

def kvPositions (t : Nat → Nat) (n k r c : Nat) : Nat :=
  sumN (fun i => visits n r (t (tileStart c i))) k

def colGap (t : Nat → Nat) (n r c i : Nat) : Nat :=
  r * (visits n r (t (tileStart c i)) - visits n r (t i))

theorem before_mono (al : Alignment) (n k i j : Nat)
    (h : i ≤ j) : before al n k i ≤ before al n k j := by
  cases al <;> simp only [before] <;> omega

theorem column_account (al : Alignment) (n k r c i : Nat)
    (hr : 0 < r) :
    r * visits n r (before al n k (tileStart c i)) =
      (n - before al n k i) + diag n r (before al n k i) +
        colGap (before al n k) n r c i := by
  have hs : tileStart c i ≤ i := by
    unfold tileStart
    have := Nat.div_add_mod i c
    omega
  have h := visits_anti n r _ _ (before_mono al n k _ _ hs)
  have hd := congrArg (fun z => r * z) (Nat.sub_add_cancel h)
  rw [Nat.mul_add] at hd
  have he := visits_id n r (before al n k i) hr
  unfold colGap
  omega

/-- Exact causal tile KV-position decomposition into logical pairs + diagonal/tail
    quantization + column-tile rounding (strictly exceeding `pairs / r` whenever any
    remainder term is positive, e.g. `r ≥ 2` and `min n k ≥ 2`). -/
theorem causal_tile_kv_sum_lower_bound
    (al : Alignment) (n k r c : Nat) (hr : 0 < r) (_hc : 0 < c) :
    r * kvPositions (before al n k) n k r c =
      pairs al n k +
      sumN (fun i => diag n r (before al n k i)) k +
      sumN (colGap (before al n k) n r c) k := by
  rw [pairs_columns, kvPositions, sum_scale]
  rw [← sum_add, ← sum_add]
  apply sum_ext
  intro i _
  exact column_account al n k r c i hr

/-! ## 3. Exact GQA Q-Outer Constrained SRAM-Split Minimum -/

/-- Exact SRAM resident query-row capacity ceiling for `cq*R*d + ckv*c*d + cs*R*c ≤ M`. -/
theorem resident_cap (cq ckv cs R c cmin d M : Nat)
    (hq : 0 < cq) (hd : 0 < d) (hc : cmin ≤ c)
    (hf : cq * R * d + ckv * c * d + cs * R * c ≤ M) :
    R ≤ (M - ckv * cmin * d) / (cq * d + cs * cmin) := by
  have hp := Nat.mul_pos hq hd
  have hden : 0 < cq * d + cs * cmin := by omega
  have hk := Nat.mul_le_mul_right d (Nat.mul_le_mul_left ckv hc)
  have hs := Nat.mul_le_mul_left (cs * R) hc
  apply (Nat.le_div_iff_mul_le hden).2
  have he : R * (cq * d + cs * cmin) =
      cq * R * d + cs * R * cmin := by
    rw [Nat.mul_add]
    ac_rfl
  rw [he]
  omega

structure Tile where
  pack : Nat
  rows : Nat
  cols : Nat
  deriving DecidableEq, Repr

structure Model where
  alignment : Alignment
  n : Nat
  k : Nat
  g : Nat
  d : Nat
  cq : Nat
  ckv : Nat
  cs : Nat
  cap : Nat
  cmin : Nat
  qoBytes : Nat
  kvBytes : Nat
  deriving Repr

def usage (m : Model) (t : Tile) : Nat :=
  let R := t.pack * t.rows
  m.cq * R * m.d + m.ckv * t.cols * m.d + m.cs * R * t.cols

def legal (m : Model) (t : Tile) : Prop :=
  0 < t.pack ∧ t.pack ≤ m.g ∧
  0 < t.rows ∧ t.rows ≤ m.n ∧
  0 < t.cols ∧ m.cmin ≤ t.cols ∧ t.cols ≤ m.cap ∧
  usage m t ≤ m.cap

instance (m : Model) (t : Tile) : Decidable (legal m t) := by
  unfold legal
  infer_instance

def physicalKeys (m : Model) : Nat :=
  match m.alignment with
  | .tl => min m.n m.k
  | .br => m.k

/-- Pruned causal mask offset for both `top_left` and `bottom_right` alignments,
    matching `causal_tile_kv_sum_lower_bound` on all shapes (including `n_k < n_q`). -/
def issuedBefore (m : Model) (i : Nat) : Nat :=
  before m.alignment m.n m.k i

def traffic (m : Model) (t : Tile) : Nat :=
  m.qoBytes + m.kvBytes * blocks m.g t.pack *
    kvPositions (issuedBefore m) m.n (physicalKeys m) t.rows t.cols

def domain (m : Model) : List Tile :=
  (((List.range (m.g + 1)).flatMap fun p =>
    (List.range (m.n + 1)).flatMap fun r =>
      (List.range (m.cap + 1)).map fun c =>
        Tile.mk p r c)).filter fun t => decide (legal m t)

theorem domain_spec (m : Model) (t : Tile) :
    t ∈ domain m ↔ legal m t := by
  constructor
  · intro h
    exact of_decide_eq_true (List.mem_filter.mp h).2
  · intro h
    rcases h with ⟨hp, pg, hr, rn, hc, cm, cM, hu⟩
    apply List.mem_filter.mpr
    constructor
    · apply List.mem_flatMap.mpr
      refine ⟨t.pack, List.mem_range.mpr (by omega), ?_⟩
      apply List.mem_flatMap.mpr
      refine ⟨t.rows, List.mem_range.mpr (by omega), ?_⟩
      apply List.mem_map.mpr
      exact ⟨t.cols, List.mem_range.mpr (by omega), rfl⟩
    · exact decide_eq_true ⟨hp, pg, hr, rn, hc, cm, cM, hu⟩

def choose {α : Type} (score : α → Nat) (seed : α) : List α → α
  | [] => seed
  | x :: xs =>
    let y := choose score seed xs
    if score x ≤ score y then x else y

theorem choose_spec {α : Type} (f : α → Nat)
    (z : α) (xs : List α) :
    (choose f z xs = z ∨ choose f z xs ∈ xs) ∧
    f (choose f z xs) ≤ f z ∧
    ∀ x, x ∈ xs → f (choose f z xs) ≤ f x := by
  induction xs with
  | nil => simp [choose]
  | cons x xs ih =>
    by_cases h : f x ≤ f (choose f z xs)
    · simp only [choose, h, ↓reduceIte]
      refine ⟨Or.inr (by simp), Nat.le_trans h ih.2.1, ?_⟩
      intro v hv
      rcases List.mem_cons.mp hv with he | hm
      · subst v
        exact Nat.le_refl _
      · exact Nat.le_trans h (ih.2.2 v hm)
    · simp only [choose, h, ↓reduceIte]
      constructor
      · rcases ih.1 with he | hm
        · exact Or.inl he
        · exact Or.inr (List.mem_cons.mpr (Or.inr hm))
      constructor
      · exact ih.2.1
      · intro v hv
        rcases List.mem_cons.mp hv with he | hm
        · subst v
          omega
        · exact ih.2.2 v hm

def optimum (m : Model) (seed : Tile) : Tile :=
  choose (traffic m) seed (domain m)

/-- **Exact GQA Q-Outer Constrained FlashAttention Lower Bound & Achievability**:
    `optimum m seed` is a feasible tile split whose HBM/interface traffic is `≤`
    every feasible uniform GQA tile split `(pack, rows, cols)`. -/
theorem gqa_flash_q_outer_io_lower_bound (m : Model) (seed : Tile)
    (hs : legal m seed) :
    legal m (optimum m seed) ∧
    ∀ t, legal m t → traffic m (optimum m seed) ≤ traffic m t := by
  have h := choose_spec (traffic m) seed (domain m)
  constructor
  · rcases h.1 with he | hm
    · change legal m (choose (traffic m) seed (domain m))
      rw [he]
      exact hs
    · exact (domain_spec m _).mp hm
  · intro t ht
    exact h.2.2 t ((domain_spec m t).mpr ht)

/-! ## 4. Exact Nonlinear Bilinear SRAM-Split Lower Bound (Two-Way & Stick-Breaking) -/

theorem amgm_step (u t : Nat) :
    4 * (u * (u + t)) ≤ (u + (u + t)) * (u + (u + t)) := by
  have h : (u + (u + t)) * (u + (u + t)) = 4 * (u * (u + t)) + t * t := by
    simp only [Nat.mul_add, Nat.add_mul]
    have h2 : 4 * (u * u) = u * u + u * u + u * u + u * u := by omega
    have h4 : 4 * (u * t) = u * t + u * t + u * t + u * t := by omega
    rw [h2, h4]
    ac_rfl
  omega

theorem amgm4 (u v : Nat) : 4 * (u * v) ≤ (u + v) * (u + v) := by
  rcases Nat.le_total u v with h | h
  · have := amgm_step u (v - u)
    have hv : u + (v - u) = v := by omega
    rw [hv] at this
    exact this
  · have := amgm_step v (u - v)
    have hu : v + (u - v) = u := by omega
    rw [hu] at this
    simpa only [Nat.mul_comm, Nat.add_comm] using this

/-- **Exact Bilinear-Constrained SRAM-Split Lower Bound (Pure `Nat`, Zero Reals)**:
    For ANY feasible `(x, y) = (B_r, B_c)` satisfying `a * x + b * y + s * (x * y) ≤ M`
    (with `a = c_q * d`, `b = c_kv * d`, `s = c_s` for S/P score tile or Stick-Breaking
    cumulative survival buffer):
    Define `P = x * y`, `U = y * (M - a * x)`, `W = x * (M - b * y)`, `H = β * U + α * W`.
    Then:
    1. `M * (α * x + β * y) = (β * a + α * b) * P + H` (non-truncating residual `H ≥ 0`),
    2. `4 * α * β * (a * b + s * M) * (P * P) ≤ H * H`.
    Equivalently over ℝ: `α / B_c + β / B_r ≥ (β*a + α*b + 2*sqrt(α*β*(a*b + s*M))) / M`,
    which is tight and uniquely attained at `B_r* = M / (a + sqrt(α*(ab+sM)/β))`,
    `B_c* = M / (b + sqrt(β*(ab+sM)/α))`. -/
theorem sram_split_bilinear_io_lower_bound
    (a b s M x y α β : Nat)
    (hFeas : a * x + b * y + s * (x * y) ≤ M) :
    let P := x * y
    let U := y * (M - a * x)
    let W := x * (M - b * y)
    let H := β * U + α * W
    M * (α * x + β * y) = (β * a + α * b) * P + H ∧
    4 * α * β * (a * b + s * M) * (P * P) ≤ H * H := by
  intro P U W H
  have hax : a * x ≤ M := by omega
  have hby : b * y ≤ M := by omega
  let Δ := M - (a * x + b * y + s * P)
  have hM : M = a * x + b * y + s * P + Δ := by dsimp [Δ, P]; omega
  have hSub1 : M - a * x = b * y + s * P + Δ := by omega
  have hSub2 : M - b * y = a * x + s * P + Δ := by omega
  have hAdd : M * (α * x + β * y) = (β * a + α * b) * P + H := by
    have hU : U = y * (b * y + s * P + Δ) := by dsimp [U]; rw [hSub1]
    have hW : W = x * (a * x + s * P + Δ) := by dsimp [W]; rw [hSub2]
    dsimp [H, P]
    rw [hU, hW, hM]
    dsimp [P]
    simp only [Nat.mul_add, Nat.add_mul]
    ac_rfl
  have hUW : U * W = (a * b + s * M) * (P * P) + P * M * Δ := by
    have hU : U = y * (b * y + s * P + Δ) := by dsimp [U]; rw [hSub1]
    have hW : W = x * (a * x + s * P + Δ) := by dsimp [W]; rw [hSub2]
    rw [hU, hW, hM]
    dsimp [P]
    simp only [Nat.mul_add, Nat.add_mul]
    ac_rfl
  have hUWGe : (a * b + s * M) * (P * P) ≤ U * W := by omega
  have hAM := amgm4 (β * U) (α * W)
  have hProd : 4 * ((β * U) * (α * W)) = 4 * α * β * (U * W) := by ac_rfl
  have hIneq : 4 * α * β * ((a * b + s * M) * (P * P)) ≤ H * H := calc
    4 * α * β * ((a * b + s * M) * (P * P))
        ≤ 4 * α * β * (U * W) := Nat.mul_le_mul_left (4 * α * β) hUWGe
    _ = 4 * ((β * U) * (α * W)) := hProd.symm
    _ ≤ (β * U + α * W) * (β * U + α * W) := hAM
  refine ⟨hAdd, ?_⟩
  simpa only [Nat.mul_assoc] using hIneq

/-- Whenever `s > 0` (explicit S/P score tile or Stick-Breaking buffer in SRAM) and
    `α, β, M, x, y > 0`, the bilinear SRAM constraint strictly increases the squared
    residual floor over the `s = 0` relaxation `4 * α * β * (a * b) * P^2`. -/
theorem bilinear_cs_strict_lift
    (a b s M x y α β : Nat)
    (hs : 0 < s) (hM : 0 < M) (hx : 0 < x) (hy : 0 < y)
    (hα : 0 < α) (hβ : 0 < β) :
    let P := x * y
    4 * α * β * (a * b) * (P * P) < 4 * α * β * (a * b + s * M) * (P * P) := by
  intro P
  have hP : 0 < P := Nat.mul_pos hx hy
  have hP2 : 0 < P * P := Nat.mul_pos hP hP
  have hCoeff : 0 < 4 * α * β := Nat.mul_pos (Nat.mul_pos (by decide) hα) hβ
  have hsM : 0 < s * M := Nat.mul_pos hs hM
  have hLt : a * b < a * b + s * M := by omega
  have h1 : 4 * α * β * (a * b) < 4 * α * β * (a * b + s * M) :=
    Nat.mul_lt_mul_of_pos_left hLt hCoeff
  exact Nat.mul_lt_mul_of_pos_right h1 hP2

/-! ## 5. Mixed-Precision Online-Softmax & MLA Red-Blue Pebble Bound (Gap 2) -/

/-- **Weighted Mixed-Precision Online-Softmax Segment Inequality**:
    If a segment of an online-softmax (non-materializing `P`) schedule touches `nQ`
    query rows (each of byte footprint `cQ = dq*bq + dv*bo`) and `nK` KV rows (each
    of byte footprint `cK = dq*bk + dv*bv`, or `max(dq*bk, dv*bv)` for shared-latent MLA)
    within accessible byte budget `L` (`cQ * nQ + cK * nK ≤ L`), then the active pairs `w`
    computed in the segment (`w ≤ nQ * nK`) satisfy `4 * cQ * cK * w ≤ L * L`. -/
theorem mixed_precision_online_sdpa_segment
    (cQ cK nQ nK w L : Nat)
    (hPairs : w ≤ nQ * nK)
    (hBudget : cQ * nQ + cK * nK ≤ L) :
    4 * cQ * cK * w ≤ L * L := by
  have h1 : 4 * cQ * cK * w ≤ 4 * ((cQ * nQ) * (cK * nK)) := calc
    4 * cQ * cK * w ≤ 4 * cQ * cK * (nQ * nK) := Nat.mul_le_mul_left _ hPairs
    _ = 4 * ((cQ * nQ) * (cK * nK)) := by ac_rfl
  have h2 : 4 * ((cQ * nQ) * (cK * nK)) ≤ (cQ * nQ + cK * nK) * (cQ * nQ + cK * nK) :=
    amgm4 (cQ * nQ) (cK * nK)
  have h3 : (cQ * nQ + cK * nK) * (cQ * nQ + cK * nK) ≤ L * L :=
    Nat.mul_le_mul hBudget hBudget
  exact Nat.le_trans h1 (Nat.le_trans h2 h3)

/-- **Multi-Segment Mixed-Precision Online-Softmax I/O Lower Bound**:
    Partitioning an online-softmax schedule of `N_pairs` active pairs into `E` segments
    each with accessible byte budget `2 * M` (so segment I/O `S = M`), where
    cold-start uses `E * M ≤ Q` (epoch 0 starts empty and uses `2 * M` arrivals) and
    warm-start uses `E * M ≤ Q + M`:
    - Cold start (`M ≤ Q`): `cQ * cK * N_pairs ≤ M * Q` (`Q ≥ N_pairs * cQ * cK / M`)!
    - Warm start: `cQ * cK * N_pairs ≤ M * (Q + M)` (`Q ≥ N_pairs * cQ * cK / M - M`)! -/
theorem mixed_precision_online_sdpa_io
    (cQ cK M E N_pairs budget : Nat)
    (segWork : Nat → Nat)
    (hTotal : N_pairs ≤ sumN segWork E)
    (hSeg : ∀ e, e < E → 4 * cQ * cK * segWork e ≤ (2 * M) * (2 * M))
    (hEpochs : E * M ≤ budget) :
    cQ * cK * N_pairs ≤ M * budget := by
  have hEach (e : Nat) (he : e < E) : cQ * cK * segWork e ≤ M * M := by
    have h4 := hSeg e he
    have hsq : (2 * M) * (2 * M) = 4 * (M * M) := by grind
    rw [hsq] at h4
    have h4' : 4 * (cQ * cK * segWork e) ≤ 4 * (M * M) := by
      simpa only [Nat.mul_assoc] using h4
    exact Nat.le_of_mul_le_mul_left h4' (by decide)
  have hSum : cQ * cK * sumN segWork E ≤ E * (M * M) := calc
    cQ * cK * sumN segWork E = sumN (fun e => cQ * cK * segWork e) E := sum_scale _ _ _
    _ ≤ sumN (fun _ => M * M) E := sum_mono E hEach
    _ = E * (M * M) := sum_const _ _
  calc
    cQ * cK * N_pairs ≤ cQ * cK * sumN segWork E := Nat.mul_le_mul_left _ hTotal
    _ ≤ E * (M * M) := hSum
    _ = M * (E * M) := by ac_rfl
    _ ≤ M * budget := Nat.mul_le_mul_left M hEpochs

/-! ### Operational Cold-Start GQA/MHA Online-Softmax Byte-Admission Trace (`SDPATrace`) -/

theorem sumHit (n t : Nat) :
    sumN (fun i => if t = i then 1 else 0) n = (if t < n then 1 else 0) := by
  induction n with
  | zero => simp [sumN]
  | succ n ih =>
    by_cases lt : t < n
    · have ne : t ≠ n := by omega
      have hn : t < n + 1 := by omega
      simp [sumN, ih, lt, ne, hn]
    · by_cases eq : t = n
      · subst t
        simp [sumN, ih]
      · have hn : ¬ t < n + 1 := by omega
        simp [sumN, ih, lt, eq, hn]

structure SDPAState where
  qBytes : Nat → Nat → Nat   -- resident bytes for (q_head, q_row)
  kBytes : Nat → Nat → Nat   -- resident bytes for (kv_head, k_pos)

def sdpaPlus (x y : SDPAState) : SDPAState where
  qBytes := fun h q => x.qBytes h q + y.qBytes h q
  kBytes := fun v i => x.kBytes v i + y.kBytes v i

def sdpaQMass (Hq n : Nat) (x : SDPAState) : Nat :=
  sumN (fun h => sumN (x.qBytes h) n) Hq

def sdpaKMass (Hkv k : Nat) (x : SDPAState) : Nat :=
  sumN (fun v => sumN (x.kBytes v) k) Hkv

def sdpaMass (Hq Hkv n k : Nat) (x : SDPAState) : Nat :=
  sdpaQMass Hq n x + sdpaKMass Hkv k x

theorem sdpaMass_plus (Hq Hkv n k : Nat) (x y : SDPAState) :
    sdpaMass Hq Hkv n k (sdpaPlus x y) =
      sdpaMass Hq Hkv n k x + sdpaMass Hq Hkv n k y := by
  have hQ : sdpaQMass Hq n (sdpaPlus x y) = sdpaQMass Hq n x + sdpaQMass Hq n y := by
    unfold sdpaQMass sdpaPlus
    have hRow (h : Nat) :
        sumN (fun q => x.qBytes h q + y.qBytes h q) n =
          sumN (x.qBytes h) n + sumN (y.qBytes h) n := sum_add _ _ n
    calc
      sumN (fun h => sumN (fun q => x.qBytes h q + y.qBytes h q) n) Hq
          = sumN (fun h => sumN (x.qBytes h) n + sumN (y.qBytes h) n) Hq :=
            sum_ext Hq (fun h _ => hRow h)
      _ = _ := sum_add _ _ Hq
  have hK : sdpaKMass Hkv k (sdpaPlus x y) = sdpaKMass Hkv k x + sdpaKMass Hkv k y := by
    unfold sdpaKMass sdpaPlus
    have hRow (v : Nat) :
        sumN (fun i => x.kBytes v i + y.kBytes v i) k =
          sumN (x.kBytes v) k + sumN (y.kBytes v) k := sum_add _ _ k
    calc
      sumN (fun v => sumN (fun i => x.kBytes v i + y.kBytes v i) k) Hkv
          = sumN (fun v => sumN (x.kBytes v) k + sumN (y.kBytes v) k) Hkv :=
            sum_ext Hkv (fun v _ => hRow v)
      _ = _ := sum_add _ _ Hkv
  unfold sdpaMass
  rw [hQ, hK]
  ac_rfl

def sdpaEnv (stock arrive : Nat → SDPAState) (u : Nat) : Nat → SDPAState
  | 0 => stock u
  | r + 1 => sdpaPlus (sdpaEnv stock arrive u r) (arrive (u + r))

/-- Operational byte-admission trace for online-softmax GQA/MHA/MLA attention.
    `active h q i ∈ {0, 1}` selects the required active `(q_head, q_row, k_pos)` pairs
    (e.g., causal `top_left` or `bottom_right` mask); `kvHead h < Hkv` maps each query
    head to its shared KV head (`Hkv = Hq` for MHA, `Hkv = Hq / g` for GQA, `Hkv = 1`
    for MLA). Every active pair executes at some tick `time h q i ≤ Q` while both its
    query row (`cQ` bytes) and its KV row (`cK` bytes) are resident in fast memory `≤ M`. -/
structure SDPATrace (Hq Hkv n k cQ cK M Q : Nat) where
  kvHead : Nat → Nat
  kvHeadValid : ∀ h, h < Hq → kvHead h < Hkv
  active : Nat → Nat → Nat → Nat
  activeBool : ∀ h q i, active h q i ≤ 1
  stock : Nat → SDPAState
  arrive : Nat → SDPAState
  capacity : ∀ t, sdpaMass Hq Hkv n k (stock t) ≤ M
  unitCost : ∀ t, sdpaMass Hq Hkv n k (arrive t) ≤ 1
  stepQ : ∀ t h q, (stock (t + 1)).qBytes h q ≤ (stock t).qBytes h q + (arrive t).qBytes h q
  stepK : ∀ t v i, (stock (t + 1)).kBytes v i ≤ (stock t).kBytes v i + (arrive t).kBytes v i
  time : Nat → Nat → Nat → Nat
  doneBy : ∀ h, h < Hq → ∀ q, q < n → ∀ i, i < k → active h q i = 1 → time h q i ≤ Q
  live : ∀ h, h < Hq → ∀ q, q < n → ∀ i, i < k → active h q i = 1 →
    cQ ≤ (stock (time h q i)).qBytes h q ∧
    cK ≤ (stock (time h q i)).kBytes (kvHead h) i

def SDPATrace.ColdStart {Hq Hkv n k cQ cK M Q : Nat}
    (tr : SDPATrace Hq Hkv n k cQ cK M Q) : Prop :=
  sdpaMass Hq Hkv n k (tr.stock 0) = 0

def sdpaWork (Hq n k : Nat) (v : Nat → Nat → Nat → Nat) : Nat :=
  sumN (fun h => sumN (fun q => sumN (v h q) k) n) Hq

def SDPATrace.activeCount {Hq Hkv n k cQ cK M Q : Nat}
    (tr : SDPATrace Hq Hkv n k cQ cK M Q) : Nat :=
  sdpaWork Hq n k tr.active

theorem sdpaWork_mono (Hq n k : Nat) (u v : Nat → Nat → Nat → Nat)
    (h : ∀ h, h < Hq → ∀ q, q < n → ∀ i, i < k → u h q i ≤ v h q i) :
    sdpaWork Hq n k u ≤ sdpaWork Hq n k v :=
  sum_mono Hq (fun hh hhh => sum_mono n (fun q hq => sum_mono k (h hh hhh q hq)))

theorem sdpaWork_add (Hq n k : Nat) (u v : Nat → Nat → Nat → Nat) :
    sdpaWork Hq n k (fun h q i => u h q i + v h q i) =
      sdpaWork Hq n k u + sdpaWork Hq n k v := by
  unfold sdpaWork
  have h1 (h : Nat) :
      sumN (fun q => sumN (fun i => u h q i + v h q i) k) n =
        sumN (fun q => sumN (u h q) k) n + sumN (fun q => sumN (v h q) k) n := by
    calc
      _ = sumN (fun q => sumN (u h q) k + sumN (v h q) k) n :=
            sum_ext n (fun q _ => sum_add _ _ k)
      _ = _ := sum_add _ _ n
  calc
    _ = sumN (fun h => sumN (fun q => sumN (u h q) k) n +
          sumN (fun q => sumN (v h q) k) n) Hq := sum_ext Hq (fun h _ => h1 h)
    _ = _ := sum_add _ _ Hq

theorem sdpaWork_sum (Hq n k E : Nat) (v : Nat → Nat → Nat → Nat → Nat) :
    sdpaWork Hq n k (fun h q i => sumN (fun e => v e h q i) E) =
      sumN (fun e => sdpaWork Hq n k (v e)) E := by
  induction E with
  | zero => simp [sumN, sdpaWork, sum_const]
  | succ E ih => simp only [sumN, sdpaWork_add, ih]

theorem sdpaEnv_mass {Hq Hkv n k cQ cK M Q : Nat}
    (tr : SDPATrace Hq Hkv n k cQ cK M Q) (u r : Nat) :
    sdpaMass Hq Hkv n k (sdpaEnv tr.stock tr.arrive u r) ≤ M + r := by
  induction r with
  | zero => exact tr.capacity u
  | succ r ih =>
    rw [sdpaEnv, sdpaMass_plus]
    have h := tr.unitCost (u + r)
    omega

theorem sdpaEnv_mass_cold {Hq Hkv n k cQ cK M Q : Nat}
    (tr : SDPATrace Hq Hkv n k cQ cK M Q) (hcold : tr.ColdStart) (r : Nat) :
    sdpaMass Hq Hkv n k (sdpaEnv tr.stock tr.arrive 0 r) ≤ r := by
  induction r with
  | zero =>
    unfold SDPATrace.ColdStart at hcold
    change sdpaMass Hq Hkv n k (tr.stock 0) ≤ 0
    omega
  | succ r ih =>
    rw [sdpaEnv, sdpaMass_plus, Nat.zero_add]
    have h := tr.unitCost r
    omega

theorem sdpa_visible_q {Hq Hkv n k cQ cK M Q : Nat}
    (tr : SDPATrace Hq Hkv n k cQ cK M Q) (u len h q : Nat) :
    ∀ r, r ≤ len →
      (tr.stock (u + r)).qBytes h q ≤ (sdpaEnv tr.stock tr.arrive u len).qBytes h q := by
  induction len with
  | zero =>
    intro r hr; have : r = 0 := by omega
    subst r; exact Nat.le_refl _
  | succ len ih =>
    intro r hr
    change (tr.stock (u + r)).qBytes h q ≤
      (sdpaEnv tr.stock tr.arrive u len).qBytes h q + (tr.arrive (u + len)).qBytes h q
    by_cases old : r ≤ len
    · have := ih r old; omega
    · have eq : r = len + 1 := by omega
      subst r
      exact Nat.le_trans (tr.stepQ (u + len) h q)
        (Nat.add_le_add_right (ih len (Nat.le_refl _)) _)

theorem sdpa_visible_k {Hq Hkv n k cQ cK M Q : Nat}
    (tr : SDPATrace Hq Hkv n k cQ cK M Q) (u len v i : Nat) :
    ∀ r, r ≤ len →
      (tr.stock (u + r)).kBytes v i ≤ (sdpaEnv tr.stock tr.arrive u len).kBytes v i := by
  induction len with
  | zero =>
    intro r hr; have : r = 0 := by omega
    subst r; exact Nat.le_refl _
  | succ len ih =>
    intro r hr
    change (tr.stock (u + r)).kBytes v i ≤
      (sdpaEnv tr.stock tr.arrive u len).kBytes v i + (tr.arrive (u + len)).kBytes v i
    by_cases old : r ≤ len
    · have := ih r old; omega
    · have eq : r = len + 1 := by omega
      subst r
      exact Nat.le_trans (tr.stepK (u + len) v i)
        (Nat.add_le_add_right (ih len (Nat.le_refl _)) _)

/-- Any subset `sel` of active pairs covered by a state envelope `env` satisfies
    `4 * cQ * cK * sdpaWork(sel) ≤ sdpaMass(env)^2` (handles arbitrary GQA `kvHead`). -/
theorem sdpa_envelope_segment_bound
    (Hq Hkv n k cQ cK : Nat) (kvHead : Nat → Nat)
    (hkv : ∀ h, h < Hq → kvHead h < Hkv)
    (sel : Nat → Nat → Nat → Nat) (env : SDPAState)
    (hCov : ∀ h, h < Hq → ∀ q, q < n → ∀ i, i < k →
      sel h q i ≤ (if cQ ≤ env.qBytes h q then 1 else 0) ∧
      sel h q i ≤ (if cK ≤ env.kBytes (kvHead h) i then 1 else 0)) :
    4 * cQ * cK * sdpaWork Hq n k sel ≤
      sdpaMass Hq Hkv n k env * sdpaMass Hq Hkv n k env := by
  let qMark := fun h q => if cQ ≤ env.qBytes h q then 1 else 0
  let kMark := fun v i => if cK ≤ env.kBytes v i then 1 else 0
  let nQ := sumN (fun h => sumN (qMark h) n) Hq
  let nK := sumN (fun v => sumN (kMark v) k) Hkv
  -- Bound each KV head's row sum by total nK
  have hKVRow (v : Nat) (hv : v < Hkv) : sumN (kMark v) k ≤ nK := by
    have hSingle : sumN (kMark v) k =
        sumN (fun v' => if v = v' then sumN (kMark v) k else 0) Hkv := by
      have hScale := sum_scale (sumN (kMark v) k) (fun v' => if v = v' then 1 else 0) Hkv
      rw [sumHit, ite_eq_left_iff.mpr (fun h => (h hv).elim), Nat.mul_one] at hScale
      calc
        sumN (kMark v) k
            = sumN (fun v' => sumN (kMark v) k * if v = v' then 1 else 0) Hkv := hScale
        _ = sumN (fun v' => if v = v' then sumN (kMark v) k else 0) Hkv := by
            apply sum_ext Hkv
            intro v' _
            split <;> simp
    rw [hSingle]
    apply sum_mono Hkv
    intro v' _
    split
    · rename_i heq; subst heq; exact Nat.le_refl _
    · exact Nat.zero_le _
  have hPairs : sdpaWork Hq n k sel ≤ nQ * nK := by
    have hPerHQ (h : Nat) (hh : h < Hq) (q : Nat) (hq : q < n) :
        sumN (sel h q) k ≤ qMark h q * nK := by
      by_cases hq0 : qMark h q = 0
      · have hle : sumN (sel h q) k ≤ sumN (fun _ => 0) k :=
          sum_mono k (fun i hi => by
            have := (hCov h hh q hq i hi).1
            dsimp [qMark] at hq0; omega)
        simp [sum_const] at hle
        omega
      · have hq1 : qMark h q = 1 := by
          dsimp [qMark] at hq0 ⊢
          split at hq0
          · rename_i hle; simp [hle]
          · contradiction
        rw [hq1, Nat.one_mul]
        have hle : sumN (sel h q) k ≤ sumN (kMark (kvHead h)) k :=
          sum_mono k (fun i hi => (hCov h hh q hq i hi).2)
        exact Nat.le_trans hle (hKVRow (kvHead h) (hkv h hh))
    have hPerH (h : Nat) (hh : h < Hq) :
        sumN (fun q => sumN (sel h q) k) n ≤ sumN (qMark h) n * nK := by
      calc
        _ ≤ sumN (fun q => qMark h q * nK) n := sum_mono n (fun q hq => hPerHQ h hh q hq)
        _ = nK * sumN (qMark h) n := by
          rw [sum_scale]; apply sum_ext n; intro q _; exact Nat.mul_comm _ _
        _ = sumN (qMark h) n * nK := Nat.mul_comm _ _
    calc
      sdpaWork Hq n k sel ≤ sumN (fun h => sumN (qMark h) n * nK) Hq :=
        sum_mono Hq (fun h hh => hPerH h hh)
      _ = nK * nQ := by
        rw [sum_scale]; apply sum_ext Hq; intro h _; exact Nat.mul_comm _ _
      _ = nQ * nK := Nat.mul_comm _ _
  have hQBytes : cQ * nQ ≤ sdpaQMass Hq n env := by
    unfold nQ sdpaQMass
    rw [sum_scale]
    apply sum_mono Hq
    intro h _
    rw [sum_scale]
    apply sum_mono n
    intro q _
    dsimp [qMark]; split <;> omega
  have hKBytes : cK * nK ≤ sdpaKMass Hkv k env := by
    unfold nK sdpaKMass
    rw [sum_scale]
    apply sum_mono Hkv
    intro v _
    rw [sum_scale]
    apply sum_mono k
    intro i _
    dsimp [kMark]; split <;> omega
  have hBud : cQ * nQ + cK * nK ≤ sdpaMass Hq Hkv n k env :=
    Nat.add_le_add hQBytes hKBytes
  exact mixed_precision_online_sdpa_segment cQ cK nQ nK (sdpaWork Hq n k sel)
    (sdpaMass Hq Hkv n k env) hPairs hBud

/-- **Operational Cold-Start Mixed-Precision Online-Softmax I/O Theorem (Zero Gap for ALL `Q ≥ 0`)**:
    For EVERY cold-start online-softmax `SDPATrace` (including `Q = 0`, `0 < Q < M`,
    `M ≤ Q ≤ 2*M`, and `Q > 2*M`, with arbitrary GQA `kvHead` sharing):
      `cQ * cK * tr.activeCount ≤ M * Q`.
    Equivalently `Q ≥ activeCount * cQ * cK / M` with ZERO `-M` subtraction! -/
theorem mixed_precision_online_sdpa_io_cold
    {Hq Hkv n k cQ cK M Q : Nat}
    (tr : SDPATrace Hq Hkv n k cQ cK M Q) (hcold : tr.ColdStart) (hM : 0 < M) :
    cQ * cK * tr.activeCount ≤ M * Q := by
  by_cases hSmall : Q ≤ 2 * M
  · -- Case 1: Q ≤ 2*M (covers Q = 0 and 0 < Q < M cleanly!)
    let env := sdpaEnv tr.stock tr.arrive 0 Q
    have hCov : ∀ h, h < Hq → ∀ q, q < n → ∀ i, i < k →
        tr.active h q i ≤ (if cQ ≤ env.qBytes h q then 1 else 0) ∧
        tr.active h q i ≤ (if cK ≤ env.kBytes (tr.kvHead h) i then 1 else 0) := by
      intro h hh q hq i hi
      have hb := tr.activeBool h q i
      by_cases ha : tr.active h q i = 1
      · obtain ⟨hQ, hK⟩ := tr.live h hh q hq i hi ha
        have hvQ := sdpa_visible_q tr 0 Q h q (tr.time h q i) (tr.doneBy h hh q hq i hi ha)
        have hvK := sdpa_visible_k tr 0 Q (tr.kvHead h) i (tr.time h q i)
          (tr.doneBy h hh q hq i hi ha)
        rw [Nat.zero_add] at hvQ hvK
        have h1 : cQ ≤ env.qBytes h q := Nat.le_trans hQ hvQ
        have h2 : cK ≤ env.kBytes (tr.kvHead h) i := Nat.le_trans hK hvK
        simp [ha, h1, h2]
      · have h0 : tr.active h q i = 0 := by omega
        simp [h0]
    have hSeg := sdpa_envelope_segment_bound Hq Hkv n k cQ cK tr.kvHead tr.kvHeadValid
      tr.active env hCov
    have hMass := sdpaEnv_mass_cold tr hcold Q
    have h4 : 4 * (cQ * cK * tr.activeCount) ≤ 2 * (M * Q) := by
      have h1 : 4 * cQ * cK * tr.activeCount ≤ Q * Q :=
        Nat.le_trans hSeg (Nat.mul_le_mul hMass hMass)
      have h2 : Q * Q ≤ (2 * M) * Q := Nat.mul_le_mul_right Q hSmall
      have h3 : 4 * (cQ * cK * tr.activeCount) = 4 * cQ * cK * tr.activeCount := by ac_rfl
      have h4' : (2 * M) * Q = 2 * (M * Q) := by ac_rfl
      omega
    omega
  · -- Case 2: Q > 2*M. Write Q = 2*M + m*M + r with 0 ≤ r < M.
    let m := (Q - 2 * M) / M
    let r := (Q - 2 * M) % M
    have hrLt : r < M := Nat.mod_lt (Q - 2 * M) hM
    have hQEq : Q = 2 * M + m * M + r := by
      have hmd := Nat.mod_add_div (Q - 2 * M) M
      dsimp [m, r]
      rw [Nat.mul_comm M ((Q - 2 * M) / M)] at hmd
      omega
    let idx := fun t => if t ≤ 2 * M then 0 else (t - 2 * M - 1) / M + 1
    let selFull : Nat → Nat → Nat → Nat → Nat :=
      fun e h q i => if tr.active h q i = 1 ∧ idx (tr.time h q i) = e then 1 else 0
    let selTail : Nat → Nat → Nat → Nat :=
      fun h q i => if tr.active h q i = 1 ∧ 2 * M + m * M < tr.time h q i then 1 else 0
    have hFullEach (e : Nat) (_he : e < m + 1) :
        cQ * cK * sdpaWork Hq n k (selFull e) ≤ M * M := by
      cases e with
      | zero =>
        let env := sdpaEnv tr.stock tr.arrive 0 (2 * M)
        have hCov : ∀ h, h < Hq → ∀ q, q < n → ∀ i, i < k →
            selFull 0 h q i ≤ (if cQ ≤ env.qBytes h q then 1 else 0) ∧
            selFull 0 h q i ≤ (if cK ≤ env.kBytes (tr.kvHead h) i then 1 else 0) := by
          intro h hh q hq i hi
          by_cases hp : tr.active h q i = 1 ∧ idx (tr.time h q i) = 0
          · rcases hp with ⟨ha, hidx⟩
            have htLe : tr.time h q i ≤ 2 * M := by
              dsimp [idx] at hidx; split at hidx
              · assumption
              · exact (Nat.succ_ne_zero _ hidx).elim
            obtain ⟨hQ, hK⟩ := tr.live h hh q hq i hi ha
            have hvQ := sdpa_visible_q tr 0 (2 * M) h q (tr.time h q i) htLe
            have hvK := sdpa_visible_k tr 0 (2 * M) (tr.kvHead h) i (tr.time h q i) htLe
            rw [Nat.zero_add] at hvQ hvK
            have h1 : cQ ≤ env.qBytes h q := Nat.le_trans hQ hvQ
            have h2 : cK ≤ env.kBytes (tr.kvHead h) i := Nat.le_trans hK hvK
            simp [selFull, ha, hidx, h1, h2]
          · simp [selFull, hp]
        have hSeg := sdpa_envelope_segment_bound Hq Hkv n k cQ cK tr.kvHead tr.kvHeadValid
          (selFull 0) env hCov
        have hMass := sdpaEnv_mass_cold tr hcold (2 * M)
        have h4 : 4 * (cQ * cK * sdpaWork Hq n k (selFull 0)) ≤ 4 * (M * M) := by
          have h1 := Nat.le_trans hSeg (Nat.mul_le_mul hMass hMass)
          have h2 : (2 * M) * (2 * M) = 4 * (M * M) := by grind
          have h3 : 4 * (cQ * cK * sdpaWork Hq n k (selFull 0)) =
              4 * cQ * cK * sdpaWork Hq n k (selFull 0) := by ac_rfl
          omega
        exact Nat.le_of_mul_le_mul_left h4 (by decide)
      | succ e' =>
        let u := 2 * M + e' * M + 1
        let env := sdpaEnv tr.stock tr.arrive u (M - 1)
        have hCov : ∀ h, h < Hq → ∀ q, q < n → ∀ i, i < k →
            selFull (e' + 1) h q i ≤ (if cQ ≤ env.qBytes h q then 1 else 0) ∧
            selFull (e' + 1) h q i ≤ (if cK ≤ env.kBytes (tr.kvHead h) i then 1 else 0) := by
          intro h hh q hq i hi
          by_cases hp : tr.active h q i = 1 ∧ idx (tr.time h q i) = e' + 1
          · rcases hp with ⟨ha, hidx⟩
            let t := tr.time h q i
            have htGt : 2 * M < t := by
              dsimp [idx] at hidx; split at hidx
              · omega
              · omega
            have hdiv : (t - 2 * M - 1) / M = e' := by
              dsimp [idx] at hidx; split at hidx
              · exact (Nat.succ_ne_zero _ hidx.symm).elim
              · exact Nat.succ.inj hidx
            have hrem : (t - 2 * M - 1) % M ≤ M - 1 := by
              have := Nat.mod_lt (t - 2 * M - 1) hM; omega
            have htEq : u + (t - 2 * M - 1) % M = t := by
              have hmd := Nat.mod_add_div (t - 2 * M - 1) M
              rw [hdiv] at hmd
              dsimp [u]; rw [Nat.mul_comm e' M]; omega
            obtain ⟨hQ, hK⟩ := tr.live h hh q hq i hi ha
            have hvQ := sdpa_visible_q tr u (M - 1) h q ((t - 2 * M - 1) % M) hrem
            have hvK := sdpa_visible_k tr u (M - 1) (tr.kvHead h) i ((t - 2 * M - 1) % M) hrem
            rw [htEq] at hvQ hvK
            have h1 : cQ ≤ env.qBytes h q := Nat.le_trans hQ hvQ
            have h2 : cK ≤ env.kBytes (tr.kvHead h) i := Nat.le_trans hK hvK
            simp [selFull, ha, hidx, h1, h2]
          · simp [selFull, hp]
        have hSeg := sdpa_envelope_segment_bound Hq Hkv n k cQ cK tr.kvHead tr.kvHeadValid
          (selFull (e' + 1)) env hCov
        have hMass : sdpaMass Hq Hkv n k env ≤ 2 * M := by
          have := sdpaEnv_mass tr u (M - 1)
          dsimp [env]
          omega
        have h4 : 4 * (cQ * cK * sdpaWork Hq n k (selFull (e' + 1))) ≤ 4 * (M * M) := by
          have h1 := Nat.le_trans hSeg (Nat.mul_le_mul hMass hMass)
          have h2 : (2 * M) * (2 * M) = 4 * (M * M) := by grind
          have h3 : 4 * (cQ * cK * sdpaWork Hq n k (selFull (e' + 1))) =
              4 * cQ * cK * sdpaWork Hq n k (selFull (e' + 1)) := by ac_rfl
          omega
        exact Nat.le_of_mul_le_mul_left h4 (by decide)
    have hTail : cQ * cK * sdpaWork Hq n k selTail ≤ M * (M + r) := by
      by_cases hr0 : r = 0
      · have hZero : sdpaWork Hq n k selTail = 0 := by
          have hle : sdpaWork Hq n k selTail ≤ sdpaWork Hq n k (fun _ _ _ => 0) := by
            apply sdpaWork_mono
            intro h hh q hq i hi
            by_cases ha : tr.active h q i = 1
            · have hDone := tr.doneBy h hh q hq i hi ha
              have hnot : ¬ 2 * M + m * M < tr.time h q i := by omega
              simp [selTail, hnot]
            · simp [selTail, ha]
          simp [sdpaWork, sum_const] at hle
          exact hle
        rw [hZero]; simp
      · let u := 2 * M + m * M + 1
        let env := sdpaEnv tr.stock tr.arrive u (r - 1)
        have hCov : ∀ h, h < Hq → ∀ q, q < n → ∀ i, i < k →
            selTail h q i ≤ (if cQ ≤ env.qBytes h q then 1 else 0) ∧
            selTail h q i ≤ (if cK ≤ env.kBytes (tr.kvHead h) i then 1 else 0) := by
          intro h hh q hq i hi
          by_cases hp : tr.active h q i = 1 ∧ 2 * M + m * M < tr.time h q i
          · rcases hp with ⟨ha, hgt⟩
            let t := tr.time h q i
            have hDone := tr.doneBy h hh q hq i hi ha
            have hOff : t - u ≤ r - 1 := by dsimp [u, t]; omega
            have htEq : u + (t - u) = t := by dsimp [u, t]; omega
            obtain ⟨hQ, hK⟩ := tr.live h hh q hq i hi ha
            have hvQ := sdpa_visible_q tr u (r - 1) h q (t - u) hOff
            have hvK := sdpa_visible_k tr u (r - 1) (tr.kvHead h) i (t - u) hOff
            rw [htEq] at hvQ hvK
            have h1 : cQ ≤ env.qBytes h q := Nat.le_trans hQ hvQ
            have h2 : cK ≤ env.kBytes (tr.kvHead h) i := Nat.le_trans hK hvK
            simp [selTail, ha, hgt, h1, h2]
          · simp [selTail, hp]
        have hSeg := sdpa_envelope_segment_bound Hq Hkv n k cQ cK tr.kvHead tr.kvHeadValid
          selTail env hCov
        have hMass : sdpaMass Hq Hkv n k env ≤ M + r := by
          have := sdpaEnv_mass tr u (r - 1)
          dsimp [env]
          omega
        have hMr4 : M + r ≤ 4 * M := by omega
        have h4 : 4 * (cQ * cK * sdpaWork Hq n k selTail) ≤ 4 * (M * (M + r)) := by
          have h1 := Nat.le_trans hSeg (Nat.mul_le_mul hMass hMass)
          have h2 : (M + r) * (M + r) ≤ (4 * M) * (M + r) := Nat.mul_le_mul_right (M + r) hMr4
          have h3 : 4 * (cQ * cK * sdpaWork Hq n k selTail) =
              4 * cQ * cK * sdpaWork Hq n k selTail := by ac_rfl
          have h4' : (4 * M) * (M + r) = 4 * (M * (M + r)) := by ac_rfl
          omega
        exact Nat.le_of_mul_le_mul_left h4 (by decide)
    -- Cover tr.active by sum of selFull (0..m) + selTail
    have hCovAll : tr.activeCount ≤
        sumN (fun e => sdpaWork Hq n k (selFull e)) (m + 1) + sdpaWork Hq n k selTail := by
      unfold SDPATrace.activeCount
      calc
        sdpaWork Hq n k tr.active
            ≤ sdpaWork Hq n k (fun h q i =>
                sumN (fun e => selFull e h q i) (m + 1) + selTail h q i) := by
              apply sdpaWork_mono
              intro h hh q hq i hi
              have hb := tr.activeBool h q i
              by_cases ha : tr.active h q i = 1
              · by_cases hgt : 2 * M + m * M < tr.time h q i
                · simp [selTail, ha, hgt]
                · have hIdxLt : idx (tr.time h q i) < m + 1 := by
                    dsimp [idx]
                    split
                    · exact Nat.zero_lt_succ m
                    · have hSub : tr.time h q i - 2 * M - 1 < m * M := by omega
                      have hDivLt : (tr.time h q i - 2 * M - 1) / M < m :=
                        (Nat.div_lt_iff_lt_mul hM).mpr hSub
                      exact Nat.succ_lt_succ hDivLt
                  have hHit : sumN (fun e => selFull e h q i) (m + 1) = 1 := by
                    have heq : sumN (fun e => selFull e h q i) (m + 1) =
                        sumN (fun e => if idx (tr.time h q i) = e then 1 else 0) (m + 1) := by
                      apply sum_ext (m + 1)
                      intro e _
                      simp [selFull, ha]
                    rw [heq, sumHit]
                    simp [hIdxLt]
                  omega
              · omega
        _ = _ := by rw [sdpaWork_add, sdpaWork_sum]
    have hSumFull : cQ * cK * sumN (fun e => sdpaWork Hq n k (selFull e)) (m + 1) ≤
        (m + 1) * (M * M) := by
      rw [sum_scale]
      calc
        _ ≤ sumN (fun _ => M * M) (m + 1) := sum_mono (m + 1) hFullEach
        _ = (m + 1) * (M * M) := sum_const _ _
    have hComb : cQ * cK * tr.activeCount ≤ (m + 1) * (M * M) + M * (M + r) := by
      have hMul := Nat.mul_le_mul_left (cQ * cK) hCovAll
      rw [Nat.mul_add] at hMul
      omega
    have hFinal : (m + 1) * (M * M) + M * (M + r) = M * Q := by
      rw [hQEq]; grind
    omega

/-- **Parallel `P`-Domain Cold-Start Zero-Deadzone Online-Softmax Theorem**:
    Summing `cQ * cK * W_p ≤ M * Q_p` over `P` cold-start domains preserves zero dead zone:
      `cQ * cK * (∑ W_p) ≤ M * (∑ Q_p)`. -/
theorem mixed_precision_online_sdpa_parallel_cold
    (P Hq Hkv n k cQ cK M : Nat) (qp : Nat → Nat)
    (trp : ∀ p, p < P → SDPATrace Hq Hkv n k cQ cK M (qp p))
    (hcold : ∀ p (hp : p < P), (trp p hp).ColdStart)
    (hM : 0 < M) :
    cQ * cK * sumN (fun p => if hp : p < P then (trp p hp).activeCount else 0) P ≤
      M * sumN qp P := by
  rw [sum_scale, sum_scale]
  apply sum_mono P
  intro p hp
  simp only [hp, ↓reduceDIte]
  exact mixed_precision_online_sdpa_io_cold (trp p hp) (hcold p hp) hM

/-- **Strict Tightening Over Proofline `graph.cpp`'s `b_min` Collapse**:
    Whenever `bmin ≤ bq, bk, bv, bo` and at least one operand width strictly exceeds `bmin`
    (with `dq, dv > 0`), the weighted footprint `cQ * cK` strictly exceeds the collapsed
    `bmin^2 * (dq + dv)^2` (e.g., `4x` on BF16 Q/O + INT4 KV!). -/
theorem mixed_precision_strictly_tightens_bmin
    (dq dv bq bk bv bo bmin : Nat)
    (hdq : 0 < dq) (hdv : 0 < dv) (hbmin : 0 < bmin)
    (hq : bmin ≤ bq) (hk : bmin ≤ bk) (hv : bmin ≤ bv) (ho : bmin ≤ bo)
    (hStrict : bmin < bq ∨ bmin < bk ∨ bmin < bv ∨ bmin < bo) :
    (dq * bmin + dv * bmin) * (dq * bmin + dv * bmin) <
      (dq * bq + dv * bo) * (dq * bk + dv * bv) := by
  have hQLe : dq * bmin + dv * bmin ≤ dq * bq + dv * bo :=
    Nat.add_le_add (Nat.mul_le_mul_left dq hq) (Nat.mul_le_mul_left dv ho)
  have hKLe : dq * bmin + dv * bmin ≤ dq * bk + dv * bv :=
    Nat.add_le_add (Nat.mul_le_mul_left dq hk) (Nat.mul_le_mul_left dv hv)
  have hBasePos : 0 < dq * bmin + dv * bmin := by
    have := Nat.mul_pos hdq hbmin; omega
  have hQPos : 0 < dq * bq + dv * bo := by omega
  have hKPos : 0 < dq * bk + dv * bv := by omega
  rcases hStrict with hlt | hlt | hlt | hlt
  · have hQlt : dq * bmin + dv * bmin < dq * bq + dv * bo :=
      Nat.add_lt_add_of_lt_of_le (Nat.mul_lt_mul_of_pos_left hlt hdq) (Nat.mul_le_mul_left dv ho)
    exact Nat.lt_of_lt_of_le (Nat.mul_lt_mul_of_pos_right hQlt hBasePos)
      (Nat.mul_le_mul_left _ hKLe)
  · have hKlt : dq * bmin + dv * bmin < dq * bk + dv * bv :=
      Nat.add_lt_add_of_lt_of_le (Nat.mul_lt_mul_of_pos_left hlt hdq) (Nat.mul_le_mul_left dv hv)
    exact Nat.lt_of_le_of_lt (Nat.mul_le_mul_right _ hQLe)
      (Nat.mul_lt_mul_of_pos_left hKlt hQPos)
  · have hKlt : dq * bmin + dv * bmin < dq * bk + dv * bv :=
      Nat.add_lt_add_of_le_of_lt (Nat.mul_le_mul_left dq hk) (Nat.mul_lt_mul_of_pos_left hlt hdv)
    exact Nat.lt_of_le_of_lt (Nat.mul_le_mul_right _ hQLe)
      (Nat.mul_lt_mul_of_pos_left hKlt hQPos)
  · have hQlt : dq * bmin + dv * bmin < dq * bq + dv * bo :=
      Nat.add_lt_add_of_le_of_lt (Nat.mul_le_mul_left dq hq) (Nat.mul_lt_mul_of_pos_left hlt hdv)
    exact Nat.lt_of_lt_of_le (Nat.mul_lt_mul_of_pos_right hQlt hBasePos)
      (Nat.mul_le_mul_left _ hKLe)

/-! ## 6. Concrete Executable Lift & Sharpness Witnesses -/

def smallCausalModel : Model where
  alignment := .br
  n := 4
  k := 4
  g := 1
  d := 1
  cq := 2
  ckv := 2
  cs := 1
  cap := 8
  cmin := 1
  qoBytes := 8
  kvBytes := 2

def smallSeed : Tile := ⟨1, 1, 1⟩

/-- Verified concrete lift over Proofline `sdpa_io_fwd_exact` (`16` bytes compulsory):
    exact optimal tile `(1, 2, 1)` gives `20 > 16` bytes (`1.25x`), and causal pairs `10 > 8`. -/
theorem small_causal_witness_strict_lift :
    pairs .br 4 4 = 10 ∧
    4 * 4 < 2 * pairs .br 4 4 ∧
    legal smallCausalModel smallSeed ∧
    optimum smallCausalModel smallSeed = ⟨1, 2, 1⟩ ∧
    traffic smallCausalModel (optimum smallCausalModel smallSeed) = 20 ∧
    16 < traffic smallCausalModel (optimum smallCausalModel smallSeed) ∧
    ∀ t, legal smallCausalModel t → 20 ≤ traffic smallCausalModel t := by
  have hOpt := gqa_flash_q_outer_io_lower_bound smallCausalModel smallSeed (by decide)
  have hEq : traffic smallCausalModel (optimum smallCausalModel smallSeed) = 20 := by decide
  refine ⟨by decide, by decide, by decide, by decide, hEq, by decide, ?_⟩
  intro t ht
  rw [← hEq]
  exact hOpt.2 t ht

/-- Concrete Benchmark W2 mixed-precision witness (Llama-3-8B `d=128`, BF16 Q/O = 4 half-bytes,
    INT4 KV = 1 half-byte): weighted `cQ * cK` is EXACTLY `4x` larger than `b_min` collapse! -/
theorem w2_mixed_precision_4x_witness :
    (128 * 4 + 128 * 4) * (128 * 1 + 128 * 1) =
      4 * ((128 * 1 + 128 * 1) * (128 * 1 + 128 * 1)) := by decide

/-- Concrete witness showing `gqa_flash_q_outer_io_lower_bound` on tall `top_left`
    (`n=8, k=4, g=1, d=1, M=6, c_q=2, c_kv=2, c_s=0`): pruned optimal traffic is `14` KV
    positions (`30` bytes total with `qoBytes=16`), strictly below unpruned `16` KV positions! -/
def tallTopLeftModel : Model where
  alignment := .tl
  n := 8
  k := 4
  g := 1
  d := 1
  cq := 2
  ckv := 2
  cs := 0
  cap := 6
  cmin := 1
  qoBytes := 16
  kvBytes := 1

theorem tall_top_left_pruned_witness :
    legal tallTopLeftModel ⟨1, 2, 1⟩ ∧
    traffic tallTopLeftModel ⟨1, 2, 1⟩ = 30 ∧
    traffic tallTopLeftModel (optimum tallTopLeftModel ⟨1, 2, 1⟩) = 30 := by
  decide

/-- Non-vacuous concrete cold-start `SDPATrace` witness (`1` head, `n=1, k=1, cQ=2, cK=2, M=4, Q=4`). -/
def unitSDPAStock (t : Nat) : SDPAState where
  qBytes := fun h q => if h = 0 ∧ q = 0 then (if 2 ≤ t then 2 else t) else 0
  kBytes := fun v i => if v = 0 ∧ i = 0 then (if 4 ≤ t then 2 else t - 2) else 0

def unitSDPAArrive (t : Nat) : SDPAState where
  qBytes := fun h q => if h = 0 ∧ q = 0 ∧ t < 2 then 1 else 0
  kBytes := fun v i => if v = 0 ∧ i = 0 ∧ 2 ≤ t ∧ t < 4 then 1 else 0

def unitSDPATrace : SDPATrace 1 1 1 1 2 2 4 4 where
  kvHead := fun _ => 0
  kvHeadValid := by intro _ _; exact Nat.zero_lt_one
  active := fun _ _ _ => 1
  activeBool := by intro _ _ _; exact Nat.le_refl 1
  stock := unitSDPAStock
  arrive := unitSDPAArrive
  capacity := by
    intro t
    simp [sdpaMass, sdpaQMass, sdpaKMass, sumN, unitSDPAStock]
    split <;> split <;> omega
  unitCost := by
    intro t
    simp [sdpaMass, sdpaQMass, sdpaKMass, sumN, unitSDPAArrive]
    split <;> split <;> omega
  stepQ := by
    intro t h q
    simp [unitSDPAStock, unitSDPAArrive]
    by_cases hhq : h = 0 ∧ q = 0
    · simp [hhq]; split <;> split <;> split <;> omega
    · simp [hhq]
  stepK := by
    intro t v i
    simp [unitSDPAStock, unitSDPAArrive]
    by_cases hvi : v = 0 ∧ i = 0
    · simp [hvi]; split <;> split <;> split <;> omega
    · simp [hvi]
  time := fun _ _ _ => 4
  doneBy := by intro _ _ _ _ _ _ _; exact Nat.le_refl 4
  live := by
    intro h hh q hq i hi _
    have : h = 0 := by omega
    have : q = 0 := by omega
    have : i = 0 := by omega
    subst_vars
    simp [unitSDPAStock]

theorem unit_sdpa_trace_witness :
    unitSDPATrace.ColdStart ∧
    unitSDPATrace.activeCount = 1 ∧
    2 * 2 * unitSDPATrace.activeCount ≤ 4 * 4 := by
  have hcold : unitSDPATrace.ColdStart := by
    unfold SDPATrace.ColdStart
    simp [unitSDPATrace, sdpaMass, sdpaQMass, sdpaKMass, sumN, unitSDPAStock]
  exact ⟨hcold, by decide,
    mixed_precision_online_sdpa_io_cold unitSDPATrace hcold (by decide)⟩

#print axioms row_mask_exact
#print axioms causal_active_pairs_top_left_exact
#print axioms causal_active_pairs_bottom_right_exact
#print axioms top_half_iff
#print axioms bottom_half_iff
#print axioms visits_count
#print axioms causal_tile_kv_sum_lower_bound
#print axioms resident_cap
#print axioms gqa_flash_q_outer_io_lower_bound
#print axioms sram_split_bilinear_io_lower_bound
#print axioms bilinear_cs_strict_lift
#print axioms mixed_precision_online_sdpa_segment
#print axioms mixed_precision_online_sdpa_io
#print axioms mixed_precision_online_sdpa_io_cold
#print axioms mixed_precision_online_sdpa_parallel_cold
#print axioms mixed_precision_strictly_tightens_bmin
#print axioms small_causal_witness_strict_lift
#print axioms tall_top_left_pruned_witness
#print axioms unit_sdpa_trace_witness
#print axioms w2_mixed_precision_4x_witness

/-! ## 7. Wave-2: Unified `allow_p_mat` Spill Bound & Exact Crossovers -/

private theorem sumN_prefix (f : Nat → Nat) {i n : Nat} (h : i ≤ n) :
    sumN f i ≤ sumN f n := by
  induction n with
  | zero =>
    have e : i = 0 := by omega
    subst e
    exact Nat.le_refl _
  | succ n ih =>
    by_cases e : i = n + 1
    · rw [e]; exact Nat.le_refl _
    · have hp := ih (by omega)
      change sumN f i ≤ sumN f n + f n
      omega

private theorem sumN_cap (f : Nat → Nat) (n b : Nat)
    (h : ∀ s, s < n → f s ≤ b) : sumN f n ≤ n * b :=
  Nat.le_trans (sum_mono n h) (Nat.le_of_eq (sum_const b n))

private theorem sumN_floor (f : Nat → Nat) (n b : Nat)
    (h : ∀ s, s < n → b ≤ f s) : n * b ≤ sumN f n := by
  rw [← sum_const b n]
  exact sum_mono n h

/-- Operational extension of an online-softmax trace allowing `spilled` attention score
    entries `P_{ij}` to materialize across the slow-memory interface (each spilled entry
    pays `written j ≥ bP` on write and `readBack j ≥ bP` on read-back). -/
structure SpillExtension (Trace : Type) where
  online : Trace
  spilled : Nat
  written : Nat → Nat
  readBack : Nat → Nat

/-- **Unified Online vs Materialized-`P` (`allow_p_mat = true`) Lower Bound**:
    Sound over arbitrary hybrid schedules that compute `pairs e.online` pairs online
    (satisfying the cold-start online bound `cQ * cK * pairs ≤ M * qkvo`) and spill
    `e.spilled` score entries across slow memory (`bP` bytes write + `bP` bytes read):
      `min (cQ * cK) (2 * bP * M) * N ≤ M * Q`.
    Holds unconditionally for all `Q ≥ 0` and `M ≥ 0`. -/
theorem sdpa_unified_spill_io_cold
    {Trace : Type} (e : SpillExtension Trace)
    (pairsFn qkvoFn : Trace → Nat) (cQ cK bP M Q N : Nat)
    (hCold : cQ * cK * pairsFn e.online ≤ M * qkvoFn e.online)
    (hPart : N = pairsFn e.online + e.spilled)
    (hw : ∀ j, j < e.spilled → bP ≤ e.written j)
    (hr : ∀ j, j < e.spilled → bP ≤ e.readBack j)
    (hBudget : qkvoFn e.online +
      (sumN e.written e.spilled + sumN e.readBack e.spilled) ≤ Q) :
    min (cQ * cK) (2 * bP * M) * N ≤ M * Q := by
  let L := min (cQ * cK) (2 * bP * M)
  have a : L ≤ cQ * cK := Nat.min_le_left _ _
  have b : L ≤ 2 * bP * M := Nat.min_le_right _ _
  have on := Nat.le_trans (Nat.mul_le_mul_right (pairsFn e.online) a) hCold
  have sw := sumN_floor e.written e.spilled bP hw
  have sr := sumN_floor e.readBack e.spilled bP hr
  have paid : 2 * (e.spilled * bP) ≤
      sumN e.written e.spilled + sumN e.readBack e.spilled := by omega
  have mat : L * e.spilled ≤
      M * (sumN e.written e.spilled + sumN e.readBack e.spilled) := by
    calc
      L * e.spilled ≤ (2 * bP * M) * e.spilled :=
        Nat.mul_le_mul_right _ b
      _ = M * (2 * (e.spilled * bP)) := by ac_rfl
      _ ≤ _ := Nat.mul_le_mul_left _ paid
  change L * N ≤ M * Q
  rw [hPart, Nat.mul_add]
  exact Nat.le_trans (Nat.add_le_add on mat) (by
    rw [← Nat.mul_add]
    exact Nat.mul_le_mul_left _ hBudget)

/-- Direct specialization wiring `SDPATrace` + `mixed_precision_online_sdpa_io_cold`
    into `sdpa_unified_spill_io_cold` (closes Wave-1 Scope Note 2). -/
theorem sdpa_trace_allow_p_mat_cold
    {H V n k cQ cK M Qon : Nat}
    (e : SpillExtension (SDPATrace H V n k cQ cK M Qon))
    (bP Q N : Nat)
    (hCold : e.online.ColdStart) (hM : 0 < M)
    (hPart : N = e.online.activeCount + e.spilled)
    (hw : ∀ j, j < e.spilled → bP ≤ e.written j)
    (hr : ∀ j, j < e.spilled → bP ≤ e.readBack j)
    (hBudget : Qon + (sumN e.written e.spilled + sumN e.readBack e.spilled) ≤ Q) :
    min (cQ * cK) (2 * bP * M) * N ≤ M * Q :=
  sdpa_unified_spill_io_cold e SDPATrace.activeCount (fun _ => Qon)
    cQ cK bP M Q N
    (mixed_precision_online_sdpa_io_cold e.online hCold hM)
    hPart hw hr hBudget

private theorem mul_lt_mul_iff_right_pos (a b n : Nat) (hn : 0 < n) :
    a * n < b * n ↔ a < b := by
  constructor
  · intro h
    cases Nat.lt_or_ge a b with
    | inl hab => exact hab
    | inr hba =>
      have hz := Nat.mul_le_mul_right n hba
      omega
  · intro h
    exact Nat.mul_lt_mul_of_pos_right h hn

/-- **Exact Online vs Materialized-`P` Coefficient Crossover**:
    For any `W > 0`, online softmax strictly dominates materialized-`P` iff `cQ * cK < 2 * bP * M`,
    and materialized-`P` strictly lowers the coefficient bound iff `2 * bP * M < cQ * cK`. -/
theorem sdpa_online_vs_mat_crossover (cQ cK bP M W : Nat) (hW : 0 < W) :
    ((cQ * cK) * W < (2 * bP * M) * W ↔ cQ * cK < 2 * bP * M) ∧
    ((2 * bP * M) * W < (cQ * cK) * W ↔ 2 * bP * M < cQ * cK) :=
  ⟨mul_lt_mul_iff_right_pos _ _ _ hW, mul_lt_mul_iff_right_pos _ _ _ hW⟩

/-- **Exact Dense Reload vs Compulsory Crossover**:
    Online reload traffic strictly exceeds compulsory bytes iff
    `M * (hq * nq * cQ) < nk * (cQ * cK * hq * nq - M * hkv * cK)`. -/
theorem sdpa_dense_reload_crossover (cQ cK M hq hkv nq nk : Nat) :
    M * (hq * nq * cQ + hkv * nk * cK) < (cQ * cK) * (hq * nq * nk) ↔
    M * (hq * nq * cQ) <
      nk * ((cQ * cK) * (hq * nq) - M * (hkv * cK)) := by
  have e₁ : M * (hkv * nk * cK) = nk * (M * (hkv * cK)) := by ac_rfl
  have e₂ : (cQ * cK) * (hq * nq * nk) = nk * ((cQ * cK) * (hq * nq)) := by
    ac_rfl
  rw [Nat.mul_add, Nat.mul_sub, e₁, e₂]
  omega

/-! ## 8. Wave-2: Exact Mixed-Precision / GQA / MLA FlashAttention Backward I/O -/

/-- Physical backward row footprints (expressed in any common integral unit, e.g. bytes or
    half-bytes for INT4). Supports both separate K/V (`separateBwdRows`) and MLA shared-latent
    (`mlaBwdRows`), where `kRead` charges the shared latent only once. -/
structure BwdRows where
  q : Nat
  o : Nat
  dout : Nat
  lse : Nat
  dq : Nat
  kRead : Bool → Nat
  kvWrite : Bool → Bool → Nat

def separateBwdRows (dqDim dvDim bq bk bv bo bdo blse bdq bdk bdv : Nat) : BwdRows :=
  { q := dqDim * bq, o := dvDim * bo, dout := dvDim * bdo,
    lse := blse, dq := dqDim * bdq,
    kRead := fun needsV => dqDim * bk + (if needsV then dvDim * bv else 0),
    kvWrite := fun k v =>
      (if k then dqDim * bdk else 0) + (if v then dvDim * bdv else 0) }

/-- MLA shared-latent backward row footprints: `K` and `V` are projected from one shared
    physical latent vector of size `dLatent * bLatent` (plus optional separate RoPE key
    `dRope * bRope`), so `kRead` does not double-count the latent when both `K` and `V` are needed. -/
def mlaBwdRows (dqDim dvDim dLatent dRope bq bLatent bRope bo bdo blse bdq bdk bdv : Nat) : BwdRows :=
  { q := dqDim * bq, o := dvDim * bo, dout := dvDim * bdo,
    lse := blse, dq := dqDim * bdq,
    kRead := fun _ => dLatent * bLatent + dRope * bRope,
    kvWrite := fun k v =>
      (if k then dqDim * bdk else 0) + (if v then dvDim * bdv else 0) }

inductive BwdGroup where
  | off | q | k | v | qk | qv | kv | qkv
  deriving DecidableEq, Repr

def bwdWantsQ : BwdGroup → Bool
  | .q | .qk | .qv | .qkv => true
  | _ => false

def bwdWantsK : BwdGroup → Bool
  | .k | .qk | .kv | .qkv => true
  | _ => false

def bwdWantsV : BwdGroup → Bool
  | .v | .qv | .kv | .qkv => true
  | _ => false

def bwdScoreGrad (g : BwdGroup) : Bool := bwdWantsQ g || bwdWantsK g

def bwdQueryRead (r : BwdRows) (g : BwdGroup) : Nat :=
  if g = .off then 0 else
    r.q + r.dout + r.lse + (if bwdScoreGrad g then r.o else 0)

def bwdKeyRead (r : BwdRows) (g : BwdGroup) : Nat :=
  if g = .off then 0 else r.kRead (bwdScoreGrad g)

def bwdQueryWrite (r : BwdRows) (g : BwdGroup) : Nat :=
  if bwdWantsQ g then r.dq else 0

def bwdKeyWrite (r : BwdRows) (g : BwdGroup) : Nat :=
  if g = .off then 0 else r.kvWrite (bwdWantsK g) (bwdWantsV g)

/-- **Exact Cold-Start Backward Compulsory I/O Lower Bound**:
    For the saved-LSE + `O`-prepass backward route with causal active row counts
    `nqEff, nkEff` and full output gradient shapes `nq, nk` across `(batch, hq, hkv)`. -/
theorem sdpa_bwd_compulsory
    (r : BwdRows) (g : BwdGroup) (batch hq hkv nq nk nqEff nkEff Q : Nat)
    (rq rk wq wk : Nat → Nat)
    (hrq : ∀ j, j < batch * hq * nqEff → bwdQueryRead r g ≤ rq j)
    (hrk : ∀ j, j < batch * hkv * nkEff → bwdKeyRead r g ≤ rk j)
    (hwq : ∀ j, j < batch * hq * nq → bwdQueryWrite r g ≤ wq j)
    (hwk : ∀ j, j < batch * hkv * nk → bwdKeyWrite r g ≤ wk j)
    (hBudget : sumN rq (batch * hq * nqEff) + sumN rk (batch * hkv * nkEff) +
      sumN wq (batch * hq * nq) + sumN wk (batch * hkv * nk) ≤ Q) :
    batch * hq * nqEff * bwdQueryRead r g + batch * hkv * nkEff * bwdKeyRead r g +
      batch * hq * nq * bwdQueryWrite r g + batch * hkv * nk * bwdKeyWrite r g ≤ Q := by
  have a := sumN_floor _ _ _ hrq
  have b := sumN_floor _ _ _ hrk
  have c := sumN_floor _ _ _ hwq
  have d := sumN_floor _ _ _ hwk
  omega

/-- Row-resident query-side bundle bytes for gradient group `g` (note `O` is absorbed into
    the linear `D_i = rowsum(O_i * dO_i)` prepass, so `O` is NOT required in the `O(N^2)` loop!). -/
def bwdXBytes (r : BwdRows) (g : BwdGroup) : Nat :=
  if g = .off then 0 else r.q + r.dout + bwdQueryWrite r g

/-- Row-resident key/value-side bundle bytes for gradient group `g`. -/
def bwdYBytes (r : BwdRows) (g : BwdGroup) : Nat :=
  bwdKeyRead r g + bwdKeyWrite r g

def bwdPrice (r : BwdRows) (g : BwdGroup) : Nat := bwdXBytes r g * bwdYBytes r g

def bwdPlanSum (f : BwdGroup → Nat) : List BwdGroup → Nat
  | [] => 0
  | g :: gs => f g + bwdPlanSum f gs

def bwdBasePlan (g : BwdGroup) : List BwdGroup := if g = .off then [] else [g]

/-- All non-trivial multi-pass partitions of gradient subset `g`, including `{dQ} | {dK, dV}`
    (which Proofline v3.0.0's `sdpa_eff_dim_bwd_sq` omits!). -/
def bwdAlternatives : BwdGroup → List (List BwdGroup)
  | .qk => [[.q, .k]]
  | .qv => [[.q, .v]]
  | .kv => [[.k, .v]]
  | .qkv => [[.qk, .v], [.qv, .k], [.q, .kv], [.q, .k, .v]]
  | _ => []

private def listMinWith (base : Nat) : List Nat → Nat
  | [] => base
  | x :: xs => min x (listMinWith base xs)

private theorem listMinWith_le_base (b : Nat) (xs : List Nat) : listMinWith b xs ≤ b := by
  induction xs with
  | nil => exact Nat.le_refl _
  | cons _ _ ih => exact Nat.le_trans (Nat.min_le_right _ _) ih

private theorem listMinWith_le_mem (b x : Nat) (xs : List Nat) (h : x ∈ xs) :
    listMinWith b xs ≤ x := by
  induction xs with
  | nil => simp at h
  | cons y ys ih =>
    rcases List.mem_cons.mp h with rfl | ht
    · exact Nat.min_le_left _ _
    · exact Nat.le_trans (Nat.min_le_right _ _) (ih ht)

/-- Exact minimum backward quadratic coefficient across ALL valid 1-, 2-, or 3-pass partitions of `g`. -/
def bwdRowCoeff (r : BwdRows) (g : BwdGroup) : Nat :=
  listMinWith (bwdPlanSum (bwdPrice r) (bwdBasePlan g))
    ((bwdAlternatives g).map (bwdPlanSum (bwdPrice r)))

private theorem bwdRowCoeff_le (r : BwdRows) (g : BwdGroup) (p : List BwdGroup)
    (h : p = bwdBasePlan g ∨ p ∈ bwdAlternatives g) :
    bwdRowCoeff r g ≤ bwdPlanSum (bwdPrice r) p := by
  rcases h with rfl | hm
  · exact listMinWith_le_base _ _
  · exact listMinWith_le_mem _ _ _ (List.mem_map.mpr ⟨p, hm, rfl⟩)

/-- Full-row-resident arrival event (Scope note: this operational model covers all kernels
    whose pair updates hold complete feature-dim `d_q`/`d_v` rows resident, e.g. FlashAttention-2/3;
    a feature-dimension-split streaming kernel holding only scalar `P_{ij}, dS_{ij}` can achieve
    `O(d)` traffic on `N_q = N_k = 2` with `M = O(1)` by spilling partial gradient sums). -/
structure BwdArrival where
  fromQ : Bool
  peers : Nat

def bwdPaid (x y : Nat) (e : BwdArrival) : Nat := if e.fromQ then x else y

def bwdFits (x y M : Nat) (e : BwdArrival) : Prop :=
  (if e.fromQ then y else x) * e.peers ≤ M

private theorem bwd_ingress_bound (x y M : Nat) (e : BwdArrival) (h : bwdFits x y M e) :
    (x * y) * e.peers ≤ M * bwdPaid x y e := by
  cases e with
  | mk side n =>
    cases side <;> simp [bwdFits, bwdPaid] at h ⊢
    · calc
        x * y * n = (x * n) * y := by ac_rfl
        _ ≤ M * y := Nat.mul_le_mul_right _ h
    · calc
        x * y * n = (y * n) * x := by ac_rfl
        _ ≤ M * x := Nat.mul_le_mul_right _ h

structure BwdPass where
  count : Nat
  event : Nat → BwdArrival

def bwdPassBytes (r : BwdRows) (g : BwdGroup) (t : BwdPass) : Nat :=
  sumN (fun j => bwdPaid (bwdXBytes r g) (bwdYBytes r g) (t.event j)) t.count

def bwdPassCovers (r : BwdRows) (g : BwdGroup) (t : BwdPass) (M W : Nat) : Prop :=
  W ≤ sumN (fun j => (t.event j).peers) t.count ∧
  ∀ j, j < t.count → bwdFits (bwdXBytes r g) (bwdYBytes r g) M (t.event j)

private theorem bwd_pass_io (r : BwdRows) (g : BwdGroup) (t : BwdPass) (M W : Nat)
    (hc : bwdPassCovers r g t M W) : bwdPrice r g * W ≤ M * bwdPassBytes r g t := by
  obtain ⟨coverage, capacity⟩ := hc
  calc
    bwdPrice r g * W ≤ bwdPrice r g * sumN (fun j => (t.event j).peers) t.count :=
      Nat.mul_le_mul_left _ coverage
    _ = sumN (fun j => bwdPrice r g * (t.event j).peers) t.count :=
      sum_scale _ _ _
    _ ≤ sumN (fun j => M * bwdPaid (bwdXBytes r g) (bwdYBytes r g) (t.event j)) t.count :=
      sum_mono _ (fun j hj => bwd_ingress_bound _ _ _ _ (capacity j hj))
    _ = M * bwdPassBytes r g t := (sum_scale _ _ _).symm

private theorem bwd_passes_io (r : BwdRows) (p : List BwdGroup) (t : BwdGroup → BwdPass)
    (M W : Nat) (hc : ∀ g, g ∈ p → bwdPassCovers r g (t g) M W) :
    bwdPlanSum (bwdPrice r) p * W ≤ M * bwdPlanSum (fun g => bwdPassBytes r g (t g)) p := by
  induction p with
  | nil => simp [bwdPlanSum]
  | cons g gs ih =>
    have a := bwd_pass_io r g (t g) M W (hc g List.mem_cons_self)
    have b := ih (fun z hz => hc z (List.mem_cons_of_mem g hz))
    simp only [bwdPlanSum, Nat.add_mul, Nat.mul_add]
    exact Nat.add_le_add a b

/-- **Exact Full-Row-Resident Multi-Pass FlashAttention Backward I/O Lower Bound**:
    Sound over ALL 1-, 2-, or 3-pass splits `p` of gradient subset `g` (with disjoint per-pass
    ingress charges), mixed precision, GQA, causal pruning (`W = N_pairs`), and MLA shared-latent:
      `bwdRowCoeff r g * W ≤ M * Q`. -/
theorem sdpa_bwd_online_io_cold
    (r : BwdRows) (g : BwdGroup) (p : List BwdGroup) (t : BwdGroup → BwdPass) (M W Q : Nat)
    (hPlan : p = bwdBasePlan g ∨ p ∈ bwdAlternatives g)
    (hCov : ∀ z, z ∈ p → bwdPassCovers r z (t z) M W)
    (hBudget : bwdPlanSum (fun z => bwdPassBytes r z (t z)) p ≤ Q) :
    bwdRowCoeff r g * W ≤ M * Q :=
  Nat.le_trans (Nat.mul_le_mul_right W (bwdRowCoeff_le r g p hPlan))
    (Nat.le_trans (bwd_passes_io r p t M W hCov) (Nat.mul_le_mul_left M hBudget))

/-- Concrete backward witnesses:
    1. Uniform precision (`d=1, b=1`): `bwdRowCoeff .qkv = 12` (exact `3x` over forward `4`,
       beating naive `2x` = `8`!);
    2. Mixed precision (`Q,dO,dQ,dK,dV = BF16 (4 hb)`, `K,V = INT4 (1 hb)`): `{dQ}|{dK,dV}`
       yields `104 < 112` (`{dQ,dK}|{dV}` in `graph.cpp`) `< 120` (fused), exposing a missing
       partition in `graph.cpp` while lifting `b_min` collapse (`12`) by `104 / 12 = 8.67x`;
    3. Concrete non-vacuous `BwdPass` trace witness attaining `12 * 1 ≤ 4 * 3`. -/
def unitBwdPass : BwdPass where
  count := 1
  event := fun _ => ⟨true, 1⟩

theorem sdpa_bwd_mixed_precision_witness :
    let rUnif := separateBwdRows 1 1 1 1 1 1 1 1 1 1 1
    let rMix := separateBwdRows 1 1 4 1 1 4 4 8 4 4 4
    let rMla := mlaBwdRows 192 128 512 64 2 2 2 2 2 4 2 2 2
    bwdRowCoeff rUnif .qkv = 12 ∧
    bwdRowCoeff rUnif .qkv = 3 * 4 ∧
    8 < bwdRowCoeff rUnif .qkv ∧
    bwdRowCoeff rMix .qkv = 104 ∧
    bwdPlanSum (bwdPrice rMix) [.q, .kv] = 104 ∧
    bwdPlanSum (bwdPrice rMix) [.qk, .v] = 112 ∧
    bwdPlanSum (bwdPrice rMix) [.qkv] = 120 ∧
    bwdKeyRead rMla .qkv = 512 * 2 + 64 * 2 ∧
    bwdPassCovers rUnif .qkv unitBwdPass 4 1 ∧
    bwdPassBytes rUnif .qkv unitBwdPass = 3 ∧
    bwdRowCoeff rUnif .qkv * 1 ≤ 4 * bwdPassBytes rUnif .qkv unitBwdPass := by
  refine ⟨by decide, by decide, by decide, by decide, by decide, by decide, by decide, by decide,
    ?_, by decide, by decide⟩
  refine ⟨by decide, ?_⟩
  intro j hj
  dsimp [unitBwdPass] at hj
  have : j = 0 := by omega
  subst this
  unfold bwdFits
  decide

/-! ## 9. Wave-2: Heterogeneous Causal CTA Wave Lower Bounds (Gap 4) -/

def ctaLoad (a w : Nat → Nat) (s n : Nat) : Nat :=
  sumN (fun j => if a j = s then w j else 0) n

def ctaCount (a : Nat → Nat) (s n : Nat) : Nat := ctaLoad a (fun _ => 1) s n

private theorem ctaLoad_step (a w : Nat → Nat) (s n : Nat) :
    ctaLoad a w s (n + 1) = ctaLoad a w s n + (if a n = s then w n else 0) :=
  rfl

private theorem ctaCount_step (a : Nat → Nat) (s n : Nat) :
    ctaCount a s (n + 1) = ctaCount a s n + (if a n = s then 1 else 0) :=
  rfl

private theorem ctaCount_le (a : Nat → Nat) (s n : Nat) : ctaCount a s n ≤ n := by
  induction n with
  | zero => simp [ctaCount, ctaLoad, sumN]
  | succ n ih =>
    rw [ctaCount_step]
    split <;> omega

private theorem sumN_spike (v j p : Nat) :
    sumN (fun s => if j = s then v else 0) p = (if j < p then v else 0) := by
  induction p with
  | zero => simp [sumN]
  | succ p ih =>
    change sumN (fun s => if j = s then v else 0) p + (if j = p then v else 0) = _
    rw [ih]
    by_cases h : j < p <;> by_cases e : j = p <;> by_cases k : j < p + 1 <;>
      simp [h, e, k] <;> omega

private theorem ctaLoad_mass (a w : Nat → Nat) (p n : Nat)
    (ha : ∀ j, j < n → a j < p) :
    sumN (fun s => ctaLoad a w s n) p = sumN w n := by
  induction n with
  | zero => simp [ctaLoad, sumN, sum_const]
  | succ n ih =>
    have prev := ih (fun j hj => ha j (by omega))
    have hit := ha n (by omega)
    calc
      sumN (fun s => ctaLoad a w s (n + 1)) p =
          sumN (fun s => ctaLoad a w s n + (if a n = s then w n else 0)) p :=
            congrArg (fun f : Nat → Nat => sumN f p) (funext (fun s => ctaLoad_step a w s n))
      _ = sumN (fun s => ctaLoad a w s n) p +
            sumN (fun s => if a n = s then w n else 0) p := sum_add _ _ _
      _ = sumN w (n + 1) := by
        rw [prev, sumN_spike]
        simp only [hit, ↓reduceIte, sumN]

private theorem ctaCount_mass (a : Nat → Nat) (p n : Nat)
    (ha : ∀ j, j < n → a j < p) : sumN (fun s => ctaCount a s n) p = n := by
  simpa [ctaCount, sum_const] using ctaLoad_mass a (fun _ => 1) p n ha

/-- **CTA Average Load Lower Bound**:
    Any assignment of `N` CTAs to `P` SMs with makespan `T` satisfies `sumN w N ≤ P * T`. -/
theorem cta_average_bound (a w : Nat → Nat) (P N T : Nat)
    (ha : ∀ j, j < N → a j < P) (hT : ∀ s, s < P → ctaLoad a w s N ≤ T) :
    sumN w N ≤ P * T := by
  rw [← ctaLoad_mass a w P N ha]
  exact sumN_cap _ _ _ hT

/-- Weights `w 0 ≥ w 1 ≥ ... ≥ w (N - 1)` sorted in non-increasing order. -/
def SortedThrough (w : Nat → Nat) (N : Nat) : Prop :=
  ∀ i j, i ≤ j → j < N → w j ≤ w i

private theorem cta_cover (a w : Nat → Nat) (s N n : Nat)
    (hw : SortedThrough w N) (hn : n ≤ N) :
    sumN w n ≤ ctaLoad a w s n + sumN w (n - ctaCount a s n) := by
  induction n with
  | zero => simp [ctaLoad, sumN]
  | succ n ih =>
    have prev := ih (by omega)
    have cn := ctaCount_le a s n
    change sumN w n + w n ≤ ctaLoad a w s (n + 1) + sumN w (n + 1 - ctaCount a s (n + 1))
    rw [ctaLoad_step, ctaCount_step]
    by_cases hit : a n = s
    · simp only [hit, ↓reduceIte]
      have e : n + 1 - (ctaCount a s n + 1) = n - ctaCount a s n := by omega
      rw [e]
      omega
    · simp only [hit, ↓reduceIte, Nat.add_zero]
      have e : n + 1 - ctaCount a s n = (n - ctaCount a s n) + 1 := by omega
      have ord := hw (n - ctaCount a s n) n (by omega) (by omega)
      rw [e]
      change sumN w n + w n ≤ ctaLoad a w s n + (sumN w (n - ctaCount a s n) + w (n - ctaCount a s n))
      omega

private theorem cta_suffix_at (a w : Nat → Nat) (s N n t T : Nat)
    (hw : SortedThrough w N) (hn : n ≤ N) (hc : t ≤ ctaCount a s n)
    (hT : ctaLoad a w s N ≤ T) :
    sumN w n - sumN w (n - t) ≤ T := by
  have h₁ := cta_cover a w s N n hw hn
  have h₂ := sumN_prefix w (i := n - ctaCount a s n) (n := n - t) (by omega)
  have h₃ : ctaLoad a w s n ≤ ctaLoad a w s N := sumN_prefix _ hn
  omega

/-- **CTA Suffix-Sum Pigeonhole Lower Bound**:
    For every wave `k` with `k * P < N`, some SM receives at least `k + 1` of the `k * P + 1`
    heaviest CTAs, forcing `sum_{j = k*P - k}^{k*P} w_j ≤ T`. -/
theorem cta_suffix_pigeonhole_bound (a w : Nat → Nat) (P N k T : Nat)
    (ha : ∀ j, j < N → a j < P) (hw : SortedThrough w N)
    (hT : ∀ s, s < P → ctaLoad a w s N ≤ T) (hk : k * P < N) :
    sumN w (k * P + 1) - sumN w (k * P - k) ≤ T := by
  let n := k * P + 1
  have hn : n ≤ N := by dsimp [n]; omega
  have cm := ctaCount_mass a P n (fun j hj => ha j (by omega))
  have busy : ∃ s, s < P ∧ k + 1 ≤ ctaCount a s n := by
    by_cases ex : ∃ s, s < P ∧ k + 1 ≤ ctaCount a s n
    · exact ex
    · have small : ∀ s, s < P → ctaCount a s n ≤ k := by
        intro s hs
        by_cases big : k + 1 ≤ ctaCount a s n
        · exact False.elim (ex ⟨s, hs, big⟩)
        · omega
      have b := sumN_cap _ _ _ small
      rw [cm, Nat.mul_comm P k] at b
      dsimp [n] at b
      omega
  obtain ⟨s, hs, jobs⟩ := busy
  have out := cta_suffix_at a w s N n (k + 1) T hw hn jobs (hT s hs)
  have e : n - (k + 1) = k * P - k := by dsimp [n]; omega
  rw [e] at out
  exact out

/-- Exact counting dichotomy for the 2-wave minimax pairing theorem: either some SM takes
    at least 3 of the `m` heaviest CTAs, or some SM pairs one CTA from the top `2P - m + i + 1`
    with a second CTA from the top `m - i`. -/
theorem cta_two_wave_cases (a : Nat → Nat) (P N m i : Nat)
    (ha : ∀ j, j < N → a j < P)
    (hm : P < m) (hmN : m ≤ N) (h2 : m ≤ 2 * P) (hi : i < m - P) :
    (∃ s, s < P ∧ 3 ≤ ctaCount a s m) ∨
    (∃ s, s < P ∧ 1 ≤ ctaCount a s (2 * P - m + i + 1) ∧ 2 ≤ ctaCount a s (m - i)) := by
  let l := m - i
  let h := 2 * P - m + i + 1
  have hl : h ≤ l := by dsimp [h, l]; omega
  have lm : l ≤ m := by dsimp [l]; omega
  have massL := ctaCount_mass a P l (fun j hj => ha j (by omega))
  have massH := ctaCount_mass a P h (fun j hj => ha j (by omega))
  by_cases tr : ∃ s, s < P ∧ 3 ≤ ctaCount a s m
  · exact Or.inl tr
  · right
    by_cases pr : ∃ s, s < P ∧ 1 ≤ ctaCount a s h ∧ 2 ≤ ctaCount a s l
    · exact pr
    · have cap₂ : ∀ s, s < P → ctaCount a s l + ctaCount a s h ≤ 2 := by
        intro s hs
        have ch : ctaCount a s h ≤ ctaCount a s l := sumN_prefix _ hl
        have cl : ctaCount a s l ≤ ctaCount a s m := sumN_prefix _ lm
        have cm : ctaCount a s m ≤ 2 := by
          by_cases z : 3 ≤ ctaCount a s m
          · exact False.elim (tr ⟨s, hs, z⟩)
          · omega
        by_cases one : 1 ≤ ctaCount a s h
        · have noTwo : ¬ 2 ≤ ctaCount a s l := fun two => pr ⟨s, hs, one, two⟩
          omega
        · omega
      have b := sumN_cap _ _ _ cap₂
      rw [sum_add, massL, massH] at b
      dsimp [l, h] at b
      omega

private theorem cta_peel (a w : Nat → Nat) (s n b : Nat)
    (hb : ∀ j, j < n → b ≤ w j) :
    ctaLoad a w s n =
      ctaCount a s n * b + ctaLoad a (fun j => w j - b) s n := by
  induction n with
  | zero => simp [ctaLoad, ctaCount, sumN]
  | succ n ih =>
    have prev := ih (fun j hj => hb j (by omega))
    have last := hb n (by omega)
    rw [ctaLoad_step, ctaCount_step, ctaLoad_step a (fun j => w j - b), prev]
    by_cases hit : a n = s
    · simp only [hit, ↓reduceIte, Nat.add_mul, Nat.one_mul]
      omega
    · simp [hit]

private theorem cta_heavy_pair (a w : Nat → Nat) (s N h l T : Nat)
    (hw : SortedThrough w N) (hl : h ≤ l) (lN : l ≤ N)
    (c₁ : 1 ≤ ctaCount a s h) (c₂ : 2 ≤ ctaCount a s l) (hT : ctaLoad a w s N ≤ T) :
    w (h - 1) + w (l - 1) ≤ T := by
  let b := w (l - 1)
  let d := w (h - 1) - b
  have cn := ctaCount_le a s h
  have lp : 0 < l := by omega
  have ord : b ≤ w (h - 1) := hw _ _ (by omega) (by omega)
  have peelL := cta_peel a w s l b (fun j hj => hw j (l - 1) (by omega) (by omega))
  have hd : ∀ j, j < h → d ≤ w j - b := by
    intro j hj
    have z := hw j (h - 1) (by omega) (by omega)
    dsimp [d]
    omega
  have peelH := cta_peel a (fun j => w j - b) s h d hd
  have p₁ : ctaLoad a (fun j => w j - b) s h ≤ ctaLoad a (fun j => w j - b) s l :=
    sumN_prefix _ hl
  have p₂ : ctaLoad a w s l ≤ ctaLoad a w s N := sumN_prefix _ lN
  have u := Nat.mul_le_mul_right d c₁
  have v := Nat.mul_le_mul_right b c₂
  have reconstruct : w (h - 1) = d + b := by dsimp [d]; omega
  omega

/-- **Exact Dell'Amico–Martello 2-Wave Minimax Heavy+Light Pairing Lower Bound**:
    For sorted heterogeneous CTA workloads `w 0 ≥ ... ≥ w (N-1)` on `P` SMs, for EVERY
    prefix `P < m ≤ min N (2*P)` and EVERY pairing index `i < m - P`:
      `min (w (m-3) + w (m-2) + w (m-1)) (w (2*P - m + i) + w (m - 1 - i)) ≤ T`.
    Strictly beats average, threshold, and suffix-sum bounds on triangular causal attention! -/
theorem cta_two_wave_minimax_bound (a w : Nat → Nat) (P N m i T : Nat)
    (ha : ∀ j, j < N → a j < P) (hw : SortedThrough w N)
    (hT : ∀ s, s < P → ctaLoad a w s N ≤ T)
    (hm : P < m) (hmN : m ≤ N) (h2 : m ≤ 2 * P) (hi : i < m - P) :
    min (w (m - 3) + w (m - 2) + w (m - 1))
        (w (2 * P - m + i) + w (m - 1 - i)) ≤ T := by
  rcases cta_two_wave_cases a P N m i ha hm hmN h2 hi with
    ⟨s, hs, h3⟩ | ⟨s, hs, h1, h2c⟩
  · have hm3 : 3 ≤ m := Nat.le_trans h3 (ctaCount_le a s m)
    have hsuf := cta_suffix_at a w s N m 3 T hw hmN h3 (hT s hs)
    have hEq : sumN w m - sumN w (m - 3) = w (m - 3) + w (m - 2) + w (m - 1) := by
      let k := m - 3
      have hExp : sumN w (k + 3) = sumN w k + w k + w (k + 1) + w (k + 2) := rfl
      have hkm : k + 3 = m := by dsimp [k]; omega
      have e1 : k + 1 = m - 2 := by dsimp [k]; omega
      have e2 : k + 2 = m - 1 := by dsimp [k]; omega
      rw [hkm, e1, e2] at hExp
      have hSub : sumN w m - sumN w k = w k + w (m - 2) + w (m - 1) := by omega
      exact hSub
    rw [hEq] at hsuf
    exact Nat.le_trans (Nat.min_le_left _ _) hsuf
  · have hl : 2 * P - m + i + 1 ≤ m - i := by omega
    have lN : m - i ≤ N := by omega
    have hp := cta_heavy_pair a w s N (2 * P - m + i + 1) (m - i) T
      hw hl lN h1 h2c (hT s hs)
    have eh : (2 * P - m + i + 1) - 1 = 2 * P - m + i := by omega
    have el : (m - i) - 1 = m - 1 - i := by omega
    rw [eh, el] at hp
    exact Nat.le_trans (Nat.min_le_right _ _) hp

/-- Concrete bottom-right causal attention witness (`N_q = 11, N_k = 17, B_r = 2, P = 4`):
    6 CTA workloads sorted descending `[31, 27, 23, 19, 17, 15]` (total 132 active pairs).
    Proves strict hierarchy `avg (33) < threshold (34) < suffix_sum (36) < 2-wave minimax (38)`
    AND constructs an explicit 4-SM schedule achieving exact makespan `T = 38`! -/
def causalCtaW : Nat → Nat
  | 0 => 31
  | 1 => 27
  | 2 => 23
  | 3 => 19
  | 4 => 17
  | 5 => 15
  | _ => 0

def causalCtaOptAssign : Nat → Nat
  | 0 => 0
  | 1 => 1
  | 2 => 2
  | 3 => 3
  | 4 => 3
  | 5 => 2
  | _ => 0

theorem cta_causal_strict_chain_witness :
    pairs .br 11 17 = 132 ∧
    sumN causalCtaW 6 = 132 ∧
    SortedThrough causalCtaW 6 ∧
    (132 / 4 < 2 * causalCtaW 4) ∧
    (2 * causalCtaW 4 < sumN causalCtaW 5 - sumN causalCtaW 3) ∧
    (sumN causalCtaW 5 - sumN causalCtaW 3 <
      min (causalCtaW 3 + causalCtaW 4 + causalCtaW 5) (causalCtaW 2 + causalCtaW 5)) ∧
    min (causalCtaW 3 + causalCtaW 4 + causalCtaW 5) (causalCtaW 2 + causalCtaW 5) = 38 ∧
    (∀ s, s < 4 → ctaLoad causalCtaOptAssign causalCtaW s 6 ≤ 38) ∧
    (∀ a T, (∀ j, j < 6 → a j < 4) → (∀ s, s < 4 → ctaLoad a causalCtaW s 6 ≤ T) → 38 ≤ T) := by
  have hSort : SortedThrough causalCtaW 6 := by
    intro i j hij hj
    have hi : i < 6 := by omega
    match i, j with
    | 0, 0 | 0, 1 | 0, 2 | 0, 3 | 0, 4 | 0, 5
    | 1, 1 | 1, 2 | 1, 3 | 1, 4 | 1, 5
    | 2, 2 | 2, 3 | 2, 4 | 2, 5
    | 3, 3 | 3, 4 | 3, 5
    | 4, 4 | 4, 5
    | 5, 5 => decide
  refine ⟨by decide, by decide, hSort, by decide, by decide, by decide, by decide, ?_, ?_⟩
  · intro s hs
    match s with
    | 0 | 1 | 2 | 3 => decide
  · intro a T ha hT
    have hLB := cta_two_wave_minimax_bound a causalCtaW 4 6 6 0 T ha hSort hT
      (by decide) (by decide) (by decide) (by decide)
    simpa [causalCtaW] using hLB

#print axioms sdpa_unified_spill_io_cold
#print axioms sdpa_trace_allow_p_mat_cold
#print axioms sdpa_online_vs_mat_crossover
#print axioms sdpa_dense_reload_crossover
#print axioms sdpa_bwd_compulsory
#print axioms sdpa_bwd_online_io_cold
#print axioms sdpa_bwd_mixed_precision_witness
#print axioms cta_average_bound
#print axioms cta_suffix_pigeonhole_bound
#print axioms cta_two_wave_cases
#print axioms cta_two_wave_minimax_bound
#print axioms cta_causal_strict_chain_witness

end AttnIO
