import Std

namespace Proofline.EGraphTV

set_option autoImplicit false
set_option maxHeartbeats 4000000

/-!
# Pillar 1: Tensor Algebra E-Graph Soundness & GPU Tiling / CuTe Layout Static Translation Validation

Self-contained Lean 4.37.1 (`import Std` only, zero Mathlib, zero `sorry`, zero custom axioms)
formalization certifying the algebraic rewrites and layout invariants of `proofline/compiler/egraph_tv.py`:

1. **Online Softmax / Running-Max Monoid Associativity & Split-Merge Exactness**:
   - Commutative monoid `(m, l, o)` over any `DecayRing R` (`decay 0 = 1`, `decay (a + b) = decay a * decay b`,
     covering exact real `exp(-k)` as well as dyadic/integer-scaled exponential arithmetic).
   - `onlineSoftmax_merge_assoc`, `onlineSoftmax_merge_comm`, `onlineSoftmax_merge_empty_left/right`.
   - `onlineSoftmax_split_exact`, `onlineSoftmax_tile_partition_invariant` (invariance under arbitrary
     FlashAttention / FlashDecoding / Split-K tile partitions), `onlineSoftmax_matches_global_two_pass`,
     and `onlineSoftmax_score_shift_invariant`.
2. **Linear / SSM Associative Scan Monoid**:
   - Scalar/elementwise affine recurrence `(a₂, b₂) ∘ (a₁, b₁) = (a₂ * a₁, a₂ * b₁ + b₂)`:
     `affineComp_assoc`, `affineComp_id_left/right`, `affineApply_comp`.
   - Arbitrary binary tree reduction equivalence (`treeReduce_eq_reduceList`) and chunked parallel
     prefix-scan equivalence against sequential recurrence (`parChunkPrefixScan_eq_seqAllStates`).
   - Full matrix-vector affine SSM monoid associativity (`matAffineComp_assoc`, `matAffineApply_comp`).
3. **Symbolic Adjoint Identities (Exact VJP / JVP & Zero-Copy GQA)**:
   - MatMul adjoints (`matmul_adjoint_left`, `matmul_adjoint_right`, `matmul_transpose`).
   - Residual & elementwise affine chain-rule adjoints (`residual_affine_vjp_exact`, `chain_rule_adjoint`,
     `elementwise_affine_vjp_exact`).
   - GQA group-shared KV forward equivalence (`gqa_forward_equiv`), backward group-sum VJP equivalence
     (`gqa_vjp_group_sum_equiv`), and exact HBM write/read elimination (`gqa_hbm_traffic_strict_reduction`).
   - RMSNorm self-adjoint projection, scale-invariance nullspace, idempotence, and gain VJP
     (`rmsnorm_proj_self_adjoint`, `rmsnorm_proj_scale_nullspace`, `rmsnorm_proj_idempotent`,
     `rmsnorm_vjp_with_gain_exact`).
   - Softmax / LogSumExp self-adjoint Jacobian, logit-shift nullspace, and FlashAttention backward
     `D_i = ⟨dO_i, O_i⟩` recompute identity (`softmax_jac_self_adjoint`, `softmax_jac_shift_nullspace`,
     `flash_attn_bwd_D_identity`, `flash_attn_bwd_dS_matches_softmax_vjp`).
4. **Bijective Tiling & CuTe-Style Layout Coverage + XOR Swizzle**:
   - 1D tiled partitioning bijectivity, OOB safety iff, and predicated exact multiplicity-1 coverage iff
     (`tile1D_injective`, `tile1D_bijective_exact`, `tile1D_unguarded_inbounds_iff`, `tile1D_coverage_iff`).
   - 2D tiled grid partitioning injectivity, linear bijection, and predicated multiplicity-1 coverage iff
     (`tile2D_linear_bijective`, `tile2D_grid_injective`, `tile2D_coverage_iff`).
   - XOR swizzle `col' = col ^^^ (row % 2^k)` bijectivity over `Fin (2^k)` (`xorSwizzle_involutive`,
     `xorSwizzle_bijective`) and bank-conflict-free column stride theorem (`xorSwizzle_fixedCol_bijective`,
     `unswizzled_column_all_collide`).
   - General NVIDIA CuTe `Swizzle<B, M, S>` involution & bijectivity over `BitVec W` whenever
     `M + B ≤ S` (`cuteSwizzle_involutive`, `cuteSwizzle_bijective`).
-/

-- ============================================================================
-- 0. Core Finite Summation Helpers over `Nat` and `Int`
-- ============================================================================

def sumNat (n : Nat) (f : Nat → Nat) : Nat :=
  match n with
  | 0 => 0
  | k + 1 => sumNat k f + f k

theorem sumNat_ext {f g : Nat → Nat} (n : Nat) (h : ∀ i, i < n → f i = g i) :
    sumNat n f = sumNat n g := by
  induction n with
  | zero => rfl
  | succ n ih =>
    simp only [sumNat]
    rw [ih (fun i hi => h i (by omega)), h n (by omega)]

theorem sumNat_zero (n : Nat) : sumNat n (fun _ => 0) = 0 := by
  induction n with
  | zero => rfl
  | succ n ih => simp [sumNat, ih]

theorem sumNat_hit (n t : Nat) :
    sumNat n (fun i => if i = t then 1 else 0) = (if t < n then 1 else 0) := by
  induction n with
  | zero => simp [sumNat]
  | succ n ih =>
    simp only [sumNat, ih]
    by_cases hlt : t < n
    · have hne : n ≠ t := by omega
      have hlt' : t < n + 1 := by omega
      simp [hlt, hne, hlt']
    · by_cases heq : n = t
      · subst heq
        simp
      · have hlt' : ¬ t < n + 1 := by omega
        simp [hlt, heq, hlt']

def sumInt : Nat → (Nat → Int) → Int
  | 0, _ => 0
  | n + 1, f => sumInt n f + f n

theorem sumInt_ext {f g : Nat → Int} (n : Nat) (h : ∀ i, i < n → f i = g i) :
    sumInt n f = sumInt n g := by
  induction n with
  | zero => rfl
  | succ n ih =>
    simp only [sumInt]
    rw [ih (fun i hi => h i (by omega)), h n (by omega)]

theorem sumInt_zero (n : Nat) : sumInt n (fun _ => 0) = 0 := by
  induction n with
  | zero => rfl
  | succ n ih => simp [sumInt, ih]

theorem sumInt_add (n : Nat) (f g : Nat → Int) :
    sumInt n (fun i => f i + g i) = sumInt n f + sumInt n g := by
  induction n with
  | zero => rfl
  | succ n ih =>
    simp only [sumInt, ih]
    omega

theorem sumInt_sub (n : Nat) (f g : Nat → Int) :
    sumInt n (fun i => f i - g i) = sumInt n f - sumInt n g := by
  induction n with
  | zero => rfl
  | succ n ih =>
    simp only [sumInt, ih]
    omega

theorem sumInt_mul_left (n : Nat) (c : Int) (f : Nat → Int) :
    c * sumInt n f = sumInt n (fun i => c * f i) := by
  induction n with
  | zero => simp [sumInt]
  | succ n ih =>
    rw [sumInt, Int.mul_add, ih]
    rfl

theorem sumInt_mul_right (n : Nat) (f : Nat → Int) (c : Int) :
    sumInt n f * c = sumInt n (fun i => f i * c) := by
  induction n with
  | zero => simp [sumInt]
  | succ n ih =>
    rw [sumInt, Int.add_mul, ih]
    rfl

theorem sumInt_comm (m n : Nat) (f : Nat → Nat → Int) :
    sumInt m (fun i => sumInt n (fun j => f i j)) =
      sumInt n (fun j => sumInt m (fun i => f i j)) := by
  induction m with
  | zero =>
    simp only [sumInt]
    exact (sumInt_zero n).symm
  | succ m ih =>
    calc
      sumInt (m + 1) (fun i => sumInt n (fun j => f i j))
        = sumInt m (fun i => sumInt n (fun j => f i j)) + sumInt n (fun j => f m j) := rfl
      _ = sumInt n (fun j => sumInt m (fun i => f i j)) + sumInt n (fun j => f m j) := by rw [ih]
      _ = sumInt n (fun j => sumInt m (fun i => f i j) + f m j) := (sumInt_add n _ _).symm
      _ = sumInt n (fun j => sumInt (m + 1) (fun i => f i j)) := rfl

theorem sumInt_shift (a b : Nat) (f : Nat → Int) :
    sumInt (a + b) f = sumInt a f + sumInt b (fun i => f (a + i)) := by
  induction b with
  | zero => simp [sumInt]
  | succ b ih =>
    have h1 : a + (b + 1) = (a + b) + 1 := by omega
    rw [h1, sumInt, ih, sumInt]
    omega

theorem sumInt_mul_split (H G : Nat) (f : Nat → Int) :
    sumInt (H * G) f = sumInt H (fun kv => sumInt G (fun r => f (kv * G + r))) := by
  induction H with
  | zero => simp [sumInt]
  | succ H ih =>
    have hmul : (H + 1) * G = H * G + G := Nat.succ_mul H G
    rw [hmul, sumInt_shift, ih]
    rfl

-- ============================================================================
-- 1. Online Softmax / Running-Max Monoid Associativity & Split-Merge Exactness
-- ============================================================================

/-- Commutative semiring equipped with a multiplicative non-negative decay homomorphism
    `decay : Nat → R` modeling `exp(-Δ)` for `Δ ≥ 0` (exact reals `exp(-Δ)`, dyadic `2^(-Δ)`,
    or scaled integer powers `base^Δ`). -/
structure DecayRing (R : Type) where
  zero : R
  one : R
  add : R → R → R
  mul : R → R → R
  add_assoc : ∀ a b c, add (add a b) c = add a (add b c)
  add_comm : ∀ a b, add a b = add b a
  zero_add : ∀ a, add zero a = a
  mul_assoc : ∀ a b c, mul (mul a b) c = mul a (mul b c)
  mul_comm : ∀ a b, mul a b = mul b a
  one_mul : ∀ a, mul one a = a
  left_distrib : ∀ a b c, mul a (add b c) = add (mul a b) (mul a c)
  mul_zero : ∀ a, mul a zero = zero
  decay : Nat → R
  decay_zero : decay 0 = one
  decay_add : ∀ a b, decay (a + b) = mul (decay a) (decay b)

namespace DecayRing

theorem add_zero {R : Type} (S : DecayRing R) (a : R) : S.add a S.zero = a := by
  rw [S.add_comm, S.zero_add]

theorem mul_one {R : Type} (S : DecayRing R) (a : R) : S.mul a S.one = a := by
  rw [S.mul_comm, S.one_mul]

theorem zero_mul {R : Type} (S : DecayRing R) (a : R) : S.mul S.zero a = S.zero := by
  rw [S.mul_comm, S.mul_zero]

theorem right_distrib {R : Type} (S : DecayRing R) (a b c : R) :
    S.mul (S.add a b) c = S.add (S.mul a c) (S.mul b c) := by
  rw [S.mul_comm, S.left_distrib, S.mul_comm c a, S.mul_comm c b]

end DecayRing

/-- Concrete non-vacuous instance of `DecayRing Int` using exact integer powers `base ^ k`. -/
def intPowDecayRing (base : Int) : DecayRing Int where
  zero := 0
  one := 1
  add := (· + ·)
  mul := (· * ·)
  add_assoc := Int.add_assoc
  add_comm := Int.add_comm
  zero_add := Int.zero_add
  mul_assoc := Int.mul_assoc
  mul_comm := Int.mul_comm
  one_mul := Int.one_mul
  left_distrib := Int.mul_add
  mul_zero := Int.mul_zero
  decay := fun k => base ^ k
  decay_zero := Int.pow_zero base
  decay_add := fun a b => Int.pow_add base a b

/-- Online softmax running-max accumulator `(m, l, o)` for head dimension `d`,
    with `empty` representing `-∞` identity. -/
inductive SoftmaxState (R : Type) (d : Nat) where
  | empty
  | nonEmpty (m : Int) (l : R) (o : Fin d → R)

/-- Singleton token state `(s, 1, v)` for score `s` and value vector `v`. -/
def SoftmaxState.singleton {R : Type} {d : Nat} (S : DecayRing R)
    (s : Int) (v : Fin d → R) : SoftmaxState R d :=
  .nonEmpty s S.one v

/-- FlashAttention / FlashDecoding online softmax block merge operator. -/
def SoftmaxState.merge {R : Type} {d : Nat} (S : DecayRing R) :
    SoftmaxState R d → SoftmaxState R d → SoftmaxState R d
  | .empty, st => st
  | st, .empty => st
  | .nonEmpty m1 l1 o1, .nonEmpty m2 l2 o2 =>
      let m := max m1 m2
      let a1 := S.decay (m - m1).toNat
      let a2 := S.decay (m - m2).toNat
      .nonEmpty m
        (S.add (S.mul a1 l1) (S.mul a2 l2))
        (fun j => S.add (S.mul a1 (o1 j)) (S.mul a2 (o2 j)))

private theorem toNat_sub_add {a b c : Int} (hab : a ≤ b) (hbc : b ≤ c) :
    (c - b).toNat + (b - a).toNat = (c - a).toNat := by
  omega

private theorem decay_chain {R : Type} (S : DecayRing R) {a b c : Int}
    (hab : a ≤ b) (hbc : b ≤ c) :
    S.mul (S.decay (c - b).toNat) (S.decay (b - a).toNat) = S.decay (c - a).toNat := by
  rw [← S.decay_add, toNat_sub_add hab hbc]

theorem onlineSoftmax_merge_empty_left {R : Type} {d : Nat} (S : DecayRing R)
    (s : SoftmaxState R d) :
    SoftmaxState.merge S .empty s = s := by
  cases s <;> rfl

theorem onlineSoftmax_merge_empty_right {R : Type} {d : Nat} (S : DecayRing R)
    (s : SoftmaxState R d) :
    SoftmaxState.merge S s .empty = s := by
  cases s <;> rfl

theorem onlineSoftmax_merge_comm {R : Type} {d : Nat} (S : DecayRing R)
    (s1 s2 : SoftmaxState R d) :
    SoftmaxState.merge S s1 s2 = SoftmaxState.merge S s2 s1 := by
  cases s1 with
  | empty => simp [onlineSoftmax_merge_empty_left, onlineSoftmax_merge_empty_right]
  | nonEmpty m1 l1 o1 =>
    cases s2 with
    | empty => simp [onlineSoftmax_merge_empty_left, onlineSoftmax_merge_empty_right]
    | nonEmpty m2 l2 o2 =>
      have hm : max m1 m2 = max m2 m1 := by omega
      simp only [SoftmaxState.merge, hm]
      congr 1
      · exact S.add_comm _ _
      · funext j
        exact S.add_comm _ _

/-- Core Monoid Theorem: Online Softmax block merge `(m, l, o)` is strictly associative
    over any `DecayRing R` and head dimension `d`. -/
theorem onlineSoftmax_merge_assoc {R : Type} {d : Nat} (S : DecayRing R)
    (s1 s2 s3 : SoftmaxState R d) :
    SoftmaxState.merge S (SoftmaxState.merge S s1 s2) s3 =
      SoftmaxState.merge S s1 (SoftmaxState.merge S s2 s3) := by
  cases s1 with
  | empty => simp [onlineSoftmax_merge_empty_left]
  | nonEmpty m1 l1 o1 =>
    cases s2 with
    | empty => simp [onlineSoftmax_merge_empty_left, onlineSoftmax_merge_empty_right]
    | nonEmpty m2 l2 o2 =>
      cases s3 with
      | empty => simp [onlineSoftmax_merge_empty_right]
      | nonEmpty m3 l3 o3 =>
        have hmax : max (max m1 m2) m3 = max m1 (max m2 m3) := by omega
        have h1_12 : m1 ≤ max m1 m2 := by omega
        have h2_12 : m2 ≤ max m1 m2 := by omega
        have h12_123 : max m1 m2 ≤ max (max m1 m2) m3 := by omega
        have h2_23 : m2 ≤ max m2 m3 := by omega
        have h3_23 : m3 ≤ max m2 m3 := by omega
        have h23_123 : max m2 m3 ≤ max m1 (max m2 m3) := by omega
        have hd1 :
            S.mul (S.decay (max (max m1 m2) m3 - max m1 m2).toNat)
                  (S.decay (max m1 m2 - m1).toNat) =
              S.decay (max m1 (max m2 m3) - m1).toNat := by
          rw [decay_chain S h1_12 h12_123, hmax]
        have hd2L :
            S.mul (S.decay (max (max m1 m2) m3 - max m1 m2).toNat)
                  (S.decay (max m1 m2 - m2).toNat) =
              S.decay (max m1 (max m2 m3) - m2).toNat := by
          rw [decay_chain S h2_12 h12_123, hmax]
        have hd2R :
            S.mul (S.decay (max m1 (max m2 m3) - max m2 m3).toNat)
                  (S.decay (max m2 m3 - m2).toNat) =
              S.decay (max m1 (max m2 m3) - m2).toNat :=
          decay_chain S h2_23 h23_123
        have hd3R :
            S.mul (S.decay (max m1 (max m2 m3) - max m2 m3).toNat)
                  (S.decay (max m2 m3 - m3).toNat) =
              S.decay (max m1 (max m2 m3) - m3).toNat :=
          decay_chain S h3_23 h23_123
        simp only [SoftmaxState.merge]
        congr 1
        · rw [S.left_distrib, S.left_distrib, ← S.mul_assoc, ← S.mul_assoc,
              ← S.mul_assoc, ← S.mul_assoc, hd1, hd2L, hd2R, hd3R, hmax, S.add_assoc]
        · funext j
          rw [S.left_distrib, S.left_distrib, ← S.mul_assoc, ← S.mul_assoc,
              ← S.mul_assoc, ← S.mul_assoc, hd1, hd2L, hd2R, hd3R, hmax, S.add_assoc]

/-- Sequential online softmax evaluation over a list of `(score, value)` pairs. -/
def evalOnlineSoftmax {R : Type} {d : Nat} (S : DecayRing R)
    (xs : List (Int × (Fin d → R))) : SoftmaxState R d :=
  xs.foldl (fun acc kv => SoftmaxState.merge S acc (SoftmaxState.singleton S kv.1 kv.2)) .empty

private theorem foldl_merge_shift {R : Type} {d : Nat} (S : DecayRing R)
    (init : SoftmaxState R d) (xs : List (Int × (Fin d → R))) :
    xs.foldl (fun acc kv => SoftmaxState.merge S acc (SoftmaxState.singleton S kv.1 kv.2)) init =
      SoftmaxState.merge S init (evalOnlineSoftmax S xs) := by
  induction xs generalizing init with
  | nil =>
    simp [evalOnlineSoftmax, onlineSoftmax_merge_empty_right]
  | cons x xs ih =>
    simp only [evalOnlineSoftmax, List.foldl]
    rw [ih, onlineSoftmax_merge_empty_left, ih]
    exact onlineSoftmax_merge_assoc S init (SoftmaxState.singleton S x.1 x.2)
      (evalOnlineSoftmax S xs)

/-- Exact Split-Merge Theorem: evaluating online softmax on `xs ++ ys` equals merging the
    independent block states of `xs` and `ys`. -/
theorem onlineSoftmax_split_exact {R : Type} {d : Nat} (S : DecayRing R)
    (xs ys : List (Int × (Fin d → R))) :
    evalOnlineSoftmax S (xs ++ ys) =
      SoftmaxState.merge S (evalOnlineSoftmax S xs) (evalOnlineSoftmax S ys) := by
  unfold evalOnlineSoftmax
  rw [List.foldl_append]
  exact foldl_merge_shift S _ ys

/-- Arbitrary Tile Partitioning Invariance: partitioning keys/values into ANY list of variable-size
    tiles (FlashAttention `B_c` blocks, Split-K, FlashDecoding), running online softmax on each tile
    independently, and merging tile summaries yields the exact single-pass state of `tiles.flatten`. -/
theorem onlineSoftmax_tile_partition_invariant {R : Type} {d : Nat} (S : DecayRing R)
    (tiles : List (List (Int × (Fin d → R)))) :
    (tiles.map (evalOnlineSoftmax S)).foldl (SoftmaxState.merge S) .empty =
      evalOnlineSoftmax S tiles.flatten := by
  induction tiles with
  | nil => rfl
  | cons t ts ih =>
    simp only [List.map, List.foldl, List.flatten_cons, onlineSoftmax_merge_empty_left]
    rw [onlineSoftmax_split_exact]
    have hshift :
        ∀ (init : SoftmaxState R d) (ss : List (SoftmaxState R d)),
          ss.foldl (SoftmaxState.merge S) init =
            SoftmaxState.merge S init (ss.foldl (SoftmaxState.merge S) .empty) := by
      intro init ss
      induction ss generalizing init with
      | nil => simp [onlineSoftmax_merge_empty_right]
      | cons a rest ihr =>
        simp only [List.foldl, onlineSoftmax_merge_empty_left]
        rw [ihr, ihr a]
        exact onlineSoftmax_merge_assoc S init a _
    rw [hshift, ih]

/-- Two-pass reference global maximum over a token sequence. -/
def globalMax {R : Type} {d : Nat} : List (Int × (Fin d → R)) → Option Int
  | [] => none
  | (s, _) :: xs =>
      match globalMax xs with
      | none => some s
      | some m => some (max s m)

/-- Two-pass reference denominator `∑ decay(M - s_i)` given global max `M`. -/
def twoPassDenom {R : Type} {d : Nat} (S : DecayRing R) (M : Int) :
    List (Int × (Fin d → R)) → R
  | [] => S.zero
  | (s, _) :: xs => S.add (S.decay (M - s).toNat) (twoPassDenom S M xs)

/-- Two-pass reference unnormalized numerator `∑ decay(M - s_i) * v_i` given global max `M`. -/
def twoPassNumer {R : Type} {d : Nat} (S : DecayRing R) (M : Int) :
    List (Int × (Fin d → R)) → Fin d → R
  | [], _ => S.zero
  | (s, v) :: xs, j => S.add (S.mul (S.decay (M - s).toNat) (v j)) (twoPassNumer S M xs j)

private theorem globalMax_ge_mem {R : Type} {d : Nat} (xs : List (Int × (Fin d → R)))
    {M : Int} (hM : globalMax xs = some M) :
    ∀ p, p ∈ xs → p.1 ≤ M := by
  induction xs generalizing M with
  | nil => simp [globalMax] at hM
  | cons x xs ih =>
    intro p hp
    simp only [globalMax] at hM
    cases htail : globalMax xs with
    | none =>
      rw [htail] at hM
      injection hM with hEq
      subst hEq
      cases hp with
      | head => exact Int.le_refl _
      | tail _ hmem =>
        cases xs with
        | nil => cases hmem
        | cons y ys =>
          simp only [globalMax] at htail
          cases hys : globalMax ys <;> rw [hys] at htail <;> cases htail
    | some m =>
      rw [htail] at hM
      injection hM with hEq
      subst hEq
      cases hp with
      | head => omega
      | tail _ hmem =>
        have hle := ih htail p hmem
        omega

private theorem twoPassDenom_rescale {R : Type} {d : Nat} (S : DecayRing R)
    (xs : List (Int × (Fin d → R))) (M M' : Int)
    (hbound : ∀ p, p ∈ xs → p.1 ≤ M) (hle : M ≤ M') :
    S.mul (S.decay (M' - M).toNat) (twoPassDenom S M xs) = twoPassDenom S M' xs := by
  induction xs with
  | nil => simp [twoPassDenom, S.mul_zero]
  | cons x xs ih =>
    simp only [twoPassDenom, S.left_distrib]
    have hx : x.1 ≤ M := hbound x (List.Mem.head _)
    rw [decay_chain S hx hle, ih (fun p hp => hbound p (List.Mem.tail _ hp))]

private theorem twoPassNumer_rescale {R : Type} {d : Nat} (S : DecayRing R)
    (xs : List (Int × (Fin d → R))) (M M' : Int) (j : Fin d)
    (hbound : ∀ p, p ∈ xs → p.1 ≤ M) (hle : M ≤ M') :
    S.mul (S.decay (M' - M).toNat) (twoPassNumer S M xs j) = twoPassNumer S M' xs j := by
  induction xs with
  | nil => simp [twoPassNumer, S.mul_zero]
  | cons x xs ih =>
    simp only [twoPassNumer, S.left_distrib, ← S.mul_assoc]
    have hx : x.1 ≤ M := hbound x (List.Mem.head _)
    rw [decay_chain S hx hle, ih (fun p hp => hbound p (List.Mem.tail _ hp))]

/-- Exact Two-Pass Softmax Equivalence: single-pass online softmax `evalOnlineSoftmax`
    produces the exact same `(M, L, O)` as standard two-pass global-max softmax. -/
theorem onlineSoftmax_matches_global_two_pass {R : Type} {d : Nat} (S : DecayRing R)
    (xs : List (Int × (Fin d → R))) :
    evalOnlineSoftmax S xs =
      match globalMax xs with
      | none => .empty
      | some M => .nonEmpty M (twoPassDenom S M xs) (twoPassNumer S M xs) := by
  induction xs with
  | nil => rfl
  | cons x xs ih =>
    have hstep : evalOnlineSoftmax S (x :: xs) =
        SoftmaxState.merge S (SoftmaxState.singleton S x.1 x.2) (evalOnlineSoftmax S xs) := by
      simpa [evalOnlineSoftmax, onlineSoftmax_merge_empty_left] using
        foldl_merge_shift S (SoftmaxState.singleton S x.1 x.2) xs
    rw [hstep, ih]
    simp only [globalMax]
    cases hgm : globalMax xs with
    | none =>
      cases xs with
      | nil =>
        have hzero : (x.1 - x.1).toNat = 0 := by omega
        simp only [SoftmaxState.singleton, SoftmaxState.merge, twoPassDenom, twoPassNumer,
                   hzero, S.decay_zero, S.add_zero, S.one_mul]
      | cons y ys =>
        simp only [globalMax] at hgm
        cases hys : globalMax ys <;> rw [hys] at hgm <;> cases hgm
    | some M =>
      have hbound := globalMax_ge_mem xs hgm
      have hle : M ≤ max x.1 M := by omega
      simp only [SoftmaxState.singleton, SoftmaxState.merge, twoPassDenom, twoPassNumer]
      congr 1
      · rw [S.mul_one, twoPassDenom_rescale S xs M (max x.1 M) hbound hle]
      · funext j
        rw [twoPassNumer_rescale S xs M (max x.1 M) j hbound hle]

/-- Constant logit-shift invariance: adding `c` to every score shifts `m` by `+c` and leaves
    `l` and `o` bit-for-bit identical. -/
def SoftmaxState.shiftMax {R : Type} {d : Nat} (c : Int) : SoftmaxState R d → SoftmaxState R d
  | .empty => .empty
  | .nonEmpty m l o => .nonEmpty (m + c) l o

theorem onlineSoftmax_score_shift_invariant {R : Type} {d : Nat} (S : DecayRing R)
    (c : Int) (xs : List (Int × (Fin d → R))) :
    evalOnlineSoftmax S (xs.map (fun kv => (kv.1 + c, kv.2))) =
      SoftmaxState.shiftMax c (evalOnlineSoftmax S xs) := by
  have hmerge_shift :
      ∀ (a b : SoftmaxState R d),
        SoftmaxState.merge S (SoftmaxState.shiftMax c a) (SoftmaxState.shiftMax c b) =
          SoftmaxState.shiftMax c (SoftmaxState.merge S a b) := by
    intro a b
    cases a with
    | empty => cases b <;> rfl
    | nonEmpty m1 l1 o1 =>
      cases b with
      | empty => rfl
      | nonEmpty m2 l2 o2 =>
        have hmax : max (m1 + c) (m2 + c) = max m1 m2 + c := by omega
        have hd1 : (max m1 m2 + c - (m1 + c)).toNat = (max m1 m2 - m1).toNat := by omega
        have hd2 : (max m1 m2 + c - (m2 + c)).toNat = (max m1 m2 - m2).toNat := by omega
        simp only [SoftmaxState.shiftMax, SoftmaxState.merge, hmax, hd1, hd2]
  induction xs with
  | nil => rfl
  | cons x xs ih =>
    have hL :
        evalOnlineSoftmax S ((x.1 + c, x.2) :: xs.map (fun kv => (kv.1 + c, kv.2))) =
          SoftmaxState.merge S (SoftmaxState.singleton S (x.1 + c) x.2)
            (evalOnlineSoftmax S (xs.map (fun kv => (kv.1 + c, kv.2)))) := by
      simpa [evalOnlineSoftmax, onlineSoftmax_merge_empty_left] using
        foldl_merge_shift S (SoftmaxState.singleton S (x.1 + c) x.2)
          (xs.map (fun kv => (kv.1 + c, kv.2)))
    have hR :
        evalOnlineSoftmax S (x :: xs) =
          SoftmaxState.merge S (SoftmaxState.singleton S x.1 x.2) (evalOnlineSoftmax S xs) := by
      simpa [evalOnlineSoftmax, onlineSoftmax_merge_empty_left] using
        foldl_merge_shift S (SoftmaxState.singleton S x.1 x.2) xs
    simp only [List.map]
    rw [hL, hR, ih]
    exact hmerge_shift (SoftmaxState.singleton S x.1 x.2) (evalOnlineSoftmax S xs)

-- ============================================================================
-- 2. Linear / SSM Associative Scan Monoid
-- ============================================================================

/-- Affine recurrence operator `h ↦ a * h + b` (Mamba / S4D / Linear Attention / RWKV). -/
structure AffineElem where
  a : Int
  b : Int
  deriving DecidableEq, Repr

def affineId : AffineElem := ⟨1, 0⟩

/-- Composition `(a₂, b₂) ∘ (a₁, b₁) = (a₂ * a₁, a₂ * b₁ + b₂)`. -/
def affineComp (g f : AffineElem) : AffineElem :=
  ⟨g.a * f.a, g.a * f.b + g.b⟩

def affineApply (f : AffineElem) (h : Int) : Int :=
  f.a * h + f.b

theorem affineComp_id_left (f : AffineElem) : affineComp affineId f = f := by
  cases f
  simp [affineComp, affineId]

theorem affineComp_id_right (f : AffineElem) : affineComp f affineId = f := by
  cases f
  simp [affineComp, affineId]

theorem affineComp_assoc (h g f : AffineElem) :
    affineComp (affineComp h g) f = affineComp h (affineComp g f) := by
  cases h; cases g; cases f
  simp only [affineComp]
  congr 1
  · exact Int.mul_assoc _ _ _
  · rw [Int.mul_add, Int.mul_assoc, Int.add_assoc]

theorem affineApply_id (h : Int) : affineApply affineId h = h := by
  simp [affineApply, affineId]

theorem affineApply_comp (g f : AffineElem) (h : Int) :
    affineApply (affineComp g f) h = affineApply g (affineApply f h) := by
  simp only [affineApply, affineComp]
  rw [Int.mul_add, Int.mul_assoc, Int.add_assoc]

/-- Sequential recurrence `h_t = a_t * h_{t-1} + b_t` returning final hidden state. -/
def seqRecurrence (h0 : Int) (xs : List AffineElem) : Int :=
  xs.foldl (fun h op => affineApply op h) h0

/-- Sequential recurrence returning every intermediate hidden state `[h_1, ..., h_T]`. -/
def seqAllStates (h0 : Int) : List AffineElem → List Int
  | [] => []
  | op :: xs =>
      let h1 := affineApply op h0
      h1 :: seqAllStates h1 xs

/-- Monoid fold reducing a list of affine operators in temporal order (first applied first). -/
def reduceAffine (xs : List AffineElem) : AffineElem :=
  xs.foldl (fun acc op => affineComp op acc) affineId

private theorem foldl_affine_shift (init : AffineElem) (xs : List AffineElem) :
    xs.foldl (fun acc op => affineComp op acc) init =
      affineComp (reduceAffine xs) init := by
  induction xs generalizing init with
  | nil => simp [reduceAffine, affineComp_id_left]
  | cons x xs ih =>
    simp only [reduceAffine, List.foldl]
    rw [ih, affineComp_id_right, ih]
    exact (affineComp_assoc (reduceAffine xs) x init).symm

theorem reduceAffine_append (xs ys : List AffineElem) :
    reduceAffine (xs ++ ys) = affineComp (reduceAffine ys) (reduceAffine xs) := by
  unfold reduceAffine
  rw [List.foldl_append]
  exact foldl_affine_shift _ ys

theorem seqRecurrence_eq_reduceAffine (h0 : Int) (xs : List AffineElem) :
    seqRecurrence h0 xs = affineApply (reduceAffine xs) h0 := by
  induction xs generalizing h0 with
  | nil => simp [seqRecurrence, reduceAffine, affineApply_id]
  | cons x xs ih =>
    have hstep : reduceAffine (x :: xs) = affineComp (reduceAffine xs) x := by
      simpa [reduceAffine, affineComp_id_right] using foldl_affine_shift x xs
    change seqRecurrence (affineApply x h0) xs = affineApply (reduceAffine (x :: xs)) h0
    rw [ih, hstep, affineApply_comp]

/-- Arbitrary binary parenthesization tree modeling parallel reduction topologies. -/
inductive ScanTree (α : Type) where
  | leaf (x : α)
  | node (l r : ScanTree α)

def ScanTree.leaves {α : Type} : ScanTree α → List α
  | .leaf x => [x]
  | .node l r => l.leaves ++ r.leaves

def treeReduceAffine : ScanTree AffineElem → AffineElem
  | .leaf x => x
  | .node l r => affineComp (treeReduceAffine r) (treeReduceAffine l)

/-- Any binary parallel reduction tree computes the exact same composite affine operator
    as sequential temporal composition. -/
theorem treeReduceAffine_eq_reduceAffine (t : ScanTree AffineElem) :
    treeReduceAffine t = reduceAffine t.leaves := by
  induction t with
  | leaf x =>
    simp [treeReduceAffine, ScanTree.leaves, reduceAffine, affineComp_id_right]
  | node l r ihl ihr =>
    simp only [treeReduceAffine, ScanTree.leaves]
    rw [reduceAffine_append, ihl, ihr]

/-- Two-level parallel prefix-scan: (1) reduce each chunk independently to a summary operator,
    (2) scan chunk summaries to obtain each chunk's entry state, (3) scan within each chunk. -/
def parChunkPrefixScanAux (h : Int) : List (List AffineElem) → List Int
  | [] => []
  | c :: cs =>
      let localStates := seqAllStates h c
      let nextH := affineApply (reduceAffine c) h
      localStates ++ parChunkPrefixScanAux nextH cs

private theorem seqAllStates_append (h0 : Int) (xs ys : List AffineElem) :
    seqAllStates h0 (xs ++ ys) =
      seqAllStates h0 xs ++ seqAllStates (affineApply (reduceAffine xs) h0) ys := by
  induction xs generalizing h0 with
  | nil => simp [seqAllStates, reduceAffine, affineApply_id]
  | cons x xs ih =>
    have hstep : reduceAffine (x :: xs) = affineComp (reduceAffine xs) x := by
      simpa [reduceAffine, affineComp_id_right] using foldl_affine_shift x xs
    simp only [List.cons_append, seqAllStates]
    rw [ih, hstep, affineApply_comp]

/-- Exact Parallel Prefix-Scan Equivalence: chunked parallel prefix scan over arbitrary chunk
    sizes matches the sequential recurrence at every single timestep `t ∈ [1, T]`. -/
theorem parChunkPrefixScan_eq_seqAllStates (h0 : Int) (chunks : List (List AffineElem)) :
    parChunkPrefixScanAux h0 chunks = seqAllStates h0 chunks.flatten := by
  induction chunks generalizing h0 with
  | nil => rfl
  | cons c cs ih =>
    simp only [parChunkPrefixScanAux, List.flatten_cons]
    rw [seqAllStates_append, ih]

/-- Matrix-vector affine SSM recurrence `h_t = A_t @ h_{t-1} + b_t` of state dimension `d`. -/
def matMul (K : Nat) (A B : Nat → Nat → Int) : Nat → Nat → Int :=
  fun i j => sumInt K (fun k => A i k * B k j)

def matVec (K : Nat) (A : Nat → Nat → Int) (x : Nat → Int) : Nat → Int :=
  fun i => sumInt K (fun k => A i k * x k)

def vecAdd (u v : Nat → Int) : Nat → Int :=
  fun i => u i + v i

structure MatAffine where
  A : Nat → Nat → Int
  b : Nat → Int

def matAffineComp (d : Nat) (g f : MatAffine) : MatAffine :=
  ⟨matMul d g.A f.A, vecAdd (matVec d g.A f.b) g.b⟩

def matAffineApply (d : Nat) (f : MatAffine) (h : Nat → Int) : Nat → Int :=
  vecAdd (matVec d f.A h) f.b

theorem matMul_assoc (K P : Nat) (A B C : Nat → Nat → Int) (i l : Nat) :
    matMul P (matMul K A B) C i l = matMul K A (matMul P B C) i l := by
  unfold matMul
  have hL :
      sumInt P (fun p => sumInt K (fun k => A i k * B k p) * C p l) =
      sumInt P (fun p => sumInt K (fun k => A i k * (B k p * C p l))) := by
    apply sumInt_ext
    intro p _
    rw [sumInt_mul_right]
    apply sumInt_ext
    intro k _
    exact Int.mul_assoc _ _ _
  have hR :
      sumInt K (fun k => A i k * sumInt P (fun p => B k p * C p l)) =
      sumInt K (fun k => sumInt P (fun p => A i k * (B k p * C p l))) := by
    apply sumInt_ext
    intro k _
    exact sumInt_mul_left P (A i k) (fun p => B k p * C p l)
  rw [hL, hR]
  exact sumInt_comm P K (fun p k => A i k * (B k p * C p l))

private theorem matVec_mul_assoc (d : Nat) (A B : Nat → Nat → Int) (x : Nat → Int) (i : Nat) :
    matVec d (matMul d A B) x i = matVec d A (matVec d B x) i := by
  unfold matVec matMul
  have hL :
      sumInt d (fun p => sumInt d (fun k => A i k * B k p) * x p) =
      sumInt d (fun p => sumInt d (fun k => A i k * (B k p * x p))) := by
    apply sumInt_ext
    intro p _
    rw [sumInt_mul_right]
    apply sumInt_ext
    intro k _
    exact Int.mul_assoc _ _ _
  have hR :
      sumInt d (fun k => A i k * sumInt d (fun p => B k p * x p)) =
      sumInt d (fun k => sumInt d (fun p => A i k * (B k p * x p))) := by
    apply sumInt_ext
    intro k _
    exact sumInt_mul_left d (A i k) (fun p => B k p * x p)
  rw [hL, hR]
  exact sumInt_comm d d (fun p k => A i k * (B k p * x p))

private theorem matVec_add (d : Nat) (A : Nat → Nat → Int) (u v : Nat → Int) (i : Nat) :
    matVec d A (vecAdd u v) i = matVec d A u i + matVec d A v i := by
  unfold matVec vecAdd
  rw [← sumInt_add]
  apply sumInt_ext
  intro k _
  exact Int.mul_add _ _ _

/-- Matrix-vector SSM composition homomorphism: `(g ∘ f)(h) = g(f(h))` pointwise. -/
theorem matAffineApply_comp (d : Nat) (g f : MatAffine) (h : Nat → Int) (i : Nat) :
    matAffineApply d (matAffineComp d g f) h i =
      matAffineApply d g (matAffineApply d f h) i := by
  change matVec d (matMul d g.A f.A) h i + (matVec d g.A f.b i + g.b i) =
    matVec d g.A (vecAdd (matVec d f.A h) f.b) i + g.b i
  rw [matVec_mul_assoc, matVec_add]
  omega

/-- Matrix-vector SSM monoid associativity: `((h ∘ g) ∘ f) = (h ∘ (g ∘ f))` pointwise. -/
theorem matAffineComp_assoc (d : Nat) (h g f : MatAffine) (i j : Nat) :
    (matAffineComp d (matAffineComp d h g) f).A i j =
      (matAffineComp d h (matAffineComp d g f)).A i j ∧
    (matAffineComp d (matAffineComp d h g) f).b i =
      (matAffineComp d h (matAffineComp d g f)).b i := by
  constructor
  · exact matMul_assoc d d h.A g.A f.A i j
  · change matVec d (matMul d h.A g.A) f.b i + (matVec d h.A g.b i + h.b i) =
      matVec d h.A (vecAdd (matVec d g.A f.b) g.b) i + h.b i
    rw [matVec_mul_assoc, matVec_add]
    omega

-- ============================================================================
-- 3. Symbolic Adjoint Identities (MatMul, Residual, GQA, RMSNorm, Softmax/Flash)
-- ============================================================================

def vecDot (n : Nat) (u v : Nat → Int) : Int :=
  sumInt n (fun i => u i * v i)

def matFrob (m n : Nat) (X Y : Nat → Nat → Int) : Int :=
  sumInt m (fun i => sumInt n (fun j => X i j * Y i j))

def matTranspose (A : Nat → Nat → Int) : Nat → Nat → Int :=
  fun i j => A j i

theorem matTranspose_involutive (A : Nat → Nat → Int) (i j : Nat) :
    matTranspose (matTranspose A) i j = A i j := rfl

theorem matmul_transpose (K : Nat) (A B : Nat → Nat → Int) (i j : Nat) :
    matTranspose (matMul K A B) i j = matMul K (matTranspose B) (matTranspose A) i j := by
  unfold matTranspose matMul
  apply sumInt_ext
  intro k _
  exact Int.mul_comm _ _

/-- Exact VJP / Adjoint of MatMul w.r.t. left operand `A`: `⟨dY, A @ B⟩_F = ⟨dY @ B^T, A⟩_F`. -/
theorem matmul_adjoint_left (m n k : Nat) (dY A B : Nat → Nat → Int) :
    matFrob m n dY (matMul k A B) = matFrob m k (matMul n dY (matTranspose B)) A := by
  unfold matFrob matMul matTranspose
  apply sumInt_ext
  intro i _
  have hL :
      sumInt n (fun j => dY i j * sumInt k (fun r => A i r * B r j)) =
      sumInt n (fun j => sumInt k (fun r => dY i j * B r j * A i r)) := by
    apply sumInt_ext
    intro j _
    rw [sumInt_mul_left]
    apply sumInt_ext
    intro r _
    calc
      dY i j * (A i r * B r j) = dY i j * (B r j * A i r) := by rw [Int.mul_comm (A i r) (B r j)]
      _ = dY i j * B r j * A i r := (Int.mul_assoc _ _ _).symm
  have hR :
      sumInt k (fun r => sumInt n (fun j => dY i j * B r j) * A i r) =
      sumInt k (fun r => sumInt n (fun j => dY i j * B r j * A i r)) := by
    apply sumInt_ext
    intro r _
    exact sumInt_mul_right n (fun j => dY i j * B r j) (A i r)
  rw [hL, hR]
  exact sumInt_comm n k (fun j r => dY i j * B r j * A i r)

/-- Exact VJP / Adjoint of MatMul w.r.t. right operand `B`: `⟨dY, A @ B⟩_F = ⟨A^T @ dY, B⟩_F`. -/
theorem matmul_adjoint_right (m n k : Nat) (dY A B : Nat → Nat → Int) :
    matFrob m n dY (matMul k A B) = matFrob k n (matMul m (matTranspose A) dY) B := by
  unfold matFrob matMul matTranspose
  have hL :
      sumInt m (fun i => sumInt n (fun j => dY i j * sumInt k (fun r => A i r * B r j))) =
      sumInt m (fun i => sumInt k (fun r => sumInt n (fun j => A i r * dY i j * B r j))) := by
    apply sumInt_ext
    intro i _
    have hinner :
        sumInt n (fun j => dY i j * sumInt k (fun r => A i r * B r j)) =
        sumInt n (fun j => sumInt k (fun r => A i r * dY i j * B r j)) := by
      apply sumInt_ext
      intro j _
      rw [sumInt_mul_left]
      apply sumInt_ext
      intro r _
      calc
        dY i j * (A i r * B r j) = (dY i j * A i r) * B r j := (Int.mul_assoc _ _ _).symm
        _ = A i r * dY i j * B r j := by rw [Int.mul_comm (dY i j) (A i r)]
    rw [hinner]
    exact sumInt_comm n k (fun j r => A i r * dY i j * B r j)
  have hR :
      sumInt k (fun r => sumInt n (fun j => sumInt m (fun i => A i r * dY i j) * B r j)) =
      sumInt k (fun r => sumInt m (fun i => sumInt n (fun j => A i r * dY i j * B r j))) := by
    apply sumInt_ext
    intro r _
    have hinner :
        sumInt n (fun j => sumInt m (fun i => A i r * dY i j) * B r j) =
        sumInt n (fun j => sumInt m (fun i => A i r * dY i j * B r j)) := by
      apply sumInt_ext
      intro j _
      exact sumInt_mul_right m (fun i => A i r * dY i j) (B r j)
    rw [hinner]
    exact sumInt_comm n m (fun j i => A i r * dY i j * B r j)
  rw [hL, hR]
  exact sumInt_comm m k (fun i r => sumInt n (fun j => A i r * dY i j * B r j))

/-- General chain-rule adjoint composition: `(J2 ∘ J1)* = J1* ∘ J2*`. -/
theorem chain_rule_adjoint (n1 n2 n3 : Nat)
    (J1 J1_adj J2 J2_adj : (Nat → Int) → (Nat → Int))
    (h1 : ∀ u v, vecDot n2 u (J1 v) = vecDot n1 (J1_adj u) v)
    (h2 : ∀ w u, vecDot n3 w (J2 u) = vecDot n2 (J2_adj w) u)
    (w v : Nat → Int) :
    vecDot n3 w (J2 (J1 v)) = vecDot n1 (J1_adj (J2_adj w)) v := by
  rw [h2 w (J1 v), h1 (J2_adj w) v]

/-- Residual block `y = x + M x` exact VJP identity: `⟨dy, dx + M dx⟩ = ⟨dy + M^T dy, dx⟩`. -/
theorem residual_affine_vjp_exact (n : Nat) (M : Nat → Nat → Int) (dy dx : Nat → Int) :
    vecDot n dy (vecAdd dx (matVec n M dx)) =
      vecDot n (vecAdd dy (matVec n (matTranspose M) dy)) dx := by
  unfold vecDot vecAdd matVec matTranspose
  have hL :
      sumInt n (fun i => dy i * (dx i + sumInt n (fun j => M i j * dx j))) =
      sumInt n (fun i => dy i * dx i) +
        sumInt n (fun i => sumInt n (fun j => dy i * M i j * dx j)) := by
    rw [← sumInt_add]
    apply sumInt_ext
    intro i _
    rw [Int.mul_add, sumInt_mul_left]
    congr 1
    apply sumInt_ext
    intro j _
    exact (Int.mul_assoc _ _ _).symm
  have hR :
      sumInt n (fun j => (dy j + sumInt n (fun i => M i j * dy i)) * dx j) =
      sumInt n (fun j => dy j * dx j) +
        sumInt n (fun j => sumInt n (fun i => dy i * M i j * dx j)) := by
    rw [← sumInt_add]
    apply sumInt_ext
    intro j _
    rw [Int.add_mul, sumInt_mul_right]
    congr 1
    apply sumInt_ext
    intro i _
    rw [Int.mul_comm (M i j) (dy i)]
  rw [hL, hR, sumInt_comm n n (fun i j => dy i * M i j * dx j)]

/-- Elementwise affine `y_i = γ_i * x_i + β_i` exact tangent/VJP identity across `(dx, dγ, dβ)`. -/
theorem elementwise_affine_vjp_exact (n : Nat) (g x γ dx dγ dβ : Nat → Int) :
    vecDot n g (fun i => γ i * dx i + dγ i * x i + dβ i) =
      vecDot n (fun i => g i * γ i) dx +
      vecDot n (fun i => g i * x i) dγ +
      vecDot n g dβ := by
  unfold vecDot
  rw [← sumInt_add, ← sumInt_add]
  apply sumInt_ext
  intro i _
  rw [Int.mul_add, Int.mul_add, Int.mul_assoc (g i) (γ i) (dx i)]
  have hmid : g i * (dγ i * x i) = g i * x i * dγ i := by
    rw [Int.mul_comm (dγ i) (x i), Int.mul_assoc]
  rw [hmid]

/-! ### GQA Group-Shared KV Reduction vs Explicit `repeat_interleave` -/

/-- Explicit `repeat_interleave` expanding `H_kv` heads by group ratio `G` to `H_kv * G` heads. -/
def repeatInterleaveKV (G : Nat) (K : Nat → Nat → Int) : Nat → Nat → Int :=
  fun h j => K (h / G) j

/-- GQA Forward Equivalence: scoring query head `h` against explicitly repeated `repeat_interleave(K, G)`
    equals directly indexing group-shared `K[h / G]` with zero intermediate materialization. -/
theorem gqa_forward_equiv (G D : Nat) (Q K : Nat → Nat → Int) (h : Nat) :
    sumInt D (fun d => Q h d * repeatInterleaveKV G K h d) =
      sumInt D (fun d => Q h d * K (h / G) d) := rfl

/-- GQA Backward Adjoint Equivalence: the exact adjoint (VJP) of `repeat_interleave(K, G)` is
    in-place group-sum reduction `dK[kv, j] = ∑_{r < G} dK_q[kv * G + r, j]`. -/
theorem gqa_vjp_group_sum_equiv (Hkv G N : Nat) (hG : 0 < G)
    (dK_q dK_in : Nat → Nat → Int) :
    matFrob (Hkv * G) N dK_q (repeatInterleaveKV G dK_in) =
      matFrob Hkv N (fun kv j => sumInt G (fun r => dK_q (kv * G + r) j)) dK_in := by
  unfold matFrob repeatInterleaveKV
  rw [sumInt_mul_split Hkv G]
  apply sumInt_ext
  intro kv _
  rw [sumInt_comm G N]
  apply sumInt_ext
  intro j _
  rw [sumInt_mul_right]
  apply sumInt_ext
  intro r hr
  have hdiv : (kv * G + r) / G = kv := by
    rw [Nat.mul_comm kv G, Nat.mul_add_div hG, Nat.div_eq_of_lt hr, Nat.add_zero]
  rw [hdiv]

/-- Exact HBM traffic model comparing explicit `repeat_interleave(K/V, G)` vs fused GQA:
    explicit expansion writes `2 * Hkv * G * S * D * b` extra HBM bytes and reads `G`-times more KV,
    whereas fused GQA incurs zero expansion writes and strictly less total HBM traffic for `G > 1`. -/
def kvBytesFusedGQA (Hkv S D elemBytes : Nat) : Nat :=
  2 * Hkv * S * D * elemBytes

def kvBytesRepeatInterleave (Hkv G S D elemBytes : Nat) : Nat :=
  -- Read compact K,V + write expanded K_rep,V_rep + read expanded K_rep,V_rep inside SDPA
  2 * Hkv * S * D * elemBytes + 2 * (2 * Hkv * G * S * D * elemBytes)

theorem gqa_hbm_traffic_strict_reduction (Hkv G S D elemBytes : Nat)
    (hH : 0 < Hkv) (hG : 1 < G) (hS : 0 < S) (hD : 0 < D) (hb : 0 < elemBytes) :
    kvBytesRepeatInterleave Hkv G S D elemBytes =
      (1 + 2 * G) * kvBytesFusedGQA Hkv S D elemBytes ∧
    kvBytesFusedGQA Hkv S D elemBytes < kvBytesRepeatInterleave Hkv G S D elemBytes := by
  have hbase_pos : 0 < kvBytesFusedGQA Hkv S D elemBytes := by
    unfold kvBytesFusedGQA
    exact Nat.mul_pos (Nat.mul_pos (Nat.mul_pos (Nat.mul_pos (by omega) hH) hS) hD) hb
  have hmul :
      2 * (2 * Hkv * G * S * D * elemBytes) =
        2 * G * (2 * Hkv * S * D * elemBytes) := by
    ac_rfl
  have heq :
      kvBytesRepeatInterleave Hkv G S D elemBytes =
        (1 + 2 * G) * kvBytesFusedGQA Hkv S D elemBytes := by
    unfold kvBytesRepeatInterleave kvBytesFusedGQA
    rw [hmul, Nat.add_mul, Nat.one_mul]
  refine ⟨heq, ?_⟩
  rw [heq]
  have hfactor : 1 < 1 + 2 * G := by omega
  calc
    kvBytesFusedGQA Hkv S D elemBytes
      = 1 * kvBytesFusedGQA Hkv S D elemBytes := (Nat.one_mul _).symm
    _ < (1 + 2 * G) * kvBytesFusedGQA Hkv S D elemBytes :=
        Nat.mul_lt_mul_of_pos_right hfactor hbase_pos

/-! ### RMSNorm & Softmax / LogSumExp / FlashAttention Backward VJP Invariants -/

/-- Integer-scaled RMSNorm tangent projection `P_u(v)_i = s * v_i - u_i * ⟨u, v⟩`
    (where `s = ⟨u, u⟩ = n` for normalized `u = x * inv_rms(x)`). -/
def rmsProj (n : Nat) (s : Int) (u v : Nat → Int) : Nat → Int :=
  fun i => s * v i - u i * vecDot n u v

/-- Self-adjointness of the RMSNorm projection Jacobian: `⟨g, P_u(v)⟩ = ⟨P_u(g), v⟩`. -/
theorem rmsnorm_proj_self_adjoint (n : Nat) (s : Int) (u g v : Nat → Int) :
    vecDot n g (rmsProj n s u v) = vecDot n (rmsProj n s u g) v := by
  unfold rmsProj
  unfold vecDot
  have hL :
      sumInt n (fun i => g i * (s * v i - u i * sumInt n (fun j => u j * v j))) =
      s * sumInt n (fun i => g i * v i) -
        sumInt n (fun i => g i * u i) * sumInt n (fun j => u j * v j) := by
    rw [sumInt_mul_left, sumInt_mul_right, ← sumInt_sub]
    apply sumInt_ext
    intro i _
    rw [Int.mul_sub, Int.mul_left_comm (g i) s (v i), Int.mul_assoc]
  have hR :
      sumInt n (fun i => (s * g i - u i * sumInt n (fun j => u j * g j)) * v i) =
      s * sumInt n (fun i => g i * v i) -
        sumInt n (fun i => g i * u i) * sumInt n (fun j => u j * v j) := by
    have hgu : sumInt n (fun j => u j * g j) = sumInt n (fun j => g j * u j) := by
      apply sumInt_ext
      intro j _
      exact Int.mul_comm _ _
    rw [hgu, sumInt_mul_left, sumInt_mul_left, ← sumInt_sub]
    apply sumInt_ext
    intro i _
    rw [Int.sub_mul, Int.mul_assoc s (g i) (v i)]
    congr 1
    rw [Int.mul_comm (u i) (sumInt n (fun j => g j * u j)), Int.mul_assoc]
  rw [hL, hR]

/-- Scale-invariance nullspace of RMSNorm: when `⟨u, u⟩ = s`, `P_u(u) = 0` (`J_rms(x) = 0`). -/
theorem rmsnorm_proj_scale_nullspace (n : Nat) (s : Int) (u : Nat → Int)
    (hnorm : vecDot n u u = s) (i : Nat) :
    rmsProj n s u u i = 0 := by
  unfold rmsProj
  rw [hnorm, Int.mul_comm s (u i), Int.sub_self]

/-- Idempotence of RMSNorm orthogonal projection: when `⟨u, u⟩ = s`, `P_u(P_u(v)) = s * P_u(v)`. -/
theorem rmsnorm_proj_idempotent (n : Nat) (s : Int) (u v : Nat → Int)
    (hnorm : vecDot n u u = s) (i : Nat) :
    rmsProj n s u (rmsProj n s u v) i = s * rmsProj n s u v i := by
  have horth : vecDot n u (rmsProj n s u v) = 0 := by
    rw [rmsnorm_proj_self_adjoint]
    unfold vecDot
    calc
      sumInt n (fun j => rmsProj n s u u j * v j)
        = sumInt n (fun _ => 0) := by
            apply sumInt_ext
            intro j _
            rw [rmsnorm_proj_scale_nullspace n s u hnorm j, Int.zero_mul]
      _ = 0 := sumInt_zero n
  unfold rmsProj at horth ⊢
  rw [horth, Int.mul_zero, Int.sub_zero]

/-- Fused RMSNorm backward VJP with learnable gain `γ` and scalar `r`:
    `⟨dy, γ ⊙ (r * P_u(dx))⟩ = ⟨r * P_u(dy ⊙ γ), dx⟩`. -/
theorem rmsnorm_vjp_with_gain_exact (n : Nat) (s r : Int) (u γ dy dx : Nat → Int) :
    vecDot n dy (fun i => γ i * (r * rmsProj n s u dx i)) =
      vecDot n (fun i => r * rmsProj n s u (fun j => dy j * γ j) i) dx := by
  have h1 :
      vecDot n dy (fun i => γ i * (r * rmsProj n s u dx i)) =
        r * vecDot n (fun i => dy i * γ i) (rmsProj n s u dx) := by
    unfold vecDot
    rw [sumInt_mul_left]
    apply sumInt_ext
    intro i _
    calc
      dy i * (γ i * (r * rmsProj n s u dx i))
        = dy i * (r * (γ i * rmsProj n s u dx i)) := by rw [Int.mul_left_comm (γ i) r]
      _ = r * (dy i * (γ i * rmsProj n s u dx i)) := by rw [Int.mul_left_comm (dy i) r]
      _ = r * (dy i * γ i * rmsProj n s u dx i) := by rw [Int.mul_assoc (dy i) (γ i)]
  have h2 :
      vecDot n (fun i => r * rmsProj n s u (fun j => dy j * γ j) i) dx =
        r * vecDot n (rmsProj n s u (fun j => dy j * γ j)) dx := by
    unfold vecDot
    rw [sumInt_mul_left]
    apply sumInt_ext
    intro i _
    exact Int.mul_assoc r _ _
  rw [h1, h2, rmsnorm_proj_self_adjoint]

/-- Integer-scaled Softmax Jacobian `J_sm(w, ds)_j = w_j * (Z * ds_j - ⟨w, ds⟩)` where `Z = ∑ w_k`. -/
def softmaxJac (n : Nat) (w ds : Nat → Int) : Nat → Int :=
  let Z := sumInt n w
  fun j => w j * (Z * ds j - vecDot n w ds)

/-- Self-adjointness of the Softmax Jacobian: `⟨g, J_sm(ds)⟩ = ⟨J_sm(g), ds⟩`. -/
theorem softmax_jac_self_adjoint (n : Nat) (w g ds : Nat → Int) :
    vecDot n g (softmaxJac n w ds) = vecDot n (softmaxJac n w g) ds := by
  unfold softmaxJac
  unfold vecDot
  have hL :
      sumInt n (fun j => g j * (w j * (sumInt n w * ds j - sumInt n (fun k => w k * ds k)))) =
      sumInt n w * sumInt n (fun j => g j * w j * ds j) -
        sumInt n (fun j => g j * w j) * sumInt n (fun k => w k * ds k) := by
    rw [sumInt_mul_left, sumInt_mul_right, ← sumInt_sub]
    apply sumInt_ext
    intro j _
    rw [Int.mul_sub, Int.mul_sub]
    congr 1
    · calc
        g j * (w j * (sumInt n w * ds j))
          = g j * (sumInt n w * (w j * ds j)) := by rw [Int.mul_left_comm (w j) (sumInt n w)]
        _ = sumInt n w * (g j * (w j * ds j)) := by rw [Int.mul_left_comm (g j) (sumInt n w)]
        _ = sumInt n w * (g j * w j * ds j) := by rw [Int.mul_assoc (g j) (w j)]
    · exact (Int.mul_assoc (g j) (w j) _).symm
  have hR :
      sumInt n (fun j => w j * (sumInt n w * g j - sumInt n (fun k => w k * g k)) * ds j) =
      sumInt n w * sumInt n (fun j => g j * w j * ds j) -
        sumInt n (fun j => g j * w j) * sumInt n (fun k => w k * ds k) := by
    have hgw : sumInt n (fun k => w k * g k) = sumInt n (fun k => g k * w k) := by
      apply sumInt_ext
      intro k _
      exact Int.mul_comm _ _
    rw [hgw, sumInt_mul_left, sumInt_mul_left, ← sumInt_sub]
    apply sumInt_ext
    intro j _
    rw [Int.mul_sub, Int.sub_mul]
    congr 1
    · calc
        w j * (sumInt n w * g j) * ds j
          = sumInt n w * (w j * g j) * ds j := by rw [Int.mul_left_comm (w j) (sumInt n w)]
        _ = sumInt n w * (g j * w j) * ds j := by rw [Int.mul_comm (w j) (g j)]
        _ = sumInt n w * (g j * w j * ds j) := Int.mul_assoc _ _ _
    · calc
        w j * sumInt n (fun k => g k * w k) * ds j
          = sumInt n (fun k => g k * w k) * w j * ds j := by
              rw [Int.mul_comm (w j) (sumInt n (fun k => g k * w k))]
        _ = sumInt n (fun k => g k * w k) * (w j * ds j) := Int.mul_assoc _ _ _
  rw [hL, hR]

/-- Logit-shift nullspace of Softmax: shifting all logits by a constant `c` produces `J_sm(c) = 0`. -/
theorem softmax_jac_shift_nullspace (n : Nat) (w : Nat → Int) (c : Int) (j : Nat) :
    softmaxJac n w (fun _ => c) j = 0 := by
  unfold softmaxJac vecDot
  rw [← sumInt_mul_right, Int.sub_self, Int.mul_zero]

/-- FlashAttention Backward `D_i` Identity: for `O_d = ∑_j w_j * V_{j,d}` and `dP_j = ∑_d dO_d * V_{j,d}`,
    the contraction `∑_j w_j * dP_j` equals `D = ∑_d dO_d * O_d`, eliminating `P`/`dP` HBM materialization. -/
theorem flash_attn_bwd_D_identity (N D : Nat) (w dO : Nat → Int) (V : Nat → Nat → Int) :
    vecDot N w (fun j => sumInt D (fun d => dO d * V j d)) =
      vecDot D dO (fun d => sumInt N (fun j => w j * V j d)) := by
  unfold vecDot
  have hL :
      sumInt N (fun j => w j * sumInt D (fun d => dO d * V j d)) =
      sumInt N (fun j => sumInt D (fun d => dO d * (w j * V j d))) := by
    apply sumInt_ext
    intro j _
    rw [sumInt_mul_left]
    apply sumInt_ext
    intro d _
    exact Int.mul_left_comm (w j) (dO d) (V j d)
  have hR :
      sumInt D (fun d => dO d * sumInt N (fun j => w j * V j d)) =
      sumInt D (fun d => sumInt N (fun j => dO d * (w j * V j d))) := by
    apply sumInt_ext
    intro d _
    exact sumInt_mul_left N (dO d) (fun j => w j * V j d)
  rw [hL, hR]
  exact sumInt_comm N D (fun j d => dO d * (w j * V j d))

/-- FlashAttention Backward `dS` Recompute Identity: computing `dS_j = w_j * (Z * dP_j - D)` from
    `D = ⟨dO, O⟩` is bit-for-bit identical to the exact Softmax VJP `softmaxJac N w dP j`. -/
theorem flash_attn_bwd_dS_matches_softmax_vjp (N D : Nat) (w dO : Nat → Int) (V : Nat → Nat → Int)
    (j : Nat) :
    let dP := fun k => sumInt D (fun d => dO d * V k d)
    let O  := fun d => sumInt N (fun k => w k * V k d)
    let D_scalar := vecDot D dO O
    w j * (sumInt N w * dP j - D_scalar) = softmaxJac N w dP j := by
  dsimp only [softmaxJac]
  rw [flash_attn_bwd_D_identity N D w dO V]

-- ============================================================================
-- 4. Bijective Tiling, CuTe-Style Layout Coverage, & XOR Swizzle
-- ============================================================================

/-! ### 4A. 1D Tiled Partitioning: Bijectivity, OOB Safety Iff, & Exact Multiplicity-1 Coverage -/

def tile1DIdx (B t l : Nat) : Nat := t * B + l

theorem tile1D_injective (B t1 l1 t2 l2 : Nat) (hl1 : l1 < B) (hl2 : l2 < B)
    (heq : tile1DIdx B t1 l1 = tile1DIdx B t2 l2) :
    t1 = t2 ∧ l1 = l2 := by
  unfold tile1DIdx at heq
  have hB : 0 < B := by omega
  have hdiv : (t1 * B + l1) / B = (t2 * B + l2) / B := congrArg (· / B) heq
  have hmod : (t1 * B + l1) % B = (t2 * B + l2) % B := congrArg (· % B) heq
  rw [Nat.mul_comm t1 B, Nat.mul_comm t2 B] at hdiv hmod
  rw [Nat.mul_add_div hB, Nat.mul_add_div hB,
      Nat.div_eq_of_lt hl1, Nat.div_eq_of_lt hl2, Nat.add_zero, Nat.add_zero] at hdiv
  rw [Nat.mul_add_mod, Nat.mul_add_mod,
      Nat.mod_eq_of_lt hl1, Nat.mod_eq_of_lt hl2] at hmod
  exact ⟨hdiv, hmod⟩

/-- Exact bijection `(Fin G × Fin B) ≃ Fin (G * B)` via `(t, l) ↦ t * B + l`. -/
theorem tile1D_bijective_exact (G B : Nat) (hB : 0 < B) :
    (∀ (t1 t2 : Fin G) (l1 l2 : Fin B),
      tile1DIdx B t1.val l1.val = tile1DIdx B t2.val l2.val → t1 = t2 ∧ l1 = l2) ∧
    (∀ x : Fin (G * B), ∃ (t : Fin G) (l : Fin B), tile1DIdx B t.val l.val = x.val) := by
  constructor
  · intro t1 t2 l1 l2 heq
    have ⟨ht, hl⟩ := tile1D_injective B t1.val l1.val t2.val l2.val l1.isLt l2.isLt heq
    exact ⟨Fin.ext ht, Fin.ext hl⟩
  · intro x
    have ht_lt : x.val / B < G := by
      have h1 : x.val < B * G := Nat.lt_of_lt_of_eq x.isLt (Nat.mul_comm G B)
      exact Nat.div_lt_of_lt_mul h1
    have hl_lt : x.val % B < B := Nat.mod_lt x.val hB
    refine ⟨⟨x.val / B, ht_lt⟩, ⟨x.val % B, hl_lt⟩, ?_⟩
    unfold tile1DIdx
    have hdm := Nat.div_add_mod x.val B
    rw [Nat.mul_comm (x.val / B) B]
    exact hdm

/-- Exact OOB safety iff for unguarded 1D tiled kernels: every `(t, l)` stays in `[0, N)` iff `G * B ≤ N`. -/
theorem tile1D_unguarded_inbounds_iff (G B N : Nat) (hG : 0 < G) (hB : 0 < B) :
    (∀ t < G, ∀ l < B, tile1DIdx B t l < N) ↔ G * B ≤ N := by
  constructor
  · intro h
    have hlast := h (G - 1) (by omega) (B - 1) (by omega)
    unfold tile1DIdx at hlast
    have hprod : (G - 1) * B + (B - 1) + 1 = G * B := by
      have h1 : (G - 1) * B + B = G * B := by
        rw [← Nat.succ_mul]
        congr 1
        omega
      omega
    omega
  · intro hle t ht l hl
    unfold tile1DIdx
    have h1 : (t + 1) * B ≤ G * B := Nat.mul_le_mul_right B (by omega)
    rw [Nat.succ_mul] at h1
    omega

/-- Multiplicity count of active predicated lanes hitting global index `x < N`. -/
def hitCount1D (G B N x : Nat) : Nat :=
  sumNat G (fun t =>
    sumNat B (fun l =>
      if tile1DIdx B t l < N ∧ tile1DIdx B t l = x then 1 else 0))

theorem tile1D_predicated_hitCount (G B N x : Nat) (hB : 0 < B) (hx : x < N) :
    hitCount1D G B N x = if x < G * B then 1 else 0 := by
  unfold hitCount1D
  have hinner : ∀ t,
      sumNat B (fun l => if tile1DIdx B t l < N ∧ tile1DIdx B t l = x then 1 else 0) =
        if t = x / B then 1 else 0 := by
    intro t
    by_cases ht : t = x / B
    · subst ht
      have hmod : x % B < B := Nat.mod_lt x hB
      have hsum :
          sumNat B (fun l => if tile1DIdx B (x / B) l < N ∧ tile1DIdx B (x / B) l = x then 1 else 0) =
          sumNat B (fun l => if l = x % B then 1 else 0) := by
        apply sumNat_ext
        intro l hl
        have hiff : (tile1DIdx B (x / B) l < N ∧ tile1DIdx B (x / B) l = x) ↔ l = x % B := by
          constructor
          · intro ⟨_, heq⟩
            have heq2 : tile1DIdx B (x / B) l = tile1DIdx B (x / B) (x % B) := by
              rw [heq]
              unfold tile1DIdx
              rw [Nat.mul_comm (x / B) B]
              exact (Nat.div_add_mod x B).symm
            exact (tile1D_injective B (x / B) l (x / B) (x % B) hl hmod heq2).2
          · intro hle
            subst hle
            have hrec : tile1DIdx B (x / B) (x % B) = x := by
              unfold tile1DIdx
              rw [Nat.mul_comm (x / B) B]
              exact Nat.div_add_mod x B
            exact ⟨by rw [hrec]; exact hx, hrec⟩
        split <;> split
        · rfl
        · exfalso; rename_i h1 h2; exact h2 (hiff.mp h1)
        · exfalso; rename_i h1 h2; exact h1 (hiff.mpr h2)
        · rfl
      rw [hsum, sumNat_hit]
      simp [hmod]
    · have hsum :
          sumNat B (fun l => if tile1DIdx B t l < N ∧ tile1DIdx B t l = x then 1 else 0) =
          sumNat B (fun _ => 0) := by
        apply sumNat_ext
        intro l hl
        have hne : tile1DIdx B t l ≠ x := by
          intro heq
          have heq2 : tile1DIdx B t l = tile1DIdx B (x / B) (x % B) := by
            rw [heq]
            unfold tile1DIdx
            rw [Nat.mul_comm (x / B) B]
            exact (Nat.div_add_mod x B).symm
          exact ht (tile1D_injective B t l (x / B) (x % B) hl (Nat.mod_lt x hB) heq2).1
        simp [hne]
      rw [hsum, sumNat_zero]
      simp [ht]
  rw [sumNat_ext G (fun t _ => hinner t), sumNat_hit]
  have hlt_iff : x / B < G ↔ x < G * B := Nat.div_lt_iff_lt_mul hB
  by_cases h : x < G * B
  · simp [h, hlt_iff.mpr h]
  · simp [h, mt hlt_iff.mp h]

/-- Exact Multiplicity-1 Coverage Theorem (1D): every output element `x < N` is written by
    EXACTLY ONE active lane (`hitCount1D = 1`) iff `N ≤ G * B`. -/
theorem tile1D_coverage_iff (G B N : Nat) (hB : 0 < B) :
    (∀ x < N, hitCount1D G B N x = 1) ↔ N ≤ G * B := by
  constructor
  · intro h
    by_cases hN : N = 0
    · omega
    · have hlast := h (N - 1) (by omega)
      rw [tile1D_predicated_hitCount G B N (N - 1) hB (by omega)] at hlast
      by_cases hlt : N - 1 < G * B
      · omega
      · simp [hlt] at hlast
  · intro hle x hx
    rw [tile1D_predicated_hitCount G B N x hB hx]
    have hlt : x < G * B := by omega
    simp [hlt]

/-! ### 4B. 2D Tiled Grid Partitioning & Row-Major Linearization -/

def linear2D (N y x : Nat) : Nat := y * N + x

theorem tile2D_linear_bijective (M N : Nat) (hN : 0 < N) :
    (∀ (y1 y2 : Fin M) (x1 x2 : Fin N),
      linear2D N y1.val x1.val = linear2D N y2.val x2.val → y1 = y2 ∧ x1 = x2) ∧
    (∀ idx : Fin (M * N), ∃ (y : Fin M) (x : Fin N), linear2D N y.val x.val = idx.val) :=
  tile1D_bijective_exact M N hN

/-- 2D Tiled Grid Injectivity: distinct `(ty, tx, ly, lx)` within tile extents map to distinct
    linearized output indices `linear2D N (ty * BM + ly) (tx * BN + lx)` whenever in-bounds. -/
theorem tile2D_grid_injective (BM BN N ty1 tx1 ly1 lx1 ty2 tx2 ly2 lx2 : Nat)
    (hly1 : ly1 < BM) (hlx1 : lx1 < BN) (hly2 : ly2 < BM) (hlx2 : lx2 < BN)
    (hx1 : tile1DIdx BN tx1 lx1 < N) (hx2 : tile1DIdx BN tx2 lx2 < N)
    (heq : linear2D N (tile1DIdx BM ty1 ly1) (tile1DIdx BN tx1 lx1) =
           linear2D N (tile1DIdx BM ty2 ly2) (tile1DIdx BN tx2 lx2)) :
    ty1 = ty2 ∧ tx1 = tx2 ∧ ly1 = ly2 ∧ lx1 = lx2 := by
  have ⟨hy, hx⟩ := tile1D_injective N (tile1DIdx BM ty1 ly1) (tile1DIdx BN tx1 lx1)
    (tile1DIdx BM ty2 ly2) (tile1DIdx BN tx2 lx2) hx1 hx2 heq
  have ⟨hty, hly⟩ := tile1D_injective BM ty1 ly1 ty2 ly2 hly1 hly2 hy
  have ⟨htx, hlx⟩ := tile1D_injective BN tx1 lx1 tx2 lx2 hlx1 hlx2 hx
  exact ⟨hty, htx, hly, hlx⟩

/-- 2D predicated active hit count at output coordinate `(y, x)`. -/
def hitCount2D (Gy Gx BM BN M N y x : Nat) : Nat :=
  sumNat Gy (fun ty =>
    sumNat BM (fun ly =>
      sumNat Gx (fun tx =>
        sumNat BN (fun lx =>
          if tile1DIdx BM ty ly < M ∧ tile1DIdx BN tx lx < N ∧
             tile1DIdx BM ty ly = y ∧ tile1DIdx BN tx lx = x
          then 1 else 0))))

private theorem sumNat_mul_const (n c : Nat) (f : Nat → Nat) :
    sumNat n (fun i => f i * c) = sumNat n f * c := by
  induction n with
  | zero => simp [sumNat]
  | succ n ih => simp [sumNat, ih, Nat.add_mul]

private theorem hitCount2D_factor (Gy Gx BM BN M N y x : Nat) :
    hitCount2D Gy Gx BM BN M N y x =
      hitCount1D Gy BM M y * hitCount1D Gx BN N x := by
  unfold hitCount2D hitCount1D
  have hfact : ∀ ty ly,
      sumNat Gx (fun tx =>
        sumNat BN (fun lx =>
          if tile1DIdx BM ty ly < M ∧ tile1DIdx BN tx lx < N ∧
             tile1DIdx BM ty ly = y ∧ tile1DIdx BN tx lx = x
          then 1 else 0)) =
      (if tile1DIdx BM ty ly < M ∧ tile1DIdx BM ty ly = y then 1 else 0) *
        sumNat Gx (fun tx =>
          sumNat BN (fun lx =>
            if tile1DIdx BN tx lx < N ∧ tile1DIdx BN tx lx = x then 1 else 0)) := by
    intro ty ly
    by_cases hy : tile1DIdx BM ty ly < M ∧ tile1DIdx BM ty ly = y
    · have h1 : (if tile1DIdx BM ty ly < M ∧ tile1DIdx BM ty ly = y then 1 else 0) = 1 := by
        split
        · rfl
        · contradiction
      rw [h1, Nat.one_mul]
      apply sumNat_ext
      intro tx _
      apply sumNat_ext
      intro lx _
      split <;> split
      · rfl
      · exfalso; rename_i hA hB; exact hB ⟨hA.2.1, hA.2.2.2⟩
      · exfalso; rename_i hA hB; exact hA ⟨hy.1, hB.1, hy.2, hB.2⟩
      · rfl
    · have h0 : (if tile1DIdx BM ty ly < M ∧ tile1DIdx BM ty ly = y then 1 else 0) = 0 := by
        split
        · contradiction
        · rfl
      rw [h0, Nat.zero_mul]
      have hzero : ∀ tx,
          sumNat BN (fun lx =>
            if tile1DIdx BM ty ly < M ∧ tile1DIdx BN tx lx < N ∧
               tile1DIdx BM ty ly = y ∧ tile1DIdx BN tx lx = x
            then 1 else 0) = 0 := by
        intro tx
        calc
          sumNat BN (fun lx =>
              if tile1DIdx BM ty ly < M ∧ tile1DIdx BN tx lx < N ∧
                 tile1DIdx BM ty ly = y ∧ tile1DIdx BN tx lx = x
              then 1 else 0)
            = sumNat BN (fun _ => 0) := by
                apply sumNat_ext
                intro lx _
                split
                · exfalso; rename_i hA; exact hy ⟨hA.1, hA.2.2.1⟩
                · rfl
          _ = 0 := sumNat_zero BN
      rw [sumNat_ext Gx (fun tx _ => hzero tx), sumNat_zero]
  calc
    sumNat Gy (fun ty => sumNat BM (fun ly =>
      sumNat Gx (fun tx => sumNat BN (fun lx =>
        if tile1DIdx BM ty ly < M ∧ tile1DIdx BN tx lx < N ∧
           tile1DIdx BM ty ly = y ∧ tile1DIdx BN tx lx = x
        then 1 else 0))))
      = sumNat Gy (fun ty => sumNat BM (fun ly =>
          (if tile1DIdx BM ty ly < M ∧ tile1DIdx BM ty ly = y then 1 else 0) *
            sumNat Gx (fun tx => sumNat BN (fun lx =>
              if tile1DIdx BN tx lx < N ∧ tile1DIdx BN tx lx = x then 1 else 0)))) := by
        apply sumNat_ext; intro ty _; apply sumNat_ext; intro ly _; exact hfact ty ly
    _ = sumNat Gy (fun ty =>
          sumNat BM (fun ly =>
            if tile1DIdx BM ty ly < M ∧ tile1DIdx BM ty ly = y then 1 else 0) *
          sumNat Gx (fun tx => sumNat BN (fun lx =>
            if tile1DIdx BN tx lx < N ∧ tile1DIdx BN tx lx = x then 1 else 0))) := by
        apply sumNat_ext; intro ty _; exact sumNat_mul_const BM _ _
    _ = _ := sumNat_mul_const Gy _ _

/-- Exact 2D Multiplicity-1 Coverage Theorem: for non-empty `M × N` output, every coordinate `(y, x)`
    is hit by EXACTLY ONE active lane (`hitCount2D = 1`) iff `M ≤ Gy * BM ∧ N ≤ Gx * BN`. -/
theorem tile2D_coverage_iff (Gy Gx BM BN M N : Nat)
    (hBM : 0 < BM) (hBN : 0 < BN) (hM : 0 < M) (hN : 0 < N) :
    (∀ y < M, ∀ x < N, hitCount2D Gy Gx BM BN M N y x = 1) ↔
      (M ≤ Gy * BM ∧ N ≤ Gx * BN) := by
  constructor
  · intro h
    have hy : ∀ y < M, hitCount1D Gy BM M y = 1 := by
      intro y hy
      have h2 := h y hy 0 hN
      rw [hitCount2D_factor, tile1D_predicated_hitCount Gy BM M y hBM hy,
          tile1D_predicated_hitCount Gx BN N 0 hBN hN] at h2
      rw [tile1D_predicated_hitCount Gy BM M y hBM hy]
      by_cases h1 : y < Gy * BM
      · simp [h1]
      · simp [h1] at h2
    have hx : ∀ x < N, hitCount1D Gx BN N x = 1 := by
      intro x hx
      have h2 := h 0 hM x hx
      rw [hitCount2D_factor, tile1D_predicated_hitCount Gy BM M 0 hBM hM,
          tile1D_predicated_hitCount Gx BN N x hBN hx] at h2
      rw [tile1D_predicated_hitCount Gx BN N x hBN hx]
      by_cases h1 : x < Gx * BN
      · simp [h1]
      · simp [h1] at h2
    exact ⟨(tile1D_coverage_iff Gy BM M hBM).mp hy, (tile1D_coverage_iff Gx BN N hBN).mp hx⟩
  · intro ⟨hMle, hNle⟩ y hy x hx
    rw [hitCount2D_factor,
        (tile1D_coverage_iff Gy BM M hBM).mpr hMle y hy,
        (tile1D_coverage_iff Gx BN N hBN).mpr hNle x hx]

/-! ### 4C. XOR Swizzle over `Fin (2^k)` & Bank-Conflict-Free Column Stride Theorem -/

/-- Row-dependent XOR bank swizzle `col' = col ^^^ (row % 2^k)` over `Fin (2^k)`. -/
def xorSwizzle (k : Nat) (row : Nat) (col : Fin (2 ^ k)) : Fin (2 ^ k) :=
  (BitVec.ofFin col ^^^ BitVec.ofNat k row).toFin

/-- Involution: applying `xorSwizzle k row` twice recovers `col`. -/
theorem xorSwizzle_involutive (k : Nat) (row : Nat) (col : Fin (2 ^ k)) :
    xorSwizzle k row (xorSwizzle k row col) = col := by
  unfold xorSwizzle
  rw [BitVec.ofFin_toFin, BitVec.xor_assoc, BitVec.xor_self, BitVec.xor_zero, BitVec.toFin_ofFin]

/-- Exact Bijectivity on Every Row: for any `row`, `col ↦ col ^^^ (row % 2^k)` is a bijection
    on `Fin (2^k)` (zero intra-row bank collisions). -/
theorem xorSwizzle_bijective (k : Nat) (row : Nat) :
    (∀ c1 c2 : Fin (2 ^ k), xorSwizzle k row c1 = xorSwizzle k row c2 → c1 = c2) ∧
    (∀ c' : Fin (2 ^ k), ∃ c : Fin (2 ^ k), xorSwizzle k row c = c') := by
  constructor
  · intro c1 c2 heq
    have h := congrArg (xorSwizzle k row) heq
    rwa [xorSwizzle_involutive, xorSwizzle_involutive] at h
  · intro c'
    exact ⟨xorSwizzle k row c', xorSwizzle_involutive k row c'⟩

/-- Bank-Conflict-Free Column Stride Theorem: for ANY fixed logical column `col : Fin (2^k)`,
    as `row` ranges over `2^k` consecutive rows `Fin (2^k)` (e.g. a 32-lane warp striding down a
    column of a 32-bank shared-memory tile), `row ↦ xorSwizzle k row.val col` is BIJECTIVE —
    all `2^k` lanes hit `2^k` pairwise distinct memory banks (1-way / zero bank conflicts!). -/
theorem xorSwizzle_fixedCol_bijective (k : Nat) (col : Fin (2 ^ k)) :
    (∀ r1 r2 : Fin (2 ^ k), xorSwizzle k r1.val col = xorSwizzle k r2.val col → r1 = r2) ∧
    (∀ bank : Fin (2 ^ k), ∃ r : Fin (2 ^ k), xorSwizzle k r.val col = bank) := by
  have hofNat : ∀ r : Fin (2 ^ k), BitVec.ofNat k r.val = BitVec.ofFin r := by
    intro r
    apply BitVec.eq_of_toNat_eq
    simp
  constructor
  · intro r1 r2 heq
    unfold xorSwizzle at heq
    rw [hofNat r1, hofNat r2] at heq
    have hbv : BitVec.ofFin col ^^^ BitVec.ofFin r1 = BitVec.ofFin col ^^^ BitVec.ofFin r2 := by
      have h := congrArg BitVec.ofFin heq
      rw [BitVec.ofFin_toFin, BitVec.ofFin_toFin] at h
      exact h
    have hcancel := congrArg (fun x => BitVec.ofFin col ^^^ x) hbv
    simp only [← BitVec.xor_assoc, BitVec.xor_self, BitVec.zero_xor] at hcancel
    have hfin := congrArg BitVec.toFin hcancel
    simpa [BitVec.toFin_ofFin] using hfin
  · intro bank
    refine ⟨xorSwizzle k bank.val col, ?_⟩
    unfold xorSwizzle
    rw [hofNat bank]
    have h1 : BitVec.ofNat k ((BitVec.ofFin col ^^^ BitVec.ofFin bank).toFin).val =
        BitVec.ofFin col ^^^ BitVec.ofFin bank := by
      apply BitVec.eq_of_toNat_eq
      simp
    rw [h1, ← BitVec.xor_assoc, BitVec.xor_self, BitVec.zero_xor, BitVec.toFin_ofFin]

/-- Contrast Witness: without XOR swizzle, all `2^k` lanes reading a fixed column `col` hit the
    exact same bank (`2^k`-way worst-case bank conflict). -/
theorem unswizzled_column_all_collide (k : Nat) (col : Fin (2 ^ k)) (r1 r2 : Fin (2 ^ k)) :
    (fun (_ : Fin (2 ^ k)) => col) r1 = (fun (_ : Fin (2 ^ k)) => col) r2 := rfl

/-! ### 4D. General NVIDIA CuTe `Swizzle<B, M, S>` Involution & Bijectivity over `BitVec W` -/

/-- CuTe `Swizzle<B, M, S>`: `addr' = addr ^^^ (((addr >>> S) &&& mask_B) <<< M)` over `BitVec W`. -/
def cuteSwizzleDelta (W B M S : Nat) (addr : BitVec W) : BitVec W :=
  ((addr >>> S) &&& BitVec.setWidth W (BitVec.allOnes B)) <<< M

def cuteSwizzle (W B M S : Nat) (addr : BitVec W) : BitVec W :=
  addr ^^^ cuteSwizzleDelta W B M S addr

private theorem cuteSwizzleDelta_high_bits_false (W B M S : Nat) (hdisj : M + B ≤ S)
    (addr : BitVec W) (i : Nat) (hi : S ≤ i) :
    (cuteSwizzleDelta W B M S addr).getLsbD i = false := by
  unfold cuteSwizzleDelta
  simp only [BitVec.getLsbD_shiftLeft, BitVec.getLsbD_and, BitVec.getLsbD_setWidth,
             BitVec.getLsbD_allOnes]
  by_cases hlt : i < W
  · have hgeB : ¬ (i - M < B) := by omega
    simp [hlt, hgeB]
  · simp [hlt]

private theorem cuteSwizzleDelta_invariant (W B M S : Nat) (hdisj : M + B ≤ S)
    (addr : BitVec W) :
    cuteSwizzleDelta W B M S (cuteSwizzle W B M S addr) = cuteSwizzleDelta W B M S addr := by
  apply BitVec.eq_of_getLsbD_eq
  intro i _
  unfold cuteSwizzleDelta cuteSwizzle
  simp only [BitVec.getLsbD_shiftLeft, BitVec.getLsbD_and, BitVec.getLsbD_ushiftRight,
             BitVec.getLsbD_xor]
  have hzero : (cuteSwizzleDelta W B M S addr).getLsbD (S + (i - M)) = false :=
    cuteSwizzleDelta_high_bits_false W B M S hdisj addr (S + (i - M)) (by omega)
  rw [hzero, Bool.xor_false]

/-- General CuTe `Swizzle<B, M, S>` Involution Theorem: whenever target bits `[M, M + B)` and
    source bits `[S, S + B)` are disjoint (`M + B ≤ S`), `cuteSwizzle` is an exact involution. -/
theorem cuteSwizzle_involutive (W B M S : Nat) (hdisj : M + B ≤ S) (addr : BitVec W) :
    cuteSwizzle W B M S (cuteSwizzle W B M S addr) = addr := by
  unfold cuteSwizzle
  rw [show cuteSwizzleDelta W B M S (addr ^^^ cuteSwizzleDelta W B M S addr) =
           cuteSwizzleDelta W B M S addr
      from cuteSwizzleDelta_invariant W B M S hdisj addr]
  rw [BitVec.xor_assoc, BitVec.xor_self, BitVec.xor_zero]

/-- General CuTe `Swizzle<B, M, S>` Bijectivity Theorem: whenever `M + B ≤ S`, `cuteSwizzle` is
    a bijection on the entire `2^W`-element shared-memory address space. -/
theorem cuteSwizzle_bijective (W B M S : Nat) (hdisj : M + B ≤ S) :
    (∀ a b : BitVec W, cuteSwizzle W B M S a = cuteSwizzle W B M S b → a = b) ∧
    (∀ y : BitVec W, ∃ x : BitVec W, cuteSwizzle W B M S x = y) := by
  constructor
  · intro a b heq
    have h := congrArg (cuteSwizzle W B M S) heq
    rwa [cuteSwizzle_involutive W B M S hdisj, cuteSwizzle_involutive W B M S hdisj] at h
  · intro y
    exact ⟨cuteSwizzle W B M S y, cuteSwizzle_involutive W B M S hdisj y⟩

/-- Non-Bijectivity Converse Witness: when `B > 0`, `M < W`, and `S = M`, CuTe `Swizzle<B, M, M>`
    collapses `0` and `1 <<< M` to the exact same address `0`, violating injectivity. -/
theorem cuteSwizzle_not_injective_of_shift_eq_base (W B M : Nat) (hB : 0 < B) (hM : M < W) :
    ∃ a b : BitVec W, a ≠ b ∧ cuteSwizzle W B M M a = cuteSwizzle W B M M b := by
  refine ⟨0#W, 1#W <<< M, ?_, ?_⟩
  · intro heq
    have hbit := congrArg (fun x : BitVec W => x.getLsbD M) heq
    simp [hM] at hbit
  · apply BitVec.eq_of_getLsbD_eq
    intro i hi
    unfold cuteSwizzle cuteSwizzleDelta
    simp only [BitVec.getLsbD_xor, BitVec.getLsbD_shiftLeft, BitVec.getLsbD_and,
               BitVec.getLsbD_ushiftRight, BitVec.getLsbD_setWidth, BitVec.getLsbD_allOnes,
               BitVec.getLsbD_zero, Bool.false_and, Bool.and_false, Bool.xor_false]
    by_cases him : i = M
    · subst him
      have h0B : 0 < B := hB
      simp [hi, h0B]
    · by_cases hlt : i < M
      · simp [hi, hlt]
      · have hgt : i - M ≠ 0 := by omega
        simp [hi, hlt, hgt]

-- ============================================================================
-- Axiom Verification (strictly standard Lean axioms only; zero custom axioms)
-- ============================================================================

#print axioms onlineSoftmax_merge_assoc
#print axioms onlineSoftmax_split_exact
#print axioms onlineSoftmax_tile_partition_invariant
#print axioms onlineSoftmax_matches_global_two_pass
#print axioms onlineSoftmax_score_shift_invariant
#print axioms affineComp_assoc
#print axioms treeReduceAffine_eq_reduceAffine
#print axioms parChunkPrefixScan_eq_seqAllStates
#print axioms matAffineComp_assoc
#print axioms matmul_adjoint_left
#print axioms matmul_adjoint_right
#print axioms residual_affine_vjp_exact
#print axioms gqa_forward_equiv
#print axioms gqa_vjp_group_sum_equiv
#print axioms gqa_hbm_traffic_strict_reduction
#print axioms rmsnorm_proj_self_adjoint
#print axioms rmsnorm_proj_scale_nullspace
#print axioms rmsnorm_proj_idempotent
#print axioms rmsnorm_vjp_with_gain_exact
#print axioms softmax_jac_self_adjoint
#print axioms flash_attn_bwd_D_identity
#print axioms flash_attn_bwd_dS_matches_softmax_vjp
#print axioms tile1D_bijective_exact
#print axioms tile1D_unguarded_inbounds_iff
#print axioms tile1D_coverage_iff
#print axioms tile2D_grid_injective
#print axioms tile2D_coverage_iff
#print axioms xorSwizzle_bijective
#print axioms xorSwizzle_fixedCol_bijective
#print axioms cuteSwizzle_bijective
#print axioms cuteSwizzle_not_injective_of_shift_eq_base

end Proofline.EGraphTV
