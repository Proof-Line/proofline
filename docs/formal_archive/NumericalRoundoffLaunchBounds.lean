import Std

set_option autoImplicit false
set_option maxRecDepth 8192

namespace PerfRuler.RoundoffLaunch

/-!
Two requested universal launch bounds have counterexamples. With a serialized
host queue, a long kernel can hide several subsequent submissions. With two
graph captures, the host can submit the second capture while the device steps
through the first. The corresponding results below give the queue recurrence,
the attainable homogeneous bounds, and explicit counterexamples.

The roundoff model permits any perturbation in the specified interval. Sharpness
refers to that model. The precision floor concerns fixed-width, uncompressed
elements streamed from HBM. Times in the decode examples are microseconds.

This source was reasoned from the supplied context. A Lean 4.37.1 compiler run
was not performed in this pure-reasoning session.
-/

def ratPow (x : Rat) : Nat → Rat
  | 0 => 1
  | n + 1 => ratPow x n * x

private theorem mulR {a b c : Rat} (h : a ≤ b) (hc : 0 ≤ c) :
    a * c ≤ b * c :=
  Rat.mul_le_mul_of_nonneg_right h hc

private theorem mulL {a b c : Rat} (h : a ≤ b) (hc : 0 ≤ c) :
    c * a ≤ c * b := by
  simpa only [Rat.mul_comm c] using mulR h hc

private theorem posProd {a b : Rat} (ha : 0 < a) (hb : 0 < b) :
    0 < a * b := by
  first
  | exact Rat.mul_pos ha hb
  | simpa using Rat.mul_lt_mul_of_pos_right ha hb
  | exact?

private theorem nnProd {a b : Rat} (ha : 0 ≤ a) (hb : 0 ≤ b) :
    0 ≤ a * b := by
  have h := mulR ha hb
  grind

private theorem cancelR {a b c : Rat} (hc : 0 < c) (h : a*c ≤ b*c) :
    a ≤ b := by
  by_cases hle : a ≤ b
  · exact hle
  · have hp := posProd (show 0 < a - b by grind) hc
    grind

private theorem divTimes (a b : Rat) (hb : b ≠ 0) : a / b * b = a := by
  have hi : b⁻¹ * b = 1 := by
    first
    | exact Rat.inv_mul_cancel hb
    | exact Rat.inv_mul_cancel b hb
    | exact?
  rw [Rat.div_def, Rat.mul_assoc, hi]
  grind

private theorem absPos {x : Rat} (h : 0 ≤ x) : x.abs = x := by
  first
  | exact Rat.abs_of_nonneg h
  | exact?
  | grind [Rat.abs]

private theorem absNeg {x : Rat} (h : x < 0) : x.abs = -x := by
  first
  | exact Rat.abs_of_neg h
  | exact Rat.abs_of_nonpos (by grind)
  | exact?
  | grind [Rat.abs]

private theorem absBounds (x : Rat) : -x.abs ≤ x ∧ x ≤ x.abs := by
  by_cases h : 0 ≤ x
  · rw [absPos h]
    grind
  · rw [absNeg (show x < 0 by grind)]
    grind

private theorem absNN (x : Rat) : 0 ≤ x.abs := by
  have h := absBounds x
  grind

private theorem absBox {x a : Rat} (hl : -a ≤ x) (hr : x ≤ a) :
    x.abs ≤ a := by
  by_cases h : 0 ≤ x
  · rw [absPos h]
    exact hr
  · rw [absNeg (show x < 0 by grind)]
    grind

private theorem absAdd (x y : Rat) : (x+y).abs ≤ x.abs+y.abs := by
  have hx := absBounds x
  have hy := absBounds y
  apply absBox <;> grind

private theorem absMul (x y : Rat) : (x*y).abs ≤ x.abs*y.abs := by
  have hx := absBounds x
  have hy := absBounds y
  have hhi := mulL hy.2 (absNN x)
  have hlo := mulL hy.1 (absNN x)
  by_cases h : 0 ≤ y
  · have h₁ := mulR hx.1 h
    have h₂ := mulR hx.2 h
    apply absBox <;> grind
  · have hn : 0 ≤ -y := by grind
    have h₁ := mulR hx.1 hn
    have h₂ := mulR hx.2 hn
    apply absBox <;> grind

private theorem powPos {x : Rat} (hx : 0 < x) (n : Nat) :
    0 < ratPow x n := by
  induction n with
  | zero => simp [ratPow]; grind
  | succ n ih => exact posProd ih hx

private theorem powStep {u : Rat} (hu : 0 ≤ u) (n : Nat) :
    ratPow (1+u) n ≤ ratPow (1+u) (n+1) := by
  have hp := powPos (show 0 < 1+u by grind) n
  have h := nnProd (show 0 ≤ ratPow (1+u) n by grind) hu
  change _ ≤ ratPow (1+u) n * (1+u)
  grind

private theorem powMono {u : Rat} (hu : 0 ≤ u) {a b : Nat} (h : a ≤ b) :
    ratPow (1+u) a ≤ ratPow (1+u) b := by
  obtain ⟨j, rfl⟩ : ∃ j, b = a+j := ⟨b-a, by omega⟩
  induction j with
  | zero => grind
  | succ j ih =>
    have hs := powStep hu (a+j)
    grind

def accFactor (u : Rat) (d : Nat) : Rat := ratPow (1+u) d - 1

private theorem accMono {u : Rat} (hu : 0 ≤ u) {a b : Nat} (h : a ≤ b) :
    accFactor u a ≤ accFactor u b := by
  have hp := powMono hu h
  unfold accFactor
  grind

private theorem accSucc (u : Rat) (d : Nat) :
    accFactor u (d+1) = accFactor u d * (1+u) + u := by
  unfold accFactor
  rw [ratPow]
  grind

inductive SumTree where
  | leaf (x : Rat)
  | add (l r : SumTree) (delta : Rat)

def exactVal : SumTree → Rat
  | .leaf x => x
  | .add l r _ => exactVal l + exactVal r

def absSum : SumTree → Rat
  | .leaf x => x.abs
  | .add l r _ => absSum l + absSum r

def depth : SumTree → Nat
  | .leaf _ => 0
  | .add l r _ => max (depth l) (depth r) + 1

def evalTree : SumTree → Rat
  | .leaf x => x
  | .add l r d => (evalTree l + evalTree r) * (1+d)

def ValidPerturb (u : Rat) : SumTree → Prop
  | .leaf _ => True
  | .add l r d => d.abs ≤ u ∧ ValidPerturb u l ∧ ValidPerturb u r

private theorem exactAbs (t : SumTree) : (exactVal t).abs ≤ absSum t := by
  induction t with
  | leaf x => exact Rat.le_refl
  | add l r _ hl hr =>
    have h := absAdd (exactVal l) (exactVal r)
    change _ ≤ absSum l + absSum r
    change (exactVal l + exactVal r).abs ≤ _
    grind

private theorem massNN (t : SumTree) : 0 ≤ absSum t := by
  have h := exactAbs t
  have hn := absNN (exactVal t)
  grind

theorem higham_tree_roundoff_bound (t : SumTree) {u : Rat}
    (hu : 0 ≤ u) (hv : ValidPerturb u t) :
    (evalTree t - exactVal t).abs ≤ accFactor u (depth t) * absSum t := by
  induction t with
  | leaf x =>
    have h0 : (0 : Rat).abs = 0 := absPos (by grind)
    simp only [evalTree, exactVal, depth, accFactor, ratPow]
    have hx : x - x = 0 := by grind
    rw [hx, h0]
    grind
  | add l r d il ir =>
    obtain ⟨hd, vl, vr⟩ := hv
    let m := max (depth l) (depth r)
    let e := (evalTree l - exactVal l) + (evalTree r - exactVal r)
    let s := exactVal l + exactVal r
    let w := absSum l + absSum r
    have el := il vl
    have er := ir vr
    have bl := mulR (accMono hu (Nat.le_max_left (depth l) (depth r))) (massNN l)
    have br := mulR (accMono hu (Nat.le_max_right (depth l) (depth r))) (massNN r)
    have he : e.abs ≤ accFactor u m * w := by
      have h := absAdd (evalTree l - exactVal l) (evalTree r - exactVal r)
      dsimp [e, m, w]
      grind
    have hs : s.abs ≤ w := exactAbs (.add l r d)
    have h1 : (1+d).abs ≤ 1+u := by
      have h := absAdd 1 d
      have ho : (1 : Rat).abs = 1 := by decide
      grind
    have hA := absMul e (1+d)
    have hB := absMul s d
    have hC := absAdd (e*(1+d)) (s*d)
    have hD := mulL h1 (absNN e)
    have hE := mulR he (show 0 ≤ 1+u by grind)
    have hF := mulL hd (absNN s)
    have hG := mulR hs hu
    have hi : evalTree (.add l r d) - exactVal (.add l r d) =
        e*(1+d) + s*d := by
      dsimp [evalTree, exactVal, e, s]
      grind
    rw [hi]
    change _ ≤ accFactor u (m+1) * w
    rw [accSucc]
    grind

private theorem powTimesRemaining (u : Rat) (hu : 0 ≤ u) (d : Nat) :
    ratPow (1+u) d * (1 - (d : Rat)*u) ≤ 1 := by
  induction d with
  | zero => simp [ratPow]; grind
  | succ d ih =>
    have hc : ((d+1 : Nat) : Rat) = (d : Rat)+1 := by grind
    have hn : 0 ≤ (d : Rat) := by grind
    have hp := powPos (show 0 < 1+u by grind) d
    have h₁ := nnProd (show 0 ≤ (d : Rat)+1 by grind) hu
    have h₂ := nnProd h₁ hu
    have h₃ := nnProd (show 0 ≤ ratPow (1+u) d by grind) h₂
    rw [ratPow, hc]
    grind

theorem higham_linear_gamma_bound (u : Rat) (d : Nat) (hu : 0 ≤ u)
    (hdu : (d : Rat)*u < 1) :
    accFactor u d ≤ ((d : Rat)*u) / (1-(d : Rat)*u) := by
  have h := powTimesRemaining u hu d
  have hp : 0 < 1-(d : Rat)*u := by grind
  have hq := divTimes ((d : Rat)*u) (1-(d : Rat)*u) (by grind)
  apply cancelR hp
  unfold accFactor
  grind

def ceilLog2 : Nat → Nat
  | 0 => 0
  | 1 => 0
  | n+2 => ceilLog2 ((n+3)/2) + 1
termination_by n => n
decreasing_by omega

private theorem logSmall {n : Nat} (h : n ≤ 1) : ceilLog2 n = 0 := by
  have hn : n = 0 ∨ n = 1 := by omega
  rcases hn with rfl | rfl <;> rw [ceilLog2]

private theorem logStep {n : Nat} (h : 2 ≤ n) :
    ceilLog2 n = ceilLog2 ((n+1)/2) + 1 := by
  obtain ⟨j, rfl⟩ : ∃ j, n = j+2 := ⟨n-2, by omega⟩
  rw [ceilLog2]

theorem ceilLog2_covers (n : Nat) : n ≤ 2 ^ ceilLog2 n := by
  induction n using Nat.strongRecOn with
  | ind n ih =>
    by_cases h : n ≤ 1
    · simpa only [logSmall h, Nat.pow_zero] using h
    · have hs := ih ((n+1)/2) (by omega)
      rw [logStep (by omega : 2 ≤ n), Nat.pow_succ]
      omega

theorem ceilLog2_pow_two (k : Nat) : ceilLog2 (2^k) = k := by
  induction k with
  | zero => rw [Nat.pow_zero, ceilLog2]
  | succ k ih =>
    have hp : 0 < 2^k := Nat.pow_pos (by decide) (n := k)
    rw [Nat.pow_succ, logStep (by omega : 2 ≤ 2^k * 2)]
    have he : (2^k*2 + 1)/2 = 2^k := by omega
    rw [he, ih]

private theorem logLinear (n : Nat) : ceilLog2 n ≤ n-1 := by
  induction n using Nat.strongRecOn with
  | ind n ih =>
    by_cases h : n ≤ 1
    · rw [logSmall h]
      omega
    · have hs := ih ((n+1)/2) (by omega)
      rw [logStep (by omega : 2 ≤ n)]
      omega

theorem tree_strictly_tighter_than_sequential (u : Rat) (n : Nat)
    (hu : 0 < u) (hn : 4 ≤ n) :
    ceilLog2 n < n-1 ∧ accFactor u (ceilLog2 n) < accFactor u (n-1) := by
  have hl : ceilLog2 n < n-1 := by
    have h := logLinear ((n+1)/2)
    rw [logStep (by omega : 2 ≤ n)]
    omega
  refine ⟨hl, ?_⟩
  let k := ceilLog2 n
  have hp := powPos (show 0 < 1+u by grind) k
  have hinc := posProd hp hu
  have hm := powMono (show 0 ≤ u by grind)
    (show k+1 ≤ n-1 by dsimp [k]; omega)
  change ratPow (1+u) k - 1 < ratPow (1+u) (n-1) - 1
  change ratPow (1+u) k * (1+u) ≤ _ at hm
  grind

def leaves : SumTree → List Rat
  | .leaf x => [x]
  | .add l r _ => leaves l ++ leaves r

def fringe : List SumTree → List Rat
  | [] => []
  | t :: ts => leaves t ++ fringe ts

def weight (f : Rat → Rat) : List Rat → Rat
  | [] => 0
  | x :: xs => f x + weight f xs

private theorem weightAppend (f : Rat → Rat) (xs ys : List Rat) :
    weight f (xs++ys) = weight f xs + weight f ys := by
  induction xs with
  | nil => simp [weight]; grind
  | cons x xs ih => simp [weight, ih, Rat.add_assoc]

private theorem treeWeights (t : SumTree) :
    exactVal t = weight id (leaves t) ∧ absSum t = weight Rat.abs (leaves t) := by
  induction t with
  | leaf x => simp [exactVal, absSum, weight, leaves]; grind
  | add l r _ il ir =>
    simp [exactVal, absSum, leaves, weightAppend, il.1, il.2, ir.1, ir.2]

def seqFrom (δ : Rat) (a : SumTree) : List Rat → SumTree
  | [] => a
  | x :: xs => seqFrom δ (.add a (.leaf x) δ) xs

def seqTree (δ : Rat) : List Rat → SumTree
  | [] => .leaf 0
  | x :: xs => seqFrom δ (.leaf x) xs

private theorem seqFromSpec (δ : Rat) (a : SumTree) (xs : List Rat) :
    leaves (seqFrom δ a xs) = leaves a ++ xs ∧
    depth (seqFrom δ a xs) = depth a + xs.length := by
  induction xs generalizing a with
  | nil => simp [seqFrom]
  | cons x xs ih =>
    obtain ⟨hl, hd⟩ := ih (.add a (.leaf x) δ)
    constructor
    · simpa [seqFrom, leaves, List.append_assoc] using hl
    · simp [seqFrom, depth] at hd ⊢
      omega

theorem seqTree_spec (δ : Rat) (xs : List Rat) (hne : xs ≠ []) :
    leaves (seqTree δ xs) = xs ∧ depth (seqTree δ xs) = xs.length-1 := by
  cases xs with
  | nil => contradiction
  | cons x xs => simpa [seqTree, leaves, depth] using seqFromSpec δ (.leaf x) xs

def pairStep (δ : Rat) : List SumTree → List SumTree
  | [] => []
  | [x] => [x]
  | x :: y :: xs => .add x y δ :: pairStep δ xs

private theorem pairLen (δ : Rat) : ∀ xs : List SumTree,
    (pairStep δ xs).length = (xs.length+1)/2
  | [] => rfl
  | [_] => by simp [pairStep]
  | x :: y :: xs => by
    have h := pairLen δ xs
    simp only [pairStep, List.length_cons]
    omega

private theorem pairFringe (δ : Rat) : ∀ xs : List SumTree,
    fringe (pairStep δ xs) = fringe xs
  | [] => rfl
  | [_] => rfl
  | x :: y :: xs => by
    simp [pairStep, fringe, leaves, pairFringe δ xs, List.append_assoc]

private theorem pairDepth (δ : Rat) (h : Nat) : ∀ xs : List SumTree,
    (∀ t ∈ xs, depth t ≤ h) → ∀ t ∈ pairStep δ xs, depth t ≤ h+1
  | [], _, _, ht => by simp [pairStep] at ht
  | [x], hh, t, ht => by
    have he : t = x := by simpa [pairStep] using ht
    subst t
    have hx := hh x (by simp)
    omega
  | x :: y :: xs, hh, t, ht => by
    change t ∈ (.add x y δ :: pairStep δ xs) at ht
    rcases List.mem_cons.mp ht with he | he
    · subst t
      have hx := hh x (by simp)
      have hy := hh y (by simp)
      change max (depth x) (depth y) + 1 ≤ _
      omega
    · exact pairDepth δ h xs (fun z hz => hh z (by simp [hz])) t he

def mergeRounds (δ : Rat) : Nat → List SumTree → SumTree
  | 0, xs => xs.headD (.leaf 0)
  | k+1, xs => mergeRounds δ k (pairStep δ xs)

private theorem roundsDepth (δ : Rat) (k h : Nat) (xs : List SumTree)
    (hh : ∀ t ∈ xs, depth t ≤ h) : depth (mergeRounds δ k xs) ≤ h+k := by
  induction k generalizing h xs with
  | zero =>
    cases xs with
    | nil => exact Nat.zero_le _
    | cons x xs => simpa [mergeRounds] using hh x (by simp)
  | succ k ih =>
    have hs := ih (h+1) (pairStep δ xs) (pairDepth δ h xs hh)
    change depth (mergeRounds δ k (pairStep δ xs)) ≤ _
    omega

private theorem roundsFringe (δ : Rat) (k : Nat) (xs : List SumTree)
    (hn : 0 < xs.length) (hc : xs.length ≤ 2^k) :
    leaves (mergeRounds δ k xs) = fringe xs := by
  induction k generalizing xs with
  | zero =>
    cases xs with
    | nil => simp at hn
    | cons x xs =>
      have he : xs = [] := by
        cases xs with
        | nil => rfl
        | cons y ys => simp at hc
      subst xs
      simp [mergeRounds, fringe]
  | succ k ih =>
    rw [Nat.pow_succ] at hc
    have hlen := pairLen δ xs
    exact (ih (pairStep δ xs) (by omega) (by omega)).trans (pairFringe δ xs)

private theorem fringeLeaves (xs : List Rat) : fringe (xs.map SumTree.leaf) = xs := by
  induction xs with
  | nil => rfl
  | cons x xs ih => simp [fringe, leaves, ih]

def balancedTree (δ : Rat) (xs : List Rat) : SumTree :=
  mergeRounds δ (ceilLog2 xs.length) (xs.map SumTree.leaf)

theorem balancedTree_spec (δ : Rat) (xs : List Rat) (hn : 0 < xs.length) :
    depth (balancedTree δ xs) ≤ ceilLog2 xs.length ∧
    leaves (balancedTree δ xs) = xs ∧
    exactVal (balancedTree δ xs) = weight id xs ∧
    absSum (balancedTree δ xs) = weight Rat.abs xs := by
  have hlen : (xs.map SumTree.leaf).length = xs.length := List.length_map SumTree.leaf
  have hl : leaves (balancedTree δ xs) = xs :=
    (roundsFringe δ _ _ (by omega) (hlen ▸ ceilLog2_covers xs.length)).trans
      (fringeLeaves xs)
  have hw := treeWeights (balancedTree δ xs)
  rw [hl] at hw
  refine ⟨?_, hl, hw⟩
  apply Nat.le_trans (roundsDepth δ _ 0 _ ?_) (by omega)
  intro t ht
  obtain ⟨x, _, rfl⟩ := List.mem_map.mp ht
  exact Nat.le_refl 0

private theorem twoPowMono {a b : Nat} (h : a ≤ b) : 2^a ≤ 2^b := by
  obtain ⟨j, rfl⟩ : ∃ j, b = a+j := ⟨b-a, by omega⟩
  induction j with
  | zero => exact Nat.le_refl _
  | succ j ih =>
    rw [show a+(j+1) = (a+j)+1 by omega, Nat.pow_succ]
    omega

private theorem leafCapacity (t : SumTree) : (leaves t).length ≤ 2^(depth t) := by
  induction t with
  | leaf _ => simp [leaves, depth]
  | add l r _ il ir =>
    have hl := twoPowMono (Nat.le_max_left (depth l) (depth r))
    have hr := twoPowMono (Nat.le_max_right (depth l) (depth r))
    rw [leaves, List.length_append, depth, Nat.pow_succ]
    omega

theorem balancedTree_power_depth (δ : Rat) (xs : List Rat) (k : Nat)
    (hn : xs.length = 2^k) : depth (balancedTree δ xs) = k := by
  have hp : 0 < 2^k := Nat.pow_pos (by decide) (n := k)
  obtain ⟨hu, hl, _⟩ := balancedTree_spec δ xs (by omega)
  rw [hn, ceilLog2_pow_two] at hu
  have hc := leafCapacity (balancedTree δ xs)
  rw [hl, hn] at hc
  by_cases he : depth (balancedTree δ xs) = k
  · exact he
  · have h := twoPowMono (show depth (balancedTree δ xs)+1 ≤ k by omega)
    rw [Nat.pow_succ] at h
    omega

/-- Repeated removal of a full block computes ceiling division, including a
    final partial block. The total extension at divisor zero returns zero. -/
def ceilDiv : Nat → Nat → Nat
  | 0, _ => 0
  | n+1, b => if b = 0 then 0 else ceilDiv (n+1-b) b + 1
termination_by n _ => n
decreasing_by omega

/-- The actual block width is `b+1`. -/
def chunkTrees (δ : Rat) (b : Nat) : List Rat → List SumTree
  | [] => []
  | x :: xs => seqTree δ (x :: xs.take b) :: chunkTrees δ b (xs.drop b)
termination_by xs => xs.length
decreasing_by simp <;> omega

private theorem chunkSpec (δ : Rat) (b : Nat) (xs : List Rat) :
    (chunkTrees δ b xs).length = ceilDiv xs.length (b+1) ∧
    fringe (chunkTrees δ b xs) = xs ∧
    ∀ t ∈ chunkTrees δ b xs, depth t ≤ b := by
  cases xs with
  | nil => simp [chunkTrees, ceilDiv, fringe]
  | cons x xs =>
    obtain ⟨hn, hf, hd⟩ := chunkSpec δ b (xs.drop b)
    obtain ⟨hs, ht⟩ := seqTree_spec δ (x :: xs.take b) (by simp)
    rw [chunkTrees]
    refine ⟨?_, ?_, ?_⟩
    · simp only [List.length_cons, hn, List.length_drop]
      rw [ceilDiv]
      simp
    · rw [fringe, hs, hf]
      simp
    · intro t h
      rcases List.mem_cons.mp h with he | he
      · subst t
        simp at ht
        omega
      · exact hd t he
termination_by xs.length
decreasing_by simp <;> omega

def blockedTree (δ : Rat) (B : Nat) (xs : List Rat) : SumTree :=
  let ts := chunkTrees δ (B-1) xs
  mergeRounds δ (ceilLog2 ts.length) ts

theorem blockedTree_spec (δ : Rat) (B : Nat) (xs : List Rat)
    (hb : 0 < B) (hn : xs ≠ []) :
    depth (blockedTree δ B xs) ≤ B-1 + ceilLog2 (ceilDiv xs.length B) ∧
    leaves (blockedTree δ B xs) = xs ∧
    exactVal (blockedTree δ B xs) = weight id xs ∧
    absSum (blockedTree δ B xs) = weight Rat.abs xs := by
  obtain ⟨b, rfl⟩ : ∃ b, B = b+1 := ⟨B-1, by omega⟩
  let ts := chunkTrees δ b xs
  obtain ⟨hl, hf, hh⟩ := chunkSpec δ b xs
  have hpos : 0 < ts.length := by
    cases xs with
    | nil => contradiction
    | cons x xs => simp [ts, chunkTrees]
  have hd := roundsDepth δ (ceilLog2 ts.length) b ts hh
  have he := (roundsFringe δ _ ts hpos (ceilLog2_covers ts.length)).trans hf
  have hw := treeWeights (mergeRounds δ (ceilLog2 ts.length) ts)
  rw [he] at hw
  have hl' : ts.length = ceilDiv xs.length (b+1) := hl
  change depth (mergeRounds δ (ceilLog2 ts.length) ts) ≤
      b + ceilLog2 (ceilDiv xs.length (b+1)) ∧ _
  exact ⟨hl' ▸ hd, he, hw⟩

def completeSumTree : Nat → Rat → SumTree
  | 0, _ => .leaf 1
  | k+1, u => .add (completeSumTree k u) (completeSumTree k u) u

private theorem completeMass (k : Nat) (u : Rat) :
    exactVal (completeSumTree k u) = absSum (completeSumTree k u) := by
  induction k with
  | zero => simp [completeSumTree, exactVal, absSum]; decide
  | succ k ih => simp [completeSumTree, exactVal, absSum, ih]

theorem higham_tree_bound_sharp_witness (k : Nat) (u : Rat) :
    evalTree (completeSumTree k u) - exactVal (completeSumTree k u) =
      accFactor u k * absSum (completeSumTree k u) := by
  induction k with
  | zero => simp [completeSumTree, evalTree, exactVal, accFactor, ratPow]; grind
  | succ k ih =>
    have hm := completeMass k u
    rw [completeSumTree, evalTree, exactVal, absSum, accSucc]
    grind

theorem completeSumTree_witness_properties (k : Nat) (u : Rat) (hu : 0 ≤ u) :
    depth (completeSumTree k u) = k ∧
    (leaves (completeSumTree k u)).length = 2^k ∧
    ValidPerturb u (completeSumTree k u) := by
  induction k with
  | zero => exact ⟨rfl, rfl, trivial⟩
  | succ k ih =>
    obtain ⟨hd, hl, hv⟩ := ih
    simp [completeSumTree, depth, leaves, ValidPerturb, hd, hl, hv, absPos hu,
      Nat.pow_succ, Nat.mul_two]

private theorem powAdd (x : Rat) (a b : Nat) :
    ratPow x (a+b) = ratPow x a * ratPow x b := by
  induction b with
  | zero => simp [ratPow]
  | succ b ih =>
    change ratPow x (a+b)*x = ratPow x a * (ratPow x b*x)
    rw [ih, Rat.mul_assoc]

private theorem powBlock (x : Rat) (a b : Nat) :
    ratPow x (a*b) = ratPow (ratPow x a) b := by
  induction b with
  | zero => rfl
  | succ b ih => rw [Nat.mul_succ, powAdd, ih, ratPow]

private theorem powBaseMono {x y : Rat} (hx : 0 < x) (h : x ≤ y) (n : Nat) :
    ratPow x n ≤ ratPow y n := by
  induction n with
  | zero => simp [ratPow]
  | succ n ih =>
    have hp := powPos hx n
    have h₁ := mulL h (show 0 ≤ ratPow x n by grind)
    have h₂ := mulR ih (show 0 ≤ y by grind)
    change ratPow x n*x ≤ ratPow y n*y
    grind

private theorem bernoulli {u : Rat} (hu : 0 ≤ u) (n : Nat) :
    1 + (n : Rat) * u ≤ ratPow (1 + u) n := by
  induction n with
  | zero => simp [ratPow]; grind
  | succ n ih =>
    have hc : ((n + 1 : Nat) : Rat) = (n : Rat) + 1 := by grind
    have hnn : 0 ≤ (n : Rat) * u := nnProd (by grind) hu
    have huu : 0 ≤ ((n : Rat) * u) * u := nnProd hnn hu
    have hmul := mulR ih (show 0 ≤ 1 + u by grind)
    change 1 + ((n + 1 : Nat) : Rat) * u ≤ ratPow (1 + u) n * (1 + u)
    rw [hc]
    grind

theorem fp16_tree_and_sequential_witness :
    accFactor (1/2048) 12 < 1/100 ∧ 6 < accFactor (1/2048) 4095 := by
  constructor
  · unfold accFactor
    have h1 : ratPow (1 + 1/2048) 12 = ratPow (ratPow (1 + 1/2048) 4) 3 := by
      rw [← powBlock]
    rw [h1]
    simp only [ratPow]
    grind
  · let x : Rat := 1 + 1/2048
    have hx32 : (65 / 64 : Rat) ≤ ratPow x 32 := by
      have hb := bernoulli (by grind : (0 : Rat) ≤ 1 / 2048) 32
      have h32 : (1 : Rat) + (32 : Nat) * (1 / 2048) = 65 / 64 := by grind
      dsimp [x]
      grind
    have h8 : (1132 / 1000 : Rat) ≤ ratPow (65 / 64) 8 := by
      simp only [ratPow]; grind
    have h16 : (1281 / 1000 : Rat) ≤ ratPow (65 / 64) 16 := by
      have h2 := powBaseMono (by grind : (0 : Rat) < 1132 / 1000) h8 2
      rw [← powBlock] at h2
      have hc : (1281 / 1000 : Rat) ≤ ratPow (1132 / 1000) 2 := by simp only [ratPow]; grind
      grind
    have h32 : (164 / 100 : Rat) ≤ ratPow (65 / 64) 32 := by
      have h2 := powBaseMono (by grind : (0 : Rat) < 1281 / 1000) h16 2
      rw [← powBlock] at h2
      have hc : (164 / 100 : Rat) ≤ ratPow (1281 / 1000) 2 := by simp only [ratPow]; grind
      grind
    have h64 : (2689 / 1000 : Rat) ≤ ratPow (65 / 64) 64 := by
      have h2 := powBaseMono (by grind : (0 : Rat) < 164 / 100) h32 2
      rw [← powBlock] at h2
      have hc : (2689 / 1000 : Rat) ≤ ratPow (164 / 100) 2 := by simp only [ratPow]; grind
      grind
    have h127 : (7 : Rat) < ratPow (65 / 64) 127 := by
      have h128 : ratPow (65 / 64) 128 = ratPow (65 / 64) 127 * (65 / 64) := rfl
      have h2 := powBaseMono (by grind : (0 : Rat) < 2689 / 1000) h64 2
      rw [← powBlock] at h2
      have hge : (723 / 100 : Rat) ≤ ratPow (65 / 64) 128 := by
        have hc : (723 / 100 : Rat) ≤ ratPow (2689 / 1000) 2 := by simp only [ratPow]; grind
        grind
      rw [h128] at hge
      grind
    have hb := powBaseMono (by grind : (0 : Rat) < 65 / 64) hx32 127
    have hm := powMono (by grind : (0 : Rat) ≤ 1 / 2048) (by decide : 32 * 127 ≤ 4095)
    change ratPow x (32 * 127) ≤ ratPow x 4095 at hm
    rw [powBlock] at hm
    change 6 < ratPow x 4095 - 1
    grind

/-! Precision and traffic. -/

def scale (p : Nat) : Rat := ((2^p : Nat) : Rat)

private theorem natCastMono {a b : Nat} (h : a ≤ b) : (a : Rat) ≤ (b : Rat) := by
  induction h with
  | refl => exact Rat.le_refl
  | @step m _ ih =>
    have hs : ((m + 1 : Nat) : Rat) = (m : Rat) + 1 := by grind
    grind

private theorem natCastLt {a b : Nat} (h : a < b) : (a : Rat) < (b : Rat) := by
  have hm := natCastMono (show a + 1 ≤ b by omega)
  have hs : ((a + 1 : Nat) : Rat) = (a : Rat) + 1 := by grind
  grind

private theorem intCastLe {a b : Int} (h : a ≤ b) : (a : Rat) ≤ (b : Rat) := by
  obtain ⟨k, hk⟩ : ∃ k : Nat, b = a + (k : Int) := ⟨(b - a).toNat, by omega⟩
  subst hk
  have h1 : ((a + (k : Int) : Int) : Rat) = (a : Rat) + ((k : Nat) : Rat) := by
    rw [Rat.intCast_add]
    rfl
  have hk0 : (0 : Rat) ≤ (k : Rat) := natCastMono (Nat.zero_le k)
  grind

private theorem scalePos (p : Nat) : 0 < scale p := by
  have hp : 0 < 2^p := Nat.pow_pos (by decide) (n := p)
  exact natCastLt hp

private theorem scaleSucc (p : Nat) : scale (p+1) = 2 * scale p := by
  unfold scale
  rw [Nat.pow_succ, Rat.natCast_mul]
  change ((2 ^ p : Nat) : Rat) * 2 = 2 * ((2 ^ p : Nat) : Rat)
  grind

def midpoint (p : Nat) : Rat := 1 + 1 / scale (p+1)
def errFloor (p : Nat) : Rat := 1 / (((2^(p+1)+1 : Nat)) : Rat)
def bitWidth (headerBits p : Nat) : Nat := headerBits + p

private theorem floorEq (p : Nat) : errFloor p = 1 / (scale (p+1)+1) := by
  unfold errFloor scale
  have h : (((2 ^ (p + 1) + 1 : Nat)) : Rat) = ((2 ^ (p + 1) : Nat) : Rat) + 1 := by grind
  rw [h]

private theorem reciprocalPos {x : Rat} (h : 0 < x) : 0 < 1/x := by
  have hq := divTimes 1 x (by grind)
  by_cases hpos : 0 < 1 / x
  · exact hpos
  · have hh := mulR (show 1 / x ≤ 0 by grind) (show 0 ≤ x by grind)
    grind

private theorem reciprocalAnti {x y : Rat} (hx : 0 < x) (hxy : x < y) :
    1/y < 1/x := by
  have hy : 0 < y := by grind
  have hx' := divTimes 1 x (by grind)
  have hy' := divTimes 1 y (by grind)
  by_cases hlt : 1 / y < 1 / x
  · exact hlt
  · have hh := mulR (show 1 / x ≤ 1 / y by grind) (show 0 ≤ x by grind)
    have hstrict := posProd (reciprocalPos hy) (show 0 < y - x by grind)
    grind

theorem quantization_midpoint_error_lower_bound (p : Nat) (k : Int) :
    1 / scale (p+1) ≤ (midpoint p - (k : Rat)/scale p).abs ∧
    errFloor p ≤ (midpoint p - (k : Rat)/scale p).abs / midpoint p := by
  let m := scale p
  let a := 1 / scale (p+1)
  let q := (k : Rat)/m
  let z := midpoint p - q
  have hm : 0 < m := scalePos p
  have hm2 : scale (p+1) = 2 * m := scaleSucc p
  have ha : 0 < a := reciprocalPos (scalePos (p+1))
  have ha2 : a * (2 * m) = 1 := by
    change (1 / scale (p+1)) * (2 * m) = 1
    rw [← hm2]
    exact divTimes 1 (scale (p+1)) (by have := scalePos (p+1); grind)
  have hq : q*m = (k : Rat) := divTimes _ _ (by grind)
  have hz : z = 1+a-q := rfl
  have hab := absBounds z
  have hAbs : a ≤ z.abs := by
    by_cases h : k ≤ ((2^p : Nat) : Int)
    · have hc : (k : Rat) ≤ m := by
        simpa [m, scale] using intCastLe h
      have hqm : q ≤ 1 := cancelR hm (by grind)
      grind
    · have h' : ((2^p : Nat) : Int)+1 ≤ k := by omega
      have hc : m+1 ≤ (k : Rat) := by
        have h1 := intCastLe h'
        rw [Rat.intCast_add] at h1
        simpa [m, scale] using h1
      have hqm : 1+2*a ≤ q := cancelR hm (by grind)
      grind
  refine ⟨hAbs, ?_⟩
  have hf : errFloor p * (scale (p+1)+1) = 1 := by
    rw [floorEq]
    exact divTimes _ _ (by have := scalePos (p+1); grind)
  have hx : midpoint p = 1+a := rfl
  have hId : errFloor p * midpoint p = a := by
    have h₁ : errFloor p * (scale (p+1)+1) * a = 1 * a := congrArg (fun v : Rat => v*a) hf
    rw [hm2] at h₁
    grind
  have hxpos : 0 < midpoint p := by grind
  have hd := divTimes z.abs (midpoint p) (by grind)
  apply cancelR hxpos
  change errFloor p * midpoint p ≤ (z.abs / midpoint p) * midpoint p
  grind

theorem errFloor_strictly_decreasing {p q : Nat} (h : p < q) :
    errFloor q < errFloor p := by
  have hn := twoPowMono (show (p+1)+1 ≤ q+1 by omega)
  rw [Nat.pow_succ] at hn
  have hp : 0 < 2^(p+1) := Nat.pow_pos (by decide) (n := p+1)
  have hs : 2^(p+1) < 2^(q+1) := by omega
  have hc : scale (p+1) < scale (q+1) := natCastLt hs
  rw [floorEq, floorEq]
  apply reciprocalAnti
  · have := scalePos (p+1)
    grind
  · grind

def leastUpTo (ok : Nat → Bool) : Nat → Nat
  | 0 => 0
  | n + 1 =>
    let r := leastUpTo ok n
    if ok r then r else n + 1

private theorem leastUpTo_properties (ok : Nat → Bool) (n : Nat) :
    leastUpTo ok n ≤ n ∧
      ∀ p, p ≤ n → ok p = true →
        ok (leastUpTo ok n) = true ∧ leastUpTo ok n ≤ p := by
  induction n with
  | zero =>
    constructor
    · exact Nat.le_refl 0
    · intro p hp hok
      have e : p = 0 := by omega
      subst p
      exact ⟨hok, Nat.le_refl 0⟩
  | succ n ih =>
    obtain ⟨hcap, hmin⟩ := ih
    by_cases hr : ok (leastUpTo ok n) = true
    · change (if ok (leastUpTo ok n) then leastUpTo ok n else n + 1) ≤ n + 1 ∧
        ∀ p, p ≤ n + 1 → ok p = true →
          ok (if ok (leastUpTo ok n) then leastUpTo ok n else n + 1) = true ∧
          (if ok (leastUpTo ok n) then leastUpTo ok n else n + 1) ≤ p
      simp only [hr, ite_true]
      constructor
      · omega
      · intro p hp hok
        refine ⟨trivial, ?_⟩
        by_cases h : p ≤ n
        · exact (hmin p h hok).2
        · omega
    · have hrf : ok (leastUpTo ok n) = false := by
        cases h : ok (leastUpTo ok n) with
        | false => rfl
        | true => exact False.elim (hr h)
      change (if ok (leastUpTo ok n) then leastUpTo ok n else n + 1) ≤ n + 1 ∧
        ∀ p, p ≤ n + 1 → ok p = true →
          ok (if ok (leastUpTo ok n) then leastUpTo ok n else n + 1) = true ∧
          (if ok (leastUpTo ok n) then leastUpTo ok n else n + 1) ≤ p
      simp only [hrf]
      constructor
      · exact Nat.le_refl _
      · intro p hp hok
        by_cases h : p ≤ n
        · exact False.elim (hr (hmin p h hok).1)
        · have e : p = n + 1 := by omega
          subst p
          exact ⟨hok, Nat.le_refl _⟩

def minPrecision (eps : Rat) : Nat :=
  leastUpTo (fun p => decide (errFloor p ≤ eps)) eps.den

private theorem precision_pow_cap (n : Nat) : n < 2 ^ (n + 1) + 1 := by
  have h : ∀ k : Nat, k + 1 ≤ 2 ^ k := by
    intro k
    induction k with
    | zero => decide
    | succ k ih =>
      rw [Nat.pow_succ]
      omega
  have := h (n + 1)
  omega

private theorem precision_scale_cap (n : Nat) :
    (1 : Rat) ≤ scale n ∧ (n : Rat) ≤ scale n := by
  induction n with
  | zero => decide
  | succ n ih =>
    obtain ⟨h₁, hn⟩ := ih
    have hs := scaleSucc n
    have hc : ((n + 1 : Nat) : Rat) = (n : Rat) + 1 := by
      first
      | simp
      | exact Rat.natCast_add n 1
    change (1 : Rat) ≤ scale (n + 1) ∧ ((n + 1 : Nat) : Rat) ≤ scale (n + 1)
    rw [hc]
    grind

private theorem precision_unit_antitone {x y : Rat}
    (hx : 0 < x) (hxy : x ≤ y) : 1 / y ≤ 1 / x := by
  by_cases he : x = y
  · subst y
    exact Rat.le_refl
  · have hs : x < y := by grind
    have hr := reciprocalAnti hx hs
    grind

private theorem precision_den_pos (q : Rat) : 0 < (q.den : Rat) := by
  have h : 0 < q.den := by
    first
    | exact q.den_pos
    | exact Nat.pos_of_ne_zero q.den_nz
    | have := q.den_nz
      omega
  first
  | exact_mod_cast h
  | simpa [Rat.lt_def] using h
  | grind

private theorem precision_div_times (a b : Rat) (hb : 0 < b) :
    a / b * b = a := by
  have hn : b ≠ 0 := by grind
  first
  | solve_by_elim [divTimes]
  | apply divTimes <;> assumption
  | simp [hn]

private theorem precision_unit_le_eps (eps : Rat) (he : 0 < eps) :
    1 / (eps.den : Rat) ≤ eps := by
  have hd := precision_den_pos eps
  have hnum : eps * (eps.den : Rat) = (eps.num : Rat) := by
    first
    | exact Rat.mul_den_eq_num eps
    | exact Rat.mul_den eps
    | simpa using Rat.den_mul_eq_num eps
    | have hrepr : (eps.num : Rat) / (eps.den : Rat) = eps := by
        first
        | exact Rat.num_div_den eps
        | simpa only [Rat.divInt_eq_div, Rat.intCast_natCast] using
            Rat.num_divInt_den eps
        | simpa [Rat.divInt_eq_div] using Rat.num_divInt_den eps
        | simpa [Rat.divInt_eq_div] using Rat.num_divInt_den_eq eps
        | rw [← Rat.divInt_eq_div] <;> simp
        | simp
      calc
        eps * (eps.den : Rat) =
            ((eps.num : Rat) / (eps.den : Rat)) * (eps.den : Rat) :=
          congrArg (fun z : Rat => z * (eps.den : Rat)) hrepr.symm
        _ = _ := precision_div_times _ _ hd
  have hnpos : (0 : Rat) < (eps.num : Rat) := by
    rw [← hnum]
    first
    | solve_by_elim [posProd]
    | apply posProd <;> assumption
    | grind
  have hn : (0 : Int) < eps.num := by
    first
    | exact_mod_cast hnpos
    | simpa [Rat.lt_def] using hnpos
    | grind
  have hone : (1 : Rat) ≤ (eps.num : Rat) := by
    have hi : (1 : Int) ≤ eps.num := by omega
    first
    | exact_mod_cast hi
    | simpa [Rat.le_def] using hi
    | grind
  have hleft := precision_div_times 1 (eps.den : Rat) hd
  have hm : (1 / (eps.den : Rat)) * (eps.den : Rat) ≤ eps * (eps.den : Rat) := by
    rw [hleft, hnum]
    exact hone
  exact cancelR hd hm

private theorem precision_den_feasible (eps : Rat) (he : 0 < eps) :
    errFloor eps.den ≤ eps := by
  have hd := precision_den_pos eps
  obtain ⟨hs, hn⟩ := precision_scale_cap eps.den
  have hsc := scaleSucc eps.den
  have hu : errFloor eps.den ≤ 1 / (eps.den : Rat) := by
    rw [floorEq]
    apply precision_unit_antitone hd
    grind
  exact Rat.le_trans hu (precision_unit_le_eps eps he)

theorem minPrecision_spec (eps : Rat) (he : 0 < eps) :
    errFloor (minPrecision eps) ≤ eps ∧
      ∀ p, errFloor p ≤ eps → minPrecision eps ≤ p := by
  let ok := fun p => decide (errFloor p ≤ eps)
  obtain ⟨hcap, hmin⟩ := leastUpTo_properties ok eps.den
  have hend : ok eps.den = true := by
    simpa [ok] using precision_den_feasible eps he
  have hfound := (hmin eps.den (Nat.le_refl _) hend).1
  constructor
  · simpa [ok, minPrecision] using hfound
  · intro p hp
    change leastUpTo ok eps.den ≤ p
    by_cases h : p ≤ eps.den
    · exact (hmin p h (by simpa [ok] using hp)).2
    · omega

theorem min_bitwidth_lower_bound (eps : Rat) (header p : Nat)
    (he : 0 < eps) (hp : errFloor p ≤ eps) :
    bitWidth header (minPrecision eps) ≤ bitWidth header p := by
  have h := (minPrecision_spec eps he).2 p hp
  unfold bitWidth
  omega

theorem unavoidable_hbm_traffic_floor (eps : Rat) (N header p bwBits T : Nat)
    (he : 0 < eps) (hp : errFloor p ≤ eps) :
    N * bitWidth header (minPrecision eps) ≤ N * bitWidth header p ∧
      (N * bitWidth header p ≤ bwBits * T →
        N * bitWidth header (minPrecision eps) ≤ bwBits * T) := by
  have h := Nat.mul_le_mul_left N (min_bitwidth_lower_bound eps header p he hp)
  exact ⟨h, fun ht => Nat.le_trans h ht⟩

theorem precision_bandwidth_pareto_nondominated (header N p₁ p₂ : Nat)
    (hp : p₁ < p₂) (hN : 0 < N) :
    N * bitWidth header p₁ < N * bitWidth header p₂ ∧ errFloor p₂ < errFloor p₁ := by
  constructor
  · apply Nat.mul_lt_mul_of_pos_left _ hN
    unfold bitWidth
    omega
  · first
    | solve_by_elim [errFloor_strictly_decreasing]
    | apply errFloor_strictly_decreasing <;> assumption
    | have step : ∀ n, errFloor (n + 1) < errFloor n := by
        intro n
        apply errFloor_strictly_decreasing <;> omega
      induction p₂ with
      | zero => omega
      | succ n ih =>
        by_cases e : p₁ = n
        · subst p₁
          exact step n
        · exact Rat.lt_trans (step n) (ih (by omega))

def optionDual (lam : Rat) (x : Rat × Rat) : Rat :=
  x.1 + lam * x.2

private def dualFrom (lam : Rat) (x : Rat × Rat) : List (Rat × Rat) → Rat
  | [] => optionDual lam x
  | y :: ys =>
    let t := dualFrom lam y ys
    if optionDual lam x ≤ t then optionDual lam x else t

def layerDual (lam : Rat) : List (Rat × Rat) → Rat
  | [] => 0
  | x :: xs => dualFrom lam x xs

def sumLayerDual (lam : Rat) : List (List (Rat × Rat)) → Rat
  | [] => 0
  | opts :: layers => layerDual lam opts + sumLayerDual lam layers

def sumLat : List (Rat × Rat) → Rat
  | [] => 0
  | x :: xs => x.1 + sumLat xs

def sumErr : List (Rat × Rat) → Rat
  | [] => 0
  | x :: xs => x.2 + sumErr xs

private theorem dualFrom_le_member (lam : Rat) (z : Rat × Rat)
    (xs : List (Rat × Rat)) :
    ∀ x, z ∈ x :: xs → dualFrom lam x xs ≤ optionDual lam z := by
  induction xs with
  | nil =>
    intro x hz
    have e : z = x := by simpa using hz
    subst z
    exact Rat.le_refl
  | cons y ys ih =>
    intro x hz
    rcases List.mem_cons.mp hz with e | htail
    · subst z
      simp only [dualFrom]
      split <;> grind
    · have h := ih y htail
      simp only [dualFrom]
      split <;> grind

private theorem layerDual_le_member (lam : Rat) (opts : List (Rat × Rat))
    (z : Rat × Rat) (hz : z ∈ opts) : layerDual lam opts ≤ optionDual lam z := by
  cases opts with
  | nil => simp at hz
  | cons x xs => exact dualFrom_le_member lam z xs x hz

private theorem layer_selection_sum (lam : Rat) (layers : List (List (Rat × Rat))) :
    ∀ chosen : List (Rat × Rat), chosen.length = layers.length →
      (∀ (i : Nat) (hc : i < chosen.length) (hl : i < layers.length),
        chosen[i] ∈ layers[i]) →
      sumLayerDual lam layers ≤ sumLat chosen + lam * sumErr chosen := by
  induction layers with
  | nil =>
    intro chosen hlen _
    cases chosen with
    | nil => simp [sumLayerDual, sumLat, sumErr]; grind
    | cons x xs => simp at hlen
  | cons opts layers ih =>
    intro chosen hlen hv
    cases chosen with
    | nil => simp at hlen
    | cons x xs =>
      have hx : x ∈ opts := hv 0 (by simp) (by simp)
      have htail := ih xs (by simpa using hlen) (by
        intro i hc hl
        exact hv (i + 1) (Nat.succ_lt_succ hc) (Nat.succ_lt_succ hl))
      have hhead := layerDual_le_member lam opts x hx
      unfold optionDual at hhead
      simp only [sumLayerDual, sumLat, sumErr]
      grind

theorem mixed_precision_lagrangian_pareto_floor
    (layers : List (List (Rat × Rat))) (chosen : List (Rat × Rat)) (eps lam : Rat)
    (hlen : chosen.length = layers.length)
    (hvalid : ∀ (i : Nat) (hc : i < chosen.length) (hl : i < layers.length),
      chosen[i] ∈ layers[i])
    (hbudget : sumErr chosen ≤ eps) (hlam : 0 ≤ lam) :
    sumLayerDual lam layers - lam * eps ≤ sumLat chosen := by
  have hs := layer_selection_sum lam layers chosen hlen hvalid
  have hm : lam * sumErr chosen ≤ lam * eps := by
    first
    | exact Rat.mul_le_mul_of_nonneg_left hbudget hlam
    | solve_by_elim [mulL]
    | grind
  grind

/-- Sum over indices strictly below `n`. Out-of-range indices contribute zero. -/
def launchSumBefore {K : Nat} (v : Fin K → Nat) : Nat → Nat
  | 0 => 0
  | n + 1 => launchSumBefore v n + if h : n < K then v ⟨n, h⟩ else 0

def sumFin (K : Nat) (v : Fin K → Nat) : Nat :=
  launchSumBefore v K

private theorem launchSum_step {K : Nat} (v : Fin K → Nat) {n : Nat} (hn : n < K) :
    launchSumBefore v (n + 1) = launchSumBefore v n + v ⟨n, hn⟩ := by
  simp [launchSumBefore, hn]

private theorem launchSum_mono {K : Nat} (v : Fin K → Nat) {m n : Nat} (h : m ≤ n) :
    launchSumBefore v m ≤ launchSumBefore v n := by
  induction h with
  | refl => exact Nat.le_refl _
  | step _ ih =>
    exact Nat.le_trans ih (by
      rw [launchSumBefore]
      exact Nat.le_add_right _ _)

structure LaunchDAGTrace (K : Nat) where
  parents : Fin K → List (Fin K)
  dur : Fin K → Nat
  work : Fin K → Nat
  traffic : Fin K → Nat
  F : Nat
  B : Nat
  alpha : Nat
  T : Nat
  ord : Fin K → Fin K
  invOrd : Fin K → Fin K
  inv_ord : ∀ r, invOrd (ord r) = r
  ord_inv : ∀ i, ord (invOrd i) = i
  issue : Fin K → Nat
  start : Fin K → Nat
  finish : Fin K → Nat
  hostNext : ∀ (r : Nat) (h : r + 1 < K),
    issue (ord ⟨r, by omega⟩) + alpha ≤ issue (ord ⟨r + 1, h⟩)
  ready : ∀ i, issue i + alpha ≤ start i
  duration : ∀ i, start i + dur i ≤ finish i
  dependency : ∀ i, ∀ p ∈ parents i, finish p ≤ start i
  doneBy : ∀ i, finish i ≤ T
  conservation : sumFin K work ≤ F * T ∧ sumFin K traffic ≤ B * T

theorem host_queue_issue_lower_bound {K : Nat} (tr : LaunchDAGTrace K) (r : Fin K) :
    r.val * tr.alpha ≤ tr.issue (tr.ord r) := by
  have h : ∀ (n : Nat) (hn : n < K), n * tr.alpha ≤ tr.issue (tr.ord ⟨n, hn⟩) := by
    intro n
    induction n with
    | zero =>
      intro hn
      simp
    | succ n ih =>
      intro hn
      have hp := ih (by omega : n < K)
      have hs := tr.hostNext n hn
      rw [Nat.succ_mul]
      omega
  exact h r.val r.isLt

theorem launch_dag_host_and_tail_lower_bound {K : Nat} (tr : LaunchDAGTrace K)
    (hK : 0 < K) (minDur : Nat) (hmin : ∀ i, minDur ≤ tr.dur i) :
    K * tr.alpha + minDur ≤ tr.T := by
  let last : Fin K := ⟨K - 1, by omega⟩
  let i := tr.ord last
  have hi : (K - 1) * tr.alpha ≤ tr.issue i := host_queue_issue_lower_bound tr last
  have hr := tr.ready i
  have hd := tr.duration i
  have ht := tr.doneBy i
  have hm := hmin i
  have he : K * tr.alpha = (K - 1) * tr.alpha + tr.alpha := by
    calc
      K * tr.alpha = (K - 1 + 1) * tr.alpha := congrArg (· * tr.alpha) (by omega)
      _ = (K - 1) * tr.alpha + tr.alpha := Nat.succ_mul (K - 1) tr.alpha
  omega

def DependencyChain {K : Nat} (parents : Fin K → List (Fin K)) : List (Fin K) → Prop
  | [] => True
  | [_] => True
  | i :: j :: rest => i ∈ parents j ∧ DependencyChain parents (j :: rest)

def sumPathDur {K : Nat} (dur : Fin K → Nat) : List (Fin K) → Nat
  | [] => 0
  | i :: rest => dur i + sumPathDur dur rest

private theorem chain_from_start {K : Nat} (tr : LaunchDAGTrace K)
    (rest : List (Fin K)) :
    ∀ i, DependencyChain tr.parents (i :: rest) →
      tr.start i + sumPathDur tr.dur (i :: rest) ≤ tr.T := by
  induction rest with
  | nil =>
    intro i _
    simpa [sumPathDur] using Nat.le_trans (tr.duration i) (tr.doneBy i)
  | cons j rest ih =>
    intro i h
    obtain ⟨hp, ht⟩ := h
    have hn := ih j ht
    have hd := tr.duration i
    have he := tr.dependency j i hp
    change tr.start i + (tr.dur i + sumPathDur tr.dur (j :: rest)) ≤ tr.T
    omega

theorem launch_dag_crit_path_plus_launch_lower_bound {K : Nat} (tr : LaunchDAGTrace K)
    (path : List (Fin K)) (hne : path ≠ []) (hc : DependencyChain tr.parents path) :
    tr.alpha + sumPathDur tr.dur path ≤ tr.T := by
  cases path with
  | nil => exact False.elim (hne rfl)
  | cons i rest =>
    have ht := chain_from_start tr rest i hc
    have hr := tr.ready i
    omega

theorem launch_hidden_multistream_makespan_bound {K : Nat} (tr : LaunchDAGTrace K)
    (hK : 0 < K) (minDur : Nat) (hm : ∀ i, minDur ≤ tr.dur i)
    (path : List (Fin K)) (hne : path ≠ []) (hc : DependencyChain tr.parents path) :
    sumFin K tr.work ≤ tr.F * tr.T ∧
    sumFin K tr.traffic ≤ tr.B * tr.T ∧
    tr.alpha + sumPathDur tr.dur path ≤ tr.T ∧
    K * tr.alpha + minDur ≤ tr.T :=
  ⟨tr.conservation.1, tr.conservation.2,
    launch_dag_crit_path_plus_launch_lower_bound tr path hne hc,
    launch_dag_host_and_tail_lower_bound tr hK minDur hm⟩

theorem barrier_epoch_launch_makespan_bound {E : Nat}
    (epochStart epochEnd epochFloor : Fin E → Nat) (T : Nat)
    (hlocal : ∀ e, epochStart e + epochFloor e ≤ epochEnd e)
    (hbarrier : ∀ (n : Nat) (hn : n + 1 < E),
      epochEnd ⟨n, by omega⟩ ≤ epochStart ⟨n + 1, hn⟩)
    (hend : ∀ e, epochEnd e ≤ T) : sumFin E epochFloor ≤ T := by
  have hp : ∀ (n : Nat) (hn : n < E),
      launchSumBefore epochFloor (n + 1) ≤ epochEnd ⟨n, hn⟩ := by
    intro n
    induction n with
    | zero =>
      intro hn
      rw [launchSum_step epochFloor hn]
      have h := hlocal ⟨0, hn⟩
      change 0 + epochFloor ⟨0, hn⟩ ≤ _
      omega
    | succ n ih =>
      intro hn
      have hprev := ih (by omega : n < E)
      have hs := hbarrier n hn
      have h := hlocal ⟨n + 1, hn⟩
      rw [launchSum_step epochFloor hn]
      omega
  cases E with
  | zero => exact Nat.zero_le _
  | succ n => exact Nat.le_trans (hp n (Nat.lt_succ_self n)) (hend _)

def strictPrefixSum {K : Nat} (v : Fin K → Nat) (j : Fin K) : Nat :=
  launchSumBefore v j.val

def prefixSum {K : Nat} (v : Fin K → Nat) (j : Fin K) : Nat :=
  launchSumBefore v (j.val + 1)

def suffixSum {K : Nat} (v : Fin K → Nat) (j : Fin K) : Nat :=
  sumFin K v - strictPrefixSum v j

def strictSuffixSum {K : Nat} (v : Fin K → Nat) (j : Fin K) : Nat :=
  sumFin K v - prefixSum v j

private def foldCuts {K : Nat} (op : Nat → Nat → Nat) (v : Fin K → Nat) :
    (n : Nat) → n < K → Nat
  | 0, hn => v ⟨0, hn⟩
  | n + 1, hn => op (foldCuts op v n (by omega)) (v ⟨n + 1, hn⟩)

def maxOnFin {K : Nat} (v : Fin K → Nat) (hK : 0 < K) : Nat :=
  foldCuts max v (K - 1) (by omega)

def minOnFin {K : Nat} (v : Fin K → Nat) (hK : 0 < K) : Nat :=
  foldCuts min v (K - 1) (by omega)

private theorem maxOnFin_upper {K : Nat} (v : Fin K → Nat) (hK : 0 < K)
    (t : Nat) (hv : ∀ j, v j ≤ t) : maxOnFin v hK ≤ t := by
  have h : ∀ (n : Nat) (hn : n < K), foldCuts max v n hn ≤ t := by
    intro n
    induction n with
    | zero => intro hn; exact hv _
    | succ n ih =>
      intro hn
      have hl := ih (by omega : n < K)
      have hr := hv ⟨n + 1, hn⟩
      rw [foldCuts]
      omega
  exact h _ _

private theorem maxOnFin_member {K : Nat} (v : Fin K → Nat) (hK : 0 < K)
    (j : Fin K) : v j ≤ maxOnFin v hK := by
  have h : ∀ (n : Nat) (hn : n < K), j.val ≤ n → v j ≤ foldCuts max v n hn := by
    intro n
    induction n with
    | zero =>
      intro hn hj
      have h0 : j.val = 0 := by omega
      have e : j = ⟨0, hn⟩ := Fin.ext h0
      rw [e]
      exact Nat.le_refl _
    | succ n ih =>
      intro hn hj
      rw [foldCuts]
      by_cases e : j.val = n + 1
      · have he : j = ⟨n + 1, hn⟩ := Fin.ext e
        rw [he]
        exact Nat.le_max_right _ _
      · exact Nat.le_trans (ih (by omega) (by omega)) (Nat.le_max_left _ _)
  exact h _ _ (by have := j.isLt; omega)

private theorem complementary_extrema {K : Nat} (x y : Fin K → Nat) (hK : 0 < K)
    (total : Nat) (hxy : ∀ j, x j + y j = total) :
    maxOnFin x hK + minOnFin y hK = total := by
  have h : ∀ (n : Nat) (hn : n < K),
      foldCuts max x n hn + foldCuts min y n hn = total := by
    intro n
    induction n with
    | zero => intro hn; exact hxy _
    | succ n ih =>
      intro hn
      have hl := ih (by omega : n < K)
      have hr := hxy ⟨n + 1, hn⟩
      simp only [foldCuts]
      omega
  exact h _ _

def maxPlusFloor {K : Nat} (alphas durs : Fin K → Nat) (hK : 0 < K) : Nat :=
  maxOnFin (fun j => prefixSum alphas j + suffixSum durs j) hK

def maxOverlappable {K : Nat} (alphas durs : Fin K → Nat) (hK : 0 < K) : Nat :=
  minOnFin (fun j => strictSuffixSum alphas j + strictPrefixSum durs j) hK

structure SerialLaunchTrace (K : Nat) (alphas durs : Fin K → Nat) where
  issueDone : Fin K → Nat
  start : Fin K → Nat
  finish : Fin K → Nat
  T : Nat
  hostFirst : ∀ h : 0 < K, alphas ⟨0, h⟩ ≤ issueDone ⟨0, h⟩
  hostNext : ∀ (n : Nat) (h : n + 1 < K),
    issueDone ⟨n, by omega⟩ + alphas ⟨n + 1, h⟩ ≤ issueDone ⟨n + 1, h⟩
  ready : ∀ i, issueDone i ≤ start i
  streamNext : ∀ (n : Nat) (h : n + 1 < K), finish ⟨n, by omega⟩ ≤ start ⟨n + 1, h⟩
  duration : ∀ i, start i + durs i ≤ finish i
  doneBy : ∀ i, finish i ≤ T

private theorem serial_prefix_ready {K : Nat} {a d : Fin K → Nat}
    (tr : SerialLaunchTrace K a d) (j : Fin K) : prefixSum a j ≤ tr.issueDone j := by
  have h : ∀ (n : Nat) (hn : n < K), launchSumBefore a (n + 1) ≤ tr.issueDone ⟨n, hn⟩ := by
    intro n
    induction n with
    | zero =>
      intro hn
      rw [launchSum_step a hn]
      simpa only [launchSumBefore, Nat.zero_add] using tr.hostFirst hn
    | succ n ih =>
      intro hn
      have hp := ih (by omega : n < K)
      have hs := tr.hostNext n hn
      rw [launchSum_step a hn]
      omega
  exact h j.val j.isLt

theorem serial_chain_max_plus_lower_bound {K : Nat} {alphas durs : Fin K → Nat}
    (tr : SerialLaunchTrace K alphas durs) (hK : 0 < K) (j : Fin K) :
    prefixSum alphas j + suffixSum durs j ≤ tr.finish ⟨K - 1, by omega⟩ ∧
      tr.finish ⟨K - 1, by omega⟩ ≤ tr.T := by
  have hj := j.isLt
  have hbase : prefixSum alphas j + launchSumBefore durs (j.val + 1) ≤
      tr.finish j + launchSumBefore durs j.val := by
    have hp := serial_prefix_ready tr j
    have hr := tr.ready j
    have hd := tr.duration j
    rw [launchSum_step durs hj]
    have hdj : durs ⟨j.val, hj⟩ = durs j := congrArg durs (Fin.ext rfl)
    rw [hdj]
    omega
  have hprop : ∀ n, j.val ≤ n → ∀ hn : n < K,
      prefixSum alphas j + launchSumBefore durs (n + 1) ≤
        tr.finish ⟨n, hn⟩ + launchSumBefore durs j.val := by
    intro n hle
    induction hle with
    | refl => intro hn; exact hbase
    | @step n _ ih =>
      intro hn
      have hn' : n + 1 < K := hn
      change prefixSum alphas j + launchSumBefore durs ((n + 1) + 1) ≤
        tr.finish ⟨n + 1, hn'⟩ + launchSumBefore durs j.val
      have hp := ih (by omega : n < K)
      have hs := tr.streamNext n hn'
      have hd := tr.duration ⟨n + 1, hn'⟩
      have hstep : launchSumBefore durs ((n + 1) + 1) =
          launchSumBefore durs (n + 1) + durs ⟨n + 1, hn'⟩ := launchSum_step durs hn'
      rw [hstep]
      omega
  have h := hprop (K - 1) (by omega) (by omega)
  have he : K - 1 + 1 = K := by omega
  rw [he] at h
  have hm := launchSum_mono durs (Nat.le_of_lt hj)
  refine ⟨?_, tr.doneBy _⟩
  unfold suffixSum sumFin strictPrefixSum
  omega

theorem serial_chain_max_plus_overlap_bound {K : Nat} {alphas durs : Fin K → Nat}
    (tr : SerialLaunchTrace K alphas durs) (hK : 0 < K) :
    maxPlusFloor alphas durs hK ≤ tr.finish ⟨K - 1, by omega⟩ ∧
      tr.finish ⟨K - 1, by omega⟩ ≤ tr.T :=
  ⟨maxOnFin_upper _ hK _ (fun j => (serial_chain_max_plus_lower_bound tr hK j).1),
    tr.doneBy _⟩

theorem serial_chain_exact_overlap_duality {K : Nat} {alphas durs : Fin K → Nat}
    (tr : SerialLaunchTrace K alphas durs) (hK : 0 < K) :
    maxPlusFloor alphas durs hK + maxOverlappable alphas durs hK =
        sumFin K alphas + sumFin K durs ∧
      sumFin K durs + sumFin K alphas - maxOverlappable alphas durs hK ≤
        tr.finish ⟨K - 1, by omega⟩ := by
  have he : maxPlusFloor alphas durs hK + maxOverlappable alphas durs hK =
      sumFin K alphas + sumFin K durs := by
    apply complementary_extrema
    intro j
    have ha := launchSum_mono alphas (show j.val + 1 ≤ K from j.isLt)
    have hd := launchSum_mono durs (Nat.le_of_lt j.isLt)
    change (launchSumBefore alphas (j.val + 1) +
          (launchSumBefore durs K - launchSumBefore durs j.val)) +
        ((launchSumBefore alphas K - launchSumBefore alphas (j.val + 1)) +
          launchSumBefore durs j.val) =
        launchSumBefore alphas K + launchSumBefore durs K
    omega
  have hb := (serial_chain_max_plus_overlap_bound tr hK).1
  exact ⟨he, by omega⟩

def graphLaunchCosts {K : Nat} (alphaGraph alphaHw : Nat) (i : Fin K) : Nat :=
  if i.val = 0 then alphaGraph else alphaHw

private theorem graph_prefix {K : Nat} (g hw : Nat) (j : Fin K) :
    prefixSum (graphLaunchCosts g hw) j = g + j.val * hw := by
  have h : ∀ (n : Nat) (hn : n < K),
      launchSumBefore (graphLaunchCosts (K := K) g hw) (n + 1) = g + n * hw := by
    intro n
    induction n with
    | zero =>
      intro hn
      rw [launchSum_step _ hn]
      simp [launchSumBefore, graphLaunchCosts]
    | succ n ih =>
      intro hn
      rw [launchSum_step _ hn, ih (by omega)]
      simp [graphLaunchCosts, Nat.succ_mul, Nat.add_assoc]
  exact h j.val j.isLt

private theorem constant_sum_before {K : Nat} (c : Nat) :
    ∀ n, n ≤ K → launchSumBefore (fun _ : Fin K => c) n = n * c := by
  intro n
  induction n with
  | zero => intro _; simp [launchSumBefore]
  | succ n ih =>
    intro hn
    rw [launchSum_step _ (by omega : n < K), ih (by omega), Nat.succ_mul]

private theorem constant_suffix {K : Nat} (d : Nat) (j : Fin K) :
    suffixSum (fun _ : Fin K => d) j = (K - j.val) * d := by
  unfold suffixSum sumFin strictPrefixSum
  rw [constant_sum_before d K (Nat.le_refl _),
    constant_sum_before d j.val (Nat.le_of_lt j.isLt), Nat.sub_mul]

private theorem graph_max_formula {K : Nat} (g hw : Nat) (durs : Fin K → Nat)
    (hK : 0 < K) :
    maxPlusFloor (graphLaunchCosts g hw) durs hK =
      maxOnFin (fun j => g + j.val * hw + suffixSum durs j) hK := by
  exact congrArg (fun f : Fin K → Nat => maxOnFin f hK)
    (funext fun j => congrArg (fun t => t + suffixSum durs j) (graph_prefix g hw j))

private theorem homogeneous_graph_floor {K : Nat} (g hw d : Nat) (hK : 0 < K) :
    maxPlusFloor (graphLaunchCosts g hw) (fun _ : Fin K => d) hK =
      g + (K - 1) * max hw d + d := by
  rw [graph_max_formula]
  let cut := fun j : Fin K => g + j.val * hw + suffixSum (fun _ : Fin K => d) j
  change maxOnFin cut hK = _
  apply Nat.le_antisymm
  · apply maxOnFin_upper
    intro j
    have hj := j.isLt
    have hsplit : K - j.val = (K - 1 - j.val) + 1 := by omega
    have hcount : j.val + (K - 1 - j.val) = K - 1 := by omega
    have ha := Nat.mul_le_mul_left j.val (Nat.le_max_left hw d)
    have hd := Nat.mul_le_mul_left (K - 1 - j.val) (Nat.le_max_right hw d)
    have he : j.val * max hw d + (K - 1 - j.val) * max hw d =
        (K - 1) * max hw d := by rw [← Nat.add_mul, hcount]
    change g + j.val * hw + suffixSum (fun _ : Fin K => d) j ≤ _
    rw [constant_suffix, hsplit, Nat.succ_mul]
    omega
  · by_cases h : hw ≤ d
    · have hz := maxOnFin_member cut hK (⟨0, hK⟩ : Fin K)
      change g + 0 * hw + suffixSum (fun _ : Fin K => d) ⟨0, hK⟩ ≤ _ at hz
      rw [constant_suffix] at hz
      simp only [Nat.zero_mul, Nat.add_zero, Nat.sub_zero] at hz
      have he : K * d = (K - 1) * d + d := by
        have e : K - 1 + 1 = K := by omega
        calc
          K * d = (K - 1 + 1) * d := congrArg (fun t => t * d) e.symm
          _ = _ := Nat.succ_mul _ _
      rw [Nat.max_eq_right h]
      omega
    · let last : Fin K := ⟨K - 1, by omega⟩
      have hz := maxOnFin_member cut hK last
      change g + (K - 1) * hw + suffixSum (fun _ : Fin K => d) last ≤ _ at hz
      rw [constant_suffix] at hz
      have he : K - last.val = 1 := by dsimp [last]; omega
      rw [he, Nat.one_mul] at hz
      rw [Nat.max_eq_left (by omega : d ≤ hw)]
      exact hz

private theorem uniform_launch_costs {K : Nat} (a : Nat) :
    (fun _ : Fin K => a) = graphLaunchCosts a a := by
  funext i
  simp [graphLaunchCosts]

theorem homogeneous_serial_chain_floor {K : Nat} {alphas durs : Fin K → Nat}
    (tr : SerialLaunchTrace K alphas durs) (hK : 0 < K) (alpha d : Nat)
    (ha : ∀ i, alphas i = alpha) (hd : ∀ i, durs i = d) :
    alpha + (K - 1) * max alpha d + d ≤ tr.finish ⟨K - 1, by omega⟩ := by
  have hb := (serial_chain_max_plus_overlap_bound tr hK).1
  have he : maxPlusFloor alphas durs hK = alpha + (K - 1) * max alpha d + d := by
    rw [show alphas = (fun _ => alpha) from funext ha,
      show durs = (fun _ => d) from funext hd, uniform_launch_costs]
    exact homogeneous_graph_floor alpha alpha d hK
  rwa [he] at hb

private def bufferedDur (i : Fin 3) : Nat := if i.val = 0 then 20 else 2

private def bufferedStart (i : Fin 3) : Nat :=
  if i.val = 0 then 10 else if i.val = 1 then 30 else 32

private def bufferedFinish (i : Fin 3) : Nat :=
  if i.val = 0 then 30 else if i.val = 1 then 32 else 34

private def bufferedTrace : SerialLaunchTrace 3 (fun _ => 10) bufferedDur where
  issueDone i := (i.val + 1) * 10
  start := bufferedStart
  finish := bufferedFinish
  T := 34
  hostFirst := by intro _; exact Nat.le_refl 10
  hostNext := by intro n hn; dsimp; omega
  ready := by
    intro i
    have hi := i.isLt
    simp only [bufferedStart]
    split <;> (repeat' split) <;> omega
  streamNext := by
    intro n hn
    simp only [bufferedStart, bufferedFinish]
    split <;> (repeat' split) <;> omega
  duration := by
    intro i
    simp only [bufferedStart, bufferedFinish, bufferedDur]
    split <;> (repeat' split) <;> omega
  doneBy := by
    intro i
    simp only [bufferedFinish]
    split <;> (repeat' split) <;> omega

theorem heterogeneous_buffering_counterexample :
    ∃ tr : SerialLaunchTrace 3 (fun _ => 10)
        (fun i => if i.val = 0 then 20 else 2),
      tr.T = 34 ∧ tr.finish ⟨2, by decide⟩ = 34 ∧
      maxPlusFloor (fun _ : Fin 3 => 10)
          (fun i => if i.val = 0 then 20 else 2) (by decide) = 34 ∧
      10 + max 10 20 + max 10 2 + 2 = 42 ∧ 34 < 42 := by
  refine ⟨bufferedTrace, rfl, rfl, ?_, ?_, ?_⟩ <;> decide

theorem cuda_graph_launch_reduction_ceiling {K : Nat}
    (alphaGraph alphaHw minDur : Nat) (durs : Fin K → Nat) (hK : 0 < K)
    (tr : SerialLaunchTrace K (graphLaunchCosts alphaGraph alphaHw) durs)
    (hm : ∀ i, minDur ≤ durs i) :
    alphaGraph + (K - 1) * alphaHw + minDur ≤ tr.T ∧
      maxOnFin (fun j => alphaGraph + j.val * alphaHw + suffixSum durs j) hK ≤ tr.T := by
  let last : Fin K := ⟨K - 1, by omega⟩
  have hp := serial_prefix_ready tr last
  rw [graph_prefix] at hp
  have hr := tr.ready last
  have hd := tr.duration last
  have ht := tr.doneBy last
  have hmin := hm last
  have hl : last.val = K - 1 := rfl
  rw [hl] at hp
  have hb := serial_chain_max_plus_overlap_bound tr hK
  have hmax := Nat.le_trans hb.1 hb.2
  rw [graph_max_formula] at hmax
  exact ⟨by omega, hmax⟩

/-- The queue serializes graph submissions. With no dependency between two graphs,
    the next host submission can proceed during execution of the preceding graph. -/
theorem cuda_graph_multi_submission_ceiling {G : Nat} (graphs : LaunchDAGTrace G)
    (hG : 0 < G) (alphaGraph minDur : Nat) (ha : graphs.alpha = alphaGraph)
    (hm : ∀ g, minDur ≤ graphs.dur g) : G * alphaGraph + minDur ≤ graphs.T := by
  simpa only [ha] using launch_dag_host_and_tail_lower_bound graphs hG minDur hm

theorem cuda_graph_zero_speedup_when_hidden {K : Nat} (hK : 0 < K)
    (alphaEager alphaGraph d : Nat) (hhidden : alphaEager ≤ d)
    (hsame : alphaGraph = alphaEager) :
    maxPlusFloor (fun _ : Fin K => alphaEager) (fun _ => d) hK = alphaEager + K * d ∧
      alphaEager + K * d =
        maxPlusFloor (graphLaunchCosts alphaGraph 0) (fun _ : Fin K => d) hK := by
  subst alphaGraph
  have he : (K - 1) * d + d = K * d := by
    calc
      (K - 1) * d + d = (K - 1 + 1) * d := (Nat.succ_mul _ _).symm
      _ = K * d := congrArg (fun t => t * d) (by omega)
  constructor
  · rw [uniform_launch_costs, homogeneous_graph_floor, Nat.max_eq_right hhidden,
      Nat.add_assoc, he]
  · rw [homogeneous_graph_floor, Nat.max_eq_right (Nat.zero_le d), Nat.add_assoc, he]

theorem cuda_graph_decode_witness :
    maxPlusFloor (fun _ : Fin 100 => 10) (fun _ => 2) (by decide) = 1002 ∧
    maxPlusFloor (graphLaunchCosts 10 1) (fun _ : Fin 100 => 2) (by decide) = 210 ∧
    4 * 210 < 1002 ∧
    maxPlusFloor (fun _ : Fin 100 => 10) (fun _ => 20) (by decide) = 2010 ∧
    maxPlusFloor (graphLaunchCosts 10 0) (fun _ : Fin 100 => 20) (by decide) = 2010 := by
  constructor
  · rw [uniform_launch_costs, homogeneous_graph_floor]; decide
  constructor
  · rw [homogeneous_graph_floor]; decide
  constructor
  · decide
  constructor
  · rw [uniform_launch_costs, homogeneous_graph_floor]; decide
  · rw [homogeneous_graph_floor]; decide

#print axioms leastUpTo_properties
#print axioms precision_pow_cap
#print axioms precision_scale_cap
#print axioms precision_unit_antitone
#print axioms precision_den_pos
#print axioms precision_div_times
#print axioms precision_unit_le_eps
#print axioms precision_den_feasible
#print axioms minPrecision_spec
#print axioms min_bitwidth_lower_bound
#print axioms unavoidable_hbm_traffic_floor
#print axioms precision_bandwidth_pareto_nondominated
#print axioms dualFrom_le_member
#print axioms layerDual_le_member
#print axioms layer_selection_sum
#print axioms mixed_precision_lagrangian_pareto_floor
#print axioms launchSum_step
#print axioms launchSum_mono
#print axioms host_queue_issue_lower_bound
#print axioms launch_dag_host_and_tail_lower_bound
#print axioms chain_from_start
#print axioms launch_dag_crit_path_plus_launch_lower_bound
#print axioms launch_hidden_multistream_makespan_bound
#print axioms barrier_epoch_launch_makespan_bound
#print axioms maxOnFin_upper
#print axioms maxOnFin_member
#print axioms complementary_extrema
#print axioms serial_prefix_ready
#print axioms serial_chain_max_plus_lower_bound
#print axioms serial_chain_max_plus_overlap_bound
#print axioms serial_chain_exact_overlap_duality
#print axioms graph_prefix
#print axioms constant_sum_before
#print axioms constant_suffix
#print axioms graph_max_formula
#print axioms homogeneous_graph_floor
#print axioms uniform_launch_costs
#print axioms homogeneous_serial_chain_floor
#print axioms heterogeneous_buffering_counterexample
#print axioms cuda_graph_launch_reduction_ceiling
#print axioms cuda_graph_multi_submission_ceiling
#print axioms cuda_graph_zero_speedup_when_hidden
#print axioms cuda_graph_decode_witness


#print axioms higham_tree_roundoff_bound
#print axioms higham_linear_gamma_bound
#print axioms ceilLog2_covers
#print axioms ceilLog2_pow_two
#print axioms tree_strictly_tighter_than_sequential
#print axioms seqTree_spec
#print axioms balancedTree_spec
#print axioms balancedTree_power_depth
#print axioms blockedTree_spec
#print axioms higham_tree_bound_sharp_witness
#print axioms fp16_tree_and_sequential_witness
#print axioms quantization_midpoint_error_lower_bound
#print axioms errFloor_strictly_decreasing

end PerfRuler.RoundoffLaunch
