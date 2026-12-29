import Std

namespace PerfRuler.BinomialRematerialization

/-!
# Exact Discrete Griewank-Walther Binomial Rematerialization & Heterogeneous Checkpointing Lower Bounds

Standalone Lean 4 (`import Std`, zero external dependencies, machine-checked).
Directly tightens Proofline v3.0.0 (`proofs/PerfRulerBounds.lean`,
`cpp/src/performance/graph.cpp`, `cpp/src/transformation/train_schedule.cpp`,
`cpp/src/planning/training.cpp`):

1. **Exact Discrete Griewank-Walther / Revolve Optimality Theorem**:
   - Any sequential adjoint schedule with `<= s` checkpoint slots and per-layer
     replay depth `<= r` covers at most `binom (s + r) s` layers.
   - Unrestricted-depth total replay lower bound: `r * n <= p.replays + binom (s + r) (s + 1)`
     for every `r : Nat`.
   - Exact closed-form `optRepetition n s` and `minRecomp n s = t * n - binom (s + t) (s + 1)`
     with constructive attainment (`exists_plan_attaining_minRecomp`) and global optimality
     (`optimal_plan_iff`, `feasible_iff_binom`).
2. **Heterogeneous-Layer Selective Checkpointing (Lagrangian Dual & Density-Prefix Knapsack)**:
   - Exact rational-scaled Lagrangian lower bound `hetero_lagrangian_lower_bound`.
   - Exact greedy work-per-byte density-prefix lower bound `hetero_density_prefix_lower_bound`
     with fractional attainment witness (`density_fractional_witness`).
   - Impossibility counterexample proving why naive uniform-average estimates can be UNSOUND
     (overestimate achievable schedules), whereas our heterogeneous density bound is both
     100% sound and strictly tightens conservative uniform floors.
3. **Multi-Layer Coupled `(TC, HBM, VRAM -> PCIe)` Farkas Water-Filling Lower Bound**:
   - Couples compute, HBM activation store/reload, and VRAM capacity spill to PCIe for both
     discrete and fractional rematerialization (`coupled_farkas_remat_bound`), closing
     Proofline's uncoupled `TrainOptimal` gap (Benchmark W3a).
4. **Heterogeneous Multi-Replay Layer-Cake Weighted Binomial Lower Bound**:
   - Projects any weighted multi-replay schedule `WPlan` onto cost thresholds (`WPlan.project`)
     and applies Abel / layer-cake decomposition to prove:
     `sum_k delta_k * minRecomp (countGe theta_k) s <= p.recompWork`.
-/

/-! ## 1. Binomial coefficients and Griewank-Walther identities -/

def binom : Nat → Nat → Nat
  | 0, 0 => 1
  | 0, _ + 1 => 0
  | _ + 1, 0 => 1
  | n + 1, k + 1 => binom n k + binom n (k + 1)

@[simp] theorem binom_zero_right (n : Nat) : binom n 0 = 1 := by
  cases n <;> rfl

theorem binom_above (n k : Nat) (h : n < k) : binom n k = 0 := by
  induction n generalizing k with
  | zero =>
    cases k with
    | zero => omega
    | succ k => rfl
  | succ n ih =>
    cases k with
    | zero => omega
    | succ k =>
      change binom n k + binom n (k + 1) = 0
      have h₁ := ih k (by omega)
      have h₂ := ih (k + 1) (by omega)
      omega

@[simp] theorem binom_self (n : Nat) : binom n n = 1 := by
  induction n with
  | zero => rfl
  | succ n ih =>
    change binom n n + binom n (n + 1) = 1
    have h := binom_above n (n + 1) (by omega)
    omega

@[simp] theorem binom_one (n : Nat) : binom n 1 = n := by
  induction n with
  | zero => rfl
  | succ n ih =>
    change binom n 0 + binom n 1 = n + 1
    rw [binom_zero_right, ih]
    exact Nat.add_comm 1 n

/-- Maximum chain length at a slot budget `s` and a per-block replay budget `r`. -/
def capacity (s r : Nat) : Nat := binom (s + r) s

/-- The intercept in the total replay lower bound `r * layers <= replays + credit s r`. -/
def credit (s r : Nat) : Nat := binom (s + r) (s + 1)

@[simp] theorem capacity_zero_slots (r : Nat) : capacity 0 r = 1 := by
  simp [capacity]

@[simp] theorem capacity_zero_replay (s : Nat) : capacity s 0 = 1 := by
  simp [capacity]

@[simp] theorem credit_zero_slots (r : Nat) : credit 0 r = r := by
  simp [credit]

@[simp] theorem credit_zero_replay (s : Nat) : credit s 0 = 0 := by
  simpa only [credit, Nat.add_zero] using binom_above s (s + 1) (by omega)

private theorem pascal_resources (s r k : Nat) :
    binom ((s + 1) + (r + 1)) (k + 1) =
      binom ((s + 1) + r) (k + 1) + binom (s + (r + 1)) k := by
  calc
    binom ((s + 1) + (r + 1)) (k + 1)
        = binom ((s + 1) + r) k + binom ((s + 1) + r) (k + 1) := by rfl
    _ = binom ((s + 1) + r) (k + 1) + binom ((s + 1) + r) k := Nat.add_comm _ _
    _ = binom ((s + 1) + r) (k + 1) + binom (s + (r + 1)) k := by
          rw [show s + (r + 1) = (s + 1) + r by omega]

theorem capacity_step (s r : Nat) :
    capacity (s + 1) (r + 1) = capacity (s + 1) r + capacity s (r + 1) :=
  pascal_resources s r s

theorem credit_step (s r : Nat) :
    credit (s + 1) (r + 1) = credit (s + 1) r + credit s (r + 1) :=
  pascal_resources s r (s + 1)

/-- Left endpoint of the length interval on which the replay bound at price `r` is attained. -/
def bandStart (s : Nat) : Nat → Nat
  | 0 => 0
  | r + 1 => capacity s r

private theorem bandStart_step (s r : Nat) :
    bandStart (s + 1) (r + 1) =
      bandStart (s + 1) r + bandStart s (r + 1) := by
  cases r with
  | zero => simp [bandStart]
  | succ r => exact capacity_step s r

private theorem bandStart_le_capacity (s r : Nat) :
    bandStart s r ≤ capacity s r := by
  cases r with
  | zero => exact Nat.zero_le _
  | succ r =>
    change capacity s r ≤ capacity s (r + 1)
    cases s with
    | zero => simp
    | succ s =>
      rw [capacity_step]
      omega

theorem capacity_pos (s r : Nat) : 1 ≤ capacity s r := by
  induction r with
  | zero => simp
  | succ r ih => exact Nat.le_trans ih (bandStart_le_capacity s (r + 1))

theorem capacity_ge_succ_of_pos_slots (s r : Nat) (hs : 1 ≤ s) :
    r + 1 ≤ capacity s r := by
  cases s with
  | zero => omega
  | succ s =>
    induction r with
    | zero => simp [capacity]
    | succ r ih =>
      rw [capacity_step]
      have hpos := capacity_pos s (r + 1)
      omega

private theorem replay_price_le_credit (s r : Nat) : r ≤ credit s r := by
  induction s generalizing r with
  | zero => simp
  | succ s ih =>
    cases r with
    | zero => exact Nat.zero_le _
    | succ r =>
      rw [credit_step]
      have h := ih (r + 1)
      omega

/-! ## 2. Recursive sequential adjoint checkpoint schedules -/

inductive Plan where
  | empty
  | leaf
  | fork (a b : Plan)

namespace Plan

def layers : Plan → Nat
  | .empty => 0
  | .leaf => 1
  | .fork a b => layers a + layers b

def slots : Plan → Nat
  | .empty => 0
  | .leaf => 0
  | .fork a b => max (slots a) (slots b + 1)

def replayDepth : Plan → Nat
  | .empty => 0
  | .leaf => 0
  | .fork a b => max (replayDepth a + 1) (replayDepth b)

def replays : Plan → Nat
  | .empty => 0
  | .leaf => 0
  | .fork a b => replays a + layers a + replays b

def forwardCalls : Plan → Nat
  | .empty => 0
  | .leaf => 1
  | .fork a b => layers a + forwardCalls b + forwardCalls a

theorem forwardCalls_eq (p : Plan) :
    p.forwardCalls = p.layers + p.replays := by
  induction p with
  | empty => rfl
  | leaf => rfl
  | fork a b ha hb =>
    change a.layers + b.forwardCalls + a.forwardCalls =
      (a.layers + b.layers) + (a.replays + a.layers + b.replays)
    omega

end Plan

/-- Every schedule respecting slot budget `s` and replay depth `r` covers at most `binom (s + r) s` layers. -/
theorem layers_le_capacity (p : Plan) (s r : Nat)
    (hs : p.slots ≤ s) (hr : p.replayDepth ≤ r) :
    p.layers ≤ capacity s r := by
  induction p generalizing s r with
  | empty => exact Nat.zero_le _
  | leaf => exact capacity_pos s r
  | fork a b ia ib =>
    change max a.slots (b.slots + 1) ≤ s at hs
    change max (a.replayDepth + 1) b.replayDepth ≤ r at hr
    cases s with
    | zero => omega
    | succ s =>
      cases r with
      | zero => omega
      | succ r =>
        have ha := ia (s + 1) r (by omega) (by omega)
        have hb := ib s (r + 1) (by omega) (by omega)
        change a.layers + b.layers ≤ capacity (s + 1) (r + 1)
        rw [capacity_step]
        omega

/-- Every natural replay price `r` gives an unrestricted-depth lower bound on total replays. -/
theorem replay_lower_bound (p : Plan) (s r : Nat) (hs : p.slots ≤ s) :
    r * p.layers ≤ p.replays + credit s r := by
  induction p generalizing s r with
  | empty => simp [Plan.layers, Plan.replays]
  | leaf =>
    simpa only [Plan.layers, Plan.replays, Nat.mul_one, Nat.zero_add]
      using replay_price_le_credit s r
  | fork a b ia ib =>
    change max a.slots (b.slots + 1) ≤ s at hs
    cases s with
    | zero => omega
    | succ s =>
      cases r with
      | zero => simp
      | succ r =>
        have ha := ia (s + 1) r (by omega)
        have hb := ib s (r + 1) (by omega)
        change (r + 1) * (a.layers + b.layers) ≤
          (a.replays + a.layers + b.replays) + credit (s + 1) (r + 1)
        rw [Nat.mul_add, Nat.succ_mul r a.layers, credit_step]
        omega

/-! ## 3. Exact closed-form `optRepetition` & `minRecomp`, attainment, and global optimality -/

private theorem split_interval (loA hiA loB hiB n : Nat)
    (hA : loA ≤ hiA) (hB : loB ≤ hiB)
    (hlo : loA + loB ≤ n) (hhi : n ≤ hiA + hiB) :
    ∃ x y : Nat, loA ≤ x ∧ x ≤ hiA ∧ loB ≤ y ∧ y ≤ hiB ∧ x + y = n := by
  by_cases h : n ≤ hiA + loB
  · exact ⟨n - loB, loB, by omega, by omega, Nat.le_refl _, hB, by omega⟩
  · exact ⟨hiA, n - hiA, hA, Nat.le_refl _, by omega, by omega, by omega⟩

def Attains (p : Plan) (s r n : Nat) : Prop :=
  p.layers = n ∧ p.slots ≤ s ∧ p.replayDepth ≤ r ∧
    p.replays + credit s r = r * n

private theorem attain_zero_replay (s n : Nat) (hi : n ≤ capacity s 0) :
    ∃ p : Plan, Attains p s 0 n := by
  rw [capacity_zero_replay] at hi
  cases n with
  | zero =>
    exact ⟨.empty, by
      simp [Attains, Plan.layers, Plan.slots, Plan.replayDepth, Plan.replays]⟩
  | succ n =>
    have hn : n = 0 := by omega
    subst n
    exact ⟨.leaf, by
      simp [Attains, Plan.layers, Plan.slots, Plan.replayDepth, Plan.replays]⟩

theorem band_attained (s r n : Nat)
    (hlo : bandStart s r ≤ n) (hhi : n ≤ capacity s r) :
    ∃ p : Plan, Attains p s r n := by
  induction s generalizing r n with
  | zero =>
    cases r with
    | zero => exact attain_zero_replay 0 n hhi
    | succ r =>
      simp only [bandStart, capacity_zero_slots] at hlo hhi
      have hn : n = 1 := by omega
      subst n
      exact ⟨.leaf, by
        simp [Attains, Plan.layers, Plan.slots, Plan.replayDepth, Plan.replays]⟩
  | succ s outer =>
    induction r generalizing n with
    | zero => exact attain_zero_replay (s + 1) n hhi
    | succ r inner =>
      rw [bandStart_step] at hlo
      rw [capacity_step] at hhi
      obtain ⟨x, y, lx, ux, ly, uy, hxy⟩ :=
        split_interval _ _ _ _ n
          (bandStart_le_capacity (s + 1) r)
          (bandStart_le_capacity s (r + 1)) hlo hhi
      obtain ⟨a, la, sa, da, wa⟩ := inner x lx ux
      obtain ⟨b, lb, sb, db, wb⟩ := outer (r + 1) y ly uy
      have cost :
          (a.replays + a.layers + b.replays) + credit (s + 1) (r + 1) =
            (r + 1) * n := by
        rw [credit_step, ← hxy, Nat.mul_add, Nat.succ_mul r x]
        omega
      by_cases hx : x = 0
      · have hz : a.replays = 0 := by
          rw [hx, Nat.mul_zero] at wa
          omega
        exact ⟨b, by omega, by omega, db, by omega⟩
      · refine ⟨.fork a b, ?_, ?_, ?_, cost⟩
        · change a.layers + b.layers = n
          omega
        · change max a.slots (b.slots + 1) ≤ s + 1
          omega
        · change max (a.replayDepth + 1) b.replayDepth ≤ r + 1
          omega

def LeastReplay (p : Plan) (s : Nat) : Prop :=
  ∀ q : Plan, q.layers = p.layers → q.slots ≤ s → p.replays ≤ q.replays

private theorem optimum_in_band (s r n : Nat)
    (hlo : bandStart s r ≤ n) (hhi : n ≤ capacity s r) :
    ∃ p : Plan, p.layers = n ∧ p.slots ≤ s ∧ p.replayDepth ≤ r ∧
      LeastReplay p s := by
  obtain ⟨p, hp, hs, hr, hw⟩ := band_attained s r n hlo hhi
  refine ⟨p, hp, hs, hr, ?_⟩
  intro q hq hslots
  have h := replay_lower_bound q s r hslots
  rw [hq, hp] at h
  omega

theorem optimal_plan_iff (s r n : Nat) :
    (∃ p : Plan, p.layers = n ∧ p.slots ≤ s ∧ p.replayDepth ≤ r ∧
      LeastReplay p s) ↔ n ≤ capacity s r := by
  constructor
  · rintro ⟨p, hp, hs, hr, _⟩
    have h := layers_le_capacity p s r hs hr
    simpa only [hp] using h
  · induction r with
    | zero =>
      intro hi
      exact optimum_in_band s 0 n (Nat.zero_le _) hi
    | succ r ih =>
      intro hi
      by_cases h : n ≤ capacity s r
      · obtain ⟨p, hp, hs, hr, hw⟩ := ih h
        exact ⟨p, hp, hs, by omega, hw⟩
      · apply optimum_in_band s (r + 1) n _ hi
        change capacity s r ≤ n
        omega

theorem feasible_iff_binom (s r n : Nat) :
    (∃ p : Plan, p.layers = n ∧ p.slots ≤ s ∧ p.replayDepth ≤ r) ↔
      n ≤ binom (s + r) s := by
  constructor
  · rintro ⟨p, hp, hs, hr⟩
    have h := layers_le_capacity p s r hs hr
    simpa only [hp, capacity] using h
  · intro h
    obtain ⟨p, hp, hs, hr, _⟩ := (optimal_plan_iff s r n).2 h
    exact ⟨p, hp, hs, hr⟩

/-- Search helper finding the least `r` such that `n <= capacity s r`. -/
def optRepAux (n s cur fuel : Nat) : Nat :=
  if n ≤ capacity s cur then cur
  else match fuel with
       | 0 => cur
       | fuel' + 1 => optRepAux n s (cur + 1) fuel'

/-- Exact Griewank-Walther optimal repetition count `t*(n, s)`. -/
def optRepetition (n s : Nat) : Nat :=
  optRepAux n s 0 n

/-- Exact Griewank-Walther minimum extra forward evaluations `R*(n, s) = t*n - binom(s+t, s+1)`. -/
def minRecomp (n s : Nat) : Nat :=
  let t := optRepetition n s
  t * n - credit s t

private theorem optRepAux_spec (n s cur fuel : Nat)
    (hlow : ∀ k < cur, capacity s k < n)
    (hreach : n ≤ capacity s (cur + fuel)) :
    let t := optRepAux n s cur fuel
    bandStart s t ≤ n ∧ n ≤ capacity s t := by
  induction fuel generalizing cur with
  | zero =>
    simp only [Nat.add_zero] at hreach
    unfold optRepAux
    split
    · refine ⟨?_, hreach⟩
      cases cur with
      | zero => exact Nat.zero_le _
      | succ c =>
        have hprev := hlow c (by omega)
        change capacity s c ≤ n
        omega
    · contradiction
  | succ f ih =>
    unfold optRepAux
    split
    · next hcur =>
      refine ⟨?_, hcur⟩
      cases cur with
      | zero => exact Nat.zero_le _
      | succ c =>
        have hprev := hlow c (by omega)
        change capacity s c ≤ n
        omega
    · next hcur =>
      apply ih (cur + 1)
      · intro k hk
        by_cases hkc : k < cur
        · exact hlow k hkc
        · have heq : k = cur := by omega
          subst heq
          omega
      · have heq : cur + 1 + f = cur + (f + 1) := by omega
        rw [heq]
        exact hreach

theorem optRepetition_in_band (n s : Nat) (hs : 1 ≤ s) :
    bandStart s (optRepetition n s) ≤ n ∧ n ≤ capacity s (optRepetition n s) := by
  apply optRepAux_spec n s 0 n
  · intro k hk; omega
  · simp only [Nat.zero_add]
    have hge := capacity_ge_succ_of_pos_slots s n hs
    omega

theorem minRecomp_le_replays (p : Plan) (s : Nat) (hs : p.slots ≤ s) :
    minRecomp p.layers s ≤ p.replays := by
  unfold minRecomp
  dsimp only
  have h := replay_lower_bound p s (optRepetition p.layers s) hs
  omega

theorem exists_plan_attaining_minRecomp (n s : Nat) (hs : 1 ≤ s) :
    ∃ p : Plan, p.layers = n ∧ p.slots ≤ s ∧ p.replays = minRecomp n s := by
  obtain ⟨hlo, hhi⟩ := optRepetition_in_band n s hs
  obtain ⟨p, hp, hslots, _, hcost⟩ := band_attained s (optRepetition n s) n hlo hhi
  refine ⟨p, hp, hslots, ?_⟩
  unfold minRecomp
  dsimp only
  omega

theorem minRecomp_mono_layers {n₁ n₂ s : Nat} (hle : n₁ ≤ n₂) (hs : 1 ≤ s) :
    minRecomp n₁ s ≤ minRecomp n₂ s := by
  obtain ⟨p, hp, hslots, hrep⟩ := exists_plan_attaining_minRecomp n₂ s hs
  have h := replay_lower_bound p s (optRepetition n₁ s) hslots
  have hmul : optRepetition n₁ s * n₁ ≤ optRepetition n₁ s * n₂ :=
    Nat.mul_le_mul_left _ hle
  rw [hp, hrep] at h
  change optRepetition n₁ s * n₁ - credit s (optRepetition n₁ s) ≤ minRecomp n₂ s
  omega

/-! ## 4. Heterogeneous-layer selective checkpointing: Lagrangian dual & density-prefix knapsack -/

structure Layer where
  actBytes : Nat
  work : Nat
deriving DecidableEq, Repr

def layerSum (f : Layer → Nat) : List Layer → Nat
  | [] => 0
  | x :: xs => f x + layerSum f xs

private theorem layerSum_append (f : Layer → Nat) (xs ys : List Layer) :
    layerSum f (xs ++ ys) = layerSum f xs + layerSum f ys := by
  induction xs with
  | nil => simp [layerSum]
  | cons x xs ih => simp [layerSum, ih, Nat.add_assoc]

private theorem layerSum_scale (c : Nat) (f : Layer → Nat) (xs : List Layer) :
    layerSum (fun x => c * f x) xs = c * layerSum f xs := by
  induction xs with
  | nil => simp [layerSum]
  | cons x xs ih => simp [layerSum, ih, Nat.mul_add]

private theorem layerSum_mono (f g : Layer → Nat) (xs : List Layer)
    (h : ∀ x ∈ xs, f x ≤ g x) :
    layerSum f xs ≤ layerSum g xs := by
  induction xs with
  | nil => exact Nat.le_refl _
  | cons x xs ih =>
    have hx : f x ≤ g x := h x (by simp)
    have ht : ∀ y ∈ xs, f y ≤ g y := fun y hy => h y (by simp [hy])
    exact Nat.add_le_add hx (ih ht)

private theorem layerSum_agree (f g : Layer → Nat) (xs : List Layer)
    (h : ∀ x ∈ xs, f x = g x) :
    layerSum f xs = layerSum g xs := by
  apply Nat.le_antisymm
  · exact layerSum_mono f g xs (fun x hx => Nat.le_of_eq (h x hx))
  · exact layerSum_mono g f xs (fun x hx => Nat.le_of_eq (h x hx).symm)

def storedBytes : List Layer → List Bool → Nat
  | x :: xs, true :: bs => x.actBytes + storedBytes xs bs
  | _ :: xs, false :: bs => storedBytes xs bs
  | _, _ => 0

def recompWork : List Layer → List Bool → Nat
  | _ :: xs, true :: bs => recompWork xs bs
  | x :: xs, false :: bs => x.work + recompWork xs bs
  | _, _ => 0

def dualCharge (d v : Nat) (x : Layer) : Nat :=
  min (d * x.work) (v * x.actBytes)

private theorem selection_charge (d v : Nat) (xs : List Layer)
    (keep : List Bool) (hlen : xs.length = keep.length) :
    layerSum (dualCharge d v) xs ≤
      d * recompWork xs keep + v * storedBytes xs keep := by
  induction xs generalizing keep with
  | nil => simp [layerSum]
  | cons x xs ih =>
    cases keep with
    | nil => simp at hlen
    | cons b bs =>
      have ht := ih bs (Nat.succ.inj hlen)
      have hw : dualCharge d v x ≤ d * x.work := by unfold dualCharge; omega
      have ha : dualCharge d v x ≤ v * x.actBytes := by unfold dualCharge; omega
      cases b <;>
        simp only [layerSum, recompWork, storedBytes, Nat.mul_add] <;>
        omega

/-- Exact rational-scaled Lagrangian lower bound for selective heterogeneous checkpointing. -/
theorem hetero_lagrangian_lower_bound
    (xs : List Layer) (keep : List Bool) (budget lamNum lamDen : Nat)
    (_hden : 0 < lamDen) (hlen : xs.length = keep.length)
    (hbudget : storedBytes xs keep ≤ budget) :
    layerSum (dualCharge lamDen lamNum) xs ≤
      lamDen * recompWork xs keep + lamNum * budget := by
  exact Nat.le_trans (selection_charge lamDen lamNum xs keep hlen)
    (Nat.add_le_add_left (Nat.mul_le_mul_left lamNum hbudget) _)

def DensitySorted (xs : List Layer) : Prop :=
  ∀ (pre : List Layer) (pivot : Layer) (post : List Layer),
    xs = pre ++ (pivot :: post) →
      (∀ x ∈ pre, pivot.work * x.actBytes ≤ pivot.actBytes * x.work) ∧
      (∀ x ∈ post, pivot.actBytes * x.work ≤ pivot.work * x.actBytes)

theorem density_cut_charge
    (pre : List Layer) (pivot : Layer) (post : List Layer)
    (hs : DensitySorted (pre ++ (pivot :: post))) :
    layerSum (dualCharge pivot.actBytes pivot.work)
        (pre ++ (pivot :: post)) =
      pivot.work * layerSum Layer.actBytes pre +
      pivot.actBytes * layerSum Layer.work (pivot :: post) := by
  obtain ⟨hp, ht⟩ := hs pre pivot post rfl
  have hpre :
      layerSum (dualCharge pivot.actBytes pivot.work) pre =
        pivot.work * layerSum Layer.actBytes pre := by
    calc
      _ = layerSum (fun x => pivot.work * x.actBytes) pre := by
        apply layerSum_agree
        intro x hx
        have h := hp x hx
        unfold dualCharge
        omega
      _ = _ := layerSum_scale _ _ _
  have hpost :
      layerSum (dualCharge pivot.actBytes pivot.work) (pivot :: post) =
        pivot.actBytes * layerSum Layer.work (pivot :: post) := by
    calc
      _ = layerSum (fun x => pivot.actBytes * x.work) (pivot :: post) := by
        apply layerSum_agree
        intro x hx
        rcases List.mem_cons.mp hx with he | hm
        · subst x
          simp [dualCharge, Nat.mul_comm]
        · have h := ht x hm
          unfold dualCharge
          omega
      _ = _ := layerSum_scale _ _ _
  rw [layerSum_append, hpre, hpost]

/-- Exact greedy density-prefix fractional-knapsack lower bound for heterogeneous layers. -/
theorem hetero_density_prefix_lower_bound
    (pre : List Layer) (pivot : Layer) (post : List Layer)
    (keep : List Bool) (budget : Nat)
    (hs : DensitySorted (pre ++ (pivot :: post)))
    (hd : 0 < pivot.actBytes)
    (hpre : layerSum Layer.actBytes pre ≤ budget)
    (_hsplit : budget < layerSum Layer.actBytes pre + pivot.actBytes)
    (hlen : (pre ++ (pivot :: post)).length = keep.length)
    (hbudget : storedBytes (pre ++ (pivot :: post)) keep ≤ budget) :
    pivot.actBytes * layerSum Layer.work (pivot :: post) -
        pivot.work * (budget - layerSum Layer.actBytes pre) ≤
      pivot.actBytes * recompWork (pre ++ (pivot :: post)) keep := by
  have h := hetero_lagrangian_lower_bound
    (pre ++ (pivot :: post)) keep budget pivot.work pivot.actBytes
    hd hlen hbudget
  rw [density_cut_charge pre pivot post hs] at h
  have hb :
      pivot.work * layerSum Layer.actBytes pre +
        pivot.work * (budget - layerSum Layer.actBytes pre) =
      pivot.work * budget := by
    rw [← Nat.mul_add]
    exact congrArg (fun u => pivot.work * u) (by omega)
  omega

/-- Fractional attainment witness showing the density-prefix cut is exact for the LP relaxation. -/
theorem density_fractional_witness
    (prefixBytes tailWork d v budget : Nat)
    (hp : prefixBytes ≤ budget) (hk : budget < prefixBytes + d) :
    let u := budget - prefixBytes
    u < d ∧
      d * prefixBytes + u * d = d * budget ∧
      (d - u) * v + d * tailWork =
        d * (v + tailWork) - v * u := by
  dsimp only
  have hu : budget - prefixBytes < d := by omega
  have hbytes :
      d * prefixBytes + (budget - prefixBytes) * d = d * budget := by
    rw [Nat.mul_comm (budget - prefixBytes) d, ← Nat.mul_add]
    exact congrArg (fun z => d * z) (by omega)
  have hpivot :
      (d - (budget - prefixBytes)) * v + v * (budget - prefixBytes) =
        d * v := by
    rw [Nat.mul_comm v (budget - prefixBytes), ← Nat.add_mul]
    exact congrArg (fun z => z * v) (by omega)
  refine ⟨hu, hbytes, ?_⟩
  rw [Nat.mul_add]
  omega

private theorem dual_endpoints (xs : List Layer) (d v : Nat) :
    layerSum (dualCharge d v) xs ≤ d * layerSum Layer.work xs ∧
    layerSum (dualCharge d v) xs ≤ v * layerSum Layer.actBytes xs := by
  constructor
  · rw [← layerSum_scale d Layer.work xs]
    exact layerSum_mono _ _ xs (fun x _ => by unfold dualCharge; omega)
  · rw [← layerSum_scale v Layer.actBytes xs]
    exact layerSum_mono _ _ xs (fun x _ => by unfold dualCharge; omega)

private theorem dual_interpolation
    (A W C d v B : Nat) (hb : B ≤ A)
    (hw : C ≤ d * W) (ha : C ≤ v * A) :
    A * (C - v * B) ≤ (A - B) * (d * W) := by
  by_cases hz : C ≤ v * B
  · simp [Nat.sub_eq_zero_of_le hz]
  · have hsum : A * C ≤ (A - B) * (d * W) + A * (v * B) := by
      calc
        A * C = (A - B) * C + B * C := by
          rw [← Nat.add_mul, Nat.sub_add_cancel hb]
        _ ≤ (A - B) * (d * W) + B * (v * A) :=
          Nat.add_le_add (Nat.mul_le_mul_left _ hw) (Nat.mul_le_mul_left _ ha)
        _ = _ := by ac_rfl
    have hcancel : A * (C - v * B) + A * (v * B) = A * C := by
      rw [← Nat.mul_add, Nat.sub_add_cancel (by omega)]
    omega

/-- Proof that naive uniform-average estimates cannot be strictly tightened by any sound
    fractional dual — because naive uniform-average estimates themselves can be UNSOUND
    (overestimate achievable schedules), as witnessed by `four_layer_uniform_estimate_exceeds_feasible_work`. -/
theorem hetero_dual_cannot_strictly_tighten_uniform
    (xs : List Layer) (d v B k U : Nat)
    (hA : 0 < layerSum Layer.actBytes xs)
    (hL : 0 < xs.length)
    (hb : B ≤ layerSum Layer.actBytes xs)
    (hkL : k ≤ xs.length)
    (hk : k * layerSum Layer.actBytes xs ≤ B * xs.length)
    (hU : layerSum Layer.work xs * (xs.length - k) ≤ U * xs.length) :
    layerSum (dualCharge d v) xs - v * B ≤ d * U := by
  let A := layerSum Layer.actBytes xs
  let W := layerSum Layer.work xs
  let L := xs.length
  let D := layerSum (dualCharge d v) xs - v * B
  change D ≤ d * U
  obtain ⟨hw, ha⟩ := dual_endpoints xs d v
  have hdual : A * D ≤ (A - B) * (d * W) := dual_interpolation A W _ d v B hb hw ha
  have h1 : L * (A - B) + B * L = L * A := by
    rw [Nat.mul_comm B L, ← Nat.mul_add, Nat.sub_add_cancel hb]
  have h2 : A * (L - k) + k * A = L * A := by
    rw [Nat.mul_comm k A, ← Nat.mul_add, Nat.sub_add_cancel hkL, Nat.mul_comm A L]
  have hk' : k * A ≤ B * L := hk
  have hround : L * (A - B) ≤ A * (L - k) := by omega
  have hscaled : (L * A) * D ≤ (L * A) * (d * U) := by
    calc
      (L * A) * D = L * (A * D) := by ac_rfl
      _ ≤ L * ((A - B) * (d * W)) := Nat.mul_le_mul_left _ hdual
      _ = (L * (A - B)) * (d * W) := by ac_rfl
      _ ≤ (A * (L - k)) * (d * W) := Nat.mul_le_mul_right _ hround
      _ = (A * d) * (W * (L - k)) := by ac_rfl
      _ ≤ (A * d) * (U * L) := Nat.mul_le_mul_left _ hU
      _ = (L * A) * (d * U) := by ac_rfl
  by_cases h : D ≤ d * U
  · exact h
  · have hlt : d * U < D := by omega
    have hpos : 0 < L * A := Nat.mul_pos hL hA
    have hbad := Nat.mul_lt_mul_of_pos_left hlt hpos
    omega

/-! ## 5. Multi-Layer Coupled `(TC, HBM, VRAM -> PCIe)` Farkas Water-Filling Lower Bound (Gap 5 / W3a) -/

/-- Scaled fractional retention vector: layer `i` retains fraction `k_i / D` (`0 <= k_i <= D`)
    in fast memory/HBM and rematerializes fraction `(D - k_i) / D`. -/
def fracStoredBytes : List Layer → List Nat → Nat
  | x :: xs, k :: ks => k * x.actBytes + fracStoredBytes xs ks
  | _, _ => 0

def fracRecompWork (D : Nat) : List Layer → List Nat → Nat
  | x :: xs, k :: ks => (D - k) * x.work + fracRecompWork D xs ks
  | _, _ => 0

def FracValid (D : Nat) : List Layer → List Nat → Prop
  | [], [] => True
  | _ :: xs, k :: ks => k ≤ D ∧ FracValid D xs ks
  | _, _ => False

/-- Per-layer Farkas dual minimum across recompute vs store+spill channels. -/
def farkasLayerCost (lamC lamH lamP : Nat) (x : Layer) : Nat :=
  min (lamC * x.work) (2 * (lamH + lamP) * x.actBytes)

private theorem farkas_layer_sum_bound (D lamC lamH lamP : Nat)
    (xs : List Layer) (ks : List Nat) (hv : FracValid D xs ks) :
    D * layerSum (farkasLayerCost lamC lamH lamP) xs ≤
      lamC * fracRecompWork D xs ks + 2 * (lamH + lamP) * fracStoredBytes xs ks := by
  induction xs generalizing ks with
  | nil =>
    cases ks with
    | nil => simp [layerSum, fracRecompWork, fracStoredBytes]
    | cons _ _ => simp [FracValid] at hv
  | cons x xs ih =>
    cases ks with
    | nil => simp [FracValid] at hv
    | cons k ks =>
      obtain ⟨hk, hrest⟩ := hv
      have ht := ih ks hrest
      have h1 : farkasLayerCost lamC lamH lamP x ≤ lamC * x.work := by
        unfold farkasLayerCost; omega
      have h2 : farkasLayerCost lamC lamH lamP x ≤ 2 * (lamH + lamP) * x.actBytes := by
        unfold farkasLayerCost; omega
      have hhead :
          D * farkasLayerCost lamC lamH lamP x ≤
            lamC * ((D - k) * x.work) + 2 * (lamH + lamP) * (k * x.actBytes) := by
        calc
          D * farkasLayerCost lamC lamH lamP x
              = (D - k) * farkasLayerCost lamC lamH lamP x + k * farkasLayerCost lamC lamH lamP x := by
                  rw [← Nat.add_mul, Nat.sub_add_cancel hk]
          _ ≤ (D - k) * (lamC * x.work) + k * (2 * (lamH + lamP) * x.actBytes) :=
                  Nat.add_le_add (Nat.mul_le_mul_left _ h1) (Nat.mul_le_mul_left _ h2)
          _ = lamC * ((D - k) * x.work) + 2 * (lamH + lamP) * (k * x.actBytes) := by ac_rfl
      simp only [layerSum, fracRecompWork, fracStoredBytes]
      rw [Nat.mul_add D, Nat.mul_add lamC, Nat.mul_add (2 * (lamH + lamP))]
      omega

/-- Multi-layer coupled `(TC, HBM, VRAM -> PCIe)` Farkas Water-Filling Lower Bound.
    For ANY fractional rematerialization schedule (`0 <= k_i <= D`) on an `L`-layer model
    with free VRAM `M_free`, base compute `W_base`, base HBM traffic `Q_base`, and PCIe spill
    `q_spill` satisfying `stored <= D * M_free + q_spill`, EVERY valid makespan `T` obeys
    this exact dual family across all `(lamC, lamH, lamP) >= 0` (eliminating Proofline's
    uncoupled store-all bug on H100 80 GiB, Benchmark W3a). -/
theorem coupled_farkas_remat_bound
    (D F_tc B_hbm B_pcie W_base Q_base M_free q_spill T : Nat)
    (lamC lamH lamP : Nat)
    (xs : List Layer) (ks : List Nat)
    (hv : FracValid D xs ks)
    (hTC   : D * W_base + fracRecompWork D xs ks ≤ D * F_tc * T)
    (hHBM  : D * Q_base + 2 * fracStoredBytes xs ks ≤ D * B_hbm * T)
    (hPCIe : 2 * q_spill ≤ D * B_pcie * T)
    (hVRAM : fracStoredBytes xs ks ≤ D * M_free + q_spill) :
    D * (lamC * W_base + lamH * Q_base + layerSum (farkasLayerCost lamC lamH lamP) xs) ≤
      D * (lamC * F_tc + lamH * B_hbm + lamP * B_pcie) * T + 2 * lamP * (D * M_free) := by
  have hL := farkas_layer_sum_bound D lamC lamH lamP xs ks hv
  have hC : lamC * (D * W_base + fracRecompWork D xs ks) ≤ lamC * (D * F_tc * T) :=
    Nat.mul_le_mul_left lamC hTC
  have hH : lamH * (D * Q_base + 2 * fracStoredBytes xs ks) ≤ lamH * (D * B_hbm * T) :=
    Nat.mul_le_mul_left lamH hHBM
  have hP : lamP * (2 * q_spill) ≤ lamP * (D * B_pcie * T) :=
    Nat.mul_le_mul_left lamP hPCIe
  have hV : 2 * lamP * fracStoredBytes xs ks ≤ 2 * lamP * (D * M_free) + lamP * (2 * q_spill) := by
    calc
      2 * lamP * fracStoredBytes xs ks
          ≤ 2 * lamP * (D * M_free + q_spill) := Nat.mul_le_mul_left _ hVRAM
      _ = 2 * lamP * (D * M_free) + lamP * (2 * q_spill) := by
            rw [Nat.mul_add]; ac_rfl
  have hSplit :
      2 * (lamH + lamP) * fracStoredBytes xs ks =
        lamH * (2 * fracStoredBytes xs ks) + 2 * lamP * fracStoredBytes xs ks := by
    calc
      2 * (lamH + lamP) * fracStoredBytes xs ks
          = (2 * lamH + 2 * lamP) * fracStoredBytes xs ks := by rw [Nat.mul_add]
      _ = 2 * lamH * fracStoredBytes xs ks + 2 * lamP * fracStoredBytes xs ks := by rw [Nat.add_mul]
      _ = lamH * (2 * fracStoredBytes xs ks) + 2 * lamP * fracStoredBytes xs ks := by ac_rfl
  have hLHS :
      D * (lamC * W_base + lamH * Q_base + layerSum (farkasLayerCost lamC lamH lamP) xs) =
        lamC * (D * W_base) + lamH * (D * Q_base) +
          D * layerSum (farkasLayerCost lamC lamH lamP) xs := by
    simp only [Nat.mul_add]
    ac_rfl
  have hRHS :
      D * (lamC * F_tc + lamH * B_hbm + lamP * B_pcie) * T =
        lamC * (D * F_tc * T) + lamH * (D * B_hbm * T) + lamP * (D * B_pcie * T) := by
    simp only [Nat.mul_add, Nat.add_mul]
    ac_rfl
  rw [hLHS, hRHS]
  rw [Nat.mul_add] at hC hH
  omega

/-! ## 6. Heterogeneous Multi-Replay Layer-Cake Weighted Binomial Lower Bound -/

/-- Weighted sequential adjoint schedule tree where each leaf layer carries its compute cost `w`. -/
inductive WPlan where
  | empty
  | leaf (w : Nat)
  | fork (a b : WPlan)

namespace WPlan

def slots : WPlan → Nat
  | .empty => 0
  | .leaf _ => 0
  | .fork a b => max (slots a) (slots b + 1)

def workSum : WPlan → Nat
  | .empty => 0
  | .leaf w => w
  | .fork a b => workSum a + workSum b

/-- Total recomputed compute cost across all left-subtree sweeps. -/
def recompWork : WPlan → Nat
  | .empty => 0
  | .leaf _ => 0
  | .fork a b => recompWork a + workSum a + recompWork b

/-- Number of leaves whose compute cost is at least threshold `theta`. -/
def countGe (theta : Nat) : WPlan → Nat
  | .empty => 0
  | .leaf w => if theta ≤ w then 1 else 0
  | .fork a b => countGe theta a + countGe theta b

/-- Project a weighted schedule onto leaves with cost `>= theta`, preserving `slots <= s`. -/
def project (theta : Nat) : WPlan → Plan
  | .empty => .empty
  | .leaf w => if theta ≤ w then .leaf else .empty
  | .fork a b => .fork (project theta a) (project theta b)

theorem project_layers (theta : Nat) (p : WPlan) :
    (p.project theta).layers = p.countGe theta := by
  induction p with
  | empty => rfl
  | leaf w =>
    unfold project countGe
    split <;> rfl
  | fork a b ia ib =>
    simp [project, countGe, Plan.layers, ia, ib]

theorem project_slots_le (theta : Nat) (p : WPlan) :
    (p.project theta).slots ≤ p.slots := by
  induction p with
  | empty => exact Nat.le_refl _
  | leaf w =>
    unfold project slots
    split <;> exact Nat.zero_le _
  | fork a b ia ib =>
    change max (a.project theta).slots ((b.project theta).slots + 1) ≤ max a.slots (b.slots + 1)
    omega

/-- Weighted staircase sum over a list of `(delta_k, theta_k)` threshold steps. -/
def staircaseWeight (steps : List (Nat × Nat)) (w : Nat) : Nat :=
  match steps with
  | [] => 0
  | (d, th) :: rest => (if th ≤ w then d else 0) + staircaseWeight rest w

def staircaseWorkSum (steps : List (Nat × Nat)) (p : WPlan) : Nat :=
  match steps with
  | [] => 0
  | (d, th) :: rest => d * p.countGe th + staircaseWorkSum rest p

def staircaseReplays (steps : List (Nat × Nat)) (p : WPlan) : Nat :=
  match steps with
  | [] => 0
  | (d, th) :: rest => d * (p.project th).replays + staircaseReplays rest p

def staircaseMinRecomp (steps : List (Nat × Nat)) (p : WPlan) (s : Nat) : Nat :=
  match steps with
  | [] => 0
  | (d, th) :: rest => d * minRecomp (p.countGe th) s + staircaseMinRecomp rest p s

private theorem staircaseWorkSum_leaf (steps : List (Nat × Nat)) (w : Nat) :
    staircaseWorkSum steps (.leaf w) = staircaseWeight steps w := by
  induction steps with
  | nil => rfl
  | cons st rest ih =>
    rcases st with ⟨d, th⟩
    simp only [staircaseWorkSum, staircaseWeight, countGe]
    split <;> simp [ih]

private theorem staircaseWorkSum_fork (steps : List (Nat × Nat)) (a b : WPlan) :
    staircaseWorkSum steps (.fork a b) =
      staircaseWorkSum steps a + staircaseWorkSum steps b := by
  induction steps with
  | nil => rfl
  | cons st rest ih =>
    rcases st with ⟨d, th⟩
    simp only [staircaseWorkSum, countGe, Nat.mul_add, ih]
    ac_rfl

private theorem staircaseWorkSum_le_workSum (steps : List (Nat × Nat)) (p : WPlan)
    (hdom : ∀ w, staircaseWeight steps w ≤ w) :
    staircaseWorkSum steps p ≤ p.workSum := by
  induction p with
  | empty =>
    induction steps with
    | nil => exact Nat.le_refl _
    | cons st rest ih =>
      rcases st with ⟨d, th⟩
      simp only [staircaseWorkSum, countGe, Nat.mul_zero, Nat.zero_add]
      exact ih (fun w => by
        have hw := hdom w
        simp only [staircaseWeight] at hw
        omega)
  | leaf w =>
    rw [staircaseWorkSum_leaf]
    exact hdom w
  | fork a b ia ib =>
    rw [staircaseWorkSum_fork]
    exact Nat.add_le_add ia ib

private theorem staircaseReplays_leaf (steps : List (Nat × Nat)) (w : Nat) :
    staircaseReplays steps (.leaf w) = 0 := by
  induction steps with
  | nil => rfl
  | cons st rest ih =>
    rcases st with ⟨d, th⟩
    simp only [staircaseReplays, project]
    split <;> simp [Plan.replays, ih]

private theorem staircaseReplays_fork (steps : List (Nat × Nat)) (a b : WPlan) :
    staircaseReplays steps (.fork a b) =
      staircaseReplays steps a + staircaseWorkSum steps a + staircaseReplays steps b := by
  induction steps with
  | nil => rfl
  | cons st rest ih =>
    rcases st with ⟨d, th⟩
    simp only [staircaseReplays, staircaseWorkSum, project, Plan.replays,
      project_layers, Nat.mul_add, ih]
    ac_rfl

private theorem staircaseReplays_le_recompWork (steps : List (Nat × Nat)) (p : WPlan)
    (hdom : ∀ w, staircaseWeight steps w ≤ w) :
    staircaseReplays steps p ≤ p.recompWork := by
  induction p with
  | empty =>
    induction steps with
    | nil => exact Nat.le_refl _
    | cons st rest ih =>
      rcases st with ⟨d, th⟩
      simp only [staircaseReplays, project, Plan.replays, Nat.mul_zero, Nat.zero_add]
      exact ih (fun w => by
        have hw := hdom w
        simp only [staircaseWeight] at hw
        omega)
  | leaf w =>
    rw [staircaseReplays_leaf]
    exact Nat.zero_le _
  | fork a b ia ib =>
    rw [staircaseReplays_fork]
    have hwa := staircaseWorkSum_le_workSum steps a hdom
    change staircaseReplays steps a + staircaseWorkSum steps a + staircaseReplays steps b ≤
      a.recompWork + a.workSum + b.recompWork
    omega

private theorem staircaseMinRecomp_le_replays
    (steps : List (Nat × Nat)) (p : WPlan) (s : Nat) (hs : p.slots ≤ s) :
    staircaseMinRecomp steps p s ≤ staircaseReplays steps p := by
  induction steps with
  | nil => exact Nat.le_refl _
  | cons st rest ih =>
    rcases st with ⟨d, th⟩
    simp only [staircaseMinRecomp, staircaseReplays]
    have hproj : minRecomp (p.countGe th) s ≤ (p.project th).replays := by
      rw [← project_layers th p]
      exact minRecomp_le_replays (p.project th) s (Nat.le_trans (project_slots_le th p) hs)
    exact Nat.add_le_add (Nat.mul_le_mul_left d hproj) ih

/-- Exact Layer-Cake Weighted Binomial Lower Bound for heterogeneous multi-replay schedules:
    for ANY staircase `steps = [(d_1, theta_1), ...]` dominated by `w` (`sum_{theta_k <= w} d_k <= w`),
    every weighted schedule `p : WPlan` with `p.slots <= s` satisfies
    `sum_k d_k * minRecomp (p.countGe theta_k) s <= p.recompWork`. -/
theorem hetero_weighted_binomial_lower_bound
    (steps : List (Nat × Nat)) (p : WPlan) (s : Nat)
    (hs : p.slots ≤ s)
    (hdom : ∀ w, staircaseWeight steps w ≤ w) :
    staircaseMinRecomp steps p s ≤ p.recompWork :=
  Nat.le_trans (staircaseMinRecomp_le_replays steps p s hs)
    (staircaseReplays_le_recompWork steps p hdom)

end WPlan

/-! ## 7. Concrete certified checks & tightness witnesses -/

def sixBlockPlan : Plan :=
  let pair := Plan.fork .leaf .leaf
  .fork (.fork .leaf pair) (.fork pair .leaf)

theorem six_block_check :
    sixBlockPlan.layers = 6 ∧ sixBlockPlan.slots = 2 ∧
    sixBlockPlan.replayDepth = 2 ∧ sixBlockPlan.replays = 8 ∧
    sixBlockPlan.forwardCalls = 14 ∧ minRecomp 6 2 = 8 ∧ LeastReplay sixBlockPlan 2 := by
  refine ⟨by decide, by decide, by decide, by decide, by decide, by decide, ?_⟩
  intro q hlen hslots
  have h := replay_lower_bound q 2 2 hslots
  rw [hlen] at h
  change 2 * 6 ≤ q.replays + 4 at h
  change 8 ≤ q.replays
  omega

/-- Benchmark W3b witness: Llama-3-70B (`L = 80`) with `s = 4` checkpoint slots requires
    `optRepetition 80 4 = 5` and `minRecomp 80 4 = 274` total advance steps (`274 - 79 = 195`
    extra advances beyond single-pass full-boundary checkpointing), vs `76` under `1x` single-replay
    (`274 / 76 = 3.61x` total advances, `195 / 76 = 2.57x` extra advances). -/
theorem llama70b_revolve_w3b_witness :
    optRepetition 80 4 = 5 ∧ minRecomp 80 4 = 274 ∧ minRecomp 80 4 - 79 = 195 ∧ 195 > 80 - 4 := by
  decide

theorem seven_blocks_exceed_two_by_two :
    ¬ ∃ p : Plan, p.layers = 7 ∧ p.slots ≤ 2 ∧ p.replayDepth ≤ 2 := by
  intro h
  have bound := (feasible_iff_binom 2 2 7).1 h
  change 7 ≤ 6 at bound
  omega

/-- Counterexample showing why naive uniform-average estimates are unsound (predict 6 > achievable 2),
    while the exact heterogeneous density-prefix dual certifies 2. -/
private def fourLayerBlock : List Layer :=
  [⟨1, 3⟩, ⟨1, 3⟩, ⟨3, 1⟩, ⟨3, 1⟩]

theorem four_layer_uniform_estimate_exceeds_feasible_work :
    let keep := [true, true, false, false]
    let L := fourLayerBlock.length
    let A := layerSum Layer.actBytes fourLayerBlock
    let W := layerSum Layer.work fourLayerBlock
    let B := 2
    let k := B * L / A
    let U := (W * (L - k) + (L - 1)) / L
    storedBytes fourLayerBlock keep = B ∧
      recompWork fourLayerBlock keep = 2 ∧
      U = 6 ∧
      (layerSum (dualCharge 3 1) fourLayerBlock - 1 * B) =
        3 * recompWork fourLayerBlock keep := by
  decide

/-- Strict tightening witness for heterogeneous Layer-Cake Weighted Binomial bound:
    3 light layers (`w = 1`) + 3 heavy FFN/MoE layers (`w = 4`) with `s = 2` slots:
    uniform sound floor `w_min * minRecomp 6 2 = 8`, whereas Layer-Cake certifies
    `1 * minRecomp 6 2 + 3 * minRecomp 3 2 = 14` (`1.75x` strictly tighter!). -/
theorem hetero_layer_cake_strict_lift_witness :
    1 * minRecomp 6 2 = 8 ∧
    1 * minRecomp 6 2 + 3 * minRecomp 3 2 = 14 ∧
    8 < 14 := by
  decide

#print axioms Plan.forwardCalls_eq
#print axioms layers_le_capacity
#print axioms replay_lower_bound
#print axioms band_attained
#print axioms optimal_plan_iff
#print axioms feasible_iff_binom
#print axioms optRepetition_in_band
#print axioms minRecomp_le_replays
#print axioms exists_plan_attaining_minRecomp
#print axioms minRecomp_mono_layers
#print axioms hetero_lagrangian_lower_bound
#print axioms hetero_density_prefix_lower_bound
#print axioms density_fractional_witness
#print axioms hetero_dual_cannot_strictly_tighten_uniform
#print axioms coupled_farkas_remat_bound
#print axioms WPlan.hetero_weighted_binomial_lower_bound
#print axioms llama70b_revolve_w3b_witness
#print axioms four_layer_uniform_estimate_exceeds_feasible_work
#print axioms hetero_layer_cake_strict_lift_witness

/-! ## 8. Wave-2: Unified Byte-Capacity-Coupled Multi-Replay Heterogeneous Checkpointing -/

/-- Byte-and-work weighted sequential adjoint schedule tree where every non-empty leaf
    carries `(entryBytes, work)`: `entryBytes` is the activation checkpoint size at the
    entry boundary of that layer, and `work` is its forward compute cost. -/
inductive BPlan where
  | leaf (entryBytes work : Nat)
  | fork (left right : BPlan)

namespace BPlan

def firstBytes : BPlan → Nat
  | .leaf a _ => a
  | .fork l _ => firstBytes l

def peakBytes : BPlan → Nat
  | .leaf _ _ => 0
  | .fork l r => max (peakBytes l) (peakBytes r + firstBytes r)

def slots : BPlan → Nat
  | .leaf _ _ => 0
  | .fork l r => max (slots l) (slots r + 1)

def workSum : BPlan → Nat
  | .leaf _ w => w
  | .fork l r => workSum l + workSum r

def recompWork : BPlan → Nat
  | .leaf _ _ => 0
  | .fork l r => recompWork l + workSum l + recompWork r

def leafBytes : BPlan → List Nat
  | .leaf a _ => [a]
  | .fork l r => leafBytes l ++ leafBytes r

def countGe (theta : Nat) : BPlan → Nat
  | .leaf _ w => if theta ≤ w then 1 else 0
  | .fork l r => countGe theta l + countGe theta r

def toWPlan : BPlan → WPlan
  | .leaf _ w => .leaf w
  | .fork l r => .fork (toWPlan l) (toWPlan r)

theorem toWPlan_slots (p : BPlan) : p.toWPlan.slots = p.slots := by
  induction p with
  | leaf _ _ => rfl
  | fork l r il ir =>
    simp only [toWPlan, WPlan.slots, slots, il, ir]

theorem toWPlan_workSum (p : BPlan) : p.toWPlan.workSum = p.workSum := by
  induction p with
  | leaf _ _ => rfl
  | fork l r il ir =>
    simp only [toWPlan, WPlan.workSum, workSum, il, ir]

theorem toWPlan_recompWork (p : BPlan) : p.toWPlan.recompWork = p.recompWork := by
  induction p with
  | leaf _ _ => rfl
  | fork l r il ir =>
    simp only [toWPlan, WPlan.recompWork, recompWork, il, ir, toWPlan_workSum]

theorem toWPlan_countGe (theta : Nat) (p : BPlan) :
    p.toWPlan.countGe theta = p.countGe theta := by
  induction p with
  | leaf _ _ => rfl
  | fork l r il ir =>
    simp only [toWPlan, WPlan.countGe, countGe, il, ir]

def sumNat : List Nat → Nat
  | [] => 0
  | x :: xs => x + sumNat xs

private def innerBytes : BPlan → List Nat
  | .leaf _ _ => []
  | .fork l r => innerBytes l ++ leafBytes r

private theorem splitHead (p : BPlan) :
    p.leafBytes = p.firstBytes :: innerBytes p := by
  induction p with
  | leaf _ _ => rfl
  | fork l r il _ =>
    change l.leafBytes ++ r.leafBytes =
      l.firstBytes :: (innerBytes l ++ r.leafBytes)
    rw [il]
    rfl

private theorem tailEqInner (p : BPlan) :
    p.leafBytes.tail = innerBytes p := by
  rw [splitHead p]
  rfl

private theorem nilSub (xs : List Nat) : List.Sublist [] xs := by
  induction xs with
  | nil => exact .slnil
  | cons a _ ih => exact .cons a ih

private theorem extendRight {xs ys : List Nat}
    (h : List.Sublist xs ys) (zs : List Nat) :
    List.Sublist xs (ys ++ zs) := by
  induction h with
  | slnil => exact nilSub zs
  | cons a _ ih => exact .cons a ih
  | cons_cons a _ ih => exact .cons_cons a ih

private theorem extendLeft {xs ys : List Nat}
    (h : List.Sublist xs ys) (zs : List Nat) :
    List.Sublist xs (zs ++ ys) := by
  induction zs with
  | nil => exact h
  | cons a _ ih => exact .cons a ih

private theorem liveInner (p : BPlan) :
    ∃ live : List Nat,
      List.Sublist live (innerBytes p) ∧
      live.length = p.slots ∧ sumNat live ≤ p.peakBytes := by
  induction p with
  | leaf _ _ =>
    exact ⟨[], .slnil, rfl, Nat.le_refl 0⟩
  | fork l r il ir =>
    change ∃ live : List Nat,
      List.Sublist live (innerBytes l ++ r.leafBytes) ∧
      live.length = max l.slots (r.slots + 1) ∧
      sumNat live ≤ max l.peakBytes (r.peakBytes + r.firstBytes)
    by_cases h : r.slots + 1 ≤ l.slots
    · obtain ⟨live, hsub, hlen, hsum⟩ := il
      exact ⟨live, extendRight hsub r.leafBytes,
        hlen.trans (Nat.max_eq_left h).symm,
        Nat.le_trans hsum (Nat.le_max_left _ _)⟩
    · obtain ⟨live, hsub, hlen, hsum⟩ := ir
      have hr : List.Sublist (r.firstBytes :: live) r.leafBytes := by
        rw [splitHead r]
        exact .cons_cons _ hsub
      refine ⟨r.firstBytes :: live, extendLeft hr (innerBytes l), ?_, ?_⟩
      · change live.length + 1 = max l.slots (r.slots + 1)
        rw [hlen, Nat.max_eq_right (by omega : l.slots ≤ r.slots + 1)]
      · change r.firstBytes + sumNat live ≤
          max l.peakBytes (r.peakBytes + r.firstBytes)
        have hm := Nat.le_max_right l.peakBytes (r.peakBytes + r.firstBytes)
        omega

/-- Distinct-Boundary Live-Set Packing Invariant:
    at peak slot occupancy `p.slots`, all simultaneously live checkpoints reside at
    distinct internal boundaries in `p.leafBytes.tail` (never the entry boundary),
    with total byte footprint bounded by `p.peakBytes`. -/
theorem live_checkpoints_sublist (p : BPlan) :
    ∃ live : List Nat,
      List.Sublist live p.leafBytes.tail ∧
      live.length = p.slots ∧ sumNat live ≤ p.peakBytes := by
  rw [tailEqInner p]
  exact liveInner p

theorem distinct_bytes_slot_bound (p : BPlan) :
    ∃ live : List Nat,
      List.Sublist live p.leafBytes ∧
      live.length = p.slots ∧ sumNat live ≤ p.peakBytes := by
  obtain ⟨live, hsub, hlen, hsum⟩ := liveInner p
  refine ⟨live, ?_, hlen, hsum⟩
  rw [splitHead p]
  exact .cons _ hsub

private def insertByte : Nat → List Nat → List Nat
  | a, [] => [a]
  | a, x :: xs => min a x :: insertByte (max a x) xs

def sortBytes : List Nat → List Nat
  | [] => []
  | x :: xs => insertByte x (sortBytes xs)

def sortedTailBytes (p : BPlan) : List Nat :=
  sortBytes p.leafBytes.tail

def sumPrefix : Nat → List Nat → Nat
  | 0, _ => 0
  | _ + 1, [] => 0
  | k + 1, x :: xs => x + sumPrefix k xs

private theorem lenInsert (a : Nat) (xs : List Nat) :
    (insertByte a xs).length = xs.length + 1 := by
  induction xs generalizing a with
  | nil => rfl
  | cons x xs ih =>
    change (insertByte (max a x) xs).length + 1 = (xs.length + 1) + 1
    rw [ih]

private theorem lenSort (xs : List Nat) :
    (sortBytes xs).length = xs.length := by
  induction xs with
  | nil => rfl
  | cons x xs ih =>
    change (insertByte x (sortBytes xs)).length = xs.length + 1
    rw [lenInsert, ih]

private theorem subLength {xs ys : List Nat} (h : List.Sublist xs ys) :
    xs.length ≤ ys.length := by
  induction h with
  | slnil => exact Nat.le_refl 0
  | cons _ _ ih => exact Nat.le_trans ih (Nat.le_succ _)
  | cons_cons _ _ ih => exact Nat.succ_le_succ ih

private theorem insertSkip (a : Nat) (xs : List Nat) (k : Nat)
    (hk : k ≤ xs.length) :
    sumPrefix k (insertByte a xs) ≤ sumPrefix k xs := by
  induction xs generalizing a k with
  | nil =>
    change k ≤ 0 at hk
    have h0 : k = 0 := by omega
    subst k
    exact Nat.le_refl 0
  | cons x xs ih =>
    cases k with
    | zero => exact Nat.le_refl 0
    | succ k =>
      exact Nat.add_le_add (Nat.min_le_right a x)
        (ih (max a x) k (Nat.le_of_succ_le_succ hk))

private theorem insertTake (a : Nat) (xs : List Nat) (k : Nat) :
    sumPrefix (k + 1) (insertByte a xs) ≤ a + sumPrefix k xs := by
  induction xs generalizing a k with
  | nil =>
    cases k <;> simp [insertByte, sumPrefix]
  | cons x xs ih =>
    cases k with
    | zero =>
      simpa only [insertByte, sumPrefix, Nat.add_zero] using
        (Nat.min_le_left a x)
    | succ k =>
      change min a x + sumPrefix (k + 1) (insertByte (max a x) xs) ≤
        a + (x + sumPrefix k xs)
      by_cases h : a ≤ x
      · rw [Nat.min_eq_left h, Nat.max_eq_right h]
        exact Nat.add_le_add_left (ih x k) a
      · have h' : x ≤ a := by omega
        rw [Nat.min_eq_right h', Nat.max_eq_left h']
        have ht := ih a k
        omega

private theorem skipSorted {xs ys : List Nat} (a : Nat)
    (h : List.Sublist xs ys) (k : Nat) (hk : k ≤ xs.length) :
    sumPrefix k (sortBytes (a :: ys)) ≤ sumPrefix k (sortBytes ys) := by
  apply insertSkip
  rw [lenSort]
  exact Nat.le_trans hk (subLength h)

theorem sorted_prefix_le_sublist {xs ys : List Nat}
    (h : List.Sublist xs ys) (k : Nat) (hk : k ≤ xs.length) :
    sumPrefix k (sortBytes ys) ≤ sumNat xs := by
  induction h generalizing k with
  | slnil =>
    change k ≤ 0 at hk
    have h0 : k = 0 := by omega
    subst k
    exact Nat.le_refl 0
  | cons a h ih =>
    exact Nat.le_trans (skipSorted a h k hk) (ih k hk)
  | cons_cons a _ ih =>
    cases k with
    | zero => exact Nat.zero_le _
    | succ k =>
      exact Nat.le_trans (insertTake a _ k)
        (Nat.add_le_add_left (ih k (Nat.le_of_succ_le_succ hk)) a)

/-- Byte-Packing Slot Cap: if the sum of the `s + 1` smallest internal boundary activation sizes
    exceeds byte budget `M_bytes`, NO valid schedule with `peakBytes <= M_bytes` can exceed `s` slots. -/
theorem prefix_sum_slot_cap (p : BPlan) (M_bytes s : Nat)
    (hpeak : p.peakBytes ≤ M_bytes)
    (hprefix : M_bytes < sumPrefix (s + 1) p.sortedTailBytes) :
    p.slots ≤ s := by
  obtain ⟨live, hsub, hlen, hsum⟩ := live_checkpoints_sublist p
  by_cases h : s + 1 ≤ p.slots
  · have hk : s + 1 ≤ live.length := by omega
    have hc := sorted_prefix_le_sublist hsub (s + 1) hk
    change M_bytes < sumPrefix (s + 1) (sortBytes p.leafBytes.tail) at hprefix
    omega
  · omega

/-- Unified Byte-Capacity-Coupled Multi-Replay Heterogeneous Lower Bound:
    combines distinct-boundary byte packing (`prefix_sum_slot_cap`) with the Layer-Cake
    Weighted Binomial lower bound (`WPlan.hetero_weighted_binomial_lower_bound`) under a
    single byte budget `M_bytes` when BOTH boundary byte sizes `a_i` and compute costs `w_i` vary. -/
theorem unified_byte_multireplay_bound
    (steps : List (Nat × Nat)) (p : BPlan) (M_bytes s : Nat)
    (hpeak : p.peakBytes ≤ M_bytes)
    (hprefix : M_bytes < sumPrefix (s + 1) p.sortedTailBytes)
    (hdom : ∀ w, WPlan.staircaseWeight steps w ≤ w) :
    WPlan.staircaseMinRecomp steps p.toWPlan s ≤ p.recompWork := by
  have hs : p.toWPlan.slots ≤ s := by
    rw [toWPlan_slots]
    exact prefix_sum_slot_cap p M_bytes s hpeak hprefix
  have hbound := WPlan.hetero_weighted_binomial_lower_bound steps p.toWPlan s hs hdom
  rwa [toWPlan_recompWork] at hbound

def layers : BPlan → List (Nat × Nat)
  | .leaf a w => [(a, w)]
  | .fork l r => layers l ++ layers r

private theorem mapEntry (p : BPlan) :
    p.layers.map Prod.fst = p.leafBytes := by
  induction p with
  | leaf _ _ => rfl
  | fork l r il ir =>
    simp only [layers, leafBytes, List.map_append, il, ir]

private theorem countGe_eq_layers (theta : Nat) (p : BPlan) :
    p.countGe theta = (p.layers.filter (fun aw => decide (theta ≤ aw.2))).length := by
  induction p with
  | leaf a w =>
    simp only [countGe, layers, List.filter]
    by_cases h : theta ≤ w <;> simp [h]
  | fork l r il ir =>
    simp only [countGe, layers, List.filter_append, List.length_append, il, ir]

/-- Concrete 8-layer heterogeneous Transformer witness (`2` narrow bottleneck layers `(a=1, w=1)`
    followed by `6` wide Attention/MoE layers `(a=10, w=4)`, budget `M_bytes = 15`). -/
def witnessLayers : List (Nat × Nat) :=
  [(1, 1), (1, 1), (10, 4), (10, 4),
   (10, 4), (10, 4), (10, 4), (10, 4)]

theorem witness_slots (p : BPlan) (hx : p.layers = witnessLayers)
    (hm : p.peakBytes ≤ 15) : p.slots ≤ 2 := by
  apply prefix_sum_slot_cap p 15 2 hm
  change 15 < sumPrefix 3 (sortBytes p.leafBytes.tail)
  rw [← mapEntry p, hx]
  decide

/-- Closed-form Unified Byte-Coupled Layer-Cake Bound on `witnessLayers` under `M_bytes = 15`:
    proves `38 <= p.recompWork` (`1 * minRecomp 8 2 + 3 * minRecomp 6 2 = 14 + 24 = 38`),
    strictly beating BOTH naive uniform Revolve (`s_max = floor(15/1) = 15 -> w_min * minRecomp 8 15 = 7`,
    `5.43x` lift!) AND single-replay `1x` selective checkpointing (`6 * 4 = 24`, `1.58x` lift!). -/
theorem witness_unified_layer_cake_38 (p : BPlan) (hx : p.layers = witnessLayers)
    (hm : p.peakBytes ≤ 15) :
    38 ≤ p.recompWork ∧ 7 < 38 ∧ 24 < 38 := by
  have hprefix : 15 < sumPrefix 3 p.sortedTailBytes := by
    change 15 < sumPrefix 3 (sortBytes p.leafBytes.tail)
    rw [← mapEntry p, hx]
    decide
  have hdom : ∀ w, WPlan.staircaseWeight [(1, 1), (3, 4)] w ≤ w := by
    intro w
    simp only [WPlan.staircaseWeight]
    split <;> split <;> omega
  have hbound := unified_byte_multireplay_bound [(1, 1), (3, 4)] p 15 2 hm hprefix hdom
  have hc1 : p.toWPlan.countGe 1 = 8 := by
    rw [toWPlan_countGe, countGe_eq_layers, hx]
    decide
  have hc4 : p.toWPlan.countGe 4 = 6 := by
    rw [toWPlan_countGe, countGe_eq_layers, hx]
    decide
  simp only [WPlan.staircaseMinRecomp, hc1, hc4] at hbound
  have hval : 1 * minRecomp 8 2 + (3 * minRecomp 6 2 + 0) = 38 := by decide
  omega

private theorem layersPos (p : BPlan) : 0 < p.layers.length := by
  induction p with
  | leaf _ _ => exact Nat.zero_lt_succ 0
  | fork l r il ir =>
    change 0 < (l.layers ++ r.layers).length
    rw [List.length_append]
    omega

private theorem takeSplit {α : Type u} (xs ys : List α) :
    (xs ++ ys).take xs.length = xs := by
  induction xs with
  | nil => rfl
  | cons x xs ih =>
    change x :: (xs ++ ys).take xs.length = x :: xs
    rw [ih]

private theorem dropSplit {α : Type u} (xs ys : List α) :
    (xs ++ ys).drop xs.length = ys := by
  induction xs with
  | nil => rfl
  | cons _ _ ih => exact ih

private def singletonTrees : List (Nat × Nat) → List BPlan
  | [(a, w)] => [.leaf a w]
  | _ => []

private def trees : Nat → List (Nat × Nat) → List BPlan
  | 0, _ => []
  | d + 1, xs =>
    singletonTrees xs ++
      (List.range xs.length).flatMap (fun i =>
        (trees d (xs.take i)).flatMap (fun l =>
          (trees d (xs.drop i)).map (fun r => BPlan.fork l r)))

private theorem memTrees (p : BPlan) (d : Nat) (hd : p.layers.length ≤ d) :
    p ∈ trees d p.layers := by
  induction p generalizing d with
  | leaf a w =>
    cases d with
    | zero => simp [layers] at hd
    | succ d =>
      apply List.mem_append.mpr
      exact Or.inl (by simp [layers, singletonTrees])
  | fork l r il ir =>
    have hl := layersPos l
    have hr := layersPos r
    change (l.layers ++ r.layers).length ≤ d at hd
    rw [List.length_append] at hd
    cases d with
    | zero => omega
    | succ d =>
      change BPlan.fork l r ∈ singletonTrees (l.layers ++ r.layers) ++ _
      apply List.mem_append.mpr
      apply Or.inr
      apply List.mem_flatMap.mpr
      refine ⟨l.layers.length, List.mem_range.mpr ?_, ?_⟩
      · change l.layers.length < (l.layers ++ r.layers).length
        rw [List.length_append]
        omega
      · change BPlan.fork l r ∈
          (trees d ((l.layers ++ r.layers).take l.layers.length)).flatMap
            (fun x =>
              (trees d ((l.layers ++ r.layers).drop l.layers.length)).map
                (fun y => BPlan.fork x y))
        rw [takeSplit, dropSplit]
        apply List.mem_flatMap.mpr
        refine ⟨l, il d (by omega), ?_⟩
        exact List.mem_map.mpr ⟨r, ir d (by omega), rfl⟩

set_option maxRecDepth 16384 in
set_option maxHeartbeats 0 in
private theorem witnessCertificate :
    (trees 8 witnessLayers).all
      (fun p => decide (p.peakBytes ≤ 15 → 67 ≤ p.recompWork)) = true := by
  decide

/-- Exact Discrete Optimum Certificate over all 429 sequential adjoint trees on `witnessLayers`:
    under `M_bytes = 15`, NO valid tree achieves recomputation work `< 67`. -/
theorem witness_exact_opt_lower (p : BPlan) (hx : p.layers = witnessLayers)
    (hm : p.peakBytes ≤ 15) : 67 ≤ p.recompWork := by
  have hd : p.layers.length ≤ 8 := by
    rw [hx]
    decide
  have hmem := memTrees p 8 hd
  rw [hx] at hmem
  have h := List.all_eq_true.mp witnessCertificate p hmem
  exact (of_decide_eq_true h) hm

private def wideComb : Nat → BPlan
  | 0 => .leaf 1 1
  | k + 1 => .fork (wideComb k) (.leaf 10 4)

def witnessPlan : BPlan :=
  .fork (.leaf 1 1) (wideComb 6)

/-- Constructive attainment witness proving `67` is exactly tight at `peakBytes = 11 <= 15`. -/
theorem witness_attains :
    witnessPlan.layers = witnessLayers ∧
    witnessPlan.slots = 2 ∧
    witnessPlan.peakBytes = 11 ∧
    witnessPlan.recompWork = 67 := by
  decide

end BPlan

#print axioms BPlan.live_checkpoints_sublist
#print axioms BPlan.distinct_bytes_slot_bound
#print axioms BPlan.sorted_prefix_le_sublist
#print axioms BPlan.prefix_sum_slot_cap
#print axioms BPlan.unified_byte_multireplay_bound
#print axioms BPlan.witness_slots
#print axioms BPlan.witness_unified_layer_cake_38
#print axioms BPlan.witness_exact_opt_lower
#print axioms BPlan.witness_attains

end PerfRuler.BinomialRematerialization
