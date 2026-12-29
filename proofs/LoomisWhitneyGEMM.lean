import Std

namespace PerfRuler.GEMM

set_option autoImplicit false
set_option maxHeartbeats 4000000
set_option maxRecDepth 16384

/-!
# Exact Discrete 3D Loomis-Whitney & Piecewise Rectangular GEMM I/O Lower Bounds

Self-contained Lean 4.37.1 (`import Std` only, zero Mathlib, zero `sorry`) formalization:
1. **Discrete 3D Loomis-Whitney Inequality (`loomisWhitney`)**: proved from scratch via
   pure-`Nat` Cauchy-Schwarz (`sumCS`) with zero reals/square-roots and zero assumed
   Loomis-Whitney hypotheses (closing the unproven assumption in `PerfRulerBounds.lean`).
2. **2D Rectangular Projection Bounds (`projBoundM`, `projBoundN`, `projBoundK`)**:
   exact tall-skinny / rectangular volume bounds `work ≤ m * |B|`, `n * |A|`, `k * |C|`.
3. **Weighted 3-Operand AM-GM & Operational Byte-Admission Trace (`Trace`, `weightedSegment`,
   `epochScore`)**: fixes the `L = M + S` (`S = 0`) soundness bug in Proofline's `graph.cpp`
   via exact materialized birth-to-store accounting (`charge_le_io`, `materializedIO`),
   while achieving the sharp `L = M + (S - 1)` per-segment bound (`2 / sqrt(M)` constant,
   upgrading `PerfRulerBounds.lean`'s `sqrt(2) / sqrt(M)` by `1.414x`).
4. **Cold-Start Epoch-0 Tightening & Exact Square-Law Lower Bound (`cold_start_ioLower`,
   `gemm_sharp_square_bound_warm`, `gemm_sharp_square_bound_cold`)**:
   recovers `+M` on cold start (`M + h * S ≤ Q`) and proves the sharp integer constant
   `4 * bA * bB * bC * (m*n*k)^2 ≤ M * (Q + M)^2` (cold) / `M * (Q + 2*M)^2` (warm).
5. **Cold-Access Floor & Piecewise Rectangular GEMM Theorem (`cold_access_lower_bound`,
   `piecewise_rectangular_gemm_io_bound`, `volume_strictly_dominates_cold_regime`)**:
   derives `bA*m*k + bB*n*k + bC*m*n ≤ Q` from the SAME operational `Trace`, switches
   cleanly between volume and cold-access regimes (LLM decode / LoRA / GNN `(A@X)@W`),
   and proves the HBL optimal-segment ratio tightening (`hbl_optimal_segment_lift_gemm`,
   `hbl_optimal_segment_lift_sdpa`).
6. **Non-Vacuous Operational Witness (`unitGemmWitnessTight`, `fourByFourCold`)**:
   explicit valid traces for non-empty GEMMs plus sharp numerical witnesses.
-/

/-! ## 1. Finite Sums over `[0, n)` & Pure-`Nat` Cauchy-Schwarz / AM-GM -/

def sumN (n : Nat) (f : Nat → Nat) : Nat :=
  match n with
  | 0 => 0
  | k + 1 => sumN k f + f k

theorem sumMono (n : Nat) (f g : Nat → Nat)
    (h : ∀ i, i < n → f i ≤ g i) : sumN n f ≤ sumN n g := by
  induction n with
  | zero => exact Nat.le_refl _
  | succ n ih =>
    exact Nat.add_le_add
      (ih (fun i hi => h i (by omega))) (h n (by omega))

theorem sumConst (n c : Nat) : sumN n (fun _ => c) = n * c := by
  induction n with
  | zero => simp [sumN]
  | succ n ih => simp [sumN, ih, Nat.succ_mul]

theorem sumAdd (n : Nat) (f g : Nat → Nat) :
    sumN n (fun i => f i + g i) = sumN n f + sumN n g := by
  induction n with
  | zero => rfl
  | succ n ih => simp only [sumN, ih]; ac_rfl

theorem sumLeft (n c : Nat) (f : Nat → Nat) :
    sumN n (fun i => c * f i) = c * sumN n f := by
  induction n with
  | zero => simp [sumN]
  | succ n ih => simp only [sumN, ih, Nat.mul_add]

theorem sumRight (n c : Nat) (f : Nat → Nat) :
    sumN n (fun i => f i * c) = sumN n f * c := by
  simpa only [Nat.mul_comm c] using sumLeft n c f

theorem sumHit (n t : Nat) :
    sumN n (fun i => if t = i then 1 else 0) =
      (if t < n then 1 else 0) := by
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

theorem expandTwo (x : Nat) : 2 * x = x + x := by omega
theorem expandFour (x : Nat) : 4 * x = 2 * x + 2 * x := by omega
theorem expandNine (x : Nat) : 9 * x = 4 * x + 4 * x + x := by omega
theorem expandTwentySeven (x : Nat) : 27 * x = 9 * x + 9 * x + 9 * x := by omega

local macro "nat_poly" : tactic =>
  `(tactic|
    (simp only [expandTwentySeven, expandNine, expandFour, expandTwo,
                Nat.add_mul, Nat.mul_add] <;> ac_rfl))

def cube (x : Nat) : Nat := x * x * x

theorem cubeMono {x y : Nat} (h : x ≤ y) : cube x ≤ cube y :=
  Nat.mul_le_mul (Nat.mul_le_mul h h) h

theorem unsquare {x y : Nat} (h : x * x ≤ y * y) : x ≤ y := by
  by_cases ok : x ≤ y
  · exact ok
  · have hs : y + 1 ≤ x := by omega
    have hh := Nat.mul_le_mul hs hs
    simp only [Nat.add_mul, Nat.mul_add, Nat.one_mul, Nat.mul_one] at hh
    omega

theorem fourProduct (x y : Nat) : 4 * (x * y) ≤ (x + y) * (x + y) := by
  have ordered (u v : Nat) (hu : u ≤ v) : 4 * (u * v) ≤ (u + v) * (u + v) := by
    have identity (a d : Nat) :
        (a + (a + d)) * (a + (a + d)) = 4 * (a * (a + d)) + d * d := by
      nat_poly
    have h := identity u (v - u)
    have hv : u + (v - u) = v := by omega
    rw [hv] at h
    omega
  rcases Nat.le_total x y with h | h
  · exact ordered x y h
  · simpa only [Nat.mul_comm, Nat.mul_left_comm, Nat.mul_assoc,
                Nat.add_comm] using ordered y x h

theorem mergeCS {x y a b c d : Nat}
    (hx : x * x ≤ a * b) (hy : y * y ≤ c * d) :
    (x + y) * (x + y) ≤ (a + c) * (b + d) := by
  have cross : (x * y + x * y) * (x * y + x * y) ≤ (a * d + c * b) * (a * d + c * b) := calc
    _ = 4 * ((x * x) * (y * y)) := by nat_poly
    _ ≤ 4 * ((a * b) * (c * d)) := Nat.mul_le_mul_left 4 (Nat.mul_le_mul hx hy)
    _ = 4 * ((a * d) * (c * b)) := by ac_rfl
    _ ≤ _ := fourProduct (a * d) (c * b)
  have h := unsquare cross
  simp only [Nat.add_mul, Nat.mul_add, Nat.mul_comm y x]
  omega

theorem sumCS (n : Nat) (v a b : Nat → Nat)
    (h : ∀ i, i < n → v i * v i ≤ a i * b i) :
    sumN n v * sumN n v ≤ sumN n a * sumN n b := by
  induction n with
  | zero => exact Nat.le_refl _
  | succ n ih =>
    exact mergeCS (ih (fun i hi => h i (by omega))) (h n (by omega))

theorem amOrdered (a b c : Nat) (hab : a ≤ b) (hbc : b ≤ c) :
    27 * (a * b * c) ≤ cube (a + b + c) := by
  have identity (x y z : Nat) :
      cube (x + (x + y) + (x + y + z)) =
        27 * (x * (x + y) * (x + y + z)) +
        9 * x * (y * y + y * z + z * z) + cube (2 * y + z) := by
    unfold cube
    nat_poly
  have h := identity a (b - a) (c - b)
  have h₁ : a + (b - a) = b := by omega
  have h₂ : b + (c - b) = c := by omega
  rw [h₁, h₂] at h
  omega

local macro "use_order " x:term:max y:term:max z:term:max : tactic =>
  `(tactic|
    simpa only [Nat.mul_assoc, Nat.mul_left_comm, Nat.mul_comm,
                Nat.add_assoc, Nat.add_left_comm, Nat.add_comm]
      using (amOrdered $x $y $z (by omega) (by omega)))

theorem amgm3 (a b c : Nat) : 27 * (a * b * c) ≤ cube (a + b + c) := by
  by_cases ab : a ≤ b
  · by_cases bc : b ≤ c
    · exact amOrdered a b c ab bc
    · by_cases ac : a ≤ c
      · use_order a c b
      · use_order c a b
  · by_cases ac : a ≤ c
    · use_order b a c
    · by_cases bc : b ≤ c
      · use_order b c a
      · use_order c b a

/-! ## 2. Discrete 3D Loomis-Whitney & 2D Rectangular Projection Bounds -/

/- B uses indexing order (j, k), so both A(i, k) and B(j, k) fibers run over k. -/
structure Dims where
  m : Nat
  n : Nat
  k : Nat

inductive Plane where
  | a | b | c
  deriving DecidableEq

abbrev Pool := Plane → Nat → Nat → Nat
abbrev Width := Plane → Nat
abbrev Volume := Nat → Nat → Nat → Nat

def rows (d : Dims) : Plane → Nat
  | .a | .c => d.m
  | .b => d.n

def cols (d : Dims) : Plane → Nat
  | .a | .b => d.k
  | .c => d.n

def area (d : Dims) (x : Pool) (p : Plane) : Nat :=
  sumN (rows d p) (fun i => sumN (cols d p) (x p i))

def mass (d : Dims) (x : Pool) : Nat :=
  area d x .a + area d x .b + area d x .c

def work (d : Dims) (v : Volume) : Nat :=
  sumN d.m (fun i => sumN d.n (fun j => sumN d.k (v i j)))

def Covers (d : Dims) (v : Volume) (x : Pool) : Prop :=
  ∀ i, i < d.m → ∀ j, j < d.n → ∀ k, k < d.k →
    v i j k ≤ x .a i k ∧ v i j k ≤ x .b j k ∧ v i j k ≤ x .c i j

theorem workMono (d : Dims) (u v : Volume)
    (h : ∀ i, i < d.m → ∀ j, j < d.n → ∀ k, k < d.k →
      u i j k ≤ v i j k) : work d u ≤ work d v :=
  sumMono _ _ _ (fun i hi =>
    sumMono _ _ _ (fun j hj => sumMono _ _ _ (h i hi j hj)))

theorem workAdd (d : Dims) (u v : Volume) :
    work d (fun i j k => u i j k + v i j k) = work d u + work d v := by
  simp only [work, sumAdd]

theorem workSum (d : Dims) (n : Nat) (v : Nat → Volume) :
    work d (fun i j k => sumN n (fun e => v e i j k)) =
      sumN n (fun e => work d (v e)) := by
  induction n with
  | zero => simp [sumN, work, sumConst]
  | succ n ih => simp only [sumN, workAdd, ih]

/-- **Exact Discrete 3D Loomis-Whitney Inequality**:
    For any 3D indicator volume `v` covered by three 2D projection masks `x .a, x .b, x .c`,
    `work(v)^2 ≤ area(A) * area(B) * area(C)`. Proved from scratch in pure `Nat`. -/
theorem loomisWhitney (d : Dims) (v : Volume) (x : Pool)
    (covered : Covers d v x) :
    work d v * work d v ≤ area d x .a * area d x .b * area d x .c := by
  let fiber := fun i j => sumN d.k (v i j)
  let ar := fun i => sumN d.k (x .a i)
  let br := fun j => sumN d.k (x .b j)
  have cell (i : Nat) (hi : i < d.m) (j : Nat) (hj : j < d.n) :
      fiber i j * fiber i j ≤ (ar i * br j) * x .c i j := by
    have ha : fiber i j ≤ ar i :=
      sumMono _ _ _ (fun k hk => (covered i hi j hj k hk).1)
    have hb : fiber i j ≤ br j :=
      sumMono _ _ _ (fun k hk => (covered i hi j hj k hk).2.1)
    by_cases z : x .c i j = 0
    · have hz : fiber i j ≤ sumN d.k (fun _ => x .c i j) :=
        sumMono _ _ _ (fun k hk => (covered i hi j hj k hk).2.2)
      simp [z, sumConst] at hz
      simp [hz, z]
    · have hc : 1 ≤ x .c i j := by omega
      calc
        _ ≤ ar i * br j := Nat.mul_le_mul ha hb
        _ = (ar i * br j) * 1 := by simp
        _ ≤ _ := Nat.mul_le_mul_left _ hc
  have product :
      sumN d.m (fun i => sumN d.n (fun j => ar i * br j)) =
        area d x .a * area d x .b := by
    change _ = sumN d.m ar * sumN d.n br
    simp only [sumLeft, sumRight]
  have h := sumCS d.m
    (fun i => sumN d.n (fiber i))
    (fun i => sumN d.n (fun j => ar i * br j))
    (fun i => sumN d.n (x .c i))
    (fun i hi => sumCS d.n (fiber i) (fun j => ar i * br j)
      (x .c i) (cell i hi))
  rw [product] at h
  exact h

/-- **2D Rectangular Projection Bounds** (tall-skinny / decode / LoRA box ceilings):
    `work(v) ≤ m * area(B)`, `work(v) ≤ n * area(A)`, `work(v) ≤ k * area(C)`. -/
theorem projBoundM (d : Dims) (v : Volume) (x : Pool) (covered : Covers d v x) :
    work d v ≤ d.m * area d x .b := by
  calc
    work d v ≤ sumN d.m (fun _ => sumN d.n (fun j => sumN d.k (x .b j))) :=
      sumMono _ _ _ (fun i hi =>
        sumMono _ _ _ (fun j hj =>
          sumMono _ _ _ (fun k hk => (covered i hi j hj k hk).2.1)))
    _ = d.m * area d x .b := by simp [area, rows, cols, sumConst]

theorem projBoundN (d : Dims) (v : Volume) (x : Pool) (covered : Covers d v x) :
    work d v ≤ d.n * area d x .a := by
  have hInner (i : Nat) (hi : i < d.m) :
      sumN d.n (fun j => sumN d.k (v i j)) ≤ d.n * sumN d.k (x .a i) := by
    calc
      _ ≤ sumN d.n (fun _ => sumN d.k (x .a i)) :=
        sumMono _ _ _ (fun j hj =>
          sumMono _ _ _ (fun k hk => (covered i hi j hj k hk).1))
      _ = _ := sumConst d.n _
  calc
    work d v ≤ sumN d.m (fun i => d.n * sumN d.k (x .a i)) :=
      sumMono _ _ _ hInner
    _ = d.n * area d x .a := by simp [area, rows, cols, sumLeft]

theorem projBoundK (d : Dims) (v : Volume) (x : Pool) (covered : Covers d v x) :
    work d v ≤ d.k * area d x .c := by
  have hInner (i : Nat) (hi : i < d.m) (j : Nat) (hj : j < d.n) :
      sumN d.k (v i j) ≤ d.k * x .c i j := by
    calc
      _ ≤ sumN d.k (fun _ => x .c i j) :=
        sumMono _ _ _ (fun k hk => (covered i hi j hj k hk).2.2)
      _ = _ := sumConst d.k _
  calc
    work d v ≤ sumN d.m (fun i => sumN d.n (fun j => d.k * x .c i j)) :=
      sumMono _ _ _ (fun i hi => sumMono _ _ _ (fun j hj => hInner i hi j hj))
    _ = d.k * area d x .c := by simp [area, rows, cols, sumLeft]

/-! ## 3. Weighted Byte-Width Segment Bound & Operational Pebble Trace -/

def marks (b : Width) (x : Pool) : Pool :=
  fun p i j => if b p ≤ x p i j then 1 else 0

theorem markedBytes (d : Dims) (b : Width) (x : Pool) (p : Plane) :
    b p * area d (marks b x) p ≤ area d x p := by
  have h (i j : Nat) : b p * marks b x p i j ≤ x p i j := by
    by_cases ok : b p ≤ x p i j <;> simp [marks, ok]
  have hh := sumMono (rows d p)
    (fun i => sumN (cols d p) (fun j => b p * marks b x p i j))
    (fun i => sumN (cols d p) (x p i))
    (fun i _ => sumMono _ _ _ (fun j _ => h i j))
  simpa only [area, sumLeft] using hh

def score (b : Width) (w : Nat) : Nat := 27 * ((b .a * b .b * b .c) * (w * w))

theorem scoreMono (b : Width) {u v : Nat} (h : u ≤ v) :
    score b u ≤ score b v :=
  Nat.mul_le_mul_left _ (Nat.mul_le_mul_left _ (Nat.mul_le_mul h h))

theorem weightedSegment (d : Dims) (b : Width) (v : Volume) (x : Pool)
    (covered : Covers d v (marks b x)) :
    score b (work d v) ≤ cube (mass d x) := by
  let y := marks b x
  have lw := loomisWhitney d v y covered
  calc
    _ ≤ 27 * ((b .a * b .b * b .c) *
        (area d y .a * area d y .b * area d y .c)) :=
      Nat.mul_le_mul_left _ (Nat.mul_le_mul_left _ lw)
    _ = 27 * ((b .a * area d y .a) * (b .b * area d y .b) *
        (b .c * area d y .c)) := by ac_rfl
    _ ≤ 27 * (area d x .a * area d x .b * area d x .c) :=
      Nat.mul_le_mul_left _ (Nat.mul_le_mul
        (Nat.mul_le_mul (markedBytes d b x .a) (markedBytes d b x .b))
        (markedBytes d b x .c))
    _ ≤ _ := amgm3 _ _ _

/-- Operational byte-admission trace for GEMM `(m, n, k)` with operand widths `b`,
    fast memory capacity `M` bytes, and `Q` total admitted bytes (loads + materialized
    output births). Every required elementary product `(i, j, k)` executes at some tick
    `time i j k ≤ Q` when all three operands `A(i,k), B(j,k), C(i,j)` are resident. -/
structure Trace (d : Dims) (b : Width) (M Q : Nat) where
  stock : Nat → Pool
  arrive : Nat → Pool
  capacity : ∀ t, mass d (stock t) ≤ M
  unitCost : ∀ t, mass d (arrive t) ≤ 1
  step : ∀ t p i j, stock (t + 1) p i j ≤ stock t p i j + arrive t p i j
  time : Volume
  doneBy : ∀ i, i < d.m → ∀ j, j < d.n → ∀ k, k < d.k → time i j k ≤ Q
  live : ∀ i, i < d.m → ∀ j, j < d.n → ∀ k, k < d.k →
    b .a ≤ stock (time i j k) .a i k ∧
    b .b ≤ stock (time i j k) .b j k ∧
    b .c ≤ stock (time i j k) .c i j

def ColdStart {d : Dims} {b : Width} {M Q : Nat} (tr : Trace d b M Q) : Prop :=
  mass d (tr.stock 0) = 0

def plus (x y : Pool) : Pool := fun p i j => x p i j + y p i j

theorem massPlus (d : Dims) (x y : Pool) :
    mass d (plus x y) = mass d x + mass d y := by
  have hArea (p : Plane) : area d (plus x y) p = area d x p + area d y p := by
    unfold area
    have hRow (i : Nat) :
        sumN (cols d p) (plus x y p i) = sumN (cols d p) (x p i) + sumN (cols d p) (y p i) :=
      sumAdd (cols d p) (x p i) (y p i)
    calc
      sumN (rows d p) (fun i => sumN (cols d p) (plus x y p i))
          = sumN (rows d p) (fun i => sumN (cols d p) (x p i) + sumN (cols d p) (y p i)) := by
            have hAux (n : Nat) :
                sumN n (fun i => sumN (cols d p) (plus x y p i)) =
                  sumN n (fun i => sumN (cols d p) (x p i) + sumN (cols d p) (y p i)) := by
              induction n with
              | zero => rfl
              | succ r ih => rw [sumN, sumN, ih, hRow]
            exact hAux (rows d p)
      _ = _ := sumAdd (rows d p) _ _
  unfold mass
  rw [hArea .a, hArea .b, hArea .c]
  ac_rfl

def envelope (stock arrive : Nat → Pool) (u : Nat) : Nat → Pool
  | 0 => stock u
  | r + 1 => plus (envelope stock arrive u r) (arrive (u + r))

variable {d : Dims} {b : Width} {M Q : Nat}

theorem envelopeMass (tr : Trace d b M Q) (u r : Nat) :
    mass d (envelope tr.stock tr.arrive u r) ≤ M + r := by
  induction r with
  | zero => exact tr.capacity u
  | succ r ih =>
    rw [envelope, massPlus]
    have h := tr.unitCost (u + r)
    omega

theorem envelopeMassCold (tr : Trace d b M Q) (hcold : ColdStart tr) (r : Nat) :
    mass d (envelope tr.stock tr.arrive 0 r) ≤ r := by
  induction r with
  | zero =>
    unfold ColdStart at hcold
    change mass d (tr.stock 0) ≤ 0
    omega
  | succ r ih =>
    rw [envelope, massPlus, Nat.zero_add]
    have h := tr.unitCost r
    omega

theorem visible (tr : Trace d b M Q) (u n : Nat)
    (p : Plane) (i j : Nat) :
    ∀ r, r ≤ n →
      tr.stock (u + r) p i j ≤ envelope tr.stock tr.arrive u n p i j := by
  induction n with
  | zero =>
    intro r hr
    have z : r = 0 := by omega
    subst r
    exact Nat.le_refl _
  | succ n ih =>
    intro r hr
    change tr.stock (u + r) p i j ≤
      envelope tr.stock tr.arrive u n p i j + tr.arrive (u + n) p i j
    by_cases old : r ≤ n
    · have h := ih r old
      omega
    · have eq : r = n + 1 := by omega
      subst r
      exact Nat.le_trans (tr.step (u + n) p i j)
        (Nat.add_le_add_right (ih n (Nat.le_refl _)) _)

/-! ## 4. Multi-Epoch Sharp Bounds (Warm & Cold-Start Epoch-0 Tightening) -/

def pick (time : Volume) (S e : Nat) : Volume :=
  fun i j k => if time i j k / S = e then 1 else 0

theorem epochScore (tr : Trace d b M Q) (S e : Nat) (hS : 0 < S) :
    score b (work d (pick tr.time S e)) ≤ cube (M + (S - 1)) := by
  let x := envelope tr.stock tr.arrive (e * S) (S - 1)
  have cov : Covers d (pick tr.time S e) (marks b x) := by
    intro i hi j hj k hk
    by_cases hp : tr.time i j k / S = e
    · let t := tr.time i j k
      have he : t / S = e := hp
      have ht : e * S + t % S = t := calc
        _ = t % S + S * (t / S) := by rw [← he]; ac_rfl
        _ = t := Nat.mod_add_div t S
      have hr : t % S ≤ S - 1 := by
        have h := Nat.mod_lt t hS
        omega
      have seen (p : Plane) (i' j' : Nat) :
          tr.stock t p i' j' ≤ x p i' j' := by
        have h := visible tr (e * S) (S - 1) p i' j' (t % S) hr
        rw [ht] at h
        exact h
      obtain ⟨ha, hb, hc⟩ := tr.live i hi j hj k hk
      have a : b .a ≤ x .a i k := Nat.le_trans ha (seen .a i k)
      have bb : b .b ≤ x .b j k := Nat.le_trans hb (seen .b j k)
      have c : b .c ≤ x .c i j := Nat.le_trans hc (seen .c i j)
      simp [pick, hp, marks, a, bb, c]
    · simp [pick, hp]
  exact Nat.le_trans (weightedSegment d b _ x cov)
    (cubeMono (envelopeMass tr (e * S) (S - 1)))

/-- Integer segment work ceiling (warm start). -/
theorem segmentCount (tr : Trace d b M Q) (S F : Nat) (hS : 0 < S)
    (cut : cube (M + (S - 1)) < score b (F + 1)) :
    d.m * d.n * d.k ≤ (Q / S + 1) * F := by
  let E := Q / S + 1
  let v := pick tr.time S
  have bound (e : Nat) : work d (v e) ≤ F := by
    by_cases ok : work d (v e) ≤ F
    · exact ok
    · have lo : F + 1 ≤ work d (v e) := by omega
      have a := scoreMono b lo
      have z : score b (work d (v e)) ≤ cube (M + (S - 1)) :=
        epochScore tr S e hS
      omega
  calc
    d.m * d.n * d.k = work d (fun _ _ _ => 1) := by
      simp [work, sumConst, Nat.mul_assoc]
    _ ≤ work d (fun i j k => sumN E (fun e => v e i j k)) := by
      apply workMono
      intro i hi j hj k hk
      have hq : tr.time i j k / S ≤ Q / S :=
        Nat.div_le_div_right (tr.doneBy i hi j hj k hk)
      have he : tr.time i j k / S < E := by dsimp [E]; omega
      change 1 ≤ sumN E (fun e => if tr.time i j k / S = e then 1 else 0)
      rw [sumHit]
      simp [he]
    _ = sumN E (fun e => work d (v e)) := workSum d E v
    _ ≤ sumN E (fun _ => F) := sumMono _ _ _ (fun e _ => bound e)
    _ = _ := sumConst E F

/-- Warm-start integer I/O certificate: `h * F < m*n*k → h * S ≤ Q`. -/
theorem ioLower (tr : Trace d b M Q) (S F h : Nat) (hS : 0 < S)
    (cut : cube (M + (S - 1)) < score b (F + 1))
    (need : h * F < d.m * d.n * d.k) : h * S ≤ Q := by
  have count := segmentCount tr S F hS cut
  have epochs : h ≤ Q / S := by
    by_cases ok : h ≤ Q / S
    · exact ok
    · have hh : Q / S + 1 ≤ h := by omega
      have hm := Nat.mul_le_mul_right F hh
      omega
  have hm := Nat.mul_le_mul_right S epochs
  have hq := Nat.mod_add_div Q S
  rw [Nat.mul_comm S (Q / S)] at hq
  omega

/-- Cold-start epoch index: Epoch 0 covers `[0, M + S - 1]` (all `M + S` ticks starting
    from empty fast memory have `mass ≤ M + S - 1`), and each subsequent epoch `e ≥ 1`
    covers `[M + e*S, M + (e+1)*S - 1]` (`S` ticks starting from `mass ≤ M`). -/
def coldEpoch (M S t : Nat) : Nat :=
  if t < M then 0 else (t - M) / S

def pickCold (time : Volume) (M S e : Nat) : Volume :=
  fun i j k => if coldEpoch M S (time i j k) = e then 1 else 0

theorem coldEpochScore (tr : Trace d b M Q) (hcold : ColdStart tr)
    (S e : Nat) (hS : 0 < S) :
    score b (work d (pickCold tr.time M S e)) ≤ cube (M + (S - 1)) := by
  cases e with
  | zero =>
    let x := envelope tr.stock tr.arrive 0 (M + (S - 1))
    have cov : Covers d (pickCold tr.time M S 0) (marks b x) := by
      intro i hi j hj k hk
      by_cases hp : coldEpoch M S (tr.time i j k) = 0
      · let t := tr.time i j k
        have htLe : t ≤ M + (S - 1) := by
          unfold coldEpoch at hp
          split at hp
          · omega
          · have hlt : t - M < S := by
              have hdiv := Nat.div_eq_zero_iff.mp hp
              omega
            omega
        have seen (p : Plane) (i' j' : Nat) : tr.stock t p i' j' ≤ x p i' j' := by
          have h := visible tr 0 (M + (S - 1)) p i' j' t htLe
          simpa only [Nat.zero_add] using h
        obtain ⟨ha, hb, hc⟩ := tr.live i hi j hj k hk
        have a : b .a ≤ x .a i k := Nat.le_trans ha (seen .a i k)
        have bb : b .b ≤ x .b j k := Nat.le_trans hb (seen .b j k)
        have c : b .c ≤ x .c i j := Nat.le_trans hc (seen .c i j)
        simp [pickCold, hp, marks, a, bb, c]
      · simp [pickCold, hp]
    exact Nat.le_trans (weightedSegment d b _ x cov)
      (cubeMono (envelopeMassCold tr hcold (M + (S - 1))))
  | succ e' =>
    let u := M + (e' + 1) * S
    let x := envelope tr.stock tr.arrive u (S - 1)
    have cov : Covers d (pickCold tr.time M S (e' + 1)) (marks b x) := by
      intro i hi j hj k hk
      by_cases hp : coldEpoch M S (tr.time i j k) = e' + 1
      · let t := tr.time i j k
        have hGeM : M ≤ t := by
          unfold coldEpoch at hp
          split at hp
          · omega
          · omega
        have hdiv : (t - M) / S = e' + 1 := by
          unfold coldEpoch at hp
          split at hp
          · omega
          · exact hp
        have hr : (t - M) % S ≤ S - 1 := by
          have h := Nat.mod_lt (t - M) hS
          omega
        have ht : u + (t - M) % S = t := by
          have hmd := Nat.mod_add_div (t - M) S
          rw [hdiv] at hmd
          dsimp [u]
          rw [Nat.mul_comm (e' + 1) S]
          omega
        have seen (p : Plane) (i' j' : Nat) : tr.stock t p i' j' ≤ x p i' j' := by
          have h := visible tr u (S - 1) p i' j' ((t - M) % S) hr
          rw [ht] at h
          exact h
        obtain ⟨ha, hb, hc⟩ := tr.live i hi j hj k hk
        have a : b .a ≤ x .a i k := Nat.le_trans ha (seen .a i k)
        have bb : b .b ≤ x .b j k := Nat.le_trans hb (seen .b j k)
        have c : b .c ≤ x .c i j := Nat.le_trans hc (seen .c i j)
        simp [pickCold, hp, marks, a, bb, c]
      · simp [pickCold, hp]
    exact Nat.le_trans (weightedSegment d b _ x cov)
      (cubeMono (envelopeMass tr u (S - 1)))

/-- **Cold-Start Epoch-0 Tightened Segment Count**:
    Starting from an empty fast memory, epoch 0 absorbs `M + S` ticks instead of `S`,
    reducing total epochs to `(Q - M) / S + 1`. -/
theorem coldSegmentCount (tr : Trace d b M Q) (hcold : ColdStart tr)
    (S F : Nat) (hS : 0 < S)
    (cut : cube (M + (S - 1)) < score b (F + 1)) :
    d.m * d.n * d.k ≤ ((Q - M) / S + 1) * F := by
  let E := (Q - M) / S + 1
  let v := pickCold tr.time M S
  have bound (e : Nat) : work d (v e) ≤ F := by
    by_cases ok : work d (v e) ≤ F
    · exact ok
    · have lo : F + 1 ≤ work d (v e) := by omega
      have a := scoreMono b lo
      have z : score b (work d (v e)) ≤ cube (M + (S - 1)) :=
        coldEpochScore tr hcold S e hS
      omega
  calc
    d.m * d.n * d.k = work d (fun _ _ _ => 1) := by
      simp [work, sumConst, Nat.mul_assoc]
    _ ≤ work d (fun i j k => sumN E (fun e => v e i j k)) := by
      apply workMono
      intro i hi j hj k hk
      have hDone := tr.doneBy i hi j hj k hk
      have he : coldEpoch M S (tr.time i j k) < E := by
        unfold coldEpoch
        split
        · exact Nat.zero_lt_succ _
        · have hsub : tr.time i j k - M ≤ Q - M := by omega
          have hdiv : (tr.time i j k - M) / S ≤ (Q - M) / S :=
            Nat.div_le_div_right hsub
          exact Nat.lt_succ_of_le hdiv
      change 1 ≤ sumN E (fun e => if coldEpoch M S (tr.time i j k) = e then 1 else 0)
      rw [sumHit]
      simp [he]
    _ = sumN E (fun e => work d (v e)) := workSum d E v
    _ ≤ sumN E (fun _ => F) := sumMono _ _ _ (fun e _ => bound e)
    _ = _ := sumConst E F

/-- **Cold-Start Integer I/O Certificate**: recovers a full `+M` over warm-start
    whenever at least 2 epochs are required (`h ≥ 1`, `h * F < m*n*k → M + h * S ≤ Q`). -/
theorem cold_start_ioLower (tr : Trace d b M Q) (hcold : ColdStart tr)
    (S F h : Nat) (hS : 0 < S) (hhPos : 0 < h)
    (cut : cube (M + (S - 1)) < score b (F + 1))
    (need : h * F < d.m * d.n * d.k) : M + h * S ≤ Q := by
  have count := coldSegmentCount tr hcold S F hS cut
  have epochs : h ≤ (Q - M) / S := by
    by_cases ok : h ≤ (Q - M) / S
    · exact ok
    · have hle : (Q - M) / S + 1 ≤ h := by omega
      have hm := Nat.mul_le_mul_right F hle
      omega
  have hQGeM : M ≤ Q := by
    by_cases hqm : M ≤ Q
    · exact hqm
    · have hz : Q - M = 0 := by omega
      rw [hz, Nat.zero_div] at epochs
      omega
  have hm := Nat.mul_le_mul_right S epochs
  have hq := Nat.mod_add_div (Q - M) S
  rw [Nat.mul_comm S ((Q - M) / S)] at hq
  omega

/-! ## 5. Exact Sharp `2 / sqrt(M)` Closed-Form Square-Law Theorems (Smith-van de Geijn / Kwasniewski) -/

/-- At `S = 2 * M`, every epoch satisfies `bA * bB * bC * W_e^2 ≤ M^3` (cancelling `27`). -/
theorem epoch_sharp_cube (tr : Trace d b M Q) (e : Nat) (hM : 0 < M) :
    (b .a * b .b * b .c) * (work d (pick tr.time (2 * M) e) * work d (pick tr.time (2 * M) e)) ≤
      cube M := by
  have hS : 0 < 2 * M := by omega
  have h1 := epochScore tr (2 * M) e hS
  have h2 : cube (M + (2 * M - 1)) ≤ cube (3 * M) := cubeMono (by omega)
  have h3 : cube (3 * M) = 27 * cube M := by unfold cube; grind
  have h4 : 27 * ((b .a * b .b * b .c) *
      (work d (pick tr.time (2 * M) e) * work d (pick tr.time (2 * M) e))) ≤ 27 * cube M := by
    simpa [score, h3] using Nat.le_trans h1 h2
  exact Nat.le_of_mul_le_mul_left h4 (by decide)

theorem cold_epoch_sharp_cube (tr : Trace d b M Q) (hcold : ColdStart tr)
    (e : Nat) (hM : 0 < M) :
    (b .a * b .b * b .c) *
      (work d (pickCold tr.time M (2 * M) e) * work d (pickCold tr.time M (2 * M) e)) ≤
      cube M := by
  have hS : 0 < 2 * M := by omega
  have h1 := coldEpochScore tr hcold (2 * M) e hS
  have h2 : cube (M + (2 * M - 1)) ≤ cube (3 * M) := cubeMono (by omega)
  have h3 : cube (3 * M) = 27 * cube M := by unfold cube; grind
  have h4 : 27 * ((b .a * b .b * b .c) *
      (work d (pickCold tr.time M (2 * M) e) * work d (pickCold tr.time M (2 * M) e))) ≤
      27 * cube M := by
    simpa [score, h3] using Nat.le_trans h1 h2
  exact Nat.le_of_mul_le_mul_left h4 (by decide)

/-- **Sharp Multi-Epoch GEMM Square-Law Lower Bound (Warm Start, Exact `2/sqrt(M)` Constant)**:
    `4 * bA * bB * bC * (m * n * k)^2 ≤ M * (Q + 2 * M)^2`.
    Equivalently, `Q ≥ 2 * sqrt(bA * bB * bC) * m * n * k / sqrt(M) - 2 * M`. -/
theorem gemm_sharp_square_bound_warm (tr : Trace d b M Q) (hM : 0 < M) :
    4 * (b .a * b .b * b .c) * ((d.m * d.n * d.k) * (d.m * d.n * d.k)) ≤
      M * ((Q + 2 * M) * (Q + 2 * M)) := by
  let S := 2 * M
  let E := Q / S + 1
  let v := pick tr.time S
  let W := fun e => work d (v e)
  have hTot : d.m * d.n * d.k ≤ sumN E W := by
    calc
      d.m * d.n * d.k = work d (fun _ _ _ => 1) := by
        simp [work, sumConst, Nat.mul_assoc]
      _ ≤ work d (fun i j k => sumN E (fun e => v e i j k)) := by
        apply workMono
        intro i hi j hj k hk
        have hq : tr.time i j k / S ≤ Q / S :=
          Nat.div_le_div_right (tr.doneBy i hi j hj k hk)
        have he : tr.time i j k / S < E := Nat.lt_succ_of_le hq
        change 1 ≤ sumN E (fun e => if tr.time i j k / S = e then 1 else 0)
        rw [sumHit]
        simp [he]
      _ = sumN E W := workSum d E v
  -- By Cauchy-Schwarz: (sumN E W)^2 ≤ E * sumN E (W^2), and B * W_e^2 ≤ M^3.
  let B := b .a * b .b * b .c
  have hCS : sumN E W * sumN E W ≤ sumN E (fun _ => 1) * sumN E (fun e => W e * W e) :=
    sumCS E W (fun _ => 1) (fun e => W e * W e) (fun e _ => by simp)
  rw [sumConst, Nat.mul_one] at hCS
  have hBW : B * (sumN E W * sumN E W) ≤ E * (E * cube M) := calc
    B * (sumN E W * sumN E W) ≤ B * (E * sumN E (fun e => W e * W e)) :=
      Nat.mul_le_mul_left B hCS
    _ = E * (B * sumN E (fun e => W e * W e)) := by ac_rfl
    _ = E * sumN E (fun e => B * (W e * W e)) := by rw [sumLeft]
    _ ≤ E * sumN E (fun _ => cube M) :=
      Nat.mul_le_mul_left E (sumMono E _ _ (fun e _ => epoch_sharp_cube tr e hM))
    _ = E * (E * cube M) := by rw [sumConst]
  have hES : E * S ≤ Q + 2 * M := by
    have hq := Nat.mod_add_div Q S
    dsimp [E, S] at hq ⊢
    rw [Nat.add_mul, Nat.one_mul, Nat.mul_comm (Q / (2 * M)) (2 * M)]
    omega
  have hWorkSq : B * ((d.m * d.n * d.k) * (d.m * d.n * d.k)) ≤ E * (E * cube M) :=
    Nat.le_trans (Nat.mul_le_mul_left B (Nat.mul_le_mul hTot hTot)) hBW
  calc
    4 * B * ((d.m * d.n * d.k) * (d.m * d.n * d.k))
        = 4 * (B * ((d.m * d.n * d.k) * (d.m * d.n * d.k))) := by ac_rfl
    _ ≤ 4 * (E * (E * cube M)) := Nat.mul_le_mul_left 4 hWorkSq
    _ = M * ((E * S) * (E * S)) := by
      dsimp [S]; unfold cube; grind
    _ ≤ M * ((Q + 2 * M) * (Q + 2 * M)) :=
      Nat.mul_le_mul_left M (Nat.mul_le_mul hES hES)

/-- **Sharp Multi-Epoch GEMM Square-Law Lower Bound (Cold Start, `+M` Tighter)**:
    Starting from an empty fast memory with `M ≤ Q`,
    `4 * bA * bB * bC * (m * n * k)^2 ≤ M * (Q + M)^2`,
    equivalently `Q ≥ 2 * sqrt(bA * bB * bC) * m * n * k / sqrt(M) - M`! -/
theorem gemm_sharp_square_bound_cold (tr : Trace d b M Q) (hcold : ColdStart tr)
    (hM : 0 < M) (hQM : M ≤ Q) :
    4 * (b .a * b .b * b .c) * ((d.m * d.n * d.k) * (d.m * d.n * d.k)) ≤
      M * ((Q + M) * (Q + M)) := by
  let S := 2 * M
  let E := (Q - M) / S + 1
  let v := pickCold tr.time M S
  let W := fun e => work d (v e)
  have hTot : d.m * d.n * d.k ≤ sumN E W := by
    calc
      d.m * d.n * d.k = work d (fun _ _ _ => 1) := by
        simp [work, sumConst, Nat.mul_assoc]
      _ ≤ work d (fun i j k => sumN E (fun e => v e i j k)) := by
        apply workMono
        intro i hi j hj k hk
        have hDone := tr.doneBy i hi j hj k hk
        have he : coldEpoch M S (tr.time i j k) < E := by
          unfold coldEpoch
          split
          · exact Nat.zero_lt_succ _
          · have hsub : tr.time i j k - M ≤ Q - M := by omega
            have hdiv : (tr.time i j k - M) / S ≤ (Q - M) / S :=
              Nat.div_le_div_right hsub
            exact Nat.lt_succ_of_le hdiv
        change 1 ≤ sumN E (fun e => if coldEpoch M S (tr.time i j k) = e then 1 else 0)
        rw [sumHit]
        simp [he]
      _ = sumN E W := workSum d E v
  let B := b .a * b .b * b .c
  have hCS : sumN E W * sumN E W ≤ sumN E (fun _ => 1) * sumN E (fun e => W e * W e) :=
    sumCS E W (fun _ => 1) (fun e => W e * W e) (fun e _ => by simp)
  rw [sumConst, Nat.mul_one] at hCS
  have hBW : B * (sumN E W * sumN E W) ≤ E * (E * cube M) := calc
    B * (sumN E W * sumN E W) ≤ B * (E * sumN E (fun e => W e * W e)) :=
      Nat.mul_le_mul_left B hCS
    _ = E * (B * sumN E (fun e => W e * W e)) := by ac_rfl
    _ = E * sumN E (fun e => B * (W e * W e)) := by rw [sumLeft]
    _ ≤ E * sumN E (fun _ => cube M) :=
      Nat.mul_le_mul_left E (sumMono E _ _ (fun e _ => cold_epoch_sharp_cube tr hcold e hM))
    _ = E * (E * cube M) := by rw [sumConst]
  have hES : E * S ≤ Q + M := by
    have hq := Nat.mod_add_div (Q - M) S
    dsimp [E, S] at hq ⊢
    rw [Nat.add_mul, Nat.one_mul, Nat.mul_comm ((Q - M) / (2 * M)) (2 * M)]
    omega
  have hWorkSq : B * ((d.m * d.n * d.k) * (d.m * d.n * d.k)) ≤ E * (E * cube M) :=
    Nat.le_trans (Nat.mul_le_mul_left B (Nat.mul_le_mul hTot hTot)) hBW
  calc
    4 * B * ((d.m * d.n * d.k) * (d.m * d.n * d.k))
        = 4 * (B * ((d.m * d.n * d.k) * (d.m * d.n * d.k))) := by ac_rfl
    _ ≤ 4 * (E * (E * cube M)) := Nat.mul_le_mul_left 4 hWorkSq
    _ = M * ((E * S) * (E * S)) := by
      dsimp [S]; unfold cube; grind
    _ ≤ M * ((Q + M) * (Q + M)) :=
      Nat.mul_le_mul_left M (Nat.mul_le_mul hES hES)

/-- Pure-`Nat` quadratic Minkowski combination: `X u^2 ≤ M A^2 ∧ X v^2 ≤ M C^2 → X (u+v)^2 ≤ M (A+C)^2`. -/
theorem combine_sq_bound (X M u v A C : Nat)
    (hu : X * (u * u) ≤ M * (A * A))
    (hv : X * (v * v) ≤ M * (C * C)) :
    X * ((u + v) * (u + v)) ≤ M * ((A + C) * (A + C)) := by
  have hCrossSq : (X * (u * v)) * (X * (u * v)) ≤ (M * (A * C)) * (M * (A * C)) := calc
    (X * (u * v)) * (X * (u * v))
        = (X * (u * u)) * (X * (v * v)) := by ac_rfl
    _ ≤ (M * (A * A)) * (M * (C * C)) := Nat.mul_le_mul hu hv
    _ = (M * (A * C)) * (M * (A * C)) := by ac_rfl
  have hCross : X * (u * v) ≤ M * (A * C) := unsquare hCrossSq
  have hLHS : X * ((u + v) * (u + v)) =
      X * (u * u) + 2 * (X * (u * v)) + X * (v * v) := by grind
  have hRHS : M * ((A + C) * (A + C)) =
      M * (A * A) + 2 * (M * (A * C)) + M * (C * C) := by grind
  rw [hLHS, hRHS]
  omega

/-- Pure-`Nat` multi-domain aggregation: summing `X w_i^2 ≤ M q_i^2` over `P` domains
    gives `X (∑ w_i)^2 ≤ M (∑ q_i)^2` with ZERO `-P * S` dead-zone loss! -/
theorem sum_sq_bound (P X M : Nat) (w q : Nat → Nat)
    (h : ∀ i, i < P → X * (w i * w i) ≤ M * (q i * q i)) :
    X * (sumN P w * sumN P w) ≤ M * (sumN P q * sumN P q) := by
  induction P with
  | zero => simp [sumN]
  | succ P ih =>
    simp only [sumN]
    exact combine_sq_bound X M (sumN P w) (w P) (sumN P q) (q P)
      (ih (fun i hi => h i (by omega))) (h P (by omega))

/-- **Zero-Loss Cold-Start Sharp GEMM Square-Law Theorem (Smith-van de Geijn / Kwasniewski)**:
    For EVERY cold-start GEMM trace (`ColdStart tr`, ANY `M > 0`, ANY `Q ≥ 0`),
      `4 * bA * bB * bC * (m * n * k)^2 ≤ M * Q^2`,
    i.e. `Q ≥ 2 * sqrt(bA * bB * bC) * m * n * k / sqrt(M)` with ZERO `-M` subtraction! -/
theorem gemm_cold_zero_loss_square_bound (tr : Trace d b M Q)
    (hcold : ColdStart tr) (hM : 0 < M) :
    4 * (b .a * b .b * b .c) * ((d.m * d.n * d.k) * (d.m * d.n * d.k)) ≤
      M * (Q * Q) := by
  let B := b .a * b .b * b .c
  by_cases hSmall : Q ≤ 3 * M
  · -- Single cold epoch [0, Q] has mass ≤ Q ≤ 3*M.
    let x := envelope tr.stock tr.arrive 0 Q
    have cov : Covers d (fun _ _ _ => 1) (marks b x) := by
      intro i hi j hj k hk
      obtain ⟨ha, hb, hc⟩ := tr.live i hi j hj k hk
      have seen (p : Plane) (i' j' : Nat) : tr.stock (tr.time i j k) p i' j' ≤ x p i' j' := by
        have h := visible tr 0 Q p i' j' (tr.time i j k) (tr.doneBy i hi j hj k hk)
        rwa [Nat.zero_add] at h
      have a : b .a ≤ x .a i k := Nat.le_trans ha (seen .a i k)
      have bb : b .b ≤ x .b j k := Nat.le_trans hb (seen .b j k)
      have c : b .c ≤ x .c i j := Nat.le_trans hc (seen .c i j)
      simp [marks, a, bb, c]
    have hW : work d (fun _ _ _ => 1) = d.m * d.n * d.k := by
      simp [work, sumConst, Nat.mul_assoc]
    have hSeg := weightedSegment d b (fun _ _ _ => 1) x cov
    rw [hW] at hSeg
    have hMass := envelopeMassCold tr hcold Q
    have hCube : score b (d.m * d.n * d.k) ≤ cube Q :=
      Nat.le_trans hSeg (cubeMono hMass)
    have hQ3 : cube Q ≤ (3 * M) * (Q * Q) := by
      unfold cube
      have := Nat.mul_le_mul_right (Q * Q) hSmall
      simpa only [Nat.mul_assoc] using this
    have h27 : 27 * (B * ((d.m * d.n * d.k) * (d.m * d.n * d.k))) ≤ 3 * (M * (Q * Q)) := by
      have h1 := Nat.le_trans hCube hQ3
      unfold score at h1
      dsimp [B]
      calc
        27 * (b .a * b .b * b .c * (d.m * d.n * d.k * (d.m * d.n * d.k)))
            ≤ (3 * M) * (Q * Q) := h1
        _ = 3 * (M * (Q * Q)) := by ac_rfl
    have h9 : 9 * (B * ((d.m * d.n * d.k) * (d.m * d.n * d.k))) ≤ M * (Q * Q) := by
      have h27' : 3 * (9 * (B * ((d.m * d.n * d.k) * (d.m * d.n * d.k)))) ≤ 3 * (M * (Q * Q)) := by
        have : 3 * (9 * (B * ((d.m * d.n * d.k) * (d.m * d.n * d.k)))) =
            27 * (B * ((d.m * d.n * d.k) * (d.m * d.n * d.k))) := by grind
        rw [this]; exact h27
      exact Nat.le_of_mul_le_mul_left h27' (by decide)
    have h4 : 4 * B * ((d.m * d.n * d.k) * (d.m * d.n * d.k)) ≤
        9 * (B * ((d.m * d.n * d.k) * (d.m * d.n * d.k))) := by grind
    exact Nat.le_trans h4 h9
  · -- Large regime: Q = 3*M + k*(2*M) + r, with 0 ≤ r < 2*M.
    let S := 2 * M
    let k := (Q - 3 * M) / S
    let r := (Q - 3 * M) % S
    have hS : 0 < S := by dsimp [S]; omega
    have hrLt : r < S := Nat.mod_lt (Q - 3 * M) hS
    have hQDecomp : Q = 3 * M + k * S + r := by
      have hmd := Nat.mod_add_div (Q - 3 * M) S
      dsimp [k, r]
      rw [Nat.mul_comm S ((Q - 3 * M) / S)] at hmd
      omega
    -- Epoch index in {0, ..., k} for full epochs, and k + 1 for the tail (t > 3*M + k*S).
    let idx := fun t => if t ≤ 3 * M then 0 else (t - 3 * M - 1) / S + 1
    let vFull : Nat → Volume := fun e i j k' => if idx (tr.time i j k') = e then 1 else 0
    let vTail : Volume := fun i j k' => if 3 * M + k * S < tr.time i j k' then 1 else 0
    -- Bound each full epoch e ∈ [0, k]: 4 * B * W_e^2 ≤ M * (2*M)^2.
    have hFullEach (e : Nat) (_he : e < k + 1) :
        4 * B * (work d (vFull e) * work d (vFull e)) ≤ M * (S * S) := by
      cases e with
      | zero =>
        let x := envelope tr.stock tr.arrive 0 (3 * M)
        have cov : Covers d (vFull 0) (marks b x) := by
          intro i hi j hj k' hk'
          by_cases hp : idx (tr.time i j k') = 0
          · have htLe : tr.time i j k' ≤ 3 * M := by
              dsimp [idx] at hp
              split at hp
              · assumption
              · exact (Nat.succ_ne_zero _ hp).elim
            have seen (p : Plane) (i' j' : Nat) :
                tr.stock (tr.time i j k') p i' j' ≤ x p i' j' := by
              have h := visible tr 0 (3 * M) p i' j' (tr.time i j k') htLe
              rwa [Nat.zero_add] at h
            obtain ⟨ha, hb, hc⟩ := tr.live i hi j hj k' hk'
            have a : b .a ≤ x .a i k' := Nat.le_trans ha (seen .a i k')
            have bb : b .b ≤ x .b j k' := Nat.le_trans hb (seen .b j k')
            have c : b .c ≤ x .c i j := Nat.le_trans hc (seen .c i j)
            simp [vFull, hp, marks, a, bb, c]
          · simp [vFull, hp]
        have hSeg := Nat.le_trans (weightedSegment d b _ x cov)
          (cubeMono (envelopeMassCold tr hcold (3 * M)))
        have h3 : cube (3 * M) = 27 * cube M := by unfold cube; grind
        rw [h3] at hSeg
        have hB : B * (work d (vFull 0) * work d (vFull 0)) ≤ cube M :=
          Nat.le_of_mul_le_mul_left hSeg (by decide)
        calc
          4 * B * (work d (vFull 0) * work d (vFull 0))
              = 4 * (B * (work d (vFull 0) * work d (vFull 0))) := by ac_rfl
          _ ≤ 4 * cube M := Nat.mul_le_mul_left 4 hB
          _ = M * (S * S) := by dsimp [S]; unfold cube; grind
      | succ e' =>
        let u := 3 * M + e' * S + 1
        let x := envelope tr.stock tr.arrive u (S - 1)
        have cov : Covers d (vFull (e' + 1)) (marks b x) := by
          intro i hi j hj k' hk'
          by_cases hp : idx (tr.time i j k') = e' + 1
          · let t := tr.time i j k'
            have htGt : 3 * M < t := by
              dsimp [idx, t] at hp
              split at hp
              · omega
              · omega
            have hdiv : (t - 3 * M - 1) / S = e' := by
              dsimp [idx] at hp
              split at hp
              · exact (Nat.succ_ne_zero _ hp.symm).elim
              · exact Nat.succ.inj hp
            have hrem : (t - 3 * M - 1) % S ≤ S - 1 := by
              have := Nat.mod_lt (t - 3 * M - 1) hS
              omega
            have htEq : u + (t - 3 * M - 1) % S = t := by
              have hmd := Nat.mod_add_div (t - 3 * M - 1) S
              rw [hdiv] at hmd
              dsimp [u]
              rw [Nat.mul_comm e' S]
              omega
            have seen (p : Plane) (i' j' : Nat) : tr.stock t p i' j' ≤ x p i' j' := by
              have h := visible tr u (S - 1) p i' j' ((t - 3 * M - 1) % S) hrem
              rw [htEq] at h
              exact h
            obtain ⟨ha, hb, hc⟩ := tr.live i hi j hj k' hk'
            have a : b .a ≤ x .a i k' := Nat.le_trans ha (seen .a i k')
            have bb : b .b ≤ x .b j k' := Nat.le_trans hb (seen .b j k')
            have c : b .c ≤ x .c i j := Nat.le_trans hc (seen .c i j)
            simp [vFull, hp, marks, a, bb, c]
          · simp [vFull, hp]
        have hSeg := Nat.le_trans (weightedSegment d b _ x cov)
          (cubeMono (envelopeMass tr u (S - 1)))
        have hLe3 : cube (M + (S - 1)) ≤ cube (3 * M) := cubeMono (by dsimp [S]; omega)
        have h3 : cube (3 * M) = 27 * cube M := by unfold cube; grind
        have h27 : 27 * (B * (work d (vFull (e' + 1)) * work d (vFull (e' + 1)))) ≤ 27 * cube M := by
          simpa [score, B, h3] using Nat.le_trans hSeg hLe3
        have hB : B * (work d (vFull (e' + 1)) * work d (vFull (e' + 1))) ≤ cube M :=
          Nat.le_of_mul_le_mul_left h27 (by decide)
        calc
          4 * B * (work d (vFull (e' + 1)) * work d (vFull (e' + 1)))
              = 4 * (B * (work d (vFull (e' + 1)) * work d (vFull (e' + 1)))) := by ac_rfl
          _ ≤ 4 * cube M := Nat.mul_le_mul_left 4 hB
          _ = M * (S * S) := by dsimp [S]; unfold cube; grind
    -- Bound tail epoch (t > 3*M + k*S): 4 * B * W_tail^2 ≤ M * (M + r)^2.
    have hTail : 4 * B * (work d vTail * work d vTail) ≤ M * ((M + r) * (M + r)) := by
      by_cases hr0 : r = 0
      · have hZero : work d vTail = 0 := by
          have hle : work d vTail ≤ work d (fun _ _ _ => 0) := by
            apply workMono
            intro i hi j hj k' hk'
            have hDone := tr.doneBy i hi j hj k' hk'
            have hnot : ¬ 3 * M + k * S < tr.time i j k' := by omega
            simp [vTail, hnot]
          simp [work, sumConst] at hle
          exact hle
        rw [hZero]; simp
      · let u := 3 * M + k * S + 1
        let x := envelope tr.stock tr.arrive u (r - 1)
        have cov : Covers d vTail (marks b x) := by
          intro i hi j hj k' hk'
          by_cases hp : 3 * M + k * S < tr.time i j k'
          · let t := tr.time i j k'
            have hDone := tr.doneBy i hi j hj k' hk'
            have hOff : t - u ≤ r - 1 := by dsimp [u, t]; omega
            have htEq : u + (t - u) = t := by dsimp [u, t]; omega
            have seen (p : Plane) (i' j' : Nat) : tr.stock t p i' j' ≤ x p i' j' := by
              have h := visible tr u (r - 1) p i' j' (t - u) hOff
              rw [htEq] at h
              exact h
            obtain ⟨ha, hb, hc⟩ := tr.live i hi j hj k' hk'
            have a : b .a ≤ x .a i k' := Nat.le_trans ha (seen .a i k')
            have bb : b .b ≤ x .b j k' := Nat.le_trans hb (seen .b j k')
            have c : b .c ≤ x .c i j := Nat.le_trans hc (seen .c i j)
            simp [vTail, hp, marks, a, bb, c]
          · simp [vTail, hp]
        have hSeg := Nat.le_trans (weightedSegment d b _ x cov)
          (cubeMono (envelopeMass tr u (r - 1)))
        have hMr : M + (r - 1) ≤ M + r := by omega
        have hLe : score b (work d vTail) ≤ cube (M + r) :=
          Nat.le_trans hSeg (cubeMono hMr)
        have hMr3M : M + r ≤ 3 * M := by dsimp [S] at hrLt; omega
        have hC3 : cube (M + r) ≤ (3 * M) * ((M + r) * (M + r)) := by
          unfold cube
          have := Nat.mul_le_mul_right ((M + r) * (M + r)) hMr3M
          simpa only [Nat.mul_assoc] using this
        have h27 : 27 * (B * (work d vTail * work d vTail)) ≤ 3 * (M * ((M + r) * (M + r))) := by
          have h1 := Nat.le_trans hLe hC3
          unfold score at h1
          dsimp [B]
          calc
            27 * (b .a * b .b * b .c * (work d vTail * work d vTail))
                ≤ (3 * M) * ((M + r) * (M + r)) := h1
            _ = 3 * (M * ((M + r) * (M + r))) := by ac_rfl
        have h9 : 9 * (B * (work d vTail * work d vTail)) ≤ M * ((M + r) * (M + r)) := by
          have h27' : 3 * (9 * (B * (work d vTail * work d vTail))) ≤
              3 * (M * ((M + r) * (M + r))) := by
            have : 3 * (9 * (B * (work d vTail * work d vTail))) =
                27 * (B * (work d vTail * work d vTail)) := by grind
            rw [this]; exact h27
          exact Nat.le_of_mul_le_mul_left h27' (by decide)
        have h4 : 4 * B * (work d vTail * work d vTail) ≤
            9 * (B * (work d vTail * work d vTail)) := by grind
        exact Nat.le_trans h4 h9
    -- Sum full epochs via sum_sq_bound and combine with tail!
    have hFullSum := sum_sq_bound (k + 1) (4 * B) M (fun e => work d (vFull e)) (fun _ => S) hFullEach
    rw [sumConst] at hFullSum
    have hComb := combine_sq_bound (4 * B) M
      (sumN (k + 1) (fun e => work d (vFull e))) (work d vTail)
      ((k + 1) * S) (M + r) hFullSum hTail
    have hSumEq : (k + 1) * S + (M + r) = Q := by
      dsimp [S] at hQDecomp ⊢
      grind
    rw [hSumEq] at hComb
    -- Total work ≤ sum full + tail.
    have hCovTot : d.m * d.n * d.k ≤
        sumN (k + 1) (fun e => work d (vFull e)) + work d vTail := by
      calc
        d.m * d.n * d.k = work d (fun _ _ _ => 1) := by
          simp [work, sumConst, Nat.mul_assoc]
        _ ≤ work d (fun i j k' => sumN (k + 1) (fun e => vFull e i j k') + vTail i j k') := by
          apply workMono
          intro i hi j hj k' hk'
          by_cases htTail : 3 * M + k * S < tr.time i j k'
          · simp [vTail, htTail]
          · have hIdxLt : idx (tr.time i j k') < k + 1 := by
              dsimp [idx]
              split
              · exact Nat.zero_lt_succ k
              · have hSub : tr.time i j k' - 3 * M - 1 < k * S := by omega
                have hDivLt : (tr.time i j k' - 3 * M - 1) / S < k :=
                  (Nat.div_lt_iff_lt_mul hS).mpr hSub
                exact Nat.succ_lt_succ hDivLt
            have hHit : sumN (k + 1) (fun e => vFull e i j k') = 1 := by
              change sumN (k + 1) (fun e => if idx (tr.time i j k') = e then 1 else 0) = 1
              rw [sumHit]
              simp [hIdxLt]
            omega
        _ = sumN (k + 1) (fun e => work d (vFull e)) + work d vTail := by
          rw [workAdd, workSum]
    exact Nat.le_trans (Nat.mul_le_mul_left (4 * B) (Nat.mul_le_mul hCovTot hCovTot)) hComb

/-- **Parallel `P`-Domain Cold-Start Zero-Deadzone GEMM Theorem (Fixes Proofline's `5.2x` Dead Zone)**:
    Given `P` parallel domains each executing a cold-start GEMM subproblem `d p` with
    fast memory `M > 0` and traffic `Q p`, total work `∑ W_p` and total traffic `∑ Q_p`
    satisfy `4 * bA * bB * bC * (∑ W_p)^2 ≤ M * (∑ Q_p)^2` — ZERO `-P * S` penalty! -/
theorem gemm_parallel_cold_zero_deadzone
    (P : Nat) (dp : Nat → Dims) (b : Width) (M : Nat) (qp : Nat → Nat)
    (trp : ∀ p, p < P → Trace (dp p) b M (qp p))
    (hcold : ∀ p (hp : p < P), ColdStart (trp p hp))
    (hM : 0 < M) :
    4 * (b .a * b .b * b .c) *
      (sumN P (fun p => (dp p).m * (dp p).n * (dp p).k) *
       sumN P (fun p => (dp p).m * (dp p).n * (dp p).k)) ≤
      M * (sumN P qp * sumN P qp) :=
  sum_sq_bound P (4 * (b .a * b .b * b .c)) M
    (fun p => (dp p).m * (dp p).n * (dp p).k) qp
    (fun p hp => gemm_cold_zero_loss_square_bound (trp p hp) (hcold p hp) hM)

/-! ## 6. Cold-Access Floor & Piecewise Rectangular GEMM Lower Bound -/

def coldAccess (d : Dims) (b : Width) : Nat :=
  b .a * (d.m * d.k) + b .b * (d.n * d.k) + b .c * (d.m * d.n)

/-- **Cold-Access Floor from the Same Operational Trace**:
    For any non-empty GEMM (`m, n, k > 0`) starting from empty fast memory (`ColdStart tr`),
    every element of `A`, `B`, and `C` participates in at least one elementary product,
    so total admitted bytes satisfy `bA*m*k + bB*n*k + bC*m*n ≤ Q`. -/
theorem cold_access_lower_bound (tr : Trace d b M Q) (hcold : ColdStart tr)
    (hm : 0 < d.m) (hn : 0 < d.n) (hk : 0 < d.k) :
    coldAccess d b ≤ Q := by
  let x := envelope tr.stock tr.arrive 0 Q
  have hA : b .a * (d.m * d.k) ≤ area d x .a := by
    have hEntry (i : Nat) (hi : i < d.m) (k : Nat) (hk' : k < d.k) :
        b .a ≤ x .a i k := by
      have hlive := (tr.live i hi 0 hn k hk').1
      have hvis := visible tr 0 Q .a i k (tr.time i 0 k) (tr.doneBy i hi 0 hn k hk')
      rw [Nat.zero_add] at hvis
      exact Nat.le_trans hlive hvis
    calc
      b .a * (d.m * d.k) = sumN d.m (fun _ => sumN d.k (fun _ => b .a)) := by
        simp [sumConst]; ac_rfl
      _ ≤ area d x .a :=
        sumMono _ _ _ (fun i hi => sumMono _ _ _ (fun k hk' => hEntry i hi k hk'))
  have hB : b .b * (d.n * d.k) ≤ area d x .b := by
    have hEntry (j : Nat) (hj : j < d.n) (k : Nat) (hk' : k < d.k) :
        b .b ≤ x .b j k := by
      have hlive := (tr.live 0 hm j hj k hk').2.1
      have hvis := visible tr 0 Q .b j k (tr.time 0 j k) (tr.doneBy 0 hm j hj k hk')
      rw [Nat.zero_add] at hvis
      exact Nat.le_trans hlive hvis
    calc
      b .b * (d.n * d.k) = sumN d.n (fun _ => sumN d.k (fun _ => b .b)) := by
        simp [sumConst]; ac_rfl
      _ ≤ area d x .b :=
        sumMono _ _ _ (fun j hj => sumMono _ _ _ (fun k hk' => hEntry j hj k hk'))
  have hC : b .c * (d.m * d.n) ≤ area d x .c := by
    have hEntry (i : Nat) (hi : i < d.m) (j : Nat) (hj : j < d.n) :
        b .c ≤ x .c i j := by
      have hlive := (tr.live i hi j hj 0 hk).2.2
      have hvis := visible tr 0 Q .c i j (tr.time i j 0) (tr.doneBy i hi j hj 0 hk)
      rw [Nat.zero_add] at hvis
      exact Nat.le_trans hlive hvis
    calc
      b .c * (d.m * d.n) = sumN d.m (fun _ => sumN d.n (fun _ => b .c)) := by
        simp [sumConst]; ac_rfl
      _ ≤ area d x .c :=
        sumMono _ _ _ (fun i hi => sumMono _ _ _ (fun j hj => hEntry i hi j hj))
  have hMass : mass d x ≤ Q := envelopeMassCold tr hcold Q
  unfold coldAccess
  unfold mass at hMass
  omega

/-- Labels identify individual output bytes (with byte offsets) for virtual birth accounting. -/
theorem charge_le_io {α : Type} (reads : Nat) (births stores : List α)
    (once : births.Nodup) (flushed : births ⊆ stores) :
    reads + births.length ≤ reads + stores.length :=
  Nat.add_le_add_left (once.length_le_of_subset flushed) reads

theorem materializedIO {α : Type} (reads : Nat) (births stores : List α)
    (tr : Trace d b M (reads + births.length))
    (once : births.Nodup) (flushed : births ⊆ stores)
    (S F h : Nat) (hS : 0 < S)
    (cut : cube (M + (S - 1)) < score b (F + 1))
    (need : h * F < d.m * d.n * d.k) : h * S ≤ reads + stores.length :=
  Nat.le_trans (ioLower tr S F h hS cut need)
    (charge_le_io reads births stores once flushed)

/-- **Piecewise Rectangular GEMM I/O Lower Bound**:
    Combines the cold-access floor (`bA*m*k + bB*n*k + bC*m*n`, dominant for tall-skinny
    LLM decode, LoRA, and GNN `(A@X)@W`) with the sharp multi-epoch cold-start volume bound
    (`M + h*S`, dominant for large square/rectangular GEMMs) on the same operational trace! -/
theorem piecewise_rectangular_gemm_io_bound
    (tr : Trace d b M Q) (hcold : ColdStart tr)
    (hm : 0 < d.m) (hn : 0 < d.n) (hk : 0 < d.k)
    (S F h : Nat) (hS : 0 < S) (hhPos : 0 < h)
    (cut : cube (M + (S - 1)) < score b (F + 1))
    (need : h * F < d.m * d.n * d.k) :
    max (coldAccess d b) (M + h * S) ≤ Q :=
  Nat.max_le.mpr ⟨cold_access_lower_bound tr hcold hm hn hk,
    cold_start_ioLower tr hcold S F h hS hhPos cut need⟩

/-- **Exact Regime-Switch Criterion (Tall-Skinny Cold-Access vs Volume Regime)**:
    Whenever `M * (coldAccess d b + M)^2 < 4 * bA * bB * bC * (m*n*k)^2`,
    any cold-start trace MUST strictly exceed the cold-access floor (`coldAccess d b < Q`). -/
theorem volume_strictly_dominates_cold_regime
    (tr : Trace d b M Q) (hcold : ColdStart tr)
    (hM : 0 < M) (hQM : M ≤ Q)
    (hRegime : M * ((coldAccess d b + M) * (coldAccess d b + M)) <
      4 * (b .a * b .b * b .c) * ((d.m * d.n * d.k) * (d.m * d.n * d.k))) :
    coldAccess d b < Q := by
  have hSq := gemm_sharp_square_bound_cold tr hcold hM hQM
  have hLt : M * ((coldAccess d b + M) * (coldAccess d b + M)) <
      M * ((Q + M) * (Q + M)) := Nat.lt_of_lt_of_le hRegime hSq
  have hSqLt : (coldAccess d b + M) * (coldAccess d b + M) < (Q + M) * (Q + M) := by
    by_cases hle : (Q + M) * (Q + M) ≤ (coldAccess d b + M) * (coldAccess d b + M)
    · have := Nat.mul_le_mul_left M hle; omega
    · omega
  by_cases hle : Q ≤ coldAccess d b
  · have hAdd : Q + M ≤ coldAccess d b + M := by omega
    have := Nat.mul_le_mul hAdd hAdd
    omega
  · omega

/-! ## 7. General HBL Optimal-Segment Tightening Lemma (Gap 3: `S* = 2M/(α-1)` vs `S = M`) -/

/-- For GEMM (`α = 3/2`), optimizing `S / (2M + S)^(3/2)` at `S* = 4M` strictly beats
    Proofline `projection_study.cpp`'s hardcoded `S = M` by exact factor `sqrt(2)`
    (squared ratio `(4M)^2 / (6M)^3 = 2 * M^2 / (3M)^3`, i.e., `1.4142x`!). -/
theorem hbl_optimal_segment_lift_gemm (M : Nat) (hM : 0 < M) :
    (4 * M) * (4 * M) * cube (3 * M) = 2 * ((M * M) * cube (6 * M)) ∧
    (M * M) * cube (6 * M) < (4 * M) * (4 * M) * cube (3 * M) := by
  have heq : (4 * M) * (4 * M) * cube (3 * M) = 2 * ((M * M) * cube (6 * M)) := by
    unfold cube; grind
  have hpos : 0 < (M * M) * cube (6 * M) := by
    unfold cube
    have hm2 : 0 < M * M := Nat.mul_pos hM hM
    have h6 : 0 < 6 * M := by omega
    exact Nat.mul_pos hm2 (Nat.mul_pos (Nat.mul_pos h6 h6) h6)
  exact ⟨heq, by omega⟩

/-- For 4-tensor / atomic-dim SDPA (`α = 2`), optimizing `S / (2M + S)^2` at `S* = 2M`
    strictly beats `projection_study.cpp`'s hardcoded `S = M` by exact factor `9/8 = 1.125x`
    (`(2M) / (4M)^2 = (9/8) * M / (3M)^2`, i.e., `8 * (2M) * (3M)^2 = 9 * M * (4M)^2`)! -/
theorem hbl_optimal_segment_lift_sdpa (M : Nat) (hM : 0 < M) :
    8 * ((2 * M) * ((3 * M) * (3 * M))) = 9 * (M * ((4 * M) * (4 * M))) ∧
    M * ((4 * M) * (4 * M)) < (2 * M) * ((3 * M) * (3 * M)) := by
  have heq : 8 * ((2 * M) * ((3 * M) * (3 * M))) = 9 * (M * ((4 * M) * (4 * M))) := by
    grind
  have hpos : 0 < M * ((4 * M) * (4 * M)) := by
    have h4 : 0 < 4 * M := by omega
    exact Nat.mul_pos hM (Nat.mul_pos h4 h4)
  exact ⟨heq, by omega⟩

/-! ## 8. Concrete Sharp Theorems & Non-Vacuous Operational Witness Traces -/

/-- `4×4×4` GEMM, `M = 4` bytes, unit widths: warm-start certifies `72 ≤ Q`,
    and cold-start certifies `76 ≤ Q` (vs Proofline `graph.cpp`'s `56` bytes: `1.357x`!). -/
theorem fourByFourWarm (q : Nat)
    (tr : Trace ⟨4, 4, 4⟩ (fun _ => 1) 4 q) : 72 ≤ q :=
  ioLower tr 8 7 9 (by decide) (by decide) (by decide)

theorem fourByFourCold (q : Nat)
    (tr : Trace ⟨4, 4, 4⟩ (fun _ => 1) 4 q) (hcold : ColdStart tr) : 76 ≤ q :=
  cold_start_ioLower tr hcold 8 7 9 (by decide) (by decide) (by decide) (by decide)

/-- Non-vacuous concrete operational `Trace` witness for a positive `1×1×1` GEMM
    (`M = 3`, `Q = 3`, cold start), achieving `coldAccess ⟨1,1,1⟩ (fun _ => 1) = 3 = Q`
    with exact equality! -/
def unitGemmArrive (t : Nat) (p : Plane) (i j : Nat) : Nat :=
  if i = 0 ∧ j = 0 then
    match t, p with
    | 0, .a => 1
    | 1, .b => 1
    | 2, .c => 1
    | _, _ => 0
  else 0

def unitGemmStock (t : Nat) (p : Plane) (i j : Nat) : Nat :=
  if i = 0 ∧ j = 0 then
    match p with
    | .a => if 1 ≤ t then 1 else 0
    | .b => if 2 ≤ t then 1 else 0
    | .c => if 3 ≤ t then 1 else 0
  else 0

def unitGemmTrace : Trace ⟨1, 1, 1⟩ (fun _ => 1) 3 3 where
  stock := unitGemmStock
  arrive := unitGemmArrive
  capacity := by
    intro t
    simp [mass, area, rows, cols, sumN, unitGemmStock]
    split <;> split <;> split <;> omega
  unitCost := by
    intro t
    match t with
    | 0 | 1 | 2 | _ + 3 => simp [mass, area, rows, cols, sumN, unitGemmArrive]
  step := by
    intro t p i j
    by_cases hij : i = 0 ∧ j = 0
    · rcases hij with ⟨rfl, rfl⟩
      cases p <;> match t with
      | 0 | 1 | 2 | _ + 3 => simp [unitGemmStock, unitGemmArrive]
    · simp [unitGemmStock, unitGemmArrive, hij]
  time := fun _ _ _ => 3
  doneBy := by intro _ _ _ _ _ _; exact Nat.le_refl 3
  live := by
    intro i hi j hj k hk
    simp only [] at hi hj hk
    have hi0 : i = 0 := by omega
    have hj0 : j = 0 := by omega
    have hk0 : k = 0 := by omega
    subst hi0; subst hj0; subst hk0
    simp [unitGemmStock]

theorem unitGemmWitnessTight :
    ColdStart unitGemmTrace ∧
    coldAccess ⟨1, 1, 1⟩ (fun _ => 1) = 3 ∧
    coldAccess ⟨1, 1, 1⟩ (fun _ => 1) ≤ 3 := by
  have hcold : ColdStart unitGemmTrace := by
    unfold ColdStart
    simp [unitGemmTrace, mass, area, rows, cols, sumN, unitGemmStock]
  exact ⟨hcold, by decide,
    cold_access_lower_bound unitGemmTrace hcold (by decide) (by decide) (by decide)⟩

-- A full box attains the discrete 3D Loomis-Whitney inequality with exact equality.
example :
    let d : Dims := ⟨2, 3, 5⟩
    let x : Pool := fun _ _ _ => 1
    let v : Volume := fun _ _ _ => 1
    work d v * work d v = area d x .a * area d x .b * area d x .c := by
  decide

-- Empty work and zero admitted bytes are legitimate boundary cases.
example : Trace ⟨0, 3, 5⟩ (fun _ => 1) 0 0 where
  stock := fun _ _ _ _ => 0
  arrive := fun _ _ _ _ => 0
  capacity := by intro _; decide
  unitCost := by intro _; decide
  step := by intros; exact Nat.le_refl _
  time := fun _ _ _ => 0
  doneBy := by intro i hi; simp at hi
  live := by intro i hi; simp at hi

#print axioms loomisWhitney
#print axioms projBoundM
#print axioms projBoundN
#print axioms projBoundK
#print axioms weightedSegment
#print axioms epochScore
#print axioms coldEpochScore
#print axioms ioLower
#print axioms cold_start_ioLower
#print axioms gemm_sharp_square_bound_warm
#print axioms gemm_sharp_square_bound_cold
#print axioms gemm_cold_zero_loss_square_bound
#print axioms gemm_parallel_cold_zero_deadzone
#print axioms cold_access_lower_bound
#print axioms materializedIO
#print axioms piecewise_rectangular_gemm_io_bound
#print axioms volume_strictly_dominates_cold_regime
#print axioms hbl_optimal_segment_lift_gemm
#print axioms hbl_optimal_segment_lift_sdpa
#print axioms fourByFourWarm
#print axioms fourByFourCold
#print axioms unitGemmWitnessTight

/-! ## 9. Wave-2: Unmaterialized Fused-Epilogue GEMM (Theorem 2.4) & RMW C-Spill Asymmetry -/

noncomputable section

private def indProp (p : Prop) : Nat :=
  @ite Nat p (Classical.propDecidable p) 1 0

private def sumL {α : Type} : List α → (α → Nat) → Nat
  | [], _ => 0
  | x :: xs, f => f x + sumL xs f

private abbrev finList (n : Nat) : List (Fin n) := List.ofFn (fun i : Fin n => i)
private abbrev sumF (n : Nat) (f : Fin n → Nat) : Nat := sumL (finList n) f

private def sumD {α β : Type} (xs : List α) (ys : List β) (f : α → β → Nat) : Nat :=
  sumL xs (fun i => sumL ys (f i))

private abbrev sumR (m n : Nat) (f : Fin m → Fin n → Nat) : Nat :=
  sumD (finList m) (finList n) f

private theorem sumL_mono {α : Type} (xs : List α) {f g : α → Nat}
    (h : ∀ x, f x ≤ g x) : sumL xs f ≤ sumL xs g := by
  induction xs with
  | nil => exact Nat.le_refl _
  | cons x xs ih => exact Nat.add_le_add (h x) ih

private theorem sumL_add {α : Type} (xs : List α) (f g : α → Nat) :
    sumL xs (fun x => f x + g x) = sumL xs f + sumL xs g := by
  induction xs with
  | nil => rfl
  | cons x xs ih => simp only [sumL, ih]; omega

private theorem sumL_scale {α : Type} (xs : List α) (c : Nat) (f : α → Nat) :
    sumL xs (fun x => c * f x) = c * sumL xs f := by
  induction xs with
  | nil => simp [sumL]
  | cons x xs ih => simp [sumL, ih, Nat.mul_add]

private theorem sumL_const {α : Type} (xs : List α) (c : Nat) :
    sumL xs (fun _ => c) = xs.length * c := by
  induction xs with
  | nil => simp [sumL]
  | cons x xs ih => simp [sumL, ih, Nat.succ_mul, Nat.add_comm]

private theorem sumF_const (n c : Nat) : sumF n (fun _ => c) = n * c := by
  simp [sumF, sumL_const, finList]

private theorem sumD_mono {α β : Type} (xs : List α) (ys : List β)
    {f g : α → β → Nat} (h : ∀ i j, f i j ≤ g i j) :
    sumD xs ys f ≤ sumD xs ys g :=
  sumL_mono _ (fun i => sumL_mono _ (h i))

private theorem sumD_add {α β : Type} (xs : List α) (ys : List β)
    (f g : α → β → Nat) :
    sumD xs ys (fun i j => f i j + g i j) = sumD xs ys f + sumD xs ys g := by
  simp only [sumD, sumL_add]

private theorem sumD_scale {α β : Type} (xs : List α) (ys : List β) (c : Nat)
    (f : α → β → Nat) :
    sumD xs ys (fun i j => c * f i j) = c * sumD xs ys f := by
  simp only [sumD, sumL_scale]

private theorem sumD_prod {α β : Type} (xs : List α) (ys : List β)
    (f : α → Nat) (g : β → Nat) :
    sumD xs ys (fun i j => f i * g j) = sumL xs f * sumL ys g := by
  simp only [sumD, sumL_scale]
  calc
    sumL xs (fun i => f i * sumL ys g) =
        sumL xs (fun i => sumL ys g * f i) := by
          apply congrArg (sumL xs)
          funext i
          exact Nat.mul_comm _ _
    _ = _ := by rw [sumL_scale, Nat.mul_comm]

private theorem sumL_swap {α β : Type} (xs : List α) (ys : List β)
    (f : α → β → Nat) :
    sumL xs (fun x => sumL ys (f x)) = sumL ys (fun y => sumL xs (fun x => f x y)) := by
  induction xs with
  | nil => simp [sumL, sumL_const]
  | cons x xs ih => simp only [sumL, sumL_add, ih]

private theorem sumD_swap {α β γ : Type} (xs : List α) (ys : List β)
    (zs : List γ) (f : α → β → γ → Nat) :
    sumL xs (fun x => sumD ys zs (f x)) =
      sumD ys zs (fun y z => sumL xs (fun x => f x y z)) := by
  unfold sumD
  rw [sumL_swap xs ys]
  apply congrArg (sumL ys)
  funext y
  exact sumL_swap xs zs (fun x z => f x y z)

private theorem sumL_map {α β : Type} (xs : List α) (f : α → β) (g : β → Nat) :
    sumL (xs.map f) g = sumL xs (fun x => g (f x)) := by
  induction xs with
  | nil => rfl
  | cons x xs ih => simp [sumL, ih]

private theorem sumL_append {α : Type} (xs ys : List α) (f : α → Nat) :
    sumL (xs ++ ys) f = sumL xs f + sumL ys f := by
  induction xs with
  | nil => simp [sumL]
  | cons x xs ih => simp [sumL, ih, Nat.add_assoc]

private theorem sumL_grid {α β : Type} (xs : List α) (ys : List β) (f : α × β → Nat) :
    sumL (xs.flatMap (fun i => ys.map (fun j => (i, j)))) f =
      sumD xs ys (fun i j => f (i, j)) := by
  induction xs with
  | nil => rfl
  | cons x xs ih =>
    simp [sumD, sumL, sumL_append, sumL_map] at ih ⊢
    exact ih

private theorem sumL_term {α : Type} {xs : List α} {x : α} (h : x ∈ xs) (f : α → Nat) :
    f x ≤ sumL xs f := by
  induction xs with
  | nil => simp at h
  | cons y ys ih =>
    rcases List.mem_cons.mp h with rfl | h'
    · simp [sumL]
    · have := ih h'
      simp only [sumL]
      omega

private theorem sumF_term {n : Nat} (i : Fin n) (f : Fin n → Nat) : f i ≤ sumF n f := by
  apply sumL_term
  simp [finList, List.mem_ofFn]

private theorem sumF_pos {n : Nat} {f : Fin n → Nat} (h : 0 < sumF n f) :
    ∃ i, 0 < f i := by
  classical
  by_cases he : ∃ i, 0 < f i
  · exact he
  · have hz : f = fun _ => 0 := by
      funext i
      by_cases hp : 0 < f i
      · exact False.elim (he ⟨i, hp⟩)
      · omega
    simp [hz, sumF_const] at h

private theorem sumF_succ {n : Nat} (f : Fin (n + 1) → Nat) :
    sumF (n + 1) f = f 0 + sumF n (fun i => f i.succ) := by
  unfold sumF finList
  rw [List.ofFn_succ]
  simp only [sumL]
  congr 1
  have hm := sumL_map (List.ofFn (fun i : Fin n => i)) Fin.succ f
  simpa [List.map_ofFn, Function.comp_def] using hm

private theorem two_mul_le_sq_sum (x y : Nat) : 2 * x * y ≤ x * x + y * y := by
  have aux (a b : Nat) : 2 * a * (a + b) ≤ a * a + (a + b) * (a + b) := by
    have eqn : a * a + (a + b) * (a + b) = 2 * a * (a + b) + b * b := by grind
    omega
  rcases Nat.le_total x y with h | h
  · obtain ⟨b, rfl⟩ := Nat.exists_eq_add_of_le h
    exact aux x b
  · obtain ⟨b, rfl⟩ := Nat.exists_eq_add_of_le h
    have := aux y b
    simpa [Nat.mul_comm, Nat.mul_left_comm, Nat.mul_assoc, Nat.add_comm] using this

private theorem list_cs {α : Type} (xs : List α) (f g : α → Nat) :
    sumL xs (fun i => f i * g i) ^ 2 ≤
      sumL xs (fun i => f i * f i) * sumL xs (fun i => g i * g i) := by
  have h := sumD_mono xs xs (f := fun i j => 2 * ((f i * g i) * (f j * g j)))
    (g := fun i j => (f i * f i) * (g j * g j) + (g i * g i) * (f j * f j))
    (fun i j => by
      simpa only [Nat.mul_assoc, Nat.mul_comm, Nat.mul_left_comm] using
        two_mul_le_sq_sum (f i * g j) (g i * f j))
  rw [sumD_scale, sumD_prod, sumD_add, sumD_prod, sumD_prod] at h
  have hc := Nat.mul_comm (sumL xs (fun i => g i * g i)) (sumL xs (fun i => f i * f i))
  simp only [Nat.pow_succ, Nat.pow_zero, Nat.one_mul]
  omega

private theorem grid_cs {α β : Type} (xs : List α) (ys : List β)
    (f g : α → β → Nat) :
    sumD xs ys (fun i j => f i j * g i j) ^ 2 ≤
      sumD xs ys (fun i j => f i j * f i j) *
      sumD xs ys (fun i j => g i j * g i j) := by
  have h := list_cs (xs.flatMap (fun i => ys.map (fun j => (i, j))))
    (fun p => f p.1 p.2) (fun p => g p.1 p.2)
  simpa only [sumL_grid] using h

private theorem amgm3_pow (x y z : Nat) : 27 * (x * y * z) ≤ (x + y + z) ^ 3 := by
  have sorted (a b c : Nat) (ab : a ≤ b) (bc : b ≤ c) :
      27 * (a * b * c) ≤ (a + b + c) ^ 3 := by
    obtain ⟨s, rfl⟩ := Nat.exists_eq_add_of_le ab
    obtain ⟨t, rfl⟩ := Nat.exists_eq_add_of_le bc
    have he :
        (a + (a + s) + (a + s + t)) ^ 3 =
          27 * (a * (a + s) * (a + s + t)) +
          (9 * a * (s * s + s * t + t * t) + (2 * s + t) ^ 3) := by grind
    omega
  have ord :
      (x ≤ y ∧ y ≤ z) ∨ (x ≤ z ∧ z ≤ y) ∨
      (y ≤ x ∧ x ≤ z) ∨ (y ≤ z ∧ z ≤ x) ∨
      (z ≤ x ∧ x ≤ y) ∨ (z ≤ y ∧ y ≤ x) := by omega
  rcases ord with h | h | h | h | h | h
  all_goals
    first
    | exact sorted _ _ _ h.1 h.2
    | simpa only [Nat.mul_comm, Nat.mul_left_comm, Nat.mul_assoc,
        Nat.add_comm, Nat.add_left_comm, Nat.add_assoc] using (sorted _ _ _ h.1 h.2)

private theorem pow_mono_le (x y n : Nat) (h : x ≤ y) : x ^ n ≤ y ^ n := by
  induction n with
  | zero => simp
  | succ n ih =>
    simp only [Nat.pow_succ]
    exact Nat.mul_le_mul ih h

private theorem num_cubic {a b c A B C f t L₀ : Nat}
    (hw : f ^ 2 ≤ A * B * (t * C)) (hb : a * A + b * B + c * C ≤ L₀) :
    27 * (a * b * c) * f ^ 2 ≤ t * L₀ ^ 3 := by
  calc
    _ ≤ 27 * (a * b * c) * (A * B * (t * C)) := Nat.mul_le_mul_left _ hw
    _ = t * (27 * ((a * A) * (b * B) * (c * C))) := by ac_rfl
    _ ≤ t * (a * A + b * B + c * C) ^ 3 := Nat.mul_le_mul_left _ (amgm3_pow _ _ _)
    _ ≤ _ := Nat.mul_le_mul_left _ (pow_mono_le _ _ _ hb)

/-- Pure-`Nat` quadratic Minkowski aggregation:
    if `X * (x e)^2 ≤ Y * (y e)^2` for every epoch `e`, then
    `X * (∑ x e)^2 ≤ Y * (∑ y e)^2` (zero square roots, zero division!). -/
private theorem sumF_sq_aggregate {E : Nat} (X Y : Nat) (x y : Fin E → Nat)
    (h : ∀ e, X * (x e * x e) ≤ Y * (y e * y e)) :
    X * (sumF E x * sumF E x) ≤ Y * (sumF E y * sumF E y) := by
  have hPair (i j : Fin E) : X * (x i * x j) ≤ Y * (y i * y j) := by
    apply unsquare
    have hLHS : (X * (x i * x j)) * (X * (x i * x j)) =
        (X * (x i * x i)) * (X * (x j * x j)) := by ac_rfl
    have hRHS : (Y * (y i * y j)) * (Y * (y i * y j)) =
        (Y * (y i * y i)) * (Y * (y j * y j)) := by ac_rfl
    rw [hLHS, hRHS]
    exact Nat.mul_le_mul (h i) (h j)
  have hSum := sumD_mono (finList E) (finList E) hPair
  rw [sumD_scale, sumD_scale, sumD_prod, sumD_prod] at hSum
  exact hSum

/-- Epoch-boundary fast-memory inventory for a GEMM of shape `d`. -/
structure UnmatStock (d : Dims) where
  A : Fin d.m → Fin d.k → Nat
  B : Fin d.n → Fin d.k → Nat
  C : Fin d.m → Fin d.n → Nat

def unmatBytes {d : Dims} (a b c : Nat) (s : UnmatStock d) : Nat :=
  a * sumR d.m d.k s.A + b * sumR d.n d.k s.B + c * sumR d.m d.n s.C

/-- Operational epoch-boundary GEMM trace supporting BOTH unmaterialized fused epilogues
    (`output_materialized = false`, zero required final stores of `C`) AND explicit C-spill
    read-modify-write (`arrive.C` reads + `storeC` writes). -/
structure UnmatTrace (d : Dims) (E : Nat) where
  stock : Nat → UnmatStock d
  arrive : Fin E → UnmatStock d
  storeC : Fin E → Fin d.m → Fin d.n → Nat
  hit : Fin E → Fin d.m → Fin d.n → Fin d.k → Prop
  exactlyOnce : ∀ i j l, sumF E (fun e => indProp (hit e i j l)) = 1
  useA : ∀ e i j l, hit e i j l →
    0 < (stock e.val).A i l + (arrive e).A i l
  useB : ∀ e i j l, hit e i j l →
    0 < (stock e.val).B j l + (arrive e).B j l
  originA : ∀ (e : Fin E) i l, 0 < (stock e.val).A i l →
    0 < (stock 0).A i l ∨
      ∃ p : Fin E, p.val < e.val ∧ 0 < (arrive p).A i l
  originB : ∀ (e : Fin E) j l, 0 < (stock e.val).B j l →
    0 < (stock 0).B j l ∨
      ∃ p : Fin E, p.val < e.val ∧ 0 < (arrive p).B j l
  carryIn : ∀ e p i j l u, hit e i j l → hit p i j u → p.val < e.val →
    0 < (stock e.val).C i j + (arrive e).C i j
  carryOut : ∀ e p i j l u, hit e i j l → hit p i j u → e.val < p.val →
    0 < (stock (e.val + 1)).C i j + storeC e i j

def unmatCost {d : Dims} {E : Nat} (x : UnmatTrace d E) (a b c : Nat) (e : Fin E) : Nat :=
  unmatBytes a b c (x.arrive e) + c * sumR d.m d.n (x.storeC e)

def UnmatCap {d : Dims} {E : Nat} (x : UnmatTrace d E) (a b c M : Nat) : Prop :=
  ∀ s, unmatBytes a b c (x.stock s) ≤ M

def UnmatCold {d : Dims} {E : Nat} (x : UnmatTrace d E) : Prop :=
  (∀ i l, (x.stock 0).A i l = 0) ∧
  (∀ j l, (x.stock 0).B j l = 0) ∧
  (∀ i j, (x.stock 0).C i j = 0)

private def hcount {d : Dims} {E : Nat} (x : UnmatTrace d E) (e : Fin E) (i : Fin d.m) (j : Fin d.n) : Nat :=
  sumF d.k (fun l => indProp (x.hit e i j l))

private def wholeCell {d : Dims} {E : Nat} (x : UnmatTrace d E) (e : Fin E) (i : Fin d.m) (j : Fin d.n) : Prop :=
  ∀ l, x.hit e i j l

private def rowVis {d : Dims} {E : Nat} (x : UnmatTrace d E) (e : Fin E) (i : Fin d.m) : Nat :=
  sumF d.k (fun l => (x.stock e.val).A i l + (x.arrive e).A i l)

private def colVis {d : Dims} {E : Nat} (x : UnmatTrace d E) (e : Fin E) (j : Fin d.n) : Nat :=
  sumF d.k (fun l => (x.stock e.val).B j l + (x.arrive e).B j l)

private def wWork {d : Dims} {E : Nat} (x : UnmatTrace d E) (e : Fin E)
    (g : Fin d.m → Fin d.n → Nat) : Nat :=
  sumR d.m d.n (fun i j => g i j * hcount x e i j)

private def partMask {d : Dims} {E : Nat} (x : UnmatTrace d E) (e : Fin E) (i : Fin d.m) (j : Fin d.n) : Nat :=
  indProp (0 < hcount x e i j ∧ ¬ wholeCell x e i j)

/-- Partial-output work in epoch `e` (outputs split across >= 2 epochs). -/
def Fpart {d : Dims} {E : Nat} (x : UnmatTrace d E) (e : Fin E) : Nat :=
  wWork x e (partMask x e)

/-- Complete-output work in epoch `e` (all `k` reductions of `(i, j)` finish inside epoch `e`,
    so a fused epilogue can consume `(i, j)` in registers with ZERO `C` slow-memory I/O). -/
def Fcomp {d : Dims} {E : Nat} (x : UnmatTrace d E) (e : Fin E) : Nat :=
  wWork x e (fun i j => indProp (wholeCell x e i j))

private theorem hcount_le_vis {d : Dims} {E : Nat} (x : UnmatTrace d E) (e : Fin E) (i j) :
    hcount x e i j ≤ rowVis x e i ∧ hcount x e i j ≤ colVis x e j := by
  constructor
  · apply sumL_mono
    intro l
    by_cases hh : x.hit e i j l
    · have h := x.useA e i j l hh; simp [indProp, hh]; omega
    · simp [indProp, hh]
  · apply sumL_mono
    intro l
    by_cases hh : x.hit e i j l
    · have h := x.useB e i j l hh; simp [indProp, hh]; omega
    · simp [indProp, hh]

private theorem sumF_rowVis {d : Dims} {E : Nat} (x : UnmatTrace d E) (e : Fin E) :
    sumF d.m (rowVis x e) = sumR d.m d.k (x.stock e.val).A + sumR d.m d.k (x.arrive e).A := by
  change sumL (finList d.m) (fun i => sumL (finList d.k) (fun l => (x.stock e.val).A i l + (x.arrive e).A i l)) = _
  simp only [sumL_add, sumD]

private theorem sumF_colVis {d : Dims} {E : Nat} (x : UnmatTrace d E) (e : Fin E) :
    sumF d.n (colVis x e) = sumR d.n d.k (x.stock e.val).B + sumR d.n d.k (x.arrive e).B := by
  change sumL (finList d.n) (fun j => sumL (finList d.k) (fun l => (x.stock e.val).B j l + (x.arrive e).B j l)) = _
  simp only [sumL_add, sumD]

private theorem unmat_all_work {d : Dims} {E : Nat} (x : UnmatTrace d E) :
    sumF E (fun e => sumR d.m d.n (hcount x e)) = d.m * d.n * d.k := by
  dsimp only [sumF, sumR]
  rw [sumD_swap]
  have key (i : Fin d.m) (j : Fin d.n) :
      sumL (finList E) (fun e => hcount x e i j) = d.k := by
    unfold hcount sumF
    rw [sumL_swap]
    have hx : ∀ l, sumL (finList E) (fun e => indProp (x.hit e i j l)) = 1 := x.exactlyOnce i j
    simp only [hx, sumL_const, finList, List.length_ofFn, Nat.mul_one]
  simp only [key, sumD, sumL_const, finList, List.length_ofFn]
  ac_rfl

private theorem weighted_lw {d : Dims} {E : Nat} (x : UnmatTrace d E) (e : Fin E)
    (g : Fin d.m → Fin d.n → Nat) :
    (wWork x e g) ^ 2 ≤
      sumF d.m (rowVis x e) * sumF d.n (colVis x e) *
        sumR d.m d.n (fun i j => g i j * g i j) := by
  have hh := sumD_mono (finList d.m) (finList d.n)
    (fun i j => Nat.mul_le_mul (hcount_le_vis x e i j).1 (hcount_le_vis x e i j).2)
  rw [sumD_prod] at hh
  calc
    _ ≤ _ := grid_cs (finList d.m) (finList d.n) g (hcount x e)
    _ ≤ _ := Nat.mul_le_mul_left _ hh
    _ = _ := Nat.mul_comm _ _

private theorem unmat_budget {d : Dims} {E : Nat} (x : UnmatTrace d E) (e : Fin E) (a b c : Nat)
    (g extra : Fin d.m → Fin d.n → Nat)
    (hg : ∀ i j, g i j ≤
      (x.stock e.val).C i j + (x.arrive e).C i j + x.storeC e i j + extra i j) :
    a * sumF d.m (rowVis x e) + b * sumF d.n (colVis x e) + c * sumR d.m d.n g ≤
      unmatBytes a b c (x.stock e.val) + unmatCost x a b c e + c * sumR d.m d.n extra := by
  have hc := Nat.mul_le_mul_left c (sumD_mono (finList d.m) (finList d.n) hg)
  simp only [sumD_add, Nat.mul_add] at hc
  rw [sumF_rowVis, sumF_colVis]
  unfold unmatCost
  unfold unmatBytes
  dsimp only [sumR] at *
  rw [Nat.mul_add, Nat.mul_add]
  omega

private theorem hit_exists {d : Dims} {E : Nat} (x : UnmatTrace d E) (i j l) :
    ∃ e, x.hit e i j l := by
  have hp : 0 < sumF E (fun e => indProp (x.hit e i j l)) := by
    rw [x.exactlyOnce]; decide
  obtain ⟨e, he⟩ := sumF_pos hp
  exact ⟨e, by
    by_cases h : x.hit e i j l
    · exact h
    · simp [indProp, h] at he⟩

private theorem partial_credit {d : Dims} {E : Nat} (x : UnmatTrace d E) (e : Fin E) (i j) :
    partMask x e i j ≤ (x.stock e.val).C i j + (x.arrive e).C i j +
      x.storeC e i j + (x.stock (e.val + 1)).C i j := by
  classical
  by_cases h : 0 < hcount x e i j ∧ ¬ wholeCell x e i j
  · obtain ⟨l, hl⟩ := sumF_pos h.1
    have el : x.hit e i j l := by
      by_cases v : x.hit e i j l
      · exact v
      · simp [indProp, v] at hl
    have hn : ∃ u, ¬ x.hit e i j u := by
      by_cases v : ∃ u, ¬ x.hit e i j u
      · exact v
      · exact False.elim (h.2 (fun u => Classical.byContradiction (fun hu => v ⟨u, hu⟩)))
    obtain ⟨u, hu⟩ := hn
    obtain ⟨p, hp⟩ := hit_exists x i j u
    have ne : p.val ≠ e.val := fun eq => hu ((Fin.ext eq) ▸ hp)
    have hpm : partMask x e i j = 1 := by unfold partMask indProp; simp [h]
    rw [hpm]
    rcases Nat.lt_or_ge p.val e.val with lt | ge
    · have := x.carryIn e p i j l u el hp lt
      omega
    · have := x.carryOut e p i j l u el hp (by omega)
      omega
  · simp [partMask, indProp, h]

/-- **Proofline Theorem 2.4 (Part 1 — Partial Outputs)**:
    Outputs split across epochs require an entry/exit/I/O C-accumulator witness, satisfying
    `27 * bA * bB * bC * Fpart^2 ≤ (2*M + S)^3`. -/
theorem unmat_partial_segment {d : Dims} {E : Nat} (x : UnmatTrace d E) (e : Fin E)
    {a b c M S : Nat} (hc : UnmatCap x a b c M) (hq : unmatCost x a b c e ≤ S) :
    27 * (a * b * c) * (Fpart x e) ^ 2 ≤ (2 * M + S) ^ 3 := by
  have hh := weighted_lw x e (partMask x e)
  have hi (i j) : partMask x e i j * partMask x e i j = partMask x e i j := by
    unfold partMask indProp
    split <;> decide
  simp only [hi] at hh
  have hb := unmat_budget x e a b c (partMask x e) (x.stock (e.val + 1)).C
    (partial_credit x e)
  have hs := hc e.val
  have ht := hc (e.val + 1)
  have hx : c * sumR d.m d.n (x.stock (e.val + 1)).C ≤ M := by
    unfold unmatBytes at ht
    omega
  have h := num_cubic (t := 1) (by simpa using hh)
    (show a * sumF d.m (rowVis x e) + b * sumF d.n (colVis x e) +
      c * sumR d.m d.n (partMask x e) ≤ 2 * M + S by omega)
  simpa [Fpart] using h

/-- **Proofline Theorem 2.4 (Part 2 — Complete Fused-Epilogue Outputs)**:
    Outputs whose full `k`-reduction finishes within epoch `e` need zero slow-memory `C`
    representation, yet satisfy `4 * bA * bB * k * Fcomp ≤ (M + S)^2` via 2D A/B pairing. -/
theorem unmat_complete_segment {d : Dims} {E : Nat} (x : UnmatTrace d E) (e : Fin E)
    {a b c M S : Nat} (hc : UnmatCap x a b c M) (hq : unmatCost x a b c e ≤ S) :
    4 * a * b * d.k * Fcomp x e ≤ (M + S) ^ 2 := by
  have hcell (i j) :
      d.k * (indProp (wholeCell x e i j) * hcount x e i j) ≤ rowVis x e i * colVis x e j := by
    by_cases hw : wholeCell x e i j
    · have hk : hcount x e i j = d.k := by
        simp [hcount, indProp, show ∀ l, x.hit e i j l from hw, sumF_const]
      have h := Nat.mul_le_mul (hcount_le_vis x e i j).1 (hcount_le_vis x e i j).2
      simpa [indProp, hw, hk] using h
    · simp [indProp, hw]
  have h := sumD_mono (finList d.m) (finList d.n) hcell
  rw [sumD_scale, sumD_prod] at h
  have ab : a * sumF d.m (rowVis x e) + b * sumF d.n (colVis x e) ≤ M + S := by
    have hs := hc e.val
    rw [sumF_rowVis, sumF_colVis]
    unfold unmatCost at hq
    unfold unmatBytes at hs hq
    rw [Nat.mul_add, Nat.mul_add]
    omega
  let A := sumF d.m (rowVis x e)
  let B := sumF d.n (colVis x e)
  have mid := two_mul_le_sq_sum (a * A) (b * B)
  calc
    _ = (4 * a * b) * (d.k * Fcomp x e) := by ac_rfl
    _ ≤ (4 * a * b) * (A * B) := Nat.mul_le_mul_left _ h
    _ ≤ (a * A + b * B) ^ 2 := by
      have eqn : (a * A + b * B) ^ 2 =
          (a * A) * (a * A) + (b * B) * (b * B) + 2 * (a * A) * (b * B) := by grind
      have eqm : (4 * a * b) * (A * B) = 2 * (2 * (a * A) * (b * B)) := by grind
      omega
    _ ≤ _ := pow_mono_le _ _ _ ab

private theorem split_unmat_work {d : Dims} {E : Nat} (x : UnmatTrace d E) (e : Fin E) :
    Fpart x e + Fcomp x e = sumR d.m d.n (hcount x e) := by
  unfold Fpart Fcomp wWork
  rw [← sumD_add]
  apply congrArg (sumR d.m d.n)
  funext i j
  by_cases hw : wholeCell x e i j <;> by_cases hp : 0 < hcount x e i j
  all_goals simp [partMask, indProp, hw, hp] <;> omega

/-- **Proofline Theorem 2.4 (Multi-Epoch Unmaterialized GEMM I/O Lower Bound)**:
    If every `S`-byte epoch performs at most `P + C` work (`Fpart ≤ P`, `Fcomp ≤ C`),
    then `z * (P + C) < m * n * k → z * S ≤ Q`. -/
theorem unmat_gemm_io_lower {d : Dims} {n : Nat} (x : UnmatTrace d (n + 1))
    {a b c M S P C Q z : Nat}
    (hc : UnmatCap x a b c M) (small : unmatCost x a b c 0 ≤ S)
    (full : ∀ i : Fin n, unmatCost x a b c i.succ = S)
    (paid : sumF (n + 1) (unmatCost x a b c) ≤ Q)
    (pcap : ∀ f : Nat, 27 * (a * b * c) * f ^ 2 ≤ (2 * M + S) ^ 3 → f ≤ P)
    (ccap : ∀ f : Nat, 4 * a * b * d.k * f ≤ (M + S) ^ 2 → f ≤ C)
    (hz : z * (P + C) < d.m * d.n * d.k) : z * S ≤ Q := by
  have lim (e : Fin (n + 1)) : unmatCost x a b c e ≤ S := by
    refine Fin.cases small (fun i => ?_) e
    rw [full]
    exact Nat.le_refl _
  have h := sumL_mono (finList (n + 1)) (g := fun _ => P + C) (fun e =>
    show sumR d.m d.n (hcount x e) ≤ P + C by
      rw [← split_unmat_work]
      exact Nat.add_le_add (pcap _ (unmat_partial_segment x e hc (lim e)))
        (ccap _ (unmat_complete_segment x e hc (lim e))))
  change sumF (n + 1) (fun e => sumR d.m d.n (hcount x e)) ≤
    sumF (n + 1) (fun _ => P + C) at h
  rw [unmat_all_work, sumF_const] at h
  have hzn : z ≤ n := by
    cases Nat.lt_or_ge n z with
    | inl hlt =>
      have := Nat.mul_le_mul_right (P + C) (show n + 1 ≤ z by omega)
      omega
    | inr hle => exact hle
  rw [sumF_succ] at paid
  simp only [full, sumF_const] at paid
  have := Nat.mul_le_mul_right S hzn
  omega

private theorem origin_paid {n : Nat} (s : Nat → Nat) (r : Fin n → Nat)
    (e : Fin n) (zero : s 0 = 0) (used : 0 < s e.val + r e)
    (origin : 0 < s e.val → 0 < s 0 ∨ ∃ p : Fin n, p.val < e.val ∧ 0 < r p) :
    1 ≤ sumF n r := by
  by_cases hr : 0 < r e
  · have := sumF_term e r
    omega
  · rcases origin (by omega) with bad | ⟨p, _, hp⟩
    · omega
    · have := sumF_term p r
      omega

def unmatInputIO {d : Dims} {E : Nat} (x : UnmatTrace d E) (a b : Nat) : Nat :=
  a * sumF E (fun e => sumR d.m d.k (x.arrive e).A) +
  b * sumF E (fun e => sumR d.n d.k (x.arrive e).B)

private theorem unmat_cold_inputs {d : Dims} {E : Nat} (x : UnmatTrace d E) {a b : Nat}
    (hz : UnmatCold x) (hm : 0 < d.m) (hn : 0 < d.n) :
    a * d.m * d.k + b * d.n * d.k ≤ unmatInputIO x a b := by
  have ha (i l) : 1 ≤ sumF E (fun e => (x.arrive e).A i l) := by
    obtain ⟨e, he⟩ := hit_exists x i (⟨0, hn⟩ : Fin d.n) l
    exact origin_paid (fun s => (x.stock s).A i l) _ e (hz.1 i l)
      (x.useA e _ _ _ he) (x.originA e i l)
  have hb (j l) : 1 ≤ sumF E (fun e => (x.arrive e).B j l) := by
    obtain ⟨e, he⟩ := hit_exists x (⟨0, hm⟩ : Fin d.m) j l
    exact origin_paid (fun s => (x.stock s).B j l) _ e (hz.2.1 j l)
      (x.useB e _ _ _ he) (x.originB e j l)
  have h := Nat.add_le_add (Nat.mul_le_mul_left a (sumD_mono (finList d.m) (finList d.k) ha))
    (Nat.mul_le_mul_left b (sumD_mono (finList d.n) (finList d.k) hb))
  unfold unmatInputIO
  dsimp only [sumF, sumR] at h ⊢
  rw [sumD_swap, sumD_swap]
  simpa only [sumD, sumL_const, finList, List.length_ofFn, Nat.mul_one, Nat.mul_assoc] using h

private theorem unmat_io_split {d : Dims} {E : Nat} (x : UnmatTrace d E) (a b c : Nat) :
    sumF E (unmatCost x a b c) = unmatInputIO x a b +
      c * sumR d.m d.n (fun i j => sumF E (fun e => (x.arrive e).C i j + x.storeC e i j)) := by
  unfold unmatCost unmatInputIO unmatBytes
  dsimp only [sumF, sumR]
  rw [sumL_add, sumL_add, sumL_add, sumL_scale, sumL_scale, sumL_scale, sumL_scale]
  rw [← sumD_swap (finList E) (finList d.m) (finList d.n)]
  simp only [sumD_add, sumL_add, Nat.mul_add]
  ac_rfl

/-- **Unmaterialized Cold Input-Only Floor** (closes Wave-1 Scope Note 1):
    When `output_materialized = false`, cold-start I/O is bounded below by `bA*m*k + bB*n*k`
    (with ZERO compulsory `bC*m*n` store term; requires `m > 0 ∧ n > 0`). -/
theorem unmat_cold_input_floor {d : Dims} {E : Nat} (x : UnmatTrace d E) {a b c Q : Nat}
    (hz : UnmatCold x) (hm : 0 < d.m) (hn : 0 < d.n)
    (paid : sumF E (unmatCost x a b c) ≤ Q) :
    a * d.m * d.k + b * d.n * d.k ≤ Q := by
  have := unmat_cold_inputs (a := a) (b := b) x hz hm hn
  rw [unmat_io_split] at paid
  omega

/-! ### Part 9b. Additive RMW C-Spill Lower Bound (Exact `2 * b_C` per Paired Partial Spill) -/

inductive CEvt where
  | save (version : Nat)
  | load (version : Nat)
  | final
  | other
  deriving DecidableEq

private def cWord : List Nat → Bool → List CEvt
  | [], false => []
  | [], true => [.final]
  | v :: vs, f => .save v :: .load v :: cWord vs f

private def cTransferred : CEvt → Nat
  | .other => 0
  | _ => 1

private def cFinCharge : Bool → Nat
  | false => 0
  | true => 1

private theorem cWord_cost (vs : List Nat) (f : Bool) :
    sumL (cWord vs f) cTransferred = cFinCharge f + 2 * vs.length := by
  induction vs with
  | nil => cases f <;> rfl
  | cons v vs ih => simp only [cWord, sumL, cTransferred, List.length_cons, ih]; omega

private theorem sublist_sumL_le {α : Type} {xs ys : List α} (h : xs.Sublist ys) (f : α → Nat) :
    sumL xs f ≤ sumL ys f := by
  induction h with
  | slnil => exact Nat.le_refl _
  | cons _ _ ih => simp only [sumL]; omega
  | cons_cons _ _ ih => exact Nat.add_le_add_left ih _

/-- Chronological per-address physical C-event log proving that every distinct spilled
    partial version pays TWO distinct C transfers (`save v` + `load v`), disjoint from
    any final materialized output store (`final`). -/
structure SpillEvidence {d : Dims} {E : Nat} (x : UnmatTrace d E) where
  versions : Fin d.m → Fin d.n → List Nat
  finalW : Fin d.m → Fin d.n → Bool
  events : Fin d.m → Fin d.n → List CEvt
  incomplete : ∀ i j v, v ∈ versions i j → 0 < v ∧ v < d.k
  selected : ∀ i j, (cWord (versions i j) (finalW i j)).Sublist (events i j)
  physical : ∀ i j, sumL (events i j) cTransferred ≤
    sumF E (fun e => (x.arrive e).C i j + x.storeC e i j)

def finalStoreCount {d : Dims} {E : Nat} {x : UnmatTrace d E} (ev : SpillEvidence x) : Nat :=
  sumR d.m d.n (fun i j => cFinCharge (ev.finalW i j))

def partialSpillCount {d : Dims} {E : Nat} {x : UnmatTrace d E} (ev : SpillEvidence x) : Nat :=
  sumR d.m d.n (fun i j => (ev.versions i j).length)

/-- **Exact Additive RMW C-Spill I/O Lower Bound (`2 * b_C` per Paired Partial Spill)**:
    Every paired partial spill costs `2 * b_C` (write partial + reload partial) on top of
    cold inputs `bA*m*k + bB*n*k` and final stores `bC * finalStoreCount`. -/
theorem rmw_additive_io_lower {d : Dims} {E : Nat} (x : UnmatTrace d E)
    (ev : SpillEvidence x) {a b c Q : Nat}
    (hz : UnmatCold x) (hm : 0 < d.m) (hn : 0 < d.n)
    (paid : sumF E (unmatCost x a b c) ≤ Q) :
    a * d.m * d.k + b * d.n * d.k +
      c * finalStoreCount ev + 2 * c * partialSpillCount ev ≤ Q := by
  have hIn := unmat_cold_inputs (a := a) (b := b) x hz hm hn
  have hCell (i : Fin d.m) (j : Fin d.n) :
      cFinCharge (ev.finalW i j) + 2 * (ev.versions i j).length ≤
        sumF E (fun e => (x.arrive e).C i j + x.storeC e i j) := by
    rw [← cWord_cost]
    exact Nat.le_trans (sublist_sumL_le (ev.selected i j) cTransferred) (ev.physical i j)
  have hC := sumD_mono (finList d.m) (finList d.n) hCell
  rw [sumD_add, sumD_scale] at hC
  have hCm := Nat.mul_le_mul_left c hC
  rw [unmat_io_split] at paid
  unfold finalStoreCount partialSpillCount
  dsimp only [sumR] at paid hCm ⊢
  have hAssoc : c * (2 * sumD (finList d.m) (finList d.n) (fun i j => (ev.versions i j).length)) =
      2 * c * sumD (finList d.m) (finList d.n) (fun i j => (ev.versions i j).length) := by ac_rfl
  rw [Nat.mul_add, hAssoc] at hCm
  omega

/-! ### Part 9c. Sharp Per-Epoch RMW Cubic & Hybrid `W_once + W_rmw` Bound (`2*sqrt(2)/sqrt(M)`) -/

/-- Per-epoch RMW classification predicate: in epoch `e`, output `(i, j)` incurs
    both an actual slow-memory read AND an actual slow-memory store (`2 * b_C`). -/
def isRmwCell {d : Dims} {E : Nat} (x : UnmatTrace d E) (e : Fin E) (i : Fin d.m) (j : Fin d.n) : Prop :=
  0 < hcount x e i j ∧ 1 ≤ (x.arrive e).C i j ∧ 1 ≤ x.storeC e i j

/-- Per-epoch single-C classification predicate: output `(i, j)` is touched in epoch `e`,
    not double-charged as RMW, and backed by at least 1 unit of entry stock or slow-memory C I/O. -/
def isOnceCell {d : Dims} {E : Nat} (x : UnmatTrace d E) (e : Fin E) (i : Fin d.m) (j : Fin d.n) : Prop :=
  0 < hcount x e i j ∧ ¬ isRmwCell x e i j ∧
    1 ≤ (x.stock e.val).C i j + (x.arrive e).C i j + x.storeC e i j

def WonceEpoch {d : Dims} {E : Nat} (x : UnmatTrace d E) (e : Fin E) : Nat :=
  wWork x e (fun i j => indProp (isOnceCell x e i j))

def WrmwEpoch {d : Dims} {E : Nat} (x : UnmatTrace d E) (e : Fin E) : Nat :=
  wWork x e (fun i j => indProp (isRmwCell x e i j))

def WonceTotal {d : Dims} {E : Nat} (x : UnmatTrace d E) : Nat :=
  sumF E (WonceEpoch x)

def WrmwTotal {d : Dims} {E : Nat} (x : UnmatTrace d E) : Nat :=
  sumF E (WrmwEpoch x)

private theorem rmw_hybrid_segment_core {d : Dims} {E : Nat} (x : UnmatTrace d E) (e : Fin E)
    {a b c L u v t : Nat}
    (hu : u ^ 2 ≤ t) (hv : v ^ 2 ≤ 2 * t)
    (hBud : unmatBytes a b c (x.stock e.val) + unmatCost x a b c e ≤ L) :
    27 * (a * b * c) * (u * WonceEpoch x e + v * WrmwEpoch x e) ^ 2 ≤ t * L ^ 3 := by
  let g : Fin d.m → Fin d.n → Nat :=
    fun i j => u * indProp (isOnceCell x e i j) + v * indProp (isRmwCell x e i j)
  let cUse : Fin d.m → Fin d.n → Nat :=
    fun i j => indProp (isOnceCell x e i j) + 2 * indProp (isRmwCell x e i j)
  have hComb : wWork x e g = u * WonceEpoch x e + v * WrmwEpoch x e := by
    unfold WonceEpoch WrmwEpoch wWork g
    rw [← sumD_scale, ← sumD_scale, ← sumD_add]
    apply congrArg (sumR d.m d.n)
    funext i j
    grind
  have hSqLe (i : Fin d.m) (j : Fin d.n) : g i j * g i j ≤ t * cUse i j := by
    unfold g cUse
    by_cases hr : isRmwCell x e i j
    · have hno : ¬ isOnceCell x e i j := fun h => h.2.1 hr
      simp only [indProp, hr, hno, ↓reduceIte, Nat.mul_zero, Nat.zero_add, Nat.mul_one]
      have hsq : v * v = v ^ 2 := by simp [Nat.pow_succ]
      rw [hsq]
      exact Nat.le_trans hv (Nat.le_of_eq (Nat.mul_comm 2 t))
    · by_cases ho : isOnceCell x e i j
      · simp only [indProp, hr, ho, ↓reduceIte, Nat.mul_zero, Nat.add_zero, Nat.mul_one]
        have hsq : u * u = u ^ 2 := by simp [Nat.pow_succ]
        rw [hsq]
        exact hu
      · simp [indProp, hr, ho]
  have hCLe (i : Fin d.m) (j : Fin d.n) :
      cUse i j ≤ (x.stock e.val).C i j + (x.arrive e).C i j + x.storeC e i j + 0 := by
    unfold cUse
    by_cases hr : isRmwCell x e i j
    · have hno : ¬ isOnceCell x e i j := fun h => h.2.1 hr
      simp only [indProp, hr, hno, ↓reduceIte]
      have h1 := hr.2.1
      have h2 := hr.2.2
      omega
    · by_cases ho : isOnceCell x e i j
      · simp only [indProp, hr, ho, ↓reduceIte]
        have h1 := ho.2.2
        omega
      · simp [indProp, hr, ho]
  have hLW := weighted_lw x e g
  have hGsum : sumR d.m d.n (fun i j => g i j * g i j) ≤ t * sumR d.m d.n cUse := by
    rw [← sumD_scale]
    exact sumD_mono (finList d.m) (finList d.n) hSqLe
  have hLW' : (u * WonceEpoch x e + v * WrmwEpoch x e) ^ 2 ≤
      sumF d.m (rowVis x e) * sumF d.n (colVis x e) * (t * sumR d.m d.n cUse) := by
    rw [← hComb]
    exact Nat.le_trans hLW (Nat.mul_le_mul_left _ hGsum)
  have hB := unmat_budget x e a b c cUse (fun _ _ => 0) hCLe
  have hZero : sumR d.m d.n (fun _ _ => 0) = 0 := by
    simp [sumD, sumF_const]
  rw [hZero, Nat.mul_zero, Nat.add_zero] at hB
  exact num_cubic hLW' (Nat.le_trans hB hBud)

/-- **Per-Epoch Hybrid `W_once + W_rmw` Segment Theorem**:
    For any weights `u^2 ≤ t` and `v^2 ≤ 2*t` (sharing `A` and `B` across single-C and
    RMW-C outputs), `27 * bA * bB * bC * (u * Wonce_e + v * Wrmw_e)^2 ≤ t * (M + S)^3`. -/
theorem rmw_hybrid_segment {d : Dims} {E : Nat} (x : UnmatTrace d E) (e : Fin E)
    {a b c M S u v t : Nat}
    (hc : UnmatCap x a b c M) (hq : unmatCost x a b c e ≤ S)
    (hu : u ^ 2 ≤ t) (hv : v ^ 2 ≤ 2 * t) :
    27 * (a * b * c) * (u * WonceEpoch x e + v * WrmwEpoch x e) ^ 2 ≤ t * (M + S) ^ 3 :=
  rmw_hybrid_segment_core x e hu hv (Nat.add_le_add (hc e.val) hq)

/-- **Sharp Cold-Start Hybrid `W_once + W_rmw` GEMM Bound (Zero `+M` Loss)**:
    When a cold-start trace is partitioned into a residual first epoch (`cost 0 ≤ 2*M`)
    followed by `n` full `2*M`-byte epochs (total I/O `≤ Q`), for ANY `u^2 ≤ t, v^2 ≤ 2*t`:
      `4 * bA * bB * bC * (u * Wonce + v * Wrmw)^2 ≤ t * M * Q^2`. -/
theorem rmw_hybrid_cold_bound {d : Dims} {n : Nat} (x : UnmatTrace d (n + 1))
    {a b c M Q u v t : Nat}
    (hc : UnmatCap x a b c M) (hz : UnmatCold x)
    (small : unmatCost x a b c 0 ≤ 2 * M)
    (full : ∀ i : Fin n, unmatCost x a b c i.succ = 2 * M)
    (paid : sumF (n + 1) (unmatCost x a b c) ≤ Q)
    (hu : u ^ 2 ≤ t) (hv : v ^ 2 ≤ 2 * t) :
    4 * (a * b * c) * (u * WonceTotal x + v * WrmwTotal x) ^ 2 ≤ t * M * Q ^ 2 := by
  let w : Fin (n + 1) → Nat := fun e => u * WonceEpoch x e + v * WrmwEpoch x e
  let y : Fin (n + 1) → Nat := fun e => unmatCost x a b c e
  have hEach (e : Fin (n + 1)) : 4 * (a * b * c) * (w e * w e) ≤ (t * M) * (y e * y e) := by
    refine Fin.cases ?_ (fun i => ?_) e
    · have hStock0 : unmatBytes a b c (x.stock 0) = 0 := by
        unfold unmatBytes
        have hA : (x.stock 0).A = fun _ _ => 0 := funext fun i => funext fun l => hz.1 i l
        have hB : (x.stock 0).B = fun _ _ => 0 := funext fun j => funext fun l => hz.2.1 j l
        have hC : (x.stock 0).C = fun _ _ => 0 := funext fun i => funext fun j => hz.2.2 i j
        rw [hA, hB, hC]
        simp [sumR, sumD, sumL_const]
      have hSeg := rmw_hybrid_segment_core x 0 hu hv
        (show unmatBytes a b c (x.stock 0) + unmatCost x a b c 0 ≤ y 0 by
          rw [hStock0, Nat.zero_add]; exact Nat.le_refl _)
      have hSq : w 0 ^ 2 = w 0 * w 0 := by simp [Nat.pow_succ]
      have hCub : y 0 ^ 3 = y 0 * y 0 * y 0 := by simp [Nat.pow_succ]
      rw [hSq, hCub] at hSeg
      have h4 : 4 * (y 0 * y 0 * y 0) ≤ 27 * M * (y 0 * y 0) := by
        have hy : 4 * y 0 ≤ 27 * M := by dsimp [y]; omega
        have hm := Nat.mul_le_mul_right (y 0 * y 0) hy
        have e1 : 4 * y 0 * (y 0 * y 0) = 4 * (y 0 * y 0 * y 0) := by ac_rfl
        rw [e1] at hm
        exact hm
      have hStep1 : 27 * (4 * (a * b * c) * (w 0 * w 0)) ≤ 27 * ((t * M) * (y 0 * y 0)) := by
        calc
          27 * (4 * (a * b * c) * (w 0 * w 0)) =
              4 * (27 * (a * b * c) * (w 0 * w 0)) := by ac_rfl
          _ ≤ 4 * (t * (y 0 * y 0 * y 0)) := Nat.mul_le_mul_left 4 hSeg
          _ = t * (4 * (y 0 * y 0 * y 0)) := by ac_rfl
          _ ≤ t * (27 * M * (y 0 * y 0)) := Nat.mul_le_mul_left t h4
          _ = 27 * ((t * M) * (y 0 * y 0)) := by ac_rfl
      omega
    · have hSeg := rmw_hybrid_segment x i.succ hc (Nat.le_of_eq (full i)) hu hv
      have hSq : w i.succ ^ 2 = w i.succ * w i.succ := by simp [Nat.pow_succ]
      rw [hSq] at hSeg
      have h27 : t * (M + 2 * M) ^ 3 = 27 * (t * (M * M * M)) := by grind
      rw [h27, Nat.mul_assoc 27] at hSeg
      have h1 : (a * b * c) * (w i.succ * w i.succ) ≤ t * (M * M * M) := by omega
      have h4 := Nat.mul_le_mul_left 4 h1
      have hY : y i.succ = 2 * M := full i
      rw [hY]
      have hEq1 : 4 * ((a * b * c) * (w i.succ * w i.succ)) =
          4 * (a * b * c) * (w i.succ * w i.succ) := by ac_rfl
      have hEq2 : 4 * (t * (M * M * M)) = (t * M) * (2 * M * (2 * M)) := by grind
      omega
  have hAgg := sumF_sq_aggregate (4 * (a * b * c)) (t * M) w y hEach
  have hSumW : sumF (n + 1) w = u * WonceTotal x + v * WrmwTotal x := by
    unfold WonceTotal WrmwTotal w
    dsimp only [sumF]
    rw [sumL_add, sumL_scale, sumL_scale]
  rw [hSumW] at hAgg
  have hQ2 : sumF (n + 1) y * sumF (n + 1) y ≤ Q * Q := Nat.mul_le_mul paid paid
  have hFinal := Nat.le_trans hAgg (Nat.mul_le_mul_left (t * M) hQ2)
  simpa only [Nat.pow_succ, Nat.pow_zero, Nat.one_mul] using hFinal

/-- **Sharp `2 * sqrt(2) / sqrt(M)` Pure-RMW GEMM Lower Bound (`8 * bA * bB * bC * W^2 ≤ M * Q^2`)**:
    Strict `sqrt(2) = 1.4142x` lift over write-once `2 / sqrt(M)` (`4 * bA * bB * bC * W^2 ≤ M * Q^2`)
    for per-epoch RMW-C / Split-K / A-stationary schedules! Obtained by specializing
    `rmw_hybrid_cold_bound` to `u = 0, v = 2, t = 2` and canceling factor `2`. -/
theorem rmw_double_cold_bound {d : Dims} {n : Nat} (x : UnmatTrace d (n + 1))
    {a b c M Q : Nat}
    (hc : UnmatCap x a b c M) (hz : UnmatCold x)
    (small : unmatCost x a b c 0 ≤ 2 * M)
    (full : ∀ i : Fin n, unmatCost x a b c i.succ = 2 * M)
    (paid : sumF (n + 1) (unmatCost x a b c) ≤ Q) :
    8 * (a * b * c) * (WrmwTotal x) ^ 2 ≤ M * Q ^ 2 := by
  have h := rmw_hybrid_cold_bound x hc hz small full paid (u := 0) (v := 2) (t := 2)
    (by decide) (by decide)
  have hL : 4 * (a * b * c) * (0 * WonceTotal x + 2 * WrmwTotal x) ^ 2 =
      2 * (8 * (a * b * c) * (WrmwTotal x) ^ 2) := by grind
  have hR : 2 * M * Q ^ 2 = 2 * (M * Q ^ 2) := by ac_rfl
  rw [hL, hR] at h
  omega

/-- **Warm-Start Hybrid `W_once + W_rmw` GEMM Bound** (without `UnmatCold`):
    `4 * bA * bB * bC * (u * Wonce + v * Wrmw)^2 ≤ t * M * (Q + 2 * M)^2`. -/
theorem rmw_hybrid_warm_bound {d : Dims} {n : Nat} (x : UnmatTrace d (n + 1))
    {a b c M Q u v t : Nat}
    (hc : UnmatCap x a b c M)
    (small : unmatCost x a b c 0 ≤ 2 * M)
    (full : ∀ i : Fin n, unmatCost x a b c i.succ = 2 * M)
    (paid : sumF (n + 1) (unmatCost x a b c) ≤ Q)
    (hu : u ^ 2 ≤ t) (hv : v ^ 2 ≤ 2 * t) :
    4 * (a * b * c) * (u * WonceTotal x + v * WrmwTotal x) ^ 2 ≤ t * M * (Q + 2 * M) ^ 2 := by
  let w : Fin (n + 1) → Nat := fun e => u * WonceEpoch x e + v * WrmwEpoch x e
  let y : Fin (n + 1) → Nat := fun _ => 2 * M
  have hEach (e : Fin (n + 1)) : 4 * (a * b * c) * (w e * w e) ≤ (t * M) * (y e * y e) := by
    have hLim : unmatCost x a b c e ≤ 2 * M :=
      Fin.cases small (fun i => Nat.le_of_eq (full i)) e
    have hSeg := rmw_hybrid_segment x e hc hLim hu hv
    have hSq : w e ^ 2 = w e * w e := by simp [Nat.pow_succ]
    rw [hSq] at hSeg
    have h27 : t * (M + 2 * M) ^ 3 = 27 * (t * (M * M * M)) := by grind
    rw [h27, Nat.mul_assoc 27] at hSeg
    have h1 : (a * b * c) * (w e * w e) ≤ t * (M * M * M) := by omega
    have h4 := Nat.mul_le_mul_left 4 h1
    dsimp [y]
    have hEq1 : 4 * ((a * b * c) * (w e * w e)) = 4 * (a * b * c) * (w e * w e) := by ac_rfl
    have hEq2 : 4 * (t * (M * M * M)) = (t * M) * (2 * M * (2 * M)) := by grind
    omega
  have hAgg := sumF_sq_aggregate (4 * (a * b * c)) (t * M) w y hEach
  have hSumW : sumF (n + 1) w = u * WonceTotal x + v * WrmwTotal x := by
    unfold WonceTotal WrmwTotal w
    dsimp only [sumF]
    rw [sumL_add, sumL_scale, sumL_scale]
  rw [hSumW] at hAgg
  have hSumY : sumF (n + 1) y ≤ Q + 2 * M := by
    rw [sumF_succ] at paid
    simp only [full, sumF_const] at paid
    have hy : sumF (n + 1) y = (n + 1) * (2 * M) := sumF_const (n + 1) (2 * M)
    rw [hy, Nat.add_mul, Nat.one_mul]
    omega
  have hQ2 := Nat.mul_le_mul hSumY hSumY
  have hFinal := Nat.le_trans hAgg (Nat.mul_le_mul_left (t * M) hQ2)
  simpa only [Nat.pow_succ, Nat.pow_zero, Nat.one_mul] using hFinal

/-! ### Part 9d. Concrete Witnesses: Fused-Epilogue, Midpoint-Spill Counterexample, & Per-Epoch RMW -/

/-- Non-vacuous fused-epilogue `UnmatTrace` (`1×1×1`, `M = 2`, `Q = 2`, ZERO `C` slow-memory I/O):
    achieves `unmat_cold_input_floor = 2` with exact equality (`< coldAccess = 3`). -/
def fusedUnitTrace : UnmatTrace ⟨1, 1, 1⟩ 1 where
  stock := fun _ => ⟨fun _ _ => 0, fun _ _ => 0, fun _ _ => 0⟩
  arrive := fun _ => ⟨fun _ _ => 1, fun _ _ => 1, fun _ _ => 0⟩
  storeC := fun _ _ _ => 0
  hit := fun _ _ _ _ => True
  exactlyOnce := by intro _ _ _; simp [sumF, finList, sumL, indProp]
  useA := by intro _ _ _ _ _; exact Nat.zero_lt_one
  useB := by intro _ _ _ _ _; exact Nat.zero_lt_one
  originA := by intro _ _ _ h; simp at h
  originB := by intro _ _ _ h; simp at h
  carryIn := by intro e p _ _ _ _ _ _ hlt; omega
  carryOut := by intro e p _ _ _ _ _ _ hlt; omega

/-- Non-vacuous per-epoch RMW `UnmatTrace` (`1×1×4`, `E = 2`, `M = 3`, `cost = 6 = 2*M` per epoch):
    each epoch reads C (`1`), streams 2 `(A, B)` pairs (`4`), and writes C back (`1`), satisfying
    `isRmwCell` in EVERY epoch so `WrmwTotal = 4` and `8 * 1 * 4^2 = 128 ≤ 3 * 12^2 = 432`. -/
def rmwTwoEpochTrace : UnmatTrace ⟨1, 1, 4⟩ 2 where
  stock := fun _ => ⟨fun _ _ => 0, fun _ _ => 0, fun _ _ => 0⟩
  arrive := fun e =>
    ⟨fun _ l => if e.val * 2 ≤ l.val ∧ l.val < e.val * 2 + 2 then 1 else 0,
     fun _ l => if e.val * 2 ≤ l.val ∧ l.val < e.val * 2 + 2 then 1 else 0,
     fun _ _ => 1⟩
  storeC := fun _ _ _ => 1
  hit := fun e _ _ l => e.val * 2 ≤ l.val ∧ l.val < e.val * 2 + 2
  exactlyOnce := by
    intro _ _ l
    match l with
    | ⟨0, _⟩ | ⟨1, _⟩ | ⟨2, _⟩ | ⟨3, _⟩ => simp [sumF, finList, sumL, indProp]
  useA := by intro e _ _ l h; simp [h]
  useB := by intro e _ _ l h; simp [h]
  originA := by intro _ _ _ h; simp at h
  originB := by intro _ _ _ h; simp at h
  carryIn := by intro _ _ _ _ _ _ _ _ _; exact Nat.zero_lt_one
  carryOut := by intro _ _ _ _ _ _ _ _ _; exact Nat.zero_lt_one

/-- Comprehensive Wave-2 GEMM witness theorem certifying:
    1. Fused-epilogue `fusedUnitTrace` attains exact `unmat_cold_input_floor = 2 < coldAccess = 3`;
    2. Midpoint-spill counterexample (`m=n=4, k=128, M=24, Q=1072`) hits the additive RMW bound
       (`1024 + 16 + 2*16 = 1072`) while refuting naive global `8*W^2 ≤ M*(Q+2*M)^2`;
    3. Ideal A-stationary tile (`bm * bk = M, bk = 2 * bm`) attains `(2*bm + bk)^2 = 8*M`;
    4. Non-vacuous per-epoch RMW witness `rmwTwoEpochTrace` satisfies `rmw_double_cold_bound`. -/
theorem gemm_w2_fused_and_rmw_witness :
    UnmatCold fusedUnitTrace ∧
    sumF 1 (unmatCost fusedUnitTrace 1 1 1) = 2 ∧
    sumF 1 (unmatCost fusedUnitTrace 1 1 1) < coldAccess ⟨1, 1, 1⟩ (fun _ => 1) ∧
    (4 * 128 + 4 * 128 + 16 + 2 * 16 = 1072) ∧
    (24 * 1072 ^ 2 < 8 * (4 * 4 * 128) ^ 2) ∧
    (24 * (1072 + 2 * 24) ^ 2 < 8 * (4 * 4 * 128) ^ 2) ∧
    (∀ bm bk M : Nat, bm * bk = M → bk = 2 * bm → (2 * bm + bk) ^ 2 = 8 * M) ∧
    (UnmatCap rmwTwoEpochTrace 1 1 1 3 ∧ UnmatCold rmwTwoEpochTrace ∧
      sumF 2 (unmatCost rmwTwoEpochTrace 1 1 1) = 12 ∧
      8 * (1 * 1 * 1) * (WrmwTotal rmwTwoEpochTrace) ^ 2 ≤ 3 * 12 ^ 2) := by
  have hFusedCold : UnmatCold fusedUnitTrace := ⟨fun _ _ => rfl, fun _ _ => rfl, fun _ _ => rfl⟩
  have hRmwCap : UnmatCap rmwTwoEpochTrace 1 1 1 3 := by
    intro s; simp [unmatBytes, rmwTwoEpochTrace, sumR, sumD, sumL, finList]
  have hRmwCold : UnmatCold rmwTwoEpochTrace := ⟨fun _ _ => rfl, fun _ _ => rfl, fun _ _ => rfl⟩
  have hCost0 : unmatCost rmwTwoEpochTrace 1 1 1 0 = 6 := by
    simp [unmatCost, unmatBytes, rmwTwoEpochTrace, sumR, sumD, sumL, finList]; decide
  have hCost1 : unmatCost rmwTwoEpochTrace 1 1 1 1 = 6 := by
    simp [unmatCost, unmatBytes, rmwTwoEpochTrace, sumR, sumD, sumL, finList]; decide
  have hTot12 : sumF 2 (unmatCost rmwTwoEpochTrace 1 1 1) = 12 := by
    rw [sumF_succ, hCost0]
    have h1 : sumF 1 (fun i => unmatCost rmwTwoEpochTrace 1 1 1 i.succ) = 6 := by
      rw [sumF_succ]; simpa [sumF, finList, sumL] using hCost1
    rw [h1]
  refine ⟨hFusedCold,
    by simp [sumF, finList, sumL, unmatCost, unmatBytes, fusedUnitTrace, sumR, sumD],
    by simp [sumF, finList, sumL, unmatCost, unmatBytes, fusedUnitTrace, sumR, sumD, coldAccess],
    by decide, by decide, by decide, ?_, ?_⟩
  · intro bm bk M h1 h2; subst h2; subst h1; grind
  · refine ⟨hRmwCap, hRmwCold, hTot12, ?_⟩
    exact rmw_double_cold_bound rmwTwoEpochTrace hRmwCap hRmwCold
      (by omega)
      (fun i => by
        have hi : i = 0 := Fin.ext (by omega)
        subst hi; exact hCost1)
      (Nat.le_of_eq hTot12)

end

#print axioms unmat_partial_segment
#print axioms unmat_complete_segment
#print axioms unmat_gemm_io_lower
#print axioms unmat_cold_input_floor
#print axioms rmw_additive_io_lower
#print axioms rmw_hybrid_segment
#print axioms rmw_hybrid_cold_bound
#print axioms rmw_double_cold_bound
#print axioms rmw_hybrid_warm_bound
#print axioms gemm_w2_fused_and_rmw_witness

end PerfRuler.GEMM
