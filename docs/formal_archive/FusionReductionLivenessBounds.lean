import Std

set_option autoImplicit false
set_option linter.unusedSimpArgs false

namespace PerfRuler.FusionLiveness

/-!
The bounds count bytes at the specified memory boundary. Row elements and cut
tensors are indivisible in their respective models. A reread or spill is charged
only when the operational contract requires it. In particular, the cut model
requires delivery of the original value and excludes rematerialization.

Two qualifications matter for comparison with the C++ code.

* A scalar result of unrestricted size does not give a strict separation. The
  scalar witness below fits its input element and accumulator in fast memory.
* `peak_live` retains consumerless allocations. Its external input, output and
  parameter bytes are separate from the node allocations. Both are modeled below.
  For eight leaves the breadth-first allocate-before-free peak is nine. Eight is
  the live count immediately before allocating the first parent.

This listing was reasoned through without executing Lean in the stipulated
pure-reasoning environment. Compilation and wall-clock time are unverified.
-/

/-! Finite sums and maxima, including the empty index type. -/

def sumN : (n : Nat) → (Fin n → Nat) → Nat
  | 0, _ => 0
  | n + 1, f => f 0 + sumN n (fun i => f i.succ)

def maxN : (n : Nat) → (Fin n → Nat) → Nat
  | 0, _ => 0
  | n + 1, f => max (f 0) (maxN n (fun i => f i.succ))

def anyN : (n : Nat) → (Fin n → Bool) → Bool
  | 0, _ => false
  | n + 1, f => f 0 || anyN n (fun i => f i.succ)

private theorem sum_congr {n : Nat} {f g : Fin n → Nat}
    (h : ∀ i, f i = g i) : sumN n f = sumN n g := by
  rw [show f = g from funext h]

private theorem sum_le {n : Nat} {f g : Fin n → Nat}
    (h : ∀ i, f i ≤ g i) : sumN n f ≤ sumN n g := by
  induction n with
  | zero => exact Nat.le_refl 0
  | succ n ih =>
    exact Nat.add_le_add (h 0) (ih (fun i => h i.succ))

private theorem sum_const (n a : Nat) :
    sumN n (fun _ => a) = n * a := by
  induction n with
  | zero => simp [sumN]
  | succ n ih => simp [sumN, ih, Nat.succ_mul, Nat.add_comm]

private theorem sum_plus (n : Nat) (f g : Fin n → Nat) :
    sumN n (fun i => f i + g i) = sumN n f + sumN n g := by
  induction n with
  | zero => rfl
  | succ n ih =>
    simp only [sumN, ih (fun i => f i.succ) (fun i => g i.succ)]
    omega

private theorem sum_scale (n k : Nat) (f : Fin n → Nat) :
    sumN n (fun i => k * f i) = k * sumN n f := by
  induction n with
  | zero => simp [sumN]
  | succ n ih =>
    simp only [sumN, ih (fun i => f i.succ), Nat.mul_add]

private theorem sum_swap (n m : Nat) (f : Fin n → Fin m → Nat) :
    sumN n (fun i => sumN m (f i)) =
      sumN m (fun j => sumN n (fun i => f i j)) := by
  induction n with
  | zero => simp [sumN, sum_const]
  | succ n ih =>
    change sumN m (f 0) + sumN n (fun i => sumN m (f i.succ)) =
      sumN m (fun j => f 0 j + sumN n (fun i => f i.succ j))
    rw [ih, sum_plus]

def delta {n : Nat} (v : Fin n) (a : Nat) (i : Fin n) : Nat :=
  if i = v then a else 0

private theorem sum_delta {n : Nat} (v : Fin n) (a : Nat) :
    sumN n (delta v a) = a := by
  induction n with
  | zero => exact Fin.elim0 v
  | succ n ih =>
    refine Fin.cases ?_ (fun j => ?_) v
    · simp [sumN, delta, Fin.ext_iff, sum_const]
    · change delta j.succ a 0 + sumN n (fun i => delta j.succ a i.succ) = a
      have hz : delta j.succ a 0 = 0 := by simp [delta, Fin.ext_iff]
      have hs : (fun i : Fin n => delta j.succ a i.succ) = delta j a := by
        funext i
        simp [delta, Fin.ext_iff]
      rw [hz, hs, ih, Nat.zero_add]

private theorem le_maxN {n : Nat} (f : Fin n → Nat) (i : Fin n) :
    f i ≤ maxN n f := by
  induction n with
  | zero => exact Fin.elim0 i
  | succ n ih =>
    refine Fin.cases ?_ (fun j => ?_) i
    · exact Nat.le_max_left _ _
    · exact Nat.le_trans (ih (fun k => f k.succ) j) (Nat.le_max_right _ _)

private theorem maxN_property {n : Nat} (f : Fin n → Nat) (P : Nat → Prop)
    (hz : P 0) (hf : ∀ i, P (f i)) : P (maxN n f) := by
  induction n with
  | zero => exact hz
  | succ n ih =>
    have ht := ih (fun i => f i.succ) (fun i => hf i.succ)
    change P (max (f 0) (maxN n (fun i => f i.succ)))
    by_cases h : f 0 ≤ maxN n (fun i => f i.succ)
    · simpa only [Nat.max_eq_right h] using ht
    · simpa only [Nat.max_eq_left (Nat.le_of_lt (Nat.lt_of_not_ge h))] using hf 0

private theorem anyN_true {n : Nat} (f : Fin n → Bool) :
    anyN n f = true ↔ ∃ i, f i = true := by
  induction n with
  | zero =>
    constructor
    · intro h
      cases h
    · rintro ⟨i, _⟩
      exact Fin.elim0 i
  | succ n ih =>
    simp only [anyN, Bool.or_eq_true, ih]
    constructor
    · rintro (h | ⟨i, h⟩)
      · exact ⟨0, h⟩
      · exact ⟨i.succ, h⟩
    · rintro ⟨i, h⟩
      exact Fin.cases (motive := fun j => f j = true →
        f 0 = true ∨ ∃ k : Fin n, f k.succ = true)
        (fun e => Or.inl e) (fun k e => Or.inr ⟨k, e⟩) i h

def pay (takeIt : Bool) (bytes : Nat) : Nat :=
  if takeIt then bytes else 0

def mass {n : Nat} (sz : Fin n → Nat) (mask : Fin n → Bool) : Nat :=
  sumN n (fun i => pay (mask i) (sz i))

private theorem mass_all {n a : Nat} {f : Fin n → Bool}
    (h : ∀ i, f i = true) : mass (fun _ => a) f = n * a := by
  unfold mass
  rw [sum_congr (g := fun _ => a) (fun i => by simp [h i, pay]), sum_const]

/-! Row traffic. Each barrier owns a distinct post-barrier input pass. -/

structure BarrierPass (H b M : Nat) where
  resident : Fin H → Bool
  reread : Fin H → Bool
  available : ∀ j, resident j = true ∨ reread j = true
  capacity : mass (fun _ => b) resident ≤ M

structure RowReductionTrace (H b M : Nat) extends BarrierPass H b M where
  firstRead : Fin H → Bool
  outputWrite : Fin H → Bool
  firstComplete : ∀ j, firstRead j = true
  outputComplete : ∀ j, outputWrite j = true

def BarrierPass.rereadBytes {H b M : Nat} (p : BarrierPass H b M) : Nat :=
  mass (fun _ => b) p.reread

def RowReductionTrace.totalIO {H b M : Nat} (t : RowReductionTrace H b M) : Nat :=
  mass (fun _ => b) t.firstRead + t.toBarrierPass.rereadBytes +
    mass (fun _ => b) t.outputWrite

theorem row_reduction_pass2_reread_lower_bound {H b M : Nat}
    (p : BarrierPass H b M) : H * b - M ≤ p.rereadBytes := by
  have h := sum_le (f := fun _ : Fin H => b)
    (g := fun j => pay (p.resident j) b + pay (p.reread j) b) (by
      intro j
      rcases p.available j with a | a <;> simp [a, pay] <;> omega)
  rw [sum_const, sum_plus] at h
  change H * b ≤ mass (fun _ => b) p.resident + p.rereadBytes at h
  have cap := p.capacity
  omega

private theorem row_account {H b M : Nat} (t : RowReductionTrace H b M) :
    t.totalIO = 2 * (H * b) + t.toBarrierPass.rereadBytes := by
  unfold RowReductionTrace.totalIO
  rw [mass_all t.firstComplete, mass_all t.outputComplete]
  omega

theorem row_reduction_total_io_lower_bound {H b M : Nat}
    (t : RowReductionTrace H b M) :
    2 * (H * b) + (H * b - M) ≤ t.totalIO := by
  rw [row_account]
  exact Nat.add_le_add_left (row_reduction_pass2_reread_lower_bound _) _

structure MultiBarrierRowTrace (H b M p : Nat) where
  firstRead : Fin H → Bool
  outputWrite : Fin H → Bool
  firstComplete : ∀ j, firstRead j = true
  outputComplete : ∀ j, outputWrite j = true
  pass : Fin p → BarrierPass H b M

def MultiBarrierRowTrace.totalIO {H b M p : Nat}
    (t : MultiBarrierRowTrace H b M p) : Nat :=
  mass (fun _ => b) t.firstRead + sumN p (fun c => (t.pass c).rereadBytes) +
    mass (fun _ => b) t.outputWrite

theorem multi_barrier_row_io_lower_bound {H b M p : Nat}
    (t : MultiBarrierRowTrace H b M p) :
    2 * (H * b) + p * (H * b - M) ≤ t.totalIO := by
  have h := sum_le (fun c => row_reduction_pass2_reread_lower_bound (t.pass c))
  rw [sum_const] at h
  unfold MultiBarrierRowTrace.totalIO
  rw [mass_all t.firstComplete, mass_all t.outputComplete]
  omega

def totalBatchIO {R H b M : Nat} (t : Fin R → RowReductionTrace H b M) : Nat :=
  sumN R (fun i => (t i).totalIO)

theorem multi_row_reduction_io_lower_bound {R H b M : Nat}
    (t : Fin R → RowReductionTrace H b M) :
    R * (2 * (H * b) + (H * b - M)) ≤ totalBatchIO t := by
  have h := sum_le (fun i => row_reduction_total_io_lower_bound (t i))
  simpa only [sum_const, totalBatchIO] using h

private def uniformRow (H b M : Nat) (keep : Bool)
    (h : mass (fun _ : Fin H => b) (fun _ => keep) ≤ M) :
    RowReductionTrace H b M where
  resident := fun _ => keep
  reread := fun _ => !keep
  capacity := h
  available := fun _ => by cases keep <;> decide
  firstRead := fun _ => true
  outputWrite := fun _ => true
  firstComplete := fun _ => rfl
  outputComplete := fun _ => rfl

theorem streaming_one_pass_witness {H b M : Nat} (fits : H * b ≤ M) :
    ∃ t : RowReductionTrace H b M, t.totalIO = 2 * (H * b) := by
  let t := uniformRow H b M true (by simpa [mass, pay, sum_const] using fits)
  refine ⟨t, ?_⟩
  rw [row_account]
  simp [t, uniformRow, BarrierPass.rereadBytes, mass, pay, sum_const]

theorem two_pass_strict_lift_witness :
    (∃ _t : RowReductionTrace 131072 2 65536, True) ∧
    (∀ t : RowReductionTrace 131072 2 65536, 720896 ≤ t.totalIO) ∧
    524288 < 720896 ∧ 8 * 720896 = 11 * 524288 := by
  refine ⟨⟨uniformRow _ _ _ false (by simp [mass, pay, sum_const]), trivial⟩,
    fun t => ?_, by decide, by decide⟩
  exact row_reduction_total_io_lower_bound t

/-- One input read advances a fixed-width modular sum. The second component
    counts input bytes transferred by the actual recursion. -/
def scalarScan (b out : Nat) : (H : Nat) → (Fin H → Nat) → Nat → Nat × Nat
  | 0, _, acc => (acc, 0)
  | n + 1, x, acc =>
    let more := scalarScan b out n (fun i => x i.succ)
      ((acc + x 0) % (256 ^ out))
    (more.1, b + more.2)

private theorem scalarScan_bytes (b out H : Nat) (x : Fin H → Nat) (a : Nat) :
    (scalarScan b out H x a).2 = H * b := by
  induction H generalizing a with
  | zero => simp [scalarScan]
  | succ n ih => simp [scalarScan, ih, Nat.succ_mul, Nat.add_comm]

theorem scalar_loss_vs_vector_norm_separation {H b M out : Nat}
    (wide : M < H * b) (scratch : b + out ≤ M) (x : Fin H → Nat)
    (v : RowReductionTrace H b M) :
    (scalarScan b out H x 0).2 + out = H * b + out ∧
    H * b + out < 3 * (H * b) - M ∧ 3 * (H * b) - M ≤ v.totalIO := by
  rw [scalarScan_bytes]
  have hv := row_reduction_total_io_lower_bound v
  omega

/-! DAGs, prefix cardinality, and cut traffic. -/

structure DAG (n : Nat) where
  sz : Fin n → Nat
  edge : Fin n → Fin n → Bool
  retained : Fin n → Bool
  rank : Fin n → Nat
  ordered : ∀ p u, edge p u = true → rank p < rank u

structure Schedule {n : Nat} (d : DAG n) where
  atStep : Fin n → Fin n
  time : Fin n → Fin n
  time_at : ∀ t, time (atStep t) = t
  at_time : ∀ u, atStep (time u) = u
  before : ∀ p u, d.edge p u = true → (time p).val < (time u).val

def schedPrefix {n : Nat} {d : DAG n} (s : Schedule d) (q : Nat) (u : Fin n) : Bool :=
  decide ((s.time u).val < q)

def Closed {n : Nat} (d : DAG n) (S : Fin n → Bool) : Prop :=
  ∀ p u, d.edge p u = true → S u = true → S p = true

private theorem prefix_closed {n : Nat} {d : DAG n} (s : Schedule d) (q : Nat) :
    Closed d (schedPrefix s q) := by
  intro p u e hu
  exact decide_eq_true (Nat.lt_trans (s.before p u e) (of_decide_eq_true hu))

def cardinal {n : Nat} (S : Fin n → Bool) : Nat := mass (fun _ => 1) S

private theorem prefix_card {n : Nat} {d : DAG n} (s : Schedule d)
    (q : Nat) (hq : q ≤ n) : cardinal (schedPrefix s q) = q := by
  induction q with
  | zero => simp [cardinal, mass, schedPrefix, pay, sum_const]
  | succ q ih =>
    let t : Fin n := ⟨q, by omega⟩
    have add : ∀ i, pay (schedPrefix s (q + 1) i) 1 =
        pay (schedPrefix s q i) 1 + delta (s.atStep t) 1 i := by
      intro i
      by_cases h : i = s.atStep t
      · subst i
        simp [schedPrefix, s.time_at, t, pay, delta]
      · have hn : (s.time i).val ≠ q := by
          intro he
          have et : s.time i = t := Fin.ext he
          exact h ((s.at_time i).symm.trans (congrArg s.atStep et))
        have eq : (s.time i).val < q + 1 ↔ (s.time i).val < q := by omega
        simp [schedPrefix, eq, delta, h]
    change sumN n (fun i => pay (schedPrefix s (q + 1) i) 1) = q + 1
    rw [sum_congr add, sum_plus, sum_delta]
    exact congrArg (fun a => a + 1) (ih (by omega))

def isCut {n : Nat} (d : DAG n) (S : Fin n → Bool) (u : Fin n) : Bool :=
  S u && anyN n (fun c => d.edge u c && !S c)

def cutBytes {n : Nat} (d : DAG n) (S : Fin n → Bool) : Nat :=
  mass d.sz (isCut d S)

/-- Flags record at least one transfer of that tensor in the indicated
    direction. `extra` accounts for further intermediate traffic. -/
structure Transfers (n : Nat) where
  spilledW : Fin n → Bool
  spilledR : Fin n → Bool
  extra : Nat

def transferAt {n : Nat} (d : DAG n) (io : Transfers n) (i : Fin n) : Nat :=
  pay (io.spilledW i) (d.sz i) + pay (io.spilledR i) (d.sz i)

def interTraffic {n : Nat} (d : DAG n) (io : Transfers n) : Nat :=
  sumN n (transferAt d io) + io.extra

structure DAGPartitionTrace {n : Nat} (d : DAG n) (M : Nat)
    (S : Fin n → Bool) (io : Transfers n) where
  closed : Closed d S
  keptFast : Fin n → Bool
  capacity : mass d.sz keptFast ≤ M
  deliver : ∀ i, isCut d S i = true →
    keptFast i = true ∨ (io.spilledW i = true ∧ io.spilledR i = true)

private def localCharge {n : Nat} (d : DAG n) (io : Transfers n)
    (S : Fin n → Bool) (i : Fin n) : Nat :=
  pay (isCut d S i) (transferAt d io i)

private theorem cut_account {n M : Nat} {d : DAG n} {S : Fin n → Bool}
    {io : Transfers n} (c : DAGPartitionTrace d M S io) :
    2 * cutBytes d S ≤ 2 * mass d.sz c.keptFast + sumN n (localCharge d io S) := by
  have h := sum_le (f := fun i => 2 * pay (isCut d S i) (d.sz i))
    (g := fun i => 2 * pay (c.keptFast i) (d.sz i) + localCharge d io S i) (by
      intro i
      cases e : isCut d S i with
      | false => simp [e, pay]
      | true =>
        rcases c.deliver i e with keep | ⟨w, r⟩
        · simp [keep, pay]
        · simp [localCharge, transferAt, e, w, r, pay] <;> omega)
  simpa only [sum_plus, sum_scale, cutBytes, mass] using h

private theorem local_le_traffic {n : Nat} (d : DAG n) (S : Fin n → Bool)
    (io : Transfers n) : sumN n (localCharge d io S) ≤ interTraffic d io := by
  have h := sum_le (f := localCharge d io S) (g := transferAt d io) (by
    intro i
    cases e : isCut d S i <;> simp [localCharge, e, pay])
  unfold interTraffic
  omega

theorem unfused_cut_materialization_lower_bound {n M : Nat} {d : DAG n}
    {S : Fin n → Bool} {io : Transfers n} (c : DAGPartitionTrace d M S io)
    (flush : ∀ i, c.keptFast i = false) :
    2 * cutBytes d S ≤ interTraffic d io := by
  have z : mass d.sz c.keptFast = 0 := by
    unfold mass
    rw [sum_congr (g := fun _ => 0) (fun i => by simp [flush i, pay]), sum_const]
    simp
  have h := cut_account c
  have u := local_le_traffic d S io
  omega

private theorem cut_local_floor {n M : Nat} {d : DAG n} {S : Fin n → Bool}
    {io : Transfers n} (c : DAGPartitionTrace d M S io) :
    2 * (cutBytes d S - M) ≤ sumN n (localCharge d io S) := by
  have h := cut_account c
  have u := c.capacity
  omega

theorem fused_cut_spill_lower_bound {n M : Nat} {d : DAG n} {S : Fin n → Bool}
    {io : Transfers n} (c : DAGPartitionTrace d M S io) :
    2 * (cutBytes d S - M) ≤ interTraffic d io :=
  Nat.le_trans (cut_local_floor c) (local_le_traffic d S io)

theorem fusion_savings_ceiling {n M : Nat} {d : DAG n} {S : Fin n → Bool}
    {io : Transfers n} (c : DAGPartitionTrace d M S io) :
    2 * cutBytes d S - interTraffic d io ≤ 2 * min (cutBytes d S) M ∧
    (M < cutBytes d S → 0 < interTraffic d io) := by
  have h := fused_cut_spill_lower_bound c
  omega

/-- All prefixes refer to one execution ledger. A spill serving several
    overlapping prefixes is counted once in that ledger. -/
theorem min_cut_schedule_lower_bound {n M : Nat} {d : DAG n} (s : Schedule d)
    (io : Transfers n)
    (crossing : ∀ t : Fin (n + 1), DAGPartitionTrace d M (schedPrefix s t.val) io) :
    (∀ t : Fin (n + 1), 2 * (cutBytes d (schedPrefix s t.val) - M) ≤ interTraffic d io) ∧
    2 * (maxN (n + 1) (fun t => cutBytes d (schedPrefix s t.val)) - M) ≤
      interTraffic d io := by
  have h := fun t => fused_cut_spill_lower_bound (crossing t)
  exact ⟨h, maxN_property _ (fun x => 2 * (x - M) ≤ interTraffic d io)
    (by simp) h⟩

def disjointCuts {k n : Nat} (d : DAG n) (cuts : Fin k → Fin n → Bool) : Prop :=
  ∀ i a b, isCut d (cuts a) i = true → isCut d (cuts b) i = true → a = b

theorem multi_cut_disjoint_spill_lower_bound {k n M : Nat} {d : DAG n}
    (cuts : Fin k → Fin n → Bool) (io : Transfers n)
    (crossing : ∀ c, DAGPartitionTrace d M (cuts c) io)
    (disj : disjointCuts d cuts) :
    sumN k (fun c => 2 * (cutBytes d (cuts c) - M)) ≤ interTraffic d io := by
  classical
  have one (i : Fin n) :
      sumN k (fun c => localCharge d io (cuts c) i) ≤ transferAt d io i := by
    by_cases h : ∃ a, isCut d (cuts a) i = true
    · obtain ⟨a, ha⟩ := h
      rw [← sum_delta a (transferAt d io i)]
      apply sum_le
      intro c
      cases hc : isCut d (cuts c) i with
      | false => simp [localCharge, hc, pay]
      | true =>
        have eq := disj i c a hc ha
        simp [localCharge, hc, delta, eq, ha, pay]
    · have hz (c : Fin k) : isCut d (cuts c) i = false := by
        cases hc : isCut d (cuts c) i with
        | false => rfl
        | true => exact False.elim (h ⟨c, hc⟩)
      simp [localCharge, hz, pay, sum_const]
  have h := sum_le (fun c => cut_local_floor (crossing c))
  rw [sum_swap] at h
  have u := sum_le one
  unfold interTraffic
  omega

private def forkDAG : DAG 3 where
  sz := fun _ => 4
  edge := fun p u => decide (p.val < 2 ∧ u.val = 2)
  retained := fun _ => false
  rank := Fin.val
  ordered := by decide

private def forkPrefix (i : Fin 3) : Bool := decide (i.val < 2)

private def forkIO (fused : Bool) : Transfers 3 where
  spilledW := fun i => forkPrefix i && !(fused && decide (i.val = 0))
  spilledR := fun i => forkPrefix i && !(fused && decide (i.val = 0))
  extra := 0

private def forkTrace (fused : Bool) :
    DAGPartitionTrace forkDAG 4 forkPrefix (forkIO fused) where
  closed := by unfold Closed; decide
  keptFast := fun i => fused && decide (i.val = 0)
  capacity := by cases fused <;> decide
  deliver := by cases fused <;> decide

theorem fused_cut_spill_witness :
    ∃ c : DAGPartitionTrace forkDAG 4 forkPrefix (forkIO true),
      mass forkDAG.sz c.keptFast = 4 ∧ cutBytes forkDAG forkPrefix = 8 ∧
      interTraffic forkDAG (forkIO true) = 2 * (cutBytes forkDAG forkPrefix - 4) :=
  ⟨forkTrace true, by decide⟩

theorem unfused_vs_fused_strict_gap :
    (∀ i, (forkTrace false).keptFast i = false) ∧
    interTraffic forkDAG (forkIO false) = 16 ∧
    interTraffic forkDAG (forkIO true) = 8 ∧
    interTraffic forkDAG (forkIO true) < interTraffic forkDAG (forkIO false) := by
  decide

/-! Allocate-before-free liveness. All sums are over allocations, so two uses
    of one operand do not create two allocations. -/

def stays {n : Nat} (d : DAG n) (u : Fin n) : Bool :=
  d.retained u || !anyN n (d.edge u)

def boundaryMask {n : Nat} (d : DAG n) (S : Fin n → Bool) (u : Fin n) : Bool :=
  S u && (stays d u || anyN n (fun c => d.edge u c && !S c))

def boundaryBytes {n : Nat} (d : DAG n) (S : Fin n → Bool) : Nat :=
  mass d.sz (boundaryMask d S)

def liveMask {n : Nat} {d : DAG n} (s : Schedule d) (t u : Fin n) : Bool :=
  decide ((s.time u).val ≤ t.val) &&
    (decide (u = s.atStep t) || stays d u ||
      anyN n (fun c => d.edge u c && decide (t.val ≤ (s.time c).val)))

def liveAtStep {n : Nat} {d : DAG n} (s : Schedule d) (t : Fin n) : Nat :=
  mass d.sz (liveMask s t)

def peakLive {n : Nat} {d : DAG n} (s : Schedule d) : Nat :=
  maxN n (liveAtStep s)

/-- External input storage expires after its last consuming step. The initial
    output reservation participates only in the initial peak comparison. -/
def peakWithExternal {n : Nat} {d : DAG n} (s : Schedule d)
    (consumes : Fin n → Bool) (inputs outputs parameters : Nat) : Nat :=
  parameters + max (inputs + outputs) (maxN n (fun t =>
    liveAtStep s t + pay
      (!anyN n consumes ||
        anyN n (fun u => consumes u && decide (t.val ≤ (s.time u).val))) inputs))

private theorem current_live {n : Nat} {d : DAG n} (s : Schedule d) (t : Fin n) :
    liveMask s t (s.atStep t) = true := by
  simp [liveMask, s.time_at]

private theorem boundary_after {n : Nat} {d : DAG n} (s : Schedule d)
    (q : Nat) (u : Fin n) (h : boundaryMask d (schedPrefix s q) u = true) :
    (s.time u).val < q ∧
      (stays d u = true ∨ ∃ c, d.edge u c = true ∧ q ≤ (s.time c).val) := by
  simpa [boundaryMask, schedPrefix, anyN_true, Bool.and_eq_true, Bool.or_eq_true] using h

private theorem live_of_future {n : Nat} {d : DAG n} (s : Schedule d)
    (t u : Fin n) (allocated : (s.time u).val ≤ t.val)
    (future : stays d u = true ∨ ∃ c, d.edge u c = true ∧ t.val ≤ (s.time c).val) :
    liveMask s t u = true := by
  rcases future with keep | ⟨c, e, time⟩
  · simp [liveMask, allocated, keep]
  · have h := (anyN_true (fun j => d.edge u j && decide (t.val ≤ (s.time j).val))).2
      ⟨c, by simp [e, time]⟩
    simp [liveMask, allocated, h]

private theorem plus_current {n : Nat} {d : DAG n} (s : Schedule d) (t : Fin n)
    (f : Fin n → Bool)
    (ok : ∀ i, f i = true → (s.time i).val < t.val ∧ liveMask s t i = true) :
    d.sz (s.atStep t) + mass d.sz f ≤ liveAtStep s t := by
  have h := sum_le
    (f := fun i => delta (s.atStep t) (d.sz (s.atStep t)) i + pay (f i) (d.sz i))
    (g := fun i => pay (liveMask s t i) (d.sz i)) (by
      intro i
      by_cases eq : i = s.atStep t
      · subst i
        have off : f (s.atStep t) = false := by
          cases e : f (s.atStep t) with
          | false => rfl
          | true =>
            have bad := (ok _ e).1
            rw [s.time_at] at bad
            omega
        simp [delta, off, current_live, pay]
      · cases e : f i with
        | false => simp [delta, eq, e, pay]
        | true => simp [delta, eq, e, (ok i e).2, pay])
  simpa only [sum_plus, sum_delta, mass, liveAtStep] using h

theorem node_with_parents_le_peakLive {n : Nat} {d : DAG n} (s : Schedule d)
    (v : Fin n) : d.sz v + mass d.sz (fun p => d.edge p v) ≤ peakLive s := by
  have h := plus_current s (s.time v) (fun p => d.edge p v) (by
    intro p e
    have before := s.before p v e
    exact ⟨before, live_of_future s _ _ (Nat.le_of_lt before)
      (Or.inr ⟨v, e, Nat.le_refl _⟩)⟩)
  rw [s.at_time] at h
  exact Nat.le_trans h (le_maxN _ _)

theorem prefix_cut_le_peakLive {n : Nat} {d : DAG n} (s : Schedule d) (t : Fin n) :
    boundaryBytes d (schedPrefix s t.val) + d.sz (s.atStep t) ≤ liveAtStep s t ∧
    liveAtStep s t ≤ peakLive s := by
  have h := plus_current s t (boundaryMask d (schedPrefix s t.val)) (by
    intro i hi
    obtain ⟨lt, future⟩ := boundary_after s _ _ hi
    exact ⟨lt, live_of_future s t i (Nat.le_of_lt lt) future⟩)
  exact ⟨by simpa only [boundaryBytes, Nat.add_comm] using h, le_maxN _ _⟩

theorem order_independent_min_cut_liveness_bound {n m B : Nat} {d : DAG n}
    (positive : 0 < m) (fits : m ≤ n)
    (floorBound : ∀ S, Closed d S → cardinal S = m → B ≤ boundaryBytes d S)
    (s : Schedule d) : B ≤ peakLive s := by
  let t : Fin n := ⟨m - 1, by omega⟩
  have ht : t.val = m - 1 := rfl
  have h := floorBound _ (prefix_closed s m) (prefix_card s m fits)
  have bound : boundaryBytes d (schedPrefix s m) ≤ liveAtStep s t := by
    apply sum_le
    intro i
    cases e : boundaryMask d (schedPrefix s m) i with
    | false => simp [e, pay]
    | true =>
      obtain ⟨alloc, later⟩ := boundary_after s _ _ e
      have live : liveMask s t i = true := by
        apply live_of_future s t i (by omega)
        rcases later with keep | ⟨c, ec, hc⟩
        · exact Or.inl keep
        · exact Or.inr ⟨c, ec, by omega⟩
      simp [e, live, pay]
  exact Nat.le_trans h (Nat.le_trans bound (le_maxN _ _))

/-! Tree positions are represented structurally. Each Boolean is the pebble at
    one position, including distinct positions with identical subtrees. -/

inductive BinTree where
  | leaf
  | node (left right : BinTree)
  deriving DecidableEq

def su : BinTree → Nat
  | .leaf => 1
  | .node l r =>
      if su l = su r then su l + 1 else max (su l) (su r)

def completeTree : Nat → BinTree
  | 0 => .leaf
  | k + 1 => .node (completeTree k) (completeTree k)

theorem su_completeTree (k : Nat) : su (completeTree k) = k + 1 := by
  induction k with
  | zero => rfl
  | succ k ih => simp [completeTree, su, ih]

def Pebbles : BinTree → Type
  | .leaf => Bool
  | .node l r => Bool × Pebbles l × Pebbles r

private def pebbleBit : Bool → Nat
  | false => 0
  | true => 1

def count : (t : BinTree) → Pebbles t → Nat
  | .leaf, p => pebbleBit p
  | .node l r, c =>
      pebbleBit c.1 + count l c.2.1 + count r c.2.2

def empty : (t : BinTree) → Pebbles t
  | .leaf => false
  | .node l r => (false, empty l, empty r)

def hasRoot : (t : BinTree) → Pebbles t → Bool
  | .leaf, p => p
  | .node _ _, c => c.1

def hasAny (t : BinTree) (c : Pebbles t) : Bool :=
  count t c != 0

def setPebbleRoot : (t : BinTree) → Pebbles t → Bool → Pebbles t
  | .leaf, _, p => p
  | .node _ _, c, p => (p, c.2.1, c.2.2)

def rootOnly (t : BinTree) : Pebbles t :=
  setPebbleRoot t (empty t) true

private theorem countEmpty (t : BinTree) : count t (empty t) = 0 := by
  induction t with
  | leaf => rfl
  | node l r hl hr =>
      change 0 + count l (empty l) + count r (empty r) = 0
      rw [hl, hr]

private theorem countRootOnly (t : BinTree) : count t (rootOnly t) = 1 := by
  cases t with
  | leaf => rfl
  | node l r =>
      change 1 + count l (empty l) + count r (empty r) = 1
      rw [countEmpty, countEmpty]

private theorem rootOfRootOnly (t : BinTree) :
    hasRoot t (rootOnly t) = true := by
  cases t <;> rfl

private theorem clearRootOnly (t : BinTree) :
    setPebbleRoot t (rootOnly t) false = empty t := by
  cases t <;> rfl

private theorem rootCountPositive (t : BinTree) (c : Pebbles t)
    (h : hasRoot t c = true) : 1 ≤ count t c := by
  cases t with
  | leaf =>
      change c = true at h
      subst c
      exact Nat.le_refl 1
  | node l r =>
      change c.1 = true at h
      change 1 ≤ pebbleBit c.1 + count l c.2.1 + count r c.2.2
      rw [h]
      change 1 ≤ 1 + count l c.2.1 + count r c.2.2
      omega

private theorem emptyOfCountZero :
    ∀ (t : BinTree) (c : Pebbles t), count t c = 0 → c = empty t
  | .leaf, false, _ => rfl
  | .leaf, true, h => by cases h
  | .node l r, (p, x, y), h => by
      change pebbleBit p + count l x + count r y = 0 at h
      have hx := emptyOfCountZero l x (by omega)
      have hy := emptyOfCountZero r y (by omega)
      subst x
      subst y
      cases p with
      | false => rfl
      | true =>
          change 1 + count l (empty l) + count r (empty r) = 0 at h
          omega

/-- `alloc = true` requires both child pebbles to survive parent placement.
    Each recursive alternative performs exactly one move in one subtree. -/
def PebbleMove (alloc : Bool) :
    (t : BinTree) → Pebbles t → Pebbles t → Prop
  | .leaf, x, y => x ≠ y
  | .node l r, x, y =>
      (x.1 = y.1 ∧ x.2.2 = y.2.2 ∧ PebbleMove alloc l x.2.1 y.2.1) ∨
      (x.1 = y.1 ∧ x.2.1 = y.2.1 ∧ PebbleMove alloc r x.2.2 y.2.2) ∨
      (x.1 = true ∧ y.1 = false ∧ x.2.1 = y.2.1 ∧ x.2.2 = y.2.2) ∨
      (x.1 = false ∧ y.1 = true ∧
        hasRoot l x.2.1 = true ∧ hasRoot r x.2.2 = true ∧
        (if alloc = true then
           y.2.1 = x.2.1 ∧ y.2.2 = x.2.2
         else
           (y.2.1 = x.2.1 ∨ y.2.1 = setPebbleRoot l x.2.1 false) ∧
           (y.2.2 = x.2.2 ∨ y.2.2 = setPebbleRoot r x.2.2 false)))

abbrev SlidingStep {t : BinTree} (x y : Pebbles t) : Prop :=
  PebbleMove false t x y

abbrev AllocStep {t : BinTree} (x y : Pebbles t) : Prop :=
  PebbleMove true t x y

inductive PebbleHistory (alloc : Bool) (t : BinTree) (a : Pebbles t) :
    Pebbles t → Type where
  | nil : PebbleHistory alloc t a a
  | snoc {x y : Pebbles t}
      (pre : PebbleHistory alloc t a x) (move : PebbleMove alloc t x y) :
      PebbleHistory alloc t a y

def historyPebblePeak {m : Bool} {t : BinTree} {a : Pebbles t} :
    {z : Pebbles t} → PebbleHistory m t a z → Nat
  | _, .nil => count t a
  | z, .snoc pre _ => max (historyPebblePeak pre) (count t z)

structure PebbleTrace (alloc : Bool) (t : BinTree) where
  last : Pebbles t
  history : PebbleHistory alloc t (empty t) last
  root : hasRoot t last = true

abbrev SlidingTrace (t : BinTree) := PebbleTrace false t
abbrev AllocTrace (t : BinTree) := PebbleTrace true t

def peakPebbles {m : Bool} {t : BinTree} (tr : PebbleTrace m t) : Nat :=
  historyPebblePeak tr.history

/-- Reachability with a cap on every configuration, including the first. -/
private inductive Fits (m : Bool) (t : BinTree) (K : Nat) (a : Pebbles t) :
    Pebbles t → Prop where
  | start (bound : count t a ≤ K) : Fits m t K a a
  | next {x y : Pebbles t} (pre : Fits m t K a x)
      (move : PebbleMove m t x y) (bound : count t y ≤ K) :
      Fits m t K a y

private theorem fitsEnd {m : Bool} {t : BinTree} {K : Nat}
    {a z : Pebbles t} (h : Fits m t K a z) : count t z ≤ K := by
  cases h with
  | start b => exact b
  | next _ _ b => exact b

private theorem fitsEmpty (m : Bool) (t : BinTree) (K : Nat) :
    Fits m t K (empty t) (empty t) :=
  .start (by rw [countEmpty]; exact Nat.zero_le K)

private theorem historyFits {m : Bool} {t : BinTree} {a z : Pebbles t}
    (w : PebbleHistory m t a z) {K : Nat} (h : historyPebblePeak w ≤ K) :
    Fits m t K a z := by
  induction w with
  | nil => exact .start h
  | @snoc x y pre move ih =>
      change max (historyPebblePeak pre) (count t y) ≤ K at h
      exact .next (ih (by omega)) move (by omega)

private theorem fitsHistory {m : Bool} {t : BinTree} {K : Nat}
    {a z : Pebbles t} (h : Fits m t K a z) :
    ∃ w : PebbleHistory m t a z, historyPebblePeak w ≤ K := by
  induction h with
  | start b => exact ⟨.nil, b⟩
  | @next x y _ move b ih =>
      obtain ⟨w, hw⟩ := ih
      refine ⟨.snoc w move, ?_⟩
      change max (historyPebblePeak w) (count t y) ≤ K
      omega

private theorem appendFits {m : Bool} {t : BinTree} {K : Nat}
    {a b c : Pebbles t} (ab : Fits m t K a b) (bc : Fits m t K b c) :
    Fits m t K a c := by
  induction bc with
  | start _ => exact ab
  | next _ move bound ih => exact .next ih move bound

private theorem leftMove {m : Bool} {l : BinTree} (r : BinTree)
    (p : Bool) (z : Pebbles r) {x y : Pebbles l} (s : PebbleMove m l x y) :
    PebbleMove m (.node l r) (p, x, z) (p, y, z) :=
  Or.inl ⟨rfl, rfl, s⟩

private theorem rightMove {m : Bool} (l : BinTree) {r : BinTree}
    (p : Bool) (z : Pebbles l) {x y : Pebbles r} (s : PebbleMove m r x y) :
    PebbleMove m (.node l r) (p, z, x) (p, z, y) :=
  Or.inr (Or.inl ⟨rfl, rfl, s⟩)

private theorem leftFits {m : Bool} {l : BinTree} (r : BinTree)
    (p : Bool) (z : Pebbles r) {K B : Nat} {x y : Pebbles l}
    (h : Fits m l K x y) (cap : pebbleBit p + K + count r z ≤ B) :
    Fits m (.node l r) B (p, x, z) (p, y, z) := by
  induction h with
  | start b =>
      apply Fits.start
      change pebbleBit p + count l x + count r z ≤ B
      omega
  | @next u v _ s b ih =>
      apply Fits.next ih (leftMove r p z s)
      change pebbleBit p + count l v + count r z ≤ B
      omega

private theorem rightFits {m : Bool} (l : BinTree) {r : BinTree}
    (p : Bool) (z : Pebbles l) {K B : Nat} {x y : Pebbles r}
    (h : Fits m r K x y) (cap : pebbleBit p + count l z + K ≤ B) :
    Fits m (.node l r) B (p, z, x) (p, z, y) := by
  induction h with
  | start b =>
      apply Fits.start
      change pebbleBit p + count l z + count r x ≤ B
      omega
  | @next u v _ s b ih =>
      apply Fits.next ih (rightMove l p z s)
      change pebbleBit p + count l z + count r v ≤ B
      omega

private def joinCost : Bool → Nat
  | false => 2
  | true => 3

private def treeCost (m : Bool) : BinTree → Nat
  | .leaf => 1
  | .node l r =>
      max (joinCost m)
        (max (max (treeCost m l) (treeCost m r))
             (min (treeCost m l) (treeCost m r) + 1))

private theorem suPositive (t : BinTree) : 1 ≤ su t := by
  induction t with
  | leaf => exact Nat.le_refl 1
  | node l r hl hr =>
      change 1 ≤ (if su l = su r then su l + 1 else max (su l) (su r))
      split <;> omega

private theorem slidingCost (t : BinTree) : treeCost false t = su t := by
  induction t with
  | leaf => rfl
  | node l r hl hr =>
      have pl := suPositive l
      have pr := suPositive r
      change max 2 (max (max (treeCost false l) (treeCost false r))
        (min (treeCost false l) (treeCost false r) + 1)) =
        (if su l = su r then su l + 1 else max (su l) (su r))
      rw [hl, hr]
      split <;> omega

private theorem allocCost (t : BinTree) :
    treeCost true t = (if t = .leaf then 1 else su t + 1) := by
  induction t with
  | leaf => rfl
  | node l r hl hr =>
      have pl := suPositive l
      have pr := suPositive r
      change max 3 (max (max (treeCost true l) (treeCost true r))
        (min (treeCost true l) (treeCost true r) + 1)) =
        (if su l = su r then su l + 1 else max (su l) (su r)) + 1
      rw [hl, hr]
      by_cases el : l = .leaf <;> by_cases er : r = .leaf <;>
        simp [el, er, su] <;> (try split) <;> omega

private def RootBound (m : Bool) (t : BinTree) : Prop :=
  ∀ (K : Nat) (c : Pebbles t),
    Fits m t K (empty t) c → hasRoot t c = true → treeCost m t ≤ K

/-- Both projections fit in `K`. At least one projection has a history
    from empty fitting in `K - 1`, ending at its actual current state. -/
private def ChildBounds (m : Bool) (l r : BinTree) (K : Nat)
    (x : Pebbles l) (y : Pebbles r) : Prop :=
  Fits m l K (empty l) x ∧ Fits m r K (empty r) y ∧
    (Fits m l (K - 1) (empty l) x ∨ Fits m r (K - 1) (empty r) y)

private theorem extendProjection {m : Bool} {t : BinTree} {K : Nat}
    {x y : Pebbles t} (h : Fits m t K (empty t) x)
    (s : x = y ∨ PebbleMove m t x y) (b : count t y ≤ K) :
    Fits m t K (empty t) y := by
  rcases s with e | move
  · subst y
    exact h
  · exact .next h move b

private theorem advanceChildren {m : Bool} {l r : BinTree} {K : Nat}
    {x u : Pebbles l} {y v : Pebbles r}
    (h : ChildBounds m l r K x y)
    (sl : x = u ∨ PebbleMove m l x u)
    (sr : y = v ∨ PebbleMove m r y v)
    (b : count l u + count r v ≤ K) : ChildBounds m l r K u v := by
  obtain ⟨hl, hr, small⟩ := h
  refine ⟨extendProjection hl sl (by omega),
    extendProjection hr sr (by omega), ?_⟩
  by_cases eu : count l u = 0
  · exact Or.inl (emptyOfCountZero l u eu ▸ fitsEmpty m l (K - 1))
  by_cases ev : count r v = 0
  · exact Or.inr (emptyOfCountZero r v ev ▸ fitsEmpty m r (K - 1))
  rcases small with hsmall | hsmall
  · exact Or.inl (extendProjection hsmall sl (by omega))
  · exact Or.inr (extendProjection hsmall sr (by omega))

/-- Before the first parent placement the child invariant persists. Once
    placement proves the bound, arbitrary removals and recomputations preserve it. -/
private theorem nodeInvariant {m : Bool} {l r : BinTree} {K : Nat}
    (il : RootBound m l) (ir : RootBound m r)
    {c : Pebbles (.node l r)}
    (path : Fits m (.node l r) K (empty (.node l r)) c) :
    treeCost m (.node l r) ≤ K ∨
      (c.1 = false ∧ ChildBounds m l r K c.2.1 c.2.2) := by
  induction path with
  | start _ =>
      exact Or.inr ⟨rfl, fitsEmpty m l K, fitsEmpty m r K,
        Or.inl (fitsEmpty m l (K - 1))⟩
  | @next old dst pre move bound ih =>
      rcases ih with doneBound | ⟨off, children⟩
      · exact Or.inl doneBound
      obtain ⟨p, x, y⟩ := old
      obtain ⟨q, u, v⟩ := dst
      change p = false at off
      change pebbleBit q + count l u + count r v ≤ K at bound
      rcases move with ⟨ep, ey, sl⟩ | ⟨ep, ex, sr⟩ |
        ⟨onRoot, _, _, _⟩ | ⟨_, onRoot, xl, yr, rule⟩
      · exact Or.inr ⟨ep.symm.trans off,
          advanceChildren children (Or.inr sl) (Or.inl ey) (by dsimp only; omega)⟩
      · exact Or.inr ⟨ep.symm.trans off,
          advanceChildren children (Or.inl ex) (Or.inr sr) (by dsimp only; omega)⟩
      · cases (off.symm.trans onRoot)
      · left
        change q = true at onRoot
        have before := fitsEnd pre
        change pebbleBit p + count l x + count r y ≤ K at before
        have px := rootCountPositive l x xl
        have py := rootCountPositive r y yr
        have localBound : joinCost m ≤ K := by
          cases m with
          | false =>
              change 2 ≤ K
              omega
          | true =>
              change u = x ∧ v = y at rule
              rw [rule.1, rule.2, onRoot] at bound
              change 1 + count l x + count r y ≤ K at bound
              change 3 ≤ K
              omega
        obtain ⟨hl, hr, small⟩ := children
        have bl := il K x hl xl
        have br := ir K y hr yr
        have bs : min (treeCost m l) (treeCost m r) ≤ K - 1 := by
          rcases small with h | h
          · have b := il (K - 1) x h xl
            omega
          · have b := ir (K - 1) y h yr
            omega
        change max (joinCost m) (max (max (treeCost m l) (treeCost m r))
          (min (treeCost m l) (treeCost m r) + 1)) ≤ K
        omega

private theorem rootBoundAll (m : Bool) (t : BinTree) : RootBound m t := by
  induction t with
  | leaf =>
      intro K c h root
      have b := fitsEnd h
      have p := rootCountPositive .leaf c root
      change 1 ≤ K
      omega
  | node l r il ir =>
      intro K c h root
      rcases nodeInvariant il ir h with b | ⟨off, _⟩
      · exact b
      · change c.1 = true at root
        cases (off.symm.trans root)

private theorem traceCostBound {m : Bool} {t : BinTree} (tr : PebbleTrace m t) :
    treeCost m t ≤ peakPebbles tr :=
  rootBoundAll m t (peakPebbles tr) tr.last
    (historyFits tr.history (Nat.le_refl _)) tr.root

theorem sliding_pebble_lower_bound (t : BinTree) (tr : SlidingTrace t) :
    su t ≤ peakPebbles tr := by
  rw [← slidingCost t]
  exact traceCostBound tr

private theorem dropRootOnly (m : Bool) (t : BinTree) :
    PebbleMove m t (rootOnly t) (empty t) := by
  cases t with
  | leaf =>
      change true ≠ false
      intro h
      cases h
  | node l r =>
      exact Or.inr (Or.inr (Or.inl ⟨rfl, rfl, rfl, rfl⟩))

private theorem slideBoth (l r : BinTree) :
    PebbleMove false (.node l r) (false, rootOnly l, rootOnly r)
      (rootOnly (.node l r)) := by
  refine Or.inr (Or.inr (Or.inr ⟨rfl, rfl, rootOfRootOnly l,
    rootOfRootOnly r, ?_⟩))
  exact ⟨Or.inr (clearRootOnly l).symm, Or.inr (clearRootOnly r).symm⟩

private theorem allocateParent (l r : BinTree) :
    PebbleMove true (.node l r) (false, rootOnly l, rootOnly r)
      (true, rootOnly l, rootOnly r) := by
  exact Or.inr (Or.inr (Or.inr ⟨rfl, rfl, rootOfRootOnly l,
    rootOfRootOnly r, ⟨rfl, rfl⟩⟩))

private def joinHistory (m : Bool) (l r : BinTree) :
    PebbleHistory m (.node l r) (false, rootOnly l, rootOnly r)
      (rootOnly (.node l r)) :=
  match m with
  | false => .snoc .nil (slideBoth l r)
  | true =>
      .snoc
        (.snoc (.snoc .nil (allocateParent l r))
          (leftMove r true (rootOnly r) (dropRootOnly true l)))
        (rightMove l true (empty l) (dropRootOnly true r))

private theorem joinHistoryBound (m : Bool) (l r : BinTree) :
    historyPebblePeak (joinHistory m l r) ≤ joinCost m := by
  cases m with
  | false =>
      change max (0 + count l (rootOnly l) + count r (rootOnly r))
        (count (.node l r) (rootOnly (.node l r))) ≤ 2
      rw [countRootOnly, countRootOnly, countRootOnly]
      decide
  | true =>
      change max
        (max
          (max (0 + count l (rootOnly l) + count r (rootOnly r))
               (1 + count l (rootOnly l) + count r (rootOnly r)))
          (1 + count l (empty l) + count r (rootOnly r)))
        (count (.node l r) (rootOnly (.node l r))) ≤ 3
      simp only [countRootOnly, countEmpty]
      decide

private theorem placeLeaf (m : Bool) :
    PebbleMove m .leaf (empty .leaf) (rootOnly .leaf) := by
  change false ≠ true
  intro h
  cases h

private theorem buildAtCost (m : Bool) (t : BinTree) :
    Fits m t (treeCost m t) (empty t) (rootOnly t) := by
  induction t with
  | leaf =>
      exact .next (fitsEmpty m .leaf 1) (placeLeaf m) (Nat.le_refl 1)
  | node l r il ir =>
      let K := treeCost m (.node l r)
      have budget : K = max (joinCost m)
          (max (max (treeCost m l) (treeCost m r))
               (min (treeCost m l) (treeCost m r) + 1)) := rfl
      have ready : Fits m (.node l r) K (empty (.node l r))
          (false, rootOnly l, rootOnly r) := by
        by_cases order : treeCost m r ≤ treeCost m l
        · apply appendFits (t := .node l r) (b := (false, rootOnly l, empty r))
          · apply leftFits r false (empty r) il
            rw [countEmpty]
            change 0 + treeCost m l + 0 ≤ K
            omega
          · apply rightFits l false (rootOnly l) ir
            rw [countRootOnly]
            change 0 + 1 + treeCost m r ≤ K
            omega
        · apply appendFits (t := .node l r) (b := (false, empty l, rootOnly r))
          · apply rightFits l false (empty l) ir
            rw [countEmpty]
            change 0 + 0 + treeCost m r ≤ K
            omega
          · apply leftFits r false (rootOnly r) il
            rw [countRootOnly]
            change 0 + treeCost m l + 1 ≤ K
            omega
      exact appendFits ready (historyFits (joinHistory m l r)
        (Nat.le_trans (joinHistoryBound m l r) (by omega)))

private theorem attainTreeCost (m : Bool) (t : BinTree) :
    ∃ tr : PebbleTrace m t, peakPebbles tr = treeCost m t := by
  obtain ⟨w, hw⟩ := fitsHistory (buildAtCost m t)
  let tr : PebbleTrace m t := ⟨rootOnly t, w, rootOfRootOnly t⟩
  exact ⟨tr, Nat.le_antisymm hw (traceCostBound tr)⟩

theorem sliding_pebble_achievable (t : BinTree) :
    ∃ tr : SlidingTrace t, peakPebbles tr = su t := by
  obtain ⟨tr, h⟩ := attainTreeCost false t
  exact ⟨tr, h.trans (slidingCost t)⟩

theorem complete_binary_tree_pebble_floor (k b : Nat)
    (tr : SlidingTrace (completeTree k)) :
    (k + 1) * b ≤ peakPebbles tr * b := by
  have h := sliding_pebble_lower_bound (completeTree k) tr
  rw [su_completeTree] at h
  exact Nat.mul_le_mul_right b h

theorem alloc_before_free_pebble_lower_bound (l r : BinTree)
    (tr : AllocTrace (.node l r)) : su (.node l r) + 1 ≤ peakPebbles tr := by
  have h := traceCostBound tr
  rw [allocCost] at h
  exact h

theorem alloc_before_free_complete_tree_floor (k b : Nat)
    (tr : AllocTrace (completeTree (k + 1))) :
    (k + 3) * b ≤ peakPebbles tr * b := by
  have h := alloc_before_free_pebble_lower_bound (completeTree k) (completeTree k) tr
  change su (completeTree (k + 1)) + 1 ≤ peakPebbles tr at h
  rw [su_completeTree] at h
  exact Nat.mul_le_mul_right b (by omega)

theorem alloc_before_free_complete_tree_floor_height {h : Nat} (hh : 1 ≤ h) (b : Nat)
    (tr : AllocTrace (completeTree h)) :
    (h + 2) * b ≤ peakPebbles tr * b := by
  cases h with
  | zero => omega
  | succ k =>
    simpa [Nat.add_assoc] using alloc_before_free_complete_tree_floor k b tr

theorem alloc_before_free_achievable (t : BinTree) :
    ∃ tr : AllocTrace t, peakPebbles tr = (if t = .leaf then 1 else su t + 1) := by
  obtain ⟨tr, h⟩ := attainTreeCost true t
  exact ⟨tr, h.trans (allocCost t)⟩

private def appendHistory {m : Bool} {t : BinTree} {a b c : Pebbles t}
    (ab : PebbleHistory m t a b) : PebbleHistory m t b c → PebbleHistory m t a c
  | .nil => ab
  | .snoc pre s => .snoc (appendHistory ab pre) s

private def leftHistory {m : Bool} {l : BinTree} (r : BinTree)
    (p : Bool) (z : Pebbles r) {x y : Pebbles l} :
    PebbleHistory m l x y → PebbleHistory m (.node l r) (p, x, z) (p, y, z)
  | .nil => .nil
  | .snoc pre s => .snoc (leftHistory r p z pre) (leftMove r p z s)

private def rightHistory {m : Bool} (l : BinTree) {r : BinTree}
    (p : Bool) (z : Pebbles l) {x y : Pebbles r} :
    PebbleHistory m r x y → PebbleHistory m (.node l r) (p, z, x) (p, z, y)
  | .nil => .nil
  | .snoc pre s => .snoc (rightHistory l p z pre) (rightMove l p z s)

/-- Run one layer's schedule in each half, from left to right. -/
private def bothHalves {t : BinTree} {x y : Pebbles t}
    (w : PebbleHistory true t x y) :
    PebbleHistory true (.node t t) (false, x, x) (false, y, y) :=
  appendHistory (leftHistory t false x w) (rightHistory t false y w)

private def leafAllocation :
    PebbleHistory true .leaf (empty .leaf) (rootOnly .leaf) :=
  .snoc .nil (placeLeaf true)

/-- All eight leaf placements precede the first parent allocation.
    Each parent allocation is followed by its two individual child removals. -/
def breadthFirstAllocTraceThree : AllocTrace (completeTree 3) where
  last := rootOnly (completeTree 3)
  history :=
    appendHistory (bothHalves (bothHalves (bothHalves leafAllocation)))
      (appendHistory (bothHalves (bothHalves (joinHistory true .leaf .leaf)))
        (appendHistory (bothHalves (joinHistory true (completeTree 1) (completeTree 1)))
          (joinHistory true (completeTree 2) (completeTree 2))))
  root := rootOfRootOnly (completeTree 3)

theorem bfs_vs_sethi_ullman_gap_witness :
    su (completeTree 3) = 4 ∧
    (∃ s : SlidingTrace (completeTree 3), peakPebbles s = 4 ∧
      ∀ tr : SlidingTrace (completeTree 3), 4 ≤ peakPebbles tr) ∧
    (∃ a : AllocTrace (completeTree 3), peakPebbles a = 5 ∧
      ∀ tr : AllocTrace (completeTree 3), 5 ≤ peakPebbles tr) ∧
    peakPebbles breadthFirstAllocTraceThree = 9 ∧ 5 < 9 ∧ 4 < 8 := by
  obtain ⟨s, hs⟩ := sliding_pebble_achievable (completeTree 3)
  obtain ⟨a, ha⟩ := alloc_before_free_achievable (completeTree 3)
  refine ⟨rfl, ⟨s, hs, ?_⟩, ⟨a, ha, ?_⟩, rfl, by decide, by decide⟩
  · intro tr
    exact sliding_pebble_lower_bound (completeTree 3) tr
  · intro tr
    exact alloc_before_free_pebble_lower_bound (completeTree 2) (completeTree 2) tr

#print axioms su_completeTree
#print axioms sliding_pebble_lower_bound
#print axioms sliding_pebble_achievable
#print axioms complete_binary_tree_pebble_floor
#print axioms alloc_before_free_pebble_lower_bound
#print axioms alloc_before_free_complete_tree_floor
#print axioms alloc_before_free_complete_tree_floor_height
#print axioms alloc_before_free_achievable
#print axioms bfs_vs_sethi_ullman_gap_witness


#print axioms row_reduction_pass2_reread_lower_bound
#print axioms row_reduction_total_io_lower_bound
#print axioms multi_barrier_row_io_lower_bound
#print axioms multi_row_reduction_io_lower_bound
#print axioms streaming_one_pass_witness
#print axioms two_pass_strict_lift_witness
#print axioms scalar_loss_vs_vector_norm_separation
#print axioms unfused_cut_materialization_lower_bound
#print axioms fused_cut_spill_lower_bound
#print axioms fusion_savings_ceiling
#print axioms min_cut_schedule_lower_bound
#print axioms multi_cut_disjoint_spill_lower_bound
#print axioms fused_cut_spill_witness
#print axioms unfused_vs_fused_strict_gap
#print axioms node_with_parents_le_peakLive
#print axioms prefix_cut_le_peakLive
#print axioms order_independent_min_cut_liveness_bound

end PerfRuler.FusionLiveness
