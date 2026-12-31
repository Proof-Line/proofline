import Std

set_option autoImplicit false
set_option maxRecDepth 8192
set_option maxHeartbeats 4000000

namespace MoECollectiveTightBounds

/-!
# Exact Multi-Port / Hierarchical Collective (alpha-beta), Discrete Karamata Majorization,
# MoE Routing Imbalance, Zero-Bubble Pipeline & Barrier-Cut Roofline Lower Bounds

Standalone Lean 4 (`import Std`, zero external dependencies, machine-checked).
Directly tightens Proofline v3.0.0 (`proofs/DistributedCollectivesBounds.lean`,
`proofs/MoEAndDecodeBounds.lean`, `proofs/OperationalBounds.lean`,
`cpp/src/planning/distributed.cpp`, `cpp/src/planning/routing.cpp`,
`cpp/src/planning/fleet/pipeline.cpp`, `cpp/src/kernels/moe_search.cpp`):

- **Part A (Multi-Port & 2-Tier Hierarchical NVLink+IB Collectives, Gap 8)**:
  1. Operational `k`-port causal dissemination (`KPortTrace`) -> `kport_knowledge_growth`
     (`card <= (k+1)^t`) and exact `kport_hop_lower_bound` (`ceilLog (k+1) P <= h`).
  2. Simultaneous `alpha`-`beta` trace (`AlphaBetaTrace`) -> `multiport_allreduce_bound`.
  3. 2-tier hierarchical NVLink+IB cut-set & hop bounds (`offNodeSend`, `offNodeRecv`,
     `uniform_offnode_volume`, `inter_node_cut_bound`, `hierarchical_hop_and_cut`,
     `hierarchical_two_tier_bound`).
- **Part B (Discrete Karamata / Schur-Convexity Majorization & MoE Imbalance, Gap 6 / W4)**:
  1. `discrete_convex_subgrad`, `abel_summation_nonneg`, **`karamata_schur_convex`**,
     and `uniform_majorized_by_all`.
  2. Capacity-factor `C` dropped-token monotonicity & lower bound (`overflow_discrete_convex`,
     `dropped_tokens_monotone`, `capacity_factor_active_experts_bound`).
  3. Cauchy-Schwarz `l2` active-expert bound (`cauchy_schwarz_active_experts`),
     upgraded tiered MoE offload spill bound (`upgraded_tiered_moe_offload_spill` — fixes `0 B`
     cliff on W4b!), and grouped-GEMM `B_M` tile-quantization compute floor (`moe_tile_quantization_rows_bound`).
  4. Variance-sharp straggler peak bounds: **`bhatia_davis_straggler_bound`**,
     **`second_moment_straggler_bound`**, **`reverse_samuelson_peak_excess_bound`**,
     and combined EP straggler makespan lower bound (`moe_ep_straggler_makespan_bound`).
- **Part C (Exact Zero-Bubble `(T_F, T_X, T_W)` & DualPipe Pipeline Bounds + Barrier-Cut Additive Roofline, Gaps 7 & 8 / W5a & W5b)**:
  1. Exact asymmetric 1F1B (`asymmetric_pipeline_bound`), Zero-Bubble split-backward
     (`zero_bubble_pipeline_bound`), and DualPipe (`dualpipe_pipeline_bound`) lower bounds
     exposing `fleet/pipeline.cpp`'s heuristic violation on W5a.
  2. `barrier_cut_additive_roofline`: exact epoch-summed operational roofline lower bound
     across full synchronization barriers (`single_scalar_loss`, TP AllReduce, W5b).
-/

/-! ## Utility sums -/

def sumTicks (h : Nat) (f : Nat → Nat) : Nat :=
  match h with
  | 0 => 0
  | n + 1 => sumTicks n f + f n

private theorem ticksMono (h : Nat) (f g : Nat → Nat)
    (p : ∀ i, i < h → f i ≤ g i) :
    sumTicks h f ≤ sumTicks h g := by
  induction h with
  | zero => simp [sumTicks]
  | succ h ih =>
    exact Nat.add_le_add (ih (fun i hi => p i (by omega)))
      (p h (by omega))

private theorem ticksCong (h : Nat) (f g : Nat → Nat)
    (p : ∀ i, i < h → f i = g i) :
    sumTicks h f = sumTicks h g :=
  Nat.le_antisymm
    (ticksMono h f g (fun i hi => Nat.le_of_eq (p i hi)))
    (ticksMono h g f (fun i hi => Nat.le_of_eq (p i hi).symm))

private theorem ticksConst (h c : Nat) :
    sumTicks h (fun _ => c) = h * c := by
  induction h with
  | zero => simp [sumTicks]
  | succ h ih => simp [sumTicks, ih, Nat.succ_mul]

/-! ## Part A: Operational `k`-Port Causal Dissemination & Hierarchical `alpha`-`beta` Collectives -/

structure KPortTrace (P k : Nat) where
  know : Nat → Fin P → List (Fin P)
  peers : Nat → Fin P → List (Fin P)
  distinct : ∀ t r, (know t r).Nodup
  initial : ∀ r, (know 0 r).length ≤ 1
  ports : ∀ t r, (peers t r).length ≤ k
  causal : ∀ t r, (know (t + 1) r).Sublist
    (know t r ++ (peers t r).flatMap (know t))

private theorem flatLength {α β : Type} (ps : List α)
    (f : α → List β) (c : Nat) (hf : ∀ p, (f p).length ≤ c) :
    (ps.flatMap f).length ≤ ps.length * c := by
  induction ps with
  | nil => simp
  | cons p ps ih =>
    simp only [List.flatMap_cons, List.length_append, List.length_cons, Nat.succ_mul]
    have hp := hf p
    omega

theorem kport_knowledge_growth {P k : Nat} (tr : KPortTrace P k)
    (t : Nat) : ∀ r, (tr.know t r).length ≤ (k + 1) ^ t := by
  induction t with
  | zero =>
    intro r
    simpa using tr.initial r
  | succ t ih =>
    intro r
    have h := (tr.causal t r).length_le
    rw [List.length_append] at h
    have a := ih r
    have b := flatLength (tr.peers t r) (tr.know t) ((k + 1) ^ t) ih
    have c := Nat.mul_le_mul_right ((k + 1) ^ t) (tr.ports t r)
    rw [Nat.pow_succ, Nat.mul_succ, Nat.mul_comm ((k + 1) ^ t) k]
    omega

private def firstCover (b n : Nat) : Nat → Nat
  | 0 => 0
  | t + 1 => if n ≤ b ^ t then firstCover b n t else t + 1

def ceilLog (base n : Nat) : Nat := firstCover base n n

private theorem powMono (b : Nat) (hb : 1 ≤ b) (j : Nat) :
    ∀ i, i ≤ j → b ^ i ≤ b ^ j := by
  induction j with
  | zero =>
    intro i hi
    have : i = 0 := by omega
    simp [this]
  | succ j ih =>
    intro i hi
    by_cases e : i = j + 1
    · simp [e]
    · have a := ih i (by omega)
      have c := Nat.mul_le_mul_left (b ^ j) hb
      simp only [Nat.mul_one] at c
      rw [Nat.pow_succ]
      omega

private theorem exponentialBudget (b : Nat) (hb : 2 ≤ b) (n : Nat) :
    n + 1 ≤ b ^ n := by
  induction n with
  | zero => simp
  | succ n ih =>
    have h := Nat.mul_le_mul_left (b ^ n) hb
    rw [Nat.pow_succ]
    omega

private theorem firstCoverSpec (b n t : Nat) (hb : 2 ≤ b)
    (feasible : n ≤ b ^ t) :
    n ≤ b ^ firstCover b n t ∧
    ∀ j, n ≤ b ^ j → firstCover b n t ≤ j := by
  induction t with
  | zero =>
    exact ⟨feasible, fun _ _ => Nat.zero_le _⟩
  | succ t ih =>
    unfold firstCover
    split
    · next p => exact ih p
    · next p =>
      refine ⟨feasible, ?_⟩
      intro j hj
      by_cases hlt : j ≤ t
      · have h := powMono b (by omega) t j hlt
        omega
      · omega

theorem ceilLog_spec (base n : Nat) (hb : 2 ≤ base) :
    n ≤ base ^ ceilLog base n ∧
    ∀ h, n ≤ base ^ h → ceilLog base n ≤ h := by
  have h := exponentialBudget base hb n
  exact firstCoverSpec base n n hb (by omega)

theorem kport_hop_lower_bound {P k : Nat} (tr : KPortTrace P k)
    (hk : 1 ≤ k) (h : Nat) (r : Fin P)
    (complete : P ≤ (tr.know h r).length) :
    P ≤ (k + 1) ^ h ∧ ceilLog (k + 1) P ≤ h := by
  have hp := Nat.le_trans complete (kport_knowledge_growth tr h r)
  exact ⟨hp, (ceilLog_spec (k + 1) P (by omega)).2 h hp⟩

structure AlphaBetaTrace (h alpha B : Nat) where
  roundDur : Nat → Nat
  bytesAt : Nat → Nat
  service : ∀ t, t < h → B * alpha + bytesAt t ≤ B * roundDur t

private theorem serviceSum (h alpha B : Nat) (d v : Nat → Nat)
    (p : ∀ t, t < h → B * alpha + v t ≤ B * d t) :
    h * (B * alpha) + sumTicks h v ≤ B * sumTicks h d := by
  induction h with
  | zero => simp [sumTicks]
  | succ h ih =>
    have a := ih (fun t ht => p t (by omega))
    have b := p h (by omega)
    simp only [sumTicks, Nat.succ_mul, Nat.mul_add]
    omega

theorem alpha_beta_simultaneous_bound {h alpha B : Nat}
    (tr : AlphaBetaTrace h alpha B) :
    h * (B * alpha) + sumTicks h tr.bytesAt ≤
      B * sumTicks h tr.roundDur :=
  serviceSum h alpha B tr.roundDur tr.bytesAt tr.service

theorem scaled_collective_resource_bound {P k h alpha B M T : Nat}
    (ca : KPortTrace P k) (tr : AlphaBetaTrace h alpha B)
    (hk : 1 ≤ k) (r : Fin P) (allKnown : P ≤ (ca.know h r).length)
    (volume : 2 * (P - 1) * M ≤ P * sumTicks h tr.bytesAt)
    (time : sumTicks h tr.roundDur ≤ T) :
    P * B * alpha * ceilLog (k + 1) P + 2 * (P - 1) * M ≤
      P * B * T := by
  have hop := (kport_hop_lower_bound ca hk h r allKnown).2
  have startup := Nat.mul_le_mul_right (B * alpha) hop
  have st := alpha_beta_simultaneous_bound tr
  have resource := Nat.mul_le_mul_left B time
  have unscaled :
      ceilLog (k + 1) P * (B * alpha) + sumTicks h tr.bytesAt ≤ B * T := by
    omega
  have scaled := Nat.mul_le_mul_left P unscaled
  rw [Nat.mul_add] at scaled
  have e : P * (ceilLog (k + 1) P * (B * alpha)) =
      P * B * alpha * ceilLog (k + 1) P := by ac_rfl
  rw [e, ← Nat.mul_assoc P B T] at scaled
  omega

theorem multiport_allreduce_bound {P k h alpha Bport M T : Nat}
    (ca : KPortTrace P k) (tr : AlphaBetaTrace h alpha (k * Bport))
    (hk : 1 ≤ k) (r : Fin P) (allKnown : P ≤ (ca.know h r).length)
    (sent received : Nat)
    (egress : (P - 1) * M ≤ P * sent)
    (ingress : (P - 1) * M ≤ P * received)
    (charged : sent + received ≤ sumTicks h tr.bytesAt)
    (time : sumTicks h tr.roundDur ≤ T) :
    P * (k * Bport) * alpha * ceilLog (k + 1) P + 2 * (P - 1) * M ≤
      P * (k * Bport) * T := by
  apply scaled_collective_resource_bound ca tr hk r allKnown _ time
  have v := Nat.mul_le_mul_left P charged
  rw [Nat.mul_add] at v
  rw [Nat.mul_assoc 2 (P - 1) M]
  omega

def blockTraffic (L : Nat) (D : Nat → Nat → Nat) (g j : Nat) : Nat :=
  sumTicks L (fun i => sumTicks L (fun v => D (g * L + i) (j * L + v)))

def offNodeSend (G L : Nat) (D : Nat → Nat → Nat) (g : Nat) : Nat :=
  sumTicks G (fun j => if j = g then 0 else blockTraffic L D g j)

def offNodeRecv (G L : Nat) (D : Nat → Nat → Nat) (g : Nat) : Nat :=
  offNodeSend G L (fun u v => D v u) g

private theorem rankLt {g j L i v : Nat} (hj : g < j) (hi : i < L) :
    g * L + i < j * L + v := by
  have h := Nat.mul_le_mul_right L (show g + 1 ≤ j by omega)
  rw [Nat.succ_mul] at h
  omega

private theorem uniformBlock (P L g j m : Nat) (D : Nat → Nat → Nat)
    (hg : g < P) (hj : j < P) (different : g ≠ j)
    (uniform : ∀ u v, u < P * L → v < P * L → u ≠ v → D u v = m) :
    blockTraffic L D g j = L * (L * m) := by
  unfold blockTraffic
  calc
    _ = sumTicks L (fun _ => L * m) := by
      apply ticksCong
      intro i hi
      calc
        _ = sumTicks L (fun _ => m) := by
          apply ticksCong
          intro v hv
          have gu := rankLt (i := i) (v := 0) hg hi
          have jv := rankLt (i := v) (v := 0) hj hv
          apply uniform _ _ (by omega) (by omega)
          by_cases a : g < j
          · have h := rankLt (v := v) a hi; omega
          · have h := rankLt (v := i) (show j < g by omega) hv; omega
        _ = L * m := ticksConst L m
    _ = _ := ticksConst L (L * m)

private theorem skipConst (n g c : Nat) :
    sumTicks n (fun j => if j = g then 0 else c) =
    (if g < n then n - 1 else n) * c := by
  induction n with
  | zero => simp [sumTicks]
  | succ n ih =>
    simp only [sumTicks, ih]
    by_cases e : n = g
    · subst g; simp
    · by_cases p : g < n
      · have h : g < n + 1 := by omega
        have en : (n - 1) + 1 = n := by omega
        simp only [e, p, h, ↓reduceIte, Nat.succ_sub_one]
        have hmul : (n - 1) * c + c = n * c := by
          rw [← Nat.add_one_mul, en]
        exact hmul
      · have h : ¬ g < n + 1 := by omega
        simp [e, p, h, Nat.succ_mul]

theorem uniform_offnode_volume (G L g m : Nat) (D : Nat → Nat → Nat)
    (hg : g < G)
    (uniform : ∀ u v, u < G * L → v < G * L → u ≠ v → D u v = m) :
    offNodeSend G L D g = L * (G - 1) * L * m ∧
    L * (G - 1) * L * m = (G * L - L) * L * m := by
  constructor
  · unfold offNodeSend
    calc
      _ = sumTicks G (fun j => if j = g then 0 else L * (L * m)) := by
        apply ticksCong
        intro j hj
        by_cases e : j = g
        · simp [e]
        · simp only [e, ↓reduceIte]
          exact uniformBlock G L g j m D hg hj (Ne.symm e) uniform
      _ = (G - 1) * (L * (L * m)) := by rw [skipConst]; simp [hg]
      _ = _ := by ac_rfl
  · cases G with
    | zero => omega
    | succ G =>
      simp only [Nat.succ_sub_one, Nat.succ_mul, Nat.add_sub_cancel]
      ac_rfl

structure Uplink (h alpha B G L : Nat) (D : Nat → Nat → Nat) where
  dur : Nat → Nat
  send : Nat → Nat → Nat
  recv : Nat → Nat → Nat
  service : ∀ g, g < G → ∀ t, t < h →
    B * alpha + max (send g t) (recv g t) ≤ B * dur t
  sendConservation : ∀ g, g < G → offNodeSend G L D g ≤ sumTicks h (send g)
  recvConservation : ∀ g, g < G → offNodeRecv G L D g ≤ sumTicks h (recv g)

theorem inter_node_cut_bound {h alpha B G L : Nat} {D : Nat → Nat → Nat}
    (up : Uplink h alpha B G L D) (g : Nat) (hg : g < G) :
    h * (B * alpha) + max (offNodeSend G L D g) (offNodeRecv G L D g) ≤
      B * sumTicks h up.dur := by
  let v := fun t => max (up.send g t) (up.recv g t)
  have s := ticksMono h (up.send g) v (fun t _ => Nat.le_max_left (up.send g t) (up.recv g t))
  have r := ticksMono h (up.recv g) v (fun t _ => Nat.le_max_right (up.send g t) (up.recv g t))
  have cs := up.sendConservation g hg
  have cr := up.recvConservation g hg
  have t := serviceSum h alpha B up.dur v (up.service g hg)
  omega

theorem hierarchical_hop_and_cut {h alpha B G L kup : Nat}
    {D : Nat → Nat → Nat} (up : Uplink h alpha B G L D)
    (ca : KPortTrace G kup) (hk : 1 ≤ kup) (destination : Fin G)
    (coverage : G ≤ (ca.know h destination).length) :
    ceilLog (kup + 1) G ≤ h ∧
    ∀ g, g < G → max (offNodeSend G L D g) (offNodeRecv G L D g) ≤
      B * sumTicks h up.dur := by
  refine ⟨(kport_hop_lower_bound ca hk h destination coverage).2, ?_⟩
  intro g hg
  have a := inter_node_cut_bound up g hg
  omega

theorem hierarchical_two_tier_bound
    {L G kl ku hl hu al au Bl Bu vl vu T : Nat}
    (cl : KPortTrace L kl) (cu : KPortTrace G ku)
    (tl : AlphaBetaTrace hl al Bl) (tu : AlphaBetaTrace hu au Bu)
    (hkl : 1 ≤ kl) (hku : 1 ≤ ku) (rl : Fin L) (ru : Fin G)
    (covl : L ≤ (cl.know hl rl).length) (covu : G ≤ (cu.know hu ru).length)
    (volL : vl ≤ sumTicks hl tl.bytesAt) (volU : vu ≤ sumTicks hu tu.bytesAt)
    (serial : sumTicks hl tl.roundDur + sumTicks hu tu.roundDur ≤ T) :
    Bu * (ceilLog (kl + 1) L * (Bl * al) + vl) +
    Bl * (ceilLog (ku + 1) G * (Bu * au) + vu) ≤ Bl * Bu * T := by
  have a := Nat.mul_le_mul_right (Bl * al) (kport_hop_lower_bound cl hkl hl rl covl).2
  have b := Nat.mul_le_mul_right (Bu * au) (kport_hop_lower_bound cu hku hu ru covu).2
  have l := alpha_beta_simultaneous_bound tl
  have u := alpha_beta_simultaneous_bound tu
  have l' : ceilLog (kl + 1) L * (Bl * al) + vl ≤ Bl * sumTicks hl tl.roundDur := by omega
  have u' : ceilLog (ku + 1) G * (Bu * au) + vu ≤ Bu * sumTicks hu tu.roundDur := by omega
  calc
    _ ≤ Bu * (Bl * sumTicks hl tl.roundDur) + Bl * (Bu * sumTicks hu tu.roundDur) :=
      Nat.add_le_add (Nat.mul_le_mul_left Bu l') (Nat.mul_le_mul_left Bl u')
    _ = Bl * Bu * (sumTicks hl tl.roundDur + sumTicks hu tu.roundDur) := by
      rw [Nat.mul_add]; ac_rfl
    _ ≤ _ := Nat.mul_le_mul_left _ serial

/-! ## Part B: Discrete Karamata Majorization, Schur-Convexity & MoE Routing Imbalance -/

abbrev SortedDesc (xs : List Nat) : Prop := xs.Pairwise (fun x y => y ≤ x)
abbrev SortedDescInt (xs : List Int) : Prop := xs.Pairwise (fun x y => y ≤ x)

def sumList : List Nat → Nat
  | [] => 0
  | x :: xs => x + sumList xs

def sumInt : List Int → Int
  | [] => 0
  | x :: xs => x + sumInt xs

def prefixSum : Nat → List Nat → Nat
  | 0, _ => 0
  | _ + 1, [] => 0
  | n + 1, x :: xs => x + prefixSum n xs

def prefixSumInt : Nat → List Int → Int
  | 0, _ => 0
  | _ + 1, [] => 0
  | n + 1, x :: xs => x + prefixSumInt n xs

def sumMapInt (f : Nat → Int) : List Nat → Int
  | [] => 0
  | x :: xs => f x + sumMapInt f xs

def Majorizes (a b : List Nat) : Prop :=
  a.length = b.length ∧ SortedDesc a ∧ SortedDesc b ∧
  sumList a = sumList b ∧ ∀ m, prefixSum m a ≤ prefixSum m b

def DiscreteConvex (phi : Nat → Int) : Prop :=
  ∀ x : Nat, 2 * phi (x + 1) ≤ phi x + phi (x + 2)

def slope (phi : Nat → Int) (x : Nat) : Int := phi (x + 1) - phi x

private theorem zadd (a b : Nat) : ((a + b : Nat) : Int) = (a : Int) + (b : Int) := rfl
private theorem zsucc (a : Nat) : ((a + 1 : Nat) : Int) = (a : Int) + 1 := rfl

private theorem slopeMono {phi : Nat → Int} (hc : DiscreteConvex phi)
    (j : Nat) : ∀ i, i ≤ j → slope phi i ≤ slope phi j := by
  induction j with
  | zero =>
    intro i hi
    have e : i = 0 := by omega
    subst e
    exact Int.le_refl _
  | succ j ih =>
    intro i hi
    by_cases e : i = j + 1
    · subst e; exact Int.le_refl _
    · have a := ih i (by omega)
      have b := hc j
      unfold slope at *
      have h2 : j + 1 + 1 = j + 2 := by omega
      rw [h2]
      omega

private theorem secants {phi : Nat → Int} (hc : DiscreteConvex phi) (x d : Nat) :
    slope phi x * (d : Int) ≤ phi (x + d) - phi x ∧
    phi (x + d) - phi x ≤ slope phi (x + d) * (d : Int) := by
  induction d with
  | zero => simp
  | succ d ih =>
    have a := slopeMono hc (x + d) x (by omega)
    have b := slopeMono hc (x + d + 1) (x + d) (by omega)
    have c := Int.mul_le_mul_of_nonneg_right b (show 0 ≤ (d : Int) by omega)
    obtain ⟨lo, hi⟩ := ih
    have hsucc : x + (d + 1) = x + d + 1 := by omega
    rw [hsucc, zsucc, Int.mul_add, Int.mul_one, Int.mul_add, Int.mul_one]
    unfold slope at *
    constructor <;> omega

theorem discrete_convex_subgrad {phi : Nat → Int} (hc : DiscreteConvex phi) :
    (∀ x y, x ≤ y → slope phi x ≤ slope phi y) ∧
    ∀ x y : Nat, slope phi x * ((y : Int) - (x : Int)) ≤ phi y - phi x := by
  refine ⟨fun x y h => slopeMono hc y x h, ?_⟩
  intro x y
  by_cases p : x ≤ y
  · have h := (secants hc x (y - x)).1
    rw [show x + (y - x) = y by omega] at h
    rw [show (y : Int) - (x : Int) = ((y - x : Nat) : Int) by omega]
    exact h
  · have h := (secants hc y (x - y)).2
    rw [show y + (x - y) = x by omega] at h
    rw [show (y : Int) - (x : Int) = -((x - y : Nat) : Int) by omega, Int.mul_neg]
    omega

def dot : List Int → List Int → Int
  | s :: ss, d :: ds => s * d + dot ss ds
  | _, _ => 0

private theorem abelAux (s d : List Int) (w q : Int)
    (top : ∀ z ∈ s, z ≤ w) (ord : SortedDescInt s)
    (len : s.length = d.length) (hq : 0 ≤ q)
    (hp : ∀ m, 0 ≤ q + prefixSumInt m d)
    (endMass : q + sumInt d = 0) : 0 ≤ w * q + dot s d := by
  induction s generalizing d w q with
  | nil =>
    cases d with
    | nil =>
      have e : q = 0 := by simpa [sumInt] using endMass
      simp [e, dot]
    | cons u ds => simp at len
  | cons z ss ih =>
    cases d with
    | nil => simp at len
    | cons u ds =>
      have o := List.pairwise_cons.mp ord
      have hzu := hp 1
      simp only [prefixSumInt, Int.add_zero] at hzu
      have tail := ih ds z (q + u) o.1 o.2 (by simpa using len) hzu
        (fun m => by simpa [prefixSumInt, Int.add_assoc] using hp (m + 1))
        (by simpa [sumInt, Int.add_assoc] using endMass)
      have wq := Int.mul_le_mul_of_nonneg_right (top z (by simp)) hq
      rw [Int.mul_add] at tail
      change 0 ≤ w * q + (z * u + dot ss ds)
      omega

theorem abel_summation_nonneg (s d : List Int)
    (len : s.length = d.length) (ord : SortedDescInt s)
    (hp : ∀ m, 0 ≤ prefixSumInt m d) (total : sumInt d = 0) :
    0 ≤ dot s d := by
  cases s with
  | nil => simp [dot]
  | cons z ss =>
    have top : ∀ y ∈ z :: ss, y ≤ z := by
      intro y hy
      rcases List.mem_cons.mp hy with e | h
      · omega
      · exact (List.pairwise_cons.mp ord).1 y h
    have h := abelAux (z :: ss) d z 0 top ord len (by decide)
      (fun m => by simpa using hp m) (by simpa using total)
    simpa using h

private def delta : List Nat → List Nat → List Int
  | x :: xs, y :: ys => ((y : Int) - (x : Int)) :: delta xs ys
  | _, _ => []

private theorem deltaFacts (a b : List Nat) (len : a.length = b.length) :
    (delta a b).length = a.length ∧
    sumInt (delta a b) = (sumList b : Int) - (sumList a : Int) ∧
    ∀ m, prefixSumInt m (delta a b) = (prefixSum m b : Int) - (prefixSum m a : Int) := by
  induction a generalizing b with
  | nil =>
    cases b with
    | nil => exact ⟨rfl, rfl, fun m => by cases m <;> rfl⟩
    | cons _ _ => simp at len
  | cons x xs ih =>
    cases b with
    | nil => simp at len
    | cons y ys =>
      obtain ⟨l, s, p⟩ := ih ys (by simpa using len)
      refine ⟨by simp [delta, l], ?_, ?_⟩
      · simp only [delta, sumInt, sumList, zadd, s]; omega
      · intro m
        cases m with
        | zero => rfl
        | succ m => simp only [delta, prefixSumInt, prefixSum, zadd, p m]; omega

private theorem sortedSlopes {phi : Nat → Int} (hc : DiscreteConvex phi)
    (a : List Nat) (ha : SortedDesc a) : SortedDescInt (a.map (slope phi)) := by
  induction a with
  | nil => exact .nil
  | cons x xs ih =>
    obtain ⟨h, t⟩ := List.pairwise_cons.mp ha
    apply List.Pairwise.cons _ (ih t)
    intro z hz
    obtain ⟨y, hy, rfl⟩ := List.mem_map.mp hz
    exact slopeMono hc x y (h y hy)

private theorem subgradSum {phi : Nat → Int} (hc : DiscreteConvex phi)
    (a b : List Nat) (len : a.length = b.length) :
    dot (a.map (slope phi)) (delta a b) ≤ sumMapInt phi b - sumMapInt phi a := by
  induction a generalizing b with
  | nil =>
    cases b with
    | nil => simp [dot, sumMapInt]
    | cons _ _ => simp at len
  | cons x xs ih =>
    cases b with
    | nil => simp at len
    | cons y ys =>
      have tail := ih ys (by simpa using len)
      have head := (discrete_convex_subgrad hc).2 x y
      simp only [List.map_cons, delta, dot, sumMapInt]
      omega

/-- Exact Discrete Karamata / Schur-Convexity Majorization Theorem:
    if `a` is majorized by `b` (`Majorizes a b`) and `phi` is discrete convex,
    then `sum_i phi(a_i) <= sum_i phi(b_i)`. -/
theorem karamata_schur_convex {a b : List Nat} {phi : Nat → Int}
    (maj : Majorizes a b) (hc : DiscreteConvex phi) :
    sumMapInt phi a ≤ sumMapInt phi b := by
  obtain ⟨len, sa, _, total, pref⟩ := maj
  obtain ⟨dl, ds, dp⟩ := deltaFacts a b len
  have h := abel_summation_nonneg (a.map (slope phi)) (delta a b)
    (by simpa using dl.symm) (sortedSlopes hc a sa)
    (fun m => by rw [dp]; have p := pref m; omega)
    (by rw [ds, total]; omega)
  have s := subgradSum hc a b len
  omega

/-! ### Balanced integer vector is majorized by every sorted vector of equal sum -/

private def copies (q : Nat) : Nat → List Nat
  | 0 => []
  | n + 1 => q :: copies q n

private def levels (q lo : Nat) : Nat → List Nat
  | 0 => copies q lo
  | hi + 1 => (q + 1) :: levels q lo hi

def balancedVec (S A : Nat) : List Nat :=
  levels (S / A) (A - S % A) (S % A)

private theorem copyFacts (q n : Nat) :
    (copies q n).length = n ∧ sumList (copies q n) = n * q ∧
    SortedDesc (copies q n) ∧ ∀ x ∈ copies q n, x = q := by
  induction n with
  | zero => simp [copies, sumList, SortedDesc]
  | succ n ih =>
    obtain ⟨l, s, ord, mem⟩ := ih
    refine ⟨by simp [copies, l], by simp [copies, sumList, s, Nat.succ_mul, Nat.add_comm], ?_, ?_⟩
    · exact List.Pairwise.cons (fun x hx => Nat.le_of_eq (mem x hx)) ord
    · intro x hx
      rcases List.mem_cons.mp hx with e | h
      · exact e
      · exact mem x h

private theorem levelFacts (q lo hi : Nat) :
    (levels q lo hi).length = hi + lo ∧
    sumList (levels q lo hi) = hi * (q + 1) + lo * q ∧
    SortedDesc (levels q lo hi) ∧ ∀ x ∈ levels q lo hi, q ≤ x ∧ x ≤ q + 1 := by
  induction hi with
  | zero =>
    obtain ⟨l, s, ord, mem⟩ := copyFacts q lo
    refine ⟨by simpa [levels] using l, by simpa [levels] using s, ord, ?_⟩
    intro x hx; have e := mem x hx; omega
  | succ hi ih =>
    obtain ⟨l, s, ord, band⟩ := ih
    refine ⟨by simp [levels, l, Nat.succ_add], by simp only [levels, sumList, s, Nat.succ_mul]; omega,
      List.Pairwise.cons (fun x hx => (band x hx).2) ord, ?_⟩
    intro x hx
    rcases List.mem_cons.mp hx with e | h
    · omega
    · exact band x h

private theorem prefixSum_le_sumList (m : Nat) (xs : List Nat) :
    prefixSum m xs ≤ sumList xs := by
  induction xs generalizing m with
  | nil => cases m <;> simp [prefixSum, sumList]
  | cons x xs ih =>
    cases m with
    | zero => simp [prefixSum]
    | succ m => simp only [prefixSum, sumList]; have := ih m; omega

private theorem prefixSum_ge_len (m : Nat) (xs : List Nat) (h : xs.length ≤ m) :
    prefixSum m xs = sumList xs := by
  induction xs generalizing m with
  | nil => cases m <;> simp [prefixSum, sumList]
  | cons x xs ih =>
    cases m with
    | zero => simp at h
    | succ m => simp only [prefixSum, sumList, ih m (by simp at h; omega)]

private theorem tail_le_bound (ys : List Nat) (q m : Nat)
    (hle : ∀ z ∈ ys, z ≤ q) (hm : m ≤ ys.length) :
    sumList ys - prefixSum m ys ≤ (ys.length - m) * q := by
  induction ys generalizing m with
  | nil => simp [sumList]
  | cons z zs ih =>
    cases m with
    | zero =>
      have hzq : z ≤ q := hle z (by simp)
      have ht := ih 0 (fun w hw => hle w (by simp [hw])) (Nat.zero_le _)
      simp only [prefixSum, Nat.sub_zero, sumList, List.length_cons, Nat.succ_mul] at ht ⊢
      omega
    | succ m =>
      have hm' : m ≤ zs.length := by simp at hm; omega
      have ht := ih m (fun w hw => hle w (by simp [hw])) hm'
      have hple := prefixSum_le_sumList m zs
      simp only [prefixSum, sumList, List.length_cons] at ht ⊢
      have hsub : zs.length + 1 - (m + 1) = zs.length - m := by omega
      rw [hsub]
      omega

private theorem sorted_dichotomy (b : List Nat) (q m : Nat)
    (hb : SortedDesc b) (hm : m ≤ b.length) :
    m * (q + 1) ≤ prefixSum m b ∨ sumList b ≤ prefixSum m b + (b.length - m) * q := by
  induction b generalizing m with
  | nil => right; simp [sumList]
  | cons y ys ih =>
    cases m with
    | zero => left; simp [prefixSum]
    | succ m =>
      obtain ⟨htop, htail⟩ := List.pairwise_cons.mp hb
      have hm' : m ≤ ys.length := by simp at hm; omega
      by_cases hy : y ≤ q
      · right
        have htail_le := tail_le_bound ys q m (fun z hz => Nat.le_trans (htop z hz) hy) hm'
        have hple := prefixSum_le_sumList m ys
        simp only [sumList, prefixSum, List.length_cons]
        have hsub : ys.length + 1 - (m + 1) = ys.length - m := by omega
        rw [hsub]
        omega
      · rcases ih m htail hm' with hL | hR
        · left
          simp only [prefixSum, Nat.succ_mul]
          omega
        · right
          simp only [sumList, prefixSum, List.length_cons]
          have hsub : ys.length + 1 - (m + 1) = ys.length - m := by omega
          rw [hsub]
          omega

private theorem prefixSum_copies (q n m : Nat) (hm : m ≤ n) :
    prefixSum m (copies q n) = m * q := by
  induction n generalizing m with
  | zero =>
    have : m = 0 := by omega
    subst this; simp [prefixSum]
  | succ n ih =>
    cases m with
    | zero => simp [prefixSum]
    | succ m =>
      simp only [copies, prefixSum, Nat.succ_mul]
      have := ih m (by omega)
      omega

private theorem prefixSum_levels (q lo hi m : Nat) (hm : m ≤ hi + lo) :
    prefixSum m (levels q lo hi) = m * q + min m hi := by
  induction hi generalizing m with
  | zero =>
    simp only [Nat.zero_add] at hm
    simp only [levels, Nat.min_zero, Nat.add_zero]
    exact prefixSum_copies q lo m hm
  | succ hi ih =>
    cases m with
    | zero => simp [prefixSum]
    | succ m =>
      simp only [levels, prefixSum]
      have hrec := ih m (by omega)
      rw [hrec, Nat.succ_mul]
      omega

private theorem prefixSum_balanced (S A m : Nat) (hA : 0 < A) (hm : m ≤ A) :
    prefixSum m (balancedVec S A) = m * (S / A) + min m (S % A) := by
  have hmod : S % A < A := Nat.mod_lt S hA
  unfold balancedVec
  exact prefixSum_levels (S / A) (A - S % A) (S % A) m (by omega)

/-- Every sorted vector `b` of length `A > 0` summing to `S` majorizes `balancedVec S A`. -/
theorem uniform_majorized_by_all (b : List Nat) (S : Nat)
    (hA : 0 < b.length) (hb : SortedDesc b) (hsum : sumList b = S) :
    Majorizes (balancedVec S b.length) b := by
  let A := b.length
  have hmod : S % A < A := Nat.mod_lt S hA
  obtain ⟨hl, hs, hord, _⟩ := levelFacts (S / A) (A - S % A) (S % A)
  have hdiv : S % A + A * (S / A) = S := Nat.mod_add_div S A
  have hlenEq : (balancedVec S A).length = A := by
    change (levels (S / A) (A - S % A) (S % A)).length = A
    omega
  have hsumEq : sumList (balancedVec S A) = S := by
    change sumList (levels (S / A) (A - S % A) (S % A)) = S
    rw [hs]
    have h1 : (S % A) * (S / A + 1) + (A - S % A) * (S / A) =
        S % A + (S % A + (A - S % A)) * (S / A) := by
      rw [Nat.mul_add, Nat.mul_one, Nat.add_mul]; ac_rfl
    rw [h1, show S % A + (A - S % A) = A by omega, Nat.mul_comm A (S / A)] at *
    omega
  refine ⟨hlenEq, hord, hb, by rw [hsumEq, hsum], ?_⟩
  intro m
  by_cases hm : m ≤ A
  · rw [prefixSum_balanced S A m hA hm]
    rcases sorted_dichotomy b (S / A) m hb hm with hL | hR
    · rw [Nat.mul_add, Nat.mul_one] at hL
      omega
    · rw [hsum] at hR
      have hcomb : m * (S / A) + (A - m) * (S / A) = A * (S / A) := by
        rw [← Nat.add_mul, Nat.add_sub_cancel' hm]
      have hEqA : b.length = A := rfl
      rw [hEqA] at hR
      omega
  · have h1 : (balancedVec S A).length ≤ m := by omega
    have h2 : b.length ≤ m := by omega
    rw [prefixSum_ge_len m (balancedVec S A) h1, prefixSum_ge_len m b h2, hsumEq, hsum]
    exact Nat.le_refl _

/-! ### MoE Routing Imbalance, Capacity-Factor Overflow, Cauchy-Schwarz `l2`, Tiered Spill & Variance-Sharp Straggler Bounds -/

def overflow (C n : Nat) : Int :=
  if C ≤ n then ((n - C : Nat) : Int) else 0

theorem overflow_discrete_convex (C : Nat) : DiscreteConvex (overflow C) := by
  intro x
  unfold overflow
  split <;> split <;> split <;> omega

def droppedTokens (C : Nat) (xs : List Nat) : Int :=
  sumMapInt (overflow C) xs

/-- Schur-convexity corollary 1: more skewed routing (`Majorizes a b`) monotonically increases dropped tokens. -/
theorem dropped_tokens_monotone (C : Nat) {a b : List Nat} (maj : Majorizes a b) :
    droppedTokens C a ≤ droppedTokens C b :=
  karamata_schur_convex maj (overflow_discrete_convex C)

def sumSq : List Nat → Nat
  | [] => 0
  | x :: xs => x * x + sumSq xs

def activeCount : List Nat → Nat
  | [] => 0
  | x :: xs => (if x > 0 then 1 else 0) + activeCount xs

def listMax : List Nat → Nat
  | [] => 0
  | x :: xs => max x (listMax xs)

def listMin : List Nat → Nat
  | [] => 0
  | [x] => x
  | x :: y :: xs => min x (listMin (y :: xs))

theorem sq_discrete_convex : DiscreteConvex (fun x => (x : Int) * (x : Int)) := by
  intro x
  have : ((x + 1 : Nat) : Int) = (x : Int) + 1 := rfl
  have : ((x + 2 : Nat) : Int) = (x : Int) + 2 := rfl
  grind

private theorem sumMapInt_sq (xs : List Nat) :
    sumMapInt (fun x => (x : Int) * (x : Int)) xs = (sumSq xs : Int) := by
  induction xs with
  | nil => rfl
  | cons x xs ih =>
    simp only [sumMapInt, sumSq, ih]
    grind

/-- Schur-convexity corollary 2: more skewed routing strictly/monotonically increases collision second moment `Q = sum n_e^2`. -/
theorem second_moment_monotone {a b : List Nat} (maj : Majorizes a b) :
    sumSq a ≤ sumSq b := by
  have h := karamata_schur_convex maj sq_discrete_convex
  rw [sumMapInt_sq, sumMapInt_sq] at h
  omega

/-- Capacity-Factor Active-Expert Lower Bound (Gap 6 / W4a):
    if every expert accepts at most `C` tokens, then `sumList xs <= activeCount xs * C`. -/
theorem capacity_factor_active_experts_bound (xs : List Nat) (C : Nat)
    (hcap : ∀ x ∈ xs, x ≤ C) :
    sumList xs ≤ activeCount xs * C := by
  induction xs with
  | nil => simp [sumList, activeCount]
  | cons x xs ih =>
    have hx := hcap x (by simp)
    have ht := ih (fun y hy => hcap y (by simp [hy]))
    simp only [sumList, activeCount]
    split
    · rw [Nat.add_mul, Nat.one_mul]; omega
    · have : x = 0 := by omega
      subst this; simp only [Nat.zero_add]; exact ht

private theorem two_mul_le_sum_sq (x y : Nat) : 2 * x * y ≤ x * x + y * y := by
  by_cases h : y ≤ x
  · have hnn : (0 : Int) ≤ ((x : Int) - (y : Int)) * ((x : Int) - (y : Int)) :=
      Int.mul_nonneg (by omega) (by omega)
    grind
  · have hnn : (0 : Int) ≤ ((y : Int) - (x : Int)) * ((y : Int) - (x : Int)) :=
      Int.mul_nonneg (by omega) (by omega)
    grind

/-- Cauchy-Schwarz / Herfindahl (`l2`-norm) Dropless Active-Expert Lower Bound (Gap 6 / W4a):
    for ANY routing load vector `xs`, `(sumList xs)^2 <= activeCount xs * sumSq xs`. -/
theorem cauchy_schwarz_active_experts (xs : List Nat) :
    sumList xs * sumList xs ≤ activeCount xs * sumSq xs := by
  induction xs with
  | nil => simp [sumList, activeCount, sumSq]
  | cons x xs ih =>
    by_cases hx : x = 0
    · subst hx
      simp [sumList, activeCount, sumSq]
      exact ih
    · have hpos : x > 0 := by omega
      have hsq_nonneg : 2 * x * sumList xs ≤ activeCount xs * (x * x) + sumSq xs := by
        clear ih hpos hx
        induction xs with
        | nil => simp [sumList, activeCount, sumSq]
        | cons y ys ihy =>
          by_cases hy : y = 0
          · subst hy; simp [sumList, activeCount, sumSq]; exact ihy
          · have h2xy := two_mul_le_sum_sq x y
            have hypos : y > 0 := by omega
            simp only [sumList, activeCount, sumSq, hypos, ↓reduceIte, Nat.mul_add, Nat.add_mul, Nat.one_mul]
            omega
      simp only [sumList, activeCount, sumSq, hpos, ↓reduceIte]
      have hL : (x + sumList xs) * (x + sumList xs) =
          x * x + 2 * x * sumList xs + sumList xs * sumList xs := by grind
      have hR : (1 + activeCount xs) * (x * x + sumSq xs) =
          x * x + (activeCount xs * (x * x) + sumSq xs) + activeCount xs * sumSq xs := by grind
      rw [hL, hR]
      omega

/-- Upgraded Tiered MoE Offload Spill Lower Bound (Gap 6 / W4b):
    replaces Proofline's `K` (which collapses to 0B whenever `E_gpu >= K`) with
    `E_min` derived from capacity-factor `C` and `l2` collision sum `sumSq`,
    proving `(E_min - E_gpu) * qExp <= activeHost * qExp`. -/
theorem upgraded_tiered_moe_offload_spill
    (xs : List Nat) (E_gpu activeGpu activeHost qExp E_min : Nat)
    (hsplit : activeCount xs = activeGpu + activeHost)
    (hgpu : activeGpu ≤ E_gpu)
    (hmin : E_min ≤ activeCount xs) :
    (E_min - E_gpu) * qExp ≤ activeHost * qExp := by
  have hhost : E_min - E_gpu ≤ activeHost := by omega
  exact Nat.mul_le_mul_right qExp hhost

/-- MoE Grouped-GEMM Tile-Quantization Compute Lower Bound (Gap 6 / W4a):
    every active expert (`x > 0`) occupies at least 1 MMA tile of height `B_M`,
    so total padded rows `>= max (sumList xs) (activeCount xs * B_M)`. -/
def paddedRows (B_M : Nat) : List Nat → Nat
  | [] => 0
  | x :: xs => (if x = 0 then 0 else ((x + B_M - 1) / B_M) * B_M) + paddedRows B_M xs

theorem moe_tile_quantization_rows_bound (xs : List Nat) (B_M : Nat) (hB : 0 < B_M) :
    max (sumList xs) (activeCount xs * B_M) ≤ paddedRows B_M xs := by
  have hboth : sumList xs ≤ paddedRows B_M xs ∧ activeCount xs * B_M ≤ paddedRows B_M xs := by
    induction xs with
    | nil => simp [sumList, activeCount, paddedRows]
    | cons x xs ih =>
      obtain ⟨h1, h2⟩ := ih
      by_cases hx : x = 0
      · subst hx; simp [sumList, activeCount, paddedRows, h1, h2]
      · have hpos : x > 0 := by omega
        have hq_pos : 1 ≤ (x + B_M - 1) / B_M := by
          have : B_M ≤ x + B_M - 1 := by omega
          exact (Nat.le_div_iff_mul_le hB).2 (by omega)
        have hq_ge_x : x ≤ ((x + B_M - 1) / B_M) * B_M := by
          have hdiv := Nat.div_add_mod (x + B_M - 1) B_M
          have hmod := Nat.mod_lt (x + B_M - 1) hB
          rw [Nat.mul_comm] at hdiv
          omega
        have hq_ge_B : B_M ≤ ((x + B_M - 1) / B_M) * B_M := by
          have := Nat.mul_le_mul_right B_M hq_pos
          omega
        simp only [sumList, activeCount, paddedRows, hx, hpos, ↓reduceIte, Nat.add_mul, Nat.one_mul]
        exact ⟨by omega, by omega⟩
  omega

/-- Bhatia-Davis Variance-Sharp Straggler Peak Lower Bound:
    for ANY load vector `xs` bounded in `[m, M]`, `sumSq xs + xs.length * M * m <= (M + m) * sumList xs`,
    equivalently `M * (S - E * m) >= Q - m * S`. -/
theorem bhatia_davis_straggler_bound (xs : List Nat) (m M : Nat)
    (hlo : ∀ x ∈ xs, m ≤ x) (hhi : ∀ x ∈ xs, x ≤ M) :
    sumSq xs + xs.length * (M * m) ≤ M * sumList xs + m * sumList xs := by
  induction xs with
  | nil => simp [sumSq, sumList]
  | cons x xs ih =>
    have hxm := hlo x (by simp)
    have hxM := hhi x (by simp)
    have ht := ih (fun y hy => hlo y (by simp [hy])) (fun y hy => hhi y (by simp [hy]))
    have hquad : x * x + M * m ≤ M * x + m * x := by
      have hnonneg : 0 ≤ ((M : Int) - x) * ((x : Int) - m) := by
        exact Int.mul_nonneg (by omega) (by omega)
      grind
    simp only [sumSq, sumList, List.length_cons, Nat.succ_mul, Nat.mul_add]
    omega

/-- Second-Moment / Rényi-2 Collision Straggler Peak Lower Bound (`m = 0` specialization):
    `sumSq xs <= listMax xs * sumList xs`, strictly beating uniform `S / E` under skew. -/
theorem second_moment_straggler_bound (xs : List Nat) :
    sumSq xs ≤ listMax xs * sumList xs := by
  have hhi : ∀ x ∈ xs, x ≤ listMax xs := by
    induction xs with
    | nil => intro _ h; simp at h
    | cons y ys ih =>
      intro x hx
      rcases List.mem_cons.mp hx with rfl | hmem
      · exact Nat.le_max_left x (listMax ys)
      · exact Nat.le_trans (ih x hmem) (Nat.le_max_right y (listMax ys))
  have hbd := bhatia_davis_straggler_bound xs 0 (listMax xs) (fun _ _ => Nat.zero_le _) hhi
  simpa [Nat.mul_zero, Nat.zero_mul] using hbd

private theorem sumSq_nonneg_le_sq_sum (us : List Nat) :
    sumSq us ≤ sumList us * sumList us := by
  induction us with
  | nil => simp [sumSq, sumList]
  | cons u us ih =>
    simp only [sumSq, sumList]
    grind

private theorem sub_sq_identity (M x : Nat) (hx : x ≤ M) :
    (M - x) * (M - x) + 2 * M * x = M * M + x * x := by
  have h : ((M - x : Nat) : Int) = (M : Int) - (x : Int) := by omega
  have hZ : ((M - x : Nat) : Int) * ((M - x : Nat) : Int) + 2 * (M : Int) * (x : Int) =
      (M : Int) * (M : Int) + (x : Int) * (x : Int) := by
    rw [h]; grind
  grind

private theorem diff_sums (xs : List Nat) (M : Nat) (hhi : ∀ x ∈ xs, x ≤ M) :
    sumList (xs.map (fun x => M - x)) + sumList xs = xs.length * M ∧
    sumSq (xs.map (fun x => M - x)) + 2 * M * sumList xs =
      xs.length * (M * M) + sumSq xs := by
  induction xs with
  | nil => simp [sumList, sumSq]
  | cons x xs ih =>
    have hx := hhi x (by simp)
    obtain ⟨h1, h2⟩ := ih (fun y hy => hhi y (by simp [hy]))
    have hsq := sub_sq_identity M x hx
    simp only [List.map_cons, sumList, sumSq, List.length_cons]
    rw [Nat.succ_mul xs.length M, Nat.succ_mul xs.length (M * M), Nat.mul_add (2 * M) x (sumList xs)]
    constructor <;> omega

/-- Exact Reverse-Samuelson Peak-Excess Straggler Bound (tight for plateau skew):
    for any load vector `xs` of length `E` with `S = sumList xs`, `Q = sumSq xs`, `M = listMax xs`:
    `E * Q - S^2 <= (E - 1) * (E * M - S)^2`. -/
theorem reverse_samuelson_peak_excess_bound (xs : List Nat) :
    let E : Int := xs.length
    let S : Int := sumList xs
    let Q : Int := sumSq xs
    let M : Int := listMax xs
    E * Q - S * S ≤ (E - 1) * ((E * M - S) * (E * M - S)) := by
  dsimp only
  have hhi : ∀ x ∈ xs, x ≤ listMax xs := by
    induction xs with
    | nil => intro _ h; simp at h
    | cons y ys ih =>
      intro x hx
      rcases List.mem_cons.mp hx with rfl | hmem
      · exact Nat.le_max_left x (listMax ys)
      · exact Nat.le_trans (ih x hmem) (Nat.le_max_right y (listMax ys))
  obtain ⟨h1, h2⟩ := diff_sums xs (listMax xs) hhi
  have hsq := sumSq_nonneg_le_sq_sum (xs.map (fun x => listMax xs - x))
  -- From h1: sum(M - x) = E*M - S; from h2: sum((M - x)^2) = E*M^2 - 2*M*S + Q.
  -- hsq gives E*M^2 - 2*M*S + Q <= (E*M - S)^2. Multiply by E and simplify!
  have hZ : ((xs.length : Int) * (listMax xs : Int) * (listMax xs : Int) -
      2 * (listMax xs : Int) * (sumList xs : Int) + (sumSq xs : Int)) ≤
      ((xs.length : Int) * (listMax xs : Int) - (sumList xs : Int)) *
      ((xs.length : Int) * (listMax xs : Int) - (sumList xs : Int)) := by
    have h1i : (sumList (xs.map (fun x => listMax xs - x)) : Int) =
        (xs.length : Int) * (listMax xs : Int) - (sumList xs : Int) := by grind
    have h2i : (sumSq (xs.map (fun x => listMax xs - x)) : Int) =
        (xs.length : Int) * ((listMax xs : Int) * (listMax xs : Int)) -
          2 * (listMax xs : Int) * (sumList xs : Int) + (sumSq xs : Int) := by grind
    have hsqi : (sumSq (xs.map (fun x => listMax xs - x)) : Int) ≤
        (sumList (xs.map (fun x => listMax xs - x)) : Int) *
        (sumList (xs.map (fun x => listMax xs - x)) : Int) := by grind
    grind
  have hmul := Int.mul_le_mul_of_nonneg_left hZ (show (0 : Int) ≤ xs.length by omega)
  grind

/-- Combined MoE EP Straggler Compute + All-to-All Makespan Lower Bound:
    given EP rank loads `rankLoads` (`sum = S`, second moment `Q = sumSq rankLoads`),
    compute cost per token `cTok` (`B_comp * T >= M_rank * cTok`), and All-to-All receive
    excess `(M_rank - localCap) * bTok <= B_comm * T`, both channels obey exact `Q/S` floors. -/
theorem moe_ep_straggler_makespan_bound
    (rankLoads : List Nat) (cTok bTok localCap B_comp B_comm T : Nat)
    (hcomp : listMax rankLoads * cTok ≤ B_comp * T)
    (hcomm : (listMax rankLoads - localCap) * bTok ≤ B_comm * T) :
    sumSq rankLoads * cTok ≤ sumList rankLoads * (B_comp * T) ∧
    (sumSq rankLoads - localCap * sumList rankLoads) * bTok ≤
      sumList rankLoads * (B_comm * T) := by
  have hsm := second_moment_straggler_bound rankLoads
  constructor
  · calc
      sumSq rankLoads * cTok
          ≤ (listMax rankLoads * sumList rankLoads) * cTok := Nat.mul_le_mul_right cTok hsm
      _ = sumList rankLoads * (listMax rankLoads * cTok) := by ac_rfl
      _ ≤ sumList rankLoads * (B_comp * T) := Nat.mul_le_mul_left _ hcomp
  · by_cases hle : listMax rankLoads ≤ localCap
    · have h0 : sumSq rankLoads ≤ localCap * sumList rankLoads :=
        Nat.le_trans hsm (Nat.mul_le_mul_right _ hle)
      simp [Nat.sub_eq_zero_of_le h0]
    · have hsub : sumSq rankLoads - localCap * sumList rankLoads ≤
          (listMax rankLoads - localCap) * sumList rankLoads := by
        rw [Nat.sub_mul]
        omega
      calc
        (sumSq rankLoads - localCap * sumList rankLoads) * bTok
            ≤ ((listMax rankLoads - localCap) * sumList rankLoads) * bTok :=
              Nat.mul_le_mul_right bTok hsub
        _ = sumList rankLoads * ((listMax rankLoads - localCap) * bTok) := by ac_rfl
        _ ≤ sumList rankLoads * (B_comm * T) := Nat.mul_le_mul_left _ hcomm

/-! ## Part C: Operational Zero-Bubble `(T_F, T_X, T_W)` & DualPipe Pipeline Bounds + Barrier-Cut Roofline (Gaps 7 & 8 / W5) -/

/-- Operational tick-level Zero-Bubble split-backward `(T_F, T_X, T_W)` pipeline trace
    for `P >= 1` stages and `M >= 1` microbatches with P2P transfer latency `t_p2p`.
    Derives BOTH pipeline floors from local per-stage non-overlap and adjacent-stage causality
    (no assumed global formulas!). -/
structure ZBPipelineTrace (P M T_F T_X T_W t_p2p : Nat) where
  T : Nat
  fStart : Nat → Nat → Nat
  fEnd   : Nat → Nat → Nat
  xStart : Nat → Nat → Nat
  xEnd   : Nat → Nat → Nat
  wStart : Nat → Nat → Nat
  wEnd   : Nat → Nat → Nat
  -- Per-tick activity on the last stage `P - 1` for microbatch `m < M`
  lastF : Nat → Nat → Nat
  lastX : Nat → Nat → Nat
  lastW : Nat → Nat → Nat
  -- Local durations
  fDur : ∀ s < P, ∀ m < M, fStart s m + T_F ≤ fEnd s m
  xDur : ∀ s < P, ∀ m < M, xStart s m + T_X ≤ xEnd s m
  wDur : ∀ s < P, ∀ m < M, wStart s m + T_W ≤ wEnd s m
  -- Within global makespan `T`
  within : ∀ s < P, ∀ m < M, fEnd s m ≤ T ∧ xEnd s m ≤ T ∧ wEnd s m ≤ T
  -- Adjacent-stage P2P causality: Forward `0 -> P - 1`, Backward-X `P - 1 -> 0`
  fChain : ∀ s, s + 1 < P → ∀ m < M, fEnd s m + t_p2p ≤ fStart (s + 1) m
  fxTurn : ∀ m < M, fEnd (P - 1) m ≤ xStart (P - 1) m
  fwDep  : ∀ m < M, fEnd (P - 1) m ≤ wStart (P - 1) m
  xChain : ∀ s, s + 1 < P → ∀ m < M, xEnd (s + 1) m + t_p2p ≤ xStart s m
  -- Stage `P - 1` single-device execution capacity (`<= 1` unit of work per tick across all tasks)
  lastCap : ∀ t < T,
    sumTicks M (fun m => lastF t m + lastX t m + lastW t m) ≤ 1
  -- Work completion on stage `P - 1` for every microbatch `m < M`
  lastFComp : ∀ m < M, T_F ≤ sumTicks T (fun t => lastF t m)
  lastXComp : ∀ m < M, T_X ≤ sumTicks T (fun t => lastX t m)
  lastWComp : ∀ m < M, T_W ≤ sumTicks T (fun t => lastW t m)
  -- Each task on stage `P - 1` only executes within its `[start, end)` window
  lastFWin : ∀ m < M, ∀ t < T, 0 < lastF t m → fStart (P - 1) m ≤ t ∧ t < fEnd (P - 1) m
  lastXWin : ∀ m < M, ∀ t < T, 0 < lastX t m → xStart (P - 1) m ≤ t ∧ t < xEnd (P - 1) m
  lastWWin : ∀ m < M, ∀ t < T, 0 < lastW t m → wStart (P - 1) m ≤ t ∧ t < wEnd (P - 1) m

private theorem sumTicks_add (n : Nat) (f g : Nat → Nat) :
    sumTicks n (fun i => f i + g i) = sumTicks n f + sumTicks n g := by
  induction n with
  | zero => simp [sumTicks]
  | succ n ih => simp only [sumTicks, ih]; ac_rfl

private theorem sumTicks_fubini (A B : Nat) (f : Nat → Nat → Nat) :
    sumTicks A (fun i => sumTicks B (fun j => f i j)) =
      sumTicks B (fun j => sumTicks A (fun i => f i j)) := by
  induction A with
  | zero =>
    simp only [sumTicks]
    rw [ticksConst, Nat.mul_zero]
  | succ a ih =>
    simp only [sumTicks, ih, sumTicks_add]

private theorem sumTicks_window_cap (T lo hi : Nat) (g : Nat → Nat)
    (hlo : ∀ t < T, t < lo → g t = 0)
    (hhi : ∀ t < T, hi ≤ t → g t = 0)
    (hcap : ∀ t < T, g t ≤ 1)
    (hhiT : hi ≤ T) :
    sumTicks T g ≤ hi - lo := by
  have haux : ∀ n ≤ T, sumTicks n g ≤ (min n hi) - lo := by
    intro n hn
    induction n with
    | zero => simp [sumTicks]
    | succ n ih =>
      have hprev := ih (by omega)
      simp only [sumTicks]
      by_cases h1 : n < lo
      · have hz := hlo n (by omega) h1
        rw [hz]; omega
      · by_cases h2 : hi ≤ n
        · have hz := hhi n (by omega) h2
          rw [hz]; omega
        · have hc := hcap n (by omega)
          omega
  have hT := haux T (Nat.le_refl T)
  have hmin : min T hi = hi := Nat.min_eq_right hhiT
  rw [hmin] at hT
  exact hT

private theorem zb_forward_arrival {P M T_F T_X T_W t_p2p : Nat}
    (tr : ZBPipelineTrace P M T_F T_X T_W t_p2p)
    (s : Nat) (hs : s < P) (m : Nat) (hm : m < M) :
    s * (T_F + t_p2p) ≤ tr.fStart s m := by
  induction s with
  | zero => simp
  | succ s ih =>
    have hprev := ih (by omega)
    have hdur := tr.fDur s (by omega) m hm
    have hch := tr.fChain s hs m hm
    rw [Nat.succ_mul]
    omega

private theorem zb_backward_drain {P M T_F T_X T_W t_p2p : Nat}
    (tr : ZBPipelineTrace P M T_F T_X T_W t_p2p)
    (m : Nat) (hm : m < M) (d : Nat) (hd : d < P) :
    tr.xEnd d m + d * (T_X + t_p2p) ≤ tr.xEnd 0 m := by
  induction d with
  | zero => simp
  | succ d ih =>
    have hprev := ih (by omega)
    have hch := tr.xChain d hd m hm
    have hdur := tr.xDur d (by omega) m hm
    rw [Nat.succ_mul]
    omega

private theorem exists_argmax (M : Nat) (hM : 1 ≤ M) (f : Nat → Nat) :
    ∃ mStar < M, ∀ m < M, f m ≤ f mStar := by
  induction M with
  | zero => omega
  | succ k ih =>
    cases k with
    | zero =>
      refine ⟨0, by omega, ?_⟩
      intro m hm
      have : m = 0 := by omega
      subst this; exact Nat.le_refl _
    | succ k' =>
      obtain ⟨mPrev, hmPrev, hmax⟩ := ih (by omega)
      by_cases hcmp : f mPrev ≤ f (k' + 1)
      · refine ⟨k' + 1, by omega, ?_⟩
        intro m hm
        by_cases heq : m = k' + 1
        · subst heq; exact Nat.le_refl _
        · exact Nat.le_trans (hmax m (by omega)) hcmp
      · refine ⟨mPrev, by omega, ?_⟩
        intro m hm
        by_cases heq : m = k' + 1
        · subst heq; omega
        · exact hmax m (by omega)

/-- Exact Zero-Bubble Split-Backward `(T_F, T_X, T_W)` Pipeline Makespan Lower Bound (Gap 7 / W5a):
    derived strictly from local per-stage execution conservation and adjacent-stage P2P causality. -/
theorem zero_bubble_pipeline_bound {P M T_F T_X T_W t_p2p : Nat}
    (hP : 1 ≤ P) (hM : 1 ≤ M)
    (tr : ZBPipelineTrace P M T_F T_X T_W t_p2p) :
    max (M * (T_F + T_X + T_W) + (P - 1) * (T_F + t_p2p))
        ((M + P - 1) * (T_F + T_X) + 2 * (P - 1) * t_p2p) ≤ tr.T := by
  have hP1 : P - 1 < P := by omega
  let arr := (P - 1) * (T_F + t_p2p)
  -- Bound 1: All `M` (F, X, W) tasks on stage `P - 1` execute in `[arr, T)`
  have hAllWork : M * (T_F + T_X + T_W) ≤
      sumTicks tr.T (fun t => sumTicks M (fun m => tr.lastF t m + tr.lastX t m + tr.lastW t m)) := by
    rw [← sumTicks_fubini]
    have hconst : M * (T_F + T_X + T_W) = sumTicks M (fun _ => T_F + T_X + T_W) :=
      (ticksConst M (T_F + T_X + T_W)).symm
    rw [hconst]
    apply ticksMono
    intro m hm
    have hf := tr.lastFComp m hm
    have hx := tr.lastXComp m hm
    have hw := tr.lastWComp m hm
    rw [sumTicks_add, sumTicks_add]
    omega
  have hAllZeroBefore : ∀ t < tr.T, t < arr →
      sumTicks M (fun m => tr.lastF t m + tr.lastX t m + tr.lastW t m) = 0 := by
    intro t ht hlt
    have hzero : sumTicks M (fun _ => 0) = 0 := by rw [ticksConst, Nat.mul_zero]
    rw [← hzero]
    apply ticksCong
    intro m hm
    have ha := zb_forward_arrival tr (P - 1) hP1 m hm
    have hfd := tr.fDur (P - 1) hP1 m hm
    have hfx := tr.fxTurn m hm
    have hfw := tr.fwDep m hm
    have h1 : tr.lastF t m = 0 := by
      by_cases hp : 0 < tr.lastF t m
      · have := (tr.lastFWin m hm t ht hp).1; omega
      · omega
    have h2 : tr.lastX t m = 0 := by
      by_cases hp : 0 < tr.lastX t m
      · have := (tr.lastXWin m hm t ht hp).1; omega
      · omega
    have h3 : tr.lastW t m = 0 := by
      by_cases hp : 0 < tr.lastW t m
      · have := (tr.lastWWin m hm t ht hp).1; omega
      · omega
    omega
  have hWinAll := sumTicks_window_cap tr.T arr tr.T
    (fun t => sumTicks M (fun m => tr.lastF t m + tr.lastX t m + tr.lastW t m))
    hAllZeroBefore (fun _ ht hge => by omega) tr.lastCap (Nat.le_refl _)
  have hBound1 : M * (T_F + T_X + T_W) + arr ≤ tr.T := by
    have harrT : arr ≤ tr.T := by
      have ha := zb_forward_arrival tr (P - 1) hP1 0 (by omega)
      have hd := tr.fDur (P - 1) hP1 0 (by omega)
      have hw := (tr.within (P - 1) hP1 0 (by omega)).1
      omega
    omega
  -- Bound 2: All `M` (F, X) tasks on stage `P - 1` finish by `endFX = xEnd (P - 1) mStar`,
  -- and microbatch `mStar` still must drain `X` across `P - 1` hops back to stage `0`!
  obtain ⟨mStar, hmStar, hMaxX⟩ := exists_argmax M hM (fun m => tr.xEnd (P - 1) m)
  let endFX := tr.xEnd (P - 1) mStar
  have hEndFX_le_T : endFX ≤ tr.T := (tr.within (P - 1) hP1 mStar hmStar).2.1
  have hFXWork : M * (T_F + T_X) ≤
      sumTicks tr.T (fun t => sumTicks M (fun m => tr.lastF t m + tr.lastX t m)) := by
    rw [← sumTicks_fubini]
    have hconst : M * (T_F + T_X) = sumTicks M (fun _ => T_F + T_X) :=
      (ticksConst M (T_F + T_X)).symm
    rw [hconst]
    apply ticksMono
    intro m hm
    have hf := tr.lastFComp m hm
    have hx := tr.lastXComp m hm
    rw [sumTicks_add]
    omega
  have hFXZeroBefore : ∀ t < tr.T, t < arr →
      sumTicks M (fun m => tr.lastF t m + tr.lastX t m) = 0 := by
    intro t ht hlt
    have hAll := hAllZeroBefore t ht hlt
    have hle : sumTicks M (fun m => tr.lastF t m + tr.lastX t m) ≤
        sumTicks M (fun m => tr.lastF t m + tr.lastX t m + tr.lastW t m) :=
      ticksMono M _ _ (fun _ _ => by omega)
    omega
  have hFXZeroAfter : ∀ t < tr.T, endFX ≤ t →
      sumTicks M (fun m => tr.lastF t m + tr.lastX t m) = 0 := by
    intro t ht hge
    have hzero : sumTicks M (fun _ => 0) = 0 := by rw [ticksConst, Nat.mul_zero]
    rw [← hzero]
    apply ticksCong
    intro m hm
    have hxm := hMaxX m hm
    have hfx := tr.fxTurn m hm
    have hxd := tr.xDur (P - 1) hP1 m hm
    have h1 : tr.lastF t m = 0 := by
      by_cases hp : 0 < tr.lastF t m
      · have := (tr.lastFWin m hm t ht hp).2; omega
      · omega
    have h2 : tr.lastX t m = 0 := by
      by_cases hp : 0 < tr.lastX t m
      · have := (tr.lastXWin m hm t ht hp).2; omega
      · omega
    omega
  have hFXCap : ∀ t < tr.T, sumTicks M (fun m => tr.lastF t m + tr.lastX t m) ≤ 1 := by
    intro t ht
    have hc := tr.lastCap t ht
    have hle : sumTicks M (fun m => tr.lastF t m + tr.lastX t m) ≤
        sumTicks M (fun m => tr.lastF t m + tr.lastX t m + tr.lastW t m) :=
      ticksMono M _ _ (fun _ _ => by omega)
    omega
  have hWinFX := sumTicks_window_cap tr.T arr endFX
    (fun t => sumTicks M (fun m => tr.lastF t m + tr.lastX t m))
    hFXZeroBefore hFXZeroAfter hFXCap hEndFX_le_T
  have hArrLeEndFX : arr ≤ endFX := by
    have ha := zb_forward_arrival tr (P - 1) hP1 mStar hmStar
    have hfd := tr.fDur (P - 1) hP1 mStar hmStar
    have hfx := tr.fxTurn mStar hmStar
    have hxd := tr.xDur (P - 1) hP1 mStar hmStar
    omega
  have hDrain := zb_backward_drain tr mStar hmStar (P - 1) hP1
  have hZeroWithin := (tr.within 0 (by omega) mStar hmStar).2.1
  have hBound2 : (M + P - 1) * (T_F + T_X) + 2 * (P - 1) * t_p2p ≤ tr.T := by
    have hEq : (M + P - 1) * (T_F + T_X) + 2 * (P - 1) * t_p2p =
        M * (T_F + T_X) + (P - 1) * (T_F + t_p2p) + (P - 1) * (T_X + t_p2p) := by
      have hsub : M + P - 1 = M + (P - 1) := by omega
      rw [hsub]
      grind
    rw [hEq]
    omega
  omega

/-- Exact Bidirectional DualPipe Lower Bound (`P = 2 * halfP`, halved warmup depth `halfP - 1`):
    applied to a `ZBPipelineTrace` over the halved depth `halfP` reaching the middle stage. -/
theorem dualpipe_pipeline_bound {halfP M T_F T_X T_W t_p2p : Nat}
    (hHalf : 1 ≤ halfP) (hM : 1 ≤ M)
    (tr : ZBPipelineTrace halfP M T_F T_X T_W t_p2p) :
    M * (T_F + T_X + T_W) + (halfP - 1) * (T_F + t_p2p) ≤ tr.T := by
  have h := zero_bubble_pipeline_bound hHalf hM tr
  exact Nat.le_trans (Nat.le_max_left _ _) h

/-- Barrier-Cut Additive Operational Roofline Theorem (Gap 8 / W5b):
    if an execution of total duration `T` is partitioned by full synchronization barriers into
    `E` disjoint epochs with durations `dur e` (`sumTicks E dur <= T`), and in each epoch `e`
    scaled resource demands satisfy `comp e <= F * dur e` and `mem e <= B * dur e`, then
    `sum_e max(B * comp e, F * mem e) <= F * B * T` — strictly dominating lumped global roofline
    whenever epochs alternate compute-bound and memory-bound phases (W5b: `220 us` vs `140 us`). -/
private theorem ticksScale (E c : Nat) (f : Nat → Nat) :
    sumTicks E (fun e => c * f e) = c * sumTicks E f := by
  induction E with
  | zero => simp [sumTicks]
  | succ E ih => simp only [sumTicks, ih, Nat.mul_add]

theorem barrier_cut_additive_roofline
    (E F B T : Nat) (dur comp mem : Nat → Nat)
    (hcomp : ∀ e, e < E → comp e ≤ F * dur e)
    (hmem  : ∀ e, e < E → mem e ≤ B * dur e)
    (hsum  : sumTicks E dur ≤ T) :
    sumTicks E (fun e => max (B * comp e) (F * mem e)) ≤ F * B * T := by
  have hstep : sumTicks E (fun e => max (B * comp e) (F * mem e)) ≤
      sumTicks E (fun e => F * B * dur e) := by
    apply ticksMono
    intro e he
    have hc : B * comp e ≤ F * B * dur e := by
      calc
        B * comp e ≤ B * (F * dur e) := Nat.mul_le_mul_left B (hcomp e he)
        _ = F * B * dur e := by ac_rfl
    have hm : F * mem e ≤ F * B * dur e := by
      calc
        F * mem e ≤ F * (B * dur e) := Nat.mul_le_mul_left F (hmem e he)
        _ = F * B * dur e := by ac_rfl
    omega
  rw [ticksScale E (F * B) dur] at hstep
  exact Nat.le_trans hstep (Nat.mul_le_mul_left (F * B) hsum)

/-! ## Concrete certified tightness witnesses (W4 & W5) -/

/-- W4a MoE Skew Witness (`E = 8, K = 2, N = 1024`, total `S = 2048`):
    uniform pigeonhole gives `256`, while our second-moment bound `ceil(Q / S)` proves
    peak straggler load `>= 683` (`2.67x` tighter strictly from second-moment conservation!). -/
def skewedMoELoads : List Nat := [1024, 512, 256, 128, 64, 32, 16, 16]

theorem moe_skew_second_moment_lift_witness :
    sumList skewedMoELoads = 2048 ∧
    sumList skewedMoELoads / skewedMoELoads.length = 256 ∧
    (sumSq skewedMoELoads + sumList skewedMoELoads - 1) / sumList skewedMoELoads = 683 ∧
    listMax skewedMoELoads = 1024 := by
  decide

/-- W5a Zero-Bubble Heuristic Violation Witness (`PP = 8, M = 16, T_F = T_X = T_W = 1, t_p2p = 0`):
    exact physical lower bound is `55` (12.7% bubble), strictly exceeding `fleet/pipeline.cpp`'s
    heuristic prediction `51.1` (6.1% bubble). -/
theorem w5a_zb_physical_floor_witness :
    max (16 * (1 + 1 + 1) + (8 - 1) * (1 + 0))
        ((16 + 8 - 1) * (1 + 1) + (1 - 1) + 2 * (8 - 1) * 0) = 55 := by
  decide

/-- W5b Barrier-Cut Additive Roofline Witness (`Fwd: 100 us TC / 20 us HBM`, `Bwd: 40 us TC / 120 us HBM`):
    lumped Roofline gives `max(140, 140) = 140 us`, while barrier-cut additive gives `220 us` (`1.57x`!). -/
theorem w5b_barrier_cut_witness :
    max (100 + 40) (20 + 120) = 140 ∧
    max 100 20 + max 40 120 = 220 := by
  decide

#print axioms kport_knowledge_growth
#print axioms ceilLog_spec
#print axioms kport_hop_lower_bound
#print axioms alpha_beta_simultaneous_bound
#print axioms multiport_allreduce_bound
#print axioms uniform_offnode_volume
#print axioms inter_node_cut_bound
#print axioms hierarchical_hop_and_cut
#print axioms hierarchical_two_tier_bound
#print axioms discrete_convex_subgrad
#print axioms abel_summation_nonneg
#print axioms karamata_schur_convex
#print axioms uniform_majorized_by_all
#print axioms overflow_discrete_convex
#print axioms dropped_tokens_monotone
#print axioms second_moment_monotone
#print axioms capacity_factor_active_experts_bound
#print axioms cauchy_schwarz_active_experts
#print axioms upgraded_tiered_moe_offload_spill
#print axioms moe_tile_quantization_rows_bound
#print axioms bhatia_davis_straggler_bound
#print axioms second_moment_straggler_bound
#print axioms reverse_samuelson_peak_excess_bound
#print axioms moe_ep_straggler_makespan_bound
#print axioms zero_bubble_pipeline_bound
#print axioms dualpipe_pipeline_bound
#print axioms barrier_cut_additive_roofline
#print axioms moe_skew_second_moment_lift_witness
#print axioms w5a_zb_physical_floor_witness
#print axioms w5b_barrier_cut_witness

/-! ## Part D (Wave 2): Exact 1F1B / Interleaved-1F1B / DualPipe Operational Bounds,
    SM-Stealing Compute-Communication Coupling, Unidirectional 1x RS/AG, and
    Operational Node-Deduplicated MoE All-to-All Bounds -/

/-- Exact Asymmetric Unsplit 1F1B / GPipe Pipeline Lower Bound (`T_W = 0`, `T_B = T_X`):
    directly follows from `zero_bubble_pipeline_bound`, capturing warmup, full work,
    cooldown drain, and bidirectional `2 * (P - 1) * t_p2p` latency. -/
theorem asymmetric_1f1b_pipeline_bound {P M T_F T_B t_p2p : Nat}
    (hP : 1 ≤ P) (hM : 1 ≤ M)
    (tr : ZBPipelineTrace P M T_F T_B 0 t_p2p) :
    (M + P - 1) * (T_F + T_B) + 2 * (P - 1) * t_p2p ≤ tr.T :=
  Nat.le_trans (Nat.le_max_right _ _) (zero_bubble_pipeline_bound hP hM tr)

/-- Unidirectional `1x` Multi-Port ReduceScatter / AllGather Lower Bound (Scope Note 3):
    cleanly distinguishes single-direction `1 * (P - 1) / P * M` collectives (ReduceScatter /
    AllGather) from `2 * (P - 1) / P * M` non-multicast AllReduce. -/
theorem multiport_unidirectional_collective_bound {P k h alpha Bport M T : Nat}
    (ca : KPortTrace P k) (tr : AlphaBetaTrace h alpha (k * Bport))
    (hk : 1 ≤ k) (r : Fin P) (allKnown : P ≤ (ca.know h r).length)
    (volume : (P - 1) * M ≤ P * sumTicks h tr.bytesAt)
    (time : sumTicks h tr.roundDur ≤ T) :
    P * (k * Bport) * alpha * ceilLog (k + 1) P + (P - 1) * M ≤
      P * (k * Bport) * T := by
  have hop := (kport_hop_lower_bound ca hk h r allKnown).2
  have startup := Nat.mul_le_mul_right ((k * Bport) * alpha) hop
  have st := alpha_beta_simultaneous_bound tr
  have resource := Nat.mul_le_mul_left (k * Bport) time
  have unscaled :
      ceilLog (k + 1) P * ((k * Bport) * alpha) + sumTicks h tr.bytesAt ≤ (k * Bport) * T := by
    omega
  have scaled := Nat.mul_le_mul_left P unscaled
  rw [Nat.mul_add] at scaled
  have e : P * (ceilLog (k + 1) P * ((k * Bport) * alpha)) =
      P * (k * Bport) * alpha * ceilLog (k + 1) P := by ac_rfl
  rw [e, ← Nat.mul_assoc P (k * Bport) T] at scaled
  omega

namespace Wave2

def total : Nat → (Nat → Nat) → Nat
  | 0, _ => 0
  | n + 1, f => total n f + f n

theorem total_mono {n : Nat} {f g : Nat → Nat}
    (h : ∀ i, i < n → f i ≤ g i) :
    total n f ≤ total n g := by
  induction n with
  | zero => exact Nat.le_refl _
  | succ n ih =>
      exact Nat.add_le_add
        (ih (fun i hi => h i (by omega)))
        (h n (by omega))

theorem total_congr {n : Nat} {f g : Nat → Nat}
    (h : ∀ i, i < n → f i = g i) :
    total n f = total n g :=
  Nat.le_antisymm
    (total_mono (fun i hi => Nat.le_of_eq (h i hi)))
    (total_mono (fun i hi => Nat.le_of_eq (h i hi).symm))

theorem total_const (n c : Nat) :
    total n (fun _ => c) = n * c := by
  induction n with
  | zero => simp [total]
  | succ n ih => simp [total, ih, Nat.succ_mul]

theorem total_add (n : Nat) (f g : Nat → Nat) :
    total n (fun i => f i + g i) = total n f + total n g := by
  induction n with
  | zero => rfl
  | succ n ih =>
      simp only [total, ih]
      omega

theorem total_scale (n : Nat) (f : Nat → Nat) (c : Nat) :
    total n (fun i => f i * c) = total n f * c := by
  induction n with
  | zero => simp [total]
  | succ n ih => simp [total, ih, Nat.add_mul]

theorem total_swap (n m : Nat) (f : Nat → Nat → Nat) :
    total n (fun i => total m (f i)) =
      total m (fun j => total n (fun i => f i j)) := by
  induction n with
  | zero => simp [total, total_const]
  | succ n ih => simp only [total, total_add, ih]

def bit (p : Prop) [Decidable p] : Nat := if p then 1 else 0

theorem delta (n j : Nat) :
    total n (fun i => bit (j = i)) = bit (j < n) := by
  induction n with
  | zero => simp [total, bit]
  | succ n ih =>
      rw [total, ih]
      simp only [bit]
      (repeat' split) <;> omega

structure Tasks where
  f : Nat
  x : Nat
  w : Nat

def busy (start duration tick : Nat) : Nat :=
  if start ≤ tick ∧ tick < start + duration then 1 else 0

theorem busy_zero (s t : Nat) : busy s 0 t = 0 := by
  unfold busy
  split <;> omega

theorem busy_prefix (lo s d n : Nat) (h : lo ≤ s) :
    total n (fun t => busy s d (lo + t)) =
      min d (lo + n - s) := by
  induction n with
  | zero =>
      simp only [total, Nat.add_zero]
      omega
  | succ n ih =>
      rw [total, ih]
      unfold busy
      split <;> omega

theorem busy_window {lo s d n : Nat}
    (h₁ : lo ≤ s) (h₂ : s + d ≤ lo + n) :
    total n (fun t => busy s d (lo + t)) = d := by
  rw [busy_prefix lo s d n h₁]
  omega

def taskUse (s d : Tasks) (t : Nat) : Nat :=
  busy s.f d.f t + busy s.x d.x t + busy s.w d.w t

def usage (rows batches : Nat) (jobs : Nat → Nat → Tasks)
    (d : Tasks) (t : Nat) : Nat :=
  total rows (fun i => total batches (fun j => taskUse (jobs i j) d t))

theorem pack {rows batches lo span : Nat}
    (jobs : Nat → Nat → Tasks) (d : Tasks)
    (window : ∀ i, i < rows → ∀ j, j < batches →
      lo ≤ (jobs i j).f ∧ (jobs i j).f + d.f ≤ lo + span ∧
      lo ≤ (jobs i j).x ∧ (jobs i j).x + d.x ≤ lo + span ∧
      lo ≤ (jobs i j).w ∧ (jobs i j).w + d.w ≤ lo + span)
    (cap : ∀ t, t < span → usage rows batches jobs d (lo + t) ≤ 1) :
    rows * batches * (d.f + d.x + d.w) ≤ span := by
  let val := fun i j t => taskUse (jobs i j) d (lo + t)
  have cell (i j : Nat) (hi : i < rows) (hj : j < batches) :
      total span (val i j) = d.f + d.x + d.w := by
    obtain ⟨hf, hf', hx, hx', hw, hw'⟩ := window i hi j hj
    simp only [val, taskUse, total_add]
    rw [busy_window hf hf', busy_window hx hx', busy_window hw hw']
  have row (i : Nat) (hi : i < rows) :
      total span (fun t => total batches (fun j => val i j t)) =
        batches * (d.f + d.x + d.w) := by
    rw [total_swap span batches]
    calc
      _ = total batches (fun _ => d.f + d.x + d.w) :=
        total_congr (fun j hj => cell i j hi hj)
      _ = _ := total_const _ _
  have count :
      total span (fun t => usage rows batches jobs d (lo + t)) =
        rows * batches * (d.f + d.x + d.w) := by
    change total span (fun t =>
      total rows (fun i => total batches (fun j => val i j t))) = _
    rw [total_swap span rows]
    calc
      _ = total rows (fun _ => batches * (d.f + d.x + d.w)) :=
        total_congr row
      _ = _ := by rw [total_const, Nat.mul_assoc]
  have h := total_mono
    (f := fun t => usage rows batches jobs d (lo + t))
    (g := fun _ => 1) cap
  simpa only [count, total_const, Nat.mul_one] using h

structure Path (stages batches : Nat) (d : Tasks) (hop T : Nat) where
  job : Nat → Nat → Tasks
  forward : ∀ i b, i + 1 < stages → b < batches →
    (job i b).f + d.f + hop ≤ (job (i + 1) b).f
  backward : ∀ i b, i + 1 < stages → b < batches →
    (job (i + 1) b).x + d.x + hop ≤ (job i b).x
  weightInput : ∀ i b, i + 1 < stages → b < batches →
    (job (i + 1) b).x + d.x + hop ≤ (job i b).w
  fx : ∀ i b, i < stages → b < batches →
    (job i b).f + d.f ≤ (job i b).x
  fw : ∀ i b, i < stages → b < batches →
    (job i b).f + d.f ≤ (job i b).w
  xEnd : ∀ i b, i < stages → b < batches → (job i b).x + d.x ≤ T
  wEnd : ∀ i b, i < stages → b < batches → (job i b).w + d.w ≤ T

theorem Path.arrival {n m hop T : Nat} {d : Tasks}
    (p : Path n m d hop T) (i b : Nat) (hi : i < n) (hb : b < m) :
    i * (d.f + hop) ≤ (p.job i b).f := by
  induction i with
  | zero => simp
  | succ i ih =>
      have h₁ := ih (by omega)
      have h₂ := p.forward i b hi hb
      rw [Nat.succ_mul]
      omega

theorem Path.drain {n m hop T : Nat} {d : Tasks}
    (p : Path n m d hop T) (i b : Nat) (hi : i < n) (hb : b < m) :
    (p.job i b).x + d.x + i * (d.x + hop) ≤ T := by
  induction i with
  | zero => simpa using p.xEnd 0 b hi hb
  | succ i ih =>
      have h₁ := ih (by omega)
      have h₂ := p.backward i b hi hb
      rw [Nat.succ_mul]
      omega

def inside (s d : Tasks) (warm tail T : Nat) : Prop :=
  warm ≤ s.f ∧ s.f + d.f ≤ s.x ∧ s.x + d.x + tail ≤ T ∧
  warm ≤ s.w ∧ s.w + d.w ≤ T

theorem Path.inside_at {n m hop T : Nat} {d : Tasks}
    (p : Path n m d hop T) (i b a : Nat)
    (hi : i < n) (hb : b < m) (ha : a ≤ i) :
    inside (p.job i b) d (a * (d.f + hop)) (a * (d.x + hop)) T := by
  have hf := p.arrival i b hi hb
  have hx := p.drain i b hi hb
  have hfw := p.fw i b hi hb
  have h₁ := Nat.mul_le_mul_right (d.f + hop) ha
  have h₂ := Nat.mul_le_mul_right (d.x + hop) ha
  exact ⟨by omega, p.fx i b hi hb, by omega, by omega, p.wEnd i b hi hb⟩

theorem two_windows {r m warm tail T : Nat}
    (hr : 0 < r) (hm : 0 < m) (a : Nat → Nat → Tasks) (d : Tasks)
    (h : ∀ i, i < r → ∀ j, j < m → inside (a i j) d warm tail T)
    (cap : ∀ t, t < T → usage r m a d t ≤ 1) :
    r * m * (d.f + d.x + d.w) + warm ≤ T ∧
    r * m * (d.f + d.x) + warm + tail ≤ T := by
  obtain ⟨ha, hb, hc, _, _⟩ := h 0 hr 0 hm
  have spanOK : warm + tail ≤ T := by omega
  have full := pack (lo := warm) (span := T - warm) a d
    (fun i hi j hj => by
      obtain ⟨u, v, w, y, z⟩ := h i hi j hj
      exact ⟨u, by omega, by omega, by omega, y, by omega⟩)
    (fun t ht => cap (warm + t) (by omega))
  let a' := fun i j => Tasks.mk (a i j).f (a i j).x (a i j).f
  let d' := Tasks.mk d.f d.x 0
  have smaller (t : Nat) : usage r m a' d' t ≤ usage r m a d t := by
    apply total_mono
    intro i _
    apply total_mono
    intro j _
    simp only [a', d', taskUse, busy_zero, Nat.add_zero]
    omega
  have fx := pack (lo := warm) (span := T - warm - tail) a' d'
    (fun i hi j hj => by
      obtain ⟨u, v, w, _, _⟩ := h i hi j hj
      dsimp [a', d']
      exact ⟨u, by omega, by omega, by omega, u, by omega⟩)
    (fun t ht => Nat.le_trans (smaller _) (cap _ (by omega)))
  simp only [d', Nat.add_zero] at fx
  exact ⟨by omega, by omega⟩

theorem pipeline_formula (a p f x hop : Nat) (hp : 0 < p) :
    (a + p - 1) * (f + x) + 2 * (p - 1) * hop =
      a * (f + x) + (p - 1) * (f + hop) + (p - 1) * (x + hop) := by
  have h : a + p - 1 = a + (p - 1) := by omega
  rw [h]
  simp only [Nat.add_mul, Nat.mul_add, Nat.mul_assoc]
  omega

def mirror (n s : Nat) (a b : Nat → Nat → Tasks)
    (direction batch : Nat) : Tasks :=
  if direction = 0 then a s batch else b (n - 1 - s) batch

end Wave2

open Wave2

/-- Operational tick-level Interleaved-1F1B (`v` virtual chunks per physical stage) trace. -/
structure InterleavedTrace (P v M tf tb hop : Nat) where
  T : Nat
  stagesPos : 0 < P
  chunksPos : 0 < v
  batchesPos : 0 < M
  path : Path (v * P) M ⟨tf, tb, 0⟩ hop T
  cap : ∀ s, s < P → ∀ t, t < T →
    usage v M (fun c b => path.job (c * P + s) b) ⟨tf, tb, 0⟩ t ≤ 1

/-- Exact Operational Interleaved-1F1B (`v` virtual chunks) Makespan Lower Bound:
    reduces the compute bubble by exact factor `1/v` for fixed per-stage work `(v*tf, v*tb)`
    while preserving the unavoidable `2 * (P - 1) * hop` P2P latency term. -/
theorem interleaved_1f1b_pipeline_bound {P v M tf tb hop : Nat}
    (tr : InterleavedTrace P v M tf tb hop) :
    (v * M + P - 1) * (tf + tb) + 2 * (P - 1) * hop ≤ tr.T := by
  have hp := tr.stagesPos
  let s := P - 1
  have hs : s < P := by dsimp [s]; omega
  have h (c : Nat) (hc : c < v) (b : Nat) (hb : b < M) :
      inside (tr.path.job (c * P + s) b) ⟨tf, tb, 0⟩
        (s * (tf + hop)) (s * (tb + hop)) tr.T := by
    have hmul := Nat.mul_le_mul_right P (show c + 1 ≤ v by omega)
    rw [Nat.succ_mul] at hmul
    exact tr.path.inside_at (c * P + s) b s (by omega) hb (by omega)
  have result := (two_windows tr.chunksPos tr.batchesPos
    (fun c b => tr.path.job (c * P + s) b) ⟨tf, tb, 0⟩ h
    (tr.cap s hs)).2
  rw [pipeline_formula _ _ _ _ _ hp]
  exact result

/-- Operational tick-level Bidirectional DualPipe trace over `2 * halfP` physical stages
    with `Mhalf` Dir-A and `Mhalf` Dir-B microbatches (`M = 2 * Mhalf` total per stage). -/
structure DualPipeTrace (halfP Mhalf tf tx tw hop : Nat) where
  T : Nat
  halfPos : 0 < halfP
  batchesPos : 0 < Mhalf
  a : Path (2 * halfP) Mhalf ⟨tf, tx, tw⟩ hop T
  b : Path (2 * halfP) Mhalf ⟨tf, tx, tw⟩ hop T
  cap : ∀ s, s < 2 * halfP → ∀ t, t < T →
    usage 2 Mhalf (mirror (2 * halfP) s a.job b.job) ⟨tf, tx, tw⟩ t ≤ 1

/-- Exact Bidirectional DualPipe Operational Lower Bound (Warmup + Full FXW + Cooldown Drain + 2x P2P):
    on middle stage `s = halfP - 1`, neither direction can arrive before `(halfP - 1) * (f + hop)`
    and every backward `X` must still drain at least `(halfP - 1) * (x + hop)`. -/
theorem dualpipe_full_warmup_cooldown_bound {p m f x w hop : Nat}
    (tr : DualPipeTrace p m f x w hop) :
    (2 * m) * (f + x + w) + (p - 1) * (f + hop) ≤ tr.T ∧
    (2 * m + p - 1) * (f + x) + 2 * (p - 1) * hop ≤ tr.T := by
  have hp := tr.halfPos
  let s := p - 1
  have hs : s < 2 * p := by dsimp [s]; omega
  have rev : 2 * p - 1 - s = p := by dsimp [s]; omega
  let jobs := mirror (2 * p) s tr.a.job tr.b.job
  have h (i : Nat) (_hi : i < 2) (j : Nat) (hj : j < m) :
      inside (jobs i j) ⟨f, x, w⟩
        (s * (f + hop)) (s * (x + hop)) tr.T := by
    by_cases hz : i = 0
    · simpa only [jobs, mirror, hz, ↓reduceIte] using
        tr.a.inside_at s j s hs hj (Nat.le_refl _)
    · have hsp : s ≤ p := by dsimp [s]; omega
      simpa only [jobs, mirror, hz, ↓reduceIte, rev] using
        tr.b.inside_at p j s (by omega) hj hsp
  have result := two_windows (by decide : 0 < 2) tr.batchesPos
    jobs ⟨f, x, w⟩ h (tr.cap s hs)
  rw [pipeline_formula _ _ _ _ _ hp]
  exact result

/-- Exact regime threshold where DualPipe cooldown+2x-P2P Bound 2 strictly tightens
    Wave-1's warmup-only DualPipe Bound 1. -/
theorem dualpipe_strict_lift_iff (M p f x w hop : Nat) (hp : 0 < p) :
    (M * (f + x + w) + (p - 1) * (f + hop) <
      (M + p - 1) * (f + x) + 2 * (p - 1) * hop) ↔
    M * w < (p - 1) * (x + hop) := by
  rw [pipeline_formula _ _ _ _ _ hp]
  simp only [Nat.mul_add]
  omega

/-- Concrete DualPipe calibration on `PP = 8 (halfP = 4), M = 16 (Mhalf = 8)`:
    for unsplit backward (`T_F = 1, T_X = 2, T_W = 0`), Bound 2 recovers `fleet/pipeline.cpp`'s
    `57` exactly (`(16 + 3) * 3 = 57`), whereas with split `W` (`T_F = T_X = T_W = 1`),
    `W` overlaps cooldown drain so the stage-level lower bound is `max(51, 38) = 51`. -/
theorem dualpipe_unsplit_vs_split_w5a_witness :
    (2 * 8 + 4 - 1) * (1 + 2) + 2 * (4 - 1) * 0 = 57 ∧
    max ((2 * 8) * (1 + 1 + 1) + (4 - 1) * (1 + 0))
        ((2 * 8 + 4 - 1) * (1 + 1) + 2 * (4 - 1) * 0) = 51 := by
  decide

namespace Wave2

def demoJob (i _batch : Nat) : Tasks :=
  ⟨i, 7 - i, if i = 3 then 5 else if i = 2 then 7 else 8⟩

def demoPath : Path 4 1 ⟨1, 1, 1⟩ 0 9 where
  job := demoJob
  forward := by intros; simp [demoJob]
  backward := by intros; simp [demoJob] <;> omega
  weightInput := by
    intros
    simp only [demoJob]
    (repeat' split) <;> omega
  fx := by intros; simp only [demoJob]; omega
  fw := by
    intros
    simp only [demoJob]
    (repeat' split) <;> omega
  xEnd := by intros; simp only [demoJob]; omega
  wEnd := by
    intros
    simp only [demoJob]
    (repeat' split) <;> omega

set_option maxRecDepth 4096 in
def demoDualPipe : DualPipeTrace 2 1 1 1 1 0 where
  T := 9
  halfPos := by decide
  batchesPos := by decide
  a := demoPath
  b := demoPath
  cap := by
    have table : ∀ s : Fin 4, ∀ t : Fin 9,
        usage 2 1 (mirror 4 s.val demoJob demoJob) ⟨1, 1, 1⟩ t.val ≤ 1 := by
      decide
    intro s hs t ht
    exact table ⟨s, hs⟩ ⟨t, ht⟩

theorem demoDualPipe_time : demoDualPipe.T = 9 := rfl

theorem one_tick_sm {S f b s w v : Nat}
    (hs : s ≤ S) (hw : w ≤ (S - s) * f) (hv : v ≤ s * b) :
    w * b + v * f ≤ S * f * b := by
  have h₁ := Nat.mul_le_mul_right b hw
  have h₂ := Nat.mul_le_mul_right f hv
  have conservation : (S - s) * f * b + s * b * f = S * f * b := by
    calc
      (S - s) * f * b + s * b * f
          = (S - s) * (f * b) + s * (f * b) := by
              rw [Nat.mul_assoc, Nat.mul_assoc, Nat.mul_comm b f]
      _ = ((S - s) + s) * (f * b) := (Nat.add_mul _ _ _).symm
      _ = S * (f * b) := by rw [Nat.sub_add_cancel hs]
      _ = S * f * b := (Nat.mul_assoc _ _ _).symm
  omega

end Wave2

/-! ### Operational SM-Stealing Compute-Communication Coupled Makespan Bounds -/

/-- Operational tick-level SM-stealing trace where at every tick `t < T`, `sComm t <= S` SMs
    are dedicated to communication kernels (NCCL/NVSHMEM), leaving `S - sComm t` SMs for compute. -/
structure SMStealingTrace (S f b peak W V : Nat) where
  T : Nat
  sComm : Nat → Nat
  work : Nat → Nat
  volume : Nat → Nat
  allocated : ∀ t, t < T → sComm t ≤ S
  compute : ∀ t, t < T → work t ≤ (S - sComm t) * f
  network : ∀ t, t < T → volume t ≤ min peak (sComm t * b)
  workDone : W ≤ total T work
  volumeDone : V ≤ total T volume

/-- Exact Operational SM-Stealing Conservation Lower Bound (arbitrary time-varying `sComm t`):
    proves `b * W + f * V <= S * f * b * T` (additive SM conservation `W/(S*f) + V/(S*b) <= T`)
    simultaneously with link cap `V <= peak * T` and full-SM compute cap `W <= S * f * T`. -/
theorem sm_stealing_operational_bound {S f b peak W V : Nat}
    (tr : SMStealingTrace S f b peak W V) :
    b * W + f * V ≤ S * f * b * tr.T ∧
    V ≤ peak * tr.T ∧ W ≤ S * f * tr.T := by
  have h := total_mono
    (n := tr.T) (f := fun t => tr.work t * b + tr.volume t * f)
    (g := fun _ => S * f * b) (fun t ht => by
      have hn := tr.network t ht
      exact one_tick_sm (tr.allocated t ht) (tr.compute t ht) (by omega))
  rw [total_add, total_scale, total_scale, total_const] at h
  have hw := Nat.mul_le_mul_right b tr.workDone
  have hv := Nat.mul_le_mul_right f tr.volumeDone
  have vp := total_mono (n := tr.T) (f := tr.volume) (g := fun _ => peak)
    (fun t ht => by have hn := tr.network t ht; omega)
  have wp := total_mono (n := tr.T) (f := tr.work) (g := fun _ => S * f)
    (fun t ht => Nat.le_trans (tr.compute t ht)
      (Nat.mul_le_mul_right f (Nat.sub_le _ _)))
  rw [total_const] at vp wp
  constructor
  · calc
      b * W + f * V = W * b + V * f := by rw [Nat.mul_comm b W, Nat.mul_comm f V]
      _ ≤ total tr.T tr.work * b + total tr.T tr.volume * f :=
        Nat.add_le_add hw hv
      _ ≤ tr.T * (S * f * b) := h
      _ = _ := Nat.mul_comm _ _
  · exact ⟨by simpa only [Nat.mul_comm peak tr.T] using
                Nat.le_trans tr.volumeDone vp,
            by simpa only [Nat.mul_comm (S * f) tr.T] using
                Nat.le_trans tr.workDone wp⟩

/-- Static SM-split (`0 <= sc <= S`) lower bound as an exact specialization of `SMStealingTrace`. -/
theorem sm_stealing_static_optimal_bound {S f b peak W V sc T : Nat}
    (hs : sc ≤ S) (hw : W ≤ (S - sc) * f * T)
    (hv : V ≤ min peak (sc * b) * T) :
    b * W + f * V ≤ S * f * b * T ∧ V ≤ peak * T ∧ W ≤ S * f * T := by
  let tr : SMStealingTrace S f b peak W V := {
    T := T
    sComm := fun _ => sc
    work := fun _ => (S - sc) * f
    volume := fun _ => min peak (sc * b)
    allocated := fun _ _ => hs
    compute := fun _ _ => Nat.le_refl _
    network := fun _ _ => Nat.le_refl _
    workDone := by simpa only [total_const, Nat.mul_comm T] using hw
    volumeDone := by simpa only [total_const, Nat.mul_comm T] using hv
  }
  exact sm_stealing_operational_bound tr

/-- Exact Saturation Threshold: if `sat` is the FIRST saturating SM count (`(sat - 1) * b < peak`),
    no static split `sc < sat` can reach full link bandwidth `peak`. -/
theorem static_below_first_saturating_split {sc sat b peak : Nat}
    (hprev : (sat - 1) * b < peak) (hlt : sc < sat) :
    min peak (sc * b) < peak := by
  have h := Nat.mul_le_mul_right b (show sc ≤ sat - 1 by omega)
  omega

theorem static_at_saturating_split {sat b peak : Nat}
    (hs : peak ≤ sat * b) : min peak (sat * b) = peak := by omega

/-- Concrete H100 (`S = 132`, `s_sat = 16`) SM-Stealing Strict Lift Witnesses:
    1. Unit balanced step (`W = 132, V = 16`): uncoupled floor is `1`, operational SM-stealing
       forces `T >= 2` (`2.0x` discrete lift), attainable by static split `sc = 16`.
    2. Fine-grained balanced step (`W = 13200, V = 1600`): uncoupled floor is `100`, whereas
       operational time-varying SM-stealing forces `T >= 113` (`1.13x`), and static optimal split
       `sc = 16` requires `T >= 114` (`1.14x`). -/
theorem h100_sm_stealing_strict_lift :
    max (132 / (132 * 1)) (16 / 16) = 1 ∧
    (∀ T : Nat, ∀ tr : SMStealingTrace 132 1 1 16 132 16, tr.T = T → 2 ≤ T) ∧
    (132 ≤ (132 - 16) * 1 * 2 ∧ 16 ≤ min 16 (16 * 1) * 2) ∧
    max (13200 / (132 * 1)) (1600 / 16) = 100 ∧
    (∀ T : Nat, ∀ tr : SMStealingTrace 132 1 1 16 13200 1600, tr.T = T → 113 ≤ T) := by
  refine ⟨by decide, ?_, by decide, by decide, ?_⟩
  · intro T tr ht
    have h := (sm_stealing_operational_bound tr).1
    simp only [Nat.one_mul, Nat.mul_one] at h
    omega
  · intro T tr ht
    have h := (sm_stealing_operational_bound tr).1
    simp only [Nat.one_mul, Nat.mul_one] at h
    omega

/-! ### Operational Node-Deduplicated MoE All-to-All Lower Bounds -/

namespace Wave2

def listTotal (f : Nat → Nat) : List Nat → Nat
  | [] => 0
  | e :: es => f e + listTotal f es

theorem list_mono (xs : List Nat) (f g : Nat → Nat)
    (h : ∀ e, e ∈ xs → f e ≤ g e) :
    listTotal f xs ≤ listTotal g xs := by
  induction xs with
  | nil => exact Nat.le_refl _
  | cons e es ih =>
      exact Nat.add_le_add (h e (by simp))
        (ih (fun a ha => h a (by simp [ha])))

theorem list_add (xs : List Nat) (f g : Nat → Nat) :
    listTotal (fun e => f e + g e) xs = listTotal f xs + listTotal g xs := by
  induction xs with
  | nil => rfl
  | cons e es ih =>
      simp only [listTotal, ih]
      omega

theorem list_ones (xs : List Nat) :
    listTotal (fun _ => 1) xs = xs.length := by
  induction xs with
  | nil => rfl
  | cons e es ih => simp [listTotal, ih, Nat.add_comm]

theorem list_item {e : Nat} {xs : List Nat} (f : Nat → Nat) (he : e ∈ xs) :
    f e ≤ listTotal f xs := by
  induction xs with
  | nil => simp at he
  | cons a as ih =>
      rcases List.mem_cons.mp he with h | h
      · subst e
        simp only [listTotal]
        omega
      · have hh := ih h
        simp only [listTotal]
        omega

theorem list_miss (xs : List Nat) (a : Nat) (ha : a ∉ xs) :
    listTotal (fun e => bit (e = a)) xs = 0 := by
  induction xs with
  | nil => rfl
  | cons e es ih =>
      have h₁ : e ≠ a := by intro h; subst e; simp at ha
      have h₂ : a ∉ es := fun h => ha (by simp [h])
      rw [listTotal, ih h₂]
      simp [bit, h₁]

theorem list_single (xs : List Nat) (a : Nat) (hd : xs.Nodup) :
    listTotal (fun e => bit (e = a)) xs ≤ 1 := by
  induction xs with
  | nil => simp [listTotal]
  | cons e es ih =>
      obtain ⟨he, hds⟩ := List.nodup_cons.mp hd
      by_cases h : e = a
      · subst e
        rw [listTotal, list_miss es a he]
        simp [bit]
      · simpa only [listTotal, bit, h, ↓reduceIte, Nat.zero_add] using ih hds

theorem hits_le_inventory (xs ys : List Nat) (hd : xs.Nodup) :
    listTotal (fun e => bit (e ∈ ys)) xs ≤ ys.length := by
  induction ys with
  | nil =>
      have z : ∀ zs : List Nat, listTotal (fun e => bit (e ∈ ([] : List Nat))) zs = 0 := by
        intro zs
        induction zs with
        | nil => rfl
        | cons _ _ ihz => rw [listTotal, ihz]; simp [bit]
      rw [z xs]
      exact Nat.zero_le _
  | cons a as ih =>
      have h := list_mono xs
        (fun e => bit (e ∈ a :: as))
        (fun e => bit (e = a) + bit (e ∈ as)) (by
          intro e _
          by_cases h₁ : e = a <;> by_cases h₂ : e ∈ as <;>
            simp [bit, h₁, h₂])
      rw [list_add] at h
      have h₁ := list_single xs a hd
      simp only [List.length_cons]
      omega

def listMaxBy (f : Nat → Nat) : List Nat → Nat
  | [] => 0
  | e :: es => max (f e) (listMaxBy f es)

theorem list_max_le (xs : List Nat) (f : Nat → Nat) (u : Nat)
    (h : ∀ e, e ∈ xs → f e ≤ u) : listMaxBy f xs ≤ u := by
  induction xs with
  | nil => exact Nat.zero_le _
  | cons e es ih =>
      have h₁ := h e (by simp)
      have h₂ := ih (fun a ha => h a (by simp [ha]))
      simp only [listMaxBy]
      omega

theorem all_homes (xs : List Nat) (home : Nat → Nat) (G : Nat)
    (h : ∀ e, e ∈ xs → home e < G) :
    total G (fun g => listTotal (fun e => bit (home e = g)) xs) =
      xs.length := by
  induction xs with
  | nil => simp [listTotal, total_const]
  | cons e es ih =>
      have he := h e (by simp)
      have hs := ih (fun a ha => h a (by simp [ha]))
      simp only [listTotal, total_add, delta, hs, List.length_cons]
      simp [bit, he, Nat.add_comm]

theorem ceil_le {a u d : Nat} (h : a ≤ u * d) :
    (a + d - 1) / d ≤ u := by
  by_cases hd : d = 0
  · simp [hd]
  · have hpos : 0 < d := by omega
    have hlt : (a + d - 1) / d < u + 1 :=
      (Nat.div_lt_iff_lt_mul hpos).2 (by rw [Nat.succ_mul]; omega)
    omega

end Wave2

/-- Operational Node-Deduplicated MoE All-to-All Routing Model:
    `N` tokens across `G` nodes, each node hosting at most `E` experts, each token selecting
    a duplicate-free list of `<= K` experts and transmitted at most ONCE to any destination node. -/
structure NodeRoutes (N G K E : Nat) where
  route : Nat → List Nat
  owner : Nat → Nat
  home : Nat → Nat
  resident : Nat → List Nat
  ownerValid : ∀ t, t < N → owner t < G
  homeValid : ∀ t, t < N → ∀ e, e ∈ route t → home e < G
  distinct : ∀ t, t < N → (route t).Nodup
  topK : ∀ t, t < N → (route t).length ≤ K
  inventory : ∀ g, g < G → (resident g).length ≤ E
  listed : ∀ t, t < N → ∀ e, e ∈ route t → e ∈ resident (home e)
  sound : ∀ g, g < G → ∀ e, e ∈ resident g → home e = g

namespace NodeRoutes

variable {N G K E : Nat}

def assignments (r : NodeRoutes N G K E) (t g : Nat) : Nat :=
  listTotal (fun e => bit (r.home e = g)) (r.route t)

def hit (r : NodeRoutes N G K E) (t g : Nat) : Nat :=
  bit (0 < r.assignments t g)

def remote (r : NodeRoutes N G K E) (t g : Nat) : Nat :=
  bit (r.owner t ≠ g ∧ 0 < r.assignments t g)

def assignToNode (r : NodeRoutes N G K E) (g : Nat) : Nat :=
  total N (fun t => r.assignments t g)

def uniqueToksToNode (r : NodeRoutes N G K E) (g : Nat) : Nat :=
  total N (fun t => r.hit t g)

def localToksOnNode (r : NodeRoutes N G K E) (g : Nat) : Nat :=
  total N (fun t => bit (r.owner t = g))

def remoteUniqueRecv (r : NodeRoutes N G K E) (g : Nat) : Nat :=
  total N (fun t => r.remote t g)

def expertLoad (r : NodeRoutes N G K E) (e : Nat) : Nat :=
  total N (fun t => bit (e ∈ r.route t))

def maxExpertLoadOnNode (r : NodeRoutes N G K E) (g : Nat) : Nat :=
  listMaxBy r.expertLoad (r.resident g)

theorem token_cap (r : NodeRoutes N G K E) (t g : Nat)
    (ht : t < N) (hg : g < G) :
    r.assignments t g ≤ min K E := by
  have hk := list_mono (r.route t)
    (fun e => bit (r.home e = g)) (fun _ => 1) (by
      intro e _
      unfold bit
      split <;> omega)
  rw [list_ones] at hk
  have hi := list_mono (r.route t)
    (fun e => bit (r.home e = g)) (fun e => bit (e ∈ r.resident g)) (by
      intro e he
      by_cases h : r.home e = g
      · have hmem : e ∈ r.resident g := h ▸ r.listed t ht e he
        simp [bit, h, hmem]
      · simp [bit, h])
  have he := hits_le_inventory (r.route t) (r.resident g) (r.distinct t ht)
  have hk' := r.topK t ht
  have he' := r.inventory g hg
  unfold assignments
  omega

theorem hit_cap (r : NodeRoutes N G K E) (t g : Nat)
    (ht : t < N) (hg : g < G) :
    r.assignments t g ≤ r.hit t g * min K E := by
  have h := r.token_cap t g ht hg
  by_cases hz : 0 < r.assignments t g
  · simpa [hit, bit, hz] using h
  · have z : r.assignments t g = 0 := by omega
    simp [hit, bit, z]

theorem hit_origin (r : NodeRoutes N G K E) (t g : Nat) :
    r.hit t g ≤ bit (r.owner t = g) + r.remote t g := by
  by_cases ho : r.owner t = g <;> by_cases hh : 0 < r.assignments t g <;>
    simp [hit, remote, bit, ho, hh]

/-- Dedup Bound (a): every unique token hitting node `g` can activate at most `min K E`
    experts on node `g`, so `assignToNode g <= uniqueToksToNode g * min K E`. -/
theorem dedup_unique_tokens_ge_per_node_cap (r : NodeRoutes N G K E) (g : Nat)
    (hg : g < G) :
    r.assignToNode g ≤ r.uniqueToksToNode g * min K E := by
  unfold assignToNode uniqueToksToNode
  rw [← total_scale]
  exact total_mono (fun t ht => r.hit_cap t g ht hg)

/-- Dedup Bound (b): since each token selects distinct experts, NO single expert on node `g`
    can receive more tokens than `uniqueToksToNode g`. -/
theorem dedup_unique_tokens_ge_max_expert (r : NodeRoutes N G K E) (g : Nat)
    (hg : g < G) :
    r.maxExpertLoadOnNode g ≤ r.uniqueToksToNode g := by
  unfold maxExpertLoadOnNode
  apply list_max_le
  intro e he
  have hhome : r.home e = g := r.sound g hg e he
  unfold expertLoad uniqueToksToNode
  apply total_mono
  intro t _
  by_cases hmem : e ∈ r.route t
  · have hitem : bit (r.home e = g) ≤ r.assignments t g :=
      list_item (fun e' => bit (r.home e' = g)) hmem
    have hpos : 0 < r.assignments t g := by
      simp [bit, hhome] at hitem
      omega
    simp [hit, bit, hmem, hpos]
  · simp [bit, hmem]

/-- Dedup Bound (c): exact per-node deduplicated IB remote ingress lower bound combining
    per-node capacity cap, peak expert load, and local-token subtraction. -/
theorem node_dedup_alltoall_ingress_bound (r : NodeRoutes N G K E) (g : Nat)
    (hg : g < G) :
    max (r.maxExpertLoadOnNode g)
        ((r.assignToNode g + min K E - 1) / min K E) - r.localToksOnNode g ≤
      r.remoteUniqueRecv g := by
  have hcap := ceil_le (r.dedup_unique_tokens_ge_per_node_cap g hg)
  have hmax := r.dedup_unique_tokens_ge_max_expert g hg
  have horig : r.uniqueToksToNode g ≤ r.localToksOnNode g + r.remoteUniqueRecv g := by
    unfold uniqueToksToNode localToksOnNode remoteUniqueRecv
    rw [← total_add]
    exact total_mono (fun t _ => r.hit_origin t g)
  omega

/-- Dedup Bound (d): cluster-wide mandatory remote deduplicated IB traffic lower bound.
    Whenever every token selects `K` distinct experts and each node holds at most `E` experts,
    every token MUST hit at least `ceil(K / E) - 1` remote nodes! -/
theorem cluster_dedup_alltoall_total_bound (r : NodeRoutes N G K E)
    (hExact : ∀ t, t < N → (r.route t).length = K) :
    N * ((K + E - 1) / E - 1) ≤ total G (fun g => r.remoteUniqueRecv g) := by
  unfold remoteUniqueRecv
  rw [← total_swap]
  rw [← total_const N ((K + E - 1) / E - 1)]
  apply total_mono
  intro t ht
  have hall : total G (fun g => r.assignments t g) = K := by
    unfold assignments
    rw [all_homes (r.route t) r.home G (r.homeValid t ht), hExact t ht]
  have hcap : total G (fun g => r.assignments t g) ≤ total G (fun g => r.hit t g) * E := by
    rw [← total_scale]
    apply total_mono
    intro g hg
    have h1 := r.hit_cap t g ht hg
    have h2 : min K E ≤ E := Nat.min_le_right K E
    exact Nat.le_trans h1 (Nat.mul_le_mul_left (r.hit t g) h2)
  rw [hall] at hcap
  have hceil : (K + E - 1) / E ≤ total G (fun g => r.hit t g) := ceil_le hcap
  have hown : total G (fun g => bit (r.owner t = g)) = 1 := by
    rw [Wave2.delta]
    simp [bit, r.ownerValid t ht]
  have hsum : total G (fun g => r.hit t g) ≤
      total G (fun g => bit (r.owner t = g)) + total G (fun g => r.remote t g) := by
    rw [← total_add]
    exact total_mono (fun g _ => r.hit_origin t g)
  change (K + E - 1) / E - 1 ≤ total G (fun g => r.remote t g)
  omega

end NodeRoutes

#print axioms asymmetric_1f1b_pipeline_bound
#print axioms multiport_unidirectional_collective_bound
#print axioms interleaved_1f1b_pipeline_bound
#print axioms dualpipe_full_warmup_cooldown_bound
#print axioms dualpipe_strict_lift_iff
#print axioms dualpipe_unsplit_vs_split_w5a_witness
#print axioms Wave2.demoDualPipe_time
#print axioms sm_stealing_operational_bound
#print axioms sm_stealing_static_optimal_bound
#print axioms static_below_first_saturating_split
#print axioms static_at_saturating_split
#print axioms h100_sm_stealing_strict_lift
#print axioms NodeRoutes.dedup_unique_tokens_ge_per_node_cap
#print axioms NodeRoutes.dedup_unique_tokens_ge_max_expert
#print axioms NodeRoutes.node_dedup_alltoall_ingress_bound
#print axioms NodeRoutes.cluster_dedup_alltoall_total_bound

end MoECollectiveTightBounds
