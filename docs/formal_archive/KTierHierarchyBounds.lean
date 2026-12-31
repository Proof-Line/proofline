import Std

namespace PerfRuler.KTier

/-!
# Exact K-Tier Memory Hierarchy Lower Bounds (Proofline v3+)

Formalizes from an operational multi-tier trace model (zero Mathlib, pure `Std`):
1. **Cumulative Capacity Soundness & Inclusive Tightening** (`cumulative_capacity_sound`,
   `inclusive_strictly_tighter_than_exclusive`): proves Proofline's Lemma 3.1 across
   nested tiers with fan-in, inclusive vs exclusive caches, and non-inclusive local
   storage (RF/SMEM/TMEM), plus fixes the unbounded-tier (`Limit.top`) warm-cache bug.
2. **Directional Compulsory Traffic & Cache-Line / Sector Granularity Amplification**
   (`compulsory_sound`, `line_granularity_sound`, `distinct_lines_sector_amplification`):
   proves exact start/end resident subtraction AND Aggarwal-Vitter block/sector
   granularity rounding (`alignUp L q`) and scattered narrow-access amplification (`m * L`).
3. **Domainwise vs Pooled Multi-Epoch Red-Blue Pebbling Bound** (`epoch_sound`):
   proves the sharper `max(pooled, byDomain)` multi-domain segment bound under a
   permutation witness, plus records the formal arithmetic counterexample showing why
   unrestricted mixed-operator persistent summing in `graph_hk_for_tier` is unsound
   without a joint segment-work bound.
4. **Sharp Max-Bottleneck Composite Latency Bound with Arbitrary Pipelining**
   (`ktier_makespan`, `ktier_makespan_achievable_witness`): proves simultaneous
   per-interface bandwidth lower bounds under full inter-tier overlap AND constructs
   an explicit concrete 2-tier pipelined trace attaining the exact floor.
5. **Exact Strict-Tightening Cliff Theorems over 2-Level HBM/DRAM Roofline**
   (`tier_strictly_tightens_floor`, `capacity_cliff_strict_tightening`,
   `hk_bandwidth_capacity_cliff`, `sector_granularity_cliff`): proves exact algebraic
   conditions under which an intermediate cache tier (GPU L2, CPU L3) strictly beats
   the 2-level main-memory Roofline, with concrete H100 GPU & CPU L3 witnesses.
-/

def ceilDiv (a b : Nat) : Nat := (a + b - 1) / b

def alignUp (line bytes : Nat) : Nat := ceilDiv bytes line * line

theorem ceilDiv_le {a b t : Nat} (hb : 0 < b)
    (h : a ≤ b * t) : ceilDiv a b ≤ t := by
  apply Nat.le_of_lt_succ
  unfold ceilDiv
  apply (Nat.div_lt_iff_lt_mul hb).2
  rw [Nat.succ_mul]
  rw [Nat.mul_comm b t] at h
  omega

theorem le_ceilDiv_mul {a b : Nat} (hb : 0 < b) : a ≤ ceilDiv a b * b := by
  unfold ceilDiv
  have h := Nat.div_add_mod (a + b - 1) b
  have hmod : (a + b - 1) % b < b := Nat.mod_lt _ hb
  rw [Nat.mul_comm] at h
  omega

theorem alignUp_ge {L q : Nat} (hL : 0 < L) : q ≤ alignUp L q :=
  le_ceilDiv_mul hL

theorem alignUp_le_of_mul {L q n : Nat} (hL : 0 < L) (h : q ≤ n * L) :
    alignUp L q ≤ n * L := by
  unfold alignUp
  apply Nat.mul_le_mul_right L
  apply ceilDiv_le hL
  rw [Nat.mul_comm]
  exact h

theorem alignUp_mono {L q₁ q₂ : Nat} (hL : 0 < L) (h : q₁ ≤ q₂) :
    alignUp L q₁ ≤ alignUp L q₂ :=
  alignUp_le_of_mul hL (Nat.le_trans h (alignUp_ge hL))

theorem ceilDiv_mono {a₁ a₂ b : Nat} (h : a₁ ≤ a₂) :
    ceilDiv a₁ b ≤ ceilDiv a₂ b := by
  unfold ceilDiv
  exact Nat.div_le_div_right (by omega)

def total (f : α → Nat) : List α → Nat
  | [] => 0
  | x :: xs => f x + total f xs

theorem total_append (f : α → Nat) (xs ys : List α) :
    total f (xs ++ ys) = total f xs + total f ys := by
  induction xs with
  | nil => simp [total]
  | cons x xs ih => simp [total, ih, Nat.add_assoc]

theorem total_flat (f : β → Nat) (g : α → List β) (xs : List α) :
    total f (xs.flatMap g) = total (fun x => total f (g x)) xs := by
  induction xs with
  | nil => rfl
  | cons x xs ih => simp [total, total_append, ih]

theorem total_mono (xs : List α) {f g : α → Nat}
    (h : ∀ x ∈ xs, f x ≤ g x) : total f xs ≤ total g xs := by
  induction xs with
  | nil => exact Nat.le_refl 0
  | cons x xs ih =>
      exact Nat.add_le_add (h x List.mem_cons_self)
        (ih (fun y hy => h y (List.mem_cons_of_mem x hy)))

theorem total_const (b : Nat) (xs : List α) :
    total (fun _ => b) xs = b * xs.length := by
  induction xs with
  | nil => simp [total]
  | cons x xs ih => simp [total, ih, Nat.mul_succ, Nat.add_comm]

theorem total_cap (xs : List α) (f : α → Nat) (b : Nat)
    (h : ∀ x ∈ xs, f x ≤ b) : total f xs ≤ b * xs.length := by
  simpa only [total_const] using
    (total_mono xs (f := f) (g := fun _ => b) h)

theorem total_floor (xs : List α) (f : α → Nat) (b : Nat)
    (h : ∀ x ∈ xs, b ≤ f x) : b * xs.length ≤ total f xs := by
  simpa only [total_const] using
    (total_mono xs (f := fun _ => b) (g := f) h)

theorem total_lmul (b : Nat) (f : α → Nat) (xs : List α) :
    total (fun x => b * f x) xs = b * total f xs := by
  induction xs with
  | nil => simp [total]
  | cons x xs ih => simp [total, ih, Nat.mul_add]

theorem total_succ (f : α → Nat) (xs : List α) :
    total (fun x => f x + 1) xs = total f xs + xs.length := by
  induction xs with
  | nil => rfl
  | cons x xs ih =>
      simp only [total, List.length_cons, ih]
      omega

theorem total_perm (f : α → Nat) {xs ys : List α}
    (h : xs.Perm ys) : total f xs = total f ys := by
  induction h with
  | nil => rfl
  | cons x _ ih => simp only [total, ih]
  | swap x y zs => simp only [total]; omega
  | trans _ _ ih₁ ih₂ => exact ih₁.trans ih₂

theorem flat_length (g : α → List β) (xs : List α) :
    (xs.flatMap g).length = total (fun x => (g x).length) xs := by
  induction xs with
  | nil => rfl
  | cons x xs ih => simp [total, ih]

/-! ## 1. Finite/Unbounded Capacity & Cumulative Capacity Soundness (Lemma 3.1) -/

inductive Limit where
  | fin (n : Nat)
  | top
  deriving DecidableEq, Repr

def configuredCapacity : Nat → Limit
  | 0 => .top
  | n + 1 => .fin (n + 1)

def Fits : Limit → Nat → Prop
  | .fin n, x => x ≤ n
  | .top, _ => True

def plus : Limit → Limit → Limit
  | .fin a, .fin b => .fin (a + b)
  | _, _ => .top

def larger : Limit → Limit → Limit
  | .fin a, .fin b => .fin (max a b)
  | _, _ => .top

def copies (k : Nat) : Limit → Limit
  | .fin a => .fin (k * a)
  | .top => if k = 0 then .fin 0 else .top

def debt : Limit → Nat → Nat
  | .fin a, n => n - a
  | .top, _ => 0

theorem fits_down {a : Limit} {x y : Nat}
    (h : x ≤ y) (hy : Fits a y) : Fits a x := by
  cases a with
  | top => trivial
  | fin n => exact Nat.le_trans h hy

theorem fits_plus {a b : Limit} {x y : Nat}
    (hx : Fits a x) (hy : Fits b y) : Fits (plus a b) (x + y) := by
  cases a <;> cases b <;> simp_all [Fits, plus] <;> omega

theorem fits_larger_left {a b : Limit} {x : Nat}
    (h : Fits a x) : Fits (larger a b) x := by
  cases a <;> cases b <;> simp_all [Fits, larger] <;> omega

theorem debt_paid {a : Limit} {n kept paid : Nat}
    (hk : Fits a kept) (hn : n ≤ kept + paid) : debt a n ≤ paid := by
  cases a <;> simp_all [debt, Fits] <;> omega

theorem cover_length {xs left right : List Nat} {a b : Limit}
    (hd : xs.Nodup) (hc : xs ⊆ left ++ right)
    (hl : Fits a left.length) (hr : Fits b right.length) :
    Fits (plus a b) xs.length := by
  apply fits_down _ (fits_plus hl hr)
  simpa only [List.length_append] using hd.length_le_of_subset hc

theorem group_capacity {xs : List α} (g : α → List Nat)
    {a : Limit} {k : Nat} (hk : xs.length ≤ k)
    (h : ∀ x ∈ xs, Fits a (g x).length) :
    Fits (copies k a) (xs.flatMap g).length := by
  cases a with
  | fin b =>
      change (xs.flatMap g).length ≤ k * b
      rw [flat_length]
      have ht := total_cap xs (fun x => (g x).length) b h
      have hm := Nat.mul_le_mul_left b hk
      calc
        _ ≤ b * xs.length := ht
        _ ≤ b * k := hm
        _ = _ := Nat.mul_comm _ _
  | top =>
      by_cases hz : k = 0
      · subst k
        cases xs <;> simp_all [copies, Fits]
      · simp [copies, hz, Fits]

structure Tier where
  capacity : Limit
  domains : Nat
  inclusive : Bool
  onChip : Bool
  nonInclusiveStorage : Bool

def Tier.exempt (t : Tier) : Bool := t.onChip || t.nonInclusiveStorage

structure Summary where
  domains : Nat
  live : Limit
  exempt : Limit
  deriving DecidableEq, Repr

def fan (t : Tier) (below : Summary) : Nat :=
  ceilDiv below.domains (max 1 t.domains)

/- Head is the outer tier; tail is its inner hierarchy. -/
def summary : List Tier → Summary
  | [] => ⟨1, .fin 0, .fin 0⟩
  | t :: ts =>
      let b := summary ts
      let r := fan t b
      let inner := copies r b.live
      let extra := copies r b.exempt
      ⟨max 1 t.domains,
       if t.inclusive then larger (plus t.capacity extra) inner
       else plus t.capacity inner,
       plus extra (if t.exempt then t.capacity else .fin 0)⟩

structure Geometry where
  groupSize : Nat
  effectiveDomains : Nat
  perGroup : Limit
  aggregate : Limit
  deriving DecidableEq, Repr

def resolve (below : Summary) (requested : Nat) (allowPeers : Bool) :
    Geometry :=
  let p := max 1 below.domains
  let g := if allowPeers then min p (max 1 requested) else 1
  ⟨g, ceilDiv p g, copies g below.live, copies p below.live⟩

structure Pool where
  live : List Nat
  exempt : List Nat

def Legal : List Tier → Pool → Prop
  | [], u => u.live = [] ∧ u.exempt = []
  | t :: ts, u =>
      ∃ (own : List Nat) (kids : List Pool),
        kids.length ≤ fan t (summary ts) ∧
        (∀ v ∈ kids, Legal ts v) ∧
        Fits t.capacity own.length ∧
        u.live.Nodup ∧ u.exempt.Nodup ∧
        u.live ⊆ own ++ kids.flatMap Pool.live ∧
        (t.inclusive = true →
            u.live ⊆ own ++ kids.flatMap Pool.exempt) ∧
        u.exempt ⊆ kids.flatMap Pool.exempt ++
          (if t.exempt then own else [])

theorem cumulative_capacity_sound (ts : List Tier) (u : Pool)
    (h : Legal ts u) :
    Fits (summary ts).live u.live.length ∧
    Fits (summary ts).exempt u.exempt.length := by
  induction ts generalizing u with
  | nil =>
      obtain ⟨ha, he⟩ := h
      simp [summary, Fits, ha, he]
  | cons t ts ih =>
      obtain ⟨own, kids, hk, hv, hc, hd, he, hu, hi, hx⟩ := h
      have hLive := group_capacity Pool.live hk
        (fun v hm => (ih v (hv v hm)).1)
      have hExc := group_capacity Pool.exempt hk
        (fun v hm => (ih v (hv v hm)).2)
      have hOwn :
          Fits (if t.exempt then t.capacity else .fin 0)
            ((if t.exempt then own else []).length) := by
        cases e : t.exempt <;> simp_all [Fits]
      constructor
      · cases e : t.inclusive with
        | false =>
            simpa only [summary, e, Bool.false_eq_true, ↓reduceIte] using
              cover_length hd hu hc hLive
        | true =>
            have hSmall := cover_length hd (hi e) hc hExc
            simpa [summary, e] using
              (fits_larger_left
                (b := copies (fan t (summary ts)) (summary ts).live) hSmall)
      · exact cover_length he hx hExc hOwn

/-- Inclusive caching strictly tightens the cumulative capacity ceiling relative to
    exclusive caching whenever the outer tier has positive finite capacity `c > 0`,
    the inner hierarchy has strictly more cacheable than exempt bytes (`bLive > bExc`),
    and the fan-in `r ≥ 1`. Consequently, inclusive caching strictly tightens warm-cache
    compulsory spill whenever `V` falls in `(M_incl, M_excl]`. -/
theorem inclusive_strictly_tighter_than_exclusive
    (tExcl : Tier) (ts : List Tier)
    (c bLive bExc : Nat)
    (hCap : tExcl.capacity = .fin c)
    (hExclFlag : tExcl.inclusive = false)
    (hLive : (summary ts).live = .fin bLive)
    (hExc : (summary ts).exempt = .fin bExc)
    (hc : 0 < c)
    (hCacheable : bExc < bLive)
    (hFan : 0 < fan tExcl (summary ts)) :
    let tIncl : Tier := { tExcl with inclusive := true }
    ∃ mIncl mExcl : Nat,
      (summary (tIncl :: ts)).live = .fin mIncl ∧
      (summary (tExcl :: ts)).live = .fin mExcl ∧
      mIncl < mExcl ∧
      ∀ V : Nat, mIncl < V → V ≤ mExcl →
        0 = debt (.fin mExcl) V ∧ 0 < debt (.fin mIncl) V := by
  intro tIncl
  have hFanEq : fan tIncl (summary ts) = fan tExcl (summary ts) := rfl
  let r := fan tExcl (summary ts)
  refine ⟨max (c + r * bExc) (r * bLive), c + r * bLive, ?_, ?_, ?_, ?_⟩
  · simp [tIncl, summary, fan, hCap, hLive, hExc, copies, plus, larger, r]
  · simp [summary, hExclFlag, hCap, hLive, copies, plus, r]
  · have hlt1 : r * bExc < r * bLive := Nat.mul_lt_mul_of_pos_left hCacheable hFan
    have hlt2 : c + r * bExc < c + r * bLive := Nat.add_lt_add_left hlt1 c
    have hlt3 : r * bLive < c + r * bLive := by omega
    exact Nat.max_lt.mpr ⟨hlt2, hlt3⟩
  · intro V hV1 hV2
    simp only [debt]
    omega

/-! ## 2. Interface Events, Compulsory Floor, & Cache-Line / Sector Granularity -/

inductive Event where
  | rd (addr : Nat)
  | wr (addr : Nat)
  | op (tag : Nat)
  deriving DecidableEq, Repr

def reads : Event → List Nat
  | .rd x => [x]
  | _ => []

def writes : Event → List Nat
  | .wr x => [x]
  | _ => []

def bytes (e : Event) : Nat := (reads e).length + (writes e).length

def units (w : Nat → Nat) : Event → Nat
  | .op i => w i
  | _ => 0

theorem io_split (es : List Event) :
    total bytes es =
      (es.flatMap reads).length + (es.flatMap writes).length := by
  induction es with
  | nil => rfl
  | cons e es ih =>
      simp only [total, List.flatMap_cons, List.length_append, bytes, ih]
      omega

structure Boundary (es : List Event) (startCap endCap : Limit) where
  inputs : List Nat
  outputs : List Nat
  initial : List Nat
  finalResident : List Nat
  inputsDistinct : inputs.Nodup
  outputsDistinct : outputs.Nodup
  initialFits : Fits startCap initial.length
  finalFits : Fits endCap finalResident.length
  inputsCovered : inputs ⊆ initial ++ es.flatMap reads
  outputsCovered : outputs ⊆ finalResident ++ es.flatMap writes

def Boundary.floor {es a b} (c : Boundary es a b) : Nat :=
  debt a c.inputs.length + debt b c.outputs.length

theorem compulsory_sound {es a b} (c : Boundary es a b) :
    c.floor ≤ total bytes es := by
  have hr := c.inputsDistinct.length_le_of_subset c.inputsCovered
  have hw := c.outputsDistinct.length_le_of_subset c.outputsCovered
  simp only [List.length_append] at hr hw
  rw [io_split]
  exact Nat.add_le_add (debt_paid c.initialFits hr)
    (debt_paid c.finalFits hw)

/-! ### Cache-Line / Sector Granularity Model (Aggarwal-Vitter Block Transfers)

A physical interface with transfer granularity `L > 0` (e.g. 32B GPU HBM sector,
64B CPU cache line, 128B GPU L2 / Apple Silicon line) transfers data in whole
blocks of `L` bytes. Every byte-level transfer `rd addr` / `wr addr` must be
carried by a physical block transfer of `L` bytes, so:
1. If `txCount` block transfers occur and carry `rawBytes` total byte transfers,
   then `rawBytes ≤ txCount * L`, implying `alignUp L rawBytes ≤ txCount * L`.
2. If `m` distinct cache-line IDs (`addr / L`) appear in `es` (for instance, `m`
   strided/scattered narrow reads of width `w < L` each), at least `m` physical
   line transfers MUST occur, moving at least `m * L` bytes (amplification `L / w`!).
-/

structure BlockTransfer where
  lineId : Nat
  isWrite : Bool
  deriving DecidableEq, Repr

/-- Physical byte traffic of a list of cache-line / sector transfers of width `L`. -/
def blockBytes (L : Nat) (txs : List BlockTransfer) : Nat := txs.length * L

/-- A physical block trace `txs` with granularity `L > 0` realizes byte-event list `es`
    when: (a) total byte events cannot exceed total physical block capacity `txs.length * L`,
    and (b) every byte read/write address `x` has its cache-line `x / L` present in `txs`. -/
structure LineRealizes (L : Nat) (es : List Event) (txs : List BlockTransfer) : Prop where
  linePos : 0 < L
  capacityCover : total bytes es ≤ txs.length * L
  readLinesCovered : ∀ x ∈ es.flatMap reads,
    ∃ tx ∈ txs, tx.lineId = x / L ∧ tx.isWrite = false
  writeLinesCovered : ∀ x ∈ es.flatMap writes,
    ∃ tx ∈ txs, tx.lineId = x / L ∧ tx.isWrite = true

/-- **Cache-Line Alignment Lower Bound**: any physical block-granularity trace realizing
    byte floor `q ≤ total bytes es` moves at least `alignUp L q` bytes. -/
theorem line_granularity_sound {L q : Nat} {es : List Event} {txs : List BlockTransfer}
    (hReal : LineRealizes L es txs) (hq : q ≤ total bytes es) :
    alignUp L q ≤ blockBytes L txs := by
  unfold blockBytes
  exact alignUp_le_of_mul hReal.linePos (Nat.le_trans hq hReal.capacityCover)

/-- **Distinct Cache-Line / Sector Amplification Lower Bound**: if `reqLines` is a
    duplicate-free list of cache-line IDs (`addr / L`) touched by reads in `es`,
    then at least `reqLines.length * L` physical bytes cross the interface — even if
    only `w < L` useful bytes per line were requested (amplification factor `L / w`). -/
theorem distinct_lines_sector_amplification {L : Nat} {es : List Event}
    {txs : List BlockTransfer} {reqLines : List Nat}
    (hReal : LineRealizes L es txs)
    (hNodup : reqLines.Nodup)
    (hTouched : ∀ lid ∈ reqLines, ∃ x ∈ es.flatMap reads, x / L = lid) :
    reqLines.length * L ≤ blockBytes L txs := by
  have hSub : reqLines ⊆ txs.map BlockTransfer.lineId := by
    intro lid hlid
    obtain ⟨x, hx, hdiv⟩ := hTouched lid hlid
    obtain ⟨tx, htx, htxid, _⟩ := hReal.readLinesCovered x hx
    exact List.mem_map.mpr ⟨tx, htx, htxid.trans hdiv⟩
  have hLen : reqLines.length ≤ (txs.map BlockTransfer.lineId).length :=
    hNodup.length_le_of_subset hSub
  rw [List.length_map] at hLen
  exact Nat.mul_le_mul_right L hLen

/-- Strict sector amplification: when `m > 0` distinct lines each request only `w < L`
    useful bytes, physical line traffic `m * L` strictly exceeds raw useful bytes `m * w`. -/
theorem sector_amplification_strict {m w L : Nat} (hm : 0 < m) (hw : w < L) :
    m * w < m * L :=
  Nat.mul_lt_mul_of_pos_left hw hm

/-! ## 3. Multi-Epoch Domainwise vs Pooled Red-Blue Pebbling Bound -/

structure Lane where
  full : List (List Event)
  tail : List Event

def Lane.events (l : Lane) : List Event := l.full.flatMap id ++ l.tail

structure SegmentOK (w : Nat → Nat) (D S : Nat) (l : Lane) : Prop where
  fullWork : ∀ seg ∈ l.full, total (units w) seg ≤ D
  fullIO : ∀ seg ∈ l.full, S ≤ total bytes seg
  tailWork : total (units w) l.tail ≤ D

theorem lane_work {w D S l} (h : SegmentOK w D S l) :
    total (units w) l.events ≤ D * (l.full.length + 1) := by
  rw [Lane.events, total_append, total_flat, Nat.mul_succ]
  exact Nat.add_le_add (total_cap l.full _ D h.fullWork) h.tailWork

theorem lane_io {w D S l} (h : SegmentOK w D S l) :
    S * l.full.length ≤ total bytes l.events := by
  rw [Lane.events, total_append, total_flat]
  have hf := total_floor l.full (total bytes) S h.fullIO
  have heq : total (fun x => total bytes (id x)) l.full = total (total bytes) l.full := rfl
  rw [heq]
  omega

def laneRounds (w : Nat → Nat) (D : Nat) (l : Lane) : Nat :=
  ceilDiv (total (units w) l.events) D - 1

theorem lane_rounds {w D S l} (hd : 0 < D)
    (h : SegmentOK w D S l) : laneRounds w D l ≤ l.full.length := by
  have ht := ceilDiv_le hd (lane_work h)
  unfold laneRounds
  omega

theorem flush_work (w : Nat → Nat) (xs : List Nat) :
    total (units w) (xs.map Event.wr) = 0 := by
  induction xs with
  | nil => rfl
  | cons x xs ih => simp [total, units, ih]

theorem flush_io (xs : List Nat) :
    total bytes (xs.map Event.wr) = xs.length := by
  induction xs with
  | nil => rfl
  | cons x xs ih => simp [total, bytes, reads, writes, ih, Nat.add_comm]

structure Epochs (es : List Event) (endCap : Limit) where
  weight : Nat → Nat
  D : Nat
  S : Nat
  positiveD : 0 < D
  positiveS : 0 < S
  lanes : List Lane
  flush : List Nat
  flushFits : Fits endCap flush.length
  partition :
    (lanes.flatMap Lane.events).Perm (es ++ flush.map Event.wr)
  valid : ∀ l ∈ lanes, SegmentOK weight D S l

def Epochs.pooled {es cap} (c : Epochs es cap) : Nat :=
  ceilDiv (total (units c.weight) es) c.D - c.lanes.length

def Epochs.byDomain {es cap} (c : Epochs es cap) : Nat :=
  total (laneRounds c.weight c.D) c.lanes

def Epochs.floor {es cap} (c : Epochs es cap) : Nat :=
  debt cap (c.S * max c.pooled c.byDomain)

theorem epoch_sound {es cap} (c : Epochs es cap) :
    c.floor ≤ total bytes es := by
  let nf := total (fun l : Lane => l.full.length) c.lanes
  have workEq :
      total (units c.weight) (c.lanes.flatMap Lane.events) =
      total (units c.weight) es := by
    simpa only [total_append, flush_work, Nat.add_zero] using
      total_perm (units c.weight) c.partition
  have ioEq :
      total bytes (c.lanes.flatMap Lane.events) =
      total bytes es + c.flush.length := by
    simpa only [total_append, flush_io] using total_perm bytes c.partition

  have hWork : total (units c.weight) es ≤
      c.D * (nf + c.lanes.length) := calc
    _ = total (fun l => total (units c.weight) l.events) c.lanes := by
          rw [← workEq, total_flat]
    _ ≤ total (fun l : Lane => c.D * (l.full.length + 1)) c.lanes :=
          total_mono c.lanes (fun l hl => lane_work (c.valid l hl))
    _ = _ := by rw [total_lmul, total_succ]

  have hPooled : c.pooled ≤ nf := by
    have h := ceilDiv_le c.positiveD hWork
    unfold Epochs.pooled
    omega
  have hDomain : c.byDomain ≤ nf :=
    total_mono c.lanes (fun l hl => lane_rounds c.positiveD (c.valid l hl))

  have hIO : c.S * nf ≤ total bytes es + c.flush.length := calc
    _ = total (fun l : Lane => c.S * l.full.length) c.lanes :=
          (total_lmul c.S (fun l : Lane => l.full.length) c.lanes).symm
    _ ≤ total (fun l => total bytes l.events) c.lanes :=
          total_mono c.lanes (fun l hl => lane_io (c.valid l hl))
    _ = total bytes (c.lanes.flatMap Lane.events) :=
          (total_flat bytes Lane.events c.lanes).symm
    _ = _ := ioEq

  have hm := Nat.mul_le_mul_left c.S (Nat.max_le.mpr ⟨hPooled, hDomain⟩)
  apply debt_paid c.flushFits
  omega

/-! ## 4. K-Tier Concurrent Pipelined Makespan Lower Bound (With Line Granularity) -/

def peak (f : α → Nat) : List α → Nat
  | [] => 0
  | x :: xs => max (f x) (peak f xs)

theorem peak_le (xs : List α) {f : α → Nat} {b : Nat}
    (h : ∀ x ∈ xs, f x ≤ b) : peak f xs ≤ b := by
  induction xs with
  | nil => exact Nat.zero_le _
  | cons x xs ih =>
      exact Nat.max_le.mpr ⟨h x List.mem_cons_self,
        ih (fun y hy => h y (List.mem_cons_of_mem x hy))⟩

structure Cut (T : Nat) where
  bandwidth : Nat
  bandwidthPos : 0 < bandwidth
  lineSize : Nat
  lineSizePos : 0 < lineSize
  ticks : List (List Event)
  txTicks : List (List BlockTransfer)
  duration : ticks.length = T
  txDuration : txTicks.length = T
  tickCap : ∀ txTick ∈ txTicks, blockBytes lineSize txTick ≤ bandwidth
  realizes : LineRealizes lineSize (ticks.flatMap id) (txTicks.flatMap id)
  startCap : Limit
  endCap : Limit
  boundary : Boundary (ticks.flatMap id) startCap endCap
  budgets : List (Epochs (ticks.flatMap id) endCap)

def Cut.rawByteFloor {T} (c : Cut T) : Nat :=
  max c.boundary.floor (peak (fun b => b.floor) c.budgets)

def Cut.byteFloor {T} (c : Cut T) : Nat :=
  alignUp c.lineSize c.rawByteFloor

def Cut.timeFloor {T} (c : Cut T) : Nat :=
  ceilDiv c.byteFloor c.bandwidth

theorem interface_raw_bytes_sound {T} (c : Cut T) :
    c.rawByteFloor ≤ total bytes (c.ticks.flatMap id) :=
  Nat.max_le.mpr ⟨compulsory_sound c.boundary,
    peak_le c.budgets (fun b _ => epoch_sound b)⟩

theorem interface_bytes_sound {T} (c : Cut T) :
    c.byteFloor ≤ blockBytes c.lineSize (c.txTicks.flatMap id) :=
  line_granularity_sound c.realizes (interface_raw_bytes_sound c)

theorem interface_time_sound {T} (c : Cut T) : c.timeFloor ≤ T := by
  apply ceilDiv_le c.bandwidthPos
  have h1 := interface_bytes_sound c
  have h2 : blockBytes c.lineSize (c.txTicks.flatMap id) =
      total (blockBytes c.lineSize) c.txTicks := by
    unfold blockBytes
    rw [flat_length]
    have hmul : ∀ xs : List (List BlockTransfer),
        total (fun x => x.length) xs * c.lineSize =
          total (fun txs => txs.length * c.lineSize) xs := by
      intro xs
      induction xs with
      | nil => simp [total]
      | cons x xs ih => simp [total, Nat.add_mul, ih]
    exact hmul c.txTicks
  have h3 : total (blockBytes c.lineSize) c.txTicks ≤ c.bandwidth * c.txTicks.length :=
    total_cap c.txTicks (blockBytes c.lineSize) c.bandwidth c.tickCap
  rw [c.txDuration] at h3
  exact Nat.le_trans h1 (h2 ▸ h3)

/-- **K-Tier Composite Max-Bottleneck Latency Lower Bound**:
    Even under arbitrary concurrent pipelining across compute and all `K` memory
    interfaces (each enforcing its own compulsory, multi-epoch domainwise HK, and
    cache-line/sector granularity floor), makespan `T` is bounded below by the
    maximum across compute, critical-path span, and every tier interface. -/
theorem ktier_makespan {T work rate span : Nat} (cuts : List (Cut T))
    (hr : 0 < rate) (hw : work ≤ rate * T) (hs : span ≤ T) :
    max (ceilDiv work rate) (max span (peak Cut.timeFloor cuts)) ≤ T :=
  Nat.max_le.mpr ⟨ceilDiv_le hr hw,
    Nat.max_le.mpr ⟨hs, peak_le cuts (fun c _ => interface_time_sound c)⟩⟩

/-! ## 5. Exact Strict-Tightening Cliff Theorems over 2-Level HBM/DRAM Roofline -/

/-- **General Strict-Tightening Condition (Continuous & Discrete)**:
    An intermediate tier `k` with traffic `Qk` and bandwidth `Bk` strictly dominates
    outer main-memory tier `K` (`QK`, `BK`) in continuous time iff `QK * Bk < Qk * BK`,
    and strictly tightens the discrete tick floor whenever `ceilDiv QK BK < ceilDiv Qk Bk`. -/
theorem tier_strictly_tightens_floor {Qk Bk QK BK : Nat}
    (hBk : 0 < Bk) (hBK : 0 < BK)
    (hStrict : ceilDiv QK BK < ceilDiv Qk Bk) :
    QK * Bk < Qk * BK ∧
    max (ceilDiv Qk Bk) (ceilDiv QK BK) = ceilDiv Qk Bk ∧
    ceilDiv QK BK < max (ceilDiv Qk Bk) (ceilDiv QK BK) := by
  have hCont : QK * Bk < Qk * BK := by
    cases Nat.lt_or_ge (QK * Bk) (Qk * BK) with
    | inl hlt => exact hlt
    | inr hLe =>
      have h1 : QK ≤ ceilDiv QK BK * BK := le_ceilDiv_mul hBK
      have h2 : Qk * BK ≤ (ceilDiv QK BK * BK) * Bk :=
        Nat.le_trans hLe (Nat.mul_le_mul_right Bk h1)
      have h3 : Qk * BK ≤ (Bk * ceilDiv QK BK) * BK := by
        simpa only [Nat.mul_comm, Nat.mul_left_comm, Nat.mul_assoc] using h2
      have h4 : Qk ≤ Bk * ceilDiv QK BK := Nat.le_of_mul_le_mul_right h3 hBK
      have h5 : ceilDiv Qk Bk ≤ ceilDiv QK BK := ceilDiv_le hBk h4
      omega
  exact ⟨hCont, Nat.max_eq_left (Nat.le_of_lt hStrict), by rw [Nat.max_eq_left (Nat.le_of_lt hStrict)]; exact hStrict⟩

/-- **Capacity-Cliff Strict Tightening (Warm / Working-Set Cliff)**:
    When working set `V` satisfies `Mk < V ≤ MK` (fits in outer cache `K-1` such as GPU L2
    or CPU L3, so warm outer spill `debt MK V = 0`, while inner tier `k-1` spills
    `V - Mk > 0`), tier `k` strictly tightens the floor from `0` to `ceilDiv (alignUp Lk (V - Mk)) Bk ≥ 1`. -/
theorem capacity_cliff_strict_tightening {V Mk MK Lk Bk BK : Nat}
    (hLk : 0 < Lk) (hBk : 0 < Bk)
    (hSpillInner : Mk < V) (hFitsOuter : V ≤ MK) :
    let qOuter := debt (.fin MK) V
    let qInner := alignUp Lk (debt (.fin Mk) V)
    qOuter = 0 ∧
    0 < qInner ∧
    ceilDiv qOuter BK = 0 ∧
    0 < ceilDiv qInner Bk ∧
    ceilDiv qOuter BK < max (ceilDiv qInner Bk) (ceilDiv qOuter BK) := by
  have hOut : debt (.fin MK) V = 0 := by simp [debt]; omega
  have hInPos : 0 < debt (.fin Mk) V := by simp [debt]; omega
  have hInAlign : 0 < alignUp Lk (debt (.fin Mk) V) :=
    Nat.lt_of_lt_of_le hInPos (alignUp_ge hLk)
  have hOutT : ceilDiv 0 BK = 0 := by
    unfold ceilDiv
    cases BK with
    | zero => simp
    | succ b => exact Nat.div_eq_of_lt (by omega)
  have hInT : 0 < ceilDiv (alignUp Lk (debt (.fin Mk) V)) Bk := by
    unfold ceilDiv
    exact Nat.div_pos (by omega) hBk
  refine ⟨hOut, hInAlign, by simpa [hOut] using hOutT, hInT, ?_⟩
  rw [hOut, hOutT]
  omega

/-- **Hong-Kung Bandwidth-Capacity Product Cliff (GEMM / Contraction Regime)**:
    Suppose tier `k` (fast capacity `Mk`, bandwidth `Bk`) and tier `K` (fast capacity `MK`,
    bandwidth `BK`) both satisfy the exact Hong-Kung cubic relation
    `Qk^2 * Mk = 4 * W^2` and `QK^2 * MK = 4 * W^2` (with `W > 0`), OR more generally
    `4 * W^2 ≤ Qk^2 * Mk` and `QK^2 * MK ≤ 4 * W^2`.
    Then the exact hardware ratio condition
      `Bk^2 * Mk < BK^2 * MK`  (equivalently `Bk / BK < sqrt(MK / Mk)`)
    IMPLIES `QK * Bk < Qk * BK`, i.e. intermediate tier `k` strictly beats the 2-level
    main-memory Roofline! -/
theorem hk_bandwidth_capacity_cliff {W Mk MK Bk BK Qk QK : Nat}
    (hW : 0 < W)
    (hInnerHK : 4 * W ^ 2 ≤ Qk ^ 2 * Mk)
    (hOuterHK : QK ^ 2 * MK ≤ 4 * W ^ 2)
    (hCliff : Bk ^ 2 * Mk < BK ^ 2 * MK) :
    QK * Bk < Qk * BK := by
  have h4WPos : 0 < 4 * W ^ 2 := by
    have : 0 < W ^ 2 := Nat.pow_pos hW
    omega
  have hSqStrict : (QK * Bk) ^ 2 * (Mk * MK) < (Qk * BK) ^ 2 * (Mk * MK) := by
    have hLHS : (QK * Bk) ^ 2 * (Mk * MK) = (QK ^ 2 * MK) * (Bk ^ 2 * Mk) := by
      simp only [Nat.mul_pow]; ac_rfl
    have hRHS : (Qk * BK) ^ 2 * (Mk * MK) = (Qk ^ 2 * Mk) * (BK ^ 2 * MK) := by
      simp only [Nat.mul_pow]; ac_rfl
    rw [hLHS, hRHS]
    have hStep1 : (QK ^ 2 * MK) * (Bk ^ 2 * Mk) ≤ (4 * W ^ 2) * (Bk ^ 2 * Mk) :=
      Nat.mul_le_mul_right _ hOuterHK
    have hStep2 : (4 * W ^ 2) * (Bk ^ 2 * Mk) < (4 * W ^ 2) * (BK ^ 2 * MK) :=
      Nat.mul_lt_mul_of_pos_left hCliff h4WPos
    have hStep3 : (4 * W ^ 2) * (BK ^ 2 * MK) ≤ (Qk ^ 2 * Mk) * (BK ^ 2 * MK) :=
      Nat.mul_le_mul_right _ hInnerHK
    exact Nat.lt_of_le_of_lt hStep1 (Nat.lt_of_lt_of_le hStep2 hStep3)
  have hSq : (QK * Bk) ^ 2 < (Qk * BK) ^ 2 := by
    cases Nat.lt_or_ge ((QK * Bk) ^ 2) ((Qk * BK) ^ 2) with
    | inl hlt => exact hlt
    | inr hLe =>
      have := Nat.mul_le_mul_right (Mk * MK) hLe
      omega
  cases Nat.lt_or_ge (QK * Bk) (Qk * BK) with
  | inl hlt => exact hlt
  | inr hLe =>
    have := Nat.pow_le_pow_left hLe 2
    omega

/-- **Sector-Granularity Cliff Theorem**:
    When `m > 0` distinct cache lines at tier `k` (line size `Lk`, bandwidth `Bk`)
    serve narrow accesses of width `w < Lk` while outer tier `K` (bandwidth `BK`)
    is modeled without line amplification (useful bytes `m * w`), tier `k` strictly
    dominates tier `K` whenever `w * Bk < Lk * BK` (Wait: `m * w * Bk < m * Lk * BK`
    iff `w * Bk < Lk * BK`? Careful: `T_k = m*Lk/Bk > m*w/BK = T_K` iff `w * Bk < Lk * BK`). -/
theorem sector_granularity_cliff {m w Lk Bk BK : Nat}
    (hm : 0 < m)
    (hRatio : w * Bk < Lk * BK) :
    (m * w) * Bk < (m * Lk) * BK := by
  have h1 : (m * w) * Bk = m * (w * Bk) := Nat.mul_assoc m w Bk
  have h2 : (m * Lk) * BK = m * (Lk * BK) := Nat.mul_assoc m Lk BK
  rw [h1, h2]
  exact Nat.mul_lt_mul_of_pos_left hRatio hm

/-! ## 6. Concrete Non-Vacuous Tightness & Hardware Witnesses -/

/-- Explicit achievable 2-tier pipelined trace hitting `ktier_makespan` with exact
    equality `T = 2` (Tier 1 L2: 128B/tick line=64B serving 256B -> 2 ticks;
    Tier 2 HBM: 64B/tick line=32B serving 64B -> 1 tick; Compute: 100/tick serving 150 -> 2 ticks). -/
def witnessTier1Events : List (List Event) :=
  [[.rd 0, .rd 1, .rd 64, .rd 65], [.rd 128, .rd 129, .rd 192, .rd 193]]

def witnessTier1Txs : List (List BlockTransfer) :=
  [[⟨0, false⟩, ⟨1, false⟩], [⟨2, false⟩, ⟨3, false⟩]]

def witnessTier2Events : List (List Event) :=
  [[.rd 0, .rd 32], []]

def witnessTier2Txs : List (List BlockTransfer) :=
  [[⟨0, false⟩, ⟨1, false⟩], []]

def witnessCutL2 : Cut 2 where
  bandwidth := 128
  bandwidthPos := by decide
  lineSize := 64
  lineSizePos := by decide
  ticks := witnessTier1Events
  txTicks := witnessTier1Txs
  duration := rfl
  txDuration := rfl
  tickCap := by
    intro txTick h
    simp [witnessTier1Txs] at h
    rcases h with rfl | rfl <;> decide
  realizes := {
    linePos := by decide
    capacityCover := by decide
    readLinesCovered := by
      intro x hx
      simp [witnessTier1Events, reads] at hx
      rcases hx with rfl | rfl | rfl | rfl | rfl | rfl | rfl | rfl
      · exact ⟨⟨0, false⟩, by decide, by decide, rfl⟩
      · exact ⟨⟨0, false⟩, by decide, by decide, rfl⟩
      · exact ⟨⟨1, false⟩, by decide, by decide, rfl⟩
      · exact ⟨⟨1, false⟩, by decide, by decide, rfl⟩
      · exact ⟨⟨2, false⟩, by decide, by decide, rfl⟩
      · exact ⟨⟨2, false⟩, by decide, by decide, rfl⟩
      · exact ⟨⟨3, false⟩, by decide, by decide, rfl⟩
      · exact ⟨⟨3, false⟩, by decide, by decide, rfl⟩
    writeLinesCovered := by
      intro x hx
      simp [witnessTier1Events, writes] at hx
  }
  startCap := .fin 0
  endCap := .fin 0
  boundary := {
    inputs := [0, 1, 64, 65, 128, 129, 192, 193]
    outputs := []
    initial := []
    finalResident := []
    inputsDistinct := by decide
    outputsDistinct := by decide
    initialFits := Nat.le_refl 0
    finalFits := Nat.le_refl 0
    inputsCovered := by
      intro x hx
      simp [witnessTier1Events, reads] at hx ⊢
      exact hx
    outputsCovered := by intro x hx; cases hx
  }
  budgets := []

def witnessCutHBM : Cut 2 where
  bandwidth := 64
  bandwidthPos := by decide
  lineSize := 32
  lineSizePos := by decide
  ticks := witnessTier2Events
  txTicks := witnessTier2Txs
  duration := rfl
  txDuration := rfl
  tickCap := by
    intro txTick h
    simp [witnessTier2Txs] at h
    rcases h with rfl | rfl <;> decide
  realizes := {
    linePos := by decide
    capacityCover := by decide
    readLinesCovered := by
      intro x hx
      simp [witnessTier2Events, reads] at hx
      rcases hx with rfl | rfl
      · exact ⟨⟨0, false⟩, by decide, by decide, rfl⟩
      · exact ⟨⟨1, false⟩, by decide, by decide, rfl⟩
    writeLinesCovered := by
      intro x hx
      simp [witnessTier2Events, writes] at hx
  }
  startCap := .fin 0
  endCap := .fin 0
  boundary := {
    inputs := [0, 32]
    outputs := []
    initial := []
    finalResident := []
    inputsDistinct := by decide
    outputsDistinct := by decide
    initialFits := Nat.le_refl 0
    finalFits := Nat.le_refl 0
    inputsCovered := by
      intro x hx
      simp [witnessTier2Events, reads] at hx ⊢
      exact hx
    outputsCovered := by intro x hx; cases hx
  }
  budgets := []

/-- Achievable witness: 2-tier trace satisfies `ktier_makespan` with exact equality `T = 2`
    and demonstrates distinct-line sector amplification (`4 * 64 = 256` bytes on L2 vs `8` raw bytes). -/
theorem ktier_makespan_achievable_witness :
    max (ceilDiv 150 100) (max 1 (peak Cut.timeFloor [witnessCutL2, witnessCutHBM])) = 2 ∧
    max (ceilDiv 150 100) (max 1 (peak Cut.timeFloor [witnessCutL2, witnessCutHBM])) ≤ 2 ∧
    4 * 64 ≤ blockBytes 64 (witnessCutL2.txTicks.flatMap id) := by
  refine ⟨by decide,
    ktier_makespan [witnessCutL2, witnessCutHBM] (work := 150) (rate := 100) (span := 1)
      (by decide) (by decide) (by decide),
    distinct_lines_sector_amplification witnessCutL2.realizes
      (reqLines := [0, 1, 2, 3]) (by decide) ?_⟩
  intro lid hlid
  simp at hlid
  rcases hlid with rfl | rfl | rfl | rfl
  · exact ⟨0, by decide, by decide⟩
  · exact ⟨64, by decide, by decide⟩
  · exact ⟨128, by decide, by decide⟩
  · exact ⟨192, by decide, by decide⟩

/-- Real-hardware H100 GPU witness for `hk_bandwidth_capacity_cliff`:
    SM on-chip `Mk = 512 KiB` (per SM; or 4 MiB cluster), L2 `MK = 50 MB` (`51200 KiB`),
    `B_L2 = 12000 GB/s`, `B_HBM = 3350 GB/s`:
    `12000^2 * 512 < 3350^2 * 51200` (L2 strictly beats HBM Roofline by ~2.79x in HK regime!). -/
theorem h100_l2_hk_cliff_witness :
    12000 ^ 2 * 512 < 3350 ^ 2 * 51200 ∧
    -- Even with 8-SM cluster (`4096 KiB`), `12000^2 * 4096 = 589824M > 574592M`,
    -- while for 1-SM (`512 KiB`) or 4-SM (`2048 KiB`), L2 strictly beats HBM:
    12000 ^ 2 * 2048 < 3350 ^ 2 * 51200 := by decide

/-- Real-hardware CPU L3 capacity-cliff witness (AMD EPYC / Intel Xeon):
    L2 per core `1 MB`, L3 per CCX `32 MB`: working set `V = 16 MB` spills L2 (`15 MB > 0`)
    while fitting in L3 (`0 MB` DRAM spill in warm regime). -/
theorem cpu_l3_capacity_cliff_witness :
    let qOuter := debt (.fin 32768) 16384
    let qInner := alignUp 64 (debt (.fin 1024) 16384)
    qOuter = 0 ∧ 0 < qInner ∧ ceilDiv qOuter 400 < max (ceilDiv qInner 2000) (ceilDiv qOuter 400) := by
  decide

/- Executable arithmetic witnesses for peer geometry, unbounded warm shelter,
   domainwise vs pooled epochs, and the 8-dot-product persistent HK counterexample. -/
example :
    resolve ⟨5, .fin 16, .fin 0⟩ 2 true =
      ⟨2, 3, .fin 32, .fin 80⟩ := by decide

example : debt .top 4096 = 0 ∧ debt (.fin 0) 4096 = 4096 := by decide

example :
    (ceilDiv 2 1 - 4 = 0) ∧
    (total (fun u => ceilDiv u 1 - 1) [2, 0, 0, 0] = 1) := by decide

example :
    64^3 < 100^2 * 3^3 ∧
    4 * 109 < 7 * 64 ∧
    (8 + 2 + 1) * 4 ≤ 64 ∧
    2 * 64 * 4 + 8 * 4 < 128 * (6 - 1) := by decide

#print axioms cumulative_capacity_sound
#print axioms inclusive_strictly_tighter_than_exclusive
#print axioms compulsory_sound
#print axioms line_granularity_sound
#print axioms distinct_lines_sector_amplification
#print axioms epoch_sound
#print axioms interface_bytes_sound
#print axioms interface_time_sound
#print axioms ktier_makespan
#print axioms tier_strictly_tightens_floor
#print axioms capacity_cliff_strict_tightening
#print axioms hk_bandwidth_capacity_cliff
#print axioms sector_granularity_cliff
#print axioms ktier_makespan_achievable_witness

/-! ## 7. Wave-2: Operational Little's Law In-Flight Concurrency Ceiling -/

private def tickSum (n : Nat) (f : Nat → Nat) : Nat :=
  total f (List.range n)

private theorem tickSum_zero (f : Nat → Nat) : tickSum 0 f = 0 := by
  simp [tickSum, total]

private theorem tickSum_succ (n : Nat) (f : Nat → Nat) :
    tickSum (n + 1) f = tickSum n f + f n := by
  simp [tickSum, List.range_succ, total_append, total]

private theorem tickSum_mono (n : Nat) (f g : Nat → Nat)
    (h : ∀ t, t < n → f t ≤ g t) : tickSum n f ≤ tickSum n g := by
  apply total_mono
  intro t ht
  exact h t (List.mem_range.mp ht)

private theorem tickSum_const (n c : Nat) :
    tickSum n (fun _ => c) = c * n := by
  simpa [tickSum] using total_const c (List.range n)

private theorem tickSum_cap (n c : Nat) (f : Nat → Nat)
    (h : ∀ t, t < n → f t ≤ c) : tickSum n f ≤ c * n := by
  calc
    tickSum n f ≤ tickSum n (fun _ => c) := tickSum_mono n _ _ h
    _ = c * n := tickSum_const n c

private theorem tickSum_add (n : Nat) (f g : Nat → Nat) :
    tickSum n (fun t => f t + g t) = tickSum n f + tickSum n g := by
  induction n with
  | zero => simp [tickSum_zero]
  | succ n ih => simp only [tickSum_succ, ih]; omega

private theorem total_rmul {α : Type} (xs : List α) (f : α → Nat) (k : Nat) :
    total f xs * k = total (fun x => f x * k) xs := by
  induction xs with
  | nil => simp [total]
  | cons x xs ih => simp only [total, Nat.add_mul, ih]

private theorem tickSum_exchange {α : Type} (n : Nat) (xs : List α) (v : α → Nat → Nat) :
    tickSum n (fun t => total (fun x => v x t) xs) =
      total (fun x => tickSum n (v x)) xs := by
  induction xs with
  | nil => simpa only [total, Nat.zero_mul] using tickSum_const n 0
  | cons x xs ih =>
    change tickSum n (fun t => v x t + total (fun y => v y t) xs) =
      tickSum n (v x) + total (fun y => tickSum n (v y)) xs
    rw [tickSum_add, ih]

private theorem tickSum_window (n a b w : Nat) :
    tickSum n (fun t => if a ≤ t ∧ t < b then w else 0) =
      (min n b - a) * w := by
  induction n with
  | zero => simp [tickSum_zero]
  | succ n ih =>
    rw [tickSum_succ, ih]
    by_cases h : a ≤ n ∧ n < b
    · have e : min (n + 1) b - a = (min n b - a) + 1 := by omega
      simp [h, e, Nat.add_mul]
    · have e : min (n + 1) b - a = min n b - a := by omega
      simp [h, e]

private theorem ceilDiv_le_iff {q d k : Nat} (hd : 0 < d) :
    ceilDiv q d ≤ k ↔ q ≤ k * d := by
  constructor
  · intro h
    exact Nat.le_trans (le_ceilDiv_mul hd) (Nat.mul_le_mul_right d h)
  · intro h
    exact ceilDiv_le hd (by simpa [Nat.mul_comm] using h)

private theorem ceilDiv_le_any {q d k : Nat} (h : q ≤ d * k) :
    ceilDiv q d ≤ k := by
  by_cases hd : d = 0
  · subst d
    have hq : q = 0 := by simpa using h
    subst q
    simp [ceilDiv]
  · exact ceilDiv_le (by omega) h

/-- A memory transaction with payload `size`, issue tick `issue`, and right-boundary
    completion tick `complete` (occupies ticks `issue ≤ t < complete`, retires in tick `complete - 1`). -/
structure MemTx where
  size : Nat
  issue : Nat
  complete : Nat
  deriving DecidableEq, Repr

def totalBytes (xs : List MemTx) : Nat := total MemTx.size xs

def MemTx.inFlightAt (x : MemTx) (t : Nat) : Nat :=
  if x.issue ≤ t ∧ t < x.complete then x.size else 0

def MemTx.completedIn (x : MemTx) (t : Nat) : Nat :=
  if t + 1 = x.complete then x.size else 0

/-- Operational finite-window trace under minimum round-trip latency `latency > 0`,
    maximum concurrent in-flight byte capacity `inflightCap`, and peak completion rate `peakBW`. -/
structure InFlightTrace (T latency inflightCap peakBW : Nat) where
  txs : List MemTx
  latency_pos : 0 < latency
  window : ∀ x ∈ txs, x.issue + latency ≤ x.complete ∧ x.complete ≤ T
  room : ∀ t : Fin T, total (fun x => x.inFlightAt t.val) txs ≤ inflightCap
  rate : ∀ t : Fin T, total (fun x => x.completedIn t.val) txs ≤ peakBW

/-- Exact double-counting identity over `(tick, transaction)` byte-ticks. -/
theorem inflight_byte_ticks_id {T L C P : Nat} (z : InFlightTrace T L C P) :
    tickSum T (fun t => total (fun x => x.inFlightAt t) z.txs) =
      total (fun x => (x.complete - x.issue) * x.size) z.txs := by
  rw [tickSum_exchange]
  apply Nat.le_antisymm <;> apply total_mono <;> intro x hx
  · rw [show x.inFlightAt = fun t => if x.issue ≤ t ∧ t < x.complete then x.size else 0 from rfl,
      tickSum_window, Nat.min_eq_right (z.window x hx).2]
    exact Nat.le_refl _
  · rw [show x.inFlightAt = fun t => if x.issue ≤ t ∧ t < x.complete then x.size else 0 from rfl,
      tickSum_window, Nat.min_eq_right (z.window x hx).2]
    exact Nat.le_refl _

/-- **Operational Little's Law In-Flight Ceiling**:
    Any trace moving `Q = totalBytes z.txs` bytes across an interface with minimum
    round-trip latency `L` and in-flight cap `C` satisfies `Q * L ≤ C * T`. -/
theorem littles_law_inflight_ceiling {T L C P : Nat} (z : InFlightTrace T L C P) :
    totalBytes z.txs * L ≤ C * T := by
  calc
    totalBytes z.txs * L = total (fun x => x.size * L) z.txs :=
      total_rmul z.txs MemTx.size L
    _ ≤ total (fun x => (x.complete - x.issue) * x.size) z.txs := by
      apply total_mono
      intro x hx
      have hw := (z.window x hx).1
      rw [Nat.mul_comm x.size L]
      exact Nat.mul_le_mul_right _ (by omega)
    _ = _ := (inflight_byte_ticks_id z).symm
    _ ≤ C * T := tickSum_cap T C _ (fun t ht => z.room ⟨t, ht⟩)

private theorem completed_once (T : Nat) (x : MemTx)
    (hp : 0 < x.complete) (he : x.complete ≤ T) :
    tickSum T x.completedIn = x.size := by
  have hf : x.completedIn =
      (fun t => if x.complete - 1 ≤ t ∧ t < x.complete then x.size else 0) := by
    funext t
    have h : (t + 1 = x.complete) ↔
        (x.complete - 1 ≤ t ∧ t < x.complete) := by omega
    simp only [MemTx.completedIn, h]
  rw [hf, tickSum_window, Nat.min_eq_right he]
  have h : x.complete - (x.complete - 1) = 1 := by omega
  simp [h]

/-- Peak bandwidth retirement bound: `Q ≤ P * T`. -/
theorem inflight_peak_bound {T L C P : Nat} (z : InFlightTrace T L C P) :
    totalBytes z.txs ≤ P * T := by
  calc
    totalBytes z.txs ≤ total (fun x => tickSum T x.completedIn) z.txs := by
      apply total_mono
      intro x hx
      obtain ⟨h₁, h₂⟩ := z.window x hx
      have hL := z.latency_pos
      rw [completed_once T x (by omega) h₂]
      exact Nat.le_refl _
    _ = _ := (tickSum_exchange T z.txs MemTx.completedIn).symm
    _ ≤ P * T := tickSum_cap T P _ (fun t ht => z.rate ⟨t, ht⟩)

/-- Cold-start minimum latency bound for any non-zero traffic trace. -/
theorem inflight_cold_latency {T L C P : Nat} (z : InFlightTrace T L C P)
    (hq : 0 < totalBytes z.txs) : L ≤ T := by
  cases h : z.txs with
  | nil => simp [totalBytes, h, total] at hq
  | cons x xs =>
    obtain ⟨h₁, h₂⟩ := z.window x (by simp [h])
    omega

/-- Coupled peak-BW + Little's-Law makespan lower bound (holds for all `Q ≥ 0`). -/
theorem inflight_coupled_makespan {T L C P : Nat} (z : InFlightTrace T L C P) :
    max (ceilDiv (totalBytes z.txs) P) (ceilDiv (totalBytes z.txs * L) C) ≤ T :=
  Nat.max_le.mpr
    ⟨ceilDiv_le_any (inflight_peak_bound z), ceilDiv_le_any (littles_law_inflight_ceiling z)⟩

/-- Full coupled makespan with cold-start latency floor (`Q > 0`). -/
theorem inflight_full_makespan {T L C P : Nat} (z : InFlightTrace T L C P)
    (hq : 0 < totalBytes z.txs) :
    max (ceilDiv (totalBytes z.txs) P)
      (max (ceilDiv (totalBytes z.txs * L) C) L) ≤ T :=
  Nat.max_le.mpr
    ⟨ceilDiv_le_any (inflight_peak_bound z),
     Nat.max_le.mpr ⟨ceilDiv_le_any (littles_law_inflight_ceiling z), inflight_cold_latency z hq⟩⟩

/-- Exact unrounded Bandwidth-Delay Product (BDP) starvation regime:
    `Q / P < Q * L / C ↔ C < P * L` (for `Q > 0`). -/
theorem inflight_bdp_regime {Q C P L : Nat} (hq : 0 < Q) :
    Q * C < (Q * L) * P ↔ C < P * L := by
  have e : (Q * L) * P = Q * (P * L) := by ac_rfl
  rw [e]
  constructor
  · intro h
    cases Nat.lt_or_ge C (P * L) with
    | inl hlt => exact hlt
    | inr hge =>
      have hn := Nat.mul_le_mul_left Q hge
      omega
  · exact fun h => Nat.mul_lt_mul_of_pos_left h hq

/-- Exact discrete tick strict-improvement iff condition for Little's Law over peak BW. -/
theorem inflight_strict_rounded_iff (Q C P L : Nat) (hc : 0 < C) :
    ceilDiv Q P < ceilDiv (Q * L) C ↔ ceilDiv Q P * C < Q * L := by
  have h := ceilDiv_le_iff (q := Q * L) (d := C) (k := ceilDiv Q P) hc
  omega

/-- Concrete achievable witness achieving exact equality `Q * L = C * T = 18` in the
    BDP-starved regime `C = 3 < P * L = 9`, giving 3x tightening (`6` ticks vs `2` ticks). -/
def inflightPipelineWitness : InFlightTrace 6 3 3 3 where
  txs := [⟨1, 0, 3⟩, ⟨2, 0, 3⟩, ⟨1, 3, 6⟩, ⟨2, 3, 6⟩]
  latency_pos := by decide
  window := by
    intro x hx
    simp only [List.mem_cons, List.not_mem_nil, or_false] at hx
    rcases hx with rfl | rfl | rfl | rfl <;> decide
  room := by decide
  rate := by decide

theorem inflight_witness_exact :
    3 < 3 * 3 ∧
    totalBytes inflightPipelineWitness.txs = 6 ∧
    totalBytes inflightPipelineWitness.txs * 3 = 3 * 6 ∧
    ceilDiv (totalBytes inflightPipelineWitness.txs) 3 = 2 ∧
    ceilDiv (totalBytes inflightPipelineWitness.txs * 3) 3 = 6 := by
  decide

/-! ## 8. Wave-2: Operational SMEM Bank-Conflict Replay & CuTe XOR Swizzle -/

private theorem mem_split_list {x : Nat} {ys : List Nat} (h : x ∈ ys) :
    ∃ u v : List Nat, ys = u ++ x :: v := by
  induction ys with
  | nil => simp at h
  | cons y ys ih =>
    rcases List.mem_cons.mp h with e | h'
    · subst y
      exact ⟨[], ys, rfl⟩
    · obtain ⟨u, v, rfl⟩ := ih h'
      exact ⟨y :: u, v, rfl⟩

private theorem nodup_cover_len {xs ys : List Nat} (hd : xs.Nodup)
    (hc : ∀ x ∈ xs, x ∈ ys) : xs.length ≤ ys.length := by
  induction xs generalizing ys with
  | nil => simp
  | cons x xs ih =>
    obtain ⟨hn, ht⟩ := List.nodup_cons.mp hd
    obtain ⟨u, v, rfl⟩ := mem_split_list (hc x List.mem_cons_self)
    have hrest : ∀ y ∈ xs, y ∈ u ++ v := by
      intro y hy
      have hm := hc y (List.mem_cons_of_mem x hy)
      have hne : y ≠ x := fun e => hn (e ▸ hy)
      simpa [List.mem_append, List.mem_cons, hne] using hm
    have hlen := ih ht hrest
    simp only [List.length_append, List.length_cons] at hlen ⊢
    omega

private theorem map_nodup_of_inj {xs : List Nat} {f : Nat → Nat} (hd : xs.Nodup)
    (hi : ∀ a ∈ xs, ∀ b ∈ xs, f a = f b → a = b) : (xs.map f).Nodup := by
  induction xs with
  | nil => simp
  | cons x xs ih =>
    obtain ⟨hn, ht⟩ := List.nodup_cons.mp hd
    apply List.nodup_cons.mpr
    constructor
    · intro hm
      obtain ⟨b, hb, he⟩ := List.mem_map.mp hm
      have e := hi b (List.mem_cons_of_mem x hb) x List.mem_cons_self he
      exact hn (e ▸ hb)
    · exact ih ht (fun a ha b hb => hi a (List.mem_cons_of_mem x ha) b (List.mem_cons_of_mem x hb))

/-- Simple structural deduplication over `List Nat` with clean membership & `Nodup` invariants. -/
def dedupNat : List Nat → List Nat
  | [] => []
  | x :: xs =>
    let rest := dedupNat xs
    if x ∈ rest then rest else x :: rest

private theorem dedupNat_mem (xs : List Nat) (a : Nat) :
    a ∈ dedupNat xs ↔ a ∈ xs := by
  induction xs generalizing a with
  | nil => simp [dedupNat]
  | cons x xs ih =>
    simp only [dedupNat]
    by_cases hx : x ∈ dedupNat xs
    · simp only [hx, ↓reduceIte, ih, List.mem_cons]
      have hx' : x ∈ xs := (ih x).mp hx
      constructor
      · exact fun h => Or.inr h
      · intro h
        rcases h with rfl | h'
        · exact hx'
        · exact h'
    · simp only [hx, ↓reduceIte, List.mem_cons, ih]

private theorem dedupNat_nodup (xs : List Nat) : (dedupNat xs).Nodup := by
  induction xs with
  | nil => simp [dedupNat]
  | cons x xs ih =>
    simp only [dedupNat]
    by_cases hx : x ∈ dedupNat xs
    · simp only [hx, ↓reduceIte]; exact ih
    · simp only [hx, ↓reduceIte]; exact List.nodup_cons.mpr ⟨hx, ih⟩

/-- A lane's shared-memory word request (4-byte bank word index). -/
structure LaneReq where
  wordAddr : Nat
  deriving DecidableEq, Repr

def bankId (w numBanks : Nat) : Nat := w % numBanks

/-- Distinct requested word addresses falling in bank `b` (broadcast collapses identical words). -/
def bankWords (lanes : List LaneReq) (n b : Nat) : List Nat :=
  dedupNat ((lanes.map LaneReq.wordAddr).filter (fun w => decide (bankId w n = b)))

private theorem mem_bankWords (lanes : List LaneReq) (n b w : Nat) :
    w ∈ bankWords lanes n b ↔ w ∈ lanes.map LaneReq.wordAddr ∧ bankId w n = b := by
  unfold bankWords
  rw [dedupNat_mem]
  simp

/-- Operational SMEM bank-conflict replay schedule with hardware broadcast:
    different words in the same bank must retire in distinct cycles `< R`, while
    multiple lanes requesting the same `wordAddr` share one cycle (broadcast). -/
structure ReplaySchedule (lanes : List LaneReq) (numBanks R : Nat) where
  banks_pos : 0 < numBanks
  cycle : Nat → Nat
  bounded : ∀ w ∈ lanes.map LaneReq.wordAddr, cycle w < R
  separate : ∀ u ∈ lanes.map LaneReq.wordAddr, ∀ v ∈ lanes.map LaneReq.wordAddr,
    bankId u numBanks = bankId v numBanks → cycle u = cycle v → u = v

/-- **Operational SMEM Bank-Conflict Replay Lower Bound**:
    For every bank `b < n`, the number of distinct requested words mapping to bank `b`
    is a hard lower bound on replay cycles `R`. -/
theorem smem_bank_conflict_replay_bound {lanes : List LaneReq} {n R : Nat}
    (sched : ReplaySchedule lanes n R) (b : Nat) (_hb : b < n) :
    (bankWords lanes n b).length ≤ R := by
  let ws := bankWords lanes n b
  have hd : ws.Nodup := dedupNat_nodup _
  have hm (w : Nat) (hw : w ∈ ws) := (mem_bankWords lanes n b w).1 hw
  have hi : (ws.map sched.cycle).Nodup := by
    apply map_nodup_of_inj hd
    intro u hu v hv he
    exact sched.separate u (hm u hu).1 v (hm v hv).1
      ((hm u hu).2.trans (hm v hv).2.symm) he
  have hc : ∀ c ∈ ws.map sched.cycle, c ∈ List.range R := by
    intro c h
    obtain ⟨w, hw, rfl⟩ := List.mem_map.mp h
    exact List.mem_range.mpr (sched.bounded w (hm w hw).1)
  have hlen := nodup_cover_len hi hc
  simpa [ws] using hlen

/-- Hardware broadcast witness: when all lanes read the same word `w0`, `R = 1` suffices. -/
def smemBroadcastSchedule (w0 numBanks n : Nat) (hn : 0 < numBanks) :
    ReplaySchedule ((List.range n).map (fun _ => ⟨w0⟩)) numBanks 1 where
  banks_pos := hn
  cycle := fun _ => 0
  bounded := fun _ _ => Nat.zero_lt_one
  separate := by
    intro u hu v hv _ _
    simp [List.mem_map] at hu hv
    obtain ⟨_, _, rfl⟩ := hu
    obtain ⟨_, _, rfl⟩ := hv
    rfl

def strideWord (base stride lane : Nat) : Nat := base + lane * stride

def strideLanes (base stride n : Nat) : List LaneReq :=
  (List.range n).map (fun i => ⟨strideWord base stride i⟩)

private theorem mem_strideLanes (base s n w : Nat) :
    w ∈ (strideLanes base s n).map LaneReq.wordAddr ↔
      ∃ i, i < n ∧ strideWord base s i = w := by
  simp [strideLanes, List.map_map, Function.comp_def, List.mem_map]

private theorem gcd_pos_of_right {s n : Nat} (hn : 0 < n) : 0 < Nat.gcd s n := by
  have hd := Nat.gcd_dvd_right s n
  by_cases h : Nat.gcd s n = 0
  · rw [h] at hd
    have : n = 0 := by simpa using hd
    omega
  · omega

private theorem div_gcd_mul (s n : Nat) :
    n / Nat.gcd s n * Nat.gcd s n = n :=
  Nat.div_mul_cancel (Nat.gcd_dvd_right s n)

private theorem period_pos {s n : Nat} (hn : 0 < n) : 0 < n / Nat.gcd s n := by
  have h := div_gcd_mul s n
  cases h0 : n / Nat.gcd s n with
  | zero =>
    rw [h0, Nat.zero_mul] at h
    omega
  | succ _ => exact Nat.zero_lt_succ _

private theorem mul_right_cancel_pos {a b k : Nat} (hk : 0 < k) (he : a * k = b * k) :
    a = b := by
  cases Nat.lt_or_ge a b with
  | inl h =>
    have := Nat.mul_lt_mul_of_pos_right h hk
    omega
  | inr h =>
    cases Nat.lt_or_ge b a with
    | inl h' =>
      have := Nat.mul_lt_mul_of_pos_right h' hk
      omega
    | inr _ => omega

private theorem mod_add_eq_iff (a d n : Nat) :
    (a + d) % n = a % n ↔ n ∣ d := by
  constructor
  · intro he
    have ha := Nat.mod_add_div a n
    have hb := Nat.mod_add_div (a + d) n
    refine ⟨(a + d) / n - a / n, ?_⟩
    rw [Nat.mul_sub]
    omega
  · rintro ⟨k, rfl⟩
    simp [Nat.add_mod]

private theorem dvd_mul_iff_period {s n : Nat} (hn : 0 < n) (k : Nat) :
    n ∣ k * s ↔ n / Nat.gcd s n ∣ k := by
  let g := Nat.gcd s n
  let p := n / g
  have pack : p * g = n := div_gcd_mul s n
  have hg : 0 < g := gcd_pos_of_right hn
  constructor
  · intro hs
    have hkn : n ∣ k * n := ⟨k, Nat.mul_comm k n⟩
    have hd := Nat.dvd_gcd hs hkn
    have eg : Nat.gcd (k * s) (k * n) = k * g := Nat.gcd_mul_left k s n
    rw [eg] at hd
    obtain ⟨q, hq⟩ := hd
    refine ⟨q, mul_right_cancel_pos hg ?_⟩
    calc
      k * g = n * q := hq
      _ = (p * g) * q := congrArg (fun v => v * q) pack.symm
      _ = (p * q) * g := by ac_rfl
  · rintro ⟨q, hq⟩
    obtain ⟨r, hr⟩ := Nat.gcd_dvd_left s n
    refine ⟨q * r, ?_⟩
    calc
      k * s = (p * q) * s := congrArg (fun v => v * s) hq
      _ = (p * q) * (g * r) := congrArg (fun v => (p * q) * v) hr
      _ = (p * g) * (q * r) := by ac_rfl
      _ = n * (q * r) := congrArg (fun v => v * (q * r)) pack

theorem smem_stride_same_bank_iff {n : Nat} (hn : 0 < n) (base s i k : Nat) :
    bankId (strideWord base s (i + k)) n = bankId (strideWord base s i) n ↔
      n / Nat.gcd s n ∣ k := by
  simp only [bankId, strideWord, Nat.add_mul]
  rw [← Nat.add_assoc]
  exact (mod_add_eq_iff _ _ _).trans (dvd_mul_iff_period hn k)

theorem smem_stride_base_bank_lanes {n : Nat} (hn : 0 < n) (base s i : Nat) :
    (i < n ∧ bankId (strideWord base s i) n = bankId base n) ↔
      ∃ j, j < Nat.gcd s n ∧ i = j * (n / Nat.gcd s n) := by
  let g := Nat.gcd s n
  let p := n / g
  have hp : 0 < p := period_pos hn
  have pack : g * p = n := (Nat.mul_comm _ _).trans (div_gcd_mul s n)
  have period : bankId (strideWord base s i) n = bankId base n ↔ p ∣ i := by
    simpa [strideWord, p, g] using smem_stride_same_bank_iff hn base s 0 i
  constructor
  · rintro ⟨hi, hb⟩
    obtain ⟨j, hj⟩ := period.mp hb
    have he : i = j * p := hj.trans (Nat.mul_comm _ _)
    refine ⟨j, ?_, he⟩
    change j < g
    cases Nat.lt_or_ge j g with
    | inl h => exact h
    | inr h =>
      have hl := Nat.mul_le_mul_right p h
      omega
  · rintro ⟨j, hj, he⟩
    have hl := Nat.mul_lt_mul_of_pos_right hj hp
    constructor
    · change i = j * p at he
      change j * p < g * p at hl
      omega
    · apply period.mpr
      exact ⟨j, he.trans (Nat.mul_comm _ _)⟩

/-- **Exact Strided SMEM Bank-Conflict Lower Bound (`gcd(stride, numBanks)`)**:
    For any `n`-lane warp accessing `base + i * s` (`s > 0`), EVERY valid `ReplaySchedule`
    requires at least `Nat.gcd s n` replay cycles. -/
theorem smem_stride_gcd_conflict_bound {base s n R : Nat}
    (hs : 0 < s) (sched : ReplaySchedule (strideLanes base s n) n R) :
    Nat.gcd s n ≤ R := by
  let g := Nat.gcd s n
  let p := n / g
  let word := fun j => strideWord base s (j * p)
  let f := fun j => sched.cycle (word j)
  have hp : 0 < p := period_pos sched.banks_pos
  have fiber (j : Nat) (hj : j ∈ List.range g) :
      word j ∈ (strideLanes base s n).map LaneReq.wordAddr ∧
        bankId (word j) n = bankId base n := by
    have h := (smem_stride_base_bank_lanes sched.banks_pos base s (j * p)).2
      ⟨j, List.mem_range.mp hj, rfl⟩
    exact ⟨(mem_strideLanes ..).2 ⟨j * p, h.1, rfl⟩, h.2⟩
  have hd : ((List.range g).map f).Nodup := by
    apply map_nodup_of_inj List.nodup_range
    intro j hj k hk he
    have a := fiber j hj
    have b := fiber k hk
    have eqw := sched.separate _ a.1 _ b.1 (a.2.trans b.2.symm) he
    change base + (j * p) * s = base + (k * p) * s at eqw
    exact mul_right_cancel_pos hp (mul_right_cancel_pos hs (Nat.add_left_cancel eqw))
  have hc : ∀ c ∈ (List.range g).map f, c ∈ List.range R := by
    intro c hm
    obtain ⟨j, hj, rfl⟩ := List.mem_map.mp hm
    exact List.mem_range.mpr (sched.bounded _ (fiber j hj).1)
  have hlen := nodup_cover_len hd hc
  simpa [g] using hlen

private theorem decode_stride (base i s : Nat) (hs : 0 < s) :
    (strideWord base s i - base) / s = i := by
  have h : base + i * s - base = i * s := by omega
  unfold strideWord
  rw [h]
  exact Nat.mul_div_cancel i hs

/-- Achievable optimal schedule proving `Nat.gcd s n` is exact (both lower and upper bound). -/
def strideOptimalSchedule (base s n : Nat) (hs : 0 < s) (hn : 0 < n) :
    ReplaySchedule (strideLanes base s n) n (Nat.gcd s n) := by
  let g := Nat.gcd s n
  let p := n / g
  have hp : 0 < p := period_pos hn
  have pack : g * p = n := (Nat.mul_comm _ _).trans (div_gcd_mul s n)
  refine {
    banks_pos := hn
    cycle := fun w => ((w - base) / s) / p
    bounded := ?_
    separate := ?_
  }
  · intro w hw
    obtain ⟨i, hi, rfl⟩ := (mem_strideLanes ..).1 hw
    rw [decode_stride base i s hs]
    apply (Nat.div_lt_iff_lt_mul hp).2
    exact Nat.lt_of_lt_of_le hi (Nat.le_of_eq pack.symm)
  · intro u hu v hv hb hc
    obtain ⟨i, hi, rfl⟩ := (mem_strideLanes ..).1 hu
    obtain ⟨j, hj, rfl⟩ := (mem_strideLanes ..).1 hv
    change ((strideWord base s i - base) / s) / p =
      ((strideWord base s j - base) / s) / p at hc
    rw [decode_stride base i s hs, decode_stride base j s hs] at hc
    have noGap (a b : Nat) (hab : a < b)
        (sameBank : bankId (strideWord base s a) n = bankId (strideWord base s b) n)
        (sameCycle : a / p = b / p) : False := by
      have e : a + (b - a) = b := by omega
      have hd : p ∣ b - a := (smem_stride_same_bank_iff hn base s a (b - a)).1
        (by rw [e]; exact sameBank.symm)
      have gap : p ≤ b - a := Nat.le_of_dvd (by omega) hd
      have lo : a / p * p ≤ a := Nat.div_mul_le_self a p
      have up : b < (b / p + 1) * p :=
        (Nat.div_lt_iff_lt_mul hp).1 (Nat.lt_succ_self _)
      rw [← sameCycle, Nat.add_mul, Nat.one_mul] at up
      omega
    have e : i = j := by
      cases Nat.lt_or_ge i j with
      | inl h => exact (noGap i j h hb hc).elim
      | inr h =>
        cases Nat.lt_or_ge j i with
        | inl h' => exact (noGap j i h' hb.symm hc.symm).elim
        | inr _ => omega
    exact congrArg (strideWord base s) e

/-- Coprime-stride conflict-free theorem: `gcd(s, n) = 1` admits a 1-cycle schedule. -/
def strideCoprimeSchedule (base s n : Nat) (hs : 0 < s) (hn : 0 < n)
    (hg : Nat.gcd s n = 1) : ReplaySchedule (strideLanes base s n) n 1 := by
  simpa only [hg] using strideOptimalSchedule base s n hs hn

/-- Classic `+1` row-padding eliminates `n`-way bank conflicts (`gcd(k*n + 1, n) = 1`). -/
theorem smem_pad_one_coprime (k n : Nat) : Nat.gcd (k * n + 1) n = 1 := by
  have hd : Nat.gcd (k * n + 1) n ∣ 1 := by
    have h1 := Nat.gcd_dvd_left (k * n + 1) n
    have h2 := Nat.gcd_dvd_right (k * n + 1) n
    have hkn : Nat.gcd (k * n + 1) n ∣ k * n := Nat.dvd_trans h2 ⟨k, Nat.mul_comm k n⟩
    exact (Nat.dvd_add_right hkn).mp h1
  exact Nat.dvd_one.mp hd

def smemPadOneConflictFree (base k n : Nat) (hn : 0 < n) :
    ReplaySchedule (strideLanes base (k * n + 1) n) n 1 :=
  strideCoprimeSchedule base (k * n + 1) n (by omega) hn (smem_pad_one_coprime k n)

/-- Ideal square `2^B × 2^B` scalar-word CuTe XOR swizzle bank function. -/
def swizzleBank (row col : Nat) : Nat := col ^^^ row

def swizzleWord (B row col : Nat) : Nat := row * 2 ^ B + swizzleBank row col

private theorem xor_lt_pow2 {B x y : Nat} (hx : x < 2 ^ B) (hy : y < 2 ^ B) :
    x ^^^ y < 2 ^ B :=
  Nat.xor_lt_two_pow hx hy

private theorem xor_cancel_right (a b : Nat) : (a ^^^ b) ^^^ b = a := by
  simp [Nat.xor_assoc]

/-- **CuTe XOR Swizzle Bijection & Conflict-Freedom Theorem (Zero Padding Overhead)**:
    For every `B ≥ 0`, `swizzleBank r c = c ^^^ r` maps `[0, 2^B) × [0, 2^B) → [0, 2^B)`,
    is a bijection along every fixed row (row-major access) AND along every fixed column
    (transposed access), requiring `0` padding words. -/
theorem xor_swizzle_conflict_free (B : Nat) :
    (∀ r c, r < 2 ^ B → c < 2 ^ B → swizzleBank r c < 2 ^ B) ∧
    (∀ r a b, swizzleBank r a = swizzleBank r b → a = b) ∧
    (∀ c a b, swizzleBank a c = swizzleBank b c → a = b) ∧
    (∀ r k, r < 2 ^ B → k < 2 ^ B →
      ∃ c, c < 2 ^ B ∧ swizzleBank r c = k) ∧
    (∀ c k, c < 2 ^ B → k < 2 ^ B →
      ∃ r, r < 2 ^ B ∧ swizzleBank r c = k) := by
  refine ⟨fun _ _ hr hc => xor_lt_pow2 hc hr, ?_, ?_, ?_, ?_⟩
  · intro r a b he
    have h := congrArg (fun x : Nat => x ^^^ r) he
    simpa only [swizzleBank, xor_cancel_right] using h
  · intro c a b he
    have h := congrArg (fun x : Nat => x ^^^ c) he
    have h1 : (c ^^^ a) ^^^ c = a := by rw [Nat.xor_comm c a, xor_cancel_right]
    have h2 : (c ^^^ b) ^^^ c = b := by rw [Nat.xor_comm c b, xor_cancel_right]
    simpa only [swizzleBank, h1, h2] using h
  · intro r k hr hk
    refine ⟨k ^^^ r, xor_lt_pow2 hk hr, ?_⟩
    exact xor_cancel_right k r
  · intro c k hc hk
    refine ⟨k ^^^ c, xor_lt_pow2 hk hc, ?_⟩
    rw [swizzleBank, Nat.xor_comm c (k ^^^ c), xor_cancel_right]

/-- Concrete 1-cycle replay schedule for transposed column access of a `2^B × 2^B` XOR-swizzled tile. -/
def xorSwizzleColSchedule (B col : Nat) (hcol : col < 2 ^ B) :
    ReplaySchedule ((List.range (2 ^ B)).map (fun r => ⟨swizzleWord B r col⟩)) (2 ^ B) 1 where
  banks_pos := Nat.pow_pos (by decide)
  cycle := fun _ => 0
  bounded := fun _ _ => Nat.zero_lt_one
  separate := by
    intro u hu v hv hb _
    simp only [List.map_map, Function.comp_def, List.mem_map, List.mem_range] at hu hv
    obtain ⟨r₁, hr₁, rfl⟩ := hu
    obtain ⟨r₂, hr₂, rfl⟩ := hv
    have hb1 : bankId (swizzleWord B r₁ col) (2 ^ B) = swizzleBank r₁ col := by
      unfold bankId swizzleWord swizzleBank
      rw [Nat.mul_comm r₁ (2 ^ B), Nat.mul_add_mod, Nat.mod_eq_of_lt (xor_lt_pow2 hcol hr₁)]
    have hb2 : bankId (swizzleWord B r₂ col) (2 ^ B) = swizzleBank r₂ col := by
      unfold bankId swizzleWord swizzleBank
      rw [Nat.mul_comm r₂ (2 ^ B), Nat.mul_add_mod, Nat.mod_eq_of_lt (xor_lt_pow2 hcol hr₂)]
    rw [hb1, hb2] at hb
    have hr : r₁ = r₂ := (xor_swizzle_conflict_free B).2.2.1 col r₁ r₂ hb
    subst hr
    rfl

/-! ## 9. Wave-2: Operational Warp Sector-Coalescing Amplification -/

def sectorId (addr sectorBytes : Nat) : Nat := addr / sectorBytes

def distinctSectors (addrs : List Nat) (sectorBytes : Nat) : List Nat :=
  dedupNat (addrs.map (fun a => sectorId a sectorBytes))

/-- Operational warp memory service: physical transaction list `served` must cover
    every sector touched by the warp's lane start addresses `addrs`. -/
structure SectorService (addrs : List Nat) (sectorBytes : Nat) where
  sectorPos : 0 < sectorBytes
  served : List Nat
  covers : ∀ a ∈ addrs, sectorId a sectorBytes ∈ served

/-- **Operational Warp Sector-Coalescing Amplification Bound**:
    Every warp service covering `addrs` transfers at least `|distinctSectors| * L_sec` bytes. -/
theorem warp_sector_coalescing_bound {addrs : List Nat} {Lsec : Nat}
    (svc : SectorService addrs Lsec) :
    (distinctSectors addrs Lsec).length * Lsec ≤ svc.served.length * Lsec := by
  apply Nat.mul_le_mul_right Lsec
  apply nodup_cover_len (dedupNat_nodup _)
  intro s hs
  unfold distinctSectors at hs
  rw [dedupNat_mem, List.mem_map] at hs
  obtain ⟨a, ha, rfl⟩ := hs
  exact svc.covers a ha

def stridedAddrs (base stride W : Nat) : List Nat :=
  (List.range W).map (fun i => base + i * stride)

/-- **Strided Warp Sector Amplification (`W * L_sec`)**:
    When `W` lanes access addresses spaced by `stride ≥ L_sec`, all `W` start addresses
    lie in distinct sectors, forcing at least `W * L_sec` physical bytes. -/
theorem warp_strided_sector_amplification {base stride W Lsec : Nat}
    (hStride : Lsec ≤ stride)
    (svc : SectorService (stridedAddrs base stride W) Lsec) :
    W * Lsec ≤ svc.served.length * Lsec := by
  apply Nat.mul_le_mul_right Lsec
  let secs := (List.range W).map (fun i => sectorId (base + i * stride) Lsec)
  have hInj : secs.Nodup := by
    apply map_nodup_of_inj List.nodup_range
    intro i _ j _ he
    unfold sectorId at he
    have noGap (a b : Nat) (hab : a < b)
        (hEq : (base + a * stride) / Lsec = (base + b * stride) / Lsec) : False := by
      have hPos := svc.sectorPos
      have hStep : base + a * stride + Lsec ≤ base + b * stride := by
        have h1 : a + 1 ≤ b := hab
        have h2 : (a + 1) * stride ≤ b * stride := Nat.mul_le_mul_right stride h1
        rw [Nat.add_mul, Nat.one_mul] at h2
        omega
      have hLo : (base + a * stride) / Lsec * Lsec ≤ base + a * stride :=
        Nat.div_mul_le_self _ _
      have hHi : base + b * stride < ((base + b * stride) / Lsec + 1) * Lsec :=
        (Nat.div_lt_iff_lt_mul hPos).1 (Nat.lt_succ_self _)
      rw [← hEq, Nat.add_mul, Nat.one_mul] at hHi
      omega
    cases Nat.lt_or_ge i j with
    | inl h => exact (noGap i j h he).elim
    | inr h =>
      cases Nat.lt_or_ge j i with
      | inl h' => exact (noGap j i h' he.symm).elim
      | inr _ => omega
  have hCov : ∀ s ∈ secs, s ∈ svc.served := by
    intro s hs
    obtain ⟨i, hi, rfl⟩ := List.mem_map.mp hs
    exact svc.covers (base + i * stride) (by
      simp only [stridedAddrs, List.mem_map, List.mem_range]
      exact ⟨i, List.mem_range.mp hi, rfl⟩)
  have hlen := nodup_cover_len hInj hCov
  simpa [secs] using hlen

/-- Concrete 32-bank SMEM & 32-lane sector-amplification witnesses:
    1. Stride-32 on 32 banks forces 32-way bank conflict; stride-33 (+1 padding) is 1-cycle;
    2. 32-lane FP32 (4 B/lane = 128 B useful) at stride 32 B forces >= 1024 B (8x sector amp). -/
theorem smem_32bank_and_sector_witness {base R : Nat}
    (s32 : ReplaySchedule (strideLanes base 32 32) 32 R)
    (svc : SectorService (stridedAddrs base 32 32) 32) :
    32 ≤ R ∧
    Nat.gcd 33 32 = 1 ∧
    1024 ≤ svc.served.length * 32 ∧
    1024 = 8 * (32 * 4) := by
  exact ⟨smem_stride_gcd_conflict_bound (by decide) s32, by decide,
    warp_strided_sector_amplification (by decide) svc, by decide⟩

#print axioms inflight_byte_ticks_id
#print axioms littles_law_inflight_ceiling
#print axioms inflight_peak_bound
#print axioms inflight_cold_latency
#print axioms inflight_coupled_makespan
#print axioms inflight_full_makespan
#print axioms inflight_bdp_regime
#print axioms inflight_strict_rounded_iff
#print axioms inflight_witness_exact
#print axioms smem_bank_conflict_replay_bound
#print axioms smem_stride_same_bank_iff
#print axioms smem_stride_base_bank_lanes
#print axioms smem_stride_gcd_conflict_bound
#print axioms smem_pad_one_coprime
#print axioms xor_swizzle_conflict_free
#print axioms warp_sector_coalescing_bound
#print axioms warp_strided_sector_amplification
#print axioms smem_32bank_and_sector_witness

end PerfRuler.KTier
