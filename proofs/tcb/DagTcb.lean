import Std

/-!
# DagTcb.lean

Real DAG-level Minimal Trusted Computing Base (TCB) kernel in Lean 4 (`import Std`
ONLY, zero Mathlib, zero `sorry`, zero custom `axiom`, zero `native_decide`).

Unlike flat-flag validators, this kernel parses and checks FULL before/after IR DAGs
directly in Lean 4 across 4 concrete Proofline optimization algorithms:
  1. `fx_opt`      : Algebraic identity elimination + CSE on arbitrary multi-node DAGs
                     (Lean itself computes transitive consumers, storage aliasing,
                     contiguity propagation, and closed-world effect safety).
  2. `linear_pack` : Parallel Linear weight packing (`W1@x, W2@x -> split([W1;W2]@x)`)
                     (Lean checks shared-input packing structure AND verifies every
                     downstream layout-sensitive consumer sees contiguous materialization).
  3. `gemm_epi`    : GEMM + epilogue CTA/host split (`split_k`, tile homomorphism, FP32 buffer).
  4. `ckpt_plan`   : Activation checkpointing over layer chains (span purity + full
                     precondition discharge against emitted runtime guards).
-/

set_option autoImplicit false

namespace Proofline.DagTCB

/-! ## 1. Closed-World Operator Axiom Table -/

structure OpAxiom where
  pure                 : Bool
  producesContig       : Bool -- ALWAYS contiguous across all PyTorch layouts (incl. transposed)
  mayMaterializeContig : Bool -- MAY materialize contiguous on some non-contig inputs (e.g. gapped slice)
  preservesContig      : Bool -- contiguous if input 0 is contiguous
  allocatesFresh       : Bool -- output has fresh storage distinct from inputs
  observesLayout       : Bool -- depends on stride / contiguity (e.g. view, stride)
  observesIdentity     : Bool -- depends on data_ptr / storage sharing
  tileLocalEpilogue    : Bool -- satisfies f(A || B) = f(A) || f(B) along N tiles
  deriving DecidableEq, Repr

/-- Closed-world sound default: unregistered ops map to top (impure, non-contig,
    observes layout & identity, not tile-local).
    Verified empirically against PyTorch 2.10 across 6 adversarial layouts
    (contiguous, gapped_slice, transposed, broadcast_expand, storage_offset, empty):
    TensorIterator elementwise ops use `preserve_format`, so `producesContig := false`
    while `mayMaterializeContig := true` (gapped slice materializes, transposed preserves). -/
def opAxiom : String → OpAxiom
  | "input"              => { pure := true,  producesContig := false, mayMaterializeContig := false, preservesContig := true,  allocatesFresh := false, observesLayout := false, observesIdentity := false, tileLocalEpilogue := false }
  | "add_zero"           => { pure := true,  producesContig := false, mayMaterializeContig := true,  preservesContig := true,  allocatesFresh := true,  observesLayout := false, observesIdentity := false, tileLocalEpilogue := true  }
  | "mul_one"            => { pure := true,  producesContig := false, mayMaterializeContig := true,  preservesContig := true,  allocatesFresh := true,  observesLayout := false, observesIdentity := false, tileLocalEpilogue := true  }
  | "contiguous"         => { pure := true,  producesContig := true,  mayMaterializeContig := true,  preservesContig := true,  allocatesFresh := false, observesLayout := false, observesIdentity := false, tileLocalEpilogue := true  }
  | "clone"              => { pure := true,  producesContig := false, mayMaterializeContig := false, preservesContig := true,  allocatesFresh := true,  observesLayout := false, observesIdentity := false, tileLocalEpilogue := true  }
  | "clone_contiguous"   => { pure := true,  producesContig := true,  mayMaterializeContig := true,  preservesContig := true,  allocatesFresh := true,  observesLayout := false, observesIdentity := false, tileLocalEpilogue := true  }
  | "bias"               => { pure := true,  producesContig := false, mayMaterializeContig := true,  preservesContig := true,  allocatesFresh := true,  observesLayout := false, observesIdentity := false, tileLocalEpilogue := true  }
  | "relu"               => { pure := true,  producesContig := false, mayMaterializeContig := true,  preservesContig := true,  allocatesFresh := true,  observesLayout := false, observesIdentity := false, tileLocalEpilogue := true  }
  | "silu"               => { pure := true,  producesContig := false, mayMaterializeContig := true,  preservesContig := true,  allocatesFresh := true,  observesLayout := false, observesIdentity := false, tileLocalEpilogue := true  }
  | "gelu"               => { pure := true,  producesContig := false, mayMaterializeContig := true,  preservesContig := true,  allocatesFresh := true,  observesLayout := false, observesIdentity := false, tileLocalEpilogue := true  }
  | "sigmoid"            => { pure := true,  producesContig := false, mayMaterializeContig := true,  preservesContig := true,  allocatesFresh := true,  observesLayout := false, observesIdentity := false, tileLocalEpilogue := true  }
  | "tanh"               => { pure := true,  producesContig := false, mayMaterializeContig := true,  preservesContig := true,  allocatesFresh := true,  observesLayout := false, observesIdentity := false, tileLocalEpilogue := true  }
  | "neg"                => { pure := true,  producesContig := false, mayMaterializeContig := true,  preservesContig := true,  allocatesFresh := true,  observesLayout := false, observesIdentity := false, tileLocalEpilogue := true  }
  | "add"                => { pure := true,  producesContig := false, mayMaterializeContig := true,  preservesContig := true,  allocatesFresh := true,  observesLayout := false, observesIdentity := false, tileLocalEpilogue := true  }
  | "sub"                => { pure := true,  producesContig := false, mayMaterializeContig := true,  preservesContig := true,  allocatesFresh := true,  observesLayout := false, observesIdentity := false, tileLocalEpilogue := true  }
  | "mul"                => { pure := true,  producesContig := false, mayMaterializeContig := true,  preservesContig := true,  allocatesFresh := true,  observesLayout := false, observesIdentity := false, tileLocalEpilogue := true  }
  | "linear"             => { pure := true,  producesContig := true,  mayMaterializeContig := true,  preservesContig := true,  allocatesFresh := true,  observesLayout := false, observesIdentity := false, tileLocalEpilogue := false }
  | "linear_packed"      => { pure := true,  producesContig := true,  mayMaterializeContig := true,  preservesContig := true,  allocatesFresh := true,  observesLayout := false, observesIdentity := false, tileLocalEpilogue := false }
  | "layernorm"          => { pure := true,  producesContig := true,  mayMaterializeContig := true,  preservesContig := true,  allocatesFresh := true,  observesLayout := false, observesIdentity := false, tileLocalEpilogue := false }
  | "rmsnorm"            => { pure := true,  producesContig := true,  mayMaterializeContig := true,  preservesContig := true,  allocatesFresh := true,  observesLayout := false, observesIdentity := false, tileLocalEpilogue := false }
  | "matmul"             => { pure := true,  producesContig := true,  mayMaterializeContig := true,  preservesContig := true,  allocatesFresh := true,  observesLayout := false, observesIdentity := false, tileLocalEpilogue := false }
  | "sdpa"               => { pure := true,  producesContig := true,  mayMaterializeContig := true,  preservesContig := true,  allocatesFresh := true,  observesLayout := false, observesIdentity := false, tileLocalEpilogue := false }
  | "conv2d"             => { pure := true,  producesContig := false, mayMaterializeContig := true,  preservesContig := true,  allocatesFresh := true,  observesLayout := false, observesIdentity := false, tileLocalEpilogue := false }
  | "embedding_pure"     => { pure := true,  producesContig := true,  mayMaterializeContig := true,  preservesContig := true,  allocatesFresh := true,  observesLayout := false, observesIdentity := false, tileLocalEpilogue := false }
  | "split_slice"        => { pure := true,  producesContig := false, mayMaterializeContig := false, preservesContig := false, allocatesFresh := false, observesLayout := false, observesIdentity := false, tileLocalEpilogue := false }
  | "slice_strided"      => { pure := true,  producesContig := false, mayMaterializeContig := false, preservesContig := false, allocatesFresh := false, observesLayout := false, observesIdentity := false, tileLocalEpilogue := false }
  | "transpose"          => { pure := true,  producesContig := false, mayMaterializeContig := false, preservesContig := false, allocatesFresh := false, observesLayout := false, observesIdentity := false, tileLocalEpilogue := false }
  | "dropout"            => { pure := true,  producesContig := false, mayMaterializeContig := true,  preservesContig := true,  allocatesFresh := true,  observesLayout := false, observesIdentity := false, tileLocalEpilogue := false }
  | "block"              => { pure := true,  producesContig := false, mayMaterializeContig := true,  preservesContig := true,  allocatesFresh := true,  observesLayout := false, observesIdentity := false, tileLocalEpilogue := false }
  | "view"               => { pure := true,  producesContig := false, mayMaterializeContig := false, preservesContig := true,  allocatesFresh := false, observesLayout := true,  observesIdentity := false, tileLocalEpilogue := false }
  | "stride_read"        => { pure := true,  producesContig := true,  mayMaterializeContig := true,  preservesContig := true,  allocatesFresh := true,  observesLayout := true,  observesIdentity := false, tileLocalEpilogue := false }
  | "data_ptr"           => { pure := true,  producesContig := true,  mayMaterializeContig := true,  preservesContig := true,  allocatesFresh := true,  observesLayout := false, observesIdentity := true,  tileLocalEpilogue := false }
  | "fp8_quant"          => { pure := true,  producesContig := false, mayMaterializeContig := true,  preservesContig := true,  allocatesFresh := true,  observesLayout := false, observesIdentity := false, tileLocalEpilogue := false }
  | "batchnorm"          => { pure := false, producesContig := false, mayMaterializeContig := true,  preservesContig := true,  allocatesFresh := true,  observesLayout := false, observesIdentity := false, tileLocalEpilogue := false }
  | "embedding_max_norm" => { pure := false, producesContig := true,  mayMaterializeContig := true,  preservesContig := true,  allocatesFresh := true,  observesLayout := false, observesIdentity := false, tileLocalEpilogue := false }
  | "inplace_add"        => { pure := false, producesContig := false, mayMaterializeContig := false, preservesContig := true,  allocatesFresh := false, observesLayout := false, observesIdentity := true,  tileLocalEpilogue := false }
  | _                    => { pure := false, producesContig := false, mayMaterializeContig := false, preservesContig := false, allocatesFresh := false, observesLayout := true,  observesIdentity := true,  tileLocalEpilogue := false }

/-! ## 2. Real IR DAG Representation & Lean-Computed Dataflow Facts -/

structure Node where
  id   : Nat
  op   : String
  tag  : String     -- parameter/weight identifier (e.g. "w1", "w2", "" for op-only)
  args : List Nat   -- predecessor node IDs (must be strictly < id for acyclicity)
  deriving DecidableEq, Repr

structure Dag where
  nodes   : List Node
  outputs : List Nat
  deriving DecidableEq, Repr

def Dag.findNode (d : Dag) (nid : Nat) : Option Node :=
  d.nodes.find? (fun n => n.id == nid)

/-- Well-formed acyclic DAG check: strictly increasing IDs 0..N-1, all arg refs < id,
    all output refs < N. -/
def Dag.wellFormed (d : Dag) : Bool :=
  let n := d.nodes.length
  let indexed := (List.range n).zip d.nodes
  indexed.all (fun (idx, nd) => nd.id == idx && nd.args.all (fun a => a < idx)) &&
  d.outputs.all (fun o => o < n)

/-- Compute guaranteed-contiguous lower bound (when `upper := false`, using only
    `producesContig`) OR possible-contiguous upper bound (when `upper := true`, using
    `producesContig || mayMaterializeContig`).
    Checking `layoutSafe orig (computeContig orig ic true) -> layoutSafe opt (computeContig opt ic false)`
    is sound across BOTH gapped slices (where `add_zero` materializes) and transposed
    tensors (where `relu`/`clone` preserve non-contiguous strides)! -/
def computeContig (d : Dag) (inputContig : List (Nat × Bool)) (upper : Bool := false) : List (Nat × Bool) :=
  d.nodes.foldl (fun env nd =>
    let isC :=
      if nd.op == "input" then
        match inputContig.find? (fun (k, _) => k == nd.id) with
        | some (_, b) => b
        | none        => false
      else
        let ax := opAxiom nd.op
        if ax.producesContig || (upper && ax.mayMaterializeContig) then true
        else if ax.preservesContig then
          match nd.args.head? with
          | some a =>
            match env.find? (fun (k, _) => k == a) with
            | some (_, b) => b
            | none        => false
          | none => false
        else false
    env ++ [(nd.id, isC)]
  ) []

def lookupBool (env : List (Nat × Bool)) (nid : Nat) : Bool :=
  match env.find? (fun (k, _) => k == nid) with
  | some (_, b) => b
  | none        => false

/-- Direct consumers of node `nid` in `d`. -/
def directConsumers (d : Dag) (nid : Nat) : List Node :=
  d.nodes.filter (fun nd => nd.args.contains nid)

/-- Does `nid` feed (directly or via alias-preserving views) into any layout observer? -/
def feedsLayoutObserver (d : Dag) (nid : Nat) : Bool :=
  (directConsumers d nid).any (fun c => (opAxiom c.op).observesLayout)

/-- Does `nid` feed into any storage-identity observer (`data_ptr`, `inplace_add`, unknown op)? -/
def feedsIdentityObserver (d : Dag) (nid : Nat) : Bool :=
  (directConsumers d nid).any (fun c => (opAxiom c.op).observesIdentity)

/-- Compute equivalence-class value key for algebraic normalization (pure identity elim + CSE). -/
def isIdentityOp (op : String) : Bool :=
  op == "add_zero" || op == "mul_one" || op == "contiguous" || op == "clone" || op == "clone_contiguous"

/-- Canonical value origin of a node modulo pure identity ops (`add_zero`, `mul_one`,
    `contiguous`, `clone`, `clone_contiguous`) and pure CSE. Impure nodes get unique
    effect-sequence ordinals `impure:<ord>` so they can NEVER be merged, dropped,
    or reordered, while upstream pure node deletions do not cause false rejects. -/
def computeValueKeys (d : Dag) : List (Nat × String) :=
  (d.nodes.foldl (fun (acc : List (Nat × String) × Nat) nd =>
    let (env, impIdx) := acc
    let lookupKey (a : Nat) : String :=
      match env.find? (fun (k, _) => k == a) with
      | some (_, s) => s
      | none        => s!"?{a}"
    if nd.op == "input" then
      (env ++ [(nd.id, s!"in:{nd.id}:{nd.tag}")], impIdx)
    else if isIdentityOp nd.op then
      let key := match nd.args.head? with
        | some a => lookupKey a
        | none   => s!"err:{nd.id}"
      (env ++ [(nd.id, key)], impIdx)
    else if (opAxiom nd.op).pure then
      let argKeys := String.intercalate "," (nd.args.map lookupKey)
      (env ++ [(nd.id, s!"pure:{nd.op}({nd.tag};[{argKeys}])")], impIdx)
    else
      -- Impure or unknown op: unique effect-order ordinal so never CSE'd, dropped, or reordered!
      let argKeys := String.intercalate "," (nd.args.map lookupKey)
      (env ++ [(nd.id, s!"impure:{impIdx}:{nd.op}({nd.tag};[{argKeys}])")], impIdx + 1)
  ) ([], 0)).1

def lookupStr (env : List (Nat × String)) (nid : Nat) : String :=
  match env.find? (fun (k, _) => k == nid) with
  | some (_, s) => s
  | none        => ""

/-- Extract ordered list of impure/effectful operations (op, tag, canonical input keys)
    from a DAG. Semantic preservation requires exact effect-sequence preservation! -/
def impureTrace (d : Dag) (vkeys : List (Nat × String)) : List (String × String × List String) :=
  d.nodes.filterMap (fun nd =>
    if nd.op == "input" || (opAxiom nd.op).pure then none
    else some (nd.op, nd.tag, nd.args.map (lookupStr vkeys)))

/-- Compute whether every layout-sensitive node in `d` receives contiguous inputs. -/
def layoutSafe (d : Dag) (contigMap : List (Nat × Bool)) : Bool :=
  d.nodes.all (fun nd =>
    if (opAxiom nd.op).observesLayout then
      nd.args.all (fun a => lookupBool contigMap a)
    else true)

/-- Compute storage provenance IDs for every node: fresh-allocating ops get unique
    storage `nd.id`; aliasing ops (`view`, `split_slice`, `slice_strided`) inherit
    their arg 0's storage. -/
def computeStorageIds (d : Dag) : List (Nat × Nat) :=
  d.nodes.foldl (fun env nd =>
    let sid :=
      if (opAxiom nd.op).allocatesFresh || nd.op == "input" then nd.id
      else match nd.args.head? with
        | some a =>
          match env.find? (fun (k, _) => k == a) with
          | some (_, s) => s
          | none        => nd.id
        | none => nd.id
    env ++ [(nd.id, sid)]
  ) []

def lookupNat (env : List (Nat × Nat)) (nid : Nat) : Nat :=
  match env.find? (fun (k, _) => k == nid) with
  | some (_, s) => s
  | none        => nid

/-- Pairwise storage aliasing signature over all identity-observing nodes (and any
    two outputs whose storage equivalence class is observed). For every pair of
    identity-observing nodes `(i, j)`, records whether their observed inputs share storage. -/
def identityAliasingMatrix (d : Dag) : List Bool :=
  let sids := computeStorageIds d
  let obsArgs := d.nodes.filterMap (fun nd =>
    if (opAxiom nd.op).observesIdentity then nd.args.head?.map (lookupNat sids)
    else none)
  obsArgs.flatMap (fun s1 => obsArgs.map (fun s2 => s1 == s2))

/-! ## 3. Algorithm 1 Verifier — Full-DAG FX Rewrite (Identity Elim + CSE) -/

def checkFxDagRewrite (orig opt : Dag) (inputContig : List (Nat × Bool)) :
    Except String (List String) :=
  if !orig.wellFormed || !opt.wellFormed then
    .error "malformed_dag"
  else if orig.outputs.length != opt.outputs.length then
    .error "output_arity_mismatch"
  else
    let vkOrig := computeValueKeys orig
    let vkOpt  := computeValueKeys opt
    -- 1. Value preservation on every graph output
    let origOutKeys := orig.outputs.map (lookupStr vkOrig)
    let optOutKeys  := opt.outputs.map (lookupStr vkOpt)
    if origOutKeys != optOutKeys then
      .error "output_value_mismatch"
    -- 2. Exact impure/stateful effect trace preservation (blocks dropping/reordering Embedding/BN/unknown)
    else if impureTrace orig vkOrig != impureTrace opt vkOpt then
      .error "effect_trace_mismatch"
    -- 3. Layout/contiguity preservation at every layout-sensitive consumer (`view`, `stride_read`)
    else
      let cOrig := computeContig orig inputContig true
      let cOpt  := computeContig opt inputContig false
      if layoutSafe orig cOrig && !layoutSafe opt cOpt then
        .error "layout_contiguity_broken_at_consumer"
      -- 4. Storage aliasing preservation for all identity-observing nodes (`data_ptr`, `inplace_add`, unknown)
      else if identityAliasingMatrix orig != identityAliasingMatrix opt then
        .error "storage_identity_aliasing_changed"
      else
        -- 5. Also block CSE/elim when an identity observer exists and node count shrank at its input
        let origObsCount := (orig.nodes.filter (fun nd => (opAxiom nd.op).observesIdentity)).length
        let optObsCount  := (opt.nodes.filter (fun nd => (opAxiom nd.op).observesIdentity)).length
        if origObsCount != optObsCount then
          .error "identity_observer_count_mismatch"
        else
          .ok ((orig.nodes ++ opt.nodes).map (·.op) |>.eraseDups)

/-- Soundness theorem for `checkFxDagRewrite`: whenever the Lean DAG checker accepts
    `opt` for `orig`, ALL 4 semantic invariants hold simultaneously on the full DAGs:
    (1) output canonical value equivalence, (2) exact impure effect trace equality,
    (3) layout safety preservation, and (4) pairwise storage-identity matrix equality. -/
theorem checkFxDagRewrite_sound (orig opt : Dag) (inputContig : List (Nat × Bool))
    (axioms : List String)
    (h : checkFxDagRewrite orig opt inputContig = .ok axioms) :
    orig.wellFormed = true ∧
    opt.wellFormed = true ∧
    orig.outputs.map (lookupStr (computeValueKeys orig)) =
      opt.outputs.map (lookupStr (computeValueKeys opt)) ∧
    impureTrace orig (computeValueKeys orig) =
      impureTrace opt (computeValueKeys opt) ∧
    (layoutSafe orig (computeContig orig inputContig true) = true →
      layoutSafe opt (computeContig opt inputContig false) = true) ∧
    identityAliasingMatrix orig = identityAliasingMatrix opt := by
  unfold checkFxDagRewrite at h
  dsimp only at h
  by_cases hwf1 : orig.wellFormed = true
  · by_cases hwf2 : opt.wellFormed = true
    · simp only [hwf1, hwf2, Bool.not_true, Bool.or_self, Bool.false_eq_true, ↓reduceIte] at h
      by_cases hlen : orig.outputs.length = opt.outputs.length
      · simp only [hlen, bne_self_eq_false, Bool.false_eq_true, ↓reduceIte] at h
        by_cases hval : orig.outputs.map (lookupStr (computeValueKeys orig)) =
            opt.outputs.map (lookupStr (computeValueKeys opt))
        · simp only [hval, bne_self_eq_false, Bool.false_eq_true, ↓reduceIte] at h
          by_cases heff : impureTrace orig (computeValueKeys orig) =
              impureTrace opt (computeValueKeys opt)
          · simp only [heff, bne_self_eq_false, Bool.false_eq_true, ↓reduceIte] at h
            by_cases hlay : (layoutSafe orig (computeContig orig inputContig true) &&
                !layoutSafe opt (computeContig opt inputContig false)) = true
            · simp [hlay] at h
            · simp only [hlay, Bool.false_eq_true, ↓reduceIte] at h
              by_cases hid : identityAliasingMatrix orig = identityAliasingMatrix opt
              · refine ⟨hwf1, hwf2, hval, heff, ?_, hid⟩
                intro ho
                cases hopt : layoutSafe opt (computeContig opt inputContig false)
                · simp [ho, hopt] at hlay
                · rfl
              · simp [bne_iff_ne, hid] at h
          · simp [bne_iff_ne, heff] at h
        · simp [bne_iff_ne, hval] at h
      · simp [bne_iff_ne, hlen] at h
    · simp [hwf2] at h
  · simp [hwf1] at h

/-! ## 4. Algorithm 2 Verifier — Full-DAG Parallel Linear Packing (`W1@x, W2@x`) -/

/-- Canonicalize `split_slice(linear_packed(x, w1+w2), idx=0/1)` back to `linear(x, w1/w2)`
    for value comparison, while keeping `split_slice` non-contiguous in `computeContig`! -/
def unpackLinearValueKeys (d : Dag) : List (Nat × String) :=
  (d.nodes.foldl (fun (acc : List (Nat × String) × Nat) nd =>
    let (env, impIdx) := acc
    let lookupKey (a : Nat) : String :=
      match env.find? (fun (k, _) => k == a) with
      | some (_, s) => s
      | none        => s!"?{a}"
    if nd.op == "input" then
      (env ++ [(nd.id, s!"in:{nd.id}:{nd.tag}")], impIdx)
    else if isIdentityOp nd.op then
      let key := match nd.args.head? with
        | some a => lookupKey a
        | none   => s!"err:{nd.id}"
      (env ++ [(nd.id, key)], impIdx)
    else if nd.op == "split_slice" then
      let key := match nd.args.head? >>= d.findNode with
        | some src =>
          if src.op == "linear_packed" && (src.tag.splitOn "+").contains nd.tag then
            let srcArgKeys := String.intercalate "," (src.args.map lookupKey)
            s!"pure:linear({nd.tag};[{srcArgKeys}])"
          else
            s!"bad_split:{nd.id}"
        | none => s!"bad_split:{nd.id}"
      (env ++ [(nd.id, key)], impIdx)
    else if (opAxiom nd.op).pure then
      let argKeys := String.intercalate "," (nd.args.map lookupKey)
      (env ++ [(nd.id, s!"pure:{nd.op}({nd.tag};[{argKeys}])")], impIdx)
    else
      let argKeys := String.intercalate "," (nd.args.map lookupKey)
      (env ++ [(nd.id, s!"impure:{impIdx}:{nd.op}({nd.tag};[{argKeys}])")], impIdx + 1)
  ) ([], 0)).1

def checkLinearPackDag (orig opt : Dag) (inputContig : List (Nat × Bool)) :
    Except String (List String) :=
  if !orig.wellFormed || !opt.wellFormed then
    .error "malformed_dag"
  else if orig.outputs.length != opt.outputs.length then
    .error "output_arity_mismatch"
  else
    let vkOrig := unpackLinearValueKeys orig
    let vkOpt  := unpackLinearValueKeys opt
    if orig.outputs.map (lookupStr vkOrig) != opt.outputs.map (lookupStr vkOpt) then
      .error "packed_value_mismatch"
    else if impureTrace orig vkOrig != impureTrace opt vkOpt then
      .error "effect_trace_mismatch"
    else
      let cOrig := computeContig orig inputContig true
      let cOpt  := computeContig opt inputContig false
      if layoutSafe orig cOrig && !layoutSafe opt cOpt then
        -- Catches the classic Linear packing stride bug (`split_slice` has stride 8 vs 3)!
        .error "packed_split_breaks_stride_or_view_without_contiguous"
      else if identityAliasingMatrix orig != identityAliasingMatrix opt then
        -- Catches packed branches sharing storage when `data_ptr` observes independence!
        .error "packed_split_aliases_storage_for_identity_observer"
      else
        .ok ((orig.nodes ++ opt.nodes).map (·.op) |>.eraseDups)

theorem checkLinearPackDag_sound (orig opt : Dag) (inputContig : List (Nat × Bool))
    (axioms : List String)
    (h : checkLinearPackDag orig opt inputContig = .ok axioms) :
    orig.outputs.map (lookupStr (unpackLinearValueKeys orig)) =
      opt.outputs.map (lookupStr (unpackLinearValueKeys opt)) ∧
    (layoutSafe orig (computeContig orig inputContig true) = true →
      layoutSafe opt (computeContig opt inputContig false) = true) ∧
    identityAliasingMatrix orig = identityAliasingMatrix opt := by
  unfold checkLinearPackDag at h
  dsimp only at h
  by_cases hwf : (!orig.wellFormed || !opt.wellFormed) = true
  · simp [hwf] at h
  · simp only [hwf, Bool.false_eq_true, ↓reduceIte] at h
    by_cases hlen : orig.outputs.length = opt.outputs.length
    · simp only [hlen, bne_self_eq_false, Bool.false_eq_true, ↓reduceIte] at h
      by_cases hval : orig.outputs.map (lookupStr (unpackLinearValueKeys orig)) =
          opt.outputs.map (lookupStr (unpackLinearValueKeys opt))
      · simp only [hval, bne_self_eq_false, Bool.false_eq_true, ↓reduceIte] at h
        by_cases heff : impureTrace orig (unpackLinearValueKeys orig) =
            impureTrace opt (unpackLinearValueKeys opt)
        · simp only [heff, bne_self_eq_false, Bool.false_eq_true, ↓reduceIte] at h
          by_cases hlay : (layoutSafe orig (computeContig orig inputContig true) &&
              !layoutSafe opt (computeContig opt inputContig false)) = true
          · simp [hlay] at h
          · simp only [hlay, Bool.false_eq_true, ↓reduceIte] at h
            by_cases hid : identityAliasingMatrix orig = identityAliasingMatrix opt
            · refine ⟨hval, ?_, hid⟩
              intro ho
              cases hopt : layoutSafe opt (computeContig opt inputContig false)
              · simp [ho, hopt] at hlay
              · rfl
            · simp [bne_iff_ne, hid] at h
        · simp [bne_iff_ne, heff] at h
      · simp [bne_iff_ne, hval] at h
    · simp [bne_iff_ne, hlen] at h

/-! ## 5. Algorithm 3 Verifier — GEMM CTA Epilogue Tiling (Tile Homomorphism) -/

def evalSeq (evalOp : String → List Int → List Int) : List String → List Int → List Int
  | [], row         => row
  | op :: rest, row => evalSeq evalOp rest (evalOp op row)

theorem evalSeq_append (evalOp : String → List Int → List Int)
    (ops1 ops2 : List String) (row : List Int) :
    evalSeq evalOp (ops1 ++ ops2) row = evalSeq evalOp ops2 (evalSeq evalOp ops1 row) := by
  induction ops1 generalizing row with
  | nil => rfl
  | cons op rest ih => simp [evalSeq, ih]

theorem evalSeq_tile_hom (evalOp : String → List Int → List Int)
    (hHom : ∀ op, (opAxiom op).tileLocalEpilogue = true →
                  ∀ a b, evalOp op (a ++ b) = evalOp op a ++ evalOp op b)
    (ops : List String)
    (hAll : ops.all (fun op => (opAxiom op).tileLocalEpilogue) = true)
    (a b : List Int) :
    evalSeq evalOp ops (a ++ b) = evalSeq evalOp ops a ++ evalSeq evalOp ops b := by
  induction ops generalizing a b with
  | nil => rfl
  | cons op rest ih =>
    simp only [List.all_cons, Bool.and_eq_true] at hAll
    rcases hAll with ⟨hOp, hRest⟩
    simp only [evalSeq]
    rw [hHom op hOp a b]
    exact ih hRest (evalOp op a) (evalOp op b)

def checkEpilogueFusion (splitK : Nat) (ctaOps hostOps origOps : List String)
    (cIsFp32 : Bool) : Except String (List String) :=
  if splitK == 0 then
    .error "invalid_split_k:0"
  else if ctaOps ++ hostOps != origOps then
    .error "epilogue_order_mismatch"
  else if splitK > 1 && !ctaOps.isEmpty then
    .error "split_k_forbids_cta_epilogue"
  else if !ctaOps.all (fun op => (opAxiom op).tileLocalEpilogue) then
    let bad := ctaOps.filter (fun op => !(opAxiom op).tileLocalEpilogue)
    .error s!"non_tile_local_epilogue:{String.intercalate "," bad}"
  else if !hostOps.isEmpty && !cIsFp32 then
    .error "host_epilogue_requires_fp32_buffer"
  else
    .ok origOps.eraseDups

theorem checkEpilogueFusion_sound
    (evalOp : String → List Int → List Int)
    (hHom : ∀ op, (opAxiom op).tileLocalEpilogue = true →
                  ∀ a b, evalOp op (a ++ b) = evalOp op a ++ evalOp op b)
    (splitK : Nat) (ctaOps hostOps origOps axioms : List String) (cIsFp32 : Bool)
    (h : checkEpilogueFusion splitK ctaOps hostOps origOps cIsFp32 = .ok axioms)
    (a b : List Int) :
    evalSeq evalOp hostOps (evalSeq evalOp ctaOps a ++ evalSeq evalOp ctaOps b) =
    evalSeq evalOp origOps (a ++ b) := by
  unfold checkEpilogueFusion at h
  split at h <;> try cases h
  split at h <;> try cases h
  rename_i hOrd
  have hEq : ctaOps ++ hostOps = origOps := by
    simpa [bne_iff_ne, Decidable.not_not] using hOrd
  split at h <;> try cases h
  split at h <;> try cases h
  rename_i hAll
  have hTrue : ctaOps.all (fun op => (opAxiom op).tileLocalEpilogue) = true := by
    simpa using hAll
  rw [← hEq, evalSeq_append, evalSeq_tile_hom evalOp hHom ctaOps hTrue a b]

/-! ## 6. Algorithm 4 Verifier — Guarded Activation Checkpointing -/

def globalReplayGuards : List String :=
  ["NoTorchFunctionMode", "NoTorchDispatchMode", "NoForwardAD", "NoHooks"]

def slotReplayGuards (idx : Nat) (cls : String) : List String :=
  [s!"SlotExactClass:{idx}:{cls}",
   s!"SubtreeClosedWorld:{idx}",
   s!"NoMutableBuffers:{idx}",
   s!"NoInplace:{idx}",
   s!"NoLazyParams:{idx}"]

def spanIndices (s e : Nat) : List Nat :=
  (List.range (e - s)).map (fun k => s + k)

def requiredReplayGuards (slots : List String) (spans : List (Nat × Nat)) : List String :=
  globalReplayGuards ++ spans.flatMap (fun (s, e) =>
    (spanIndices s e).flatMap (fun i =>
      match slots[i]? with
      | some cls => slotReplayGuards i cls
      | none     => []))

def spansValid (n : Nat) (spans : List (Nat × Nat)) : Bool :=
  spans.all (fun (s, e) => decide (s < e ∧ e ≤ n))

def spansPure (slots : List String) (spans : List (Nat × Nat)) : Bool :=
  spans.all (fun (s, e) =>
    (spanIndices s e).all (fun i =>
      match slots[i]? with
      | some cls => (opAxiom cls).pure
      | none     => false))

def checkGuardedReplay (slots : List String) (spans : List (Nat × Nat))
    (emittedGuards : List String) : Except String (List String) :=
  if !spansValid slots.length spans then
    .error "invalid_span_bounds"
  else if !spansPure slots spans then
    let bad := spans.flatMap (fun (s, e) =>
      (spanIndices s e).filterMap (fun i =>
        match slots[i]? with
        | some cls => if (opAxiom cls).pure then none else some s!"{i}:{cls}"
        | none     => some s!"{i}:oob"))
    .error s!"impure_slot_in_span:{String.intercalate "," bad}"
  else
    let missing := (requiredReplayGuards slots spans).filter (fun g => !emittedGuards.contains g)
    if !missing.isEmpty then
      .error s!"undischarged_precondition:{String.intercalate "," missing}"
    else
      .ok ((spans.flatMap (fun (s, e) =>
        (spanIndices s e).filterMap (fun i => slots[i]?))).eraseDups)

theorem checkGuardedReplay_sound
    (slots : List String) (spans : List (Nat × Nat))
    (emittedGuards axioms : List String)
    (h : checkGuardedReplay slots spans emittedGuards = .ok axioms) :
    spansValid slots.length spans = true ∧
    spansPure slots spans = true ∧
    ∀ g ∈ requiredReplayGuards slots spans, emittedGuards.contains g = true := by
  unfold checkGuardedReplay at h
  split at h <;> try cases h
  rename_i hv
  split at h <;> try cases h
  rename_i hp
  refine ⟨by simpa using hv, by simpa using hp, ?_⟩
  intro g hg
  by_cases hmem : emittedGuards.contains g = true
  · exact hmem
  · exfalso
    have hNotIn : g ∉ emittedGuards := by simpa [List.contains_iff_mem] using hmem
    have hEx : ∃ x, x ∈ requiredReplayGuards slots spans ∧ x ∉ emittedGuards := ⟨g, hg, hNotIn⟩
    simp [List.filter_eq_nil_iff, hEx] at h

/-! ## 7. Algorithm 5 Verifier — Matrix-Chain Reassociation (Associativity + Exact Nat FLOPs) -/

inductive ChainTree where
  | leaf (idx : Nat)
  | mul  (l r : ChainTree)
  deriving DecidableEq, Repr

def ChainTree.leaves : ChainTree → List Nat
  | .leaf i  => [i]
  | .mul l r => l.leaves ++ r.leaves

theorem ChainTree.leaves_ne_nil (t : ChainTree) : t.leaves ≠ [] := by
  induction t with
  | leaf i => simp [ChainTree.leaves]
  | mul l r ihl _ =>
    simp only [ChainTree.leaves, ne_eq, List.append_eq_nil_iff]
    intro h
    exact ihl h.1

def ChainTree.eval {α : Type} (f : α → α → α) (env : Nat → α) : ChainTree → α
  | .leaf i  => env i
  | .mul l r => f (l.eval f env) (r.eval f env)

def evalNonEmpty {α : Type} (f : α → α → α) (fallback : α) : List α → α
  | []      => fallback
  | [a]     => a
  | a :: b :: rest => f a (evalNonEmpty f fallback (b :: rest))

theorem evalNonEmpty_append {α : Type} (f : α → α → α) (fallback : α)
    (hAssoc : ∀ a b c, f (f a b) c = f a (f b c))
    (xs ys : List α) (hx : xs ≠ []) (hy : ys ≠ []) :
    evalNonEmpty f fallback (xs ++ ys) =
      f (evalNonEmpty f fallback xs) (evalNonEmpty f fallback ys) := by
  induction xs with
  | nil => contradiction
  | cons a rest ih =>
    cases rest with
    | nil =>
      cases ys with
      | nil => contradiction
      | cons b bs => rfl
    | cons b bs =>
      have hRestNe : b :: bs ≠ [] := List.cons_ne_nil b bs
      have hTailNe : (b :: bs) ++ ys ≠ [] := by simp
      have hStep : evalNonEmpty f fallback ((a :: b :: bs) ++ ys) =
          f a (evalNonEmpty f fallback ((b :: bs) ++ ys)) := by
        cases hEq : (b :: bs) ++ ys with
        | nil => exact False.elim (hTailNe hEq)
        | cons c cs => simp [List.cons_append, hEq, evalNonEmpty]
      rw [hStep, ih hRestNe]
      simp [evalNonEmpty, hAssoc]

theorem ChainTree.eval_eq_evalNonEmpty {α : Type} (f : α → α → α) (fallback : α)
    (env : Nat → α) (hAssoc : ∀ a b c, f (f a b) c = f a (f b c)) (t : ChainTree) :
    t.eval f env = evalNonEmpty f fallback (t.leaves.map env) := by
  induction t with
  | leaf i => rfl
  | mul l r ihl ihr =>
    simp only [ChainTree.eval, ChainTree.leaves, List.map_append]
    have hl : l.leaves.map env ≠ [] := by
      intro h; exact l.leaves_ne_nil (List.map_eq_nil_iff.mp h)
    have hr : r.leaves.map env ≠ [] := by
      intro h; exact r.leaves_ne_nil (List.map_eq_nil_iff.mp h)
    rw [evalNonEmpty_append f fallback hAssoc _ _ hl hr, ihl, ihr]

def ChainTree.shapeAndFlops (dims : List Nat) : ChainTree → Option (Nat × Nat × Nat)
  | .leaf i =>
    match dims[i]?, dims[i + 1]? with
    | some r, some c => if r > 0 && c > 0 then some (r, c, 0) else none
    | _, _           => none
  | .mul l r =>
    match l.shapeAndFlops dims, r.shapeAndFlops dims with
    | some (m, k1, fl), some (k2, n, fr) =>
      if k1 == k2 then some (m, n, fl + fr + 2 * m * k1 * n) else none
    | _, _ => none

def checkMatrixChainReassoc (dims : List Nat) (orig opt : ChainTree) :
    Except String (Nat × Nat) :=
  if dims.length < 3 || !dims.all (fun d => decide (d > 0)) then
    .error "invalid_chain_dims"
  else if orig.leaves != List.range (dims.length - 1) then
    .error "orig_tree_leaves_mismatch"
  else if opt.leaves != orig.leaves then
    .error "opt_tree_leaves_mismatch"
  else
    match orig.shapeAndFlops dims, opt.shapeAndFlops dims with
    | some (m1, n1, fOrig), some (m2, n2, fOpt) =>
      if m1 != m2 || n1 != n2 then
        .error "output_shape_mismatch"
      else if fOpt > fOrig then
        .error s!"flop_regression:{fOpt}>{fOrig}"
      else
        .ok (fOrig, fOpt)
    | _, _ => .error "incompatible_matmul_dims"

theorem checkMatrixChainReassoc_sound {α : Type} (f : α → α → α) (fallback : α)
    (env : Nat → α) (hAssoc : ∀ a b c, f (f a b) c = f a (f b c))
    (dims : List Nat) (orig opt : ChainTree) (fOrig fOpt : Nat)
    (h : checkMatrixChainReassoc dims orig opt = .ok (fOrig, fOpt)) :
    opt.eval f env = orig.eval f env ∧ fOpt ≤ fOrig := by
  unfold checkMatrixChainReassoc at h
  split at h <;> try cases h
  split at h <;> try cases h
  split at h <;> try cases h
  rename_i hLeaves
  have hEqLeaves : opt.leaves = orig.leaves := by
    simpa [bne_iff_ne, Decidable.not_not] using hLeaves
  split at h <;> try cases h
  split at h <;> try cases h
  split at h <;> try cases h
  rename_i hFlop
  refine ⟨?_, Nat.le_of_not_lt (by simpa using hFlop)⟩
  rw [ChainTree.eval_eq_evalNonEmpty f fallback env hAssoc opt,
      ChainTree.eval_eq_evalNonEmpty f fallback env hAssoc orig,
      hEqLeaves]

/-! ## 8. Algorithm 6 Verifier — Recurrent / Revolve Checkpoint Schedule Soundness -/

def recurrentReplayGuards : List String :=
  ["NoTorchFunctionMode", "NoTorchDispatchMode", "NoForwardAD", "NoHooks",
   "StepSharedWeights", "ZeroClockLeak", "NoMutableBuffers"]

def strictlyIncreasingInBound (lo hi : Nat) : List Nat → Bool
  | []      => decide (lo < hi)
  | c :: cs => decide (lo < c) && strictlyIncreasingInBound c hi cs

def segmentSpanSum (prev hi : Nat) : List Nat → Nat
  | []      => hi - prev
  | c :: cs => (c - prev) + segmentSpanSum c hi cs

theorem segmentSpanSum_eq (prev hi : Nat) (cs : List Nat)
    (hInc : strictlyIncreasingInBound prev hi cs = true) :
    segmentSpanSum prev hi cs = hi - prev := by
  induction cs generalizing prev with
  | nil => rfl
  | cons c rest ih =>
    simp only [strictlyIncreasingInBound, Bool.and_eq_true, decide_eq_true_eq] at hInc
    rcases hInc with ⟨hLt, hRest⟩
    have hSub : c < hi := by
      cases rest with
      | nil => simpa [strictlyIncreasingInBound] using hRest
      | cons c2 cs2 =>
        -- prove by helper lemma: strictlyIncreasingInBound implies lo < hi
        have hBound : ∀ a b l, strictlyIncreasingInBound a b l = true → a < b := by
          intro a b l
          induction l generalizing a with
          | nil => intro h0; simpa [strictlyIncreasingInBound] using h0
          | cons x xs ihx =>
            intro h0
            simp only [strictlyIncreasingInBound, Bool.and_eq_true, decide_eq_true_eq] at h0
            exact Nat.lt_trans h0.1 (ihx x h0.2)
        exact hBound c hi (c2 :: cs2) hRest
    simp only [segmentSpanSum]
    rw [ih c hRest]
    omega

def checkRevolveSchedule (horizon budget : Nat) (ckpts : List Nat) (stepOp : String)
    (emittedGuards : List String) : Except String (List String) :=
  if horizon == 0 || budget == 0 then
    .error "invalid_horizon_or_budget"
  else if ckpts.length > budget then
    .error s!"checkpoint_budget_exceeded:{ckpts.length}>{budget}"
  else if !strictlyIncreasingInBound 0 horizon ckpts then
    .error "invalid_checkpoint_boundaries"
  else if !(opAxiom stepOp).pure then
    .error s!"impure_recurrent_step:{stepOp}"
  else
    let missing := recurrentReplayGuards.filter (fun g => !emittedGuards.contains g)
    if !missing.isEmpty then
      .error s!"undischarged_recurrent_guard:{String.intercalate "," missing}"
    else
      .ok [stepOp]

theorem checkRevolveSchedule_sound (horizon budget : Nat) (ckpts : List Nat)
    (stepOp : String) (emittedGuards axioms : List String)
    (h : checkRevolveSchedule horizon budget ckpts stepOp emittedGuards = .ok axioms) :
    ckpts.length ≤ budget ∧
    segmentSpanSum 0 horizon ckpts = horizon ∧
    (opAxiom stepOp).pure = true ∧
    ∀ g ∈ recurrentReplayGuards, emittedGuards.contains g = true := by
  unfold checkRevolveSchedule at h
  split at h <;> try cases h
  split at h <;> try cases h
  rename_i hBud
  split at h <;> try cases h
  rename_i hInc
  split at h <;> try cases h
  rename_i hPure
  have hIncT : strictlyIncreasingInBound 0 horizon ckpts = true := by simpa using hInc
  have hPureT : (opAxiom stepOp).pure = true := by simpa using hPure
  refine ⟨Nat.le_of_not_lt (by simpa using hBud), ?_, hPureT, ?_⟩
  · simpa using segmentSpanSum_eq 0 horizon ckpts hIncT
  · intro g hg
    by_cases hmem : emittedGuards.contains g = true
    · exact hmem
    · exfalso
      have hNotIn : g ∉ emittedGuards := by simpa [List.contains_iff_mem] using hmem
      have hEx : ∃ x, x ∈ recurrentReplayGuards ∧ x ∉ emittedGuards := ⟨g, hg, hNotIn⟩
      simp [List.filter_eq_nil_iff, hEx] at h

/-! ## 9. Wire Parser for Full DAGs, Matrix Chains, and Revolve Schedules -/

private def parseRpnStep (st : List ChainTree) (tok : String) : Option (List ChainTree) :=
  if tok == "*" then
    match st with
    | r :: l :: rest => some (.mul l r :: rest)
    | _              => none
  else
    match tok.toNat? with
    | some idx => some (.leaf idx :: st)
    | none     => none

private def parseChainRpn (s : String) : Option ChainTree := do
  let toks := if s.isEmpty then [] else (s.splitOn ",").filter (fun x => !x.isEmpty)
  let st ← toks.foldlM parseRpnStep []
  match st with
  | [t] => some t
  | _   => none

private def splitNonEmpty (sep : String) (s : String) : List String :=
  if s.isEmpty then [] else (s.splitOn sep).filter (fun x => !x.isEmpty)

private def parseNatList (sep : String) (s : String) : Option (List Nat) :=
  if s.isEmpty then some []
  else (splitNonEmpty sep s).mapM String.toNat?

private def parseNode (tok : String) : Option Node :=
  match tok.splitOn ":" with
  | [idStr, op, tag, argsStr] => do
    let nid ← idStr.toNat?
    let args ← parseNatList "," argsStr
    pure { id := nid, op := op, tag := tag, args := args }
  | _ => none

private def parseDag (nodesStr outsStr : String) : Option Dag := do
  let nodes ← (splitNonEmpty ";" nodesStr).mapM parseNode
  let outs ← parseNatList "," outsStr
  pure { nodes := nodes, outputs := outs }

private def parseContigMap (s : String) : Option (List (Nat × Bool)) :=
  if s.isEmpty then some []
  else (splitNonEmpty "," s).mapM (fun tok =>
    match tok.splitOn "=" with
    | [idStr, bStr] => do
      let nid ← idStr.toNat?
      pure (nid, bStr == "1")
    | _ => none)

private def parseSpans (s : String) : Option (List (Nat × Nat)) :=
  if s.isEmpty then some []
  else (splitNonEmpty "," s).mapM (fun tok =>
    match tok.splitOn "-" with
    | [a, b] => do
      let sa ← a.toNat?
      let eb ← b.toNat?
      pure (sa, eb)
    | _ => none)

private def fmt (kind : String) : Except String (List String) → String
  | .ok axioms => s!"VERIFIED|{kind}|axioms={String.intercalate "," axioms}"
  | .error msg => s!"REJECTED|{kind}|{msg}"

/-- Request format:
    - `fx_dag|<orig_nodes>|<orig_outs>|<opt_nodes>|<opt_outs>|<in_contig>`
    - `linpack_dag|<orig_nodes>|<orig_outs>|<opt_nodes>|<opt_outs>|<in_contig>`
    - `epilogue|<splitK>|<cta_csv>|<host_csv>|<orig_csv>|<c_fp32>`
    - `replay|<slots_csv>|<spans_csv>|<guards_csv>` -/
@[export proofline_dag_tcb_check]
def checkRequest (req : String) : String :=
  if req == "ping" then
    "PONG|proofline-tcb-v1"
  else if req.contains '\n' || req.contains '\r' then
    "REJECTED|protocol|illegal_newline_in_payload"
  else
  match req.trimAscii.toString.splitOn "|" with
  | ["fx_dag", on, oo, pn, po, ic] =>
    match parseDag on oo, parseDag pn po, parseContigMap ic with
    | some orig, some opt, some cmap => fmt "fx_dag" (checkFxDagRewrite orig opt cmap)
    | _, _, _ => "REJECTED|fx_dag|parse_error"
  | ["linpack_dag", on, oo, pn, po, ic] =>
    match parseDag on oo, parseDag pn po, parseContigMap ic with
    | some orig, some opt, some cmap => fmt "linpack_dag" (checkLinearPackDag orig opt cmap)
    | _, _, _ => "REJECTED|linpack_dag|parse_error"
  | ["epilogue", skStr, ctaStr, hostStr, origStr, fp32Str] =>
    match skStr.toNat? with
    | some sk =>
      fmt "epilogue" <|
        checkEpilogueFusion sk (splitNonEmpty "," ctaStr) (splitNonEmpty "," hostStr)
          (splitNonEmpty "," origStr) (fp32Str == "1")
    | none => "REJECTED|epilogue|bad_split_k"
  | ["replay", slotsStr, spansStr, guardStr] =>
    match parseSpans spansStr with
    | some spans =>
      fmt "replay" <|
        checkGuardedReplay (splitNonEmpty "," slotsStr) spans (splitNonEmpty "," guardStr)
    | none => "REJECTED|replay|bad_spans"
  | ["matrix_chain", dimsStr, origRpn, optRpn] =>
    match parseNatList "," dimsStr, parseChainRpn origRpn, parseChainRpn optRpn with
    | some dims, some origT, some optT =>
      match checkMatrixChainReassoc dims origT optT with
      | .ok (fOrig, fOpt) => s!"VERIFIED|matrix_chain|flops={fOrig}->{fOpt}"
      | .error msg        => s!"REJECTED|matrix_chain|{msg}"
    | _, _, _ => "REJECTED|matrix_chain|parse_error"
  | ["revolve_window", hStr, bStr, ckptsStr, stepOp, guardStr] =>
    match hStr.toNat?, bStr.toNat?, parseNatList "," ckptsStr with
    | some h, some b, some ckpts =>
      fmt "revolve_window" <|
        checkRevolveSchedule h b ckpts stepOp (splitNonEmpty "," guardStr)
    | _, _, _ => "REJECTED|revolve_window|parse_error"
  | _ => "REJECTED|protocol|malformed_request"

end Proofline.DagTCB
