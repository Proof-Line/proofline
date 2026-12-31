import Std

/-!
# DagTcb.lean

Executable DAG-level Minimal Trusted Computing Base (TCB) kernel in Lean 4
(`import Std` ONLY, zero Mathlib, zero `sorry`, zero custom `axiom`, zero
`native_decide`).

Checks FULL before/after IR DAGs directly in Lean 4 across 6 optimization families:
  1. `fx_dag`         : Algebraic identity elimination (`add_zero`, `mul_one`) + pure CSE
                        with memory-effect epochs (blocks reads crossing writes),
                        executed-expression coverage (blocks dropping dead raising ops
                        or inserting spurious layout ops), per-observer layout safety,
                        bidirectional output layout equivalence, exact/conditional
                        storage provenance across all observable handles, and output
                        container skeleton equality.
  2. `linpack_dag`    : Parallel Linear weight packing with full-producer weight/bias
                        binding + exact slice interval `(start, stop, hash)` provenance,
                        storage-offset tracking, and downstream layout/aliasing checks.
  3. `epilogue`       : GEMM + epilogue CTA/host split (`split_k`, tile homomorphism, FP32).
  4. `replay`         : Guarded activation checkpointing over layer chains.
  5. `matrix_chain`   : Associative matrix-chain reassociation + exact `Nat` FLOP dominance.
  6. `revolve_window` : Bounded recurrent checkpoint schedule + telescoping span sum.
-/

set_option autoImplicit false

namespace Proofline.DagTCB

/-! ## 1. Closed-World Operator Axiom Table -/

structure OpAxiom where
  pure                 : Bool
  producesContig       : Bool -- ALWAYS contiguous across all PyTorch layouts (incl. transposed, channels_last, MHA)
  mayMaterializeContig : Bool -- MAY materialize contiguous on some non-contig inputs (e.g. gapped slice)
  preservesContig      : Bool -- contiguous if all inputs are contiguous
  materializesGapped   : Bool -- contiguous if all inputs are contiguous or row-major gapped slices (TensorIterator / clone)
  allocatesFresh       : Bool -- output ALWAYS has fresh storage distinct from inputs
  observesLayout       : Bool -- depends on stride / contiguity (e.g. view, stride)
  observesIdentity     : Bool -- depends on data_ptr / storage sharing
  tileLocalEpilogue    : Bool -- satisfies f(A || B) = f(A) || f(B) along N tiles
  deriving DecidableEq, Repr

/-- Closed-world sound default: unregistered ops map to top (impure, non-contig,
    observes layout & identity, not tile-local).
    Verified empirically against PyTorch 2.10 across 2D + 4D adversarial layouts
    (contiguous, gapped_slice, split_last_dim, transposed, broadcast_expand,
    storage_offset, empty, 4D channels_last, 4D MHA transpose(1,2)):
    - TensorIterator elementwise ops use `preserve_format` (`producesContig := false`,
      `mayMaterializeContig := true`, `materializesGapped := true`).
    - `sdpa` returns non-contiguous strides on MHA `(B, T, H, D).transpose(1, 2)` on
      both CPU and CUDA; `rmsnorm` and `conv2d` preserve 4D `channels_last`.
    - `dropout` has `pure := false` and `allocatesFresh := false` (`Dropout(0)` may
      return its input unchanged without copying). -/
def opAxiom : String → OpAxiom
  | "input"              => { pure := true,  producesContig := false, mayMaterializeContig := false, preservesContig := true,  materializesGapped := false, allocatesFresh := false, observesLayout := false, observesIdentity := false, tileLocalEpilogue := false }
  | "add_zero"           => { pure := true,  producesContig := false, mayMaterializeContig := true,  preservesContig := true,  materializesGapped := true,  allocatesFresh := true,  observesLayout := false, observesIdentity := false, tileLocalEpilogue := true  }
  | "mul_one"            => { pure := true,  producesContig := false, mayMaterializeContig := true,  preservesContig := true,  materializesGapped := true,  allocatesFresh := true,  observesLayout := false, observesIdentity := false, tileLocalEpilogue := true  }
  | "contiguous"         => { pure := true,  producesContig := true,  mayMaterializeContig := true,  preservesContig := true,  materializesGapped := true,  allocatesFresh := false, observesLayout := false, observesIdentity := false, tileLocalEpilogue := true  }
  | "clone"              => { pure := true,  producesContig := false, mayMaterializeContig := true,  preservesContig := true,  materializesGapped := true,  allocatesFresh := true,  observesLayout := false, observesIdentity := false, tileLocalEpilogue := true  }
  | "clone_contiguous"   => { pure := true,  producesContig := true,  mayMaterializeContig := true,  preservesContig := true,  materializesGapped := true,  allocatesFresh := true,  observesLayout := false, observesIdentity := false, tileLocalEpilogue := true  }
  | "bias"               => { pure := true,  producesContig := false, mayMaterializeContig := true,  preservesContig := true,  materializesGapped := true,  allocatesFresh := true,  observesLayout := false, observesIdentity := false, tileLocalEpilogue := true  }
  | "relu"               => { pure := true,  producesContig := false, mayMaterializeContig := true,  preservesContig := true,  materializesGapped := true,  allocatesFresh := true,  observesLayout := false, observesIdentity := false, tileLocalEpilogue := true  }
  | "silu"               => { pure := true,  producesContig := false, mayMaterializeContig := true,  preservesContig := true,  materializesGapped := true,  allocatesFresh := true,  observesLayout := false, observesIdentity := false, tileLocalEpilogue := true  }
  | "gelu"               => { pure := true,  producesContig := false, mayMaterializeContig := true,  preservesContig := true,  materializesGapped := true,  allocatesFresh := true,  observesLayout := false, observesIdentity := false, tileLocalEpilogue := true  }
  | "sigmoid"            => { pure := true,  producesContig := false, mayMaterializeContig := true,  preservesContig := true,  materializesGapped := true,  allocatesFresh := true,  observesLayout := false, observesIdentity := false, tileLocalEpilogue := true  }
  | "tanh"               => { pure := true,  producesContig := false, mayMaterializeContig := true,  preservesContig := true,  materializesGapped := true,  allocatesFresh := true,  observesLayout := false, observesIdentity := false, tileLocalEpilogue := true  }
  | "neg"                => { pure := true,  producesContig := false, mayMaterializeContig := true,  preservesContig := true,  materializesGapped := true,  allocatesFresh := true,  observesLayout := false, observesIdentity := false, tileLocalEpilogue := true  }
  | "add"                => { pure := true,  producesContig := false, mayMaterializeContig := true,  preservesContig := true,  materializesGapped := true,  allocatesFresh := true,  observesLayout := false, observesIdentity := false, tileLocalEpilogue := true  }
  | "sub"                => { pure := true,  producesContig := false, mayMaterializeContig := true,  preservesContig := true,  materializesGapped := true,  allocatesFresh := true,  observesLayout := false, observesIdentity := false, tileLocalEpilogue := true  }
  | "mul"                => { pure := true,  producesContig := false, mayMaterializeContig := true,  preservesContig := true,  materializesGapped := true,  allocatesFresh := true,  observesLayout := false, observesIdentity := false, tileLocalEpilogue := true  }
  | "linear"             => { pure := true,  producesContig := true,  mayMaterializeContig := true,  preservesContig := true,  materializesGapped := true,  allocatesFresh := true,  observesLayout := false, observesIdentity := false, tileLocalEpilogue := false }
  | "linear_packed"      => { pure := true,  producesContig := true,  mayMaterializeContig := true,  preservesContig := true,  materializesGapped := true,  allocatesFresh := true,  observesLayout := false, observesIdentity := false, tileLocalEpilogue := false }
  | "layernorm"          => { pure := true,  producesContig := true,  mayMaterializeContig := true,  preservesContig := true,  materializesGapped := true,  allocatesFresh := true,  observesLayout := false, observesIdentity := false, tileLocalEpilogue := false }
  | "rmsnorm"            => { pure := true,  producesContig := false, mayMaterializeContig := true,  preservesContig := true,  materializesGapped := false, allocatesFresh := true,  observesLayout := false, observesIdentity := false, tileLocalEpilogue := false }
  | "matmul"             => { pure := true,  producesContig := true,  mayMaterializeContig := true,  preservesContig := true,  materializesGapped := true,  allocatesFresh := true,  observesLayout := false, observesIdentity := false, tileLocalEpilogue := false }
  | "sdpa"               => { pure := true,  producesContig := false, mayMaterializeContig := true,  preservesContig := true,  materializesGapped := false, allocatesFresh := true,  observesLayout := false, observesIdentity := false, tileLocalEpilogue := false }
  | "conv2d"             => { pure := true,  producesContig := false, mayMaterializeContig := true,  preservesContig := true,  materializesGapped := false, allocatesFresh := true,  observesLayout := false, observesIdentity := false, tileLocalEpilogue := false }
  | "embedding_pure"     => { pure := true,  producesContig := true,  mayMaterializeContig := true,  preservesContig := true,  materializesGapped := true,  allocatesFresh := true,  observesLayout := false, observesIdentity := false, tileLocalEpilogue := false }
  | "split_slice"        => { pure := true,  producesContig := false, mayMaterializeContig := false, preservesContig := false, materializesGapped := false, allocatesFresh := false, observesLayout := false, observesIdentity := false, tileLocalEpilogue := false }
  | "slice_strided"      => { pure := true,  producesContig := false, mayMaterializeContig := false, preservesContig := false, materializesGapped := false, allocatesFresh := false, observesLayout := false, observesIdentity := false, tileLocalEpilogue := false }
  | "transpose"          => { pure := true,  producesContig := false, mayMaterializeContig := false, preservesContig := false, materializesGapped := false, allocatesFresh := false, observesLayout := false, observesIdentity := false, tileLocalEpilogue := false }
  | "dropout"            => { pure := false, producesContig := false, mayMaterializeContig := true,  preservesContig := true,  materializesGapped := false, allocatesFresh := false, observesLayout := false, observesIdentity := true,  tileLocalEpilogue := false }
  | "block"              => { pure := true,  producesContig := false, mayMaterializeContig := true,  preservesContig := true,  materializesGapped := false, allocatesFresh := true,  observesLayout := false, observesIdentity := false, tileLocalEpilogue := false }
  | "view"               => { pure := true,  producesContig := false, mayMaterializeContig := false, preservesContig := true,  materializesGapped := false, allocatesFresh := false, observesLayout := true,  observesIdentity := false, tileLocalEpilogue := false }
  | "stride_read"        => { pure := true,  producesContig := true,  mayMaterializeContig := true,  preservesContig := true,  materializesGapped := true,  allocatesFresh := true,  observesLayout := true,  observesIdentity := false, tileLocalEpilogue := false }
  | "data_ptr"           => { pure := true,  producesContig := true,  mayMaterializeContig := true,  preservesContig := true,  materializesGapped := true,  allocatesFresh := true,  observesLayout := false, observesIdentity := true,  tileLocalEpilogue := false }
  | "fp8_quant"          => { pure := true,  producesContig := false, mayMaterializeContig := true,  preservesContig := true,  materializesGapped := false, allocatesFresh := true,  observesLayout := false, observesIdentity := false, tileLocalEpilogue := false }
  | "batchnorm"          => { pure := false, producesContig := false, mayMaterializeContig := true,  preservesContig := true,  materializesGapped := false, allocatesFresh := true,  observesLayout := false, observesIdentity := false, tileLocalEpilogue := false }
  | "embedding_max_norm" => { pure := false, producesContig := true,  mayMaterializeContig := true,  preservesContig := true,  materializesGapped := true,  allocatesFresh := true,  observesLayout := false, observesIdentity := false, tileLocalEpilogue := false }
  | "inplace_add"        => { pure := false, producesContig := false, mayMaterializeContig := false, preservesContig := true,  materializesGapped := false, allocatesFresh := false, observesLayout := false, observesIdentity := true,  tileLocalEpilogue := false }
  | _                    => { pure := false, producesContig := false, mayMaterializeContig := false, preservesContig := false, materializesGapped := false, allocatesFresh := false, observesLayout := true,  observesIdentity := true,  tileLocalEpilogue := false }

/-! ## 2. Real IR DAG Representation & Lean-Computed Dataflow Facts -/

structure Node where
  id   : Nat
  op   : String
  tag  : String     -- canonical parameter/weight/config fingerprint
  args : List Nat   -- predecessor node IDs (must be strictly < id for acyclicity)
  deriving DecidableEq, Repr

structure Dag where
  nodes    : List Node
  outputs  : List Nat
  skeleton : String := ""
  deriving DecidableEq, Repr

def Dag.findNode (d : Dag) (nid : Nat) : Option Node :=
  d.nodes.find? (fun n => n.id == nid)

/-- Well-formed acyclic DAG check: strictly increasing IDs 0..N-1, all arg refs < id,
    input nodes have zero predecessors, and all output refs < N. -/
def Dag.wellFormed (d : Dag) : Bool :=
  let n := d.nodes.length
  let indexed := (List.range n).zip d.nodes
  indexed.all (fun (idx, nd) =>
    nd.id == idx &&
    nd.args.all (fun a => a < idx) &&
    (if nd.op == "input" then nd.args.isEmpty else true)) &&
  d.outputs.all (fun o => o < n)

def Dag.inputSignature (d : Dag) : List (Nat × String) :=
  d.nodes.filterMap (fun nd => if nd.op == "input" then some (nd.id, nd.tag) else none)

/-- Validate that `inputContig` has no duplicate keys and every key references an
    actual `"input"` placeholder in BOTH `orig` and `opt`. -/
def contigMapValid (orig opt : Dag) (cmap : List (Nat × Bool)) : Bool :=
  let keys := cmap.map (·.1)
  keys.eraseDups.length == keys.length &&
  keys.all (fun k =>
    (match orig.findNode k with | some nd => nd.op == "input" | none => false) &&
    (match opt.findNode k with | some nd => nd.op == "input" | none => false))

/-- Three-state layout abstract domain (`contig < gapped < unknown`):
    - `contig`  : guaranteed row-major contiguous (`is_contiguous() == true`).
    - `gapped`  : row-major non-permuted gapped slice (e.g. `split(linear_packed, dim=-1)`);
                  NOT contiguous (breaks `view`/`stride`), but TensorIterator / `clone`
                  materializes it back to `contig`.
    - `unknown` : arbitrary stride (possibly transposed / `channels_last` / MHA permuted),
                  where TensorIterator may preserve non-contiguous strides. -/
inductive LayoutState where
  | contig
  | gapped
  | unknown
  deriving DecidableEq, Repr

def lookupLayout (env : List (Nat × LayoutState)) (nid : Nat) : LayoutState :=
  match env.find? (fun (k, _) => k == nid) with
  | some (_, st) => st
  | none         => .unknown

/-- Compute guaranteed-layout lower bound (`upper := false`) OR optimistic possible-contig
    upper bound (`upper := true`). Binary/n-ary ops require ALL inputs to satisfy the
    layout precondition (blocks e.g. `1d_contig + transposed -> transposed`). -/
def computeLayout (d : Dag) (inputContig : List (Nat × Bool)) (upper : Bool := false) :
    List (Nat × LayoutState) :=
  d.nodes.foldl (fun env nd =>
    let st : LayoutState :=
      if nd.op == "input" then
        match inputContig.find? (fun (k, _) => k == nd.id) with
        | some (_, true) => .contig
        | _              => .unknown
      else
        let ax := opAxiom nd.op
        if ax.producesContig || (upper && ax.mayMaterializeContig) then .contig
        else if nd.op == "split_slice" then
          match nd.args with
          | [a] => if lookupLayout env a == .contig then .gapped else .unknown
          | _   => .unknown
        else if ax.materializesGapped && !nd.args.isEmpty &&
            nd.args.all (fun a => let s := lookupLayout env a; s == .contig || s == .gapped) then
          .contig
        else if ax.preservesContig && !nd.args.isEmpty &&
            nd.args.all (fun a => lookupLayout env a == .contig) then
          .contig
        else .unknown
    env ++ [(nd.id, st)]
  ) []

/- Collision-free inductive value AST with memory-effect epochs (`epoch : Nat`).
   Every impure / mutating / opaque node increments `epoch`, so pure reads (e.g. `neg(x)`)
   can NEVER move across or be CSE'd across an intervening write (`x.add_(1)`). -/
mutual
  inductive ValExpr where
    | input  (id : Nat) (tag : String)
    | pure   (epoch : Nat) (op tag : String) (args : ValList)
    | impure (ord : Nat) (op tag : String) (args : ValList)
    | err    (id : Nat)
    deriving DecidableEq, Repr

  inductive ValList where
    | nil
    | cons (hd : ValExpr) (tl : ValList)
    deriving DecidableEq, Repr
end

def ValList.ofList : List ValExpr → ValList
  | []      => .nil
  | x :: xs => .cons x (ValList.ofList xs)

mutual
  def ValExpr.hasErr : ValExpr → Bool
    | .input _ _          => false
    | .pure _ _ _ args    => args.hasErr
    | .impure _ _ _ args  => args.hasErr
    | .err _              => true

  def ValList.hasErr : ValList → Bool
    | .nil       => false
    | .cons h t  => h.hasErr || t.hasErr
end

/-- Only total, dtype-verified algebraic scalar identities (`add_zero`, `mul_one`) may be
    eliminated in `fx_dag`. `contiguous` and `clone` are NEVER freely stripped in `fx_dag`
    because `contiguous` can raise on sparse tensors or change strides/aliasing. -/
def isAlgIdentityOp (op : String) : Bool :=
  op == "add_zero" || op == "mul_one"

def lookupVal (env : List (Nat × ValExpr)) (nid : Nat) : ValExpr :=
  match env.find? (fun (k, _) => k == nid) with
  | some (_, v) => v
  | none        => .err nid

/-- Strict value AST WITHOUT stripping `add_zero`/`mul_one` (used to distinguish
    `contract=exact` from `contract=algebraic_finite_fp_dense_strided`). -/
def computeStrictValueExprs (d : Dag) : List (Nat × ValExpr) :=
  (d.nodes.foldl (fun (acc : List (Nat × ValExpr) × Nat) nd =>
    let (env, epoch) := acc
    if nd.op == "input" then
      (env ++ [(nd.id, .input nd.id nd.tag)], epoch)
    else if (opAxiom nd.op).pure then
      (env ++ [(nd.id, .pure epoch nd.op nd.tag (ValList.ofList (nd.args.map (lookupVal env))))], epoch)
    else
      (env ++ [(nd.id, .impure epoch nd.op nd.tag (ValList.ofList (nd.args.map (lookupVal env))))], epoch + 1)
  ) ([], 0)).1

/-- Per-node execution epoch (increments after each impure / mutating / opaque node). -/
def computeNodeEpochs (d : Dag) : List (Nat × Nat) :=
  (d.nodes.foldl (fun (acc : List (Nat × Nat) × Nat) nd =>
    let (env, epoch) := acc
    let nextEpoch := if nd.op == "input" || (opAxiom nd.op).pure then epoch else epoch + 1
    (env ++ [(nd.id, epoch)], nextEpoch)
  ) ([], 0)).1

def lookupEpoch (env : List (Nat × Nat)) (nid : Nat) : Nat :=
  match env.find? (fun (k, _) => k == nid) with
  | some (_, ep) => ep
  | none         => 0

/-- Compute whether a node's layout/stride could have been normalized by an upstream
    `add_zero`/`mul_one` (blocks `(x+0).transpose(0,2).stride() -> x.transpose(0,2).stride()`
    on singleton-dim strides like `(3, 97, 1)`). -/
def computeUpstreamAlgId (d : Dag) : List (Nat × Bool) :=
  d.nodes.foldl (fun env nd =>
    let flag :=
      if isAlgIdentityOp nd.op then true
      else if (opAxiom nd.op).producesContig then false
      else nd.args.any (fun a =>
        match env.find? (fun (k, _) => k == a) with
        | some (_, b) => b
        | none        => false)
    env ++ [(nd.id, flag)]
  ) []

def lookupFlag (env : List (Nat × Bool)) (nid : Nat) : Bool :=
  match env.find? (fun (k, _) => k == nid) with
  | some (_, b) => b
  | none        => false

/-- Canonical value AST of every node in `fx_dag`, carrying the memory-effect `epoch`.
    Impure/mutating/opaque nodes get sequential ordinals AND advance `epoch` by 1 so
    reads before vs after a write produce distinct `ValExpr`s. -/
def computeValueExprs (d : Dag) : List (Nat × ValExpr) :=
  (d.nodes.foldl (fun (acc : List (Nat × ValExpr) × Nat) nd =>
    let (env, epoch) := acc
    if nd.op == "input" then
      (env ++ [(nd.id, .input nd.id nd.tag)], epoch)
    else if isAlgIdentityOp nd.op then
      match nd.args with
      | [a] => (env ++ [(nd.id, lookupVal env a)], epoch)
      | _   => (env ++ [(nd.id, .err nd.id)], epoch)
    else if nd.op == "split_slice" || nd.op == "linear_packed" then
      -- Packing ops are invalid outside `linpack_dag`
      (env ++ [(nd.id, .err nd.id)], epoch)
    else if (opAxiom nd.op).pure then
      (env ++ [(nd.id, .pure epoch nd.op nd.tag (ValList.ofList (nd.args.map (lookupVal env))))], epoch)
    else
      (env ++ [(nd.id, .impure epoch nd.op nd.tag (ValList.ofList (nd.args.map (lookupVal env))))], epoch + 1)
  ) ([], 0)).1

/-- Parse a `linear_packed` tag `<fullFp>~<outFeat>~<s0>.<e0>.<fp0>+<s1>.<e1>.<fp1>...`. -/
def parsePackedLinearTag (tag : String) : Option (String × Nat × List String) :=
  match tag.splitOn "~" with
  | [fullFp, outStr, slicesStr] =>
    match outStr.toNat? with
    | some outFeat =>
      if fullFp.isEmpty || outFeat == 0 || slicesStr.isEmpty then none
      else some (fullFp, outFeat, slicesStr.splitOn "+")
    | none => none
  | _ => none

/-- Parse a `split_slice` tag `<kind>.<start>.<stop>.<sliceFp>` (where `kind` is `sp_i`
    for int `torch.split`, `sp_l` for list/tuple `torch.split`, `sp` legacy, or `sl` for `z[..., a:b]`). -/
def parseSplitSliceTag (tag : String) : Option (String × Nat × Nat × String) :=
  match tag.splitOn "." with
  | [kind, sStr, eStr, fp] =>
    match sStr.toNat?, eStr.toNat? with
    | some s, some e =>
      if (kind == "sp_i" || kind == "sp_l" || kind == "sp" || kind == "sl") && s < e && !fp.isEmpty then
        some (kind, s, e, fp)
      else none
    | _, _ => none
  | [sStr, eStr, fp] =>
    match sStr.toNat?, eStr.toNat? with
    | some s, some e =>
      if s < e && !fp.isEmpty then some ("sl", s, e, fp) else none
    | _, _ => none
  | _ => none

/-- Check whether `nd` is a `clone_contiguous` directly materializing a `split_slice`. -/
def isSplitCloneContig (d : Dag) (nd : Node) : Bool :=
  if nd.op == "clone_contiguous" then
    match nd.args with
    | [a] => match d.findNode a with | some src => src.op == "split_slice" | none => false
    | _   => false
  else false

/-- Canonicalize `split_slice(linear_packed(x, full~N~slices), kind.start.stop.fp)` to
    `linear(x, fp)` at **`linear_packed`'s OWN execution epoch** (so moving `linear_packed`
    across an in-place write `x.add_(1)` is caught even when `split_slice` runs later!),
    while keeping `linear_packed` itself bound to `full` and allowing `clone_contiguous`
    ONLY directly on `split_slice`. -/
def unpackLinearValueExprs (d : Dag) : List (Nat × ValExpr) :=
  (d.nodes.foldl (fun (acc : List (Nat × ValExpr) × Nat) nd =>
    let (env, epoch) := acc
    if nd.op == "input" then
      (env ++ [(nd.id, .input nd.id nd.tag)], epoch)
    else if isAlgIdentityOp nd.op then
      match nd.args with
      | [a] => (env ++ [(nd.id, lookupVal env a)], epoch)
      | _   => (env ++ [(nd.id, .err nd.id)], epoch)
    else if isSplitCloneContig d nd then
      match nd.args with
      | [a] => (env ++ [(nd.id, lookupVal env a)], epoch)
      | _   => (env ++ [(nd.id, .err nd.id)], epoch)
    else if nd.op == "linear_packed" then
      match nd.args, parsePackedLinearTag nd.tag with
      | [a], some (fullFp, _, _) =>
        (env ++ [(nd.id, .pure epoch "linear" fullFp (ValList.ofList [lookupVal env a]))], epoch)
      | _, _ => (env ++ [(nd.id, .err nd.id)], epoch)
    else if nd.op == "split_slice" then
      match nd.args, parseSplitSliceTag nd.tag with
      | [srcId], some (_, _, e, sliceFp) =>
        match d.findNode srcId, lookupVal env srcId with
        | some src, .pure srcEpoch "linear" _ srcArgs =>
          match src.op == "linear_packed", src.args, parsePackedLinearTag src.tag with
          | true, [_], some (_, outFeat, slices) =>
            if e ≤ outFeat && slices.contains nd.tag then
              (env ++ [(nd.id, .pure srcEpoch "linear" sliceFp srcArgs)], epoch)
            else
              (env ++ [(nd.id, .err nd.id)], epoch)
          | _, _, _ => (env ++ [(nd.id, .err nd.id)], epoch)
        | _, _ => (env ++ [(nd.id, .err nd.id)], epoch)
      | _, _ => (env ++ [(nd.id, .err nd.id)], epoch)
    else if (opAxiom nd.op).pure then
      (env ++ [(nd.id, .pure epoch nd.op nd.tag (ValList.ofList (nd.args.map (lookupVal env))))], epoch)
    else
      (env ++ [(nd.id, .impure epoch nd.op nd.tag (ValList.ofList (nd.args.map (lookupVal env))))], epoch + 1)
  ) ([], 0)).1

/-- All nodes in `env` (including dead/unreachable nodes!) must be schema-valid (`!hasErr`). -/
def allNodesErrorFree (env : List (Nat × ValExpr)) : Bool :=
  env.all (fun (_, v) => !v.hasErr)

/-- Ordered list of impure/effectful operations (op, tag, canonical input ASTs). -/
def impureTrace (d : Dag) (vexprs : List (Nat × ValExpr)) : List (String × String × List ValExpr) :=
  d.nodes.filterMap (fun nd =>
    if nd.op == "input" || (opAxiom nd.op).pure then none
    else some (nd.op, nd.tag, nd.args.map (lookupVal vexprs)))

/-- Does `nid` have ONLY `split_slice` consumers and is NOT directly in `d.outputs`? -/
def onlySplitConsumers (d : Dag) (nid : Nat) : Bool :=
  !d.outputs.contains nid &&
  let users := d.nodes.filter (fun u => u.args.contains nid)
  !users.isEmpty && users.all (fun u => u.op == "split_slice")

/-- Deduplicate while preserving FIRST-OCCURRENCE execution order (blocks swapping
    two raising partial ops like `x.view(2)` vs `x[99]` while preserving valid CSE). -/
def dedupKeepFirst {α : Type} [BEq α] (xs : List α) : List α :=
  xs.foldl (fun acc x => if acc.contains x then acc else acc ++ [x]) []

/-- Ordered first-occurrence sequence of non-eliminable executed expressions in `d`.
    Requiring sequence equality between `orig` and `opt` prevents:
    1. Dropping dead partial ops that can raise (e.g. `x.view(0,0)` or sparse `x.contiguous()`),
    2. Swapping execution order of two raising partial ops (`RuntimeError` vs `IndexError`),
    3. Inserting spurious layout-altering ops (e.g. `x.contiguous()`, `x.clone(contiguous)`). -/
def executedExprSeq (d : Dag) (vexprs : List (Nat × ValExpr)) (isLinPack : Bool) : List ValExpr :=
  dedupKeepFirst (d.nodes.filterMap (fun nd =>
    if nd.op == "input" || isAlgIdentityOp nd.op then none
    else if isLinPack && isSplitCloneContig d nd then none
    else if isLinPack && nd.op == "linear_packed" && onlySplitConsumers d nd.id then none
    else some (lookupVal vexprs nd.id)
  ))

/-- Strict executed expression sequence WITHOUT skipping `add_zero`/`mul_one`
    (blocks deleting a dead `torch.add(x, 0)` from ever reporting `exact`). -/
def strictExecutedExprSeq (d : Dag) (vexprs : List (Nat × ValExpr)) : List ValExpr :=
  dedupKeepFirst (d.nodes.filterMap (fun nd =>
    if nd.op == "input" then none else some (lookupVal vexprs nd.id)))

def isLinearPackExpr : ValExpr → Bool
  | .pure _ "linear" _ _ => true
  | _                    => false

def isSafeHoistActivation : ValExpr → Bool
  | .pure _ op _ _ =>
    op == "relu" || op == "silu" || op == "gelu" || op == "sigmoid" || op == "tanh" || op == "neg"
  | _ => false

def executedExprSetEquiv (orig opt : Dag) (vkOrig vkOpt : List (Nat × ValExpr)) (isLinPack : Bool) : Bool :=
  let sOrig := executedExprSeq orig vkOrig isLinPack
  let sOpt  := executedExprSeq opt vkOpt isLinPack
  if !isLinPack then
    sOrig == sOpt
  else
    -- Packing may hoist parallel `linear` calls across total elementwise activations
    -- (e.g. `w1, silu(w1), w2, silu(w2) -> w1, w2, silu(w1), silu(w2)`), while keeping:
    -- 1. ALL non-linear ops in strict order (`nlOrig == nlOpt`), AND
    -- 2. ALL non-activation ops (incl. `linear` vs potentially-raising `slice_strided`/`view`/etc.)
    --    in strict relative order (blocks hoisting `linear` across `x[99]` -> `IndexError` vs `RuntimeError`!).
    let nlOrig := sOrig.filter (fun e => !isLinearPackExpr e)
    let nlOpt  := sOpt.filter (fun e => !isLinearPackExpr e)
    let lOrig  := sOrig.filter isLinearPackExpr
    let lOpt   := sOpt.filter isLinearPackExpr
    let nonActOrig := sOrig.filter (fun e => !isSafeHoistActivation e)
    let nonActOpt  := sOpt.filter (fun e => !isSafeHoistActivation e)
    -- Only allow linear reordering among linears that actually come from a packed producer in opt,
    -- and never across non-activation partial ops!
    let packedLinearExprs := opt.nodes.filterMap (fun nd =>
      if nd.op == "split_slice" then some (lookupVal vkOpt nd.id) else none)
    let barrierOrig := nonActOrig.filter (fun e => !packedLinearExprs.contains e)
    let barrierOpt  := nonActOpt.filter (fun e => !packedLinearExprs.contains e)
    -- Relative order of every packed linear vs every non-activation barrier op must also match:
    -- for any non-linear non-activation op `b`, the set of packed linears BEFORE `b` must not grow/shrink!
    let prefixCheck :=
      let rec collectBefore (xs : List ValExpr) (seenLin : List ValExpr) : List (ValExpr × List ValExpr) :=
        match xs with
        | [] => []
        | e :: rest =>
          if isLinearPackExpr e then collectBefore rest (seenLin ++ [e])
          else if !isSafeHoistActivation e then (e, seenLin) :: collectBefore rest seenLin
          else collectBefore rest seenLin
      let pOrig := collectBefore sOrig []
      let pOpt  := collectBefore sOpt []
      pOrig.length == pOpt.length &&
      (pOrig.zip pOpt).all (fun ((b1, ls1), (b2, ls2)) =>
        b1 == b2 && ls1.all (fun x => ls2.contains x) && ls2.all (fun x => ls1.contains x))
    nlOrig == nlOpt && barrierOrig == barrierOpt && prefixCheck &&
      lOrig.all (fun e => lOpt.contains e) && lOpt.all (fun e => lOrig.contains e)

/-- Bidirectional output layout-class preservation: prevents BOTH contiguous->non-contiguous
    degradation AND non-contiguous->contiguous stride alteration (`relu(x) -> relu(x).contiguous()`). -/
def outputsLayoutEquiv (orig opt : Dag) (inputContig : List (Nat × Bool)) : Bool :=
  let cOrigLow := computeLayout orig inputContig false
  let cOrigUp  := computeLayout orig inputContig true
  let cOptLow  := computeLayout opt inputContig false
  let cOptUp   := computeLayout opt inputContig true
  (orig.outputs.zip opt.outputs).all (fun (o1, o2) =>
    lookupLayout cOrigLow o1 == lookupLayout cOptLow o2 &&
    lookupLayout cOrigUp  o1 == lookupLayout cOptUp  o2)

/-- Per-observer layout safety check (NEVER vacuous across unrelated observers!).
    - For `view`: if ANY matching `view` in `orig` could receive `.contig` (under `cOrigUp`),
      then the `opt` `view` MUST be guaranteed `.contig` (under `cOptLow`).
    - For `stride_read`: exposes exact strides (incl. singleton-dim `(3, 97, 1)`!), so in
      addition to `cOrigUp == .contig -> cOptLow == .contig` and bidirectional `(cLow, cUp)`
      match, `add_zero`/`mul_one` may NEVER be eliminated directly onto a `stride_read` arg!
    - For any other `observesLayout` op: both `cOrigUp == .contig -> cOptLow == .contig`
      and `(cLow, cUp)` match per matched observer. -/
def layoutObserversSafe (orig opt : Dag) (vkOrig vkOpt : List (Nat × ValExpr))
    (inputContig : List (Nat × Bool)) : Bool :=
  let cOrigLow := computeLayout orig inputContig false
  let cOrigUp  := computeLayout orig inputContig true
  let cOptLow  := computeLayout opt inputContig false
  let cOptUp   := computeLayout opt inputContig true
  let algOrig  := computeUpstreamAlgId orig
  let algOpt   := computeUpstreamAlgId opt
  opt.nodes.all (fun ndOpt =>
    if !(opAxiom ndOpt.op).observesLayout then true
    else
      let vOpt := lookupVal vkOpt ndOpt.id
      let matchingOrig := orig.nodes.filter (fun ndO =>
        ndO.op == ndOpt.op && ndO.tag == ndOpt.tag && lookupVal vkOrig ndO.id == vOpt)
      !matchingOrig.isEmpty &&
      matchingOrig.all (fun ndO =>
        ndO.args.length == ndOpt.args.length &&
        (ndO.args.zip ndOpt.args).all (fun (aO, aP) =>
          let oLow := lookupLayout cOrigLow aO
          let oUp  := lookupLayout cOrigUp  aO
          let pLow := lookupLayout cOptLow  aP
          let pUp  := lookupLayout cOptUp   aP
          let contigSafe := (oUp != .contig) || (pLow == .contig)
          if ndOpt.op == "view" then
            contigSafe
          else if ndOpt.op == "stride_read" then
            -- Block transitive upstream `add_zero`/`mul_one` elimination (e.g. `(x+0).transpose().stride()`)
            contigSafe && oLow == pLow && oUp == pUp &&
              lookupFlag algOrig aO == lookupFlag algOpt aP
          else
            -- Opaque ops may inspect `grad_fn` or stride directly on their argument: require exact
            -- matching producer op name whenever either side is an algebraic identity op!
            let oArgOp := match orig.findNode aO with | some n => n.op | none => ""
            let pArgOp := match opt.findNode aP with | some n => n.op | none => ""
            let algOk := (!isAlgIdentityOp oArgOp && !isAlgIdentityOp pArgOp) || (oArgOp == pArgOp)
            contigSafe && oLow == pLow && oUp == pUp && algOk))
  )

/-! ### Exact + Conditional Storage Provenance (Handles `get_attr`, `split_slice` Offsets, `contiguous`, `Dropout`, All Identity-Observer Args) -/

inductive StorageBase where
  | node      (id : Nat)
  | attrGroup (gid : Nat)
  deriving DecidableEq, Repr

inductive StorageProv where
  | exact (base : StorageBase) (offset : Nat) (splitKind : Nat := 0) (tensorObj : Nat := 0)
  | cond  (id : Nat) (deps : List StorageBase)
  deriving DecidableEq, Repr

def storageBases : StorageProv → List StorageBase
  | .exact b _ _ _ => [b]
  | .cond _ deps   => deps

/-- Parse `sg<gid>.<off>.` prefix on `opaque_get_attr` tags emitted by `fx_extractor.py`. -/
def parseAttrStoragePrefix (tag : String) : Option (Nat × Nat) :=
  match tag.splitOn "." with
  | sgTok :: offTok :: _ =>
    if sgTok.startsWith "sg" then
      match (sgTok.drop 2).toNat?, offTok.toNat? with
      | some g, some off => some (g, off)
      | _, _             => none
    else none
  | _ => none

def lookupStorage (env : List (Nat × StorageProv)) (nid : Nat) : StorageProv :=
  match env.find? (fun (k, _) => k == nid) with
  | some (_, sp) => sp
  | none         => .exact (.node nid) 0 0 nid

def computeStorageProv (d : Dag) (inputContig : List (Nat × Bool)) : List (Nat × StorageProv) :=
  let cLow := computeLayout d inputContig false
  d.nodes.foldl (fun env nd =>
    let sp : StorageProv :=
      if nd.op == "input" then
        .exact (.node nd.id) 0 0 nd.id
      else if nd.op == "opaque_get_attr" then
        match parseAttrStoragePrefix nd.tag with
        | some (g, off) => .exact (.attrGroup g) off 0 nd.id
        | none          => .cond nd.id []
      else if nd.op == "split_slice" then
        match nd.args, parseSplitSliceTag nd.tag with
        | [a], some (kind, s, _, _) =>
          let sk : Nat :=
            if kind == "sp_i" then 1
            else if kind == "sp_l" then 2
            else if kind == "sp" then 1
            else 3
          match lookupStorage env a with
          | .exact b off _ _ => .exact b (off + s) sk nd.id
          | .cond _ deps     => .cond nd.id deps
        | _, _ => .cond nd.id []
      else if nd.op == "contiguous" then
        match nd.args with
        | [a] =>
          if lookupLayout cLow a == .contig then lookupStorage env a
          else .cond nd.id (storageBases (lookupStorage env a))
        | _ => .cond nd.id []
      else if nd.op == "dropout" || !(opAxiom nd.op).pure then
        .cond nd.id (nd.args.flatMap (fun a => storageBases (lookupStorage env a)))
      else if (opAxiom nd.op).allocatesFresh then
        .exact (.node nd.id) 0 0 nd.id
      else
        -- View-creating ops (`view`, `transpose`, `slice_strided`) share `StorageBase`
        -- with arg 0 while allocating a DISTINCT `TensorImpl` metadata handle `tensorObj := nd.id`!
        -- Blocks View CSE across metadata-mutating ops (`a.transpose_(0, 1)` vs `b.clone()`).
        match nd.args.head? with
        | some a =>
          match lookupStorage env a with
          | .exact b off sk _ => .exact b off sk nd.id
          | .cond _ deps      => .cond nd.id deps
        | none   => .exact (.node nd.id) 0 0 nd.id
    env ++ [(nd.id, sp)]
  ) []

def sameStorageBase : StorageProv → StorageProv → Bool
  | .exact b1 _ _ _, .exact b2 _ _ _ => b1 == b2
  | .cond i1 _,      .cond i2 _      => i1 == i2
  | _,               _               => false

def sameStorageExact : StorageProv → StorageProv → Bool
  | .exact b1 o1 k1 obj1, .exact b2 o2 k2 obj2 => b1 == b2 && o1 == o2 && k1 == k2 && obj1 == obj2
  | .cond i1 _,           .cond i2 _           => i1 == i2
  | _,                    _                    => false

def handleOffsetKind : StorageProv → Bool × Nat × Nat
  | .exact _ off sk _ => (true, off, sk)
  | .cond _ _         => (false, 0, 0)

/-- Structural storage & TensorImpl provenance signature over ALL observable handles:
    `inputs ++ outputs ++ ALL operands of ALL identity observers ++ ALL operands of EVERY
    node executing AFTER any impure/mutating/opaque node (epoch > 0)`.
    Tracks both underlying storage sharing (`sameStorageBase`) AND `TensorImpl` object
    identity (`sameStorageExact`, blocking View CSE across `transpose_` metadata mutation). -/
def storageProvenanceSignature (d : Dag) (inputContig : List (Nat × Bool)) :
    List (Bool × Bool) × List (Bool × Nat × Nat) × List (List (List Bool)) :=
  let senv   := computeStorageProv d inputContig
  let epochs := computeNodeEpochs d
  let inH    := d.nodes.filterMap (fun nd => if nd.op == "input" then some (lookupStorage senv nd.id) else none)
  let outH   := d.outputs.map (lookupStorage senv)
  let obsH   := d.nodes.flatMap (fun nd =>
    if (opAxiom nd.op).observesIdentity then nd.args.map (lookupStorage senv)
    else [])
  let postWriteReadH := d.nodes.flatMap (fun nd =>
    if lookupEpoch epochs nd.id > 0 && nd.op != "input" && !(opAxiom nd.op).observesIdentity then
      nd.args.map (lookupStorage senv)
    else [])
  let allH := inH ++ outH ++ obsH ++ postWriteReadH
  let pairMat := allH.flatMap (fun h1 => allH.map (fun h2 => (sameStorageBase h1 h2, sameStorageExact h1 h2)))
  let kinds   := allH.map handleOffsetKind
  let condDeps := allH.map (fun h =>
    match h with
    | .exact _ _ _ _ => []
    | .cond _ deps   => deps.map (fun b => allH.map (fun h2 => storageBases h2 == [b])))
  (pairMat, kinds, condDeps)

/-! ## 3. Algorithm 1 Verifier — Full-DAG FX Rewrite (Identity Elim + CSE) -/

def checkFxDagRewrite (orig opt : Dag) (inputContig : List (Nat × Bool)) :
    Except String (String × List String) :=
  if !orig.wellFormed || !opt.wellFormed then
    .error "malformed_dag"
  else if !contigMapValid orig opt inputContig then
    .error "invalid_contig_map"
  else if orig.inputSignature != opt.inputSignature then
    .error "input_signature_mismatch"
  else if orig.outputs.length != opt.outputs.length then
    .error "output_arity_mismatch"
  else if orig.skeleton != opt.skeleton then
    .error "output_container_mismatch"
  else
    let vkOrig := computeValueExprs orig
    let vkOpt  := computeValueExprs opt
    if !allNodesErrorFree vkOrig || !allNodesErrorFree vkOpt then
      .error "invalid_node_schema"
    else if orig.outputs.map (lookupVal vkOrig) != opt.outputs.map (lookupVal vkOpt) then
      .error "output_value_mismatch"
    else if impureTrace orig vkOrig != impureTrace opt vkOpt then
      .error "effect_trace_mismatch"
    else if !executedExprSetEquiv orig opt vkOrig vkOpt false then
      .error "executed_expr_set_mismatch"
    else if !layoutObserversSafe orig opt vkOrig vkOpt inputContig || !outputsLayoutEquiv orig opt inputContig then
      .error "layout_contiguity_broken_at_consumer"
    else if storageProvenanceSignature orig inputContig != storageProvenanceSignature opt inputContig then
      .error "storage_identity_aliasing_changed"
    else
      let origObsCount := (orig.nodes.filter (fun nd => (opAxiom nd.op).observesIdentity)).length
      let optObsCount  := (opt.nodes.filter (fun nd => (opAxiom nd.op).observesIdentity)).length
      if origObsCount != optObsCount then
        .error "identity_observer_count_mismatch"
      else
        let stOrig := computeStrictValueExprs orig
        let stOpt  := computeStrictValueExprs opt
        let noAlgChange := orig.outputs.map (lookupVal stOrig) == opt.outputs.map (lookupVal stOpt) &&
          impureTrace orig stOrig == impureTrace opt stOpt &&
          strictExecutedExprSeq orig stOrig == strictExecutedExprSeq opt stOpt
        let sameNodeCount := orig.nodes.length == opt.nodes.length
        -- Honest contract hierarchy:
        --   `exact` : zero algebraic elimination AND zero CSE node merge (identical forward & backward graph)
        --   `forward_exact_eval` : pure CSE only (bitwise identical forward; reverse-mode AD may regroup grad sums)
        --   `algebraic_real_eval_dense_strided` : algebraic identities (`+0`, `*1`) under finite dense strided reals
        let contract :=
          if noAlgChange && sameNodeCount then "exact"
          else if noAlgChange then "forward_exact_eval"
          else "algebraic_real_eval_dense_strided"
        .ok (contract, (orig.nodes ++ opt.nodes).map (·.op) |>.eraseDups)

private theorem ite_err_ok {α : Type} {c : Bool} {e : String} {t : Except String α} {x : α}
    (h : (if c = true then Except.error e else t) = Except.ok x) : c = false ∧ t = Except.ok x := by
  cases c
  · exact ⟨rfl, by simpa using h⟩
  · simp at h

private theorem bool_not_eq_false {b : Bool} (h : (!b) = false) : b = true := by
  cases b <;> simp_all

private theorem bool_or_not_eq_false {a b : Bool} (h : (!a || !b) = false) : a = true ∧ b = true := by
  cases a <;> cases b <;> simp_all

private theorem bne_eq_false_eq {α : Type} [BEq α] [LawfulBEq α] {a b : α}
    (h : (a != b) = false) : a = b := by
  simpa [bne_iff_ne, Decidable.not_not] using h

/-- Soundness theorem for `checkFxDagRewrite`: whenever the Lean DAG checker accepts
    `opt` for `orig`, ALL 13 structural invariants hold simultaneously on the full DAGs. -/
theorem checkFxDagRewrite_sound (orig opt : Dag) (inputContig : List (Nat × Bool))
    (contract : String) (axioms : List String)
    (h : checkFxDagRewrite orig opt inputContig = .ok (contract, axioms)) :
    orig.wellFormed = true ∧
    opt.wellFormed = true ∧
    contigMapValid orig opt inputContig = true ∧
    orig.inputSignature = opt.inputSignature ∧
    orig.skeleton = opt.skeleton ∧
    allNodesErrorFree (computeValueExprs orig) = true ∧
    allNodesErrorFree (computeValueExprs opt) = true ∧
    orig.outputs.map (lookupVal (computeValueExprs orig)) =
      opt.outputs.map (lookupVal (computeValueExprs opt)) ∧
    impureTrace orig (computeValueExprs orig) =
      impureTrace opt (computeValueExprs opt) ∧
    executedExprSetEquiv orig opt (computeValueExprs orig) (computeValueExprs opt) false = true ∧
    layoutObserversSafe orig opt (computeValueExprs orig) (computeValueExprs opt) inputContig = true ∧
    outputsLayoutEquiv orig opt inputContig = true ∧
    storageProvenanceSignature orig inputContig = storageProvenanceSignature opt inputContig := by
  unfold checkFxDagRewrite at h
  rcases ite_err_ok h with ⟨hwf, h⟩
  rcases ite_err_ok h with ⟨hcm, h⟩
  rcases ite_err_ok h with ⟨hin, h⟩
  rcases ite_err_ok h with ⟨_, h⟩
  rcases ite_err_ok h with ⟨hsk, h⟩
  dsimp only at h
  rcases ite_err_ok h with ⟨herr, h⟩
  rcases ite_err_ok h with ⟨hval, h⟩
  rcases ite_err_ok h with ⟨heff, h⟩
  rcases ite_err_ok h with ⟨hexec, h⟩
  rcases ite_err_ok h with ⟨hlay, h⟩
  rcases ite_err_ok h with ⟨hstor, _⟩
  have hwf' := bool_or_not_eq_false hwf
  have herr' := bool_or_not_eq_false herr
  have hlay' := bool_or_not_eq_false hlay
  exact ⟨hwf'.1, hwf'.2, bool_not_eq_false hcm, bne_eq_false_eq hin, bne_eq_false_eq hsk,
    herr'.1, herr'.2, bne_eq_false_eq hval, bne_eq_false_eq heff, bool_not_eq_false hexec,
    hlay'.1, hlay'.2, bne_eq_false_eq hstor⟩

/-! ## 4. Algorithm 2 Verifier — Full-DAG Parallel Linear Packing (`W1@x, W2@x`) -/

def checkLinearPackDag (orig opt : Dag) (inputContig : List (Nat × Bool)) :
    Except String (String × List String) :=
  if !orig.wellFormed || !opt.wellFormed then
    .error "malformed_dag"
  else if !contigMapValid orig opt inputContig then
    .error "invalid_contig_map"
  else if orig.inputSignature != opt.inputSignature then
    .error "input_signature_mismatch"
  else if orig.outputs.length != opt.outputs.length then
    .error "output_arity_mismatch"
  else if orig.skeleton != opt.skeleton then
    .error "output_container_mismatch"
  else
    let vkOrig := unpackLinearValueExprs orig
    let vkOpt  := unpackLinearValueExprs opt
    if !allNodesErrorFree vkOrig || !allNodesErrorFree vkOpt then
      .error "invalid_packed_node_schema"
    else if orig.outputs.map (lookupVal vkOrig) != opt.outputs.map (lookupVal vkOpt) then
      .error "packed_value_mismatch"
    else if impureTrace orig vkOrig != impureTrace opt vkOpt then
      .error "effect_trace_mismatch"
    else if !executedExprSetEquiv orig opt vkOrig vkOpt true then
      .error "executed_expr_set_mismatch"
    else if !layoutObserversSafe orig opt vkOrig vkOpt inputContig || !outputsLayoutEquiv orig opt inputContig then
      .error "packed_split_breaks_stride_or_view_without_contiguous"
    else if storageProvenanceSignature orig inputContig != storageProvenanceSignature opt inputContig then
      .error "packed_split_aliases_storage_for_identity_observer"
    else
      let origObsCount := (orig.nodes.filter (fun nd => (opAxiom nd.op).observesIdentity)).length
      let optObsCount  := (opt.nodes.filter (fun nd => (opAxiom nd.op).observesIdentity)).length
      if origObsCount != optObsCount then
        .error "identity_observer_count_mismatch"
      else
        .ok ("algebraic_real_eval_dense_strided", (orig.nodes ++ opt.nodes).map (·.op) |>.eraseDups)

theorem checkLinearPackDag_sound (orig opt : Dag) (inputContig : List (Nat × Bool))
    (contract : String) (axioms : List String)
    (h : checkLinearPackDag orig opt inputContig = .ok (contract, axioms)) :
    orig.wellFormed = true ∧
    opt.wellFormed = true ∧
    contigMapValid orig opt inputContig = true ∧
    orig.inputSignature = opt.inputSignature ∧
    orig.skeleton = opt.skeleton ∧
    allNodesErrorFree (unpackLinearValueExprs orig) = true ∧
    allNodesErrorFree (unpackLinearValueExprs opt) = true ∧
    orig.outputs.map (lookupVal (unpackLinearValueExprs orig)) =
      opt.outputs.map (lookupVal (unpackLinearValueExprs opt)) ∧
    impureTrace orig (unpackLinearValueExprs orig) =
      impureTrace opt (unpackLinearValueExprs opt) ∧
    executedExprSetEquiv orig opt (unpackLinearValueExprs orig) (unpackLinearValueExprs opt) true = true ∧
    layoutObserversSafe orig opt (unpackLinearValueExprs orig) (unpackLinearValueExprs opt) inputContig = true ∧
    outputsLayoutEquiv orig opt inputContig = true ∧
    storageProvenanceSignature orig inputContig = storageProvenanceSignature opt inputContig := by
  unfold checkLinearPackDag at h
  rcases ite_err_ok h with ⟨hwf, h⟩
  rcases ite_err_ok h with ⟨hcm, h⟩
  rcases ite_err_ok h with ⟨hin, h⟩
  rcases ite_err_ok h with ⟨_, h⟩
  rcases ite_err_ok h with ⟨hsk, h⟩
  dsimp only at h
  rcases ite_err_ok h with ⟨herr, h⟩
  rcases ite_err_ok h with ⟨hval, h⟩
  rcases ite_err_ok h with ⟨heff, h⟩
  rcases ite_err_ok h with ⟨hexec, h⟩
  rcases ite_err_ok h with ⟨hlay, h⟩
  rcases ite_err_ok h with ⟨hstor, _⟩
  have hwf' := bool_or_not_eq_false hwf
  have herr' := bool_or_not_eq_false herr
  have hlay' := bool_or_not_eq_false hlay
  exact ⟨hwf'.1, hwf'.2, bool_not_eq_false hcm, bne_eq_false_eq hin, bne_eq_false_eq hsk,
    herr'.1, herr'.2, bne_eq_false_eq hval, bne_eq_false_eq heff, bool_not_eq_false hexec,
    hlay'.1, hlay'.2, bne_eq_false_eq hstor⟩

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

private def splitStrict (sep : String) (s : String) : Option (List String) :=
  if s.isEmpty then some []
  else
    let parts := s.splitOn sep
    if parts.any (fun x => x.isEmpty) then none else some parts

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
  let toks ← splitStrict "," s
  let st ← toks.foldlM parseRpnStep []
  match st with
  | [t] => some t
  | _   => none

private def parseNatList (sep : String) (s : String) : Option (List Nat) := do
  let parts ← splitStrict sep s
  parts.mapM String.toNat?

private def parseNode (tok : String) : Option Node :=
  match tok.splitOn ":" with
  | [idStr, op, tag, argsStr] => do
    let nid ← idStr.toNat?
    if op.isEmpty then none
    let args ← parseNatList "," argsStr
    pure { id := nid, op := op, tag := tag, args := args }
  | _ => none

/-- Parse `<ids>` or `<ids>@<skeleton>` into `(outputs, skeleton)`. -/
private def parseOutputsAndSkeleton (outsStr : String) : Option (List Nat × String) :=
  match outsStr.splitOn "@" with
  | [idsStr] => do
    let outs ← parseNatList "," idsStr
    pure (outs, "")
  | [idsStr, skel] => do
    if skel.isEmpty then none
    let outs ← parseNatList "," idsStr
    pure (outs, skel)
  | _ => none

private def parseDag (nodesStr outsStr : String) : Option Dag := do
  let nodeToks ← splitStrict ";" nodesStr
  let nodes ← nodeToks.mapM parseNode
  let (outs, skel) ← parseOutputsAndSkeleton outsStr
  pure { nodes := nodes, outputs := outs, skeleton := skel }

private def parseContigMap (s : String) : Option (List (Nat × Bool)) := do
  let toks ← splitStrict "," s
  toks.mapM (fun tok =>
    match tok.splitOn "=" with
    | [idStr, "1"] => do let nid ← idStr.toNat?; pure (nid, true)
    | [idStr, "0"] => do let nid ← idStr.toNat?; pure (nid, false)
    | _ => none)

private def parseSpans (s : String) : Option (List (Nat × Nat)) := do
  let toks ← splitStrict "," s
  toks.mapM (fun tok =>
    match tok.splitOn "-" with
    | [a, b] => do
      let sa ← a.toNat?
      let eb ← b.toNat?
      pure (sa, eb)
    | _ => none)

private def fmtDag (kind : String) : Except String (String × List String) → String
  | .ok (contract, axioms) => s!"VERIFIED|{kind}|contract={contract}|axioms={String.intercalate "," axioms}"
  | .error msg => s!"REJECTED|{kind}|{msg}"

private def fmt (kind contract : String) : Except String (List String) → String
  | .ok axioms => s!"VERIFIED|{kind}|contract={contract}|axioms={String.intercalate "," axioms}"
  | .error msg => s!"REJECTED|{kind}|{msg}"

/-- Request format:
    - `fx_dag|<orig_nodes>|<orig_outs[@skel]>|<opt_nodes>|<opt_outs[@skel]>|<in_contig>`
    - `linpack_dag|<orig_nodes>|<orig_outs[@skel]>|<opt_nodes>|<opt_outs[@skel]>|<in_contig>`
    - `epilogue|<splitK>|<cta_csv>|<host_csv>|<orig_csv>|<c_fp32>`
    - `replay|<slots_csv>|<spans_csv>|<guards_csv>`
    - `matrix_chain|<dims_csv>|<orig_rpn>|<opt_rpn>`
    - `revolve_window|<horizon>|<budget>|<ckpts_csv>|<step_op>|<guards_csv>` -/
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
    | some orig, some opt, some cmap => fmtDag "fx_dag" (checkFxDagRewrite orig opt cmap)
    | _, _, _ => "REJECTED|fx_dag|parse_error"
  | ["linpack_dag", on, oo, pn, po, ic] =>
    match parseDag on oo, parseDag pn po, parseContigMap ic with
    | some orig, some opt, some cmap => fmtDag "linpack_dag" (checkLinearPackDag orig opt cmap)
    | _, _, _ => "REJECTED|linpack_dag|parse_error"
  | ["epilogue", skStr, ctaStr, hostStr, origStr, fp32Str] =>
    match skStr.toNat?, splitStrict "," ctaStr, splitStrict "," hostStr, splitStrict "," origStr with
    | some sk, some cta, some host, some orig =>
      if fp32Str != "0" && fp32Str != "1" then "REJECTED|epilogue|bad_fp32_flag"
      else fmt "epilogue" "tile_hom_epilogue" <| checkEpilogueFusion sk cta host orig (fp32Str == "1")
    | _, _, _, _ => "REJECTED|epilogue|parse_error"
  | ["replay", slotsStr, spansStr, guardStr] =>
    match splitStrict "," slotsStr, parseSpans spansStr, splitStrict "," guardStr with
    | some slots, some spans, some guards =>
      fmt "replay" "guarded_exact_replay" <| checkGuardedReplay slots spans guards
    | _, _, _ => "REJECTED|replay|parse_error"
  | ["matrix_chain", dimsStr, origRpn, optRpn] =>
    match parseNatList "," dimsStr, parseChainRpn origRpn, parseChainRpn optRpn with
    | some dims, some origT, some optT =>
      match checkMatrixChainReassoc dims origT optT with
      | .ok (fOrig, fOpt) => s!"VERIFIED|matrix_chain|contract=algebraic_real_assoc_dense_strided|flops={fOrig}->{fOpt}"
      | .error msg        => s!"REJECTED|matrix_chain|{msg}"
    | _, _, _ => "REJECTED|matrix_chain|parse_error"
  | ["revolve_window", hStr, bStr, ckptsStr, stepOp, guardStr] =>
    match hStr.toNat?, bStr.toNat?, parseNatList "," ckptsStr, splitStrict "," guardStr with
    | some h, some b, some ckpts, some guards =>
      fmt "revolve_window" "guarded_exact_replay" <| checkRevolveSchedule h b ckpts stepOp guards
    | _, _, _, _ => "REJECTED|revolve_window|parse_error"
  | ["protocol", reason] => s!"REJECTED|protocol|{reason}"
  | _ => "REJECTED|protocol|malformed_request"

end Proofline.DagTCB
