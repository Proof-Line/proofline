# Algorithm discovery: configuration and native search

The [discovery package](../proofline/discovery) maps named workloads and live
PyTorch graphs to a shared set of cost and stability policies. The numerical
engine consumes dimensions, hardware rates and compiled arithmetic. Neither GPU
names nor a list of supported networks appears in the contraction kernel.
Related systems: [precision planning](precision.md), [indexed reductions and
checkpoint selection](monoids.md), [finite rollback protocols](protocols.md),
[configuration precedence](configuration.md).

## Native transformation boundary (2026-12-22)

The [equality search](../cpp/include/proofline/transformation/equality.hpp)
accepts a source-ordered tensor expression, a snapshot of compiled cost and
amplification formulas, a target and a numerical budget. Labels and optional
Python witnesses stay with the host. A native request owns the private
[equivalence classes](../cpp/src/transformation/equivalence.cpp), rewrite
budget, merges, and extraction. In each round it collects equations before
restoring congruence, following the [rebuilding principle](https://arxiv.org/abs/2004.03082).
A selected DAG has fresh, topological value IDs. The extraction freezes
the chosen node for each dependency so shared terms are charged once and
the host evaluates the same DAG that was priced. `baseline_dag` freezes
the reachable input **after** interning identical terms but before any
rewrite. In `X @ W + X @ W` both edges already read one matrix product;
the baseline is not a literal count of eager Python calls. `selected_dag`
freezes the result. Term IDs are local to each DAG. Use their operand
links, symbols, shapes, attributes and algorithm tags rather than parsing
a formatted expression.

One [DAG cost model](../cpp/src/transformation/equality_pricing.cpp)
prices the original, local and joint assignments in dependency order.
Both assessments report the selected launch mode and overhead. The
model forms a roofline from **aggregate** work and traffic, splits it
evenly into `kernels` bodies (subject to the minimum body time), and prices
the uniform chain. It does not predict individual kernel durations.
No launch mode or duration is assigned to a view-only DAG.

Read `baseline.steps[i]` alongside `baseline_dag.terms[i]`, and
`discovered.steps[i]` alongside `selected_dag.terms[i]`. Each step gives
the element width, work, traffic and modeled kernel count. An `input`,
`view` or offline `precompute` costs no per-call kernel. A `compute`
step uses the operator's configured formula. An `inline` product has
no separate write; the consuming `epilogue` includes the full product
cost. The width on a view or inline step is not an allocation size.

By default, the `bias_add` recipe charges one pass over the matrix plus the
actual bias elements, including distinct prepared rows in batched affine
absorption. With frozen weights it can put one constant bias in the
epilogue of a direct, single-kernel matrix product **only if that product
has no other use in the priced DAG**. The addition still costs work and a
bias read. Sharing the biased result is fine; sharing the unmodified
product forces a separate pass. A sum of frozen parameters can itself be
prepared offline.

For example, with 64×64 matrices, 4-bit W and b, and 16-bit activations,
`X + b` costs one modeled kernel and 16,416 bytes. `X @ W + b` costs
one kernel and 18,464 bytes. `(X @ W + b) + X @ W` needs the original
product too: three kernels and 59,424 bytes. These assumptions concern the
selected region only, not other program outputs or a measured backend.

The [extractor](../cpp/src/transformation/equality.cpp) compares stable
choices by the wall time returned by the [kernel launch
planner](../cpp/include/proofline/kernels/dispatch.hpp), then by work only
on an exact time tie. It first computes local DAGs per
class. Then it searches **joint** assignments from the root, favoring choices
that expose shared work. Each reachable class chooses exactly one node;
cycles and unstable nodes are excluded. The worst reachable per-operation
estimate is reported, not a cumulative forward-error guarantee. The
incumbent survives an interrupted search; a stable original also guards
against a cost regression. If no stable result is found, the input and its
failing verdict remain visible. The legacy editable Python `TensorEGraph`
is not used for extraction.

For example (H100 BF16 **model**, not hardware timing):

```python
from proofline import discover_egraph_from_expr

r = discover_egraph_from_expr(
    "A @ (B @ C) + Softmax(A @ (B @ D))",
    {s: {"shape": [512 if s == "A" else 384, 384], "const": False} for s in "ABCD"},
    "h100", dtype="bf16",
)
print(f"{r['baseline']['wall_us']:.3f} → {r['discovered']['wall_us']:.3f} µs")  # 8.011 → 6.755 µs
print(r["egraph_stats"]["joint_search"])
```

Each branch prefers right association alone, but sharing `A @ B` eliminates
one kernel. Here the native search prices nine complete assignments.
The [test oracle](../cpp/tests/transformation/joint_cases.hpp) independently
builds the full small product and reprices reconstructed input programs.

Use `extraction_witness` for the selected expression. Its reference and
selected revisions name the priced DAGs and the constant-folding mode.
It samples the two expressions with identical synthetic inputs in Python
binary64 at **reduced** dimensions, not the requested tensor sizes or
arithmetic precision. Only supported operators are interpreted. An absent
interpreter (e.g. an opaque convolution), cost-only custom operator or
skipped check leaves `verified` null. This is not a polynomial identity
proof or a check of a generated kernel.

For compatibility, `numerical_equivalence_witness` can be a separate
`preset_example`. For instance the fixed 3×3 Winograd example still runs
when the requested kernel size is 7 and the search considers FFT. Its
success says nothing about the FFT path. For a literal tensor expression
the legacy field reports the extraction sample itself.

### Save or recompute a shared product

The default schedule computes each selected product once. To search
physical alternatives **within** the algebraic search, set a positive
`catalogs.algebra.egraph.max_schedule_trials` (default 0):

```python
import proofline as pl

tensors = {
    "X": {"shape": [512, 4]},
    "W": {"shape": [4, 512], "const": True},
    "b": {"shape": [512], "const": True},
    "c": {"shape": [512], "const": True},
}
with pl.use_config({"catalogs": {"algebra": {"egraph": {"max_schedule_trials": 3}}}}):
    result = pl.discover_egraph_from_expr(
        "((W.T @ X.T).T + b) + ((W.T @ X.T).T + c)", tensors, "h100", dtype="bf16",
    )
print(result["egraph_stats"]["schedule_search"])
```

Changing the product orientation alone doesn't remove either bias pass.
But it exposes two direct epilogues on `X @ W`. The H100 model prefers
computing that product twice: **2,883,584 → 4,980,736 FLOP** in exchange
for **4,204,544 → 2,639,872 bytes** and four kernels becoming three.
For 4096×4096 square products it prefers storing the shared result.
These are estimates, not GPU observations.

An `epilogue_available` step can be a standalone add or a fused product
and bias. Every fused use pays for its own product, including its input
reads. If even one use needs the raw product, that original materialization
also stays. This is not arbitrary recomputation of entire subgraphs.
For the same DAG, different `steps` can win without changing the tensor
identity sample. The sample does **not** check a physical schedule.

### Search coverage

`egraph_stats` distinguishes three budgets:

- `max_iterations` and the applicable node limit bound generation.
  `node_limit_hit` means a new term was refused, not just that capacity
  was reached. `saturation_fixed_point` means a round observed no change
  without a refused insertion. This only concerns the configured rules.
- Under `[catalogs.algebra.egraph]`, `max_joint_trials = 512`,
  `max_joint_visits = 32768`, and `joint_timeout_ms = 50` bound refinement
  after local extraction. Zero trials disables it; visits and timeout must
  be positive. A trial can fail or be interrupted before scoring. Visits
  count DFS steps, including returning to a parent. Ordering and bookkeeping
  cost extra; the elapsed-time check is cooperative, not an end-to-end
  deadline. A timeout can depend on host load.
- `selection_source` identifies the retained input, local DAG, or joint
  improvement. `joint_search.complete` is true for `unique` (no alternative)
  or `exhausted` only. It describes coverage of stable acyclic assignments
  **in this generated graph**, even if generation stopped early or none
  passed the stability policy. It does not prove a global optimum over all
  expressions, numerical equivalence, or performance on a device.
  `disabled`, `trial_limit`, `visit_limit`, and `deadline` give no such
  coverage claim. Rejection diagnostics are representative, not a census.
- `max_schedule_trials` counts **extra model evaluations** across the
  local incumbent and subsequent distinct assignments, not calls on
  hardware. For each DAG the default competes without spending this
  budget. The search tries all eligible edges fused first, then the
  remaining masks, skipping the default. It shares the joint deadline.
  `schedule_search.complete` requires both full assignment coverage and
  exhaustion of these masks. A disabled search, `trial_limit`, `deadline`,
  or `assignment_incomplete` leaves a fully priced incumbent, not a claim
  of optimality. This coverage is independent of saturation.

The [scan application](../cpp/include/proofline/transformation/scans.hpp)
prices serial launch regimes, a Blelloch scan and chunked implementations in
one request. A serial winner names its actual launch regime, which need not
be persistent. Unsupported graph replay is not a speedup baseline. Parallel
recipes model their own synchronization, not a serial launch regime.
Only exact price ties preserve configured chunk order. An input shorter
than the smallest chunk still gets a single padded block. Scratch must
fit both the SM and one CTA: for example, 227 KiB plus one byte fits the
H100 SM but not a single block. Infeasible options remain diagnostic;
when no chunk fits, the optimal chunk and scaffold are absent.
Checkpoint selection uses the same native boundary;
[the host](../proofline/discovery/monoid_synth.py) maps result indices back
to user-defined boundary names.

## Transposed, scaled projections (2026-12-23)

The expression language's `.T` exchanges the last two axes, including for
batched matrices. Under `transpose_matmul`, two such transposes cancel by
uniting existing classes. This takes no new search slot. A transpose created
while expanding a product also reuses the inverse directly. That detail lets
the [common-factor rule](../cpp/src/transformation/equivalence.cpp) recognize
the same activation on both sides of an addition. As in
[XLA's permutation simplifier](https://github.com/openxla/xla/blob/main/xla/hlo/transforms/simplifiers/algebraic_simplifier.cc),
the identity comes from composing axis maps, not from equal tensor shapes.
Reassociation also carries the batch prefix of either operand through a
shared rank-two weight. With live weights and `X[3,2,1,784]`, this lets
`X @ (B @ A).T` use the 8-wide intermediate, computing 99,840 instead of
5,619,712 FLOPs for `B[256,8]` and `A[8,784]`.

Under `absorb_scale`, the native planner lifts scalar factors once over the
input DAG's products and eligible transposes. Each maximal region can offer
its scale at the output, or push it onto either operand during saturation.
This keeps a scale on a precomputed weight when it is already free and avoids
repeatedly permuting the same factors on every generated product. The
original spelling remains the baseline. Runtime factors still incur cost.

For the [frozen MNIST adapter](../benchmarks/community/lora.py), omitting
the common output bias, these inputs select the same single runtime product:

```text
X @ W.T + s * ((B @ A) @ X.T).T
X @ W.T + X.T.T @ (s * (B @ A).T)
X @ W.T + X @ (s * (B @ A).T)
    → X @ (W.T + s * (B @ A).T)     # right operand folded in evaluation
```

In the development tree based on `27d329c` (GCC 13.3, CPython 3.13,
FP32, H100 analytical profile), the selected plan for the original B128
first layer dropped from 102,793,216 to 51,380,224 runtime FLOPs. These
are analytical counts, not measured device time. Replaying all three
selected constant DAGs on the benchmark's seed-42 checkpoint with PyTorch
2.11 on CPU, restoring the original biases and ReLUs, matched all 10,000
class predictions at both B1 and B128. Maximum absolute differences were
9.54e-6 and 1.53e-5. The [native study tests](../tests/discovery/test_native_studies.py)
exercise the three layer widths, distinct input symbols and policy switches.

## Describe a new operation in a project

Save this as `projection.toml`, then run
`proofline --config projection.toml discover egraph projection --gpu h100 --json`.

```toml
[defaults.discover]
batch_tokens = 8
hidden = 16
rank = 4

[catalogs.egraphs.projection]
expr = "Integrate(X) @ W"
let.inner = "hidden_dim // 2"
tensors.X.shape = ["batch_tokens", "inner"]
tensors.W.shape = ["inner", "rank"]
tensors.W.const = true

[catalogs.egraph_costs.Integrate]
elementwise = true
work = "3 * out"
traffic = "2 * item * out"
kernels = 2
algorithm = "generic"
```

In the default BF16 model this describes a shape-preserving operation on
8 × 8 elements followed by an 8 × 8 by 8 × 4 product. The report charges
704 FLOP (192 + 512), 512 bytes (256 + 256) and three kernels. The declared
cost alone supplies no numerical implementation of `Integrate`; the numerical
witness is marked unavailable. An actual implementation can be checked using
the FX/CPU path. Changes take effect independently in each `use_config(...)`
scope. Reading `proofline.EGRAPH_PRESETS` returns the names in that scope.

- [Tensor expressions](../proofline/config/data/egraphs.json) and
  `discover_egraph_from_expr` share a lowering path. Dimensions may use
  `batch_tokens`, `seq_len`, `hidden_dim`, `latent_dim`, `rank`, `kernel_size`,
  `mean_to_std_ratio` and earlier `let` definitions. The dimensions are
  bound when a workload runs. Tensors marked constant can be folded at eval
  time. Supported operations include matrix multiplication, addition,
  scalar multiplication, transpose, normalization, Kronecker products, and
  configured unary elementwise costs.
- [Node models](../proofline/config/data/egraph_costs.json) express work in FLOP,
  traffic in bytes and dispatch count in whole kernels. `out` counts output
  elements, `width` is the final dimension, and `item` is bytes per element.
  Established operators expose additional shape inputs (see
  [the decoder](../proofline/discovery/policies.py)). Numeric expressions run
  on the shared [native arithmetic tape](expressions.md). Catalog inheritance
  allows a recipe to reuse another recipe's formulas.
- [Amplification models](../proofline/config/data/amplification.json) use
  matrix size `n`, condition estimate `kappa`, mean-to-standard-deviation
  `ratio`, `max_finite` and `leaf_size`. They combine an amplification factor
  with the operand or accumulator epsilon from [binary formats](../proofline/config/data/fp_formats.json).
  They are estimated numerical budgets, distinct from the shape and algebra
  checks on rewrite eligibility.
- [Discovery policy](../proofline/config/data/algebra.json) controls the
  rewrite set, search budget, scan candidates, and FX pass sequence. For
  example `[catalogs.algebra.fx]` with `passes = ["linear_chain"]` and
  `chain_canonical = false` restricts the live model experiment to linear
  collapse. Empty passes are valid, and repeated passes operate on the
  current graph. The original model is retained when the candidate fails
  parity or exceeds the configured promotion ratio. Partial traces are
  rejected before comparing costs. [Scan recipes](../proofline/config/data/recurrence_costs.json)
  give the work, traffic, scratch bytes and additional microseconds of each
  recurrence scheme. The configured chunk sweep uses the native scan planner
  with the same Roofline and launch models as the other plans.

## Calling discovery from Python

The public functions resolve omitted arguments against the active snapshot at
call time. This lets two requests choose different target workloads in the same
interpreter. For example:

```python
from typing import Any
from proofline import discover_egraph_rewrites, solve_einsum_and_hbl_io
from proofline.config import use_config

with use_config({"defaults": {
    "discover": {"atomic_dims": "k", "rank": 16},
    "discovery_api": {"preset": "lora_linear", "verify_numeric": False},
}}):
    report: dict[str, Any] = discover_egraph_rewrites()
    sizes: dict[str, int] = {"i": 128, "k": 256, "j": 64}
    coupled: dict[str, Any] = solve_einsum_and_hbl_io("ik,kj->ij", sizes)
    free: dict[str, Any] = solve_einsum_and_hbl_io("ik,kj->ij", sizes, atomic_dims=())
```

The configured comma-separated axes bind the first contraction. The explicit
empty sequence releases all axes on the second. The same precedence applies
to explicit `False` for `verify_numeric`, `verify_z3`, `eval_mode`,
`fp32_accum` and `emit_scaffold`. [API defaults](../proofline/config/data/defaults/discovery.json)
also select the template and recurrence kind. The standalone stability check
uses `stability_matrix_size`, `stability_ratio` and
`defaults.pareto.condition_number`; a variance workload instead supplies
its own `defaults.discover.mean_to_std`. Template saturation and direct
`TensorEGraph` construction share `catalogs.algebra.egraph.max_nodes`.
Free-form expressions have a separate `max_expression_nodes` budget.

## Contraction search and exact projection prices

For `proofline discover einsum 'ijk,jr,kr->ir' --dims i=256,j=256,k=256,r=64`,
the [Python front end](../proofline/discovery/contractions.py) parses the index
language, resolves the target and renders exact rational prices. The
[native projection study](../cpp/include/proofline/transformation/projection_study.hpp)
assembles one shared set of axis projections and atomic widths, verifies the
asymptotic and capped LP certificates, prices memory levels, balances tiles
and optionally plans all three contraction paths. The optional Z3 check
remains independent. The
[C++ search](../cpp/src/transformation/discovery.cpp) represents the live axes of a subset
by the intersection of its own indices with the union of the complement and
the requested output. Their volume is independent of the order of earlier
contractions. One pass over binary splits therefore suffices for two separate
objectives: minimizing arithmetic and minimizing modeled latency. It charges
unary reductions of private or repeated indices before the subset search.
The latency search breaks exact time ties by modeled traffic, then FLOP,
then traversal order. In the subset search these are whole-tree totals;
in greedy search they describe only the next pair. For `ij,jk,kl->il` at
9×11×13×5 in FP32, two eager launches can dominate both plans. The
tie break avoids materializing the 25,740-byte outer product `ijkl` when
`jl` needs only 220 bytes. This does not establish a runtime speedup.
The left fold remains a separate baseline.

The model takes the maximum of compute, transfer and dispatch time **at
each step**, then adds those charges. At fixed rates it accumulates the
work from compute-bound steps, the bytes from bandwidth-bound steps and
the launches from dispatch-bound steps before converting each subtotal
to microseconds. Two bandwidth-bound steps moving 434 + 312 bytes thus
cost the same as 684 + 62 bytes. Rounding each quotient before addition
can spuriously reverse a tie. These are floating-point estimates, not
exact arithmetic or measurements.

The step field `modeled_launches` describes target demand. For instance,
a greedy plan can finish with a permutation view: the target model charges
zero launches for it. The generated Torch runner still calls `einsum` to
form that view, so the local CPU model charges another eager dispatch.
Neither count measures device kernels executed inside a library.

For memory, `peak_intermediate_bytes` retains its original meaning: the
largest single factor, rounded to bytes. `peak_live_intermediate_bytes`
counts **simultaneous** logical temporaries in the emitted order. Each
step materializes its `temporary_bytes` before dropping consumed inputs.
`peak_live_step` is the first zero-based peak, or null if no temporary is
needed. A final permutation shares the result, so neither counts as a
temporary. For a left fold of `ab,bc,cd,de,ef,fg->ag` with extents
2, 3, 5, 7, 11, 13, 17 in FP32, the largest factor is 104 bytes, but
producing it still requires the previous 88-byte factor: the peak is
192 bytes. The generated runner drops spent factors at their last use.
This is a materialization model, **not** allocator usage or a bound on
library workspace. Views, autograd, and library-internal buffers can all
change physical memory use.

The default exhaustive cutoff is ten inputs; change
`catalogs.algebra.hbl.exact_operand_limit` to trade exponential search time
for plan quality. Exhaustive search includes outer products and uses
O(3^n) split visits and O(2^n) subset states. Above the cutoff the solver
uses greedy pairwise decisions. This distinction matters for large sparse
networks, where [opt_einsum](https://optimized-einsum.readthedocs.io/en/stable/dp_path.html)
also exposes search-policy choices and
[alternative greedy objectives](https://arxiv.org/abs/2405.09644) can
change the selected contraction order.

The native `discovery::binary_frontier` adds an opt-in search over binary
trees and depth-first execution orders. Instead of keeping one cheapest
tree per subset, it keeps each improvement in (time, traffic, FLOP) as
the allowable live peak grows. For a join with the left branch first,
the peak is the largest of:

- the left peak;
- the left result plus the right peak;
- both results plus the new temporary.

The reverse schedule exchanges the branches **without** exchanging the
operands at the join. The two child frontiers are swept at their storage
breakpoints, using the same engine as ordered matrix chains. Here each
step consumes two factors; any private or repeated indices on a leaf are
handled at its first join, not by separate unary steps. The frontier
includes outer products, but not interleaved subtrees, fusion, recomputation
or arbitrary layouts. The operand cutoff matters: each subset can now have
multiple states. Each returned order is replayed as a prescribed path.

Request `search_frontier=True` in Python or `"search_frontier": true`
in the MCP `einsum` action. Both literal equations and linked programs
use the same solver. For example:

```bash
proofline discover einsum 'ab,bc,cd,de,ef->af' --dims a=3,b=9,c=7,d=11,e=4,f=3 --dtype fp32 --gpu h100 --frontier --json
```

Read `binary_frontier.paths` in increasing peak order. Here 196, 216
and 244 bytes buy 1,488, 1,456 and 1,416 bytes of modeled traffic,
respectively, at the same launch floor. The score compares time before
rounding for display. Each path carries its own algebraic certificate.
`complete` covers only this binary search space. A unary input
(`not_binary`) or exceeded cutoff (`operand_limit`) leaves this list empty
without removing the usual plans. `--out` still emits the baseline and
hardware-optimal runners, not every frontier point.

The [projection LP](../cpp/include/proofline/projection_lp.hpp) maximizes
the sum of tile exponents subject to tensor projection capacities. It uses
a fraction-free dictionary of nonbasic columns, with one common denominator.
Pivots exchange original variable IDs so Bland's tie rule remains independent
of dictionary layout. Checked word arithmetic releases the GIL; if a product
needs more headroom the *same C++ template* is instantiated with an
arbitrary-precision integer adapter under the GIL. The study verifies packing,
covering and equality of objective values using exact integers. For capped
tiles the certificate is exact for the outward-rounded log capacities
(millionths of a bit); physical tile alignment is a subsequent heuristic.

## Native application replay

Against `6b2409a`, run the discovery benchmark below with
`PYTHONHASHSEED=0`. The 2026-12-22 replay (Linux x86-64, CPython 3.13.5,
GCC 14, candidate -O1, modeled H100) produced the same selected plans,
costs and witnesses across 118 reports. Only two diagnostic lists differed:
`mla_output` ordering and the representative of a same-time rejected
`mla_decode` product. Native candidate traversal follows insertion order
rather than the Python hash order of alternatives.

With numeric witnesses disabled, seven warmed groups of ten API calls
(median process CPU microseconds per call) measured `lora_linear` 2614→565,
`mla_decode` 6045→890, and `softmax_scale_absorb` 6621→586. The same setup
for `discover_egraph_from_expr("A@B@C@D@E@F", tensors, "h100", verify_numeric=False)`
with six 64×64 variables measured 9387→913. These local host observations
include parsing, policy dispatch, native planning and report construction;
accelerator execution is outside the measurement. See the [integration
cases](../tests/discovery/test_native_studies.py) for shared-term costing,
budget failures and projection/scan edge cases.

## Reproduce the earlier contraction comparison

2026-12-22, Linux x86-64, CPython 3.13.5, GCC 14 Release, pybind11 3.1,
modeled H100 BF16. From a checkout containing the built extension,
with a second checkout of revision `29fd769` at `$BASE`:

```bash
export PYTHONHASHSEED=0
python -S -B benchmarks/discovery.py --source "$BASE" --reports .temp/old.json
python -S -B benchmarks/discovery.py --source . --reports .temp/new.json
cmp .temp/old.json .temp/new.json
```

The [benchmark](../benchmarks/discovery.py) compared all 118 sorted JSON
records byte for byte: 11 graph templates, seven semiring cases, 40 stability
probes and 60 contraction problems (including seed 107 randomized cases).
The table gives median **host CPU time**, seven calls after a warmup, for
the complete solver, including three capped levels and Python report
assembly. Matrix chains alternate extents 512 and 128. These times measure
search and certification rather than GPU execution; absolute values depend
on host load.

| Operands | 29fd769 | Native |
|---:|---:|---:|
| 2 | 2.528 ms | 0.599 ms |
| 4 | 6.294 ms | 0.926 ms |
| 8 | 90.539 ms | 1.521 ms |
| 10 | 1026.750 ms | 2.930 ms |

## Discover a region in a saved program

Use a [Semantic IR](source-export.md) and [Constraint IR](constraint-ir.md)
together, or combine a saved program with a device preset. For a model called
`Chain` that computes `x @ left @ right` with a 64-wide input:

```bash
proofline discover egraph --ir chain.json --entry Chain --input x=128,64:bf16 --constraints gpu.json --json
proofline discover einsum --ir chain.json --entry Chain --input x=128,64:bf16 --gpu h100 --out contract.py
```

The two projections use the same linked operation IDs. A bare program works
as well as the full document. Select an inner root with `--region 0`, a full
site name, or a unique operation or receiver. Omission selects a unique
maximal compatible root; ambiguous choices list the matching calls. A
decoder alias such as `decoder.query` selects a representative of identical
per-layer specializations. Use `--batch-size`, `--prompt-len` and
`--context-len` for batch, new tokens and full context. Costs are per
invocation; `visits` records multiplicity.

| Action | Linked projection |
| --- | --- |
| `egraph`, `expr` | Native expression rooted at a product, scalar scale, add, last-axis softmax or supported norm. The selected DAG uses local term IDs. Synthetic numeric checks compare the original and selected expressions on the same inputs; batched problems check one slice. |
| `einsum` | Product chain and exact index extents. `operands` describes inputs to the contraction, including any transposed Linear weights. The runner consumes these prepared operands. Apply any reported `bias_epilogue` after the contraction. |
| `monoid`, `semiring` | Indexed reduction or online law for softmax, logsumexp, LayerNorm statistics or attention score normalization. The report names the modeled scope. A normalization kernel consumes scores, not Q/K/V. |

The [native projection](../cpp/src/transformation/semantic_search.cpp)
follows value edges and preserves shared producers. A view or unsupported
producer becomes an input boundary rather than a guessed algebraic rewrite.
`site_ids` and `boundary_site_ids` refer to the original linked graph.
Live FX discovery and recurrence tracing keep their model factories;
all discovery actions accept a saved physical target. Before classifying an
unrolled recurrence, `recurrence-fx` checks the unedited graph against eager
evaluation on the original sample. A failed capture stops classification:
an omitted branch could hide a nonlinear update. The report's `capture`
describes the sample devices and dtypes, while the target and `dtype` price
a scan template. Neither the sample nor that estimate is a deployment check.

`discover_fx_rewrites` also requires a checked initial capture, before
projecting the model for cost analysis. It no longer converts the reference
and inputs to CPU FP32. With `verify_numeric=True`, the final candidate must
match the original evaluation model across two private calls, including
nested outputs, aliases, input and buffer writes and the random stream.
`max_abs_diff` and `max_rel_diff` cover the sample, not the modeled target
precision. A missing, failed or incomplete check, or a regressed modeled
floor, returns a private eager model. With `verify_numeric=False` (CLI
`--no-verify`) the report still prices the proposed graph, but
`promoted=False`. Promotion selects a research candidate, not a live
deployment. The counts and `after` price describe the attempted rewrite
even if it was not selected. A folded projection can return a view on
some PyTorch builds; an exported pointwise result that originally owned
its storage is materialized in the proposed graph and priced with that copy.

Each reported tree includes an `algebraic_certificate` that can be
rechecked with `verify_contraction_tree(equation, tree["steps"])`. For
`ab,bc,bd->acd`, contracting the first two factors must retain `b`:
summing it now would give the last factor an independent index. The
checker consumes live factors by name, checks operand order, then permits
summing only indices no remaining factor or output uses. This follows
from distributivity over finite sums of reals. It does not verify the
HBL price, floating-point reassociation or a generated implementation.

A generated einsum module distinguishes full computations from individual steps:

- `run_left_to_right_einsum(*operands)` and `run_optimal_einsum(*operands)`
  implement the complete baseline and selected trees in PyTorch. Both take
  the prepared operands of the equation.
- `launch_hbl_dominant_contraction(...)` takes **only** the operands of the
  reported `dominant_contraction` in `dominant_inputs` order. A matrix launch
  fits `mk,kn->mn`, but not `mk,kn->nm`, which also transposes the output.
  The Triton path requires contiguous FP16/BF16 CUDA matrices of the planned
  shape and dtype in inference mode without autocast. Otherwise the launcher
  uses the actual PyTorch equation.
- `run_hbl_matrix(a, b)`, when generated for a matrix step, rejects a call
  outside that launch domain. Use it for timing instead of accidentally
  measuring the PyTorch fallback.

`matrix_kernel_scope` says whether the matrix body covers the
`full_contraction`, just a `dominant_step`, or is a `template_only` hint.
Tile sizes are rounded suggestions, not a guarantee of resource feasibility.
A successful AST parse checks syntax, not numerical equivalence.

In Python, call `Engine(machine).discover(subject, action="einsum", region=1)`
or `discover_ir(subject, machine, ...)`. The MCP tool `proofline_discover`
takes `ir` and `constraints` as inline objects; supply `entry`, `inputs`,
`members`, and `bindings` beside them. Literal queries continue to take their
own expression, preset or equation instead of `ir`.

### Packed weights

Linked algebra distinguishes activation bytes from bytes per stored weight.
In the e-graph cost catalog, `item` is the activation width, while
`lhs_item` and `rhs_item` follow the operands of product and add terms.
Precomputed constants use the target's storage width. Views inherit the
storage of their selected producer, not another term in its equivalence
class. For 8×8 matrices with 0.5-byte weights and 2-byte activations,
`X @ (A @ B).T` reads two 32-byte weights, writes and rereads a 128-byte
product, reads X and writes the result: **576 bytes** without folding.
With frozen weights the product is prepared once; the call transfers
**288 bytes**. Neither case includes a repacking kernel.

If a packed codec
has no binary roundoff model, `arithmetic_dtype` names the trace format used
to assess arithmetic after dequantization. `stability_scope` then reads
`activation_arithmetic_only`: the numerical witness compares the two
algebraic DAGs and leaves weight quantization error to precision studies.

Contraction planning takes one width per prepared operand. Intermediate
tensors and the output use activation storage. The capped HBL study adjusts
the footprint of each projected atomic vector by the ratio of its storage
width to the activation width. `fast_mem_words` therefore counts equivalent
activation words. Emitted PyTorch contraction runners expect numeric
tensors, including weights decoded by the caller.

## One search per operation

A literal equation, catalog preset or saved model is a frontend choice.
For algebra, the [expression parser](../proofline/discovery/tensor_expression.py)
and the [linked region projector](../cpp/src/transformation/semantic_search.cpp)
both produce the same native `Projection`. One equality search sees the
projection, the pinned device and a numerical budget. The result includes
the chosen DAG, symbol shapes, physical revision, operand widths and numerical
scope. Source labels and preset-specific numerical witnesses stay at the
presentation boundary.

A literal contraction can provide the same per-operand widths as a linked
product. For instance, this study assigns BF16 activation storage to the
left matrix and 0.75 bytes per value to its packed right operand:

```python
from proofline import compile_constraints, solve_einsum_and_hbl_io

device = compile_constraints("h100")
report = solve_einsum_and_hbl_io(
    "mk,kn->mn", {"m": 32, "k": 128, "n": 256}, device,
    dtype="bf16", operand_bytes=[2.0, 0.75],
)
assert report["left_to_right_baseline"]["total_hbm_bytes"] == 49152
```

The same physical binding also applies to indexed reduction and recurrence
queries, including secondary searches during approximation and checkpoint
planning. The GPU scalar approximation API supplies its historical one-slot
division policy to the accelerator study and adapts the result vocabulary.
