# Choosing an implementation for a machine

The [source compiler](source-ir.md) records tensor definitions once in
Semantic IR. A [Constraint IR](constraint-ir.md) describes the physical
environment: hardware capacities, instruction shapes and rates. A preset,
a TOML overlay and a saved snapshot all supply that same input. The
deployment query asks which implementation to use under an objective,
with optional measurements or hints. Changing these inputs changes the
[executable plan](../cpp/include/proofline/transformation/machine_plan.hpp)
while preserving function identity. The permission to reassociate comes
from `algebraic` or `numerical` semantics, independently of machine speed.

## Read a decision

```sh
proofline source optimize examples/source_ir --entry Projection \
  --input x=256,16:fp32 --semantics algebraic --backend torch --gpu h100 \
  --objective memory --memory-budget 64KiB -o build/projection-plan.json
```

In `optimization.functions[].decisions[]`, look up the product by
`site`. For example, `source_ir.model.Projection.forward:5` is the root
SSA value in the sample caller. An offer has a legal implementation,
its model `cost`, optional measurements, and a `pareto` flag. The
[selector](../cpp/src/transformation/machine_plan.cpp) distinguishes:

| Quantity | Unit | Interpretation |
|---|---|---|
| `work` | FLOPs | Useful arithmetic, including deliberate recomputation |
| `bytes` | bytes | Estimated main-memory traffic, summed across launches |
| `scratch` | bytes | Maximum per-block on-chip storage; limited by hardware |
| `peak_bytes` | bytes | Maximum simultaneous extra device storage, including persistent additions |
| `retained_bytes` | bytes | Persistent part of that peak, e.g. a prepared weight |
| `us` | µs | Raw demand-model accumulator; zero can also indicate missing rates. |
| `score_us` | µs | Comparable end-to-end proposal price; absent when timing is unknown |
| `structural_gain` | relative | Graph savings at this particular physical cut, independent of clock time |

The temporary account excludes shared inputs, pre-existing model parameters
and the common output. It includes a split reduction's device workspace even
when the partial sums stay hot in cache. It differs from both cumulative
traffic and the memory reserved by an allocator. For steady-state execution,
all newly prepared weights are simultaneously resident, whereas consecutive
private workspaces can reuse storage. `sequence` composes those independent
costs. The owning graph or chain planner adds any values live across steps.

The default criterion is latency. A paired reference/candidate observation
replaces model time for that comparison. Add `setup_us / max(1, reuse)`,
then charge `dispatch_us` on a replacement. A measured and a modeled time
never compete directly. A positive `minimum_gain` is a fractional margin
for modeled improvements over the original only.

Provider selection is a query policy, distinct from physical feasibility.
In `auto` a named library implementation or the original framework
primitive takes precedence over an estimated replacement. This includes
GEMMs inside fused kernels. The compiler can still generate a multi-op
gate between two library products. A lower `score_us` on a custom product
remains visible alongside its allocation and Pareto status; selecting the
library leaves the physical evidence intact. Explicit backend requests,
pins and paired reference/alternative measurements can change the choice.
The [same rule](../cpp/src/transformation/provider_policy.hpp) applies
when composing the final source program.

An unpriced physical plan uses the [same graph ranking](../cpp/src/transformation/graph_fusion.cpp)
for the IR and the source selector. A fused pair replaces two launches with
one. Where both traffic estimates are available, the normalized reduction
in transferred bytes breaks ties without reversing the launch-count order.
The [shared ranking](../cpp/src/transformation/structural_gain.hpp)
applies to frozen projections and generated launches alike. A projection
pack competing with a fused matrix tile therefore gets credit for its
actual launch reduction, and the [semantic claim index](../cpp/src/transformation/deployment_claims.cpp)
prevents a second rewrite from charging the same producers again.
The structural rank is local to the comparison; `score_us` and
`latency_saving_us` remain null. Library or other non-device cuts may also
use their own graph-coverage evidence. With a storage objective or budget,
feasible peaks take precedence. Ordinary unpriced matrix choices use work,
then bytes and launches for ties.

### Price a region in its own arithmetic format

The target's `dtype` describes the entry workload. For example, two
FP32 tensors can be converted to FP16 before an add and ReLU. That fused
launch transfers two FP16 inputs and one FP16 output: at shape `[32,64]`
the payload is 12,288 bytes. The preceding casts have their own cost.
Each kernel carries its local format, and the query's price book supplies
the corresponding throughput, storage width and instruction shape.
Bandwidth and calibration remain properties of the same machine.
A sparse profile can describe a single format. A different format then
retains structural work and traffic without borrowing the first format's
throughput. An explicit `--dtype` requests a fixed arithmetic contract;
inspect the launch applicability reason when an operand disagrees.

The [product planner](../cpp/src/transformation/products.cpp) passes
the signed difference between the paired scores into deployment selection.
For a definition used on several edges, this difference is available only
when all contributing edges are priced. Edge times add, while their
temporary peaks combine by maximum. This lets a larger-FLOP implementation
win under a loose memory budget and avoids charging launch or dispatch
overhead twice.

* `objective="memory"` chooses the least peak, then the fastest plan at that peak.
* `memory_budget` alone first seeks the fastest fitting plan under the
  provider policy. If necessary the joint search also considers replacing
  library operations to stay within budget. When no known plan fits, the
  selector reports the shortfall and picks the least peak.
* `pareto` indicates that no comparable legal alternative improves one metric
  without worsening the other. The flag is independent of budget feasibility.
* `profile.choices[site]` pins a legal alternative for a reproducible experiment.
  Remove the pin to select from the measurements.

For example, the following observation prefers keeping the original for
latency and the other tree for an 8 KiB budget:

```python
from proofline.source import compile_files

site = "source_ir.model.Projection.forward:5"
observations = {
    "measurements": {site: {"original": 10.0, "reassociate": 14.0}},
    "peak_measurements": {site: {"original": 327680, "reassociate": 8192}},
}
report = compile_files(
    "examples/source_ir", stage="optimize", entry="Projection",
    inputs={"x": [256, 16]}, backend="torch", semantics="algebraic",
    profile=observations, memory_budget="8KiB",
)
```

The observation maps accept shape-specific rows, such as
`source_ir.model.Projection.forward:5@256,16,256,16`. Uniform batched
products prefer `@B,M,K,N,P` over `@M,K,N,P`, then the generic site.
Shared right matrices instead use the flattened row count. The precedence
is per metric: time and peak are separate channels. A supplied
peak replaces the estimate for that implementation; the raw prediction
remains in `cost.peak_bytes`. The shape and model version used to collect
observations belong with the profile. A site is local to the compiled program.

## From a tree to a target price

The [interval solver](../cpp/src/transformation/compiler.cpp) uses the same
ordered operands, postorder result slots, and shape-price cache for arithmetic
and latency. It compares all cuts of every interval. The
[chain planner](../cpp/src/transformation/machine_chain.cpp) keeps the
original execution, the work optimum, and a distinct machine optimum
(`tiled`). With three factors there is always a second association, even
when the model and arithmetic agree with the source. Its stable profile
alias is `reassociate`. `tiled` here describes the pricing model: changing
the product tree still emits ordinary PyTorch contractions.

For `[B,T,F] @ [F,H] @ [H,R]`, the shared right-hand matrices allow the
first input to be priced as `[B*T,F]`. Uniform batched products retain a
separate batch count. With heterogeneous, broadcastable prefixes, the
number of matrices depends on the operand interval. The planner precomputes
that table and prices each split with the correct local multiplicity.

For symbolic chains, the [workload planner](../cpp/src/transformation/products.cpp)
binds only the relevant tensor facts at each use, including local shape
guards and concrete shapes from direct callers. It solves the complete tree
once per distinct shape signature, using the same interval solver as static
chains. Shape keys preserve every operand position and broadcast prefix:
in `x @ w @ w @ d`, the two occurrences of `w` share a value ID but own
distinct slots. The body and its SSA identities stay shared. A pure helper
whose result is the product of its two arguments contributes the same
ordered operands as a direct contraction.

The resulting `optimization.product_choices` report is available for AST,
saved IR, spec and trace inputs. Each schedule lists pairs of operand slots;
step `i` produces slot `len(inputs) + i`. The [source rewriter](../cpp/src/transformation/ssa_source.cpp)
places already chosen schedules, including any captures needed across
statements. It does not rerun inference or the optimizer. When every
concrete call agrees, the export contains just the chosen expression.
A single shared definition can also serve several prices:

| Dispatch | When the association remains shape dependent |
|---|---|
| `static` | Keep the original expression. |
| `multiversion` (default) | For divergent linked calls, look up all operand shapes once at chain entry. The table groups shapes by winning schedule and stores only changes. Every miss runs the source tree. |
| `adaptive` | For open shape domains, emit the device model and cache the most recent 256 hardware decisions. Generic chains in one file share a single hardware query. |

An open domain uses three-factor rotations instead of a cubic solver in the
generated program. With an unbound entry and `multiversion`, the [native planner](../cpp/src/transformation/machine_chain.cpp)
prices shape-specific profile rows before publication. The generated
predicate uses the same batch-specific precedence as a concrete query.
An explicit association or paired generic observations can supply a
shape-independent fallback. A GPU target with neither a known shape nor
such evidence keeps the original association; choose `adaptive` for online
machine modeling. Without a device model, the ordinary arithmetic
comparison fits directly at chain entry. The [export tests](../tests/source/test_machine.py)
exercise linked calls, unseen batch prefixes, and measured peak overrides.
The [cross-frontend tests](../tests/source/test_symbolic_products.py) also
exercise repeated operands, distinct winning schedules and detached archives.
For related approaches to reifying only unresolved shape facts at runtime,
see [MLIR shape inference](https://mlir.llvm.org/docs/ShapeInference/)
and [DISC](https://arxiv.org/abs/2103.05288).

### How a physical environment changes the best tree

For `(x @ a) @ b`, comparing FLOPs alone favors the left tree below.
The right tree moves less data. Bind the **same Semantic IR** twice and
change only the device's memory bandwidth:

```python
from proofline import compile_constraints
from proofline.source import from_ir, from_spec

model = from_spec({
    "name": "chain",
    "inputs": {"x": [4096, 128], "a": [128, 64], "b": [64, 128]},
    "nodes": [
        {"name": "y", "op": "matmul", "inputs": ["x", "a"]},
        {"name": "z", "op": "matmul", "inputs": ["y", "b"]},
    ],
    "outputs": ["z"],
})
for config in ({}, {"catalogs": {"devices": {"h100": {"BW": 1e12}}}}):
    device = compile_constraints("h100", config=config)
    plan = from_ir(model, constraints=device, stage="optimize", dtype="fp32",
                   semantics="algebraic", backend="torch")
    decision = plan["optimization"]["functions"][0]["decisions"][0]
    print(device.revision(), decision["selected"])
```

With the shipped presets and the legacy cost model, the estimates are:

| Tree | Useful FLOPs | Main-memory bytes | H100 (µs) | H100 with 1 TB/s (µs) |
|---|---:|---:|---:|---:|
| `(x @ a) @ b` | 134,217,728 | 6,356,992 | **4.273** | 8.357 |
| `x @ (a @ b)` | 136,314,880 | 4,390,912 | 4.458 | **6.520** |

The 1 TB/s device is hypothetical. Its best tree spends 2,097,152 more
FLOPs to save 1,966,080 bytes. The second tree appears as `alternate`
when both the arithmetic and the machine prefer the original, and as
`tiled` when it wins on the machine. The two revisions identify the
[physical inputs](constraint-ir.md); the algebraic permission and
latency objective belong to the query.

### What the matrix price covers

The [library estimator](../cpp/src/transformation/machine_space.cpp)
derives a family of tiles from the local arithmetic instruction, vector
width, warp and storage limits. The [shared panel solver](../cpp/include/proofline/kernels/product_space.hpp)
bounds each edge conditional on the others. For each panel, the allocator
determines which teams fit and how many buffered stages can coexist with
each resident block count. The planner stores these intervals and clips
them to the reduction length of each actual product. A fully specified
launch still pays for every allocated stage, including on a short tail.

The [price](../cpp/src/transformation/machine_gemm.cpp) charges whole
output blocks, whole waves of SMs and padded K panels. L2 sees every
requested panel; the main-memory estimate accounts for reuse using the
[integer I/O segment bound](../cpp/src/performance/graph.cpp). A short
grid can leave both the machine and its memory pipeline underfilled.
For panel depth `BK`, up to `ceil(K / BK)` partitions can each own work.
Split-K adds a reduction, another launch and a workspace for partial sums.
Known device-local capacity bounds this workspace. The user's memory
budget separately compares the resulting plans' live peaks.
For a [standalone launch study](scheduling.md#a-byte-boundary-for-split-k),
`--max-workspace-bytes` instead limits the partial buffer before ranking.
Each kernel report carries `workspace_bytes` and `shared_bytes` in the
units used by the allocator. A module's `peak_schedule_workspace_bytes`
measures the largest selected launch workspace; `representative_shared_bytes`
describes the block used for its occupancy curve. Each quantity is local
to its scope. The graph's peak also depends on which intermediate values
are live simultaneously.

A library call gets the best modeled price in this family. The actual
vendor algorithm remains an empirical question. An emitted kernel is
charged for **its own** arithmetic path, tile dimensions, warp team,
pipeline and storage layout. Its price includes the cost of filling the
pipeline and waiting to reuse a live panel. The
[adaptive exporter](../cpp/src/transformation/machine_dispatch.cpp)
embeds the library intervals and physical rates so the published Python
module can decide a new shape without invoking the compiler.

This distinction also matters for [graph fusion](graph-fusion.md).
Recomputing a cheap producer inside several consumers can eliminate a
temporary, downstream reads and a launch. Expensive producers or repeated
input panels can reverse the result. Counting arithmetic alone gives
neither behavior a useful price.

## Calibrated K-tier cost model and uncertainty gate

When `cost_model="ktier"` (CLI `--cost-model ktier`), or automatically
when a profile supplies `l2_calibration`, `memory_tiers`, `q_half_bytes`,
or a positive `uncertainty_z`, `machine::estimate`, `machine::gemm`,
`machine::tiled_gemm` and `graph_fusion` price each launch through the
shared [K-tier memory hierarchy](../cpp/include/proofline/resources/memory_tier.hpp)
and [Log-MAP calibrator](../cpp/include/proofline/calibration.hpp):

* **Multi-tier residency and active-domain bandwidth**: persistent cache
  tiers (GPU L2, CPU L1d/L2/L3 per CCX, Apple SLC) apply set-associative
  residency $h_\ell = (1 + (W / M_{\le \ell})^4)^{-1}$ in `warm` mode
  (set `profile["cache_regime"] = "cold"` for flushed single-shot queries),
  active-SM/core port scaling, optional Hockney cold saturation
  `q_half_bytes`, hit-weighted latency spans, and concurrent row-panel L2
  reuse for tiled prelude recomputation.
* **Smooth overlap and 5-DOF Log-MAP calibration**: each step composes
  tier transfers with $L_{p_m}$ ($p_m = 8$) and compute/memory/span with
  $L_{p_{cm}}$ ($p_{cm} = 2$), scaled by five regularized log-multipliers
  `theta = [log a_comp, log a_dram, log a_l2, log a_launch, log a_span]`
  fit via `KTierCalibrator` (or loaded directly from a profile JSON saved
  by `proofline calibrate --measure --hierarchy`). In eager mode,
  `triton_wrapper_us` (or `tau_triton_py` in hardware profile JSON)
  charges Python launcher overhead on emitted Triton kernels.
* **Tri-state Laplace uncertainty gate**: for modeled (`!paired`)
  comparisons when `uncertainty_z > 0` (default `1.0` whenever
  `l2_calibration` is provided), `machine::choose` computes the paired
  log-speedup uncertainty $\hat{\sigma}_\Delta$ from the Laplace
  covariance and Group-LOO residual variance, recording `action`
  (`accept`, `probe_recommended`, or `reject`), `paired_log_sigma`, and
  `effective_min_gain` on the decision and its alternatives. Marginal wins
  inside $\pm z \hat{\sigma}_\Delta$ retain the original until a paired
  hardware measurement resolves the tie; set `profile["uncertainty_z"] = 0`
  to disable gating.

## The peak/latency frontier

The [frontier solver](../cpp/src/transformation/machine_memory.cpp) considers
the execution order that a nested Python expression actually emits: evaluate
the left child, hold it while evaluating the right, allocate the product,
then release consumed intermediates. For interval `[i,j)` split at `k`, let
`L` and `R` be the child result sizes, `C` the output size, and `W` the
extra workspace at this multiplication. Leaves and the final output have
zero charged size. An implementation has

```text
peak  = max(left.peak, L + right.peak, L + R + C + W)
price = left.price + right.price + price(i,k,j)
```

For any parent budget, the left and right intervals independently choose
their fastest solutions under budgets `budget` and `budget - L`. Consequently
a split only needs to merge two sorted lists of breakpoints, rather than take
their Cartesian product. A dominated state can be dropped because an
interval's output size is invariant under reassociation. The arena records
child indices; only root candidates need executable slot vectors. Original
SSA operations are replayed in their own topological order, which can differ
when the user assigns a right-hand temporary first.

The resulting frontier is exact for this execution model and the supplied
per-multiplication prices. It covers parenthesizations, not alternate
allocator policies or all possible vendor kernels. An objective, budget,
or profile that refers to the frontier requests this extra search. Distinct
orders appear as `memory` and `frontier_N` (increasing modeled peak, indexed
from zero with the first named `memory`). A tree already present as
`original`, `work` or `tiled` keeps that name. After observations are applied,
the displayed frontier can differ from the predicted one.

The [executable six-factor example](../tests/source/test_machine.py) has
dimensions `128,8,64,2,4,128,8` and four nondominated
`(temporary bytes, FLOPs)` pairs with FP32 storage and work as the price:
`(384,27008)`, `(1152,24832)`, `(1216,18560)`, `(2112,16384)`.
A budget of 1,200 bytes selects the second point. The least-storage tree
spends 64.8% more arithmetic than the least-work tree.

The local winner alone is insufficient to compose a deployment. Static
product regions also keep their original SSA member IDs and the ordered
slot recipes for all the alternatives. This reuses the same source
captures and removals, without cloning a function per tree. The first
offer `product_tree` corresponds to a locally materialized reassociation
and supplies the operand spellings for epilogue fusion; further source
choices are named `product_tree.<variant>`. An original local winner still
contributes its alternative recipes. Deployment decisions, rather than
the provisional SSA winner, describe the emitted project.

For example, the same six-factor chain with a 1,700-byte budget picks
1,216 bytes locally. Preparing an independently profitable 512-byte
projection pack leaves 1,188 bytes, so the portfolio instead uses the
1,152-byte tree, for a combined 1,664 bytes. The
[joint export test](../tests/source/test_machine.py) also exercises this
change across a helper call when the original won locally.

## Historical device measurements (2026-12-23)

Run [the CUDA experiment](../benchmarks/community/hardware.py) with
`python -m benchmarks.community.hardware`. Each arm is an independently
exported Python project. The run on the source-optimizer working tree over
`27d329c` used an RTX 3070 Ti Laptop (46 SMs), driver 572.61, WSL2, PyTorch
2.11.0+cu128, Triton 3.6.0, FP32 with TF32 disabled. Timings below are
calibration medians from 72–80 randomized rounds, eight calls per captured
graph. Extra allocation is sampled separately in eager execution. These are
diagnostic shapes, not a population-wide speedup estimate. The labels
below refer to that revision's candidate set. The current hardware-derived
domain can choose a different order for the same dimensions.

| Dimensions | Choice | µs | Temporary bytes |
|---|---|---:|---:|
| 8,31,3072,16 | original | 30.49 | 98,304 |
| | tiled | 9.53 | 2,048 |
| 2708,2708,16,7 | original | 94.76 | 173,568 |
| | work | 101.46 | 76,288 |
| 1024,32,1024,16,2048,16,64 | original | 86.24 | 8,192,000 |
| | tiled (cold latency estimate) | 23.13 | 331,776 |
| | frontier_4 (observed latency) | 22.25 | 65,536 |
| | frontier_1 (observed memory) | 33.18 | 8,192 |

The middle case is why the original remains an executable contender:
the smaller activation saves 97,280 bytes but costs about 7% time.
The last pair trades eight times less temporary storage for about 49%
more time; both substantially outperform the original. A separate held-out
run measured a 1.48 time ratio for these two exported choices.

## Design references

* [The Generalized Matrix Chain Algorithm](https://arxiv.org/abs/1804.04021):
  decouple the interval search from the kernel cost used at each split.
* [DietCode](https://proceedings.mlsys.org/paper_files/paper/2022/file/f89b79c9a28d4cae22ef9e557d9fa191-Paper.pdf)
  separates offline schedule selection from runtime shape dispatch. For two
  product trees and a finite domain, the decision reduces to membership in
  a set of constant tuples, which [CPython folds into a frozen set](https://github.com/python/cpython/blob/main/Lib/test/test_peepholer.py).
* [NVIDIA's matrix multiplication guide](https://docs.nvidia.com/deeplearning/performance/dl-performance-matrix-multiplication/index.html),
  [CUTLASS efficient GEMM](https://docs.nvidia.com/cutlass/latest/media/docs/cpp/efficient_gemm.html)
  and [Stream-K](https://arxiv.org/abs/2301.03598): quantify tile and wave
  waste and the opportunities for parallelizing the reduction dimension.
  The model here estimates discrete split-K, not a Stream-K implementation.
* [FlashAttention](https://arxiv.org/abs/2205.14135) and
  [Checkmate](https://arxiv.org/abs/1910.02653): arithmetic, data movement
  and retained activations are distinct optimization levers.
* [Tensor contraction trees](https://arxiv.org/abs/1906.00013) and
  [opt_einsum's dynamic programming options](https://optimized-einsum.readthedocs.io/en/stable/autosummary/opt_einsum.paths.DynamicProgramming.html):
  distinguish the largest single intermediate from the simultaneous
  liveness account needed for a deployment budget.
