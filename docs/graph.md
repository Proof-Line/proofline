# Graph capture, cost plans, and evidence

The [configuration loader](configuration.md) supplies assumptions, operation
recipes and device rates. The torch frontend runs a model to discover tensor
shapes, dependencies, storage identity and gradient participation. The
[analytical frontend](../proofline/graph/analytical.py) gets the same facts
from data. Both produce editable [ComputeDAG](../proofline/graph/ir.py)
objects. The [C++ graph plan](../cpp/include/proofline/graph.hpp) snapshots
only numerical costs; the Python frontend retains names, tensors and optional
proof inputs. There is no PyTorch dependency in the analytical frontend.

### Static source versus a sampled path

[Engine.capture](../proofline/sdk.py) combines lexical capture with a sampled
forward under [dispatch interception](../proofline/graph/autodiff_bounds.py).
[plan_source](../proofline/export/api.py) already skips that trace, but its
[file adapter](../proofline/export/capture.py) still loads the author module and
constructs a model. Skipping the trace and removing the framework dependency
are separate changes.

The [source frontend](source-ir.md) reads the project as syntax. It can
extract model classes without an example, represent both paths of
[DynamicProjection](../examples/source_export.py) and link symbolic
dimensions without loading the author or importing torch. Its C++ program
keeps lexical conditions, ordered operands, aliases and effects. The
[optimizer](tensor-ir.md) projects straight-line islands to existing native
Regions. The [deployment planner](source-deployment.md) uses their origins
to edit Python files directly, without rebuilding the program in FX.
For path-dependent shape constraints see
[PyTea](https://arxiv.org/abs/2112.09037).

#### Why link call sites before choosing edits

On 2026-12-23 at `27d329c`, a two-file probe used `pl.plan_source` with
FP32, H100, Python backend, algebraic semantics and no profile. A parent
called the same child twice on named inputs `small[8,16]` and
`large[256,16]`, returning results in that order. The child's forward was
`(x @ self.u) @ self.d` with weights [16,256] and [256,16]. Reversing the
two assignments while preserving the output tuple changed the sole
matrix-chain decision from skipped (8 rows) to applied (256 rows).
The former `region_samples` traversal kept the first hint, so the generated
guard could only specialize that call. The [live publisher](../proofline/export/lexical.py)
now uses the linked receivers, input facts and rewrite sites of the same
study as detached compilation. A symbolic input retains its guarded reference
path rather than adopting the first concrete shape that reached the child.

The [native linker](../cpp/src/semantics/linkage.cpp) keeps the definition,
receiver and call site distinct. It keeps both shapes on separate edges and
the common shape `[x_axis0,16]` on a single shared definition. In the
[two-site helper example](../tests/source/test_joint.py) only the 256-row
call benefits from inlining and reassociation, in either order. The
semantic program still contains one function. A dependency used for
packaging is distinct from an executable call edge.

## Program semantics versus scoring

The [program semantics context](domain-map.md) supplies a second projection
for transformations. Its [native Region](../cpp/include/proofline/semantics/region.hpp)
owns value identity, use counts, output visibility, storage versions and
effect boundaries. Decisions about grouping and target feasibility belong
to consumers. A numeric cost plan alone cannot answer whether replacing a
shared intermediate would change a caller's output.

```python
from proofline.graph.analytical import dag_from_op
from proofline.semantics import Region, capture_dag

program: Region = capture_dag(dag_from_op("gemm", M=8, K=8, N=16))
assert program.outputs == [0] and program.live() == [0]
```

- `capture_dag` accepts a complete trace or an editable cost DAG. Missing
  exit declarations imply graph sinks; explicit empty exits keep effects
  only. A sliced graph passed to `capture_nodes` treats omitted parents as
  external inputs. Both use [prepare_region](../cpp/src/semantics/region.cpp).
  Retain the original path assumptions when interpreting a trace.
- `capture_fx` loads [the FX adapter](../proofline/semantics/fx.py) on
  demand. IDs are graph ordinals including placeholders and the output
  instruction. Inputs preserve operand occurrences, e.g. `x + x` uses
  `x` twice, whereas `users` records the consuming operation once.
  Shape facts come from available metadata; a missing shape differs
  from a scalar. The snapshot keeps source identities, not torch objects.
- Views, potentially aliasing reshapes and tied state share a conservative
  storage identity. Reading a value after a write through another alias
  observes a new `input_versions` entry. A result can be observable through
  a returned alias even when the result itself is absent from the outputs.
  The [dispatch ledger](../cpp/include/proofline/semantics/access.hpp)
  records the actual read/write constraints during live tracing.
- Program order across writes, RNG, training state, hooks and opaque calls
  constrains a schedule. The native `dependencies` query inserts effect
  fences only among active operations and keeps control edges out of data
  use counts. The analytical `DependencyScope::Dataflow` projects data edges
  alone to price hypothetical fusion; executable lowering uses the default
  `Execution` scope. See [MLIR's effects rationale](https://mlir.llvm.org/docs/Rationale/SideEffectsAndSpeculation/)
  and [PyTorch's description of tracing assumptions](https://docs.pytorch.org/docs/main/user_guide/torch_compiler/compile/programming_model.non_strict_tracing_model.html).

Replay the [adapter scenarios](../tests/semantics) and
[native effect scheduling example](../cpp/tests/semantics/region.cpp).

## Native performance application

[Analysis](../cpp/include/proofline/performance/analysis.hpp) consumes prepared
data rather than framework objects. Choose the projection that matches the
question:

| Input | Application | Preserved distinctions |
|---|---|---|
| A graph cost plan | `analyze` or `sweep` | Critical paths, training phase, tiled I/O and a diagnostic-only near-tie policy. |
| A captured stage trace | `check` or `check_targets` | Eager dispatch, stage fusion, repeated parameter traffic and completion. |
| A collection of captures | `check_models` | A stable metric ranking, with incomplete captures last and excluded from the reference. |

`dag_target`, `tiered_target` and `stage_target` project the same immutable
[resource profile](../cpp/include/proofline/resources/profile.hpp) from a
Constraint IR. A compact `Cost` needs just rates and the chosen clock.
An editable `ComputeDAG` freezes into a native `graph::Plan`; both
`CompiledDAG.estimate` and `Engine::analyze` bind it with `tiered_target`.
This includes explicit calibrated levels and their peer domains. A slow
intermediate level can set the floor even when HBM is fast. The
[machine replay tests](../tests/hardware/test_paired_machine.py) exercise
that case with a device record, its saved image and a reopened host view.
The [native example](../cpp/tests/performance/analysis.cpp) also shows how
to request the flat projection directly.

The [memory hierarchy](../cpp/include/proofline/resources/memory_tier.hpp)
owns the capacity and interface rules shared by graph queries, certificates
and CPU cache helpers. Residency and peer bypass remain query choices.
The compact cost API's default dispatch time (`t`), a dependent graph step
(`tau_graph`) and eager invocation time (`tau_eager`) are separate clocks.

For PyTorch, the host records stage input reads, byte ranges, strided view
identities and returned storage. [Native accounting](../cpp/include/proofline/performance/stage_traffic.hpp)
takes one batch. Within a stage it charges each contiguous parameter byte
once, and charges an escaped activation write at the producer. Across
stages it unions disjoint parameter ranges; only the intersection with
earlier stages is potential cache reuse. Strided views use equal signatures
as evidence of reuse. Cache residency is evaluated later, for each target.
A custom operator's declared reads are a floor at the operator boundary:
a later fused epilogue may add more traffic.

## From a check to a recommendation

`proofline check ... --advise` and `diagnose` pass the original successful
[typed stage check](../proofline/graph/stage_checks.py) to the graph
advisor. The separately traced canonical graph is a counterfactual, not a
second observation of the original latency. A failed stage capture stops
the workflow before advice or certification.

The [native recommendation service](../cpp/include/proofline/transformation/advice.hpp)
groups sibling projections by the captured input identity. Only the remaining
narrow matrix products enter [target-specific scheduling](scheduling.md);
repeated dimensions share a search within the request. With no planner, native
callers get the analytical wave-recovery fallback. The Python adapter supplies
the configured GEMM planner, maps stable IDs to names and renders suggestions.

The [gradient study](../cpp/include/proofline/transformation/gradient_advice.hpp)
compares matched store-all and rematerialization plans. A zero time gain can
still carry a memory or determinism benefit, unlike an absent recommendation.
Graph and [GGUF recommendations](../cpp/include/proofline/transformation/gguf_advice.hpp)
share a [stable ranking](../cpp/include/proofline/transformation/waterfall.hpp).
Savings for individual ideas may overlap. The chart reports shares of
headroom rather than a promise that applying all suggestions adds up to
a measured speedup.

## Replay a model

```python
from typing import Any
from torch import nn
from proofline import (
    CompiledDAG, GPU_PRESETS, PartialTrace, Phase, compile_dag,
    reports_from_dag, trace_torch_module,
)
from proofline.graph.trace import TraceResult

model: nn.Module = nn.Sequential(nn.Linear(512, 2048), nn.GELU(), nn.Linear(2048, 512))
trace: TraceResult = trace_torch_module(model, (8, 256, 512), dtype="bf16")
if isinstance(trace, PartialTrace):
    raise RuntimeError(trace.error)

plan: CompiledDAG = compile_dag(trace)
reports: list[dict[str, Any]] = plan.sweep(
    [GPU_PRESETS["h100"], GPU_PRESETS["h200"]], Phase.FORWARD
)
print([(r["device"], r["binding"], r["T_abs_floor_us"]) for r in reports])
print(plan.estimate(GPU_PRESETS["h100"], "train_remat").floor)  # seconds
checks: list[dict[str, Any]] = reports_from_dag(trace, [GPU_PRESETS["h100"], GPU_PRESETS["h200"]])
print([row["T_stage_fwd_us"] for row in checks])
```

The first two queries price a fixed graph. The third replays its captured
stage summary, including parameter reuse. `reports_from_dag` is the batched
counterpart of `report_from_dag`: results retain input order and repeated
targets. Both can display partial-prefix diagnostics. A plan survives changes to the
Python graph and can be evaluated concurrently. The pybind boundary copies
costs before [releasing the GIL](https://pybind11.readthedocs.io/en/stable/advanced/misc.html#global-interpreter-lock-gil).
This split follows the instantiate/replay pattern of
[CUDA Graphs](https://docs.nvidia.com/cuda/cuda-programming-guide/04-special-topics/cuda-graphs.html);
the calculations themselves run on the CPU.

Changing the device in a sweep changes rates and per-step latency. Recreate
the graph for each device when varying the *assumed tile-memory budget*
used to derive the per-operator tiled I/O, or when changing shapes, work
conventions or trace assumptions. A compiled graph is a cost snapshot, not
a mutable reference to configuration files. It retains the precision-to-rate
policy used at compilation, even across nested configuration scopes or threads.
For a mutable raw DAG, `report_from_dag` can change storage formats sharing
the same execution dtype. A `SemanticInput` also supports retargeting the
arithmetic width of a recorded path. The current trace keeps a typed stage
ledger; a stage-only query can bind each target directly, without copying
editable nodes or serializing the program. Use `compile_dag` for a newly
constructed or rewritten cost graph.

`analyze`, `report_from_dag` and `reports_from_dag` accept `batch_size`,
`prompt_len` and `context_len` as keyword arguments to specialize symbolic
declarations. An observation keeps the actual shapes, control flow and
state of the sampled call. `subject.dag(dtype, input_requires_grad=...)`
can rebind the differentiable input ports, including a sequence in call
order. A detached view stays detached. Omitting that option preserves the
recorded gradients and the recorded adjoint costs.

### Execution dtype and storage

The [meta frontend](../proofline/graph/meta_inputs.py) preserves strides and
storage offsets on strided examples and weights. For packed formats the
arithmetic representation can differ from the requested format. The
[projection](../cpp/include/proofline/storage.hpp) is shared by the graph
and stage estimators: scale parameter reads by the requested weight width,
and other traffic by the activation width. This is a linear traffic model,
not a packed-kernel simulator. The certificate uses the projected graph and
its negotiated throughput; its `trace_dtype` records the execution proxy.
Stage and graph bounds may still differ because the graph accounts for
critical chains and tiling and the stage estimate models different fusion.

For example, one token through a 4,096 × 4,096 bias-free W4A16 layer has
`4096² × 0.5 + 2 × 4096 × 2 = 8,404,992` boundary bytes. On the built-in H100
that produces a 2.509 µs modeled floor in both views. The meta trace uses FP16:

```bash
proofline check 'torch.nn:Linear(4096,4096,bias=False)' --gpu h100 --input 1,4096 --dtype w4a16 --formal-z3 --json
```

### Replaying saved graphs at mixed precision

A [SemanticInput](../proofline/host/ir.py) keeps ordered occurrences and
storage identities separately. `subject.sites()` reports logical shapes and
element counts. `subject.dag(dtype)` asks the [native graph
projection](../cpp/src/application/semantic_graph.cpp) to price the same sites
at the active target's physical widths. For a detached machine, use
`Engine(machine).check(subject, dtype=...)` or call `subject.dag` inside
`with physical(machine)` from `proofline.host.ir`. The latter returns an
editable graph; `compile_dag` and `report_from_dag` honor its
`notes["physical_storage"]` instead of scaling its bytes a second time.
To change layouts, project the original semantic input again. Live Torch
captures retain their arithmetic-width storage contract.

For `factor = w @ w; y = (x @ factor) @ w`, a 5 × 5 parameter at 0.75
bytes per element occupies 18.75 modeled bytes and contributes 56.25
bytes of reads. The result of the first product uses activation precision.
A blueprint can precompute it at weight load. The second product depends
on the external argument `x` even though its only graph parent is static,
so it stays in the runtime plan.

The [tensor schedule](../cpp/src/performance/tensor_work.cpp) keeps
non-floating inputs such as token IDs at their declared widths. For an
INT64 lookup with three output channels followed by ReLU, the peak per
token at activation width `a` is `max(8 + 3*a, 6*a)` bytes: allocate the
lookup output before releasing the indices, then the ReLU output before
releasing its input. The first stage dominates at FP16, the second at
FP32. The solver and serving capacity calculation evaluate the same live
sets. These are storage requirements for the linked order, separate from
allocator overheads and any scheduling changes in a generated executable.

### Replaying sampled stages and auxiliary results

A sampled execution carries two complementary descriptions. The operator
ledger records the actual work convention and the traffic of each unfused
kernel. Its stage partition records which values escaped fusion. For example,
a 32 × 128 BF16 layer normalization with a learned scale and bias reads or
writes 16,896 bytes at the stage boundary. The original kernel also writes
two 32-element FP32 statistics, for 17,152 unfused bytes. The latter is the
traffic used by the resource solver. A captured GELU keeps its measured
operation convention, while an authored tensor program uses its operator
equations.

The [shared stage accountant](../cpp/src/performance/stage_traffic.cpp)
measures a storage **union** at each fused cut, separately from the ordered
operand reads in `Q_unfused_MB`. For `x @ w + x`, with x = [32,64] and
w = [64,64] in W4A16, the fused stage reads x once, reads w and writes the
result: 4,096 + 2,048 + 4,096 = 10,240 bytes. Eager execution also reads
x again and sends the intermediate through storage, reaching 22,528 bytes.
Two operands of `w @ w` likewise share a single resident range across the
cut, but both contribute to the operator's logical traffic. Two disjoint
slices are separate reads. These cases are checked against live, serialized
and authored paths in [the convergence tests](../tests/graph/test_graph_convergence.py).

Token IDs, pooling indices and auxiliary statistics keep their own widths.
Returning the indices of a max pool adds an observable output of the same
site, rather than a second kernel. Likewise, a sliced or shared weight
retains one resident allocation even when the first operand reveals only
part of its storage. The [cross-engine replay tests](../tests/graph/test_semantic_storage.py)
exercise private formats, historical trace data, aliasing and retargeting.

### Execution phases

| Phase | Costs |
|---|---|
| `forward` (`fwd`) | Forward work, boundary traffic, tiled I/O, longest dependency path |
| `train_store` (`train`, `both`) | Forward plus reverse work and stored-activation traffic |
| `train_remat` | Per-node minimum of save/reload time and recomputation time, plus reverse work |

Both DAG evaluation and the Z3 encoder consume [Phase](../proofline/graph/phase.py).
Training assumes a barrier between the forward and reverse passes. Longest
forward and activation-gradient paths may differ. The native kernel computes
both in one topological pass: reversing all edges preserves path weights.
The parameter-gradient tail can overlap activation gradients. Sparse node
IDs and reordered graphs use the [shared topology resolver](../cpp/include/proofline/topology.hpp).
Local rematerialization models an independent save/recompute decision for each
eligible node. A global memory-budgeted schedule such as
[Checkmate](https://proceedings.mlsys.org/paper_files/paper/2020/file/0b816ae8f06f8dd3543dc3d9ef196cab-Paper.pdf)
answers a different question.

### Completion and assumptions

`CompleteTrace.graph` is available for compilation. `PartialTrace.prefix` and
`PartialTrace.error` support investigation of unsupported operations. A partial
prefix cannot be compiled or formally certified. The compatibility API
`analyze` retains existing metrics for diagnostics and exposes `ok`, `error`,
`trace_status`, `trace_assumptions` and `runtime_caveats`. A successful trace can
still depend on placeholder scalar values, assumed mask density or inferred
custom operations. See [trace-policy](trace-policy.md) for executable examples.

Generated Triton kernels can expose a launch signature without Python source.
In that case the [interceptor](../proofline/graph/auto_custom.py) estimates
one ALU operation per output element (at least one per launch), counts the
deduplicated tensor transfers and records `triton_signature_synthesis` in
`auto_inferred_ops`. This estimate supports exploratory comparisons; a formal
certificate requires an explicit `CustomOpSpec` or a traceable implementation.

For example, the following TOML controls the stage estimator and diagnostic
bottleneck labels separately:

```toml
[defaults.graph]
sram_binding_ratio = 1.01
sdpa_backward_ratio = 2.5

[defaults.stages]
recurrent_l2_fraction = 0.85
backward_work_ratio = 2.0
backward_traffic_ratio = 2.0
```

The SRAM ratio only changes the diagnostic label near a tie. The floor uses
the full tiled requirement. `T_stage_l2_recurrent_us` models cached repeated
parameter reads; `phase_report` asks whether the whole working set fits in L2.
Memory hierarchy ceilings are distinct (see
[Nsight Compute](https://docs.nvidia.com/nsight-compute/ComputeTriage/)).
Hot fractions and stage ratios are configurable model assumptions.

## Stage replay measurement (2026-12-22)

This compares two **current** host APIs on the same captured stages, separately
from historical DAG benchmarks. On this Linux x86-64 CPU guest, CPython
3.13.5, CPU PyTorch 2.16.0 and GCC 14.2 at `-O1`, the full 24-device
loop took a median 1.923 ms of process CPU time per sweep versus 0.610 ms
for one `reports_from_dag` batch. The median of paired ratios was 3.37×.
These are analyzer costs, not modeled GPU latencies. A scalar loop repeats
host data projection and metadata preparation; the batch shares those steps
and returns independently editable report collections.

Reproduce with one OpenMP and MKL thread, using the imports above and the following:

```python
from statistics import median
from time import process_time_ns
from proofline import GPU, report_from_dag

stack: nn.Module = nn.Sequential(*[
    nn.Sequential(nn.Linear(512, 2048, device="meta"), nn.GELU(),
                  nn.Linear(2048, 512, device="meta"))
    for _ in range(24)
])
captured: TraceResult = trace_torch_module(stack, (8, 256, 512), dtype="bf16")
targets: list[GPU] = [GPU_PRESETS[k] for k in ("v100", "h100", "h200", "rtx5090_measured")] * 6
reference: list[dict[str, Any]] = [report_from_dag(captured, gpu) for gpu in targets]
assert reference[0]["n_kernels"] == 72 and reference[0]["n_stages"] == 48
assert reports_from_dag(captured, targets) == reference

pairs: list[tuple[int, int]] = []
for i in range(24):
    times: list[int] = [0, 0]
    for batch in (i % 2, (i + 1) % 2):
        start: int = process_time_ns()
        for _ in range(20):
            if batch:
                reports_from_dag(captured, targets)
            else:
                [report_from_dag(captured, gpu) for gpu in targets]
        times[batch] = (process_time_ns() - start) // 20
    pairs.append((times[0], times[1]))
print(median(a / b for a, b in pairs))
```

## Define a new graph family

An [OperatorRecipe](../cpp/include/proofline/performance/recipes.hpp) binds
named assignments and stage formulas once into positional tapes.
`variables(inputs)` evaluates aggregates without expanding stages;
`instantiate(inputs)` expands repeats, joins, gradients and tiled-I/O costs
in native code. `RecipeGraph::compile()` produces a graph plan. The
(template, iteration) origin pairs let Python reconstruct editable records
and labels. `AttentionAccounting` binds the same named work convention for
traced and inferred calls.

For a named operator, `dag_from_op` binds the same native recipe with
`OperatorRecipe::project(constraints, format, backward_ratio, overrides)`.
This also accepts per-call geometry from an operator selected in a saved
program. The machine supplies both storage widths and the fast-memory budget.
A GEMM stores its right operand once by default, while the two activations
scale with batch. A linked operator can put the parameter on either side or
use two activations. Repeated reads of one allocation contribute to traffic
separately. The editable DAG retains these roles for cache-tier evaluation.

```python
from proofline import compile_constraints, dag_from_op

machine = compile_constraints("h100", config={
    "catalogs": {"formats": {"w4a16": {"storage_bytes": 0.75, "aliases": ["ice4"]}}}
})
product = dag_from_op("gemm", machine, dtype="ice4", M=32, K=64, N=128)
assert product.param_bytes == 6144
assert product.nodes[0].Q_fwd == 4096 + 6144 + 8192
```

For `sdpa`, `N` counts queries and `N_kv` defaults to `N`. Set `N_kv`
independently for cross-attention or cached decode. With `causal=True`,
`bottom_right=True` selects decode alignment; the default aligns the first
query and key.

An entry in [graph_ops](../proofline/config/data/graph_ops.json) can describe
either an aggregate cost (`let.work`, `let.traffic`, optional `let.steps`) or
an explicit graph. The following example defines two parallel branches,
a repeated refinement and a join. Save as `branches.toml`:

```toml
[catalogs.graph_ops.branches]
parameters = { rows = 128, width = 256, iterations = 2 }
let = { n = "rows*width", input_bytes = "n*element_bytes", output_bytes = "input_bytes" }
stages = [
  { kind = "project", W_fwd = "3*n", Q_fwd = "2*input_bytes" },
  { kind = "shortcut", W_fwd = "n", Q_fwd = "input_bytes" },
  { kind = "refine", repeat = "iterations", after = ["project"], W_fwd = "n*(i+1)", Q_fwd = "2*input_bytes", W_bwd_dx = "2*W_fwd" },
  { kind = "join", after = ["shortcut", "refine"], W_fwd = "n", Q_fwd = "3*input_bytes" }
]
```

```python
from proofline import GPU_PRESETS, ComputeDAG, compile_dag, dag_from_op, use_config

with use_config("branches.toml"):
    dag: ComputeDAG = dag_from_op("branches", rows=512)
assert compile_dag(dag).estimate(GPU_PRESETS["h100"], "forward").steps == 4
```

- `parameters` provides defaults; `let` derives other values. Expressions can
  reference other variables by name, including later declarations. They are
  compiled to the [numeric VM](expressions.md). Built-in variables include
  `element_bytes` (activation width), `weight_bytes` (parameter width),
  `fast_bytes`, and `sdpa_backward_ratio`. A pre-existing local declaration
  of `weight_bytes` still takes precedence. The uniform-width aggregate
  frontend binds both widths to the supplied `element_bytes`.
- `name` defaults to `kind`; `after` names predecessor stages. Omission means
  independently ready. Each repeat extends a chain, using the zero-based
  index `i`. Zero iterations preserve incoming edges. `label` accepts
  `$op`, `$i` (stage labels), and parameter or derived names.
- `W_fwd` and `Q_fwd` give FLOPs and bytes. Other numeric fields on
  `OpNode` can reference these values. `Q_hk_fwd` takes an expression or a
  native tiled I/O operation: `{gemm = ["M","N","K","B"]}` or
  `{sdpa = ["B*H","Nq","Nkv","D","causal"]}`.
- `input_bytes`, `param_bytes`, `output_bytes` describe the external boundary.
  A standalone stage with no explicit boundary counts its traffic once.
  Supply the boundary for multi-stage graphs so internal traffic is distinct.
  Backward work and bytes default to zero. Set the derivative and traffic
  fields explicitly when using a custom training model.

## Local equivalence and timing

On 2026-12-22, Linux x86-64, CPython 3.13.5, PyTorch 2.16.0+cpu, GCC 14,
single-threaded BLAS/OpenMP, compared against `29fd769`. Median process CPU
time over seven repetitions; graph construction and tracing are outside the
timed region. Measurements are host analysis time, not accelerator execution.

| Workload | Original | Native one-shot | Reusing plan or trace |
|---|---:|---:|---:|
| 24 TransformerBlock layers, 264 nodes, 15 reports (30 batches per repetition) | 18.235 ms | 8.719 ms | 0.258 ms |
| 32 tied TransformerBlock layers, 224 stages, one report (200 calls per repetition) | 550.29 µs | — | 132.81 µs |

Both use `examples.quickstart_models.TransformerBlock` at shape `(1,256,512)`
in BF16. The first runs all three phases across H100, H200, V100, calibrated
RTX 5090 and calibrated Apple M4 Pro profiles; the second replays a captured
stage summary on the calibrated RTX 5090. The comparison covered 27,750 DAG
report fields across 1,110 reports (64 seeded graph shapes, nine analytical
cases and the 24-layer model), plus 2,136 stage report values across BF16,
FP32, W4A16 and INT4. Numeric comparisons used absolute and relative tolerances
of `1e-12`. See [the integrated benchmark](performance.md) and
[native graph tests](../cpp/tests/performance/graph.cpp) for related workloads.
