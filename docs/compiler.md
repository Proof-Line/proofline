# Compiler: from rewrite policy to executable graphs

The transformation context owns algebraic and regional decisions. A host
adapter translates PyTorch objects into observations on a
[semantic region](../cpp/include/proofline/semantics/region.hpp). The
[native planner](../cpp/include/proofline/transformation/rewrites.hpp)
receives that snapshot and the symbol table of operator traits. It
returns edits against stable region IDs. The host retains framework
objects, weights and source locations and can render a graph or an
explanation without re-solving the optimization.

| Request | Native decision | Host responsibility |
|---|---|---|
| Canonical cost graph | [Canonical plan](../cpp/include/proofline/transformation/canonical.hpp): live roots, attention, inference normalization, product forests and projection groups | Capture ATen effects and publish editable OpNode metadata. |
| Analytical alternatives | [Alternatives](../cpp/include/proofline/transformation/alternatives.hpp): enumerate products, shared projections, convolution variants and training recomputation | Project domain results to the existing reports and symbolic solver. |
| FX execution | [Rewrite plan](../cpp/include/proofline/transformation/rewrites.hpp): value reuse, folding, reassociation, projection packing and observable outputs | Bind concrete module state and replace FX uses. |
| Source editing | [Site policy](../cpp/include/proofline/transformation/edit_policy.hpp): check the numerical contract, rank a product or projection, select compatible source spans | Resolve AST expressions and state, insert runtime guards and emit reviewable code. |

An analytical alternative describes a cost opportunity. An executable edit
also needs legal operands, mode, state, effects and a materializable backend.
Both consumers share [identity algebra](../cpp/include/proofline/transformation/identities.hpp),
[projection grouping](../cpp/include/proofline/transformation/projections.hpp)
and the [ordered product solver](../cpp/include/proofline/compiler.hpp) where
those contracts agree.

## Compile two saved images

Save a program once, then specialize its entry on a machine that has only
the two JSON files. The first two commands below read the authoring
environment. The next three consume just the images.

```sh
proofline source compile examples/source_ir -o build/projection.json
proofline constraints --gpu h100 -o build/machine.json

proofline compile --from ir build/projection.json --constraints build/machine.json \
  --entry Projection --input x=B,16:fp32 --batch-size 256 --dtype fp32 \
  --emit-source build/portable --emit-kernels build/starters --json
proofline optimize --from ir build/projection.json --constraints build/machine.json \
  --entry Projection --input x=B,16:fp32 --batch-size 256 --dtype fp32 --depth kernel --json
proofline blueprint --from ir build/projection.json --constraints build/machine.json \
  --entry Projection --input x=B,16:fp32 --batch-size 256 --dtype fp32 --backward --json
```

The same `SemanticInput` works across the SDK. With the saved input shape
`["B", 16]`, changing `batch_size` specializes the row count. The other
query axes are `prompt_len` for `T` and `context_len` for `S` (defaults to `T`).

```python
from pathlib import Path
from proofline import Engine, SemanticInput, load_constraints

model = SemanticInput(
    Path("build/projection.json"), entry="Projection",
    inputs={"x": {"shape": ["B", 16], "dtype": "fp32"}},
)
engine = Engine(load_constraints("build/machine.json"), dtype="fp32")
plan = engine.compile(model, batch_size=256)
analysis = engine.optimize(model, batch_size=256, depth="kernel")
training = engine.blueprint(model, batch_size=256, include_backward=True)
assert plan["constraint_revision"] == analysis["source_plan"]["constraint_revision"]
assert plan["semantic_revision"] == training["semantic_revision"]
```

For `proofline_compile`, `proofline_optimize` or `proofline_blueprint` over MCP,
send the image or its bare `program` as `target`, the physical image as
`constraints`, and the same `entry`, `inputs`, `batch_size` and `dtype`.
The analytical optimizer includes the compiler's `source_plan` even when
emitting files. The graph plan and source plan serve distinct purposes:
a favorable cost estimate leaves numerical parity unmeasured.

A [callable source plan](source-export.md#reuse-a-saved-lexical-program)
adds the live state necessary to guard a replacement. A captured path
supplies observations for graph optimization and blueprints; the source
plan uses the lexical program so untaken branches survive publication.

### Choose the artifact

* **Executable tensor package:** `--emit-source DIR` without a checkout emits
  `__init__.py` and `proofline.json`. Call
  `run_fused_module(state, *args)` with a mapping of named tensors (or a live
  module) and arguments in `input_order`. The manifest names inputs, state,
  shapes, formats and buffers. Weights stay external; shared storage needs one
  binding. The package expects unpacked tensors of the indicated PyTorch
  types. For a packed physical layout such as W4A16, `dtype` names the
  modeled format while `reference_dtype` gives the floating execution type. Python uses PyTorch operations. `--backend triton` and `auto` also
  emit `_triton.py`. Under `--semantics numerical`, eligible CUDA tensors
  with the linked shapes and dtypes run fused kernels. CPU calls, gradients,
  missing Triton, and signatures outside the specialization use the PyTorch
  implementation. Exact and algebraic packages retain eager rounding.
* **Kernel starters:** `--emit-kernels DIR` writes Triton sources, or CUDA
  with `--backend cuda`. `kernels.json` maps each selected implementation
  to every site ID, source term and visit count. Check each schedule's
  `status` and `file`: an unplaced operation carries its reason. A decoder
  image describes shapes and repeated work, so use this output for decoders.
* **Editable project:** keep the full image and supply the matching checkout
  with `--project-root`. Publication uses the
  [native source editor](source-deployment.md), with the original entry,
  state ownership and control flow. For the package above, the saved paths
  start with `source_ir/`; the root is `examples`:

```sh
proofline compile --from ir build/projection.json --constraints build/machine.json \
  --entry Projection --input x=256,16:fp32 --semantics algebraic \
  --objective memory --project-root examples --emit-source build/edited --emit-patch build/edits.patch
```

## Inspect and materialize an FX plan

```python
import torch
from torch import fx, nn
from torch.fx.passes.shape_prop import ShapeProp
from proofline.compiler.fx_rewrites import optimize_fx_module, plan_fx_rewrites

class Chain(nn.Module):
    def __init__(self) -> None:
        super().__init__()
        self.b = nn.Parameter(torch.randn(16, 256))
        self.c = nn.Parameter(torch.randn(256, 16))

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return (x @ self.b) @ self.c

torch.manual_seed(7)
model = Chain()
x = torch.randn(256, 16)
gm = fx.symbolic_trace(model)
ShapeProp(gm).propagate(x)
edit, = plan_fx_rewrites(gm, semantics="algebraic")
assert edit.steps == ((1, 2), (0, 3))
assert (edit.original_work, edit.replacement_work) == (4194304, 262144)
optimized, counters = optimize_fx_module(model, x)
torch.testing.assert_close(optimized(x), model(x), atol=1e-4, rtol=1e-4)
```

The inspector consumes existing metadata without executing the model. Its
default exact policy admits pure expression reuse; the legacy optimizer
defaults to algebraic evaluation. Reassociation preserves real arithmetic
and can change rounding. Numerical mode allows algebraic edits, with
tolerance evidence collected separately. An FX result is a detached,
shape-specific evaluation snapshot. Its shape probe uses independent inputs,
parameters and buffers: even evaluation-mode operations such as embedding
renormalization can update weights. Ordinary dense tensor views retain their
storage relationships within a snapshot, including conjugate and negative
views. These are lazy value transformations: writing a complex buffer
also changes the imaginary part read through its conjugate. Materializing
the transformed value during copying would sever that link.
By contrast, generated Triton launchers must resolve lazy signs on their
read-only operands just before passing raw pointers. This can require a
temporary copy even for contiguous inputs. It is not general complex
arithmetic support in Triton.
Before switching modes or probing, capture checks both directions:
a copy must not retain source state, and it must not split or merge
tensor objects or storage groups. Capture checks copies against the
source, not just against another copy. It compares scalar configuration,
Python object ties and the bytes of each dense CPU or CUDA storage before
casting, so a copy that silently resets a weight cannot become its own
reference. Copy hooks themselves must be trusted and side-effect free.
Capture also rejects distinct CPU or CUDA
storage wrappers with overlapping byte ranges (for example, two calls
to `torch.frombuffer` on the same array). Use views of one base tensor
instead. Example inputs must not alias module state: the evaluation
snapshot and its operands are independent copies. Repeated input
arguments retain object identity in probes. Python `is` cannot dispatch
on an FX proxy. If the same tensor appears twice, capture also traces
with the corresponding proxies tied. It rejects a difference in operations,
arguments, effects or outputs before optimization, even when numerical
verification is off. A normal `x + y` keeps both argument slots. Distinct
views of one storage are not the same object. For both repeated objects
and distinct views, the planner keeps separate input slots but shares
storage versions. For example, if a write to `y` can affect `x`, a prior
`saved = x + 0` must remain a snapshot when used after that write. The
graph keeps only storage group numbers, not examples or data pointers.
As with shapes, capture
checks the supplied pattern, not all future alias combinations: recapture
when changing which arguments are tied.

Discovery and Forge decline a CPU probe if device or FP32 conversion would
split aliases or change view geometry. Live capture accepts trainable parameters but rejects existing
`.grad` on model tensors, inputs and their view bases **before** making
snapshots. Otherwise both sides of a verification could lose the same
gradient. Use a separate model with empty gradients for inference.
The same preflight rejects forward AD tangents, gradient dtype overrides
and registered tensor hooks (including post-accumulation hooks). Detaching
would drop them even under `no_grad`. An empty hook registry after loading
a checkpoint is fine for arithmetic; inspecting the registry itself or
the autograd output number is not supported.
Use ordinary tensors created outside `torch.inference_mode()` for both
state and inputs. Inference tensors have no version counter, and copying
them as ordinary tensors can reverse a `torch.is_inference` branch. Live
capture refuses them before tracing. `torch.no_grad()` does not give
ordinary tensors this restriction. FX
also declines reads of `.grad`, `.grad_fn`, `.is_leaf`, `.retains_grad`,
`._version`, `._is_view()` or `._base`: neither autograd history nor the
initial version counter is part of a detached inference snapshot.
Live validation also rejects raw storage handles and queries about
allocation properties such as `is_shared()` and `is_pinned()`. Copying
preserves tensor values and storage ties, not the backing allocator.
Supply materialized tensors, not custom subclasses, functional or
functorch wrappers, implicit zero tensors or lazy copy-on-write clones.
Some wrappers have no readable storage; requesting a mutable pointer
can itself change a lazy clone before any operation runs.
The eager probe checks history and view reads even when a Python branch
like `torch.is_tensor(x)` bypasses the tracing proxy. Probes retain the
`requires_grad` flag, Parameter type and Buffer registration without
retaining autograd history. Do not branch on
symbolic metadata with Python identity tests such as
`x.dtype is torch.float32`. They bypass FX. Capture rejects metadata
reads with no recorded consumer, even if the read was just redundant.
This is not a general detector of Python control flow.

Before optimizing or lowering a live trace, Proofline runs the original
and the **unoptimized** FX forward on separate private copies with the
same RNG state. This catches paths that bypass symbolic dispatch, such
as a write inside `if torch.is_tensor(x)`. The check compares inputs,
module bindings, storage contents, version deltas, aliases, output
structure and RNG transitions. It applies even in exact mode or with
Forge's optional grouped numerical verification turned off. Discovery
also checks source and final candidate purity independently.
These extra forward calls and storage comparisons cost time and memory.
They check the supplied inference example under `no_grad`, not every
possible input, future state, Python branch or external side effect.
As with shape propagation, only run trusted models.

Keep custom Python
attributes on the module, not the tensor or its underlying storage. A
byte-for-byte copy does not preserve attributes on a storage object.
Tensor snapshots allow standard
`nn.Buffer` registration flags but refuse arbitrary attached state.
Keep Enum members and Enum classes out of the copied state, including
class defaults. Deep copying a member returns the same singleton, so even
a first attribute assignment would affect the original model. Store an
ordinary immutable value (such as a mode string) instead. Mutable class
defaults, including helper instances, tensors, bound receivers and
containers inherited from a base class, also belong to the class rather
than the copied model. Method argument defaults are shared too. Initialize
mutable state on each instance instead. Store data, not a writable class
object, even when its initial fields are all scalars.

Live capture also declines
modules with call hooks, instance-level forward overrides or custom call
wrappers: tracing the class forward can skip hooks, while shape propagation
can run hook closures on behalf of the caller. Inspecting an existing graph
still treats such calls as opaque.

Branches on fixed buffer geometry
(`shape`, `size`, `ndim`, `dim`, `numel`) can specialize. Keep this geometry
fixed across calls. Capture checks the storage lineage of specialized
buffers, including operations that may return their input. For example,
`self.count.zero_().transpose_(0, 1)` can change the next call’s shape;
this is rejected, as are potentially resizing `out=` destinations on the
same storage. A disabled dropout, a dropout of an empty tensor or an
element returned by a bulk in-place update may still refer to that buffer.
Transposing an independent clone does not change the buffer.
In-place tensor updates such as `self.count.copy_(value)` and augmented
arithmetic on a local tensor alias (`v = self.count; v += 1`) or input
are runtime writes. They update the original tensor even when the result
is not used. Matrix `@=` still allocates, and arithmetic on symbolic
dimensions such as `n = x.size(0); n += 1` does not write the input.
Assigning back to an attribute or index (`self.count += 1` or
`x[i] += 1`) has an extra writeback step and is rejected.
Replacing the binding
(`self.count = value`) is different: it can break aliases and change what
an earlier read observes. Capture rejects assignments to registered
buffers, parameters and submodules, including non-persistent and nested
state. It checks ordinary Python attributes and slots, and follows nested
dictionaries, sequences, sets and deques, including cycles and shared
children. A stored callable may refer back to the caller: for example,
copying `self.take = self.history.pop` does not rebind the built-in method
to the private list. Capture checks receivers, partial arguments and
stored function captures before tracing and rejects shared mutable state.
Read-only configuration is fine. A persistent change like
`self.state["count"] += 1` would run only at trace time and is rejected
even if the first output matches or numerical verification is disabled.
A private iterator, random generator or opaque mutable payload (for
example, a NumPy array) stored on a module cannot be tracked this way.
Capture rejects it before executing the model. Pass tensor state through
registered buffers and keep external sampling outside the traced call.
Capture does not silently turn a replacement into a copy. Access parameters and buffers
through their module attributes, not by computing on concrete tensors
obtained from registry iteration. Capture rejects these untraced tensor
operations, including concrete metadata reads through aliases. Symbolic
property reads such as `shape` on intermediate tensors happen before later
writes, not when the property is first used. Tensor `_version` counters
are not portable across copies; reading them, or assigning to properties
such as `.data`, is unsupported.

A temporary tensor must not become a persistent buffer. The tracer records
common factories such as `torch.zeros`, `torch.ones`, `torch.full`,
`torch.arange` and `torch.tensor` as runtime allocations. If FX would instead
create a private tensor slot not present on the model, capture fails:
register persistent tensor state on the model explicitly. This also keeps
live launchers from requesting trace-only state.

The tracer records random factories such as
`torch.rand(self.count.shape)` even with no symbolic operands: the draw and
a subsequent buffer write must happen at runtime, including after FX
deserialization. Unused draws also advance the stream. Unsupported concrete
seeded ATen operations, explicit private generators on these factories,
detected changes to the default CPU or Python random state during tracing,
and untraceable branches on buffer **values** raise `TraceError` rather
than silently freezing one execution. FX is not a sandbox for external
state, custom generators or arbitrary Python side effects. Use the
[source exporter](source-export.md) for runtime specialization and a
loadable replacement with live parameters.

For native callers, `transformation::rewrites::plan_rewrites` operates on a
single region and its traits in topological order. Operator signatures intern
the operator and literal argument structure; value IDs are compared separately
after substitution. Reads across writes, opaque calls and RNG transitions
belong to distinct epochs. Observed outputs and escaping views keep their
storage identity; side effects remain live even without explicit data users.
Implicit module reads are tracked separately from positional operands.
The region versions explicit and implicit accesses to the same storage
together, even when the first access precedes a parameter lookup. Packing
and folding must not freeze weights or running statistics that can change
during execution. Host observations such as `data_ptr()` protect the
observed storage (including views) from merging.
Algebraic identities preserve layout requirements, including the validity of
downstream views. Packing bases its copy decisions on consumers **after**
substitution, so an eliminated identity cannot hide a stride observation.
These conditions matter because [FX dead-code removal](https://docs.pytorch.org/docs/2.16/fx.html#torch.fx.Graph.eliminate_dead_code)
relies on supplied effect knowledge.

The [source-site planner](../proofline/compiler/source_plans.py) compares
actual source product trees against the configured objective. Projection
planning includes per-call parameter packing, optional output copies,
device throughput, bandwidth and eager launch cost. Cold packing for a
cached implementation is a separate setup expense. Selection uses weighted
interval scheduling over half-open byte ranges in one source revision;
equal scores keep the earlier finishing set. A source rewrite is a scoped
modeling decision, independent of streamed accelerator measurements.

For profiled matrix chains the native planner first combines repeated
input shapes, then evaluates each distinct shape under the same policy.
The budget buys the largest positive values of
`profile_weight × (score_before − score_after)`; a zero-weight, incompatible
or already optimal shape consumes no slot. The emitted guards check the
selected shapes in frequency order, falling back to the original expression
for every other input. For example, with `max_variants=1` for the chain
above, ten observations of [1,16] and one of [256,16] select [256,16].
The first shape is already optimal; the second saves 3,932,160 units at
zero write cost. The plan retains the scores, weighted gain and reasons
for skipped choices. [Executable examples](../tests/compiler/test_native_rewrites.py)
exercise repeated observations, zero budget, changing shapes and a nonzero
write penalty.

## One product, two policies

In `proofline.toml`, add a profile alongside the shipped
[rewrite catalog](../proofline/config/data/rewrites.json):

```toml
[catalogs.rewrites.compact]
extends = "default"
write_cost = 10.0

[catalogs.rewrites.no_algebra]
extends = "default"
enabled = ["cse", "shared_input"]
```

```python
from proofline import ChainPlan, plan_matrix_chain

plan: ChainPlan = plan_matrix_chain((1, 2, 8, 2), rewrite_policy="compact")
print(plan.work, plan.written_elements, plan.steps)
# 72.0 6.0 [(1, 2), (0, 3)]
```

For input matrices A, B and C, start with slots `[A, B, C]`. The first
instruction appends B @ C as slot 3; the second appends A @ slot 3. The last
slot holds the result. Single-factor and empty-dimension matrices are valid.

| Policy | Product | Arithmetic work | Elements written | Score |
|---|---|---:|---:|---:|
| Default, cost 0 | (AB)C | 64 | 10 | 64 |
| Compact, cost 10 | A(BC) | 72 | 6 | 132 |

Under the compact policy (AB)C would cost 164. The penalty is a strategy
weight in units of work per result element, **not** a prediction that every
intermediate reaches HBM. Work remains separately reportable. Both alternatives
include the same final output. On each interval the native solver computes
the minimum of child scores plus contraction work plus the current output
charge. It resolves ties by the first split. The contraction uses the
[formula catalog](../proofline/config/data/work_models.json) shared with ATen
tracing, linked to the ordered `macs, factor, adds` frame. For real pure matrix
products the last two values are 1 and 0, and MACs include the batch count.

The [Python pass policy](../proofline/compiler/rewrite_policy.py) is scoped to
the loaded configuration. Use the same `rewrite_policy=` name in
`trace_canonical_dag`, `canonicalize_dag`, `canonical_report`,
`enumerate_rewrite_candidates`, and `optimize_fx_module`. To select one
for all callers, including CLI commands:

```toml
[defaults.pipeline]
rewrites = "compact"
canonical_dtype = "fp32"

[defaults.optimize]
gpu = "h200"
depth = "graph"
max_regs = 88
```

The `canonical_dtype` convention preserves FP32 for direct canonical tracing
when no dtype is supplied. The optimization entry point, like the CLI, resolves
`defaults.optimize` over `defaults.analysis` and passes the effective dtype
to both raw and canonical traces. Explicit arguments take precedence.
Pass names in `enabled` select supported
transformations; the compiler owns the dependency order. A pre-canonicalized
graph records its policy and contains the transformed nodes. Start from the
original graph to compare policies. The direct `plan_matrix_chain` API
explicitly requests a solve even if a policy disables automatic reassociation.

## Boundaries and invariants

- [Value numbering](../proofline/compiler/value_numbering.py) gives tensors
  stable identities and records dynamic assumptions. A failed trace preserves
  the prefix for diagnosis; bounds and candidate enumeration require a complete graph.
- [Canonical passes](../proofline/compiler/canonical_passes.py) and
  [executable FX rewrites](../proofline/compiler/fx_rewrites.py) keep operand
  order, model outputs and shared results as graph boundaries. Each submits
  a whole region and native planning extracts single-use products. FX applies a
  plan on strict improvement; algebraic candidate reporting applies
  `candidate_min_gain` as a relative threshold. A changed parenthesization
  preserves real arithmetic, with usual floating-point rounding differences.
  The algebraic traits in a profile are semantic assertions, not a way to
  establish purity for an arbitrary operator.
- [Fusion](fusion.md) prices regions and activation lifetimes.
  [Optimizer plans](optimizer.md) compare feasible timelines. [Launch and tuning](forge.md)
  turn decisions into candidates, generated code and calibration experiments.
- For the design rationale compare [MLIR canonicalization](https://mlir.llvm.org/docs/Canonicalization/)
  on keeping correctness independent of optional passes, and
  [Barthels et al.](https://arxiv.org/abs/1804.04021) on varying cost objectives in
  matrix-chain compilation. Here the exact interval search assumes additive
  local costs and fixed output dimensions.

## Measurement

FX integration probe, 2026-12-22, CPython 3.13.5, CPU PyTorch, GCC 14
development build (`-O1`). A model repeated eight blocks over FP32
`[128,64]`: add zeros and multiply by ones, sum four calls to three
shared-input 64×64 bias-free linear modules (one repeated), then apply
a 64×256 and 256×64 matrix pair. Seed 7, one Torch thread and one pinned
logical CPU, both implementations using the same installed native library.
Two one-call pilots were noisy enough to reverse the ranking on this busy
host. After one warm batch, alternate FX adapters from 6b2409a and this
revision in 24 pairs of six calls under no-grad with cyclic collection
outside timed batches. Median process CPU milliseconds per call [Q1, Q3]
for capture + plan + materialization: 40.01 [38.21, 42.71] before and
35.59 [33.95, 38.61] after. The new adapter won 22/24 pairs (median
paired ratio 1.10×). Its pipeline consumes one ShapeProp result across
all passes; profiling the baseline showed two shape propagations here.
Plan inspection on the already shape-propagated 108-node FX graph took
3.21 [2.96, 3.65] including host conversion (60 calls/batch). Both adapters
passed output comparison and returned
16 identities, 8 expression reuses, 8 reassociations and 8 packs.
This isolates the adapter change, rather than comparing release builds
or timing accelerator execution.

Separate analytical probe on the same host, pinned to logical CPU 10,
compared 6b2409a against the integration build. Each input DAG had 32
sets of three [64,1024] × [1024,256] projections followed by a join
(128 nodes in total), H100 target, one warmup, 20 batches of 50 calls
to `canonicalize_dag` with cyclic GC disabled. Median process CPU
milliseconds per call were 1.959 → 1.181 with shared inputs, and
1.428 → 1.166 with packing disabled via the linear trait. Both probes
ran alongside other builds and measure the analyzer only.

On 2026-12-22, Linux x86-64, CPython 3.13.5, GCC 14 Release, the public
`canonicalize_dag` call was measured against checkout `29fd769` in the same
process. Each run used an H100 preset and a BF16 graph of single-use, unbiased
`mm` nodes with 512 rows, batch 1, and matrix dimensions cycling through
4096, 32, 512, 16, 2048 and 64 after the initial 512. Each node used
`2*M*K*N` FLOPs and `2*(M*K+K*N+M*N)` bytes. The collapsed graphs agreed
on work, traffic, tiled traffic and step count. Numbers are median host process
CPU microseconds per call, nine alternating batches, excluding model tracing.

| Factors | Calls/batch | Original | Native-backed |
|---:|---:|---:|---:|
| 3 | 500 | 57.37 | 57.73 |
| 8 | 300 | 149.05 | 96.71 |
| 24 | 50 | 1,098.19 | 237.82 |
| 64 | 10 | 16,739.42 | 909.09 |

Short chains are dominated by graph conversion and reporting. Longer adapter
chains reuse many dimensions. The solver caches only reached triples within
one solve, when their storage fits the quadratic DP space bound. A 64-factor
native-only comparison changed from 1,733 to 209 µs under this policy.
The [executable scenarios](../tests/compiler/test_product_policy.py) compare
against exhaustive parenthesization for small inputs and execute FX outputs
under independent policy scopes.

## Source export

[From a performance diagnosis to an editable PyTorch program](source-export.md)
connects executable FX rewrites to reviewable patches and standalone packages.
It specifies the CLI, source mapping, checkpoint and training
contracts, backend selection and replay evidence. The
[conditional projection](../examples/source_export.py) combines a
shape-dependent matrix rewrite and a guarded pointwise GPU kernel.
