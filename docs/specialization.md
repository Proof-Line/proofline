# Guarded GPU regions

[Source export](source-export.md) preserves the user's control flow. A branch
chooses **what** to compute. A dispatch table inside its arm chooses **how**.
A scalar observed during tracing is never substituted for a live predicate.

## Try it

The [example](../examples/source_export.py) branches on `x.sum().item()`.
The positive arm can fuse add, ReLU and multiply. The negative arm has a
matrix chain whose best order depends on the input. Preserve the sum and
the host synchronization already present in this program.

```bash
proofline compile examples/source_export.py:DynamicProjection \
  --input 256,16 --gpu h100 --dtype fp32 --backend triton \
  --semantics algebraic --specialize hybrid --emit-source optimized
```

A generated helper beside the model contains the kernels, launchers, guard
tables, reference dispatch and counters. PyTorch is required; the analyzer
is a build-time dependency. For generated code install a matching Triton or,
for `--backend cuda`, the NVIDIA CUDA Python bindings (`cuda-bindings`) with
NVRTC and the CUDA driver. CUDA source is embedded and compiled by NVRTC
for the actual device. An unsupported input or missing backend routes to
the original expression before launching. A launch failure propagates.

To replay the live dispatcher on CPU, use FP32 inputs and a plan compiled
for FP32. Set `TRITON_INTERPRET=1` **before importing Triton**. Counters
report `triton_interpreter` for executed kernels. FP16 and BF16 inputs take
the framework fallback in this dispatcher. Use a device run for timings
and device-specific math intrinsics.

The [Triton interpreter](https://github.com/triton-lang/triton/blob/v3.6.0/python/triton/runtime/interpreter.py)
represents BF16 storage as arrays of unsigned 16-bit integers. The generated
interpreter path decodes each operand into FP32 and applies round-to-nearest,
ties-to-even at every BF16 operation boundary, including the final store.
Interpreted dot products consume decoded operands. Hardware JIT compilation
uses the native casts and dot operand types. On a seeded 31×37 tensor pair,
interpreting `relu((x + y) * x)` with truncating casts changed 519 of 1,147
BF16 elements relative to PyTorch; explicit rounding matched all 1,147.

```python
import torch
import proofline as pl
from examples.source_export import DynamicProjection

model = DynamicProjection().eval()
example = torch.ones(256, 16)
candidate = pl.compile(model, example, target="h100", dtype="fp32",
                       backend="triton", semantics="algebraic", specialize="hybrid")
with torch.no_grad():
    for x in (example, -example):
        torch.testing.assert_close(candidate(x), model(x), atol=1e-4, rtol=1e-4)
print(candidate.forward.proofline_dispatch_stats())
```

With a CPU reference run, expect `reference:device`. With CUDA tensors on
a supported device, look for `triton:static:...` or `cuda:static:...`. When
comparing shape mixes, reset counters with
`candidate.forward.reset_proofline_dispatch_stats()`; this preserves warm
launches and admission history. Stats belong to the emitted module, shared
by its instances. No GPU synchronization is added to record hits.

## Which provider runs a live region?

`proofline compile`, `plan_source`, and `CapturedProgram.optimize` share one
[live policy](../cpp/src/application/engine.cpp). The default `python`
performs portable rewrites. With `--backend auto`, the compiler keeps
framework matrix products, including `nn.Linear` with an activation. It
also keeps standalone pointwise calls, softmax, LayerNorm and RMSNorm.
A handwritten RMS expression keeps its original PyTorch operations on
this path. A multi-operation pointwise region or a reduction with a fused
input such as `softmax(x + y)` can still earn a generated Triton launch.

For a library-covered operation, each positive-weight observation sharing
a dispatch shape must supply paired `reference_us` and `kernel_us` to
replace the framework on that key. The measured candidate must fit the
target and win after setup and dispatch. Other shapes keep the framework,
including unseen shapes under dynamic dispatch. An explicit `triton` or
`cuda` request instead permits model-based specialization and generic
buckets under the requested dispatch policy.

Read `requested_backend` and `selected_provider` on automatic specialization
decisions. `backend` names the prospective emitter. A `selected_provider`
of `torch` means the original expression runs directly. See the [live policy
examples](../tests/specialization/test_library_first.py). The [static source
compiler](source-deployment.md) also recognizes whole named patterns.

## What is eligible?

- **Exact** permits pure pointwise arithmetic including add, subtract,
  multiply, square, correctly rounded square root, negation, absolute value,
  minimum, maximum, ReLU, ReLU6, Hardswish, Hardsigmoid, comparisons and selection.
  The emitters preserve intermediate storage rounding. Exact FP16/BF16
  selection also checks scalar representability. The contract is numerical,
  not a guarantee of matching NaN payload bits.
- **Algebraic** also permits reduction reassociation: last-axis softmax,
  RMSNorm with optional learned scale, LayerNorm with independent scale
  and shift, and matrix products or linear projections with optional bias
  and epilogue. Matrix launchers accept `[..., K]` against one shared
  rank-two factor: `[K]` yields `[N]` and `[B, T, K]` yields `[B, T, N]`.
  A target-bound row can span several chunks in the same thread block.
  The manifest distinguishes logical width from physical chunk size.
- **Numerical** also admits division and elementary functions, including
  SiLU, GELU, exponentials and trigonometric operations. Compare against
  the original implementation at the requested precision and workload.

The [scalar instruction set](../cpp/src/kernels/opcodes.hpp) distinguishes
[GELU's two formulas](https://docs.pytorch.org/docs/2.11/generated/torch.nn.GELU.html):
`gelu` uses erf and `gelu_tanh` uses tanh of a cubic. Both GPU emitters
use [one scalar algebra](../cpp/src/kernels/scalar_expression.hpp) for
pointwise kernels, tiled producers and matrix epilogues. Each instruction
rounds once at its output. In particular, a direct
[Hardswish](https://github.com/pytorch/pytorch/blob/v2.11.0/aten/src/ATen/native/cuda/ActivationHardswishKernel.cu)
or [Hardsigmoid](https://github.com/pytorch/pytorch/blob/v2.11.0/aten/src/ATen/native/cuda/ActivationHardsigmoidKernel.cu)
computes its clipped factor in FP32 before scaling by the FP32 reciprocal
of six. The same formula written as a series of tensor operations has
additional rounding points. Those implementations are distinct in exact mode.
Minimum and maximum propagate NaNs and choose the CUDA signs for a
mixed-zero tie (negative and positive respectively).

For normalization the width is the product of the trailing axes in
`normalized_shape`. A `[B, T, H, D]` input normalized over `[H, D]`
produces `B*T` rows, each with `H*D` elements. The CUDA and Triton
emitters use FP32 reductions and apply affine parameters in FP32 before
the output cast. [LayerNorm](https://docs.pytorch.org/docs/2.11/generated/torch.nn.LayerNorm.html)
centers before squaring and divides by the logical width, excluding any
masked lanes. RMSNorm uses the uncentered second moment. Each output
element keeps its original logical index, including for strided inputs
described by a fixed address map. An explicit `eps` read at execution
is a trailing FP32 launch argument on either backend, independent of
the compiled geometry. A warmed CUDA launch refreshes that argument
alongside the tensor pointers in thread-local storage. The
[source-export test](../tests/source/test_deploy_runtime.py) changes
both scale and epsilon while reusing the shape.

LayerNorm subtracts the first value in a row before summing it. For
example, a row of 513 copies of the FP32 successor of 1000 produced a
normalized residual of 0.0193 with an unshifted sum and exactly zero
with the shift. A plain row reads its first element directly; a fused
producer shares its computed value across lanes instead of recomputing
the expression. This [standalone regression](../tests/specialization/test_source_backend.py)
also exercises masked suffixes, optional affine parameters and vector inputs.

On 2026-12-25, RTX 3070 Ti Laptop (SM86), PyTorch 2.11.0+cu128,
Triton 3.6.0 and NVRTC 12.8, the unweighted LayerNorm probes compared
these choices on FP32 and FP16 tensors of shape `(512,128)`,
`(2048,512)`, `(512,513)`, `(2048,768)`, `(512,2048)` and `(512,4096)`.
Each sample used two graph replays of 32 kernels; 17 randomized paired
samples per cell measured by CUDA events. Geometric mean ratios of
per-cell median time relative to the unshifted sum:

| First value source | Triton | CUDA |
|---|---:|---:|
| Direct read | 1.004× | 1.012× |
| Previously computed row | 1.070× | 1.058× |

This compares the overhead of the two ways to obtain the shift, not
LayerNorm versus a library implementation. Across the six FP32 shapes,
the worst absolute deviation from a double-precision reference on rows
near 1000 (constant, unit-scale noise or 0.01-scale noise) fell from
0.0193 to below 5e-7 on both backends.

The [source adapter](../proofline/compiler/specialization/capture.py) takes
local, single-result expressions and eligible adjacent single-use bindings.
A plain contiguous operand can broadcast over leading or trailing axes, e.g.
a learned `[1,C,1,1]` scale on NCHW. The dispatcher checks the actual
layout before launch and uses the reference for a mismatched domain.
Inputs must have a common supported device and dtype. Empty tensors,
unsupported strides, missing backend capabilities and hook-sensitive
module calls preserve their reference behavior. In inference mode, an
active gradient request uses the reference path. Training can emit
Triton forward and analytical backward kernels for eligible pointwise,
softmax, RMSNorm and LayerNorm regions with equal-shape data operands.
Matrix products and broadcast prefixes retain their PyTorch backward.

### Follow a logical row through dispatch

For example, consider these residual LayerNorm calls:

```python
F.layer_norm(x + y, x.shape[-1:], w, b)
F.layer_norm(x + y, (3, 8195), w, b)
```

With a contiguous input of shape `(1, 3, 8195)`, the first expression
produces three rows of width 8195. Its last dimension is live: a later
call can use width 17 and a matching pair of affine vectors. The second
expression produces one row of width 24585 and checks both trailing
axes individually. A shape read such as `x.shape[-2:]` keeps both
trailing dimensions live. When the expression uses `w.shape`, the
observed affine rank selects how many trailing axes to normalize;
the dispatcher checks those axes against the current parameters.
A change to the affine rank runs the original call. Each decision records
the literal `normalized_shape` or the live suffix rank `dynamic_axes`.
When RMSNorm omits `eps`, the live path respects the switch from
[storage-type epsilon through PyTorch 2.6](https://github.com/pytorch/pytorch/blob/v2.6.0/aten/src/ATen/native/layer_norm.cpp#L266-L276)
to [FP32 computation-type epsilon in PyTorch 2.7](https://github.com/pytorch/pytorch/blob/v2.7.0/aten/src/ATen/native/layer_norm.cpp#L278-L287)
for FP16, BF16 and FP32. An artifact replayed on the other side of that
version boundary uses its original call.

A target-bound `schedule.buckets` entry covers logical widths through
its inclusive `limit`. The chosen `block` is the physical chunk size;
`warps` describes its team. At width ≤ block the entire row stays
resident. Otherwise that team makes repeated passes over masked chunks,
recomputing the fused prefix. The forward cost model charges these reads
and arithmetic on each pass and reads affine operands on the output pass.
Inspect `schedule.row` (or `schedule.rows` for several observed widths)
for the chunk count, input passes, scratch bytes and modeled residency.
The complete tensor must still fit the launcher's signed indexing domain.
An unbound, portable kernel query retains its 8192-element resident table.

The [live replay](../tests/specialization/test_streaming_rows.py)
constrains a target to one warp per block, checks both generated launch
tables, and compares wide and short Triton paths against PyTorch, including
gradients and a module hook installed after export.

## Selecting variants

`--profile workloads.json` supplies per-region scenarios. This example uses
illustrative timings in microseconds, not benchmark results.

```json
{
  "shapes": [
    {"shape": [2,128], "weight": 4, "reference_us": 8, "kernel_us": 2},
    {"shape": [2,512], "weight": 1, "reference_us": 3, "kernel_us": 4}
  ],
  "dispatch_us": 0.1,
  "setup_us": 1,
  "reuse": 10,
  "max_variants": 2,
  "hot_threshold": 2
}
```

The [native planner](../cpp/src/transformation/specialization.cpp)
normalizes weights, aggregates repeated observations of a shape and ranks
disjoint shape offers by expected savings after setup amortization. It
charges dispatch once. Here the reference costs 7 µs on average. Selecting
only `[2,128]` costs 0.8 × 2 + 0.2 × 3 + 0.1 + 1/10 = 2.4 µs. A known
unprofitable shape remains excluded even when there is a dynamic template.
With no timings, a launch-and-traffic proxy prices fusion opportunity, not
device throughput. Unprofiled zero-gain ties can still emit code for
comparison. Use `"sites": {"14:19": {...}}` for overrides by one-based
source line and zero-based character column. A shape is the region's
leading operand, not necessarily the shape passed to the entire model.

### Fit a launch to observed products

The [live compiler](../cpp/src/application/engine.cpp) passes the workload
and pinned [physical environment](hardware.md) to the launch planner before
pricing a candidate. For `x @ weight`, an observation of `x=[2,16,128]` and
`weight=[128,768]` means $M=32$, $K=128$, $N=768$. Capture also reads the
logical output width from a transposed right operand or a registered
`nn.Linear.weight` of shape `[768,128]`. These are workload observations;
the launcher checks current operands each time it runs.

For example, the following profile describes two widths behind **one**
left-shape dispatch key. The planner accounts for both when choosing
geometry and aggregating expected savings.

```json
{
  "shapes": [
    {"shape": [2,16,128], "output_columns": 768, "weight": 4},
    {"shape": [2,16,128], "output_columns": 128, "weight": 1}
  ]
}
```

An explicit `output_columns` takes precedence over the captured width.
For a left-only sample with unknown $N$ (zero in the C++ `Scenario`), the
legacy portfolio estimate uses $N=K$; the launch domain receives an open
width. Zero-weight samples and tensors outside the indexing domain do
not drive launch geometry.

In the decision's `schedule`, inspect `domain` for the candidate count,
scope and per-block resource ceilings. Each `buckets` row has an inclusive
`limit`, a `block` and a warp count. The lookup axis is total elements for
pointwise work, reduction width for rows and $M$ for products. Triton GEMM
also records the shared output tile width (`columns`), reduction panel
(`depth`) and pipeline depth (`stages`) when fixed across buckets.
Compare this table with the selected `variants` and execution counters:
a physical schedule can fit and still lose to the reference on latency.
In particular, the [live selector](../cpp/src/transformation/specialization.cpp)
keeps the incumbent matrix library for a bare product without timings.
A direct `schedule gemm` study or an explicit `forge scaffold` request
can explore the same dimensions independently of deployment.
Identical sites under the same observations may reuse one fitted launcher;
each site owns its admission history and counters.

| Policy | On a profiled winner | On a new compatible shape |
|---|---|---|
| `aot` | Select static tile immediately | Use a preselected masked tile bucket |
| `jit` | Admit after the hotness threshold | Admit after the same threshold |
| `hybrid` | Select static tile immediately | Admit after the threshold |

AOT here refers to selection and source generation, not preinstalled device
binaries. Triton and NVRTC can compile a binary on first use. With
`--no-dynamic`, only selected static shapes qualify. The adaptive modes
bound the number of admitted shapes; a miss runs the reference. The
weighted estimate excludes the transient calls before admission. Measure
cold and warm latency separately. Bucketed code lets several shapes share
a tile and masked tails, following the shape-generic scheduling idea in
[DietCode](https://proceedings.mlsys.org/paper_files/paper/2022/file/f89b79c9a28d4cae22ef9e557d9fa191-Paper.pdf).

### Small products: assign an output fragment to each warp

The [native launch policy](../cpp/src/kernels/codegen.cpp) sizes the warp
team **after** it knows the actual output tile. A warp processing an
[`mma.m16n8k16` fragment](https://docs.nvidia.com/cuda/parallel-thread-execution/#warp-level-matrix-fragment-mma-16816-float)
has a 16×8 output. A 16×16 tile has two such fragments. The Triton
launch table can therefore assign at most two warps to that tile. FX launch
selection applies the same cap after resizing the output tile for FP8
scale ownership. The CUDA emitter has a different layout: eight thread
rows per tile, with each lane computing multiple outputs.

The [CUDA emitter](../cpp/src/kernels/emit_cuda.cpp) uses physical element
strides to choose the load direction of each factor. For example, lanes
read adjacent K entries from a contiguous `[N,K]` Linear weight, then
transpose the tile in shared memory. A view with strides `(1,N)` already
has adjacent N entries and needs ordinary row stores instead. Only the
transposed panels receive [bank padding](https://docs.nvidia.com/cuda/cuda-c-best-practices-guide/index.html#shared-memory-in-matrix-multiplication-c-aat):
33 FP32 words per row for a 32×32 tile, 18 for a 16×16 tile. With 16
columns, two half-warps visit disjoint even and odd banks. Each padded
panel costs 128 extra bytes per block; the accumulation order is unchanged.

The [shared-address investigation](evidence.md#inspect-a-kernel) compared
144 offline compilations on 2026-12-22: the inner matrix product from
`DynamicProjection` and both `TransformerBlock` sites, three precisions,
two architectures, unconstrained arguments versus all pointer and dimension
arguments divisible by 16, and four launch choices. For the FP16/BF16
16×16 cases, two warps used 31–56 registers per thread, 1–2 KiB shared
memory per block and one static MMA instruction in the reduction body.
One warp used 48–64 registers and two MMA instructions. Four warps caused
duplicate shared-store addresses in 18 variants. The two-warp choice keeps
both fragments active and distinct. These are compiler resource and address
observations; timing still belongs to the deployed workload.

## Standalone C++23 SDK

The [application entry point](../cpp/include/proofline/application/engine.hpp)
groups workloads and calls the same [native emitters](../cpp/include/proofline/kernels/emission.hpp)
as the source adapter. A C++-only process can generate source. Torch and
the selected GPU backend are dependencies of the resulting Python program,
not of the C++ compiler. Slot zero is the tensor input; each instruction
appends its result. This program emits the positive branch above:

```cpp
#include <proofline/application/engine.hpp>
#include <fstream>
#include <stdexcept>

int main() {
    using namespace proofline::kernels;
    const KernelProgram kernel{
        KernelFamily::Pointwise, 1,
        {{Op::Constant, {}, 1.0}, {Op::Add, {0, 1}}, {Op::Relu, {2}}, {Op::Mul, {0, 3}}}
    };
    proofline::Engine engine("h100");
    proofline::KernelOptions options;
    options.backend = Backend::Triton;
    options.workload.scenarios.push_back({{256, 16}});
    const KernelArtifact artifact = engine.compile(kernel, options);
    if (!artifact.guard.supported)
        throw std::runtime_error(artifact.guard.reason);
    std::ofstream("generated.py") << artifact.source;
}
```

Call `generated.run(lambda: torch.relu(x + 1.0) * x, x)`. This same entry
works for the CUDA backend. The reference thunk executes only on a miss.
Only the [host runtime](../proofline/compiler/specialization/_dispatch.py)
retains live Torch objects. The native SSA validator checks arity, slot
order, reserved operands and predicate usage. Domain eligibility and launch
buckets come from [codegen](../cpp/include/proofline/kernels/codegen.hpp).
Reproducible checks live in [tests/specialization](../tests/specialization).
The CPU-only development host (2026-12-22, PyTorch 2.16.0+cpu) exercised
Triton 3.9 interpreter paths, offline SM80 PTX generation and NVRTC 12.9
CUBIN generation. CUDA hardware checks are selected when available.

## Following generated code back into the evidence context

The [offline compiler journey](../tests/specialization/test_triton.py)
also passes Triton's actual PTX back to the reader. A kernel can have
several debug sections after its closing brace. LLVM places the opening
brace of a section on a separate line; it belongs to the preceding named
section, as in the [PTX section grammar](https://docs.nvidia.com/cuda/parallel-thread-execution/#debugging-directives-section).
[A regression case](../tests/evidence/test_ptx_graph.py) keeps the next
entry visible and preserves its original source line.

On 2026-12-22, a separate SM90 run compiled the static FP32 tiles from the
published [projection](../examples/source_export.py), [routed activation](../examples/routed_activation.py),
[convolution and transformer](../examples/quickstart_models.py) packages and
the [standalone C++ consumer](../tests/packaging/native_consumer/study.cpp).
Triton 3.9 emitted ten PTX modules and device images. NVRTC 12.9 compiled
the three CUDA projection regions. Each launcher supplied its own block
size and warp count. The convolution and transformer used inputs of shape
`1,64,32,32` and `1,32,512`, respectively. On the CPU interpreter the
convolution output matched exactly; maximum absolute difference for the
transformer was 5.67e-7 or less. These are sample results, not error bounds.

Running `proofline verify-ptx <file.ptx> --perf --json` on all ten modules
gave six `pass` results and four `inconclusive` results. The four matrix
products have loop-carried accumulators whose reduction length is a runtime
argument. The GELU epilogue also has possible flush-to-zero operations.
An observed match on finite inputs and an unresolved static bound are
compatible. [The evidence guide](evidence.md#inspect-a-kernel) details
the register joins, induction and shared-address analysis. Device execution
and measured throughput require an actual accelerator.
