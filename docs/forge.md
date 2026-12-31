# Compiler launch and tuning policies

The compiler lowers user policy to numeric problems. The same
[native mechanisms](../cpp/include/proofline/launch.hpp) handle the CLI,
MCP and Python API. The C++ layer receives rates, costs, numeric search bounds
and samples, never device names or Python callbacks.

## Forge from saved images

Use the [saved projection and physical image](scheduling.md#schedule-a-saved-call)
to price a whole chain, specialize one starter, or lower a runnable entry.
The original Python file can be removed after `source compile`.

```sh
proofline forge scaffold gemm --ir model.json --entry Projection --region 0 \
  --input x=B,128:bf16 --input weight=128,64:bf16 --batch-size 256 \
  --constraints target.json --out product.py
proofline forge launch --ir model.json --entry Projection \
  --input x=B,128:bf16 --input weight=128,64:bf16 --batch-size 256 \
  --constraints target.json --json
proofline forge iterate --ir model.json --entry Projection \
  --input x=B,128:bf16 --input weight=128,64:bf16 --batch-size 256 \
  --constraints target.json --measured-us 12 --json
proofline forge fx-codegen --from ir model.json --entry Projection \
  --input x=B,128:bf16 --input weight=128,64:bf16 --batch-size 256 \
  --constraints target.json --out projected.py --json
```

`launch` and `iterate` derive the chain length from visits and the execution
floor by summing site rooflines. Each site charges the larger of tensor,
scalar and transfer time. Repeated reads of shared weights each contribute
traffic. Supply `--region` for one site, `--dtype` to reprice its storage and
rates, `--kernels` for a different launch count, or explicit per-kernel
`--exec-us` (launch) / chain `--floor-us` (iterate). The report records the
model in `semantic_chain` alongside the timing source. `--measured-us`
remains a separate observation.

## Which polynomial bounds apply?

Only a registered built-in identifier, never a Python callable's display name,
selects a theorem. `certified_min_degree` is a **lower** bound on the degree
of one exact polynomial, conditional on the theorem's node enclosures.
It neither certifies FP32 evaluation nor rules out a piecewise implementation.
It does not prune rounded programs from the sampled search.
`certify_min_estrin_degree` separates the static table (`min_degree_lb`)
from estimates conditional on Decimal samples (`conditional_min_degree_lb`).
Neither is an upper bound on a candidate's error.

`grid_validated` and `meets_eps` mean that the **sample** maximum met the
budget. `cert_grid_n` is the actual number of distinct FP32 inputs, including
endpoint neighbours and retained counterexamples. Inspect `domain`, `worst_x`
and `max_abs_err`. Even when a helper is emitted, `certified=false`:
`CERTIFIED_GRID_LINF_FP32` is a legacy label for CPU grid replay only. Check
the actual domain, backend rounding and end-to-end parity before adopting
it. Only a separate upper-bound proof could establish an all-input claim.

## Cross-vendor micro-kernel contracts and source audits

For hand-tuned or agent-authored CUDA, HIP, Metal, and accelerator kernels
whose inner loops embed non-standard scans or backward identities (such as
Stick-Breaking Attention, GLA, or Mamba-2 SSD), `forge microkernel` and
`forge audit-kernel` run on the same paired Semantic IR + Constraint IR path
($A = Q(S, \Phi)$) alongside `proofline skill microkernel`:

```sh
proofline forge microkernel stick_breaking \
  --ir model.json --entry Projection --region 0 --constraints target.json --training \
  --input x=B,128:bf16 --input weight=128,64:bf16 --batch-size 256
proofline forge microkernel stick_breaking \
  --compare-gpus a100,rtx4090,rtx5090_measured,h100,b200,mi300x,mi355x,apple_m4_pro_measured \
  --dtype bf16 --head-dim 64 --q-len 2048 --phase training
proofline forge scaffold gemm --backend cuda --out kernel.cu \
  --ir model.json --entry Projection --region 0 --constraints target.json \
  --input x=B,128:bf16 --input weight=128,64:bf16 --batch-size 256
proofline forge audit-kernel kernel.cu --family gemm \
  --ir model.json --entry Projection --region 0 --constraints target.json --training \
  --input x=B,128:bf16 --input weight=128,64:bf16 --batch-size 256
```

In Python, call `engine.forge(model, action="microkernel", family="stick_breaking", region=0)`
or `engine.forge(model, action="audit_kernel", source="kernel.cu", region=0)`.
In MCP, `proofline_forge` accepts `action="microkernel"` and `action="audit_kernel"`
with the same inline `ir` and `constraints` fields as `scaffold`.

`microkernel` maps each target's Constraint IR to its matrix/fragment
ownership contract, multi-stage ring-buffer sizing, 4-unit cycle breakdown
(`mma` / `sfu` / `fma` / `hbm`), and grid-tested 0-SFU Estrin FMA candidates
(`emit_native_approx_expr` for CUDA/HIP/Metal/Triton). `audit-kernel`
statically flags ISA/wavefront traps (such as `wgmma`/`tcgen05` on `sm120` or
32-lane masks on AMD CDNA wave64), single-buffered async staging, dense inner
barriers, FMA-blocking `__fmul_rn`/`__fadd_rn` intrinsics in low-precision
paths, and offloadable SFU chains.

For MCP, use `proofline_forge` with `action` equal to `scaffold`, `launch`
or `iterate` and the same inline `ir`, `constraints` and binding fields as
`proofline_schedule`. With `action="fx_codegen"`, pass the inline entry as
`target` and named `inputs` instead of a live factory and `input_shape`.
Both emission actions support `out_path`. In Python, call
`engine.forge(model, action="scaffold", family="gemm", region=0, batch_size=256)`
or `engine.forge(model, action="fx_codegen", batch_size=256)`.

A scaffold targets a kernel ABI. For example, a dense attention starter
expects equal QK and V widths and zero dropout. An incompatible layout
returns `status="unplaced"` with the reason and preserves any existing
output file. Whole-entry lowering emits the state and input contract,
and its CPU check uses seeded synthetic data when the source is detached.
The report distinguishes that check from measurements on a real model.

### What a live FX call contributes

A live module supplies a traced graph, its state and sample tensors. A saved
entry supplies an ordered tensor program and state slots. Both become the
same [kernel program](../proofline/compiler/lowering/partition.py) before
matching operations, assigning precision, finding fusion groups or choosing
launches. A module attribute and an explicit weight tensor use the same dot
geometry, but their launchers read the weight from different places.

The live report identifies its FX graph by structure and records a separate
binding revision for argument shapes, strides, dtypes and state signatures.
Weights are runtime values: changing their contents can change observed
parity or calibration while retaining the same graph identity. The saved
report carries the linked program's original revision. Compare the resulting
kernels by their dispatch geometry and workload, not by equating revisions
from two different source dialects.

For a live module, capture and shape propagation use private copies and
preserve the module's training flags. If a snapshot cannot be made, lowering
fails rather than probing the original. [Unsupported module state
rebindings](compiler.md#inspect-and-materialize-an-fx-plan) fail at capture,
even when CPU verification is disabled. The CPU FP32 witness runs the
reference and the selected group sequence from independent inputs and
state, compares tensor shapes and values, and checks the final inputs,
parameters, buffers and CPU RNG state. A buffer update can require a
fallback even if its return value is unused. This is a sample check of the
group semantics, not execution of the generated device kernels.

## Native launch application

The [dispatch service](../cpp/include/proofline/kernels/dispatch.hpp) receives
a resolved launch target and calibration policy. `plan_launch` owns the six
execution regimes, including capture and synchronization eligibility, the
shared-memory and register union of a persistent kernel, and the return on
launch versus inner-kernel optimization. It ranks feasible estimates at the
published nanosecond resolution in protocol order. `compare_stacks` compares
host/backend implementations of the same chain, respecting static-shape,
CPU and dependent-launch restrictions. Its stable order indexes the input
catalog, including infeasible rows. The [adapter](../proofline/compiler/forge/launches.py)
supplies names, diagnostics and source snippets; it reuses the native stack
catalog within one configuration snapshot.

Initial replay preparation and steady-state launch are different costs.
[CUDA Graphs](https://developer.nvidia.com/blog/getting-started-with-cuda-graphs/)
amortize dispatch across a kernel sequence. The launch comparison estimates
the repeated chain only; it excludes compilation, capture and data transfers.

## What a generated launch represents

A target is a [physical snapshot](architecture.md); a search policy and a
lowering are query inputs. A GEMM report from `schedule` describes the model
family by default. The ordinary Triton starter emits a data-parallel grid or
a two-stage split reduction. It therefore searches the directly representable
Triton family, with compiler-selected layout, actual pointer width and
accumulator exchange. FX epilogues have one owner per output and use the
data-parallel subset. A saved target can be passed directly to each API.
These are explicit kernel-generation requests. In a plan that calls a
matrix library, the library retains its own algorithm and dispatch.

```bash
proofline constraints --gpu h100 --output target.json
proofline schedule gemm --constraints target.json --backend triton \
  --m 1024 --n 4096 --k 4096 --inspect 64 128 32 8
proofline forge scaffold gemm --constraints target.json --backend triton \
  --m 1024 --n 4096 --k 4096 --out product.py
```

The [inspection interface](scheduling.md) explains the joint stage set at
a chosen tile and team. It leaves ranking unchanged. The scaffold's
`domain` records the lowering actually requested. Its `status` distinguishes:

- `scheduled`: an admitted base schedule, generated code and launch estimate.
- `unplaced`: a diagnostic including the exhausted resource or query
  restriction. Code and launch estimates are null; the CLI preserves an
  existing output file.
- `override`: an explicit editable example. Read `estimate_scope`:
  `base_schedule` prices the original schedule; `admitted_geometry` prices
  the re-solved row trial. `override_in_domain` describes the membership
  check when available. Timings are model outputs in both cases.

An explicit `--max-regs` is a query restriction **and** a compiler limit on
NVIDIA. An ordinary implicit estimator default (for example 128 for the module
optimizer) only affects ranking and eligibility. The launch uses the smaller
of the explicit request and the effective hardware grant for its team,
after register allocation granularity and partitioning. For example, a
request for 67 with 256-word allocation units and 32 lanes yields 64.
The generated [Triton configuration](https://triton-lang.org/main/python-api/generated/triton.Config.html)
then includes `maxnreg=64`. A CUDA starter uses
[`__maxnreg__`](https://docs.nvidia.com/cuda/archive/12.8.2/cuda-c-programming-guide/index.html#maximum-number-of-registers-per-thread)
instead of launch bounds; these qualifiers are mutually exclusive.
A grant below the backend ABI floor yields a diagnostic before dispatch.

For split factor S > 1 the [generated launcher](../proofline/compiler/forge/matmul.py)
assigns K panels round-robin to S owners. Each owner writes its own FP32 plane;
the second stage sums all planes. Workspace is
`4 × S × batch × M × N` bytes. Each [Triton autotune trial](https://triton-lang.org/main/python-api/generated/triton.autotune.html)
uses the same S and overwrites every plane. Nonlinear epilogues normally run
on an unsplit grid. An explicit split edit applies the whole ordered epilogue
after the sum. The column-bias launcher accepts a third input of shape `[N]`,
`[...,N]` or `[...,1,N]`, including strided views. Repeated operations keep
their order: `["relu", "bias", "relu", "bias"]` adds the offset twice,
even on a three-way split.

`--max-workspace-bytes` bounds the FP32 partials, independently of the
input, output and shared-memory footprint. The planned shape runs one
partial grid before the merge. If the launcher receives a larger output,
it reuses one buffer across batch slices, then row or column rectangles as
needed. Each rectangle keeps the same K partition. A shaped epilogue runs
after all required partials have been combined. For example, the
[live-shape test](../tests/compiler/test_forge_constraints.py) keeps all
three planes inside 5,928 bytes while growing a two-sample batch to five
and then exercising a row wider than the buffer.

This is different from [Stream-K](https://arxiv.org/abs/2301.03598), which
partitions the global stream of reduction steps rather than assigning a
uniform number of owners to each output tile.

### A portable CUDA product

`proofline forge scaffold gemm --backend cuda` generates a runnable
FP32, FP16 or BF16 kernel using explicit FP32 fused multiply-adds.
`proofline schedule gemm --backend cuda` queries its geometry directly.
For an output tile, the team cooperatively loads
`(BM + BN) × BK × num_stages × sizeof(input)` bytes before a barrier,
uses those operands, then reuses that storage. Rows of B are contiguous.
Divisible tiles reuse both operands across a rectangular register tile;
others use a flat mapping with masked stores. Aligned complete packets
and guarded scalar copies share the same allocation. This follows the
[CUDA shared-memory GEMM access pattern](https://docs.nvidia.com/cuda/cuda-c-best-practices-guide/index.html#shared-memory-in-matrix-multiplication-c-ab).

Use `cuda.symbol`, `cuda.grid_blocks`, `cuda.threads` and
`cuda.dynamic_shared_bytes` from the report. The generated signature
accepts contiguous batched A, B and C plus M, N and K, with an additional
bias pointer for a bias epilogue. See the [NVRTC and driver example](../tests/compiler/test_forge_cuda.py).
Prices describe the geometry. The optional `PROOFLINE_CUTE_EXAMPLE`
uses its own matrix-instruction schedule in `cuda.cute_example`.
For packed formats the report labels the exercise `cute_skeleton`;
non-product CUDA editing contracts are `family_skeleton`. In both cases
`cuda.requires_device_body` is true. AutoOpt preserves these examples in
`pruned_candidates` with reason `REQUIRES_DEVICE_BODY` and reserves trial
slots for executable implementations. A portable FMA kernel can include
a separate tutorial and still participate as a runnable candidate.

### Execute a split row

The [row solver](non-gemm.md#separate-a-capacity-change-from-a-rate-change)
can use several CTAs for a wide row when there are few rows. Bind the
same physical image to both commands:

```sh
proofline --config examples/physical_rows/low-bandwidth.toml constraints \
  --gpu h100 -o build/slow.json
proofline schedule reduction --constraints build/slow.json --lowering triton \
  --op rmsnorm --rows 4 --hidden 16384 --dtype bf16 --top-k 1 --json
proofline forge scaffold reduction --constraints build/slow.json --backend triton \
  --op-kind rmsnorm --rows 4 --hidden 16384 --dtype bf16 --out build/rmsnorm.py --json
```

Here `split_row=10`. Each of 40 CTAs uses two warps and iterates over
128 elements at a time. A two-element alignment gives nine cuts of
1,640 elements and one of 1,624 per row. The first grid stores 40 FP32
sums of squares in 160 bytes. In the next grid each output owner reads
its row's ten sums and applies the same normalization to its own cut.
Call `launch_proofline_reduction(x, w, eps)` from the saved module.
The [emitter](../proofline/compiler/forge/reduction.py) handles strided
inputs, shorter rows and tail shards. Extra rows can reuse the partial
buffer in batches. The two grids execute in order on the launch stream.
`launch_plan` separately compares host strategies for that dependency.

Append `--max-workspace-bytes 64` to both commands to select four
owners per row. The [row study](non-gemm.md#give-a-launch-a-workspace-budget)
then contains 94 legal launches. A call with seven rows reuses the same
64-byte statistics array in batches of four and three. The option
`--max-workspace-bytes 0` selects a single grid and direct output.

| Reduction | FP32 state per row and shard | Merge grid |
|---|---|---|
| RMSNorm; residual RMSNorm with RoPE | Sum of squares | One CTA per output shard |
| LayerNorm | Mean and sum of squared deviations | One CTA per output shard |
| Softmax | Maximum and rescaled denominator | One CTA per output shard |
| Cross entropy | Maximum, rescaled denominator and target logit | One CTA per row |

Centered statistics combine the population of each cut with its
moments, preserving accuracy for rows with a large common offset. For
exponential reductions the [online normalizer](https://arxiv.org/abs/1805.02867)
rescales earlier terms when a later maximum increases. In the single-owner
path one CTA performs the corresponding update locally. A recurrent step
keeps that path (`lowering="streaming"`) to carry state in program order.
The [execution tests](../tests/compiler/test_reduction_forge.py) exercise
both paths, including a target index in a neighboring shard.

To edit a trial, pass `config_overrides` to `synthesize_kernel_scaffold`.
For example, `{"split_row": 3}` asks the planner to derive a compatible
cut, tile and vector width for the selected team. A complete row trial
binds `num_warps`, `split_row`, `chunk_hidden_dim`, `iteration_elements`
and `vector_elems` together. Its `override_resources` identifies exact
scratch and workspace bytes plus estimated registers per thread. The
[portfolio](../tests/compiler/test_row_trials.py) consumes byte counts;
`staged_smem_kb` is a rounded display value.

## Replay a packed attention launch

The [dense attention starter](../proofline/compiler/forge/attention.py) uses
the [attention scheduler](non-gemm.md) with `backend="triton"`. Its two dots
share a warp team. Each warp needs a distinct fragment in **both** QK and
PV. A logical width of 96 therefore keeps 96 elements in the input and output
tensors, but the emitter reserves a 128-element head tile. The physical
pointer width governs that reservation even if a study changes traffic costs.
The model-only query can additionally study asymmetric values, paged KV
caches, mixed precision and latent attention.

```bash
proofline constraints --gpu a10g --output target.json
proofline forge scaffold attention --constraints target.json --backend triton \
  --dtype fp16 --batch 1 --heads 8 --kv-heads 1 --q-len 1 --kv-len 32769 \
  --head-dim 64 --no-causal --max-regs 64 --out decode.py --json
```

With the shipped profile the first grid packs eight query heads over one KV
head. Seven CTAs own 1,025 KV panels round-robin, at most 147 each. Each CTA
writes normalized FP32 partials and a log-sum-exp per row. The second grid
combines these with [log-sum-exp weighting](https://github.com/Dao-AILab/flash-attention/blob/main/hopper/flash_fwd_combine_kernel.h),
one CTA per output head. The workspace holds `8 × 7 × (64 + 1) × 4 = 14,560`
bytes. Both kernels receive the register cap. Import
`launch_proofline_flash_attn(q, k, v)` from the generated module with inputs
in batch, head, token, channel order.

On causal workloads the mask aligns the final query with the final key.
Empty shard prefixes take no workspace. For an unsplit paired schedule, a
CTA processes a short and a long query block together, with one writer for
an odd middle block. [Executable examples](../tests/compiler/test_attention_forge.py)
compare strided inputs to a PyTorch reference using this alignment.

For the example above, a 6,240-byte workspace fits three shards, while
6,239 bytes fits two. With a live batch larger than the study, the launcher
reuses the compact partial and log-sum-exp tensors across batch slices.
When a single longer sequence exceeds the allowance, each query block
processes its KV panels directly and stores the result in one grid.

## Override a host, backend and search domain

Save this as `launch.toml`:

```toml
[catalogs.launch_hosts.static_ffi]
extends = "cpp_aot"
extra_us = 0.125

[catalogs.launch_backends.custom]
extends = "cuda_cpp_cute"
compute = 0.8
memory = 0.74

[catalogs.launch_policy.default]
triton_python_wrapper_us = 42.0
group_descriptor_us = 1.8
pdl_archs = []

[catalogs.tuning.default]
register_cliffs = [160, 100, 96, 72]
tiles = [32, 64, 128]
attention_tiles = [32, 64]
stages = [1, 2, 4]
warps = [2, 4, 8]
split_k = [1, 2, 4]
regularization = 0.01
factor_bounds = [0.0, 6.0]
```

```bash
proofline --config launch.toml forge launch --gpu h100 --exec-us 1 --kernels 1 --json
```

In the six-regime launch plan, the first regime has 42 µs of exposed overhead
and the PDL regime is disabled. A direct keyword such as
`triton_python_wrapper_us=48` overrides the corresponding catalog setting.
For comparing additional host and device implementations use:

```python
from proofline import compare_host_device_stacks
from proofline.config import use_config

with use_config("launch.toml"):
    report = compare_host_device_stacks(
        4.0, "h100", num_kernels_in_chain=5, stacks=[("static_ffi", "custom")]
    )
    print(report["recommended_stack"])
```

At the H100 preset's 1 µs graph step this predicts
`5 × (1 + 0.125 + 4 / 0.8) = 30.625 µs`. The shipped `HOST_LANGS` and
`DEVICE_BACKENDS` tuples retain their original meaning; omitting `stacks`
uses the Cartesian product of the current catalogs, including new rows.
Host timing selects eager or graph dispatch, then optional extra time and a
static-shape factor. CPU implementations use host CPU dispatch instead.
Device efficiency depends on compute vs. memory binding and optionally PDL.
These are estimates; local measurements should inform overrides since graph
replay can vary with GPU, toolkit and chain structure
([NVIDIA graph launch measurements](https://developer.nvidia.com/blog/constant-time-launch-for-straight-line-cuda-graphs-and-other-performance-enhancements/)).

## Choosing an operator portfolio

The [native selector](../cpp/include/proofline/kernels/portfolio.hpp) receives
one batch of candidates, their configuration signatures and the target's
occupancy limits. Only feasible candidates claim a signature. A constrained
precision search reserves slots for error-feasible recipes, then returns all
retained candidates in predicted time, shared memory and input order. Source
text and launch metadata stay with the caller; decisions refer to input rows.
The [timing models](../cpp/include/proofline/kernels/timing_features.hpp)
decompose each family into compute, DRAM, cache and launch microseconds.
For alternative GEMM schedules the same allocation model prices occupancy
before applying wave, pipeline and spill penalties. Neighbor trials reuse
the selector with calibrated times.

An empty domain applies to the specific emitter that produced it. With an
SM90 profile limited to 1 KiB of shared memory per block and 64 registers
per thread, the FP32 `64 × 64 × 128` dot has a first stage of 2,048 B.
The CUDA scalar implementation can still use an `8 × 8` output, two warps
and a strip of fifteen one-element panels for `(8 + 8) × 15 × 4 = 960` B.
The [portfolio](../tests/compiler/test_operator_portfolio.py) returns the
CUDA source and its launch record together with `unplaced_backends.triton`.
Its model floor includes both kinds of executable offers when available.
This only concerns explicit operator optimization; an ordinary model
call through a matrix library keeps the library's dispatch.

## Ownership and measurement

The Python API and command frontends read the same effective settings at each
invocation. Explicit arguments take precedence. For example:

```toml
[defaults.forge]
gpu = "v100"
fx_gpu = "h100"
stack_gpu = "a100"
kernels = 4
rows = 24
steps = 6
hidden = 512

[defaults.autoopt]
gpu = "a100"
dtype = "fp16"
target_eff = 0.94
max_rounds = 7
patience = 4
batch_size = 1
harness_iters = 26
l2_flush_mb = 0
```

The independent `fx_gpu` and `stack_gpu` preserve the historical target for
FX lowering and host comparisons. For attention, an omitted KV-head count
uses the `kv_heads` default, while an explicit Python `num_kv_heads=None`
retains the solver's multi-head behavior. New sessions persist resolved
family dimensions, the selected solver and layout policies, launch assumptions,
the complete physical snapshot and stopping criteria. Passing a saved
`ConstraintIR` to `auto_optimize_operator` or `OperatorOptSession.create`
preserves its formats, even on a host with different aliases. Sessions created
before workload defaults were configurable recover omitted dimensions from the
packaged defaults, so a change of project does not alter a saved workload.

- [Launch](../cpp/include/proofline/kernels/dispatch.hpp) owns regime eligibility
  and priority. The chain evaluator computes all exposed costs in one call; each
  boundary contributes `max(step, recurring_dispatch - body) + drain`.
- [Lowering](../proofline/compiler/lowering) translates FX patterns into typed
  requests and renders kernel and module source.
- [Native tuning](../cpp/include/proofline/kernels/tuning.hpp) owns proposals,
  promotion and the decision between median and four-factor calibration.
  By default `tiles`, `attention_tiles`, `stages`, `warps`, `split_k` and `register_cliffs`
  are `"derive"`. [Neighbors](../proofline/compiler/tuning/neighbors.py)
  come from complete admitted schedules of the corresponding family,
  keeping tile, reduction depth and team together. The explicit arrays in
  the TOML example opt into ordered manual proposals. They are tuning
  moves; use `catalogs.schedules` or `catalogs.nongemm` for restrictions
  on the underlying solver. For a fixed team the register ladder inverts
  each attainable number of resident CTAs. A fresh search that may change
  teams uses the union of their grants. The requested cap, compiler limit
  (`maxnreg`) and expected pressure (`regs_per_thread`) have distinct
  fields. The JSON checkpoint pins the physical image, family workload
  including expert routing, launch policy, layout and solver settings.
  Older checkpoints retain their device records, trial identities and
  saved tuning ladders. A standalone calibrator captures
  its bounds and convergence criteria at construction and persists them in
  `to_dict()`. C++ prices GEMM neighbors and fits
  `max(a·compute, b·DRAM + c·L2) + d·dispatch` by coordinate descent. Each
  one-coordinate problem scans the breakpoints of a piecewise quadratic;
  convergence is a tolerance test, not a global optimality certificate.
  See [Wright, Coordinate Descent Algorithms](https://arxiv.org/abs/1502.04759).
  Cross-validation holds out each row in turn inside a single GIL-free call.

On 2026-12-22, Linux x86-64, CPython 3.13.5, GCC 14 Release, the old
`29fd769` and native implementations produced matching numeric decisions for
105 launch plans, 3,150 stack rows and 24 calibration fits. A five-call median
for 48-sample leave-one-out was 2,045.5 ms in the original Python solver;
three native runs gave medians from 22.7 to 36.7 ms (shared development
machine). Both reported 1.63% MAPE. This measures solver CPU time. Reproduce
the synthetic calibration workload in each checkout:

```python
import random
from statistics import median
from timeit import repeat
from proofline import MultiFactorCalibrator

rng = random.Random(137)
for _ in range(105):  # preceding launch-plan static/dynamic shape choices
    rng.choice((True, False))
cal = MultiFactorCalibrator()
for _ in range(24):
    samples = []
    for _ in range(48):
        x = [rng.uniform(1, 75), rng.uniform(1, 36), rng.uniform(0, 20), rng.uniform(1, 12)]
        y = max(1.3*x[0], 1.6*x[1] + x[2]) + 1.13*x[3] + rng.uniform(0, 3)
        samples.append((x, y))
    cal.fit(samples)
print(median(repeat(lambda: cal.loo_mape(samples), repeat=5, number=1)))
```

The synthetic data checks portability and relative execution cost, not GPU
prediction accuracy. See [policy journeys](../tests/compiler/test_launch_policy.py)
for catalog isolation, invalid ladder diagnostics and factor recovery.

## Keyed tuning sessions

As of 2026-12-22, a host can execute a whole worker batch with one checkpoint
commit. The design separates candidate ranking from execution, as in the
[Optuna ask-and-tell interface](https://optuna.readthedocs.io/en/stable/reference/generated/optuna.study.Study.html).
It uses [model-guided neighborhood search](https://www.usenix.org/conference/osdi20/presentation/zheng)
with Proofline's calibrated analytical estimates, rather than a learned tree model.

```bash
proofline autoopt init --state gemm.json --family gemm --gpu h100 --max-rounds 12
proofline autoopt next --state gemm.json --batch-size 3 --json
proofline autoopt harness --state gemm.json --out measure.py
proofline autoopt observe --state gemm.json --observations results.json --json
```

The same `next` and `observe` actions are available via `proofline_autoopt` on
MCP. Each proposed candidate includes a `trial_key` with session ID, candidate
ID and implementation revision. The revision identifies the workload,
target, dtype, backend, configuration and source. Bind an implementation
matching that candidate; the harness times callables supplied by the worker.
Pass `trial_key=trial["trial_key"]` to `measure.benchmark_candidate` and write
a JSON array of those returned objects to `results.json` (or use `-` for stdin).
The standalone worker checks **pure** CPU or CUDA tensor operators with flat,
copyable tensor/scalar inputs and one finite tensor result. It copies operands
together (preserving aliases and lazy conjugate/negative view flags),
freezes outputs and checks input and module
state on repeated calls, warmup **and each timed call**. Neither operator
may advance the default Python, CPU Torch or selected CUDA generator, even
if the draw does not change the output. Random input factories run outside
the checked operator calls. For modules and their bound methods, the
worker checks tensor values and versions as well as training flags, Python
attributes and nested state (including ordinary containers and slots). Even
an increment inside a dictionary invalidates an otherwise identical output.
Do not store Enum members or Enum types in operator state. They can
share writable attributes with the original even after a deep copy.
For a fixed mode, store its plain scalar value instead. Put tensor or
container state on the instance, not in shared class defaults.
The same rule applies to helper instances and method argument defaults.
Writable class objects are not private state either.
Do not store iterators, private random generators or opaque mutable objects
on the module; their internal updates cannot be checked and the worker
rejects them before timing.
FX and the exported worker share copying rules: a snapshot that retains
caller storage, a mutable container or a source submodule is rejected
before execution. Tensor object ties, storage aliases and layouts must
also survive copying. The worker compares copied CPU/CUDA storage bytes
and module configuration with the source before using the copies, so a
copy that resets weights cannot establish parity. Each operator call also
checks the complete reachable allocations for changes, including signed
zero and writes outside the logical view of an input. This requires a
temporary copy per distinct allocation, outside the timed region. Separate wrappers over overlapping CPU or CUDA
allocations are unsupported. Inputs (including extra cases and factory
results) must not alias operator state. As in FX capture, start with
empty `.grad` slots on state, operands and their view bases. An operator
that populates one fails the purity check, even if its output matches.
The worker also rejects forward AD tangents, tensor gradient hooks and
explicit gradient dtype overrides before copying or freezing results.
An empty hook registry is fine for ordinary arithmetic, but do not
inspect it or register new hooks during a trial.
Use ordinary tensors, not inference tensors, for all input cases, module
state and results. A frozen copy could change `torch.is_inference` and
cannot validate the original mutation semantics. Provide materialized
tensors, not custom subclasses, copy-on-write clones, functional or
functorch wrappers, or implicit zero tensors without backing bytes.
Keep Python configuration on the module. Custom attributes attached
to tensors or their underlying storage can disappear on copy and are
not supported. This includes writing such attributes during a trial.
The check covers a method receiver
(such as a saved `list.pop` or `tensor.copy_`) or a partial application.
Plain Python functions supplied directly as operators are trusted code;
do not use their closures as private mutable state. Copies and checks
are outside the timing interval. Untimed validation also rejects reads of
a tensor's original version, autograd history or view ancestry. Storage
aliases can be preserved even when this metadata cannot.
Shared-memory and externally backed inputs still support ordinary tensor
math. Do not inspect their allocation flags: even a byte-exact copy can
change `is_shared()`, pinning or storage resizability. A worker can use
raw storage handles for ordinary resizable CPU allocations, not to
establish parity for a program that depends on special backing storage.
A failure or exception has no usable timing; keep the diagnostic rather
than inventing a latency. Use `cases=[tail_args]`
for extra shapes and `input_factory=lambda seed: ...` for independent input
tuples at seeds 0 and 1. Only the primary case is timed. These finite checks
are not a proof or a sandbox: the worker must bind the requested implementation,
provide a trusted reference and isolate external effects such as file I/O
or mutable globals. The worker records the execution device separately
from the target. Previously exported scripts cannot retroactively check for
RNG or alias effects. Start a fresh session with the current harness and
remeasure if an older operator could have those effects.
Use at least three timing pairs. Overrides may tighten but not loosen the
session tolerances. Preserve the full worker row: its protocol version,
specification, target precision, check count, median, speedup and interval
are cross-checked at submission and replay. A partial protocol row (even
just a stray worker spec, dtype or timing count) cannot fall back to an
assertion. Put structured parity checks in the complete `bench_report`,
not a detached `parity` section. Do not submit a failed call with a null
latency as a measurement.

For floating outputs the worker checks each error against
`atol + rtol * abs(reference)` before reporting its largest normalized
violation (zero for an exact match, at most one on success). The relative
diagnostic divides by `max(abs(reference), 1e-8)`. Its maximum need not
come from the same element as the maximum absolute error. For example,
with zero absolute tolerance the relative maximum cannot exceed `rtol`;
with both tolerances it can. AutoOpt checks necessary bounds on submission
and when replaying or exporting a ledger, including older protocol-2 rows
without a normalized diagnostic. These summaries cannot reconstruct every
element. If an old ledger contains impossible errors, start a fresh session
and remeasure rather than editing its pass flags.

A minimal observation contains `trial_key`, `measured_us` and `parity_passed`.
Optional fields include `max_abs_diff`, `ptx_source`, `ptxas_log`, `sass_dump`,
`ncu_csv`, `bench_report` and `error_report`. The worker returns
`measured_ci95_us=[low, high]`. The endpoints must bracket the median;
the larger distance to an endpoint is used for the noise gate. An explicit
`ci_half_width_us` must agree. Both endpoints participate in replay identity.
CLI `record` accepts `--measured-ci95-us LOW HIGH` or `--ci-half-width-us`.
Overlapping challenger and incumbent intervals cannot establish an improvement.

An attached `benchmark_pair` report is not a free-form pass flag. Run the
intended implementation with `label_candidate=f"{candidate_id}@{revision}"`,
include the same `trial_key` on the attached report, and use its raw candidate
median. Replay must yield the `MEASURED` tier for the target device and dtype.
Supply explicit `rtol` and `atol` to `benchmark_pair` if its defaults exceed
the session limits. AutoOpt saves and checks the report's own tolerances
independently of any outer worker fields. Older paired winners lacking these
values require remeasurement in a new session.
AutoOpt uses the replayed candidate samples to bootstrap its median interval;
the paired speedup and delta intervals estimate different quantities.
Unchecked, contradictory, unbound or mismatched measurements cannot promote.
CPU worker timings cannot be submitted as measurements of a GPU target.

An `error_report` from `locate_operator_error` is a diagnostic, not a
timing. Its dtype must match the proposal when supplied. For a passing
numerical report, set `rtol` and `atol` at or below the session limits.
A tighter outer worker claim cannot override a looser diagnostic. The
comparison and FP32 promotion must agree on tolerances; the ledger keeps
that pair for replay. Failed reports can still guide repairs.

For a bounded family study, include `max_workspace_bytes` in the operator
specification. The allowance follows the session through discovery,
feedback, merges and retries. A child trial can tighten that allowance.
An executable proposal reports its own `workspace_bytes`, including the
new compact layout of an edited attention tile. The eager reference is
for calibration; executable neighbors start from an admitted geometry.
See [session replay under conflicting settings](../tests/compiler/test_workspace_feedback.py).

```python
from proofline import OperatorOptSession

session = OperatorOptSession.load("gemm.json")
trials = session.next_batch(3)
# run_on_worker returns a keyed observation as described above.
observations = [run_on_worker(trial) for trial in trials]
if observations:
    result = session.observe(observations)
    print(result["accepted"], result["status"]["stop_status"])
```

The ledger distinguishes `worker_assertion`, `worker_checks` and `paired_report`.
Earlier ledgers did not preserve enough information to recheck every
attachment: version 2 lacked diagnostic tolerances and version 3 could
still mask failing elements or input writes behind a positive verdict.
Version 4 did not check all scalar and integer output witnesses and
kept only the diagnostic digest and tolerances. Through version 5, the
worker could compare two incorrect snapshots (for example, it could lose
an inference flag or share an Enum member). Version 6 could still lose
shared-memory or external storage properties and retain a class-owned
helper. Version 7 could silently discard forward AD tangents, gradient
hooks and custom storage attributes, or materialize a lazy clone.
Version 8 requires worker protocol 5 for worker checks, including the
normalized error. It invalidates outstanding keys even if no results
have arrived yet. Resuming a pre-v8 session archives its prior observations
as `unverified_trials` and requeues the candidates. The old winner, calibration
and dispatch decisions are not carried forward. Re-export the worker and
remeasure. Loading a current ledger replays the native decisions; proposal
and export also check for changes to measured code, the pinned worker or evidence. Fingerprints
detect drift, not deliberate forgery. Use trusted workers and state files.

Use one coordinator per state file and fan out its batch to workers.
Creating or loading a session resolves its absolute path (following symlinks)
once. Changing the working directory will not redirect later writes. Each
checkpoint uses a unique temporary file beside the target and atomic replacement;
this does not serialize competing writers.
Proposals are repeatable reads rather than exclusive reservations. Commit
observations in the intended order: promotion, patience and mutation IDs
follow acceptance order. The original `propose` remains an exploratory
preview. `next` also honors the stop condition and remaining budget.
In-flight measurements can complete after the stopping decision.
Single-record submission requires an explicit worker assertion: Python
`record_trial(..., parity_passed=True|False)`, CLI `--parity-passed` or
`--parity-failed`, MCP `parity_passed` (a JSON boolean). A latency alone
is never a pass. The assertion is made by a trusted worker, not a formal
proof or remote attestation. Prefer `observe` with the complete result;
`record_trial` is single-use. `observe` acknowledges
matching retries with their original round, including after reload. A
conflicting measurement, different evidence or stale identity rejects
the whole batch before the state file changes. Pre-keyed session files
acquire an identity on first proposal or successful update.

The [session](../cpp/include/proofline/kernels/tuning.hpp) consumes native
candidates and observations only. Replay an accepted observation log to
restore it. The [JSON adapter](../proofline/compiler/tuning/observations.py)
uses the saved forecast and outstanding candidates as a read projection;
requesting a batch avoids recomputing leave-one-out fits for prior trials.
[Refinement](../cpp/include/proofline/kernels/refinement.hpp) orders PTX,
numerical, launch and microarchitecture findings and emits explicit schedule
moves. The adapter maps those decisions to source and report messages.
Parity failures from diagnostics override an optimistic worker flag.
Forge and AutoOpt check the reported precision comparisons, output witnesses,
determinism and all supplied root-cause labels. Nonzero failure counts,
nonfinite outputs and inconsistent aliases override a pass flag. AutoOpt
also checks displayed tensor and scalar values against their own
diagnostic tolerances and error summaries. Boolean values must match
exactly. Unsupported or abbreviated numeric encodings cannot verify a
result; rerun with finite, unabridged witnesses.
A general `benchmark_pair` comparison may establish equivalent input
mutations, but two writers are not a pure operator measurement.
A failed diagnosis can guide a correctness repair but never
enters calibration or wins. See the [native replay](../cpp/tests/kernels/tuning.cpp)
and [transport and checkpoint scenarios](../tests/compiler/test_tuning_dispatch.py).

## Kernel applicability and launch geometry

The [native kernel contract](../cpp/include/proofline/kernels/codegen.hpp)
separates *can this region run?* from the transformation planner's *which
regions are worth specializing?* The frontend supplies typed operand facts
and opcode/literal projections. The resulting guard records numerical
eligibility, target capability, indexing limits and inclusive launch buckets.
The standalone dispatch adapter checks live tensor facts and reads the
same buckets used for fixed shapes. Pointwise kernels bucket by element
count, reductions by row width, and products by flattened left-hand rows
when the right operand is shared. A bucket is a launch choice, not a
prediction of measured speed.

The single-block row specialization follows the [masked power-of-two
tile](https://triton-lang.org/main/getting-started/tutorials/02-fused-softmax.html)
pattern within the device's vector window. The [FX row emitter](../cpp/src/kernels/fx_vector.hpp)
can stream across binary chunks when a full row would exceed the available
register grant. FX product emission reads the typed native GEMM winner
directly. Tile dimensions, team, pipeline, FP8 scale-column ownership and
group height are resolved for each input type before rendering. Configure
`fx_group_m` as an integer to pin the grouped traversal. Repeated projections
reuse immutable launches scoped to the configuration that supplied the ISA
and search policy.
