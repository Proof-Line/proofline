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

### Lowering a tensor DAG to Torch

The [local Torch lowerer](../proofline/compiler/forge/tensor_dag.py) consumes
a frozen DAG and its matching placements, without searching again. It
binds operands by symbol, not display text or order of first use. Its
generated `prepare_tensor_dag(*operands)` returns the frozen factors
needed by `run_tensor_dag(*operands, *cache)`. Rebuild that cache whenever
a frozen input changes. No global cache tracks callers.

Each materialized product becomes one `torch.matmul`. Each supported
rank-two epilogue becomes a `torch.addmm` reading the **matrix operands**,
even when another branch needs the materialized result. Other supported
calls are addition, transpose of the last two axes and last-axis softmax.
The [execution tests](../tests/compiler/test_tensor_dag.py) check both
phases and count Torch calls. These calls do not establish a hardware
kernel count, launch regime or distribution of rounding errors. This
lowerer is not an AutoOpt target worker.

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

For a live inference entry, `capture` records two consecutive eager vs.
unmodified FX calls in evaluation mode on private copies of the original
bindings. This happens **before** partitioning, even with
`verify_cpu=False` or `--no-verify-cpu`. An integer shape requests a seeded
CPU FP32 example instead. A hidden input write, a missing tensor-to-host
read, or an operand that cannot be isolated stops lowering. The shape and
precision probes do not advance the caller's inputs, state or RNG streams.

The live report identifies its FX graph by structure and records a separate
binding revision for argument shapes, strides, offsets, devices, dtypes and
state signatures.
Weights are runtime values: changing their contents can change observed
parity or calibration while retaining the same graph identity. The saved
report carries the linked program's original revision. Compare the resulting
kernels by their dispatch geometry and workload, not by equating revisions
from two different source dialects.

The optional `cpu_semantic_parity` check interprets the selected groups in
PyTorch FP32. Live calls project the entire binding graph together, while
detached programs use seeded synthetic inputs and state. Each side gets
its own frame for two consecutive calls. The oracle checks nested outputs,
aliases, layouts, writes and random streams. For example, dropping
`x.add_(0)` can fail with `STATE_DRIFT` even when `max_abs_diff` is zero.
`n_groups_verified` counts non-view groups in a passing sequence, not
individual proofs of intermediate results.

Pointwise and row kernels allocate fresh, dense results and use FP32
register arithmetic. When a recorded output aliases an operand or requires
different strides, the operation stays in PyTorch. A view of private storage
(e.g. a batched Linear result on some PyTorch versions) may disappear inside
a fused group, but cannot be replaced by an owning tensor at a group exit.
Vector operations also
require a common FP16, BF16 or FP32 tensor dtype. For example, projecting
`2**30 + 1` into FP32 loses the low bit; a passing FP32 comparison cannot
justify lowering an FP64 add to this kernel. Check `fallback_reason` and
`sample_dispatch` per group; other legal operations can still fuse.

Each emitted launcher also checks the **actual** operands, including
weights, bias and epilogue inputs. It requires the linked shapes, standard
dense strides, one supported dtype and one device. Read-only inputs can
overlap or have nonzero storage offsets. Autocast, forward AD, inputs
needing autograd and nonstandard dispatch are outside this ABI. The
standalone launcher raises `ValueError` on a miss. The stitched entry
instead executes the original operations for that group, without restarting
prior groups. For example, changing a bias shape from `[4]` to `[2, 4]`
must not reuse a four-element broadcast. Without `TRITON_INTERPRET=1` set
before import, CPU calls take the framework path. A static
`sample_dispatch` describes a plan, not which path ran.

With a **live module**, `run_fused_module(model, *args)` checks the evaluation
configuration before executing the first group. For example, FX can record
two reads of one projection as the same attribute. Untying the second
projection, changing a scalar such as LayerNorm epsilon, installing hooks,
or enabling training must dispatch to `model(*args)` before any input or
buffer write. `module_signature` binds the Torch release, module classes,
plain options, and registered object ties. If it cannot be built, the live
entry delegates to the original. It does not bind weight bytes, arbitrary
Python code or external state. A state mapping explicitly requests graph
replay instead: it cannot supply a missing original Python program.

The CPU simulation does not run `run_fused_module`, simulate FP8 quantization or
check emitted kernels at target precision. Use the same evaluation-mode
bindings when testing the generated entry. Neither sample authorizes
deployment.

### Run the stitched entry on the original precision

For a **trusted local** model, supply an explicit `ObservationContract`
to opt into running the freshly generated Python entry. This requires
Triton. To run the following rounding check without a GPU, start
Python with `TRITON_INTERPRET=1` **before** importing Triton.

```python
import torch
import proofline as pl

class RoundTrip(torch.nn.Module):
    def forward(self, x):
        return (x + 1) - x

x = torch.full((8,), 2048, dtype=torch.float16)
result = pl.lower_fx_module_to_triton(
    RoundTrip(), x, "h100", dtype="fp16", check_entry=pl.ObservationContract()
)
record = result["generated_execution"]
print(record["kind"], record["details"]["routes"])
```

Eager FP16 rounds the first addition back to 2048 and returns zero.
The fused kernel rounds that intermediate in registers and also returns
zero. In the CPU FP32 simulation both programs return **one**. Removing
the register cast still passes the simulation, but the entry check detects
a `counterexample` with maximum error 1. The test in
`tests/compiler/test_generated_execution.py` executes both versions.

The pointwise DAG, dot and row epilogues, and saved or recomputed row
residuals use the actual tensor element type at these boundaries. This
does not prove identical accumulation, transcendental functions or
arithmetic inside a recognized compound operation. Nor are backends
interchangeable: for example, Triton 3.8's CPU interpreter can truncate
BF16 casts and treat BF16 dot operands as unsigned integers. Inspect each
actual execution separately; none of these CPU runs measures an H100.

`check_entry` is independent of `verify_cpu` and defaults to no execution.
The SDK accepts no report, file or replacement function for this check.
The implementation ID binds source bytes, entry and target. The context
binds the workload, local runtime, tolerances and a digest of tensor
bindings, complete storage, versions and ambient random streams. Treat
these as private experimental records, not authentication or reusable
authorization. The two sides start from independent copies and preserve
state between calls. Inspect `details.entry_matched` separately from
`all_kernels_exercised`: a successful fallback or partial kernel coverage
leaves the fused implementation `unknown`. The verifier observes the
actual Triton launches in its private module, checking runner
type and operand device. `kernel_calls` records them in order with their
zero-based call index and completion status. The GPU check synchronizes
the issuing stream, so it is unsuitable for timing. A launcher that merely
returns a value is `unobserved`. `basis` distinguishes an unloaded entry
(`not_executed`), whole-module delegation (`eager_only`) and group replay
(`framework_only`) from the CPU interpreter and GPU paths.
`entry_exceptions` records types, not private exception messages.

A `sample` requires at least
one emitted kernel, every such kernel on both calls, and full end-to-end
parity. Preserved framework operations are included in that comparison.
There is no claim about the correctness of every internal intermediate.

## Native launch application

The [dispatch service](../cpp/include/proofline/kernels/dispatch.hpp) receives
a resolved launch target and calibration policy. `plan_launch` owns the six
execution regimes, including capture and synchronization eligibility, the
shared-memory and register union of a persistent kernel, and the return on
launch versus inner-kernel optimization. The schedule's `est_effective_us`
and the launch plan retain floating-point estimates through selection.
Only exact ties use protocol order. Previously two feasible times that
rounded to the same nanosecond could tie, and a launch tax just below
20% could trip the 20% threshold. This is a change to model decisions,
not a claim of subnanosecond measurement accuracy. `compare_stacks` compares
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
target, dtype, backend, configuration and source. A key identifies a requested
trial; it does not tell which Python function actually ran.

For CPU einsum sessions, `worker_entry == "benchmark_trial"` identifies a
runnable proposal. The exported script embeds the issued program, chooses
its named function by key, generates fresh dense operands with a private
generator and compares with the original equation. It accepts **no** callable,
source path, input tensor or tolerance override. Example using the SDK:

```python
from pathlib import Path
import runpy
from proofline import OperatorOptSession

spec = {"mode": "einsum", "equation": "ab,bc,cd->ad",
        "dim_sizes": {"a": 9, "b": 11, "c": 13, "d": 5}}
session = OperatorOptSession.create("cpu.json", spec, "cpu_avx512", dtype="fp32")
batch = session.request_batch(2)
Path("measure.py").write_text(batch["bench_harness_code"], encoding="utf-8")
measure = runpy.run_path("measure.py")  # only run trusted exports
rows = [measure[t["worker_entry"]](t["trial_key"], seed=27, warmup=2, iters=9)
        for t in batch["proposed_candidates"] if t["worker_entry"]]
completed = [r for r in rows if r["parity_passed"]]
if completed:
    print(session.observe(completed)["status"]["measurement_domain"])
```

For CLI or MCP, submit the complete successful rows as a JSON array.
Keep failures separately; they have no usable time. The coordinator checks
the binding, call counts and raw timing pairs, recomputes medians, intervals
and speedup, and retains the execution record. For generated synthetic
operands, worker protocol v2 also reports the call, flat output index and
scalar pair attaining each of the three worst errors (absolute, relative,
and relative to the allowed tolerance). They may be different coordinates.
Replay checks their arithmetic against the issued dtype, output shape,
tolerances and each other. These three witnesses do not independently
verify every unreported output. External callable reports omit the values.
The coordinator will not pool different
inputs, timing windows, environments or manual reports. The profile is a
prior: a worker reporting AVX2 under a plan priced for AVX512 provides
**AVX2 CPU observations**, not measurements of an AVX512 machine.
Worker JSON is a report, not authenticated execution. Tuning choices,
including dispatch hints and exported source, carry
`deployment_authorized: false`; they do not install a replacement.

`measure.benchmark_candidate(ref_fn, cand_fn, inputs, ...)` remains available
for external callable experiments, including GPU probes. Its results are
**not** observations of issued candidates, even with a matching trial key.
Do not strip the execution record or relabel the result as a manual trial.

For callable experiments the harness takes a flat sequence of plain tensors
on one CPU or CUDA device. It samples private dense owners (versions 0 or 1)
and their strided views, preserving repeated argument identity, full storage,
offsets, strides and address residues modulo 64. It does not preserve absolute
addresses or simulate arbitrary Python objects. Unsupported state such as
autograd, custom storage attributes or shared CPU backing returns a failure
without a timing. Use trusted, pure functions: this is not a sandbox for
closures or module state.

Each side receives its own operands and reuses them across preflight,
warmup and interleaved timing. Every call checks the full read-only backing,
versions, Torch RNG and output/input aliases outside the timer. The result
contract covers a single finite tensor, including dtype and shape, not the
layout of a fresh output. Integers and booleans must match exactly. Floating
and complex errors are evaluated in double precision relative to the
reference, without first rounding to FP32. A mismatch discards the window;
no partial median or speedup is reported.

The proposal fixes which evidence is required. For a `benchmark_trial`
entry, submit the whole successful result to `observe`. A summary with a
correct key, time and parity flag cannot start a manual session for that
entry, even as the first observation. `record_trial` cannot bypass this rule.

For proposals **without** a worker entry, independent manual reports remain
available in a separate reporting session. A minimal report contains
`trial_key`, `measured_us` and `parity_passed`. Its `reported` domain can
rank hypotheses and inform a local fit; promotion there means best reported
trial, not independently verified execution.
Optional fields include `max_abs_diff`, `ptx_source`, `ptxas_log`, `sass_dump`,
`ncu_csv`, `bench_report` and `error_report`.

An `egraph` proposal prices a complete DAG, not an emitted Triton kernel.
For example, on the shared matrix expression in [Discovery](discovery.md),
inspect `config.dag` to distinguish the six-kernel input from the five-kernel
extraction. The model prices both with their selected launch modes, not an
eager baseline versus an assumed CUDA Graph. Check the operand IDs, actual
shapes, `eval_mode` (constant folding), precision and `cost_basis` before
binding an external implementation. Use boolean `const` flags, not strings.
Supply either a preset or both `expr` and `tensors`.

The same mathematical DAG need not imply the same physical schedule.
`config.actions` pins one action per DAG term, in term order;
`cost_basis.steps` attributes the demands to those actions. Reissue saved
E-Graph sessions from before this distinction, including empty catalogs.
With [placement search](discovery.md#save-or-recompute-a-shared-product)
enabled, storing a shared result and recomputing it in two epilogues can
legitimately have the same `path_revision` but different trial keys.

Only distinct complete plans compete for trial slots. Rejection diagnostics
without an extracted graph have no trial price. An unstable graph or failed
`extraction_witness` cannot supply a trial or the model floor. The optional
`max_rel_error` tightens an explicit spec `max_rel_error_budget` for the
per-operation stability estimate; it is not a parity tolerance. A missing
interpreter or disabled sample is unknown, not a pass. A view-only or
fully pruned set has no best estimate or modeled trial floor. Its session
reports `NO_ELIGIBLE_CANDIDATES`. Reissue old catalogs that represented
these recipes as executable backends.

A `semiring` proposal is a cost recipe (`backend="model"`,
`requires_external_implementation=true`). Serial launch choices, synchronized
prefix scans and chunkwise updates are distinct hypotheses. Infeasible
schedules and failed composition samples cannot consume a parallel trial
slot. Unknown register demand and occupancy stay unknown. The workload
includes the resolved dimensions, even when omitted from the original spec.

Discovery can separately emit a chunkwise SSD prototype. Its Torch helper
uses doubling offsets (Hillis–Steele), not the priced work-efficient
Blelloch algorithm. Nor does a persistent normalization loop implement a
generic nonlinear recurrence. A reported recipe can win a comparison and
appear in a dispatch table, but has no winner source to export. Earlier
scan catalogs that assigned source or a backend to the wrong algorithm
require reissue, even if they already have a v3 worker revision.

For manual reporting, `session.record_trial` and MCP `record` also require
an explicit boolean `parity_passed`. On the CLI supply exactly one of
`--parity-passed` and `--parity-failed`. Older calls that supplied only a
time must now provide the actual check result. A reported pass is a worker
claim, not proof that the implementation is safe to install.

Checkpoint evidence v3 pins `worker_revision` over the standalone source and
every issued binding, including pending programs. The portable worker report
format remains v2. Reload checks the saved source and reconstructed bindings
without running the file. A changed worker or issued entry is stale.
Sessions lacking the current evidence version, worker revision, protocol or
replayable keyed claims open with `stop_status="REISSUE_REQUIRED"`. Inspection leaves the
file untouched. Historical times cannot set a winner, calibration or
routes, and the old harness cannot be exported. Request a new batch to
replan from the saved problem and issue fresh keys and a new worker.
The previous checkpoint remains under `state["quarantine"]` for audit.
Remeasure; do not transplant an old result onto a new key. On reload the
native ledger reconstructs promotion, stop status, calibration and routes
from the trial sequence rather than trusting the cached winner or frontier.
The session retains each input claim (including submitted diagnostic reports
and PTX) separately from its effective verdict. Public state edits are
checked on save as well as on reload. Treat checkpoint files as
private experiment artifacts. Replay checks the raw timings and diagnostics
again without executing submitted code. Inconsistent trials or changed
implementations are errors, not corrected by trusting a stored pass flag.
This detects inconsistent records, not fabrication of an entire file.
A newer, unknown protocol requires a reader that understands it.

New sessions pin the resolved `parity_contract` in the proposal and the
trial revision. A successful report cannot relax either tolerance. Use
`error_report` for locator evidence, `bench_report` for a paired report,
and `schedule_hint` for scheduling advice. Unknown observation fields are
errors, not silently discarded metadata. Supply one interval representation:
`measured_ci95_us` or `ci_half_width_us`.

When present, paired reports are replayed by the same validator that
checks raw benchmark samples, and locator summaries are compared to their
output witnesses. Partial failure hints still inform refinement. An
unchecked or contradictory comparison or a PTX audit that did not clear
the artifact cannot contribute to the winning time, fit or dispatch table.
These checks establish internal consistency, not who made a measurement.

For an einsum trial, load the generated module and call the function named
by `trial["config"]["entry_point"]`. A single module can contain a baseline,
a selected tree and a matrix step. The key covers the entry as well as the
source; changing only the entry invalidates the key. The eager tree model
charges the target's eager dispatch cost per step. `cost_basis` lists those
steps and their predicted work and traffic. This is not a measurement of
the internal PyTorch kernels.

Only a complete supported matrix launch can be a Triton trial. It requires
inference mode and rejects inputs that would select PyTorch instead.
For `ijk,jr,kr->ir`, for example, automatic tuning compares the two complete
trees. The HBL estimate for hypothetical fusion remains a research hint.
See [contraction boundaries](discovery.md) and the
[executable offer tests](../tests/compiler/test_einsum_offers.py).
Fixed programs still receive parity and PTX diagnostics, but a launch or
tile suggestion cannot create a child without a solver to regenerate it.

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

Use one coordinator per state file and fan out its batch to workers.
Proposals are repeatable reads rather than exclusive reservations. Commit
observations in the intended order: promotion, patience and mutation IDs
follow acceptance order. The original `propose` remains an exploratory
preview. `next` also honors the stop condition and remaining budget.
In-flight measurements can complete after the stopping decision.
`record_trial` retains strict single-record behavior. `observe` acknowledges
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
Parity failures from diagnostics override an optimistic worker flag;
failed trials never win. See the [native replay](../cpp/tests/kernels/tuning.cpp)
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
