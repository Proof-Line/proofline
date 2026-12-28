# One model, two physical environments

The [model](../examples/physical/model.py) computes `relu(x @ weight)`.
Compile it once. Then change **only the shared memory available to a
block** and inspect the resulting Triton programs. The build host needs
the Proofline extension and a Python parser; the target GPU can be remote.

For a cross-engine walkthrough using Python, the CLI and MCP, see
[replay with two saved images](dual-ir.md). For distributed studies save
the device together with a [system](fleet.md#replay-a-saved-model-and-site).

## Bind the two IRs

Run from the checkout root:

```sh
proofline source compile examples/physical/model.py -o build/projection.json
proofline constraints --gpu h100 -o build/stock.json
proofline --config examples/physical/target.toml constraints -o build/small.json
proofline constraints --constraints build/small.json

for target in stock small; do
  proofline source optimize --from ir build/projection.json \
    --entry Projection --input x=256,1024:fp32 --input weight=1024,64:fp32 \
    --constraints build/$target.json --semantics numerical --objective memory \
    --backend triton --dispatch static --project-root examples/physical \
    --emit-source build/$target-model -o build/$target-plan.json
done
```

The first command saves the existing [Semantic IR](source-ir.md). The next
two save **Constraint IR**: an immutable physical target, independent of
the model, requested arithmetic and optimization objective. The
[TOML overlay](../examples/physical/target.toml) selects a device derived
from H100 and caps shared memory at 16 KiB per block in its SM90 template.
It models a hypothetical environment. Run the stock command outside that
overlay: architecture settings apply to all its users in the active scope.

| Output | Stock H100 profile | Modified SM90 |
|---|---:|---:|
| Per-block shared memory limit | 227 KiB | 16 KiB |
| Legal source-emitter geometries | 3,875 | 196 |
| Matrix tile for 256 rows | 16 × 16 × 256 | 16 × 16 × 128 |
| Warp team | 2 | 2 |
| Modeled panel storage | 96 KiB | 16 KiB |
| `num_stages` in the generated helper | 3 | 1 |

On the stock profile the selected pair of FP32 panels costs
`(16 + 16) × 256 × 4 = 32,768` bytes **per stage**. Even one such
stage exceeds the second machine's entire block budget. It selects a
128-wide panel and a one-stage implementation. Inspect the emitted
`tl.cdiv(k, ...)` loop and `num_stages` argument alongside the plan.
Per-SM residency also accounts for the reservation and allocation quantum.
The memory objective selects a fused implementation here; a latency
query can prefer the original. To inspect the comparison on the terminal,
use `--diagnostics` instead of `-o`. To plan from the two images alone,
omit `--project-root` and `--emit-source`. Publication still needs the
matching source revision.

Look in `optimization.functions[].gpu_choices[].alternatives[]`:

- `launches[].schedule.domain` records the physical limits, scope and
  number of admitted geometries. `schedule.buckets` binds each row range
  to its block height and warp team. The column width, reduction depth
  and stage count are shared by all buckets of this generated kernel.
- `cost.scratch` estimates per-block fast storage. The actual register
  and shared-memory allocation depends on the backend compiler. A
  `resource_issue` records why a physical candidate was excluded.
- `deployment.device_regions` identifies installed calls. Inspect the
  corresponding `_proofline_gpu*.py` helper to see the selected launch.
  Add `--instrument-dispatch` to distinguish a device hit from a reference
  call when running the exported model.

These counts concern a fused product and ReLU, with one shared dispatch
table. The source compiler scores the workload and includes the masked
tail. The [GEMM query](scheduling.md) below asks about a standalone
product and can compare alternative reduction protocols. The FX emitter
binds its data-parallel geometry and, where needed, a fixed FP8 scale
width. The three consumers reuse the [same physical inverse](../cpp/include/proofline/kernels/product_space.hpp)
with their own implementation rules and objectives.

**Storage price and physical allocation have different roles.** A packed
layout can reduce estimated off-chip traffic. A generated FP32 pointer
still loads four-byte elements into a dense panel. The emitter's element
type determines register and panel demand and the space for a packed
weight snapshot. A profile that prices FP32 traffic at one byte per
element still needs 4 MiB to hold a dense 1024 × 1024 FP32 transpose.

## Frontends, scopes and replay

| Input | Meaning |
|---|---|
| `--gpu h100` | Select one device from the active catalogs. `--config` can change its device, architecture or format facts. |
| `--gpu measured.json` | Read a standalone measured device once for this request. A later request can acquire a new file revision. |
| `--constraints FILE` | Reopen resolved facts, including the original formats and ISA. This is an alternative to `--gpu`. |
| `--profile FILE` on `source optimize` | Overlay site measurements, pins, calibration or explicit price channels on this query. The live `compile` command uses its own [workload profile](specialization.md). |
| `--memory-budget` on `source optimize` | Limit **extra** live device storage for the query. A physical limit already applies to mandatory local allocations even when this option is omitted. |
| `--max-workspace-bytes` on `schedule` or `forge scaffold` | Bound partial buffers for this launch. The planner intersects this request with the target's known usable memory before generating partitions. |

For static source optimization the priority is an explicit target, a
profile's `gpu`, a complete device in the profile, then an explicitly
configured `defaults.analysis.gpu`. A mixed profile identifies a device
by `extends` or by `arch`, `F`, `BW` and either `t` or `tau_eager`. The
legacy profile can also supply placement and host submission cost.
Partial rate tables remain local quotes. With the target open, the compiler
can compare structure. `proofline constraints` on its own resolves the
configured analysis default. Placement such as `@cuda:1` belongs to the
workload. A device name by itself leaves input placement unchanged.

The same artifact is accepted by `compile`, `optimize`, `forge`,
[AutoOpt plan, init and mutate](commands.md#carry-a-target-into-a-tuning-session),
[AutoLoop experiments](experiments.md#budget-a-physical-schedule)
and the GEMM, attention, MoE and reduction `schedule` commands. The equivalent
[MCP requests](mcp.md#send-a-physical-environment-with-a-request) carry
the image as inline JSON in `constraints`. For example:

```sh
for target in stock small; do
  proofline schedule gemm --constraints build/$target.json \
    --m 256 --n 64 --k 1024 --dtype fp32 --inspect 32 32 32 4 --top-k 1 --json --z3
done
```

| Standalone FP32 product, `--backend model` | Stock | 16 KiB |
|---|---:|---:|
| Admitted `(BM, BN, BK)` panels | 83 | 23 |
| Nonempty stage sets | 8,291 | 4,506 |
| Feasible schedules covered | 32,484 | 7,706 |
| Scores computed for top 1 and alternatives | 6,252 | 1,349 |
| `32 × 32 × 32`, four warps: legal stages | 1–28 | 1 |
| Selected `BK`, Stream-K, `16 × 16` output and two warps | 512 | 64 |

Why does this slice change? The analytical TMA template uses
`(32 + 32) × 32 × 4 + 64 = 8,256` bytes per stage. Two stages cost
16,512 bytes. The smaller device grants 16,384. The [generator](../cpp/src/kernels/gemm_family.hpp)
computes the upper endpoint before considering pipeline settings. The
reported counts cover the complete domain; the [selector](../cpp/src/kernels/gemm_selection.hpp)
uses dominance to avoid scoring every point individually. The certificate
answers the separate latency and occupancy question over all admitted points.

For comparison, `--backend triton` charges the output exchange, full K
fragment and actual pointer width; this yields 30,871 and 8,110 schedules.
The same `32 × 32 × 32` slice costs 8,192 bytes per stage in this ABI,
so two stages fit exactly on the second device. The overall winner is
the same on both machines in this particular family: a smaller domain
can still contain the original optimum.

The explicit `--backend cuda` query is the [Forge scalar strip](forge.md#a-portable-cuda-product),
with scalar seeds and all useful integer warp teams. It covers 761,394
and 77,579 parameter tuples respectively, including multiple decompositions
of a strip into panels. The counts measure parameter assignments in the
requested family, not distinct binaries, empirical trials or algorithms
inside a matrix library. A kernel that comes from the source compiler
uses the launch family indicated in its own plan.

To reproduce the earlier fixed-grid experiment, select `--policy gemm_legacy`
on the model query. There the query itself names 2,016 combinations on
each machine, of which 1,783 and 337 pass allocation. The default policy
instead delegates tiling, warp teams, splits and stages to derivation.
For a fully explicit analytical grid the historical recommendation
heuristic omits oversized tiles. The certificate includes them: in this
example `n_domain_attempted` is 2,184 for the legacy query on each device.
The derived policies above cover the same parameter assignments for
recommendation and certification.

Each artifact describes **one target**. Fleet count, tariffs, transformation
permissions, candidate catalogs, calibration fits and observations are
separate inputs. To replay a whole decision keep the same query, policies,
measurements, implementation version and model snapshot as well. A profile
can explicitly override a price or a carveout on a single study. Read
`physical_overrides` and the effective fields in `optimization.target`
alongside the base `constraint_revision`.

## Compile a wide row

The [residual normalization model](../examples/physical_rows/model.py)
binds its last axis from `x.shape[-1:]`. Compile that definition once.
Then use [one change to the SM90 template](../examples/physical_rows/one-warp.toml)
to constrain the warp team.

```sh
proofline source compile examples/physical_rows/model.py -o build/norm-ir.json
proofline constraints --gpu h100 -o build/stock.json
proofline --config examples/physical_rows/one-warp.toml constraints \
  --gpu h100 -o build/one-warp.json
for target in stock one-warp; do
  proofline source optimize --from ir build/norm-ir.json \
    --entry ResidualNorm --input x=4,16384:bf16 --input residual=4,16384:bf16 \
    --input weight=16384:bf16 --constraints build/$target.json \
    --semantics numerical --objective memory --backend triton --dispatch static \
    --project-root examples/physical_rows --emit-source build/norm-$target-triton \
    --instrument-dispatch --no-cuda-graphs -o build/norm-$target-triton.json
done
```

Read `schedule.row` in the selected `fuse` launch:

| BF16 `4 × 16384` | Stock H100 profile | One warp per CTA |
|---|---:|---:|
| Logical width | 16,384 | 16,384 |
| `block` × `warps` | 16,384 × 8 | 2,048 × 1 |
| Chunks per row per scan | 1 | 8 |
| Input scans | 1 | 2 |
| Inter-warp exchange | 32 B | 0 B |
| Pointer traffic (`requested_bytes`) | 524,288 B | 786,432 B |
| Modeled outer-memory traffic (`cost.bytes`) | 425,984 B | 491,520 B |

Each CTA computes one row, preserving the original divisor, suffix and
output shape. The one-warp launch first accumulates the squared residual
sum across eight masked chunks. It then reads the inputs again and scales
every output by that row's factor and the corresponding weight. The
logical width governs addressing; the chunk governs live storage.
Each extra scan reads both data inputs. The outer-memory quote accounts
for a shared weight vector and partial cache reuse. It is a prediction
rather than an observed hardware counter. For dynamic workloads, inspect
`schedule.rows` for multiple observed widths and `buckets` for the rest
of the dispatch intervals.

The row report separates estimated live register pressure, the team's
`register_grant` and the bounded `registers_for_residency`. For example,
the stock estimate of 284 live words is inputs and intermediate values
before compiler reuse, rematerialization or spilling. The hardware grants
at most 255. The occupancy calculation uses the smaller value.

In contrast, an [explicit standalone Forge query](forge.md#execute-a-split-row)
can use several owners per row, write partial statistics to a workspace
and issue a second grid. That protocol has a different physical domain
from the single-launch fused source program.

## Keep the machine, change the query

The [low-bandwidth overlay](../examples/physical_rows/low-bandwidth.toml)
changes one physical rate. Capture it once and vary only the temporary
storage offered to the executable row solver:

```sh
proofline --config examples/physical_rows/low-bandwidth.toml constraints \
  --gpu h100 -o build/slow.json
for limit in 160 64 63 0; do
  proofline schedule reduction --constraints build/slow.json \
    --op rmsnorm --rows 4 --hidden 16384 --dtype bf16 --lowering triton \
    --max-workspace-bytes "$limit" --top-k 1
done
```

All four reports identify the same machine and the same workload. The
target supplies 85,899,345,920 usable bytes. The caller offers a fraction
of that capacity for a single kind of allocation. The winning schedules
use 10, 4, 3 and 1 owners per row, respectively. A single owner stores the
result directly. Check [the full domain and protocol](non-gemm.md#give-a-launch-a-workspace-budget)
to see which additional cuts a larger offer admits.

## Use a pinned target from Python

```python
import json
from pathlib import Path
from typing import Any

import proofline as pl
from proofline.source import from_ir

target: pl.ConstraintIR = pl.compile_constraints(config="examples/physical/target.toml")
assert target == pl.load_constraints("build/small.json")
assert target.capacity().shared_bytes == 16 * 1024
schedule: dict[str, Any] = pl.solve_gemm_schedule(
    256, 64, 1024, device=target, dtype="fp32", inspect=(32, 32, 32, 4)
)
assert schedule["domain"]["slice"]["stages"] == [1]
assert target.evaluate_launch(threads=128, registers=32, shared_bytes=16384)["feasible"]
assert target.evaluate_launch(threads=128, registers=32, shared_bytes=16385)["feasible"] is False
model: dict[str, Any] = json.loads(Path("build/projection.json").read_bytes())
plan: dict[str, Any] = from_ir(
    model, stage="optimize", entry="Projection",
    inputs={"x": [256, 1024], "weight": [1024, 64]},
    constraints=target, semantics="numerical", backend="triton", objective="memory",
)
assert plan["program"] == model["program"]
assert plan["optimization"]["target"]["constraint_revision"] == target.revision()
```

`pl.Engine("h100").constraints`, `pl.GPU_PRESETS["h100"].constraint_ir()`
and `pl.compile_constraints("h100")` use the same lowering. Pass a saved
value to `pl.Engine(target)` for a live study or `pl.plan_source(..., gpu=target)`
for export. `program.sweep([target, "a100", other_target])` reuses a captured
trace and projects each distinct storage layout for its batch of machines.
The targets must share the captured execution dtype.
`target.instruction("half")` resolves the ISA spelling before
the generic format alias. `target.memory_tiers()` exposes the explicit or
derived hierarchy. `evaluate_launch` takes 32-bit registers per thread and
user shared bytes per block. It distinguishes a known failure from
`feasible=None` when occupancy is unmodeled.

## Native contract and identity

```cpp
#include <proofline/proofline.hpp>

proofline::application::source::Study optimize(
    proofline::application::source::Image image,
    const proofline::resources::ConstraintIR& environment
) {
    namespace source = proofline::application::source;
    namespace machine = proofline::transformation::machine;
    source::Request request;
    request.view = source::View::Optimize;
    request.target = machine::from_constraints(environment, "fp32");
    return source::study(std::move(image), request);
}
```

The [native value](../cpp/include/proofline/resources/constraints.hpp) owns
the profile, effective architecture, normalized aliases and format layouts.
Copies share immutable data. Use `resources::builtin_constraints("h100")`
or pass resolved records directly; `Engine(environment)` can also schedule
and compile individual kernels. The Python JSON adapter stores these facts
under `proofline.constraints.v1`; `to_dict()` returns detached data and
`ConstraintIR.from_dict(...)` checks the stored revision. Edit the original
device inputs and recompile to model a different machine.

The legacy `profile.revision()` describes the earlier profile contract.
The independent constraint revision includes allocation geometry, ISA,
memory tiers, saturation parameters and format interpretation. Labels,
provenance and rental prices stay outside physical equality.
[SourceSession](source-incremental.md) compares actual values for reuse.
Changing only a physical limit preserves definitions and link facts for
the same input binding and recomputes dependent decisions.

A live capture retains two precision identifiers. `trace_dtype` describes
the concrete framework tensor, for example `torch.float32`. The format
key, for example `fp32`, selects the stored layout and rate channel.
User aliases belong to the target. Replacing the list of accepted names
for FP32 with `["lab32"]` keeps the captured arithmetic and throughput
intact, even if a worker gives the string `"float32"` a different meaning.
See the [live and native replay](../tests/journeys/test_physical_environment.py).

## Check the generated program on a real device

The [hardware replay](../benchmarks/physical_replay.py) is an optional
experiment for an NVIDIA host with PyTorch, Triton 3.6 and CUDA Python
bindings. Run it from a checkout with the installed compiler:

```sh
mkdir -p build
proofline calibrate --measure --device cuda --n 4096 --out build/measured.json
python benchmarks/physical_replay.py --derived --gpu build/measured.json > build/replay.json
python benchmarks/physical_replay.py --rows --gpu build/measured.json > build/rows.json
```

The experiment serializes and reopens every target, publishes a model
from each saved program and runs each case three times. It reads the
loaded function's [CUDA attributes](https://docs.nvidia.com/cuda/cuda-driver-api/cuda-driver-api/group__CUDA__TYPES.html)
and adds Triton's dynamic shared allocation before calling
`evaluate_launch`. The **per-block** limit applies to user storage.
The **per-SM** accounting also includes allocation rounding and the
hardware reservation. The lower limits are compiler inputs; the physical
card stays in its ordinary configuration.

For the FP32 product above on an RTX 3070 Ti Laptop GPU (SM86, PyTorch
2.11.0+cu128, Triton 3.6.0, seed 22127), the three runs gave:

| Block allowance | Tile M × N × K | Warps | Stages | Modeled panel bytes | Loaded kernel shared bytes | Registers per thread |
|---:|---:|---:|---:|---:|---:|---:|
| 99 KiB | 32 × 16 × 128 | 4 | 3 | 73,728 | 49,152 | 48 |
| 16 KiB | 16 × 16 × 32 | 2 | 3 | 12,288 | 8,192 | 64 |
| 8 KiB | 16 × 16 × 16 | 2 | 3 | 6,144 | 4,096 | 60 |

The emitter fixes the schedule; the downstream compiler allocates the
buffers. The extra tail cases cover FP32, FP16, BF16, both backends and
transposed operands. Across 50 cases, 44 ran generated kernels whose
observed resource demands fit the corresponding targets. Six multiversion
calls with the left operand transposed used the reference layout path.
The replay compares generated results with an FP64 product rounded to the
output dtype and compares reference calls exactly with eager PyTorch.

One CUDA example, FP32 `264 × 264 × 1536` with a 6 KiB per-block allowance,
uses a `24 × 24` output and six warps. Its two panels cost
`2 × 24 × 24 × 4 = 4,608` bytes. The per-block reservation adds 1,024
bytes to the SM charge. The loaded function used 192
threads, 4,608 bytes of static shared memory and 41 registers per thread.
This tile is outside the earlier binary list and follows directly from
the CUDA implementation's eight thread rows. A 32-wide square would
require 8,192 bytes, so 24 is the largest multiple of eight that fits.

The register cases constrain the backend as well as the planner. For
example, a grant of 8,192 words per CTA permits at most 64 words per
thread at 128 threads. The launcher passes the team-specific register
limit to the backend. On the measured FP16 case this changed the loaded
function from 96 to 64 registers/thread. The function also used 152
local bytes/thread: tighter register ceilings can trade register use
for local storage. Both quantities appear in the replay report.

The `--rows` run uses a single saved program containing residual RMSNorm,
LayerNorm and Softmax. Seven workload/limit combinations per operation
and backend cover widths from 4,096 through 128,256, a late Softmax
maximum and near-constant rows with a large offset. All 42 deployments
on the measured SM86 device ran their generated kernels three times.
For BF16 `4 × 16384` residual RMSNorm the measured profile led Triton
to a 16,384-element block with eight warps and 32 B of shared storage.
A 32-thread limit gave a 1,024-element block, sixteen chunks per scan
and zero shared bytes. Both outputs matched the rounded FP64 reference
exactly. With FP32 width 8,193 and a 2 KiB budget, actual shared storage
was 32 B: matching the lane layout across the prefix and stores matters
in addition to the size of the reduction exchange.

The CUDA row implementation can also keep a logical row in dynamic
shared memory. On this SM86 device, 16,384 FP32 values plus one partial
per warp required `65,536 + 32 × 4 = 65,664` B, above the 48 KiB default.
The [driver](../proofline/compiler/specialization/cuda_runtime.py) raises
the allocation limit of the loaded function on demand. A larger grant
survives narrower calls and prepared launches. When a deployment targets
a smaller physical device than specified, guarded calls can use
`reference:shared_memory`; a direct call reports the requested bytes
and the actual device limit. The [concurrency example](../tests/source/test_streaming_launch.py)
also shows how a streamed row can win even when the resident payload fits.
