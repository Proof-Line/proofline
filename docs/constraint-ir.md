# One model, two physical environments

The [model](../examples/physical/model.py) computes `relu(x @ weight)`.
Compile it once. Then change **only the shared memory available to a
block** and inspect the resulting Triton programs. The build host needs
the Proofline extension and a Python parser; the target GPU can be remote.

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
| Matrix tile for 256 rows | 32 × 32 × 32 | 32 × 32 × 32 |
| Modeled panel storage | 24 KiB | 16 KiB |
| `num_stages` in the generated helper | 3 | 2 |

Two FP32 panels cost `(32 + 32) × 32 × 4 = 8192` bytes per stage.
The compiler can keep the output tile by reducing the pipeline depth.
Per-SM residency also accounts for the reservation and allocation quantum.
The memory objective selects a fused implementation here; a latency
query can prefer the original. To inspect the comparison on the terminal,
use `--diagnostics` instead of `-o`. To plan from the two images alone,
omit `--project-root` and `--emit-source`. Publication still needs the
matching source revision.

Look in `optimization.functions[].gpu_choices[].alternatives[]`:

- `launches[].schedule` records fitted launch buckets, with matrix tile
  columns, panel depth and stages where applicable. `adjustment` identifies
  the limiting resource that caused the preferred schedule to change.
- `cost.scratch` estimates per-block fast storage. The actual register
  and shared-memory allocation depends on the backend compiler. A
  `resource_issue` records why a physical candidate was excluded.
- `deployment.device_regions` identifies installed calls. Inspect the
  corresponding `_proofline_gpu*.py` helper to see the selected launch.
  Add `--instrument-dispatch` to distinguish a device hit from a reference
  call when running the exported model.

The generated family and the [schedule search](scheduling.md) have distinct
domains. The source compiler fits every runtime bucket its emitter can use,
including the tail. The FX backend scores the data-parallel geometry it
emits, including a fixed scale width for FP8 output. The general GEMM
scheduler can also compare split and persistent implementations. A result
is optimal only with respect to the stated domain, objective and evidence.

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

For static source optimization the priority is an explicit target, a
profile's `gpu`, a complete device in the profile, then an explicitly
configured `defaults.analysis.gpu`. A mixed profile identifies a device
by `extends` or by `arch`, `F`, `BW` and either `t` or `tau_eager`. The
legacy profile can also supply placement and host submission cost.
Partial rate tables remain local quotes. With the target open, the compiler
can compare structure. `proofline constraints` on its own resolves the
configured analysis default. Placement such as `@cuda:1` belongs to the
workload. A device name by itself leaves input placement unchanged.

The same artifact is accepted by `compile`, `optimize`, `forge` and the
GEMM, attention, MoE and reduction `schedule` commands. For example:

```sh
proofline schedule gemm --constraints build/stock.json --m 256 --n 64 --k 1024 --dtype fp32 --json
proofline schedule gemm --constraints build/small.json --m 256 --n 64 --k 1024 --dtype fp32 --json
```

With the bundled GEMM policy both requests evaluate 2,016 candidates.
The stock profile admits 1,783; the smaller per-block allowance admits
337. The winning reduction panel shrinks from 128 to 64 elements. These
are the scheduler's candidates, distinct from the fixed source emitter's
family in the first table. `pl.optimize_module(..., gpu=target, depth="kernel")`
uses the schedule domain for the corresponding captured product.

Each artifact describes **one target**. Fleet count, tariffs, transformation
permissions, candidate catalogs, calibration fits and observations are
separate inputs. To replay a whole decision keep the same query, policies,
measurements, implementation version and model snapshot as well. A profile
can explicitly override a price or a carveout on a single study. Read
`physical_overrides` and the effective fields in `optimization.target`
alongside the base `constraint_revision`.

## Use a pinned target from Python

```python
import json
from pathlib import Path
from typing import Any

import proofline as pl
from proofline.source import from_ir

target: pl.ConstraintIR = pl.compile_constraints(config="examples/physical/target.toml")
assert target == pl.load_constraints("build/small.json")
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

## Check the generated program on a real device

The [hardware replay](../benchmarks/physical_replay.py) is an optional
experiment for an NVIDIA host with PyTorch, Triton 3.6 and CUDA Python
bindings. Run it from a checkout with the installed compiler:

```sh
mkdir -p build
proofline calibrate --measure --device cuda --n 4096 --out build/measured.json
python benchmarks/physical_replay.py --gpu build/measured.json > build/replay.json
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

| Block allowance | Stages | Modeled panel bytes | Loaded kernel shared bytes | Registers per thread |
|---:|---:|---:|---:|---:|
| 99 KiB | 3 | 24,576 | 16,384 | 48 |
| 16 KiB | 2 | 16,384 | 8,192 | 48 |
| 8 KiB | 1 | 8,192 | 8,192 | 49 |

The emitter fixes the schedule; the downstream compiler allocates the
buffers. The extra tail cases cover FP32, FP16, BF16, both backends and
transposed operands. Across 39 cases, 33 ran generated kernels whose
observed resource demands fit the corresponding targets. Six multiversion
calls with the left operand transposed used the reference layout path.
The replay compares generated results with an FP64 product rounded to the
output dtype and compares reference calls exactly with eager PyTorch.
