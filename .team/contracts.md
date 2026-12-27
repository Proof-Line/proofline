# Binding a physical environment to a model

2026-12-27 · Proofline 2.3.0, main 58a6fe3 → 2f2886b (IR), 22e09d2
(scheduling), 09c74de (source), 6a99c71 (live compiler). For a runnable
example see [the compiler walkthrough](../docs/constraint-ir.md).

The original admission counts below describe the explicit policies in
that revision. For generated domains and their replay names, see
[the physical inverse and selection rules](derived-domains.md) and
[updated hardware observations](derived-replay.md).

## Decisions to preserve

- [Saved definitions](semantic-reuse.md) are still `proofline.source.v1`.
  [SourceSession](../cpp/src/application/source.cpp) keys linkage on the
  semantic binding and reuses a complete study on physical value equality.
  Source destinations and display labels are outside this calculation.
- [Hardware lowering](../proofline/hardware/constraints.py) combines the
  resolved rate profile, active architecture, ISA aliases and format
  layouts. [The shared schema](../cpp/src/resources/constraint_fields.hpp)
  defines both structural identity and the independent JSON adapter.
  Preserve the legacy profile revision for its existing consumers.
  [Catalog coverage and timings](physical-inventory.md) include all 41
  packaged targets. A detached replay owns its format namespace; in
  particular the current configuration may reuse a previous spelling.
- [Source options](../cpp/python/application/source_options.cpp) consume
  the environment selected by the host. A mixed profile can contain
  device readings, workload placement and measurements. Resolve an
  identified machine once. A local rate or carveout override remains
  visible next to the base revision. A site pin chooses among realizable
  alternatives. A budget is a request term.
- The [launch contract](../cpp/src/transformation/launch_fit.cpp) checks
  every dispatched tile. Price the selected panels and emit that same
  implementation. A custom off-chip price per element is independent of
  a dense pointer ABI: use the actual element width for mandatory
  allocations and shared-memory demand. The [FX checks](schedule.md)
  additionally distinguish the requested dtype from an observed sample.
- The [live compiler](launch/live.md) can share emitted launcher code
  across identical sites within one workload. Counters and admission
  state remain separate. A retained trace can be evaluated across
  devices without rerunning the Python model, batching targets by storage
  layout under the original execution dtype.

## Device replay

[Physical replay](../benchmarks/physical_replay.py) and the [offline
sweep](launch/validation.md) measure different facts. For the former:
Linux x86-64 on WSL, i9-12900H, RTX 3070 Ti Laptop GPU (SM86, 46 SMs,
8 GiB), CPython 3.13.15, GCC 13 Release, PyTorch 2.11.0+cu128,
Triton 3.6.0 and cuda-bindings 12.9.11. Use the commands in the
walkthrough, N=4096 for calibration, seed 22127 for replay. The measured
FP32, FP16, BF16 and FP16-accumulate rates were 8.397, 34.187, 35.035
and 49.556 TFLOP/s respectively. Device bandwidth was 417.294 GB/s.

The compiler consumed the original hardware image and simulated tighter
block-level allowances. Among 39 cases, 33 executed generated code,
including static paths with strided inputs, and six multiversion cases
with the left operand transposed used the layout guard. All three calls
per case agreed with the respective numerical oracle. All 33 generated
cases passed `evaluate_launch` after substituting [CUDA driver function
attributes](https://docs.nvidia.com/cuda/cuda-driver-api/cuda-driver-api/group__CUDA__TYPES.html)
and the actual dynamic shared bytes. The loaded functions used 30–128
registers per thread and reported zero local bytes per thread. Modeled
residency from those inputs was 5–16 thread blocks per SM.

| Result dtype | Generated cases | Maximum absolute error vs rounded FP64 | Maximum relative L2 vs FP64 |
|---|---:|---:|---:|
| FP32 | 13 | 1.297e-4 | 5.661e-7 |
| FP16 | 10 | 0.03125 | 2.072e-4 |
| BF16 | 10 | 0.25 | 1.665e-3 |

The fused numerical contract accumulates before converting the result.
Eager BF16 matmul can round during reduction: in an exploratory 257×513
by 513×128 case it disagreed with the rounded FP64 result in 6,786 of
32,896 elements. Turning off reduced-precision reduction gave one
disagreement, and the fused path gave five. Use rounded FP64 for
generated paths and the exact eager result for layout fallbacks.
The evidence establishes launch fit for these binaries, separately from
performance. Compiler panel estimates and actual allocation differ.

## Installed consumers

The [binary distribution check](../tests/packaging/check_wheel.py) reopens
both images after removing the configuration and model files. On CPython
3.13 the wheel built from the source distribution ran this journey with
only Proofline installed. The [external SDK](../tests/packaging/native_consumer/study.cpp)
links the installed static library with its exported CMake configuration.

With the `examples/physical` machine and stock query defaults, the installed
CLI reported these feasible/evaluated counts: GEMM 337/2016 (256×64×1024
FP32), attention 12/144, MoE 24/432 and reduction 45/45. With the optional
framework available, `compile` and `optimize --depth kernel --emit-source`
gave the same plan ID for the example projection, FP32 inputs, numerical
Triton and a synthetic scenario of shape [256,1024], reference_us=30 and
kernel_us=1. The FX command produced one kernel and passed CPU parity.
These controls check cross-interface identity and use synthetic observations
only to exercise the installed branch.

In the [scaffold path](../proofline/compiler/kernel_forge.py), an empty
domain has no priced launch. The [CLI](../tests/commands/test_physical_scaffold.py)
distinguishes an answered domain query from a failed request to write a
file. Explicit starter edits can be rendered independently; estimates
remain attributed to the base schedule when it exists.
