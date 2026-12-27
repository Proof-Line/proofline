# Physical launch selection — 2026-12-27

## Baseline pressure point

At 58a6fe3, for `torch.relu(x @ y)` with FP32 x:[256,1024], y:[1024,64],
use `proofline.source.from_spec`, stage=optimize, semantics=numerical,
objective=memory, backend=triton, gpu=h100, profile={'smem_per_sm_kb': b}.
At b=48 and 25 the generated fuse candidate won with 24,576 bytes of
modeled scratch. At b=24, 17, 16, 9, 8, 2 the gpu_choices list was empty.
The 1 KiB reservation separates the 25 and 24 KiB cases. The original host
extension used in this discovery probe preceded the autograd change. The
[offline reproduction](launch/validation.md) used a fresh baseline build.

## Where the launch lives after integration

- [Static](../cpp/src/transformation/graph_fusion_kernels.cpp): prepare the
  preferred matrix schedule for the plain, prepared-weight or prelude
  product. [Fit](../cpp/src/transformation/launch_fit.cpp) a single panel
  and stage count for all runtime row buckets before costing. The
  [machine model](../cpp/src/transformation/machine_gemm.cpp) applies
  rounding and reservation. The [dispatcher](../cpp/src/transformation/dispatch_codegen.cpp)
  retains each chosen bucket and limits optional padding if a transposed
  access emerges at binding.
- [Live](../cpp/src/application/engine.cpp): keep the fitted program next
  to its kernel specification. The portfolio and the launch source must
  agree on exact and shape-open guards. A shape scenario contains only the
  first operand; the current live specialization estimator approximates
  N by K. [Timing and code sharing](launch/live.md).
- [FX](../proofline/compiler/lowering/gemm.py): price the supported
  data-parallel grid and any fixed scale width before emission. Generic
  schedule winners can have other grid semantics. [Measurements](schedule.md).

The CUDA scalar GEMM emitter uses 8 × block threads and two explicitly
widened panels. For row kernels the CUDA reduction buffers and the
Triton logical width have different storage rules. See the [actual
resource and numerical results](contracts.md#device-replay) and the
[standalone reproduction](../benchmarks/physical_replay.py).
