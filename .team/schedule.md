# Physical scheduling and FX emission · 2026-12-27

The reusable GEMM target is [gemm_target](../cpp/src/kernels/kernel_catalog.cpp).
The native catalog and [host policy binding](../cpp/python/kernels/gemm_search.cpp)
pass a resolved ConstraintIR plus a search-policy fallback for missing L2
bandwidth. The active catalog still owns tiling, ordering and bank-repair
policy. The target owns the spelling-sensitive ISA lookup, numerical storage
width, rates, effective memory and occupancy limits. A loaded snapshot alone
is sufficient for [schedule recommendations and exact domain questions](../tests/scheduling/test_gemm_constraints.py).
A human pipeline template belongs to the original host record; detached
reports describe the actual instruction and stage count.

## Why the FX tile must be chosen before emission

A general GEMM winner can use Split-K, Stream-K or a specialized persistent
grid. [FX code generation](../proofline/compiler/lowering/gemm.py) implements
one data-parallel grid. Its FP8 epilogue owns a 128-column scale, or a single
masked tile for shorter outputs. Changing N or the warp count after checking
the tile can invalidate an otherwise admissible allocation. For instance,
the test's 4 KiB carveout permits a BF16 16x64x16 tile at one stage, but not
a 16x128x16 tile even before including the SM's reservation. The
[native planner](../cpp/src/kernels/gemm_search.cpp) therefore fixes scale
width, clips the warp team to available fragments and scores only realizable
launches. If no candidate fits, retain the corresponding FX operations
and include the reason in the report. Product stages, warp counts and
all tile dimensions flow into the launcher unchanged. Only the emitted
shape is validated here; estimated registers may differ from compiler output.

## Observations

Baseline main 58a6fe3 versus working tree (typed constraints, application
pass 3), GCC 13 Release, CPython 3.13.15, Ubuntu 24.04 on WSL, i9-12900H.
Nine fresh-interpreter pairs alternated order on CPU 8. Times are medians
of process CPU microseconds per operation with GC disabled during batches.
Use the bundled h100 target and BF16; cycle through (M,N,K) dimensions
(1,4096,4096), (64,128,512), (192,2304,5120), (4096,4096,128).
For the shape sweep and FX bind add the iteration number to M. For the
public solve use top_k=3; the prepared native planner search uses batch=1,
max registers=255, top_k=3 and all modes. The FX bind uses ordinary GEMM
without an FP8 epilogue. Results are CPU planning times, not GPU speedups.

| Operation | Calls / process | Before | After |
|---|---:|---:|---:|
| Public solve (warm) | 3000 | 31.81 | 30.68 |
| Shape sweep with reports | 300 | 393.40 | 374.13 |
| Prepared native planner search and Python row conversion | 500 | 224.97 | 234.51 |
| FX launch selection, changing M | 300 | 189.34 | 64.82 |
| FX launch selection, fixed cycle | 10000 | 2.53 | 2.30 |

All four recommendation workloads retained the same evaluated and feasible
counts and winning rounded latency. The clear difference is FX selection:
skipping competing non-emittable grid families reduced its CPU cost. Small
changes are within run-to-run variation (paired intrinsic planner times ranged
from 0.93x to 1.12x). Retaining repeated occupancy diagnostics avoided
recomputing rejected allocations across nearby shapes.

With torch 2.11.0+cu128, Triton 3.6.0 and an RTX 3070 Ti Laptop GPU, the
measured sm86 profile was saved and restored through JSON. An incompatible
catalog override of max_threads_per_cta=1 was active while compiling the
pinned snapshot. For ReLU(x @ w + b), seed 826, FP16 tensors, the launches
below all reproduced the original checkout's generated outputs bit for bit
on the same inputs. Each compiled image had zero reported spills, and its
register and dynamic shared-memory metadata, fed back to evaluate_launch,
admitted at least one resident CTA.

| M, N, K | Tile M, N, K | Warps, stages | Registers/thread | Dynamic bytes |
|---|---|---|---:|---:|
| 77, 257, 128 | 16, 32, 16 | 4, 1 | 48 | 1536 |
| 1, 15, 127 | 16, 32, 16 | 4, 1 | 40 | 1536 |
| 192, 2304, 5120 | 128, 128, 64 | 8, 3 | 170 | 65536 |
| 4096, 4096, 128 | 128, 128, 64 | 8, 3 | 170 | 65536 |

Parity with the original **generated** kernel is distinct from parity with
eager FP16 arithmetic. Both builds retain FP32 accumulation and epilogue
evaluation. At K=5120 both had max absolute difference 0.375 versus eager
FP16 and relative L2 error 7.42e-5 versus an FP32 execution rounded once
to FP16. This comparison checks target binding, not universal equivalence.

A separate offline compile for sm90 of ReLU(x @ w) with an FP8 output
epilogue, BF16 inputs and (4096,4096,128) selected 256x128x16, 8 warps and
one stage. Triton reported 12288 dynamic shared bytes; cuobjdump reported
255 registers per thread, 1024 static bytes, and zero local/stack bytes.
The h100 occupancy model admits one CTA for these quantities. This is
compilation evidence only for that target.

## ISA and physical dtype replay (wheel pass 7, 2026-12-27)

[FX admission](../cpp/src/kernels/codegen.cpp) distinguishes an FP8 cost
channel from the actual E4M3FN conversion. Triton 3.6.0's NVIDIA compiler
enables fp8e4nv at sm89 (see CUDAOptions in
[compiler.py](https://github.com/triton-lang/triton/blob/v3.6.0/third_party/nvidia/backend/compiler.py)).
The [regressions](../tests/scheduling/test_gemm_constraints.py) exercise
A10G rejection and an explicitly disabled H100 feature, TF32/BF16 on T4,
and the enabled H100 case. In the first four cases the original group runs
via FX operations. A separate probe compiled double-precision dot on sm90:
a fixed FP32 accumulator had conflicted with the promoted FP64 loop value.
The launcher now chooses the matching accumulator type at Triton compile time.

FX ShapeProp can use FP32 samples while a query requests BF16. Price
the two launch widths independently, retain the sample route in
`kernels[].sample_dispatch`, and list physical alternatives in `launches`.
Every unmatched operand pair goes to the original operations in the
stitched program. On sm90 with a 4 KiB/SM limit, offline compilation of
256x256x128 GEMM+ReLU yielded BF16 16x64x16 (2560 dynamic bytes), FP32
16x16x16 (2048 dynamic bytes). Reusing the BF16 tile for FP32 had consumed
5120 bytes before the 1 KiB reservation. On a 3 KiB/SM H100 model the
test uses the reference path for FP32; the BF16 candidate remains available.
A 16x4096 softmax with exactly 1 KiB/SM now selects one warp, consuming 0
dynamic bytes in the offline compiler.

Real RTX 3070 Ti Laptop GPU runs with an A10G sm86 profile and simulated
carveouts confirmed these contracts (torch 2.11.0+cu128, Triton 3.6.0,
seed 826, FP32 ShapeProp; product case as above). The 4 KiB BF16 variant
used 37 registers, 2560 dynamic bytes and matched eager exactly. The FP32
variant used 40 registers and 3072 dynamic bytes (maximum absolute
difference 2.29e-5). Both 3 KiB variants used 2048 dynamic bytes.
The 1 KiB softmax used 176 registers, 0 dynamic bytes, and max absolute
difference 9.31e-10. The FP64 ReLU product at 100 KiB matched eager
exactly. All six compiled kernels reported zero spills. The architecture
limit was simulated; comparison used actual kernel metadata against that
limit, not a physical reconfiguration of the GPU.

## Modeling price versus physical pointer width (wheel pass 9, 2026-12-27)

A synthetic format row can ask what traffic would cost if each FP32
element occupied one byte. ReLU(x @ w) with M=N=256, K=128 on H100 with
a 4 KiB/SM carveout used to choose a 16x64x16 tile, which needs 5120 B of
actual FP32 storage before reservation. [FxGemmPlanner](../cpp/include/proofline/kernels/kernel_catalog.hpp)
now binds bank geometry, stage and fragment allocations to the actual
[emitted element type](../cpp/include/proofline/kernels/codegen.hpp).
The [schedule scorer](../cpp/src/kernels/schedule.cpp) retains the requested
traffic price independently; arbitrary schedule studies keep the configured
width throughout. The [regression](../tests/scheduling/test_gemm_constraints.py)
uses 1, 4 and 8 B prices: the H100 model's ordinary feasible counts were
96, 10 and 0, yet all three generated a legal physical implementation.
At 1 B the offline sm90 build selected 16x16x16, 2 warps, 1 stage and
reported 2048 dynamic bytes, or 3072 B including reservation.

For a real RTX 3070 Ti Laptop run, bind the A10G sm86 profile with the same
4 KiB hypothetical limit, seed 826, PyTorch 2.11.0+cu128 and Triton 3.6.0.
FP32 launches with 1, 4 or 8 B traffic prices all selected 16x32x16,
4 warps and one stage; actual allocations were 40 registers/thread, no
spills and 3072 dynamic shared bytes (4096 B with reservation). The model
reported 131072, 524288 and 1048576 fused HBM bytes respectively. Each
launch had maximum absolute error 2.29e-5 against eager FP32.
