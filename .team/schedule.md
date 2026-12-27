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


## Derived families and emitted limits (2026-12-27, from a456365)

The default policy now delegates all seven geometry axes to the native
generator. The old explicit Cartesian list remains available as
`gemm_legacy`. The [Python query](../proofline/scheduling/schedule_solver.py)
and its CLI can inspect a stage window without affecting rank or proof.
D4 release, H100 BF16 (1024,4096,4096) at default 255 registers:
183 panels, 68,164 nonempty windows, 303,514 feasible candidates and
18,300 actual price evaluations. A (64,128,32,8) data-parallel slice
used 12,352 B/stage within 232,448 B of user shared memory: 18 stages
by storage, 128 by the reduction loop. The interpretation of the old
[FX memory experiment](../tests/scheduling/test_gemm_constraints.py) changed:
FP32 16×16×16 now fits *exactly* at 3 KiB per SM, two warps, one stage
(SM86 compiled: 62 regs, 2048 B + 1024 B reservation, no spills); at
2.5 KiB only BF16 fits. An explicit width pin must also intersect the
one-writer FP8 scale contract.

RTX 3070 Ti Laptop, torch 2.11 cu128, Triton 3.6.0, pinned SM86 A10G,
seed 826. FX ReLU(x @ w) generated legal BF16 and FP32 launches for
(M,N,K)=(77,137,231), (512,256,512), (55,715,4096), (256,4096,4096),
(512,8192,127), (192,2304,5120). No kernel reported spills. BF16
(512,256,512) used 32×128×64 with 32 warps and 3 stages. The wide-N
case used 64×512×16 with 16 warps, one stage. Comparing BF16 GPU
reference libraries directly can be misleading: FP32 accumulation
was closer to FP64 than the default reduced-precision library result.
For the last shape, RMS error versus the FP64 reference rounded to
FP32 was 0.08426 (generated) versus 0.16033 (eager); FP32-accumulator
matmul, converted to BF16, matched under rtol=atol=0.01 across all six.
The [Forge split test](../tests/compiler/test_forge_constraints.py)
uses exact integer data, a non-divisible K tail, three owners and
broadcast batches (2,1) and (1,3). Each CTA writes its own FP32 plane;
one launch writes all partials before the reduction.

### FX strip-mining under register pressure

At D6, only the FX row emitter supported both a single-pass and a multi-pass
loop. The [D18–D24 source and Forge paths](derived-replay.md#wide-rows-and-bounded-partials)
now select their own ownership and scanning protocols.
Its [launch policy](../cpp/src/kernels/fx_vector.hpp) can keep the selected
warp team while reducing the binary chunk size. Reserve the CUDA ABI floor
for scalar values and allow one FP32 intermediate per lane per remaining
word. This is a working-set estimate, not a legality test. The compiler
receives the actual effective limit from the shared register allocator.

D6 comparison on the same laptop, random FP32 softmax rows of width 4096,
seed 427. Reduce the SM86 shared budget to 1 KiB (one warp by shuffles,
zero dynamic bytes), then change only BLOCK_N and maxnreg. Each entry is
the median of seven CUDA event measurements of eight CUDA Graph replays
of 24 launches, alternating traversal order, hot data. Columns are
microseconds per launch. Every result matched torch.softmax; largest
observed absolute error < 3e-9.

| register cap | rows | 4096 | 2048 | 1024 | 512 | 256 |
| ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| 64 | 16 | 12.432 | 8.768 | 7.125 | 7.893 | 11.525 |
| 64 | 512 | 138.779 | 75.189 | 60.992 | 61.381 | 61.707 |
| 96 | 16 | 8.331 | 5.813 | 5.952 | 6.576 | 9.616 |
| 96 | 512 | 91.312 | 61.168 | 61.051 | 61.200 | 61.627 |

The selected 1024 and 2048 chunks compiled to 54 and 93 registers,
respectively, both with zero reported spills, down from 246 and 168
spill slots for the full-width variant. This measurement is specific to
the workload, target and compiler version, not a universal ranking rule.

## Executable row feedback · D18 · 2026-12-27

A row trial owns the team, split, chunk, iteration tile and vector width
together. [Search](../proofline/compiler/tuning/search.py) intersects a
manual tuning team list with the selected row policy **before** ranking.
The proposal pool includes the single-owner and split winners even when the
shortlist covers only one protocol. The usual calibrated ranking still chooses
the batch. [Feedback](../proofline/compiler/tuning/mutations.py) resolves the
measured point against its pinned target. A spill changes the register budget
and re-solves the row; a wave hint selects the first ranked point improving
wave efficiency. The exact edited trial owns its launch recommendation,
workspace, source, price and signature. Eager timing stays calibration data.
A legacy streaming tile missing the split coordinate retains its one owner.

[Reproduction](../tests/compiler/test_row_feedback.py): D18, BF16 RMSNorm
4 × 16384, stock H100 vs [bandwidth overlay](../examples/physical_rows/low-bandwidth.toml).
Submit synthetic 12/13 µs observations for the initial pair, retry after
reload under a conflicting splits=[1] profile, and request ten trials. Every
returned trial replays as a direct Forge query. The bandwidth overlay yields
a 10-way split (160 B workspace, two launches, PDL, modeled 4.050 µs) and
the single-owner alternative (0 B workspace, one graph launch, modeled
7.554 µs). The recorded device floor is 2.000 µs for the split; adding the
portfolio wall as another device floor would double-count dispatch. On an
RTX 3070 Ti Laptop GPU (SM86), both proposed ownership protocols executed
with the same BF16 input and agreed with the FP32 RMSNorm reference cast to
BF16 (rtol 0.008, atol 0.001). The GPU check verifies generated code, not
H100 latency.

## AutoLoop concrete schedule evaluation · 2026-12-27 · D21 integration

[Experiment adapter](../proofline/experiments/optimization/schedules.py) ·
[Reproducers](../tests/experiments/test_physical_schedule_trials.py)

`prune_and_rank_candidates(..., gpu=ir)` binds the detached format table
while preserving the active search policy. Use `config.backend` to select
model/Triton or GEMM CUDA; `config.lowering` selects the row family. The
adapter applies concrete choices before ranking. An experiment with
`defaults.optimization_tiles.selector_pool_size = 1` can still inspect an
exact split row, asymmetric CUDA strip, GEMM, attention or MoE panel.

A `triton_config` fixes its axes, including a declared pipeline deeper than
the number of useful K iterations. The same planner inspection as Forge
determines pointer storage, output exchange, register pressure, warp team
and workspace. AutoLoop keeps its wave-adjusted throughput convention and
charges both writes and reads of partials, with the calibrated traffic price.
For a 16×16×16 tile a 4-warp request exceeds the two independent MMA
fragments; the existing traffic-only fixture now uses two warps and still
checks 6,656 bytes. A BF16 64×64×16 tile needs a 4,096-byte stage but an
8,192-byte output exchange, rising to 16,384 bytes for FP32 partials.

Use `metrics.workspace_bytes` and `est_mem_mb_raw` for arithmetic. The
4×16,384 BF16 RMSNorm split-10 example above is denied at 159 bytes and
admitted at 160 bytes. In both reports the rounded MB field is 0.0002.
Earlier MiB- and MB-only reports retain their original conversion path.

### Workspace is a query bound · D22 · 2026-12-27

[AutoLoop selector tests](../tests/experiments/test_physical_schedule_trials.py)
and [AutoOpt replay](../tests/compiler/test_workspace_feedback.py) distinguish
three inputs: the pinned device capacity, the family query, and a candidate
request that can tighten that query. The physical revision is invariant.
Zero is a real workspace-free query. In AutoLoop, decimal MB must be inverted
at the float rounding boundary: 249 / 1e6 multiplied back rounds below 249,
and the float just below 160 / 1e6 multiplied back rounds *to* 160. The query
admits the former and excludes a 160-byte leaf at the latter.

At selector pool size 1, D22 generated these BF16 Triton winners before
ranking. Values are modeled for H100; the row uses the bandwidth overlay.

| Workload | Open split | Byte cap → split | One byte less → split | Zero → split |
|---|---:|---|---|---|
| RMSNorm 4 × 16384 | 10 | 64 → 4 | 63 → 3 | 1 |
| Attention Q=1 KV=32768 H=1 D=128 | 8 | 1548 → 3 | 1547 → 2 | 1 |
| GEMM 64 × 128 × 65536 | 4 | 98304 → 3 | 98303 → 2 | 1 |

For the 64-byte row, post-filtering the single displayed winner had produced
a 6.554 µs single-owner alternative instead of the admitted 2.706 µs split.
An empty intersection now triggers a diagnostic replay of the *same*
selector with only the caller allowance removed. It reports the required
bytes of an over-budget geometry, never a successful replacement. AutoOpt
keeps the byte allowance in its workload identity through reload, tightening,
feedback and retries; each executable trial records its actual workspace.
