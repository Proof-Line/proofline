# Emitter-native domains · 2026-12-27

Starting at a456365. The [static adapter](../../cpp/src/transformation/graph_fusion_kernels.cpp)
and the [live adapter](../../cpp/src/application/engine.cpp) submit the
actual program, arithmetic format, projected machine and weighted observations
to [fit_launch](../../cpp/src/transformation/launch_fit.cpp). Its historical
name is retained at the native boundary. Given a physical target, it builds
the schedule from the machine. Only target-open, structural queries can
still use the prior portable geometry.

## Why the same hardware yields different spaces

* CUDA scalar GEMM uses a square CTA with eight rows of threads. The register
  tile contains edge/8 outputs per lane, so edge is any positive multiple
  of eight with 8×edge threads. Each of the two operands occupies an FP32
  shared array even on low-precision inputs. The lowering uses static
  arrays, so the bound is min(user bytes, 48 KiB); raising it would require
  a dynamic-array ABI and a function-attribute opt-in
  ([CUDA Programming Guide](https://docs.nvidia.com/cuda/cuda-programming-guide/03-advanced/advanced-kernel-programming.html)).
  A transposed panel can add edge × floor(32/edge) FP32 words of bank
  padding. The final stride-folding pass can expose another transpose;
  the remaining budget divided by this increment gives the maximum
  optional padding count. A shared executable respects all visited edges.
* Triton maps a dot to dyadic M/N/K blocks starting at 16, subject to the
  signed offset margin, physical capacity and first covering tile for
  each finite workload axis. Its binary CTA team is bounded both by
  resident whole warps and by distinct 16×8 accumulator fragments. A
  register estimate charges the entire K panel, not the abstract query
  solver's instruction fragment. Layout exchange reuses operand storage;
  charge max(exchange, staged bytes), never the sum. A pipelined prelude
  reads each source panel independently, while its one-stage version can
  forward its computed LHS. See the [AOT checks](validation.md).
* All K-loop stages from one through min(storage bound, ceil(K/BK)) are
  considered for known workloads. Stage count and warp count represent
  [Triton launch options](https://triton-lang.org/main/python-api/generated/triton.Config.html)
  rather than assertions about the final compiler's exact liveness.
  The [common ProductSpace](../../cpp/include/proofline/kernels/product_space.hpp)
  inverts register and panel capacity before pricing. Residency is
  recalculated only at shared-allocation cliffs. The priced solve examines
  interior stages even at fixed residency because prefetch ramp-up and the
  bandwidth-delay product can make an interior point preferable.
* [Vector launches](../../cpp/src/kernels/vector_domain.hpp) invert the
  same machine limits. CUDA can stream a row of exact width, with distinct
  shared partial buffers. A one-warp Triton reduction exchanges partials by
  shuffles, so zero user shared bytes still admits this path. More teams
  can reduce serial work while adding cross-warp communication; pointwise
  work can use more CTAs instead.

These implementation-family constraints are deliberately different from
a device's advertised matrix instruction and from a user's price model.
A [CUTLASS study on Ada](https://arxiv.org/abs/2411.16954) also reports
configuration-sensitive performance; its measured optimum on a different
kernel and GPU is not a launch restriction here.

## What is optimized

For emitted GEMM, one function fixes the frame (BN,BK,stages). Only (BM,
warps) can vary at the runtime M bucket. For each frame, aggregate weighted
observations with the **same M** before minimizing over that bucket, then
sum the bucket minima and choose the global minimum. This is equivalent
to comparing all implementable dispatch tables without materializing their
Cartesian product. CUDA uses an implicit square frame instead. The reported
candidate count counts individual physical geometry tuples, not tables or
compiler invocations. The cost of the selected tuple is obtained from the
same [FixedProduct](../../cpp/src/transformation/machine_gemm.cpp) used to
price a graph alternative. Ranking is a model optimum, not a measured
runtime claim; see [hardware replay](../derived-replay.md).

An axis of zero is open. When a latency quote is unavailable, compare
(1/BM + 1/BN + 1/BK) / (fill × issue rate × independent issue groups),
where fill counts useful vs masked work on known axes and groups are
resident CTAs × min(warps, SM partitions). This structural objective also
breaks timing ties, followed by scratch and warp count. At fixed geometry,
all stages ≥2 have identical pipelined issue rate. Adding a stage can
only grow the allocation and decrease residency. Therefore the two-stage
frame dominates every later frame for a wholly structural query, including
all its row buckets. The report still counts each member of each interval.

Geometry reuse is scoped to an invocation and its immutable machine
projections. Eligibility (dtype, semantics, operations) is checked first.
Cache entries hold only schedule/domain/issue and are keyed by projection,
backend, dtype, transpose, count of prelude panels and weighted workload.
A pointwise grid depends only on the backend and effective execution
limits. The last vector projection can therefore be reused across unrelated
pointwise expressions after checking eligibility. Reduction rows, which
depend on the population of rows in this workload, stay independent.
[Site-local execution state](live.md) remains separate.

## CPU controls

The [native regression](../../cpp/tests/transformation/launch_fit.cpp)
independently enumerates the feasible 12 KiB/128-thread, three-input
prelude domain for three weighted observations with two distinct M values.
It verifies candidate counts and the cost of the selected dispatch table.
Other controls cover singleton admission and a nonbinary CUDA interval.

Linux x86_64, GCC 13.3 C++23 -O3, 2026-12-27, D3 working tree with structural
dominance enabled vs the same translation unit compiled under another name
with only that dominance disabled. For seed 20261227, std::mt19937, test
128 cases each on A100, H100 and RTX 4090, FP32 and FP16. Vary user budget
from one byte through full SM capacity, max threads 1–1024, register
ceiling 1–255, one to five prelude panels, paired observations (0,N,K)
and (M,0,K2) with weights 1:2. All 768 reports agreed on issue, candidate
count and complete schedule. For a single unshaped H100 GEMM repeat 64
solves per group and take the median across 11 groups alternating which
implementation runs first:

| dtype | candidates | all-stage score | structural dominance |
|---|---:|---:|---:|
| FP32 | 5,369 | 164.59 µs | 71.89 µs |
| FP16 | 11,679 | 287.48 µs | 97.38 µs |

These figures time host selection including schedule assembly, excluding
device compilation and execution.


## Direct dispatch is still shape-aware

A static export fixes the implementation, not the value of every symbolic
axis. When a pointwise grid or a product has an open extent, the emitter
applies the selected dispatch table: flattened elements for pointwise and
flattened rows for GEMM. Triton memoizes the launch after the first call for
a shape, input dtype and alignment. The joint rotary and autograd launchers
have separate call ABIs but use the same expression as instrumentation.
An explicitly fixed workload still emits literal launch geometry.

A direct symbolic broadcast exposed an independent correctness issue:
for x:[1,M,3,8] and t:[1,M,1,8], t varies over *two* separated runs.
The single (offset/span)%numel indexing family reports span=0 when M>1.
Before the fix, torch.relu(x*t) selected a generated pointwise launch but
78/120 values differed from PyTorch at M=5 (seed 3070 after evaluating
M=1). [Direct layout binding](../../cpp/src/transformation/dispatch_specialization.cpp)
now lowers the separated axes as a sum of coordinates × live strides.
Known extents stay literals. The actual shape and stride are part of the
warm Triton specialization identity. This preserves the order of the
loads without expanding a repeated tensor into temporary storage.

D6 GPU control, 2026-12-27, RTX 3070 Ti Laptop GPU, torch 2.11 + CUDA
12.8. Compile with the H100 profile overridden to 96 threads/CTA, static
dispatch, numerical semantics and instrumentation. For M=1,5,11,513,11,5
(seed 20261227), compare FP32 relu(x*t), the joint complex rotation (two
inputs like x and two frequency inputs like t), and the autograd version
of relu(x*t) with two full inputs. The first two ran on both CUDA and
Triton, the last on Triton. All 30 results matched torch.testing.assert_close
and the emitted bucket; gradients of the summed training output matched
for both operands. Representative direct dispatch: CUDA 32×1 at the first
shape and 96×3 later, Triton 32×1,128×2,512×2,512×2,512×2,128×2.
[Portable regression](../../tests/source/test_physical_launch.py) exercises
the Triton interpreter without a GPU.

## Register grants versus pressure estimates

A request to compile against a smaller register file can be stricter than
the backend's own view of the device. A fragmentation formula predicts
demand but cannot control ptxas allocation; extra addresses, masks and
predicates live across compiler transformations. The [codegen helper](../../cpp/include/proofline/kernels/codegen.hpp)
keeps the normal backend defaults (see [NVIDIA's Ampere tuning guide](https://docs.nvidia.com/cuda/archive/12.8.1/ampere-tuning-guide/index.html))
and compares a tighter machine or explicit request via the inverse allocator.
At 8,192 words per CTA, two warps permit 128 words/thread and four allow
64. An 8,192-word SM split over four partitions instead allows 64 for up
to four warps and 32 at five. Emit the grant for the team actually used
by this dispatch through Triton maxnreg or CUDA __maxnreg__.
A hardware per-thread clamp of 33 differs from a query capped at 33
quantized registers: on SM90, the former permits 33 while the latter
permits 32. The [native control](../../cpp/tests/transformation/launch_fit.cpp)
checks both and verifies forward allocation at each CTA grant and one above.

The [PTX compiler documentation](https://docs.nvidia.com/cuda/ptx-compiler-api/)
states that a directive below the ABI minimum is raised. A control on the
installed NVRTC compiled a TILE=32 scalar GEMM for SM70/75/80/86/89/90/
100/120: maxima 5,16 and 24 all used 24 registers on that kernel. This is
the minimum enforceable directive, not a claim that every kernel consumes
at least 24 words. A planner with a smaller bound retains the reference and
reports the ABI mismatch. The same grant can cause spills and can change
performance; emitted allocation checks and GPU timing are distinct.

D7 repeated the 30 direct GPU calls above with an additional 4,096-word
CTA ceiling. The generated default was 128 registers/thread for one warp,
with 64 for two and 40 for three after allocation rounding. All outputs,
gradients and dispatch identities matched. See [validation](validation.md)
for offline CUBIN resource measurements and [derived replay](../derived-replay.md)
for actual loaded function attributes and hardware timing.

## Streaming row domains (D15 → D18, 2026-12-27)

D15 exposed an asymmetry: a physical standalone reduction could stream
or split a row, while an emitter capability check refused every row wider
than 8192. The index guard's tail margin is not a storage limit. In a
bound query, [kernel requirements](../../cpp/src/kernels/codegen.cpp) now
check arithmetic, rank, shape and the signed tensor-index domain without
first constructing the unbound portable launch table. The legacy one-pass
SDK table remains available when the target is open.

Each physical row bucket means inclusive logical width, block, warps.
One CTA processes one complete row. A block covering that width uses the
resident body. Otherwise it is a chunk and the CTA visits the full row,
including a masked final chunk. The emitted family solves this one-CTA
problem, distinct from standalone studies that can select split workgroups
and an extra merge launch. See [vector_domain.hpp](../../cpp/src/kernels/vector_domain.hpp)
for the generated pressure, team, on-chip storage and issue model.
A free normalized suffix records an axis count rather than the sizes from
one call: x.shape[-2:] is different from the literal (3,7), even when
both produce 21 columns in one example. A weight.shape expression may
define the same suffix only when the weight is a checked affine port.
The guarded dispatch compares each trailing extent and rechecks affine
shape at a cache miss. The static dispatch retains its caller's rank
contract. Both compute the product of those extents before table lookup.

CUDA and Triton deliberately differ. [CUDA](stream-cuda.md) uses shared
storage proportional to physical row residency plus one reused partial
per warp; the single-warp streaming case uses shuffles alone. It performs
two passes for streamed RMSNorm, three for LayerNorm and Softmax.
[Triton](stream-triton.md) reuses the register tile and recomputes its
typed input expression during a second pass, using translated centered
moments and an [online softmax normalizer](https://arxiv.org/abs/1805.02867).
The explicit shared exchange is one FP32 partial per warp for a multiwarp
CTA. Compiler layout conversion can otherwise introduce extra storage:
matching the logical mask on the affine address as well as the actual
load removed a measured 4096 → 32 B SM86 allocation miss for 4×8193.
[Training](stream-autograd.md) carries a separate register-pressure model
for live adjoints, keeps row moments only when required, and uses the same
geometry through backward.

[Telemetry](../../cpp/python/transformation/launch_schedule.hpp) reports
schedule.row (one observation) or schedule.rows (multiple distinct
row-count/width pairs). Fully symbolic inputs still expose the complete
dispatch table. For R rows, C columns, P data inputs, A affine inputs,
u passes and element width e, the logical forward request volume is
R C e (P u + A + 1), plus private FP32 row statistics for training.
Aliased uses of one input slot share a load. An affine vector is reread
for each row. This is schedule.row.requested_bytes. The [outer-memory
estimate](../../cpp/src/transformation/graph_fusion_cost.cpp) starts with
the distinct input and output buffers, then adds activation rereads at
the reduction policy's cache-traffic fraction if the resident working
set fits, otherwise in full. Profiles can deliberately price a compressed
byte rate; this cannot affect the emitter's pointer ABI or physical scratch.
The model applies SM-wave fill and partition issue to resident and streamed
rows alike; the baseline is a prediction, not a measured execution time.
The native Cost layout is unchanged.

D17 independent three-axis CPU control (Torch 2.11 + Triton 3.6,
TRITON_INTERPRET=1, seed 20261227): residual LayerNorm with literal
epsilon 1e-5, input shape [2,A,B,C], weight and bias [A,B,C],
x.shape[-3:], H100, memory objective, instrumented static/multiversion/
adaptive. Suffixes (1,3,7) → (2,3,4097) → (2,2,32064) → (1,3,7) gave
12 matching PyTorch outputs (rtol 3e-5, atol 3e-6) and 32×1 → 4096×4 →
4096×4 → 32×1 on each mode. Guarded modes retained the original shape
error and reported reference:weight for (1,7,3), despite its identical
element count. See [validation](validation.md) for the numerical, AOT
and driver controls and [live](live.md) for specialization overhead.

D18 [example](../../examples/physical_rows/model.py), ResidualNorm BF16
4×16384, fixed H100, memory query: ordinary Triton uses 16384×8, one
pass, 32 shared bytes, 524288 requested vs 425984 modeled outer bytes.
At 32 threads per CTA it uses 2048×1 with eight chunks and two passes,
zero shared bytes, 786432 requested vs 491520 modeled outer bytes. The
corresponding CUDA frames are 1024×32 (16 chunks, 128 shared bytes) and
32×1 (512 chunks, zero shared bytes), both two passes. The register
estimate is *unconstrained live pressure*, before spills/reuse, not a
claim that ptxas allocates more than its physical grant. E.g. 284 and
287 estimated words in this Triton comparison trigger a spill penalty;
the residency estimate and codegen directives respect the grant.
D18 integrated controls: 144 native tests; 70 focused source tests,
114 surrounding source tests (3 additional GPU-only skips for this CPU
run). The [hardware witness](../derived-replay.md) separates resource
checks and device execution from these host timings.

## Row lifetime, grants and occupancy (D19)

The normalized extent, block and warp count select the [row ABI](stream-cuda.md).
The schedule exposes `estimated_registers_per_thread` before spills,
`register_grant` as the lesser of 255 and the inverse allocator's
quantized capacity for that team, and `registers_for_residency` as the
lesser of the first two. The latter is the raw per-thread input to the
forward allocator; it accounts for register allocation quanta and partition
placement when computing resident CTAs. Unknown occupancy yields null for
both grant and residency input. Actual compiler allocation remains an
independently observable quantity. The [driver probe](validation.md)
compares all three against actual launches.
