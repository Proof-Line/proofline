# CUDA streaming-row lowering · 2026-12-27

Starting at a76ddaf (D15), tested with the row changes for D16.
The [CUDA emitter](../../cpp/src/kernels/emit_cuda.cpp) consumes
[launch buckets](../../cpp/src/kernels/vector_domain.hpp) keyed by **logical
width**. The first field of a bucket is an inclusive bound on width. Its
block and warp count select the implementation; length, row count and
coordinate maps remain facts about tensors.

## Contract

The driver grid is always numel / normalized_width. For a live reduction, width is
a launch scalar computed from the product of the trailing axes. A fixed
suffix has the product of its extents compiled into the source. When width exceeds block,
the CUDA block is one element per thread, hence block = 32 × warps.
Pass this chunk depth as TILE through the existing CUDA image key.
A lane updates its partial at offsets lane + k × TILE while the offset
is inside the row. The row base and offsets use unsigned indexing and stay
inside the existing tensor address guard. No array scales with the
streamed width. When width ≤ block, TILE=0 selects one-pass residency.
This sentinel allows the same CUBIN to handle a range of resident widths.

The [shared demand contract](../../cpp/include/proofline/kernels/emission.hpp)
is 4 × (partials + resident) bytes. For a single warp, partials = 0 and
the aggregate comes from lane 0 via a synchronized shuffle. For larger
teams partials = warps, one FP32 word per team member warp. All lanes
read the result before the next use of the same workspace. See the [CUDA
synchronization and shuffle semantics](https://docs.nvidia.com/cuda/cuda-programming-guide/05-appendices/cpp-language-extensions.html).
A row of up to 32 elements needs just one register per lane. Otherwise
resident = width in the single-load path and zero in the streaming path.
The allocation is dynamic, including for a constant width. D19 takes the
CTA and per-SM capacities (including the reservation and quantum) as the
allocator's limits. The [48 KiB default](https://docs.nvidia.com/cuda/cuda-programming-guide/03-advanced/advanced-kernel-programming.html)
is a host launch boundary, not the physical row limit. Legacy target-open
launchers retain their existing guard and storage contract.

The [driver](../../proofline/compiler/specialization/cuda_runtime.py)
checks the actual device opt-in limit only when the payload plus partials
exceeds that default. A direct static call preserves its selected geometry:
oversize requests diagnose the device ordinal, bytes requested and bytes
available. A guarded dispatch checks the entire region before running any
producer, reports `reference:shared_memory` on capacity mismatch, and runs
the original graph. On success the driver raises
[CU_FUNC_ATTRIBUTE_MAX_DYNAMIC_SHARED_SIZE_BYTES](https://docs.nvidia.com/cuda/cuda-driver-api/group__CUDA__EXEC.html)
under the loader lock, only updating its record after a successful call.
The key is the existing compiled function identity (context, generated
source, dtype and TILE), independent of stream and shape. A warmed launch
can rely on the grant from its own cold call even if another width raises
it again. The scalar GEMM emitter uses static arrays and remains separate.

RMSNorm accumulates squares and then normalizes. LayerNorm shifts by the
first rounded element, reduces the shifted mean, reduces centered squares,
then applies scale and bias. Softmax reduces the maximum, sums exponentials
relative to that maximum, then normalizes. The streaming forms re-evaluate
the same rounded SSA prefix on every scan, using two full input passes for
RMSNorm and three for LayerNorm and Softmax. LayerNorm also reads one
uniform anchor from the beginning of each row. Affine parameters are
consumed only in the output pass. Streaming sums include a per-lane
compensation term for long serial chains. The one-load variant instead
reuses the resident intermediate. [Native controls](../../cpp/tests/kernels/emission.cpp)
exercise the dynamic tile, launch ABI and fixed three-axis index maps.

## Independent probe

Platform: Linux WSL2 x86-64, Python 3.13.15, Torch 2.11.0+cu128,
cuda-bindings 12.9.11, cuobjdump 12.8.90. Generate a standalone module by
emitting cuda_graph_preamble(true), cuda_graph_runtime(), and calls to
cuda_graph_launcher. Use expressions x + residual followed by RMSNorm
with scale, LayerNorm with scale and bias, and Softmax. The dynamic
signatures use 4 rows, contiguous data, and optional live epsilon.
Probe the real generated sources with _cuda_image(source, 86,
torch.bfloat16, tile) and cuobjdump -res-usage, using TILE=0,32,96,1024.
All 12 CUBINs reported zero static SHARED, STACK and LOCAL. Host launch
dynamic bytes are additional.

| Kernel | TILE=0 registers/thread | TILE=32,96,1024 registers/thread |
|---|---:|---:|
| RMSNorm | 19 | 26 |
| LayerNorm | 23 | 32 |
| Softmax | 24 | 32 |

The RTX 3070 Ti Laptop GPU numerical run (torch seed 20261227) compared
outputs with the corresponding torch.nn.functional operators. Use FP32,
BF16 and FP16, abs/relative tolerances 2 × finfo(dtype).eps + 1e-5,
widths 1, 17, 32, 33, 37, 77, 1024, 1025, 8193, 16384, 128256, 128257.
A direct table (32,32,1), (37,37,2), (80,90,3), (1024,1024,32),
(8193,32,1), (max_elements,1024,32) exercises lane, shared, partial-warp
tail and streaming modes; epsilon=1e-5. A second launcher uses prepared
block=32/one warp at all widths, with epsilon 0.005 on the cold call and
0.013 on a warmed call with fresh input and affine tensors. For RMSNorm
and LayerNorm also use a fixed normalized suffix (4,4097) over four rows,
again using 32 lanes. All 330 comparisons passed. These probes isolate
the lowering from the domain optimizer; measured register counts are
observations of this compiler and source, not a universal bound.

D17 adds a varying multi-axis suffix. Repeat the direct, prepared and
warmed RMSNorm and LayerNorm calls with dynamic_axes=2, seed 20261227,
FP32, shapes (4,3,7), (4,7,11), (2,3,2759), (4,4,4097) and (1,4,32064).
The last two dimensions jointly determine row width and affine shape.
Use epsilon 1e-5, 0.008, 0.02, respectively, replacing all four tensor
ports on a warm LayerNorm call and all three on a warm RMSNorm call.
All 30 outputs matched eager PyTorch within 2e-5 absolute and relative
tolerance on the same laptop GPU.

A separate D17 control bound the two-axis suffix through address maps
at shape (2,4,4097). Use an activation with strides (32776,8194,2) from
x[:,:,::2], residual strides (0,4097,1), and scale strides (0,8194,2) from
a view with storage offset 1. LayerNorm bias strides are (0,4097,1).
Under RMSNorm and LayerNorm, for TILE=32,96,1024, each of FP32, FP16
and BF16, cold and warm invocations with epsilon 0.008 and 0.02 and
fresh operands passed all 36 comparisons to PyTorch (seed 20261227,
absolute and relative tolerance 2e−5 + 2 × finfo(dtype).eps).

## Softmax timing control

On the same RTX 3070 Ti Laptop GPU, compare the emitted three-scan
streaming softmax against a two-scan variant of [Milakov and Gimelshein's
online normalization](https://arxiv.org/abs/1805.02867).
For each original scalar or rounded prefix value v, the latter keeps a
per-lane maximum m and sum S. Let q = exp(−abs(v−m)). If v > m rescale
the sum and its compensation by q, set m = v and add 1. Otherwise add q.
Ignore negative infinity in the local recurrence. Reduce the local maxima
to M using the production shuffle tree, then sum S × exp(m−M).
The final output scan is identical. This trades an input reread against
a carried rescale dependency and a per-value maximum update.

Seed 20261227, x and residual independent standard normal samples,
x[0,−1] = 21; compare to torch.softmax(x+residual, dim=−1) at absolute
tolerance 2e−7 and relative tolerance max(dtype epsilon,2e−5). For each
variant compile with NVRTC, prepare on a separate CUDA stream and capture
eight warmed launches in a CUDA Graph. Use CUDA events around each graph,
alternating order for 13 rounds, discard two, then take medians over
11 pairs. Times in µs/launch; ratio is median of paired online/three-scan.

| dtype | rows × width | warps | three scans | online | paired ratio |
|---|---:|---:|---:|---:|---:|
| FP32 | 4 × 16384 | 1 | 175.23 | 253.44 | 1.44 |
| FP32 | 4 × 16384 | 32 | 12.67 | 12.51 | 0.99 |
| FP32 | 4 × 128256 | 1 | 2075.11 | 3063.42 | 1.48 |
| FP32 | 4 × 128256 | 32 | 90.87 | 111.62 | 1.21 |
| FP32 | 64 × 128257 | 32 | 573.18 | 435.97 | 0.76 |
| BF16 | 4 × 16384 | 1 | 97.41 | 170.24 | 1.75 |
| BF16 | 4 × 16384 | 32 | 9.60 | 10.37 | 1.08 |
| BF16 | 4 × 128256 | 1 | 1297.79 | 1756.42 | 1.35 |
| BF16 | 4 × 128256 | 32 | 61.82 | 67.97 | 1.10 |
| BF16 | 64 × 128257 | 32 | 310.91 | 277.12 | 0.89 |

For the four-row workload the measured three-scan implementation wins
or ties. The larger grid reverses this result, consistent with increased
pressure on the cache and greater opportunity to hide arithmetic latency.
The current dispatch coordinate is width, not row count, so globally
substituting the online algorithm would trade away the main workload.

## Workspace lifetime and synchronization

Only the Softmax maximum and the LayerNorm mean have another reduction
using the same partial array afterward. Their final broadcast must finish
in **all** warps before any subsequent warp stores a new partial. The
last reduction does not need that barrier. The single-warp path returns
a shuffle result before entering any of these shared-memory operations.
The separate LayerNorm barrier between filling the resident row and
reading its anchor is independent of the partial-array lifetime.

D17 vs scoped barrier, same laptop and CUDA software, FP32 dynamic
signatures as above (epsilon 1e-5). Compare direct calls for equality,
then capture 32 prepared launches for each variant and measure 23 pairs
in alternating order, dropping the first two pairs. All outputs were bit
identical. Median µs per launch (unconditional → scoped), followed by
median paired ratio:

| rows × width; team | RMSNorm | Softmax | LayerNorm |
|---|---:|---:|---:|
| 128 × 128; 4 warps | 2.496 → 2.490 (1.000) | 2.656 → 2.560 (1.000) | 3.296 → 3.328 (1.000) |
| 128 × 4096; 32 warps | 18.912 → 18.688 (0.990) | 20.800 → 20.736 (0.992) | 23.584 → 23.423 (0.993) |
| 4 × 16384; 32 warps | 9.530 → 9.408 (0.990) | 12.256 → 12.221 (0.995) | 13.216 → 13.024 (0.988) |

The two smaller widths were resident; width 16384 used a 1024-element
streaming chunk. For each of the three operations, separately compile
TILE=0,32,1024 via NVRTC for SM86 and compare cuobjdump -sass and
-res-usage. One BAR.SYNC disappears from every image, with unchanged
registers, stack, static shared and local memory. This explains the
small, consistent reduction on the two longer widths and avoids treating
single-launch clock quantization as a short-width speedup.


## Dynamic shared-memory opt-in: residency and team size are coupled

D18, 2026-12-27 13:44 UTC. Same RTX 3070 Ti Laptop GPU (SM86, 46 SMs,
100 KiB shared memory/SM), software and CUDA-event protocol above using
the measured profile constraints-v1:16889535790947936576. Recompile
[physical_rows/model.py](../../examples/physical_rows/model.py) once
to a semantic image. From that image optimize each entry for CUDA,
numerical semantics, static dispatch, memory objective and explicit
device/dtype/shape facts, with automatic graph capture and dispatch
instrumentation disabled. Width is 16,384. Generate all tensors with
torch.randn on CUDA, seed 20261227, including scale and bias as applicable.
Use the same inputs for both variants. Each D18 artifact is loaded
without editing its source. At its _cuda_run boundary hold the input
pointers, grid and sources fixed, changing only the team and its tile
and workspace arguments. In the streaming variant pass TILE=32 × warps
and 4 × warps bytes. In the resident variant pass TILE=0 and
65,536 + 4 × warps bytes. For the latter, before its first launch set
CU_FUNC_ATTRIBUTE_MAX_DYNAMIC_SHARED_SIZE_BYTES to the requested dynamic
byte count on the actual function. A resident block occupies more than
half the SM's shared memory, so each active SM hosts at most one.

Two separate matched experiments:

1. Hold each team's warp count at D18's production streaming choice.
   Capture 16 invocations in each graph. Alternate the order for 23
   rounds, discard two, and report each median in µs/launch and the
   median of paired resident/stream ratios.
2. Vary team size independently for both variants, using warp counts
   4,8,12,16,20,24,28,32. Capture eight invocations per graph. Shuffle
   the 16 variants each round (Python random.Random(20261227) reset per
   workload). Discard two of 13 rounds. Report the lowest median for
   each mode (warps in parentheses) and their ratio. The two experiments
   have separate thermal and scheduling conditions; compare modes within
   an experiment. All 24 and 192 initial launches, respectively, agreed
   with the original Torch model at rtol=atol=2 × dtype epsilon + 2e−5.

| Entry | Rows | Dtype | D18 warps | Same team stream → resident, µs | Paired ratio | Sweep stream, µs (w) | Sweep resident, µs (w) | Ratio |
|---|---:|---|---:|---:|---:|---:|---:|---:|
| ResidualNorm | 4 | fp32 | 12 | 13.824 → 17.856 | 1.288 | 9.856 (32) | 8.832 (32) | 0.896 |
| ResidualNorm | 4 | bf16 | 20 | 10.24 → 12.48 | 1.212 | 8.832 (32) | 9.196 (32) | 1.041 |
| ResidualNorm | 128 | fp32 | 4 | 111.352 → 279.936 | 2.508 | 99.968 (32) | 73.088 (32) | 0.731 |
| ResidualNorm | 128 | bf16 | 8 | 58.224 → 131.776 | 2.276 | 43.120 (32) | 44.288 (32) | 1.027 |
| CenteredNorm | 4 | fp32 | 16 | 12.608 → 15.104 | 1.200 | 11.136 (32) | 10.612 (32) | 0.953 |
| CenteredNorm | 4 | bf16 | 20 | 11.508 → 13.44 | 1.170 | 10.364 (32) | 10.480 (32) | 1.011 |
| CenteredNorm | 128 | fp32 | 4 | 149.504 → 297.408 | 1.996 | 125.024 (32) | 84.608 (32) | 0.677 |
| CenteredNorm | 128 | bf16 | 8 | 77.568 → 153.398 | 1.969 | 55.408 (32) | 54.016 (32) | 0.975 |
| Probabilities | 4 | fp32 | 12 | 15.232 → 12.352 | 0.811 | 10.624 (32) | 7.808 (32) | 0.735 |
| Probabilities | 4 | bf16 | 20 | 9.344 → 9.216 | 0.973 | 11.120 (24) | 9.344 (32) | 0.84 |
| Probabilities | 128 | fp32 | 4 | 148.48 → 170.748 | 1.150 | 122.240 (32) | 69.888 (32) | 0.572 |
| Probabilities | 128 | bf16 | 8 | 77.312 → 92.416 | 1.195 | 43.632 (32) | 39.548 (32) | 0.906 |

Simply lifting the allocation limit while retaining the streaming team
made ten of twelve cases slower. With one resident block per SM the
smaller teams lose the parallelism of neighboring CTAs, while the
additional shared-memory traffic remains. In the sweep, 32 warps was
the best tested resident team in all twelve cases. At 128 rows the
best tested resident FP32 times were 27%, 32% and 43% below the best
streaming times for RMSNorm, LayerNorm and Softmax respectively.
BF16 reduces global read traffic but keeps the same FP32 scratch cost;
its normalization results are much closer. This motivates ranking both
team and storage together, rather than forcing residency whenever it
fits. These are measured alternatives for this width and machine,
not predicted winners or production D19 timings.

## Installed D20 versus D18 · 2026-12-27

The [selector](../../cpp/src/kernels/vector_domain.hpp) now prices the
shared stores and reloads in the one-read loop versus the extra reads
and three compensation subtractions per streamed sum. It normalizes
CUDA issue rounds by the number of active warps hiding dependent scalar
chains. A shared allocation can reduce the number of concurrent CTAs.
This matters to the [same-width concurrency test](../../tests/source/test_streaming_launch.py):
on H100 with a 256-thread ceiling, 4×16384 residual RMSNorm selects 8
warps and a 65,568-byte resident row, while 1024×16384 selects a 6-warp
stream with 24 bytes even though the entire row still fits. At a 64-thread
ceiling 2048×4096 also streams on that device.

Fresh D20 artifacts versus saved D18 artifacts from the same SM86
profile (constraints-v1:16889535790947936576), inputs, shapes, seed,
eager reference and tolerances as above. These are the production
default choices for both builds, with no overrides at the driver boundary.
Capture 16 calls per graph, alternate order for 24 pairs and discard two
warmup pairs. Values in µs per launch are medians, and the ratio is
the median of the 22 paired D20/D18 ratios. All 24 references passed.
All D20 choices in this table use 32 warps and 65,664 dynamic bytes.

| Fused operation | Rows | FP32 D18 → D20 | Ratio | BF16 D18 → D20 | Ratio |
|---|---:|---:|---:|---:|---:|
| ResidualNorm | 4 | 13.947 → 8.256 | 0.599 | 11.261 → 9.728 | 0.863 |
| ResidualNorm | 128 | 111.036 → 72.064 | 0.650 | 59.096 → 46.233 | 0.781 |
| CenteredNorm | 4 | 14.752 → 11.616 | 0.787 | 13.664 → 11.936 | 0.883 |
| CenteredNorm | 128 | 151.037 → 82.752 | 0.548 | 77.369 → 53.888 | 0.696 |
| Probabilities | 4 | 15.680 → 7.616 | 0.484 | 9.664 → 7.744 | 0.805 |
| Probabilities | 128 | 148.667 → 67.511 | 0.454 | 77.560 → 39.670 | 0.511 |
