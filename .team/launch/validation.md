# Physical launch validation, December 27, 2026

On Linux x86-64, CPython 3.13, Torch 2.11.0+cu128, Triton 3.6.0,
cuda-bindings 12.9.11, cuobjdump 12.8.90. Baseline 58a6fe3 was built
separately. The working tree adds the physical environment and launch-fit
passes. No GPU execution time is inferred from these experiments.

## Static journeys

Run `python -m pytest -q tests/source/test_physical_launch.py`. The first 15
cases cover TOML CTA ceilings (actual emitted CUDA launch grid up to
the driver boundary), no-fit GPU diagnostics and retained source,
BF16 compatibility, fixed and dynamic GEMM staging, and two dynamic
shapes through the Triton interpreter using the published artifact.
14 failures and one success (the valid 960-column CUDA softmax) at
baseline; 15 passed on the updated extension.
The extended 20 cases also exercise two late transposes, two 64-thread scalar
GEMMs and an omitted vendor resolved by the architecture. All passed with
the release extension. The [standard-op regression](../../tests/source/test_standard_ops.py)
additionally checks three distinct RMSNorm warp teams against offline
compilation at 8, 1024 and 8192 columns: the FP32 SM90 variants used
0, 16 and 32 dynamic bytes respectively, with zero stack and local spill.

## Offline resource sweep

Publish `torch.relu(x @ y)` with M/K/N 256/1024/64 and
`torch.relu(x @ y.T)` with 257/513/128, each FP32 and BF16. Use
`stage="optimize", gpu="h100", semantics="numerical", objective="memory",
dispatch="static", instrument_dispatch=True` and vary
`profile={"smem_per_sm_kb": cap}`. The caps are 25/17/9/5/3 KiB for
Triton and 9/5/3 KiB for CUDA: 32 cases. Capture BLOCK and launch options
directly by replacing the exported JIT object's grid subscript with
an offline launch. Compile its original JIT function via Triton ASTSource
(pointer args by dtype, dynamic dimensions i32, BLOCK constexpr) with
GPUTarget("cuda",90,32) and those launch options. For CUDA intercept
`_cuda_run` in the companion and use its own `_cuda_image` on SM90,
passing the requested dtype and emitted tile. Read static SHARED using
`cuobjdump -res-usage`, adding Triton's metadata.shared for dynamic storage.

The baseline emitted 9/32 and the first integrated build 30/32. The
two remaining cases (CUDA transpose, cap=3 KiB) required 2048 bytes
for 16×16 FP32-widened tiles + 128 bytes padding + 1024 bytes reserved.
The scalar CUDA emitter's loop visits eight rows at a time; the legal
minimum is 8×8, unlike Triton's 16×16 dot. Release build 4 emitted **32/32**
and all 32 fitted under their measured shared-memory caps. The two
new tiles used 64 threads, 31/32 registers per thread (BF16/FP32) and
1664 bytes total SHARED, confirmed by NVRTC and cuobjdump.
At 25 KiB the ordinary FP32 Triton launch used 80 registers per thread,
16384 bytes dynamic + 1024 static, versus a 24576-byte panel estimate.
Register and pipeline estimates are not equivalent to backend allocation.

Vary the first input to `x.T` for `x:[1024,256]` and use the original
right operand, CUDA and 9/10 KiB. Direct static binding can reveal a
transposed access after pricing. At 9 KiB the two 32x32 panels with the
reservation fit exactly, so the emitter skips 128 B of optional bank
padding. At 10 KiB the padding remains. The load order is unchanged.
Offline NVRTC and cuobjdump confirmed 9216 and 9344 static bytes at
the two limits, respectively, and the same 32×32 tile with 256 lanes.

## Mixed prelude

Replace `x` by `torch.relu(x+a)` with `a` sharing x's shape and use
the Triton cases at 3/5/9 KiB. Release build 4 emitted all 12 and every
offline CUBIN respected its cap. With 2 KiB FP32 requires a fallback,
both BF16 orientations fit exactly (1024 B static + 1024 B dynamic).
CPU interpreter replay of the published adaptive and multiversion
3 KiB FP32 artifacts at M=11/43, K=53, N=61 (seed 2) differed at most
3.815e-6 absolute from eager PyTorch. The actual generated kernel consumes
its selected K panel, N tile and stages, including in the dynamic tail.

## Reduction controls

For `torch.softmax(x+x, dim=-1)` at 5 KiB, NVRTC reported 5120, 5124
and 5376 bytes total static SHARED for row widths 960, 961 and 1024.
The first fits exactly; both others exceed the cap. This tests that the
limit includes both 32-float partial buffers and the 1024-byte SM90
reservation, rather than considering the row alone.

For the same expression and functional RMSNorm and LayerNorm over the
last axis, compile Triton static artifacts offline as above. FP32 and
BF16 each produced 0/16/32 dynamic bytes and 0/1024/1024 static bytes at
64/1024/8192 columns with 1/4/8 warps. At a 1 KiB cap and 1024 columns,
all six updated launches used one warp and zero shared bytes, 49–64
registers per thread, and zero STACK and LOCAL. Forcing a single warp at
8192 FP32 columns separately led to 255 registers and 176–200 bytes STACK:
keep multi-warp variants when feasible.

## Quoted versus actual element widths

On the same SM90 setup, price `torch.relu(x @ y)` at M/K/N 256/1024/64
with `profile={"element_bytes": 1, "smem_per_sm_kb": cap}`, using 9 KiB
for FP32 and 3 KiB for FP16/BF16. The budget includes 1 KiB reserved.
On the build preceding release 9, providing the quote reduced the panel
estimate while the exported Triton program still used dense operands.
Capture the actual static helper and compile for SM90 as above:

| ABI | Total static + dynamic SHARED before | After | Budget |
|---|---:|---:|---:|
| FP32 | 17408 | 9216 | 9216 |
| FP16 | 5120 | 3072 | 3072 |
| BF16 | 5120 | 3072 | 3072 |

The [panel contract](../../cpp/src/transformation/machine_tiles.hpp)
is shared by launch admission and final pricing. It prices registers and
scratch at the generated operand width; off-chip traffic still uses the
requested price (344064 B in all three cases). The
[regression](../../tests/source/test_physical_launch.py) exercises legacy
profile overrides, a one-byte format catalog and a TOML sparse/packed
half-byte quote with activation width 0.5. All nine cases passed on the
release 9 extension. An activation-only override previously left this
source price unchanged and still does.

## Basis

* [Triton launch options](https://triton-lang.org/main/python-api/generated/triton.Config.html)
  distinguish warp team size from software pipeline depth. A former
  shape-only guard could lose either choice on dispatch.
* [GEMM resource study](https://arxiv.org/abs/2411.16954) relates
  allocation, geometry and occupancy on Ada GPUs. Its performance ranking
  is hardware-specific; the compiler retains per-target resource checks.

## Deriving the emitter domain — December 27, 2026, from a456365

The distinction between an emitter's physical envelope and estimated
performance matters at the edges of the search. These are offline
SM90 controls on the same software stack as above. They informed the
[launch planner](../../cpp/src/transformation/launch_fit.cpp), not a
table of permitted tiles.

* CUDA: compile the exported FP32 `relu(x @ y)` (M/K/N 256/1024/64)
  via `_cuda_image` for SM80 and SM90 with TILE in 24, 40, 64, 72,
  80, 96, 112 and 128. Both targets compile through 72; at 80 the two
  static arrays consume 51200 bytes and ptxas rejects the entry against
  the 49152-byte static limit. Larger edges fail the same limit. The
  device's higher **opt-in dynamic** capacity belongs to a different
  launch ABI.
* Triton: compile a masked, FP32-accumulating, IEEE dot followed by
  ReLU, with M runtime-bound, N=1024, K=65536, FP16 or FP32 operands.
  Keep `enable_fp_fusion=False`; compare ASTSource without alignments
  to `tt.divisibility=16` on all pointer arguments. Count dynamic shared
  bytes from Triton metadata separately from static bytes. Repeating
  with K=128 still gave 385024 dynamic bytes at 32³ FP32, 4 warps,
  48 stages: the real allocation can depend on the emitted stages even
  when there are fewer useful reduction steps.
* At 16³ and two warps, 227 aligned FP16 stages compiled with 231424
  dynamic bytes and 32 registers per thread; 113 aligned FP32 stages
  compiled with 229376 bytes and 40 registers. The counts describe
  compilable cases, not a reason to choose the deepest pipeline.
* Output layout exchange competes with panels at small K. Across 13
  representative geometries (including rectangular and square 16–256
  element edges), two dtypes and two alignments, the maximum of the
  output tile bytes and the two staged panels covered the observed
  dynamic allocation. For instance, at 64×64×16, FP16, 4 warps and
  one stage, both alignments require 8192 bytes even though the panels
  alone occupy 4096 bytes.
* For `relu(x + a) @ y` at 32³, dynamic FP32 bytes for stages 1/2/3/4/8
  were 8192/16384/28672/40960/90112. Adding a third input to the
  prelude gives 8192/20480/36864/53248/118784. A single stage can
  directly consume a computed panel; a pipelined prelude also needs
  storage for the producer inputs. The 4 KiB usable-space regression
  in [test_physical_launch.py](../../tests/source/test_physical_launch.py)
  distinguishes these domains before ranking.
* Resource fit under the register estimator differs from ptxas register
  assignment. For instance, at K=65536, a 128³ FP32 tile with eight
  warps, one stage and aligned inputs led to a 9464-byte stack, whereas
  16×16×32 with two warps and 56 stages compiled with a zero-byte stack.
  The latter used 32 registers with alignment and 96 without it. Treat
  stack size as a pressure signal rather than a spill count.

### Integrated artifact control

The second integration build of the derived planner (a456365 plus the
changes above, 2026-12-27 11:35 UTC) generated 70 static exports. Repeat
the offline resource protocol with both FP32 and BF16, using these shapes
in M/K/N order:

| M/K/N | Triton per-SM KiB | CUDA per-SM KiB |
|---|---|---|
| 256/1024/64 and 257/513/128 (second case uses transposed RHS) | 228,25,17,9,5,3 | 228,9,6,3 |
| 4096/65536/2048, 32/262144/64, 8192/128/4096, 256/4096/17, 64/512/1024, 257/1025/1023 | 228 | 228 |
| 264/1536/264 | 228 | 228,6 |

Recompile the 38 Triton exports with all three pointer arguments aligned
to 16 bytes, for 108 compilations overall. The other 32 exports use
NVRTC. All 108 CUBINs satisfied the memory, per-thread and aggregate
register checks for their actual CTA: static SHARED plus dynamic bytes
within the configured budget, REG at most 255, and
`ceil(REG/8) * 256 * warps` at most 65536. The maximum measured register
allocation reached both ceilings. Seven unaligned and two aligned
Triton variants had nonzero STACK (maximum 352 and 208 bytes,
respectively). Selected CUDA tile edges included 24, 48 and 72, and a
selected Triton schedule used 19 stages. These are measurements of
published code compiled for SM90, distinct from the estimated optimum
and from [GPU execution](../derived-replay.md).

Repeating on the third integration build (11:38 UTC) changed 33 of the
70 reported schedules. All 108 CUBINs again satisfied the same checks.
Two unaligned FP32 cases retained nonzero STACK (136 bytes at
4096/65536/2048 and 128 bytes at 8192/128/4096); every aligned variant
reported zero STACK. The sweep still selected CUDA edges 24 and 72, and
included a Triton schedule with seven stages.

The fourth build (11:44 UTC) changed a further 20 of the 70 schedules.
All 108 CUBINs fit; only three unaligned cases had nonzero STACK
(maximum 144 bytes), including BF16 at 32/262144/64. Aligned STACK
remained zero. CUDA selected edges 8, 24, 32, 64 and 72; Triton selected
stage counts 1, 3, 4, 5, 6 and 7. The 39 focused physical-launch cases
passed. In particular, the static CUDA entry for a symbolic M and
N=K=72 previously used the last tile for every call. Driver-boundary
capture now checks the emitted tile and grid on both sides of each
reported bucket transition, including revisiting the same tile at
non-adjacent sizes.

## Explicit register ceilings — December 27, 2026

A model-estimated register count can qualify a tile that ptxas allocates
differently. For example, compile `relu(x @ y)` with BF16 M/K/N=257/521/65,
`gpu="a10g"`, 99 KiB SM carveout and
`catalogs.architectures.sm86.max_regs_per_thread_hw=64`. The stage-5 build
selected 16×16×64 with two warps and three stages. Offline Triton codegen
without the register directive produced a CUBIN reporting 72 registers
per thread. The same geometry with `maxnreg=64` reached 64 registers
at a cost of 8 bytes STACK. Keep the two facts separate: the geometry
estimate decides which tiles qualify; backend options constrain codegen.

The register directive itself has an ABI floor. Compile CUDA FP32
M/K/N=256/1024/64 with TILE=32 as above. With
`__global__ void __maxnreg__(r) region(...)`, NVRTC for SM70, 75, 80,
86, 89, 90, 100 and 120 reported 24 registers in every case for r=5, 16
and 24. Triton's ptxas stderr explicitly reported raising targets below
24 to the minimum. A simple CUDA pointwise add/ReLU still used only ten
registers. This is a minimum **enforceable ceiling**, not a minimum
amount used by every kernel. A particular instruction can need more:
the above Triton BF16 product failed code generation at 24 with C7602.

For the integrated register sweep, vary these inputs independently:
A10G/SM86 at 99 KiB per SM or H100/SM90 at 228 KiB, M/K/N 257/521/65
or 128/1024/4096, BF16 or FP32, 48 or 64 registers/thread via
`max_regs_per_thread_hw`. Use the same static ReLU/GEMM workload and
driver-boundary protocol, with NVRTC, unaligned Triton, and aligned
Triton. Of 48 offline compilations, 30 met the grant in the fifth
integration build and all 48 met it in the seventh (12:06 UTC).
The original 18 overages comprised 11 Triton and four CUDA at 48,
plus three Triton at 64. Cases with nonzero STACK increased from one
to ten; maximum STACK rose from 64 to 296 bytes. These measurements
verify the resource contract, not speedup.

A separate check of the actual generated direct launchers used H100,
FP32, K=257, N=16 for Triton or 65 for CUDA, symbolic M in
{1,8,9,16,17,257}, and `max_regs_per_cta_hw=8192`. Two and four
warps therefore receive 128 and 64 words per thread. The respective
Triton CUBINs reported 93 and 64 registers, and CUDA reported 37 and
56. The [static and live acceptance suite](../../tests/source/test_physical_launch.py)
checks the option at the launch boundary and keeps the ordinary
255-register case free of compiler directives.

## Physical streaming rows — December 27, 2026

The D16 working tree (13:26 UTC) replaces one launch per logical row
with a choice of resident and repeated-chunk execution, keeping one
workgroup per row. The [static journeys](../../tests/source/test_streaming_launch.py)
reopen saved source definitions under an SM90 target whose CTA
reservation consumes its entire 1 KiB per SM, and only one warp can
run at once. The historical 960/961 CUDA check above concerned the
original fixed partial buffers. A fitting streaming implementation can
now cover both widths. The revised [boundary test](../../tests/source/test_physical_launch.py)
checks actual dynamic shared memory against the quote and includes 1025
floats under 4096 user bytes.

**Offline launch protocol.** Export two rows of `x + residual` fused
into softmax, RMSNorm with a weight, or LayerNorm with weight and bias.
Use explicit epsilon 1e-5, numerical semantics, memory objective, static
dispatch, no CUDA graph capture, and instrumented launches. All three
operations use fixed widths 128, 8193, 128256 plus a symbolic width
invoked at 17, 8193 and 128256. Normalizations additionally use a
16384-wide suffix defined by either the input's last axis or the
weight shape, and a literal 3×4097 suffix. Cross these 24 calls with
H100 stock and the reservation-only target, FP32/BF16, CUDA/Triton.
Use the CUBIN protocol above with the actual BLOCK, STREAM when
specialized, scalar epsilon and width, and all other emitted launcher
options. Compare driver grid, threads, chunk and compiled footprint.
All 192 cases fit. STACK was zero in CUDA and nonzero in 7/48 stock and
12/48 one-warp Triton cases (maxima 56 and 432 bytes). At 8193 columns
the one-warp BF16 residual RMSNorm with BLOCK=2048 used 255 registers
and 432 bytes STACK, while recompiling at 1024 gave 182 and zero.
This specifically diagnoses register pressure in the wide-row decision.

**Interpreter control.** CPU, TRITON_INTERPRET=1, seed 17056. For both
targets and all three dtypes FP32/BF16/FP16, test 8193, 128256 and a
symbolic launch at 17,8193,17; add the weight-derived and multi-axis
normalization cases above. Compare against FP64 applied after the
residual's dtype rounding and cast once at the output. Include a late
softmax maximum, a zero RMS row, and FP32 LayerNorm near 8192 or constant
1000. All 114 calls passed; maximum absolute errors vs rounded reference
were 1.91e-6 (FP32), 0.001953125 (FP16), 0.0078125 (BF16). These checks
establish compilation and interpreter behavior separately from device
measurements in the physical replay benchmark.

**Open suffixes.** In D17 (13:36 UTC), repeat the direct CUBIN
protocol with two symbolic dimensions and two outer rows, changing the
suffix from 2×7 to 3×4097 to 64×2004. Use the affine weight shape for
RMSNorm and `x.shape[-2:]` for LayerNorm. Both dtypes, targets and backends
give 48 additional successful allocations. Interpreter replay also
covered changing a two-dimensional weight to a legal vector after a
warm launch: the original expression handles that rank change. For
FP32 softmax at widths 8193 and 65537, entirely masked chunks before
the only finite logits produced finite outputs, with maximum absolute
error 2.98e-8 vs rounded FP64. A fully masked row and a row with a
positive infinite logit preserved the reference NaNs.

**Row accounting.** D18 (13:41 UTC) passed all 70 physical and streaming
launch cases. For fused FP32 `x+r`, `schedule.row.requested_bytes` counts
the whole forward call: four bytes times the row count times
`width * (2 * input_passes + affine_vectors + 1) + saved_statistics`.
RMSNorm training saves one statistic per row and LayerNorm saves two;
inference saves zero. The test compares resident width 16 to streamed
width 16384. This is a count of logical loads and stores, distinct from
the outer-memory model in `cost.bytes` and from measured DRAM traffic.

**CUDA function-level opt-in (D19, 2026-12-27 13:53 UTC).**
Run the `test_cuda_resident*` cases in
`tests/source/test_streaming_launch.py`. Repeat the growth test with
`build/physical-demo/measured-ir.json` in place of A10G on the RTX 3070 Ti
Laptop (SM86). For each of static, multiversion and live deployment, compare
two FP32 rows of `softmax(x+r)` with Torch and query the real CUDA function
attribute before every launch. The same function served six calls per path:

| Width | 8192 | 12289 | 14336 | 12321 | 14336 | 8192 |
|---|---:|---:|---:|---:|---:|---:|
| Dynamic shared bytes | 32896 | 49284 | 57472 | 49412 | 57472 | 32896 |
| Granted bytes | 49152 | 49284 | 57472 | 57472 | 57472 | 57472 |

The final two multiversion calls used prepared argument packets. The
driver reported 24 registers per thread; the model estimated 31 and
the 1024-thread CTA had a physical grant of 64. D18 had streamed at
12289 with 48/48/32 shared bytes on these three A10G deployment paths.
For a separate H100-target deployment, a 49152-wide row requested
196736 bytes on this smaller GPU. Static reported the device limit;
both guarded paths returned `reference:shared_memory`. A subsequent
8192-wide row ran on CUDA in all three modes.
