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
