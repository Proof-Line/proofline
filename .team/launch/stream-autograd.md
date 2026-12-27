# Streamed row adjoints · 2026-12-27 (D16–D17)

[Autograd emission](../../cpp/src/kernels/emit_triton_autograd.cpp) uses the
[same forward moments and body selection](../../cpp/src/kernels/triton_rows.hpp)
as inference. A normalized suffix fixes one logical row of width C; a
symbolic suffix computes C from the last dynamic_axes dimensions. Bind
STREAM as a constexpr for symbolic rows, so a warm object can serve both
the one-tile and streamed cases. Both loops use 64-bit addresses. The
backward pass reuses the actual forward block and warp team.

For d=output adjoint, x̂=normalized value, r=inverse standard deviation,
and u=d·weight (or d without a scale), reduce over whole **rows**, not
chunks. Softmax needs dot(d,y); RMSNorm needs mean(u·x̂); LayerNorm needs
mean(u) as well. A lane owns the same column within each successive chunk;
accumulate in FP32, mask tails, then reduce these coefficients across the
CTA once. The second pass replays the typed prefix and propagates
y·(d−dot(d,y)) or r·(u−x̂·mean(u·x̂)−centered·mean(u)) through its
pointwise adjoint. LayerNorm recomputes the prefix at the first valid lane
to use the same origin as the stored shifted mean. See the [Triton
LayerNorm tutorial](https://triton-lang.org/main/getting-started/tutorials/05-layer-norm.html)
for the projection identities; our implementation uses deterministic
CTA-owned stripes rather than concurrent updates.

## Traffic and lifetime

For R rows, C columns, P data inputs and D bytes per activation, forward
streaming reads 2RCPD bytes of data, reads each affine parameter once per
output and writes RCD output bytes. Training stores R FP32 values for RMS
or 2R for LayerNorm (inverse scale and shifted mean); softmax saves its output
by reference. Inputs required for prefix replay and any weight are saved
by reference. The no-grad path allocates no statistics.

For requested data gradients, the backward kernel reads dy twice. Norms
read each data input and any scale twice, and the saved FP32 statistics
once per row. Softmax reads y twice and any fused-prefix inputs once. Each
requested data gradient is written once. For each requested affine
gradient a stripe buffer of G×C FP32 values, G=min(R,128), survives only
through backward. CTA i owns rows i+jG. The first valid row overwrites its
stripe, later rows read/modify/write it; there are RC writes and (R−G)C
reads per affine gradient, then the existing framework sum reads GC
values, reduces along the first axis, reshapes and casts to the parameter
dtype. Training therefore adds no inter-CTA atomics or new launch sites.
These are logical requests before compiler elimination or cache reuse.

## Probes

Linux/WSL, torch 2.11 + CUDA 12.8, Triton 3.6.0. Generate a standalone
typed training kernel with two buckets (128,128,1) and (max_elements,256,2).
Seed torch with 20261227. Compare eager FP32 values, gradients against a
random output adjoint, and no-grad output, including add→SiLU replay.
Exercise softmax, weighted and unweighted RMSNorm, LayerNorm with both,
only bias, or neither affine parameter, literal and dynamic epsilon, and
3×(3×2731) multi-axis inputs. Dynamic shapes were R×C=2×127, 3×521,
4×16384, 1×128257, including a 131×521 case crossing the stripe count.
D16: all 30 cases passed both the interpreter and RTX 3070 Ti Laptop GPU.
Maximum absolute differences were 1.34e−5 and 8.59e−6 respectively.

Before D17, mixed row/affine lane layouts could add an entire layout
conversion: SM86 BF16 BLOCK=1024, four warps, affine backward used 4096
dynamic shared bytes instead of 16. Apply the same validity mask to the
column of the primal, scale and FP32 partial pointers. D17 AOT via
Triton ASTSource with GPUTarget("cuda",86,32), all pointers aligned to
16 bytes, enable_fp_fusion=False, SAVE_STATS and all requested gradients
true, covers five variants (fixed affine LayerNorm and RMSNorm, dynamic
softmax, dynamic affine LayerNorm and unweighted RMSNorm), both directions,
odd and 16-aligned widths, and BLOCK/warps in {128/1,256/1,512/1,
1024/4,2048/8,4096/8}. All 120 streamed CUBINs used zero dynamic bytes for
one warp or 4×warps otherwise. Two had nonzero STACK, maximum 40 B.
A separate forced resident 16384/8 probe on the same variants used 32 B
dynamic in all 20 cases, but eight had nonzero STACK (maximum 5568 B).
This makes the training pressure estimate relevant independently of SMEM.
The [portable parity regression](../../tests/specialization/test_training_autograd.py)
drives the integrated physical compiler and interpreter.

Alignment controls at 256/1 and 1024/4 varied the presence of the 16-byte
alignment attribute on x0 or the backward scale pointer, over the same
families, widths and directions. All 80 compilations matched the same
shared-memory bound, including unmodified controls where that parameter
was absent. With 32- and 64-element chunks at one warp, 40 further
compilations checked explicit maxnreg=24 for divisible widths and 40 for
odd widths. Each stayed inside its requested register ceiling and required
zero dynamic shared bytes; local stack allocation remained possible.

## Integrated GPU dispatch

D17 exported the following source expressions with training enabled,
numerical semantics and memory objective. Use an H100 projection with
max_threads_per_cta=32 and run on the RTX 3070 Ti Laptop GPU. This is
a correctness probe, not an H100 timing estimate.

- F.rms_norm(x + y, x.shape[-2:], w, 1e-5)
- F.layer_norm(x + y, w.shape, w, b, 1e-5)
- F.softmax(x + y, dim=-1)

For each of static and multiversion dispatch, x and y have shape (2,M,N);
w and b have shape (M,N). Reuse one exported object across (M,N) =
(1,37), (2731,3), (1,16384), (1,128257), (1,37). Seed 20261227; FP16
and BF16, random activations, scale, bias and output adjoint. All 60
forwards and input/parameter gradients passed torch.testing.assert_close
and recorded a triton:autograd execution. The largest observed absolute
differences were 0.00390625 (FP16) and 0.0078125 (BF16). At (2731,3)
the norm launch selected 256×1 for a logical width of 8193, whereas
softmax selected 32×1 for a logical width of three. Both returned to
the initial 64×1 launch on the final 37-element call.
