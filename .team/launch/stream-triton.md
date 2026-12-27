# Triton physical row lowerings · 2026-12-27

D16–D17 development results (Linux/WSL x86-64, Python 3.13,
torch 2.11 + CUDA 12.8, Triton 3.6.0). See the [common
forward kernels](../../cpp/src/kernels/triton_rows.hpp), [inference
emitter](../../cpp/src/kernels/emit_triton.cpp) and [native
binding controls](../../cpp/tests/kernels/emission.cpp).

## Geometry and state

The logical reduction width determines the number of row programs,
the address stride and the divisor. BLOCK determines only the resident
vector. When width exceeds BLOCK, a program computes statistics over
masked chunks and reads the row again to produce its outputs. It repeats
the same prefix instructions, addresses, explicit low-precision rounding
and masks. The second pass alone reads scale and shift. The full row never
needs to be resident simultaneously. A 64-bit lane and program offset
allow the last masked address to cross the signed 32-bit boundary. The
number of iterations uses 1 + (width − 1) // BLOCK for positive widths.

* RMSNorm accumulates the squared FP32 values in each lane. Only the
  final chunk carries into a cross-warp sum. The loop's resident working
  set thus scales with the chosen BLOCK. Compare the explicit elementwise
  reductions in the [Triton LayerNorm tutorial](https://triton-lang.org/main/getting-started/tutorials/05-layer-norm.html).
* LayerNorm translates the row by the first value, as in the one-pass
  body. Each chunk computes its own shifted mean and sum of squared
  deviations. Combining a partial count a with a chunk count b adds
  delta² a b/(a+b) to their pooled centered sum and delta b/(a+b) to
  the first mean. A constant row keeps zero variance even at a very
  large common offset. Training saves the shifted mean and reciprocal
  standard deviation consumed by the adjoint.
* Softmax applies the [online normalizer](https://arxiv.org/abs/1805.02867).
  For each chunk, translate prior mass to the new maximum before adding
  the chunk's exponentials. A prefix of only negative infinities is
  valid: use a finite temporary pivot and retain zero mass until a
  finite value arrives. An all-negative-infinity row still follows the
  usual NaN semantics.

For a known width, the emitter renders the selected body only. A
symbolic width and an open streaming tail add STREAM as a final
constexpr after BLOCK; the launcher derives it from width > block,
and the direct warm runner passes the same immutable choice. Both
bodies retain the original one-program-per-row grid. When the normalized
suffix spans several axes, the host flattens that suffix before choosing
the launch. The prefix uses flattened element offsets and affine
parameters use the logical position inside the row.

## Numerical and resource controls

A direct generated program, two rows, input x+y, scale on RMSNorm,
scale and shift on LayerNorm, epsilon 1e-5. Use torch.manual_seed(234),
FP32 and BF16, dynamic widths 67, 1025 and 8193, fixed width 16387,
and fixed width 128256 (4×32064 for the two norms). Set the first 1024
values of the first softmax input to negative infinity on wide cases.
Use (BLOCK,warps)=(512,1) through 512, then (1024,4). The D16 Triton
interpreter matched PyTorch for all 30 cases; maximum absolute errors
were 1.91e-6 FP32 and 0.0078125 BF16. For SM90, compile the three
streaming implementations via ASTSource at dynamic width and both
fixed widths, FP32/BF16, with (512,1),(1024,4),(4096,8), unaligned
pointers, enable_fp_fusion=False. All 54 generated binaries matched
dynamic shared storage 0/16/32 bytes. One binary used 16 bytes STACK
and one-warp RMSNorm variants reached 255 registers. This experiment
checks the generated algorithm, not the physical ranker's choice.

**A masked load alone does not ensure the expected layout.** With
an unaligned row pitch, affine pointers can still be aligned. On SM86
the emitted TTGIR used eight BF16 elements per lane for an affine load
and one per lane for the output store. Its ttg.convert_layout added
2 × BLOCK temporary shared bytes. Predicate the affine pointer index
itself using tl.where(mask, col, 0), in addition to the masked load.
The valid lane indices stay identical and the affine and output
layouts agree at the final partial chunk.

AOT control: repeat at BF16 SM86, (512,1),(1024,4), with pointer
alignment annotations for all inputs and output, all except the first
input, all except the first two inputs, and output only. Deduplicate
identical annotation sets (softmax has two inputs). Of 66 distinct
controls, 24 had extra shared storage before the index fix and zero
afterwards. A second 32-case control on both normalized families varied
the same alignment masks, loop mode and block sizes while giving the
dynamic width tt.divisibility=16. All matched 0/16 bytes.

For the exact [physical row example](../../examples/physical_rows/model.py),
SM86 measured profile, 2 KiB/CTA cap, FP32 4×8193, static dispatch,
memory objective, compare D16 and the masked-index variant offline
with aligned pointer attributes. All compiled with zero stack.

| Entry | BLOCK × warps | Dynamic bytes, before → after | Registers/thread |
|---|---:|---:|---:|
| ResidualNorm | 16384 × 8 | 4096 → 32 | 64 → 80 |
| CenteredNorm | 1024 × 4 | 2048 → 16 | 48 → 63 |
| Probabilities | 1024 × 4 | 16 → 16 | 46 → 46 |

## Why lane-local RMS accumulation

RTX 3070 Ti Laptop GPU (SM86), BF16 x+y and scale, epsilon 1e-5,
torch.manual_seed(234). Isolate the statistics update by comparing the
same generated kernel carrying a vector of lane-local partial sums or
a scalar sum reduced every chunk. For each configuration also measure
the matching variant with tl.range(num_stages=1) instead of range;
across the 20 SM86 AOT variants this choice gave identical register,
shared and stack counts to its baseline. Verify outputs against torch,
capture 32 calls for 4 rows or 4 calls for 256 rows in a CUDA graph,
shuffle the four variants each round (seed 236), discard two rounds
and report per-call medians of eleven event-timed rounds. These are
D16 implementation controls with ordinary range, not end-to-end speedups.

| Shape | BLOCK × warps | Lane-local µs | Per-chunk scalar µs |
|---|---:|---:|---:|
| 4 × 16384 | 512 × 1 | 19.904 | 23.328 |
| 4 × 16384 | 4096 × 8 | 5.243 | 7.712 |
| 256 × 16384 | 4096 × 8 | 104.448 | 104.704 |
| 4 × 128256 | 1024 × 4 | 73.568 | 105.305 |
| 4 × 128256 | 4096 × 8 | 30.752 | 42.912 |
| 256 × 128256 | 4096 × 8 | 791.808 | 793.088 |

The lane-local carry substantially reduces synchronization on the
underfilled grid. More resident registers are the trade-off; e.g.
for aligned BF16 at 128256 and (4096,8) the compiled values were
50 versus 40 registers/thread. At 256 rows the memory traffic dominates.
