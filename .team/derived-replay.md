# Hardware witness for derived products — 2026-12-27

Target: RTX 3070 Ti Laptop GPU (SM86, 46 SMs, 8 GiB), Linux/WSL, torch
2.11.0+cu128, Triton 3.6.0 and CUDA Python driver. The measured profile
was acquired with `proofline calibrate --measure --device cuda --n 4096`.
The original physical image was `constraints-v1:16889535790947936576`.
The tighter thread and storage ceilings are counterfactual compilation
inputs. The physical GPU retains its ordinary configuration.

## Protocol

Run [physical_replay.py](../benchmarks/physical_replay.py) with
`--gpu build/physical-demo/measured.json --derived`. The first seven additional
static cases probe short and long contractions, narrow thread limits and
non-dyadic CUDA panel edges. Four register cases introduced after D6
probe two per-thread and two per-block ceilings, with symbolic M,N,K
in the latter two cases. The three original storage cases and 36
layout/dtype/dispatch combinations run alongside them. Each call checks a
signed post-GEMM ReLU sample three times. Seed 22127; the K=65536 case
scales its left argument by 1/sqrt(K). The arithmetic reference is FP64
matrix multiplication followed by ReLU and one cast to the requested
dtype. Tolerances are 2e-4 absolute and max(dtype epsilon, 2e-5) relative.
A guarded layout miss must equal the original eager operator exactly.
Check the recorded launch route against the selected row bucket. Inspect
the loaded function via cuFuncGetAttribute, including its register count,
static shared bytes, local bytes and maximum threads. Triton contributes
dynamic shared bytes and the compiled warp count and pipeline depth.
Re-evaluate actual allocations against the same physical IR, including the
shared reservation. Local bytes are a signal for inspection, not a direct
spill count. These measurements establish execution and resource fit,
not timing or global optimality.

A separate CLI probe saves [one model](../examples/physical/model.py)
with `proofline source compile`. It recompiles from that same JSON with
`--project-root examples/physical --backend triton --semantics numerical
--dispatch static --instrument-dispatch --no-cuda-graphs --objective memory`
(or `--backend cuda`). Target A uses `--gpu build/physical-demo/measured.json`
and a TOML overlay of `[catalogs.architectures.sm86]` for changed limits.
Target B uses a saved `proofline constraints` artifact after removing that
overlay. Compare the semantic program, optimized functions, physical
revision and every emitted Python file byte for byte. Run the replayed
package with generator seed 2247 and input X scaled by 1/sqrt(K).
The extra (M,N,K) shapes are Triton BF16 (257,65,521), Triton FP16
(256,128,64) at 4 KiB, Triton FP16 (256,4096,4096), CUDA BF16
(24,24,16) at 6 KiB and CUDA FP32 (13,17,7) at 1 KiB and 64 threads.

Baseline a456365: all 12 CLI comparisons agreed. The optional seven
additional cases plus the original corpus produced 40 generated and 6
reference routes. Under the 6 KiB allowance, both the aligned and tail
CUDA problems used a 16×16 tile, 4 warps and 2,048 actual shared bytes.

## Direct, saved and generated — integration builds D2/D3

48 pairs of independent `schedule gemm` invocations matched on target
identity, counts and selected schedule. Use `--backend triton` and
`--backend model`, FP16, top_k=1 for (96,128,256), (3,128,1024),
(256,128,64), (73,81,197), (128,80,127), (256,4096,4096) on a10g, the
measured laptop and that same target with 4 KiB/64 threads or 8 KiB/32
threads per block. The legacy grid has zero feasible schedules under either
thread ceiling for all 24 corresponding queries. The derived search has a
witness on each. For M=73, N=81, K=197 the 4 KiB/64-thread Triton query
returned 352 points and a 16×16×16 two-warp winner. With 8 KiB/32 threads
it returned 403 points and a one-warp winner. The model domain, the Triton
scheduler and the fused emitter can have different candidates and rankings.

The D2 CLI test exercised all twelve cases; D3 additionally ran FP16
(16,16,65536) and (4096,4096,4096). Both matched direct and replayed
compilation in all cases. For the aligned and tail CUDA products under
6 KiB, both now selected 24×24 (192 threads, 41 registers/thread, 4,608
bytes static, 5,632 with the reservation) from three admissible tiles.
The old template had 16×16. The loaded functions matched the dispatch
and computed correct tail values. In D2 the benchmark passed 40 generated
plus six explicit layout misses. Another 46 shape-open D2 probes used
symbolic M,N,K, multiversion, FP16/FP32, CUDA/Triton and M=3,73,257 plus
each emitted finite bucket endpoint below 500 and its two neighbors.
Odd M used N=65,K=257; even M used N=144,K=1024. The routes included
40×40/10-warps and 72×72/18-warps. Every route and loaded allocation
matched the predicted choice and physical limits.

## Diagnostic A/B timings, distinct from correctness probes

Each run uses one GPU, the same random tensors for both implementations,
warm buffers, and separate CUDA Graph captures of repeated eager calls to
the emitted static model. Five warmup calls precede each capture; replay
once before timing. Use 64 inner calls, or 16 for 256×4096×4096, one for
4096³; each sample is two CUDA events surrounding one replay, divided by
the inner count. For paired observations alternate old/new order, discard
four pairs, then take medians over 21. Device clocks vary on this laptop;
compare within each interleaved set, rather than across runs.

Against a456365, D2 changed FP32 CUDA 264×264×1536 from 115.78 to 86.21
µs, and FP16 tail 265×257×513 from 39.29 to 31.01 µs. Coverage by itself
does not ensure improvement: FP16 Triton 256×4096×4096 went from 287.49
to 448.50 µs. D2 selected 128×64×128/4 warps/one stage, 167 registers
and 49,152 shared bytes per block, two resident blocks. D3 preferred
64×64×16/4 warps/one stage, 63 registers and 8,192 B, eight resident
blocks. The paired regression narrowed to 315.2 vs 396.93 µs. With
4 KiB, 256×128×64 still regressed from 2.064 to 2.463 µs in D3.

To isolate why, reuse the exact emitted FP16 tl.dot + ReLU kernel body
including output-type rounding at the product, and vary only the launch
and indexing constants. X sampled as N(0,1)/sqrt(K), Y as N(0,1),
seed 3070. Verify against the same rounded FP64 oracle and inspect loaded
allocations. At fixed M,N,K, BM, BN and warps, shuffle variants every
round (seed 995), discard two rounds, then take medians over eleven.
Capture 16 calls per graph or one for 4096³. Sweep BK=16,32,64,128 with
one to three stages, then BK=64,128,256,512 for long reductions and
BK=16,32,64,128,256 on larger grids with one to six stages. Admit only
panels whose nominal storage (BM+BN) BK 2 stages fits. 179 timings
including repeat probes. Selected controlled observations (µs):

| M × N × K | BM × BN; warps | BK | 1 stage | 2 | 3 | 4 | 5 | 6 |
|---|---|---:|---:|---:|---:|---:|---:|---:|
| 16 × 16 × 65536 | 16 × 16; 2 | 256 | 247 | 189 | 103 | 103 | 102 | 101 |
| 32 × 64 × 65536 | 16 × 16; 2 | 256 | 359 | 243 | 124 | 121 | 118 | 122 |
| 256 × 4096 × 4096 | 128 × 64; 4 | 64 | 297 | 302 | 276 | 302 | — | — |
| 4096³ | 128 × 64; 4 | 32 | 4371 | 4398 | 4388 | 4352 | 4618 | 5351 |
| 4096³ | 128 × 64; 4 | 64 | 4423 | 4484 | 4356 | 4838 | — | — |

A single output tile benefits strongly from useful prefetch distance.
On the saturated grid, additional buffers can cross a residency cliff;
the same BK=256 single-stage geometry took 6,467 µs on 4096³ at
128×64/4 warps (255 registers, 98,304 shared bytes). At 256×128×64
under 4 KiB, fixing 16×16/2 warps/one stage, increasing BK from 16 to 64
reduced 2.624 to 2.048 µs. These diagnostic observations informed the
native cost-model owner; they are not final implementation timings.

## Integration build D5

The D5 build repeated the 48 direct/snapshot schedule pairs, 14 direct
and saved package comparisons, 46 shape-open runs and 46 benchmark cases.
All agreed with the respective source and numeric oracles; 24 previously
empty legacy queries had feasible derived candidates. The seven extra
benchmark cases include an 8 KiB, one-warp 73×81×197 loop with 16 bytes
of local storage per thread in the loaded function. Recorded timings below
are from the separate paired protocol, in microseconds. The ratio column
is the median of per-pair new/old ratios with the interquartile range;
times are medians of each arm. Limits show extra caps over the measured
card; KiB is per block and T is threads per block.

| Backend | Dtype | M × N × K | Caps | a456365 | D5 | Ratio [Q1, Q3] |
|---|---|---|---|---:|---:|---:|
| triton | fp16 | 96 × 128 × 256 | — | 2.928 | 3.117 | 1.059 [1.054, 1.087] |
| triton | fp16 | 3 × 128 × 1024 | — | 8.944 | 4.768 | 0.532 [0.530, 0.538] |
| triton | bf16 | 257 × 65 × 521 | — | 11.088 | 8.240 | 0.743 [0.737, 0.752] |
| triton | fp16 | 256 × 128 × 64 | 4 KiB | 2.094 | 2.223 | 1.054 [0.997, 1.135] |
| triton | fp16 | 73 × 81 × 197 | 8 KiB / 32T | 11.920 | 5.759 | 0.483 [0.481, 0.508] |
| triton | fp16 | 32 × 64 × 65536 | — | 515.469 | 124.031 | 0.241 [0.240, 0.241] |
| triton | fp32 | 128 × 80 × 127 | 64T | 4.816 | 2.797 | 0.577 [0.569, 0.601] |
| cuda | fp32 | 264 × 264 × 1536 | 6 KiB | 115.232 | 85.933 | 0.744 [0.742, 0.747] |
| cuda | fp16 | 265 × 257 × 513 | 6 KiB | 39.200 | 30.972 | 0.790 [0.785, 0.794] |
| cuda | bf16 | 24 × 24 × 16 | 6 KiB | 1.628 | 1.600 | 1.012 [0.971, 1.060] |
| cuda | fp32 | 13 × 17 × 7 | 1 KiB / 64T | 1.534 | 1.536 | 1.003 [0.980, 1.042] |
| triton | fp16 | 256 × 4096 × 4096 | — | 307.520 | 325.632 | 1.063 [1.057, 1.071] |

At the time of this run, the two additional FP16 cases only had D5 artifacts: 99.979 µs
for 16×16×65536 and 5,193.728 µs for 4096³. Both are absolute observations.
The 32×64×65536 improvement used 16×16×512 with two warps and three
stages. The remaining 256×4096×4096 cost penalty was 6.3% by the paired
median, compared with about 56% from the initial D2 arm medians.

An independent static projection sweep sampled ceilings inside warp and
panel intervals. For both backends use seed 3070 and the shape-open
arithmetic protocol above, replacing symbolic extents with fixed values
and alternating FP16/BF16 from FP16. Cases (M,N,K,KiB,threads):

    (1,768,3072,5,48), (3,4096,4096,7,96), (17,512,1024,13,160),
    (37,11008,4096,21,224), (512,256,1024,42,288), (96,96,129,9,65),
    (32,2048,8192,11,96), (256,256,512,12,96), (1024,512,16,5,96),
    (49,49,49,3,96), (64,128,64,2,64), (9,17,5,1,32),
    (128,32,8192,16,96), (128,4096,1024,32,192)

26 generated cases met the numeric and resource criteria. The other
two were CUDA at 48 and 32 threads; the minimum 8×8 CTA requires 64,
so the compiler retained the reference implementation. The Triton
products for both cases executed one warp (4,096 and 1,024 shared bytes,
respectively). The CUDA projection 37×11008×4096 fit a 24×24 panel using
six warps and 4,608 static shared bytes on its seven-warp target.

### Compiler demand versus assumptions about a counterfactual register file

On the measured card overlay max_regs_per_thread_hw=64, keeping 99 KiB
and 1024 threads except for the last case, which uses 32 KiB and 192
threads. Use FP16, BF16, FP16, BF16 and FP16 for (3,128,1024),
(257,65,521), (256,4096,4096), (32,64,65536), (128,4096,1024).
In D5, two generated Triton functions used more registers than this
artificial cap, even though the tile estimate fit: BF16 (257,65,521)
took 72 and the last case took 68. The actual card allows 255, so these
ran correctly and the hardware witness rejected the allocations rather
than the results. A local experiment passing maxnreg=64 at the Triton
call site lowered both to 64 and admitted all five; the BF16 function
then used 40 bytes of thread-local storage. Repeating at 40 registers
likewise admitted all five by passing maxnreg=40 compared with three
without it. The five CUDA functions ran within each cap; the 40-register
case also worked with NVRTC --maxrregcount=40. A 32-register cap retained
the reference for all ten D5 cases before codegen. These are experiments
with a counterfactual target, not claims about the efficiency of spilling.

## Integration build D6

Replayed the exact documented H100 and lab_h100 projection, plus A10G,
using each named preset, a defaults.analysis.gpu entry and a saved
Constraint IR after deleting the TOML. For the lab_h100 named query the
overlay supplied the catalog definition. All three paths per environment
matched the entire constraint artifact, optimized functions and emitted
model and helper bytes; the separate schedule answers agreed on revision,
counts and best schedule. H100 versus the 16 KiB overlay:

| Query | Stock H100 | lab_h100 |
|---|---|---|
| Fused emitter candidates | 3,875 | 196 |
| Fused tile, warps × stages | 16×16×256, 2 × 3 | 16×16×128, 2 × 1 |
| Fused modeled scratch | 96 KiB | 16 KiB |
| GEMM schedule feasible points | 32,484 | 7,706 |
| Schedule winner, warps × stages | 16×16×512, 2 × 1 | 16×16×64, 2 × 1 |

All 14 laptop compilations and executions passed the protocol, as did
40 direct launches and six expected layout misses in --derived. For D6
we recovered the original 2.3.0 wheel from the baseline install, generated
all 14 packages for the old arm and verified all 12 previously available
model and kernel packages matched byte-for-byte. This permits 14 complete
comparisons using the paired methodology above. The geometry is the D6
launch, followed by warp count and pipeline depth. CUDA tiles are square.
All times are µs; ratio is D6/original, using the median of paired ratios.

| Backend | Dtype | M × N × K | Caps | Geometry | Original | D6 | Ratio [Q1, Q3] |
|---|---|---|---|---|---:|---:|---:|
| triton | fp16 | 96 × 128 × 256 | — | 16×16×256, 2w 1s | 3.120 | 3.152 | 1.043 [1.000, 1.079] |
| triton | fp16 | 3 × 128 × 1024 | — | 16×16×256, 2w 3s | 9.024 | 4.095 | 0.453 [0.447, 0.459] |
| triton | bf16 | 257 × 65 × 521 | — | 16×16×64, 2w 3s | 11.133 | 9.085 | 0.815 [0.809, 0.818] |
| triton | fp16 | 256 × 128 × 64 | 4 KiB | 16×16×16, 2w 3s | 2.176 | 2.512 | 1.156 [1.124, 1.182] |
| triton | fp16 | 73 × 81 × 197 | 8 KiB / 32T | 16×16×128, 1w 1s | 11.968 | 5.792 | 0.486 [0.482, 0.488] |
| triton | fp16 | 32 × 64 × 65536 | — | 16×16×512, 2w 3s | 492.992 | 124.128 | 0.252 [0.251, 0.253] |
| triton | fp32 | 128 × 80 × 127 | 64T | 16×16×128, 2w 1s | 5.152 | 2.928 | 0.541 [0.530, 0.646] |
| cuda | fp32 | 264 × 264 × 1536 | 6 KiB | 24, 6w 1s | 118.222 | 87.856 | 0.743 [0.740, 0.746] |
| cuda | fp16 | 265 × 257 × 513 | 6 KiB | 24, 6w 1s | 39.664 | 31.343 | 0.790 [0.788, 0.800] |
| cuda | bf16 | 24 × 24 × 16 | 6 KiB | 16, 4w 1s | 1.376 | 1.424 | 1.033 [0.998, 1.082] |
| cuda | fp32 | 13 × 17 × 7 | 1 KiB / 64T | 8, 2w 1s | 1.216 | 1.200 | 0.998 [0.944, 1.062] |
| triton | fp16 | 256 × 4096 × 4096 | — | 128×64×64, 4w 3s | 320.128 | 318.720 | 1.000 [0.992, 1.001] |
| triton | fp16 | 16 × 16 × 65536 | — | 16×16×512, 2w 3s | 808.736 | 99.632 | 0.123 [0.122, 0.124] |
| triton | fp16 | 4096 × 4096 × 4096 | — | 128×64×16, 4w 1s | 5285.888 | 5317.632 | 0.999 [0.991, 1.011] |

The 256×4096×4096 regression seen in D2 was within paired variation here,
while the 4 KiB case still paid 0.336 µs extra. For 16×16×65536 the new
kernel took 12.3% of the original time. The direction and size of the
effect depend on the workload. These are CUDA Graph device timings for
the emitted programs on this card, not end-to-end Python request timings.

### Register pressure regression witness

The expanded --derived study appends four register scenarios to the
original seven. Under the D6 compiler, FP16 (257,65,521) and a 40-word
thread limit used 50 words. A symbolic FP16 helper called at (73,65,257)
with 8,192 words per block used 96 registers × 128 threads = 12,288
words with Triton. The same CUDA query required 40 registers × 128 threads.
The 64-register static case (128,4096,1024), with 32 KiB and 192 threads,
used 48 registers in D6 and had exceeded the cap at 68 in D5.

The separate symbolic probe for the 8,192-word CTA limit calls both
backends with FP16 and FP32 as in the D2 protocol. In D6, eight of 21
calls overshot the register file. FP16 at M=17,31 used 66 registers;
M=33,73,257 used 96. FP32 at M=17,73,257 used 80. All eight executed
128 threads per block. A second probe holds one CUDA model instance per
dtype open while invoking M=3,33,65,41,73,3,33,65 with N=65,K=257 at
32,768 words per CTA. This crosses multiple team widths and then returns
to cached functions. For D6, the CTA widths were 4,10,18,4,4,4,10,18
warps for both dtypes. All 16 dispatches matched their expected resource
and numeric contracts with exactly three cached functions per instance.

## Integration build D7 — 2026-12-27 12:06 UTC

The original 14 laptop models agreed under direct and detached compilation,
and all ran with the expected resources and outputs. The independent
three-way H100/A10G/lab_h100 parity probe agreed again; the H100 table
above is unchanged. The expanded --derived study ran 50 cases: 44
generated products and six guarded layout misses. At 99/16/8 KiB per
block the loaded FP32 projection kernels used 49,152/8,192/4,096 shared
bytes and 48/64/60 registers per thread respectively. The 6 KiB CUDA
products had one 24×24 panel pair, 4,608 static bytes and 41 registers
per thread, 192 threads per block.

Both static register cases met their 40 and 64 register caps exactly.
The symbolic 8,192-word CTA cases used 64 registers/thread with Triton
and 56 with CUDA, both with 128 threads. The Triton function reported
152 bytes of local storage per thread. All 21 of the separate 8,192-word
boundary probes passed, including the eight that overshot in D6.
All 16 mixed-width dispatches on the 32,768-word architecture passed.
Each model cached three CUDA functions. Inspecting the compiled source
for 4/10/18 warps showed the ordinary default ceiling, then __maxnreg__(96)
and __maxnreg__(56), respectively, for both FP16 and FP32.

Paired event timing with the recovered baseline, same protocol as D6.
Time in µs. The 4 KiB case now uses a single stage and BK=64. The
paired median penalty shrank from 15.6% to 4.7%. The absolute 16×16×65536
baseline changed substantially between D6 and D7 on this laptop;
quote the comparison from one run, not the best arms from both.

| Backend | Dtype | M × N × K | Caps | Geometry | Original | D7 | Ratio [Q1, Q3] |
|---|---|---|---|---|---:|---:|---:|
| triton | fp16 | 96 × 128 × 256 | — | 16×16×256, 2w 1s | 2.944 | 3.056 | 1.038 [1.025, 1.052] |
| triton | fp16 | 3 × 128 × 1024 | — | 16×16×256, 2w 3s | 8.976 | 3.984 | 0.443 [0.428, 0.468] |
| triton | bf16 | 257 × 65 × 521 | — | 16×16×64, 2w 3s | 11.040 | 9.035 | 0.815 [0.809, 0.823] |
| triton | fp16 | 256 × 128 × 64 | 4 KiB | 16×16×64, 2w 1s | 2.061 | 2.158 | 1.047 [1.019, 1.055] |
| triton | fp16 | 73 × 81 × 197 | 8 KiB / 32T | 16×16×128, 1w 1s | 11.920 | 5.728 | 0.482 [0.479, 0.499] |
| triton | fp16 | 32 × 64 × 65536 | — | 16×16×512, 2w 3s | 498.319 | 123.488 | 0.248 [0.247, 0.249] |
| triton | fp32 | 128 × 80 × 127 | 64T | 16×16×128, 2w 1s | 4.800 | 2.560 | 0.533 [0.527, 0.556] |
| cuda | fp32 | 264 × 264 × 1536 | 6 KiB | 24, 6w 1s | 115.440 | 85.744 | 0.743 [0.741, 0.746] |
| cuda | fp16 | 265 × 257 × 513 | 6 KiB | 24, 6w 1s | 39.120 | 30.912 | 0.790 [0.788, 0.795] |
| cuda | bf16 | 24 × 24 × 16 | 6 KiB | 16, 4w 1s | 1.648 | 1.664 | 1.006 [0.971, 1.146] |
| cuda | fp32 | 13 × 17 × 7 | 1 KiB / 64T | 8, 2w 1s | 1.212 | 1.216 | 1.000 [0.963, 1.026] |
| triton | fp16 | 256 × 4096 × 4096 | — | 128×64×64, 4w 3s | 304.574 | 303.680 | 0.995 [0.988, 0.999] |
| triton | fp16 | 16 × 16 × 65536 | — | 16×16×512, 2w 3s | 565.487 | 98.560 | 0.174 [0.173, 0.176] |
| triton | fp16 | 4096 × 4096 × 4096 | — | 128×64×16, 4w 1s | 5244.928 | 5066.752 | 0.965 [0.954, 0.968] |

## Wide rows and bounded partials

D24, 2026-12-27, release build through 3083676. The same SM86 target
and software as in the [protocol](#protocol) above, seed 22127. The two
[reproduction commands](../docs/constraint-ir.md#check-the-generated-program-on-a-real-device)
cover 92 deployments, 276 calls: 44 generated product kernels, six
guarded product layouts executing the original operator, and 42 generated
rows. All 86 generated cases passed the target allocator with their
actual compiled resources. Each loaded function was invoked three times.

The [source model](../examples/physical_rows/model.py) exercises a residual
sum normalized by RMS, a centered normalization and a softmax. Each runs
in CUDA and Triton across seven combinations of width, precision and
capacity, including width 8,193 under 2 KiB shared memory, a register cap
at width 32,771, a narrow thread limit and width 128,256. The reference
computes the result in FP64 before rounding to the requested output type.
Rows include near-constant large offsets and a maximum near the end of
the softmax scan. The table shows residual normalization only. The block
is the selected resident or streamed extent; the error is the largest
absolute difference from the rounded reference.

| Backend · dtype | Width | Intervention | Block × warps | Chunks per scan | Reads | Loaded shared B | Registers | Max error |
|---|---:|---|---:|---:|---:|---:|---:|---:|
| Triton FP32 | 8,193 | 2 KiB | 16,384 × 8 | 1 | 1 | 32 | 80 | 2.384e-7 |
| Triton BF16 | 16,384 | stock | 16,384 × 8 | 1 | 1 | 32 | 128 | 0 |
| Triton BF16 | 16,384 | 32 threads | 1,024 × 1 | 16 | 2 | 0 | 82 | 0 |
| Triton FP32 | 128,256 | 32 threads, 1 KiB | 1,024 × 1 | 126 | 2 | 0 | 136 | 4.768e-7 |
| CUDA FP32 | 8,193 | 2 KiB | 1,024 × 32 | 9 | 2 | 128 | 26 | 2.384e-7 |
| CUDA BF16 | 16,384 | stock | 25,312 × 32 | 1 | 1 | 65,664 | 17 | 0 |
| CUDA BF16 | 16,384 | 32 threads | 25,344 × 1 | 1 | 1 | 65,536 | 17 | 0 |
| CUDA FP32 | 128,256 | 32 threads, 1 KiB | 32 × 1 | 4,008 | 2 | 0 | 27 | 2.384e-7 |

The CUDA resident extent describes the allowed bucket width; shared
allocation follows the actual row and the team's exchange. The driver
opts in when needed. See the [paired D18/D20 measurements](launch/stream-cuda.md),
[Triton layout evidence](launch/stream-triton.md) and
[backward replay](launch/stream-autograd.md). These complement the
standalone [partial-row protocol](reduction.md), which can issue two
grids sharing FP32 statistics instead of scanning with one owner.

The [split-product test](../tests/compiler/test_forge_constraints.py)
traced one 5,928-byte allocation for three FP32 owners of 494 cells.
The shapes 2×13×19, 5×13×19, 1×35×19 and 1×2×577 used one, three, two
and four grids respectively. All shared the same scratch pointer within
each request and matched the integer-valued reference exactly. The
[attention test](../tests/compiler/test_attention_forge.py) used Hq/Hkv=8/1,
KV=32769, D=64, FP16, no causal mask and A10G inputs to the solver. With
12,480 B it dispatched three shards for Q=1; B=5 was sliced into 2,2,1
samples with shared partial and log-sum-exp buffers. At Q=3 one sample
no longer fit and the kernel stored directly. Two CUDA Graph replays
for each dynamic case matched the direct launch bitwise, maximum error
1.45e-5 or less against FP32 SDPA. The execution device throughout was
the SM86 laptop.

## One byte at the physical boundary

Release 6d6492a, 2026-12-27. The CPython 3.13 wheel installed from the
source distribution compiled the [same saved projection](../examples/physical/model.py)
in sixteen profiles. Use the [walkthrough](../docs/constraint-ir.md#bind-the-two-irs)
with FP32 M=256, N=64, K=1024, `--dispatch static --objective memory
--semantics numerical --backend triton --instrument-dispatch --no-cuda-graphs`.
For each row below create two TOML overlays, the only field being
`max_smem_per_cta_kb` under `[catalogs.architectures.sm86]` (measured
laptop) or `[catalogs.architectures.sm90]` (`--gpu h100`). The value is
the number of granted user bytes divided by 1024. For example, 12,287 B
is exactly 11.9990234375 KiB. Save the constraint image with the overlay,
then compile from the image alone. This changes a compiler permission,
not the hardware on the bench.

| Target | User bytes | Source geometries | Selected BK × stages | Modeled shared B | Loaded shared B |
|---|---:|---:|---:|---:|---:|
| SM86 | 12,287 → 12,288 | 91 → 137 | 16×3 → 32×3 | 6,144 → 12,288 | 4,096 → 8,192 |
| SM86 | 16,383 → 16,384 | 153 → 196 | 32×3 → 32×3 | 12,288 → 12,288 | 8,192 → 8,192 |
| SM86 | 24,575 → 24,576 | 286 → 358 | 32×3 → 64×3 | 12,288 → 24,576 | 8,192 → 16,384 |
| SM86 | 73,727 → 73,728 | 1,187 → 1,298 | 64×3 → 128×3 | 36,864 → 73,728 | 24,576 → 49,152 |
| SM90 | 8,191 → 8,192 | 38 → 62 | 16×3 → 64×1 | 6,144 → 8,192 | offline |
| SM90 | 16,383 → 16,384 | 153 → 196 | 32×3 → 128×1 | 12,288 → 16,384 | offline |
| SM90 | 16,511 → 16,512 | 196 → 196 | 128×1 → 128×1 | 16,384 → 16,384 | offline |
| SM90 | 98,303 → 98,304 | 1,630 → 1,756 | 128×3 → 256×3 | 49,152 → 98,304 | offline |

The source launch at 12,288 B uses two warps and a 16×16 output:
`3 × (16 + 16) × 32 × 4 = 12,288`. Inspection of the emitted reduction
loop confirms that the divisor of `tl.cdiv(k, ...)` changes. Across all
eight SM86 artifacts, run `Projection` three times on the same pair of
random tensors (seed 22127). The maximum difference from the rounded
FP64 oracle was 0.00012969970703125. Loaded allocations were read with
`allocation` in the [hardware replay](../benchmarks/physical_replay.py).

On SM90, 16,511 → 16,512 B leaves the fused launch domain unchanged,
but the standalone analytical `--inspect 32 32 32 4` gains its second
stage at exactly `2 × (8192 + 64)` B. The analytical domain grows from
7,957 to 8,501 points there. Conversely, 16,383 → 16,384 B changes the
fused domain while that analytical family stays at 7,706. A change in the
physical input is observable precisely where an implementation's demand
crosses it. A changed count and a changed winner are separate observations.

### Distribution replay

The same 6d6492a source distribution (Linux x86-64, GCC 13) built wheels
for CPython 3.10.21, 3.11.16, 3.12.3, 3.13.15, 3.14.7 and 3.15.0rc2.
Install each one into a fresh environment outside the checkout, run
[the wheel probe](../tests/packaging/check_wheel.py) in isolated mode,
and compare the decoded records rather than serialized whitespace.
The [source and schedule walkthrough](../docs/constraint-ir.md) provides
the inputs. In each wheel, use the inline JSON-RPC image for both projection
targets, all three matrix families, five row profiles, the three row
lowerings and the [workspace interventions](schedule.md#workspace-is-a-query-bound--d22--2026-12-27).
Compare the chosen protocol, stage window, covered count, workspace
and constraint revision. The results agreed across all six interpreters.
The offline worker needed neither a GPU runtime nor Torch to answer
these queries. The native feasibility path covered installations without Z3.

On CPython 3.14.7 with Torch 2.11.0+cpu the alias and session scenarios,
deferred-annotation capture, occupancy and feedback cases also ran against
the installed wheel. For live projection tests requesting the checkout's
`examples` namespace, put the extracted source tree **after** the wheel
on the import path and verify both `proofline` and `proofline._native`
resolve under the environment's site-packages. This keeps the test inputs
available without accidentally loading development code. The optional
RTX 5090 Part B calibration input was external to this study.
