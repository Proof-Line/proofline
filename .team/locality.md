# GEMM grouped traversal — 2026-12-27

**Contract.** A tile fixes the output grid, not its traversal. With
`group_m = "derive"`, choose the grouping height from every integer in
1…M **tile rows**, once per grid. Each group visits its rows within a
column, then advances columns, following [Triton grouped program IDs](https://triton-lang.org/main/getting-started/tutorials/03-matrix-multiplication.html).
The final group can be shorter. The policy's sampled waves, effective SM
count, A/B byte widths and L2 window determine the modeled score. A
configured group bonus saturates at the fallback height. Explicit lists
retain their original order for ties; derived ties use the smaller height.
With zero L2 the established fallback rule applies. A traversal changes
the traffic estimate and emitted program, not the number of schedules.

[Native selection](../cpp/src/kernels/schedule.cpp) returns a witness
and its reuse ratio. The [FX schedule](../cpp/src/kernels/codegen.cpp)
retains this choice for each physical dtype, including the FP8 epilogue's
modified grid. The original C++ tile-only and five-field launch APIs remain
projections. An explicit `fx_group_m` constrains the same axis before
selection; [Triton emission](../proofline/compiler/lowering/gemm.py)
passes the chosen height to the corresponding dtype branch. [Query tests](../tests/scheduling/test_gemm_locality.py)
also exercise a TOML grid, archived policy and an explicit restriction.

## Why the reduction is exact for this model

Let M,N be grid extents, S the SM count, and P the number of sampled
CTAs. Every height at least P has the same observed footprint. Once the
bonus saturates, only the earliest tied height matters. When a short
last group is invisible and the bonus has saturated by S, height S
already achieves S distinct rows and one column per wave. Taller groups
cannot improve this. Preserve the final clipped group wherever visible.

A wave of w tiles touches r rows and c columns with rc ≥ w. Savings
decrease monotonically with their byte footprint, including through the
L2 capacity discount. For a fixed r the smallest possible c is ceil(w/r).
Probe the first r in each constant-ceil run to get an optimistic savings
bound and a promising starting height. Only exact traversals can win.

For heights [lo, hi], a regular wave visits at least min(w, lo) rows
and min(N, ceil(w/hi)) columns. With h = min(lo,S), every height has
at least max(M−h+1, floor(M/hi)·lo) initial rows in groups of height
at least h: a short final group contains at most h−1 rows. Use the
unrestricted rectangle bound for waves crossing this prefix. Sum the
per-wave bounds in original binary64 order, cap reuse, and include the
largest possible group bonus. Prune only dominated intervals, retaining
earlier ties. Regular waves advance the column and group offsets by
quotient/remainder, with explicit interval footprints for clipped waves.

This is exact optimization of a sampled locality estimate. Remote memory
placement, cache interleaving and real CTA arrival order require different
evidence; see [tile-level simulation for multi-chiplet GPUs](https://arxiv.org/abs/2606.11716).

## Evidence

[Native address-set tests](../cpp/tests/kernels/schedule.cpp) enumerate all
heights, partial groups, and clipped waves independently of the footprint
formula. A supplementary local comparison against `ce4c9fa` enumerated
1…M and replayed the old five heights on 100,000 cases. Both selected
height and binary64 ratio matched each corresponding oracle. GCC 13.3,
`std::mt19937_64` seed 127607, M 1…300, N 1…100, S 1…192, 1…80 waves;
varied row and column bytes, fallback, bonus, L2 size, capacity and reuse
caps.

Host search time in µs per grid, Linux x86-64, i9-12900H CPU 8, GCC 13.3
C++23 -O3, median of nine thread-CPU batches, one warm-up per cell.
1,000 calls per batch except exhaustive (max(1, floor(500/heights))).
H100 profile geometry (132 SMs, 50,000,000 B L2), BF16, K=1024, 64
sample waves, default score. Columns compare the old five-height policy
and the derived domain, plus the old algorithm scanning each height up to
min(M, 8,448), a complete prefix oracle. Reuse fractions are estimates.

| Grid M×N | Tile BM×BN | Old → derived height | Old → derived reuse | Old → derived µs | Full scan µs |
|---|---|---|---|---|---:|
| 3×36 | 64×64 | 1 → 1 | .81944 → .81944 | .034 → .019 | .035 |
| 32×128 | 64×64 | 16 → 11 | .90283 → .90857 | 1.81 → 1.75 | 11.28 |
| 128×128 | 64×64 | 16 → 11 | .90270 → .91028 | 3.75 → 1.46 | 89.79 |
| 4096×2 | 64×64 | 2 → 11 | .74231 → .74231 | 2.68 → 1.74 | 2971.62 |
| 128×128 | 16×128 | 16 → 33 | .92535 → .94529 | 3.65 → .86 | 92.95 |
| 2³⁶×512 | 64×64 | 16 → 11 | .90483 → .91223 | 3.54 → 1.32 | 5937.27 |
| 2³⁶×1 | 16×128 | 8 → 8 | .88216 → .88216 | 2.55 → .74 | 6068.96 |
