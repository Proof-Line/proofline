# MoE team windows — D21, 2026-12-27

The [D8 grouped physical model](derived-domains.md) charges a dense Triton
CTA a K-dependent fragment cost. D20 still visited every K × team combination
and counted all stage multiplicities for rejected teams. D21 inverts the
register demand before admitting a depth or adding any stage multiplicity.
[Native admission](../cpp/src/kernels/moe_search.cpp) and
[product inverse](../cpp/src/kernels/product_space.cpp) share the same
non-specialized register cost, exposed through ProductSpace::register_depth.

For each eligible team of T threads, obtain an allocation-aware raw
register ceiling R once. The model also enforces its raw policy cap.
Triton enforces the quantized cap through the allocation inverse. Let
A = ceil(MN/T) and r be the policy reserve. A team with R < A+r cannot
own this output. Otherwise each thread has R−A−r words left for input
fragments. For row bytes B = M × activation_bytes + N × weight_bytes
the dense K limit is floor(4T(R−A−r)/B). A capped fragment that fits
at saturation, including the analytical model's zero fragment, imposes
no K limit. ProductSpace checks fractional byte boundaries against the
forward equation. Its independent shared bound S in K elements also
accounts for the final output exchange reusing staged storage.

The dyadic K family begins at grain k. Under joint ceiling C = min(S,
register_depth), every permitted K up to C is feasible; the eligible
prefix has bit_width(floor(C/k)) elements clipped to the shape envelope.
Every stage interval starts at one, ending at min(floor(S/K),
ceil(reduction_length/K)) for async or one for sync. A cumulative stage
count array per panel grows only to the farthest admitted prefix.
The first eligible team in caller order, first K and stage one provide
the stable price witness. Every admitted point contributes three
strategies, independent of top-k pricing compression. Explicit K or
stage queries retain ordered forward admission and their rejection
histogram. Each report counts distinct nonempty (M,N,warps) team_windows
and (M,N,warps,K) stage_windows before strategy and depth multiplicity.

## Differential evidence

[Forward launch oracle](../tests/scheduling/test_moe_search.py) checks
the H100 BF16 cap of 63 with raw and rounded costs on every launch.
The 16×16×16 one-warp team needs 60 raw and 64 allocated; the two-warp
team uses 52 raw and 56 allocated. The latter wins, with 13 team windows,
25 stage windows and 1,704 feasible choices. A cap of 44 consumes the
entire reserve, producing zero attempts and an empty-domain explanation.
The [SDK replay](../cpp/tests/kernels/moe_catalog.cpp) materializes K:
at cap 255 it restores D20's 8,964 attempts, 840 register and 198 residency
rejections, while both paths have 7,926 feasible Triton choices.

Across all 41 shipped occupancy profiles, compare the generated path and
the explicit resolved K vector with cap in [44,55,63,64,127,254,255],
model or dense widths 1/2/4, using either derived axes or explicit
M=[16,32,64], N=[64,16,128], warps=[4,2,1,8]. Native problem:
hidden=259, FFN=513, gated, routed=[2,0,66,33], top_k=11, reserve=44,
traffic widths 2/0.7, atom=16, async. All 2,296 pairs agree on legal
launch counts, admitted tiles, both window counts, maximum stages,
and every ordered winning schedule including timing and allocation.

An independent D20 vs D21 release comparison used Python Random(2743)
for 500 trials: draw 1–10 counts (each 0–1999), hidden 20–4096, FFN
33–2596, gated [true,false], top_k [1,2,3,5,8,13,30,300], cap 35–255,
weight width [0.5,1,2,4,0.7], backend width [model,1,2,4], async
[true,false]. Feasible totals, admitted tiles, maximum stages and all
ranked and per-strategy results matched D20 exactly.

## Cold host planning time

Linux x86-64, CPython 3.13.15, release extensions from the same checkout,
direct moe_search.search (bypasses the result cache). Run both builds in
D20/D21/D21/D20 order. Each cell is the mean of two seven-run medians,
350 calls/run. H100 limits, 132 processors, rates 989.4e12 / 67e12 /
4e12 / 3.35e12, launch 1 µs; both widths 2, K atom 16, reserve 44, cap
255, gated, async, top_k=3. Four experts use [17,0,16,0]; elsewhere
counts[j] = floor(8t/E) + 1 + (j mod 7). Times are host microseconds,
not kernel speedups.

| E, t, hidden, FFN | Model D20 → D21 | Dense Triton D20 → D21 |
|---|---:|---:|
| 4, 33, 256, 512 | 6.48 → 4.67 | 22.62 → 5.29 |
| 8, 33, 512, 1536 | 12.23 → 8.11 | 40.21 → 8.25 |
| 64, 128, 4096, 14336 | 12.43 → 10.46 | 30.24 → 9.81 |
| 256, 16384, 7168, 2048 | 41.97 → 33.82 | 89.87 → 31.45 |
