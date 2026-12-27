# Generating a physical domain — 2026-12-27, from a456365

[Ownership](ownership.md) · [User walkthrough](../docs/constraint-ir.md) · [Physical replay](derived-replay.md) · [Grid locality](locality.md) · [CUDA Forge execution](forge-strip.md)

## Why the same model now has a different domain

The old 2,016 points were the product of policy lists after shape/protocol
trims; they described a question about a hand-written experiment. The
default question is about a lowering on a machine. In 2.3.0 the lowering
has three inputs: preserved semantics and shapes, the bound resource
snapshot, and the query (objective, implementation and any deliberate
restrictions). Keep rate and capacity semantics independent: a changed
rate can reorder a domain of exactly the same cardinality.

[ProductSpace](../cpp/src/kernels/product_space.cpp) gives upper bounds
for all three panel edges and an allocation window at a fixed team.
[Family](../cpp/src/kernels/gemm_family.hpp) owns masked binary indexing,
instruction grains, exchange and panel layouts, output ownership and
legal reduction intervals. The scalar warp path can work below a device's
representative grouped instruction size. The latter is mandatory for
specialized consumer groups. The analytical model uses its bank-layout
padding and TMA metadata; the Triton template charges a dense full live
K fragment and reuses panel storage for the output exchange. FP32
partials require a larger exchange even for half-input Split-K. Actual
static CUDA kernels have eight thread rows and permit non-binary tiles.
The separate [launch rules](launch/derived.md) and [spatial domains](spatial.md)
describe these consumers. Unknown occupancy remains explicit.

* [CUTLASS stage-count inversion](https://github.com/NVIDIA/cutlass/blob/main/include/cutlass/gemm/collective/builders/sm90_gmma_builder.inl)
  and its [family versus runtime limit incident](https://github.com/NVIDIA/cutlass/issues/3144)
  illustrate why a panel bound must consume the resolved CTA budget rather
  than the architecture family's headline size.
* [ROLLER](https://www.usenix.org/conference/osdi22/presentation/zhu)
  constructs tiles against accelerator features. Here the legal range is
  separate from price and from enumeration order. The
  [Triton index ABI](https://triton-lang.org/main/python-api/generated/triton.language.arange.html)
  is one reason for a binary family, not a reason to require CUDA tiles,
  integer split counts or unrolled stage counts to be powers of two.
* [Stream-K](https://arxiv.org/abs/2301.03598) changes the work units.
  The work grid bounds useful buffering; only boundaries inside a tile
  need partials, unlike a separate reduction over complete Split-K output
  matrices. [TileSight](https://arxiv.org/abs/2607.22432) is a related
  analytical modeling reference, not a numerical calibration source.

### Dense products and retained optima

For fixed BM, BN, BK and team/depth, let I denote K iterations,
C the unsplit output population, S the SM count, and s the split.
The wave denominator, omitting S, is ceil(C s / S) ceil(I / s).
Cancel s before multiplying, so the floating score preserves the same
order as the bound. A smaller s with no larger denominator weakly
dominates a larger s in all supported ranking metrics. Each displayed
signature includes s. Once k earlier signatures dominate a factor the
[selector](../cpp/src/kernels/gemm_selection.hpp) skips the rest of that
constant-ceil(I/s) run. The same prefix skyline serves every legal team
and depth for that panel: at depth d>1 the useful split upper bound is
min(physical split limit, floor((I-1)/(d-1))). The cardinality and stable
ordinal still include all admitted points. At full modeled bandwidth
and final issue tier, deeper stages can only reduce residency and lose
splits. The full-row and certificate paths keep their distinct semantics.
For a certificate, monotone latency within each split run allows a direct
search for every predicate transition. Every surviving signature has an
actual witness. The three host latency floors imply their maximum; an SDK
caller can also set an independent minimum latency.

**2026-12-27, Linux x86-64, GCC 13 Release, CPython 3.13, i9-12900H.**
Compared the initial full pricing implementation (D2) with the split
skyline and stage reduction (D4) via prepared native planner.solve,
including binding and returned reports but excluding Python's public
memo. Medians of up to 24 process CPU observations (stop after 400 ms
aggregate per case), H100, BF16, batch 1, three displayed choices,
255-register cap, all protocols. These are host search times.

| M, N, K | Covered | D2 → D4 ms |
|---|---:|---:|
| 192, 2304, 5120 | 346,993 | 15.98 → 1.85 |
| 16, 16, 1048576 | 1,638,064 | 67.78 → 0.28 |
| 1, 1, 4194304 | 6,550,864 | 274.77 → 0.30 |

The 54 paired runs across model, emitted and explicit policies preserved
counts, winners and exact displayed latency. [Full-sort regression](../cpp/tests/kernels/gemm_search.cpp)
compares all displayed signatures and mode alternatives including order
ties. [Independent forward oracle](../tests/scheduling/test_gemm_derived.py)
checks shape, allocation and occupancy without the inverse. A supplemental
randomized probe (Python Random seed 197087) compared 400 small queries
on H100, A100, B200, T4, RTX 5090 and MI300X in FP16/BF16/FP32/FP8/INT8,
M≤112 N≤116 K≤473, batch 1–4, register cap 41–255, k in {1,2,3,7,17,121},
permuted objectives, pinned and open axes, and random nextafter latency
floors. All 889,386 materialized points yielded the same sorted results
and predicate optima as reduced queries, including 57 empty domains.

## Inverse residency contract — 2026-12-27

[occupancy::capacity and register_capacity](../cpp/include/proofline/occupancy.hpp)
invert the [allocator](../cpp/src/resources/occupancy.cpp) before proposing a
tile. All ceilings are inclusive. For desired residency r, raw shared bytes x,
a per-block reservation h and shared allocation quantum q, require
r q ceil((x+h)/q) ≤ SM bytes. The available user bytes per block are thus
min(CTA cap, q floor(SM bytes / (r q)) − h). Zero allows register-only
launches. A negative storage-only ceiling means even the reservation fails.
The whole-warp domain is empty exactly when capacity.warps = 0.

For w warps per CTA, n partitions and P words per partition, distributing r w
warps requires ceil(r w / n) slots in at least one partition. All partitions
have equal capacity, so the warp budget is min(floor(CTA words / w),
floor(P / ceil(r w / n))). The optional query cap c applies to **quantized**
registers per thread, which the allocator clamps at the hardware maximum.
Only when c is tighter than that maximum, limit a warp to
(c+1) × warp_size − 1 words before rounding down to the register quantum.
The same primitive supplies the forward evaluator's next register cliff.
For a raw (rather than allocated) query bound, intersect it with the returned
register ceiling. Launchers with partially filled warps use
register_capacity_for_threads for the independent raw thread limit. A target
without a modeled register allocator exposes supported=false; explicit
storage and thread bounds still apply. The register ceiling in that case is
the caller budget, or unbounded_registers (None in Python) when omitted.

[Native witnesses](../cpp/tests/resources/occupancy.cpp) compare every point
of a compact machine with odd partitions and nondividing allocation quanta.
[Host launch examples](../tests/hardware/test_constraint_wire.py) include
the H100 hardware clamp at 255 vs a 254-register query. See the [CUDA Best
Practices Guide, occupancy](https://docs.nvidia.com/cuda/cuda-c-best-practices-guide/index.html#occupancy)
for the distinction between requested and allocated registers.

Isolated GCC 13.3 -O3, x86-64 Linux, 2026-12-27: 1,000,000 randomized
machine and endpoint probes (std::mt19937_64 seed 20261227, widths 1–88,
partitions 1–9, allocation quanta 1–501 and 1–251) agreed with evaluate.
An additional sweep checked 2,254,485 endpoints over all 41 shipped targets.
For 24 full occupancy models it varied desired residency from 1 through
max_ctas + 1; for 17 partial models it checked single-block facts. Every legal
warp count and every quantized query cap from zero through the device maximum
plus one were compared to the forward model at the returned register ceiling
and one above. Empty domains and the first omitted warp and shared byte were
checked independently.

For H100 limits (warp 32, 4 partitions, 65,536 register words, allocations
of 256 words/warp), time 2^20 calls per loop, w = i%8+1, r = (i/8)%8+1,
c = i%64+128, zero requested shared bytes. Median of five interleaved
loops: 25.43 ns per register_capacity vs 343.73 ns to binary-search
1..255 using evaluate with quantized_regs ≤ c. Both sums were 109,314,048.
This compares host allocation arithmetic, not kernel speed.

Forward-path check with release flags (-O3 -DNDEBUG -fPIC -fvisibility=hidden
-fvisibility-inlines-hidden), GCC 13.3: extracted limits validation initially
added a function call to the evaluator. Inlining preserves register reuse.
Median of 5 interleaved 2^22-call trials, H100, warps = (i%8)+1,
registers = ((i/8)%27)*9+1, shared bytes = ((i/4)%80)*1024, sum of
allocated_smem + resident_ctas + next_reg_cliff = 174243656060:
40.30 ns before extraction, 51.24 ns out of line, 39.56 ns inline.

### Grouped expert projection: count launches, price signatures (2026-12-27)

[MoE geometry](../cpp/src/kernels/moe_geometry.hpp) separates two counts:
legal launches across three strategies, and full projection prices. Experts
have distinct CTA populations, as in the
[CUTLASS grouped scheduler](https://docs.nvidia.com/cutlass/4.3.0/media/docs/cpp/grouped_scheduler.html);
keeping padded work distinct from useful work matters for the routing
imbalance described by [MegaBlocks](https://arxiv.org/abs/2211.15841).

The current price uses whole waves, fixed peak rates and compulsory traffic.
For a fixed M,N and team, all the legal K × stage intervals share one
register test. Doubling K can only increase the rounded reduction length.
Doubling M or N can at best halve the integral wave count at twice the
work per slot. The dominance holds separately for each projection and
strategy; waste also cannot improve. Thus an earlier admitted lower
rectangle containing top_k distinct (M,N) signatures excludes a tile from
the shortlist under stable ties. This shortcut depends on the price model;
revisit it when tile-dependent utilization, launch costs or objectives
change. Explicit K requests retain full pricing and provide the
[exhaustive comparator](../tests/scheduling/test_moe_search.py).

GCC 13.3 -O3, x86-64 Linux, CPython 3.13.15, base a456365 with the derived
domain changes. Direct pybind search, median 7 × 300 calls per case (host
time, **not** GPU measurements). H100 limits, 132 processors, rates
989.4e12 / 67e12 / 4e12 / 3.35e12, launch 1 µs; BF16 both operands,
reserve 44, cap 255, K atom 16, async, gated, top_k 3. Routed counts
are floor(8t / E) + 1 + j mod 7 at expert index j.

| E, t, hidden, ffn | Legacy → derived feasible | Priced tiles | Host µs |
|---|---:|---:|---:|
| 8, 33, 512, 1536 | 414 → 24,558 | 24 → 5 | 13.40 → 11.03 |
| 64, 128, 4096, 14336 | 414 → 20,421 | 24 → 4 | 31.43 → 12.14 |
| 256, 16384, 7168, 2048 | 414 → 36,498 | 24 → 5 | 94.59 → 40.83 |

For 160 Python Random(2743) trials, draw in order 1–10 expert counts
(each 0–1999), hidden 20–4096, ffn 33–2596, gated [true, false],
top_k [1,2,3,5,8,13,30,300], register cap 45–179, weight width
[0.5,1,2,4] bytes. Supplying the entire generated K vector explicitly
produced identical feasible counts, per-strategy winners and ordered
shortlists including timing, waste, binding resource and efficiency.

### Row reductions: vector-specific cuts and live teams (2026-12-27)

Baseline a456365, integrated D4 build. The [row scheduler](../cpp/src/kernels/reduction_search.cpp)
uses the [Triton binary warp-team convention](https://github.com/triton-lang/triton/blob/main/third_party/nvidia/backend/compiler.py).
A streaming iteration carries two vectors in the register model. A row in
shared memory carries one vector (up to eight elements) plus the staged
width. A register-resident row carries exactly ceil(width / threads) FP32
elements per lane and vectorizes only when that footprint stays exact.
Two simultaneous statistics per warp model e.g. the maximum and denominator
of an [online normalizer](https://arxiv.org/abs/1805.02867). A single warp
uses shuffles. The archived 8-byte exchange floor matters on MI300X, MI325X
and MI355X, where the old 64-thread launch is one wave. Keep this in the
[legacy policy](../proofline/config/data/nongemm.json), separate from
explicit thread or split restrictions.

For underfilled rows (rows < processors) and each load width v, choose
alignment a = v (at least two elements for paired rotations). The number
of indivisible units is u = ceil(width / a). At split s the maximum cut is
a × q, q = ceil(u / s). Identical q lasts through floor((u−1)/(q−1))
when q > 1. Only the first count in that interval gives every CTA work;
merge the vector-specific sequences and jump to the next quotient. A
64-element row at split 5 has an active scalar cut of 13 but an eight-wide
cut of 16 leaves CTA 5 idle. Aligning the whole search to the largest
vector would lose this valid geometry.

A legal team of t threads and vector v additionally needs cut > (t−warp)
× v to make its last warp useful and s ≤ ceil(processors × resident / rows)
to fill one resident fleet. Registration and exchange demand are monotone in
team size at fixed v. Their grants form a prefix, which allows the search to
stop as soon as a larger derived team cannot contribute. With no modeled
occupancy the known bound is one task per processor. The policy's underfill
optimization and streaming/persistent footprints are lowering rules; the
target owns the allocator. The [Forge template](../proofline/compiler/forge/reduction.py)
uses only the single-CTA streaming lowering and receives a binary tile bounded
by both the actual lane vector grant and the padded row extent.

Evidence on x86-64 WSL2, i9-12900H, GCC 13.3 -O3, Python 3.13.15:

* [Native and Python regressions](../tests/scheduling/test_reduction_search.py)
  include the [one-warp SM reservation boundary](../cpp/tests/kernels/reduction_search.cpp).
  An independent C++ forward enumeration (std::mt19937_64, seed 20261227)
  exercised 5,000 domains with 1–16 processors, 1–8 CTA slots, 8/16/32/64
  lanes, partial thread caps, 1–5 partitions, 1–64 Ki register words, 0–31.75
  KiB SM storage, 0–1 KiB reservations, modeled and partial targets, register
  budgets 15–194, four dataflows, 1/2/4/8-byte elements and 1–17 rows.
  It scanned every split through ceil(processors × max_ctas / rows), all
  vector powers and teams, retaining only nonempty useful cuts and forward
  allocations. The 193,016 admitted of 384,009 checked launches agreed with
  all counts, distinct signatures, domain projections and top-3 prefixes.
* 40,000 custom limits (Python Random(2026), 1–65 threads, 16/32/64 lanes,
  1/16/128-byte SM quanta, fractional CTA caps, 0–32 scratch bytes and
  0.1–12.5 bytes per element) agreed at both capacity endpoints and one
  element above, compared against the allocator. The [boundary case](../cpp/tests/kernels/nongemm.cpp)
  with 41.5 CTA bytes, 8.5 scratch and 1.1 bytes per element fits 30.
* Replay against the baseline wheel: all original report fields agreed in
  1,640/1,640 cases after removing only the new domain metadata. All 41
  devices × BF16/FP32 × five stock row operations × (rows, width) in
  {(4,16384), (1,128256), (512,128), (24,31690)}; top_k=20.
* For BF16 H100 softmax, median uncached Python report time over five
  30-call runs (vary target_name per invocation, top_k=3), legacy wheel →
  derived D4: 4×16384, 267 → 479 µs (104 → 1,716 feasible); 1×128256,
  216 → 760 µs (80 → 6,652 feasible); 512×128, 209 → 224 µs (45 → 17
  feasible). On 1×128256 the selected split grew from 8 to 19, with model
  cost 2.848 → 2.000 µs. These are host search measurements and estimated
  candidate costs, distinct from an on-device kernel benchmark.

### Matrix chains: price the library envelope, charge the emitted kernel (2026-12-27)

[Library projection](../cpp/src/transformation/machine_space.cpp) and
[fixed-launch scoring](../cpp/src/transformation/machine_gemm.cpp) share
the panel allocator, not a catalog of vendor algorithms. A library quote
is a model of alternatives available to an implementation, **not** a
claim that cuBLAS executed a particular tile. An emitter quote is tied to
one admissible tile, with its actual element width, padding/layout
exchange, whole pipeline scratch and a single launch. A short K reduces
useful prefetch slots, never the static allocation. A library can instead
use two launches plus FP32-or-wider partials. This distinction follows
[CUTLASS's buffering and split-K design](https://docs.nvidia.com/cutlass/4.8.1/media/docs/cpp/efficient_gemm.html);
the importance of measuring underfilled waves for irregular products is
also discussed in [JSA 160, 103341](https://doi.org/10.1016/j.sysarc.2025.103341).

* Grow each instruction grain by doubling to cover one vector load per
  lane in the minimum square panel. Preserve nonbinary atom alignments.
  In the library model, all warp teams for a panel have the same issue
  rate. The maximum resident team dominates because every team faces
  the same further shared-memory bound. At each fixed residency, the last
  useful stage count weakly dominates earlier counts, with single-stage
  issue priced separately. After fragment K saturates, doubling panel
  depth maps stage s to previous stage 2s exactly. The
  [forward allocation witness](../cpp/tests/transformation/machine_gemm_cases.hpp)
  checks all stages through first rejection, with 12×20×7 atoms, three
  partitions, seven warps per CTA allowed and a 384-byte reservation.
* Try each split through ceil(K/BK) subject to available device-local
  memory. The reduction reads the partials even if they stay in cache.
  A 16×4097×32 example prefers five partitions; a three-partition physical
  ceiling and a one-partition ceiling yield different, repriced plans.
  For a fixed number of steps ceil(I/s), more splits do not improve
  padded work. Skip that plateau only after the grid and bytes in flight
  have saturated, and, for warm K-tier pricing, when latency does not
  fall at a more distant tier. Dyadic K panels coarsen the minimum
  panel's breakpoints. A second bound rounds the minimum CTA wave to
  the smallest area multiple for each issue-rate class. Never apply the
  wave bound across an improvement of issue rate.
* [Adaptive dispatch](../cpp/src/transformation/machine_dispatch.cpp)
  serializes geometry and residency intervals, not a runtime compiler.
  It uses the same discrete segment capacity as graph::gemm_io,
  the hierarchy's cumulative persistent capacities and per-tier ports,
  and separates workspace capacity from a user's preferred budget.
  The former continuous cache approximation disagreed on 27 of 1,600
  checks. The exact version agreed on price (relative tolerance 1e-12)
  and workspace in all 1,600. Setup: std::mt19937(3097), five 320-product
  runs: H100 FP32, warm and cold K-tier with Q_half=4096 and nonzero
  theta, custom 12×20×7 atom/9,301 B shared/4,096 B L2/5 SM, and 120 B
  shared (unstaged). Sample M=2..556, N=2..494, K=0..1276, batch=1..5,
  every third shape 16×K×32 including K=4096, periodic empty and vector
  overrides. The Python side expanded the residency intervals into
  individual integer stages, visited every integer split and disabled
  price-floor pruning. The same [documented three-input chain](../docs/machine-plan.md)
  was accepted for all 41 presets at FP32 and BF16; 53/82 chose the
  machine optimum over the original, 29/82 retained the original. [Published model regression](../tests/source/test_machine.py)
  exercises both sides of a whole-cache-segment choice against static
  lowering.

Host cost measurements, not GPU timings: GCC 13.3, C++23 -O3, i9-12900H
WSL2, baseline a456365 and integrated source, medians of nine alternating
runs under a shared workload. H100 chain dimensions
[4096,128,64,128,1024,64,384,512,32,8192,512,64,128,512,2048,128,256],
original order from compiler::matrix_chain. Per-GEMM inputs use cyclic
indices (i+1, i+4, i+5) modulo 17. The bounded thread-local memo reuses
scalar quotes only within an exact physical price book; changed rates,
storage or geometry invalidate it. Calibrated demands always carry their
actual hierarchy and coefficient state.

| Workload | FP32 before → after | BF16 before → after |
|---|---:|---:|
| Reused projection, 20,000 quotes, µs/quote | 0.265 → 0.016 | 0.192 → 0.015 |
| Standalone, 1,000 quotes, µs/quote | 3.59 → 0.040 | 1.68 → 0.034 |
| 20 repeated 16-operand plans, µs/plan | 194 → 89 | 139 → 56 |
| Published helper, bytes | 4,876 → 11,749 | 4,408 → 7,313 |

Cold cases on the new model: the first geometry projection took 175/102 µs
(FP32/BF16); varying the shared-memory budget by 256 B for each of 100
iterations cost 154/90 µs per projection. Holding geometry and changing
launch time by 1e-6 µs each time cost 299/152 µs per chain across 30
calls. With 5,000 distinct M=1..5000, K=4096, N=1024, a reused projection
cost 1.65/0.64 µs per shape. Those costs buy full split and residency
coverage; cache hits do not characterize a new device or a new shape.

#### Streaming pointer ABI on hardware (D6, 2026-12-27)

[The row request](../cpp/include/proofline/kernels/reduction_search.hpp)
distinguishes pointer width and calibrated price. The ordinary analytical
query models storage at the supplied price. A known streaming pointer ABI
determines alignment, instruction width, and cache residency independently.
The [host regression](../tests/scheduling/test_reduction_search.py) checks
both constructor paths and synthetic sub-byte traffic.

Real [Forge](../proofline/compiler/kernel_forge.py) run: RTX 3070 Ti Laptop,
PyTorch 2.11.0+cu128, Triton 3.6.0; compile the A10G model with 1 KiB of SM
shared memory and BF16 storage prices 0.5/1/2/4 B. For each price synthesize
a Triton reduction (softmax, 16 rows, 4096 columns, no launch wrapper),
load the generated Python module, and launch the same tensor from seed
20261227 via torch.randn on CUDA with BF16 dtype. Compare to the FP32
torch.softmax along the last axis cast to BF16. The reported one-pass MB
changed to 0.0655/0.1311/0.2621/0.5243. All four emitted a 256-element
iteration with one warp and an eight-element load bound. Each compiled image
reported 22 registers per thread, zero dynamic shared bytes and zero spills;
its actual launch was feasible under the modeled carveout, and all 65,536
output elements matched the reference bitwise. The carveout and price were
model inputs; the GPU itself ran with its normal configuration.

### Attention: allocation windows, exact populations and emitted shards (2026-12-27)

For each query/key tile `(r,c)`, the [native scheduler](../cpp/src/kernels/attention_search.cpp)
binds a resident Q tile, softmax scratch and barriers, followed by one
padded KV panel per stage. Absorbed latent MLA shares the K and V storage.
Each [window](../cpp/include/proofline/kernels/attention_search.hpp) exposes
fixed and per-stage user bytes, warp teams and their corresponding raw
register demands. Binary rows start at the warp dot and end at the first
covering tile (Q × heads within one KV group for decode). Columns must
also support the PV reduction atom. The [Triton starter](../proofline/compiler/forge/attention.py)
additionally uses the actual pointer width, padded D and an independent
fragment cap for both dots. See [Triton's fused attention](https://triton-lang.org/main/getting-started/tutorials/06-fused-attention.html)
and [FlashAttention-3](https://arxiv.org/abs/2407.08608) for the staging
and overlap mechanisms. The saturation-wave parameter is query policy;
it is kept separate from physical capacity.

Every integer split through the useful wave/panel limit is eligible.
For split s > 1, each reachable query block i with h_i logical output
rows and n_i key panels writes h_i × min(s,n_i) FP32 partial rows per
head. The workspace inverse consumes saturated blocks in increasing n_i
order. The remaining rows share a common linear bound on s. This also
governs the [compact shard-prefix layout](../tests/compiler/test_attention_forge.py):
shard j starts at the first query block able to reach key j × c. Its
prefix is an arithmetic series or a staircase because the binary tiles
are nested. Every partial includes one log-sum-exp value; see the upstream
[FlashAttention combine kernel](https://github.com/Dao-AILab/flash-attention/blob/main/hopper/flash_fwd_combine_kernel.h).
Shifted causal masks can produce rows of zero total weight. The merge
assigns these rows zero output, with one writer per logical result. In
unsplit causal pairing the first/last active blocks share one CTA, then
the second/penultimate, with at most one singleton.

Counting and pricing are separate. At fixed tile and warp count, deeper
staging cannot improve the current price or residency; count the entire
legal interval and price its first element. For an unsplit causal interior,
let p = c/gcd(r,c), g = CTA groups and S = SMs. Advancing by
p × S/gcd(S,gp) query blocks increases panel count by an integer and
decreases suffix waves by an integer. In one residue class the product
is a concave quadratic. The scalar-work vertex is shifted by less than
half a step, so two neighboring integers give both maxima. The clipped
tail is separate. The [wide implementation](../proofline/scheduling/causal_tiles.py)
walks thresholds instead of blocks for c > r to remove the aspect-ratio
factor. Both return exact floors, independent of price or top-k.

Evidence on Linux x86-64 WSL2, i9-12900H, GCC 13.3 -O3, Python 3.13.15:

- Against the integrated D7 static SDK, an independent forward scan
  (mt19937_64 seed 802233) evaluated 5,408,589 allocations. Its 934,970
  admissions agreed with all 2,000 derived domain counts, including
  non-square and latent cases and both the modeled and Triton fragment
  rules. Inputs: Q=1–139, K=1–2048, D and V=1–128, batches 1–3,
  group heads 1–10, SMs 1–50, 1 or 2-byte operands, 1–1,024 thread
  ceilings, 1–128 KiB per CTA, 1–144 KiB per SM, and 1 B–1 MiB split
  workspace. Scan each binary tile and team up to shape and useful
  fragment bounds; try every integer depth allowed by the shard length
  with the forward occupancy allocator, using per-panel padding c%5
  and c%3 for K and V. An initial isolated probe had linked a456365's
  fragment helper; that old ABI silently clipped the width axis at eight
  fragments for a 16×128 dot. Link the whole current SDK for this probe.
- With C++ mt19937_64 seed 8276, 49,511 representable out of 50,000
  populations matched a456365 field-for-field, including arbitrary
  nonbinary tiles. Python Random(8276): 6,000 explicit suffix maxima
  and 200 original 105-bit periodic maxima agreed with the wide solver.
  Python Random(2772): 7,142 workspace bounds from 250 queries (1–767 Q,
  17–4095 KV, widths 16/32/64, up to 8 Q heads, both masks) matched
  explicit row-shard sums. [Regression](../tests/scheduling/test_attention_search.py):
  17×17 with r=c=D=16 needs 1,224 B for split 2; 1,223 B admits only
  unsplit. This threshold holds for Q=2^105+1 and K=17 as well.
- Across all 41 presets, five problems and both policies, 410 native SDK
  and Python decisions agreed on launch counts, maximum stages, number of
  windows, winning tile, packing, split, warps, stages, shared bytes and
  displayed time. Against the a456365 wheel, all prior JSON fields of
  820/820 `attention_legacy` reports agreed with top_k=20 (BF16 and FP32;
  ten cases including mixed widths, MLA, paging, masks and 131,072 tokens).
- GPU: RTX 3070 Ti Laptop sm86, A10G environment, PyTorch 2.11.0+cu128,
  Triton 3.6.0. Seed 715012, non-contiguous Q/V and independently strided
  K. Fifteen launches including six manual edits agreed with FP32 PyTorch
  SDPA with lower-right masks. All nine solver-chosen configurations had
  zero spills. A manual FP32 edit (153×213, D=96 padded to 128, r=32,
  c=16, 4 warps, 7 shards) reported 40 spills; estimated pressure is not
  a compiled register certificate. With the [seven-shard CLI example](../docs/forge.md#replay-a-packed-attention-launch),
  a 64-register environment or explicit cap produced 64/40 registers,
  7,168/0 dynamic shared bytes and zero spills. Direct launches and two
  CUDA Graph replays on changed Q inputs matched bit-for-bit.

Host search time including window serialization, previous wheel → integrated
D7. Alternate five fresh interpreter pairs pinned to CPU 8; two warm-ups
then 25 uncached calls per case (vary `target_name`, median of process CPU
medians). H100 BF16, causal, batch 1, top_k 3 unless stated. The added
host time buys complete allocation counts and replayable per-tile windows;
model latency is distinct from GPU timing.

| Q/KV heads, Q/KV tokens, D | Feasible allocations | Host ms | Selected model µs |
|---|---:|---:|---:|
| 32/32, 1/4096, 128 | 144 → 3,103 | 0.407 → 0.567 | 20.037 → 20.037 |
| Same shape on A100 | 198 → 1,881 | 0.518 → 0.603 | 32.921 → 32.921 |
| 64/4, 1/8192, 128 | 420 → 13,132 | 0.589 → 0.723 | 6.033 → 6.033 |
| 1/1, 1/32768, 128 | 144 → 52,828 | 0.403 → 1.082 | 6.009 → 6.009 |
| 128/1, 1/4096, latent 512 + 64 | 264 → 12,323 | 0.524 → 0.858 | 3.378 → 3.158 (split 8 → 9) |
| 8/8, 131072/131072, 128 | 48 → 953 | 0.619 → 0.915 | 57,701.604 → 36,744.240 |
| 1/1, square 2^105, 64 | 54 → 2,402 | 13.900 → 4.633 | synthetic wide geometry |

### Expert pointer ABI and GPU replay (2026-12-27, D8)

On an RTX 3070 Ti Laptop GPU (SM86), Triton 3.6.0, PyTorch 2.11.0+cu128,
the [Forge MoE test](../tests/compiler/test_moe_forge.py) uses the A10G
SM86 profile with BF16 or FP16 traffic price changed to one byte. Before
separating the ABI, 16×16×32 reported 1,024 B but compiled at 2,048 B.
D8 selects 16×16×16; both the model and Triton metadata give 1,024 B.
A direct-pointer implementation needs the full K fragment estimate and
the exchange bound; only the analytical backend batches different K
values in one register test. Explicit analytical axes keep their ABI.

With counts [31,0,9,3,23], two persistent CTAs, independent K,N pairs
(97,302) and (151,97), the test's small-integer inputs gave exact agreement
with routed FP32 references after rounding to the destination type.
Triton n_regs for the masked tail specialization was 110 without a cap
and 64 with maxnreg=64 for both precisions (estimate 60). The aligned
(256,512) specialization used 56 and 48 respectively. Treat model register
counts as estimates; the launch directive controls compiled allocation.

## Scalar CUDA search and execution (2026-12-27, D10–D15)

The [Forge FMA kernel](../proofline/compiler/forge/cuda.py) and the static
fused source emitter use different mappings. At D9, Forge chose an MMA
schedule and computed the scalar strip's actual shared footprint only
after selection. A 2 KiB SM90 profile and an FP32 price of one byte
per element had 16 model successes but the kernel required 4096 bytes.
At the usual four-byte price the model admitted zero launches because
its barrier consumed 64 bytes. A dense scalar 16×16×16 strip actually
fits exactly and can use three warps. The emitted layout now owns its
operand width, scalar instruction seed, whole-warp output mapping,
FP32 accumulation and synchronous stage policy. There are 9,033 parameter
assignments for 128×128×1024 under all three prices of 1, 4 and 8 bytes.
Counts describe the parameterization, not unique machine code.

The [cost model](../cpp/src/kernels/gemm_search.cpp) additionally charges
inactive accumulator slots and a chain of cooperative loads, using the
target's L2 and DRAM latency and per-grid reuse. A CTA can hide another
CTA's latency; two consecutive strips of its own require a join between
loads. The number of sequential strips is `ceil(ceil(K/BK)/stages)`.
For background see the [NVIDIA shared-memory example](https://docs.nvidia.com/cuda/cuda-c-best-practices-guide/index.html#shared-memory-in-matrix-multiplication-c-ab),
the [barrier discussion](https://docs.nvidia.com/cuda/archive/12.8.0/cuda-c-programming-guide/index.html#synchronization-instruction)
and [tritonBLAS](https://arxiv.org/abs/2512.04226) on architecture-dependent
blocking. These inform the representation; hardware elapsed times are
separate from the surrogate.

At fixed residency all ranking components except time are constant.
Increasing strip depth makes the memory service time nonincreasing until
the next residency boundary. Invert shared capacity to jump to each
endpoint, retain the first equal-time witness, and split at truth-signature
crossings for certificates. For recommendations, first price an optimistic
bound with initial residency, peak bandwidth and final strip count. Only
actual assignments can win. The [full-sort oracle](../cpp/tests/kernels/gemm_search.cpp)
and [forward allocation test](../tests/scheduling/test_gemm_derived.py)
exercise different kinds of ties: 13×23×67 on a 2 KiB, 96-thread,
4096-register/CTA SM90 target ties at 1 µs and 75% occupancy; wave fill
separates the 2×32 and 4×16 answers in the default recommendation.

**Prepared planner timing.** CPython 3.13, Linux/WSL, i9-12900H, GCC 13
Release. BF16, batch one, cap 255, top six, `backend="cuda"`, data parallel.
Nine calls per row via the native planner, discard the first two, median
perf_counter_ns elapsed including binding. D12 priced all non-saturated
depths, D13 used exact occupancy plateaus, D14 added the optimistic bound.
Every returned row, including exact prices, agreed across these versions.

| Target, M×N×K | Covered | D14 actual prices + bounds | D12 → D13 → D14 ms |
|---|---:|---:|---:|
| H100 256×4096×4096 | 2,365,542 | 14,245 + 13,502 | 251.740 → 12.734 → 3.683 |
| H100 256×64×1024 | 1,109,608 | 8,899 + 6,298 | 30.253 → 7.085 → 1.911 |
| A10G 16×16×65536 | 405,428 | 6,561 + 444 | 34.105 → 1.116 → 0.762 |
| H100 1×256×4096 | 69,511 | 3,820 + 182 | 3.825 → 0.535 → 0.437 |
| H100 4096³ | 2,512,503 | 15,480 + 17,136 | 275.325 → 14.015 → 4.473 |
| A10G 512³ | 792,765 | 9,223 + 10,967 | 34.500 → 8.804 → 2.557 |

Also repeated the 400-case full-sort and certificate comparison above
after the locality change and compared 240 additional scalar queries
(seed 197087, M≤87, N≤99, K≤320, FP32/BF16/FP16, 1–8 KiB per CTA,
32–512 threads including 96 and 160). The latter touched 1,316,206
materialized records, 51 empty domains and 120,806 separately priced
points. All recommendation signatures, score ties and certificate optima
agreed. [GPU measurements](forge-strip.md) isolate emitter changes while
holding geometry constant, including the initially slower large product.

## Correlated cuts and replay, D18–D24 (2026-12-27)

From 7fa234c through c3399bc, four distinct scopes became observable.
The [row model and the real two-grid ABI](reduction.md) have different
partial layouts. The [fused source implementation](derived-replay.md#wide-rows-and-bounded-partials)
keeps one owner and chooses between residency and repeated scans.
The [MoE register inverse](moe-launch-windows.md) bounds K per team
before adding pipeline multiplicity. A [query allowance](../cpp/include/proofline/kernels/workspace.hpp)
intersects usable device capacity. A zero-byte offer is meaningful even
when the physical capacity is unspecified. The resulting limit is part
of the solver key, not the environment's revision.

The operator question is separate from an end-to-end live memory peak.
Use the actual partial record width and active shape, not the rounded
KB/MB values. A scheduler uses this limit during generation; a fully
supplied trial uses it during inspection. Fixed grids retain their
explicit admission logs. The recommendation, inspected slice and predicate
partition all see the same effective allowance. See [GEMM replay](../tests/scheduling/test_gemm_workspace.py),
[causal masks](../tests/scheduling/test_attention_search.py) and
[experiment budget propagation](schedule.md).

Attention inverts a piecewise-linear sum of saturated prefixes. D23
also covers archived axes and externally supplied populations. With
17 queries, 17 keys and 16 × 16 tiles, only one of 17 rows requires a
second shard. Forward replay on 2,000 configurations with open, physical,
query and zero ceilings checked 4,465,693 launches and agreed on 678,424
admissions. A separate very-wide projection uses prefix offsets instead
of decrementing a binary64 logical extent by one tile at a time; the
latter can stop changing at large exponents.

### Keeping a captured type distinct from a device alias

371343a addresses a detached-worker discrepancy. A user can designate
`lab32` as the FP32 alias and remove or reuse `float32`. That string is
also PyTorch's printed name for the concrete tensor it captured. Passing
the display name back to the device selected the 989.4 TFLOP/s fallback
instead of the 67 TFLOP/s FP32 channel. Keep the concrete trace type and
width for graph rewriting and the bound format key for the rate. For
`relu(X @ W)` with 2,048-square operands, the projected service floor on
H100 is `(2 × 2048³ + 2048²) / 67e12 = 256.47856 µs`. The [native engine,
compiled DAG and module optimizer](../tests/journeys/test_physical_environment.py)
agree for both a removed and reassigned spelling.

eb4a23e and 3083676 bind the [same image across AutoLoop workers](../tests/commands/test_autoloop_constraints.py).
A GPU dataclass snapshot covers the device profile, but only the saved IR
also carries the resolved architecture, ISA and format table. Restore that
image first, then parse the experiment's requested precision. The checkpoint
keeps the original profile fields for old readers. A [session replay](../tests/experiments/test_autoloop_session_constraints.py)
with 2 KiB and FP32 on the producer and 1 KiB and FP16 on the worker
distinguishes actual persistence from resolving a name again. An explicit
retarget prices both sides from a fresh baseline without applying the
first device's residual calibration.
