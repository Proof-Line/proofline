# Non-GEMM scheduling

The scheduler combines a workload, a [physical environment](hardware.md)
and an [editable policy](../proofline/config/data/nongemm.json).
An axis set to `"derive"` is generated from that combination. An explicit
list restricts just that axis; its order breaks exact ties. A full set
of explicit axes replays a user-defined grid. The [decoder](../proofline/scheduling/nongemm_policy.py)
validates each policy in its configuration snapshot. A saved environment
freezes hardware facts independently of the search policy.

```sh
proofline constraints --gpu h100 -o build/target.json
proofline schedule moe --constraints build/target.json --experts 4 --tokens 33 \
  --top-k-experts 1 --routing-counts 17,0,16,0 --hidden 256 --ffn 512 --json
proofline schedule moe --constraints build/target.json --experts 4 --tokens 33 \
  --top-k-experts 1 --routing-counts 17,0,16,0 --hidden 256 --ffn 512 --policy moe_legacy --json
```

Compare `constraint_revision`, `domain`, `n_feasible` and `best_schedule`.
The two runs use the same device. The first admits 8,436 launches across
three strategies. Its winning 16×16×16 product uses one warp and one
pipeline stage. Its two BF16 panels use 1 KiB.
The second searches the archived 432 choices (414 feasible), where the
first winning tile is 16×64×32 with four warps and two stages, using
10 KiB. Both are launch-bound in this model. Hardware timing remains a
separate question. Use `attention_legacy` or `reduction_legacy` for the
other two archived domains.

The analytical and emitted representations can have different physical
demands. To ask about the direct pointer and ownership rules of the
[Forge templates](forge.md), use the same target with:

```sh
proofline schedule attention --constraints build/target.json --backend triton --head-dim 96
proofline schedule moe --constraints build/target.json --backend triton \
  --experts 4 --tokens 33 --top-k-experts 1 --routing-counts 17,0,16,0 --hidden 256 --ffn 512
proofline schedule reduction --constraints build/target.json --lowering triton \
  --op rmsnorm --rows 4 --hidden 16384 --dtype bf16
```

The matching Python and MCP fields are `backend` for attention and experts
and `lowering` for rows. The [cross-interface replay](../tests/scheduling/test_schedule_defaults.py)
binds a one-byte BF16 traffic price and compares the complete reports.

In the expert example, `--top-k 1` returns one recommendation. These
are the underlying domains, including every compatible pipeline depth
and scheduling strategy:

| Family | Register cap/thread | `team_windows` | `stage_windows` | Feasible |
|---|---:|---:|---:|---:|
| Model | 255 | 58 | 301 | 8,436 |
| Triton | 255 | 56 | 232 | 7,926 |
| Triton | 63 | 13 | 25 | 1,704 |
| Triton | 44 | 0 | 0 | 0 |

At 63, the one-warp 16 × 16 × 16 tile needs 60 live words per thread,
which the allocator rounds to 64. Two warps need 52 each, rounded to 56.
At 44, the reserve alone uses the grant. Read `domain.empty_reason` for
that case.

## Reading the physical domain

`domain.derived` identifies generated axes. The axis arrays describe
envelopes or unions: treating them as a Cartesian product overcounts
admissible launches. `shared_bytes_per_cta` bounds user scratch after
the hardware reservation, allocation quantum and per-block limit.
`max_warps_per_cta` bounds whole warp teams. The actual register limit
depends on team size and register-file partitions. Unknown occupancy on a
target leaves its known thread and storage ceilings in force.

- **Attention.** Query rows grow from a 16-row warp dot, covering grouped
  queries in decode. Key columns serve both the score product's output
  dimension and the value product's reduction dimension. Their grain follows
  the instruction and operand width. The planner accounts for the live
  query, score tile, padded key/value panels and barriers. Each split owns
  work: the count is limited by the available key tiles and the configured
  wave budget relative to active query blocks and packed groups. Asynchronous
  pipeline depth is bounded by the longest shard and available staging space.
  Each entry in `domain.windows` identifies one admitted `Br` × `Bc` pair.
  Read `warps` and `registers` in parallel: the latter is the estimated raw
  demand per thread of that team. At depth d the CTA needs
  `fixed_shared_bytes + d × stage_bytes` before allocator rounding.
  `launches` counts the complete legal intervals, including depths that tie
  in the price model. For split count s > 1, each query block of height h
  reaching n KV panels contributes `h × min(n,s)` partial rows per head.
  Each row stores the value vector and one log-sum-exp in FP32. Their sum
  must fit `workspace_limit_bytes` when a ceiling is known. See the
  [seven-shard Forge example](forge.md#replay-a-packed-attention-launch).
- **Grouped experts.** The largest active expert bounds M. The up and
  down projections share a tile, so N covers the larger output width and
  K the longer reduction. Doubling stops at the first covering tile or a
  tighter resource limit. For activation and weight widths `a` and `w`
  bytes, a stage needs `K × (M × a + N × w)` bytes. Each warp owns at least
  one 16×8 accumulator fragment. The register estimate adds the policy
  reserve to the per-thread accumulator. The Triton implementation also
  keeps a K-dependent fragment live. For a team of T threads with R raw
  words per thread after the reserve and accumulator, the K bound for that
  fragment is `floor(4 × T × R / (M × a + N × w))`. The
  [product allocator](../cpp/src/kernels/product_space.cpp) intersects
  this with the storage and useful-work bounds. `team_windows` counts
  admitted (M, N, warps) triples; `stage_windows` also fixes K. For
  asynchronous copies, every
  depth from one through the smaller of the storage and useful panel counts
  is considered; synchronous loads use one stage.
- **Row reductions.** The planner derives power-of-two warp teams from
  available threads, useful vector work and inter-warp statistics. One warp
  uses shuffles. Larger teams budget two FP32 values per warp for the
  analytical model or reuse a single slot for sequential Triton reductions. When
  rows underfill the processors, each team and vector width can split
  a row up to `ceil(processors × resident_blocks / rows)` ways. Each
  proposed cut respects the load's alignment and any paired rotation.
  For instance, five 13-element scalar shards cover 64 elements, while
  rounding all cuts to an eight-element vector would leave the last CTA
  empty. The solver jumps over such duplicate partitions. For `R` rows
  and `W` FP32 values per partial, a workspace allowance of `B` bytes
  also bounds the split count by `floor(B / (4 × R × W))`. The minimum
  width for splitting (`split_min_width`) defaults to 1.

For grouped experts, `domain.admitted_tiles` counts shapes with a legal
launch. `domain.priced_tiles` counts the shapes that need full timing
evaluation for the requested shortlist. In the wave-slot cost model, doubling
K can only increase padded work. Doubling M or N can at best halve the
number of waves at twice the work per slot. The scheduler counts all feasible
launches and skips a price only when earlier admitted shapes already win
that signature or fill the shortlist for its strategy. This reasoning
relies on the current model: descriptor overhead, tile-dependent throughput
or a different objective can change the ordering. The
[allocation and pricing test](../tests/scheduling/test_moe_search.py)
compares the compressed search with explicit enumeration.

### Dense grouped products in Forge

Pass `routing_counts` to `synthesize_kernel_scaffold("moe", ...)` to
schedule the actual routed histogram, including idle experts. Its Triton
starter launches one grouped matrix product at a time. The plan estimates
the full pair of projections. Supply the tile metadata for the chosen
`BLOCK_M` as shown in the [routed GPU example](../tests/compiler/test_moe_forge.py).

The Triton backend uses the dense pointer width `b = domain.operand_bytes`;
`traffic_operand_bytes` remains the profile's traffic price. The output
exchange can reuse storage after the reduction, so a d-stage product
requires `max(d × (M+N) × K, M × N) × b` bytes. Its register estimate
adds the full K operand fragments to the accumulator and policy reserve.
The compiler determines actual register use; an explicit register limit
also reaches the emitted kernel through `maxnreg`. For example, a 64×64×16
BF16 tile with one stage needs 4 KiB for input panels and 8 KiB for
output exchange. A 6 KiB target therefore rules out that launch even
when the configured traffic cost is one byte per element.

## Separate a capacity change from a rate change

Fix BF16 RMSNorm on four rows of 16,384 elements. The first
[overlay](../examples/physical_rows/low-bandwidth.toml) changes just
off-chip bandwidth. The [second](../examples/physical_rows/one-warp.toml)
changes just the thread limit of a block. All three profiles model the
same operation; the programmer can ask about different implementations.

```python
from proofline import compile_constraints, solve_fused_reduction_schedule

for profile in ("stock", "low-bandwidth", "one-warp"):
    overlay = None if profile == "stock" else f"examples/physical_rows/{profile}.toml"
    target = compile_constraints("h100", config=overlay)
    for lowering in ("any", "triton", "streaming"):
        report = solve_fused_reduction_schedule(
            device=target, op_kind="rmsnorm", num_rows=4, hidden_dim=16384,
            dtype="bf16", lowering=lowering, top_k=1,
        )
        winner = report["best_schedule"]
        print(profile, lowering, report["n_feasible"], winner["regime"], winner["split_row"])
```

| H100 profile | Analytical (`any`) | Executable (`triton`) | One owner (`streaming`) | Archived analytical | Preferred Triton split |
|---|---:|---:|---:|---:|---:|
| Stock | 1,716 | 1,688 | 24 | 104 | 1 |
| Bandwidth 1 TB/s | 1,716 | 1,688 | 24 | 104 | 10 |
| 32 threads per CTA | 631 | 627 | 4 | 0 | 1 |

The counts are feasible schedules, independent of `top_k`. The rate change
keeps every cut admissible but increases the modeled cost of leaving most
SMs idle. In the executable family the best single-owner time moves from
1.956 to 6.554 µs. Ten shards can overlap more requests and the two-grid
estimate reaches its 2.000 µs launch floor. These are estimates for the
specified machine, before host wrapper costs. The thread limit instead
removes the 64-, 128-, 256-, 512- and 1,024-thread teams from generation.

The `reduction_legacy` archive starts at 64 threads, uses a 2,048-element split threshold
and reserves an eight-byte exchange slot even on a single wavefront
(`scratch_floor_bytes`). The derived policy can use a single warp on
either target. Its 240 distinct split counts are a union over launches;
only the compatible combinations contribute to `n_feasible`.

The [Forge reduction launcher](forge.md#execute-a-split-row) uses `triton`.
Its winner provides a team, aligned shard width and the power-of-two
`iteration_elements` tile for `tl.arange`. `streaming` restricts the
same executable family to one owner per row. The pointer type fixes
`problem.operand_bytes` for alignment and register-sized vector loads.
The configured `problem.traffic_operand_bytes` independently prices the
traffic. For example, a one-byte storage study of BF16 still emits at
most eight BF16 elements per 16-byte load. The general analytical query
uses the configured width throughout and also compares register- and
shared-resident rows. Its partial record reserves four FP32 values;
the executable ABI stores only the fields used by the operation. For
RMSNorm ten shards consume `4 × 10 × 4 = 160` bytes in Triton, versus
640 bytes in the analytical model. At 159 bytes, the executable family
can consider at most nine shards. An explicitly requested ten-way study
records `workspace_cap_exceeded`. See the [capacity and cut tests](../tests/compiler/test_reduction_forge.py).

## Give a launch a workspace budget

Keep the 1 TB/s target, the same four BF16 rows and the same Triton
implementation. Vary only the [query](constraint-ir.md#keep-the-machine-change-the-query).
The solver intersects usable device memory and the caller's byte limit
**before** generating cuts. One FP32 sum per row costs 16 bytes across
the four rows for each shard.

| `max_workspace_bytes` | Admitted launches | Selected shards | Allocated bytes | Modeled µs |
|---:|---:|---:|---:|---:|
| Omitted | 1,688 | 10 | 160 | 2.000 |
| 160 | 215 | 10 | 160 | 2.000 |
| 159 | 197 | 7 | 112 | 2.000 |
| 64 | 94 | 4 | 64 | 2.706 |
| 63 | 71 | 3 | 48 | 3.607 |
| 0 | 24 | 1 | 0 | 6.554 |

The largest legal split and the preferred split answer different questions.
At 159 bytes, seven shards already reach the two-launch floor. At 64 bytes,
the best four-way plan would be lost by filtering the unrestricted winner
and falling back to one owner. The [experiment API](experiments.md#budget-a-physical-schedule)
uses the same bounded domain even when the displayed pool has one entry.

For causal attention the storage function is a staircase rather than a
constant price per shard. With 17 queries, 17 keys, tiles 16 × 16, one
head and value width 16, the first 16 rows see just the first KV panel.
Only the last row reaches both panels. A two-way split needs
`(16 + 2) × (16 + 1) × 4 = 1,224` bytes. The [causal sweep](../cpp/src/kernels/attention_search.cpp)
subtracts saturated prefixes from the allowance before solving for the
remaining shards. A 1,223-byte request therefore admits only the direct
writer on that tile.

## Add a row operation and restrict its launch domain

Save as `study.toml`:

```toml
[catalogs.nongemm.small_grid]
extends = "reduction"
threads = [128]
splits = [1]

[catalogs.nongemm.customnorm]
extends = "rmsnorm"
alu_per_element = 13
```

```bash
proofline --config study.toml schedule reduction --op customnorm --rows 4 --hidden 16384 --policy small_grid --gpu h100 --json
```

The report shows a 128-thread launch and 0.00085 GFLOP of ALU work (4 × 16,384 × 13). The same parameters are available as `op_kind="customnorm", policy="small_grid"` on `solve_fused_reduction_schedule` inside `with use_config("study.toml"):`. Omitting `--policy` selects the family row; overlay `[catalogs.nongemm.reduction]` to change it for all calls in scope.

The `row` family describes five dataflows: RMS normalization, centered
normalization, paired residual vectors, two-pass exponentials or online
scalar loss. Choose an existing contract via inheritance, then set the
ALU price, number of shared parameter vectors and full-size vectors saved
versus an unfused implementation. This describes the cost model of a
custom operation. Generating new numerical semantics requires an emitter.
The `attention` and `moe` rows also specify register reserves and cache assumptions.

## Native boundary

Each scheduler binds an immutable hardware and policy projection, then
returns a ranked shortlist and rejection evidence. Python resolves catalog
entries and renders names, units and explanations. The solver owns the
complete enumeration, admission, pricing and tie-breaking rules.

- [Attention](../cpp/include/proofline/kernels/attention_search.hpp) prepares
  packing and split geometries and compares standard and paired causal order
  under the same wave model. The counting kernel inverts causal key
  thresholds to count shards rather than enumerating the Q×K mask.
  [Periodic integer algebra](../proofline/scheduling/causal_tiles.py) projects
  very long sequences or products wider than 64 bits. Both paths use the
  same native ranking. Overlap uses backend capability and policy's exposed
  fraction; [FlashAttention-3](https://arxiv.org/abs/2407.08608) illustrates
  why scalar and tensor pipe overlap can differ.
- [Grouped expert planning](../cpp/include/proofline/kernels/moe_search.hpp)
  takes a routing histogram. It computes wave-slot work for each distinct
  expert count, retaining every visit in stage sums. Load balancing is distinct
  from the descriptor cost of a physical [grouped GEMM](https://triton-lang.org/main/getting-started/tutorials/08-grouped-gemm.html).
  Very large workloads instantiate the same geometry with host integers.
- [Row reductions](../cpp/include/proofline/kernels/reduction_search.hpp)
  price a local stage and optional merge, taking independent per-resource
  floors for long, tail and empty shards. The same occupancy model governs
  admission and persistent capacity. Scalar vector width gives the minimum
  shared-path register count. The [Triton softmax tutorial](https://triton-lang.org/main/getting-started/tutorials/02-fused-softmax.html)
  shows the benefit of keeping a row resident; larger rows can require
  [online normalization](https://arxiv.org/abs/1805.02867) or a merge.

## Using the installed C++ SDK

```cpp
#include <proofline/kernels/kernel_catalog.hpp>
#include <proofline/kernels/attention_catalog.hpp>
#include <proofline/kernels/moe_catalog.hpp>
#include <proofline/kernels/reduction_catalog.hpp>

int main() {
    const auto target = proofline::resources::builtin_constraints("h100");
    auto problem = proofline::kernels::builtin_attention_defaults();
    problem.q_len = problem.kv_len = 257;
    const auto attention = proofline::kernels::builtin_attention(target, problem);
    const auto norm = proofline::kernels::schedule_reduction(target, 4, 16384, "rmsnorm");
    const auto experts = proofline::kernels::search_moe(
        target, {.hidden = 4096, .ffn = 14336, .gated = true, .routed = {27, 21, 12, 4}}
    );
    return attention.plan.feasible && norm.feasible && experts.feasible ? 0 : 1;
}
```

The MoE histogram is ordered by expert; supply actual routed counts, including
idle experts, or a scenario generated by the workload model. For repeated
queries, `builtin_moe` and `builtin_reduction` also return mutable request
projections for exploration. The corresponding typed solvers accept the
customized inputs directly. For attention, inspect the winning population via
`attention.shapes.at(attention.plan.choices.at(0).allocation.population)`
after checking the choice list.

For historical axes use `proofline::kernels::AxisPolicy::Legacy` as the
last argument of `builtin_attention(target, problem, policy)`,
`builtin_moe(target, dtype, weight_dtype, policy)` or
`builtin_reduction(target, operation, dtype, policy)`. For example,
`search_moe(builtin_moe(target, "bf16", "", policy), histogram, 3)`
retains the configured target's actual limits. An empty axis in a native
request corresponds to `"derive"` in the user-facing policy.

## Native application measurements (2026-12-22)

Linux x86-64, CPython 3.13.5, GCC 14 development build (-O1). For attention
compare the scheduling and task-pricing adapters at revision 6b2409a and the
native application against the same hardware services in one interpreter.
Change `target_name` each invocation to bypass the finished-plan cache,
use the H100 profile, BF16, D=128, causal mode, alternate execution order,
warm two pairs then take the median of 30 per-call process CPU samples.
Whole reports were equal in each pair. The ratio is a median of paired
ratios. Times measure host planning only.

| Batch, query/KV heads, query/KV tokens | Old ms | Native ms | Paired ratio |
|---|---:|---:|---:|
| 1, 64/4, 1/8192 | 12.638 | 1.962 | 6.29× |
| 4, 8/2, 4096/4096 | 2.287 | 1.258 | 1.67× |
| 1, 8/8, 131072/131072 | 2.504 | 1.824 | 1.36× |

Independent cross-language probes compared 120 native/Python attention
decisions and 350 reduction decisions (35 targets × five operations ×
BF16/FP32). Native regressions for [attention](../cpp/tests/kernels/attention_catalog.cpp),
[reduction](../cpp/tests/kernels/reduction_catalog.cpp) and
[MoE](../cpp/tests/kernels/moe_catalog.cpp) exercise the installed catalog contracts.

## Earlier comparison (2026-12-22)

CPU cost of planning, not GPU execution. Linux x86-64 QEMU virtual CPU, CPython 3.13.5, GCC 14 Release. Compared checkout `29fd769` to this migration on the same host. For each workload, warm once, then call the public Python API 25 times with distinct `target_name` strings (`test0` … `test24`) to miss the final plan cache. Median `time.process_time_ns()` delta, in milliseconds. Use `device="h100"`, BF16 and other defaults.

| Workload | 29fd769 | Native mechanisms + Python policies |
|---|---:|---:|
| Grouped MoE: 256 experts, 4,096 tokens, top-8, hidden 7,168, FFN 2,048 | 256.101 | 5.895 |
| Attention: batch 1, Q heads 32, KV heads 4, Q length 1, KV length 32,768, head dim 128 | 88.110 | 4.547 |
| Softmax: 4 rows, hidden 16,384 | 5.409 | 3.042 |

A separate differential run compared all fields of 192 reports as sorted-key JSON on H100, RTX 5090 measured, A100 and V100. For each device use `top_k=512` and the following matrix; reports matched byte-for-byte.

- Attention: batch 1, 32 Q / 4 KV heads, dimension 128, page size 24, both causal modes; (Q,K) = (1,4500), (4,127), (16,7), (23,34), (576,4096), (4096,256), (4097,4097), (2^105,2^105).
- Reduction: the five stock row operations on (rows,width) = (1,8192), (24,31690), (512,128), (100,65536).
- MoE: 1/8/64 experts × 3/211/4000/2^62 tokens, top-1, hidden 2176, FFN 2048.

The [invariant tests](../tests/scheduling/test_nongemm.py) check threshold inversion against explicit task construction, wide products, policy selection and cache isolation.
