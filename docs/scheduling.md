# Deriving and querying physical schedules

The [schedule catalog](../proofline/config/data/schedules.json) supplies
implementation rules and prices. Its default axes say `"derive"`. The
lowering uses the operation, [Constraint IR](constraint-ir.md) and these
rules to construct the legal schedules. [Attention, grouped experts and
row reductions](non-gemm.md) use the same physical allocator with their
own dataflows.

The schedule command studies the kernel family named by the query. A
framework GEMM call remains a library call. The [machine planner](machine-plan.md#what-the-matrix-price-covers)
can use a physical cost estimate for that call while its provider retains
algorithm selection. An explicitly generated [Forge kernel](forge.md) or
a fused source region has a separate launch contract.

Explicit dimensions and saved calls converge on one [operator
projection](../proofline/host/operators.py) and a pinned device image. For
example, `solve_gemm_schedule(m=256, n=64, k=128, device=target)` supplies the
same geometry as the saved projection below. A shape-only query needs no
model; a linked query also carries the original site and workload identity.
Keep the same dtype, backend, epilogue and policy when comparing winners.

## Schedule a saved call

Compile the program and target once. The worker only needs these two JSON
files. For example, from the repository root:

```sh
proofline source compile examples/physical/model.py -o model.json
proofline constraints --gpu h100 -o target.json
proofline schedule gemm --ir model.json --entry Projection --region 0 \
  --input x=B,128:bf16 --input weight=128,64:bf16 --batch-size 256 \
  --constraints target.json --inspect 32 32 32 4 --top-k 1 --json
```

The first invocation is a single 256 × 64 × 128 product. `--batch-size`
binds the semantic symbol B; a kernel's own `--batch` asserts its number of
independent products. Explicit dimensions must agree with the linked
operation. Omitted dimensions come from the program, including a linear
layer's bias. Use a new binding to specialize another shape. A loop's
visit count affects [aggregate launch pricing](forge.md#forge-from-saved-images),
not the per-call kernel shape.

Unlike `schedule` and `forge scaffold`, exploratory `forge microkernel` and
`forge audit-kernel` accept explicit geometry as a **what-if** assumption.
The original `region.dimensions` stays unchanged. See `geometry_overrides`
and the effective plan's `workload` (under `target_squeeze_plan` for audits).
The workload revision covers that geometry, mask, phase, precision and family;
a hypothetical plan does not identify an execution of the original shape.
`--top-k` (`top_k` in Python and MCP) limits each target's returned candidates,
not the search itself. The default is 5 on a single target and 3 per target
in comparisons. Explicit limits from 1 to 32 apply in both modes.

For Python, use the same images and named inputs:

```python
from pathlib import Path
from proofline import Engine, SemanticInput, load_constraints

model = SemanticInput(Path("model.json"), entry="Projection",
                      inputs=["x=B,128:bf16", "weight=128,64:bf16"])
engine = Engine(load_constraints("target.json"))
plan = engine.schedule(model, family="gemm", region=0, batch_size=256, top_k=1)
assert plan["region"]["dimensions"] == {"m": 256, "n": 64, "k": 128, "batch": 1}
```

`proofline_schedule` accepts an inline `ir` object (full document or bare
program), `constraints`, `entry`, `inputs`, `members`, `bindings`, `region`,
`batch_size`, `prompt_len` and `context_len`. Select a region by the global
site ID, a full invocation name, or an unambiguous operation or receiver.
An ambiguous query lists choices. Decoder aliases include `decoder.query`,
`decoder.attention`, `decoder.norm`, `decoder.moe` and `decoder.logits`.
Batch B, new tokens T and context length S are independent: for example,
`--prompt-len 3 --context-len 97` binds three queries over 97 keys.

Pass `--training` (`training=True` in Python/MCP) to select the training
invocation, e.g. all token logits instead of the last token. The result
keeps the original semantic revision while changing its workload revision.

### Shared matrices and packed weights

A product `[B,T,K] @ [K,N]` with flattenable input rows has one shared
right operand and geometry `M=B*T, batch=1`. A transposed token grid can
instead retain its strided batch. The generated launcher flattens only a
contiguous left input with a common matrix and a shared column bias, if any.
Independent right-hand batches keep their batch axis.

For a W4A16 matrix with 0.75 stored bytes per weight, a right-weight product
uses `operand_widths=[2, 0.75, 2]` in left, right, output order. The
corresponding compulsory bytes are `2*M*K + 0.75*K*N + 2*M*N`. The search,
inspection and Z3 certificate use that same storage contract. A two-stage
split still allocates FP32 partials. Reversing the operand roles or using
two activations changes this signature even if all dimensions are equal.
An attention or row-normalization call uses dense activation precision;
`workload_dtype` records the originating format. A model schedule for
packed weights is separate from direct pointer support in a starter.

A shape-only GEMM interprets a combined weight/activation dtype as a
right-hand weight by default. Supply `operand_widths` explicitly in Python
for a different layout. A linked product derives the widths from actual
tensor roles. A custom format can set `activation_bytes` independently of
`storage_bytes` even for unpacked tensors. Expert schedules likewise distinguish activation and weight
formats. A grouped Triton starter requiring one pointer type reports a
mixed-width request as unplaced; its analytical schedule remains available.

### Which causal triangle?

[PyTorch SDPA](https://docs.pytorch.org/docs/stable/generated/torch.nn.functional.scaled_dot_product_attention.html)
uses a top-left triangle for `is_causal=True`: row i sees keys through i.
A [cached decode](https://github.com/Dao-AILab/flash-attention#21-change-behavior-of-causal-flag)
uses bottom-right alignment: row i sees keys through S − T + i. At T=3
and S=97 these give **6** and **288** logical pairs per head, respectively.
The saved site selects the convention. Direct problems retain bottom-right
by default; use `--causal-alignment top_left` or `causal_alignment="top_left"`
to select PyTorch behavior. The same choice reaches Forge and its generated
launcher.

For top-left T ≤ S, only the first T keys are reachable. Search and
emission use a triangular T × T grid while reporting the original S.
When T > S, the lower rows see every key; the implementation issues
rectangular tiles and applies the top-left predicate inside them. Useful
work counts logical pairs. Issued work and split-KV workspace charge the
actual tile grid, including padding.

## What can this block do?

```sh
proofline schedule gemm --m 256 --n 64 --k 1024 --gpu h100 --dtype fp32 \
  --inspect 32 32 32 4 --top-k 1
proofline --config examples/physical/target.toml schedule gemm \
  --m 256 --n 64 --k 1024 --gpu lab_h100 --dtype fp32 --inspect 32 32 32 4 --top-k 1
```

The four numbers bind `BM BN BK warps` for a **slice** of the domain.
The ranking still spans the whole query. In the first command this
panel uses `(32+32) × 32 × 4 + 64 = 8,256` bytes per stage: two dense
FP32 inputs and the policy's TMA metadata. The 227 KiB block budget
admits 28 stages. The second command changes that budget to 16 KiB,
admitting one. The same slice with `--backend triton` charges the dense
pointer ABI and a reusable output exchange instead of TMA metadata; it
admits two stages under 16 KiB. Try `--inspect-split-k 3`: three disjoint
shards of 32 K steps have at most 11 steps each, and their FP32 partials
occupy `3 × 256 × 64 × 4` bytes. The two ceilings have different causes.

In Python, `solve_gemm_schedule(..., inspect=(32,32,32,4), inspect_split_k=3)`
returns the same data in `result["domain"]["slice"]`. Omit the probe to
inspect the winner, or a diagnostic point in an empty domain. The fields
include raw register demand, the physical and effective register ceilings,
the storage and useful-stage bounds, and the exact list of admitted stages.
`inspect_mode` can also ask about Stream-K or warp specialization.

### From hardware capacity to a launch

The [inverse allocator](../cpp/src/resources/occupancy.cpp) first solves
for one or more requested resident CTAs per SM. At residency $r$ the
maximum user shared bytes per block are

$$
H_r=\min\left(H_{\rm CTA},
 q\left\lfloor\frac{H_{\rm SM}}{rq}\right\rfloor-b_{\rm reserved}\right).
$$

Here $q$ is the allocation quantum. Warp capacity includes the thread
and register-file limits. Given a team size, each register partition must
hold its share of the active warps. The allocator inverts that grant
**in whole allocation quanta**, subject to the per-CTA and per-thread
limits. A caller's register cap applies to the reported quantized count.
The [forward oracle](../tests/scheduling/test_gemm_derived.py) checks the
result by allocating every point of small domains independently.

The [GEMM family](../cpp/src/kernels/gemm_family.hpp) then binds these
quantities in dependency order:

1. **Output and reduction geometry.** This implementation uses binary
   index tiles. Its seed is a warp dot tile (at least 16 per axis) or a
   larger instruction grain. The K seed doubles the declared instruction
   atom to reach the lowering's minimum; e.g., a custom 24-wide atom
   produces 24, 48, 96, … in the analytical model. A grouped instruction
   can use a smaller warp path. The row, column and K limits are solved
   successively from remaining panel storage, exchange and tensor memory.
   The useful range includes the first tile covering a dimension so
   even a single token has a masked implementation.
2. **Panel and CTA.** A panel with widths $a,b$ per operand, padding $p$
   and barrier charge $c$ costs $P=(aB_M+bB_N)(B_K+p)+c$. The
   [layout audit](layout.md) supplies padding for the analytical model.
   Each warp in the binary team owns an output fragment. A specialized
   team adds producers to whole consumer groups. Register demand depends
   on the accumulator area and live K fragment per consumer. A register
   or tensor-memory shortfall gives an empty stage interval.
3. **Reduction and buffering.** Let $I=\lceil K/B_K\rceil$. For Split-K
   every integer $s$ from two through $I$ is eligible, subject to the
   available workspace for $4s\,{\rm batch}\,MN$ bytes of partials.
   The pipeline has at most $\min(\lfloor H_1/P\rfloor,\lceil I/s\rceil)$
   useful stages. Stream-K partitions the flat iteration domain and
   charges only boundary fixups. Warp specialization also requires the
   corresponding target features and its producer pipeline.
4. **Traversal.** Each output grid has a locality subproblem: which
   consecutive block rows should a group visit before advancing to the next
   column? The [grouped order](https://triton-lang.org/main/getting-started/tutorials/03-matrix-multiplication.html)
   depends on the number of blocks dispatched in a wave, the bytes touched
   in each input and the available L2. The default compares all integer
   heights up to the number of tile rows, skipping classes that have the
   same sampled footprint or a dominated bound. This yields one `group_m`
   per grid. It changes reuse and generated indices, keeping launch counts
   independent of how many heights were compared. For example, on a
   128 × 128 output grid with equal 128 KiB row and column panels, the
   H100 profile (132 SMs) selects 11. The archived five heights select 16.
5. **Executable variants.** `--backend model` compares the modeled
   protocols. `--backend triton` uses directly supported pointer types,
   binary index and team shapes, a full live K fragment, and a shared
   footprint of `max(staged panels, output exchange)`. Split-K exchanges
   FP32 results even with narrower inputs. FX binds the one-grid subset;
   the [Forge starter](forge.md) also implements a two-stage split.
   `--backend cuda` studies Forge's scalar FMA strip for FP32, FP16 or BF16.
   The seed is a scalar on all three axes and the launch can use any whole
   number of warps up to the team and output limits. Each thread owns one
   or more FP32 results, with at most one partially used final warp in a
   one-round tile. The number of staged panels sets the width of a
   synchronous strip. This implementation uses neither TMA barriers nor
   tensor memory. `sync_stages` constrains it even on an asynchronous GPU.
   A static CUDA source kernel has its own thread mapping and can choose
   non-binary tiles such as 24 × 24. Binary indexing is a property of a
   lowering, not a physical law of the GPU.

### How many candidates?

| Field | Meaning |
|---|---|
| `domain.panels` | Distinct `(BM, BN, BK)` with a launch. |
| `domain.windows` | Nonempty stage sets after also binding mode, team and split. |
| `n_candidates_evaluated` / `n_feasible` | Points covered / admitted. A fully derived domain generates admissible points directly. An explicit replay can also log rejected launches. |
| `domain.priced` | Actual candidate prices computed for this recommendation. |
| `domain.price_bounds` | Optimistic costs used to discard entire intervals. These bounds cannot win. |
| `domain.traversal` | Per-grid locality policy and number of waves in the reuse estimate. |
| `domain.workspace_capacity_bytes` | Known usable device capacity from the physical image, or null. |
| `domain.max_workspace_bytes` | Extra restriction in the query, or null for an open request. |
| `domain.workspace_limit_bytes` | The tighter known bound used for partitioning, or null when both are open. |
| `top_candidates` | Best distinct displayed signatures. Alternatives show missing protocols. |

Two machines can share a domain when the changed resource is slack. A
rate change can [reorder that same domain](non-gemm.md#separate-a-capacity-change-from-a-rate-change).
To diagnose an allocation change,
compare a concrete slice and its limiting term, alongside the full counts.

### A byte boundary for Split-K

The number of productive K panels, the per-grid wave allowance and the
number of partial planes that fit jointly bound the split count. For a
64 × 128 output, each FP32 plane costs 32,768 bytes irrespective of tile
padding. Request a three-way slice while ranking the whole Triton family:

```sh
proofline schedule gemm --gpu h100 --backend triton --dtype bf16 \
  --m 64 --n 128 --k 65536 --inspect 16 16 16 2 --inspect-split-k 3 \
  --max-workspace-bytes 98303 --top-k 1 --json
```

The requested slice reports `status="workspace"` and `workspace_bytes=98304`.
Its stage set is empty. In the rest of the domain, two-way splits are
still legal. With the shipped H100 profile the results are:

| Caller bytes | Covered schedules | Best split | Partial bytes | Modeled µs |
|---:|---:|---:|---:|---:|
| Open | 2,140,107 | 4 | 131,072 | 8.512 |
| 98,304 | 24,666 | 3 | 98,304 | 8.904 |
| 98,303 | 16,444 | 2 | 65,536 | 9.394 |
| 0 | 8,222 | 1 | 0 | 11.186 |

Use the same `max_workspace_bytes` with `solve_gemm_schedule` and
`prove_schedule_z3`. Both count the same admissible points. A zero-byte
query admits data parallelism and, in the analytical family, any Stream-K
partition whose cuts all lie on tile boundaries. The [boundary tests](../tests/scheduling/test_gemm_workspace.py)
compare the generated domain with the full set of physical launches,
including masked tails, batch multiplicity and stricter device limits.

## Try a different question

A skinny projection on a memory-constrained device may favor a zero-workspace launch. Save this as `study.toml`:

```toml
version = 1

[catalogs.schedules.skinny]
extends = "gemm"
tiles = [[16, 32], [32, 32]]
block_k = [16]
warps = [4]
async_stages = [1]
modes = ["data_parallel", "split_k_two_stage"]
split_k = [2]
ranking = ["workspace", "latency"]
```

```bash
proofline --config study.toml schedule gemm --m 64 --n 128 --k 512 \
  --policy skinny --gpu h100 --top-k 1 --z3 --json
```

The two tiles and two decomposition modes form four feasible points. The report displays the best data-parallel point and an alternative Split-K point. `--top-k` restricts the display only. The same policy is available to the Python application:

```python
from typing import Any
from proofline import solve_gemm_schedule, use_config

with use_config("study.toml"):
    plan: dict[str, Any] = solve_gemm_schedule(
        64, 128, 512, device="h100", policy="skinny", top_k=1
    )
```

An override on `[catalogs.schedules.gemm]` changes the default for all consumers in that configuration, including kernel synthesis and graph planning. Use a named child for a local experiment. The solver caches the numerical search per configuration and problem, independently of target labels and epilogue annotations. Reports own their mutable containers.

### Supply the experiment once

The four direct Python planners, the CLI and the MCP schedule tool resolve omitted workload and admission arguments from [the same settings](../proofline/scheduling/defaults.py). For example, append the following to `study.toml`:

```toml
[defaults.schedule]
gpu = "h100"
gemm_policy = "skinny"
m = 64
n = 128
k = 512
top_k = 1
max_regs = 96
heads = 8
mla_rank = 64
mla_rope_dim = 32
```

In `with use_config("study.toml"):`, calling `solve_gemm_schedule()` selects the named grid and dimensions; `solve_gemm_schedule(m=256, top_k=2)` overrides only those two values. `solve_attention_schedule()` uses the 96-wide absorbed MLA query. Explicit `mla_kv_lora_rank=None` requests ordinary attention; `num_kv_heads=None` and `v_head_dim=None` derive dimensions from the supplied query instead of inheriting experiment-specific values. Explicit `kv_dtype=None` and `weight_dtype=None` likewise use the activation format. This distinction keeps model-derived dimensions authoritative when reusing the planner in a compiler.

The GEMM certificate reads the same problem, family policy, register cap
and workspace ceiling, with a separate minimum occupancy threshold
(`proof_min_occupancy_pct` in the GEMM policy, overridden by Python's
`min_occupancy_pct`). Spatial planning keeps its own register cap in the
selected spatial policy because its input comes from graph halo callbacks.
[Cross-interface examples](../tests/scheduling/test_schedule_defaults.py)
compare complete reports under one snapshot.

### Domain fields

- A list replaces `"derive"` on the named axis only. `tiles` gives explicit pairs rather than a Cartesian product of M and N. The caller's order resolves exact ties. K tiles must be divisible by the effective instruction's K atom (one for scalar FMA). An incompatible list admits zero candidates. A pinned pipeline deeper than the available work still pays its full allocation.
- `max_split_waves=0` leaves Split-K open to the physical and work bounds. A positive value restricts splitting to grids whose unsplit wave count fits that policy. The `gemm_legacy` model policy requests the historical ordered grid, oversize trims and rejection accounting for replay. Use `--policy gemm_legacy` or `builtin_gemm_policy(AxisPolicy::Legacy)`.
- `modes` selects decomposition protocols, not just cost multipliers. Specialization also requires suitable ISA features and producer/consumer resources. The `allow_*` keyword arguments can further restrict a recommendation.
- `ranking` is lexicographic: minimize `latency` (unrounded microseconds) and `workspace` (bytes); maximize `occupancy` (unrounded percent) and `wave` (legacy four-place utilization). The latency certificate separately tests the entire hardware-legal domain under its occupancy and latency requirements. It minimizes latency and then maximizes occupancy, even if the preferred operating point optimizes a different objective.
- The area efficiency table uses inclusive upper bounds; the K-row table uses exclusive byte thresholds. Larger values outside the tables run at unit efficiency. The L2 policy supplies the wave budget, effective capacity, workspace threshold, and fallback bandwidth ratio. `group_m = [3, 5]` restricts the height search to that ordered pair. An absent L2 budget gives zero reuse.
- `[catalogs.schedules.spatial]` defaults `tiles`, `channels` and `warps` to `"derive"`. Set any one to an ordered array to restrict just that axis. `[catalogs.fusion.spatial]` supplies the independent dX tile and channel restrictions.

## Kernel contracts

The four direct schedule commands accept `--gpu DEVICE` or
`--constraints FILE`. Their Python counterparts take the same resolved
value as `device=proofline.load_constraints(path)`. Compare
`constraint_revision` to confirm the same [physical environment](constraint-ir.md)
was used. Policy, dimensions, objective, register cap and workspace offer
can change independently of this revision.

[GemmPlanner](../cpp/include/proofline/kernels/gemm_search.hpp) prepares a
typed target, search policy and bank policy once per hardware/precision
combination. [The Python adapter](../proofline/scheduling/gemm_domain.py)
projects the Constraint IR and scoped search policy; it retains
report labels and the exact device snapshot. The native planner owns
instruction alignment, shared-memory permutation and bank audits, legal
launch strategies, masked tile retention and reference tiles. A request
binds dimensions, register budget, allowed decompositions and selection
mode. FX code generation uses the same planner with the grid and
epilogue geometry its emitter implements. A general schedule request
can additionally explore Split-K and persistent strategies.
Search returns a typed ranking and optional dominance witness, so the emitter
can inspect a tile directly without rendering a report. The [binding](../cpp/python/kernels/gemm_search.cpp)
releases the GIL during preparation and batch search.

- [Triton-style grouped launch order](https://triton-lang.org/main/getting-started/tutorials/03-matrix-multiplication.html) has at most two partial groups and a contiguous middle in one wave. Counting distinct row and column tiles takes constant time per sampled wave, including the last short group.
- [Stream-K](https://arxiv.org/abs/2301.03598) partitions the linear K-iteration space rather than output tiles. Each boundary inside a tile contributes exactly one fixup buffer. Aligned boundaries contribute none. Split-K instead writes a complete FP32 workspace in its first stage and writes the output in the reduction stage.
- For recommendations, each (M tile, N tile, mode, split) signature competes with its best launch. Equal costs retain the original winning row's ordinal. For output grid $C$, $S$ SMs and $I$ panel steps, the split wave denominator is proportional to $\lceil Cs/S\rceil\lceil I/s\rceil$. A smaller split with an equal or smaller denominator is at least as good in wave utilization and traffic, with the same occupancy. Once $k$ earlier distinct signatures dominate a factor, it cannot enter the top $k$. The [native selector](../cpp/src/kernels/gemm_selection.hpp) jumps between integer breakpoints and counts these intervals in full. At maximum issue efficiency and saturated bandwidth, deeper stages can only consume more storage and reduce residency. The [full-sort comparison](../cpp/tests/kernels/gemm_search.cpp) covers alternative rankings and stable ties.

### Spatial halo domains

[Spatial planning](../proofline/scheduling/spatial.py) accepts a preset, GPU or pinned
`ConstraintIR`. The output grid bounds the positive integer tile dimensions.
For each logical plane `h × w`, the graph determines its input halo and register
demand. A buffer covers both output and input, so its area is
`A = max(h, required_h) × max(w, required_w)`. Given `S` usable shared bytes
for one resident CTA, the channel interval ends at
`min(C, floor(S / (buffers × A × element_bytes)))`; register-only queries
with zero buffers retain all `C` widths. The [inverse allocator](../cpp/include/proofline/occupancy.hpp)
accounts for the per-CTA cap, allocation quantum, reservation and register
partitions. A plane disappears when even its smallest requested channel width
cannot fit. The native DAG can tighten each successive row using monotone
halo growth. An external callback is measured once per distinct plane in the
output-storage envelope, and only the winning coordinate maps survive.

The generic solver admits whole warp teams. The [Triton blueprint](../proofline/compiler/fusion/spatial.py)
additionally requires [power-of-two warp counts](https://github.com/triton-lang/triton/blob/main/third_party/nvidia/backend/compiler.py).
Its forward and dX domains share the allocator but propagate their own halos
and price their own work. The blueprint's register target bounds forward
fusion; for the separate dX kernel it is a spill-risk threshold. dX admission
uses the hardware's quantized register grant for its own warp team. A merge
prefers a member satisfying its SRAM and halo thresholds. When the physical
or requested domain is empty the blueprint
records an infeasible demand rather than substituting an unrelated tile.
Older snapshots may still carry `fusion.spatial.min_tile_size`; it formerly
described that fallback and has no effect on the generated domain.

For example, to pin one logical plane while deriving channels and warps:

```toml
[catalogs.schedules.strip]
extends = "spatial"
tiles = [[7, 11]]
```

Pass `policy="strip"` to `solve_2d_tile_pareto`. With a `9 × 15` input,
two buffers and two-byte elements, each channel costs 540 bytes. For five
channels and three legal warp counts, 1,024 usable bytes yield three launches;
2,048 yield nine. The [exhaustive comparison](../tests/scheduling/test_spatial_domain.py)
also checks the selected cost against direct launch allocation.

`n_candidates_evaluated` covers the legal domain, including launches handled
analytically. [The native search](../cpp/src/kernels/spatial_domain.hpp)
groups launches by shared-memory residency thresholds. At fixed geometry,
a team with strictly higher occupancy and at least as many resident CTAs
dominates another: its bandwidth hiding and compute rate are at least as high
and one Pareto coordinate improves strictly. `domain.priced` counts the
remaining direct cost evaluations. The search maintains a running skyline
over latency, halo ratio and negative occupancy; the display limit only bounds
representatives of exact ties and the reported alternatives.

## Standalone C++ clients

The [native catalog adapter](../cpp/include/proofline/kernels/kernel_catalog.hpp)
binds the installed resource, schedule, launch and layout defaults at build
time. A single planner can be shared across independent shapes and threads.

```cpp
#include <proofline/kernels/kernel_catalog.hpp>

int main() {
    const proofline::resources::ConstraintIR target = proofline::resources::builtin_constraints("h100");
    const auto planner = proofline::kernels::builtin_gemm(target, "bf16");
    const proofline::kernels::GemmRequest work{
        .m = 192, .n = 2304, .k = 5120, .batch = 1, .max_registers = 255, .top_k = 3
    };
    const auto execution = planner.search(work);
    const auto launch = proofline::kernels::builtin_launch(target, {.kernel_us = 1.0, .count = 5});
    return execution.ranking.selected && launch.recommended().wall_us > 0 ? 0 : 1;
}
```

Pass the same `ConstraintIR` to `builtin_attention`, `builtin_moe`,
`search_moe`, `builtin_reduction` or `schedule_reduction` to keep a custom
ISA and allocation limits. The `ResourceProfile` overloads use the
installed architecture templates and format aliases.

`execution.ranking.candidates` lists the shortlist followed by representatives
of alternative strategies. An empty set indicates that the declared domain has
no feasible point. `planner.feasibility(work, constraints)` always evaluates
the full legal domain; the caller supplies the lower bound and target
(in microseconds) and the minimum occupancy (percent). Native selection
prioritizes latency then occupancy. Use `planner.certificate` for the
compact query behind `--z3`; supply the three individual latency walls
(compute, compulsory traffic and launch) whose maximum is the floor.

### Reading a latency certificate

`n_domain_attempted` counts the complete search. `rejection_histogram`
records any explicit grid rejections. `n_domain_candidates` counts
admitted points before the certificate's extra tests.
When every analytical axis is explicit, the recommendation path keeps
its historical oversize heuristic (`oversize_floor`, `oversize_multiple`).
The certificate covers those declared tiles too. In a derived search
the same physical generation rules supply both paths.
The native search partitions those points by the truth of **each**
tracked test: the three latency walls, per-block shared memory, registers,
minimum occupancy and optional latency target. Within each class it keeps
one actual tile with minimum latency and then maximum occupancy.
`n_domain_representatives` counts these tiles (at most 128).

Any subset of the tests accepts a whole class or none of it. Consequently
an unsatisfiable core over the representatives also excludes every
original point, and the best accepted representative attains the full
domain optimum. Z3 checks the comparisons using exact binary64 ratios;
the native reduction supplies the within-class optimum. Changing even
one threshold requires a fresh partition. The result concerns the stated
cost model, not measured execution time.

## Domain migration checks (2026-12-22, baseline 6b2409a)

Linux x86-64, CPython 3.13.5, GCC 14.2 development build. Compared the
standalone preset integration against the same checkout's Python adapter on
38 target records × 8 formats (FP32, FP16, BF16, FP8, INT8, TF32, W4A16 and
the float16 alias) × three shapes M={1,192,4096}, N=2304, K=5120. With
batch=1, top_k=3 and a 255-register cap, all 912 results matched on attempts,
feasible count, winning tile M/N/K, warps, stages, split and three-decimal
latency. The five-kernel launch estimate at one microsecond per kernel
also matched. [SDK regression](../cpp/tests/kernels/kernel_catalog.cpp).

Avoiding a complete Python report per candidate matters for exhaustive
feasibility. Within the same development build (-O1), changing only the
proof path from the previous report-based adapter to the native witness,
all 120 static-fallback reports matched (Z3 absent). Median CPU time per
call after warming the first six requests went from 49.00 to 1.16 ms.
For request i=0…119, use M=16+7i, N=2304, K=5120, BF16, minimum occupancy
25(i mod 3) percent. Cycle H100, V100, B200, measured RTX 5090, A100,
CPU AVX-512, with targets respectively unrestricted, nextafter(1,0),
10, 40, 1, 100 µs. This measures host-side enumeration and report
materialization; symbolic solving is separate.

## Earlier comparison (2026-12-22)

[Independent native oracles](../cpp/tests/kernels/schedule.cpp) enumerate work owners and address sets explicitly, and compare the compact top-K selector with a complete stable sort. [Python journeys](../tests/scheduling/test_gemm_native.py) exercise a TOML overlay through CLI, Python and Z3, invalid policy diagnostics, concurrent cache isolation, caller mutations, and spatial provenance.

Against checkout `29fd769`, all 104 default reports in a mixed CPU sweep matched after sorted-key JSON serialization. On the same Linux x86-64 QEMU host with CPython 3.13.5 and GCC 14 Release, the median CPU cost per sweep changed from **1,191.74 ms to 61.12 ms**. This measures the host planner, not the proposed GPU kernels. See the [benchmark driver](performance.md) for paired CLI, GEMM cache-hit and changing-shape measurements.

Mixed sweep protocol: warm the API once, then measure seven sweeps with `time.process_time()`, clearing the final GEMM plan cache before each sweep and retaining reusable architecture and numerical data. Devices: H100, measured RTX 5090, A100, B200, MI355X, CPU AVX-512, V100 and Apple M4 Pro.

- GEMMs in order (M,N,K): (1,1,1), (17,63,255), (128,4096,4096), (192,2304,5120), (4096,14336,4096), (1,16384,8256), (4096,4096,16384), (512,513,128), (256,1024,128), (5,63,1). With zero-based index i, cycle BF16, FP16, FP8, INT8, FP32 and TF32, set batch to 1+i%3 and top-K to 1+i%4. Enable Stream-K and SiLU epilogue for odd i, Split-K when i%3 is nonzero.
- Spatial (H,W,C): (1024,1024,32), (128,128,64), (9,17,7). Batch 2, three buffers, two bytes per element. A radius-two halo on both axes gives ratio r=(h+4)(w+4)/(hw), register estimate 46 and effective work 2e9 × r.
