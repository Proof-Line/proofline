# Choose a cheaper algorithm before tuning tiles

Use `discover` when the order or form of the computation can change. For
a contraction, supply an explicit output and a size for every index:

```bash
proofline discover einsum 'ab,bc,cd->ad' --dims a=2048,b=32,c=2048,d=32 --gpu h100 --dtype bf16 --json
```

Compare `left_to_right_baseline`, `flop_optimal_tree` and
`hardware_optimal_tree`. Read each tree's `steps`, `total_flops`,
`peak_live_intermediate_bytes` and `total_wall_us`. The legacy
`peak_intermediate_bytes` is the largest single factor. Neither number
bounds library workspace. Contracting `bc,cd->bd`
first creates a 32x32 intermediate instead of 2048x2048. Here the work
drops 64x; `speedup_vs_lr_x` compares **modeled time**, which also
accounts for traffic and launch costs. Even a large FLOP saving can tie
on latency. Check the search scope: above the configured exact operand
limit the planner uses greedy selection.

For a memory trade-off, add `--frontier` (SDK/MCP: `search_frontier`).
Read `binary_frontier.stop` before using `paths`: only `exhausted`
covers the depth-first binary search space. Pick the last path within
the logical peak cap; other execution orders and library memory are
outside this comparison.

Use `hbl_multilevel_bound` for communication limits. Read
`proofline skill schedule` to tile the chosen contraction steps. The
final product above has M=2048, N=32, K=32.

For algebraic expressions use `expr` or `egraph`; choose `--train-mode`
when weights change. For recurrences or streaming reductions inspect
`semiring` or `monoid`. Reassociation changes floating-point rounding:
check parity at the requested precision before adopting an alternative.
Inspect `egraph_stats.joint_search`: complete extraction covers the
generated graph only. Check saturation and node limits separately.
Compare `baseline_dag` and `selected_dag` before attributing a launch
saving to fusion. By default only a single-use matrix product can absorb
a frozen bias. Set `catalogs.algebra.egraph.max_schedule_trials` above
zero to compare storing and recomputing products for those epilogues.
Read `egraph_stats.schedule_search` separately from DAG coverage. Check
`discovered.steps` even if the DAG did not change: each `epilogue` pays
for its own product. This models a schedule, not a fused implementation.
Use `extraction_witness` for the selected DAG on reduced synthetic
inputs. A null verdict is unknown. Never transfer a `preset_example`
from `numerical_equivalence_witness` to the selected algorithm or kernel.

For live `fx` or `recurrence-fx`, check the initial eager-to-FX sample
separately from the target estimate. A capture refusal can mean the FX
proxy took another branch. Do not normalize the inputs to bypass it.
For `fx`, inspect `promoted`, `kept_original_reason` and `numerical_parity`.
Skipping verification prices the proposal but returns the eager snapshot.

## Check a probabilistic fallback

Run `proofline discover protocol request.json --json` or use the
`proofline_discover` MCP action `protocol`. Supply `horizon` and two programs,
`reference` and `candidate`, each with `entry` and named `blocks`. Use `draw`
with exact rational masses, `branch`, `propose`, `verify`, `commit`,
`rollback`, `emit` and `halt`. Read the MCP schema for the fields.
Require `equivalent=true`: identical acceptance rates need not give
identical output distributions. Inspect the differing prefix for a
mismatch, or the failing side's trace for an invalid transaction. A
bounded match is not a latency result or validation of a real KV cache.

## Search inside a saved graph

With the files from `proofline skill paired`:

```sh
proofline discover einsum --ir model.json --entry Projection --input x=256,128:bf16 \
  --constraints gpu.json --dtype bf16 --json
```

`--ir` supplies the computation for `egraph`, `expr`, `einsum`, `monoid`
and `semiring`. Choose a compatible root with `--region ID` when several
qualify. Inspect `site_ids` and `boundary_site_ids` on graph searches;
a contraction can require separate operand preparation or an epilogue.
Use FX actions for live modules.
