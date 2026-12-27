# Select a feasible kernel schedule

Use `schedule` for one operation on one device when the algorithm is
fixed. For a dense product [M,K] x [K,N], supply actual matrix dimensions
and the number of independent products:

```bash
proofline schedule gemm --m 2048 --n 32 --k 32 --batch 1 --dtype bf16 --gpu h100 --top-k 3 --json
```

1. Check `problem`, `device`, `n_candidates_evaluated` and `n_feasible`.
   Inspect `rejection_histogram` when resource constraints eliminate tiles.
2. Read `best_schedule.binding` alongside `est_effective_us`. A launch-bound
   estimate calls for dispatch work before more arithmetic tuning
   (`proofline skill forge`). For split-K, compare `split_k_workspace_mib`
   and `est_reduce_us` against a zero-workspace alternative.
3. Keep distinct `top_candidates` for measurement. `numerical_contract`
   describes accumulation and tolerances; `falsification_conditions`
   identifies comparisons that could overturn the prediction. The ranking
   covers the configured search space. Validate generated code and measure
   it against the actual baseline on-device.

For `attention`, distinguish query from KV lengths and head counts.
For `moe`, `--top-k-experts` controls routing while `--top-k` limits
reported candidates. Use `reduction` for row-wise operators.

## Derive geometry from a saved invocation

`proofline skill paired` shows `schedule gemm --ir model.json` with a
saved target. Use `--region` to disambiguate by site ID or name. Omit
explicit dimensions to infer them; supplied dimensions must agree.
Use per-call shape for the tile, visits for total work. For a non-square
causal attention matrix, check whether the mask is upper-left (PyTorch
SDPA) or lower-right (decode with a cached prefix).
