# Compare fleet layouts under fabric and workload constraints

Use one device preset with `--gpu` and the **total GPU count** with
`--world-size`. Pin the physical topology separately. Put `--json` after
the action.

```bash
proofline cluster recommend-train llama3-8b --gpu h100 --world-size 64 \
  --topology h100_8gpu_ib_ndr_rail --seq-len 2048 \
  --global-batch-seqs 512 --top-k 3 --json
proofline cluster serve llama3-8b --gpu h100 --world-size 64 \
  --topology h100_8gpu_ib_ndr_rail --prompt-len 2048 --gen-len 256 \
  --arrival-qps 64 --json
```

**Training:** check `num_fitting`, then compare `best.strategy` and
`top_candidates`. Rank by `best.tokens_per_sec_cluster_goodput`, which
accounts for interruptions. Inspect `best.step_breakdown_ms`,
`best.straggler_tax_pct` and `best.ettr_pct` to explain lost time.
Use `cluster train` for one specified layout. Tensor x pipeline x context
parallel degrees must divide world size; the data-parallel degree must
fit the global batch in sequences.

**Serving:** compare `colocated` and `pd_disaggregated` under the same
arrival rate (requests/s). Check `selected.feasible` and
`selected.meets_p99_slo` before comparing cost. Contrast `evaluated_qps`
with `fleet_capacity_qps` and inspect `TTFT_p99_ms` and `TPOT_p99_ms`
inside `selected`. These are modeled tails. For observed logs or traces,
see `proofline cluster reconcile --help`; for a simpler capacity screen
read `proofline skill fit`.

## Reuse a model on a saved site

```bash
proofline source compile --from llm llama3-8b -o build/model.json
proofline constraints --system --gpu h100 --topology h100_8gpu_ib_ndr_rail \
  --storage tier1_lustre_nvme -o build/site.json
proofline cluster numbers --ir build/model.json --constraints build/site.json --json
proofline cluster train --from ir build/model.json --constraints build/site.json \
  --world-size 64 --hourly-usd 2.80 --json
proofline cluster recommend-train --from ir build/model.json --constraints build/site.json \
  --world-size 64 --hourly-usd 2.80 --top-k 3 --json
proofline cluster serve --from ir build/model.json --constraints build/site.json \
  --world-size 64 --hourly-usd 2.80 --arrival-qps 64 --json
```

A system image pins the device, network, storage and physical reliability
assumptions. For a single-device image, omit `--system` at compilation and
choose a topology at query time. Use either `--constraints` or `--gpu`.
Set world size, checkpoint policy and price per GPU-hour separately.
Zero is the unknown price for detached targets. For source-derived decoders
use `--entry`, `--input`, `--member` and `--bind` as in `source link`.

MCP `proofline_cluster` takes the inline semantic image in `model` and
the device or system image in `constraints`. Use `recommend_train` for the
recommendation action and `hourly_usd` for per-device pricing. Keep the
prediction JSON for `cluster reconcile --prediction` with telemetry.
Compare `semantic_revision`, `constraint_revision` and `system_revision`
to distinguish changes in the model, device and site.
