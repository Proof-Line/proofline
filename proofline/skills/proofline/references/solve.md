# Rank resource plans under explicit constraints

Use `solve` when you can state work, resource rates and dependencies
directly. For a built-in kernel tile search, read `proofline skill schedule`.

This example transfers 512 MB. Each writer adds 1 ms of sequential
setup and 1 GB/s of bandwidth up to a shared 4 GB/s cap.

```bash
cat > transfer.toml <<'TOML'
[program.inputs]
writers = [1, 2, 4, 8]
[program.resources]
bus = "min(writers * 1e9, 4e9)"
[[program.stages]]
name = "open"
latency = 0.001
repeat = "writers"
[[program.stages]]
name = "send"
after = ["open"]
demand = { bus = 512000000 }
[program.constraints]
deadline = "latency_s <= 0.140"
TOML
proofline solve transfer.toml --json
proofline solve transfer.toml --set 'writers=[2,4,6]' --frontier --json
```

The default objective minimizes `latency_s`. Four writers win at
0.132 s: 4 ms setup plus 128 ms transfer. More writers hit the same
bandwidth cap. Treat `metrics.latency_s` as a modeled lower bound:
the maximum of `critical_path_s` and `resource_bound_s`.

Match `frontier` IDs to `rows[].id`, especially when filtering rows
with `--frontier`. Inspect `inputs` and `objective_values` for each winner;
ties survive. Exit 1 means zero feasible points: inspect `rejected`
and full JSON rows before revising assumptions. Exit 2 indicates an
input or evaluation error; inspect `proofline solve --schema`.

Arrays in `program.inputs` form a Cartesian product. For correlated
values such as a service's rate and price, group them under
`[program.cases.NAME]` instead.

## Combine a decoder with a user stage

```sh
proofline source compile --from llm llama3-8b -o decoder.json
proofline constraints --gpu h100 -o gpu.json
proofline solve --from ir decoder.json --constraints gpu.json --dtype w4a16 \
  --batch-size 4 --prompt-len 32 --context-len 128 --gen-len 512 --json
```

This prices 32 new tokens following 96 cached ones, then 512 generation
steps. Read `ir_peak_bytes` separately from `ir_traffic_bytes` in each
row's metrics. To include a dependent transfer, save as `export.toml`:

```toml
[program.inputs]
bytes_per_token = [4, 8]
[program.resources]
network = 1e9
[[program.stages]]
name = "export"
after = ["ir_done"]
demand = { network = "ir_batch_size * ir_gen_len * bytes_per_token" }
```

```sh
proofline solve export.toml --ir decoder.json --constraints gpu.json --dtype w4a16 \
  --batch-size 4 --prompt-len 32 --context-len 128 --gen-len 512 \
  --set 'bytes_per_token=[2,4,8]' --json
```

`ir_done` joins all terminal operations. Use `--set` for numeric program
axes, `--input` for tensor bindings and `--hourly-usd` for a device tariff.
