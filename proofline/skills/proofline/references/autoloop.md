# Resume a measured optimization search

Use a session to evaluate successive candidates against one fixed baseline.
Use `proofline skill bench` for a single comparison. The following CPU
control exercises the full state transition; choose fresh output paths:

```sh
proofline calibrate --measure --device cpu --out cpu.json
proofline autoloop init --state relu.json --baseline torch.nn:ReLU \
  --input 32,512 --gpu ./cpu.json --dtype fp32 --json
proofline autoloop eval --state relu.json --id control --baseline torch.nn:ReLU \
  --candidate torch.nn:ReLU --input 32,512 --backend cpu --warmup 5 --iters 40 --json
proofline autoloop status --state relu.json --json
```

Resume with `status`, then `eval` with a distinct ID and candidate. Keep
the baseline file unchanged, including unrelated functions: its source
hash participates in session identity. Put new candidates in separate
files. A new baseline, input signature, device or precision warrants a
separate state file.

Read `record.status`, `record.detail` and `record.evidence_tier` before
reporting results. Distinguish `est_latency_us` from `measured_median_us`.
`ACCEPTED_NO_SIGNIFICANT_GAIN` records a trial; check `best_candidate`
for promotion. Follow `stopping_decision.should_stop` and `stop_reason`
in the status summary.

For an unavailable GPU, rank candidates offline with `autoloop prune`
(`--baseline`, `--candidates`, `--input`, `--gpu`). Treat `kept` as a
shortlist. Live `eval` requires a backend matching the session device.

## Resume a detached study

For the projection in `proofline skill paired`, start with an identity
control. Use an independent state file:

```sh
proofline autoloop init --state study.json --ir model.json --entry Projection \
  --input x=256,128:bf16 --constraints gpu.json --dtype bf16 --json
proofline autoloop eval --state study.json --id control --ir model.json \
  --entry Projection --input x=256,128:bf16 --plan-only --json
proofline autoloop status --state study.json --json
```

Use `session-prune --state study.json --candidates rewrite.json`
to rank alternatives and `session-diagnose --state study.json` to
inspect remaining headroom. On `init` the image is the baseline; on `eval`
it is the candidate.
`--plan-only` provides a prediction. To attach external measurements use
`autoloop record --state study.json --id ID --bench-report pair.json --json`
with a matching paired report and the candidate ID.
