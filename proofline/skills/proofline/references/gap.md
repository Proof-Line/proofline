# Attribute elapsed time to observed GPU work

Choose **one** evidence mode per call. For a Chrome trace exported by
`torch.profiler`, use `--from-trace` with a JSON or gzipped JSON file.
This synthetic trace demonstrates overlapping kernels (times in us):

```sh
printf '%s\n' '{"traceEvents":[{"ph":"X","cat":"kernel","name":"A","ts":10,"dur":20},{"ph":"X","cat":"kernel","name":"B","ts":20,"dur":15},{"ph":"X","cat":"kernel","name":"C","ts":40,"dur":10}]}' > trace.json
proofline gap --from-trace trace.json --gpu h100 --json
```

Read `has_step_markers` and `steps_averaged` first. Here the observed span
is 40 us (`T_wall_measured_us`), with 35 us busy (`T_gpu_busy_us`) and 5 us
idle. Summing kernel durations gives 45 us because A and B overlap.
Without step markers, idle time inside the span alone cannot establish
host launch overhead. Use `top_gpu_kernels` to pick a target.

- For model-aware trace attribution use `proofline skill optimize`.
- For an Inductor fusion comparison, supply a model, `--input` and
  `--inductor-code output_code.py`. The fusion gap is an estimate.
- For hardware reconciliation, combine matching `--ncu-csv`, `--sass`,
  `--ptxas-log` or `--inductor-cache` artifacts. Bind multi-kernel dumps with
  `--target-kernel`. Supply both model and input or omit both.
- `proofline gap --scorecard --json` shows bundled validation results.
  Use `proofline skill calibrate` to measure this machine.

## Reconcile a saved workload

With the control report from `proofline skill bench`:

```sh
proofline gap --from ir model.json --entry Projection --input x=256,128:fp32 \
  --constraints gpu.json --dtype fp32 --benchmark control.json --side baseline --json
```

Use `--side candidate` with the candidate image or `--from-trace FILE`
instead of the benchmark for a profiler trace. Check the evidence scope:
retargeting changes the prediction, never the observed elapsed time.
A CPU run compared with an H100 model is a cross-device comparison.
