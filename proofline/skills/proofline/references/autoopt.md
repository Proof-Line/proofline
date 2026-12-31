# Tune one operator using keyed measurements

Use `autoopt plan` for a one-shot portfolio. For repeated trials, create
one session per workload in a fresh directory. `--spec-json` supplies the
operator specification in place of individual family and shape flags.

```bash
proofline autoopt init --state proj.json --spec-json '{"mode":"family","family":"gemm","m":2048,"n":32,"k":32}' --gpu h100 --dtype bf16 --max-rounds 6 --json
proofline autoopt next --state proj.json --batch-size 2 --json > batch.json
proofline autoopt harness --state proj.json --out measure.py
```

Use one coordinator per state file. `next` respects the remaining trial
budget; repeated reads can return the same `proposed_candidates`.
Treat `calibrated_pred_us` as a ranking estimate. Running `measure.py`
alone prints harness metadata. On the target, bind each candidate's
implementation and matching reference, then call
`measure.benchmark_candidate(ref_fn, cand_fn, inputs, trial_key=trial["trial_key"])`.
For einsum, use `trial["config"]["entry_point"]` in the generated module.
Run matrix trials under `torch.inference_mode()` on the planned target.
Do not substitute the fallback launcher or a partial contraction.
Save the returned records as a JSON array in `results.json`.

```bash
proofline autoopt observe --state proj.json --observations results.json --json
proofline autoopt status --state proj.json --json
```

Preserve each full `trial_key`, `measured_us` and `parity_passed`. Exact
retries are idempotent; conflicting or stale records reject the batch.
Manual `record` needs `--parity-passed` or `--parity-failed` on the CLI
and an explicit `parity_passed` boolean in Python or MCP. If no comparison
was made, do not submit a passing trial.
Review `accepted` and `status.stop_status` after observation. Request
another batch only for `CONTINUE` with pending work. Check
`best_candidate_id` and `winning_code_available` before export. Without
device observations, report the proposed trials and harness as the result.

## Tune an operator from a saved model

Use the projection from `proofline skill paired`:

```sh
proofline autoopt init --state operator.json --ir model.json --entry Projection \
  --input x=256,128:bf16 --region 0 --constraints gpu.json --dtype bf16 --json
proofline autoopt next --state operator.json --batch-size 2 --json
```

`--batch-size` on `init` binds workload B; on `next` it limits proposed
trials. The session persists the selected site and machine. Use `plan`
instead of `init` and omit `--state` for one portfolio.
