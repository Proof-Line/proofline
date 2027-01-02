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
alone prints harness metadata. When `worker_entry == "benchmark_trial"`
(CPU einsum), run `measure.benchmark_trial(trial["trial_key"], seed=27,
warmup=2, iters=9)` on a trusted session export. Use the same environment,
seed and window across candidates. Save complete successful records as a
JSON array in `results.json`. Keep failures without timing as diagnostics.
For issued trials, `record` and summary-only `observe` rows are rejected even
before the first result. Keep the full `execution` record. A stale worker
or binding cannot be repaired by changing a key or copying a verdict.

`benchmark_candidate(ref_fn, cand_fn, inputs)` is for external research only;
a trial key cannot turn that function into the generated program. Do not
strip fields or submit its times to the session. With no worker entry, use
a separate manual-report session only after actually checking and timing
the matching implementation. For a Triton matrix use the named entry
under inference mode on the planned target, not its fallback launcher.
For `egraph` and `semiring`, `backend="model"` means a cost recipe requiring
your own matching implementation. Check the resolved dimensions, launch
mode and `cost_basis`. For graphs, match `config.dag` operand IDs to
`config.actions` and `cost_basis.steps` in order, not display labels. Declare `const` as a boolean. Read `extraction_witness`
rather than transferring a preset example; null is unknown. Do not time
rejection diagnostics. Stop on `NO_ELIGIBLE_CANDIDATES`.
A Discovery SSD prototype is not a timed
prefix-scan or nonlinear implementation. These reports can rank recipes,
not export source. Reissue older graph and scan catalogs before collecting evidence.
A tuning choice is not deployment authorization.

```bash
proofline autoopt observe --state proj.json --observations results.json --json
proofline autoopt status --state proj.json --json
```

Preserve each full `trial_key`, `measured_us` and `parity_passed`. Exact
retries are idempotent; conflicting or stale records reject the batch.
Manual `record` needs `--parity-passed` or `--parity-failed` on the CLI
and an explicit `parity_passed` boolean in Python or MCP. If no comparison
was made, do not submit a passing trial.
Check `measurement_domain.kind` before interpreting a winner or fit;
`reported` means manual research claims, not verified execution.
For `REISSUE_REQUIRED` (including pre-v3 checkpoints without a pinned
`worker_revision`), request a new batch, export the new harness
and remeasure. Old results are quarantined, not calibration data.
Keep the checkpoint private: it contains the original reports, including
any submitted PTX. Reload rechecks these claims before rebuilding decisions.
If a claim conflicts with the saved trial, do not edit the verdict to match.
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
