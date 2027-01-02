# Measure a candidate against a baseline

Use `bench` for a paired **live** comparison on the execution host. For a
hypothetical device use `proofline skill diff`. Start with a noise control:

```sh
proofline bench torch.nn:ReLU torch.nn:ReLU --input 32,512 --dtype fp32 \
  --backend cpu --warmup 5 --iters 40 --json > pair.json
```

For an accompanying prediction, add `--gpu h100` or `--constraints FILE`
to the live command. The backend still runs the pair on CPU. With the
H100 option, use `proofline gap torch.nn:ReLU --input 32,512 --dtype fp32
--gpu h100 --benchmark pair.json --json`: `evidence_comparison.status`
is `cross_device`. Compare `observed_us` with `baseline_us.median_us_raw`;
the displayed `median_us` is rounded. Keep CPU observations separate
from the H100 estimate.

Replace the first selector with the reference and the second with the
candidate. Keep shape, precision, weights and mode comparable. Matching
seeds replay initialization; factories with different parameter orders may
need to load the same checkpoint. Use an idle target for accelerator runs.

1. Read `gate_passed` even on exit 1. Check `parity_status` and
   `speedup_valid` before citing timings. On `PARITY_FAILED`, use
   `proofline skill locate-error` with the same inputs. A tensor tolerance
   overflow is a failed gate even with finite inputs. An independent
   diagnostic cannot turn that run into a passing one.
2. Report `baseline_us.median_us`, `candidate_us.median_us` and
   `paired_comparison.speedup_median_x` (baseline / candidate) with
   `speedup_ci95_x` from the same object. Follow `verdict`: a passing gate
   can coincide with `INCONCLUSIVE_NOISE`. Use at least 12 paired iterations
   for six balanced AB/BA blocks.
3. For a regression budget, add e.g. `--fail-on-regression 5` (percent).
   Preserve the full JSON, including raw samples and the environment.

In Python, keep the original tensors for both `benchmark_pair` and
`locate_operator_error`. If snapshotting is refused (e.g. AD tangents,
hooks or copy-on-write storage), do not detach or clone to bypass the
check. That would measure a different invocation.

## Measure an IR replay

Use `proofline skill paired` to prepare the files. This control runs
on CPU even though the saved image describes an H100:

```sh
proofline bench --from ir model.json model.json --entry Projection \
  --input x=256,128:fp32 --constraints gpu.json --backend cpu --dtype fp32 --warmup 2 \
  --iters 12 --json > control.json
```

By default supported tensor operations run with seeded synthetic state.
To exercise original code, supply `--project-root DIR` and, if different,
`--candidate-root DIR`. Use `--factory` and `--candidate-factory` to
select constructors that load the intended checkpoint. Check each side's
`materialization` and `prediction_error` before using its predicted cost.
Keep `control.json` intact for `proofline skill gap`.
