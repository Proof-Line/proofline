# Measure the local device and reuse its profile

Use calibration when estimates should reflect a particular machine's
sustained rates and launch costs. For an existing profile, start at
`--inspect`. Run live probes on an idle machine, with the same power mode
and CPU thread settings as the intended workload.

```sh
proofline calibrate --measure --device cpu --out cpu.json
proofline calibrate --inspect cpu.json
proofline check torch.nn:ReLU --input 32,512 --dtype fp32 --gpu ./cpu.json --json
```

For an accelerator, choose `cuda` or `mps` and name the file accordingly.
Parse the file written by `--out`: measurement stdout also contains a
human-readable summary. Pass the file as `--gpu`, even for CPU measurements.
Reserve `--config` for application settings and catalog overrides.

- Use the matching precision (`F_fp32`, `F_bf16`, etc.) in FLOP/s,
  `BW` in bytes/s and `tau_eager` / `tau_graph` in **seconds**. Read
  `vram_unit` with `vram_gb`.
- Check `spread_pct` for unstable probes and `tau_graph_measured` before
  treating graph launch cost as measured. The CPU graph value is heuristic.
- Keep each profile with its results. A calibrated `check` still estimates
  the model; use `proofline skill bench` to time it.

## Publish a physical image for detached replay

```sh
proofline calibrate --measure --device cpu --out cpu.json \
  --constraints-out target.json --json > calibration.json
proofline constraints --constraints target.json
proofline calibrate --inspect cpu.json --constraints-out replay.json
```

The two outputs come from one probe. The profile keeps the raw observations,
spread and timing methods. The Constraint IR fixes capacities (bytes), rates
(FLOP/s and bytes/s), dispatch times (seconds), format tables and ISA limits
under the active configuration. Supply that file as `--constraints` to other
commands; supply a per-device tariff separately for cost studies.

`--json` returns a `proofline.calibration.v1` report with `profile`,
`constraints`, `resource_revision`, `constraint_revision`, and
`profile_sha256` for the live profile bytes or original `--inspect` file.
Only `--constraints-out` writes the standalone physical image. Inspecting
an old measurement recompiles it with current defaults, while replaying
the image preserves its stored tables. In Python,
`proofline.compile_constraints(report["profile"])` compiles the measurement;
`proofline.compile_constraints(report["constraints"])` reopens the image.
