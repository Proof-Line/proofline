# Decide between launch changes and kernel synthesis

Use `forge launch` to decide where to spend optimization effort. Supply
the **per-kernel** execution floor in microseconds, excluding host launch
overhead. This example models eight equal kernels:

```bash
proofline forge launch --exec-us 1 --kernels 8 --gpu h100 --json
```

Here `kernel_exec_floor_us` is 8 for the chain. Check
`kernel_vs_launch_roi.priority_verdict`, then compare `recommended_regime`
and `recommended_wall_us` with feasible entries in `regimes`. Include
`--dynamic-shapes` or `--host-sync` when applicable: capture eligibility
can change the ranking. These are predictions.

For an individual operator, generate a starting implementation in a
fresh directory:

```bash
proofline forge scaffold gemm --m 2048 --n 32 --k 32 --gpu h100 --dtype bf16 --backend triton --out proj.py --json
```

To reuse a [compiled physical environment](constraints.md), replace
`--gpu h100` with `--constraints build/target.json`. Inspect `status` and
`constraint_revision`. An `unplaced` result includes rejection counts;
`code` and `launch_plan` are null. With `--out` the command leaves the
destination untouched and exits 1. A report-only query exits 0.

For a scheduled result inspect `static_audit`, `schedule_summary` and `falsification_checklist`.
Parsing the generated source and estimating shared memory establish only
static properties. Compile it with the target backend, compare outputs
against a trusted reference including boundary shapes, then benchmark
with matching launch conditions. Use `proofline skill autoopt` to track
multiple measured candidates.

Choose `forge fx-codegen` for a traceable PyTorch inference graph.
For a live module, inspect `capture` first: even `--no-verify-cpu` requires
a checked eager-to-FX sample. `cpu_semantic_parity` checks a PyTorch
simulation, not the generated entry. Inspect `basis`, `checked_calls` and
`first_failure`; missing writes or random draws can fail with zero output
error. Compare `run_fused_module` separately
with the evaluation-mode original at the intended input and state bindings.
A stitched group can fall back to PyTorch at call time, including on
changed broadcast shapes, mixed operand dtypes, layouts, AD or autocast.
Use the standalone launcher to require its specific kernel; it rejects a
domain miss instead. A planned `sample_dispatch` is not a record of execution.
Pass the live model in evaluation mode: hooks, changed module options or
broken ties make the entry delegate to the original before any group runs.
Passing a state mapping requests graph replay, not the original Python call.

For a trusted local model and Triton installation, request actual execution
with `pl.lower_fx_module_to_triton(model, x, check_entry=pl.ObservationContract())`.
Read `generated_execution.kind` and `details`: compare `entry_matched` with
`all_kernels_exercised`, inspect per-call `routes`, actual `kernel_calls`,
`entry_exceptions` and `first_failure`.
A framework-only pass leaves kernel parity unknown. A
`triton_cpu_interpreter` sample is not a GPU result or deployment authority.

For editable model source preserving Python branches, read `proofline skill compile`.
For hand-tuned multi-vendor / multi-generation CUDA, HIP, Metal, or TPU
micro-kernels (`forge microkernel` and `forge audit-kernel`), read
`proofline skill microkernel`.

## Derive a scaffold from the program

Use the projection in `proofline skill paired`:

```sh
proofline forge scaffold gemm --ir model.json --entry Projection --input x=256,128:bf16 \
  --region 0 --constraints gpu.json --dtype bf16 --backend triton --json
```

`forge launch` and `forge iterate` accept `--ir` to price the chain from
its sites. `forge fx-codegen --from ir FILE` instead lowers a whole
tensor entry. Keep generated estimates separate from benchmark evidence.
