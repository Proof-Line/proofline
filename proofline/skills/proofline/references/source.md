# Optimize a Python project and export a copy or Git patch

Use **files or directories** rather than a factory selector. CPython parses
the files; the native compiler resolves the graph and edits the original
source ranges. The build host needs neither PyTorch nor the model's imports.
Run this example from a checkout containing `src/network.py` with class
`Net` and input `x`:

```sh
proofline source index src --root src --diagnostics
proofline source optimize src --root src --project-root . --entry network.Net \
  --input x=256,512:fp32 --semantics algebraic --emit-source ../optimized \
  --emit-patch ../model.patch -o ../plan.json
```

`--root` resolves imports. `--project-root` defines the asset tree and
patch paths. Either export flag works alone. Inspect `deployment.files`
and `deployment.changes`; if the patch is nonempty, use
`git apply --check ../model.patch` from the project root. Run the new
copy with the model's usual dependencies and tests.

## Choose the workload

- Choose `--entry` from the indexed symbols. Match the method signature:
  repeat `--input` for more tensors. Use `--bind B=8` for symbolic axes or
  `--member Net.W=512,64:fp32` for a member shape. `exact` is the default.
  `algebraic` permits reassociation; `numerical` admits further substitutions.
- For inference use `--inference` or `--frozen` for stable weights. For
  training use `--training` to consider activation recomputation. Use
  `--backend torch` for framework operations, `inductor` when the user
  will compile the result, or `triton` / `cuda` for explicit kernel choices.
- For generation, supply the forward entry and **prompt** shape. Add
  `--decode-steps 16` to price 16 new tokens; this implies inference.
  With algebraic or numerical semantics, inspect `decode_cache` under
  `deployment.decisions`: compare prefix replay, request-local K/V and
  CUDA graph replay. The author's generation call sets the actual length.
  `row_demand` narrows work within a forward; `spatial_tile` can split
  convolutional images into batches or overlapping strips.
- Select `--objective memory` to prefer lower peak storage even with more
  work. Use `--memory-budget 8MiB` with the default latency objective to
  favor speed within the budget. Here a bare number means **bytes**.
  The allowance covers extra persistent storage, workspaces and saved
  activations beyond common model weights, inputs and outputs.
- Use `--gpu h100` for model estimates or `--profile device.json` for
  observations keyed by decision site and alternative name. Record paired
  `measurements` in microseconds and `peak_measurements` in bytes. Inspect
  the selected alternative, reason, peak and feasibility. A missing peak
  is unknown; measure total process memory separately.
- For calibrated whole-model alternatives, set `profile.programs` to a map
  from name to `{us, peak_bytes, recipe}` including `original`. Each recipe
  supplies its local `objective`, `memory_budget` or `choices`. The caller's
  budget now compares complete measured peaks. Inspect `deployment.program`
  for that decision, then `deployment.decisions` for the reproduced edits.
  Keep the workload, backend and peak measurement baseline the same.

## Reuse the same definitions

In Python, create one `SourceSession()` from `proofline.source` and pass
`session=session` to `compile_files` while varying objectives or profiles.
`session.stats` reports syntax, image and link reuse. Across processes,
save the definitions:

```sh
proofline source compile src --root src -o build/model.json
proofline source link --from ir build/model.json --entry network.Net
proofline source analyze --from ir build/model.json --entry network.Net --input x=B,S,512:bf16 --bind B=1 --bind S=256
proofline source optimize --from ir build/model.json --entry network.Net --input x=256,512:fp32 --semantics algebraic --json
```

`--library` on compile exports free functions for calls from other units.
Pass all units after `--from ir`; compile an inheritance family together
so its ancestry is visible at discovery. Reattach the matching checkout
with `--root src --project-root .` when exporting from this saved image.

- `classes[].source` includes decorators. Locations use one-based lines and
  zero-based UTF-8 byte columns; ends are exclusive. Dynamic bases are skipped.
- `program` is the reusable definition graph. `linkage.calls` identifies each
  call by caller and instruction ID. A function has one body.
- `analysis.sites` gives conditional work per operation. Keep symbolic or
  unknown work distinct from zero. Avoid adding mutually exclusive paths.
- `optimization.functions` records edits, inline origins, transformed
  instructions and GPU launch candidates. Work counts and candidate groups
  are distinct from timings. Read `deployment.decisions` for source choices.

Use `proofline skill paired` to reuse a saved program beyond the source
compiler, from costing to kernel selection. Use `proofline skill compile`
for a package with a validation harness from a live framework target.

To compile a deployment model from a preset or HF configuration, run
`proofline source compile --from llm llama3-8b -o build/model.json`.
See `proofline skill fit` for pairing the result with a saved Constraint IR.

## Reopen interchange models without the original weight files

```sh
proofline source compile --from onnx model.onnx -o graph.json
proofline source compile --from gguf model.gguf -o packed.json
proofline constraints --gpu h100 -o h100.json
proofline check --from ir graph.json --constraints h100.json --dtype fp16
proofline check --from ir packed.json --constraints h100.json --gen-len 128 --advise
```

ONNX preserves typed graph ports, parameter declarations, operator edges and
the resolved cost recipes used by these operators, including private rules.
Bind named dimensions with
`--bind`. GGUF preserves per-tensor block geometry, KV layout and metadata used to price
the packed model. Set batch, prompt and generation lengths at query time.
The images support cost analysis, not execution with the original weights.
