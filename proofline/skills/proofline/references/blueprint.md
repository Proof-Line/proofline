# Explain fusion boundaries and backward work

Choose `blueprint` when the question is **where to cut the graph**:
which values cross kernels, which operations can run together and which
activations backward needs. Replace the small projection with the user's
actual module and its input signature.

```sh
proofline blueprint 'torch.nn:Linear(128,64)' --input 32,128 \
  --gpu h100 --dtype fp32 --backward --mem-budget-mb 1 --json
```

For inference, omit the backward and budget flags. `--backward` implies
training mode unless `--eval` is explicit. `--train` alone models the
training forward pass.

- Compare `n_ops_unfused` with `n_kernels_fused`. Read `kernels` and
  `cut_edges` to identify the actual data crossing each boundary.
  Compare `HBM_unfused_MB` and `HBM_fused_MB` with `est_speedup_x`;
  lower traffic can leave another resource limiting latency.
- For training, inspect `backward_kernels`, `saved_activations` and
  `training_step_summary`. Report `saved_activations_planned_mb`,
  `memory_budget_exceeded` and `recompute_extra_gflop` together. The
  activation budget is in decimal MB, separate from total device memory.

The blueprint describes a partition. Use `proofline skill training` to
materialize checkpoint decisions in editable Python; that planner operates
on eligible source blocks.

## Partition a saved program

The two images below keep operands, target, and workload independently
replaceable. The last command needs only the JSON files.

```sh
proofline source compile examples/source_ir -o build/projection.json
proofline constraints --gpu h100 -o build/h100.json
proofline blueprint --from ir build/projection.json --entry Projection \
  --input x=B,T,16:bf16 --batch-size 2 --prompt-len 128 \
  --constraints build/h100.json --dtype bf16 --backward \
  --mem-budget-mb 0.05 --emit-tensorlean --html build/plan.html --json
```

Supply one `--input` for each free tensor, `--member` for unresolved model
state, and `--bind` for constructor or dimension values. For decoder images
from `source compile --from llm`, select a prompt and total context with
`--prompt-len` and `--context-len`. In Python, keep a `SemanticInput` and
reuse it with `plan_fusion_blueprint(subject, gpu=constraints, dtype="bf16",
batch_size=2, prompt_len=128, eval_mode=False, include_backward=True)`.
For `proofline_blueprint` via MCP, send the image (or its `program`) as
`target`, an `inputs` mapping for free tensors, and the machine object as
`constraints`. Reserve `input_spec` for live selectors.

Match `semantic_revision` and `constraint_revision` across queries and
record the entry, shape bindings and workload alongside them. An eval-cache
entry marked `bind-at-weight-load` describes a planned precomputation;
the runtime must attach the loaded tensor versions to the invalidation key.
