# Reuse a captured program and bind live weights

Use the library when the caller already has a module, needs Python-only
arguments, or wants to compare several devices without recapturing. For
this example use `Block` from `proofline skill compile`.

```python
import torch
import proofline as pl
from model import Block

model = Block().eval()
x = torch.ones(256, 16)
program = pl.capture(model, x, target="h100")
print(program.analyze()["trace_assumptions"])
print([r["binding"] for r in program.sweep(["h100", "h200"])])
plan = program.optimize(backend="triton", specialize="hybrid")
print(plan.plan_id, plan.explain()["decisions"])
optimized = plan.compile()
with torch.no_grad():
    for value in (x, -x, x[:17]):
        torch.testing.assert_close(optimized(value), model(value))
plan.export("generated", patch="model.patch")
```

Check `program.has_source` before requesting edits on interactive or
generated modules. Analysis works on captured operations; publication
needs editable source. After modifying an original file, build a fresh
plan. For source edits alone use `pl.plan_source(model, x, gpu="h100")`.

The live view shares parameters and buffers with its model. Use separate
instances loaded from the same checkpoint to compare mutable training
steps. A single `pl.Engine("h100", "fp32")` can capture many models under
one policy snapshot. For multi-device serving use
`pl.Engine("8xh200").fit("deepseek-v3", quant="fp8")`.

## Capture one path and reopen it elsewhere

Use `layer.py`, `model.json` and `gpu.json` from `proofline skill paired`.
The check and sweep below reuse the observation. Writing its document
only matters for transfer to another process.

```python
import json
from pathlib import Path
import proofline as pl

study = pl.Engine(Path("gpu.json"), dtype="bf16")
capture = study.capture("layer.py:Projection", (256, 128))
observed = capture.semantic
print(study.check(observed).payload()["W_GFLOP"])
print([r["T_stage_fwd_us"] for r in capture.sweep(["h100", "h200"])])
Path("observed.json").write_text(json.dumps(observed.document), encoding="utf-8")
```

Copy `observed.json` and `gpu.json` to a worker and run:

```sh
proofline check --from ir observed.json --constraints gpu.json --dtype bf16 --json
```

Use a complete observation. Partial traces provide prefix diagnostics.
For source edits instead, bind the original definitions with
`plan = capture.optimize(source_ir=Path("model.json"))`. Inspect
`plan.source_plan` for the native decision and `plan.explain()` for the
edits the host can realize. The live capture supplies the checkout and
parameters; a saved observation describes only the sampled computation.

## Reuse a saved model without a live module

With the two files from `proofline skill paired`:

```python
from pathlib import Path
import proofline as pl

engine = pl.Engine(Path("gpu.json"), dtype="bf16")
model = pl.SemanticInput(Path("model.json"), entry="Projection")
small = model.bind(inputs={"x": {"shape": [256, 128], "dtype": "bf16"}})
large = small.bind(inputs={"x": {"shape": [512, 128], "dtype": "bf16"}})
for query in (small, large):
    print(query.revision, query.binding_revision)
    print(engine.check(query).payload()["W_GFLOP"])
    print(engine.schedule(query, family="gemm", region=0)["region"])
```

Inspect `small.sites()` for invocation IDs and dependencies. Rebinding
keeps the original definitions. Reserve `engine.solve(..., inputs=...)`
for numeric resource axes; bind tensors on the semantic input first.
