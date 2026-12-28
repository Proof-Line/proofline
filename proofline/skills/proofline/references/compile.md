# Export editable PyTorch source or a Git patch

For a checkout without a live factory, use `proofline skill source` to
export a project or patch directly from Python files.

Use the author's file and constructor from the project root. For a minimal
example, save this as `model.py` in a scratch directory:

```python
import torch
from torch import nn

class Block(nn.Module):
    def forward(self, x):
        if x.sum().item() > 0:
            return torch.relu(x + 1.0) * x
        return torch.relu(-x) * x
```

```sh
proofline compile model.py:Block --input 256,16 --gpu h100 --dtype fp32 \
  --backend triton --specialize hybrid --semantics exact \
  --output out --emit-patch block.patch --json > export.json
git apply --check block.patch
python out/validation.py --device cpu
```

Either output flag works alone. Select a fresh directory for an edited
package. The original source stays in place. The package imports with
PyTorch and the model's dependencies; Proofline is a build-time tool.

- Choose `python` for portable rewrites, `triton` or `cuda` for guarded
  accelerator code. `exact` preserves the admitted numerical contract.
  Use `algebraic` for reassociation or `numerical` for additional
  approximations only when the user's tolerance permits them.
- Inspect `decisions` by `source`, `line`, `status` and `reason`. A
  successful export may retain the reference implementation. Check
  `patch_changed` before applying a diff. Return the `plan_id` and paths.
- Both branches remain live. Exercise the predicate both ways; see
  `proofline skill replay` for real inputs and measurements or
  `proofline skill dispatch` to interpret kernel choices.

## Compile a saved projection

With `model.json` and `gpu.json` from `proofline skill paired`:

```bash
proofline compile --from ir model.json --entry Projection --input x=256,128:bf16 \
  --constraints gpu.json --dtype bf16 --backend triton --emit-kernels kernels --json
```

Read `kernels/kernels.json` for site assignments and generated files.
For a detached tensor package use `--backend python --emit-source OUT`
and supply state at execution. To edit the original implementation use
`--project-root DIR` with the matching checkout and `--emit-source OUT`
or `--emit-patch FILE`. Decoder dialect images supply kernel geometry;
use the author's tensor source for editable Python.

## Attach saved definitions to a live selector

With the matching `layer.py` from `proofline skill paired`, run:

```bash
proofline compile layer.py:Projection --source-ir model.json --constraints gpu.json \
  --input 256,128:bf16 --dtype bf16 --emit-patch layer.patch --json
```

`--source-ir` checks the definitions against the checkout and binds live
state. Use `--from ir` instead when the image itself is the target.
When comparing matrix-chain decisions, match `--chain-objective` as well:
the selector defaults to `work`, the detached query to `target`.
The one-product control can yield an empty patch: check `patch_changed` before applying it.
