# Replay one workload on a saved machine

A direct call and a replay use the same evaluator. Choose what to capture:

- **One execution:** check a factory on example inputs or save the
  sampled path via `proofline skill python`. This fixes the branch and shapes.
- **Definitions:** compile Python files to preserve other branches, then
  bind a shape each time you ask a question. Use this for editable source.
- **One operation:** supply dimensions to `schedule` or select a call in a
  larger program. Both forms ask for a tile for that operation.

Start in an empty directory. Save this projection as `layer.py`:

```python
import torch
from torch import nn

class Projection(nn.Module):
    def __init__(self):
        super().__init__()
        self.weight = nn.Parameter(torch.ones(128, 64))

    def forward(self, x):
        return x @ self.weight
```

```sh
proofline source compile layer.py -o model.json
proofline constraints --gpu h100 -o gpu.json
```

Copy just `model.json` (Semantic IR) and `gpu.json` (Constraint IR) to
the analysis host. The first file describes what runs. The second pins
device rates, capacity, instruction choices and format aliases. Choose
the input, arithmetic and objective on that host:

```sh
proofline check --from ir model.json --entry Projection --input x=256,128:bf16 \
  --constraints gpu.json --dtype bf16 --json
proofline solve --from ir model.json --entry Projection --input x=256,128:bf16 \
  --constraints gpu.json --dtype bf16 --json
proofline schedule gemm --ir model.json --entry Projection --input x=256,128:bf16 \
  --constraints gpu.json --dtype bf16 --region 0 --json
```

The check and solve should agree on 4,194,304 FLOPs: compare
`W_GFLOP * 1e9` with `rows[0].metrics.demand_compute`. The schedule's
`region.dimensions` should have M=256, N=64 and K=128. Compare
`semantic_revision`, `binding_revision` and `constraint_revision` across
reports. A graph bound and the cost of a selected implementation can differ.

## Ask the same question directly

On the original host with PyTorch installed, check the factory. For
scheduling, pass the matrix geometry directly instead of selecting site 0:

```sh
proofline check layer.py:Projection --input 256,128 --dtype bf16 --constraints gpu.json --json
proofline schedule gemm --m 256 --k 128 --n 64 --batch 1 --dtype bf16 --gpu h100 --json
```

With the same H100 profile, compare `constraint_revision`, `W_GFLOP` and
`Q_fused_MB` on the checks, and `problem` and `best_schedule` on the
schedules. A trace and source definitions can describe the same work with
different semantic revisions. A shape alone carries no model identity.

## Change one fact

- For a model argument use `--from ir FILE`; for an operation selected
  from the graph use `--ir FILE`. Repeat `--input` for named tensors,
  `--member` for member layouts and `--bind` for symbolic dimensions.
  Where supported, set B, T and S using `--batch-size`, `--prompt-len`
  and `--context-len`: new tokens T can be fewer than full context S.
- Change only `--constraints` to retarget. Change an input to specialize.
  Keep one price and replica count per offer. For distributed studies use
  `proofline skill cluster`; a site image also pins fabric and storage.
- For kernel alternatives see `proofline skill discover`, `pareto`,
  `forge` and `autoopt`. For whole-model decisions see `blueprint`,
  `optimize`, `compile` and `autoloop`. A site ID identifies an invocation,
  not a weight allocation: a shared tensor can be read multiple times.
- Use `proofline skill bench` to measure a live implementation, then
  `proofline skill gap` to replay the evidence. A physical image models
  the target; runtime samples describe the actual execution host.
