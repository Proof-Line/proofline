# Physical retargeting of a stored source program

2026-12-27 · main 58a6fe3, CPython 3.13 checkout environment. The installed extension at investigation time predates the training change; numbers below are discovery observations, not golden test values.

- [Image and Request](../cpp/include/proofline/application/source.hpp): retain the original definitions in `source::Image.program` (a `semantics::Program`), together with source maps and declarations. The frontend serializes them via [source_report](../cpp/python/application/source_report.cpp). Loading an IR, linking several separately compiled images, importing a model spec or a captured trace all converge on the same [application](../cpp/src/application/source.cpp). Reuse this IR; attaching target facts here would duplicate the environment and make a target switch invalidate the model.
- [Revision::query](../cpp/src/application/source.cpp) caches the last two requests. Link reuse depends on `LinkRequest`; full reuse depends on request equality, including settings and the effective target. A retarget must reuse image and linkage while recomputing dependent prices and decisions. A physical revision must cover effective architecture facts, including changes under the same preset name. The selector alone is insufficient. New output destinations are publication concerns. A detached study has analysis and alternatives; producing files needs the matching source checkout.
- At this baseline [the CLI](../proofline/cli.py) binds an invocation configuration, yet [source options](../cpp/python/application/source_options.cpp) use `builtin_target` and [from_profile](../cpp/src/transformation/machine_plan.cpp) uses built-in architecture and format alias catalogs. [The shared frontend](../proofline/source.py) serves CLI and SDK. Carry effective profile, architecture and aliases through the same projection, preserving local format conversion, eager/graph pricing, explicit profile overrides, vendor, placement and the open targetless path. An explicit target must work on a worker that has neither GPU nor torch.
- [Example exercising publication](../tests/source/test_machine.py), [session reuse](../tests/source/test_source_incremental.py), [detached IR and CLI](../tests/source/test_source_export_cli.py), [inferred dtype and profile overlays](../tests/source/test_source_target_options.py).

## Concrete discriminating probe

A deterministic four-axis sweep using dimensions 64 through 4096 in powers of two found this portable example. The two predicted orders differ by more than 14% relative to the alternative in both environments. These are modeled costs, not measurements.

```python
from typing import Any
from proofline.source import from_ir, from_spec

image: dict[str, Any] = from_spec({
    "name": "proj",
    "inputs": {"x": [4096,128], "a": [128,64], "b": [64,128]},
    "nodes": [
        {"name": "xa", "op": "matmul", "inputs": ["x","a"]},
        {"name": "y", "op": "matmul", "inputs": ["xa","b"]},
    ],
    "outputs": ["y"],
})
for overlay in ({}, {"BW": 1e12}):
    report: dict[str, Any] = from_ir(
        image, stage="optimize", gpu="h100", backend="torch",
        semantics="algebraic", profile=overlay,
    )
    assert report["program"] == image["program"]
    print(report["optimization"]["functions"][0]["decisions"][0]["selected"])
```

H100 chose original `(x @ a) @ b` (4.52408 vs 5.32929 µs); setting BW=1e12 chose tiled `x @ (a @ b)` (7.29984 vs 8.35699 µs). The frontend equivalence check should compare the latter with a device catalog overlay extending h100 at the same bandwidth, then apply both choices to a real checkout and compare the emitted products. At baseline `use_config('examples/lab.toml')` with `gpu='lab_h100'` instead raised `Unknown built-in target`.

## Integrated behavior and cost (2026-12-27, main + Constraint IR)

[Static integration journeys](../tests/source/test_constraint_ir.py) exercise a true patch,
same-selector retargeting and equal-value replay. A session binds SI resources and
resolved architecture once per environment. The control plane keeps the selector
and overlay spellings for display. Native request equality compares physical
values and effective query terms; only the workload and semantic definitions
control linkage. The saved program retains even a caller-defined precision
spelling while the workload binding resolves executable floating formats.

The [physical check](../cpp/src/transformation/graph_fusion_composition.cpp)
runs on each generated allocation *before* weighting visits and receiver counts.
With a frozen FP32 1024×1024 projection and a SiLU epilogue, a 4 MiB transpose
snapshot wins a paired observation at 8 MiB usable VRAM. A 1 MiB target used to
install it too. Here a stale pin retains the original with both sizes in the
reason, and fresh selection can use a generated epilogue without the snapshot.
Explicitly allocated device intermediates also count when the consumer is a
library. Library workspace forecasts, host spill and unified storage have
different semantics. The [deployment portfolio](../cpp/src/transformation/deployment_portfolio.cpp)
is a user-budget ledger including baseline arms, modeled library workspace,
measured totals and multiple possible devices. Its total is not an allocation
on one device.

**Timing.** CPython 3.13.15, GCC 13 Release (-O3), Linux x86-64 on i9-12900H
under WSL. Run main 58a6fe3 and integrated tree in separate resident workers
with isolated Python (-I -S), each pinned to the same logical CPU (4) and loading
its matching build-tree extension. The timed operation includes rereading files,
preparing options, session lookup or replan, and materializing the full report
in Python. Use `compile_files(Path("examples/source_ir").resolve(), stage="optimize",
session=session, entry="Projection", inputs={"x": [256,16]}, backend="torch",
semantics="algebraic", gpu=selector)`. Keep one session per case. For pinned
cases replace the selector by `constraints=compile_constraints(selector)` prepared
before timing. Warm 24 invocations per case. Alternate through the devices
listed; with a third device, linkage is warm and both cached plans turn over.
Measure 64 paired windows, randomizing the sequence of cases and worker order
per case (seed 4200), 72 complete queries per window for warm plans or 36 for
replanning. The table gives median wall µs per query and the median of
within-window ratios; the latter need not equal the ratio of separate medians.

| Targets | Baseline µs | Selector µs | Paired change | Pinned µs | Paired change |
|---|---:|---:|---:|---:|---:|
| H100 | 221.3 | 222.2 | +1.0% | 219.7 | -1.3% |
| H100/A100 | 225.1 | 224.7 | +0.7% | 221.9 | -1.0% |
| H100/A100/V100 | 482.7 | 483.9 | -0.3% | 478.5 | +0.0% |
| Structural (no physical target) | 187.2 | 198.3 | +5.5% | — | — |

Initial runs repeatedly resolving Python preset selectors and processing an empty
overlay showed roughly 12% paired overhead on one warm preset. Cache exact preset
selection in its configuration, keep live file selectors fresh, and apply an overlay
only when present. The structural case includes consulting the active configuration
for a user-supplied physical default. Its full report matched the baseline.
These figures describe host query cost rather than generated GPU timing.
