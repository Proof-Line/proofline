# Live compiler: paying for physical selection once per repeating program

2026-12-27 · base 58a6fe3 versus working tree with Constraint IR, release build 3.

The native [engine](../../cpp/src/application/engine.cpp) groups sites by
workload. An immutable fitted program and portfolio can be reused within one
workload, dtype, device, backend and semantics. Remember one successful
template per kernel family. Compare the entire original program, including
signed zero, typed inputs, transpose flags, normalized shape and launch geometry.
Every occurrence keeps a distinct dispatch object, site name, fallback and
statistics. The [live journey](../../tests/specialization/test_dispatch.py)
also checks that independent shape-admission counters survive launcher sharing.
A hardware miss does not become an offer, even when supplied timings favor
it. The [kernel replay](../../tests/specialization/test_source_backend.py)
runs a constrained GEMM in the Triton interpreter using one profiled and two
unseen row counts.

## Cost of fitting and reuse

CPython 3.13.15, Ubuntu 24.04 under Microsoft hypervisor, i9-12900H, CPU 3
affinity, g++ 13.3.0 -O3 -DNDEBUG, release extension. Each column gives
median CPU time per native `engine.Engine.compile` call through pybind11.
Measure the completed compile and discard its result; exclude imports, target
and workload construction, Python bytecode compilation and GPU execution.
Each version produced one variant portfolio per site; generated Python was
checked with `compile` once before timing. Source sizes are bytes of ASCII.

| Workload | 58a6fe3 | Fitted + sharing | Source bytes, old → new |
|---|---:|---:|---:|
| One matrix product | 10.15 µs | 10.76 µs | 19,478 → 19,465 |
| 128 distinct pointwise programs | 1,065.56 µs | 1,103.58 µs | 253,935 → 253,935 |
| 32 mixed layers, interleaved in one workload | 1,152.37 µs | 414.87 µs | 273,289 → 84,929 |
| 32 mixed layers, four workload groups | 1,130.65 µs | 397.07 µs | 273,385 → 85,025 |

The first integrated implementation fitted each site separately. On the
four-workload case it took 1,219 µs versus 1,143 µs for a paired base run.
The final path avoids both repeated fitting and duplicate source definitions.
First-time physical selection costs about 0.3–0.6 µs per unique site on these
cases. Interleaving and separate workload grouping yielded similar gains when
the same operator repeats. The experiment measures compiler throughput on
synthetic sites, not inference speed or a universal benefit from reuse.

## Reproduction

Load each build's `_native` extension directly in a fresh process with
`importlib.util.spec_from_file_location`, `python -I -S`. Alternate the order
of the two processes for 12 pairs per workload. Disable cyclic GC, warm up
with 12 calls, time 11 groups of 15 calls using `time.process_time_ns`
(512 calls per group for the singleton). Take the median of the per-process
medians. Median paired new/base ratios and IQR for rows above: 1.081
[1.040,1.113], 1.037 [0.999,1.060], 0.358 [0.349,0.362], 0.354
[0.346,0.361]. Setup:

```python
# native is the extension module installed for the respective version.
from typing import Any
kernel: Any = native.emission.KernelProgram
block: tuple[Any, ...] = (
    kernel("rmsnorm", 2, [], epsilon=1e-5, bias=True),
    kernel("gemm", 2, [("relu", [0], None)]),
    kernel("softmax", 1, []),
    kernel("pointwise", 2, [("silu", [0], None), ("mul", [2, 1], None)]),
)
target: Any = (native.constraints.builtin_constraints("h100")
               if hasattr(native, "constraints") else native.profile.builtin_target("h100"))
engine: Any = native.engine.Engine(target)
sites: list[tuple[str, Any, int]] = [
    (f"op_{layer}_{i}", op, i) for layer in range(32) for i, op in enumerate(block)
]
workloads: list[Any] = [native.engine.Workload([
    native.specialization.Scenario([batch, width], prob, 12, 8)
    for batch, prob in ((1, 6), (8, 3), (128, 1))], 0.1, 0, 1, 8, 4)
    for width in (4096, 4096, 2048, 11008)]
# Interleaved: assign workload 0 to all sites. Singleton: sites[1:2].
# Distinct: replace all 128 sites by (f"op_{i}", kernel("pointwise", 1,
# [("constant", [], i / 128), ("add", [0, 1], None), ("relu", [2], None)]), 0).
engine.compile(sites, workloads, "triton", "bf16", "numerical", "hybrid", True)
```
