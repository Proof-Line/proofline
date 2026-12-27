# Live compiler: paying for physical selection once per repeating program

2026-12-27 · base 58a6fe3 versus working tree with Constraint IR, release build 3.

The native [engine](../../cpp/src/application/engine.cpp) groups sites by
workload. An immutable fitted program and portfolio can be reused within one
workload, dtype, device, backend and semantics. Remember one successful
template per kernel family (per family and output opcode in the derived
domain implementation below). Compare the entire original program, including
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

## Physical domain queries (from a456365)

The [source adapter](../../proofline/compiler/specialization/capture.py)
records logical output columns from tensor examples and registered weight
shapes. A [scenario](../../cpp/include/proofline/transformation/specialization.hpp)
can override this input, independently of its left shape. The dispatcher
can inspect only that left key. Two right widths behind the same key
contribute to one portfolio decision, while the runtime still checks each
right operand. Oversized calls pay for the reference. They contribute no
opportunity to deploy a generated kernel, even if an observation claims
savings. See [the numerical example](../../cpp/tests/transformation/specialization.cpp).

Separate three sharing opportunities:

1. The [launch cache](../../cpp/src/transformation/launch_cache.hpp) belongs
   to one compile request. Distinct supported epilogues can share the same
   physical optimization under the same observations and target.
2. Only equivalent programs share emitted launchers and portfolios, and
   only under the same workload. Keep one slot per family and final opcode:
   this captures alternating activations with bounded metadata. Verify all
   original fields before sharing, including signed zeros.
3. Measured pairs already price both paths. Apply physical guards first,
   then skip the cold model for these observations. Preserve the existing
   modeled-price and uncertainty treatment of partial observations.

Development probe · 2026-12-27 · native C++23, g++ 13.3 -O3, CPU 3 on
the system above, H100 catalog, BF16 Triton, numerical semantics, AOT
with a dynamic tail. One workload has (M,K,N) = (M,4096,4096) with M
in {1,8,128}, weights 6:3:1 and synthetic paired reference/kernel times
12/8 µs to retain all sites. Emit 32 named GEMMs alternating one-operation
ReLU, SiLU, GELU, sigmoid epilogues. Count and rank the same 10,295
physical candidates. Median of nine groups of four host compilation calls:

| Version tested | Host compile time | Generated bytes |
|---|---:|---:|
| Derived geometry per program | 135.69 ms | 98,349 |
| Query-local geometry reuse | 4.56 ms | 98,349 |
| Also reuse identical launchers across alternating epilogues | 4.55 ms | 39,296 |

This isolates the sharing decision during development; the cost model can
change separately. In a second probe of `plan_specializations` alone (same
three left shapes, FP16, 10 µs launch, Hybrid dynamic, H100, 0.1 µs
dispatch), skipping the unused cold model for paired rows reduced median
time from 2.562 to 0.711 µs for a GEMM + SiLU and from 2.165 to 0.732 µs
for a pointwise SiLU × operand. Medians over three processes each timing 21
groups of 4,000 calls; expected times all remained 8.1 µs. These are host
planner measurements, separate from the synthetic kernel timings.

### Integration result (2026-12-27, release build D5)

The final production path also shares pointwise geometry by backend and
effective occupancy limits. This is possible because pointwise ranking
is per SM, independently of the size of the outer grid. Reduction launches
still depend on the row population. Identical portfolios reference their
owning dispatcher through [for_site](../../proofline/compiler/specialization/_dispatch.py);
the launcher and immutable buckets are shared while counters, locks, admission
history and mutable exact-shape maps remain site-local.

Using the same host and extension setup as above, compare a456365 and D5
with seven alternating process pairs. Each process performs 12 warmups
and takes the median of seven groups of 12 calls (128 calls for the single
GEMM, three calls for the 32 alternating epilogues). For the latter, use
the four epilogues above with workload index 1, `op_{i}` symbols and
the same left-only samples as the other Python workloads.

| Workload | a456365 CPU µs | D5 CPU µs | Source bytes | Paired ratio IQR |
|---|---:|---:|---:|---:|
| One open-width GEMM | 11.37 | 109.53 | 19,465 → 19,892 | 9.24–10.39 |
| 128 distinct pointwise programs | 1,116.97 | 956.68 | 253,935 → 253,609 | 0.84–0.91 |
| 32 mixed layers, interleaved | 426.37 | 232.44 | 84,929 → 32,072 | 0.53–0.57 |
| 32 mixed layers, four workloads | 411.01 | 231.03 | 85,025 → 32,075 | 0.51–0.58 |
| 32 alternating GEMM epilogues | 288.20 | 151.43 | 96,909 → 28,662 | 0.50–0.54 |

The singleton spends about 98 µs more to derive and score a domain of
10,699 legal choices instead of fitting a preferred geometry. This is
compiler time once per unique study. Input changes can reopen the search.
The query-local cache amortizes that work across repeated launches.
The count changed from the earlier development probe with the allocation
model; the two tables describe different versions and workloads.

Two paired intermediate comparisons explain the savings:

- D4 → D5, 128 distinct pointwise expressions: 1,252 → 994 µs with identical
  253,609-byte output (paired new/old median 0.786, IQR 0.763–0.831).
- D3 → D4, four-workload helper 84,178 → 32,075 bytes: median CPython
  `compile` cost 15.42 → 5.16 ms, executing the resulting module code
  0.37 → 0.47 ms. These are 19 fresh module dictionaries per version
  after importing torch, timing the two operations separately with cyclic
  GC disabled, collecting garbage between iterations, and checking all
  128 entries in `_SITES`. This measures startup, not invocation latency.

### Register-aware integration (D7, 2026-12-27 12:06 UTC)

Repeat the D5 protocol on CPU 3 with a456365 and D7. All five workloads
emitted the same source byte counts as D5 for the ordinary H100 profile.
The per-site register directives only affect a tighter machine or query.
These are process CPU medians in µs (paired ratio IQR), not device times.

| Workload | a456365 | D7 | Paired D7/base IQR |
|---|---:|---:|---:|
| One open-width GEMM | 11.98 | 118.51 | 9.39–10.67 |
| 128 distinct pointwise programs | 1445.43 | 1238.73 | 0.81–0.94 |
| 32 mixed layers, interleaved | 483.49 | 286.39 | 0.53–0.65 |
| 32 mixed layers, four workloads | 468.85 | 287.23 | 0.53–0.67 |
| 32 alternating GEMM epilogues | 332.58 | 180.59 | 0.50–0.59 |

### Live row domains (D16 → D17, 2026-12-27)

[Capture](../../proofline/compiler/specialization/capture_expression.py)
distinguishes a literal suffix, where every axis is invariant, from a
live suffix, where only its rank is invariant. For `x.shape[-2:]` the
rank is present in the expression. For `w.shape` the rank comes from
the observed affine operand. The [dispatcher](../../proofline/compiler/specialization/_dispatch.py)
checks rank and every affine axis at each call. If `w` changes rank it
may request a different reduction, even for an identical input shape.
The semantic key in a live decision is `normalized_shape` or
`dynamic_axes`. Both can agree on the same initial physical tile.

The [engine](../../cpp/src/application/engine.cpp) caches one sample
projection per workload and suffix rank. Products and one-axis vectors
retain dedicated slots. The original shape remains the dispatch key;
only the launch study sees the flattened (rows, width). The cold
[price](../../cpp/src/transformation/specialization.cpp) uses the same
`row_resources` contract as the launcher. Each input scan repeats the
residual expression and its data reads. The affine reads and output
store occur once. Paired timings continue to override that prior. The
[native scenario](../../cpp/tests/transformation/specialization.cpp)
compares two feasible chunk sizes at identical logical work.

Implicit RMSNorm epsilon is semantic state: [PyTorch 2.6](https://github.com/pytorch/pytorch/blob/v2.6.0/aten/src/ATen/native/layer_norm.cpp#L266-L276)
uses storage precision while [PyTorch 2.7](https://github.com/pytorch/pytorch/blob/v2.7.0/aten/src/ATen/native/layer_norm.cpp#L278-L287)
and [2.11](https://docs.pytorch.org/docs/2.11/generated/torch.nn.RMSNorm.html)
use FP32 for FP16/BF16 inputs. Capture resolves the modern default as
2^-23. A version-boundary replay takes the original call. A supplied
epsilon remains independent of this distinction.

**Replay and compile timing (D17 working tree, 2026-12-27 13:35 UTC).**
The [streaming replay](../../tests/specialization/test_streaming_rows.py)
and capture, dispatch and observable suites passed (69 cases, CPython
3.13.15, torch 2.11.0+cu128, CPU only, one OMP/MKL thread). A constrained
H100 projection (one warp, 3 KiB SM budget) selected a 1024-element
chunk for the 24585-element residual LayerNorm in inference, 256 for
training: 25 versus 97 chunks. The test replays FP32 values and gradients
with the Triton interpreter and verifies CUDA grid, chunk, scratch and
width at the driver boundary with a test double. This is separate from
the [CUDA device work](stream-cuda.md).

For the native CPU experiment use release wheels, CPython 3.13.15
`-I -S` on CPU 3, GC disabled, and the H100 preset. Time
`engine.compile` including Python binding and source generation but
excluding workload and site construction, helper import and device JIT.
Select Triton BF16, numerical, hybrid, dynamic. All sites share scenarios
`[B, 3, 8195]` with B=1/8/128, weights 6/3/1, reference/kernel 12/8 µs
(illustrative), dispatch 0.1 µs, no setup, reuse 1, 8 variants, threshold
4. Use symbols `op_{i}` and alternate LayerNorm then RMSNorm on a
two-input add with learned scale (and shift on LayerNorm), epsilon 1e-5.

| Sites | D16 fixed → D17 fixed (CPU µs) | D17 fixed → dynamic (CPU µs) | D17 paired dynamic/fixed IQR | D17 helper bytes fixed → dynamic |
|---:|---:|---:|---:|---:|
| 1 | 24.21 → 27.06 | 23.64 → 24.54 | 1.003–1.076 | 21937 → 23656 |
| 128 | 160.08 → 173.55 | 129.83 → 129.66 | 0.941–1.058 | 31232 → 34279 |

Version pairs use seven alternating process pairs, five warmup calls
and seven groups per process (80 calls for one site; 12 for 128).
Median process CPU times; version ratio IQRs were 0.987–1.185 and
0.992–1.302 during concurrent host activity. The second comparison
isolates live rank support within one D17 process: after 15 warmup
calls, 31 alternating matched batches of 384 or 64 calls. The fixed
variant specifies `normalized_shape=(3,8195)`; the other specifies
`dynamic_axes=2`. Both selected the same 2048 × 4 LayerNorm chunk/team,
13 chunks with 16 shared bytes. The dynamic source covers both resident
and streamed rows. The paired median CPU ratios were 1.021 and 1.011.
