# Paired measurements, localization and calibration

A measurement answers a different question from an analytical bound. It binds a pair
of implementations, an input layout, precision, hardware and an execution policy.
Reuse a saved result only after those identities and the reported statistics agree.
The public entry points are `benchmark_pair`, `validate_bench_report`,
`locate_operator_error`, `OnlineResidualCalibrator` and `OptimizationSession`.
The original modules `proofline.bench`, `proofline.error_locator` and
`proofline.autoloop` remain aliases of the corresponding `proofline.experiments`
modules, including their module-level test hooks.

## Live capabilities and portable predictions

`benchmark_pair` and `locate_operator_error` take live callables and one input
graph. `benchmark_ir` and `locate_error_ir` materialize calls from saved programs.
Both paths produce the same [runtime pair](../proofline/experiments/semantic.py).
The runtime owns weights, mutable state, shared tensor storage and the actual
execution backend. The paired protocol resolves the backend and preserves
aliases and input layouts while isolating trials. A measurement-only request
never adds a predictive forward pass to a stateful callable.

A tensor snapshot must be able to represent the actual operand, including
a view's hidden owner. Both host protocols and the standalone worker check
ordinary strided dispatch before requesting data pointers. Reading a pointer
can itself materialize copy-on-write storage. Inputs with a forward AD
tangent, autograd history or hooks, inference tensors, shared CPU storage
and storage carrying Python attributes are outside this contract. The
host can still sample plain leaf parameters and lazy conjugate views.
A refusal is not evidence of a numerical mismatch.

For materialized host inputs, a snapshot reconstructs the owner once,
then derives its views. A private CPU copy of a `torch.frombuffer` input
keeps the non-resizable backing and the address modulo 64. Thus an
unaligned vector load cannot become an aligned load just because a
sample was copied. Absolute addresses are not preserved. The host
reproduces version counters up to 65,536 using public increments;
it rejects larger counters rather than resetting them. The standalone
worker keeps its narrower [sample contract](forge.md). An explicit
device or dtype conversion measures the converted workload, not the
original allocation on the source device.

For a live selector, pass `--constraints` or `--gpu` to also model a target.
Python callers can use `target=machine` on either live API. The prediction
uses a semantic capture; plain callables with no inspectable module retain
their live observations and an explicit `prediction_error`. CLI and MCP share
one seeded factory loader, including the same RNG stream for both initializers.

```sh
proofline bench torch.nn:ReLU torch.nn:ReLU --input 3,16 --dtype fp32 \
  --gpu h100 --backend cpu --json > pair.json
proofline gap torch.nn:ReLU --input 3,16 --dtype fp32 --gpu h100 \
  --benchmark pair.json
```

Here `cross_device` means the CPU median remains a CPU observation; the H100
figure is a modeled prediction. `proofline_reconcile` accepts the same live
`target` and `input_spec` or an inline image. For single-call profiling,
`profile_live_gap` accepts a live module, an already captured `semantic=`
attachment alongside its live module, or an executable saved program. Saved
programs use the same materialization policy as paired measurement.

## Measure two saved programs

`benchmark_ir` and `locate_error_ir` accept two `SemanticInput` objects, paths or
inline images. The **backend** executes the calls; the **constraint image**
models the target independently. A CPU host can therefore explore a GPU
deployment while recording genuine CPU samples. For example, with
`baseline.json` and `candidate.json` from `proofline source compile`:

```sh
proofline constraints --gpu h100 -o machine.json
proofline bench --from ir baseline.json candidate.json \
  --entry Projection --input x=B,16:fp32 --batch-size 3 --dtype fp32 \
  --constraints machine.json --backend cpu --json > pair.json
proofline locate-error --from ir baseline.json candidate.json \
  --entry Projection --input x=B,16:fp32 --batch-size 3 --dtype fp32 \
  --constraints machine.json --backend cpu --json
proofline gap --from ir baseline.json --entry Projection --input x=B,16:fp32 \
  --batch-size 3 --dtype fp32 --constraints machine.json --benchmark pair.json
```

The default `tensor_program` method executes the linked tensor operations with
seeded synthetic parameters and inputs. Integer index inputs use zeros.
This measures generated operations, not the original learned weights. Use
`--project-root DIR` to execute a matching Python checkout instead. The loader
recompiles its source files and verifies the saved definitions before invoking
the factory. Execution uses the same source bytes, not timestamp-based bytecode.
Compile all local dependencies, including package initializers. Imports outside
the source project, explicit dynamic imports and files read by trusted user
code are not part of the snapshot. Use `--factory 'Projection(width=16)'` for constructor arguments,
`--candidate-root` and `--candidate-factory` for another checkout or constructor,
and `--candidate-entry` for an alternate function. The `source` method executes
the selected constructor; it can load weights if the constructor does so.
Decoder capacity metadata alone describes no executable forward call.

The report retains the paired protocol and adds a `baseline` and `candidate`
record. Each binds the semantic, linkage, workload and constraint revisions,
input shape/layout digests, materialization, axes, evaluation mode and seed.
`requested_dtype` records the modeled layout; `dtype` records the floating
runtime type (for instance FP16 for a packed layout). Predictions are reported
separately from samples, including `prediction_error` when a richer source
path executes beyond the static projection. For `--train`, both the pair and
the replay use training-mode **forward** calls.

A detached `locate-error` run adds probe modules only to the diagnostic
invocation. The first diverging module path indexes each side's `site_probes`
map (site ID, name, lowered operation, shape). Check both entries: a rewrite
can put a different operation at the same ordinal. Timed runs omit probe
dispatch. When attaching results to a semantic optimizer plan, an otherwise
valid forward pair binds only the planned baseline until the candidate identity
is supplied: `attach_bench_to_plan(plan, report, expected_candidate=candidate)`
takes a bound candidate `SemanticInput`. Shape, layout, workload and machine
revisions are checked again on replay.

MCP tools `proofline_bench` and `proofline_locate_error` take inline
`baseline`, `candidate`, `constraints` and shared `entry`, `inputs`, `members`,
`bindings`. Send the resulting report as `benchmark` to
[`proofline_reconcile`](evidence.md#replay-a-semantic-prediction), with
`target` set to the selected side's image and `side` to `baseline` or
`candidate`. The report and images suffice for replay after deleting the model
and its original configuration.

## Configure an experiment

A project can put this in `proofline.toml`, bind an equivalent Python dictionary
with `use_config`, or supply a file via `--config`. Explicit call options win over
the scoped settings. Profiles are merged by field; omitted choices retain the
[packaged defaults](../proofline/config/data/defaults/commands.json).

```toml
[defaults.bench]
warmup = 4
iters = 30
seed = 71
dtype = "fp32"
history_bytes = 67108864
parity_chunk_elements = 1048576

[defaults.locate_error]
dtype = "fp32"
seed = 71

[defaults.autoloop]
session_min_speedup = 1.02
notes = "operator comparison"

[catalogs.tolerances.float32]
rtol = 0.0001
atol = 0.00001

[catalogs.measurements.paired]
cache_multiplier = 2.0
free_memory_fraction = 0.25
stream_drain_us = 200.0

[catalogs.measurement_devices.matching]
extra_models = ["orion12"]

[catalogs.error_localization.diagnosis]
causal_probes = 4
causal_reduction_pct = 50.0

[catalogs.residuals.online]
min_loo_gain_pct = 0.000001
```

Python, CLI and MCP resolve options from the active configuration at call time.
The benchmark and error locator each inherit `defaults.analysis.dtype` when their
own dtype is unset. Their seeds and trial budgets are independent. For instance,
the following call uses the configured localization seed but explicitly selects FP64:

```python
import torch
from proofline.config import use_config
from proofline.experiments import locate_operator_error

with use_config({"defaults": {"locate_error": {"seed": 71}}}):
    discrepancy = locate_operator_error(
        torch.nn.Identity(), torch.nn.ReLU(), (2, 16), backend="cpu", dtype="fp64"
    )
print(discrepancy["worst_output_witness"])
```

`OptimizationSession.create` pins the resolved GPU, dtype and thresholds to the
session. The Python creation threshold uses `autoloop.session_min_speedup`
(shipped: 1.02); standalone ranking and CLI/MCP initialization use
`autoloop.min_speedup` (shipped: 1.0). Each local evaluation resolves its own
warmup, iterations and seed from `autoloop`. Local and externally recorded trials
both take the current `autoloop.notes`; pass `notes=""` to clear the note for
one trial. See [scoped options](../tests/experiments/test_scoped_options.py).

An AutoLoop checkpoint carries the [physical image](constraint-ir.md)
and the baseline's semantic image, including a module's observed path.
The runtime identity remains separate: module classes, input layouts,
code and buffer digests identify the actual hosts for a live benchmark.
A partial path preserves its diagnostic and can still be measured. A complete
path can be repriced on a worker that has neither the original model nor
PyTorch installed:

```python
from proofline import OptimizationSession, compile_constraints

session = OptimizationSession.load("study.json")
control = session.semantic_baseline
offers = session.prune([control], gpu_override=compile_constraints("a100"),
                       min_expected_speedup_x=0.9)
assert offers["kept"][0]["workload_revision"] == offers["workload_revision"]
```

Repricing uses one target for both sides and leaves the original calibration
and physical revision in the checkpoint. A caller supplying the original
module and inputs still authenticates those against the session. For older
profile-only checkpoints, supply `baseline_model` and `example_input` for
a retargeted comparison. See the [detached replay tests](../tests/experiments/test_optimization_input.py).

For a first CPU run use two implementations of the same operation. The resulting
distribution shows the cost of the comparison and ordinary timing noise, rather
than an expected speedup.

```bash
proofline bench torch.nn:ReLU torch.nn:ReLU --input 32,512 --backend cpu --json
```

The cache and drain policies apply to accelerator measurements. The cache request
is bounded by the configured cap and free-memory share. Drain times are heuristics
for asynchronous work, not per-kernel measurements. The tolerance catalog applies
to benchmark parity and error localization. Per-call `atol` and `rtol` can override
it separately. Tensor parity requires a finite double-precision allowance
`atol + rtol * abs(reference)` at every coordinate, including exact matches.
An overflow fails the check; it is not an unlimited error budget. The error
locator can separately refine a borderline comparison using rational arithmetic.
`extra_models` extends the list of model tokens accepted for
workload identity checks; variants such as PCIe and SXM still have to match.
The [measurement policy](../proofline/experiments/policy.py)
contains the decoders; [measurement defaults](../proofline/config/data/measurements.json)
and [tolerances](../proofline/config/data/tolerances.json) are data.

## Tune and replay two saved images

The same [semantic program](source-ir.md) can supply an individual launch to
AutoOpt or a whole rewrite to AutoLoop. Use an occurrence ID from the program
to distinguish repeated products, even when both products have the same shape.
This example picks the second projection. The first `--batch-size` binds B;
on `next` it counts trials to request.

```sh
proofline source compile examples/source_ir -o build/model.json
proofline constraints --gpu h100 -o build/device.json
proofline autoopt init --state build/tuning.json --ir build/model.json \
  --entry Projection --input x=B,16:bf16 --batch-size 256 \
  --region 1 --family gemm --constraints build/device.json --dtype bf16 --json
proofline autoopt next --state build/tuning.json --batch-size 2 --json
```

`plan`, `init` and `mutate` all take `--ir`, `--entry`, repeated `--input`,
`--member`, `--bind`, and the B/T/S axes `--batch-size`, `--prompt-len`,
`--context-len`. The MCP tool `proofline_autoopt` takes inline `ir`,
`constraints`, `inputs`, `members`, `bindings`, `family` and `region`. Proposals,
harnesses and receipts carry the program, binding, workload and constraint
revisions. Keep the emitted `trial_key` for [worker retries](forge.md).
The `harness` action returns `bench_harness_code`; `export` writes the
tuning winner to `out`. Check `measurement_domain`: a `reported` winner
is a manual research result. Neither manual nor issued worker results
authorize deployment.

A direct `--spec-json` descriptor and an `--ir` selection enter the same
operator search. To reproduce a site's portfolio from its geometry alone,
use the plan's `spec` with the same constraints, precision and search policy.
In particular, keep `operand_widths` in left, right, output order for mixed
matrix products (for example `[2, 0.75, 2]`). The [paired trial tests](../tests/compiler/test_operator_ir.py)
compare the candidates, physical estimates and evidence edits. Use the
original session for measurements: even identical shapes may refer to
different call sites, and each worker key belongs to one session.

For a packed model, `workload_dtype` records the requested layout and
`dtype` the selected kernel precision. For example, a W4A16 attention
site consumes the 16-bit activations. A packed GEMM can have a modeled
schedule but require a private weight decoder. Such trials have
`backend: "external"`, `requires_external_implementation: true`, and
`code: null`. Use the reported launch geometry with your implementation,
time with its trial key, and retain your own kernel source. A promoted
external candidate has `winning_code_available: false`.

The following control ranks an identical program, then requests its static
plan. Replace the second model with a rewritten image to compare programs.
Both sessions embed the baseline and physical image. Moving the state file
to a worker preserves the selected binding, even after the source and local
device catalog are removed.

```sh
proofline autoloop init --state build/loop.json --ir build/model.json \
  --entry Projection --input x=B,16:bf16 --batch-size 256 \
  --constraints build/device.json --dtype bf16 --min-speedup 0.9 --json
proofline autoloop session-prune --state build/loop.json --candidates build/model.json --json
proofline autoloop eval --state build/loop.json --id control --ir build/model.json --plan-only --json
proofline autoloop session-diagnose --state build/loop.json --json
```

A raw image inherits baseline linkage. A candidate object such as
`{"id":"trial","ir":"rewrite.json","entry":"Other"}` can override each
linkage group. `prune` also accepts an array of candidates in one file.
The call boundary (inputs, outputs, axes, mode and precision) must agree;
internal state and operations may change. `session-prune --constraints FILE`
reprices both sides under the new environment without reusing the original
calibration. Live evaluation always uses the session environment.

`proofline_autoloop` accepts inline `baseline` for `session_init`, `prune`
and `diagnose`, and inline `candidate` for `session_eval`. Use `plan_only:true`
for a static estimate. The session actions `session_prune`, `session_diagnose`,
`session_eval`, `session_status` and `session_record` take `state_path`.
For a live pair use a matching backend and a materializable tensor program,
or supply `project_root`, `candidate_root`, `factory` and `candidate_factory`
to bind actual source. A capacity-only decoder supplies static estimates.

To ingest an externally measured pair, send the complete `benchmark_ir`
report as `bench_report` with `candidate_id` to `session_record` or run
`proofline autoloop record --state build/loop.json --id trial --bench-report pair.json --json`.
The trial ID names the local experiment. Reusing an ID from `--plan-only`
checks the exact planned candidate and supplies the associated modeled
latency for residual calibration. The measured labels belong to
the paired modules. The session checks both semantic identities, the
physical revision, axes, precision and input layout alongside the raw
paired protocol. Only matching evidence participates in promotion and
calibration. The current paired protocol times forward calls even for
train-mode modules. A training session records these as
`MEASURED_FORWARD_ONLY` separately from the forward-plus-backward model;
the training incumbent and residual fit stay unchanged.
See the [CPU replay and detached worker tests](../tests/commands/test_automation_ir.py).

## Budget a physical schedule

The [same frozen H100 profile](non-gemm.md#give-a-launch-a-workspace-budget)
can be used for operator planning, candidate ranking and execution. This
example asks which RMSNorm launch to try given 64 bytes for partials:

```python
from proofline import compile_constraints, prune_and_rank_candidates

target = compile_constraints("h100", config="examples/physical_rows/low-bandwidth.toml")
candidate = {
    "id": "row",
    "kind": "reduction",
    "standalone_kernel": True,
    "problem": {"op_kind": "rmsnorm", "num_rows": 4, "hidden_dim": 16384},
    "config": {"lowering": "triton"},
}
offers = prune_and_rank_candidates(
    {"est_latency_us": 12.0}, [candidate],
    gpu=target, dtype="bf16", memory_budget_mb=64 / 1e6,
)
trial, = offers["kept"]
assert trial["metrics"]["split_row"] == 4
assert trial["metrics"]["workspace_bytes"] == 64
assert offers["constraint_revision"] == target.revision()
```

For a standalone schedule the temporary allocation is the inter-grid
workspace. The global and per-candidate limits in decimal MB intersect
with `config.max_workspace_bytes` if present. With `memory_budget_mb=0`
the evaluation can select a direct writer. Module candidates instead
account for the module's peak. A training memory plan needs a positive
budget. These quantities have different scopes.

The solver receives the tighter allowance before returning a shortlist.
If the user pins `"split_row": 10`, that specific geometry requires 160
bytes. The experiment records the request, actual requirement and
`PRUNED_EXCEEDS_MEMORY_BUDGET`. A free split axis lets the same solver
choose four. See [trial replay](../tests/experiments/test_physical_schedule_trials.py)
and [cross-directory sessions](../tests/experiments/test_autoloop_session_constraints.py).

## Isolating Python models across interpreter versions

The measurement and localization paths share a [receiver analysis](../proofline/experiments/measurement/bytecode.py).
An instance write such as `self.calls += 1` belongs to the clone if `self`
still names its original parameter. CPython 3.14 introduced
[borrowed local loads](https://docs.python.org/3.14/library/dis.html#opcode-LOAD_FAST_BORROW);
the receiver is the same as for an owning load. Fused loads preserve stack
order, while a fused store/load can also rebind a parameter. The regression
[examples](../tests/experiments/test_bytecode_provenance.py) exercise the
running interpreter's compiler, including rebinding and dynamic lookups.

Starting in 3.14, [deferred annotations](https://peps.python.org/pep-0649/)
can run user code on the first read. Inspection must distinguish cold resolvers
from cached dictionaries edited in place. The [metadata reader](../proofline/experiments/measurement/annotations.py)
uses the direct references visited by CPython's function object rather than
requesting annotation evaluation. The class inspector verifies the standard
NamedTuple resolver, dataclass metadata and lazy documentation descriptor by
identity or contents. Session fingerprints preserve existing values for inert
annotation declarations, and include resolver code and captures for dynamic
expressions. These interpreter-specific cases were exercised on CPython 3.14.7
and 3.15.2 on Linux x86-64 on 2026-12-22.

## Where decisions live

| Owner | Contract |
|---|---|
| [Trial and template](../proofline/experiments/measurement/trial.py) | Resolve device, input graph and aliases; a concrete trial pins the settings for the paired run. |
| [Probe](../proofline/experiments/measurement/probe.py) | Check initial mutation and output behavior on isolated targets; compare against an FP32 reference where applicable. |
| [Collector](../proofline/experiments/measurement/timing.py) | Own timed clones, order, RNG alignment, cache perturbation and retained history. Warmup and the post-warmup check precede timed samples. |
| [Native statistics](../cpp/include/proofline/statistics.hpp) | Resample adjacent AB/BA observations as a unit. Compute block-weighted order statistics from presorted observations and retain exact median operands. |
| [Observation adapter](../proofline/experiments/measurement/statistics.py) | Preserve bench.v2's seeded draws and rational quantiles. Derive a typed pair for native assessment and separately format the wire record. |
| [Paired study](../cpp/include/proofline/evidence/paired.hpp) | Determine timing exclusions, parity, exact block signs and significance, conflicting metrics, regression gates and workload-scoped evidence tiers. |
| [Replay](../proofline/experiments/measurement/validation.py) | Independently reconstruct environment, sample protocol, inference, workload binding and parity from persisted evidence, then apply the same decision function. |
| [Error localization](../proofline/experiments/error_locator.py) | Capture layer outputs, compare identity-preserving trees and run controlled substitutions. [Native parity](../cpp/include/proofline/parity.hpp) and [witness scans](../cpp/include/proofline/witness.hpp) consume contiguous buffers. |
| [Diagnosis](../cpp/include/proofline/evidence/diagnosis.hpp) | Plan the intervention budget by invocation, test [direct versus upstream effects](../cpp/include/proofline/evidence/intervention.hpp) and choose the primary witness. |
| [Optimization sessions](../proofline/experiments/autoloop.py) | Bind and resume experiments. The [native session rules](../cpp/include/proofline/evidence/autoloop.hpp) own shortlisting, drift-capped paired promotion and stopping; [residual selection](../cpp/include/proofline/evidence/residual.hpp) compares identity, median and affine models on held-out observations. |

## Native evidence boundary (2026-12-22)

`evidence::paired::assess_pair(Study)` consumes prepared observations. The
producer and replay reader submit the same typed facts; replay derives them
from raw samples rather than trusting verdict fields. An isolated pair can
support a speedup estimate yet bind only the baseline of a proposed plan.
The consumer's tier records this restriction separately from the original
experiment. A missing timing estimate and a short but valid measurement are
different cases: the latter still supports a point comparison.

The sign test compares each AB/BA block using the exact residual of an
ordered two-term sum, halving both sums first if both overflow. Ties stay
outside the binomial tail. The native accumulator uses integer coefficients
and rounds the final dyadic probability once. For a rational regression
observation `r` and any binary64 limit `t`, `r <= t` exactly when the least
binary64 number at or above `r` is at most `t`. Carry that ceiling for the
point and interval gates and the nearest value for display. See the
[boundary scenarios](../tests/experiments/test_paired_decisions.py).

The residual model is a snapshot of a sample revision. A new measurement
invalidates the cached fit; a previously acquired result retains its
coefficients and observed range. Session persistence records samples and
fit policy, rebuilding the native snapshot upon restoration.

### Error localization

A module path is not a unique intervention target: the same layer can run
many times. `diagnosis::ProbePlan` accepts aligned invocation rows and returns
indices into that snapshot. Its substitution budget includes failed or
unobserved attempts. An amplifier with a small incoming discrepancy can pass
a tolerance check yet magnify earlier error. If a probe attributes the effect
to its inputs, the plan uses remaining probes on earlier discrepancies,
including those below tolerance. Resolving every earlier hooked discrepancy
is a prerequisite for attributing the error to an unhooked operation.

Only the host holds modules, tensors and hook handles. It reports bypass,
input substitution, output substitution and quantized-reference observations
to the [intervention rules](../cpp/include/proofline/evidence/intervention.hpp).
The [native cases](../cpp/tests/evidence/diagnosis.cpp) exercise backtracking,
evidence precedence and thresholds immediately before display rounding.

### Timing protocol

The report schema fixes statistical semantics. In `proofline.bench.v2`, inference
requires at least six balanced blocks (12 paired trials). A nonzero sign on each
of six independent exchangeable blocks can reach a two-sided p-value of 0.03125.
A percentile interval for the median ratio and a sign test for block-mean
dominance answer different questions; disagreement is recorded, not averaged.
The 2,000 replicates, bootstrap seed 0, and interval definition belong to the
wire protocol. The trial seed controls input generation, separately. Changing
the replay protocol requires a new report version with a compatible reader.

The C++ kernel requests random words in batches. The Python adapter supplies
the [seeded Random stream](https://docs.python.org/3/library/random.html);
taking the high bits with rejection keeps the existing
[CPython randrange behavior](https://github.com/python/cpython/blob/3.13/Lib/random.py).
A weighted histogram of the four midpoint operands avoids repeated rational
allocations. The exact regression interval uses integer ratios and refines tied
order-statistic windows. Extremely large intermediate sums are represented by
block multiplicities for exact reconstruction. Tests compare against independent
draws and exact boundary cases in [test_measurement.py](../tests/experiments/test_measurement.py).

New reports retain measurement and idle policies. Historical v2 reports that
omit those fields use the shipped defaults, not ambient project overrides.
New optimization sessions persist the fit policy; old files recover the original
defaults. A model that runs correctly but cannot be fully traced may still be
measured explicitly: the session identifies the trace error and excludes partial
analytical estimates from pruning. See the [session replay cases](../tests/experiments/test_autoloop_calibration.py).

For the broader rationale behind recording replication units and effect estimates,
see Kalibera and Jones, [Rigorous Benchmarking in Reasonable Time](https://kar.kent.ac.uk/33611/).
AB/BA pairing controls local order effects; different processes or hardware can
still introduce variability outside the measured sample.

## Evidence migration replay (2026-12-22)

Compared with `6b2409a` on Linux x86-64, CPython 3.13.5, GCC 14.2
(`-O1 -DNDEBUG`). The Python and native decisions agreed on 500 paired
histories (1–63 pairs, 86 resamples per eligible history), including exact
and rounded thresholds. Separate checks compared 10,000 positive binary64
blocks against exact rational sums and 286 binomial tails against Python
integer combinations. The [paired scenarios](../tests/experiments/test_paired_decisions.py)
retain difficult boundaries. Diagnosis replay compared 12,000 combinations
of deterministic and unstable replays, finite and nonfinite errors and
static evidence; 1,500 layer hierarchies matched the previous probe order
and localization. Another 50,000 intervention scores agreed at protocol
precision, including the unrounded attribution decision.

For the generated lognormal histories described below, nine alternating
pairs comparing the old and new inference adapters over the **same**
bootstrap engine yielded median process CPU times of 3.79 → 3.44 ms
(12 pairs), 7.86 → 8.78 ms (30), 71.08 → 68.94 ms (300) and
228.22 → 198.55 ms (1,200). Shared-host variability and identical bootstrap
work support interpreting these as integration costs rather than an overall
speedup claim.

## Host-side comparison, 2026-12-22

Reference: `29fd769`; candidate: native-engine migration. Linux x86-64, CPython
3.13.5, PyTorch 2.16.0+cpu, GCC 14 Release. These are elapsed times for **analyzer
work**, not GPU application latencies. The host was shared during the run.

For each row, use a fresh `random.Random(n)`, draw `n` baseline lognormal
latencies (μ=3.0, σ=0.12) then `n` candidate latencies (μ=2.8, σ=0.12).
After one warmup, alternate reference and candidate order over nine pairs and
compare all returned fields including exact rational bounds. Wall-time medians:

| Paired trials | Reference (ms) | Native-backed (ms) |
|---:|---:|---:|
| 12 | 69.467 | 2.584 |
| 30 | 94.036 | 6.361 |
| 300 | 583.491 | 42.231 |
| 1,200 | 2,735.345 | 135.904 |

To time the same input in either checkout with a matching CPU environment:

```python
import random
import statistics
import timeit

from proofline.bench import _paired_bootstrap_stats_with_exact as infer

n: int
for n in (12, 30, 300, 1200):
    data: random.Random = random.Random(n)
    base: list[float] = [data.lognormvariate(3.0, 0.12) for _ in range(n)]
    cand: list[float] = [data.lognormvariate(2.8, 0.12) for _ in range(n)]
    infer(base, cand)
    runs: list[float] = timeit.repeat(lambda: infer(base, cand), repeat=9, number=1)
    print(n, statistics.median(runs) * 1000, "ms")
```

Additional differential checks covered 82 timing histories (including subnormal
and overflow cases), 482 old/new reader comparisons on real CPU reports and
missing fields, 1,200 residual fits, and 200 candidate sets with partially known
memory. A fresh affine fit on 512 observations took 331.43 → 2.48 ms (five-run
median, x uniform on [1,1000], y = 1.15x + 20 + Gaussian noise with σ=0.04x).
A 1,024-candidate all-frontier stress case took 201.02 → 1.24 ms for both
dominance sets (latency 100 + 2.25i, memory 10000/(i+1), domain i mod 2).
Those gains depend on sample count and how quickly dominated candidates can be
discarded. Inputs with unknown memory are tracked separately per domain.
