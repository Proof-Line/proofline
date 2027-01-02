# Connecting the optimization engines

Design and migration notes for [roadmap items 1–11](https://github.com/Proof-Line/proofline/discussions/44).
The audit describes `0e06901` (the merge of #42). The dependency diagram
and the migration below are the **target**, not a list of shipped features.

Consider `relu(x @ w)`. Discovery can propose a different expression,
scheduling can pick a tile, Forge can emit a kernel, and AutoOpt can ask a
worker to time it. Which expression did the worker run? Did it include
`relu`? Did it change `x`? Can the result be reused for a different `T`?
A common problem and a chain of **scoped results** should answer those
questions without a caller reverse-engineering four reports.

## What is already connected?

The starting point is [two IRs](dual-ir.md) and [seven owners of
decisions](domain-map.md), not an empty engine. The scan covered the 622
Python implementation files under `proofline`, 713 `.hpp`/`.cpp` files in
`cpp/{include,src,python}` and 28 Lean files in `proofs`. Tests, stubs,
configuration, generated code and skills are consumers or inputs, not
additional implementations in those counts.

* Native dependencies are relatively well separated. Following direct
  `#include <proofline/...>` and quoted equivalents, grouping primitive
  headers by their `components.cmake` owner, gives the graph below. It
  excludes local implementation headers and build-generated includes.
* Python packages mix adapters and decisions. For example,
  `graph/formal_prover.py` consumes compiler rewrite facts; the compiler
  in turn consumes graph analyses. `evidence/semantic.py` orchestrates
  compilation and measurement while the compiler consumes evidence. Even
  `engine/cli.py` is an interface. A package-level ban on reverse imports
  would reject valid adapters. Count explicit imports including deferred
  and typing-only imports as **source dependencies**, not startup costs.
* The Lean checker has a narrow wire boundary. Python's
  `tcb/fx_extractor.py` constructs a DAG request; `tcb/client.py` and the
  native `tcb_process_client.hpp` speak the protocol. A proof about that
  request is not a proof of how the original Python program was captured.

Direct native public-header dependencies at the audit revision, **caller →
supplier**. `F` denotes foundation. The umbrella `proofline.hpp` belongs to
application. Bindings and the application layer can see all seven owners.

```text
S semantics         → F                  R resources   → F
C performance       → F R S              E evidence    → F R
K kernels           → F R S C            D planning    → F R S C
T transformation    → F R S C K D E
```

In particular, `transformation/gguf_advice.hpp` uses `routing.hpp` from D.
That belongs to the GGUF adapter. General equivalence search should have no
reason to know about route formats or model names.

## Follow the decisions, not just the directories

| Decision | Existing path and seam | Owner after migration |
| --- | --- | --- |
| Which invocation? | `sdk.Engine` → `host.ir.SemanticInput` → native `semantic_graph.Program`. `host/kernels.py`, `compiler/semantic.py`, `compiler/tuning/semantic.py`, `engine/semantic.py` and `discovery/semantic.py` separately bind B/T/S. Some materialize S=T and others retain `None`. | S supplies the linked program; one invocation value validates and projects the axes. Preserve the original spelling for old session readers. |
| Which machine and precision? | `host.ir.physical` pins a `BoundTarget`. Scheduling and tuning use `host.kernels.site_dtype`; discovery reads a command default; inspection distinguishes arithmetic from storage. | R owns the device vocabulary. Bind the requested precision once per problem. Domain adapters may derive activation/weight widths; retain both the requested and effective arithmetic. |
| What does one site do? | `application/semantic_graph.cpp::contraction` and `host/regions.py::_product` derive overlapping GEMM dimensions. `host/regions.py::_row` and `discovery/semantic.py::_reduction_shape` recover reduction widths separately. | S/C publish common site facts once. K checks starter ABI restrictions separately. A contraction, a whole expression and one kernel invocation have different boundaries. |
| Which alternatives exist? | `discovery/semantic.py` projects a search space, `transformation/equality.cpp` selects a shared DAG, `discovery/monoid_synth.py` derives a streaming state. Reports do not carry a common input to scheduling. | T produces alternatives with parents, boundary operands, preconditions and unresolved obligations. Known families provide rules; the core operates on expressions and state. |
| Can it run, and at what cost? | `host/operators.py` → schedule solvers / `compiler/kernel_forge.py`. `compiler/tuning/portfolio.py` builds another catalog of possible implementations. A feasible schedule need not have an executable body. | K supplies variants and source; C prices resource demand against R. T compares whole plans. Preserve rejected variants and reasons without treating templates as runnable. |
| What happened on the machine? | `experiments/semantic.py` builds a runtime pair; measurement tracks state and aliases. `compiler/op_contract_probe.py`, `compiler/lowering/parity.py`, `discovery/fx.py` and the exported tuning harness each prepare different comparisons. | E records the actual subject, inputs, runtime, evidence method and scope. A separate checker can refute a claim. Independent checkers need not share a potentially lossy input transformation. |
| Which candidate can replace the reference? | `compiler/tuning/session.py::record_trial` defaults parity to true. `observations.py::Measurement.read` requires a flag. Native `kernels/tuning.cpp` uses the observation for selection, frontier and calibration; persisted winners feed dispatch and export. | The host binds evidence to the actual executable and domain. One eligibility decision before native selection, repeated on replay and export. Native ranking remains authoritative among eligible alternatives. |
| What does this mean for a service? | `application/semantic_cost.cpp` links resource stages, `planning/batch_point.hpp` prices requests, `serving/queuing.py` models traffic, `fleet/serving_evidence.py` binds observations to windows. | D owns arrivals, placement, contention and SLOs. C owns resource demand. E distinguishes estimates, simulated events and observed requests. |

A workload revision identifies an invocation **within its scope**. Keep the
existing graph, site and runtime revisions distinct. A site ID cannot attest
to an external callable. Likewise a model fingerprint does not describe the
resident state of a live Python object.

### A concrete handoff at the audit revision

Use the [projection example](../examples/physical/model.py) with no policy
overlays. This runs the planners, not the kernels.

```python
import proofline as pl
from proofline.source import compile_files

model = pl.SemanticInput(
    compile_files("examples/physical/model.py"), entry="Projection",
    inputs=["x=T,1024:fp32", "weight=1024,64:fp32"],
)
engine = pl.Engine("h100")
for query in (engine.discover, engine.schedule, engine.forge, engine.autoopt):
    result = query(model, region=0, prompt_len=256)
    print(result.get("workload_dtype", result.get("dtype")), result["workload_revision"])
```

At the baseline, discovery used BF16 while the other three used FP32 for
the same site. Passing `dtype="fp32"` to the engine made all four site
revisions match. The distinction is legitimate for independent studies,
but it is easy to miss when handing off a candidate. A shared problem
must bind one precision and make changes explicit. In contrast, `check`
and `solve` use the **graph** workload revision: do not force it to match
the site or use it alone as a key for numerical results.

## Target architecture

Arrows here mean **depends on**. Components have small typed inputs; there
is no new RPC layer, global plugin registry or universal executable IR.

```text
 SDK / CLI / MCP / skills                C++ clients
           │                                  │
           ▼                                  ▼
 host use cases ────────────────────► native application services
    │       │                                 │
    │       └─► domain and backend adapters ───┤
    │               │                         ▼
    │               │                S, R, C, T, K, D, E services
    ▼               ▼
 shared problem / semantic requirements / candidate and evidence records
    │
    └─► value types and revision primitives only
```

* Keep Python responsible for framework objects, translating requests,
  configuring and running experiments, and presenting results. Reuse
  native primitives for geometry, optimization, legal ordering, physical
  decisions and ranking. A backend translates the selected plan; it
  cannot waive a precondition. Only the adapter needs an algorithm name.
* The **problem** holds a reference to the computation or mathematical
  definition, input/state domain, observable semantics, machine, objective,
  hard constraints and search/experiment budget. Bind to existing versions
  of S and Φ. The budget is a run parameter: changing it should not change
  the identity of a computation or invalidate compatible observations.
* **Semantics** are composable obligations. Use native `semantics::Region`
  for ordered values, aliases, writes, versions and effect barriers. Keep
  storage identity distinct from object identity. State and control flow
  require a transition relation and live exits. Probability additionally
  needs a law and horizon; parallel execution needs dependencies and
  synchronization. Opaque effects remain in the host. A pure expression
  needs none of the machinery for probabilistic protocols.
* A **candidate** is a transformation of a specific problem, with parents,
  derivation, conditions and remaining questions. A schedule or new source
  artifact refines it. Bind observations to the resulting implementation
  revision, physical scope and measurement boundary. Replacing code
  invalidates execution evidence, not a still-applicable algebraic identity.
* **Evidence** answers one claim: proof under assumptions, exhaustive result
  on a finite domain, agreement on samples, unknown, or a counterexample.
  Predictions, bounds and measured durations are different quantities.
  Research may order hypotheses; automatic replacement needs a checked
  chain from reference through capture, rewrite, lowering and execution.
  Check applicability **before** invoking a candidate with effects. Outside
  the domain, invoke the original. An old session can remain useful as a
  record of experiments even if its decisions must be recomputed.

Data flows the other way: analyze → generate → verify → schedule → emit →
measure → feed back. A failed check returns a counterexample to the generator;
a timing residual returns to the estimator. Neither changes the reference.

## Incremental migration and review boundaries

1. **Bind once.** Extract the duplicated invocation and site binding. Adapt
   existing entry points before adding new ones. Compare saved and live
   callers, explicit and default axes, detached machines, mixed precision,
   training and replayed sessions. Preserve wire keys where meaning agrees.
2. **Represent the problem and its observable behavior.** Add the missing
   query fields above the IRs. Derive obligations from existing region and
   protocol facts; keep unknowns explicit. Retain a direct, cheap path for
   callers asking only for an estimate.
3. **Connect the producers.** Move shared geometry out of competing
   adapters. Pass typed candidates and evidence between actual discovery,
   scheduling, emission and experiment paths. Keep old reports as views.
   A new rule expressible in the existing semantics must be usable without
   editing the central workflow.
4. **Separate experimentation from replacement.** Exercise both a finite
   positive example and a counterexample. Recheck identity, scope and
   conflicts at every persistent decision, including old records. Verify
   that a rejected experiment cannot change caller state or train the
   trusted calibration model.
5. **Expand the search space.** Compare graph alternatives jointly with
   memory and schedules. Generate mergeable and compressed state, law-
   preserving probabilistic alternatives and bounded approximations. Keep
   the best complete plan and explain any search limits reached.
6. **Close the experiment loop.** Propagate costs and uncertainty through
   resource stages and request events. Select informative trials within
   budget, stop on applicable bounds or exhausted resources, and reuse
   observations only within scope. Expose the same operations via compact
   agent responses with stable IDs and expandable evidence.

Keep each step independently reviewable. Check compatibility and contracts
as the implementation evolves; comparisons between agents belong to a
later evaluation of a frozen version.
