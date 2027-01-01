# One model, one machine, many questions

Save the **Semantic IR** (the program) separately from the **Constraint IR**
(the device). Bind the entry, tensor shapes and operating assumptions when
asking a question. A [System IR](fleet.md#replay-a-saved-model-and-site)
adds fabric, storage and reliability to one device image. Price, replica
count, world size and checkpoint policy belong to the query.

## Start with two files

From the repository root:

```sh
proofline source compile examples/physical/model.py -o build/projection.json
proofline constraints --gpu h100 -o build/machine.json
```

Copy just those files to the worker. From the directory containing them:

```sh
proofline check --from ir projection.json --constraints machine.json \
  --entry Projection --input x=T,1024:fp32 --input weight=1024,64:fp32 \
  --prompt-len 256 --dtype fp32 --stages --json
proofline solve --from ir projection.json --constraints machine.json \
  --entry Projection --input x=T,1024:fp32 --input weight=1024,64:fp32 \
  --prompt-len 256 --dtype fp32 --json
proofline schedule gemm --ir projection.json --constraints machine.json \
  --entry Projection --input x=T,1024:fp32 --input weight=1024,64:fp32 \
  --prompt-len 256 --dtype fp32 --region 0 --top-k 1 --json
```

The [model](../examples/physical/model.py) computes `relu(x @ weight)`.
The matrix product costs 33,554,432 FLOPs and the activation adds 16,384
scalar operations. The graph check covers both operations. The cost program
exposes dependencies and separate resource demands. Scheduling uses the shape
of the selected call, M=256, N=64, K=1024. It can include an eligible epilogue.
Compare quantities with the same scope: the time of a selected implementation
can differ from a lower bound for the graph.

## Bind once in Python

```python
from pathlib import Path
import proofline as pl

engine = pl.Engine(Path("machine.json"), dtype="fp32")
model = pl.SemanticInput(
    Path("projection.json"), entry="Projection",
    inputs=["x=T,1024:fp32", "weight=1024,64:fp32"],
)
query = {"prompt_len": 256}
check = engine.check(model, **query).payload(stages=True)
cost = engine.solve(model, **query)
tile = engine.schedule(model, region=0, family="gemm", **query)
assert cost["workload_revision"] == check["workload_revision"]
assert check["constraint_revision"] == tile["constraint_revision"]
assert tile["region"]["dimensions"]["m"] == 256

small = model.bind(inputs={"x": [8, 1024], "weight": [1024, 64]})
assert small.revision == model.revision
assert small.binding_revision != model.binding_revision
assert engine.schedule(small, family="gemm")["region"]["dimensions"]["m"] == 8
comparison = engine.diff(model, small, target_b="h200", counterfactual=True, **query)
print(comparison.report["counterfactual"])
```

A `Path` selects a saved image. For a method that also accepts a model or
hardware selector, a string keeps its original meaning. Use
`pl.SemanticInput("projection.json")` to explicitly read a path string.
The constructor also accepts a `proofline.source.v1` document or just its
`program` member. The latter preserves definitions, without the file table
needed for a source patch. Accessors return caller-owned dictionaries;
`.bind()` shares the immutable definitions and prepares independent projections.
An existing live `engine.capture(model, inputs)` exposes its observed path
as `.semantic`. Its source-aware `.optimize()` still works from the original
lexical capture, including branches outside that path.

Use `inputs` for the tensor arguments, `members` for module state, and
`bindings` for constructor values or other dimensions. CLI equivalents are
repeatable `--input`, `--member` and `--bind`. Keep **B** (batch), **T**
(new tokens) and **S** (total context) symbolic to specialize them with
`batch_size`, `prompt_len` and `context_len`; S defaults to T. A fixed extent
remains fixed. Supply these axes explicitly when comparing operations with
different configured defaults. For a cached decoder invocation, using
`prompt_len=1, context_len=4096` binds exactly 4,095 cached tokens in
[check, solve and fit](serving.md#exact-cached-prefill).
`engine.solve(..., inputs=...)` takes **resource** axes;
bind the semantic arguments on the model first. [Compose an extra transfer
stage](program.md#price-a-saved-invocation) after the generated `ir_done` join.

## Carry one site through an optimization study

Use a study when several operations should answer questions about the same
site. Start with the projection and engine from the example above.

```python
prefill = pl.WorkloadAxes(prompt_len=256)
decode = pl.WorkloadAxes(prompt_len=1, context_len=4096)
study = engine.study(
    model, region="matmul", domain=[prefill, decode],
    semantics=pl.ObservationContract(rtol=1e-5),
    objective="latency_us",
    limits=pl.OptimizationLimits(max_workspace_bytes=0),
    budget=pl.SearchBudget(max_candidates=3, gpu_seconds=0),
)
discovery = study.discover(prefill)
schedule = study.schedule(prefill)
kernel = study.forge(prefill)
portfolio = study.autoopt(prefill)
assert {report["workload_revision"] for report in
        (discovery, schedule, kernel, portfolio)} == {study.case(prefill).workload_revision}
assert study.schedule(decode)["region"]["dimensions"]["m"] == 1
```

The study resolves the site's precision once: explicit override, engine
dtype, linked preference, then the pinned analysis default. The returned
reports keep their own scope. Discovery can include upstream expressions;
a schedule describes just the root kernel. A common key identifies the
question, **not** an equivalence between those answers.

The host retains the actual program and machine. The portable
`study.problem` references them by revision, including each workload in the
domain. Different bindings, precision, hardware, semantics, objectives or
hard limits make different problems. Changing only the search budget
changes `search_revision`, not `revision`. Neither ID attests to a run.
A finite list of shapes does not enumerate all possible tensor values.

These four calls are individual planning queries. The workspace limit
constrains supported solvers and the candidate limit caps the AutoOpt
shortlist. Returning a plan does not certify a tolerance, latency target
or global optimum, run a benchmark, or install a replacement. The full
[design and migration](optimization-engine.md) separates those decisions.

### What survives a change of implementation?

```python
choices = study.propose(prefill)
for choice in choices:
    price = next(e for e in choice.evidence if e.claim == "cost")
    print(choice.origin, choice.entry_point, price.kind,
          price.details.to_dict()["latency_us"], choice.open_questions)
```

`propose` adapts the ranked portfolio, not a second scheduling decision.
The original source and entry travel together. For the projection these
offers cover the standalone matrix operation, **not** its downstream
ReLU. Compare `comparison_revision` before comparing costs. A baseline
without a bound entry has no `implementation_revision`.

A candidate has three subjects. An algebraic claim concerns its algorithm.
A model predicts cost for a schedule on one machine. A source audit, build
or run concerns the implementation. `choice.variant(source=new_source)`
retains the parent ID and the unchanged schedule's estimate, not checks of
the old code. Editing the schedule also drops the old prediction. Updating
evidence alone does not rename a candidate.

A record can be inspected without treating it as deployment authority.
For example, `record` can preserve an external report with its own context.
A toolchain, sample set or measurement window must be identified when
recording a build, sample or measurement. `evidence.matches(choice,
context_revision=...)` checks identity, not the truth of the report.
See [invalidation examples](../tests/journeys/test_candidate_evidence.py).

### Is a contraction comparable to its root kernel?

`study.propose(prefill, via="einsum")` runs linked contraction search with
eager dispatch costs. The backend emits the selected tree and baseline.
The same resource checks and ranking used in AutoOpt admit complete offers.
Each carries the checked [finite sum identity](discovery.md) separately
from the predicted costs and Python syntax check. The identity need not
change across machines; the prediction does.

For `F.linear(x @ w, v, b)`, the root linear kernel consumes the **result**
of `x @ w` and includes bias. The prepared contraction consumes `x, w, v.T`
and **excludes** bias. Both refer to the same site but have distinct
comparison revisions. `candidate.boundary.to_dict()` lists exactly which
operands the generated contraction takes. A packed storage model can still
be analyzed without a corresponding dense PyTorch implementation.

### Search over both the tree and the order in which its branches run

`study.propose(via="einsum", search_frontier=True)` includes the
[depth-first binary frontier](discovery.md) in the executable portfolio.
For a linked five-matrix product with dimensions 3, 9, 7, 11, 4, 3:

```python
# See tests/journeys/test_contraction_frontier.py for the linked program.
study = pl.Engine("h100", "fp32").study(
    chain, region=3, semantics=pl.ObservationContract(atol=1e-3),
    budget=pl.SearchBudget(max_candidates=3, max_trials=1),
)
run = study.research(via="einsum", search_frontier=True)
print(run.search_summary["stop"])
for point in run.search_summary["paths"]:
    print(point["peak_live_intermediate_bytes"], point["candidate_id"], point["exclusions"])
```

The 216- and 244-byte paths reuse the baseline and the hardware winner.
The new 196-byte path has origin `einsum_binary_frontier` and its own
Torch entry. Use the returned ID with `run.execute` to check the actual
sequence. No search is repeated and no new AutoOpt worker ABI is implied.

`search_summary` describes the initial search, not subsequent manual edits.
`complete` refers to the solver's scope, not to how many implementations
the portfolio kept. The candidate limit applies to the whole shortlist.
For tied model prices the best frontier score gets priority. A path with
`candidate_budget` has no issued ID. Above the operand cutoff the ordinary
plans remain available and the frontier is explicitly incomplete. With
the option off, the original search and ranking are unchanged.

#### Which path fits a logical storage cap?

Set `limits=pl.OptimizationLimits(max_live_intermediate_bytes=216)` and
`budget=pl.SearchBudget(max_candidates=1)` in the five-matrix study above.
With the frontier enabled, the 244-byte path is excluded **before**
the one candidate slot is allocated. The 216-byte path then beats the
196-byte path on modeled traffic. At a cap of 196 bytes only the new path
fits. At 195 bytes none of the searched paths fit; this is not a proof
that no other algorithm can fit.

The cap alone does not request exponential search. Without the opt-in it
screens just the ordinary offers. Check `run.search_summary` for
`storage_exclusions` and the search stop reason. A caller-supplied join
order must meet the same cap before admission. Direct kernel proposals
lack a logical factor schedule and cannot answer that constraint. The
individual discovery, scheduling, Forge and AutoOpt diagnostics are not
screened shortlists.

`logical_storage` in a comparison is a property of the issued schedule,
also when comparing measured times. It excludes prepared inputs and the
final result. It neither measures memory nor supplies missing library
workspace: `max_workspace_bytes` remains an independent requirement.
A zero logical cap allows a two-input matrix product with no temporary.

### Propose a different contraction order

For a linked three-matrix chain `mk,kl,ln->mn` the inputs have IDs 0, 1 and
2. Step *i* consumes two live IDs and produces ID *n+i*. The optional third
field orders the surviving axes. For example, form `ln,kl->nk` then
`nk,mk->mn`:

```python
# chain is the bound three-matrix module in tests/journeys/test_research.py.
run = pl.Engine("h100", "fp32").study(
    chain, region=1, semantics=pl.ObservationContract(atol=1e-4),
    budget=pl.SearchBudget(max_candidates=3, max_trials=2),
).research(via="einsum")
parent = run.ids[0]
child = run.transform(parent, joins=[(2, 1, "nk"), (3, 0)])
print(run.estimate(parent), run.estimate(child.revision))
for key in (parent, child.revision):
    result = run.execute(key, seed=27, warmup=2, iters=9)
print(run.compare(context_revision=result.evidence[-1].context_revision))
```

Only the join choices come from the caller. The host retains the original
boundary, precision and target. The native cost model determines live axes
and prices this order without rerunning the search. The independent sum
checker precedes code generation. A new tree gets its own implementation
and evidence, not its parent's measurements. Repeating an existing eager
tree returns that candidate, including any counterexample. The candidate
limit covers the original shortlist **and** added trees. These are
caller-proposed orders, not discoveries attributed to the optimizer.

Independent branches can run in a different order without changing the
arithmetic. The derivation numbers steps in logical left-to-right postorder.
When the execution path differs, `candidate.schedule.to_dict()` includes
`evaluation_order` (those zero-based step numbers in execution order) and
`path_revision` (the checked sequence). Prices and calls follow that path.
Two schedules can share the same sum proof, but not implementation samples,
timings or storage peaks. Swapping the logical operands of a join changes
the derivation.

For dimensions `m=9, k=11, l=13, n=5` the changed tree reduces model work
from 3,744 to 2,420 FLOP and the largest intermediate from 468 to 220 bytes.
Both estimates are still 20 µs on the H100 model: two eager dispatches
dominate. Logical axis order changes actual generated calls but does not
guarantee a particular physical layout or a speedup.

### Check a predicted resource against a real build

Use a local research session to keep one set of offers and inspect by
ID without repeating the search. This example needs the optional Triton
compiler with offline CUDA support but no CUDA device.

```python
small = model.bind(inputs=["x=129,17:fp16", "weight=17,67:fp16"])
run = pl.Engine("h100").study(small, region=0).research(via="einsum")
key = next(k for k in run.ids if run.inspect(k).backend == "triton")
result = run.inspect_build(key)
for item in result.evidence:
    if item.kind in ("estimate", "compiled"):
        print(item.kind, item.details.to_dict())
```

For this tile the estimate includes 6 KiB of input stages. A Triton 3.8
SM90 build reported 16 KiB of shared storage. Both records remain visible:
the compiler can need additional storage. The build identifies the device
body, generic pointer and i32 signature, constants, options, compiler
version and hashes of the resulting PTX and cubin. It neither loads the
binary on a device nor establishes which specialization a runtime would
pick. This inspector currently handles the strict matrix trial on NVIDIA
targets. No ID from a different catalog or caller-supplied source is loaded.

### Run a numerical experiment without installing a replacement

```python
for key in run.ids:
    if run.inspect(key).backend == "pytorch_eager":
        checked = run.verify(key, seed=27)
        if checked.evidence[-1].kind == "sample":
            measured = run.execute(key, seed=27, warmup=2, iters=9)
            print(measured.entry_point, measured.evidence[-1].to_dict())
```

Both calls use fresh dense CPU operands drawn in ABI order by a private
Torch generator. They do not copy application tensors or exercise their
layout, aliasing, gradients or state. The reference is one same-dtype
`torch.einsum` on the original equation, not a high-precision oracle.
Torch may plan that call itself. A single session charges one trial per
started call to `verify` or `execute`, including failures. Local CPU calls
spend no GPU seconds or external service fees.

`execute` checks a preflight, each warmup and each timed entry call on the
same inputs. Input storage (including resizability), versions, CPU RNG
and output/input aliases are checked outside the clock. Even two distinct
storage objects can cover the same bytes. A numerical tolerance does not
waive these checks. A mismatch ends the trial and keeps
a counterexample instead of a partial timing. Inspect the context for the
seed, input and reference digests, environment, tolerances and timing window.
Two successful CPU windows are exploratory observations, not a paired
speedup test, model calibration or evidence of target GPU performance.

### Compare the model or one observed context

```python
print(run.estimate(run.ids[0]))              # one solver price, no repricing
forecast = run.compare()                    # estimates, including exclusions
contexts = {item.context_revision for key in run.ids
            for item in run.inspect(key).evidence if item.kind == "measured_cpu"}
for context in contexts:
    observed = run.compare(context_revision=context)
    print(forecast["best_ids"], observed["best_ids"])
```

`compare()` screens the existing shortlist; it does not redo candidate
generation or claim optimality beyond that set. It preserves ties. Latency
is per invocation, throughput is serial invocations per second (not service
throughput), and cost is the model time at the target's hourly rate. An
unknown workspace is not zero, even if a tree has no intermediate outputs.
A geometry-only price is not a complete implementation price. Missing
objective or required limit data leave a row visible but unranked.
Contraction estimates use the native floating-point price, not the displayed
decimal. A 1027 × 1027 FP32 product on the H100 model costs about 32.334528 µs;
it exceeds a 32.33451 µs limit even if the text report prints 32.3345 µs.

Supply an exact CPU trial context to compare measured entries instead.
The median is over all timed calls in distinct retained windows of that
context. A latency cap checks the **worst** of those calls. The sample
does not establish a worst-case bound. Another seed, environment or window
does not enter the comparison. A verification-only context has no measured
ranking. CPU results never inherit a GPU price or estimated workspace.
An implementation with a recorded counterexample is held out of both
rankings for investigation; this is not a claim it failed on other devices.
Neither ranking authorizes deployment.

### Where does the CPU estimate come from?

```python
probe = run.profile_cpu(gemm_n=128)
for key in run.ids:
    if run.inspect(key).backend == "pytorch_eager":
        print(run.estimate(key, profile_id=probe["profile_id"]))
```

This is an explicit experiment costing one trial. It runs the existing
hardware calibrator in the CPU trial's Torch modes. The profile retains
the actual environment, GEMM rates by dtype, copy bandwidth, eager
dispatch proxy and observed spreads. It is not the target preset, even
when the preset names a CPU. For dense Torch contractions the local
estimate reuses the existing work and traffic per step. The native
roofline prices each call with the measured rates and reports which
term binds. As in [contraction search](discovery.md), the total prices
the combined demand of the steps bound by each resource. Use that total,
not a sum of the individually converted step times: at 1 GB/s, two memory
steps of 1,436 and 908 bytes fit a 2.344 µs cap exactly in this model.
The local model counts one eager dispatch per emitted Torch call, including
final views. It does not borrow target latency, workspace or hourly price.
These rates are proxies, not measurements of `einsum` itself.

Only subsequent trials in the same observed environment refer to this
profile. Changing the thread count, for example, leaves the trial
unprofiled. A new probe starts another pricing context; previous records
and target `estimate()` and `compare()` results stay intact.

### Ask what to check first

```python
key = run.ids[0]
card = run.explain(key)   # or add profile_id=probe["profile_id"] for the raw CPU model
print(card["assumptions"], card["implementation"], card["next"])
proof = run.evidence(card["evidence"]["algorithm"])
print(proof.claim, proof.details.to_dict())
```

For a serial contraction the explanation halves throughput, halves
bandwidth and doubles dispatch time, **one change at a time**. It reports
the extra microseconds of modeled time with the tree held fixed. Exact
ties are preserved. This checks sensitivity, not the probability that
each assumption is wrong. An unsupported model returns no sensitivity
rather than a guessed bottleneck.

The card references evidence by ID instead of embedding code or raw
samples. The algorithm check concerns the real sum identity. The
implementation result concerns prepared CPU inputs; a counterexample
takes precedence over a passing sample. Otherwise it shows the latest
retained check for the requested profile, or any profile if unspecified.
Use `inspect` for the full proposal and history.

### Use measurements to price the next tree

```python
# Start with a fresh chain session so at least three trials are available.
run = pl.Engine("h100", "fp32").study(
    chain, region=1, semantics=pl.ObservationContract(atol=1e-4),
).research(via="einsum")
probe = run.profile_cpu(gemm_n=128)
for key in run.ids:
    result = run.execute(key, seed=27, warmup=3, iters=31)
context = result.evidence[-1].context_revision
child = run.transform(run.ids[0], joins=[(2, 1, "nk"), (3, 0)])
feedback = run.learn(context_revision=context)
print(feedback["models"], feedback["rows"][-1])
```

`learn` rebuilds a **CPU prediction** from this one observed context.
It does not run another experiment. A row retains the raw local price,
measured median, signed residual (measured minus predicted), timing IDs
and reasons not to train. The exploratory screen requires at least five
timed calls, interquartile range at most 10% of the median, and no
observed violation. Multiple windows of one path still supply at most
one pair. An entry with a counterexample cannot teach the model.

Each sequence of binding terms gets a separate fit. The same
[native residual policy](../proofline/experiments/optimization/residuals.py)
as AutoLoop needs at least two pairs and an improvement in both training
and leave-one-path-out error. Otherwise it keeps the raw estimate. A fit
only applies within the original range of predicted times. In-sample
values and forecasts for not-yet-measured paths are labeled separately.
Neither leave-one-out improvement nor a forecast establishes a speedup.
The original target model, CPU probe and timing evidence remain available
independently.

Use that same context to choose the next local experiment:

```python
next_trial = run.propose(context_revision=context)
if next_trial["proposed"]:
    key = next_trial["proposed"][0]["candidate_id"]
    result = run.execute(key, **next_trial["trial"])
    assert result.evidence[-1].context_revision == context
```

Here the shortlist is screened and ordered by local predictions. Only
timings in this exact context remove entries from the queue. The plan
carries the seed and window; check the returned context before comparing.
An old profile can still explain the old data but cannot schedule new
trials after a different probe or environment takes effect. CPU forecasts
are never used to reserve a target job.

### Choose a next experiment under a budget

```python
run = pl.Engine("h100").study(
    small, region=0, budget=pl.SearchBudget(max_trials=3, gpu_seconds=0.3, cost_usd=0.03),
).research(via="einsum")
# Example caps from an external scheduler, not estimated or actual kernel times.
quotes = {key: pl.TrialQuote(gpu_seconds=0.15, cost_usd=0.01) for key in run.ids}
preview = run.propose(limit=2, quotes=quotes)
print(preview["proposed"], preview["excluded"], preview["after"])
allocation = run.propose(limit=2, quotes=quotes, reserve=True)
local = run.propose()  # a separate, free CPU experiment, sharing the trial budget
if local["proposed"]:
    key = local["proposed"][0]["candidate_id"]
    run.execute(key, seed=27, warmup=2, iters=9)
```

The study generates candidates; the research session chooses **experiments**
on that shortlist. A preview changes nothing. For a quoted target trial the
caller must supply a conservative cap for the entire attempt, not just the
timed kernel. Reserving debits the full quote once per entry in this local
session, with no refund. This neither launches a job nor controls a remote
meter. A reservation is not a measurement. `trials_used` counts only started
local trials; the remaining balance includes both kinds of debit.

Selection first screens the model shortlist. Among eligible entries it
greedily prefers more new questions per largest share of remaining slots,
GPU seconds or dollars. Questions cover algorithm numerics, dispatch and
the particular executable's latency. Shared questions count once per
batch; model rank breaks ties. This is a coverage heuristic, not expected
bits of information or a globally optimal allocation. Previously timed CPU
entries leave the local queue; explicit repeat trials remain possible if
budget allows. The two queues never share observations.

### Can two operations run at the same time?

```python
plan = study.execution(prefill)
print(plan.waves)      # ((0,), (1,)): matmul, then relu
print(plan.lifetimes)  # the product lives through wave 1
study.execution(prefill, waves=[[0], [1]])  # check a proposed order
```

Here the graph around the selected site matters. A wave is a set of
operations allowed to overlap; a synchronization separates successive
waves. Putting the producer and consumer in the same wave fails. This
does not rule out a **fused** implementation with its own internal order.
The graph says nothing about whether the hardware is able to overlap
all of the independent work.

`proofline.semantics.plan_execution(region)` also accepts a captured FX
region. On an observed program use `CapturedProgram.execution()` and check
`plan.region.assumptions` before reusing the result. Only live values and
effects participate. Lifetimes use inclusive wave indices; the exit is at
`len(plan.waves)`. Views with the same storage share an interval. A write,
host call, random draw or opaque operation fences preceding work even if its
result is discarded. These are logical lifetimes of **recorded** values,
not device allocations or a proof that the capture is complete.

## Keep existing calls, reuse the observation

The original Python calls, CLI selectors and MCP requests are frontends to
the [same execution paths](architecture.md#one-execution-path-per-question).
You can keep supplying a factory, preset, in-memory module or explicit
operator dimensions. Saving JSON is useful for handoff, not a prerequisite
for running the engines.

For example, sample a real module on the authoring machine. Each of the
following analyses uses the same invocation, including the branch that
Python took and the state it used.

```python
import json
from pathlib import Path
import torch
import proofline as pl

layer = torch.nn.Linear(32, 64, bias=False).eval()
engine = pl.Engine("h100", "fp32")
captured = engine.capture(layer, (8, 32))
observed = captured.semantic
assert captured.analyze() == engine.analyze(observed)
assert captured.sweep(["h100", "v100"])[0] == captured.analyze()
Path("observed.json").write_text(json.dumps(observed.document))
Path("machine.json").write_text(json.dumps(engine.constraints.to_dict()))
```

On another worker, open those files with just the installed package:

```python
from pathlib import Path
import proofline as pl

model = pl.SemanticInput(Path("observed.json"))
engine = pl.Engine(Path("machine.json"), "fp32")
stages = engine.analyze(model)
metrics = engine.solve(model)["rows"][0]["metrics"]
assert metrics["ir_flops"] == 2 * 8 * 32 * 64
assert round(stages["Q_unfused_MB"] * 1e6) == metrics["ir_traffic_bytes"]
```

A captured path records fixed shapes. For a family of inputs, start from
symbolic definitions and specialize B/T/S on each request. When asking only
about one kernel, its operator descriptor is itself a semantic input. For
example, `engine.schedule(family="gemm", m=8, k=32, n=64, batch=1)` and
`engine.schedule(model, region=0)` use the same search. Match operand
roles, layout, epilogue, arithmetic and policy as well as dimensions when
comparing their winners. See [the executable example](../tests/journeys/test_converged_execution.py).

For source editing, the relevant program is the lexical definition, which
includes unobserved branches. A [live source plan](source-export.md)
exposes `.semantic_input` for that definition and `.source_plan` for the
shared compiler result. Its materializer binds the result to the original
weights and installs guards. The source and measured path intentionally
have distinct scopes.

## Choose a query

CLI positional models use `--from ir FILE`; region tools use `--ir FILE`.
Use `--constraints FILE` instead of `--gpu` for a saved machine.
[MCP](mcp.md#send-a-physical-environment-with-a-request) takes inline objects.
The installed CLI includes a self-contained example: `proofline skill paired`.

| Question | On a Python Engine | CLI / MCP model fields |
|---|---|---|
| [Cost, advice, proof](analysis.md) | `check(...).payload()`, `advise` | `check`, `check --advise` / check or advise: `target` |
| [Crossed comparison](analysis.md#crossed-comparisons) | `diff(a, b, target_b=...).report` | `diff` / `target_a`, `target_b` and optional per-side bindings |
| [Capacity and price](serving.md#fit-two-saved-images) | `fit(...).slo` | `fit` / `target`, optional `compare_gpus` |
| [Training and fleet](fleet.md#replay-a-saved-model-and-site) | `plan`, `cluster(model, action="train")` | `plan` / `target`; `cluster` / `model`; device or system image |
| [Resource program](program.md#price-a-saved-invocation) | `compile_program`, `solve` | `solve [COST_FILE] --ir FILE` / `ir`, optional `program` |
| [Rewrites and publication](compiler.md#compile-two-saved-images) | `compile`, `optimize`, `blueprint` | Same verbs / `target` |
| [Scheduling](scheduling.md) and [implementation](forge.md#forge-from-saved-images) | `schedule`, `forge` (`scaffold`, `launch`, `iterate`, `microkernel`, `audit_kernel`) | `schedule`, `forge` / `ir`; FX codegen uses `target` |
| [Algebra](discovery.md#discover-a-region-in-a-saved-program) and [precision](precision.md#plan-precision-from-a-saved-graph) | `discover`, `pareto` | `discover`, `pareto op` / `ir`; `pareto module` / `target` |
| [Operators and model tuning](experiments.md#tune-and-replay-two-saved-images) | `autoopt`, `operator_session`, `rank`, `diagnose`, `autoloop` | `autoopt` / `ir`; `autoloop` / `baseline` or `candidate`, then saved session |
| [Runtime evidence](experiments.md#measure-two-saved-programs) | `bench`, `locate_error`, `gap` | `bench`, `locate-error` / `baseline`, `candidate`; `gap` / reconcile: `target` |
| [Code inspection](evidence.md#replay-a-semantic-prediction) | `verify_ptx`, `verify_triton`, `lint_triton` | `verify-ptx`, `lint-triton` / kernel plus `ir` and `region` |

## Interpret the identities

- **semantic_revision** identifies definitions, independent of source locations,
  launch references, target, linkage and query.
- **binding_revision** identifies native-normalized entry and linkage facts.
  Typed mappings and the corresponding CLI declarations agree. A recognized
  source decoder can infer its omitted token input as int64 [B, T].
- **workload_revision** includes the invocation axes and the relevant query
  scope. Whole-graph demand sweeps compare shapes across formats. Kernel
  trials also bind the site ID and canonical precision. Runtime pairs include
  actual precision and evaluation mode. Compare revisions within their scope.
- **constraint_revision** identifies a machine's effective resources and
  format vocabulary. **system_revision** includes the site facts. A detached
  device has no implicit price: supply `hourly_usd` for cost comparisons.
  Devices with identical labels can have different revisions. Each side
  of a comparison resolves its own aliases in the caller's original catalog.

A site is an occurrence, not a storage allocation. For example, take two
products `query @ w` and `context @ w` with shapes [3,5,128], [3,37,128]
and a single [128,128] weight. At 0.75 bytes per weight and 2 bytes per
activation, the [paired replay](../tests/journeys/test_paired_replay.py)
uses 12,288 resident weight bytes, reads 24,576 weight bytes and transfers
64,512 input/output bytes. Both check and solve account for **89,088 bytes**
and **4,128,768 FLOPs**. Visit counts scale aggregate work, while a schedule
uses the dimensions of one invocation.

## What travels with an image?

Static analysis uses the saved definitions and environment. A detached
[generated package](compiler.md#compile-two-saved-images) takes state
explicitly. A patch needs the matching source checkout. A real benchmark
needs an executable runtime and tensors: a reconstructed program with
generated state measures that implementation, not the original trained
checkpoint. A saved observation retains its actual timing and device when
the prediction is retargeted. See [evidence reconciliation](evidence.md)
for workload checks and [calibration](hardware.md) for recording a device.
