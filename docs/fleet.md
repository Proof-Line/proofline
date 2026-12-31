# Fleet policy and native cost mechanisms

## Run the same deployment through two entry points

[examples/fleet.toml](../examples/fleet.toml) describes a hypothetical 24-rank site.
It derives a new fabric and storage system from named entries, sets failure
assumptions, defines an activation-checkpoint policy and restricts the layout
search to a single candidate. From a checkout after installation:

```bash
proofline config validate examples/fleet.toml
proofline --config examples/fleet.toml cluster train llama3-8b --json
proofline --config examples/fleet.toml cluster recommend-train llama3-8b --json
proofline --config examples/fleet.toml cluster serve llama3-8b --json
```

The training report and the recommendation's `best` contain the same layout
and costs. TP = 2 and PP = 2 leave DP = 6, with four physical nodes and six
ranks per node. The synchronous filesystem has a 4 GB/s aggregate cap.
A 104.70 GiB snapshot therefore stalls training for about 28.11 s. Change
`parallel_fs_cluster_cap_gbs` or switch `checkpoint_mode` to
`"async_local_nvme"` to investigate backpressure. Expand the candidate arrays
in `catalogs.fleet.search` to compare layouts rather than pinning a single one.
For long contexts, add `cp = [1, 2, 3]` and `sequence_parallel = [false, true]`
under `catalogs.fleet.search`. The placement solver requires the product of TP,
PP and CP to divide the world size and the resulting DP degree to fit the global
batch. EP partitions the DP × TP × CP group rather than multiplying world size.
Sequence parallelism is a distinct choice only when TP exceeds one.

The same definition works in Python:

```python
from typing import Any
from proofline import analyze_cluster_training, recommend_cluster_training
from proofline.config import use_config
from proofline.serving.models import LLMConfig, resolve_llm_config

with use_config("examples/fleet.toml"):
    model: LLMConfig = resolve_llm_config("llama3-8b")
    ranking: dict[str, Any] = recommend_cluster_training(model)
    assert ranking["best"] == analyze_cluster_training(model)
```

Explicit call arguments take precedence. [Configuration layers](configuration.md)
are scoped to the current invocation. Tier selection first checks an explicit
topology object or name. Otherwise the first matching `fleet.routing.rules`
entry wins; its `names` (case-insensitive substring), `arch` (exact) and
`arch_prefix` selectors are alternatives. A custom list replaces the shipped
list. Set `fallback` for unmatched devices and `storage` for the default storage
path. A topology's `default_gpu` describes its conventional pairing; selecting
a topology never silently changes an explicit device.

## Replay a saved model and site

Save the model and environment independently. A site includes a device, format
table, topology, storage, reliability, wire response and latency constants.
The system image deliberately excludes rank count, tariff and checkpoint schedule.

```bash
proofline source compile --from llm llama3-8b -o model.json
proofline --config examples/fleet.toml constraints --gpu h100 --system -o site.json
proofline plan --from ir model.json --constraints site.json --mode train --batch-size 2 --seq-len 128 --grad-accum-steps 4 --lock-batch-size --json
proofline cluster train --from ir model.json --constraints site.json --world-size 24 --tp 2 --pp 2 --global-batch-seqs 96 --ckpt-mode sync_parallel_fs --ckpt-interval-min 12 --hourly-usd 2 --json
```

The same files work in a fresh interpreter, without the original configuration:

```python
from pathlib import Path
import proofline as pl

engine = pl.Engine(Path("site.json"))
model = pl.SemanticInput(Path("model.json"))
job = engine.plan(model, mode="train", batch_size=2, seq_len=128,
                  grad_accum_steps=4, lock_batch_size=True)
study = engine.cluster(model, action="train", world_size=24, tp=2, pp=2,
                       global_batch_seqs=96, checkpoint_mode="sync_parallel_fs",
                       checkpoint_interval_min=12, hourly_usd=2)
assert job["semantic_revision"] == study["semantic_revision"]
assert job["system_revision"] == study["system_revision"]
```

`proofline_plan` accepts the inline program as `target`; `proofline_cluster`
uses `model`. Both accept `constraints` as a device or system document. Supply
`entry`, `inputs`, `members` and `bindings` beside the program when it needs
linkage. CLI `cluster numbers` takes `--ir FILE`; other model actions take
`--from ir FILE`. A detached target defaults to zero price. A serving
request mixture can be provided as `--request-mix '[{"weight":1,"prompt_len":128,"gen_len":32}]'`
or the equivalent `request_mix` array. The SDK also accepts the public
distribution names `prompt_len_mean` and `gen_len_mean`.

`workload.request_mix` preserves the **joint** (prompt, generation) support,
sorted and normalized with duplicate buckets combined. `traffic_revision` binds
this distribution (or the supplied moments), arrival process, SLOs and depth
assumptions. Each layout's `request_mix_fits` mask follows that same order.
Admission charges full retained context, without prefix sharing, truncation,
sliding windows or swapping. For split pools the prompt must fit at prefill
and prompt + generation at decode. One request can shard across its TP ranks,
not borrow capacity from other EP lanes. A failing positive-mass bucket makes
the layout infeasible even if `mean_request_fits`; see
`unservable_request_fraction`. The batch cap reserves the largest bucket for
every slot. With means/CVs alone the tail and individual-fit fields are null;
the capacity decision is mean-only. These are analytical KV checks, not a
simulation of arrivals, allocator fragmentation, preemption or tail latency.
The latency approximation still uses traffic moments and prompt quantiles.

To bind an intended measurement before collecting data, supply an explicit
`arrival_qps` and `serving_context` (CLI: `--arrival-qps 2 --serving-context`
followed by one JSON object; same keys on MCP and Python):

```json
{"engine":"example","engine_version":"1.0","weights_revision":"weights-1",
 "window_id":"trial-1","expected_requests":100,"concurrency":8}
```

This is a **planned** post-warmup window, not an observation. `serving_identity`
lists the expected labels, image revisions, effective TP/EP, replica and
batch layout, cache policy and traffic/deployment revisions. The configured
concurrency is a run label, not a queue-depth prediction. `prediction_revision`
detects accidental edits to the saved forecast; it does not authenticate a log.

For `cluster reconcile --prediction plan.json --serving-log log.json`, record
the **actual** deployment and window in the log. Supply the fields named in
`serving_identity` independently (do not copy the prediction as evidence),
plus `evidence_kind: "observed"` for caller-attested observations. Use a JSON
object with that `identity` header and a `requests` array, or repeat the
fields on every JSONL/CSV record. Every request needs a distinct `request_id`,
positive finite `ttft_ms` and `tpot_ms` for that same request. Mixed header
and row labels must agree. Report synthetic inputs as `evidence_kind: "synthetic"`.

`parsed_evidence.serving_log` reports the independent labels and valid/paired
counts. Top-level revisions identify the forecast, **not** the log.
`serving_window` checks identity separately from coverage. P99 comparison
requires the entire planned window of at least 100 requests (a coverage
policy, not a statistical confidence guarantee). Unbound, incomplete and
synthetic serving inputs remain `UNVERIFIED` even when `numeric_status` agrees.
Only an eligible confirmed window may suggest a TTFT scale; it is not applied
automatically. `CONFIRMED` means numerical agreement within tolerance in the
reported scope, not independent authentication, SLO compliance or a guarantee
for another window. Other cluster traces retain numeric diagnostics, not
permission to recalibrate from an unbound log.

For tensor entries use `--batch-size` for B, `--seq-len` or `--prompt-len` for
new tokens T, and `--context-len` for a separate context S (defaults to T).
The corresponding Python and MCP keys are `batch_size`, `seq_len` or
`prompt_len`, and `context_len`. For example, a cross-attention projection
can specialize B=3, T=5, S=37 without rebinding the saved input shapes.

`plan --mode parallel` treats `--batch-size` as the global
batch. A fixed leading input extent is an indivisible per-invocation
microbatch: **global batch = DP × microbatches × fixed extent**. The planner
can accumulate several invocations even on one rank. Incompatible explicit
batches yield an empty frontier and explain the required extent. A symbolic
`B` lets the planner specialize candidate microbatches instead. For
`--mode train`, `--batch-size` is the current microbatch, and
`--lock-batch-size` evaluates concurrent job packing. For tensor LoRA, repeated
uses of one matrix share one frozen allocation and one adapter pair, while
each call contributes its own weight reads at `--base-quant` precision.

### What a live or saved plan prices

The CLI, MCP, SDK and standalone planners use the same estimates. A preset
or `LLMConfig` becomes a decoder entry. A live module is observed with the
selected physical formats. The same trace can be detached and priced
again without loading PyTorch. The model and runtime capabilities matter
when asking for more shapes: a live provider can be resampled, a symbolic
program can bind B, and an isolated observation fixes its original B.

```python
from torch import nn
import proofline as pl

model = nn.Sequential(nn.Linear(32, 64), nn.ReLU(), nn.Linear(64, 32))
engine = pl.Engine("h100", dtype="bf16")
sample = (7, 32)
live = engine.plan(model, mode="train", example_input=sample)
fixed = engine.plan(engine.capture(model, sample).semantic, mode="train")
assert live["parameter_elements"] == fixed["parameter_elements"]
assert fixed["batch_size_current"] == 7
```

The training step and its concurrent job seed share the observed gradient
boundary. Standalone distributed training includes input gradients when
capturing a live module; pass a saved observation to price its own boundary.
For LoRA on traces, `sample_batch_size` records the priced invocation;
`batch_size` and `seq_len` retain the nominal throughput convention.
`Q_hbm_per_gpu_MB` includes the transfers of each stage, including repeated
reads of a shared matrix. `Q_min_io_per_gpu_MB` gives the compulsory I/O
estimate at that same layout, optimizer and communication schedule.
Pass the priced step as `report=` to `prove_distributed_step_z3` or
`emit_distributed_lean4_certificate` to certify it without another capture.

The collective APIs project a `SystemIR` directly; rank count determines
whether the modeled path crosses the spine. `residual_gpu_envelope` derives a
new physical image before returning the GPU view. This scales dense and
sparse rates, private overrides and explicit memory tiers together. The
original ISA, format aliases and storage widths remain available through
`residual.constraint_ir()` even after the creating configuration is gone.

### Evaluate or replay a fixed layout

When you know the placement, pass a strategy instead of searching. For
example, two data replicas, two tensor shards and three microbatches give
four ranks and a local microbatch of 4 for a global batch of 24:

```bash
proofline plan --from ir model.json --constraints site.json --mode parallel --phase train --seq-len 128 --batch-size 24 --strategy dp=2,tp=2,microbatches=3
```

```python
query = dict(mode="parallel", phase="train", seq_len=128, batch_size=24)
layout = pl.ParallelStrategy(dp=2, tp=2, num_microbatches=3)
fixed = engine.plan(model, **query, strategy=layout)
assert fixed["batch_per_dp_microbatch"] == 4
search = engine.plan(model, **query, world_size=4)
if search["best"]:
    replay = engine.plan(model, **query, strategy=search["best"]["strategy"])
    assert replay["T_step_floor_us"] == search["best"]["latency_us"]
```

The `strategy` field of `proofline_plan` accepts this same result object:
`{"dp": 2, "tp": 2, "num_microbatches": 3}`. The command's `--strategy`
uses the existing parallel grammar, including `zero`, `sp` and `protocol`.
The rank count follows DP × TP × PP × CP. A supplied world size must agree.
An explicit strategy returns one layout report, including over-capacity
estimates. An omitted strategy returns the ranking and frontier.

Tensor plans default to `train`; choose `forward` to omit the backward pass.
A decoder defaults to `both` (prefill and decode); select `prefill`, `decode`
or `both` for generation, or `train` for the graph with full-sequence logits
and gradients. Use `--prompt-len` or `--seq-len` for token length and
`--gen-len` for the decode horizon. Decoder vocabulary tables with wider
storage retain their own widths in parallel inference, adapter planning,
cluster training, checkpoint sizing and ranking. Tied tables occupy one
allocation, at the wider requested precision.

The parallel solver models two network levels. A system image supplies the
scale-up domain (which can span hosts) as its local domain, and the outermost
traversed leaf or spine as its striped uplink. Use `cluster train` or
`cluster recommend-train` for the full topology, storage and failure model.
`cluster serve` and `Engine.cluster(..., action="serve")` use the command
world-size convention; the direct `analyze_cluster_inference` API retains
its separate default.

## What to tune

| Quantity | Configuration source |
|---|---|
| Rates, startup and rank locality | [topologies](../proofline/config/data/topologies.json), [storage](../proofline/config/data/storage.json). Decimal GB/s, microseconds except the explicitly named millisecond fields. Capacity and reported large storage sizes are binary GiB. |
| Failure process, rank jitter and checkpoint mode | [reliability](../proofline/config/data/reliability.json). Annual failure rates per device/node, CV and heavy-tail probability as fractions. Use the `default` entry for the CLI or pass a named `CLUSTER_RELIABILITY_PRESETS[key]` to the Python API. |
| Resource prices and placement search | [fleet](../proofline/config/data/fleet.json). `wire` controls congestion and overlap; `training` controls work, retention, pipeline penalties, optimizer and communication reservations; `search` sets candidate lists and constraints; `serving` controls batching, routing, KV transfer and SLO ranking. `latency` vectors are register, shared-memory, L2, DRAM nanoseconds. `roi` controls single-assumption sensitivity experiments. |
| Optimizer state, concurrent packing and saturation | [optimizers](../proofline/config/data/optimizers.json), [training](../proofline/config/data/training.json). State bytes are per parameter. Cluster training adds `master_bytes` to optimizer state when updates are enabled. |
| Distributed module/LLM solver | [interconnects](../proofline/config/data/interconnects.json), [interconnect_rules](../proofline/config/data/interconnect_rules.json), [parallel_policy](../proofline/config/data/parallel_policy.json). Here the highest priority matching rule wins; all its supplied predicates must match. Explicit fabric selection takes precedence. |
| Defaults for standalone custom resources | [fleet defaults](../proofline/config/data/defaults/fleet.json) and [cluster command defaults](../proofline/config/data/defaults/commands.json). Direct Python `analyze_cluster_inference` keeps its historical `defaults.fleet.serve_world_size`; the CLI and MCP share `defaults.cluster.world_size`. |

## Planning workloads from Python

The public planners resolve omitted arguments at call time. An explicit value,
including `False`, `0` or one device, takes priority over the active snapshot.
For example, the following configuration describes the same LoRA workload for
Python, `proofline plan llama3-8b --mode lora` and the MCP plan tool:

```toml
[defaults.plan]
gpu = "h100"
dtype = "fp16"

[defaults.plan_lora]
lora_rank = 24
batch_size = 5
seq_len = 320
base_quant = "fp8"

[defaults.fleet_api]
lora_checkpointing = false
lora_target_modules = 4
post_training_reserve_gib = 0.0
```

```python
from proofline import analyze_lora_training
from proofline.config import use_config
from proofline.serving.models import resolve_llm_config

with use_config("training.toml"):  # the document above
    model = resolve_llm_config("llama3-8b")
    assert analyze_lora_training(model)["lora_rank"] == 24
    assert analyze_lora_training(model, rank=8)["lora_rank"] == 8
```

- `defaults.plan` inherits GPU and dtype from `defaults.analysis`. Mode-specific
  arguments use `plan_lora`, `plan_grpo` (where `batch_size` counts prompts),
  `plan_diffusion` and `plan_parallel`. For parallel search a count such as
  `4xh100` precedes `plan_parallel.world_size`. Explicit `world_size` or GRPO
  `num_gpus` takes precedence over that count. For fixed distributed layouts,
  the strategy itself determines rank count.
- Direct `analyze_grpo_step` historically selects H100. Its device order is
  the call argument, `defaults.plan.gpu`, `catalogs.training.lora.grpo_gpu`,
  then `defaults.analysis.gpu`. Set `grpo_gpu` to JSON `null` to inherit the
  same analysis device as CLI/MCP, or set `defaults.plan.gpu` for all three.
- Shared training accumulation, LLM prompt length, standalone batch size,
  packing workload quantization and background utilization use the
  corresponding `defaults.legacy` fields. The [fleet API defaults](../proofline/config/data/defaults/fleet_api.json)
  keep distinct workload conventions: one token for decode packing, 64 for
  distributed inference, and a global batch of eight for parallel search.
  The standalone packing sweep and the sweep embedded in saturation analysis
  use `fleet_api.packing_max_jobs` and `catalogs.training.saturation.packing_max_jobs`
  respectively. Packing reports and certificates share the mode and reserve.
- `reconcile_cluster_evidence` uses `defaults.cluster.tolerance_pct`. See
  [the executable examples](../tests/fleet/test_api_defaults.py) for replay,
  nested overrides and comparison to the shared command path.

## Boundary and interpretation

Python resolves configuration, imports model metadata, captures PyTorch
module costs at requested batch shapes and renders the selected outcomes.
The native workload-planning context owns searches and their selection
criteria. Its services consume typed facts rather than other reports:

- [ClusterTraining](../cpp/include/proofline/planning/cluster_training.hpp)
  snapshots model, fabric, budget, recovery policy and tariff. One evaluation
  path handles a single layout, a batch of candidate layouts, the top-K
  frontier and one-variable sensitivity experiments. Ties use the original
  grid order and historical reporting precision.
- [Cluster serving](../cpp/include/proofline/planning/cluster_serving.hpp)
  resolves placement, KV capacity, request distributions, batch selection,
  prefill/decode split, network congestion and economics in one native study.
  The [queue kernel](../cpp/src/planning/fleet/queue.cpp) integrates maximum-depth
  survival over the sorted support, with memory independent of the largest
  depth. Queue and tail estimates remain conditional on the input distribution.
  The colocated and split strategies share the same target and links; account
  for KV transfer along with independent latency limits, as motivated by
  [DistServe](https://www.usenix.org/conference/osdi24/presentation/zhong-yinmin).
- [Parallel search](../cpp/include/proofline/planning/parallel.hpp) publishes
  the required batch shapes and consumes a prepared model or module profiles.
  The evaluation and recommendation paths share layout arithmetic, protocol
  selection, overlap, resource budgets and trajectory accounting. Latency
  objectives keep TTFT, TPOT and end-to-end time distinct.
- [Saturation and packing](../cpp/include/proofline/planning/saturation.hpp)
  price updates, saved activations, optimizer state and concurrent jobs.
  The step profile distinguishes rematerialization assumptions from observed
  gradients. A prefix scan prices through P jobs in O(P) work. Actual resource
  sharing depends on the platform, including
  [CUDA MPS](https://docs.nvidia.com/deploy/mps/latest/architecture.html).
- [Post-training](../cpp/include/proofline/planning/post_training.hpp) accepts
  an architecture or captured module costs and evaluates LoRA, GRPO and
  diffusion scenarios. These are separate workloads, with the same prepared
  physical resource and model conventions used by
  [deployment](serving.md#native-deployment-study).
- Distinguish application payload and physical bus traffic when calibrating
  with [NCCL tests](https://github.com/NVIDIA/nccl-tests/blob/master/doc/PERFORMANCE.md).
  The overlap and activation multipliers are tunable analytical approximations,
  inspired by [DeepEP](https://github.com/deepseek-ai/DeepEP),
  [DualPipe](https://arxiv.org/abs/2412.19437) and
  [zero-bubble schedules](https://arxiv.org/abs/2401.10241). They should be
  fitted to the deployment using the `cluster reconcile` telemetry path.
  They describe the modeled execution; they do not capture every runtime choice.

## Migration evidence — 2026-12-22

Linux x86-64, CPython 3.13.5, CPU PyTorch 2.16.0, baseline `29fd769`.
The differential run compared 1,366 complete cluster reports (six fabrics,
five operations over different rank counts and strides, dense and MoE
training and serving, and search). The report values agreed exactly.
Another 2,835 distributed reports agreed at relative tolerance 1e-12 and
absolute tolerance 1e-10; 108 packing/concurrency reports agreed exactly.
[Executable site, override and search cases](../tests/fleet/test_cluster_program.py)
also exercise non-power-of-two placements and nested configuration lifetimes.

The following medians measure **host CPU time per public call**, not modeled
GPU performance. Each revision ran in its own Python process; one warm-up and
a pilot set repeat counts for roughly 25 ms per sample (minimum one call),
then seven samples used `time.thread_time`. The host was shared during the
migration. Use [the paired comparison harness](performance.md) for controlled
comparisons.

| Public workload | Reference | Native |
|---|---:|---:|
| `recommend_cluster_training`, DeepSeek-V3, 1,024 GB200, FP8, global batch 2,048, top 3 | 496.12 ms | 10.81 ms |
| `analyze_cluster_inference`, 256 GB200, DeepSeek-V3, EP64, depth probabilities 1:0.70, 4:0.20, 8:0.08, 16:0.02 | 7.63 ms | 1.70 ms |
| `analyze_cluster_inference`, 8,192 H100, Llama-3-70B, default workload | 59.03 ms | 4.18 ms |
| `analyze_adaptive_depth_batching`, depths 1:0.999 and 32,768:0.001, batch 32 | 14.41 ms | 11.55 µs |

For a single collective, Python validation, policy lookup and report construction
are significant. A separate pinned comparison of 24 alternating pairs of
1,000 calls (five operations, ranks 2 through 8,192, varying payloads on
`h100_8gpu_ib_ndr_oversub2x`) was close: 25.47 vs 25.89 µs per call. The native
batch paths avoid building intermediate collective dictionaries during search.


### Native application migration, baseline 6b2409a (2026-12-22)

Linux x86-64, CPython 3.13, GCC 14 shared development build. Differential
replays covered 80 cluster training reports, 500 cluster serving scenarios,
72 training/packing workloads, 481 distributed analyses or recommendations,
and 28 post-training workloads. Distributed floating-point comparisons used
relative and absolute tolerances of 1e-12; the other report fields matched.
The scenarios exercised dense prefixes in MoE models, non-power-of-two
fleets, different ZeRO stages, checkpoint policies and shared-process packing.
See the executable [training](../tests/fleet/test_training_study.py),
[serving](../tests/fleet/test_serving_application.py),
[distributed](../tests/fleet/test_distributed_native.py) and
[saturation](../tests/fleet/test_saturation_service.py) journeys.
