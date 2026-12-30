# Configurable model and serving analysis

A preset, local configuration, Hub ID or inline `LLMConfig` is a frontend
for the same [decoder program](../proofline/serving/ir.py) that a worker
can receive as a saved image. [Generation](../proofline/serving/generation.py),
SLO planning, expert placement and launch sizing consume a prepared native
model and a bound device. One [encoding](../cpp/src/planning/encoding.cpp)
resolves physical layouts, unsupported sparse modes and the model's
vocabulary-table hints. An explicit table precision takes precedence.
The [inference kernel](../cpp/include/proofline/inference.hpp) receives
that projection and the request, independent of how the inputs arrived.

## Fit two saved images

Compile the model and **one device** independently. The third input is the
query: request lengths, deadlines, number of devices, encoding, price and
search policy. A saved model can move to another fleet without the original
model catalog, checkout, HF configuration, weights or GPU.

```sh
proofline source compile --from llm llama3-8b -o build/fit-ir/model.json
proofline constraints --gpu h100 -o build/fit-ir/h100.json
proofline constraints --gpu h200 -o build/fit-ir/h200.json
proofline fit --from ir build/fit-ir/model.json --constraints build/fit-ir/h100.json \
  --num-gpus 1 --hourly-usd 2.80 --quant w4a16 --prompt-len 4096 --gen-len 512 \
  --tpot-slo-ms 10 --compare-constraints build/fit-ir/h100.json=2.80 \
  --compare-constraints 2xbuild/fit-ir/h200.json=3.40 --html build/fit-ir/report.html --json
```

For the packaged H100 profile, 3.739 GiB of weights and 576 MiB of KV
per sequence admit a batch of 111. Under the 10 ms token deadline the
selected colocated batch is **50**, with TTFT 123.05 ms, TPOT 9.879 ms,
2,310.3 modeled output tokens/s and $0.3367 per million output tokens.
At 50 ms the same inputs select batch 111 and 2,378.0 output tokens/s.
Inspect `colocated_best` as well as `batch_sweep`: refinement can select
an intermediate batch absent from the coarse geometric grid.

A `--compare-constraints [Nx]FILE[=USD]` entry adds one alternative;
`--compare-gpus` can add named offers to the same ranking. The primary
choice stays separate. One detached device has no implicit rental price:
zero encodes unknown and ranks behind known prices at equal SLO status.
Each offer resolves its own storage widths, activation layouts, aliases,
capabilities, bandwidth, transfer rates and available memory. Compare
`constraint_revision`, even when multiple rows share a name.
Serving policy, quantization conventions and sweep definitions still come
from the query's configuration. Retain the same configuration to replay
custom policies. `--model-ref` changes the weight reference in commands;
an empty reference still permits placement and offload analysis.

### Exact cached prefill

For an observed request, use `--prompt-len T --context-len S`. The decoder
processes **T new tokens** with exactly **S − T cached tokens**. This differs
from a population estimate: `--prefix-hit RATE` uses a full prompt length and
the configured cap on expected cache hits. Choose one convention per request.
The exact count survives even when it represents a hit rate above the cap.

```sh
proofline fit --from ir build/fit-ir/model.json --constraints build/fit-ir/h100.json \
  --quant w4a16 --prompt-len 1 --context-len 4096 --gen-len 7 --json
```

The report contains `prompt_len=1`, `context_len=4096`,
`prefix_cached_tokens=4095` and 512.875 MiB of KV per sequence at the
end of generation for this Llama 3 8B example. The SDK and MCP use
`prompt_len`, `context_len`, `gen_len`. The single-request
[check](analysis.md) and [solve](program.md#price-a-saved-invocation)
use the same axes and workload revision. For prompt-only billing,
`fit` counts all logical input tokens, including the cached part.

For ordinary tensor entries the two lengths bind T and S independently.
A cross-attention query can be longer than its key sequence. The serving
planner uses the linked graph's actual tensor storage, rather than inventing
an implicit cache for it.

### Python and C++

```python
from pathlib import Path
import proofline as pl

model = pl.prepare_serving_ir(Path("build/fit-ir/model.json"))
h100 = pl.load_constraints("build/fit-ir/h100.json")
h200 = pl.load_constraints("build/fit-ir/h200.json")
engine = pl.Engine(h100)
result = engine.fit(model, hourly_usd=2.80, tpot_slo_ms=10,
                    compare=[pl.FitTarget(h100, 1, 2.80), pl.FitTarget(h200, 2, 3.40)])
assert result.slo["colocated_best"]["batch_per_replica"] == 50
assert result.slo["constraint_revision"] == h100.revision()
assert pl.Engine(h200).fit(model, num_gpus=2).slo["fits_vram"]
```

`pl.compile_serving_ir(selector_or_llm_config)` produces an editable
`proofline.source.v1` dictionary. `Engine.fit` accepts this dictionary,
its `program` member, a `Path`, a prepared model or the original selector.
A string retains its existing LLM selector meaning. Use
`prepare_serving_ir` to reuse an immutable native projection across
requests. Select an ordinary program's root with `entry=` and specialize
`inputs=`, `members=` and `bindings=` as in [source link](source-ir.md).
For separately compiled units, supply `proofline.source.from_ir([unit, library])`.
[MCP](mcp.md) takes the same documents inline.

A `SemanticInput` preserves definitions and binding identity as well as the
native projection. For instance, these two entry points return the same SLO
report, including the semantic, binding, workload and constraint revisions:

```python
import proofline as pl

model = pl.SemanticInput(pl.compile_serving_ir("llama3-8b"))
machine = pl.compile_constraints("h100")
query = dict(prompt_len=7, context_len=4096, gen_len=16, quant="w4a16")
plan = pl.Engine(machine).fit("llama3-8b", **query)
assert plan.slo == pl.Engine(machine).fit(model, **query).slo
assert plan.slo["prefix_cached_tokens"] == 4089
assert pl.analyze_llm_generation(model, machine, **query)["prefix_cached_tokens"] == 4089
```

A prelinked native model alone retains geometry and accepts new machines
and requests. Keep the semantic image too when matching source revisions.
For C++ callers, `Engine::fit(ModelShape, ...)` and
`Engine::fit(Program, ...)` both bind the engine's full constraint image.
This includes [machine-local aliases](../cpp/tests/application/serving_ir.cpp)
even for a bare shape.

```cpp
#include <proofline/proofline.hpp>
#include <array>
#include <cassert>

int main() {
    using namespace proofline;
    namespace d = planning::deployment;
    namespace s = application::serving;
    const auto program = planning::decoder_program(
        {d::builtin_model("llama3-8b"), "Llama-3-8B", "owner/weights"});
    const auto target = resources::builtin_constraints("h100");
    const std::array offers{s::Target{resources::builtin_constraints("h200"), 2, 3.40}};
    auto workload = d::builtin_scenario();
    workload.tpot_ms = 10;
    const auto result = Engine(target).fit(program, 1, "w4a16", 2.80, workload, offers);
    assert(result.launch && result.launch->batch == 50);
}
```

Use [`application::serving::Model`](../cpp/include/proofline/application/serving_ir.hpp)
to retain a selected semantic entry across targets. `study` and `offer`
expose the same two steps for customized policies and encodings. The
[installed native journey](../cpp/tests/application/serving_ir.cpp) exercises
the standalone API. The Python bridge reuses the native source image
reader, linker, study and target binding; CLI and MCP share one
[host request](../proofline/host/serving.py).

### What the semantic entry establishes

| `semantic_kind` | Selected computation | Placement and costs |
| --- | --- | --- |
| `decoder` | [Compact decoder dialect](../cpp/src/planning/decoder_ir.cpp), compiled from a preset, recipe, HF config or inline parameters. | Original decoder model including MLA, hybrid/windowed attention, routing, TP/DP, KV residency, expert placement and launch sizing. |
| `source_decoder` | [Recognized homogeneous causal decoder](../cpp/src/application/source_decoder.cpp) from linked computation, projection shapes, state sharing and invocation counts. | Same architecture-level estimates; inspect `geometry`. Position tables, normalization parameters and biases outside that model are excluded. Use `--model-ref` for compatible runtime commands. |
| `tensor` | [Linked tensor invocation](../cpp/src/performance/tensor_work.cpp) from Python, tensor spec or a complete trace. | Live activations, resident state and invocation work. Scale by independent replicas; only a decoder supplies the TP sharding law, KV policy and LLM launcher. |

The decoder dialect saves a fold of embedding → mixer → routing → FFN
over decoder layers, followed by logits. Operation attributes store the
resolved FFN matrix count, heads, optional fields, numerical hints and
other structural facts. The reader checks SSA edges, result, effect and
dialect version. For example, change only `n_kv_heads` on the
`decoder.mixer` term from `"8"` to `"4"` in the saved Llama image: its
KV requirement falls to 288 MiB, even when the name stays unchanged.
The versioned [model reader tests](../cpp/tests/planning/decoder_ir.cpp)
compare all built-in shapes, devices and sweep encodings.

A Python model with a causal grouped-query block, tied input/output tables
and a repeated gated feed-forward block is exercised by the
[checkout-removal test](../tests/serving/test_source_decoder.py).
Where an otherwise eligible Python decoder omits the token shape, the
serving projection tries a first input of `[B,T]:int64`. Ambiguous control
flow needs a concrete trace. An arbitrary graph can also be priced directly:

```sh
proofline source compile examples/source_ir -o build/fit-ir/projection.json
proofline fit --from ir build/fit-ir/projection.json --constraints build/fit-ir/h100.json \
  --entry Projection --input x=B,T,16:bf16 --quant bf16 --num-gpus 2 \
  --hourly-usd 2.8 --prompt-len 128 --gen-len 0 --json
```

Each request here has 128 rows. The two products require 2,097,152 FLOPs
and 8,192 parameter elements. Peak live storage for one invocation is
`128 × (16 + 256) = 34,816` activation elements. Shared state occupies
memory once; each operand use contributes traffic. Views extend the life
of their base. Floating buffers use activation width. Integer indices and
boolean masks retain their declared widths when choosing [the peak live
set](graph.md#replaying-saved-graphs-at-mixed-precision). The model uses logical
allocations and the requested encoding, excluding physical allocator
padding, kernel-specific scratch and compiler fusion.

For tensor queries, `B` denotes concurrent requests per replica, `T`
the uncached prompt length or one decode token, and `S` the full context
including the current token. A fixed graph without a free `B` is one
request, regardless of its internal tensor dimensions. A prompt invokes
the graph once; a positive generation length adds one invocation per step.
Use `--gen-len 0` for a single forward and read `best_requests_per_s`;
token units always use the supplied logical request lengths.
`tensor_work` reports prefill demand at `tensor_work_batch`,
`activation_peak_per_request_MiB` includes the maximum over decode, and
`max_batch_per_replica` inverts the live footprint. A metadata-only graph
carries `throughput_status=no_device_work`. Unsupported operations and
missing bindings identify the unresolved site instead of contributing
zero. These are analytical capacity predictions, not arrival-process or
tail-latency measurements; see [fleet modeling](fleet.md) for queueing.

## Native deployment study

[Workload planning](domain-map.md) owns the population, economic objective,
SLOs, placement and launch decisions. The resource profile owns physical
capacity and throughput. A rental price belongs to an offer rather than to
the identity of that profile: varying the tariff must change the unit cost
without changing the work or the selected batch.

The [standalone C++ SDK](../cpp/include/proofline/planning/catalog.hpp) is a
consumer of the same installed library as the Python bindings. Bundled model
shapes, serving policies, format conventions, sweep definitions and per-device
prices are generated at build time from the package catalogs. This path
needs no Python runtime, model weights, JSON parser or GPU.

```cpp
#include <proofline/planning/catalog.hpp>
#include <proofline/resources/catalog.hpp>
#include <array>
#include <iostream>

int main() {
    namespace d = proofline::planning::deployment;
    const auto offers = std::array{
        d::builtin_offer("h100", "w4a16"),
        d::builtin_offer("h200", "w4a16"),
    };
    const auto result = d::builtin_fit(
        "llama3-8b", "h100", 1, "w4a16", d::builtin_scenario(), offers
    );
    const auto& choice = result.recommendation.primary;
    std::cout << choice.meets_slo() << " " << result.launch.batch << " "
              << choice.objective.tokens_per_second << '\n';

    // Reprice a deployment on an independently supplied physical profile.
    const auto& profile = proofline::resources::builtin_target("h100");
    const auto repriced = d::fit(profile, d::builtin_model("llama3-8b"), 1,
                                 "w4a16", 1.40);
    std::cout << repriced.recommendation.primary.objective.usd_per_million << '\n';
}
```

The [native example](../cpp/tests/planning/catalog.cpp) and
[Python counterpart](../tests/serving/test_deployment.py) use 4,096 prompt and
512 output tokens. With the bundled H100 profile, both choose batch 111,
2,378.0 modeled output tokens/s and $0.3271 per million output tokens. These
are cost-model results. Results for different operating assumptions should
carry their corresponding profile and scenario.

Use a [Study](../cpp/include/proofline/planning/deployment.hpp) directly for
a custom model, rate table or search policy. `assess` handles one offer;
`compare` retains original offer IDs, including duplicates, while ranking;
`sweep` preserves format order. `fit` evaluates all three in one request.
[Encoding](../cpp/include/proofline/planning/encoding.hpp) combines device
capabilities with group metadata, sparsity, unpacking and the effective KV
format. Python resolves arbitrary configuration overlays and invokes the
same service. [Launch planning](../cpp/include/proofline/planning/launch_plan.hpp)
consumes a typed recommendation, optionally evaluating tiered expert placement.
Only the edge renderer formats commands and notes.

## Try a mixed-window deployment

Save this [configuration](configuration.md) as `study.toml`:

```toml
version = 1

[catalogs.models.edge]
extends = "llama3-8b"
name = "GQA mixed windows"
n_layers = 24
sliding_window = 2048
num_sliding_layers = 18
num_full_layers = 6

[catalogs.devices.lab]
extends = "h100"
name = "Lab accelerator"
BW = 2.7e12
hourly_usd = 1.75

[catalogs.serving.small_fleet]
extends = "inference"
tp_degrees = [1, 2]
kv_pool_util = 0.78
allow_pd_disagg = false

[defaults.serving]
policy = "small_fleet"
prompt_len = 32768
gen_len = 128
quant = "w4a16"

[defaults.fit]
target = "edge"
gpu = "2xlab"
prompt_len = 32768
gen_len = 128
quant = "w4a16"
```

```bash
proofline config validate study.toml
proofline --config study.toml fit
proofline --config study.toml fit --gen-len 256 --json
```

In the first fit, each sequence retains
`(6 × 32896 + 18 × 2048) × 8 × (128 + 128) × 2 = 959447040` bytes
of KV state, or 915 MiB. The multiplier 2 is the BF16 cache element size,
independent of four-bit weight storage. Logical retention counts global and
local layers separately, following the distinction in the
[vLLM hybrid cache design](https://docs.vllm.ai/en/stable/design/hybrid_kv_cache_manager/).
The estimate excludes allocator block padding. The two-device rate is
$3.50 per hour in this hypothetical example. A catalog name identifies
architecture parameters; generated launch examples still require the model
checkpoint or repository accepted by the selected runtime.

The equivalent Python calls:

```python
from typing import Any
from proofline import (
    LLMConfig, analyze_llm_generation, analyze_serving_slo,
    resolve_llm_config, use_config,
)

with use_config("study.toml"):
    model: LLMConfig = resolve_llm_config("edge")
    one: dict[str, Any] = analyze_llm_generation(model, "lab")
    fleet: dict[str, Any] = analyze_serving_slo(model)
    assert one["kv_bytes_per_sequence"] == 959447040
    assert fleet["kv_per_seq_MiB"] == 915
    assert fleet["fleet_hourly_usd"] == 3.5
```

The single-replica Python call reads [defaults.serving](../proofline/config/data/defaults/serving.json).
Fleet requests inherit [defaults.fit](../proofline/config/data/defaults/commands.json);
explicit function arguments and CLI flags override their respective request
defaults. Both use the selected serving policy. A nested `use_config` creates a
separate snapshot, including the cache of lowered machine and precision inputs.

## Interpreting speculative windows

For conditional prefix acceptance `alpha`, one round produces a base token
plus accepted drafts, with mean `1 + alpha + ... + alpha**gamma`. The
stationary model divides `V + gamma*(D+c)` by this mean. Strict improvement
is possible iff `alpha*V > D+c` without a window limit. This says nothing
about a particular implementation preserving the target distribution.
For a separate finite check of candidate control flow and output probabilities,
see [probabilistic protocols](protocols.md).

The rational `speculative_decoding_exact_bounds` defaults to an uncapped
search; the native floating evaluator defaults to 64. `search_truncated`
means one more draft would **strictly** help, not merely that the selected
window equals the limit. At `(alpha,V,D,c)=(0.99,10,0.1,0)` the uncapped
answer is 113; a 64-token cap returns 64 with truncation.

`prove_llm_trajectory_z3(..., spec_alpha=..., spec_draft_ratio=...)` marks
`proven` for the **base latency model only**. Optional speculation uses the
mean base decode floor (picoseconds), linear draft cost and constant verify
cost. `steady_state_gamma` respects `spec_max_gamma` (default 32).
`optimal_gamma` also requires a whole first round to fit in `gen_len`;
it minimizes the stationary ratio on that restricted domain, not the cost
of a finite request. Shrink the window again as the remaining length falls.
Neither protocol correctness, speedup nor the separate KV estimate is
certified by the trajectory proof.

### GGUF acceptance inputs

For `analyze_gguf_generation` and `advise_gguf_graph`, set `spec_tokens=K`
and optionally pass, for example:

```python
acceptance = {"spec_tokens": 4, "metric": "conditional_step_acceptance", "value": 0.6}
```

This yields **2.3056** output tokens per full cycle. The policy
`spec_accept_ratio=0.6` instead means the fraction of drafted tokens accepted
(`accepted_over_drafted`), yielding **3.4**. Other metrics are
`accepted_draft_tokens_per_cycle` (0…K), `emitted_tokens_per_cycle` (1…K+1),
or `accepted_drafts_per_round` (nonempty list of integers, 0…K). The optional
`window` labels the sample. The legacy scalars `expected_accept_tokens` and
`mean_accept_len` both mean **total output**, including the base token.
Specify one representation only. Neither a scalar nor a supplied ledger
proves its own origin; inspect `speculative.acceptance.source`. Likewise,
`measured_cycle_ms` is an unverified caller assertion, not a paired report.

The advisor fits a constant conditional probability to this one window's
mean and extrapolates it to missing K. To replace extrapolations, pass
`acceptance_by_window=[{"spec_tokens": 2, "metric": "accepted_drafts_per_round", "value": [2, 2, 1]}]`
to the advisor. Use distinct additional windows within the sweep. Each
`window_model.k_sweep` row reports its input or `extrapolated=true`. K=0
is the ordinary decoding fallback, not a fit. Different
prefix survival distributions can give the same mean; this extrapolation is
a modeling assumption. Verify the actual output distribution and measure
each proposed window. Estimates are for full cycles, not the final short
tail of a request.

## Prompt-only requests

```bash
proofline fit llama3-8b --gpu 4xh100 --gen-len 0 --compare-gpus h100,4xh100
```

For generation, colocated `output_tok_per_s` is an **analytical full-request
rate**, not a measurement or a pure-decode rate. With batch B per replica,
R replicas and G decode steps, the serialized model charges
`batch_service_ms = batch_prefill_ms + G × pure_decode_TPOT_ms` and returns
`1000 × R × B × G / batch_service_ms`. Prefill covers all B prompts, including
collectives and the effect of cached prefixes, even without chunking and at
B=1. Machine-readable generation rates retain unrounded values. Prices use
the same underlying rates. TTFT is an isolated prompt estimate (the probe
batch for a constrained tensor program); TPOT includes a heuristic chunk
interference term for the SLO. Neither estimates queueing or guarantees that
all requests will experience these latencies under saturation. Splitting
phases instead limits request rate by the slower pool.

With zero generated tokens the work ends at prefill. The native sweep evaluates
each entire input batch and charges its collective latency. The TTFT budget
limits prefill completion time; TPOT and prefill/decode splitting do not apply.
Fleet throughput counts logical input tokens, including cached prefixes:
`batch × replicas × prompt_length / prefill_seconds`. Comparisons rank feasible
devices by input price and input throughput. Single-replica `check` reports
`input_tokens_per_sec`; `fit` and its quantization sweep report
`best_input_tok_per_s`, `best_usd_per_1m_input_tokens` and `best_prefill_ms`.
If no candidate meets the budget, the best latency is null and `fits_vram`
distinguishes a capacity miss from a timing miss.

For compatibility, numeric output rates, output prices and decode timings are
zero placeholders. Consumers should check
`output_metrics_status = "not_applicable_prefill_only"` before displaying them.
In particular, zero here is not a free output-token offer. GGUF uses the
prompt-only context and skips speculative draft loading. MoE offload keeps
residency and host capacity estimates while excluding any hypothetical
decode rates. See the [API, CLI and MCP checks](../tests/serving/test_prefill_economics.py).

## What belongs where

| Editable catalog | Meaning |
|---|---|
| [models](../proofline/config/data/models.json) | Native model dimensions, experts, cache geometry, SSM and vision metadata. |
| [model_formats](../proofline/config/data/model_formats.json) | Field aliases in priority order, activation families, vision and module conventions. |
| [formats](../proofline/config/data/formats.json), [quantization](../proofline/config/data/quantization.json) | Storage and activation bytes, execution rates, default cache type, group metadata, software unpack cost. |
| [quantization_sweeps](../proofline/config/data/quantization_sweeps.json) | Named sequences of formats, group sizes and cache types. Select with `defaults.fit.sweep`. |
| [serving](../proofline/config/data/serving.json) | FLOP coefficients, compressed-cache stride, unpack tile, link latency, batch grid, SLO refinement and deployment preferences. Select with `defaults.serving.policy`. |
| [routing](../proofline/config/data/routing.json) | Top-K layer defaults, padding, gate cost and tiered placement. Select with `defaults.serving.routing`. |
| [ggml](../proofline/config/data/ggml.json), [gguf](../proofline/config/data/gguf.json) | Packed block geometry shared with the graph advisor; header conventions, tensor markers and fallback layout. Select via `defaults.serving.gguf`. |

For example, define an experimental six-bit weight format without adding
device conditionals. The group descriptor contributes four bytes per 64
weights, so the effective size is `0.75 + 4/64 = 0.8125` bytes per weight.

```toml
[catalogs.formats.w6]
storage_bytes = 0.75
activation_bytes = 2

[catalogs.quantization.w6]
extends = "w8a16"
kv_dtype = "fp8"
group_metadata_bytes = 4

[catalogs.quantization_sweeps.mixed]
formats = [{fmt = "bf16"}, {fmt = "w6", group_size = 64}]

[defaults.fit]
sweep = "mixed"
```

An unregistered precision raises a diagnostic instead of charging a guessed
two bytes. Explicit KV types take precedence over a device's default fallback.
The `unpack_cost` values are incremental modeling assumptions: the original
four-bit coefficient comes from the [V100 report](https://github.com/kongtou20070406/proofline/issues/7).
Only the exposed part contributes to prefill latency. The Z3 and Lean
trajectory certificates use the analytical prefill floor before this estimate.

Hub resolution checks local snapshots first, preferring
[refs/main](https://huggingface.co/docs/huggingface_hub/guides/manage-cache#refs).
`--online` allows fetching a missing config. A partially specified HF model
reports which core dimensions came from defaults; an empty object or malformed
dimension raises a source-aware error. Native catalog entries can intentionally
inherit all their dimensions. Legacy module imports and older serialized
`LLMConfig` instances remain readable.

## Mechanisms and interpretation

- [Decode integration](../cpp/src/planning/inference.cpp) counts previous cache reads
  separately from attention on the current token. Between changes of window,
  sparse budget, and resource bottleneck, the work and time curves are affine.
  Their exact real-arithmetic sums follow from the two endpoints. The kernel
  bisects at changes, grouping compressed reads by residue class or compression
  bucket. With a fixed limiter and dense context the cost is constant in the
  number of generated tokens. The formal backend can request the complete
  step stream. [Native tests](../cpp/tests/planning/inference.cpp) replay it against
  integrated estimates, including zero decode steps and mixed windows.
- [Native serving search](../cpp/src/planning/deployment.cpp) chooses candidate
  tensor parallel degrees, prices all grids, and refines the SLO boundary
  within the same call. The [report adapter](../proofline/serving/economics.py)
  preserves the UI schema. The optional prefill/decode split uses the two integer neighbors
  of the intersection of ingress and egress capacity. Equal decode capacities
  within eight floating-point ULPs favor lower latency, then smaller batches.
  This avoids a large batch being chosen solely by summation roundoff.
  [DistServe](https://arxiv.org/abs/2401.09670) motivates separate latency
  objectives; this solver estimates steady-state resource limits, not production
  queueing or an empirical throughput guarantee.
- [Expert routing](../cpp/src/planning/routing.cpp) constructs balanced, collapsed and
  skewed load witnesses. Pass `loads=[8, 3, 0, 0, 5]` to
  `analyze_moe_routing_bounds(MoELayerConfig(n_routed_experts=5, top_k=2), 8, ...)`
  to evaluate a measured histogram as an additional `observed` scenario.
  The sum must equal tokens times top-K; each expert can see each token once.
  Padding and straggler effects depend on the execution strategy; see
  [MegaBlocks](https://arxiv.org/abs/2211.15841). Tiered placement counts a
  tied GGUF embedding/output tensor once.

## CPU solve measurements

On 2026-12-22, a Linux x86-64 checkout with CPython 3.13.5, GCC 14 Release
and pybind11 3.1 compared the public `analyze_llm_generation` call against
revision `29fd769`. The input was `qwen3_8_flash_next_config()`, GPU preset
`rtx5090_measured`, W4A16, prompt 8192, batch 4. Each of six process pairs
alternated execution order. Values are the median of the six within-process
medians from five warm `timeit.repeat` samples, timed with
`time.process_time`. The machine was shared. These measure **CPU analysis**,
not GPU inference.

| Generated tokens | Calls per sample | Original (µs/call) | Native + Python (µs/call) |
|---:|---:|---:|---:|
| 0 | 500 | 105.7 | 82.2 |
| 1 | 500 | 118.3 | 72.0 |
| 256 | 75 | 795.8 | 73.8 |
| 16,384 | 3 | 30,499.4 | 68.1 |

A seeded comparison (9738) exercised 1,280 generation and 320 placement
reports on dense, mixed-window, vision, hybrid, MoE and MLA models. Of the
placement reports, 65 prompt-only deployments intentionally switched to the
input economics above. Other aggregate results agreed at relative tolerance
1e-11 or absolute 1e-7, excluding new status/input fields and the updated
dequantization explanation. Fourteen otherwise tied split-decode
plans selected a smaller batch and lower TPOT with the same reported
throughput and cost. See [policy and workload tests](../tests/serving/test_inference.py).


### Application migration evidence (2026-12-22, baseline 6b2409a)

On a Linux x86-64 CPU host, CPython 3.13 and GCC 14, the migrated serving
path replayed 768 seeded workload/device/precision combinations and three
complete fit requests with matching JSON fields. A separate C++ catalog
probe compared all 7 bundled models × 38 hardware presets × BF16, FP8 and
W4A16 at four devices with the Python SDK: all 798 agreed on TP, DP, KV
capacity, billed fleet price, rounded goodput and unit price. The host SDK
continues to accept runtime overrides; the catalog probe uses defaults.

For the single-replica path, 512 seeded scenarios (seed 434890) varied
built-in models, devices, batch, prompt and generation lengths. Both
`analyze_llm_generation` and three-way quantization sweeps (W4A16 group
metadata, FP8 with an explicit BF16 cache and a BF16 reference in varying order)
matched the baseline JSON byte-for-byte. The Python projection caches
invariant attention metadata per model and matrix-count policy, leaving
activation/weight packing and relative speedups in the native service.
On the shared development host, eight alternating process pairs each took
the median of 12 samples of 50 calls using process CPU time. DeepSeek-V3,
B200, 4096 prompt / 512 output gave 53.4 → 46.9 µs for single generation and
300.8 → 181.6 µs for the default precision sweep (paired median 1.09× and
1.60× respectively). This is analyzer overhead, not model serving time.
