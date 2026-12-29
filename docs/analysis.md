# Check, advise and compare saved workloads

Use one [Semantic IR](architecture.md#model-environment-and-query) per model and
one [Constraint IR](constraint-ir.md) per device. The result is a modeled
estimate. For a comparison with recorded wall time, see [experiments](experiments.md).

## One execution path

A selector is an acquisition method. A decoder preset or recipe resolves to a
decoder image, a PyTorch call to a sampled graph, and an ONNX or GGUF file to
an operator graph or packing snapshot. The checker prices each of these
against a pinned device, using the same operation as a saved image. The
semantic, binding, workload and constraint revisions on the resulting check
let clients compare two acquisitions directly.

```bash
proofline --model examples/quickstart_models.py:mlp_block --input 1,128,512 \
  --gpu h100 --dtype bf16 --phase forward --microarch --canonical --advise --json
```

The classic multi-report CLI derives the baseline, canonical graph, advice,
microarchitecture estimates and optional certificates from a single sampled
forward. This matters when a model has side effects or selects a different path
on its next call. Live profiling can still execute the actual module. Batch
studies can observe additional shapes. A comparison that changes only the
machine reuses its observation, including when a recipe and its resolved
selector spell the same call differently.

The original decoder-selector interface reserves backward advice and graph
certificates for an explicit graph view. Use `--as-decoder` with a preset when
requesting those options, or pass its saved image. Standalone
`proofline_advise` can use a recipe's input signature directly.

## Decoder generation and prompt analysis

```bash
proofline source compile --from llm llama3-8b -o model.json
proofline constraints --gpu h100 -o h100.json
proofline check --from ir model.json --constraints h100.json \
  --batch-size 2 --prompt-len 256 --gen-len 128 \
  --quant w4a16 --kv-dtype fp8 --lm-head-dtype bf16 --embed-dtype bf16 --json
```

The device's numeric formats determine weight, activation and cache bytes.
`--quant` selects generation precision. The other three options override the
cache, output projection and embedding tables independently, as in
[fit](serving.md#fit-two-saved-images). With `--gen-len 0` the comparison
uses prompt latency rather than a placeholder decode time.

For a **saved decoder**, add `--advise` and/or `--formal-z3` (requires
`z3-solver>=4.12` via `python -m pip install "z3-solver>=4.12"` or local
`pip install -e ".[formal]"`) to analyze the prompt graph. The `graph_scope` field
records its batch size, prompt length and **graph** precision (`--dtype`).
The forward certificate and ranked rewrites cover this graph; the generation
report separately includes the continuation. Changing only `--gen-len` changes
the generation workload revision and preserves the prompt revision. With a
source program recognized as a causal decoder, `--as-decoder` selects
generation rather than the usual tensor report.

### Reuse a known prefix

```bash
proofline check --from ir model.json --constraints h100.json \
  --prompt-len 1 --context-len 4096 --gen-len 7 --quant w4a16 --json
proofline diff --from ir model.json model.json --constraints-a h100.json --gpu-b h200 \
  --prompt-len 1 --context-len 4096 --gen-len 7 --quant w4a16 --counterfactual --json
```

Here `prompt_len` is the number of **new** tokens T and `context_len` is the
total context S after those tokens. The decoder reads a prefix of exactly
`S - T = 4095` cached tokens, prefills one token and then generates seven.
A full-attention cache retains 4103 positions. `prefix_cache_hit_rate` is
the resulting ratio, 4095/4096; it is descriptive, so fractional hit-rate
policy caps have no effect on a known prefix. For prefill-only queries,
input throughput counts the new tokens. Omitting `--context-len` sets S=T.
A decoder requires S≥T, while general tensor programs can bind either axis
independently.

The same arguments apply to `Engine.check`, `Engine.diff`, `proofline_check`
and `proofline_diff` as `prompt_len=1, context_len=4096, gen_len=7`. For a
[linked Python decoder](../tests/serving/test_source_decoder.py) add
`--as-decoder` (SDK/MCP: `as_decoder=true`). Advice and forward certificates
carry both T and S in their graph scope: they cover the one new prompt token
attending to the full 4096-token context. Their workload revision excludes
the subsequent generation length.

## Tensor graph replay

```bash
proofline source compile examples/physical/model.py -o projection.json
proofline check --from ir projection.json --entry Projection \
  --input x=T,128:bf16 --input weight=128,64:bf16 --prompt-len 256 \
  --constraints h100.json --dtype bf16 --advise --backward --stages --json
```

Use the input names from the model. `--batch-size` binds B, `--prompt-len`
binds T and `--context-len` binds S (default T). Bind other dimensions with
`--bind NAME=VALUE`. The stage report, recommendations and optional forward
certificate share one bound graph. `--backward` adds a gradient and activation
recovery summary to advice. An incomplete trace returns diagnostics and fails
a comparison gate. A zero-cost identity path has a valid zero lower bound;
JSON represents its unbounded throughput as `max_throughput_hz: null` with
`throughput_status: "unbounded"`.

The Python API accepts a JSON path as a `Path`, an image, its bare `program`,
or a prebound `SemanticInput`. Strings retain their original meaning as model
selectors. A loaded subject can be rebound without parsing the original source:

```python
from pathlib import Path
import proofline as pl

target = pl.load_constraints("h100.json")
subject = pl.SemanticInput(Path("projection.json"), entry="Projection",
                           inputs=["x=T,128:bf16", "weight=128,64:bf16"])
result = pl.check_model(subject, target, dtype="bf16", prompt_len=256, advise=True)
print(result.payload(stages=True)["W_GFLOP"], result.advice["prescriptions"])
```

MCP accepts the document inline in `proofline_check.target` and the device
object in `constraints`. Pass `entry`, `inputs`, `members`, and `bindings`
alongside them. Use `advise: true`, `backward: true` for combined output, or
`proofline_advise` with `include_backward: true` for the detailed waterfall.

## Crossed comparisons

```bash
proofline diff --from ir model.json model.json \
  --constraints-a h100.json --gpu-b h200 --counterfactual --json
```

Each side can supply `--from-a` / `--from-b`, `--entry-a`, `--input-b`,
`--member-a`, `--bind-b` and their counterparts instead of the shared options.
Use `--constraints-b FILE` for a second detached device. Python
`pl.diff_models(a, b, target, target_b=..., counterfactual=True).report` takes
independently bound subjects; MCP `proofline_diff` uses `target_a`, `target_b`,
`constraints_a`, `constraints_b`, `inputs_a`, `inputs_b`, etc. Each side
resolves format aliases against its own device, even under identical labels.
Check the suffixed semantic, binding, workload and constraint revisions to
distinguish a replacement program, new shapes and a new machine.

The gate compares A on A to B on B. `counterfactual` also evaluates both
crossed cells from the same saved subjects. For each shared metric:

|                      | Device A | Device B |
|----------------------|----------|----------|
| Model / invocation A | t00      | t01      |
| Model / invocation B | t10      | t11      |

The model effect is `t10 - t00`, hardware is `t01 - t00`, and interaction
is `t11 - t10 - t01 + t00`. These sum to `total = t11 - t00` in the original
metric's units. For latency, a negative component means time saved. The
decomposition uses raw metric values where available, before display rounding.

## ONNX and GGUF

```bash
proofline source compile --from onnx model.onnx -o graph.json
proofline check --from ir graph.json --bind B=8 --constraints h100.json --dtype w4a16 --json
proofline source compile --from gguf model.gguf -o packed.json
proofline check --from ir packed.json --constraints h100.json --advise --json
```

The Python equivalent is `pl.compile_interchange_ir(path)`. Reuse a
`pl.SemanticInput(image)` across `pl.check_model` and the direct
`pl.analyze_onnx_file`, `pl.analyze_gguf_generation` or `pl.advise_gguf_graph`
API for the corresponding format. Each binding owns its parsed graph or
packing, and `.bind(...)` evaluates the new linkage separately.
 ONNX images retain
the cost recipes for used operators, symbolic shapes and initializer metadata.
The selected activation width can differ from the packed initializer
width. GGUF images fix tensor packing, GGML block geometry and cache conventions
at capture; vary batch, prompt and generation lengths at replay. For a
different cache encoding use `--kv-dtype q4_0` or another GGML layout. Older
images store just the default cache width; their explicit overrides use the
caller's GGML catalog. Both paths
can run from the saved images alone. See the [executable examples](../tests/commands/test_interchange_ir.py).
