# Configured commands and transports

The CLI and MCP translate input to **the same application requests**. A request
can identify a model, a hardware or search policy, or a program for the native
interpreter. Command handlers own presentation. A catalog, rather than a
specific CLI invocation or prompt, can pin the workload a team compares in CI.

## Let an agent use the installed CLI

Give a shell agent one instruction: **Run `proofline skill`, then use
`proofline skill TOPIC` to read just the guide relevant to this task.**
The command reads [SKILL.md](../proofline/skills/proofline/SKILL.md)
and references shipped with the active installation. It also works in a
project whose configuration needs repair, without loading a model or starting
an MCP server.

```bash
proofline skill
proofline skill compile
proofline skill references/dispatch.md
proofline skill --list --json
proofline skill replay --path
```

By default stdout contains a single Markdown page. `--list` returns titles
and topic names. With `--json`, read `name`, `version` and either `topics`
or a single `topic`, `path` and `markdown`. Each relative `path` works as
an argument to the same command. For tools with a local file reader,
`--path` returns the absolute path of the selected installed page.
Use `proofline VERB --help` for option syntax and defaults.

The [Agent Skills format](https://agentskills.io/specification) keeps the
entry and references readable as files as well as over stdout. Following
the focused-task approach evaluated in [SkillsBench](https://arxiv.org/abs/2602.12670),
the entry routes by user goal; the [CLI journeys](../tests/commands/test_skill.py)
exercise linked examples. Keep specialist procedures in their own pages.

## Run a whole experiment from one file

From the repository root, after installation:

```bash
proofline config validate examples/workloads.toml
proofline --config examples/workloads.toml check --json
proofline diff --config examples/workloads.toml --markdown
proofline --config examples/workloads.toml fit
```

[The example file](../examples/workloads.toml) defines two linear projections
and a serving comparison. Both projections use a 32 × 768 input. Only the
candidate output width changes from 768 to 384, so its multiply-add work
halves. The modeled latency depends on the limiting resource. The serving job
compares H100 and H200 at a fixed prompt length and uses two KV cache formats.

To try a variant without editing the shared experiment:

```bash
proofline check @narrow --input 64,768 --dtype fp32 --config examples/workloads.toml
proofline --config examples/workloads.toml diff --gpu h100 --gpu-b h200
proofline --config examples/workloads.toml fit --gpu 4xh100 --sweep default
```

In the absence of a configured target, the positional argument is required as
before. `--config` may appear before or after a verb. A command snapshots its
configuration for the entire invocation. See [configuration resolution](configuration.md)
for working-directory, environment, explicit file, and Python scope precedence.

## Replay one workload across commands

The [paired workflow](dual-ir.md) uses saved JSON instead of loading a
model factory or a device profile at every invocation. Produce an image
with `source compile` and a machine with `constraints -o FILE`. For a
complete walkthrough from the installed wheel, run `proofline skill paired`.

| Input role | How to supply it |
|---|---|
| Positional model or pair | `--from ir FILE` or `--from ir A B`, including [check and diff](analysis.md), fit, plan, blueprint, compile, optimize, gap, bench and locate-error |
| Named region | `--ir FILE --region ID` with schedule, forge scaffold, discovery, operator tuning, precision search and code inspection |
| System | `constraints --system --gpu DEVICE -o FILE`, then `--constraints FILE` for [plan and cluster](fleet.md#replay-a-saved-model-and-site) |
| Custom cost stages | `solve COST.toml --ir MODEL.json`; see [composition](program.md#price-a-saved-invocation) |
| Measurement | `gap --from ir MODEL.json --benchmark REPORT.json` or `--from-trace TRACE.json`; see [reconciliation](evidence.md) |

Use `--entry`, repeated named `--input` and `--member` options, and
`--bind NAME=VALUE` for semantic linkage. The same saved call can be
specialized with `--batch-size`, `--prompt-len` and `--context-len` when
the corresponding axes are symbolic. For an existing model selector,
keep the original invocation and its input syntax.

## Target recipes

A leading `@` explicitly selects an entry in `catalogs.targets`. Example:

```toml
[catalogs.targets.block]
target = "examples/quickstart_models.py:TransformerBlock"
params = { dim = 512, heads = 8 }
input = "1,256,512"

[catalogs.targets.long]
extends = "block"
input = "1,2048,512"

[defaults.check]
target = "@block"

[defaults.diff]
target_a = "@block"
target_b = "@long"
fail_on_regression = 5.0
```

- `target` follows the existing argument syntax, including importable factories,
  explicit file paths, named LLMs and model metadata. A target path is interpreted
  from the caller's working directory, just as on the command line.
- For Python constructors provide either literal arguments in the target string,
  or `args` (an array) and `params` (a table). For instance, `target = "torch.nn:Linear"`,
  `args = [24, 48]`, `params = { bias = false }`. The catalog decoder checks the
  syntax without importing model code. Execution imports the selected Python
  module and calls its factory, so use trusted model code.
- Explicit Python files are executed afresh for each load. The [file loader](../proofline/host/models.py)
  registers the module during execution, as in the
  [Python import recipe](https://docs.python.org/3/library/importlib.html#importing-a-source-file-directly).
  This supports dataclass decorators with postponed annotations. If the file
  name is already in use, the loader takes a distinct name and releases it on
  success or failure. Use a package import for long-lived module identity.
- `input` uses the ordinary shape grammar, e.g.
  `input_ids=1,512:long;attention_mask=1,512:bool`. An explicit `--input` takes
  precedence over the command's input setting and then the recipe's input.
  If a diff specifies a common input it applies to both sides. Otherwise each
  target contributes its own input. For paired live benchmark commands, supply
  an explicit common `--input`.
- A named Python control uses `name=@<JSON scalar>`, for example
  `--input 'x=8,16:float32;enabled=@true;route=@"positive";repeat=@2;residual=@null'`.
  This distinguishes a tensor of shape `(2,)` from the integer `2`. A recipe or
  MCP `input_spec` uses the same grammar. The value selects one invocation;
  [exported control flow](source-export.md) can take other routes at runtime.
- Use `extends` to specialize a parent; use a direct string in `target` rather
  than another `@` reference. Existing direct target strings continue to work.
- Use `--dtype` for traced PyTorch operators and `--quant` for LLM generation.
  The flat `--model` entry retains its own `defaults.legacy` convention.

## Policy and explicit decisions

Editable command defaults live in [commands.json](../proofline/config/data/defaults/commands.json).
The command's section uses its verb with underscores, e.g. `defaults.verify_ptx`.
When a command's `gpu` or `dtype` is null, it inherits `defaults.analysis`. A
command-specific value takes precedence; an explicit option always wins.
Use `proofline config show --json` to inspect the configuration snapshot.
Policies do not opt the process into network access, writing HTML, or measuring
hardware. Those actions remain explicit.

| Intent | Configuration | Invocation |
|---|---|---|
| Compare deployment precisions | `catalogs.quantization_sweeps.NAME.formats` and `defaults.fit.sweep` | `fit --sweep NAME` |
| Compare devices | `defaults.fit.compare_gpus` array | `fit --compare-gpus h100,h200` |
| Set a performance budget | `defaults.diff.fail_on_regression` percentage | `diff --fail-on-regression 5` |
| Tune a specific training plan | `defaults.plan_lora.lora_rank`, `defaults.plan_grpo.group_size`, `defaults.plan_parallel.world_size` | `plan --mode lora` etc. |
| Search a custom domain | `defaults.schedule.gemm_policy` selects `catalogs.schedules.NAME`; `attention_policy`, `moe_policy`, `reduction_policy` select entries in `catalogs.nongemm` | `schedule gemm --policy NAME --z3` |
| Describe a new resource model | `program` table | `solve [PROGRAM.toml] [--set NAME=VALUE]` |

For example, the following overlay fixes the reduction search to a single
thread-block width while preserving the other schedule families' domains:

```toml
[catalogs.nongemm.compact]
extends = "reduction"
threads = [128]

[defaults.schedule]
reduction_policy = "compact"
```

`proofline schedule reduction --json` and the MCP request
`{"family":"reduction"}` both select this domain. An explicit
`--policy reduction` selects the packaged domain for one invocation.

### Override a policy switch in either direction

Omission keeps the current policy. An explicit `--flag` or `--no-flag`
overrides it for this request, just as a JSON boolean does on MCP. For example:

```toml
[catalogs.precision_policy.search]
include_sparse = false
include_low_rank = false
use_cuda_graph = false

[defaults.discover]
atomic_dims = "k"

[defaults.schedule]
causal = false
gated_mlp = false
```

- `proofline pareto op gemm --sparse --use-cuda-graph` adds sparse recipes
  and models graph launch costs, leaving low-rank recipes disabled.
- `proofline discover einsum 'mk,kn->mn' --dims m=8,n=16,k=32` keeps the
  `k` reduction together. Pass `--atomic-dims ''` or MCP `"atomic_dims":[]`
  to let this request tile every dimension.
- `proofline schedule attention --causal` and `proofline schedule moe --gated-mlp`
  opt these requests back in. The existing `--ungated` spelling still works.
  `defaults.schedule.kv_dtype` controls attention cache precision;
  `weight_dtype` controls MoE weights.

The `verify_z3` field has a separate default for each discovery action:
`catalogs.monoids.policy.verify_z3` governs monoid laws (`--z3` / `--no-z3`),
while `defaults.discovery_api.verify_z3` governs Einsum cross-checks
(`--verify-z3` / `--no-verify-z3`). MCP `tools/list` publishes each default
in its action's schema. For semiring discovery, requesting an output file
with `--out` also requests scaffold generation.

`proofline discover protocol request.json --json` compares two data-only
programs at one horizon, without a GPU or `--ir`. The corresponding MCP
action is `proofline_discover` with `action="protocol"`. Require
`equivalent=true`, not just process success. See [protocols](protocols.md).

## Diagnostics and compatibility

`check --json` includes the model, device, effective input specification and trace status for PyTorch modules. A partial trace
retains prefix diagnostics in JSON and exits 1. Text output identifies the
failure instead of printing a whole-model latency. A comparison involving an
incomplete trace returns `gate_status="UNEVALUABLE_INCOMPLETE_TRACE"`, with the
affected sides in `trace_errors`, no numeric deltas, and a failing gate.
Malformed command input exits 2. A completed trace can still use explicit
assumptions about dynamic values: inspect `trace_assumptions` and
`runtime_caveats`. With `check --formal-z3`, the stage estimate and forward
certificate share one traced DAG; the certificate describes that DAG under
the configured device and scheduling assumptions.

The [numeric domains](../proofline/config/schema/numeric.json) drive typed command
validation and the corresponding `check`, `diff`, `fit`, and `schedule` wire fields.
For example, the CLI option `--max-regs`, `defaults.schedule.max_regs` and the
MCP field `max_regs_per_thread` share the same lower and upper bounds. An omitted
MCP number inherits the active default; an explicit null reports a type error.

MCP names retain their existing wire shapes, including explicit target fields.
Use `tools/list` under the selected snapshot for current schemas and
`tools/call` with `proofline_check`, `proofline_fit`, `proofline_diff`, or
`proofline_solve` (a JSON `program` object). Failed traces are marked
`isError` with machine-readable diagnostics. CLI and RPC test journeys are in
[tests/commands](../tests/commands/). See [MCP requests and responses](mcp.md)
for an end-to-end wire example.

## Metadata-only startup

A model preset already describes an LLM; reading it can bypass the PyTorch
tracer, NumPy, SymPy and Z3. The
[entry tests](../tests/commands/test_entry_policy.py) exercise this import
boundary in a separate interpreter. On 2026-12-22 we timed fresh
`python -S -m proofline.cli check llama3-8b --json` processes using the
[isolated runner environment](performance.md#timing-and-checks), CPython
3.13.5 pinned to CPU 13, warm filesystem and bytecode caches, one warm-up per
tree and six alternating reference/candidate pairs:

| Tree | Median wall time (IQR), ms | Wall samples, ms, in pair order |
|---|---:|---|
| `29fd769` | 3567.6 (3391.1–3713.7) | 3939.6, 3456.6, 3369.3, 3725.4, 3678.7, 3202.4 |
| Native engine + lazy commands | 238.4 (214.5–253.5) | 236.4, 240.4, 257.9, 275.8, 197.7, 207.2 |

The paired median ratio was 14.92× for **CLI wall time** on this host.
Device, model, quantization label, batch and sequence sizes, prefill and decode
work, first-token, per-token and total latency estimates, VRAM and fit status
matched (float tolerance `1e-9` absolute and relative). This measures
startup and report generation, not GPU inference throughput.

## Resolve a physical environment

```sh
proofline constraints --gpu h100
proofline --config examples/physical/target.toml constraints -o build/target.json
proofline constraints --constraints build/target.json --json
```

`--gpu` takes a preset, configured device or measured JSON file. Omit it
to use `defaults.analysis.gpu`. The text view shows effective limits;
`-o` saves the complete [Constraint IR](constraint-ir.md). Use
`--constraints FILE` in place of `--gpu DEVICE` for a [paired query](dual-ir.md),
including `source optimize`, schedules and [AutoLoop experiments](experiments.md#budget-a-physical-schedule).
A device image pins a single machine type. Serving and planning take
the device count separately; `plan` and `cluster` also accept a site image.
For [the corresponding tools over MCP](mcp.md#send-a-physical-environment-with-a-request),
pass the same object in `constraints` instead of a server-local `gpu` name.

```sh
proofline schedule gemm --constraints build/target.json --m 256 --n 64 --k 1024 \
  --dtype fp32 --inspect 32 32 32 4
proofline schedule gemm --constraints build/target.json --m 256 --n 64 --k 1024 \
  --dtype fp32 --backend triton --inspect 32 32 32 4 --inspect-split-k 3 --json
proofline schedule attention --constraints build/target.json --backend triton --head-dim 96
proofline schedule moe --constraints build/target.json --backend triton \
  --experts 4 --tokens 33 --top-k-experts 1 --routing-counts 17,0,16,0
proofline schedule reduction --constraints build/target.json --lowering triton \
  --op rmsnorm --rows 4 --hidden 16384 --dtype bf16
```

`--inspect BM BN BK WARPS` displays a stage interval and its physical
and workload bounds alongside the global ranking. `--inspect-split-k`
selects a reduction shard count for this slice. `--backend triton`
asks about a direct-pointer launch family. GEMM also accepts `--backend cuda`
for Forge's scalar FMA strip. Attention and expert products use `model`
or `triton`. A reduction query uses `--lowering any` for the analytical
strategies, `triton` for the one- and two-grid Forge implementations,
or `streaming` to require one owner per row. See the [capacity and
bandwidth comparison](non-gemm.md#separate-a-capacity-change-from-a-rate-change).
These options select the implementation under study, leaving the physical
revision intact. See [derivation and replay](scheduling.md).

`schedule gemm`, `schedule attention`, `schedule reduction` and
`forge scaffold` accept `--max-workspace-bytes BYTES`. This limits
temporary partials before selecting launches. Zero requests a workspace-free
protocol. Omission leaves the machine's usable capacity in force. The
terminal displays the physical, requested and effective values together.
`--top-k` controls the result list independently. The [worked example](constraint-ir.md#keep-the-machine-change-the-query)
holds both IRs constant and changes this one option.

`forge scaffold` reports `status=unplaced`, the physical revision and
the allocation diagnostics when the requested schedule domain is empty. A report-only
query succeeds. Requesting `--out FILE` in this case returns exit code 1
and keeps any previous file intact. A scheduled result writes the starter
and reports the base estimates. Explicit Python `config_overrides` produce
an editable `override` with the scope of any available estimate identified.

### Carry a target into a tuning session

```sh
proofline --config examples/physical_rows/low-bandwidth.toml constraints \
  --gpu h100 -o build/slow.json
spec='{"family":"reduction","op_kind":"rmsnorm","num_rows":4,"hidden_dim":16384}'
proofline autoopt plan --spec-json "$spec" --constraints build/slow.json --dtype bf16 --json
proofline autoopt init --spec-json "$spec" --constraints build/slow.json --dtype bf16 \
  --state build/norm-session.json --json
proofline autoopt next --state build/norm-session.json --batch-size 2 --json
```

The saved session owns the constraint image. Its status and worker
proposals include `constraint_revision`; `trial_key` identifies one
proposal for submitting measurements and retrying an observation.
To explore a configuration independently, `autoopt mutate` accepts
`--spec-json`, `--current-config`, `--constraints` and evidence such as
`--ptxas-log` or `--schedule-hint`. The first two inputs accept an inline
JSON object, a file or `-` for stdin. For a row trial, the default
execution floor comes from that partition and kernel chain. An explicit
`--floor-us` sets the supplied floor. See [keyed tuning](forge.md#keyed-tuning-sessions).

To pin the temporary storage too, add `"max_workspace_bytes":64` to
`--spec-json`. AutoOpt will start the Triton portfolio with four owners
per row. For module-level studies, `autoloop init`, `prune` and `diagnose`
accept `--constraints FILE`. `autoloop eval` inherits the checkpoint's
target; an explicit snapshot or GPU on that command must resolve to the
same physical revision.

## Extract and transform without a framework runtime

`proofline source` takes files and directories rather than factory selectors.
Its [static frontend](source-ir.md) reads Python syntax, emits a reusable IR
and can link separately compiled units. `source index` reports classification;
`source extract` returns the models and original locations. For example:

```sh
proofline source compile examples/source_ir -o build/semantic.json
proofline source analyze --from ir build/semantic.json --entry Projection --input x=M,16 --bind M=256
proofline source optimize --from ir build/semantic.json --entry Projection \
  --input x=256,16 --semantics algebraic --project-root examples \
  --emit-source build/optimized --emit-patch build/static.patch -o build/static.json
```

`-o FILE` saves JSON, `--json` prints it, and the default text view displays the
selected projection. For input schemas and symbol resolution see [source IR](source-ir.md).
For optimization provenance and GPU mappings see [tensor SSA](tensor-ir.md).
For [source deployment](source-deployment.md), supply Python files directly
or point a saved image back at its checkout. `--emit-source` copies the
project and `--emit-patch` writes the same changes relative to the project
root. To compare objectives in one Python process, pass the same
[`SourceSession`](source-incremental.md) to successive `compile_files` calls.

For `source link`, `source analyze` and `source optimize`, use
`--input [NAME=]SHAPE[:DTYPE][@DEVICE]` or
`--member QUALNAME=SHAPE[:DTYPE][@DEVICE]`. Repeat the flag or separate
bindings with `;`. The suffix names the tensor's execution device using
[PyTorch device names and optional ordinals](https://docs.pytorch.org/docs/main/tensor_attributes.html#torch-device).
For example, `--input x=B,16:fp16@cuda:1` binds a half-precision tensor on
CUDA device 1; `--input x=256,16@cpu` fixes host placement. A shape-only
override of a typed spec, trace or saved IR retains the declared element
type, device and layout. Bind `--input lengths=B:int64@cpu` alone to keep
sequence lengths on the host while leaving activation placement open.

The compiler can run on a different machine. A physical target constrains
launches and prices the candidates; input placement stays independent.
`source optimize` prefers an explicit `--gpu` or `--constraints`, then the
`gpu` key in `--profile`, a [complete device in that profile](constraint-ir.md#frontends-scopes-and-replay),
then an explicit `defaults.analysis.gpu` overlay. Otherwise planning remains
target-open. With no hardware rates, the default `auto`/`multiversion` export
uses graph structure for eligible optimizations and keeps a portable
execution path. `--semantics exact` remains the default. Inspect
`optimization.target` for the resolved `dtype`, `placement` and
`device_policy`. A bound target also reports its `constraint_revision`,
`limits` and any `physical_overrides` supplied by the profile. A profile's
measured `format_rates` accepts a mapping or
an array of pairs. `fp16`, `half`, `float16` and `torch.float16` identify
the same arithmetic rate. For integer-only inputs, e.g. token IDs,
`--member Table.weight=256,64:bf16` supplies the arithmetic format. Older
traces can supply a trace-wide `dtype` or uniformly typed arithmetic results
as a pricing hint while individual operand types stay open.

The target's `dtype` describes the entry. The compiler also tracks the
format of each device region: a matrix product of two `.half()` results
in an FP32 model uses FP16 traffic and FP16 rates. Inspect each candidate's
`launches[].dtype` for its arithmetic. Set `--dtype` to pin the requested
format; the program's casts stay intact. A profile's `peak_flops` overrides
the entry rate, `format_rates` sets per-format rates, and `bandwidth`
applies across formats.

| Workload | What to specify |
|---|---|
| One forward | `--inference` or `--frozen` for stable weights. With algebraic or numerical semantics, compare [last-row propagation](row-demand.md) or [image strips](source-spatial.md). |
| Autoregressive generation | `--decode-steps K` implies inference. Supply the model's forward entry, **prompt** shape and `--semantics algebraic` or `numerical`. K counts **new** tokens; the actual generation call determines the runtime length. |
| Training | `--training` includes [activation recomputation](train-memory.md). With [whole-program observations](train-programs.md) the caller's budget applies to the measured step peak; each program retains its own regional recipe. |

For example, the [Stories260K query](source-decode.md) uses
`--input tokens=1,448:int64 --decode-steps 16`. Its latency estimate
favors a compact key/value cache for one request; `--objective memory`
favors recomputing the prefix. Inspect `decode_cache` in
`deployment.decisions` for those alternatives and [CUDA graph replay](decode-graph.md).

Use `--memory-budget` with the default latency objective to favor the fastest
fitting choice. The default budget scope is extra device storage, including
retained tensors and temporary workspace. For `source optimize`, bare sizes
are **bytes**. Write explicit units when switching to the factory workflow below.
Pass `--cost-model ktier` for zero-shot K-tier cache pricing, or pass a
calibrated hardware JSON via `--profile` (including `l2_calibration`,
`memory_tiers`, or `q_half_bytes`) to enable calibrated K-tier pricing and the
tri-state uncertainty gate documented in [machine planning](machine-plan.md).

## Export editable code

`proofline compile` takes a live model or factory. Select
a package (`--emit-source` or `--output`), a project diff (`--emit-patch`) or
both. For a model defined in a Python file, for example:

```bash
proofline compile examples/quickstart_models.py:conv_block --input 1,64,32,32 --dtype fp32 --backend triton --output build/block --emit-patch build/block.patch
```

The [source export guide](source-export.md) describes the generated files,
the reference execution path and how to replay a checkpoint. Inspect the
per-site decisions in `optimization.json` or add `--json` to print the
manifest with output paths. An unchanged file can yield an empty patch.

To keep the model and execution contract with the project, save this
example as `compile.toml` and run
`proofline compile --config compile.toml --output build/block`:

```toml
[defaults.compile]
target = "examples/quickstart_models.py:conv_block"
input = "1,64,32,32"
gpu = "h100"
dtype = "fp32"
backend = "triton"
semantics = "exact"
mode = "inference"
specialize = "aot"
dynamic = true
```

A target may also be an `@recipe`. Omitted device and dtype inherit analysis
defaults. CLI flags override the snapshot; `--profile` reads a JSON workload
profile. The MCP tool `proofline_compile` requires a target, accepts
`input_spec` and the same export settings, and writes to `emit_source` or
`emit_patch` on the server host. Pass `profile` as a JSON object in MCP.

`optimize` accepts the same export flags with its usual target, device and
dtype policy. An export-only invocation can rewrite regions inside branches
even when whole-model analysis would fail. Requesting analysis options such
as `--depth`, `--emit-triton` or `--html` in the same command runs the original
analysis too; the JSON report then includes the export under `source_export`.
Both outputs share the same model instance, input signature and device
snapshot. A selector such as `package/model.py:Main` resolves imports from
the surrounding package in either mode, including `from .layers import Block`.
Publication follows successful analysis. `--emit-triton` requests an
analytical autotuning scaffold; `--backend triton` selects the backend for
the generated source. The blueprint's `--recompute` policy and the source
planner's `--objective` apply to their respective representations.

### Activation budgets for training exports

Use `--train` (equivalently `--mode training`) to select a training contract.
Request activation checkpoint planning with `--objective memory` or
`--objective training-throughput`, or supply a training activation budget.
For example:

```bash
proofline compile model.py:Network --input 8,1024,4096 --train --objective training-throughput --memory-budget 24GiB --output build/train
```

For `proofline compile`, `--memory-budget` accepts decimal or binary byte units. A bare number,
`--memory-budget-mb`, `defaults.compile.memory_budget_mb` and the MCP field
`memory_budget_mb` all use decimal MB (24 GiB = 25,769.803776 MB).
The default objective is `latency`. A budget applies to activations, not
total GPU allocation.

For a combined backward analysis and export, set one activation budget:

```bash
proofline optimize examples/source_export.py:TrainingStack --input 64,32 --gpu h100 --dtype fp32 --backward --depth graph --memory-budget 150KB --output build/train --json
```

The backward blueprint and the published checkpoint plan both receive
0.15 MB. The report records the limit in `execution_contract.memory_budget_mb`
and `source_export.memory_budget_mb`. The two planners can choose different
recomputation boundaries: the blueprint works on graph values, while source
export rewrites replayable blocks. The legacy `--mem-budget-mb 0.15` also
requests backward analysis and sets this shared limit when used with
`--backward`. Explicit options override `defaults.compile.memory_budget_mb`;
when both spellings are present their values must agree. Backward analysis
accepts positive limits; source-only planning also accepts zero to inspect
the minimum achievable footprint. Analysis-only invocations keep the
original `--backward --mem-budget-mb` contract.
