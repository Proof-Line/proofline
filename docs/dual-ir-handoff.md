# Dual-IR engine migration — handoff, 2026-12-27 UTC

**Paused mid-migration at the user's request.** This is a working checkpoint
for switching machines. The last completed milestone is the paired
[`fit` implementation](serving.md#fit-two-saved-images) at `4a9615d`.
Resume the remaining engines from this branch, including both checkpoint commits:

| Commit | Contents |
| --- | --- |
| `6b20581` | Native projections, planning changes, bindings, declarations and C++ tests |
| `9fc17ca` | Shared host contracts, engine adapters, CLI/MCP changes and replay tests |

The handoff branch is `codex/dual-ir-migration-handoff` on
[`kleedaisuki/proofline`](https://github.com/kleedaisuki/proofline).
The original checkout called that remote `fork`; a fresh clone calls it
`origin`. Upstream `kongtou20070406/proofline:main` had diverged at
`e27dd79` when work paused (77 local commits and one upstream commit before
these checkpoints). The handoff preserves the local history as-is.

## Resume on a new machine

Use a C++23 compiler, Ninja and CMake 3.23+; the checkpoint was built on
Linux x86-64 with GCC 13.3 and CPython 3.13.15. See also
[development setup](../CONTRIBUTING.md). The environment, build trees, logs
and local coordination notes are machine-local; this file records the
contracts and outstanding work needed to resume.

```sh
git clone --branch codex/dual-ir-migration-handoff https://github.com/kleedaisuki/proofline.git
cd proofline
git log -3 --oneline
git diff --stat 4a9615d..9fc17ca
uv venv --python 3.13
source .venv/bin/activate
uv pip install 'scikit-build-core>=0.11' 'pybind11>=3' ninja
CMAKE_BUILD_PARALLEL_LEVEL=5 uv pip install --no-build-isolation -e '.[dev]'
```

In an existing checkout with the same `fork` remote, fetch the branch with
`git fetch fork codex/dual-ir-migration-handoff` and use
`git switch --track fork/codex/dual-ir-migration-handoff` on its first checkout.
After native edits, rebuild with
`CMAKE_BUILD_PARALLEL_LEVEL=5 uv pip install --no-build-isolation --no-deps -e .`
and restart Python processes that loaded the extension.

## Reproduce the checkpoint

The editable native build and `python -m compileall -q proofline tests` passed.
This exact focused run produced **37 passes and 3 failures** in 3.57 s:

```sh
python -m pytest -p no:cacheprovider -q \
  tests/commands/test_cluster_images.py tests/commands/test_interchange_ir.py \
  tests/compiler/test_blueprint_ir.py tests/experiments/test_detached_measurement.py \
  tests/fleet/test_ir_saturation.py tests/fleet/test_system_ir.py \
  tests/hardware/test_calibration_images.py tests/journeys/test_paired_queries.py \
  tests/serving/test_decoder_bridge.py tests/serving/test_fit_ir.py --tb=short
```

1. [Two paired journeys](../tests/journeys/test_paired_queries.py) stop at
   `Engine.check` with `AttributeError`. The assertions after that call remain
   unexercised. Start with `test_private_decoder_from_checkpoint_budget_to_service_cost`
   and `test_tensor_replay_specializes_without_losing_shared_state`. The third
   journey, keeping measured wall time fixed when retargeting, passed.
2. [Blueprint weight hoisting](../tests/compiler/test_blueprint_ir.py):
   `test_saved_weight_hoist_and_hardware_replay` sees an empty
   `eval_cached_subgraphs`. Follow parameter provenance for
   `weight = left @ right; y = x @ weight` from the saved graph through
   `graph/semantic.py` into `compiler/fusion_blueprint.py`. The test expects
   a 16,384-byte BF16 cache bound at weight load and one remaining kernel.
3. Independently, `python tools/api_stubs.py --check` reports eight stale
   facades: root, `_native`, compiler, discovery, evidence, experiments, fleet
   and host. Reconcile the export map and registered services first, then
   run `python tools/api_stubs.py` and recheck.

This run covers the listed paths only. The full Python and standalone native
suites remain to be run on the integrated migration. Use the system default
temporary directory for pytest: export tests exercise checkouts outside the
project directory.

## Start here: integration order

1. **Restore moved entry points.** `solve_schedule` now lives in
   [host/kernels.py](../proofline/host/kernels.py) and `_discover_monoid` in
   [discovery/semantic.py](../proofline/discovery/semantic.py). CLI verbs still
   reference the old names and MCP imports them from those verbs. Update
   callers or re-export at the former locations, including the lazy
   `commands/subcommands.py` mapping. [The public map](../proofline/_api.py)
   already lists `discover_ir`; its implementation is still outstanding.
2. **Connect the SDK.** [Engine](../proofline/sdk.py) still has the fit-era
   interface. Wire `check`, `solve`, `plan`, `compile`, `blueprint` and
   `schedule` to the host functions below, then the remaining operations and
   `SystemIR`. Use the paired journeys as the executable caller contract.
   For comparisons, resolve each side in the caller's original configuration
   (`Engine._fit_config`), so a detached target's private aliases stay local.
3. **Finish native cost integration.** The header, implementation, Python
   binding, stub and test named `semantic_cost` are saved but outside
   [the application manifest](../cpp/src/application/components.cmake).
   Register `proofline_service(application semantic_cost)`, expose the public
   header as appropriate and build its test. [Invocation](../proofline/engine/semantic.py)
   currently lowers stages in Python. Compare the native projection against
   that path and `fit`, including custom user stages, before consolidating.
4. **Resolve the blueprint failure and cross-engine accounting.** Compare
   native graph pricing against the host DAG for mixed weight/activation widths
   and private formats (e.g. `ice4` at 0.75 bytes per weight). Charge shared
   storage once and each actual read separately. Check the point where bytes
   are scaled so widths are applied exactly once.

## Shared design to preserve

- [SemanticInput](../proofline/host/ir.py) owns a `proofline.source.v1`
  document or its bare program, plus `entry`, `inputs`, `members`, and
  `bindings`. Use `.bind()` for a new specialization, `.link()` for source
  linkage, `.model` / `.decoder()` for serving geometry, and `.graph`,
  `.sites()`, `.dag()` for tensor work. Preserve the semantic revision across
  source-location changes and rebinding. The binding revision tracks native
  normalized linkage, the workload revision includes query axes, and
  `.identity(constraints)` carries semantic, binding and physical revisions.
- `physical(target, num_gpus=..., hourly_usd=...)` scopes device selection and
  format tables for the **whole** query. Forward the pinned GPU or
  [ConstraintIR](constraint-ir.md), rather than resolving its display name.
  Prices and counts are query facts. A detached device defaults to zero price.
  [SystemIR](../proofline/fleet/system.py) adds topology, storage, reliability,
  wire and latency. World size, tariff and checkpoint policy stay external.
- [Semantic sites](../proofline/graph/semantic.py) are ordered occurrences.
  Use the site ID for an invocation, function/term for source attribution,
  producer/parents for dependencies and storage ID for aliases. Keep
  `B` (batch), `T` (new tokens), `S` (context) distinct. Specialize a kernel
  to its per-call shape; use visits only for aggregate work.
- [CLI helpers](../proofline/commands/options.py): `add_ir_input`, `ir_input`,
  `add_physical_target`, `CommandParser.supplied`. The standard forms are
  `--from ir FILE` for positional targets and `--ir FILE` otherwise. MCP uses
  [semantic.fields/read](../proofline/commands/mcp/semantic.py) and
  [physical selectors](../proofline/commands/mcp/physical.py) with inline
  documents. Keep existing preset invocations, defaults and lazy imports.
- Static replay must work after deleting the original model and configuration.
  Live measurement and source publication may require actual weights, code or
  a runtime. Keep modeled costs distinct from measured samples and preserve
  workload identity when attaching evidence.

## Remaining work by engine

Paths in this table are relative to `proofline/` unless prefixed with `cpp/`.
The presence of an adapter records progress, not end-to-end acceptance.

| Area | Where to continue |
| --- | --- |
| Analysis, comparisons, advice | `host/analysis.py`: `check_model(...).payload()`, `diff_models(...).report`; `host/interchange.py` covers ONNX/GGUF. Exercise graph advice, certificates, counterfactuals and mixed-precision CLI/MCP parity. |
| Training and fleet | `host/planning.py:plan_model`, `serving/ir.py:decoder_config`, `fleet/cluster_scale.py:cluster_query`. Decoder LoRA, GRPO and parallel paths have initial coverage. Check fixed parallel tensor plans, training, saturation and SDK system targeting. The focused run covers cluster images and system replay. |
| Transformations | `compiler/semantic.py:compile_ir/optimize_ir`, `compiler/fusion_blueprint.py:plan_fusion_blueprint`, `compiler/semantic_codegen.py`. Finish CLI/MCP parity, detached kernel emission and publication with real source where required. |
| Scheduling and forge | `host/regions.py:kernel_regions/select_site`, `host/kernels.py:schedule_ir/forge_ir`. Finish transports and FX/codegen integration. Distinguish upper-left causal masking in non-square SDPA from bottom-right decode alignment. |
| Discovery and precision | `cpp/src/transformation/semantic_search.cpp` is registered. Complete `discovery/semantic.py:discover_ir`, integrate `discovery/precision_ir.py:pareto_ir`, and verify operation/region selection and legacy discovery. |
| Resource solver | `engine/program.py:compile_program/solve` accepts a semantic input alongside a cost program. Complete native projection as above; cross-check peak storage, traffic and integrated decode latency. |
| Automation | `compiler/tuning/semantic.py`, `experiments/autoloop.py`, `experiments/optimization/semantic.py`. Finish AutoOpt/AutoLoop session reload, ranking, evaluation, external evidence and transport parity. |
| Measurements and inspection | `evidence/semantic.py:analyze_gap`, `experiments/semantic.py:benchmark_ir/locate_error_ir`, `evidence/inspection.py`. Check live binding, PTX and Triton adapters. Calibration `--constraints-out` and detached benchmark report replay have focused coverage. |

After integration, run the focused command above, the legacy CLI/MCP and
full regression suites, and review the public export map and command guides:

```sh
python tools/api_stubs.py --check
python -m pytest -p no:cacheprovider -q tests
cmake --preset kernel
cmake --build --preset kernel -j5
ctest --preset kernel
git diff --check
```
