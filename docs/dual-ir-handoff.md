# Dual-IR engine migration — integration record

The migration resumed on **2026-12-27** from `775da6d` on
`codex/dual-ir-migration-handoff`, including native checkpoint `6b20581`
and host checkpoint `9fc17ca`. The last pre-handoff milestone was paired
`fit` at `4a9615d`. Use the [paired workflow](dual-ir.md) for the current
API, [commands](commands.md#replay-one-workload-across-commands) for CLI
syntax, and [MCP guide](mcp.md) for inline requests. The installed command
`proofline skill paired` exercises the same workflow outside a checkout.

## Execution convergence after `282329c`

The initial integration added paired input support to every engine. The
subsequent change moved the original interfaces onto the same execution
paths. Start with the [architecture map](architecture.md#one-execution-path-per-question)
and [old-to-new usage](dual-ir.md#keep-existing-calls-reuse-the-observation).
The former public names remain callable. Only the frontend knows whether
the user supplied a selector, a live object or a saved definition.

| Boundary | Evidence of shared execution |
|---|---|
| A stateful factory and a measured device file | [One observation, one pinned device](../tests/commands/test_query_snapshots.py) |
| Sampled graph, source definitions, costs and gradient policy | [Fused vs ordered reads](../tests/graph/test_graph_convergence.py), [diagnostic prefixes and custom costs](../tests/journeys/test_observed_convergence.py) |
| Decoder models and fleet layouts | [Generation and service projection](../tests/serving/test_projection.py), [training and cluster](../tests/fleet/test_execution_inputs.py) |
| Legacy compiler and saved lexical source | [Rebinding and publishing edits](../tests/export/test_lexical_ir.py), [native chain decisions](../tests/source/test_chain_evidence.py) |
| Canonicalization and optimization | [One observed path](../tests/compiler/test_canonical_replay.py), [restored sessions](../tests/experiments/test_optimization_input.py) |
| Descriptors and linked calls | [Scheduling and Forge](../tests/commands/test_kernel_convergence.py), [operator trials](../tests/compiler/test_operator_ir.py), [search and precision](../tests/discovery/test_convergence.py) |
| Runtime and hardware evidence | [Live observation and detached replay](../tests/evidence/test_execution_convergence.py), [machine views](../tests/hardware/test_paired_machine.py) |

## What changed at the integration boundary

- [Engine](../proofline/sdk.py) pins the caller's configuration and physical
  selection. Each comparison arm binds its own formats. A [SemanticInput](../proofline/host/ir.py)
  owns a source image or its bare program, shares immutable definitions when
  rebinding, and caches native projections only within one binding. Native
  launch metadata, source locations and process-local trace storage numbers
  are separate from semantic identity.
- [Native cost projection](../cpp/src/application/semantic_cost.cpp) is
  registered in the [application manifest](../cpp/src/application/components.cmake).
  It generates stages for the same resource interpreter used by custom
  programs. A client can attach work after `ir_done`. [The external C++
  consumer](../tests/packaging/native_consumer/study.cpp) exercises the installed
  umbrella header and library.
- [Semantic graph pricing](../cpp/src/application/semantic_graph.cpp) retains
  parameter provenance and identifies a parameter-only product separately
  from its input-dependent consumer. [The hoist case](../tests/compiler/test_blueprint_ir.py)
  creates a 16,384-byte BF16 cache and leaves one kernel. The [tensor
  demand](../cpp/include/proofline/performance/tensor_work.hpp) distinguishes
  allocation roots, operand reads, fixed-width indices and live floating values.
- [Scheduling](../proofline/host/kernels.py) and [discovery](../proofline/discovery/semantic.py)
  now own the moved entry points. Existing verb and lazy imports remain
  available. [Public exports](../proofline/_api.py) drive the installed
  declarations.

## Acceptance journeys

| Engine | Executable evidence |
|---|---|
| Analysis, comparisons, advice | [Crossed hardware/model counterfactuals and certificates](../tests/commands/test_analysis_images.py), [ONNX/GGUF](../tests/commands/test_interchange_ir.py) |
| Training, fleet and serving | [Fixed and searched layouts, pricing and topology](../tests/fleet/test_paired_planning.py), [exact prefixes](../tests/commands/test_fit_images.py), [inferred source decoder](../tests/serving/test_source_decoder.py) |
| Transformations | [Detached emission, execution and checkout publication](../tests/compiler/test_compiler_ir.py), [source operand widths](../tests/source/test_operand_widths.py) |
| Scheduling and Forge | [Site geometry, causal origin and dispatch](../tests/commands/test_kernel_images.py), [interpreter execution](../tests/compiler/test_attention_forge.py) |
| Discovery and precision | [Algebra, contractions, repeated operands and precision selection](../tests/discovery/test_semantic_queries.py) |
| Cost solver | [Decoder integration, user stages and width-dependent live peaks](../tests/engine/test_semantic_cost.py), [tensor storage](../tests/graph/test_semantic_storage.py) |
| Automation | [Operator trials, model ranking, replay and external evidence](../tests/commands/test_automation_ir.py) |
| Measurement and inspection | [Paired measurement and detached evidence](../tests/experiments/test_paired_semantic.py), [PTX, Triton and hardware attribution](../tests/evidence/test_ir_inspection.py) |

The [original paired journeys](../tests/journeys/test_paired_queries.py),
[shared-state replay](../tests/journeys/test_paired_replay.py),
[SDK worker handoff](../tests/journeys/test_sdk_replay.py) and
[installed MCP client](../tests/commands/test_mcp_paired_stdio.py) check
the boundaries across those engines. For dependency-free static replay,
see [wheel verification](../tests/packaging/check_wheel.py).

## Reproduce

Follow [development setup](../CONTRIBUTING.md) to install the editable
extension. Rebuild it after native changes and restart Python processes
that already loaded it. Run from the repository root with the system's
default temporary directory so publication tests can exercise other checkouts.

```sh
python tools/api_stubs.py --check
python -m compileall -q proofline tests
python -m pytest -p no:cacheprovider -q tests
cmake --preset kernel
cmake --build --preset kernel -j5
ctest --preset kernel
git diff --check
```

Use the [CI toolchain recipe](../.github/workflows/ci.yml) for offline
NVRTC and Triton compilation. A CPU interpreter run evaluates kernel
arithmetic. Device launches, CUDA Graph recording, and measured device
timings require the corresponding runtime or original observations.
