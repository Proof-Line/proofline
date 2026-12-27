# Physical environment implementation — 2026-12-27

Owner: /root. Decision authority: the user journey from hardware frontends through a shared Constraint IR and retained Semantic IR to target-aware compilation, publication and SDK contracts. Baseline: main 58a6fe3.

## Delivery responsibilities

- /root: integrated CLI, host configuration and adapters, public Python SDK, live optimizer, packaging, documentation, release measurements and end-to-end verification.
- /root/ir: native immutable resources::ConstraintIR contract, physical equality and revision, catalog acquisition, Python bindings and [portable wire representation](ir/ownership.md).
- /root/static: static compiler projection, source profiles, semantic and linkage reuse, effective target reporting, and per-invocation device allocation feasibility.
- /root/launch: fitting and emitting [static and live launches](launch/ownership.md), per-CTA resource accounting, C++ Engine and specialization, placement reasons and site-local state.
- /root/schedule: GEMM domain and FX lowering, workload-versus-emitter arithmetic, forge starter generation, launch reports and tuning consumers of a no-fit result.
- /root/nongemm: attention, MoE and reduction scheduling projections of the pinned environment; native kernel and launch catalog overloads.

## Contributors

- /root/semantic: investigate reuse of saved semantic definitions and static compilation across targets.
- /root/physical: map physical resource and scheduling contracts, including non-CUDA and overlay behavior.
- /root/codegen: trace target selection to static and live code emission.
- /root/compat: compare the design branch with the SDK and compiler contracts on main.
- /root/replay: independently verify cross-frontend parity and physical snapshot replay.
- /root/witness: compare modeled and emitted launch domains, precision and allocations.
