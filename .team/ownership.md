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

## Derived domains — from a456365, 2026-12-27

See [architecture and contracts](derived-domains.md) before editing a shared interface.

- /root: integrated design and final authority, shared product-space generator, C++ GEMM search/pricing, CUDA panel layout and native catalogs, register grant derivation, documentation, builds, packaging and end-to-end trials.
- /root/ir: physical capacity inversion and executable equivalence with native allocation, SDK and Python access; inline Constraint IR binding for the MCP compiler and schedule frontends.
- /root/schedule: host policy, report interface, CLI, FX and Forge adoption including scalar FMA strip execution and ordered epilogue ownership across reduction protocols; tuning portfolio, derived neighborhoods, pinned sessions and route replay, Python tests and GEMM bindings.
- /root/launch: derived static and live kernel geometry, runtime integration and code emission; wide-row streaming realization for fused normalization and softmax on real physical targets.
- /root/static: library cost envelope, symbolic matrix planning, calibration pricing and emitted cost integration.
- /root/nongemm: attention, MoE and reduction domains across SDK, host and policies; grouped MoE direct pointer ABI and starter execution.
- /root/spatial: spatial solver, physical domain projections, forward and gradient blueprints.
- /root/compat: exact recommendations/certificates interface, optimized coverage of the full derived domain and grouped traversal from the physical locality window.
- /root/witness: independent semantic and optimum checks against a small exhaustive reference.
- /root/replay: independent real kernel run validation on products outside the former grid.
- /root/attention: native and host attention geometry, split workspace and grouped/causal Forge kernels, coordinating shared policy with /root/nongemm.
- /root/reduction: native and host row dataflow and physical geometry; end-to-end single-team and split-row implementation for explicit Forge reductions. Coordinate launch projection with /root/launch and tuning identity with /root.
- /root/schedule: row tuning trial generation and measured feedback after the new Forge row implementation. Own the consistency of persisted trials with the admitted partition, participation protocol and launch price. /root owns the initial portfolio and CLI contract; /root/reduction owns projection of a requested geometry onto the row domain.
- /root/ir: the CLI and MCP AutoOpt target bindings for plan, init and evidence-based mutation. Existing sessions keep their own pinned environment and workload; the compiler application belongs to /root and /root/schedule.
- /root/nongemm: group expert panels by team-specific register capacity, derive the K/stage envelope before counting generated launches and retain explicit-grid admissions. Own native MoE scheduling and executable examples including adapter diagnostics; coordinate shared ProductSpace contracts with /root.
- /root/schedule: downstream experimental schedule queries and selectors in `experiments/optimization/schedules.py`. Bind explicit operator geometry to the same physical family as the compiler and use byte-level allocation records. /root supplies raw bytes at the production solver boundary.

## Physical workspace and caller budget — 2026-12-27

The user's physical target remains immutable. A caller may offer less workspace for an individual launch. The effective allowance is the smaller of the two, including a zero-byte query. Compute this before ranking; an experiment budget must not be a filter on the displayed shortlist.

- /root: common budget representation, GEMM and certificates, top-level Forge wiring, integration, documentation and release.
- /root/reduction: one- and two-grid row families and edited configurations, native through the Forge row emitter.
- /root/attention: native and host attention family under a query workspace bound, including the attention Forge projection.
- /root/ir: CLI and MCP budget selectors on schedule and Forge requests.
- /root/schedule: trial selectors and manifests, AutoLoop budget projection, keyed AutoOpt portfolio and row feedback. Coordinate with the two solver owners above on the three implemented workspace-consuming families.

## Physical replay at the experiment boundary — 2026-12-27

- /root: integrated release, public docs, split-product runtime and the SDK workspace contract. Retain the native semantic model and the distinction between device limits and query allowances.
- /root/attention: keep the emitted launcher inside the physical and query limit when live batches and lengths vary. Verify through real launches.
- /root/schedule: AutoLoop experiment session target persistence and restore. Preserve existing checkpoint and profile contracts, bind the original machine for child analyses, and own the session-level tests.
- /root/ir: AutoLoop CLI/MCP target and zero-budget projections, including cross-directory tests. Coordinate the invocation boundary with /root/schedule.
