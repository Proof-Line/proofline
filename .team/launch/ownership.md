# Physical launch selection, 2026-12-27

* /root/launch: emitter-facing resource fit and common native launch contract. Owns static graph, diagnostic, and generated code updates.
* /root/launch/live: C++ Engine, native binding, live specialization and tests; consumes common launch contract, coordinates /root/schedule directly.
* /root/launch/journey: static compiler acceptance test author and independent validation of generated artifacts.

## Derived launch domains, from a456365

- /root/launch: native generation from physical limits + semantic workloads, static lowering and diagnostics. Own launch_fit.hpp, launch_fit.cpp, graph_fusion_kernels.cpp, graph_fusion_cost.cpp (product) and codegen.cpp (excluding FX), emitters and cpp/tests/transformation/launch_fit.cpp.
- /root/launch/live: live compiler workload (scenario shape) adapter, C++ Engine and specialization, tests, coordination with /root.
- /root/launch/journey: independent static acceptance tests including dynamic dispatch and offline validation. Own tests/source/test_physical_launch.py. Coordinate with /root/replay on actual GPU use.
- /root/launch/vector: physical pointwise and reduction generation (vector_domain.cpp/.hpp and its tests); coordinate occupancy, FX and runtime geometry on the common launch path directly with /root/launch and /root/schedule.

## Physical register ceilings, 2026-12-27

- /root/launch: explicit NVIDIA cap propagation into static and live CUDA and Triton emission, engine/constraint reporting and integration. Coordinate FX/Forge with /root/schedule.
- /root/launch/journey: independent register-cap controls and compiler observations. Own additions to tests/source/test_physical_launch.py, validation.md.

## Streaming physical rows (D15), 2026-12-27

- /root/launch: overall integration, shared representation, width eligibility, source binding and dispatch, cost accounting, reporting, verification. Coordinates /root, /root/reduction.
- /root/launch/vector: row-domain projection, physical ranking, executable controls; owns vector_domain and shared physical per-row demand helpers.
- /root/launch/live: live engine, specialization, dispatcher and live user-journey tests.
- /root/launch/journey: static source acceptance and independent offline AOT/numerics; tests/source/test_physical_launch.py, validation notes.
- /root/launch/cuda: generated CUDA row kernel and launch ABI, cpp/src/kernels/emit_cuda.cpp, related CUDA emitter tests.
- /root/launch/triton: generated inference Triton row kernel and launch ABI, cpp/src/kernels/emit_triton.cpp, associated emitter tests.
- /root/launch/autograd: Triton training kernels, dispatch and autograd verification, cpp/src/kernels/emit_triton_autograd.cpp and tests/specialization/test_training_autograd.py.

## Dynamic row storage opt-in (D18), 2026-12-27

- /root/launch: shared driver binding, opt-in and cache behavior, physical row projection/ranking, register telemetry and native tests; end-to-end CUDA integration.
- /root/launch/cuda: matched GPU timing and accuracy study of resident/stream offsets at 4 and 128 rows, independent of production edits; communicate results to /root/launch and /root.
- /root/launch/journey: static/live and prepared acceptance testing, measured large shared launches and register grant metadata; coordinate GPU use with /root/launch/cuda.
