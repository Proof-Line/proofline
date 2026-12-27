# Physical input contracts at 58a6fe3 (2026-12-27)

Source inspection of main before the Constraint IR migration. The interactive schedule,
source optimizer and native-only SDK each lower part of the same physical target.
A sufficient check for the migration is to change an effective ISA or allocation
rule in TOML while keeping the device selector and throughput profile fixed:
the old source path cannot see that change.

| Path | Facts used at this revision |
|---|---|
| [Host device](../proofline/hardware/devices.py) | DeviceSelection.resolve pins catalog/measurement data and SHA. A measured profile may carry [extra calibration](../proofline/hardware/profiles.py) beyond the GPU value. |
| [Format policy](../proofline/hardware/formats.py) | Configuration-scoped rules resolve channels and format overrides into ResourceProfile. The [shared adapter](../cpp/src/infrastructure/measurements.hpp) converts GiB, KiB and decimal GB/s. At this revision unified L1 carveout, q_half_bytes and explicit tiers do not cross this adapter. |
| [Effective architecture](../proofline/hardware/arch_specs.py) | The [native resolver](../cpp/src/resources/capability.cpp) applies device carveouts, MXU widths and feature availability. Its ISA lookup uses specific spelling before the general format alias. The record carries additional feature bits, bank geometry and latency estimates. |
| [GEMM](../proofline/scheduling/gemm_domain.py) | The host supplies machine, capability, atom, cache and format records to the [planner binding](../cpp/python/kernels/gemm_search.cpp). This serves schedule ranking, coverage and [FX emission](../proofline/compiler/lowering/gemm.py). Keep fallback cache rate, layout and search policy outside physical identity. |
| [Static compiler](../cpp/python/application/source_options.cpp) | configure_target starts from a native built-in or nominal quote. [from_profile](../cpp/src/transformation/machine_plan.cpp) separately resolves built-in ISA and formats; an overlay on an ISA alone does not reach that path. The profile dictionary also holds evidence, pins, placement, objectives and query-only numeric overrides. |

Keep legacy [profile revision](../cpp/src/resources/profile.cpp) as a diagnostic.
A complete equality key must additionally account for effective ISA, occupancy
geometry, memory hierarchy, q-half and alias behavior. String labels, input
provenance and tariffs have separate uses. Scope a trial by semantic, target,
workload, implementation and evidence identities even when two hardware
snapshots compare equal.

The [occupancy evaluator](../cpp/src/resources/occupancy.cpp) still tests known
thread and storage limits on unsupported backends; zero calculated residents
in that branch means unavailable occupancy. Empty ISA means unknown rather
than an explicit refusal. See [non-CUDA cases](../tests/hardware/test_non_cuda_accelerators.py),
[alias and carveout tests](../tests/hardware/test_capability.py) and
[SDK catalog parity](../tests/journeys/test_sdk_engine.py).

## Resolved representation (2026-12-27, from 58a6fe3)

[ConstraintIR](../cpp/include/proofline/resources/constraints.hpp) shares immutable
resolved facts. Compilers consume the normalized profile, architecture, allocation
limits and instruction lookup. Device labels, acquisition descriptions and input
rate overrides are retained as metadata. The ordered effective rate table is
authoritative for prices, whereas raw instruction spelling is consulted before
general storage aliases. The legacy profile tag stays available for old receipts.
The new tag, structural equality and the per-domain payload agree on the
[physical field schema](../cpp/src/resources/constraint_fields.hpp).
When extending an input record, add its physical fields to this schema so the
[wire adapter](../cpp/python/resources/constraint_wire.hpp) and identity evolve
together. Preserve readers for older schemas. Cost-policy fallback rates and
hypothetical target studies stay independent of the catalog acquisition path.

The [native allocation example](../cpp/tests/resources/constraints.cpp) models
a hypothetical 17 KiB SM with Hopper allocation rules. H100 uses discrete
carveouts and a 1 KiB system reservation per CTA; see the [NVIDIA Hopper
Tuning Guide §1.4.2.4](https://docs.nvidia.com/cuda/hopper-tuning-guide/index.html#unified-shared-memory-l1-texture-cache).
The [artifact tests](../tests/hardware/test_constraint_wire.py) compare all 41
built-in physical payloads against host-resolved catalog equivalents, retarget
all 17 resolved storage/activation layouts per preset, reopen an explicit
hierarchy with unbounded backing, and exercise unsupported
occupancy with known and unknown outcomes.

Timing probe on Linux x86-64, CPython 3.13.15, editable Release wheel,
GCC 13.3: prepare `ir = compile_constraints("h100"); wire = ir.to_dict()`,
then take the minimum elapsed time of five 2,000-call timeit loops in one
warm process (resolved H100 = `constraints-v1:1822111388269839324`).
Per call: 0.21 µs for `compile_constraints("h100")`, 1.25 µs
for `GPU_PRESETS["h100"].constraint_ir()`, 0.21 µs for
`builtin_constraints("h100")`, 0.72 µs for
`ir.evaluate_launch(128, 32, 1)`, 24.69 µs for `ir.to_dict()`, 130.94 µs for
`ConstraintIR.from_dict(wire)`. Compact JSON was 10,480 bytes. The
structured wire round trip therefore belongs at the storage boundary;
inner loops retain the value itself. These are host conversion costs with
a modeled H100, independent of GPU execution time.
