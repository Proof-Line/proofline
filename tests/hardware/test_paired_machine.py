"""One physical projection for compact costs, typed DAGs and graph certificates."""

from __future__ import annotations

from dataclasses import replace
from typing import Any

import pytest

from proofline import (
    GPU,
    GPU_PRESETS,
    ConstraintIR,
    Engine,
    compile_constraints,
    use_config,
)
from proofline.graph.bounds import CompiledDAG, compile_dag
from proofline.graph.ir import ComputeDAG, OpNode
from proofline.graph.phase import Phase
from proofline.hardware.devices import (
    Cost,
    accelerability,
    bound_by,
    crit_traffic,
    crit_work,
    parse_device_spec,
    rank,
    score,
)
from proofline.hardware.memory_tier import (
    MemoryTier,
    cumulative_capacities,
    resolve_interfaces,
)


def _model(dtype: str) -> ComputeDAG:
    return ComputeDAG(
        "vector",
        [OpNode(0, "add", "elemwise", 2e8, 0, 0, 1e9, 0, 0)],
        dtype=dtype,
        input_bytes=5e8,
        output_bytes=5e8,
    )


def test_physical_scope_is_local_to_a_candidate_and_carries_both_clocks() -> None:
    device: GPU = replace(GPU_PRESETS["h100"], t=3e-6, tau_graph=1e-6, tau_eager=17e-6)
    saved: ConstraintIR = compile_constraints(
        device, config={"catalogs": {"formats": {"fp32": {"aliases": ["local"]}}}}
    )
    view, count = parse_device_spec(ConstraintIR.from_dict(saved.to_dict()))
    assert count == 1
    compute: Cost = Cost("compute", 1e12, 0, 1, "local")
    serial: Cost = Cost("launch", 0, 0, 1)
    candidates: dict[str, Cost] = {"compute": compute, "launch": serial}
    f32: float = device.peak_flops("fp32")
    with use_config({"catalogs": {"formats": {"bf16": {"aliases": ["local"]}}}}):
        assert score(compute, device) == 1e12 / device.peak_flops("bf16")
        for machine in (saved, view):
            assert score(compute, machine) == 1e12 / f32
            assert score(serial, machine) == 3e-6
            assert score(serial, machine, use_graph_tau=True) == 1e-6
            assert crit_work(machine, "local") == 3e-6 * f32
            assert crit_traffic(machine, True) == 1e-6 * device.BW
            assert accelerability(compute, machine) == (1e12 / f32) / 3e-6
            assert bound_by(compute, machine) == "compute"
            assert rank(candidates, machine) == [
                ("launch", 3e-6, "serial", 1),
                ("compute", 1e12 / f32, "compute", (1e12 / f32) / 3e-6),
            ]


def test_native_engine_and_compiled_sweep_see_the_same_limiting_interface() -> None:
    # A slow middle tier deliberately dominates HBM. A flat resource model
    # would silently report a different bottleneck for the same workload.
    tiers: tuple[MemoryTier, ...] = (
        MemoryTier("rf", 16384, 0, 8, peer_group_size=4, tier_class="on_chip_local"),
        MemoryTier("shared", 1e7, 1e9, tier_class="shared_cache"),
        MemoryTier("mem", 16e9, 1e12),
    )
    device: GPU = replace(GPU_PRESETS["h100"], memory_tiers=tiers)
    saved: ConstraintIR = ConstraintIR.from_dict(device.constraint_ir().to_dict())
    view, _ = parse_device_spec(saved)
    captured: CompiledDAG = compile_dag(_model("torch.float32"))
    rows: list[dict[str, Any]] = captured.sweep([device, saved, view], "forward")
    assert rows[0] == rows[1] == rows[2]
    assert rows[0]["binding_tier"] == "shared"
    assert rows[0]["T_abs_floor_us"] == 1e6
    native = captured.estimate_for(Engine(saved).native, Phase.FORWARD).estimate
    assert native.floor == captured.estimate(device, "forward").floor == 1
    assert native.binding_tier == "shared"
    assert view.memory_hierarchy() == device.memory_hierarchy() == tiers
    assert cumulative_capacities(tiers)[1] == 1e7 + 8 * 16384
    assert resolve_interfaces(tiers)[0].effective_domains == 2
    assert resolve_interfaces(tiers, allow_peer_bypass=False)[0].effective_domains == 8


def test_native_vocabulary_can_extend_an_existing_profile() -> None:
    from proofline import get_arch_capability
    from proofline._native.constraints import resolve

    # Native clients can name a measured channel after collecting the rates.
    # Reopening this valid image preserves the independent measurement revision.
    base: ConstraintIR = compile_constraints("h100")
    named: ConstraintIR = resolve(
        base.profile,
        base.architecture,
        get_arch_capability(base),
        {**base.aliases, "lab32": "fp32"},
        {
            key: (row["activation_bytes"], row["trace_dtype"], row["packed"], row["sparse"])
            for key, row in base.layouts.items()
        },
    )
    saved: ConstraintIR = ConstraintIR.from_dict(named.to_dict())
    assert saved.profile.revision() == base.profile.revision()
    assert saved.revision() != base.revision()
    engine: Engine = Engine(saved)
    expected: float = 2e12 / base.profile.peak_flops("fp32")
    for spelling in ("lab32", "torch.LAB32", "torch.float32"):
        graph: ComputeDAG = _model(spelling)
        graph.nodes[0].W_fwd = 2e12
        plan: CompiledDAG = compile_dag(graph)
        assert plan.estimate_for(engine.native, Phase.FORWARD).estimate.compute_seconds == expected
        for machine in (saved, engine.device):
            assert score(Cost("projection", 2e12, 0, 1, spelling), machine) == expected
            assert plan.estimate(machine, "forward").compute_seconds == expected


def test_proof_projects_the_pinned_vocabulary_and_restores_the_caller() -> None:
    pytest.importorskip("z3")
    from proofline.graph.formal_prover import prove_lower_bound_z3

    saved: ConstraintIR = compile_constraints(
        "h100", config={"catalogs": {"formats": {"fp32": {"aliases": ["local"]}}}}
    )
    model: ComputeDAG = _model("local")
    model.nodes[0].W_fwd = 2e12
    with use_config({"catalogs": {"formats": {"bf16": {"aliases": ["local"]}}}}):
        test: dict[str, Any] = prove_lower_bound_z3(model, device=saved, phase="forward")
        assert test["proven"]
        assert test["T_abs_floor_us"] == pytest.approx(2e18 / saved.profile.peak_flops("fp32"))
        assert GPU_PRESETS["h100"].peak_flops("local") == GPU_PRESETS["h100"].peak_flops("bf16")


def test_external_rate_callback_is_a_physical_projection() -> None:
    class Laboratory(GPU):
        def peak_flops(self, dtype: Any = None, sparse_24: bool = False) -> float:
            return 25e9

    adapter: GPU = Laboratory("chamber", F=1e15, BW=1e12, t=1e-6)
    workload: Cost = Cost("vector", 2e8, 1e9, 1)
    estimate = compile_dag(_model("fp32")).estimate(adapter, "forward")
    assert estimate.compute_seconds == score(workload, adapter) == 2e8 / 25e9
    assert rank({"trial": workload}, adapter)[0][2] == "compute"
