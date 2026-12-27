"""Replay a resolved environment with no dependency on the importing catalog."""

from __future__ import annotations

import json
import math
import pickle
from dataclasses import replace
from typing import TYPE_CHECKING, Any

import pytest

from proofline._native import occupancy
from proofline._native.constraints import ConstraintIR, builtin_constraints
from proofline._native.profile import builtin_targets
from proofline.config import load_config, use_config
from proofline.hardware.devices import GPU, GPU_PRESETS
from proofline.hardware.memory_tier import MemoryTier

if TYPE_CHECKING:
    from proofline._native.constraints import LaunchAssessment


def test_native_catalog_survives_json_and_map_reordering() -> None:
    for key in builtin_targets():
        ir: ConstraintIR = builtin_constraints(key)
        document: dict[str, Any] = ir.to_dict()
        assert document["schema"] == "proofline.constraints.v1"
        encoded: str = json.dumps(document, allow_nan=False)
        reordered: dict[str, Any] = json.loads(
            encoded, object_pairs_hook=lambda pairs: dict(reversed(pairs))
        )
        replay: ConstraintIR = ConstraintIR.from_dict(reordered)
        assert replay == ir, key
        assert replay.profile.revision() == ir.profile.revision()
        assert json.dumps(replay.to_dict(), allow_nan=False) == encoded


def test_host_and_native_frontends_agree_on_physical_facts() -> None:
    with use_config(load_config(discover=False)):
        for key in builtin_targets():
            native: ConstraintIR = builtin_constraints(key)
            host: ConstraintIR = GPU_PRESETS[key].constraint_ir()
            assert host == native, key
            assert hash(host) == hash(native)
            assert host.to_dict() == native.to_dict(), key


def test_measure_allocation_under_partial_and_full_physical_models() -> None:
    hopper: ConstraintIR = builtin_constraints("h100")
    moved: ConstraintIR = pickle.loads(pickle.dumps(hopper))
    assert moved == hopper
    usage: LaunchAssessment = moved.evaluate_launch(
        threads=128, registers=32, shared_bytes=1
    )
    assert usage["allocated_smem"] == 1152
    assert usage["allocated_registers_per_warp"] == 1024
    assert usage["feasible"] and usage["resident_ctas"]
    assert moved.device_facts()["memory_tiers"] == []
    assert moved.memory_tiers()[-1]["tier_class"] == "main_memory"
    assert (
        moved.memory_tiers(include_host_spill=True)[-1]["tier_class"]
        == "host_interconnect"
    )

    tpu: ConstraintIR = builtin_constraints("tpu_v6e")
    unknown: LaunchAssessment = tpu.evaluate_launch(
        threads=128, registers=32, shared_bytes=0
    )
    assert unknown["feasible"] is None and unknown["resident_ctas"] is None
    assert unknown["allocated_registers_per_warp"] is None
    miss: LaunchAssessment = tpu.evaluate_launch(
        threads=tpu.limits.max_threads + 1, registers=1, shared_bytes=0
    )
    assert miss["feasible"] is False
    assert "thread_hw_limit" in miss["limiters"]
    assert not tpu.capacity().supported
    assert tpu.register_capacity(1) is None
    assert tpu.register_capacity(1, max_quantized_registers=17) == 17
    assert tpu.register_capacity(tpu.capacity().warps + 1) == 0


def test_inverse_residency_for_a_saved_target() -> None:
    ir: ConstraintIR = builtin_constraints("h100")
    bounds: occupancy.Capacity = ir.capacity(resident_ctas=3)
    assert bounds.supported and bounds.warps == 21
    assert bounds.shared_bytes == 75 * 1024
    assert ir.register_capacity(4, resident_ctas=3) == 168
    assert occupancy.register_capacity(ir.limits, 4, 3, 167) == 160
    assert ir.register_capacity(4, 3, 7) == 0
    # A query limits allocated (quantized) registers. The silicon cap itself
    # still allows 255, whose allocation rounds up to 256 registers/thread.
    assert ir.register_capacity(4, max_quantized_registers=255) == 255
    assert ir.register_capacity(4, max_quantized_registers=254) == 248
    for delta_regs, delta_bytes, expected in ((0, 0, 3), (1, 0, 2), (0, 1, 2)):
        usage: LaunchAssessment = ir.evaluate_launch(
            threads=4 * ir.limits.warp_size,
            registers=168 + delta_regs,
            shared_bytes=bounds.shared_bytes + delta_bytes,
        )
        assert usage["resident_ctas"] == expected

    with use_config({"catalogs": {"devices": {"h100": {"smem_per_sm_kb": 17}}}}):
        limited: ConstraintIR = GPU_PRESETS["h100"].constraint_ir()
        assert limited.capacity(3).shared_bytes == 4736
        assert limited.capacity(18).warps == 0
        assert ir.capacity(3).shared_bytes == bounds.shared_bytes
    assert occupancy.capacity(limited.limits, 3).shared_bytes == 4736
    with pytest.raises(ValueError, match="resident_ctas"):
        ir.capacity(0)


def test_custom_tiers_isa_and_rates_are_closed_over_the_original_environment() -> None:
    device: GPU = replace(
        GPU_PRESETS["h100"],
        q_half_bytes=1.5e6,
        unified_l1_smem_per_sm_kb=192.0,
        format_rates=(("fp16", 321e12),),
        memory_tiers=(
            MemoryTier("cache", 8 * 1024, 1e12, 4, tier_class="shared_cache"),
            MemoryTier("main", math.inf, 2e11),
        ),
    )
    with use_config(
        {"catalogs": {"architectures": {"sm90": {"mma_aliases": {"lab": "fp16"}}}}}
    ):
        ir: ConstraintIR = device.constraint_ir()
        payload: str = json.dumps(ir.to_dict(), allow_nan=False)

    doc: dict[str, Any] = json.loads(payload)
    assert doc["device"]["memory_tiers"][1]["capacity_per_domain_bytes"] is None
    assert doc["device"]["unified_l1_smem_bytes"] == 192 * 1024
    assert doc["device"]["q_half_bytes"] == 1.5e6
    assert doc["overrides"] == [["fp16", 321e12]]
    replay: ConstraintIR = ConstraintIR.from_dict(doc)
    assert replay == ir
    assert replay.architecture_facts() == doc["architecture"]
    assert replay.format_overrides == device.format_rates
    assert replay.device_facts() == doc["device"]
    assert replay.memory_tiers() == doc["device"]["memory_tiers"]
    assert replay.profile.peak_flops("fp16") == 321e12
    assert replay.instruction("lab") == replay.instruction("fp16")
    doc["name"] = "Display-only label"
    doc["source"] = "another-host"
    assert ConstraintIR.from_dict(doc) == replay
    doc["device"]["memory_tiers"][0]["num_domains"] = 2
    with pytest.raises(ValueError, match=r"constraints\.revision"):
        ConstraintIR.from_dict(doc)
    assert replay.to_dict()["device"]["memory_tiers"][0]["num_domains"] == 4


@pytest.mark.parametrize(
    ("path", "replacement"),
    [
        ("schema", "proofline.constraints.v2"),
        ("device.bandwidth", math.inf),
        ("device.channels.F", False),
        ("architecture.carveout.max_threads", 1.5),
        ("architecture.carveout.supported", 1),
        ("architecture.carveout.register_words", 1),
        ("architecture.unrecognized_feature", True),
    ],
)
def test_malformed_snapshot_reports_the_field(path: str, replacement: object) -> None:
    document: dict[str, Any] = builtin_constraints("h100").to_dict()
    cursor: dict[str, Any] = document
    *parents, field = path.split(".")
    for key in parents:
        cursor = cursor[key]
    cursor[field] = replacement
    with pytest.raises(ValueError) as failure:
        ConstraintIR.from_dict(document)
    assert f"constraints.{path}" in str(failure.value)


def test_missing_fact_does_not_inherit_the_local_default() -> None:
    document: dict[str, Any] = builtin_constraints("h100").to_dict()
    del document["architecture"]["has_tma"]
    with pytest.raises(ValueError, match=r"constraints\.architecture\.has_tma"):
        ConstraintIR.from_dict(document)


def test_packed_layout_is_physical_even_when_storage_and_rates_match() -> None:
    initial: ConstraintIR = builtin_constraints("h100")
    with use_config(
        {
            "catalogs": {
                "formats": {
                    "w4a16": {
                        "activation_bytes": 4,
                        "trace_dtype": "fp32",
                        "packed": True,
                    }
                }
            }
        }
    ):
        model: ConstraintIR = GPU_PRESETS["h100"].constraint_ir()
        document: dict[str, Any] = json.loads(json.dumps(model.to_dict()))
    assert model.profile.revision() == initial.profile.revision()
    assert model != initial and model.revision() != initial.revision()
    replay: ConstraintIR = ConstraintIR.from_dict(document)
    assert replay == model
    assert replay.aliases["awq"] == "w4a16"
    assert replay.profile.storage_bytes("awq") == 0.5
    assert replay.layouts["w4a16"] == {
        "activation_bytes": 4.0,
        "trace_dtype": "fp32",
        "packed": True,
        "sparse": True,
    }
    replay.layouts["w4a16"]["packed"] = False
    assert replay.layouts["w4a16"]["packed"]
    document["layouts"]["w4a16"]["activation_bytes"] = 2.0
    with pytest.raises(ValueError, match=r"constraints\.revision"):
        ConstraintIR.from_dict(document)
