"""Original acquisition forms and detached images share the same planning operation."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import pytest

import proofline as pl
from proofline.host.frontends import capture_input
from proofline.serving.models import MODEL_PRESETS, LLMConfig

Record = dict[str, Any]


def _site() -> pl.SystemIR:
    return pl.compile_system(
        "h100",
        config={
            "catalogs": {
                "formats": {"w4a16": {"aliases": ["compact"], "storage_bytes": 0.75}},
                "topologies": {
                    "lab": {
                        "extends": "h100_8gpu_ib_ndr_rail",
                        "scale_up_domain_size": 4,
                        "scale_up_bw_uni_gbs": 210.0,
                        "leaf_bw_uni_gbs_per_gpu": 19.0,
                        "leaf_radix_gpus": 8,
                        "spine_oversubscription": 2.0,
                    }
                },
            }
        },
        topology="lab",
    )


def test_decoder_frontends_feed_the_same_native_projection(monkeypatch: pytest.MonkeyPatch) -> None:
    from proofline._native import cluster_ir
    from proofline.fleet import post_training

    site: pl.SystemIR = _site()
    engine: pl.Engine = pl.Engine(site)
    config: LLMConfig = MODEL_PRESETS["llama3-8b"]
    saved: pl.SemanticInput = pl.SemanticInput(pl.compile_serving_ir(config))
    calls: list[str] = []
    project = cluster_ir.project
    lora = post_training.native.lora_decoder

    def priced(*args: Any) -> Any:
        calls.append("cluster")
        assert args[1].revision() == site.device.revision()
        return project(*args)

    def adapted(*args: Any) -> Any:
        calls.append("lora")
        return lora(*args)

    monkeypatch.setattr(cluster_ir, "project", priced)
    monkeypatch.setattr(post_training.native, "lora_decoder", adapted)
    common: Record = {"dtype": "bf16", "base_quant": "compact", "batch_size": 4, "seq_len": 128}
    adapter: Record = engine.plan(saved, mode="lora", **common)
    job: Record = engine.cluster(saved, action="train", world_size=8, tp=2, pp=2, quant="compact")
    for model in ("llama3-8b", config, saved.document["program"]):
        assert engine.plan(model, mode="lora", **common) == adapter
        assert engine.cluster(model, action="train", world_size=8, tp=2, pp=2, quant="compact") == job
    assert calls == ["lora", "cluster"] * 4
    for mode in ("grpo", "parallel", "train"):
        assert engine.plan(config, mode=mode, seq_len=128) == engine.plan(saved, mode=mode, seq_len=128)
    assert pl.workload_from_llm(config, site, quant="compact") == pl.workload_from_llm(
        saved, site, quant="compact"
    )


def test_capture_and_restore_use_one_semantic_dag(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    from torch import nn

    from proofline.fleet import training_and_concurrency as training

    model = nn.Sequential(nn.Linear(32, 64, bias=False), nn.ReLU(), nn.Linear(64, 32, bias=False))
    args: tuple[int, int] = (7, 32)
    site: pl.SystemIR = _site()
    engine: pl.Engine = pl.Engine(site, dtype="bf16")
    observed = capture_input(model, args, gpu=site.device, dtype="bf16")
    saved: Path = tmp_path / "trace.json"
    saved.write_text(json.dumps(observed.document))
    seen: list[tuple[str, int, bool]] = []
    original = training.native.analyze_invocation

    def evaluate(request: Any, saved_bytes: float, fixed: bool) -> Any:
        seen.append(("train", int(saved_bytes), fixed))
        return original(request, saved_bytes, fixed)

    monkeypatch.setattr(training.native, "analyze_invocation", evaluate)
    live: Record = engine.plan(model, mode="train", example_input=args)
    detached: Record = engine.plan(saved, mode="train")
    assert seen == [
        ("train", live["saved_activation_bytes"], False),
        ("train", live["saved_activation_bytes"], True),
    ]
    assert live["batch_domain"] == "symbolic" and detached["batch_domain"] == "fixed"
    for key in (
        "semantic_revision",
        "binding_revision",
        "constraint_revision",
        "system_revision",
        "external_input_bytes",
        "saved_activation_bytes",
        "batch_size_current",
        "parameter_elements",
        "static_bytes",
        "total_bytes",
        "T_step_compiled_fused_us",
        "forward_flops",
        "backward_flops",
    ):
        assert live[key] == detached[key], key
    assert pl.workload_from_module(model, args, site, dtype="bf16") == pl.workload_from_module(
        observed, gpu=site, dtype="bf16"
    )
    for mode in ("diffusion", "lora"):
        assert engine.plan(model, mode=mode, example_input=args) == engine.plan(saved, mode=mode)
    assert engine.plan(saved, mode="lora")["sample_batch_size"] == args[0]


def test_fabric_queries_project_the_saved_physical_system() -> None:
    site: pl.SystemIR = _site()
    assert pl.infer_cluster_topology(site) == site.topology
    assert pl.infer_cluster_storage(site) == site.storage
    assert pl.infer_interconnect(site.device) == pl.infer_interconnect(pl.GPU_PRESETS["h100"])
    for ranks in (4, 8, 16):
        profile = pl.infer_interconnect(site, world_size=ranks)
        assert pl.analyze_collective("all_reduce", 1e6, ranks, site) == pl.analyze_collective(
            "all_reduce", 1e6, ranks, profile
        )
        result: Record = pl.analyze_cluster_collective("all_reduce", 1e6, ranks, site)
        assert result["system_revision"] == site.revision()
        assert result["constraint_revision"] == site.device.revision()
        assert result["T_collective_us"] > 0
    assert (
        pl.infer_interconnect(site, world_size=16).inter_node_bw_uni_gbs
        < pl.infer_interconnect(site, world_size=8).inter_node_bw_uni_gbs
    )


def test_distributed_projection_and_certificates_use_the_observed_step(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    from torch import nn

    from proofline.fleet import distributed

    site: pl.SystemIR = _site()
    model = nn.Sequential(nn.Linear(32, 64, bias=False), nn.ReLU(), nn.Linear(64, 32, bias=False))
    shape: tuple[int, int] = (7, 32)
    layout: pl.ParallelStrategy = pl.ParallelStrategy(dp=2)
    query: Record = {"gpu": site, "dtype": "bf16", "strategy": layout}
    # The legacy distributed training API differentiates the module input.
    observed = capture_input(model, shape, dtype="bf16", gpu=site.device, input_requires_grad=True)
    priced: Record = pl.analyze_distributed_module(model, shape, **query)
    assert priced == pl.analyze_distributed_module(pl.SemanticInput(observed.document), **query)
    assert priced["Q_min_io_per_gpu_MB"] < priced["Q_hbm_per_gpu_MB"]
    assert (
        priced["interconnect"]
        == pl.Engine(site).plan(observed, mode="parallel", strategy=layout, dtype="bf16")["interconnect"]
    )

    def unexpected(*args: Any, **kwargs: Any) -> None:
        pytest.fail("A certificate requested a second observation")

    monkeypatch.setattr(distributed, "analyze_distributed_module", unexpected)
    proof = distributed.prove_distributed_step_z3(model, report=priced)
    lean = distributed.emit_distributed_lean4_certificate(
        model, report=priced, out_path=tmp_path / "step.lean"
    )
    assert proof["proven"]
    assert proof["T_step_floor_us"] == lean["T_step_floor_us"] == priced["T_step_floor_us"]
    assert proof["semantic_revision"] == lean["semantic_revision"] == observed.revision


def test_initial_observation_reuses_current_step_and_only_resamples_other_batches(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    from torch import nn

    from proofline.host import frontends

    device: pl.ConstraintIR = pl.compile_constraints("h100")
    model = nn.Linear(32, 64, bias=False)
    initial = capture_input(model, (2, 32), gpu=device, dtype="bf16", input_requires_grad=True)
    observed: list[tuple[int, bool]] = []

    def probe(layer: nn.Module, inputs: tuple[int, ...], **kwargs: Any) -> pl.SemanticInput:
        observed.append((inputs[0], kwargs["input_requires_grad"]))
        return capture_input(layer, inputs, **kwargs)

    monkeypatch.setattr(frontends, "capture_input", probe)
    step = pl.analyze_training_saturation(
        model,
        (2, 32),
        gpu=device,
        dtype="bf16",
        initial_observation=initial,
    )
    assert observed == [(1, True)]
    assert step["batch_domain"] == "symbolic"
    assert step["semantic_revision"] == initial.revision
    assert step["backward_flops"] > step["forward_flops"]


def test_residual_replays_custom_rates_widths_and_tiers_after_catalog_removal() -> None:
    from dataclasses import replace

    from proofline.hardware.memory_tier import MemoryTier

    gib: int = 1024**3
    device = replace(
        pl.GPU_PRESETS["h100"],
        format_rates=(("w4a16", 7.5e13),),
        memory_tiers=(
            MemoryTier("rf", 16384, 0, 8, tier_class="on_chip_local"),
            MemoryTier("cache", 1e7, 2e12, tier_class="shared_cache"),
            MemoryTier("ram", 40 * gib, 1e12, 2),
            MemoryTier("bus", float("inf"), 1e11, tier_class="host_interconnect"),
        ),
    )
    saved = pl.compile_constraints(
        device,
        config={
            "catalogs": {
                "formats": {
                    "w4a16": {"aliases": ["cold4"], "storage_bytes": 0.75},
                    "fp32": {"aliases": ["lab_scalar"]},
                }
            }
        },
    )
    query: Record = {
        "used_vram_gb": 4,
        "tc_util_pct": 25,
        "alu_util_pct": 50,
        "bw_util_pct": 10,
        "pcie_util_pct": 70,
    }
    with pl.use_config({"catalogs": {"formats": {"bf16": {"aliases": ["cold4", "lab_scalar"]}}}}):
        reduced = pl.residual_gpu_envelope(saved, **query)
        evicted = pl.residual_gpu_envelope(saved, **query, l2_clobbered=True)
    site: pl.ConstraintIR = pl.ConstraintIR.from_dict(
        json.loads(json.dumps(reduced.constraint_ir().to_dict()))
    )
    assert site.revision() != saved.revision()
    assert site.architecture_facts() == saved.architecture_facts()
    assert site.canonical_format("cold4") == "w4a16"
    assert site.profile.storage_bytes("cold4") == 0.75
    assert site.profile.peak_flops("cold4") == saved.profile.peak_flops("w4a16") * 0.75
    assert site.profile.peak_flops("lab_scalar") == saved.profile.peak_flops("fp32") * 0.5
    assert reduced.peak_flops("cold4") == site.profile.peak_flops("cold4")
    assert reduced.vram_gb == device.vram_gb - 4
    rf, cache, ram, host = site.device_facts()["memory_tiers"]
    assert rf["capacity_per_domain_bytes"] == 16384
    assert cache["bandwidth_bps"] < 2e12
    assert ram["capacity_per_domain_bytes"] == 38 * gib
    assert ram["bandwidth_bps"] == pytest.approx(0.9e12)
    assert host["bandwidth_bps"] == pytest.approx(0.3e11)
    assert [tier.level_name for tier in evicted.memory_hierarchy()] == ["rf", "ram", "bus"]
    assert saved.profile.peak_flops("cold4") == 7.5e13
