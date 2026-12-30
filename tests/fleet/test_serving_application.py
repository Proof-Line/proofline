"""Serving decisions remain comparable between auto search and pinned layouts."""

from __future__ import annotations

from typing import Any

import pytest

import proofline as pl
from proofline.fleet.cluster_serving import (
    analyze_adaptive_depth_batching,
    analyze_cluster_inference,
)
from proofline.fleet.resources import bind_cluster
from proofline.serving.llm_moe import _coerce_quant_spec
from proofline.serving.models import LLMConfig


def test_asymmetric_placement_matches_fixed_mode_replay() -> None:
    model: LLMConfig = LLMConfig()
    depth: dict[int, float] = {1: 0.75, 4: 0.25}
    workload: dict[str, Any] = {
        "world_size": 17,
        "request_mix": [
            {"weight": 3, "prompt_len": 128, "gen_len": 64},
            {"weight": 1, "prompt_len": 512, "gen_len": 128},
        ],
        "prefill_tp": 2,
        "decode_tp": 3,
        "loop_depth_dist": depth,
    }
    automatic: dict[str, Any] = analyze_cluster_inference(model, "h100", **workload)
    assert automatic["workload"]["prompt_len_mean"] == 224
    assert automatic["workload"]["prompt_len_p99"] == 512
    assert automatic["workload"]["gen_len_mean"] == 80
    assert automatic["selected"] == automatic[automatic["recommended_mode"]]
    split: dict[str, Any] = automatic["pd_disaggregated"]
    assert (
        split["prefill_replicas"] * 2
        + split["decode_replicas"] * 3
        + split["idle_gpus"]
        == 17
    )
    for mode in ("colocated", "pd_disaggregated"):
        fixed: dict[str, Any] = analyze_cluster_inference(
            model, "h100", mode=mode, **workload
        )
        assert fixed["selected"] == automatic[mode]
        row: dict[str, Any] = fixed["selected"]
        batch: int = row.get("batch_per_replica") or row["decode_batch_per_replica"]
        assert fixed["adaptive_depth_comparison"] == analyze_adaptive_depth_batching(
            depth, batch
        )


def test_infeasible_placements_retain_distinct_causes_and_depth_diagnostic() -> None:
    report: dict[str, Any] = analyze_cluster_inference(
        LLMConfig(),
        "h100",
        world_size=1,
        vram_reserve_gib=100,
        loop_depth_dist={2: 1.0},
    )
    assert report["colocated"]["reason"] == "weights_plus_kv_exceed_vram"
    assert report["pd_disaggregated"]["reason"] == "world_size_too_small_for_p_plus_d"
    assert report["adaptive_depth_comparison"] == analyze_adaptive_depth_batching(
        {2: 1.0}, 32
    )


def test_joint_support_changes_admission_at_identical_marginals() -> None:
    image = pl.compile_serving_ir("llama3-8b")
    site = pl.compile_system("h100")
    engine = pl.Engine(site)
    with bind_cluster(image, site) as bound:
        rank = bound.project(_coerce_quant_spec("fp8"), 0)
        weights = rank.backbone_bytes + rank.expert_bytes
        vram = bound.gpu.usable_vram_bytes()

    def run(rows: list[dict[str, int]], budget: float = 280) -> dict[str, Any]:
        return engine.cluster(
            image,
            action="serve",
            mode="colocated",
            world_size=1,
            request_mix=rows,
            quant="fp8",
            prefill_tp=1,
            decode_tp=1,
            vram_reserve_gib=0,
            kv_pool_util=(weights + budget * 2**20) / vram,
            base_prefix_hit_rate=0,
            arrival_qps=0.1,
        )

    a = [{"prompt_len": 4096, "gen_len": 512}, {"prompt_len": 128, "gen_len": 8}]
    b = [{"prompt_len": 4096, "gen_len": 8}, {"prompt_len": 128, "gen_len": 512}]
    x, y = run(a), run(b)
    assert x == run(a[::-1]) == run(a * 2)
    assert x["traffic_revision"] != y["traffic_revision"]
    assert (
        x["workload"]["kv_per_req_mean_MiB"]
        == y["workload"]["kv_per_req_mean_MiB"]
        == 148.25
    )
    assert x["workload"]["kv_per_req_p99_MiB"] == 288
    assert y["workload"]["max_request_kv_MiB"] == 256.5
    failed, good = x["selected"], y["selected"]
    assert failed["mean_request_fits"] and not failed["all_requests_fit_individually"]
    assert failed["request_mix_fits"] == [True, False]
    assert failed["unservable_request_fraction"] == 0.5
    assert not failed["feasible"] and not failed["meets_p99_slo"]
    assert good["feasible"] and good["unservable_request_fraction"] == 0
    assert run(a, 500)["selected"]["max_kv_batch_per_replica"] == 1
    assert run(a, 288.01)["selected"]["feasible"]
    assert not run(a, 287.99)["selected"]["feasible"]
    rare = run([a[0], {**a[1], "weight": 999}])
    assert rare["workload"]["kv_per_req_p99_MiB"] == 8.5
    assert rare["selected"]["unservable_request_fraction"] == pytest.approx(0.001)
    assert not rare["selected"]["feasible"]
    with pytest.raises(ValueError, match="unknown fields"):
        run([{**a[0], "arrived_at": 42}])


def test_moments_do_not_establish_tail_residency() -> None:
    report = analyze_cluster_inference(LLMConfig(), "h100", world_size=8)
    assert report["workload"]["kv_scope"] == "mean_only"
    assert report["workload"]["max_request_kv_MiB"] is None
    assert report["selected"]["all_requests_fit_individually"] is None
    assert report["selected"]["unservable_request_fraction"] is None
