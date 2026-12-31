"""Adapt model metadata and configuration to the native serving application."""

from __future__ import annotations

import math
from collections.abc import Mapping, Sequence
from dataclasses import asdict, dataclass
from typing import TYPE_CHECKING, Any, TypeAlias

from proofline._native import cluster_serving as serving
from proofline._native import fleet as kernel
from proofline._utils import sanitize_json as _sanitize_json
from proofline._utils import strict_bool as _strict_bool
from proofline._utils import strict_float as _strict_float
from proofline._utils import strict_int as _strict_int
from proofline.config import settings
from proofline.fleet import profiles, serving_evidence
from proofline.fleet.profiles import ClusterTopologySpec
from proofline.fleet.resources import (
    _MIB,
    ClusterModel,
    ClusterTarget,
    bind_cluster,
    tiers,
)
from proofline.serving.llm_moe import LLMQuantSpec, _coerce_quant_spec

if TYPE_CHECKING:
    from proofline._native import cluster_ir

# Mapping keys are invariant: accept Python integer keys and JSON string keys,
# as well as a mapping assembled from both forms.
DepthDistribution: TypeAlias = Mapping[int, float] | Mapping[str, float] | Mapping[int | str, float]

_SERVING_MODES = ("auto", "colocated", "pd_disaggregated")
_KV_TRANSFER_PATHS = ("auto", "scale_up_nvlink", "leaf_rdma_nixl", "spine_rdma_nixl")
_PREFIX_ROUTERS = ("kv_aware_hash", "round_robin")
_DEPTH_BATCHING_MODES = ("compare", "synchronous", "continuous_depth")


def _normalize_loop_depth_dist(
    dist: DepthDistribution | None,
) -> dict[int, float] | None:
    if dist is None:
        return None
    if not isinstance(dist, Mapping) or not dist:
        raise ValueError(
            "loop_depth_dist must be a non-empty mapping of {depth_steps: probability}"
        )
    cleaned: dict[int, float] = {}
    total = 0.0
    for k, v in dist.items():
        if isinstance(k, bool):
            raise ValueError("loop_depth_dist keys must be positive integers")  # noqa: TRY004 - invalid key value
        try:
            d = int(k)
        except (TypeError, ValueError) as exc:
            raise ValueError(f"invalid loop depth key {k!r}") from exc
        if d < 1:
            raise ValueError(f"loop depth must be >= 1, got {d}")
        p = _strict_float(v, f"loop_depth_dist[{d}]", min_val=0.0)
        cleaned[d] = cleaned.get(d, 0.0) + p
        total += p
    if total <= 0.0:
        raise ValueError("loop_depth_dist probabilities must sum to > 0")
    return {d: p / total for d, p in sorted(cleaned.items()) if p > 0.0}


def analyze_adaptive_depth_batching(
    loop_depth_dist: DepthDistribution,
    active_batch_size: int,
    *,
    compaction_overhead_frac: float | None = None,
) -> dict[str, Any]:
    """Exact order-statistic analysis of variable-depth / looped transformer inference batching.

    Compares synchronous static-depth batching (all sequences wait for max(D_i) across the batch)
    against continuous-depth batching (early-exiting tokens immediately yield compute/HBM slots).
    """
    norm = _normalize_loop_depth_dist(loop_depth_dist)
    assert norm is not None
    b = _strict_int(active_batch_size, "active_batch_size", min_val=1)
    if compaction_overhead_frac is None:
        compaction_overhead_frac = profiles.serving().compaction_overhead
    comp_ovh = _strict_float(
        compaction_overhead_frac, "compaction_overhead_frac", min_val=0.0, max_val=0.5
    )

    return _depth_metrics(norm, serving.depth_profile(list(norm.items()), b, comp_ovh))


def _depth_metrics(norm: Mapping[int, float], profile: serving.DepthProfile) -> dict[str, Any]:
    mean_d, cv_d, e_max_d, sync_p50, sync_p95, sync_p99 = profile.moments
    return {
        "active_batch_size": profile.batch,
        "depth_distribution": {str(k): round(v, 4) for k, v in norm.items()},
        "mean_depth_steps": round(mean_d, 3),
        "depth_cv": round(cv_d, 3),
        "max_depth_steps": max(norm),
        "synchronous_expected_max_steps": round(e_max_d, 3),
        "synchronous_batch_p50_steps": sync_p50,
        "synchronous_batch_p95_steps": sync_p95,
        "synchronous_batch_p99_steps": sync_p99,
        "synchronous_depth_straggler_waste_pct": round(profile.waste_percent, 2),
        "continuous_depth_effective_steps": round(profile.continuous, 3),
        "continuous_depth_speedup_x": round(profile.speedup, 3),
        "provenance": "DERIVED",
    }


@dataclass(frozen=True, slots=True)
class Demand:
    prompt: float
    generation: float
    prompt_cv: float
    generation_cv: float
    histogram: tuple[tuple[float, float, float], ...]
    arrival_qps: float | None
    arrival_cv: float
    ttft_slo_ms: float
    tpot_slo_ms: float
    depth: tuple[tuple[int, float], ...]
    synchronous: bool


@dataclass(frozen=True, slots=True)
class ServingStudy:
    model: kernel.Model
    device: kernel.Device
    fabric: kernel.Network
    backbone_bytes: float
    expert_bytes: float
    kv_per_token: float
    pool_fraction: float
    world_size: int
    hourly_usd_per_rank: float
    skew: float
    jitter: float
    prefill_tp: int | None
    prefill_ep: int
    decode_tp: int | None
    decode_ep: int | None
    mode: str
    prefix_hit: float
    router: str
    transfer: str
    layerwise: bool
    chunked: bool
    demand: Demand
    policy: profiles.Serving
    resident_extra_bytes: float = 0.0


def _histogram(
    buckets: list[tuple[float, float, float]],
) -> tuple[tuple[float, float, float], ...]:
    if not buckets:
        return ()
    scale = max(w for w, _, _ in buckets)
    grouped: dict[tuple[float, float], list[float]] = {}
    for w, p, g in buckets:
        grouped.setdefault((p, g), []).append(w / scale)
    total = math.fsum(w / scale for w, _, _ in buckets)
    rows = tuple((math.fsum(v) / total, p, g) for (p, g), v in sorted(grouped.items()))
    if any(w == 0 for w, _, _ in rows):
        raise ValueError("request_mix weight range loses a positive probability")
    return rows


def _kv_profile(demand: Demand, per_token: float) -> dict[str, Any]:
    buckets = [
        {
            "prompt_len": int(p),
            "gen_len": int(g),
            "probability": w,
            "peak_kv_MiB": (p + g) * per_token / _MIB,
        }
        for w, p, g in demand.histogram
    ]
    ordered = sorted((row["peak_kv_MiB"], row["probability"]) for row in buckets)

    def quantile(q: float) -> float | None:
        cumulative = 0.0
        for size, probability in ordered:
            cumulative += probability
            if cumulative >= q:
                return size
        return ordered[-1][0] if ordered else None

    return {
        "request_mix": buckets or None,
        "max_request_kv_MiB": ordered[-1][0] if ordered else None,
        "kv_per_req_p95_MiB": quantile(0.95),
        "kv_per_req_p99_MiB": quantile(0.99),
        "kv_scope": "full_context_histogram" if buckets else "mean_only",
    }


def _throughput(row: serving.Throughput) -> dict[str, Any]:
    return {
        "meets_p99_slo": row.meets_slo,
        "effective_prefix_hit_rate": round(row.hit_rate, 4),
        "router_load_imbalance": round(row.imbalance, 4),
        "fleet_capacity_qps": round(row.capacity, 2),
        "evaluated_qps": round(row.evaluated, 2),
        "utilization_rho": round(row.utilization, 4),
        "TTFT_p50_ms": round(row.ttft_ms.p50, 2),
        "TTFT_p95_ms": round(row.ttft_ms.p95, 2),
        "TTFT_p99_ms": round(row.ttft_ms.p99, 2),
        "TPOT_p50_ms": round(row.tpot_ms.p50, 3),
        "TPOT_p95_ms": round(row.tpot_ms.p95, 3),
        "TPOT_p99_ms": round(row.tpot_ms.p99, 3),
        "queue_wait_p99_ms": round(row.wait_p99_ms, 2),
        "output_tok_per_s": round(row.output_tps, 1),
        "usd_per_1m_output_tokens": round(row.usd_per_million, 4),
    }


def _placement(
    row: serving.Colocated | serving.Disaggregated | None,
    distribution: dict[int, float] | None,
) -> dict[str, Any] | None:
    if row is None:
        return None
    result: dict[str, Any]
    if isinstance(row, serving.Colocated):
        result = {
            "mode": "colocated",
            "feasible": not row.limit,
            "group_gpus": row.group,
            "tp": row.tp,
            "ep": row.ep,
            "replicas": row.replicas,
        }
        if not row.limit:
            result["batch_per_replica"] = row.batch
            result["hol_tpot_p99_penalty_ms"] = round(row.blocking_ms, 3)
    else:
        result = {"mode": "pd_disaggregated", "feasible": not row.limit}
        if not row.limit:
            kv: serving.Transfer = row.kv
            result.update(
                {
                    "prefill_replicas": row.prefill_replicas,
                    "decode_replicas": row.decode_replicas,
                    "prefill_gpus": row.prefill_replicas * row.prefill.size,
                    "decode_gpus": row.decode_replicas * row.decode.size,
                    "idle_gpus": row.idle_gpus,
                    "prefill_layout": {"tp": row.prefill.tp, "ep": row.prefill.ep},
                    "decode_layout": {
                        "tp": row.decode.tp,
                        "ep": row.decode.ep,
                        "ep_tiers": tiers(row.exchange),
                    },
                    "decode_batch_per_replica": row.batch,
                    "kv_transfer": {
                        "path": kv.path,
                        "payload_per_req_MiB": round(kv.bytes / _MIB, 3),
                        "raw_transfer_ms": round(kv.raw_ms, 3),
                        "exposed_ttft_ms": kv.exposed_ms,
                        "pool_fabric_capacity_gbs": round(kv.capacity_gbs, 1),
                        "max_qps_kv_fabric_cap": kv.capacity_qps,
                        "kv_fabric_utilization_rho": round(kv.utilization, 4),
                        "kv_saturated": kv.saturated,
                    },
                    "pool_capacities_qps": {
                        "prefill_pool": round(row.prefill_qps, 2),
                        "decode_pool": round(row.decode_qps, 2),
                        "kv_transfer_fabric": kv.capacity_qps,
                    },
                    "pool_bottleneck": row.bottleneck,
                    "decode_straggler_p99_mult": round(row.straggler, 4),
                }
            )
    admission = row.admission
    if admission is not None:
        mask = admission.fits
        result.update(
            mean_request_fits=admission.mean_fits,
            max_kv_batch_per_replica=admission.max_batch,
            prefill_kv_budget_MiB=max(0., admission.prefill_budget) / _MIB,
            decode_kv_budget_MiB=max(0., admission.decode_budget) / _MIB,
            request_mix_fits=mask or None,
            all_requests_fit_individually=all(mask) if mask else None,
            unservable_request_fraction=admission.unservable_fraction if mask else None,
        )
    if row.limit:
        result["meets_p99_slo"] = False
        result["reason"] = row.limit
        return result
    result.update(_throughput(row.throughput))
    result["adaptive_depth"] = (
        _depth_metrics(distribution, row.depth) if distribution and row.depth else None
    )
    return result


def analyze_cluster_inference(
    cfg: ClusterModel,
    gpu: ClusterTarget = None,
    *,
    world_size: int | None = None,
    topology: ClusterTopologySpec | str | None = None,
    hourly_usd: float | None = None,
    quant: LLMQuantSpec | str | None = None,
    mode: str | None = None,
    prefill_tp: int | None = None,
    prefill_ep: int | None = None,
    decode_tp: int | None = None,
    decode_ep: int | None = None,
    prompt_len_mean: int | None = None,
    prompt_len_cv: float | None = None,
    gen_len_mean: int | None = None,
    gen_len_cv: float | None = None,
    request_mix: Sequence[Mapping[str, Any]] | None = None,
    serving_context: Mapping[str, Any] | None = None,
    arrival_qps: float | None = None,
    arrival_cv: float | None = None,
    ttft_p99_slo_ms: float | None = None,
    tpot_p99_slo_ms: float | None = None,
    base_prefix_hit_rate: float | None = None,
    prefix_router: str | None = None,
    kv_transfer_path: str | None = None,
    layerwise_kv_transfer: bool | None = None,
    chunked_prefill: bool | None = None,
    kv_pool_util: float | None = None,
    vram_reserve_gib: float | None = None,
    moe_skew_factor: float | None = None,
    rank_jitter_cv: float | None = None,
    loop_depth_dist: DepthDistribution | None = None,
    depth_batching_mode: str | None = None,
) -> dict[str, Any]:
    """Analyze 64-10,000+ GPU production LLM/MoE/Adaptive-Depth inference fleets.

    Models Colocated vs. Prefill-Decode (PD) Disaggregated pools with:
      - Wide-EP decode & 4-tier NVLink/Leaf/Spine communication + straggler tail,
      - Prefill -> Decode KV-cache RDMA/NIXL/NVLink transfer latency & fabric saturation,
      - Request-length distribution & Allen-Cunneen G/G/c P50/P95/P99 TTFT & TPOT queuing bounds,
      - Distributed prefix-cache hit decay (KV-aware consistent-hash vs round-robin routing),
      - Optional adaptive-depth / looped recurrent model step-length straggler analysis.
    """
    if quant is None:
        quant = settings("cluster")["serve_quant"]
    if mode is None:
        mode = settings("cluster")["mode"]
    if prefill_ep is None:
        prefill_ep = settings("cluster")["prefill_ep"]
    if prompt_len_mean is None:
        prompt_len_mean = settings("cluster")["prompt_len"]
    if prompt_len_cv is None:
        prompt_len_cv = settings("cluster")["prompt_cv"]
    if gen_len_mean is None:
        gen_len_mean = settings("cluster")["gen_len"]
    if gen_len_cv is None:
        gen_len_cv = settings("cluster")["gen_cv"]
    if arrival_cv is None:
        arrival_cv = settings("fleet")["arrival_cv"]
    if ttft_p99_slo_ms is None:
        ttft_p99_slo_ms = settings("cluster")["ttft_p99_slo_ms"]
    if tpot_p99_slo_ms is None:
        tpot_p99_slo_ms = settings("cluster")["tpot_p99_slo_ms"]
    if base_prefix_hit_rate is None:
        base_prefix_hit_rate = settings("cluster")["prefix_hit"]
    if prefix_router is None:
        prefix_router = settings("cluster")["prefix_router"]
    if kv_transfer_path is None:
        kv_transfer_path = settings("cluster")["kv_path"]
    if layerwise_kv_transfer is None:
        layerwise_kv_transfer = settings("fleet")["layerwise_kv_transfer"]
    if chunked_prefill is None:
        chunked_prefill = settings("fleet")["chunked_prefill"]
    if kv_pool_util is None:
        kv_pool_util = settings("fleet")["kv_pool_util"]
    if vram_reserve_gib is None:
        vram_reserve_gib = settings("fleet")["vram_reserve_gib"]
    if moe_skew_factor is None:
        moe_skew_factor = settings("cluster")["moe_skew"]
    if depth_batching_mode is None:
        depth_batching_mode = settings("cluster")["depth_mode"]
    policy: profiles.Serving = profiles.serving()
    if mode not in _SERVING_MODES:
        raise ValueError(f"mode must be one of {_SERVING_MODES}, got {mode!r}")
    if prefix_router not in _PREFIX_ROUTERS:
        raise ValueError(f"prefix_router must be one of {_PREFIX_ROUTERS}, got {prefix_router!r}")
    if kv_transfer_path not in _KV_TRANSFER_PATHS:
        raise ValueError(
            f"kv_transfer_path must be one of {_KV_TRANSFER_PATHS}, got {kv_transfer_path!r}"
        )
    if depth_batching_mode not in _DEPTH_BATCHING_MODES:
        raise ValueError(
            f"depth_batching_mode must be one of {_DEPTH_BATCHING_MODES}, got {depth_batching_mode!r}"
        )

    _strict_float(prompt_len_cv, "prompt_len_cv", min_val=0.0, max_val=5.0)
    _strict_float(gen_len_cv, "gen_len_cv", min_val=0.0, max_val=5.0)
    _strict_float(arrival_cv, "arrival_cv", min_val=0.0, max_val=5.0)
    ttft_slo = _strict_float(ttft_p99_slo_ms, "ttft_p99_slo_ms", exclusive_min=0.0)
    tpot_slo = _strict_float(tpot_p99_slo_ms, "tpot_p99_slo_ms", exclusive_min=0.0)
    base_hit = _strict_float(
        base_prefix_hit_rate, "base_prefix_hit_rate", min_val=0.0, max_val=0.99
    )
    kv_util = _strict_float(kv_pool_util, "kv_pool_util", exclusive_min=0.0, max_val=0.98)
    vres = _strict_float(vram_reserve_gib, "vram_reserve_gib", min_val=0.0)
    skew_v = _strict_float(moe_skew_factor, "moe_skew_factor", min_val=1.0)
    _strict_bool(layerwise_kv_transfer, "layerwise_kv_transfer")
    _strict_bool(chunked_prefill, "chunked_prefill")

    if arrival_qps is not None:
        _strict_float(arrival_qps, "arrival_qps", exclusive_min=0.0)

    context = serving_evidence.run_context(serving_context, arrival_qps)
    buckets: list[tuple[float, float, float]] = []
    if request_mix is None:
        prompt: float = float(_strict_int(prompt_len_mean, "prompt_len_mean", min_val=1))
        generation: float = float(_strict_int(gen_len_mean, "gen_len_mean", min_val=1))
    else:
        if not isinstance(request_mix, Sequence) or not request_mix:
            raise ValueError("request_mix must be a non-empty array of request buckets")
        prompt = generation = 0.0
        for idx, bucket in enumerate(request_mix):
            if not isinstance(bucket, Mapping):
                raise TypeError(f"request_mix[{idx}] must be an object")
            if set(bucket) - {"prompt_len", "gen_len", "weight"}:
                raise ValueError(f"request_mix[{idx}] has unknown fields")
            if "prompt_len" not in bucket or "gen_len" not in bucket:
                raise ValueError(f"request_mix[{idx}] requires prompt_len and gen_len")
            buckets.append(
                (
                    _strict_float(
                        bucket.get("weight", 1.0),
                        f"request_mix[{idx}].weight",
                        exclusive_min=0.0,
                    ),
                    float(
                        _strict_int(
                            bucket["prompt_len"],
                            f"request_mix[{idx}].prompt_len",
                            min_val=1,
                        )
                    ),
                    float(_strict_int(bucket["gen_len"], f"request_mix[{idx}].gen_len", min_val=1)),
                )
            )
    norm_depth: dict[int, float] | None = _normalize_loop_depth_dist(loop_depth_dist)
    demand: Demand = Demand(
        prompt=prompt,
        generation=generation,
        prompt_cv=0.0 if buckets else float(prompt_len_cv),
        generation_cv=0.0 if buckets else float(gen_len_cv),
        histogram=_histogram(buckets),
        arrival_qps=float(arrival_qps) if arrival_qps is not None else None,
        arrival_cv=float(arrival_cv),
        ttft_slo_ms=ttft_slo,
        tpot_slo_ms=tpot_slo,
        depth=tuple((norm_depth or {}).items()),
        synchronous=depth_batching_mode == "synchronous",
    )
    with bind_cluster(
        cfg, gpu, topology=topology, hourly_usd=hourly_usd, jitter=rank_jitter_cv
    ) as bound:
        ws: int = bound.world_size(world_size, serving=True)
        qspec: LLMQuantSpec = _coerce_quant_spec(quant)
        rank: cluster_ir.Projection = bound.project(qspec, vres)
        study: ServingStudy = ServingStudy(
            model=rank.model,
            device=rank.device,
            fabric=profiles.network(bound.topology),
            backbone_bytes=rank.backbone_bytes,
            expert_bytes=rank.expert_bytes,
            kv_per_token=rank.kv_per_token,
            pool_fraction=kv_util,
            world_size=ws,
            hourly_usd_per_rank=bound.hourly_usd,
            skew=skew_v,
            jitter=bound.reliability.rank_jitter_cv,
            prefill_tp=_strict_int(prefill_tp, "prefill_tp", min_val=1)
            if prefill_tp is not None
            else None,
            prefill_ep=_strict_int(prefill_ep, "prefill_ep", min_val=1),
            decode_tp=_strict_int(decode_tp, "decode_tp", min_val=1)
            if decode_tp is not None
            else None,
            decode_ep=_strict_int(decode_ep, "decode_ep", min_val=1)
            if decode_ep is not None
            else None,
            mode=mode,
            prefix_hit=base_hit,
            router=prefix_router,
            transfer=kv_transfer_path,
            layerwise=layerwise_kv_transfer,
            chunked=chunked_prefill,
            demand=demand,
            policy=policy,
            resident_extra_bytes=rank.resident_extra_bytes,
        )
        plan: serving.Plan = serving.plan(study)
        requests: serving.Traffic = plan.traffic
        coloc: dict[str, Any] | None = _placement(plan.colocated, norm_depth)
        pd_res: dict[str, Any] | None = _placement(plan.disaggregated, norm_depth)
        selected: dict[str, Any] | None = coloc if plan.selected == "colocated" else pd_res
        assert selected is not None
        depth_comparison: dict[str, Any] | None = selected.get("adaptive_depth")
        if norm_depth and plan.diagnostic_depth:
            # Keep the diagnostic batch for deployments that cannot fit a request.
            depth_comparison = _depth_metrics(norm_depth, plan.diagnostic_depth)

        report = _sanitize_json(
            {
                "kind": "cluster_inference",
                "traffic_revision": serving_evidence.revision(
                    "traffic", asdict(demand)
                ),
                "deployment_revision": serving_evidence.revision(
                    "deployment",
                    {
                        "world_size": ws,
                        "quant": asdict(qspec),
                        "policy": asdict(policy),
                        "kv_per_token": rank.kv_per_token,
                        "pool_fraction": kv_util,
                        "reserve_gib": vres,
                        "skew": skew_v,
                        "jitter": study.jitter,
                        "prefix_hit": base_hit,
                        "router": prefix_router,
                        "transfer": kv_transfer_path,
                        "layerwise": study.layerwise,
                        "chunked": study.chunked,
                    },
                ),
                "serving_context": context,
                **bound.identity,
                **(
                    {"fleet_hourly_usd": ws * bound.hourly_usd}
                    if bound.identity or hourly_usd is not None
                    else {}
                ),
                "model": bound.model.name,
                "device": bound.gpu.name,
                "quant_label": qspec.label,
                "world_size": ws,
                "topology": bound.topology.to_dict(),
                "workload": {
                    **_kv_profile(demand, rank.kv_per_token),
                    "arrival_qps": demand.arrival_qps,
                    "arrival_cv": demand.arrival_cv,
                    "prompt_len_mean": round(requests.prompts.mean, 1),
                    "prompt_len_cv": round(requests.prompt_cv, 3),
                    "prompt_len_p99": round(requests.prompts.p99, 1),
                    "gen_len_mean": round(requests.generation, 1),
                    "gen_len_cv": round(requests.generation_cv, 3),
                    "kv_per_req_mean_MiB": round(plan.kv_per_request / _MIB, 3),
                    "prefix_router": prefix_router,
                    "chunked_prefill": study.chunked,
                    "base_prefix_hit_rate": base_hit,
                    "ttft_p99_slo_ms": ttft_slo,
                    "tpot_p99_slo_ms": tpot_slo,
                },
                "recommended_mode": plan.selected,
                "selected": selected,
                "colocated": coloc,
                "pd_disaggregated": pd_res,
                "adaptive_depth_comparison": depth_comparison,
                "provenance": "DERIVED_AND_ESTIMATED",
            }
        )
        report["serving_identity"] = serving_evidence.expected_identity(report)
        report["prediction_revision"] = serving_evidence.prediction_revision(report)
        return report
