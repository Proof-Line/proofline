"""Serving plan composition shared by the fit CLI and RPC wire formats."""

from __future__ import annotations

from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from pathlib import Path
from typing import TYPE_CHECKING, Any

from proofline._compat import preserve_record_paths
from proofline.config import effective_settings
from proofline.host.analysis import Report, _parse_gpu_spec

if TYPE_CHECKING:
    from proofline.hardware.constraints import ConstraintIR
    from proofline.hardware.devices import GPU, DeviceSelection
    from proofline.host.ir import SemanticInput
    from proofline.serving.ir import FitTarget, LinkFacts, ServingInput
    from proofline.serving.models import LLMConfig


@dataclass(frozen=True, slots=True)
class FitRequest:
    target: ServingInput | SemanticInput
    gpu: str | GPU | DeviceSelection | ConstraintIR | FitTarget
    prompt_len: int
    gen_len: int
    quant: str
    ttft_slo_ms: float
    tpot_slo_ms: float
    prefix_cache_hit_rate: float | None
    compare_gpus: Sequence[str | GPU | FitTarget | ConstraintIR] | None
    sweep: str | None = None
    online: bool = False
    host_ram_gb: float | None = None
    host_bw_gbs: float | None = None
    kv_dtype: str | None = None
    lm_head_dtype: str | None = None
    embed_dtype: str | None = None
    num_gpus: int | None = None
    hourly_usd: float | None = None
    entry: str = ""
    inputs: LinkFacts | None = None
    members: LinkFacts | None = None
    bindings: LinkFacts | None = None
    model_ref: str | None = None
    context_len: int | None = None

    def __setstate__(self, state: list[Any]) -> None:
        # Frozen slots are pickled positionally. Older requests end at
        # embed_dtype; the constructor supplies defaults for added fields.
        type(self).__init__(self, *state)


@dataclass(frozen=True, slots=True)
class ServingPlan:
    gpu: GPU
    count: int
    slo: Report
    sweep: list[Report]
    scope: str
    offload: Report | None
    launch: Report
    economics: list[Report] | None
    peak_tflops: float = 0.0
    bw_gbs: float = 0.0

    def __setstate__(self, state: list[Any]) -> None:
        type(self).__init__(self, *state)

    def cli_payload(self) -> Report:
        result: Report = {
            **self.slo,
            "sweep": self.sweep,
            "sweep_scope": self.scope,
            "sweep_num_gpus": self.count,
            "moe_offload": self.offload,
            "launch_configs": self.launch,
        }
        if self.economics is not None:
            result["economics"] = self.economics
        return result

    def mcp_payload(self) -> Report:
        result: Report = {
            "slo": self.slo,
            "quant_sweep": self.sweep,
            "quant_sweep_scope": self.scope,
            "quant_sweep_num_gpus": self.count,
            "moe_offload": self.offload,
            "launch_configs": self.launch,
        }
        if self.economics is not None:
            result["economics_comparison"] = self.economics
        return result


def fit(request: FitRequest) -> ServingPlan:
    from proofline._native import deployment, launch_plan, serving_ir
    from proofline._utils import strict_float, strict_int
    from proofline.hardware.constraints import ConstraintIR
    from proofline.hardware.devices import GPU, DeviceSelection
    from proofline.host.ir import SemanticInput
    from proofline.presentation.launch import render_launch
    from proofline.serving.deployment import Offer, Study, prepare_study
    from proofline.serving.economics import report, sweep_report
    from proofline.serving.ir import FitTarget, resolve_serving_model
    from proofline.serving.launch import plan_launch
    from proofline.serving.quantization import LLMQuantSpec

    subject: SemanticInput | None = None
    cfg: serving_ir.Model
    if isinstance(request.target, (SemanticInput, Path, Mapping)):
        subject = SemanticInput.coerce(
            request.target,
            entry=request.entry or None,
            inputs=request.inputs,
            members=request.members,
            bindings=request.bindings,
        )
        cfg = subject.model
    else:
        cfg = resolve_serving_model(
            request.target,
            online=request.online,
            entry=request.entry,
            inputs=request.inputs,
            members=request.members,
            bindings=request.bindings,
        )
    gpu: GPU
    count: int
    target: str | GPU | DeviceSelection | ConstraintIR | FitTarget = request.gpu
    if isinstance(target, ConstraintIR):
        target = FitTarget(target)
    if isinstance(target, FitTarget):
        gpu, count = DeviceSelection.resolve(target.constraints).gpu, target.devices
    elif isinstance(target, GPU):
        gpu, count = target, 1
    else:
        gpu, count = _parse_gpu_spec(target)
    if request.num_gpus is not None:
        explicit: int = strict_int(request.num_gpus, "num_gpus", min_val=1)
        if count > 1 and count != explicit:
            raise ValueError(
                f"num_gpus={explicit} conflicts with fleet of {count} devices"
            )
        count = explicit
    price: float = (
        strict_float(request.hourly_usd, "hourly_usd", min_val=0)
        if request.hourly_usd is not None
        else (
            (target.hourly_usd or 0.0)
            if isinstance(target, FitTarget)
            else gpu.hourly_usd
        )
    )
    policy: Report = effective_settings("fit")
    compare: Sequence[str | GPU | FitTarget | ConstraintIR] = (
        (policy["compare_gpus"] or ())
        if request.compare_gpus is None
        else request.compare_gpus
    )
    study: Study = prepare_study(
        cfg,
        prompt_len=request.prompt_len,
        context_len=request.context_len,
        gen_len=request.gen_len,
        ttft_slo_ms=request.ttft_slo_ms,
        tpot_slo_ms=request.tpot_slo_ms,
        prefix_cache_hit_rate=request.prefix_cache_hit_rate,
    )
    primary_quant: LLMQuantSpec = LLMQuantSpec(
        fmt=request.quant,
        kv_dtype=request.kv_dtype,
        lm_head_dtype=request.lm_head_dtype,
        embed_dtype=request.embed_dtype,
    )
    primary: Offer = study.offer(gpu, primary_quant, num_gpus=count, hourly_usd=price)
    formats: list[Offer] = study.precisions(gpu, count, request.sweep, hourly_usd=price)
    offers: list[Offer] = [study.offer(device, primary_quant) for device in compare]
    result: deployment.Recommendation = study.request.fit(
        primary.request,
        [offer.request for offer in formats],
        [offer.request for offer in offers],
    )
    explicit_ir: bool = (
        isinstance(target, FitTarget)
        or not isinstance(request.target, str)
        or any(isinstance(item, (ConstraintIR, FitTarget)) for item in compare)
    )

    # A serving sweep varies placement and precision over one request.
    # A fixed tensor program may require a batch larger than one even for
    # the reference probe. Preserve that input when comparing with solve.
    identity: dict[str, str] = {}
    if subject is not None:
        identity = {
            "semantic_revision": subject.revision,
            "binding_revision": subject.binding_revision,
            "workload_revision": subject.workload_revision(
                batch_size=study.request.probe_batch
                if isinstance(study.request, deployment.TensorStudy)
                else 1,
                prompt_len=study.request.new_tokens,
                context_len=study.scenario.prompt,
                **(
                    {"gen_len": study.scenario.generated}
                    if cfg.kind != "tensor" or study.scenario.generated
                    else {}
                ),
            ),
        }

    def describe(offer: Offer, outcome: deployment.Outcome) -> Report:
        row: Report = report(study, offer, outcome)
        if request.context_len is not None:
            row.update(prompt_len=request.prompt_len, context_len=request.context_len)
            if cfg.kind != "tensor":
                row["prefix_cached_tokens"] = request.context_len - request.prompt_len
        if explicit_ir:
            row.update(
                semantic_kind=cfg.kind, constraint_revision=offer.constraint_revision
            )
            row.update(identity)
            if cfg.kind != "tensor":
                row["geometry"] = cfg.geometry
        return row

    slo: Report = describe(primary, result.primary)
    sweep: list[Report]
    scope: str
    sweep, scope = sweep_report(study, formats, result.sweep, count)
    launch: Report = {}
    offload: Report | None = None
    reference: str = request.model_ref or cfg.reference
    if cfg.shape is not None:
        launch_spec: launch_plan.LaunchPlan
        launch_spec, offload = plan_launch(
            cfg,
            gpu,
            count,
            request.quant,
            study.scenario.prompt,
            study.scenario.generated,
            launch_plan.launch_sizing(result),
            host_ram_gb=policy["host_ram_gb"]
            if request.host_ram_gb is None
            else request.host_ram_gb,
            host_bw_gbs=policy["host_bw_gbs"]
            if request.host_bw_gbs is None
            else request.host_bw_gbs,
            offer=primary,
        )
        if reference:
            launch = render_launch(
                cfg,
                gpu,
                count,
                primary.canonical_format if explicit_ir else request.quant,
                study.scenario.generated,
                launch_spec,
                slo,
                offload,
                reference,
            )
    economics: list[Report] | None = (
        [describe(offers[row.offer], row.outcome) for row in result.economics]
        if offers
        else None
    )
    return ServingPlan(
        gpu,
        count,
        slo,
        sweep,
        scope,
        offload,
        launch,
        economics,
        primary.request.machine.tensor_rate * count / 1e12,
        primary.request.machine.bandwidth * count / 1e9,
    )


def _fit_quantization_sweep(
    cfg: LLMConfig,
    gpu: GPU,
    *,
    num_gpus: int,
    prompt_len: int,
    gen_len: int,
    ttft_slo_ms: float,
    tpot_slo_ms: float,
    prefix_cache_hit_rate: float,
    sweep: str | None = None,
) -> tuple[list[dict[str, Any]], str]:
    """Run SLO-aware quantization sweep at the exact hardware scale (1 GPU vs multi-GPU cluster)."""
    from proofline._native import deployment
    from proofline.serving.deployment import Offer, Study, prepare_study
    from proofline.serving.economics import sweep_report

    count: int = max(1, int(num_gpus))
    study: Study = prepare_study(
        cfg,
        prompt_len=prompt_len,
        gen_len=gen_len,
        ttft_slo_ms=ttft_slo_ms,
        tpot_slo_ms=tpot_slo_ms,
        prefix_cache_hit_rate=prefix_cache_hit_rate,
    )
    offers: list[Offer] = study.precisions(gpu, count, sweep)
    # Historical direct callers request only the sweep, without a primary offer.
    results: list[deployment.Outcome] = study.request.sweep(
        [offer.request for offer in offers]
    )
    report: tuple[list[Report], str] = sweep_report(study, offers, results, count)
    return report


preserve_record_paths("proofline.commands.fitting", FitRequest, ServingPlan)
