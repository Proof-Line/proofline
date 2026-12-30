"""Serving plan composition shared by the fit CLI and RPC wire formats."""

from __future__ import annotations

from collections.abc import Sequence
from dataclasses import dataclass
from typing import TYPE_CHECKING, Any, TypeVar

from proofline._compat import preserve_record_paths
from proofline.config import effective_settings
from proofline.host.analysis import Report

_RecordT = TypeVar("_RecordT")


def _positional_setstate(cls: type[_RecordT]) -> type[_RecordT]:
    """Install positional __setstate__ after dataclass(slots=True) (Python 3.10 overwrites it)."""

    def __setstate__(self: Any, state: list[Any]) -> None:
        type(self).__init__(self, *state)

    setattr(cls, "__setstate__", __setstate__)
    return cls

if TYPE_CHECKING:
    from proofline.hardware.constraints import ConstraintIR
    from proofline.hardware.devices import GPU, DeviceSelection
    from proofline.host.ir import SemanticInput
    from proofline.serving.ir import FitTarget, LinkFacts, ServingInput
    from proofline.serving.models import LLMConfig


@_positional_setstate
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
    max_concurrency: int | None = None

    def __setstate__(self, state: list[Any]) -> None:
        # Frozen slots are pickled positionally. Older requests end at
        # embed_dtype; the constructor supplies defaults for added fields.
        type(self).__init__(self, *state)


@_positional_setstate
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
    from proofline.presentation.launch import render_launch
    from proofline.serving.deployment import (
        Offer,
        Study,
        parse_device_price_spec,
        prepare_study,
    )
    from proofline.serving.economics import report, sweep_report
    from proofline.serving.ir import serving_input
    from proofline.serving.launch import plan_launch
    from proofline.serving.quantization import LLMQuantSpec

    subject: SemanticInput | serving_ir.Model = serving_input(
        request.target,
        online=request.online,
        entry=request.entry,
        inputs=request.inputs,
        members=request.members,
        bindings=request.bindings,
    )
    policy: Report = effective_settings("fit")
    compare: Sequence[str | GPU | FitTarget | ConstraintIR] = (
        (policy["compare_gpus"] or ())
        if request.compare_gpus is None
        else request.compare_gpus
    )
    study: Study = prepare_study(
        subject,
        prompt_len=request.prompt_len,
        context_len=request.context_len,
        gen_len=request.gen_len,
        ttft_slo_ms=request.ttft_slo_ms,
        tpot_slo_ms=request.tpot_slo_ms,
        prefix_cache_hit_rate=request.prefix_cache_hit_rate,
        max_concurrency=request.max_concurrency,
    )
    primary_quant: LLMQuantSpec = LLMQuantSpec(
        fmt=request.quant,
        kv_dtype=request.kv_dtype,
        lm_head_dtype=request.lm_head_dtype,
        embed_dtype=request.embed_dtype,
    )
    cfg: serving_ir.Model = study.cfg
    with study.machine(
        request.gpu, num_gpus=request.num_gpus, hourly_usd=request.hourly_usd
    ) as machine:
        gpu: GPU = machine.gpu
        count: int = machine.count
        primary: Offer = study.quote(machine, primary_quant)
        formats: list[Offer] = study.quote_sweep(machine, request.sweep)
    offers: list[Offer] = []
    for device in compare:
        explicit_price: float | None = None
        spec_target: str | GPU | FitTarget | ConstraintIR = device
        if isinstance(device, str):
            spec_target, explicit_price = parse_device_price_spec(device)
        elif hasattr(device, "hourly_usd") and isinstance(
            getattr(device, "hourly_usd", None), (int, float)
        ):
            # FitTarget carries its own optional tariff; leave explicit overrides intact.
            explicit_price = getattr(device, "hourly_usd")
        with study.machine(spec_target, hourly_usd=explicit_price) as cmp_machine:
            if (
                explicit_price is None
                and request.hourly_usd is not None
                and isinstance(device, str)
                and cmp_machine.gpu.name == gpu.name
            ):
                offers.append(
                    study.offer(
                        spec_target, primary_quant, hourly_usd=request.hourly_usd
                    )
                )
            else:
                offers.append(study.quote(cmp_machine, primary_quant))
    result: deployment.Recommendation = study.request.fit(
        primary.request,
        [offer.request for offer in formats],
        [offer.request for offer in offers],
    )
    slo: Report = report(study, primary, result.primary)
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
                primary.canonical_format,
                study.scenario.generated,
                launch_spec,
                slo,
                offload,
                reference,
            )
    economics: list[Report] | None = (
        [report(study, offers[row.offer], row.outcome) for row in result.economics]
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
