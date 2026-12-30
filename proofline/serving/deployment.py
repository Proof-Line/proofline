"""Translate model, catalog and hardware facts to a native deployment study.

Names, display units and launch flags are host concerns. A study receives no
framework objects or settings callbacks when comparing an offer population.
"""

from __future__ import annotations

from collections.abc import Callable, Iterator, Mapping
from contextlib import contextmanager
from dataclasses import dataclass, field
from functools import lru_cache
from typing import Any

from proofline._native import deployment, serving_ir
from proofline._utils import strict_float, strict_int
from proofline.config import Configuration, current_config, settings, use_config
from proofline.hardware.constraints import ConstraintIR
from proofline.hardware.devices import GPU, DeviceSelection
from proofline.host.ir import BoundTarget, SemanticInput, physical, workload_revision
from proofline.serving.generation import (
    ServingPolicy,
    _routing,
    _Target,
    live_prompt,
    lower_target,
    serving_policy,
)
from proofline.serving.ir import FitTarget, ModelInput, prepared_model, serving_input
from proofline.serving.quantization import (
    LLMQuantSpec,
    _coerce_quant_spec,
    quantization_formats,
)


def parse_device_price_spec(spec: str) -> tuple[str, float | None]:
    """Parse optional `[Nx]DEVICE=USD` suffix while preserving existing paths containing '='."""
    from pathlib import Path

    raw: str = spec.strip()
    if "=" not in raw or Path(raw).is_file():
        return raw, None
    base, raw_price = raw.rsplit("=", 1)
    if not base.strip():
        raise ValueError(f"invalid device price spec {spec!r}")
    try:
        parsed: float = float(raw_price.strip())
    except ValueError as exc:
        raise ValueError(f"invalid device price in {spec!r}: {raw_price!r}") from exc
    return base.strip(), strict_float(parsed, f"{spec} price", min_val=0)


@dataclass(frozen=True, slots=True)
class Offer:
    """The native offer plus the host data needed to render its identity."""

    device: str
    label: str
    fmt: str
    kv_dtype: str
    group_size: int
    request: deployment.Offer
    constraint_revision: str = ""
    canonical_format: str = ""


@dataclass(frozen=True, slots=True)
class Study:
    model: str
    scenario: deployment.Scenario
    request: deployment.Study | deployment.TensorStudy
    reserve_gib: float
    snapshot: Configuration = field(repr=False)
    cfg: serving_ir.Model = field(repr=False)
    identity: tuple[tuple[str, str], ...] = ()
    explicit_context: bool = False

    @contextmanager
    def machine(
        self,
        gpu: GPU | DeviceSelection | str | FitTarget | ConstraintIR | None,
        *,
        num_gpus: int | None = None,
        hourly_usd: float | None = None,
    ) -> Iterator[BoundTarget]:
        """Price one arm inside the caller's original catalog, including its sweep."""
        with use_config(self.snapshot):
            if gpu is None:
                gpu = settings("fit")["gpu"]
            if isinstance(gpu, FitTarget):
                gpu = gpu.selection()
            with physical(gpu, num_gpus=num_gpus, hourly_usd=hourly_usd) as machine:
                yield machine

    def offer(
        self,
        gpu: GPU | str | FitTarget | ConstraintIR | None,
        quant: LLMQuantSpec | str | None,
        *,
        num_gpus: int = 1,
        hourly_usd: float | None = None,
    ) -> Offer:
        # Support optional `[Nx]DEVICE=USD` syntax in compare_gpus specs.
        spec_target: GPU | str | FitTarget | ConstraintIR | None = gpu
        price_override: float | None = hourly_usd
        if isinstance(spec_target, str):
            spec_target, parsed_price = parse_device_price_spec(spec_target)
            if price_override is None and parsed_price is not None:
                price_override = parsed_price
        # Historically an implicit one leaves a fleet selector intact.
        count: int | None = int(num_gpus) if int(num_gpus) > 1 else None
        with self.machine(
            spec_target, num_gpus=count, hourly_usd=price_override
        ) as machine:
            return self.quote(machine, quant)

    def quote(self, machine: BoundTarget, quant: LLMQuantSpec | str | None) -> Offer:
        spec: LLMQuantSpec = _coerce_quant_spec(
            settings("fit")["quant"] if quant is None else quant
        )
        quote: _Target = lower_target(
            machine.gpu,
            spec,
            self.cfg,
            num_gpus=machine.count,
            hourly_usd=machine.hourly_usd,
            reserve_gib=self.reserve_gib,
        )
        tensor: bool = isinstance(self.request, deployment.TensorStudy)
        return Offer(
            machine.gpu.name,
            quote.label.partition("/")[0] if tensor else quote.label,
            spec.fmt,
            "" if tensor else quote.kv_dtype,
            spec.group_size,
            quote.offer,
            machine.revision,
            quote.fmt,
        )

    def quote_sweep(self, machine: BoundTarget, sweep: str | None) -> list[Offer]:
        try:
            specs: tuple[LLMQuantSpec, ...] = quantization_formats(sweep)
        except KeyError as exc:
            raise ValueError(
                f"unknown catalogs.quantization_sweeps entry {exc}"
            ) from exc
        return [self.quote(machine, spec) for spec in specs]

    def precisions(
        self,
        gpu: GPU,
        count: int,
        sweep: str | None,
        *,
        hourly_usd: float | None = None,
    ) -> list[Offer]:
        with self.machine(gpu, num_gpus=count, hourly_usd=hourly_usd) as machine:
            return self.quote_sweep(machine, sweep)


def prepare_study(
    cfg: ModelInput,
    *,
    prompt_len: int | None,
    gen_len: int | None,
    ttft_slo_ms: float | None,
    tpot_slo_ms: float | None,
    prefix_cache_hit_rate: float | None,
    context_len: int | None = None,
    kv_pool_util: float | None = None,
    chunked_prefill: bool | None = None,
    allow_pd_disagg: bool | None = None,
    vram_reserve_gib: float | None = None,
    max_concurrency: int | None = None,
) -> Study:
    subject: SemanticInput | serving_ir.Model = serving_input(cfg)
    model: serving_ir.Model = prepared_model(subject)
    linkage: tuple[str, str] | None = (
        (subject.revision, subject.binding_revision)
        if isinstance(subject, SemanticInput)
        else None
    )
    # Reuse a prepared decoder across rate cards. A tensor study may own
    # a large graph and stays local to the query that requested it.
    compile_study: Callable[..., Study] = (
        _compile_study
        if model.kind == "tensor"
        else current_config().memoize(_decoder_studies)
    )
    return compile_study(
        model,
        linkage,
        prompt_len,
        gen_len,
        ttft_slo_ms,
        tpot_slo_ms,
        prefix_cache_hit_rate,
        context_len,
        kv_pool_util,
        chunked_prefill,
        allow_pd_disagg,
        vram_reserve_gib,
        max_concurrency,
    )


def _decoder_studies() -> Callable[..., Study]:
    return lru_cache(maxsize=128, typed=True)(_compile_study)


def _compile_study(
    model: serving_ir.Model,
    linkage: tuple[str, str] | None,
    prompt_len: int | None,
    gen_len: int | None,
    ttft_slo_ms: float | None,
    tpot_slo_ms: float | None,
    prefix_cache_hit_rate: float | None,
    context_len: int | None,
    kv_pool_util: float | None,
    chunked_prefill: bool | None,
    allow_pd_disagg: bool | None,
    vram_reserve_gib: float | None,
    max_concurrency: int | None = None,
) -> Study:
    fit: Mapping[str, Any] = settings("fit")
    policy: ServingPolicy = serving_policy()
    prompt: int = max(1, int(fit["prompt_len"] if prompt_len is None else prompt_len))
    new_tokens: int | None = None
    hit: float = float(
        fit["prefix_hit"] if prefix_cache_hit_rate is None else prefix_cache_hit_rate
    )
    if context_len is not None:
        if prefix_cache_hit_rate is not None:
            raise ValueError("Supply either context_len or prefix_cache_hit_rate")
        new_tokens = prompt
        if model.kind == "tensor":
            # Independent query and key lengths may occur in either order.
            # Tensor programs have no implicit KV storage.
            prompt = strict_int(context_len, "context_len", min_val=1)
            hit = 0.0
        else:
            prompt, _, hit = live_prompt(prompt, context_len, 0.0, policy)
    scenario: deployment.Scenario = deployment.Scenario(
        prompt=prompt,
        generated=max(0, int(fit["gen_len"] if gen_len is None else gen_len)),
        prefix_hit=hit,
        ttft_ms=float(fit["ttft_slo_ms"] if ttft_slo_ms is None else ttft_slo_ms),
        tpot_ms=float(fit["tpot_slo_ms"] if tpot_slo_ms is None else tpot_slo_ms),
        routing=_routing(settings("serving")["moe_mode"]),
    )
    limits: deployment.Policy = deployment.Policy(
        tp_degrees=policy.tp_degrees,
        batch_growth=policy.batch_growth,
        frontier_steps=policy.frontier_steps,
        prefix_hit_cap=policy.prefix_hit_cap,
        kv_pool_util=policy.kv_pool_util
        if kv_pool_util is None
        else float(kv_pool_util),
        min_link_gbs=policy.min_link_gbs,
        fallback_link_gbs=policy.fallback_link_gbs,
        fast_link_gbs=policy.fast_link_gbs,
        fast_collective_us=policy.fast_collective_us,
        slow_collective_us=policy.slow_collective_us,
        pd_min_speedup=policy.pd_min_speedup,
        chunked_prefill=policy.chunked_prefill
        if chunked_prefill is None
        else chunked_prefill,
        allow_pd_disagg=policy.allow_pd_disagg
        if allow_pd_disagg is None
        else allow_pd_disagg,
        max_concurrency=0
        if max_concurrency is None
        else strict_int(max_concurrency, "max_concurrency", min_val=1),
    )
    request: deployment.Study | deployment.TensorStudy = model.study(
        policy.coefficients(gated=model.gated), scenario, limits, new_tokens
    )
    reserve: float = (
        policy.vram_reserve_gib if vram_reserve_gib is None else float(vram_reserve_gib)
    )
    # All placements price one reference workload. A fixed tensor program
    # can require a larger probe than the decoder's single request.
    identity: tuple[tuple[str, str], ...] = ()
    if linkage is not None:
        options: dict[str, Any] = {}
        if not isinstance(request, deployment.TensorStudy) or scenario.generated:
            options["gen_len"] = scenario.generated
        revision: str = workload_revision(
            *linkage,
            batch_size=request.probe_batch
            if isinstance(request, deployment.TensorStudy)
            else 1,
            prompt_len=request.new_tokens,
            context_len=scenario.prompt,
            **options,
        )
        identity = (
            ("semantic_revision", linkage[0]),
            ("binding_revision", linkage[1]),
            ("workload_revision", revision),
        )
    return Study(
        model.name,
        scenario,
        request,
        reserve,
        current_config(),
        model,
        identity,
        context_len is not None,
    )
