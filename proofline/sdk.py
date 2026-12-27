"""Request-scoped Python front end for analysis and source materialization."""

from __future__ import annotations

from collections.abc import Mapping, Sequence
from dataclasses import dataclass, field
from functools import cached_property
from typing import TYPE_CHECKING, Any

from proofline.config import Configuration, current_config, use_config

if TYPE_CHECKING:
    from torch import nn

    from proofline._native.analysis import Analysis
    from proofline._native.engine import Engine as NativeEngine
    from proofline._native.region import Region
    from proofline.export.api import SourcePlan
    from proofline.export.capture import Captured
    from proofline.graph.bounds import CompiledDAG
    from proofline.graph.trace import TraceResult
    from proofline.hardware.constraints import ConstraintIR
    from proofline.hardware.devices import GPU, DeviceSelection
    from proofline.host.serving import ServingPlan
    from proofline.serving.ir import FitTarget, LinkFacts, ServingInput


def _scoped(report: dict[str, Any], device: GPU) -> dict[str, Any]:
    """The same display name can refer to two different calibrated devices."""
    constraints: ConstraintIR = device.constraint_ir()
    report["device"] = device.name
    report["target_revision"] = constraints.profile.revision()
    report["constraint_revision"] = constraints.revision()
    return report


@dataclass(frozen=True, init=False)
class Engine:
    """Pin one configuration and physical target for every operation in a study."""

    target: str
    dtype: str | None
    config: Configuration = field(repr=False)
    _selection: DeviceSelection = field(repr=False)
    _fit_config: Configuration = field(repr=False)
    _fit_target: DeviceSelection | ConstraintIR | FitTarget = field(repr=False)

    def __init__(
        self,
        target: str | GPU | DeviceSelection | ConstraintIR | FitTarget | None = None,
        dtype: str | None = None,
        config: Configuration | None = None,
    ) -> None:
        from proofline.hardware.constraints import ConstraintIR, host_configuration
        from proofline.hardware.devices import DeviceSelection
        from proofline.serving.ir import FitTarget

        snapshot: Configuration = current_config() if config is None else config
        if target is None:
            target = snapshot.settings("analysis")["gpu"]
        with use_config(snapshot):
            selection: DeviceSelection
            if isinstance(target, FitTarget):
                single: DeviceSelection = DeviceSelection.resolve(target.constraints)
                selection = DeviceSelection(
                    single.gpu, target.devices, f"{target.devices}x{single.selector}"
                )
            else:
                selection = DeviceSelection.resolve(target)
            # A detached primary owns its formats, not the other fleets in
            # a fit comparison. Resolve each offer in the caller's snapshot.
            object.__setattr__(self, "_fit_config", snapshot)
            object.__setattr__(
                self,
                "_fit_target",
                target if isinstance(target, (ConstraintIR, FitTarget)) else selection,
            )
            snapshot = host_configuration(selection)
        object.__setattr__(self, "target", selection.selector)
        object.__setattr__(self, "config", snapshot)
        object.__setattr__(self, "dtype", dtype)
        object.__setattr__(self, "_selection", selection)

    @property
    def device(self) -> GPU:
        if self._selection.count != 1:
            raise ValueError(
                f"Program capture requires one target; use fit for {self.target!r}"
            )
        return self._selection.gpu

    @cached_property
    def constraints(self) -> ConstraintIR:
        """Physical facts shared by all compiler queries in this study."""
        with use_config(self.config):
            return self.device.constraint_ir()

    @cached_property
    def native(self) -> NativeEngine:
        from proofline._native.engine import Engine as NativeEngine

        return NativeEngine(self.constraints)

    def capture(
        self,
        model: nn.Module | str,
        example_inputs: object = None,
        *,
        training: bool = False,
    ) -> CapturedProgram:
        """Capture a model once. Only the sampled path is costed.

        A lexical snapshot retains other branches for code generation when
        available. Interactive and generated modules can still be analyzed.
        """
        from proofline.export.capture import SourceUnavailable
        from proofline.export.capture import capture as capture_source
        from proofline.graph.autodiff_bounds import trace_torch_module
        from proofline.host.invocation import ModelCall

        with use_config(self.config):
            call: ModelCall = ModelCall.resolve(model, example_inputs, self.dtype)
            bound: Engine = (
                self
                if call.dtype == self.dtype
                else Engine(self._selection, call.dtype, self.config)
            )
            unit: Captured | None
            instance: nn.Module
            try:
                unit = capture_source(call)
                instance = unit.model
            except SourceUnavailable:
                if isinstance(model, str):
                    raise
                unit = None
                instance = model
            trace: TraceResult = trace_torch_module(
                instance,
                call.inputs,
                call.dtype,
                bound.device,
                eval_mode=not training,
            )
            return CapturedProgram(bound, trace, training, unit)

    def analyze(
        self, model: nn.Module, example_inputs: object, *, training: bool = False
    ) -> dict[str, Any]:
        """Run the stage analysis on a live model, including source-free modules."""
        from proofline.graph.meter import analyze
        from proofline.host.invocation import ModelCall

        with use_config(self.config):
            call: ModelCall = ModelCall.resolve(
                model, example_inputs, self.dtype, purpose="analysis"
            )
            report: dict[str, Any] = analyze(
                model,
                call.inputs,
                self.device,
                dtype=call.dtype,
                eval_mode=not training,
            )
            return _scoped(report, self.device)

    def fit(
        self,
        model: ServingInput,
        *,
        quant: str | None = None,
        prompt_len: int | None = None,
        gen_len: int | None = None,
        compare: Sequence[str | GPU | ConstraintIR | FitTarget] | None = None,
        num_gpus: int | None = None,
        hourly_usd: float | None = None,
        ttft_slo_ms: float | None = None,
        tpot_slo_ms: float | None = None,
        prefix_cache_hit_rate: float | None = None,
        sweep: str | None = None,
        kv_dtype: str | None = None,
        lm_head_dtype: str | None = None,
        embed_dtype: str | None = None,
        host_ram_gb: float | None = None,
        host_bw_gbs: float | None = None,
        entry: str = "",
        inputs: LinkFacts | None = None,
        members: LinkFacts | None = None,
        bindings: LinkFacts | None = None,
        model_ref: str | None = None,
        online: bool = False,
    ) -> ServingPlan:
        """Fit a semantic image, prepared model, LLMConfig or selector on this target.

        Pass a Path for a saved Semantic IR, a string for a model selector.
        A detached ConstraintIR carries physical facts only: supply hourly_usd
        for prices and num_gpus for replication or tensor parallel search.
        """
        from proofline.config.domains import validate_option
        from proofline.host.serving import FitRequest, fit

        for field_name, value in (
            ("prompt_len", prompt_len),
            ("gen_len", gen_len),
            ("prefix_hit", prefix_cache_hit_rate),
            ("ttft_slo_ms", ttft_slo_ms),
            ("tpot_slo_ms", tpot_slo_ms),
            ("host_ram_gb", host_ram_gb),
            ("host_bw_gbs", host_bw_gbs),
        ):
            validate_option("fit", field_name, value)
        with use_config(self._fit_config):
            policy: dict[str, Any] = self._fit_config.effective_settings("fit")
            return fit(
                FitRequest(
                    target=model,
                    gpu=self._fit_target,
                    prompt_len=policy["prompt_len"]
                    if prompt_len is None
                    else prompt_len,
                    gen_len=policy["gen_len"] if gen_len is None else gen_len,
                    quant=policy["quant"] if quant is None else quant,
                    ttft_slo_ms=policy["ttft_slo_ms"]
                    if ttft_slo_ms is None
                    else ttft_slo_ms,
                    tpot_slo_ms=policy["tpot_slo_ms"]
                    if tpot_slo_ms is None
                    else tpot_slo_ms,
                    prefix_cache_hit_rate=policy["prefix_hit"]
                    if prefix_cache_hit_rate is None
                    else prefix_cache_hit_rate,
                    compare_gpus=compare,
                    sweep=policy["sweep"] if sweep is None else sweep,
                    num_gpus=num_gpus,
                    hourly_usd=hourly_usd,
                    kv_dtype=kv_dtype,
                    lm_head_dtype=lm_head_dtype,
                    embed_dtype=embed_dtype,
                    host_ram_gb=host_ram_gb,
                    host_bw_gbs=host_bw_gbs,
                    entry=entry,
                    inputs=inputs,
                    members=members,
                    bindings=bindings,
                    model_ref=model_ref,
                    online=online,
                )
            )


@dataclass(frozen=True, eq=False)
class CapturedProgram:
    """Keep the live model with its host and use native snapshots for replay."""

    engine: Engine
    trace: TraceResult = field(repr=False)
    training: bool
    _source: Captured | None = field(repr=False)

    @property
    def has_source(self) -> bool:
        """Whether the capture includes a lexical snapshot for source editing."""
        return self._source is not None

    @cached_property
    def region(self) -> Region:
        from proofline.semantics import capture_dag

        region: Region = capture_dag(self.trace)
        return region

    @cached_property
    def bounds(self) -> CompiledDAG:
        from proofline.graph.bounds import compile_dag
        from proofline.graph.trace import IncompleteTraceError, PartialTrace

        if isinstance(self.trace, PartialTrace):
            raise IncompleteTraceError(self.trace.error)
        with use_config(self.engine.config):
            return compile_dag(self.trace)

    def estimate(self) -> Analysis:
        """Typed DAG estimate in SI units, using the original target profile."""
        from proofline.graph.phase import Phase

        phase: Phase = Phase.TRAIN_STORE if self.training else Phase.FORWARD
        estimate: Analysis = self.bounds.estimate_for(self.engine.native, phase)
        return estimate

    def analyze(self) -> dict[str, Any]:
        """Replay the stage summary, including partial-path diagnostics."""
        from proofline.graph.meter import report_from_dag

        with use_config(self.engine.config):
            report: dict[str, Any] = report_from_dag(
                self.trace, self.engine.device, dtype=self.engine.dtype
            )
            return _scoped(report, self.engine.device)

    def sweep(self, targets: Sequence[str | ConstraintIR]) -> list[dict[str, Any]]:
        """Replay a trace on physical targets, preserving order and duplicates."""
        from proofline.graph.meter import reports_from_dag
        from proofline.hardware.formats import NumericFormat, format_spec

        # A native batch shares its trace's storage scales. A detached target
        # may bind the same dtype spelling to another layout, even under the
        # same device label. Reproject each layout once, retaining the trace.
        dtype: str | None = self.engine.dtype
        with use_config(self.engine.config):
            original: NumericFormat | None = format_spec(dtype)
        # A preset uses the capture's complete catalogs, even if a detached
        # image with a matching layout happens to be the first target.
        groups: dict[
            NumericFormat | None, tuple[Configuration, list[tuple[int, GPU]]]
        ] = {original: (self.engine.config, [])}
        for index, name in enumerate(targets):
            engine: Engine = (
                self.engine
                if name == self.engine.target
                else Engine(name, dtype, self.engine.config)
            )
            layout: NumericFormat | None = original
            if engine.config is not self.engine.config:
                with use_config(engine.config):
                    layout = format_spec(dtype)
            groups.setdefault(layout, (engine.config, []))[1].append(
                (index, engine.device)
            )
        ordered: list[dict[str, Any]] = [{}] * len(targets)
        for config, batch in groups.values():
            if not batch:
                continue
            with use_config(config):
                reports: list[dict[str, Any]] = reports_from_dag(
                    self.trace, [device for _, device in batch], dtype=dtype
                )
                for (index, device), report in zip(batch, reports, strict=True):
                    ordered[index] = _scoped(report, device)
        return ordered

    def optimize(
        self,
        *,
        target: str | ConstraintIR | None = None,
        backend: str | None = None,
        semantics: str | None = None,
        specialize: str | None = None,
        dynamic: bool | None = None,
        profile: Mapping[str, Any] | None = None,
        objective: str | None = None,
        memory_budget_mb: float | None = None,
        rewrite_policy: str | None = None,
        atol: float | None = None,
        rtol: float | None = None,
    ) -> SourcePlan:
        """Plan edits against source, not a reconstruction of the traced branch."""
        from proofline.export.api import SourcePlan
        from proofline.export.capture import SourceUnavailable
        from proofline.export.compilation import Options

        if self._source is None:
            raise SourceUnavailable(
                "Editable Python source required for source optimization; "
                "capture a file.py:factory selector or use plan_fx_rewrites for an FX graph"
            )
        from proofline.hardware.constraints import host_configuration

        with use_config(self.engine.config), use_config(host_configuration(target)):
            options: Options = Options.resolve(
                gpu=self.engine._selection if target is None else target,
                dtype=self.engine.dtype,
                mode="training" if self.training else "inference",
                backend=backend,
                semantics=semantics,
                specialize=specialize,
                dynamic=dynamic,
                profile=profile,
                objective=objective,
                memory_budget_mb=memory_budget_mb,
                rewrite_policy=rewrite_policy,
                atol=atol,
                rtol=rtol,
            )
            return SourcePlan.prepare(self._source, options)


def capture(
    model: nn.Module | str,
    example_inputs: object = None,
    *,
    target: str | ConstraintIR | None = None,
    dtype: str | None = None,
    training: bool = False,
) -> CapturedProgram:
    """Capture a model under the active configuration for analysis and optimization."""
    return Engine(target, dtype).capture(model, example_inputs, training=training)
