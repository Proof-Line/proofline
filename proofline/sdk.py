"""Request-scoped Python front end for analysis and source materialization."""

from __future__ import annotations

from collections.abc import Mapping, Sequence
from dataclasses import dataclass, field
from functools import cached_property
from pathlib import Path
from typing import TYPE_CHECKING, Any, cast

from proofline.config import Configuration, current_config, use_config
from proofline.host.workload import WorkloadAxes
from proofline.optimization.problem import (
    Objective,
    ObservationContract,
    OptimizationLimits,
    SearchBudget,
)

if TYPE_CHECKING:
    from torch import nn

    from proofline._native.analysis import Analysis
    from proofline._native.engine import Engine as NativeEngine
    from proofline._native.region import Region
    from proofline.compiler.op_autoopt import OperatorOptSession
    from proofline.engine.bindings import Inputs, ProgramSource
    from proofline.engine.program import CompiledProgram
    from proofline.experiments.autoloop import OptimizationSession
    from proofline.export.api import SourcePlan
    from proofline.export.capture import Captured
    from proofline.fleet.system import SystemIR
    from proofline.graph.bounds import CompiledDAG
    from proofline.graph.ir import ComputeDAG
    from proofline.graph.trace import TraceResult
    from proofline.hardware.constraints import ConstraintIR
    from proofline.hardware.devices import GPU, DeviceSelection
    from proofline.host.analysis import CheckResult, Comparison
    from proofline.host.ir import BoundTarget, SemanticInput
    from proofline.host.serving import ServingPlan
    from proofline.host.study import OptimizationStudy
    from proofline.semantics import RegionExecution
    from proofline.serving.ir import FitTarget, LinkFacts, ServingInput
    from proofline.serving.models import LLMConfig

    SavedModel = SemanticInput | Mapping[str, Any] | Path
    Model = SavedModel | str


def _linkage(options: dict[str, Any], input_spec: str | None = None) -> dict[str, Any]:
    """Separate semantic bindings from the operation's own query parameters."""
    if (
        input_spec is not None or options.get("input_spec") is not None
    ) and options.get("inputs") is not None:
        raise ValueError("Supply either inputs or input_spec for a saved program")
    return {
        key: options.pop(key)
        for key in ("entry", "inputs", "members", "bindings")
        if key in options
    }


def _subject(
    model: SavedModel, options: dict[str, Any], input_spec: str | None = None
) -> SemanticInput:
    """Consume link facts before forwarding the remaining operation keywords."""
    from proofline.host.ir import SemanticInput

    return SemanticInput.coerce(model, **_linkage(options, input_spec))


def _operator_spec(model: SavedModel, options: dict[str, Any]) -> SavedModel:
    """Keep operator descriptors in the tuning frontend's own input language."""
    facts: dict[str, Any] = _linkage(options)
    if not facts:
        return model
    from proofline.host.ir import SemanticInput

    return SemanticInput.coerce(model, **facts)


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
    system: SystemIR | None = field(repr=False, default=None)

    def __init__(
        self,
        target: str
        | GPU
        | DeviceSelection
        | ConstraintIR
        | BoundTarget
        | SystemIR
        | FitTarget
        | Path
        | Mapping[str, Any]
        | None = None,
        dtype: str | None = None,
        config: Configuration | None = None,
    ) -> None:
        from proofline.hardware.constraints import ConstraintIR, host_configuration
        from proofline.hardware.devices import GPU, DeviceSelection
        from proofline.host.ir import BoundTarget
        from proofline.serving.ir import FitTarget

        snapshot: Configuration = current_config() if config is None else config
        if target is None:
            target = snapshot.settings("analysis")["gpu"]
        if isinstance(target, BoundTarget):
            target = FitTarget(target.constraints, target.count, target.hourly_usd)
        with use_config(snapshot):
            system: SystemIR | None = None
            # Keep fleet dependencies out of single-device studies. As with
            # fit, a Path selects a saved image; strings keep selector semantics.
            if not isinstance(
                target, (str, GPU, DeviceSelection, ConstraintIR, FitTarget)
            ):
                from proofline.fleet.system import (
                    SystemIR,
                    load_environment,
                    read_environment,
                )

                if isinstance(target, Path):
                    target = load_environment(target)
                elif isinstance(target, Mapping):
                    target = read_environment(target)
                if isinstance(target, SystemIR):
                    system = target
                    target = system.device
            object.__setattr__(self, "system", system)
            selection: DeviceSelection = (
                target.selection()
                if isinstance(target, FitTarget)
                else DeviceSelection.resolve(target)
            )
            # A program can carry its own configuration layers. Bind a regular
            # selector here, before those layers are read, just like a detached
            # device. Keep its file digest and selector for publication.
            selection = selection.pinned()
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
                f"This query requires one target; use fit, plan or cluster for {self.target!r}"
            )
        return self._selection.gpu

    @cached_property
    def constraints(self) -> ConstraintIR:
        """Physical facts shared by all compiler queries in this study."""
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
        from proofline.host.frontends import capture_input
        from proofline.host.invocation import ModelCall

        with use_config(self.config):
            call: ModelCall = ModelCall.resolve(model, example_inputs, self.dtype)
            bound: Engine = (
                self
                if call.dtype == self.dtype
                else Engine(
                    self.system or self._fit_target, call.dtype, self._fit_config
                )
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
            sample: SemanticInput = capture_input(
                instance,
                call.inputs,
                dtype=call.dtype,
                gpu=bound.device,
                eval_mode=not training,
            )
            return CapturedProgram(bound, training=training, _source=unit, semantic=sample)

    def analyze(
        self,
        model: nn.Module | SavedModel | ComputeDAG | TraceResult,
        example_inputs: object = None,
        *,
        training: bool = False,
        batch_size: int = 1,
        prompt_len: int = 1,
        context_len: int | None = None,
    ) -> dict[str, Any]:
        """Analyze an invocation. B/T/S specialize symbolic, not observed, shapes."""
        from proofline.graph.queries import report_from_dag
        from proofline.graph.semantic import saved_graph

        with use_config(self.config):
            subject: SemanticInput | None = saved_graph(model)
            dtype: str | None = self.dtype
            if subject is None:
                from proofline.host.frontends import capture_input
                from proofline.host.invocation import ModelCall

                live: nn.Module = cast("nn.Module", model)
                call: ModelCall = ModelCall.resolve(
                    live, example_inputs, dtype, purpose="analysis"
                )
                dtype = call.dtype
                subject = capture_input(
                    live,
                    call.inputs,
                    dtype=dtype,
                    gpu=self.device,
                    eval_mode=not training,
                )
            elif example_inputs is not None:
                raise ValueError(
                    "Bind saved program inputs with SemanticInput.bind(inputs=...)"
                )
            report: dict[str, Any] = report_from_dag(
                subject,
                self.device,
                dtype=dtype,
                training=training,
                batch_size=batch_size,
                prompt_len=prompt_len,
                context_len=context_len,
            )
            return _scoped(report, self.device)

    def check(
        self,
        model: Model,
        *,
        dtype: str | None = None,
        quant: str | None = None,
        input_spec: str | None = None,
        batch_size: int | None = None,
        prompt_len: int | None = None,
        context_len: int | None = None,
        gen_len: int | None = None,
        advise: bool = False,
        formal_z3: bool = False,
        backward: bool = False,
        as_decoder: bool = False,
        **options: Any,
    ) -> CheckResult:
        """Analyze a selector or a saved entry, with optional advice and certificate."""
        from proofline.host.analysis import check_model

        with use_config(self._fit_config):
            subject: str | SemanticInput = (
                model
                if isinstance(model, str)
                else _subject(model, options, input_spec)
            )
            return check_model(
                subject,
                self._selection,
                dtype=self.dtype if dtype is None else dtype,
                quant=quant,
                input_spec=input_spec,
                batch_size=batch_size,
                prompt_len=prompt_len,
                context_len=context_len,
                gen_len=gen_len,
                advise=advise,
                formal_z3=formal_z3,
                backward=backward,
                as_decoder=as_decoder,
                **options,
            )

    def advise(
        self, model: Model, *, include_backward: bool = False, **options: Any
    ) -> dict[str, Any]:
        """Rank interventions on the graph used to compute the bounds."""
        result: CheckResult = self.check(
            model, advise=True, backward=include_backward, **options
        )
        if result.advice is None:
            from proofline.graph.trace import report_error

            raise ValueError(
                report_error(result.report) or "Advice requires a complete graph"
            )
        return result.advice

    def diff(
        self,
        a: Model,
        b: Model,
        *,
        target_b: str | GPU | DeviceSelection | ConstraintIR | None = None,
        dtype: str | None = None,
        counterfactual: bool = False,
        max_regression_pct: float | None = None,
        **options: Any,
    ) -> Comparison:
        """Cross two workloads and two devices in independent format scopes.

        Shared linkage keywords bind both images. Use two SemanticInputs to
        compare distinct entries, shapes or member bindings.
        """
        from proofline.host.analysis import diff_models
        from proofline.host.ir import SemanticInput

        with use_config(self._fit_config):
            if not isinstance(a, str) or not isinstance(b, str):
                facts: dict[str, Any] = _linkage(options)
                if not isinstance(a, str):
                    a = SemanticInput.coerce(a, **facts)
                if not isinstance(b, str):
                    b = SemanticInput.coerce(b, **facts)
            return diff_models(
                a,
                b,
                self._selection,
                target_b=target_b,
                dtype=self.dtype if dtype is None else dtype,
                counterfactual=counterfactual,
                max_regression_pct=max_regression_pct,
                **options,
            )

    def plan(
        self,
        model: Model | LLMConfig | nn.Module,
        *,
        mode: str | None = None,
        dtype: str | None = None,
        **options: Any,
    ) -> dict[str, Any]:
        """Plan training, adapters, parallelism, diffusion or fusion."""
        from proofline.host.planning import plan_model
        from proofline.serving.ir import FitTarget

        # A priced fleet is a specific offer. A world-size override on a
        # legacy selector retains the command's original planning policy.
        if isinstance(self._fit_target, FitTarget) and self._selection.count > 1:
            size: int | None = options.get("world_size")
            if size is not None and size != self._selection.count:
                raise ValueError(
                    f"world_size={size} conflicts with fleet of {self._selection.count} devices"
                )
        with use_config(self._fit_config):
            return plan_model(
                model,
                self.system or self._selection,
                mode=mode,
                dtype=self.dtype if dtype is None else dtype,
                **options,
            )

    def cluster(
        self,
        model: Model | LLMConfig | None = None,
        *,
        action: str = "serve",
        **options: Any,
    ) -> dict[str, Any]:
        """Run a fleet query, including the saved fabric and storage when present."""
        from proofline.fleet.cluster_scale import cluster_query

        with use_config(self._fit_config):
            from proofline.host.ir import SemanticInput

            if action != "reconcile" and isinstance(
                model, (Mapping, Path, SemanticInput)
            ):
                model = _subject(model, options)
            return cluster_query(
                action, model, self.system or self._selection, **options
            )

    def compile_program(
        self,
        model: SavedModel | None = None,
        *,
        program: ProgramSource = None,
        dtype: str | None = None,
        kv_dtype: str | None = None,
        lm_head_dtype: str | None = None,
        embed_dtype: str | None = None,
        batch_size: int = 1,
        prompt_len: int = 1,
        gen_len: int = 0,
        context_len: int | None = None,
        num_gpus: int | None = None,
        hourly_usd: float | None = None,
    ) -> CompiledProgram:
        """Link a saved invocation and optional user cost stages for repeated solves."""
        from proofline.engine.program import compile_program

        return compile_program(
            program,
            semantic=model,
            config=self._fit_config,
            device=self._selection,
            num_gpus=num_gpus,
            hourly_usd=hourly_usd,
            dtype=self.dtype if dtype is None else dtype,
            kv_dtype=kv_dtype,
            lm_head_dtype=lm_head_dtype,
            embed_dtype=embed_dtype,
            batch_size=batch_size,
            prompt_len=prompt_len,
            gen_len=gen_len,
            context_len=context_len,
        )

    def solve(
        self,
        model: SavedModel | None = None,
        *,
        program: ProgramSource = None,
        inputs: Inputs | None = None,
        frontier_only: bool = False,
        **options: Any,
    ) -> dict[str, Any]:
        """Run a resource study. Bind tensor inputs on SemanticInput; inputs are numeric axes."""
        return self.compile_program(model, program=program, **options).solve(
            inputs, frontier_only=frontier_only
        )

    def compile(
        self,
        model: SavedModel,
        *,
        dtype: str | None = None,
        mode: str | None = None,
        **options: Any,
    ) -> dict[str, Any]:
        """Plan an image, emit detached kernels, or publish edits against a checkout."""
        from proofline.host.compilation import compile_model

        with use_config(self._fit_config):
            subject: SemanticInput = _subject(model, options)
            return compile_model(
                subject,
                self.constraints,
                dtype=self.dtype if dtype is None else dtype,
                mode=mode,
                **options,
            )

    def optimize(
        self,
        model: SavedModel,
        *,
        dtype: str | None = None,
        **options: Any,
    ) -> dict[str, Any]:
        """Optimize a bound graph and its implementations on the same target."""
        from proofline.compiler.semantic import optimize_ir

        with use_config(self._fit_config):
            subject: SemanticInput = _subject(model, options)
            return optimize_ir(
                subject,
                self.constraints,
                dtype=self.dtype if dtype is None else dtype,
                **options,
            )

    def blueprint(
        self,
        model: SavedModel,
        *,
        dtype: str | None = None,
        include_backward: bool = False,
        eval_mode: bool | None = None,
        **options: Any,
    ) -> dict[str, Any]:
        """Plan fusion, retained values and any requested backward pass."""
        from proofline.compiler.fusion_blueprint import plan_fusion_blueprint

        with use_config(self._fit_config):
            subject: SemanticInput = _subject(model, options)
            return plan_fusion_blueprint(
                subject,
                gpu=self.constraints,
                dtype=self.dtype if dtype is None else dtype,
                include_backward=include_backward,
                eval_mode=not include_backward if eval_mode is None else eval_mode,
                **options,
            )

    def study(
        self,
        model: SavedModel,
        *,
        region: str | int | None = None,
        domain: Sequence[WorkloadAxes] = (WorkloadAxes(),),
        dtype: str | None = None,
        semantics: ObservationContract = ObservationContract(),
        objective: Objective = "latency_us",
        limits: OptimizationLimits = OptimizationLimits(),
        budget: SearchBudget = SearchBudget(),
    ) -> OptimizationStudy:
        """Pin one linked site across a finite set of workload specifications."""
        from proofline.host.ir import SemanticInput
        from proofline.host.study import OptimizationStudy

        with use_config(self.config):
            subject = SemanticInput.coerce(model)
        return OptimizationStudy.bind(
            self,
            subject,
            region=region,
            domain=domain,
            dtype=dtype,
            semantics=semantics,
            objective=objective,
            limits=limits,
            budget=budget,
        )

    def schedule(
        self,
        model: SavedModel | None = None,
        *,
        family: str | None = None,
        region: str | int | None = None,
        dtype: str | None = None,
        **options: Any,
    ) -> dict[str, Any]:
        """Select one invocation and schedule its per-call problem."""
        from proofline.host.kernels import schedule_ir

        with use_config(self._fit_config):
            subject: SemanticInput | None = (
                _subject(model, options) if model is not None else None
            )
            return schedule_ir(
                subject,
                self.constraints,
                family=family,
                region=region,
                dtype=self.dtype if dtype is None else dtype,
                **options,
            )

    def forge(
        self,
        model: SavedModel | None = None,
        *,
        action: str = "scaffold",
        region: str | int | None = None,
        dtype: str | None = None,
        **options: Any,
    ) -> dict[str, Any]:
        """Generate a kernel, lower a graph, study a launch chain, plan micro-kernels, or audit a kernel."""
        from proofline.host.kernels import forge_ir

        with use_config(self._fit_config):
            subject: SemanticInput | None = (
                _subject(model, options) if model is not None else None
            )
            return forge_ir(
                subject,
                self.constraints,
                action,
                region=region,
                dtype=self.dtype if dtype is None else dtype,
                **options,
            )

    def discover(
        self,
        model: SavedModel,
        *,
        action: str = "egraph",
        region: str | int | None = None,
        dtype: str | None = None,
        **options: Any,
    ) -> dict[str, Any]:
        """Search algebraic implementations for a saved computation."""
        from proofline.discovery.semantic import discover_ir

        with use_config(self._fit_config):
            subject: SemanticInput = _subject(model, options)
            return discover_ir(
                subject,
                self.constraints,
                action=action,
                region=region,
                dtype=self.dtype if dtype is None else dtype,
                **options,
            )

    def pareto(
        self,
        model: SavedModel,
        *,
        region: str | int | None = None,
        **options: Any,
    ) -> dict[str, Any]:
        """Search across precision recipes, independently of the study's default dtype."""
        from proofline.discovery.precision_ir import pareto_ir

        with use_config(self._fit_config):
            subject: SemanticInput = _subject(model, options)
            return pareto_ir(subject, self.constraints, region=region, **options)

    def autoopt(
        self,
        model: SavedModel,
        *,
        dtype: str | None = None,
        region: str | int | None = None,
        **options: Any,
    ) -> dict[str, Any]:
        """Build a portfolio and measurement harness for a selected operator."""
        from proofline.compiler.op_autoopt import auto_optimize_operator

        with use_config(self._fit_config):
            return auto_optimize_operator(
                _operator_spec(model, options),
                gpu=self.constraints,
                region=region,
                dtype=self.dtype if dtype is None else dtype,
                **options,
            )

    def operator_session(
        self,
        model: SavedModel,
        state_path: str | Path,
        *,
        dtype: str | None = None,
        region: str | int | None = None,
        **options: Any,
    ) -> OperatorOptSession:
        """Create a persistent AutoOpt session with a pinned kernel and machine."""
        from proofline.compiler.op_autoopt import OperatorOptSession

        with use_config(self._fit_config):
            return OperatorOptSession.create(
                state_path,
                spec=_operator_spec(model, options),
                gpu=self.constraints,
                region=region,
                dtype=self.dtype if dtype is None else dtype,
                **options,
            )

    def autoloop(
        self,
        model: SavedModel,
        state_path: str | Path,
        *,
        dtype: str | None = None,
        **options: Any,
    ) -> OptimizationSession:
        """Start a persistent model optimization study from this pair."""
        from proofline.experiments.autoloop import OptimizationSession

        with use_config(self._fit_config):
            subject: SemanticInput = _subject(model, options)
            return OptimizationSession.create(
                state_path,
                baseline_model=subject,
                gpu=self.constraints,
                dtype=self.dtype if dtype is None else dtype,
                **options,
            )

    def rank(
        self,
        model: SavedModel,
        candidates: Sequence[SavedModel],
        *,
        dtype: str | None = None,
        **options: Any,
    ) -> dict[str, Any]:
        """Prune and rank independently bound alternatives against one baseline."""
        from proofline.experiments.autoloop import prune_and_rank_candidates

        with use_config(self._fit_config):
            subject: SemanticInput = _subject(model, options)
            return prune_and_rank_candidates(
                subject,
                candidates,
                gpu=self.constraints,
                dtype=self.dtype if dtype is None else dtype,
                **options,
            )

    def diagnose(
        self,
        model: SavedModel,
        *,
        dtype: str | None = None,
        **options: Any,
    ) -> dict[str, Any]:
        """Rank AutoLoop interventions with optional observations and history."""
        from proofline.experiments.autoloop import diagnose_optimization_gap

        with use_config(self._fit_config):
            subject: SemanticInput = _subject(model, options)
            return diagnose_optimization_gap(
                model=subject,
                gpu=self.constraints,
                dtype=self.dtype if dtype is None else dtype,
                **options,
            )

    def gap(
        self,
        model: SavedModel,
        *,
        dtype: str | None = None,
        **options: Any,
    ) -> dict[str, Any]:
        """Reconcile a prediction with an existing benchmark or trace."""
        from proofline.evidence.semantic import analyze_gap

        with use_config(self._fit_config):
            subject: SemanticInput = _subject(model, options)
            precision: str | None = self.dtype if dtype is None else dtype
            options["dtype"] = (
                self._fit_config.effective_settings("gap")["dtype"]
                if precision is None
                else precision
            )
            return analyze_gap(subject, self.constraints, **options)

    def bench(
        self,
        baseline: SavedModel,
        candidate: SavedModel,
        *,
        dtype: str | None = None,
        **options: Any,
    ) -> dict[str, Any]:
        """Time paired live executions with the same generated input."""
        from proofline.experiments.semantic import benchmark_ir
        from proofline.host.ir import SemanticInput

        with use_config(self._fit_config):
            facts: dict[str, Any] = _linkage(options)
            return benchmark_ir(
                SemanticInput.coerce(baseline, **facts),
                SemanticInput.coerce(candidate, **facts),
                target=self.constraints,
                dtype=self.dtype if dtype is None else dtype,
                **options,
            )

    def locate_error(
        self,
        baseline: SavedModel,
        candidate: SavedModel,
        *,
        dtype: str | None = None,
        **options: Any,
    ) -> dict[str, Any]:
        """Locate the first numerical discrepancy between two live implementations."""
        from proofline.experiments.semantic import locate_error_ir
        from proofline.host.ir import SemanticInput

        with use_config(self._fit_config):
            facts: dict[str, Any] = _linkage(options)
            return locate_error_ir(
                SemanticInput.coerce(baseline, **facts),
                SemanticInput.coerce(candidate, **facts),
                target=self.constraints,
                dtype=self.dtype if dtype is None else dtype,
                **options,
            )

    def verify_ptx(
        self,
        model: SavedModel,
        ptx_source: str | Path,
        *,
        dtype: str | None = None,
        region: str | int | None = None,
        **options: Any,
    ) -> dict[str, Any]:
        """Inspect PTX in the physical and arithmetic scope of one operation."""
        from proofline.evidence.ptx_verify import verify_ptx_kernel

        with use_config(self._fit_config):
            subject: SemanticInput = _subject(model, options)
            return verify_ptx_kernel(
                ptx_source,
                ir=subject,
                constraints=self.constraints,
                dtype=self.dtype if dtype is None else dtype,
                region=region,
                **options,
            )

    def verify_triton(
        self,
        model: SavedModel,
        kernel_obj: Any,
        *,
        dtype: str | None = None,
        region: str | int | None = None,
        **options: Any,
    ) -> dict[str, Any]:
        """Verify a Triton implementation using the selected site and machine."""
        from proofline.evidence.ptx_verify import verify_triton_kernel

        with use_config(self._fit_config):
            subject: SemanticInput = _subject(model, options)
            return verify_triton_kernel(
                kernel_obj,
                ir=subject,
                constraints=self.constraints,
                dtype=self.dtype if dtype is None else dtype,
                region=region,
                **options,
            )

    def lint_triton(
        self,
        model: SavedModel,
        kernel_obj: Any,
        *,
        dtype: str | None = None,
        region: str | int | None = None,
        **options: Any,
    ) -> dict[str, Any]:
        """Inspect a Triton kernel against the selected semantic site and device."""
        from proofline.evidence.triton_lint import lint_triton_kernel

        with use_config(self._fit_config):
            subject: SemanticInput = _subject(model, options)
            return lint_triton_kernel(
                kernel_obj,
                ir=subject,
                constraints=self.constraints,
                dtype=self.dtype if dtype is None else dtype,
                region=region,
                **options,
            )

    def fit(
        self,
        model: ServingInput | SemanticInput,
        *,
        quant: str | None = None,
        prompt_len: int | None = None,
        context_len: int | None = None,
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
        max_concurrency: int | None = None,
    ) -> ServingPlan:
        """Fit a semantic image, prepared model, LLMConfig or selector on this target.

        Pass a Path for a saved Semantic IR, a string for a model selector.
        A detached ConstraintIR carries physical facts only: supply hourly_usd
        for prices and num_gpus for replication or tensor parallel search.
        With context_len=S, prompt_len=T denotes new tokens; the decoder
        starts with exactly S-T cached tokens, instead of an expected hit rate.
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
                    context_len=context_len,
                    prefix_cache_hit_rate=prefix_cache_hit_rate,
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
                    max_concurrency=max_concurrency,
                )
            )


@dataclass(frozen=True, eq=False, init=False)
class CapturedProgram:
    """Keep the live model with its host and use native snapshots for replay."""

    __match_args__ = ("engine", "trace", "training", "_source")

    engine: Engine
    semantic: SemanticInput = field(repr=False)
    training: bool
    _source: Captured | None = field(repr=False)

    def __init__(
        self,
        engine: Engine,
        trace: TraceResult | None = None,
        training: bool = False,
        _source: Captured | None = None,
        *,
        semantic: SemanticInput | None = None,
    ) -> None:
        from proofline.host.frontends import trace_input

        # dataclasses.replace supplies the existing semantic field, including
        # when a legacy caller explicitly replaces the editable trace.
        if trace is not None:
            semantic = trace_input(trace)
        if semantic is None or semantic._observation is None:
            raise ValueError("A captured program requires an observed path")
        object.__setattr__(self, "engine", engine)
        object.__setattr__(self, "semantic", semantic)
        object.__setattr__(self, "training", training)
        object.__setattr__(self, "_source", _source)

    @property
    def has_source(self) -> bool:
        """Whether the capture includes a lexical snapshot for source editing."""
        return self._source is not None

    @cached_property
    def trace(self) -> TraceResult:
        """Editable legacy view. Materialize it only for callers requesting it."""
        from copy import deepcopy

        from proofline.graph.trace import trace_result

        observed: ComputeDAG | None = self.semantic._observation
        assert observed is not None
        return trace_result(deepcopy(observed))

    @cached_property
    def _projected(self) -> ComputeDAG:
        from proofline.graph.semantic import read_dag
        from proofline.graph.trace import require_complete_dag

        observed: ComputeDAG | None = self.semantic._observation
        assert observed is not None
        require_complete_dag(observed)
        with use_config(self.engine.config):
            return read_dag(
                self.semantic,
                self.engine.dtype or observed.dtype,
                training=self.training,
            )

    @cached_property
    def region(self) -> Region:
        from proofline.semantics import capture_dag

        region: Region = capture_dag(self._projected)
        return region

    def execution(
        self, *, waves: Sequence[Sequence[int]] | None = None
    ) -> RegionExecution:
        """Inspect parallelism and lifetimes on the captured path."""
        from proofline.semantics import plan_execution

        return plan_execution(self.region, waves)

    @cached_property
    def bounds(self) -> CompiledDAG:
        from proofline.graph.bounds import compile_dag

        with use_config(self.engine.config):
            return compile_dag(self._projected)

    def estimate(self) -> Analysis:
        """Typed DAG estimate in SI units, using the original target profile."""
        from proofline.graph.phase import Phase

        phase: Phase = Phase.TRAIN_STORE if self.training else Phase.FORWARD
        estimate: Analysis = self.bounds.estimate_for(self.engine.native, phase)
        return estimate

    def analyze(self) -> dict[str, Any]:
        """Replay the stage summary, including partial-path diagnostics."""
        return self.engine.analyze(self.semantic, training=self.training)

    def sweep(self, targets: Sequence[str | ConstraintIR]) -> list[dict[str, Any]]:
        """Replay a trace on physical targets, preserving order and duplicates."""
        from proofline.graph.queries import reports_from_dag

        # Match a pinned selector before resolving files: the caller may have
        # replaced the original profile between capture and this sweep.
        dtype: str | None = self.engine.dtype
        caller: Configuration = self.engine._fit_config
        with use_config(caller):
            devices: list[GPU] = [
                self.engine.device
                if name == self.engine.target and self.engine._selection.profile_sha256
                else Engine(name, dtype, caller).device
                for name in targets
            ]
            reports: list[dict[str, Any]] = reports_from_dag(
                self.semantic, devices, dtype=dtype, training=self.training
            )
            return [
                _scoped(report, device)
                for device, report in zip(devices, reports, strict=True)
            ]

    def optimize(
        self,
        *,
        target: str | ConstraintIR | None = None,
        source_ir: SavedModel | None = None,
        backend: str | None = None,
        semantics: str | None = None,
        specialize: str | None = None,
        dynamic: bool | None = None,
        profile: Mapping[str, Any] | None = None,
        objective: str | None = None,
        chain_objective: str | None = None,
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

        with (
            use_config(self.engine._fit_config),
            use_config(
                self.engine.config if target is None else host_configuration(target)
            ),
        ):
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
                chain_objective=chain_objective,
                memory_budget_mb=memory_budget_mb,
                rewrite_policy=rewrite_policy,
                atol=atol,
                rtol=rtol,
            )
            return SourcePlan.prepare(self._source, options, source_ir=source_ir)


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
