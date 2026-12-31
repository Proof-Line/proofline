"""Materialize paired semantic workloads and keep live and modeled evidence separate."""

from __future__ import annotations

from collections.abc import Callable, Mapping
from contextlib import nullcontext
from dataclasses import dataclass, replace
from pathlib import Path
from typing import TYPE_CHECKING, Any

from proofline.config import effective_settings
from proofline.hardware.formats import TRACE_TYPES, NumericFormat, format_spec
from proofline.host.ir import physical
from proofline.host.workload import WorkloadAxes

if TYPE_CHECKING:
    import torch

    from proofline.compiler.semantic_codegen import Execution
    from proofline.hardware.constraints import ConstraintIR
    from proofline.hardware.devices import GPU, DeviceSelection
    from proofline.host.ir import BoundTarget, SemanticInput


@dataclass(frozen=True)
class RuntimeCall:
    """An executable capability and its optional static definition.

    Keep the caller's full input graph (aliases, kwargs and lazy views) intact;
    only the measurement protocol can freeze it for a particular runtime.
    """

    model: Callable[..., Any]
    inputs: Any
    label: str
    input_spec: str
    evidence: dict[str, Any]
    subject: SemanticInput | None = None

    @classmethod
    def live(
        cls,
        model: Callable[..., Any],
        inputs: Any,
        label: str,
        *,
        subject: SemanticInput | None = None,
    ) -> RuntimeCall:
        return cls(model, inputs, label, "", {"materialization": "live"}, subject)


@dataclass(frozen=True, slots=True)
class RuntimePair:
    """One common call contract for a measured A/B study. No implicit model execution."""

    baseline: RuntimeCall
    candidate: RuntimeCall
    backend: str | None
    device: BoundTarget | None
    requested_dtype: Any
    dtype: Any
    eval_mode: bool
    seed: int
    axes: WorkloadAxes = WorkloadAxes()

    @property
    def inputs(self) -> Any:
        return self.baseline.inputs

    def execute(
        self, protocol: Callable[..., dict[str, Any]], **options: Any
    ) -> dict[str, Any]:
        # A plain measurement has an actual execution device only. It must not
        # run an extra forward, especially for stateful and opaque callables.
        report: dict[str, Any] = protocol(self, **options)
        if self.device is None:
            return report
        for key, call in (("baseline", self.baseline), ("candidate", self.candidate)):
            subject: SemanticInput | None = call.subject
            evidence: dict[str, Any] = {
                **call.evidence,
                "label": call.label,
                "dtype": self.dtype,
                "requested_dtype": self.requested_dtype,
                "seed": self.seed,
                **self.axes.resolved(),
                "eval_mode": self.eval_mode,
                "constraint_revision": self.device.revision,
            }
            if subject is not None:
                observation = subject._observation
                if observation is not None and "inputs" not in evidence:
                    ports = observation.notes.get("semantic_interface", {}).get(
                        "inputs", ()
                    )
                    evidence["inputs"] = [
                        {"shape": list(port["shape"]), "dtype": port["dtype"]}
                        for port in ports
                    ]
                evidence.update(self.device.identity(subject))
                evidence["workload_revision"] = subject.workload_revision(
                    **self.axes.options(), dtype=self.dtype, eval_mode=self.eval_mode
                )
                evidence.update(
                    _prediction(
                        subject,
                        self.device,
                        self.requested_dtype,
                        self.axes.options(),
                        self.eval_mode,
                    )
                )
            if "workload_identity" in report:
                for digest in ("input_shape_digest", "input_layout_digest"):
                    evidence[digest] = report["workload_identity"][digest]
            report[key] = evidence
        report.update(
            execution_scope="live_host",
            constraint_revision=self.device.revision,
            prediction_device=self.device.gpu.name,
            seed=self.seed,
        )
        return report


def execute_pair(
    protocol: Callable[..., dict[str, Any]],
    baseline: Any,
    candidate: Any,
    inputs: Any,
    *,
    target: str | GPU | DeviceSelection | ConstraintIR | BoundTarget | None,
    backend: str | None,
    dtype: Any,
    eval_mode: bool,
    seed: int,
    label_baseline: str = "baseline",
    label_candidate: str = "candidate",
    batch_size: int = 1,
    prompt_len: int = 1,
    context_len: int | None = None,
    **options: Any,
) -> dict[str, Any]:
    """Normalize once, then run the same isolated measurement on both call forms."""

    import torch

    from proofline.experiments.measurement.inputs import _validate_supported_input_graph

    # Exact types avoid consulting a caller-defined __class__ while binding.
    def bind(model: Any, label: str) -> RuntimeCall:
        return (
            model
            if type(model) is RuntimeCall
            else RuntimeCall.live(model, inputs, label)
        )

    axes = WorkloadAxes(batch_size, prompt_len, context_len)
    ref: RuntimeCall = bind(baseline, label_baseline)
    trial: RuntimeCall = bind(candidate, label_candidate)
    scope = nullcontext() if target is None else physical(target)
    # This must precede both optional capture and byte-range overlap checks.
    # Outer inference mode can otherwise hide a forward AD tangent.
    with torch.inference_mode(False), scope as device:
        _validate_supported_input_graph(ref.inputs)
        if trial.inputs is not ref.inputs:
            _validate_supported_input_graph(trial.inputs)
        if device is not None:
            if device.count != 1:
                raise ValueError("A paired benchmark predicts one device at a time")
            if not isinstance(dtype, str):
                dtype = str(dtype).removeprefix("torch.")
            reuse: bool = (
                ref.subject is None
                and trial.subject is None
                and ref.model is trial.model
                and ref.inputs is trial.inputs
            )
            ref = _project_live(ref, device, dtype, eval_mode)
            trial = (
                replace(ref, label=trial.label)
                if reuse
                else _project_live(trial, device, dtype, eval_mode)
            )
        pair: RuntimePair = RuntimePair(
            baseline=ref,
            candidate=trial,
            backend=backend,
            device=device,
            requested_dtype=dtype,
            dtype=runtime_dtype(dtype) if device is not None else dtype,
            eval_mode=eval_mode,
            seed=seed,
            axes=axes,
        )
        return pair.execute(protocol, **options)


def _project_live(
    call: RuntimeCall, device: BoundTarget, dtype: str, eval_mode: bool
) -> RuntimeCall:
    """Attach the sampled path only when the caller requests a modeled study."""
    if call.subject is not None:
        return call
    import torch

    from proofline.experiments.measurement.inputs import snapshot_sources
    from proofline.host.frontends import capture_input

    if not isinstance(call.model, torch.nn.Module):
        return replace(
            call,
            evidence={
                **call.evidence,
                "prediction_error": "A live callable has no module trace",
            },
        )
    snapshot_sources(call.model)
    try:
        subject: SemanticInput = capture_input(
            call.model, call.inputs, dtype=dtype, gpu=device.gpu, eval_mode=eval_mode
        )
    except (ValueError, TypeError, RuntimeError) as exc:
        return replace(call, evidence={**call.evidence, "prediction_error": str(exc)})
    return replace(
        call, subject=subject, evidence={**call.evidence, "linkage": subject.options}
    )


def runtime_dtype(dtype: str) -> str:
    """The actual floating PyTorch execution type, distinct from a packed layout."""
    from proofline.experiments.measurement.contracts import benchmark_dtype_name

    fmt: NumericFormat | None = format_spec(dtype)
    return benchmark_dtype_name(fmt.trace_dtype if fmt else dtype)[1]


def _element_type(declared: str, floating: str) -> torch.dtype:
    import torch

    from proofline.host.models import _CLI_DTYPE_MAP

    token: str = declared.removeprefix("torch.").lower()
    name: str = _CLI_DTYPE_MAP.get(token, token)
    kind: Any = getattr(torch, name, None)
    if isinstance(kind, torch.dtype) and not kind.is_floating_point:
        return kind
    if token and not isinstance(kind, torch.dtype) and format_spec(token) is None:
        raise ValueError(f"Unknown tensor dtype {declared!r}")
    return getattr(torch, TRACE_TYPES[floating])


def _tensor(shape: tuple[int, ...], dtype: torch.dtype) -> torch.Tensor:
    import torch

    if dtype.is_floating_point or dtype.is_complex:
        return torch.randn(shape, dtype=dtype)
    # Index inputs may refer to a vocabulary of size one.
    return torch.zeros(shape, dtype=dtype)


def _synthetic(
    tape: Execution, dtype: str, revision: str, probes: dict[str, dict[str, Any]] | None
) -> torch.nn.Module:
    import torch

    # Lower once, outside measurement. Retaining a mutable execution tape in
    # a closure would share state between independently cloned trials.
    env: dict[Any, str] = {}
    lines: list[str] = ["def forward(self, *args):"]
    definitions: list[str] = []
    args: dict[str, str] = {key: f"args[{i}]" for i, key in enumerate(tape.arguments)}
    slots: dict[str, str] = {key: f"slot_{i}" for i, key in enumerate(tape.state)}
    for index, node in enumerate(tape.nodes):
        if node.op == "placeholder":
            env[node] = args[node.target]
        elif node.op == "get_attr":
            env[node] = f"self.{slots[node.target]}"
        elif node.op == "output":
            output = node.args[0]
            lines.append(
                "    return "
                + (
                    ", ".join(env[x] for x in output)
                    if isinstance(output, tuple)
                    else env[output]
                )
            )
        else:
            local: str = f"v{index}"
            if probes is None or node.is_view:
                expression: str = node.render(env)
            else:
                # The locator observes module boundaries. Keep them out of the
                # timing path, where Python dispatch would perturb every sample.
                slot: str = f"site_{len(probes)}"
                operands = node.all_input_nodes
                arguments: str = ", ".join(env[x] for x in operands)
                expression = f"self.{slot}({arguments})"
                body: str = node.render(
                    {x: f"args[{i}]" for i, x in enumerate(operands)}
                )
                definitions.append(f"def {slot}(self, *args):\n    return {body}")
                probes[slot] = {
                    "id": len(probes),
                    "name": node.source,
                    "op": node.target,
                    "shape": list(node.shape),
                }
            lines.append(f"    {local} = {expression}")
            env[node] = local
    # The backend allowlists operators and renders literal operands. All
    # Python identifiers used by this adapter are generated slot numbers.
    namespace: dict[str, Any] = {"torch": torch, "F": torch.nn.functional}
    exec(
        compile("\n".join(lines + definitions), "<proofline:semantic>", "exec"),
        namespace,
    )
    module: torch.nn.Module = type(
        "SemanticInvocation", (torch.nn.Module,), {"forward": namespace["forward"]}
    )()
    setattr(module, "semantic_id", revision)
    for name in probes or ():
        operator: type[torch.nn.Module] = type(
            "SemanticSite", (torch.nn.Module,), {"forward": namespace[name]}
        )
        module.add_module(name, operator())
    for key, slot in slots.items():
        value: torch.Tensor = _tensor(
            tape.state[key], _element_type(tape.state_dtypes[key], dtype)
        )
        if key in tape.buffers or not value.is_floating_point():
            module.register_buffer(slot, value)
        else:
            module.register_parameter(slot, torch.nn.Parameter(value))
    return module


def _checkout(
    subject: SemanticInput,
    project_root: str | Path | None,
    factory: str | None,
    axes: Mapping[str, int],
) -> tuple[torch.nn.Module, dict[str, tuple[int, ...]], dict[str, str]]:
    """Check all saved definitions before invoking an explicitly selected checkout."""
    from proofline.host.models import _instantiate_model, _split_spec_and_call
    from proofline.source import _compile_snapshot

    doc: dict[str, Any] = subject.document
    files: list[dict[str, Any]] = doc["files"]
    if not files:
        raise ValueError(
            "A checkout requires a Python source image with file revisions"
        )
    linked: dict[str, Any] = subject.link()["linkage"]
    if len(linked["roots"]) != 1:
        raise ValueError("Select one runtime entry with --entry")
    root: str = linked["roots"][0]
    owner: str = root.removesuffix(".forward")
    declaration = next((x for x in doc["classes"] if x["symbol"] == owner), None)
    if declaration is None:
        raise ValueError(f"{root}: checkout execution requires a model forward entry")
    relative: Path = Path(declaration["location"]["path"])
    selected: str = declaration["qualname"]
    specified: Path | None = None
    if factory:
        if ":" in factory.split("(", 1)[0]:
            filename, _, _, _, _ = _split_spec_and_call(factory)
            specified = Path(filename).resolve()
            selected = factory[len(filename) + 1 :]
        else:
            selected = factory
    checkout: Path
    if project_root is None:
        if specified is None:
            raise ValueError("Supply --project-root or a file.py:Factory selector")
        checkout = specified.parents[len(relative.parts) - 1]
    else:
        checkout = Path(project_root).resolve()
    entry_path: Path = (checkout / relative).resolve()
    if specified is not None and specified != entry_path:
        raise ValueError(f"{specified} differs from entry file {entry_path}")
    paths: list[Path] = [(checkout / f["path"]).resolve() for f in files]
    if entry_path not in paths or any(not p.is_relative_to(checkout) for p in paths):
        raise ValueError(
            "Expected the selected entry and dependencies inside --project-root"
        )
    actual, snapshot = _compile_snapshot(paths, checkout)
    if (
        actual["files"] != files
        or actual["program"] != doc["program"]
        or actual["classes"] != doc["classes"]
    ):
        raise ValueError(
            "Source revision or semantic definitions changed; compile this checkout again"
        )
    _, model = _instantiate_model(f"{entry_path}:{selected}", meta_init=False, snapshot=snapshot)
    if type(model).__qualname__ != declaration["qualname"]:
        raise ValueError(f"{selected} returned a different runtime model than {owner}")
    facts = next(row for row in linked["functions"] if row["symbol"] == root)
    fn = next(row for row in doc["program"]["functions"] if row["symbol"] == root)
    shapes: dict[str, tuple[int, ...]] = {}
    dtypes: dict[str, str] = {}
    for arg in fn["parameters"]:
        if arg not in facts["inputs"]:
            continue
        value = facts["inputs"][arg]
        if value["shape"] is None:
            raise ValueError(f"Supply --input {arg}=SHAPE to bind this entry")
        try:
            shapes[arg] = tuple(
                axes[n] if n in axes else int(n) for n in value["shape"]
            )
        except ValueError as exc:
            raise ValueError(
                f"Bind concrete dimensions for {arg} with --input or --bind"
            ) from exc
        dtypes[arg] = value["dtype"]
    for key, tensor in model.state_dict().items():
        shape = facts["members"].get(key, {}).get("shape")
        if (
            shape is not None
            and all(dim.isdigit() for dim in shape)
            and tuple(map(int, shape)) != tuple(tensor.shape)
        ):
            raise ValueError(
                f"{key} in {selected} does not match linked shape {shape}; check constructor arguments"
            )
    return model, shapes, dtypes


def _bind_inputs(subject: SemanticInput, input_spec: str | None) -> SemanticInput:
    if input_spec and not subject.inputs:
        return subject.bind(inputs=[input_spec])
    return subject


def materialize(
    subject: SemanticInput,
    *,
    project_root: str | Path | None = None,
    factory: str | None = None,
    dtype: str = "fp32",
    seed: int = 0,
    batch_size: int = 1,
    prompt_len: int = 1,
    context_len: int | None = None,
    input_spec: str | None = None,
    shared_inputs: tuple[torch.Tensor, ...] | None = None,
    probe_sites: bool = False,
) -> RuntimeCall:
    """Bind the saved computation to a seeded tape or matching source factory."""
    import torch

    from proofline.compiler.semantic_codegen import prepare_execution
    from proofline.experiments.measurement.runtime import _isolated_rng_context

    subject = _bind_inputs(subject, input_spec)
    if subject.is_decoder:
        raise ValueError(
            "Decoder geometry describes capacity; benchmark an executable tensor or Python image"
        )
    actual: str = runtime_dtype(dtype)
    # Materialized call signatures must be plain Python integers.
    if any(type(n) is not int for n in (batch_size, prompt_len)) or (
        context_len is not None and type(context_len) is not int
    ):
        raise ValueError(
            "Runtime batch, prompt and context lengths must be positive integers"
        )
    axes = WorkloadAxes(batch_size, prompt_len, context_len).symbols()
    probes: dict[str, dict[str, Any]] | None = None
    with _isolated_rng_context(torch.device("cpu"), 0, seed=seed):
        if project_root is not None or factory is not None:
            model, shapes, dtypes = _checkout(subject, project_root, factory, axes)
            method = "source"
        else:
            tape = prepare_execution(
                subject,
                batch_size=batch_size,
                prompt_len=prompt_len,
                context_len=context_len,
            )
            shapes, dtypes = tape.arguments, tape.argument_dtypes
            probes = {} if probe_sites else None
            model = _synthetic(tape, actual, subject.revision, probes)
            method = "tensor_program"
    # Shape templates are seeded separately, never influenced by constructor RNG.
    types: list[torch.dtype] = [_element_type(dtypes[name], actual) for name in shapes]
    inputs: tuple[torch.Tensor, ...]
    if shared_inputs is None:
        with _isolated_rng_context(torch.device("cpu"), 0, seed=seed):
            inputs = tuple(
                _tensor(shape, kind)
                for shape, kind in zip(shapes.values(), types, strict=True)
            )
    else:
        if [tuple(x.shape) for x in shared_inputs] != list(shapes.values()) or [
            x.dtype for x in shared_inputs
        ] != types:
            raise ValueError("Paired runtime input shapes and dtypes must agree")
        inputs = shared_inputs
    signature: list[dict[str, Any]] = [
        {"shape": list(value.shape), "dtype": str(value.dtype).removeprefix("torch.")}
        for value in inputs
    ]
    spec: str = ";".join(
        ",".join(map(str, row["shape"])) + ":" + row["dtype"] for row in signature
    )
    if input_spec:
        from proofline.host.models import parse_tensor_specs

        supplied = parse_tensor_specs(input_spec)
        if [item.shape for item in supplied] != list(shapes.values()):
            raise ValueError(
                "Runtime input_spec differs from the semantic entry signature"
            )
    evidence: dict[str, Any] = {
        "semantic_revision": subject.revision,
        "binding_revision": subject.binding_revision,
        "label": subject.name,
        "materialization": method,
        "dtype": actual,
        "requested_dtype": dtype,
        "input_spec": spec,
        "inputs": signature,
        "linkage": subject.options,
        "seed": seed,
        "batch_size": batch_size,
        "prompt_len": prompt_len,
        "context_len": axes["S"],
    }
    if probes is not None:
        evidence["site_probes"] = probes
    return RuntimeCall(model, inputs, subject.name, spec, evidence, subject)


def _prediction(
    subject: SemanticInput,
    device: BoundTarget,
    dtype: str,
    axes: dict[str, Any],
    eval_mode: bool,
) -> dict[str, Any]:
    from proofline.evidence.semantic import tensor_prediction

    try:
        report: dict[str, Any] = tensor_prediction(
            subject, device, dtype=dtype, **axes, eval_mode=eval_mode
        ).report
    except (ValueError, TypeError, RuntimeError) as exc:
        # A checked checkout can execute richer control flow than the static projection.
        return {"prediction_error": str(exc)}
    return {
        "prediction": {
            key: report[key]
            for key in (
                "W_GFLOP",
                "Q_fused_MB",
                "T_stage_fwd_us",
                "T_stage_train_us",
                "T_abs_floor_fwd_us",
                "binding",
            )
        }
    }


def _pair(
    operation: str,
    baseline: RuntimeCall | SemanticInput | Path | Mapping[str, Any],
    candidate: RuntimeCall | SemanticInput | Path | Mapping[str, Any],
    *,
    target: str | GPU | DeviceSelection | ConstraintIR | BoundTarget | None = None,
    project_root: str | Path | None = None,
    candidate_root: str | Path | None = None,
    factory: str | None = None,
    candidate_factory: str | None = None,
    candidate_entry: str | None = None,
    input_spec: str | None = None,
    batch_size: int = 1,
    prompt_len: int = 1,
    context_len: int | None = None,
    dtype: str | None = None,
    seed: int | None = None,
    eval_mode: bool = True,
    **options: Any,
) -> dict[str, Any]:
    from proofline.host.ir import SemanticInput

    cfg: dict[str, Any] = effective_settings(operation)
    dtype = dtype or cfg["dtype"]
    seed = cfg["seed"] if seed is None else seed
    axes: dict[str, Any] = {
        "batch_size": batch_size,
        "prompt_len": prompt_len,
        "context_len": context_len,
    }
    runtime_only: bool = (
        target is None
        and isinstance(baseline, RuntimeCall)
        and isinstance(candidate, RuntimeCall)
        and baseline.subject is None
        and candidate.subject is None
    )
    with nullcontext() if runtime_only else physical(target) as device:
        invocation: dict[str, Any] = {
            **axes,
            "dtype": dtype,
            "seed": seed,
            "input_spec": input_spec,
            "probe_sites": operation == "locate_error",
        }
        ref: RuntimeCall = (
            baseline
            if isinstance(baseline, RuntimeCall)
            else materialize(
                SemanticInput.coerce(baseline),
                project_root=project_root,
                factory=factory,
                **invocation,
            )
        )
        trial: RuntimeCall = (
            candidate
            if isinstance(candidate, RuntimeCall)
            else materialize(
                SemanticInput.coerce(candidate, entry=candidate_entry),
                project_root=candidate_root or project_root,
                factory=candidate_factory,
                shared_inputs=ref.inputs,
                **invocation,
            )
        )
        run: Callable[..., dict[str, Any]]
        if operation == "bench":
            from proofline.experiments.bench import benchmark_pair

            run = benchmark_pair
            if "label_baseline" in options:
                ref = replace(ref, label=options.pop("label_baseline"))
            if "label_candidate" in options:
                trial = replace(trial, label=options.pop("label_candidate"))
        else:
            from proofline.experiments.error_locator import locate_operator_error

            run = locate_operator_error
        return run(
            ref,
            trial,
            ref.inputs,
            target=device,
            dtype=dtype,
            seed=seed,
            eval_mode=eval_mode,
            **axes,
            **options,
        )


def benchmark_ir(
    baseline: RuntimeCall | SemanticInput | Path | Mapping[str, Any],
    candidate: RuntimeCall | SemanticInput | Path | Mapping[str, Any],
    **kwargs: Any,
) -> dict[str, Any]:
    """Run interleaved timing on real tensors. Target constraints scope only the predictions."""
    return _pair("bench", baseline, candidate, **kwargs)


def locate_error_ir(
    baseline: RuntimeCall | SemanticInput | Path | Mapping[str, Any],
    candidate: RuntimeCall | SemanticInput | Path | Mapping[str, Any],
    **kwargs: Any,
) -> dict[str, Any]:
    """Probe numerical divergence on the host using one shared generated input."""
    return _pair("locate_error", baseline, candidate, **kwargs)
