"""Materialize paired semantic workloads and keep live and modeled evidence separate."""

from __future__ import annotations

from collections.abc import Mapping
from dataclasses import dataclass
from pathlib import Path
from typing import TYPE_CHECKING, Any

from proofline.config import effective_settings
from proofline.hardware.formats import TRACE_TYPES, NumericFormat, format_spec

if TYPE_CHECKING:
    import torch

    from proofline.compiler.semantic_codegen import Execution
    from proofline.hardware.constraints import ConstraintIR
    from proofline.hardware.devices import GPU, DeviceSelection
    from proofline.host.ir import BoundTarget, SemanticInput


@dataclass(frozen=True)
class RuntimeCall:
    model: torch.nn.Module
    inputs: tuple[torch.Tensor, ...]
    label: str
    input_spec: str
    evidence: dict[str, Any]


def runtime_dtype(dtype: str) -> str:
    """The actual floating PyTorch execution type, distinct from a packed layout."""
    from proofline.experiments.measurement.workload import _parse_bench_dtype_strict

    fmt: NumericFormat | None = format_spec(dtype)
    return _parse_bench_dtype_strict(fmt.trace_dtype if fmt else dtype)[1]


def _tensor(shape: tuple[int, ...], declared: str, floating: str) -> torch.Tensor:
    import torch

    from proofline.host.models import _CLI_DTYPE_MAP

    token: str = declared.removeprefix("torch.").lower()
    name: str = _CLI_DTYPE_MAP.get(token, token)
    kind: Any = getattr(torch, name, None)
    if isinstance(kind, torch.dtype) and not kind.is_floating_point:
        if kind.is_complex:
            return torch.randn(shape, dtype=kind)
        # Index inputs may refer to a vocabulary of size one.
        return torch.zeros(shape, dtype=kind)
    if token and not isinstance(kind, torch.dtype) and format_spec(token) is None:
        raise ValueError(f"Unknown tensor dtype {declared!r}")
    return torch.randn(shape, dtype=getattr(torch, TRACE_TYPES[floating]))


def _synthetic(tape: Execution, dtype: str, revision:str) -> torch.nn.Module:
    import torch

    # Lower once, outside measurement. Retaining a mutable execution tape in
    # a closure would share state between independently cloned trials.
    env: dict[Any, str] = {}
    lines: list[str] = ["def forward(self, *args):"]
    args = {key: f"args[{i}]" for i, key in enumerate(tape.arguments)}
    slots = {key: f"slot_{i}" for i, key in enumerate(tape.state)}
    for index,node in enumerate(tape.nodes):
        if node.op == "placeholder":
            env[node] = args[node.target]
        elif node.op == "get_attr":
            env[node] = f"self.{slots[node.target]}"
        elif node.op == "output":
            output = node.args[0]
            lines.append("    return " + (", ".join(env[x] for x in output) if isinstance(output,tuple) else env[output]))
        else:
            local = f"v{index}"
            lines.append(f"    {local} = {node.render(env)}")
            env[node] = local
    # The backend allowlists operators and renders literal operands. All
    # Python identifiers used by this adapter are generated slot numbers.
    namespace: dict[str, Any] = {"torch":torch, "F":torch.nn.functional}
    exec(compile("\n".join(lines), "<proofline:semantic>", "exec"), namespace)
    module = type("SemanticInvocation", (torch.nn.Module,), {"forward":namespace["forward"]})()
    module.semantic_id = revision
    for key, slot in slots.items():
        value = _tensor(tape.state[key], tape.state_dtypes[key], dtype)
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
    from proofline.source import compile_files

    doc = subject.document
    files = doc["files"]
    if not files:
        raise ValueError("A checkout requires a Python source image with file revisions")
    linked = subject.link()["linkage"]
    if len(linked["roots"]) != 1:
        raise ValueError("Select one runtime entry with --entry")
    root: str = linked["roots"][0]
    owner: str = root.removesuffix(".forward")
    declaration = next((x for x in doc["classes"] if x["symbol"] == owner), None)
    if declaration is None:
        raise ValueError(f"{root}: checkout execution requires a model forward entry")
    relative = Path(declaration["location"]["path"])
    selected: str = declaration["qualname"]
    specified: Path | None = None
    if factory:
        if ":" in factory:
            filename, _, _, _, _ = _split_spec_and_call(factory)
            specified = Path(filename).resolve()
            selected = factory[len(filename)+1:]
        else:
            selected = factory
    if project_root is None:
        if specified is None:
            raise ValueError("Supply --project-root or a file.py:Factory selector")
        checkout = specified.parents[len(relative.parts)-1]
    else:
        checkout = Path(project_root).resolve()
    entry_path = (checkout / relative).resolve()
    if specified is not None and specified != entry_path:
        raise ValueError(f"{specified} differs from entry file {entry_path}")
    paths = [(checkout / f["path"]).resolve() for f in files]
    if entry_path not in paths or any(not p.is_relative_to(checkout) for p in paths):
        raise ValueError("Expected the selected entry and dependencies inside --project-root")
    actual = compile_files(paths, root=checkout)
    if actual["files"] != files or actual["program"] != doc["program"] or actual["classes"] != doc["classes"]:
        raise ValueError("Source revision or semantic definitions changed; compile this checkout again")
    _, model = _instantiate_model(f"{entry_path}:{selected}", meta_init=False)
    if type(model).__qualname__ != declaration["qualname"]:
        raise ValueError(f"{selected} returned a different runtime model than {owner}")
    facts = next(row for row in linked["functions"] if row["symbol"] == root)
    fn = next(row for row in doc["program"]["functions"] if row["symbol"] == root)
    shapes: dict[str, tuple[int, ...]] = {}
    dtypes: dict[str,str] = {}
    for arg in fn["parameters"]:
        if arg not in facts["inputs"]:
            continue
        value = facts["inputs"][arg]
        if value["shape"] is None:
            raise ValueError(f"Supply --input {arg}=SHAPE to bind this entry")
        try:
            shapes[arg] = tuple(axes[n] if n in axes else int(n) for n in value["shape"])
        except ValueError as exc:
            raise ValueError(f"Bind concrete dimensions for {arg} with --input or --bind") from exc
        dtypes[arg] = value["dtype"]
    for key, tensor in model.state_dict().items():
        shape = facts["members"].get(key, {}).get("shape")
        if shape is not None and all(dim.isdigit() for dim in shape) and tuple(map(int,shape)) != tuple(tensor.shape):
            raise ValueError(f"{key} in {selected} does not match linked shape {shape}; check constructor arguments")
    return model, shapes, dtypes


def materialize(
    subject: SemanticInput, *,
    project_root: str | Path | None = None, factory: str | None = None,
    dtype: str = "fp32", seed: int = 0, batch_size: int = 1,
    prompt_len: int = 1, context_len: int | None = None, input_spec: str | None = None,
) -> RuntimeCall:
    """Bind the saved computation to a seeded tape or matching source factory."""
    import torch

    from proofline.compiler.semantic_codegen import prepare_execution
    from proofline.experiments.measurement.runtime import _isolated_rng_context

    if input_spec and not subject.inputs:
        subject = subject.bind(inputs=[input_spec])
    if subject.is_decoder:
        raise ValueError("Decoder geometry describes capacity; benchmark an executable tensor or Python image")
    actual: str = runtime_dtype(dtype)
    axes = {"B":batch_size, "T":prompt_len, "S":prompt_len if context_len is None else context_len}
    if any(type(n) is not int or n < 1 for n in axes.values()):
        raise ValueError("Runtime batch, prompt and context lengths must be positive integers")
    with _isolated_rng_context(torch.device("cpu"), 0, seed=seed):
        if project_root is not None or factory is not None:
            model, shapes, dtypes = _checkout(subject, project_root, factory, axes)
            method = "source"
        else:
            tape = prepare_execution(subject, batch_size=batch_size, prompt_len=prompt_len, context_len=context_len)
            shapes, dtypes = tape.arguments, tape.argument_dtypes
            model = _synthetic(tape, actual, subject.revision)
            method = "tensor_program"
    # Shape templates are seeded separately, never influenced by constructor RNG.
    with _isolated_rng_context(torch.device("cpu"), 0, seed=seed):
        inputs = tuple(_tensor(shape, dtypes[name], actual) for name, shape in shapes.items())
    signature = [{"shape":list(value.shape),"dtype":str(value.dtype).removeprefix("torch.")} for value in inputs]
    spec = ";".join(",".join(map(str,row["shape"]))+":"+row["dtype"] for row in signature)
    if input_spec:
        from proofline.host.models import parse_tensor_specs
        supplied = parse_tensor_specs(input_spec)
        if [item.shape for item in supplied] != list(shapes.values()):
            raise ValueError("Runtime input_spec differs from the semantic entry signature")
    evidence = {"semantic_revision":subject.revision,"label":subject.name,"materialization":method,
                "dtype":actual,"requested_dtype":dtype,"input_spec":spec,"inputs":signature,
                "linkage":subject.options,"seed":seed,"batch_size":batch_size,"prompt_len":prompt_len,"context_len":axes["S"]}
    return RuntimeCall(model, inputs, subject.name, spec, evidence)


def _prediction(subject: SemanticInput, device: BoundTarget, dtype: str, axes: dict[str,Any]) -> dict[str,Any]:
    from proofline.graph.stage_checks import check_dag

    try:
        _, report = check_dag(subject.dag(dtype, **axes), device.gpu, dtype=dtype)
    except (ValueError,TypeError,RuntimeError) as exc:
        # A checked checkout can execute richer control flow than the static projection.
        return {"prediction_error":str(exc)}
    return {"prediction":{key:report[key] for key in ("W_GFLOP","Q_fused_MB","T_stage_fwd_us","T_stage_train_us","T_abs_floor_fwd_us","binding")}}


def _pair(
    operation: str,
    baseline: SemanticInput | Path | Mapping[str, Any],
    candidate: SemanticInput | Path | Mapping[str, Any],
    *,
    target: str | GPU | DeviceSelection | ConstraintIR | None = None,
    project_root: str | Path | None = None, candidate_root: str | Path | None = None,
    factory: str | None = None, candidate_factory: str | None = None,
    input_spec: str | None = None, batch_size: int = 1, prompt_len: int = 1,
    context_len: int | None = None, dtype: str | None = None, seed: int | None = None,
    eval_mode: bool = True, **options:Any,
) -> dict[str,Any]:
    from proofline.host.ir import SemanticInput, physical

    cfg = effective_settings(operation)
    dtype = dtype or cfg["dtype"]
    seed = cfg["seed"] if seed is None else seed
    subjects = (SemanticInput.coerce(baseline), SemanticInput.coerce(candidate))
    axes: dict[str,Any] = dict(batch_size=batch_size,prompt_len=prompt_len,context_len=context_len)
    with physical(target) as device:
        calls = [
            materialize(subject,project_root=root,factory=selector,dtype=dtype,seed=seed,
                        input_spec=input_spec,**axes)
            for subject,root,selector in zip(subjects, (project_root,candidate_root or project_root),
                                            (factory,candidate_factory), strict=True)
        ]
        ref,trial = calls
        if ref.evidence["inputs"] != trial.evidence["inputs"]:
            raise ValueError("Paired runtime input shapes and dtypes must agree")
        actual = runtime_dtype(dtype)
        if operation=="bench":
            from proofline.experiments.bench import benchmark_pair
            report = benchmark_pair(ref.model,trial.model,ref.inputs,seed=seed,dtype=actual,
                                    eval_mode=eval_mode,label_baseline=ref.label,label_candidate=trial.label,**options)
        else:
            from proofline.experiments.error_locator import locate_operator_error
            report = locate_operator_error(ref.model,trial.model,ref.inputs,seed=seed,dtype=actual,
                                           eval_mode=eval_mode,**options)
        for key,subject,call in zip(("baseline","candidate"),subjects,calls,strict=True):
            report[key] = {**call.evidence,**device.identity(subject),"eval_mode":eval_mode,
                           **_prediction(subject,device,dtype,{**axes,"training":not eval_mode})}
        report.update(execution_scope="live_host",constraint_revision=device.revision,
                      prediction_device=device.gpu.name,seed=seed)
        return report


def benchmark_ir(baseline: SemanticInput|Path|Mapping[str,Any],candidate: SemanticInput|Path|Mapping[str,Any],**kwargs:Any)->dict[str,Any]:
    """Run interleaved timing on real tensors. Target constraints scope only the predictions."""
    return _pair("bench",baseline,candidate,**kwargs)


def locate_error_ir(baseline: SemanticInput|Path|Mapping[str,Any],candidate: SemanticInput|Path|Mapping[str,Any],**kwargs:Any)->dict[str,Any]:
    """Probe numerical divergence on the host using one shared generated input."""
    return _pair("locate_error",baseline,candidate,**kwargs)
