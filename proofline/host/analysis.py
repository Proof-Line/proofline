"""One target resolver and analysis pipeline, shared by CLI and MCP transports."""

from __future__ import annotations

from collections.abc import Generator, Mapping
from contextlib import contextmanager
from dataclasses import dataclass, replace
from pathlib import Path
from typing import TYPE_CHECKING, Any, Literal

from proofline._compat import preserve_record_paths
from proofline.host.targets import Target, resolve_target

if TYPE_CHECKING:
    from proofline.graph.ir import ComputeDAG
    from proofline.graph.meta_inputs import TensorInputs
    from proofline.hardware.constraints import ConstraintIR
    from proofline.hardware.devices import GPU, DeviceSelection
    from proofline.host.ir import SemanticInput
    from proofline.serving.models import LLMConfig
    from proofline.serving.quantization import LLMQuantSpec

Report = dict[str, Any]
Kind = Literal["tensor", "torch", "llm", "gguf", "onnx"]


@contextmanager
def _suppress_faketensor_logs() -> Generator[None, None, None]:
    """Keep PyTorch's temporary fake-tensor diagnostics out of structured results."""
    import logging

    logger: logging.Logger = logging.getLogger("torch._subclasses.fake_tensor")
    previous: bool = logger.disabled
    logger.disabled = True
    try:
        yield
    finally:
        logger.disabled = previous


def _parse_gpu_spec(spec: str | DeviceSelection) -> tuple[GPU, int]:
    from proofline.hardware.devices import parse_device_spec

    try:
        resolved: tuple[GPU, int] = parse_device_spec(spec)
        return resolved
    except KeyError as exc:
        raise ValueError(exc.args[0] if exc.args else str(exc)) from exc


def _parse_single_gpu_spec(spec: str, *, command: str) -> GPU:
    gpu: GPU
    count: int
    gpu, count = _parse_gpu_spec(spec)
    if count != 1:
        raise ValueError(
            f"Multi-GPU spec {spec!r} (n_gpu={count}) is not supported by single-GPU {command}; "
            "pass a single GPU preset or use multi-GPU fit / plan --mode parallel|grpo."
        )
    return gpu


def _is_llm_like(target: str) -> bool:
    from proofline.serving.models import is_llm_like

    return bool(is_llm_like(target))


def _classify(spec: str) -> Kind:
    low: str = spec.strip().lower()
    if low.endswith(".onnx"):
        return "onnx"
    if low.endswith(".gguf"):
        return "gguf"
    return "llm" if _is_llm_like(spec) else "torch"


@dataclass(frozen=True, slots=True)
class CheckRequest:
    target: SemanticInput | Mapping[str, Any] | Path | str
    gpu: ConstraintIR | DeviceSelection | GPU | str
    dtype: str
    input_spec: str | None
    prompt_len: int
    gen_len: int
    quant: str
    batch_size: int = 1
    online: bool = False
    formal_z3: bool = False
    advise: bool = False
    backward: bool = False

    as_decoder: bool = False
    kv_dtype: str | None = None
    lm_head_dtype: str | None = None
    embed_dtype: str | None = None
    context_len: int | None = None

    def quantization(self) -> LLMQuantSpec:
        from proofline.serving.quantization import LLMQuantSpec

        # Resolve all four aliases only inside the selected physical scope.
        return LLMQuantSpec(
            self.quant,
            kv_dtype=self.kv_dtype,
            lm_head_dtype=self.lm_head_dtype,
            embed_dtype=self.embed_dtype,
        )

    def __setstate__(self, state: list[Any]) -> None:
        # Requests saved before the optional source decoder view retain their defaults.
        type(self).__init__(self, *state)

    def label(self, include_gpu: bool) -> str:
        from proofline.hardware.devices import DeviceSelection
        from proofline.host.ir import SemanticInput

        name: str = (
            self.target if isinstance(self.target, str) else SemanticInput.coerce(self.target).name
        )
        if not include_gpu:
            return name
        device: str = (
            self.gpu if isinstance(self.gpu, str) else DeviceSelection.resolve(self.gpu).selector
        )
        return f"{name}@{device}"


@dataclass(frozen=True, slots=True)
class CheckResult:
    kind: Kind
    gpu: GPU
    report: Report
    advice: Report | None = None
    certificate: Report | None = None

    def peak_tflops(self, request: CheckRequest) -> float:
        """Use the generation format when the request describes a serving model."""
        from proofline.host.ir import physical

        with physical(self.gpu):
            if self.kind == "llm":
                return (
                    request.quantization().for_device(self.gpu).tensor_core_flops(self.gpu) / 1e12
                )
            # GGUF generation uses BF16 arithmetic with packed weight traffic.
            return self.gpu.peak_flops("bf16" if self.kind == "gguf" else request.dtype) / 1e12

    def payload(self, *, stages: bool = False) -> Report:
        hidden: set[str] = {"rec"} if stages else {"rec", "stages"}
        out: Report = {k: v for k, v in self.report.items() if k not in hidden}
        if self.advice is not None:
            out["prescriptions"] = self.advice.get("prescriptions", [])
            if self.advice.get("backward_summary") is not None:
                out["backward_summary"] = self.advice["backward_summary"]
        if self.certificate is not None:
            # Zero-cost paths have unbounded model throughput. JSON has
            # no infinity literal; retain the exact floor and label the limit.
            certificate: Report = self.certificate
            if certificate.get("max_throughput_hz") == float("inf"):
                certificate = {
                    **certificate,
                    "max_throughput_hz": None,
                    "throughput_status": "unbounded",
                }
            out["z3_certificate"] = certificate
        return out


def _capture(
    request: CheckRequest, target: Target, gpu: GPU
) -> tuple[ComputeDAG, Any, TensorInputs]:
    from proofline.graph.autodiff_bounds import dag_from_torch_module
    from proofline.host.models import _instantiate_model, parse_input_spec

    if not target.inputs:
        raise ValueError(
            f"PyTorch target {target.spec!r} requires --input / input_spec (e.g. '1,256,512')"
        )
    inputs: TensorInputs = parse_input_spec(target.inputs, default_dtype=request.dtype)
    model: Any
    _, model = _instantiate_model(target.spec, meta_init=True)
    # A Python forward can mutate state. Price and certify the same execution.
    dag: ComputeDAG = dag_from_torch_module(model, inputs, dtype=request.dtype, gpu=gpu)
    return dag, model, inputs


def _check_graph(
    request: CheckRequest,
    gpu: GPU,
    dag: ComputeDAG,
    *,
    model: Any = None,
    inputs: TensorInputs | None = None,
) -> CheckResult:
    from proofline.graph.stage_checks import check_dag

    result, report = check_dag(dag, gpu, dtype=request.dtype)
    report.update(model=dag.name, device=gpu.name)
    kind: Kind = "tensor" if model is None else "torch"
    if model is not None:
        report["input_spec"] = request.input_spec
    if not result.complete:
        # Planning or certification would present a prefix as a complete model.
        return CheckResult(kind, gpu, report)

    advice: Report | None = None
    certificate: Report | None = None
    if request.advise:
        from proofline.compiler.advisor import advise_checked

        advice = advise_checked(
            dag,
            result,
            dag if model is None else model,
            inputs,
            gpu,
            request.dtype,
            include_backward=request.backward,
            eval_mode=model is None,
        )
    if request.formal_z3:
        from proofline.graph.formal_prover import prove_lower_bound_z3

        certificate = prove_lower_bound_z3(dag, gpu, phase="forward")
    return CheckResult(kind, gpu, report, advice, certificate)


def _check_bound(
    request: CheckRequest,
    gpu: GPU,
    subject: SemanticInput | None,
) -> CheckResult:
    target: Target | None = None
    kind: Kind
    if subject is not None:
        from proofline.host.interchange import interchange_kind

        kind = interchange_kind(subject) or (
            "llm" if subject.is_decoder or request.as_decoder else "tensor"
        )
    else:
        assert isinstance(request.target, str)
        target = resolve_target(request.target, request.input_spec)
        kind = _classify(target.spec)
    if request.context_len is not None:
        from proofline._utils import strict_int

        context: int = strict_int(request.context_len, "context_len", min_val=1)
        if kind not in ("tensor", "llm") and context != request.prompt_len:
            raise ValueError("An independent context_len (S) requires a tensor program or decoder")
    if kind != "llm" and (request.lm_head_dtype is not None or request.embed_dtype is not None):
        raise ValueError("lm_head_dtype and embed_dtype require a decoder generation workload")
    if kind not in ("llm", "gguf") and request.kv_dtype is not None:
        raise ValueError("kv_dtype requires a decoder or GGUF generation workload")
    if request.as_decoder and kind != "llm":
        raise ValueError("--as-decoder requires a decoder semantic entry")
    if request.backward and not request.advise:
        raise ValueError("--backward on 'proofline check' requires --advise")
    graph_view: bool = kind in ("torch", "tensor") or (subject is not None and kind == "llm")
    if request.backward and not graph_view:
        raise ValueError(
            "--backward on 'proofline check --advise' requires a PyTorch module or tensor graph"
        )
    if request.formal_z3 and not graph_view:
        raise ValueError("--formal-z3 is only supported for PyTorch modules and tensor graphs")
    if request.advise and not graph_view and kind != "gguf":
        raise ValueError(
            "--advise is only supported for PyTorch modules, tensor graphs and .gguf files"
        )

    report: Report
    advice: Report | None = None
    certificate: Report | None = None
    if kind == "torch":
        assert target is not None
        dag, model, inputs = _capture(request, target, gpu)
        return _check_graph(
            replace(request, input_spec=target.inputs), gpu, dag, model=model, inputs=inputs
        )
    if subject is not None and (
        kind == "tensor" or (kind == "llm" and (request.advise or request.formal_z3))
    ):
        dag = subject.dag(
            request.dtype,
            batch_size=request.batch_size,
            prompt_len=request.prompt_len,
            context_len=request.context_len,
        )
        graph_result: CheckResult = _check_graph(request, gpu, dag)
        if kind == "tensor" or not graph_result.report["ok"]:
            return graph_result
        # The generation estimate prices the full token stream. A graph proof
        # and a rewrite plan are explicitly scoped to the prompt forward pass.
        advice, certificate = graph_result.advice, graph_result.certificate

    if kind == "llm":
        from proofline.serving.generation import analyze_llm_generation
        from proofline.serving.models import resolve_llm_config

        config: LLMConfig
        if subject is not None:
            config = subject.decoder()
        else:
            assert target is not None
            config = resolve_llm_config(target.spec, allow_hub=request.online)
        report = analyze_llm_generation(
            config,
            gpu=gpu,
            prompt_len=request.prompt_len,
            gen_len=request.gen_len,
            batch_size=request.batch_size,
            context_len=request.context_len,
            quant=request.quantization(),
        )
        if advice is not None or certificate is not None:
            scope: Report = {
                "phase": "prompt_forward",
                "dtype": request.dtype,
                "batch_size": request.batch_size,
                "prompt_len": request.prompt_len,
            }
            if request.context_len is not None:
                scope["context_len"] = request.context_len
            report["graph_scope"] = scope
            if advice is not None:
                advice["graph_scope"] = scope
            if certificate is not None:
                certificate["graph_scope"] = scope
    elif subject is not None:
        from proofline.host.interchange import analyze_interchange

        report, advice = analyze_interchange(
            subject,
            gpu,
            dtype=request.dtype,
            prompt_len=request.prompt_len,
            gen_len=request.gen_len,
            batch_size=request.batch_size,
            advise=request.advise,
            kv_dtype=request.kv_dtype,
        )
    elif kind == "onnx":
        from proofline.graph.onnx import analyze_onnx_file

        assert target is not None
        report = analyze_onnx_file(
            target.spec, gpu=gpu, dtype=request.dtype, batch_override=request.batch_size
        )
        report.pop("dag", None)
    else:
        from proofline.serving.gguf import analyze_gguf_generation

        assert target is not None
        report = analyze_gguf_generation(
            target.spec,
            gpu=gpu,
            kv_dtype=request.kv_dtype,
            prompt_len=request.prompt_len,
            gen_len=request.gen_len,
            batch_size=request.batch_size,
        )
        if request.advise:
            from proofline.compiler.advice.gguf import advise_gguf_graph

            advice = advise_gguf_graph(
                target.spec,
                gpu=gpu,
                kv_dtype=request.kv_dtype,
                prompt_len=request.prompt_len,
                gen_len=request.gen_len,
                batch_size=request.batch_size,
            )
    return CheckResult(kind, gpu, report, advice, certificate)


def check(request: CheckRequest) -> CheckResult:
    """Bind the physical vocabulary before interpreting any workload format."""
    from proofline.host.ir import SemanticInput, physical

    subject: SemanticInput | None = (
        None if isinstance(request.target, str) else SemanticInput.coerce(request.target)
    )
    with physical(request.gpu) as target:
        if target.count != 1:
            raise ValueError(
                f"Multi-GPU spec {request.gpu!r} (n_gpu={target.count}) is not supported by single-GPU proofline check/diff; "
                "pass a single GPU preset or use multi-GPU fit / plan --mode parallel|grpo."
            )
        result: CheckResult = _check_bound(request, target.gpu, subject)
        identity: dict[str, str] = target.identity(subject)
        if subject is not None:
            identity["semantic_kind"] = (
                ("decoder" if subject.is_decoder else "source_decoder")
                if result.kind == "llm"
                else result.kind
            )
            identity["workload_revision"] = subject.workload_revision(
                batch_size=request.batch_size,
                prompt_len=request.prompt_len,
                context_len=request.context_len,
                **({"gen_len": request.gen_len} if result.kind in ("llm", "gguf") else {}),
            )
        result.report.update(identity)
        if subject is not None and "graph_scope" in result.report:
            # Changing generation length leaves the certified prompt unchanged.
            identity["workload_revision"] = subject.workload_revision(
                batch_size=request.batch_size,
                prompt_len=request.prompt_len,
                context_len=request.context_len,
            )
        if result.advice is not None:
            result.advice.update(identity)
        if result.certificate is not None:
            result.certificate.update(identity)
        return result


def _request(
    section: str,
    model: SemanticInput | Mapping[str, Any] | Path | str,
    target: ConstraintIR | GPU | DeviceSelection | str | None,
    *,
    dtype: str | None = None,
    input_spec: str | None = None,
    prompt_len: int | None = None,
    gen_len: int | None = None,
    batch_size: int | None = None,
    quant: str | None = None,
    kv_dtype: str | None = None,
    lm_head_dtype: str | None = None,
    embed_dtype: str | None = None,
    context_len: int | None = None,
    online: bool = False,
    formal_z3: bool = False,
    advise: bool = False,
    backward: bool = False,
    as_decoder: bool = False,
) -> CheckRequest:
    from proofline.config import effective_settings
    from proofline.config.domains import validate_option

    if not isinstance(model, str) and input_spec is not None:
        from proofline.host.ir import SemanticInput

        model = SemanticInput.coerce(model).bind(inputs=[input_spec])
        input_spec = None

    policy: Report = effective_settings(section)
    for key, value in (
        ("prompt_len", prompt_len),
        ("gen_len", gen_len),
        ("batch_size", batch_size),
    ):
        validate_option(section, key, value)
    return CheckRequest(
        target=model,
        gpu=policy["gpu"] if target is None else target,
        dtype=policy["dtype"] if dtype is None else dtype,
        input_spec=policy["input"] if isinstance(model, str) and input_spec is None else input_spec,
        prompt_len=policy["prompt_len"] if prompt_len is None else prompt_len,
        gen_len=policy["gen_len"] if gen_len is None else gen_len,
        quant=policy["quant"] if quant is None else quant,
        batch_size=policy["batch_size"] if batch_size is None else batch_size,
        online=online,
        formal_z3=formal_z3,
        advise=advise,
        backward=backward,
        as_decoder=as_decoder,
        kv_dtype=kv_dtype,
        lm_head_dtype=lm_head_dtype,
        embed_dtype=embed_dtype,
        context_len=context_len,
    )


def check_model(
    model: SemanticInput | Mapping[str, Any] | Path | str,
    target: ConstraintIR | GPU | DeviceSelection | str | None = None,
    *,
    dtype: str | None = None,
    input_spec: str | None = None,
    prompt_len: int | None = None,
    gen_len: int | None = None,
    batch_size: int | None = None,
    quant: str | None = None,
    kv_dtype: str | None = None,
    lm_head_dtype: str | None = None,
    embed_dtype: str | None = None,
    context_len: int | None = None,
    online: bool = False,
    formal_z3: bool = False,
    advise: bool = False,
    backward: bool = False,
    as_decoder: bool = False,
) -> CheckResult:
    """Check a live selector (str), saved image (Path or mapping), or prebound SemanticInput."""
    return check(
        _request(
            "check",
            model,
            target,
            dtype=dtype,
            input_spec=input_spec,
            prompt_len=prompt_len,
            gen_len=gen_len,
            batch_size=batch_size,
            quant=quant,
            online=online,
            formal_z3=formal_z3,
            advise=advise,
            backward=backward,
            as_decoder=as_decoder,
            kv_dtype=kv_dtype,
            lm_head_dtype=lm_head_dtype,
            embed_dtype=embed_dtype,
            context_len=context_len,
        )
    )


@dataclass(frozen=True, slots=True)
class Comparison:
    report: Report
    candidate: CheckResult


def _freeze(request: CheckRequest) -> CheckRequest:
    """Capture each mutable live frontend once for both physical environments."""
    from proofline.host.ir import SemanticInput, physical

    if not isinstance(request.target, str):
        return replace(request, target=SemanticInput.coerce(request.target))

    target: Target = resolve_target(request.target, request.input_spec)
    kind: Kind = _classify(target.spec)
    image: Report
    if kind == "llm":
        from proofline.serving.ir import compile_serving_ir

        image = compile_serving_ir(target.spec, online=request.online)
    elif kind in ("onnx", "gguf"):
        from proofline.host.interchange import compile_interchange_ir

        image = compile_interchange_ir(target.spec)
    else:
        from proofline.source import from_trace

        with physical(request.gpu) as bound:
            dag, _, _ = _capture(request, target, bound.gpu)
            image = from_trace(dag)
    return replace(request, target=SemanticInput(image))


def diff(
    a: CheckRequest,
    b: CheckRequest,
    *,
    max_regression_pct: float | None,
    include_gpu: bool,
    counterfactual: bool = False,
) -> Comparison:
    from proofline.hardware.devices import DeviceSelection
    from proofline.host.ir import SemanticInput
    from proofline.presentation.comparison import counterfactual_effects, diff_reports

    # Resolve siblings in the caller's scope. Nesting the two format scopes
    # would let a detached A replace the catalog used by a preset B.
    device_a: DeviceSelection
    device_b: DeviceSelection
    try:
        device_a = DeviceSelection.resolve(a.gpu)
        device_b = (
            device_a
            if b.gpu is a.gpu or (isinstance(b.gpu, str) and a.gpu == b.gpu)
            else DeviceSelection.resolve(b.gpu)
        )
    except KeyError as exc:
        raise ValueError(exc.args[0]) from exc
    a = replace(
        a,
        gpu=device_a,
        target=a.target if isinstance(a.target, str) else SemanticInput.coerce(a.target),
    )
    b = replace(
        b,
        gpu=device_b,
        target=b.target if isinstance(b.target, str) else SemanticInput.coerce(b.target),
    )
    left: CheckRequest = _freeze(a) if counterfactual else a
    right: CheckRequest = b
    if counterfactual:
        # A same-selector hardware comparison has one observed execution.
        # Re-evaluating the Python factory could introduce a spurious model effect.
        if (
            isinstance(a.target, str)
            and a.target == b.target
            and a.input_spec == b.input_spec
            and a.dtype == b.dtype
        ):
            right = replace(b, target=left.target)
        else:
            right = _freeze(b)
    baseline: CheckResult = check(left)
    candidate: CheckResult = check(right)

    def label(request: CheckRequest, result: CheckResult) -> str:
        # Use the evaluated entry name; linking an interchange image a second
        # time can demand shapes intentionally left symbolic for the backend.
        if not isinstance(request.target, str):
            request = replace(request, target=result.report.get("model") or request.target)
        return request.label(include_gpu)

    report: Report = diff_reports(
        baseline.report,
        candidate.report,
        label_a=label(a, baseline),
        label_b=label(b, candidate),
        max_regression_pct=max_regression_pct,
    )
    for side, result in (("a", baseline), ("b", candidate)):
        for field in (
            "semantic_revision",
            "binding_revision",
            "workload_revision",
            "constraint_revision",
            "semantic_kind",
        ):
            if field in result.report:
                report[f"{field}_{side}"] = result.report[field]
    if counterfactual:
        # A one-axis study has only two distinct cells. Compare pinned
        # requests rather than display names, which can hide calibrations.
        ba: CheckResult
        ab: CheckResult
        if device_a is device_b:
            ba, ab = candidate, baseline
        elif replace(right, gpu=device_a) == left:
            ba, ab = baseline, candidate
        else:
            ba = check(replace(right, gpu=device_a))
            ab = check(replace(left, gpu=device_b))
        attribution: Report = counterfactual_effects(
            report, baseline.report, ba.report, ab.report, candidate.report
        )
        report["counterfactual"] = attribution
        if attribution["status"] == "complete":
            values: str = ", ".join(
                f"{key}={attribution[key]}" for key in ("model", "hardware", "interaction", "total")
            )
            report["runtime_caveats"].append(
                f"Counterfactual {attribution['metric']} ({attribution['unit']}): {values}"
            )
        else:
            report["runtime_caveats"].append(f"Counterfactual: {attribution['status']}")
    return Comparison(report, candidate)


def diff_models(
    a: SemanticInput | Mapping[str, Any] | Path | str,
    b: SemanticInput | Mapping[str, Any] | Path | str,
    target: ConstraintIR | GPU | DeviceSelection | str | None = None,
    *,
    target_b: ConstraintIR | GPU | DeviceSelection | str | None = None,
    counterfactual: bool = False,
    max_regression_pct: float | None = None,
    as_decoder: bool = False,
    **workload: Any,
) -> Comparison:
    """Compare two models, optionally evaluating all four model/device pairs."""
    from proofline.config import effective_settings
    from proofline.config.domains import validate_option

    policy: Report = effective_settings("diff")
    baseline: CheckRequest = _request("diff", a, target, as_decoder=as_decoder, **workload)
    if target_b is None:
        target_b = (policy["gpu_b"] if target is None else None) or baseline.gpu
    if max_regression_pct is None:
        max_regression_pct = policy["fail_on_regression"]
    validate_option("diff", "fail_on_regression", max_regression_pct)
    return diff(
        baseline,
        _request("diff", b, target_b, as_decoder=as_decoder, **workload),
        max_regression_pct=max_regression_pct,
        include_gpu=True,
        counterfactual=counterfactual,
    )


preserve_record_paths("proofline.commands.application", CheckRequest, CheckResult, Comparison)
