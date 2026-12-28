"""Measure sensitivity and admissible precision options once per shared layer."""

from __future__ import annotations

import math
from collections.abc import Callable, Iterator
from contextlib import contextmanager
from dataclasses import dataclass
from typing import TYPE_CHECKING, Any, TypedDict

from proofline.discovery.precision_cpu import (
    ProductWeight,
    _compute_empirical_metrics_torch,
    _extract_primary_tensor,
    evaluate_layer,
)
from proofline.discovery.precision_policy import AccuracyRecipe, search_policy
from proofline.discovery.precision_probes import Calibration, calibration
from proofline.host.ir import SemanticInput

if TYPE_CHECKING:
    import torch
    from torch import Tensor, nn

    Layer = nn.Linear | nn.Conv2d | ProductWeight


@dataclass
class Observation:
    name: str
    module: Layer
    x: Tensor
    y: Tensor
    bound: float
    outlier_ratio: float
    sensitivity: float = 1.0

    def measure(self, recipe: AccuracyRecipe) -> float | None:
        actual: Tensor = evaluate_layer(self.module, self.x, recipe)
        measured: dict[str, Any] = _compute_empirical_metrics_torch(self.y, actual)
        rms: float | None = measured["rms_rel_err"]
        if measured["overflow_detected"] or rms is None or not math.isfinite(rms):
            return None
        return rms


@dataclass(frozen=True)
class Samples:
    model: nn.Module
    sample: Any
    reference: Tensor
    by_site: dict[int, Observation]
    aliases: dict[str, tuple[str, ...]]

    def verify(self, assignment: dict[str, AccuracyRecipe]) -> dict[str, Any]:
        resolved: dict[str, AccuracyRecipe] = {
            alias: recipe for name, recipe in assignment.items() for alias in self.aliases[name]
        }

        def quantize(
            name: str, mod: Layer, inputs: tuple[Any, ...], out: Tensor
        ) -> Tensor:
            recipe: AccuracyRecipe | None = resolved.get(name)
            if recipe is None or recipe.recipe_id == "fp32":
                return out
            return evaluate_layer(mod, inputs[0].detach(), recipe).to(dtype=out.dtype)

        with _intervene(
            self.model,
            quantize,
            selected={name for name, r in resolved.items() if r.recipe_id != "fp32"},
        ):
            output: Tensor = _predict(self.model, self.sample)
        return _compute_empirical_metrics_torch(self.reference, output)


@dataclass(frozen=True)
class Call:
    name: str
    x: tuple[int, ...]
    y: tuple[int, ...]
    parent: int | None


class Option(TypedDict):
    recipe_id: str
    label: str
    t_total_us: float
    binding: str
    layer_rms_rel_err: float
    weighted_err: float
    sqnr_db: float | None
    act_bytes: float


@dataclass(frozen=True)
class CalibratedLayer:
    name: str
    call_count: int
    out_elems: int
    sensitivity: float
    summary: dict[str, Any]
    options: list[Option]


def _predict(model: nn.Module, sample: Any) -> Tensor:
    import torch

    with torch.no_grad():
        raw: Any = model(*sample) if isinstance(sample, tuple) else model(sample)
    return _extract_primary_tensor(raw).detach().to(torch.float32)


@contextmanager
def _intervene(
    model: nn.Module,
    hook: Callable[..., Any],
    *,
    transfer: Callable[[Tensor, Tensor], None] | None = None,
    selected: set[str] | None = None,
) -> Iterator[None]:
    """Apply one observation or intervention to actual parameter-backed calls.

    A naked x @ weight has no module hook. Intercept such products at the
    tensor API with the original operands; module-backed weights stay with
    their existing hooks, so each application is observed exactly once.
    """
    from functools import partial

    import torch
    from torch import nn
    from torch.overrides import TorchFunctionMode

    modules: dict[str, nn.Module] = {
        name: mod for name, mod in model.named_modules() if isinstance(mod, (nn.Linear, nn.Conv2d))
    }
    owned: set[int] = {id(mod.weight) for mod in modules.values()}
    weights: dict[int, str] = {
        id(weight): name
        for name, weight in model.named_parameters()
        if weight.ndim == 2 and id(weight) not in owned
    }

    if selected is not None:
        modules = {name: modules[name] for name in selected if name in modules}
        weights = {
            key: name
            for key, name in weights.items()
            if name in selected or f"{name}.T" in selected
        }

    class Products(TorchFunctionMode):
        def __torch_function__(
            self, func: Any, types: Any, args: tuple[Any, ...] = (), kwargs: Any = None
        ) -> Any:
            kw: dict[str, Any] = kwargs or {}
            out: Any = func(*args, **kw)
            x: Any = args[0] if args else kw.get("input")
            if func not in (
                torch.matmul,
                torch.mm,
                torch.Tensor.matmul,
                torch.Tensor.mm,
                torch.nn.functional.linear,
            ):
                if (
                    transfer is not None
                    and torch.is_tensor(x)
                    and torch.is_tensor(out)
                    and x.shape == out.shape
                    and x.dtype == out.dtype
                    and not any(torch.is_tensor(a) for a in args[1:])
                    and not any(torch.is_tensor(a) and a is not x for a in kw.values())
                ):
                    transfer(x, out)
                return out
            matrix: Any = (
                args[1] if len(args) > 1 else kw.get("weight", kw.get("other", kw.get("mat2")))
            )
            source: Any = getattr(matrix, "_base", None)
            view: bool = (
                source is not None
                and id(source) in weights
                and matrix.ndim == 2
                and (
                    matrix.shape == source.shape[::-1] and matrix.stride() == source.stride()[::-1]
                )
            )
            parameter: Any = source if view else matrix
            name: str | None = weights.get(id(parameter))
            if name is None or x is None:
                return out
            linear: bool = func is torch.nn.functional.linear
            bias: Any = (args[2] if len(args) > 2 else kw.get("bias")) if linear else None
            operand: ProductWeight = ProductWeight(parameter, linear == view, bias)
            # Distinct uses of a matrix and its transpose have separate
            # sensitivity probes but share the same storage assignment.
            if not operand.transposed:
                name = f"{name}.T"
            changed: Any = hook(name, operand, (x,), out)
            return out if changed is None else changed

    handles: list[Any] = []
    try:
        for name, mod in modules.items():
            handles.append(mod.register_forward_hook(partial(hook, name)))
        if weights or transfer is not None:
            with Products():
                yield
        else:
            yield
    finally:
        for handle in handles:
            handle.remove()


def _observe(model: nn.Module, sample: Any) -> tuple[Tensor, dict[str, Observation], list[Call]]:
    from weakref import ReferenceType, ref

    import torch

    policy: Calibration = calibration()
    seen: dict[str, Observation] = {}
    calls: list[Call] = []
    producers: dict[int, tuple[ReferenceType[Tensor], int]] = {}

    def transfer(source: Tensor, dest: Tensor) -> None:
        edge = producers.get(id(source))
        if edge and edge[0]() is source:
            producers[id(dest)] = (ref(dest), edge[1])

    def observe(
        name: str, mod: Layer, inputs: tuple[Any, ...], output: Any
    ) -> None:
        if not inputs or not torch.is_tensor(inputs[0]) or not torch.is_tensor(output):
            return
        x: Tensor = inputs[0].detach().to(torch.float32)
        y: Tensor = output.detach().to(torch.float32)
        flat: Tensor = x.to(torch.float64).reshape(-1)
        bound: float = float(flat.abs().max().item()) if flat.numel() else 0.0
        rms: float = float(torch.linalg.vector_norm(flat).item()) / math.sqrt(max(1, flat.numel()))
        if not math.isfinite(bound):
            bound = policy.invalid_bound
        ratio: float = max(1.0, bound / max(rms, 1e-12)) if math.isfinite(rms) else 1.0
        parent: int | None = None
        if id(inputs[0]) in producers:
            owner, index = producers[id(inputs[0])]
            if owner() is inputs[0]:
                parent = index
        producers[id(output)] = (ref(output), len(calls))
        calls.append(Call(name, tuple(x.shape), tuple(y.shape), parent))
        # Probe the largest observed magnitude for a shared module, while
        # retaining every call's independent shape and producer.
        entry: Observation | None = seen.get(name)
        if entry is None:
            seen[name] = Observation(
                name, mod, x, y, max(bound, policy.minimum_bound), round(ratio, 3)
            )
        else:
            entry.outlier_ratio = round(max(entry.outlier_ratio, ratio), 3)
            if bound > entry.bound:
                entry.bound, entry.x, entry.y = bound, x, y

    with _intervene(model, observe, transfer=transfer):
        prediction: Tensor = _predict(model, sample)
    if not seen:
        raise ValueError("No executed projection or Conv2d found during model forward pass")
    return prediction, seen, calls


def _sensitivity(
    layer: Observation,
    model: nn.Module,
    sample: Any,
    reference: Tensor,
    ref_norm: float,
    rng: torch.Generator,
) -> float:
    import torch

    policy: Calibration = calibration()
    delta: float = search_policy().sensitivity_perturbation

    def perturbation(output: Tensor) -> Tensor:
        magnitude: float = float(
            torch.linalg.vector_norm(output.to(torch.float64).reshape(-1)).item()
        )
        noise: Tensor = torch.randn(output.shape, generator=rng, dtype=torch.float32)
        norm: float = max(
            float(torch.linalg.vector_norm(noise.to(torch.float64).reshape(-1)).item()), 1e-12
        )
        return (
            noise * ((magnitude * delta) / norm)
            if math.isfinite(magnitude)
            else torch.zeros_like(noise)
        )

    probe: Tensor = perturbation(layer.y)

    def perturb(name: str, _module: Layer, _inputs: Any, out: Any) -> Any:
        if name != layer.name or not torch.is_tensor(out):
            return out
        change: Tensor = probe if out.shape == probe.shape else perturbation(out)
        return out + change.to(dtype=out.dtype)

    with _intervene(model, perturb, selected={layer.name}):
        changed: Tensor = _predict(model, sample)
    if not bool(torch.isfinite(changed).all().item()) or not math.isfinite(ref_norm):
        return policy.maximum_sensitivity
    difference: Tensor = changed.to(torch.float64) - reference.to(torch.float64)
    relative: float = float(torch.linalg.vector_norm(difference.reshape(-1)).item()) / ref_norm
    return (
        min(policy.maximum_sensitivity, max(policy.minimum_sensitivity, relative / delta))
        if math.isfinite(relative)
        else policy.maximum_sensitivity
    )


def _observed_program(calls: list[Call], observations: dict[str, Observation]) -> SemanticInput:
    """Link the exact layer invocation already used to collect CPU evidence.

    A second fake pass can take another branch. Emit only the operations in
    the allocation domain; opaque boundaries become named inputs. Intermediate
    precision-preserving unary operations carry the projection's producer.
    """
    from torch import nn

    from proofline.source import from_spec

    inputs: dict[str, list[int]] = {}
    parameters: dict[str, list[int]] = {}
    weights: dict[int, str] = {}
    nodes: list[dict[str, Any]] = []
    for index, call in enumerate(calls):
        module: Layer = observations[call.name].module
        parameter: Tensor = module.parameter if isinstance(module, ProductWeight) else module.weight
        weight: str = weights.setdefault(id(parameter), f"w{len(weights)}")
        parameters[weight] = list(parameter.shape)
        if call.parent is None:
            x: str = f"x{index}"
            inputs[x] = list(call.x)
        else:
            x = f"y{call.parent}"
        attrs: dict[str, Any] = {"receiver": call.name}
        op: str = "linear"
        if isinstance(module, nn.Conv2d):
            op = "conv2d"
            attrs.update(
                {
                    "groups": module.groups,
                    "dilation": list(module.dilation),
                    "padding": module.padding
                    if isinstance(module.padding, str)
                    else list(module.padding),
                    "stride": list(module.stride),
                }
            )
        elif isinstance(module, ProductWeight) and module.transposed:
            op = "matmul"
        nodes.append({"op": op, "name": f"y{index}", "inputs": [x, weight], "attributes": attrs})
    return SemanticInput(
        from_spec(
            {
                "name": "ObservedLayers",
                "inputs": inputs,
                "parameters": parameters,
                "nodes": nodes,
                "outputs": [n["name"] for n in nodes],
            }
        )
    )


def capture_samples(
    model: nn.Module,
    sample: Any,
    seed: int,
) -> tuple[SemanticInput, Samples]:
    """Bind the held-out CPU observations to linked operation IDs."""
    import torch

    reference, observations, calls = _observe(model, sample)
    semantic: SemanticInput = _observed_program(calls, observations)
    ref_norm: float = max(
        float(torch.linalg.vector_norm(reference.to(torch.float64).reshape(-1)).item()), 1e-12
    )
    rng: torch.Generator = torch.Generator(device="cpu").manual_seed(seed)
    for layer in observations.values():
        layer.sensitivity = _sensitivity(layer, model, sample, reference, ref_norm, rng)
    by_site: dict[int, Observation] = {i: observations[c.name] for i, c in enumerate(calls)}
    return semantic, Samples(model, sample, reference, by_site, {})
