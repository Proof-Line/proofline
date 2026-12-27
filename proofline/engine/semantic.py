"""Translate one immutable semantic invocation into resource-program stages.

The source of work is the linked program, independent of the named machine
offers. Physical storage and decoder traffic are resolved on each offer once,
before binding the interpreter. Solver axes can then be replayed independently.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import TYPE_CHECKING, Any

from proofline._native import deployment, inference
from proofline._utils import strict_int
from proofline.config import ConfigError, settings
from proofline.config.documents import table
from proofline.serving.generation import _routing, serving_policy
from proofline.serving.quantization import LLMQuantSpec, native_encoding

from .bindings import Table

if TYPE_CHECKING:
    from proofline.hardware.formats import NumericFormat
    from proofline.host.ir import BoundTarget, SemanticInput


@dataclass(frozen=True, slots=True)
class Invocation:
    subject: SemanticInput
    batch_size: int
    prompt_len: int
    gen_len: int
    context_len: int | None

    def __post_init__(self) -> None:
        strict_int(self.batch_size, "batch_size", min_val=1)
        strict_int(self.prompt_len, "prompt_len", min_val=1)
        strict_int(self.gen_len, "gen_len", min_val=0)
        if self.context_len is not None:
            strict_int(self.context_len, "context_len", min_val=1)
        if self.subject.model.shape is None:
            if self.gen_len:
                raise ConfigError("gen_len needs a decoder; use context_len for a tensor invocation")
        elif self.context_len is not None and self.context_len < self.prompt_len:
            raise ConfigError("decoder context_len includes all new prompt tokens")

    def fields(self, target: BoundTarget, fmt: NumericFormat) -> dict[str, float]:
        """Resolve the same per-device arithmetic/storage conventions as fit."""
        model = self.subject.model
        offer: deployment.Offer = model.offer(
            target.constraints, native_encoding(LLMQuantSpec(fmt.name)), 1, 0., 0.
        )
        result: dict[str, float] = {
            "ir_tensor_rate": offer.machine.tensor_rate,
            "ir_scalar_rate": offer.machine.scalar_rate,
            "ir_weight_bytes": offer.precision.weight_bytes,
            "ir_batch_size": float(self.batch_size),
            "ir_prompt_len": float(self.prompt_len),
            "ir_gen_len": float(self.gen_len),
            "ir_context_len": float(self.context_len or self.prompt_len),
        }
        shape = model.shape
        if shape is None:
            return result
        context: int = self.context_len or self.prompt_len
        request = inference.Request(
            context, self.gen_len, context - self.prompt_len, 0,
            _routing(settings("serving")["moe_mode"]),
        )
        plan = inference.Plan(
            shape.architecture(), offer.machine, offer.precision,
            serving_policy().coefficients(gated=model.gated), request,
        )
        phases: inference.PhaseDemand = plan.demand(self.batch_size)
        estimate: inference.Estimate = phases.estimate
        result.update(
            ir_weights=estimate.weights_bytes,
            ir_cache=estimate.kv_retained + estimate.state_bytes,
            ir_unpack_flops=phases.unpack_flops,
            ir_decode_seconds=estimate.decode_time,
        )
        for name, demand in (("prefill", phases.prefill), ("decode", phases.decode)):
            result.update({
                f"ir_{name}_tensor": demand.tensor_flops,
                f"ir_{name}_scalar": demand.scalar_flops,
                f"ir_{name}_traffic": demand.traffic_bytes,
                f"ir_{name}_launches": demand.stages,
            })
        return result

    def lower(self, data: Table) -> tuple[Table, tuple[tuple[str, str], ...]]:
        """Compose with the user's own stages, cases, goals and predicates."""
        resources: dict[str, Any] = {
            "compute": "ir_tensor_rate", "scalar": "ir_scalar_rate",
            "memory": "bandwidth", "dispatch": {"seconds_per_unit": "tau_graph"},
        }
        stages: list[dict[str, Any]] = []
        origins: list[tuple[str, str]] = []
        metrics: dict[str, Any] = {}
        if self.subject.model.shape is not None:
            for phase in ("prefill", "decode") if self.gen_len else ("prefill",):
                name: str = "ir_" + phase
                demand: dict[str, str] = {
                    "compute": name + "_tensor",
                    "scalar": name + "_scalar",
                    "memory": name + "_traffic",
                    "dispatch": name + "_launches",
                }
                # The integrated decode time accounts for resource switches
                # as the KV grows. Taking the maximum after summing demands
                # alone would lose the boundaries between sequential steps.
                floor: str = (
                    "(ir_prefill_tensor + ir_unpack_flops) / ir_tensor_rate"
                    if phase == "prefill" else "ir_decode_seconds"
                )
                stages.append({
                    "name": name, "demand": demand, "latency": floor,
                    "after": ["ir_prefill"] if phase == "decode" else [],
                })
                origins.append((name, phase))
            metrics.update(
                ir_flops="ir_prefill_tensor + ir_prefill_scalar + ir_decode_tensor + ir_decode_scalar",
                ir_traffic_bytes="ir_prefill_traffic + ir_decode_traffic",
                ir_resident_bytes="ir_weights", ir_peak_bytes="ir_weights + ir_cache",
                           ir_cache_bytes="ir_cache", ir_unpack_equivalent_flops="ir_unpack_flops")
        else:
            sites: list[dict[str, Any]] = self.subject.sites(
                batch_size=self.batch_size, prompt_len=self.prompt_len, context_len=self.context_len
            )
            work: dict[str, float] = self.subject.graph.work({
                "B": float(self.batch_size), "T": float(self.prompt_len),
                "S": float(self.context_len or self.prompt_len),
            })
            for site in sites:
                name = f"ir_{site['id']}"
                traffic: float = site["activation_traffic"] + site["buffer_reads"]
                stages.append({
                    "name": name,
                    "after": [f"ir_{parent}" for parent in site["parents"]],
                    "demand": {
                        "compute": site["tensor_flops"],
                        "scalar": site["scalar_flops"],
                        "memory": f"{site['weight_reads']} * ir_weight_bytes + {traffic} * activation_bytes",
                        "dispatch": site["visits"],
                    },
                })
                origins.append((name, site["name"]))
            metrics.update(
                ir_flops=work["tensor_flops"] + work["scalar_flops"],
                ir_traffic_bytes=f"{work['weight_reads']} * ir_weight_bytes + {work['activation_traffic'] + work['buffer_reads']} * activation_bytes",
                ir_resident_bytes=f"{work['parameters']} * ir_weight_bytes + {work['buffers']} * activation_bytes",
                ir_peak_bytes=f"ir_resident_bytes + {work['peak_activations']} * activation_bytes",
            )

        parents: set[str] = {node for stage in stages for node in stage["after"]}
        leaves: list[str] = [stage["name"] for stage in stages if stage["name"] not in parents]
        stages.append({"name": "ir_done", "after": leaves, "latency": 0.})
        extra: Any = data.get("stages", ())
        if not isinstance(extra, (tuple,list)):
            raise ConfigError("program.stages: expected an array")
        output: dict[str, Any] = {
            "name": self.subject.name, **data,
            "stages": [*stages, *extra],
        }
        for key, generated in (
            ("resources", resources), ("metrics", metrics),
            ("constraints", {"ir_capacity": "ir_peak_bytes <= usable_vram_bytes"}),
        ):
            custom: Table = table(data.get(key, {}), key)
            overlap: set[str] = set(custom).intersection(generated)
            if overlap:
                raise ConfigError(f"program.{key}: already supplied by semantic lowering: {sorted(overlap)}")
            output[key] = {**generated, **custom}
        return output, tuple(origins)
