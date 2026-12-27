"""Bind one portable semantic entry to one independently reusable cluster target."""

from __future__ import annotations

from collections.abc import Iterator, Mapping
from contextlib import contextmanager, nullcontext
from dataclasses import dataclass, replace
from pathlib import Path
from typing import TYPE_CHECKING, Any, TypeAlias

from proofline._native import fleet as kernel
from proofline._native import serving_ir
from proofline._utils import strict_int
from proofline.config import effective_settings, settings
from proofline.fleet import profiles
from proofline.fleet.system import SystemIR, load_environment, read_environment
from proofline.hardware.constraints import ConstraintIR
from proofline.hardware.devices import GPU, DeviceSelection
from proofline.host.ir import SemanticInput, physical
from proofline.serving.ir import ServingInput, resolve_serving_model
from proofline.serving.models import LLMConfig
from proofline.serving.quantization import LLMQuantSpec, native_encoding

if TYPE_CHECKING:
    from proofline._native import cluster_ir

ClusterModel: TypeAlias = SemanticInput | ServingInput

ClusterTarget: TypeAlias = (
    GPU | DeviceSelection | str | Path | ConstraintIR | SystemIR | Mapping[str, Any] | None
)

_GIB: float = float(1024**3)
_MIB: float = float(1024**2)


@dataclass(frozen=True, slots=True)
class ClusterInputs:
    """The selected entry and physical facts after applying per-call overrides."""

    model: serving_ir.Model
    gpu: GPU
    constraints: ConstraintIR
    topology: profiles.ClusterTopologySpec
    storage: profiles.ClusterStorageSpec
    reliability: profiles.ClusterReliabilitySpec
    hourly_usd: float
    identity: dict[str, str]
    count: int

    def world_size(self, requested: int | None, *, serving: bool = False) -> int:
        if requested is None:
            if self.count > 1:
                return self.count
            requested = (
                settings("fleet")["serve_world_size"]
                if serving
                else settings("cluster")["world_size"]
            )
        ranks: int = strict_int(requested, "world_size", min_val=1)
        if self.count > 1 and ranks != self.count:
            raise ValueError(f"world_size={ranks} conflicts with fleet of {self.count} devices")
        return ranks

    def project(self, quant: LLMQuantSpec, reserve_gib: float) -> cluster_ir.Projection:
        from proofline._native import cluster_ir

        return cluster_ir.project(
            self.model,
            self.constraints,
            native_encoding(quant),
            reserve_gib,
            profiles.training().min_host_gbs,
        )


@contextmanager
def bind_cluster(
    model: ClusterModel,
    target: ClusterTarget,
    *,
    topology: profiles.ClusterTopologySpec | str | None = None,
    storage: profiles.ClusterStorageSpec | str | None = None,
    reliability: profiles.ClusterReliabilitySpec | None = None,
    hourly_usd: float | None = None,
    jitter: float | None = None,
) -> Iterator[ClusterInputs]:
    """Resolve the semantic closure once; use the same environment for prices and reports."""

    subject: SemanticInput | None = None
    prepared: serving_ir.Model
    if isinstance(model, (Mapping, Path, SemanticInput)):
        subject = SemanticInput.coerce(model)
        prepared = subject.model
    else:
        prepared = resolve_serving_model(
            model, online=False, entry="", inputs=None, members=None, bindings=None
        )
    environment: SystemIR | ConstraintIR | str | GPU | DeviceSelection | None
    if isinstance(target, Mapping):
        environment = read_environment(target)
    elif isinstance(target, Path):
        environment = load_environment(target)
    else:
        environment = target
    if environment is None:
        environment = effective_settings("cluster")["gpu"]
    system: SystemIR | None = environment if isinstance(environment, SystemIR) else None
    selector: ConstraintIR | str | GPU | DeviceSelection | None = (
        environment.device if isinstance(environment, SystemIR) else environment
    )
    with (
        physical(selector, hourly_usd=hourly_usd) as machine,
        system.bind() if system is not None else nullcontext(),
    ):
        topo = (
            system.topology
            if system is not None and topology is None
            else profiles.infer_cluster_topology(machine.gpu, topology)
        )
        store = (
            system.storage
            if system is not None and storage is None
            else profiles.infer_cluster_storage(storage)
        )
        reliability = reliability or (
            system.resolve_reliability() if system is not None else profiles.default_reliability()
        )
        if jitter is not None:
            reliability = replace(reliability, rank_jitter_cv=jitter)
        identity: dict[str, str] = {}
        if isinstance(environment, (ConstraintIR, SystemIR)) or not isinstance(
            model, (str, LLMConfig)
        ):
            identity.update(machine.identity(subject))
            # The revision describes the effective system, including explicit
            # overrides. Prices, checkpoint schedules and world size stay free.
            effective: SystemIR = SystemIR(machine.constraints, topo, store, reliability)
            identity.update(system_revision=effective.revision(), semantic_kind=prepared.kind)
        yield ClusterInputs(
            prepared,
            machine.gpu,
            machine.constraints,
            topo,
            store,
            reliability,
            machine.hourly_usd,
            identity,
            machine.count,
        )


_TIER_NAMES: tuple[str, ...] = ("scale_up", "leaf_rail", "spine_clos")
_TIER_LABELS: tuple[tuple[str, ...], ...] = tuple(
    tuple(label for bit, label in enumerate(_TIER_NAMES) if flags & (1 << bit)) or ("none",)
    for flags in range(1 << len(_TIER_NAMES))
)


def tiers(summary: kernel.Collective) -> list[str]:
    return list(_TIER_LABELS[summary.tiers])
