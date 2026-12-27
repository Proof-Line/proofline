"""A single physical system image for distributed training and inference."""

from __future__ import annotations

import hashlib
import json
from collections.abc import Callable, Iterator, Mapping
from contextlib import contextmanager
from dataclasses import asdict, dataclass, field, fields, replace
from functools import lru_cache
from pathlib import Path
from typing import Any, cast

from proofline.config import (
    Configuration,
    catalog,
    current_config,
    effective_settings,
    settings,
    to_plain,
    use_config,
)
from proofline.config.documents import Source
from proofline.fleet import profiles
from proofline.fleet.interconnect import InterconnectSpec
from proofline.fleet.profiles import (
    ClusterReliabilitySpec,
    ClusterStorageSpec,
    ClusterTopologySpec,
)
from proofline.hardware.constraints import ConstraintIR, compile_constraints
from proofline.hardware.devices import GPU, DeviceSelection
from proofline.host.documents import read_json

_SCHEMA = "proofline.system.v1"
# The legacy record carries two decisions alongside observed failure rates.
# Exclude these from structural identity, and supply them at query time.
_CHECKPOINT: dict[str, Any] = {
    "checkpoint_mode": "async_local_nvme",
    "checkpoint_interval_min": None,
}


def _wire() -> profiles.Wire:
    return cast(profiles.Wire, profiles._POLICY["wire"])


def _canonical(value: Any) -> Any:
    # TOML and JSON can represent the same hardware rate as 1, 1.0 or 1e0.
    if isinstance(value, float) and value.is_integer():
        return int(value)
    if isinstance(value, dict):
        return {key: _canonical(v) for key, v in value.items()}
    if isinstance(value, list):
        return [_canonical(v) for v in value]
    return value


def _row(document: Mapping[str, Any], key: str, record: type[Any]) -> dict[str, Any]:
    # Even optional constructor defaults must be present in a detached image:
    # consulting the reader's catalog would silently change its environment.
    row: Any = document.get(key)
    if not isinstance(row, Mapping):
        raise TypeError(f"system.{key}: expected an object")
    expected: set[str] = {f.name for f in fields(record) if f.init}
    if key == "reliability":
        expected.difference_update(_CHECKPOINT)
    if missing := expected.difference(row):
        raise ValueError(f"system.{key}: missing fields {sorted(missing)}")
    if extras := set(row).difference(expected):
        raise ValueError(f"system.{key}: unknown fields {sorted(extras)}")
    return dict(row)


@lru_cache(maxsize=256)
def _revision(site: SystemIR) -> str:
    # Repeated studies bind the same immutable facts even across distinct
    # tariff and world-size queries. Cache only the diagnostic label.
    physical: dict[str, Any] = site._facts()
    physical["device"] = site.device.revision()
    # Labels and the original equipment suggestion are provenance only.
    for key in ("name", "default_gpu"):
        del physical["topology"][key]
    del physical["storage"]["name"]
    payload: str = json.dumps(
        _canonical(physical), sort_keys=True, separators=(",", ":"), allow_nan=False
    )
    return "system-v1:" + hashlib.sha256(payload.encode()).hexdigest()


@dataclass(frozen=True, slots=True)
class SystemIR:
    """Resolved device, interconnect, storage and physical failure assumptions.

    Device count, hourly prices, checkpoint schedule, serving requests and
    placement search belong to the query. Use resolve_reliability() when
    preparing a training study.
    """

    device: ConstraintIR
    topology: ClusterTopologySpec
    storage: ClusterStorageSpec
    reliability: ClusterReliabilitySpec
    latency: profiles.Latency = field(default_factory=profiles.latency)
    wire: profiles.Wire = field(default_factory=_wire)

    def __post_init__(self) -> None:
        if not isinstance(self.device, ConstraintIR):
            raise TypeError("system.device must be a ConstraintIR")
        object.__setattr__(
            self, "reliability", replace(self.reliability, **_CHECKPOINT)
        )

    def _facts(self) -> dict[str, Any]:
        reliability: dict[str, Any] = asdict(self.reliability)
        for key in _CHECKPOINT:
            del reliability[key]
        return {
            "schema": _SCHEMA,
            "topology": asdict(self.topology),
            "storage": asdict(self.storage),
            "reliability": reliability,
            "latency": to_plain(asdict(self.latency)),
            "wire": asdict(self.wire),
        }

    def revision(self) -> str:
        return _revision(self)

    def to_dict(self) -> dict[str, Any]:
        return {
            **self._facts(),
            "device": self.device.to_dict(),
            "revision": self.revision(),
        }

    @classmethod
    def from_dict(cls, document: Mapping[str, Any]) -> SystemIR:
        if not isinstance(document, Mapping) or document.get("schema") != _SCHEMA:
            raise ValueError(f"Expected a {_SCHEMA} document")
        raw: Any = document.get("device")
        if not isinstance(raw, dict):
            raise TypeError("system.device: expected a Constraint IR document")
        device: ConstraintIR = ConstraintIR.from_dict(raw)
        latency: dict[str, Any] = _row(document, "latency", profiles.Latency)
        for axis in ("cpu", "gpu", "tpu"):
            if isinstance(latency[axis], list):
                latency[axis] = tuple(latency[axis])
        wire: dict[str, Any] = _row(document, "wire", profiles.Wire)
        result: SystemIR = cls(
            device,
            ClusterTopologySpec(**_row(document, "topology", ClusterTopologySpec)),
            ClusterStorageSpec(**_row(document, "storage", ClusterStorageSpec)),
            ClusterReliabilitySpec(
                **_row(document, "reliability", ClusterReliabilitySpec), **_CHECKPOINT
            ),
            cast(profiles.Latency, profiles._decode_policy("latency", latency)),
            cast(profiles.Wire, profiles._decode_policy("wire", wire)),
        )
        if document.get("revision") != result.revision():
            raise ValueError("system.revision does not match the physical system")
        return result

    def interconnect(self, world_size: int) -> InterconnectSpec:
        """Project the site's tiers onto the parallel solver's two-level fabric.

        The local collective domain may span physical hosts (NVL72).
        Use the outermost traversed tier for its single striped uplink.
        """
        topo: ClusterTopologySpec = self.topology
        with self.bind():
            leaf, spine, spine_alpha = profiles.network(topo).rates(settings("fleet")["collective_load"])
        cross_leaf: bool = world_size > topo.leaf_radix_gpus
        tech: str = topo.scale_up_tech.lower()
        if "nvswitch" in tech:
            tech = "nvswitch"
        elif "ici" in tech and "torus" in tech:
            tech = "ici_torus"
        elif "pcie" in tech:
            tech = "pcie_p2p"
        return InterconnectSpec(
            name=topo.name,
            topology=tech,
            bw_uni_gbs=topo.scale_up_bw_uni_gbs,
            alpha_fabric_us=topo.scale_up_alpha_us,
            alpha_barrier_us=topo.scale_up_barrier_us,
            supports_multicast=topo.scale_up_multicast,
            supports_symmetric_mem=topo.scale_up_symmem,
            comm_sms_standard=topo.comm_sms_scale_out,
            comm_sms_symmetric=topo.comm_sms_scale_up,
            inter_node_bw_uni_gbs=spine if cross_leaf else leaf,
            inter_node_alpha_us=spine_alpha if cross_leaf else topo.leaf_alpha_us,
            ranks_per_node=topo.scale_up_domain_size,
        )

    def resolve_reliability(self, **overrides: Any) -> ClusterReliabilitySpec:
        """Bind the caller's checkpoint policy to the saved failure process."""
        selected: Mapping[str, Any] = catalog("reliability")["default"]
        policy: dict[str, Any] = {key: selected[key] for key in _CHECKPOINT}
        return replace(self.reliability, **(policy | overrides))

    @contextmanager
    def bind(self) -> Iterator[Configuration]:
        """Supply the network response and latency constants to existing estimators."""
        configuration: Configuration = current_config().memoize(_bindings)(
            self.wire, self.latency
        )
        with use_config(configuration):
            yield configuration


def _bindings() -> Callable[[profiles.Wire, profiles.Latency], Configuration]:
    parent: Configuration = current_config()

    @lru_cache(maxsize=32)
    def bind(wire: profiles.Wire, latency: profiles.Latency) -> Configuration:
        fleet: dict[str, Any] = dict(parent.catalog("fleet"))
        if fleet["wire"] == asdict(wire) and fleet["latency"] == asdict(latency):
            return parent
        fleet.update(wire=asdict(wire), latency=asdict(latency))
        return parent.bind_catalog("fleet", fleet, source=_SCHEMA)

    return bind


def compile_system(
    gpu: str | Path | GPU | DeviceSelection | ConstraintIR | None = None,
    *,
    topology: ClusterTopologySpec | str | None = None,
    storage: ClusterStorageSpec | str | None = None,
    reliability: ClusterReliabilitySpec | str | None = None,
    config: Configuration | Source | None = None,
) -> SystemIR:
    """Resolve the same cluster routing rules as a live fleet study, once."""
    if config is not None:
        with use_config(config):
            return compile_system(
                gpu, topology=topology, storage=storage, reliability=reliability
            )
    device: ConstraintIR = compile_constraints(
        effective_settings("cluster")["gpu"] if gpu is None else gpu
    )
    if isinstance(reliability, str):
        try:
            reliability = profiles.CLUSTER_RELIABILITY_PRESETS[reliability]
        except KeyError as exc:
            raise ValueError(f"unknown cluster reliability {reliability!r}") from exc
    return SystemIR(
        device,
        profiles.infer_cluster_topology(DeviceSelection.resolve(device).gpu, topology),
        profiles.infer_cluster_storage(storage),
        reliability if reliability is not None else profiles.default_reliability(),
    )


def read_environment(document: Mapping[str, Any]) -> SystemIR | ConstraintIR:
    """Decode either physical envelope; a malformed system never becomes a device."""
    if not isinstance(document, Mapping):
        raise TypeError("Expected a physical environment JSON object")
    if document.get("schema") == _SCHEMA:
        return SystemIR.from_dict(document)
    return ConstraintIR.from_dict(dict(document))


def load_environment(path: str | Path) -> SystemIR | ConstraintIR:
    document: object = read_json(Path(path))
    if not isinstance(document, dict):
        raise TypeError(f"{path}: expected a physical environment JSON object")
    try:
        return read_environment(document)
    except (KeyError, TypeError, ValueError, OverflowError, RuntimeError) as exc:
        raise ValueError(f"{path}: {exc}") from exc


def load_system(path: str | Path) -> SystemIR:
    environment: SystemIR | ConstraintIR = load_environment(path)
    if not isinstance(environment, SystemIR):
        raise TypeError(f"{path}: expected a {_SCHEMA} document")
    return environment
