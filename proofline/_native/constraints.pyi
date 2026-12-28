from typing import Any, TypedDict

from proofline._native.capability import EffectiveArchitecture
from proofline._native.occupancy import Capacity, Limits
from proofline._native.profile import ResourceProfile
from proofline.hardware.arch_specs import ArchCapability

class LaunchAssessment(TypedDict):
    threads: int
    registers: int
    shared_bytes: float
    supported: bool
    feasible: bool | None
    warps_per_cta: int
    allocated_smem: int
    allocated_registers_per_warp: int | None
    resident_ctas: int | None
    occupancy_pct: float | None
    limiters: list[str]

class ConstraintIR:
    def residual(
        self,
        *,
        tensor: float,
        scalar: float,
        special: float,
        memory: float,
        cache: float,
        host: float,
        occupied_bytes: float,
        minimum_bytes: float,
        fallback_host_bandwidth: float,
        evict_cache: bool,
    ) -> ConstraintIR: ...
    @property
    def profile(self) -> ResourceProfile: ...
    @property
    def architecture(self) -> EffectiveArchitecture: ...
    @property
    def limits(self) -> Limits: ...
    @property
    def aliases(self) -> dict[str, str]: ...
    @property
    def layouts(self) -> dict[str, dict[str, Any]]: ...
    @property
    def arch(self) -> str: ...
    @property
    def fp16_accum_peak_mult(self) -> float: ...
    @property
    def tensor_memory_bytes(self) -> float: ...
    @property
    def format_overrides(self) -> tuple[tuple[str, float], ...]: ...
    def architecture_facts(self) -> dict[str, Any]: ...
    def device_facts(self) -> dict[str, Any]: ...
    def memory_tiers(
        self,
        include_host_spill: bool = False,
        unified_spill_bps: float = 7e9,
        usable_fraction: float = 1.0,
    ) -> list[dict[str, Any]]: ...
    def canonical_format(self, spelling: str, /) -> str: ...
    def capacity(self, resident_ctas: int = 1) -> Capacity: ...
    def register_capacity(
        self,
        warps: int,
        resident_ctas: int = 1,
        max_quantized_registers: int | None = None,
    ) -> int | None: ...
    def instruction(self, spelling: str, /) -> dict[str, Any]: ...
    def evaluate_launch(
        self, threads: int, registers: int, shared_bytes: float
    ) -> LaunchAssessment: ...
    def revision(self) -> str: ...
    def to_dict(self) -> dict[str, Any]: ...
    @staticmethod
    def from_dict(document: dict[str, Any], /) -> ConstraintIR: ...

def builtin_constraints(key: str, /) -> ConstraintIR: ...
def resolve(
    profile: ResourceProfile,
    native_architecture: EffectiveArchitecture,
    features: ArchCapability,
    aliases: dict[str, str],
    layouts: dict[str, tuple[float, str, bool, bool]],
    /,
) -> ConstraintIR: ...
