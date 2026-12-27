from collections.abc import Mapping, Sequence
from typing import ClassVar

from proofline.graph.ir import OpNode
from proofline.hardware.memory_tier import MemoryTier

class Phase:
    FORWARD: ClassVar[Phase]
    TRAIN_STORE: ClassVar[Phase]
    TRAIN_REMAT: ClassVar[Phase]
    PERSISTENT_FORWARD: ClassVar[Phase]
    PERSISTENT_TRAIN: ClassVar[Phase]

class CacheRegime:
    COLD: ClassVar[CacheRegime]
    WARM: ClassVar[CacheRegime]

class Machine:
    def __init__(
        self,
        throughput: float,
        bandwidth: float,
        step_seconds: float,
        dispatch_seconds: float,
        memory_tiers: Sequence[MemoryTier | Mapping[str, object]] | None = ...,
        cache_regime: CacheRegime | str | None = ...,
        allow_peer_bypass: bool = ...,
    ) -> None: ...

class TierEstimate:
    level_name: str
    compulsory_bytes: float
    hk_bytes: float
    traffic_bytes: float
    bandwidth_bps: float
    seconds: float

class Estimate:
    forward_work: float
    backward_work: float
    forward_steps: float
    backward_steps: float
    forward_floor: float
    forward_stages: float
    forward_eager: float
    work: float
    steps: float
    compulsory: float
    minimum_io: float
    stage_traffic: float
    floor: float
    stages: float
    compute_seconds: float
    memory_seconds: float
    tiled_seconds: float
    serial_seconds: float
    preferred_recomputations: int
    tiers: list[TierEstimate]
    binding_tier: str

class Plan:
    def __init__(
        self,
        nodes: Sequence[OpNode],
        inputs: float,
        parameters: float,
        outputs: float,
        weight_scale: float = ...,
        activation_scale: float = ...,
        parameter_reads: Sequence[float] = ...,
        diff_inputs: float | None = ...,
        trainable_parameters: float | None = ...,
        diff_outputs: float | None = ...,
    ) -> None: ...
    def evaluate(self, machine: Machine, phase: Phase) -> Estimate: ...
    def sweep(self, machines: Sequence[Machine], phase: Phase) -> list[Estimate]: ...

def gemm_io(
    m: float, n: float, k: float, batch: float, b_elem: float, compulsory_q: float, sm_sram_bytes: float
) -> float: ...
def sdpa_io(
    b_heads: float,
    n_q: float,
    n_kv: float,
    d: float,
    b_elem: float,
    compulsory_q: float,
    sm_sram_bytes: float,
    is_causal: bool = ...,
) -> float: ...
