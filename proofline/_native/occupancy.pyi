class Limits:
    def __init__(
        self,
        warp_size: int,
        max_warps: int,
        max_ctas: int,
        max_threads: int,
        max_registers_per_thread: int,
        max_registers_per_cta: int,
        register_words: int,
        partitions: int,
        register_quantum: int,
        smem_quantum: int,
        smem_reservation: int,
        smem_per_cta: float,
        smem_per_sm: float,
        supported: bool,
    ) -> None: ...
    @property
    def warp_size(self) -> int: ...
    @property
    def max_warps(self) -> int: ...
    @property
    def max_ctas(self) -> int: ...
    @property
    def max_threads(self) -> int: ...
    @property
    def max_registers_per_thread(self) -> int: ...
    @property
    def max_registers_per_cta(self) -> int: ...
    @property
    def register_words(self) -> int: ...
    @property
    def partitions(self) -> int: ...
    @property
    def register_quantum(self) -> int: ...
    @property
    def smem_quantum(self) -> int: ...
    @property
    def smem_reservation(self) -> int: ...
    @property
    def smem_per_cta(self) -> float: ...
    @property
    def smem_per_sm(self) -> float: ...
    @property
    def supported(self) -> bool: ...

class Capacity:
    @property
    def warps(self) -> int: ...
    @property
    def shared_bytes(self) -> int: ...
    @property
    def supported(self) -> bool: ...

def capacity(limits: Limits, resident_ctas: int = 1) -> Capacity: ...
def register_capacity(
    limits: Limits,
    warps: int,
    resident_ctas: int = 1,
    max_quantized_registers: int | None = None,
) -> int | None: ...
def allocated_registers(per_thread: int, warp_size: int, quantum: int, /) -> int: ...
def evaluate(
    limits: Limits, registers: int, threads: int, smem_bytes: float, /
) -> tuple[
    int,
    int,
    int,
    int,
    int,
    int,
    int,
    int,
    int,
    int,
    float,
    bool,
    bool,
    bool,
    bool,
    list[str],
]: ...
def inflight(
    bytes: float, bandwidth: float, latency_seconds: float, active_sms: int, /
) -> tuple[float, float, float, bool]: ...
