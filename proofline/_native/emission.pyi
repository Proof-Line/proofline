from collections.abc import Sequence
from enum import Enum
from typing import Any

from .codegen import Guard, KernelSpec
from .constraints import ConstraintIR

class Backend(Enum):
    TRITON = ...
    CUDA = ...

class KernelProgram:
    def __init__(
        self,
        family: str,
        input_count: int,
        program: Sequence[tuple[str, Sequence[int], float | None]],
        epsilon: float | None = None,
        transpose_b: bool = False,
        bias: bool = False,
        broadcast_inputs: Sequence[int] = (),
        normalized_shape: Sequence[int] = (),
        weight: bool = False,
        approx_sfu: bool = False,
        dynamic_axes: int = 1,
    ) -> None: ...
    def spec(self, backend: str, dtype: str, semantics: str) -> KernelSpec: ...

class KernelArtifact:
    @property
    def guard(self) -> Guard: ...
    @property
    def source(self) -> str: ...

def parse_backend(name: str) -> Backend: ...
def supports_autograd(program: KernelProgram) -> bool: ...
def kernel_preamble(backend: Backend) -> str: ...
def triton_product_candidates(
    program: KernelProgram,
    target: ConstraintIR,
    dtype: str,
    m: int,
    n: int,
    k: int,
    *,
    lhs_panels: int = 1,
) -> list[dict[str, Any]]: ...
def emit_launcher(program: KernelProgram, backend: Backend, name: str) -> str: ...
def emit_autograd_launcher(
    program: KernelProgram, key: str, dynamic_epsilon: bool = False
) -> str: ...
def emit_kernel(
    program: KernelProgram,
    backend: Backend,
    dtype: str,
    semantics: str,
    shape: Sequence[int] = (),
) -> KernelArtifact: ...
