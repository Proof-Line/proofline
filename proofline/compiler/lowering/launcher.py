"""Tensor ports shared by standalone launchers and the stitched program."""

from __future__ import annotations

from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from functools import cache
from typing import Any

from proofline.compiler.portable import portable_helpers
from proofline.hardware.constraints import ConstraintIR

from .patterns import _node_tensor_meta


@dataclass(frozen=True, slots=True)
class TensorPort:
    """A launcher argument reads either a graph value or a named state slot."""

    name: str
    shape: tuple[int, ...]
    node: Any = None
    target: str | None = None

    @classmethod
    def value(cls, name: str, node: Any) -> TensorPort:
        shape, _ = _node_tensor_meta(node)
        if shape is None:
            raise ValueError(f"Missing shape for launcher operand {name!r}")
        return cls(name, shape, node=node)

    @classmethod
    def bound(
        cls, name: str, operation: Mapping[str, Any], state_shape: tuple[int, ...]
    ) -> TensorPort:
        target = operation[f"{name}_target"]
        if target is not None:
            return cls(name, state_shape, target=target)
        return cls.value(name, operation[f"{name}_node"])

    def argument(self, names: Mapping[Any, str]) -> str:
        if self.target is not None:
            return f"_get_attr(model, {self.target!r})"
        return names[self.node]


VECTOR_DTYPES = ("torch.float16", "torch.bfloat16", "torch.float32")


def _pl_dense_strides(shape: tuple[int, ...], strides: tuple[int, ...]) -> bool:
    # is_contiguous() ignores singleton strides, which a vector operation
    # can preserve in its result. A dense slice can start at a nonzero offset.
    stride = 1
    for extent, actual in zip(reversed(shape), reversed(strides), strict=True):
        if actual != stride:
            return False
        stride *= max(1, extent)
    return True


@cache
def guard_source() -> str:
    """Share the source compiler's guard against AD, autocast and overrides."""
    dispatch = portable_helpers("proofline.compiler.specialization", "_dispatch.py")
    runtime = portable_helpers(__package__, "_runtime.py")
    return (
        "\n\n\n".join(
            (
                "import os\n_pl_torch = torch",
                dispatch["_pl_execution_mode"],
                portable_helpers(__package__, "launcher.py")["_pl_dense_strides"],
                runtime["_pl_dense_operand"],
                runtime["_pl_launchable"],
            )
        )
        + "\n\n\n"
    )


def emit_launcher(
    name: str,
    ports: Sequence[TensorPort],
    body: Sequence[str],
    target: ConstraintIR,
    *,
    dtypes: Sequence[str] = VECTOR_DTYPES,
    options: Sequence[str] = (),
) -> str:
    """A standalone call rejects an ABI miss; a stitched caller can defer."""
    parameters = [f"{port.name}: torch.Tensor" for port in ports]
    parameters.extend(options)
    parameters.append("*, _defer: bool = False")
    values = ", ".join(port.name for port in ports)
    shapes = tuple(port.shape for port in ports)
    vendor = target.architecture_facts()["vendor"]
    lines = [
        f"def {name}({', '.join(parameters)}):",
        f"    if not _pl_launchable({shapes!r}, {tuple(dtypes)!r}, {vendor!r}, {values}):",
        "        if _defer:",
        "            return None",
        f"        raise ValueError('Outside the launch domain for {name}')",
        *body,
    ]
    return "\n".join(lines) + "\n"


def epilogue_inputs(
    steps: Sequence[Mapping[str, Any]],
) -> tuple[list[tuple[Any, str, str]], dict[Any, tuple[str, str]]]:
    """Use one pointer for all reads of the same external value, in first-use order."""
    by_node: dict[Any, tuple[str, str]] = {}
    for step in steps:
        node = step["ext_node"]
        if node is not None and node not in by_node:
            by_node[node] = (f"ep{len(by_node)}", step["ext_bcast"])
    return [(n, kind, name) for n, (name, kind) in by_node.items()], by_node
