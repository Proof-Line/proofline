"""Tensor ports shared by standalone launchers and the stitched program."""

from __future__ import annotations

from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from typing import Any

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


def tensor_parameters(ports: Sequence[TensorPort]) -> list[str]:
    return [f"{port.name}: torch.Tensor" for port in ports]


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
