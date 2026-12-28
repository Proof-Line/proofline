"""MCP physical targets: a selector or an inline resolved environment."""

from __future__ import annotations

from collections.abc import Callable, Iterator
from contextlib import contextmanager
from typing import TYPE_CHECKING, Any, TypeVar, overload

from proofline.commands.mcp.arguments import _req_nonempty_str

if TYPE_CHECKING:
    from proofline.hardware.constraints import ConstraintIR
    from proofline.hardware.devices import GPU

# The envelope identifies the wire type. The native reader owns its fields,
# units, version check and revision validation, just as for --constraints.
CONSTRAINTS: dict[str, Any] = {
    "type": "object",
    "description": (
        "Inline physical environment from proofline constraints --json or "
        "ConstraintIR.to_dict(). Omit gpu when supplying this object."
    ),
    "properties": {"schema": {"const": "proofline.constraints.v1"}},
    "required": ["schema"],
}
ENVIRONMENT: dict[str, Any] = {
    "description": "Inline single-device or cluster system Constraint IR",
    "anyOf": [
        CONSTRAINTS,
        {
            "type": "object",
            "properties": {"schema": {"const": "proofline.system.v1"}},
            "required": ["schema"],
        },
    ],
}
EXCLUSIVE_TARGET: dict[str, Any] = {"not": {"required": ["gpu", "constraints"]}}


_Environment = TypeVar("_Environment")


@overload
def selector(args: dict[str, Any], default: str) -> str | ConstraintIR: ...


@overload
def selector(
    args: dict[str, Any],
    default: str,
    *,
    loader: Callable[[dict[str, Any]], _Environment],
) -> str | _Environment: ...


def selector(
    args: dict[str, Any],
    default: str,
    *,
    loader: Callable[[dict[str, Any]], _Environment] | None = None,
) -> str | ConstraintIR | _Environment:
    if "constraints" not in args:
        return _req_nonempty_str(args, "gpu", default)
    if "gpu" in args:
        raise ValueError("Supply either gpu or constraints, not both")
    document: object = args["constraints"]
    if not isinstance(document, dict):
        raise TypeError("constraints must be an inline Constraint IR JSON object")
    if loader is not None:
        return loader(document)
    from proofline.hardware.constraints import ConstraintIR

    return ConstraintIR.from_dict(document)


@contextmanager
def device(
    args: dict[str, Any], default: str, command: str
) -> Iterator[GPU | ConstraintIR]:
    """Bind detached format rules before decoding model inputs or dispatching a kernel."""
    target: str | ConstraintIR = selector(args, default)
    if isinstance(target, str):
        from proofline.host.analysis import _parse_single_gpu_spec

        yield _parse_single_gpu_spec(target, command=command)
        return

    from proofline.config import use_config
    from proofline.hardware.constraints import host_configuration

    with use_config(host_configuration(target)):
        yield target
