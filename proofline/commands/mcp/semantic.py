"""Inline semantic programs and linkage facts shared by the MCP adapters."""

from __future__ import annotations

from typing import TYPE_CHECKING, Any

from proofline.commands.mcp.arguments import _opt_nonempty_str
from proofline.commands.mcp.schema import _ns

if TYPE_CHECKING:
    from proofline.host.ir import SemanticInput

IMAGE: dict[str, Any] = {
    "type": "object",
    "description": "Inline Semantic IR from proofline source compile --json or its program member",
    "anyOf": [
        {"properties": {"schema": {"const": "proofline.source.v1"}},
         "required": ["schema", "program", "files", "classes", "diagnostics"]},
        {"required": ["models", "functions"], "not": {"required": ["schema"]}},
    ],
}


def fields(key: str = "target", *, optional: bool = False) -> dict[str, Any]:
    """An existing selector can also be inline. A new ir field is image-only."""
    return {
        key: IMAGE if optional else {"anyOf": [_ns(), IMAGE]},
        "entry": _ns("Select a model or function in a saved program"),
        "inputs": {"type": "object", "description": "Tensor input names to shapes or typed shapes"},
        "members": {"type": "object", "description": "Model members to shapes or typed shapes"},
        "bindings": {"type": "object", "description": "Symbolic dimensions or constructor bindings"},
    }


def read(args: dict[str, Any], key: str = "target") -> SemanticInput | None:
    if key not in args or (isinstance(args[key], str) and key != "ir"):
        if any(k in args for k in ("entry", "inputs", "members", "bindings")):
            raise ValueError("Semantic entry and bindings require an inline Semantic IR")
        return None
    if not isinstance(args[key], dict):
        raise ValueError(f"{key} must be an inline Semantic IR object")
    for field in ("inputs", "members", "bindings"):
        if field in args and not isinstance(args[field], dict):
            raise ValueError(f"{field} must be an object")
    from proofline.host.ir import SemanticInput

    return SemanticInput(
        args[key], entry=_opt_nonempty_str(args, "entry") or "",
        inputs=args.get("inputs"), members=args.get("members"), bindings=args.get("bindings"),
    )
