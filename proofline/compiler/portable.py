"""Read embeddable runtime predicates without importing their Torch modules."""

from __future__ import annotations

import ast
from functools import cache
from importlib.resources import files


@cache
def portable_helpers(package: str, filename: str) -> dict[str, str]:
    """Return ordinary top-level _pl_ helpers in definition order."""
    text = files(package).joinpath(filename).read_text(encoding="utf-8")
    lines = text.splitlines(keepends=True)
    return {
        node.name: "".join(lines[node.lineno - 1 : node.end_lineno]).rstrip()
        for node in ast.parse(text).body
        if isinstance(node, ast.FunctionDef) and node.name.startswith("_pl_")
    }
