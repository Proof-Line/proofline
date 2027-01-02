"""Read embeddable runtime predicates without importing their Torch modules."""

from __future__ import annotations

import ast
from collections.abc import Mapping
from functools import cache
from importlib.resources import files
from pathlib import Path


def inline_imports(path: Path, sources: Mapping[str, Path]) -> str:
    """Bundle a local entry with explicit Torch/stdlib-only leaf dependencies.

    Read code, not live module objects: exporting must work without Torch.
    Imports refer to the original names, so no alias rewriting is needed.
    """
    body = path.read_text(encoding="utf-8")
    lines = body.splitlines(keepends=True)
    for node in reversed(ast.parse(body).body):
        if not isinstance(node, ast.ImportFrom):
            continue
        name = "." * node.level + (node.module or "")
        if name in sources:
            if any(item.asname for item in node.names):
                raise ValueError(f"Cannot inline an aliased import from {name}")
            lines[node.lineno - 1 : node.end_lineno] = [
                sources[name].read_text(encoding="utf-8")
            ]
        elif node.level or name.startswith("proofline"):
            raise ValueError(f"Unexpected dependency in {path.name}: {name}")
    return "".join(lines)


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
