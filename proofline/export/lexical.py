"""Bind a lexical program to the source files and runtime state of a trusted call.

An observation describes one taken path. Editable source needs all branches.
Only shape and type facts cross into the program; the tensors and callable
stay with the host for runtime guards, checkpoint accounting and publication.
"""

from __future__ import annotations

import ast
import inspect
from collections.abc import Mapping
from dataclasses import dataclass
from pathlib import Path
from typing import Any, TypeAlias, cast

import torch
from torch import nn

from proofline.host.ir import SemanticInput
from proofline.host.source import source_root
from proofline.source import _parse, _run

from .capture import Captured, forward_path

Record: TypeAlias = dict[str, Any]
Image: TypeAlias = SemanticInput | Mapping[str, Any] | Path | str
Examples: TypeAlias = tuple[torch.Tensor | None, ...]


def _signature(module: nn.Module) -> tuple[str, ...]:
    return tuple(inspect.signature(module.forward).parameters)


def _tensor(value: torch.Tensor) -> Record:
    return {
        "shape": list(value.shape),
        "dtype": str(value.dtype).removeprefix("torch."),
    }


def _entry(unit: Captured, image: Record) -> str:
    name: str = type(unit.model).__qualname__
    owner: str = type(unit.model).forward.__qualname__.removesuffix(".forward")
    candidates: list[Record] = image["program"]["models"]
    for scope in dict.fromkeys((name, owner)):
        matches: list[str] = [
            row["symbol"] for row in candidates if row["symbol"].endswith("." + scope)
        ]
        if len(matches) == 1:
            return matches[0]
        if len(matches) > 1:
            file: Path | None = forward_path(unit.model)
            if file is not None:
                for row in candidates:
                    if (
                        row["symbol"] in matches
                        and (source_root(unit.path) / row["location"]["path"]).resolve()
                        == file
                    ):
                        return row["symbol"]
    # A factory may return a framework primitive with no editable class
    # in the project. Its external dependency stays in the package manifest.
    return ""


def _parse_loaded(
    path: Path, classes: Mapping[str, nn.Module]
) -> tuple[str, ast.Module, str, bytes]:
    """Bind the framework names visible to a loaded class at its declaration.

    Static indexing deliberately treats imports across a conditional join
    as dynamic. A live callable resolves those globals by object identity.
    Feed the importer these facts at a zero-width location; neither source
    text nor published offsets change, and no user expression is evaluated.
    """
    parsed = _parse(path)
    if not classes:
        return parsed
    aliases: dict[str, dict[str, str]] = {}
    modules: dict[int, str] = {
        id(torch): "torch",
        id(nn): "torch.nn",
        id(nn.functional): "torch.nn.functional",
    }
    for scope, model in classes.items():
        fn: Any = inspect.unwrap(type(model).forward)
        namespace: Record = getattr(fn, "__globals__", {})
        names: dict[str, str] = {
            key: modules[id(value)]
            for key, value in namespace.items()
            if id(value) in modules and key.isidentifier()
        }
        if names:
            aliases[scope.partition(".")[0]] = names
    tree: ast.Module = parsed[1]
    body: list[ast.stmt] = []
    for node in tree.body:
        if (
            isinstance(node, (ast.ClassDef, ast.FunctionDef, ast.AsyncFunctionDef))
            and node.name in aliases
        ):
            binding = ast.Import(
                names=[
                    ast.alias(name=module, asname=name)
                    for name, module in aliases[node.name].items()
                ],
                lineno=node.lineno,
                col_offset=node.col_offset,
                end_lineno=node.lineno,
                end_col_offset=node.col_offset,
            )
            body.append(ast.fix_missing_locations(binding))
        body.append(node)
    tree.body = body
    return parsed


def compile_definitions(unit: Captured) -> SemanticInput:
    """Lower the original source files, including unobserved branches."""
    base: Path = source_root(unit.path)
    paths: list[Path] = sorted(unit.revisions)
    implementation: Path | None = forward_path(unit.model)
    if unit.framework_import and implementation is not None:
        # torch.nn:Linear names a package re-export; the implementation
        # rather than all re-exports is the semantic unit.
        paths = [implementation]
        base = source_root(implementation)

    def parse(path: Path) -> tuple[str, ast.Module, str, bytes]:
        return _parse_loaded(path, unit.owners.get(path, {}))

    image: Record = cast(Record, _run("python", paths, root=base, parser=parse))
    return SemanticInput(image, entry=_entry(unit, image))


def lexical_input(unit: Captured, source_ir: Image | None = None) -> SemanticInput:
    """Resolve the same entry for a new checkout and a resupplied source image."""
    captured: SemanticInput = unit.definitions
    if source_ir is not None:
        supplied: SemanticInput = SemanticInput.coerce(source_ir)
        if supplied.revision != captured.revision:
            raise ValueError(
                "Source changed: the runtime checkout differs from the semantic program"
            )
        selected: str = supplied.entry.removesuffix(".forward")
        if (
            selected
            and captured.entry
            and not (
                captured.entry == selected or captured.entry.endswith("." + selected)
            )
        ):
            raise ValueError(
                f"Entry {supplied.entry} differs from the live class {captured.entry}"
            )
        # A bare image borrows the checkout's source locations. Bindings
        # belong to the supplied invocation, not to the location map.
        captured = captured.bind(
            **{
                **supplied.options,
                "entry": supplied.entry or captured.entry,
            }
        )
    inputs: Record = {
        parameter: _tensor(value)
        for parameter, value in zip(_signature(unit.model), unit.examples)
        if isinstance(value, torch.Tensor)
    }
    members: Record = {
        name: _tensor(value)
        for group in (unit.model.named_parameters(), unit.model.named_buffers())
        for name, value in group
        if not torch.nn.parameter.is_lazy(value)
    }
    if not captured.inputs and not captured.members:
        return captured.bind(inputs=inputs, members=members)

    from proofline._native.source import normalize_link

    # A previous study may be reused at another batch size or on a new
    # checkpoint. The live tensors own those extents; retain symbolic names
    # and deployment annotations while specializing their dimensions.
    linked: Record = normalize_link(captured.options)
    # Resolve positional input keys before overlaying a fresh concrete
    # signature. Otherwise both positional "0" and the new "x" survive.
    for index, parameter in enumerate(_signature(unit.model)):
        if str(index) in linked["inputs"]:
            linked["inputs"].setdefault(parameter, linked["inputs"].pop(str(index)))
    dimensions: dict[str, int] = {}
    for group, actual in (("inputs", inputs), ("members", members)):
        for name, value in actual.items():
            slot: str = name
            if group == "members" and name not in linked[group]:
                for prefix in (
                    captured.entry.removesuffix(".forward"),
                    type(unit.model).__qualname__,
                ):
                    qualified: str = f"{prefix}.{name}"
                    if qualified in linked[group]:
                        slot = qualified
                        break
            previous: Record = linked[group].get(slot, {})
            old: list[str] = previous.get("shape") or []
            shape: list[int | str] = list(value["shape"])
            if len(old) == len(shape):
                for i, symbol in enumerate(old):
                    if symbol.isidentifier():
                        extent: int = value["shape"][i]
                        if dimensions.setdefault(symbol, extent) != extent:
                            raise ValueError(
                                f"Conflicting live extents for dimension {symbol}"
                            )
                        shape[i] = symbol
            linked[group][slot] = {
                **{k: v for k, v in previous.items() if v},
                **value,
                "shape": shape,
            }
    linked["bindings"].update(dimensions)
    return captured.bind(**linked)


Coordinate: TypeAlias = tuple[int, int]


@dataclass(frozen=True, slots=True)
class Sites:
    chains: dict[Coordinate, Record]
    reuse: dict[Coordinate, int]
    attention: dict[Coordinate, int]

    def remap(self, lines: Mapping[int, int]) -> Sites:
        """Carry the native source locations over earlier edits in this file."""
        if not lines:
            return self
        return Sites(
            {(lines[i], j): row for (i, j), row in self.chains.items() if i in lines},
            {(lines[i], j): term for (i, j), term in self.reuse.items() if i in lines},
            {
                (lines[i], j): term
                for (i, j), term in self.attention.items()
                if i in lines
            },
        )


@dataclass(frozen=True, slots=True)
class Region:
    symbol: str
    examples: Examples
    sites: Sites


def _sites(fn: Record, plan: Record) -> Sites:
    coordinates: dict[int, Coordinate] = {
        row["id"]: (loc["line"], loc["column"])
        for row in fn["terms"]
        if (loc := row.get("location"))
    }
    return Sites(
        {
            coordinates[row["term"]]: row
            for row in plan.get("matrix_chains", ())
            if row["term"] in coordinates
        },
        {
            coordinates[term]: term
            for edit in plan.get("edits", ())
            if edit["action"] == "reuse"
            for term in edit["before"]
            if term in coordinates
        },
        {
            coordinates[row["root"]]: row["root"]
            for row in plan.get("patterns", ())
            if row["op"] == "scaled_dot_product_attention"
            and row["root"] in coordinates
        },
    )


def linked_regions(unit: Captured, study: Record) -> dict[nn.Module, Region]:
    """Project the linker's receiver scopes and operand types onto editable classes."""
    linked: dict[str, Record] = {
        fn["symbol"]: fn for fn in study["linkage"]["functions"]
    }
    plans: dict[str, Record] = {
        fn["symbol"]: fn for fn in study["optimization"]["functions"]
    }
    root: Path = source_root(unit.path)
    owners: dict[tuple[Path, str], nn.Module] = {
        (path, name): module
        for path, group in unit.owners.items()
        for name, module in group.items()
    }
    regions: dict[nn.Module, Region] = {}
    for fn in study["program"]["functions"]:
        symbol: str = fn["symbol"]
        location: Record | None = fn.get("location")
        if not location or not symbol.endswith(".forward"):
            continue
        file: Record = study["files"][location["file"]]
        scope: str = fn["owner"].removeprefix(file["module"] + ".")
        model: nn.Module | None = owners.get((root / file["path"], scope))
        if model is None:
            continue
        inputs: Record = linked.get(symbol, {}).get("inputs", {})
        samples: list[torch.Tensor | None] = []
        # The linked program carries invocation facts across nested calls.
        # Erased or symbolic inputs retain their guarded reference path.
        for key in _signature(model):
            facts: Record = inputs.get(key, {})
            shape: list[str] | None = facts.get("shape")
            if shape is None or any(not str(x).isdecimal() for x in shape):
                samples.append(None)
            else:
                samples.append(torch.empty(tuple(int(x) for x in shape), device="meta"))
        regions[model] = Region(
            symbol,
            unit.examples if model is unit.model else tuple(samples),
            _sites(fn, plans.get(symbol, {})),
        )
    return regions
