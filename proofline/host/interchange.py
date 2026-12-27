"""Detached ONNX operator graphs and GGUF packing declarations in source.v1.

Only the original file reader sees serialized weights. Replay uses the same
operator recipes or packed inference kernels as the direct file frontend.
"""

from __future__ import annotations

import json
from collections.abc import Mapping
from dataclasses import asdict
from pathlib import Path
from typing import TYPE_CHECKING, Any, Literal

from proofline.source import from_ir, from_spec

if TYPE_CHECKING:
    from proofline.graph.onnx import OnnxGraph, TensorType
    from proofline.host.ir import BoundTarget, SemanticInput
    from proofline.serving.gguf import GGUFSnapshot

Record = dict[str, Any]
Kind = Literal["onnx", "gguf"]


def compile_interchange_ir(path: str | Path, *, frontend: str | None = None) -> Record:
    """Save model facts and SSA edges without weight payloads or device rates."""
    image, _ = _read_interchange(path, frontend)
    return image


def interchange_input(path: str | Path) -> SemanticInput:
    """Adopt both the portable definitions and their already parsed projection."""
    from proofline.host.ir import SemanticInput

    image, projection = _read_interchange(path, None)
    return SemanticInput._from_interchange(image, projection)


def _read_interchange(
    path: str | Path,
    frontend: str | None,
) -> tuple[Record, OnnxGraph | GGUFSnapshot]:
    kind: str = frontend or Path(path).suffix.lstrip(".").lower()
    projection: OnnxGraph | GGUFSnapshot
    if kind == "onnx":
        from proofline.graph.onnx import read_onnx

        projection = read_onnx(path)
        image: Record = _onnx_program(projection)
    elif kind == "gguf":
        from proofline.serving.gguf import packed_input

        projection = packed_input(path)
        image = _gguf_program(projection)
    else:
        raise ValueError(f"Expected onnx or gguf, got {kind!r}")
    image["program"]["attributes"]["frontend"] = kind
    image["program"]["functions"][0]["attributes"]["interchange"] = (
        f"proofline.{kind}.v1"
    )
    return image, projection


def interchange_kind(document: Mapping[str, Any] | SemanticInput) -> Kind | None:
    if isinstance(document, Mapping):
        program = document.get("program", document)
        kind: str = program.get("attributes", {}).get("frontend", "")
    else:
        kind = document.frontend
    if kind in ("onnx", "gguf"):
        return "onnx" if kind == "onnx" else "gguf"
    return None


def _entry(subject: SemanticInput, kind: Kind) -> tuple[Record, Record]:
    if interchange_kind(subject) != kind:
        raise ValueError(f"Expected {kind} Semantic IR")
    # Use the normal source reader for envelope, SSA, and binding checks.
    if kind == "gguf":
        if subject.inputs or subject.members or subject.bindings:
            raise ValueError(
                "GGUF has fixed packing; specify prompt, generation and batch lengths"
            )
        image: Record = from_ir(subject.document)
    else:
        image = subject.link()
    functions = image["program"]["functions"]
    if (
        len(functions) != 1
        or functions[0]["attributes"].get("interchange") != f"proofline.{kind}.v1"
    ):
        raise ValueError(f"Expected one proofline.{kind}.v1 function")
    fn: Record = functions[0]
    if subject.entry and subject.entry != fn["symbol"]:
        raise ValueError(f"Expected {kind} entry {fn['symbol']!r}")
    return image, fn


def project_interchange(subject: SemanticInput) -> OnnxGraph | GGUFSnapshot:
    """Link one saved entry. SemanticInput owns the result until the next binding."""
    kind: Kind | None = interchange_kind(subject)
    if kind is None:
        raise ValueError("Expected ONNX or GGUF Semantic IR")
    image, fn = _entry(subject, kind)
    try:
        if kind == "onnx":
            return _onnx_graph(
                fn, image["program"]["attributes"], image["linkage"]["functions"][0]
            )
        return _gguf_snapshot(fn)
    except (KeyError, TypeError, IndexError, ValueError) as exc:
        raise ValueError(f"{kind} entry {fn['symbol']!r}: {exc}") from exc


def analyze_interchange(
    subject: SemanticInput,
    target: BoundTarget,
    *,
    dtype: str,
    prompt_len: int,
    gen_len: int,
    batch_size: int,
    advise: bool = False,
    kv_dtype: str | None = None,
) -> tuple[Record, Record | None]:
    from proofline.graph.onnx import OnnxGraph, price_onnx

    projection: OnnxGraph | GGUFSnapshot = subject._interchange
    if isinstance(projection, OnnxGraph):
        report = price_onnx(projection, target, dtype=dtype, batch_override=batch_size)
        report.pop("dag")
        return report, None

    from proofline.serving.gguf import packed_generation

    report = packed_generation(
        projection,
        target,
        prompt_len=prompt_len,
        gen_len=gen_len,
        batch_size=batch_size,
        kv_dtype=kv_dtype,
    )
    advice: Record | None = None
    if advise:
        from proofline.compiler.advice.gguf import advise_packed

        advice = advise_packed(projection, target, report, batch_size)
    return report, advice


# Direct equivalents remain available to ordinary source analyses. Other
# operations retain their domain spelling rather than assuming PyTorch rules.
_ONNX: dict[str, str] = {
    op.lower(): op
    for op in (
        "MatMul",
        "Relu",
        "Add",
        "Mul",
        "Sub",
        "Div",
        "Sigmoid",
        "Tanh",
        "Exp",
        "Sqrt",
        "Erf",
    )
}


def _onnx_program(graph: OnnxGraph) -> Record:
    from proofline.config import catalog

    rows = catalog("onnx")
    used: set[str] = {"default", *(node["op_type"] for node in graph.nodes)}
    recipes: dict[str, str] = {
        "onnx.rule." + name: json.dumps(dict(rows[name]), sort_keys=True)
        for name in sorted(used)
        if name in rows
    }

    def declaration(tensor: TensorType) -> Record:
        return {"shape": tensor.shape, "dtype": tensor.dtype}

    nodes: list[Record] = []
    for node in graph.nodes:
        kind: str = node["op_type"]
        outputs: list[str] = [name for name in node["outputs"] if name]
        if not outputs:
            raise ValueError(f"ONNX node {node['name']!r} has no output")
        op: str = kind.lower() if _ONNX.get(kind.lower()) == kind else "onnx." + kind
        attrs: dict[str, str] = {
            "onnx.name": node["name"],
            **{
                "onnx.attr." + key: json.dumps(value)
                for key, value in node["attrs"].items()
            },
        }
        for role in ("inputs", "outputs"):
            holes: list[int] = [i for i, name in enumerate(node[role]) if not name]
            if holes:
                attrs["onnx.empty." + role] = json.dumps(holes)
        for index, name in enumerate(outputs):
            entry: Record = {
                "name": name,
                "op": "onnx.result" if index else op,
                "inputs": [outputs[0]] if index else [n for n in node["inputs"] if n],
                "attributes": {"onnx.index": index} if index else attrs,
            }
            tensor = graph.values.get(name) or graph.outputs.get(name)
            if tensor is not None:
                entry["type"] = declaration(tensor)
            nodes.append(entry)
    return from_spec(
        {
            "name": graph.name or "forward",
            "inputs": {
                name: declaration(value) for name, value in graph.inputs.items()
            },
            "parameters": {
                name: declaration(value) for name, value in graph.initializers.items()
            },
            "nodes": nodes,
            "outputs": list(graph.outputs),
            "attributes": {
                **recipes,
                "onnx.version": graph.version,
                "onnx.producer": graph.producer,
            },
        }
    )


def _onnx_graph(fn: Record, attrs: Record, linked: Record) -> OnnxGraph:
    from proofline.graph.onnx import OnnxGraph, TensorType, _operator

    names: dict[int, str] = {}
    nodes: dict[int, Record] = {}
    inputs: dict[str, TensorType] = {}
    weights: dict[str, TensorType] = {}
    tensors: dict[str, TensorType] = {}
    types: dict[int, Record] = {fact["id"]: fact["type"] for fact in linked["facts"]}
    # ONNX dim_param names are global to the graph. Supplying x=[7,512]
    # for x=[B,512] also fixes B on y=[B,512], even where the source
    # linker intentionally treats ONNX operators as opaque. An unnamed ?
    # has no identity and is independent of every other unknown axis.
    axes: dict[str, int] = {}
    for port in fn["terms"]:
        if port["op"] not in ("argument", "parameter"):
            continue
        declared: list[str] = port["type"]["shape"] or []
        resolved: list[str] = types[port["id"]]["shape"] or []
        if len(declared) != len(resolved):
            continue
        for symbol, extent in zip(declared, resolved, strict=True):
            if symbol in ("", "?") or symbol.isdigit() or not extent.isdigit():
                continue
            size: int = int(extent)
            if axes.setdefault(symbol, size) != size:
                raise ValueError(f"Conflicting ONNX dimensions for {symbol!r}")
    for term in fn["terms"]:
        op: str = term["op"]
        key: int = term["id"]
        options: Record = term["attributes"]
        is_port: bool = op in ("argument", "parameter")
        name: str = options["name"] if is_port else attrs[f"value.{key}"]
        names[key] = name
        # Derive intermediate shapes using the original ONNX recipes, so
        # changing a binding never reuses a previous workload observation.
        if is_port or term["type"]["shape"] is not None:
            value: Record = types[key]
            tensor = TensorType(
                tuple(axes.get(axis, axis) for axis in value["shape"] or ()),
                value["dtype"],
            )
            tensors[name] = tensor
            if is_port:
                (inputs if op == "argument" else weights)[name] = tensor
                continue
        if op == "onnx.result":
            parent: Record = nodes[term["inputs"][0]]
            if int(options["onnx.index"]) != len(parent["outputs"]):
                raise ValueError("unordered ONNX result ports")
            parent["outputs"].append(name)
            continue
        if op not in _ONNX and not op.startswith("onnx."):
            raise ValueError(f"Unknown ONNX operation {op!r}")
        node: Record = {
            "name": options["onnx.name"],
            "op_type": _ONNX.get(op, op.removeprefix("onnx.")),
            "inputs": [names[i] for i in term["inputs"]],
            "outputs": [name],
            "attrs": {
                k.removeprefix("onnx.attr."): json.loads(v)
                for k, v in options.items()
                if k.startswith("onnx.attr.")
            },
        }
        nodes[key] = node
    # Empty optional ports occupy ABI slots, not SSA identities. Restore
    # them after collecting every result of a multi-output instruction.
    for term in fn["terms"]:
        if term["id"] in nodes:
            node = nodes[term["id"]]
            for role in ("inputs", "outputs"):
                for slot in json.loads(
                    term["attributes"].get("onnx.empty." + role, "[]")
                ):
                    node[role].insert(slot, "")
    outputs = {names[i]: tensors[names[i]] for i in fn["outputs"]}
    return OnnxGraph(
        "",
        fn["symbol"],
        int(attrs["onnx.version"]),
        attrs["onnx.producer"],
        list(nodes.values()),
        inputs,
        weights,
        outputs,
        tensors,
        {
            name: _operator(name, json.loads(value))
            for key, value in attrs.items()
            if key.startswith("onnx.rule.") and (name := key.removeprefix("onnx.rule."))
        },
    )


def _gguf_program(packed: GGUFSnapshot) -> Record:
    tensors = packed.tensors
    options: Record = {
        "gguf.path": packed.path,
        "gguf.kv_dtype": packed.kv_dtype,
        "gguf.kv_bytes": str(packed.kv_bytes),
        "gguf.kv_layouts": json.dumps(packed.kv_layouts, sort_keys=True),
    }
    for group, values in (
        ("meta", packed.metadata),
        ("stats", packed.stats),
        ("defaults", asdict(packed.defaults)),
    ):
        for key, value in values.items():
            options[group + "." + key] = json.dumps(value, allow_nan=False)
    parameters: Record = {}
    for name, (dims, code, _) in tensors.items():
        fmt: str = f"ggml_{code}"
        parameters[name] = {"shape": dims, "dtype": fmt}
        if fmt not in options:
            label, block = packed.layouts[code]
            options[fmt] = json.dumps(
                [
                    label,
                    block.elements,
                    block.bytes,
                    block.nonlinear,
                ]
            )
    argument: str = "tokens"
    while argument in tensors:
        argument = "_" + argument
    output: str = "logits"
    while output in tensors:
        output = "_" + output
    return from_spec(
        {
            "name": "forward",
            "inputs": {argument: {"shape": ["B", "T"], "dtype": "int64"}},
            "parameters": parameters,
            "nodes": [
                {
                    "op": "gguf.generate",
                    "name": output,
                    "effect": "state",
                    "inputs": [argument, *parameters],
                    "attributes": options,
                }
            ],
            "outputs": [output],
        }
    )


def _gguf_snapshot(fn: Record) -> GGUFSnapshot:
    from proofline.serving.gguf import Block, GGUFDefaults, GGUFSnapshot, _payload

    terms: list[Record] = fn["terms"]
    if len(terms) < 2:
        raise ValueError("Expected GGUF input and generation operation")
    operation = terms[-1]
    if (
        terms[0]["op"] != "argument"
        or operation["op"] != "gguf.generate"
        or operation["effect"] != "state"
        or fn["outputs"] != [operation["id"]]
        or operation["inputs"] != [t["id"] for t in terms[:-1]]
    ):
        raise ValueError(
            "Expected GGUF generation on the declared tokens and parameters"
        )
    options: Record = operation["attributes"]

    def section(prefix: str) -> Record:
        return {
            key[len(prefix) :]: json.loads(value)
            for key, value in options.items()
            if key.startswith(prefix)
        }

    policy: Record = section("defaults.")
    for key, value in policy.items():
        if isinstance(value, list):
            policy[key] = tuple(value)
    defaults = GGUFDefaults(**policy)
    tensors: dict[str, tuple[tuple[int, ...], int, int]] = {}
    layouts: dict[int, tuple[str, Block]] = {}
    for term in terms[1:-1]:
        name: str = term["attributes"]["name"]
        if term["op"] != "parameter" or name in tensors:
            raise ValueError(f"Expected a unique GGUF tensor declaration for {name!r}")
        shape: tuple[int, ...] = tuple(int(axis) for axis in term["type"]["shape"])
        fmt: str = term["type"]["dtype"]
        code: int = int(fmt.removeprefix("ggml_"))
        if code not in layouts:
            label, elements, width, nonlinear = json.loads(options[fmt])
            if elements <= 0 or width <= 0:
                raise ValueError(f"Invalid GGML block layout for {fmt}")
            layouts[code] = (label, Block(elements, width, code, nonlinear=nonlinear))
        tensors[name] = (shape, code, _payload(shape, layouts[code][1]))
    stats = section("stats.")
    stats["n_tensors"] = len(tensors)
    return GGUFSnapshot(
        options["gguf.path"],
        section("meta."),
        tensors,
        stats,
        defaults,
        layouts,
        options["gguf.kv_dtype"],
        float(options["gguf.kv_bytes"]),
        json.loads(options["gguf.kv_layouts"])
        if "gguf.kv_layouts" in options
        else None,
    )
