"""Lower a frozen placement to straight-line Torch calls, without running search.

Only compiler-defined operations and local integer IDs enter the source.
Symbols bind positional inputs; labels and expression strings are never code.
"""

from __future__ import annotations

import ast
from collections import Counter
from collections.abc import Sequence
from dataclasses import dataclass
from typing import Any

DAG_ENTRY = "run_tensor_dag"
Record = dict[str, Any]


class UnsupportedDag(ValueError):
    """The selected mathematical or physical operation has no Torch lowering."""


@dataclass(frozen=True, slots=True)
class Call:
    output: int
    op: str
    inputs: tuple[int, ...]


@dataclass(frozen=True, slots=True)
class TorchSchedule:
    operands: tuple[int, ...]
    preparation: tuple[Call, ...]
    cache: tuple[int, ...]
    calls: tuple[Call, ...]
    root: int

    def source(self) -> str:
        prepare = _emit(
            "prepare_tensor_dag", self.operands, self.preparation, self.cache
        )
        run = _emit(DAG_ENTRY, self.operands + self.cache, self.calls, (self.root,))
        source = f"import torch\n\n{prepare}\n\n{run}\n"
        ast.parse(source)
        return source


def _emit(
    name: str,
    arguments: tuple[int, ...],
    calls: tuple[Call, ...],
    outputs: tuple[int, ...],
) -> str:
    parameters = ", ".join(f"t{i}" for i in arguments)
    lines = [f"def {name}({parameters}):"]
    remaining = Counter(i for call in calls for i in call.inputs)
    retained = set(arguments + outputs)
    for call in calls:
        args = [f"t{i}" for i in call.inputs]
        if call.op == "transpose":
            args.extend(("-2", "-1"))
        elif call.op == "softmax":
            args.append("-1")
        lines.append(f"    t{call.output} = torch.{call.op}({', '.join(args)})")
        # Count physical reads: a fused use reads both matrix operands,
        # not the value of a potentially unmaterialized product.
        for i in call.inputs:
            remaining[i] -= 1
            if not remaining[i] and i not in retained:
                lines.append(f"    del t{i}")
    result = ", ".join(f"t{i}" for i in outputs)
    if name != DAG_ENTRY:
        result = f"({result},)" if result else "()"
    lines.append(f"    return {result}")
    return "\n".join(lines)


def _lower_call(i: int, terms: list[Record], step: Record) -> Call:
    term = terms[i]
    op, inputs, action = term["op"], tuple(term["inputs"]), step["action"]
    if action == "view" and op == "transpose" and len(inputs) == 1:
        return Call(i, "transpose", inputs)
    if action == "epilogue" and op == "bias_add" and len(inputs) == 2:
        product, bias = inputs
        source = terms[product]
        if source["op"] != "matmul" or not step["epilogue_available"]:
            raise UnsupportedDag("Expected a direct product epilogue")
        if len(source["shape"]) != 2 or step["kernels"] != 1:
            raise UnsupportedDag("addmm requires a single rank-two product epilogue")
        return Call(i, "addmm", (bias, *source["inputs"]))
    if action in ("compute", "precompute"):
        if op == "matmul" and len(inputs) == 2:
            return Call(i, "matmul", inputs)
        if op in ("add", "bias_add") and len(inputs) == 2:
            return Call(i, "add", inputs)
        if op == "softmax" and len(inputs) == 1:
            return Call(i, "softmax", inputs)
    raise UnsupportedDag(f"Unsupported Torch placement: {action} of {op}")


def lower_tensor_dag(
    dag: Record, steps: Sequence[Record], symbols: Sequence[str]
) -> TorchSchedule:
    """Bind the original operand ABI, preserving every scheduled use and view."""
    terms = dag["terms"]
    root = dag["root"]
    if len(steps) != len(terms) or root != len(terms) - 1:
        raise UnsupportedDag("Expected one placement per rooted DAG term")

    leaves: dict[str, int] = {}
    calls: list[Call] = []
    prepared: set[int] = set()
    available: set[int] = set()
    for i, (term, step) in enumerate(zip(terms, steps, strict=True)):
        op, action = term["op"], step["action"]
        if any(type(j) is not int or not 0 <= j < i for j in term["inputs"]):
            raise UnsupportedDag("Expected DAG inputs in postorder")
        if action == "input" and op in ("var", "param") and not term["inputs"]:
            symbol = term["symbol"]
            if not symbol or symbol in leaves:
                raise UnsupportedDag("Expected distinct operand symbols")
            leaves[symbol] = i
        elif action == "inline" and op == "matmul" and len(term["inputs"]) == 2:
            continue
        else:
            call = _lower_call(i, terms, step)
            if not available.issuperset(call.inputs):
                raise UnsupportedDag("A required product was not materialized")
            if action == "precompute":
                if not term["constant"]:
                    raise UnsupportedDag("Only frozen weights can be precomputed")
                prepared.add(i)
            calls.append(call)
        available.add(i)

    if len(symbols) != len(leaves) or set(symbols) != leaves.keys():
        raise UnsupportedDag("Selected DAG does not match the operand ABI")
    operands = tuple(leaves[s] for s in symbols)
    # Include views needed to form a frozen factor, but do not move other
    # transposes or read a runtime value during preparation.
    for call in reversed(calls):
        if call.output in prepared:
            for j in call.inputs:
                if not terms[j]["constant"]:
                    raise UnsupportedDag("Preparation depends on a runtime operand")
                if steps[j]["action"] == "view":
                    prepared.add(j)
                elif steps[j]["action"] not in ("input", "precompute"):
                    raise UnsupportedDag("Preparation depends on a runtime computation")

    setup = tuple(c for c in calls if c.output in prepared)
    runtime = tuple(c for c in calls if c.output not in prepared)
    if not runtime or runtime[-1].output != root:
        raise UnsupportedDag("The selected DAG has no runtime result")
    reads = {j for c in runtime for j in c.inputs}
    return TorchSchedule(
        operands, setup, tuple(sorted(prepared & reads)), runtime, root
    )
