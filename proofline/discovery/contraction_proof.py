"""Check contraction trees by finite sum elimination, without running a solver."""

from __future__ import annotations

import re
from collections import Counter
from collections.abc import Mapping, Sequence
from typing import Any

from proofline._revision import revision


def logical_tree(
    steps: Sequence[Mapping[str, Any]],
) -> tuple[list[dict[str, Any]], list[int]]:
    """Split a checked, single-use path into a logical tree and evaluation order.

    Number operations in left-to-right postorder, irrespective of which
    branch ran first. Keep operand roles and axis order. The inverse map
    lists those operation numbers in the actual execution sequence.
    """
    producers = {step["out_var"]: step for step in steps}
    pending = ["out"]
    reverse_postorder = []
    while pending:
        step = producers.pop(pending.pop())
        reverse_postorder.append(step)
        pending.extend(key for key in step["inputs"] if key in producers)

    ordered = list(reversed(reverse_postorder))
    positions = {step["out_var"]: i for i, step in enumerate(ordered)}
    # Rename temporaries by position, never by the order of allocation.
    labels = {name: f"tmp_{i}" for name, i in positions.items()}
    labels["out"] = "out"
    tree = [
        {
            "inputs": [labels.get(key, key) for key in step["inputs"]],
            "pair": step["pair"],
            "out": step["out"],
            "out_var": labels[step["out_var"]],
        }
        for step in ordered
    ]
    return tree, [positions[step["out_var"]] for step in steps]


def verify_contraction_tree(
    equation: str, steps: Sequence[Mapping[str, Any]]
) -> dict[str, Any]:
    """Check a derivation over real scalars and consistent finite index sets.

    Invariant: the requested result is the sum over unobserved indices of
    the product of the live factors. A sum can move inside a product when
    none of the other factors depends on its index. Input repetitions are
    diagonal reads; a step may not introduce an index or diagonalize its
    *output*. The last factor must have the exact requested axis order.

    Raises ValueError for an invalid derivation. Failure of this check does
    not by itself establish a numerical counterexample. Prices, search
    optimality, floating-point arithmetic and generated code are not checked.
    """
    expression = equation.replace(" ", "")
    if not re.fullmatch(r"[a-zA-Z]+(?:,[a-zA-Z]+)*->[a-zA-Z]*", expression):
        raise ValueError("Expected an explicit contraction equation")
    lhs, output = expression.split("->")
    if len(set(output)) != len(output) or not set(output) <= set(lhs):
        raise ValueError("Invalid contraction output indices")

    live = {f"t{i}": word for i, word in enumerate(lhs.split(","))}
    defined = set(live)
    # Count all occurrences, including repeated indices within a factor.
    uses = Counter("".join(live.values()))
    derivation = []
    eliminations = []
    for index, step in enumerate(steps):
        prefix = f"Contraction step {index}"
        if not isinstance(step, Mapping):
            raise ValueError(f"{prefix}: expected a factor operation")
        inputs = step.get("inputs")
        words = step.get("pair")
        name, word = step.get("out_var"), step.get("out")
        if not isinstance(inputs, (list, tuple)) or len(inputs) not in (1, 2):
            raise ValueError(f"{prefix}: expected one or two input factors")
        if not isinstance(words, (list, tuple)) or len(words) != len(inputs):
            raise ValueError(f"{prefix}: missing operand subscripts")
        if not isinstance(name, str) or not name or name in defined:
            raise ValueError(f"{prefix}: expected a fresh output name")
        if not isinstance(word, str) or len(set(word)) != len(word):
            raise ValueError(f"{prefix}: invalid output subscripts")

        local: set[str] = set()
        for source, subscript in zip(inputs, words, strict=True):
            if not isinstance(source, str) or source not in live:
                raise ValueError(f"{prefix}: factor is not live: {source!r}")
            actual = live.pop(source)
            if actual != subscript:
                raise ValueError(f"{prefix}: wrong axis order for {source}")
            local.update(actual)
            uses.subtract(actual)

        if not set(word) <= local:
            raise ValueError(f"{prefix}: introduced a new index")
        summed = local.difference(word)
        for axis in sorted(summed):
            if uses[axis] or axis in output:
                raise ValueError(f"{prefix}: index {axis!r} is still needed")
        uses.update(word)
        live[name] = word
        defined.add(name)
        derivation.append((inputs, words, name, word))
        eliminations.append("".join(sorted(summed)))

    if live != {"out": output}:
        raise ValueError(
            "Expected a single final factor with the requested output order"
        )
    return {
        "method": "finite_sum_elimination",
        "scope": "real_sum_product",
        "tree_revision": revision("contraction", (expression, derivation)),
        "summed_indices": eliminations,
    }
