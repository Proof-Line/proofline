"""Exact, synthetic protocol examples. No model execution or timing.

Run directly, or pipe --request joint into `proofline discover protocol -`.
The policies here are supplied by the caller, not built into the checker.
"""

from __future__ import annotations

import argparse
import json
from fractions import Fraction as F
from typing import Any

Block = dict[str, Any]


def draw(masses: dict[str, F]) -> Block:
    """Condition on reaching this decision. A zero residual is unreachable."""
    if any(m < 0 for m in masses.values()):
        raise ValueError("negative decision mass")
    total = sum(masses.values())
    if not total:
        return {"op": "halt"}  # would fail the horizon check if taken
    return {
        "op": "draw",
        "choices": {label: str(m / total) for label, m in masses.items()},
    }


def single(*, redraw: bool = False) -> Block:
    """P=(.6,.3,.1), Q=(.2,.5,.3). The rejected mass belongs entirely to A."""
    target = {
        "target": draw({"A": F(6, 10), "B": F(3, 10), "C": F(1, 10)}),
        **{x: {"op": "emit", "value": x, "next": "done"} for x in "ABC"},
        "done": {"op": "halt"},
    }
    proposal = {
        "guess": draw({"a": F(2, 10), "b": F(5, 10), "c": F(3, 10)}),
        "a": {"op": "propose", "value": "A", "next": "ok"},
        "b": {"op": "propose", "value": "B", "next": "test_b"},
        "c": {"op": "propose", "value": "C", "next": "test_c"},
        "test_b": draw({"ok": F(3, 5), "retry": F(2, 5)}),
        "test_c": draw({"ok": F(1, 3), "retry": F(2, 3)}),
        "ok": {"op": "verify", "count": 1, "next": "accept"},
        "accept": {"op": "commit", "next": "done"},
        "retry": {"op": "rollback", "next": "target" if redraw else "A"},
    }
    return {
        "horizon": 1,
        "reference": {"entry": "target", "blocks": target},
        "candidate": {"entry": "guess", "blocks": target | proposal},
    }


def binary(zero: F) -> tuple[F, F]:
    if not isinstance(zero, F) or not 0 <= zero <= 1:
        raise ValueError("expected an exact binary probability")
    return zero, 1 - zero


def two_drafts(
    *,
    joint: bool,
    first: F = F(1, 4),
    draft: F = F(3, 4),
    second: tuple[F, F] = (F(1, 4), F(1, 2)),
    following: tuple[F, F] = (F(3, 4), F(1, 2)),
) -> Block:
    """One two-proposal round, then complete to three outputs with the serial target.

    Inputs are probabilities of symbol 0. Compare early commitment with an
    on-path joint decision inspired by Block Verification (arXiv:2403.10444).
    """
    p, q = binary(first), binary(draft)
    symbols = range(2)
    target = {
        "first": draw({f"first{i}": p[i] for i in symbols}),
        "last": {
            "op": "branch",
            "field": "last",
            "equals": "0",
            "yes": "after0",
            "no": "after1",
        },
        "after0": draw({"end0": F(1, 5), "end1": F(4, 5)}),
        "after1": draw({"end0": F(3, 5), "end1": F(2, 5)}),
        "done": {"op": "halt"},
    }
    keep = [min(x, y) for x, y in zip(p, q)]
    policy = {
        "guess": draw({f"a{i}": q[i] for i in symbols}),
        "reject": {"op": "rollback", "next": "repair"},
        "repair": draw({f"first{i}": p[i] - keep[i] for i in symbols}),
        "finish": {"op": "verify", "count": 2 if joint else 1, "next": "finish_commit"},
        "finish_commit": {"op": "commit", "next": "last"},
    }
    for a in symbols:
        # The decision for a draft (a,b) only uses p, q and the two rows at a.
        pa, qa = binary(second[a]), binary(following[a])
        target[f"first{a}"] = {"op": "emit", "value": str(a), "next": f"second{a}"}
        target[f"second{a}"] = draw({f"out{b}": pa[b] for b in symbols})
        target[f"out{a}"] = {"op": "emit", "value": str(a), "next": "last"}
        target[f"end{a}"] = {"op": "emit", "value": str(a), "next": "done"}
        policy[f"a{a}"] = {"op": "propose", "value": str(a), "next": f"next{a}"}
        policy[f"next{a}"] = draw({f"b{a}{b}": qa[b] for b in symbols})
        policy[f"drop{a}"] = {"op": "rollback", "next": f"repair{a}"}
        if joint:
            both = [min(q[a] * qa[b], keep[a] * pa[b]) for b in symbols]
            policy[f"short{a}"] = draw(
                {f"one{a}": keep[a] - sum(both), "reject": q[a] - keep[a]}
            )
            policy[f"one{a}"] = {"op": "verify", "count": 1, "next": f"keep{a}"}
            policy[f"keep{a}"] = {"op": "commit", "next": f"drop{a}"}
        else:
            both = [keep[a] * min(pa[b], qa[b]) for b in symbols]
        policy[f"repair{a}"] = draw(
            {f"out{b}": keep[a] * pa[b] - both[b] for b in symbols}
        )
        for b in symbols:
            path = f"{a}{b}"
            policy[f"b{path}"] = {
                "op": "propose",
                "value": str(b),
                "next": f"test{path}",
            }
            if joint:
                policy[f"test{path}"] = draw(
                    {"finish": both[b], f"short{a}": q[a] * qa[b] - both[b]}
                )
            else:
                # The first decision ignores b. Only after committing a can we test b.
                policy[f"test{path}"] = draw(
                    {f"one{path}": keep[a], "reject": q[a] - keep[a]}
                )
                policy[f"one{path}"] = {
                    "op": "verify",
                    "count": 1,
                    "next": f"keep{path}",
                }
                policy[f"keep{path}"] = {"op": "commit", "next": f"again{path}"}
                policy[f"again{path}"] = draw(
                    {"finish": both[b], f"drop{a}": keep[a] * qa[b] - both[b]}
                )
    return {
        "horizon": 3,
        "reference": {"entry": "first", "blocks": target},
        "candidate": {"entry": "guess", "blocks": target | policy},
    }


if __name__ == "__main__":
    cases = {
        "corrected": single(),
        "redraw": single(redraw=True),
        "sequential": two_drafts(joint=False),
        "joint": two_drafts(joint=True),
    }
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--request", choices=cases, help="Print just one JSON request")
    args = parser.parse_args()
    if args.request:
        print(json.dumps(cases[args.request]))
    else:
        from proofline import verify_protocol

        for name, request in cases.items():
            report = verify_protocol(**request)
            print(
                name,
                report["status"],
                "TV:",
                report["total_variation"],
                "expected symbols:",
                report["candidate"].get("expected_symbols"),
            )
