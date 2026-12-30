"""Finite stochastic control flow with a committed prefix and a speculative suffix.

The same transition relation drives sampled CPU execution and finite law checks.
Programs contain data only; labels carry any additional finite control state.
"""

from __future__ import annotations

import math
import random
import re
from collections.abc import Mapping
from dataclasses import dataclass, replace
from fractions import Fraction
from typing import Any

from proofline._utils import strict_int
from proofline.host.ir import _revision

Document = Mapping[str, Any]
Word = tuple[str, ...]
_FIELDS = {
    "draw": {"choices"},
    "branch": {"field", "equals", "yes", "no"},
    "propose": {"value", "next"},
    "verify": {"count", "next"},
    "commit": {"next"},
    "rollback": {"next"},
    "emit": {"value", "next"},
    "halt": set(),
}
_MAX_HORIZON = 128
_MAX_STEPS = 1024
_DEFAULT_STEPS = 256


def _name(value: object) -> str:
    if type(value) is not str or not value.strip() or len(value) > 128:
        raise ValueError(
            "protocol labels and symbols must be nonempty strings of at most 128 characters"
        )
    return value


def _mapping(value: object, where: str) -> dict[str, Any]:
    if not isinstance(value, Mapping):
        raise TypeError(f"{where} must be an object")
    return {_name(k): v for k, v in value.items()}


def _probability(value: object) -> Fraction:
    if type(value) not in (str, int, Fraction) or not re.fullmatch(
        r"[0-9]{1,18}(?:/[1-9][0-9]{0,17})?", str(value)
    ):
        raise ValueError(
            "probability must be an exact nonnegative integer or p/q (up to 18 digits per part)"
        )
    return Fraction(value)


@dataclass(frozen=True, slots=True)
class _State:
    pc: str
    output: Word = ()
    pending: Word = ()
    approved: int = 0

    def report(self) -> dict[str, Any]:
        return {
            "pc": self.pc,
            "output": list(self.output),
            "pending": list(self.pending),
            "approved": self.approved,
        }


class _Fault(ValueError):
    """A reachable state violates the transaction contract, not a parsing error."""


class _Program:
    def __init__(self, document: Document):
        source = _mapping(document, "program")
        if source.keys() != {"entry", "blocks"}:
            raise ValueError("program requires exactly entry and blocks")
        self.start = _State(_name(source["entry"]))
        self.blocks = _mapping(source["blocks"], "blocks")
        if not 1 <= len(self.blocks) <= 4096:
            raise ValueError("expected 1 to 4096 protocol blocks")
        self.draws: dict[str, tuple[tuple[str, Fraction], ...]] = {}
        targets = {self.start.pc}
        for label, raw in self.blocks.items():
            block = self.blocks[label] = _mapping(raw, label)
            op = _name(block.get("op"))
            if op not in _FIELDS or block.keys() != _FIELDS[op] | {"op"}:
                raise ValueError(f"invalid protocol instruction at {label}: {op}")
            for field in ("next", "yes", "no"):
                if field in block:
                    targets.add(_name(block[field]))
            if op == "draw":
                row = _mapping(block["choices"], "choices")
                if not 1 <= len(row) <= 64:
                    raise ValueError("draw requires 1 to 64 choices")
                choices = {name: _probability(row[name]) for name in sorted(row)}
                if sum(choices.values()) != 1:
                    raise ValueError(f"draw probabilities at {label} must sum to one")
                targets.update(choices)
                self.draws[label] = tuple((name, p) for name, p in choices.items() if p)
                block["choices"] = {name: str(p) for name, p in choices.items()}
            elif op == "branch":
                key, value = block["field"], block["equals"]
                if key in ("remaining", "pending_count"):
                    block["equals"] = strict_int(
                        value, "equals", min_val=0, max_val=_MAX_HORIZON
                    )
                elif key in ("last", "first_pending", "last_pending"):
                    if value is not None:
                        _name(value)
                else:
                    raise ValueError(f"unknown branch field at {label}")
            elif op in ("propose", "emit"):
                _name(block["value"])
            elif op == "verify":
                block["count"] = strict_int(
                    block["count"], "count", min_val=1, max_val=_MAX_HORIZON
                )
        if missing := targets.difference(self.blocks):
            raise ValueError(f"undefined protocol labels: {sorted(missing)}")
        self.revision = _revision(
            "protocol", {"entry": self.start.pc, "blocks": self.blocks}
        )

    def step(self, state: _State, horizon: int) -> tuple[tuple[Fraction, _State], ...]:
        """Return positive-mass successors, or the empty tuple only at a clean halt."""
        block = self.blocks[state.pc]
        op = block["op"]
        output, pending, approved = state.output, state.pending, state.approved
        remaining = horizon - len(output)
        if op == "halt":
            if pending or remaining:
                raise _Fault("halt requires a clean state and exactly horizon outputs")
            return ()
        if op == "draw":
            return tuple(
                (p, replace(state, pc=label)) for label, p in self.draws[state.pc]
            )
        if op == "branch":
            fields = {
                "remaining": remaining,
                "pending_count": len(pending),
                "last": output[-1] if output else None,
                "first_pending": pending[0] if pending else None,
                "last_pending": pending[-1] if pending else None,
            }
            edge = "yes" if fields[block["field"]] == block["equals"] else "no"
            return ((Fraction(1), replace(state, pc=block[edge])),)
        if op == "propose":
            if approved or len(pending) >= remaining:
                raise _Fault(
                    "cannot extend a verified prefix or exceed the output horizon"
                )
            pending += (block["value"],)
        elif op == "verify":
            # Authorization is scoped to this exact prefix. The program supplies
            # the decision; the law checker, not this instruction, checks bias.
            if approved or block["count"] > len(pending):
                raise _Fault(
                    "verify requires an unverified pending prefix of sufficient length"
                )
            approved = block["count"]
        elif op == "commit":
            if not approved:
                raise _Fault("commit requires a live verification")
            output += pending[:approved]
            pending, approved = pending[approved:], 0
        elif op == "rollback":
            if not pending:
                raise _Fault("rollback requires tentative state")
            pending, approved = (), 0
        elif op == "emit":
            if pending or not remaining:
                raise _Fault(
                    "direct emission requires a clean state with remaining space"
                )
            output += (block["value"],)
        else:
            raise AssertionError(op)
        return ((Fraction(1), _State(block["next"], output, pending, approved)),)


def _limits(horizon: int, max_steps: int) -> tuple[int, int]:
    return (
        strict_int(horizon, "horizon", min_val=0, max_val=_MAX_HORIZON),
        strict_int(max_steps, "max_steps", min_val=1, max_val=_MAX_STEPS),
    )


def run_protocol(
    program: Document, *, horizon: int, seed: int = 0, max_steps: int = _DEFAULT_STEPS
) -> dict[str, Any]:
    """Sample one finite execution with a private random stream. Not an equivalence check."""
    horizon, max_steps = _limits(horizon, max_steps)
    seed = strict_int(seed, "seed", min_val=0, max_val=2**64 - 1)
    machine = _Program(program)
    state = machine.start
    rng = random.Random(seed)
    trace: list[str] = []
    draws = 0
    status, reason = "INCONCLUSIVE", "step_limit"
    for _ in range(max_steps):
        trace.append(state.pc)
        try:
            edges = machine.step(state, horizon)
        except _Fault as exc:
            status, reason = "INVALID", str(exc)
            break
        if not edges:
            status, reason = "HALTED", None
            break
        if state.pc not in machine.draws:
            state = edges[0][1]
            continue
        # Integer tickets avoid converting an exact probability to float. A
        # rollback never rewinds this stream or repeats a previous draw.
        draws += 1
        total = math.lcm(*(p.denominator for p, _ in edges))
        ticket = rng.randrange(total)
        for p, target in edges:
            ticket -= p.numerator * (total // p.denominator)
            if ticket < 0:
                state = target
                break
    return {
        "kind": "sampled_protocol_trace",
        "program_revision": machine.revision,
        "horizon": horizon,
        "seed": seed,
        "max_steps": max_steps,
        "status": status,
        "reason": reason,
        "trace": trace,
        "draws": draws,
        **state.report(),
    }
