"""Finite stochastic control flow with a committed prefix and a speculative suffix.

The same transition relation drives sampled CPU execution and finite law checks.
Programs contain data only; labels carry any additional finite control state.
"""

from __future__ import annotations

import math
import random
import re
from collections.abc import Iterable, Mapping
from dataclasses import dataclass, replace
from fractions import Fraction
from typing import Any

from proofline._revision import revision as _revision
from proofline._utils import strict_bool, strict_int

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
_COUNTS = ("remaining", "pending_count")
_SYMBOLS = ("last", "first_pending", "last_pending")
_MASS = r"^[0-9]{1,18}(/[1-9][0-9]{0,17})?$"
_MAX_BLOCKS = 4096
_MAX_CHOICES = 64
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
    if type(value) not in (str, int, Fraction) or not re.fullmatch(_MASS, str(value)):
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
        if not 1 <= len(self.blocks) <= _MAX_BLOCKS:
            raise ValueError(f"expected 1 to {_MAX_BLOCKS} protocol blocks")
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
                if not 1 <= len(row) <= _MAX_CHOICES:
                    raise ValueError(f"draw requires 1 to {_MAX_CHOICES} choices")
                choices = {name: _probability(row[name]) for name in sorted(row)}
                if sum(choices.values()) != 1:
                    raise ValueError(f"draw probabilities at {label} must sum to one")
                targets.update(choices)
                self.draws[label] = tuple((name, p) for name, p in choices.items() if p)
                block["choices"] = {name: str(p) for name, p in choices.items()}
            elif op == "branch":
                key, value = block["field"], block["equals"]
                if key in _COUNTS:
                    block["equals"] = strict_int(
                        value, "equals", min_val=0, max_val=_MAX_HORIZON
                    )
                elif key in _SYMBOLS:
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


# Limits are per machine. Bounds on explored successors and on integer size
# cover different failure modes (wide frontiers vs. long rational products).
_DEFAULT_TRANSITIONS = 100_000
_MAX_TRANSITIONS = 250_000
_MAX_BITS = 2048


class _Limit(Exception):
    pass


def _bounded(value: Fraction) -> Fraction:
    if max(value.numerator.bit_length(), value.denominator.bit_length()) > _MAX_BITS:
        raise _Limit("rational_limit")
    return value


def _sum(values: Iterable[Fraction]) -> Fraction:
    total = Fraction(0)
    for value in values:
        total = _bounded(total + value)
    return total


@dataclass(slots=True)
class _Path:
    # A representative positive-mass path, not a copy of every history.
    label: str
    parent: _Path | None

    def labels(self) -> list[str]:
        path: _Path | None = self
        labels = []
        while path:
            labels.append(path.label)
            path = path.parent
        return labels[::-1]


Law = dict[Word, Fraction]


def _explore(
    machine: _Program, horizon: int, max_steps: int, max_transitions: int
) -> tuple[dict[str, Any], Law]:
    """Forward probability flow. Merge only identical full states at the same depth."""
    report: dict[str, Any] = {
        "program_revision": machine.revision,
        "transitions": 0,
        "peak_pending": 0,
    }
    law: Law = {}
    visits: dict[str, Fraction] = {}
    proposed = committed = discarded = direct = Fraction(0)
    frontier: dict[_State, tuple[Fraction, _Path | None]] = {
        machine.start: (Fraction(1), None)
    }
    try:
        for depth in range(1, max_steps + 1):
            report["steps"] = depth
            following: dict[_State, tuple[Fraction, _Path | None]] = {}
            for state, (mass, parent) in frontier.items():
                path = _Path(state.pc, parent)
                report["peak_pending"] = max(report["peak_pending"], len(state.pending))
                cost = len(machine.draws[state.pc]) if state.pc in machine.draws else 1
                if report["transitions"] + cost > max_transitions:
                    raise _Limit("transition_limit")
                report["transitions"] += cost
                try:
                    edges = machine.step(state, horizon)
                except _Fault as exc:
                    report.update(
                        status="INVALID",
                        reason=str(exc),
                        trace=path.labels(),
                        state=state.report(),
                        state_mass=str(mass),
                    )
                    return report, {}
                visits[state.pc] = _bounded(visits.get(state.pc, 0) + mass)
                op = machine.blocks[state.pc]["op"]
                if op == "propose":
                    proposed = _bounded(proposed + mass)
                elif op == "commit":
                    committed = _bounded(committed + mass * state.approved)
                elif op == "rollback":
                    discarded = _bounded(discarded + mass * len(state.pending))
                elif op == "emit":
                    direct = _bounded(direct + mass)
                if not edges:
                    law[state.output] = _bounded(law.get(state.output, 0) + mass)
                for probability, target in edges:
                    next_mass = _bounded(mass * probability)
                    if target in following:
                        existing, witness = following[target]
                        following[target] = (_bounded(existing + next_mass), witness)
                    else:
                        following[target] = (next_mass, path)
            if not following:
                break
            frontier = following
        else:
            raise _Limit("step_limit")
        if (
            _sum(law.values()) != 1
            or proposed != committed + discarded
            or committed + direct != horizon
        ):
            raise ArithmeticError("probability or transaction conservation failed")
    except _Limit as exc:
        # Do not normalize the terminating subset, even when it has nearly all the mass.
        report.update(status="INCONCLUSIVE", reason=str(exc))
        return report, {}
    report.update(
        status="COMPLETE",
        support=len(law),
        expected_visits={label: str(count) for label, count in visits.items()},
        expected_symbols={
            "proposed": str(proposed),
            "committed": str(committed),
            "discarded": str(discarded),
            "direct": str(direct),
        },
    )
    return report, law


def _compare(candidate: Law, reference: Law) -> tuple[Fraction, dict[str, Any] | None]:
    # Marginals can agree even when conditionals (and hence the joint law) do not.
    delta = {
        word: _bounded(
            candidate.get(word, Fraction(0)) - reference.get(word, Fraction(0))
        )
        for word in sorted(candidate.keys() | reference.keys())
        if candidate.get(word) != reference.get(word)
    }
    if not delta:
        return Fraction(0), None
    tv = _bounded(_sum(abs(v) for v in delta.values()) / 2)
    while delta:
        prefix = min(delta)
        parents: Law = {}
        for word, diff in delta.items():
            parents[word[:-1]] = _bounded(parents.get(word[:-1], 0) + diff)
        delta = {word: v for word, v in parents.items() if v}

    def mass(law: Law) -> str:
        return str(_sum(p for word, p in law.items() if word[: len(prefix)] == prefix))

    return tv, {
        "prefix": list(prefix),
        "candidate_mass": mass(candidate),
        "reference_mass": mass(reference),
    }


def verify_protocol(
    candidate: Document,
    reference: Document,
    *,
    horizon: int,
    max_steps: int = _DEFAULT_STEPS,
    max_transitions: int = _DEFAULT_TRANSITIONS,
    include_laws: bool = False,
) -> dict[str, Any]:
    """Check all positive-mass paths and compare exact full output laws at one horizon.

    Both inputs are data-only programs. A MATCH is relative to the supplied
    reference, never a proof for longer sequences, actual caches or FP kernels.
    """
    horizon, max_steps = _limits(horizon, max_steps)
    max_transitions = strict_int(
        max_transitions, "max_transitions", min_val=1, max_val=_MAX_TRANSITIONS
    )
    include_laws = strict_bool(include_laws, "include_laws")
    programs = {"candidate": _Program(candidate), "reference": _Program(reference)}
    report: dict[str, Any] = {
        "kind": "finite_protocol_verification",
        "scope": "exact_output_law_and_prefix_transactions",
        "horizon": horizon,
        "max_steps": max_steps,
        "max_transitions": max_transitions,
        "max_rational_bits": _MAX_BITS,
        "status": "INCONCLUSIVE",
        "equivalent": None,
        "total_variation": None,
        "counterexample": None,
    }
    laws: dict[str, Law] = {}
    for side, program in programs.items():
        summary, law = _explore(program, horizon, max_steps, max_transitions)
        report[side] = summary
        if law:
            laws[side] = law
            if include_laws:
                summary["law"] = [
                    {"output": list(word), "mass": str(p)}
                    for word, p in sorted(law.items())
                ]
        elif summary["status"] == "INVALID":
            report["status"] = "INVALID"
    if len(laws) == 2:
        try:
            tv, witness = _compare(laws["candidate"], laws["reference"])
        except _Limit as exc:
            report["reason"] = str(exc)
        else:
            report.update(
                status="MISMATCH" if tv else "MATCH",
                equivalent=not tv,
                total_variation=str(tv),
                counterexample=witness,
            )
    return report


def verify_request(request: Document) -> dict[str, Any]:
    """Decode CLI and MCP keyword objects against the same verification signature."""
    try:
        return verify_protocol(**request)
    except TypeError as exc:
        raise ValueError(f"invalid protocol request: {exc}") from exc
