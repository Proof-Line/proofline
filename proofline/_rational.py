"""Lossless solver interchange; each analysis owns its input rounding policy."""

from __future__ import annotations

from fractions import Fraction
from typing import Any


def optional_z3() -> Any | None:
    """Only for callers with an explicit no-solver fallback."""
    try:
        import z3
    except Exception:
        return None
    return z3


def fraction_pair(value: Fraction) -> tuple[int, int]:
    return value.numerator, value.denominator


def z3_rational(solver: Any, value: Fraction) -> Any:
    return solver.Q(*fraction_pair(value))


def from_z3(value: Any) -> Fraction:
    if hasattr(value, "as_fraction"):
        return value.as_fraction()
    if hasattr(value, "as_long"):
        return Fraction(int(value.as_long()))
    return Fraction(str(value))
