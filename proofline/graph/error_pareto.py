"""Sound Error-Bound & Precision-Speedup Pareto Frontier (Proofline Pillar 2).

Pure-Python exact-rational (`Fraction`) engine mirroring `proofs/SoundErrorParetoBounds.lean`
with optional lazy `z3.Optimize` exact-rational MILP inverse solving:

1. **IEEE / OCP Precision Catalog (`PrecisionSpec`, `PRECISION_CATALOG`)**:
   Exact unit roundoff `u`, accumulator roundoff `u_accum`, normal exponent range
   `(min_normal, max_normal)`, mantissa bits, block-scaling group size & scale bounds,
   and storage/activation bytes for:
   `fp64`, `fp32`, `tf32`, `bf16`, `fp16`, `fp16_accum`, `fp8_e4m3`, `fp8_e5m2`,
   `mxfp8`, `nvfp4`, `int8`, `w4a16`.
2. **Exact Affine Arithmetic (`AffineForm`, `IntervalEnvelope`)**:
   Exact `Fraction`-backed affine forms `x_0 + sum_i x_i * eps_i` (`|eps_i| <= 1`)
   supporting `+`, `-`, scalar `*`, correlated residual updates, linear dot/matmul
   Higham roundoff injection, and provable interval projection `[center - rad, center + rad]`
   preserving exact cancellation (`x - x == 0`) where naive intervals double radius.
3. **Graph Error & Hardware Latency Analysis (`LayerErrorSpec`, `analyze_graph_error_and_latency`)**:
   Per-layer Higham forward bound `gamma_K(u_accum)` + input/weight quantization `u_fmt`
   + activation/weight dynamic-range certificate (overflow / underflow / NaN-risk),
   exact sequential and `K`-step recurrent Lipschitz propagation (`e_{k+1} = L*e_k + delta`),
   and hardware latency floor `max(W / F_eff(fmt), Q(fmt) / BW)`.
4. **Certified Pareto Frontier (`compute_precision_pareto_frontier`)**:
   Exact DP with per-stage dominance pruning over mixed-precision layer assignments,
   returning non-dominated `(assignment, latency_floor_s, error_upper_bound, range_safe, speedup_vs_fp32)`.
5. **Exact Inverse Solver (`solve_min_latency_for_error_tol`)**:
   Pure-Python exact branch-and-bound (`use_z3=False`) and lazy `z3.Optimize` exact
   rational MILP (`use_z3=True`) finding the globally fastest range-safe mixed-precision
   assignment with `error_upper_bound <= eps_tol`, or emitting a checkable UNSAT
   infeasibility certificate.

Zero top-level external dependencies: `z3`, `numpy`, `torch`, and native extensions are
NEVER imported at module import time.
"""

from __future__ import annotations

import json
import math
from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from fractions import Fraction
from pathlib import Path
from typing import Any, NamedTuple


# ============================================================================
# Exact Rational & Power-of-Two Helpers
# ============================================================================


def to_fraction(x: int | float | str | Fraction) -> Fraction:
    """Convert numeric input to an exact `Fraction` cleanly."""
    if isinstance(x, Fraction):
        return x
    if isinstance(x, int) and not isinstance(x, bool):
        return Fraction(x, 1)
    if isinstance(x, str):
        return Fraction(x)
    val = float(x)
    if not math.isfinite(val):
        raise ValueError(f"Expected finite number for exact Fraction conversion, got {x!r}")
    return Fraction(val)


def pow2_fraction(exp: int) -> Fraction:
    """Exact rational value of `2 ** exp` for any signed integer exponent."""
    if exp >= 0:
        return Fraction(1 << exp, 1)
    return Fraction(1, 1 << (-exp))


def ceil_log2_fraction(val: Fraction) -> int:
    """Exact smallest integer `e` such that `val <= 2 ** e` for positive `val`."""
    if val <= 0:
        raise ValueError(f"ceil_log2_fraction requires val > 0, got {val}")
    p = val.numerator
    q = val.denominator
    e = p.bit_length() - q.bit_length()
    # Adjust until 2^(e-1) < p/q <= 2^e
    while True:
        if e >= 0:
            le_e = p <= (q << e)
        else:
            le_e = (p << (-e)) <= q
        if not le_e:
            e += 1
            continue
        em1 = e - 1
        if em1 >= 0:
            le_em1 = p <= (q << em1)
        else:
            le_em1 = (p << (-em1)) <= q
        if le_em1:
            e -= 1
            continue
        return e


def higham_gamma(u: Fraction | int | float, n: int) -> Fraction:
    """Exact Higham roundoff factor `gamma_n(u) = (n * u) / (1 - n * u)`.

    Raises `ValueError` if `n < 0`, `u < 0`, or `n * u >= 1` (Higham denominator
    breakdown / accumulator precision exhaustion).
    """
    if n < 0:
        raise ValueError(f"Reduction length n must be >= 0, got {n}")
    uf = to_fraction(u)
    if uf < 0:
        raise ValueError(f"Unit roundoff u must be >= 0, got {uf}")
    nu = Fraction(n, 1) * uf
    if nu >= 1:
        raise ValueError(
            f"Higham gamma condition violated: n * u = {n} * {uf} = {float(nu):.6g} >= 1"
        )
    return nu / (Fraction(1, 1) - nu)


def geom_sum(ratio: Fraction | int | float, steps: int) -> Fraction:
    """Exact finite geometric series `sum_{j=0}^{steps-1} ratio^j`."""
    if steps < 0:
        raise ValueError(f"steps must be >= 0, got {steps}")
    if steps == 0:
        return Fraction(0, 1)
    r = to_fraction(ratio)
    if r == 1:
        return Fraction(steps, 1)
    return (Fraction(1, 1) - (r ** steps)) / (Fraction(1, 1) - r)


def _import_z3() -> Any:
    try:
        import z3  # type: ignore
    except Exception as exc:  # pragma: no cover - optional dependency
        raise ImportError(
            'Exact Z3 inverse Pareto solving requires `z3-solver` '
            '(`python -m pip install "z3-solver>=4.12"`).'
        ) from exc
    return z3


def _z3_q(z3_mod: Any, val: Fraction) -> Any:
    return z3_mod.Q(val.numerator, val.denominator)


def _frac_pair(val: Fraction) -> tuple[int, int]:
    return (val.numerator, val.denominator)


# ============================================================================
# 1. PrecisionSpec & IEEE / OCP Format Catalog
# ============================================================================


@dataclass(frozen=True)
class DynamicRangeCert:
    """Certificate for dynamic-range containment (overflow / underflow / NaN-risk)."""

    format_name: str
    safe: bool
    overflow_risk: bool
    underflow_risk: bool
    nan_risk: bool
    max_abs: Fraction
    min_sig: Fraction
    chosen_scale: Fraction | None
    required_ratio: Fraction | None
    supported_ratio: Fraction
    reason: str

    def to_dict(self) -> dict[str, Any]:
        return {
            "format_name": self.format_name,
            "safe": self.safe,
            "overflow_risk": self.overflow_risk,
            "underflow_risk": self.underflow_risk,
            "nan_risk": self.nan_risk,
            "max_abs": float(self.max_abs),
            "min_sig": float(self.min_sig),
            "chosen_scale": float(self.chosen_scale) if self.chosen_scale is not None else None,
            "required_ratio": float(self.required_ratio) if self.required_ratio is not None else None,
            "supported_ratio": float(self.supported_ratio),
            "reason": self.reason,
        }


@dataclass(frozen=True)
class PrecisionSpec:
    """Exact rational numeric & storage specification for a hardware precision format."""

    name: str
    u: Fraction
    u_accum: Fraction
    min_normal: Fraction
    max_normal: Fraction
    mantissa_bits: int
    significand_bits: int
    block_size: int
    storage_bytes: Fraction
    activation_bytes: Fraction
    accum_format: str
    scale_format: str | None = None
    scale_min: Fraction | None = None
    scale_max: Fraction | None = None
    scale_is_pow2: bool = False
    overflow_is_nan: bool = False
    u_activation: Fraction | None = None
    activation_format: str | None = None

    @property
    def is_block_scaled(self) -> bool:
        return self.block_size > 1 and self.scale_min is not None and self.scale_max is not None

    @property
    def exponent_range(self) -> tuple[Fraction, Fraction]:
        """Normal representable range `(max_normal, min_normal)`."""
        return (self.max_normal, self.min_normal)

    @property
    def effective_u_weight(self) -> Fraction:
        return self.u

    @property
    def effective_u_activation(self) -> Fraction:
        return self.u_activation if self.u_activation is not None else self.u

    @property
    def dynamic_range_ratio(self) -> Fraction:
        return self.max_normal / self.min_normal

    def check_dynamic_range(
        self,
        max_abs: Fraction | int | float,
        min_sig: Fraction | int | float = Fraction(0, 1),
    ) -> DynamicRangeCert:
        """Certify whether `[min_sig, max_abs]` fits without overflow or underflow.

        Mirrors Lean theorems `block_scale_no_overflow_iff`, `block_scale_no_underflow_iff`,
        `block_scale_exists_iff_dynamic_range`, and `bounded_block_scale_exists_iff`.
        """
        hi = to_fraction(max_abs)
        lo = to_fraction(min_sig)
        if hi < 0 or lo < 0:
            raise ValueError(f"Magnitudes must be >= 0, got max_abs={hi}, min_sig={lo}")
        if lo > 0 and hi < lo:
            raise ValueError(f"max_abs ({hi}) cannot be smaller than min_sig ({lo})")

        supported_ratio = self.dynamic_range_ratio
        required_ratio = (hi / lo) if lo > 0 else None

        if hi == 0:
            return DynamicRangeCert(
                format_name=self.name,
                safe=True,
                overflow_risk=False,
                underflow_risk=False,
                nan_risk=False,
                max_abs=hi,
                min_sig=lo,
                chosen_scale=self.scale_min if self.is_block_scaled else None,
                required_ratio=None,
                supported_ratio=supported_ratio,
                reason="zero_tensor_safe",
            )

        if not self.is_block_scaled:
            overflow = hi > self.max_normal
            underflow = (lo > 0) and (lo < self.min_normal)
            nan_risk = overflow  # FP8 E4M3FN maps overflow directly to NaN; IEEE Inf propagates to NaN
            safe = (not overflow) and (not underflow)
            if safe:
                reason = "in_normal_range"
            elif overflow and underflow:
                reason = "overflow_and_underflow"
            elif overflow:
                reason = "overflow_to_nan" if self.overflow_is_nan else "overflow_to_inf_nan_risk"
            else:
                reason = "underflow_below_min_normal"
            return DynamicRangeCert(
                format_name=self.name,
                safe=safe,
                overflow_risk=overflow,
                underflow_risk=underflow,
                nan_risk=nan_risk,
                max_abs=hi,
                min_sig=lo,
                chosen_scale=None,
                required_ratio=required_ratio,
                supported_ratio=supported_ratio,
                reason=reason,
            )

        assert self.scale_min is not None and self.scale_max is not None
        s_need = hi / self.max_normal
        if self.scale_is_pow2:
            exp_cand = ceil_log2_fraction(s_need)
            s_cand = pow2_fraction(exp_cand)
        else:
            s_cand = s_need

        if s_cand < self.scale_min:
            s_cand = self.scale_min

        overflow = s_cand > self.scale_max or hi > self.max_normal * self.scale_max
        chosen_scale = self.scale_max if overflow else s_cand
        underflow = (lo > 0) and (self.min_normal * chosen_scale > lo)
        nan_risk = overflow
        safe = (not overflow) and (not underflow)

        if safe:
            reason = "block_scale_contained"
        elif overflow and underflow:
            reason = "block_scale_overflow_and_underflow"
        elif overflow:
            reason = "block_scale_exceeds_scale_max"
        elif required_ratio is not None and required_ratio > supported_ratio:
            reason = "block_dynamic_range_exceeds_format_ratio"
        else:
            reason = "block_scale_quantization_underflow"

        return DynamicRangeCert(
            format_name=self.name,
            safe=safe,
            overflow_risk=overflow,
            underflow_risk=underflow,
            nan_risk=nan_risk,
            max_abs=hi,
            min_sig=lo,
            chosen_scale=chosen_scale,
            required_ratio=required_ratio,
            supported_ratio=supported_ratio,
            reason=reason,
        )

    def check_activation_range(
        self,
        act_max_abs: Fraction | int | float,
        act_min_sig: Fraction | int | float = Fraction(0, 1),
    ) -> DynamicRangeCert:
        """Check activation dynamic range (uses `activation_format` for W4A16-style formats)."""
        if self.activation_format is not None and self.activation_format in PRECISION_CATALOG:
            return PRECISION_CATALOG[self.activation_format].check_dynamic_range(
                act_max_abs, act_min_sig
            )
        return self.check_dynamic_range(act_max_abs, act_min_sig)

    def check_weight_range(
        self,
        weight_max_abs: Fraction | int | float,
        weight_min_sig: Fraction | int | float = Fraction(0, 1),
    ) -> DynamicRangeCert:
        """Check weight dynamic range against this format's storage specification."""
        return self.check_dynamic_range(weight_max_abs, weight_min_sig)


def _ieee_max_normal(mantissa_bits: int, max_exp: int) -> Fraction:
    return (Fraction(2, 1) - pow2_fraction(-mantissa_bits)) * pow2_fraction(max_exp)


_U_FP64 = pow2_fraction(-53)
_U_FP32 = pow2_fraction(-24)
_U_FP16 = pow2_fraction(-11)
_U_BF16 = pow2_fraction(-8)
_U_FP8_E4M3 = pow2_fraction(-4)
_U_FP8_E5M2 = pow2_fraction(-3)
_U_FP4_E2M1 = pow2_fraction(-2)

PRECISION_CATALOG: dict[str, PrecisionSpec] = {
    "fp64": PrecisionSpec(
        name="fp64",
        u=_U_FP64,
        u_accum=_U_FP64,
        min_normal=pow2_fraction(-1022),
        max_normal=_ieee_max_normal(52, 1023),
        mantissa_bits=52,
        significand_bits=53,
        block_size=1,
        storage_bytes=Fraction(8, 1),
        activation_bytes=Fraction(8, 1),
        accum_format="fp64",
    ),
    "fp32": PrecisionSpec(
        name="fp32",
        u=_U_FP32,
        u_accum=_U_FP32,
        min_normal=pow2_fraction(-126),
        max_normal=_ieee_max_normal(23, 127),
        mantissa_bits=23,
        significand_bits=24,
        block_size=1,
        storage_bytes=Fraction(4, 1),
        activation_bytes=Fraction(4, 1),
        accum_format="fp32",
    ),
    "tf32": PrecisionSpec(
        name="tf32",
        u=_U_FP16,
        u_accum=_U_FP32,
        min_normal=pow2_fraction(-126),
        max_normal=_ieee_max_normal(10, 127),
        mantissa_bits=10,
        significand_bits=11,
        block_size=1,
        storage_bytes=Fraction(4, 1),
        activation_bytes=Fraction(4, 1),
        accum_format="fp32",
    ),
    "bf16": PrecisionSpec(
        name="bf16",
        u=_U_BF16,
        u_accum=_U_FP32,
        min_normal=pow2_fraction(-126),
        max_normal=_ieee_max_normal(7, 127),
        mantissa_bits=7,
        significand_bits=8,
        block_size=1,
        storage_bytes=Fraction(2, 1),
        activation_bytes=Fraction(2, 1),
        accum_format="fp32",
    ),
    "fp16": PrecisionSpec(
        name="fp16",
        u=_U_FP16,
        u_accum=_U_FP32,
        min_normal=pow2_fraction(-14),
        max_normal=Fraction(65504, 1),
        mantissa_bits=10,
        significand_bits=11,
        block_size=1,
        storage_bytes=Fraction(2, 1),
        activation_bytes=Fraction(2, 1),
        accum_format="fp32",
    ),
    "fp16_accum": PrecisionSpec(
        name="fp16_accum",
        u=_U_FP16,
        u_accum=_U_FP16,
        min_normal=pow2_fraction(-14),
        max_normal=Fraction(65504, 1),
        mantissa_bits=10,
        significand_bits=11,
        block_size=1,
        storage_bytes=Fraction(2, 1),
        activation_bytes=Fraction(2, 1),
        accum_format="fp16",
    ),
    "fp8_e4m3": PrecisionSpec(
        name="fp8_e4m3",
        u=_U_FP8_E4M3,
        u_accum=_U_FP32,
        min_normal=pow2_fraction(-6),
        max_normal=Fraction(448, 1),
        mantissa_bits=3,
        significand_bits=4,
        block_size=1,
        storage_bytes=Fraction(1, 1),
        activation_bytes=Fraction(1, 1),
        accum_format="fp32",
        overflow_is_nan=True,
    ),
    "fp8_e5m2": PrecisionSpec(
        name="fp8_e5m2",
        u=_U_FP8_E5M2,
        u_accum=_U_FP32,
        min_normal=pow2_fraction(-14),
        max_normal=Fraction(57344, 1),
        mantissa_bits=2,
        significand_bits=3,
        block_size=1,
        storage_bytes=Fraction(1, 1),
        activation_bytes=Fraction(1, 1),
        accum_format="fp32",
    ),
    "mxfp8": PrecisionSpec(
        name="mxfp8",
        u=_U_FP8_E4M3,
        u_accum=_U_FP32,
        min_normal=pow2_fraction(-6),
        max_normal=Fraction(448, 1),
        mantissa_bits=3,
        significand_bits=4,
        block_size=32,
        storage_bytes=Fraction(33, 32),  # 1 byte E4M3 + 1/32 byte E8M0 scale = 1.03125 B
        activation_bytes=Fraction(33, 32),
        accum_format="fp32",
        scale_format="e8m0",
        scale_min=pow2_fraction(-127),
        scale_max=pow2_fraction(127),
        scale_is_pow2=True,
        overflow_is_nan=True,
    ),
    "nvfp4": PrecisionSpec(
        name="nvfp4",
        u=_U_FP4_E2M1,
        u_accum=_U_FP32,
        min_normal=Fraction(1, 1),
        max_normal=Fraction(6, 1),
        mantissa_bits=1,
        significand_bits=2,
        block_size=16,
        storage_bytes=Fraction(9, 16),  # 0.5 byte E2M1 + 1/16 byte FP8 E4M3 scale = 0.5625 B
        activation_bytes=Fraction(9, 16),
        accum_format="fp32",
        scale_format="fp8_e4m3",
        scale_min=pow2_fraction(-6),
        scale_max=Fraction(448, 1),
        scale_is_pow2=False,
    ),
    "int8": PrecisionSpec(
        name="int8",
        u=Fraction(1, 254),  # symmetric [-127, 127]: half-LSB = 1 / (2 * 127)
        u_accum=_U_FP32,
        min_normal=Fraction(1, 1),
        max_normal=Fraction(127, 1),
        mantissa_bits=7,
        significand_bits=8,
        block_size=128,
        storage_bytes=Fraction(1, 1),
        activation_bytes=Fraction(1, 1),
        accum_format="fp32",
        scale_format="fp32",
        scale_min=pow2_fraction(-126),
        scale_max=_ieee_max_normal(23, 127),
        scale_is_pow2=False,
    ),
    "w4a16": PrecisionSpec(
        name="w4a16",
        u=Fraction(1, 16),  # 4-bit group-quantized weight error (2^-4)
        u_accum=_U_FP32,
        min_normal=Fraction(1, 1),
        max_normal=Fraction(7, 1),  # symmetric signed 4-bit [-7, 7]
        mantissa_bits=3,
        significand_bits=4,
        block_size=128,
        storage_bytes=Fraction(1, 2),
        activation_bytes=Fraction(2, 1),
        accum_format="fp32",
        scale_format="fp16",
        scale_min=pow2_fraction(-14),
        scale_max=Fraction(65504, 1),
        scale_is_pow2=False,
        u_activation=_U_FP16,
        activation_format="fp16",
    ),
}

_FORMAT_ALIASES: dict[str, str] = {
    "float64": "fp64",
    "double": "fp64",
    "float32": "fp32",
    "float": "fp32",
    "tfloat32": "tf32",
    "bfloat16": "bf16",
    "float16": "fp16",
    "half": "fp16",
    "fp16_acc": "fp16_accum",
    "fp16_fp16acc": "fp16_accum",
    "half_accum": "fp16_accum",
    "fp8": "fp8_e4m3",
    "float8": "fp8_e4m3",
    "float8_e4m3fn": "fp8_e4m3",
    "float8_e5m2": "fp8_e5m2",
    "mx_fp8": "mxfp8",
    "fp8_block": "mxfp8",
    "nv_fp4": "nvfp4",
    "fp4_block16": "nvfp4",
    "qint8": "int8",
    "awq": "w4a16",
    "gptq": "w4a16",
}

DEFAULT_CANDIDATE_FORMATS: tuple[str, ...] = tuple(PRECISION_CATALOG.keys())


def normalize_format_name(fmt: str) -> str:
    key = str(fmt).strip().lower().removeprefix("torch.")
    return _FORMAT_ALIASES.get(key, key)


def get_precision_spec(fmt: str) -> PrecisionSpec:
    canon = normalize_format_name(fmt)
    if canon not in PRECISION_CATALOG:
        raise KeyError(
            f"Unknown precision format {fmt!r}; expected one of {sorted(PRECISION_CATALOG)}"
        )
    return PRECISION_CATALOG[canon]


# ============================================================================
# 2. Exact Rational Affine Arithmetic & Interval Envelope
# ============================================================================


@dataclass(frozen=True)
class IntervalEnvelope:
    """Exact closed rational interval `[lo, hi]`."""

    lo: Fraction
    hi: Fraction

    def __post_init__(self) -> None:
        lo_f = to_fraction(self.lo)
        hi_f = to_fraction(self.hi)
        if lo_f > hi_f:
            raise ValueError(f"Invalid IntervalEnvelope: lo ({lo_f}) > hi ({hi_f})")
        object.__setattr__(self, "lo", lo_f)
        object.__setattr__(self, "hi", hi_f)

    @property
    def center(self) -> Fraction:
        return (self.lo + self.hi) / Fraction(2, 1)

    @property
    def radius(self) -> Fraction:
        return (self.hi - self.lo) / Fraction(2, 1)

    @property
    def width(self) -> Fraction:
        return self.hi - self.lo

    @property
    def max_abs(self) -> Fraction:
        return max(abs(self.lo), abs(self.hi))

    def contains(self, x: Fraction | int | float) -> bool:
        xf = to_fraction(x)
        return self.lo <= xf <= self.hi

    def __neg__(self) -> IntervalEnvelope:
        return IntervalEnvelope(-self.hi, -self.lo)

    def __add__(self, other: IntervalEnvelope | Fraction | int | float) -> IntervalEnvelope:
        if isinstance(other, IntervalEnvelope):
            return IntervalEnvelope(self.lo + other.lo, self.hi + other.hi)
        c = to_fraction(other)
        return IntervalEnvelope(self.lo + c, self.hi + c)

    def __radd__(self, other: Fraction | int | float) -> IntervalEnvelope:
        return self.__add__(other)

    def __sub__(self, other: IntervalEnvelope | Fraction | int | float) -> IntervalEnvelope:
        if isinstance(other, IntervalEnvelope):
            return IntervalEnvelope(self.lo - other.hi, self.hi - other.lo)
        c = to_fraction(other)
        return IntervalEnvelope(self.lo - c, self.hi - c)

    def __rsub__(self, other: Fraction | int | float) -> IntervalEnvelope:
        c = to_fraction(other)
        return IntervalEnvelope(c - self.hi, c - self.lo)

    def scale(self, c: Fraction | int | float) -> IntervalEnvelope:
        cf = to_fraction(c)
        if cf >= 0:
            return IntervalEnvelope(cf * self.lo, cf * self.hi)
        return IntervalEnvelope(cf * self.hi, cf * self.lo)

    def __mul__(self, other: IntervalEnvelope | Fraction | int | float) -> IntervalEnvelope:
        if isinstance(other, IntervalEnvelope):
            prods = (
                self.lo * other.lo,
                self.lo * other.hi,
                self.hi * other.lo,
                self.hi * other.hi,
            )
            return IntervalEnvelope(min(prods), max(prods))
        return self.scale(other)

    def __rmul__(self, other: Fraction | int | float) -> IntervalEnvelope:
        return self.scale(other)

    def to_dict(self) -> dict[str, Any]:
        return {
            "lo": float(self.lo),
            "hi": float(self.hi),
            "center": float(self.center),
            "radius": float(self.radius),
            "lo_rat": _frac_pair(self.lo),
            "hi_rat": _frac_pair(self.hi),
        }


@dataclass(frozen=True)
class AffineForm:
    """Exact rational Affine Form `center + sum_i coeffs[i] * eps_i` (`|eps_i| <= 1`).

    Mirrors `Proofline.ErrorPareto.AffineForm` in `SoundErrorParetoBounds.lean`.
    Tracks shared noise symbols so correlated cancellations (`x - x == 0`) and
    damped residual skips (`y = x + (-alpha)*x + err`) avoid interval explosion.
    """

    center: Fraction
    _terms: tuple[tuple[int, Fraction], ...] = ()

    def __init__(
        self,
        center: Fraction | int | float,
        coeffs: Mapping[int, Fraction | int | float] | Sequence[tuple[int, Fraction | int | float]] = (),
    ) -> None:
        c = to_fraction(center)
        acc: dict[int, Fraction] = {}
        items = coeffs.items() if isinstance(coeffs, Mapping) else coeffs
        for idx, val in items:
            if not isinstance(idx, int) or isinstance(idx, bool) or idx < 0:
                raise ValueError(f"Noise symbol id must be non-negative int, got {idx!r}")
            vf = to_fraction(val)
            if vf != 0:
                acc[idx] = acc.get(idx, Fraction(0, 1)) + vf
        cleaned = tuple((k, v) for k, v in sorted(acc.items()) if v != 0)
        object.__setattr__(self, "center", c)
        object.__setattr__(self, "_terms", cleaned)

    @classmethod
    def constant(cls, val: Fraction | int | float) -> AffineForm:
        return cls(to_fraction(val), ())

    @classmethod
    def from_interval(
        cls,
        lo: Fraction | int | float,
        hi: Fraction | int | float,
        noise_id: int,
    ) -> AffineForm:
        env = IntervalEnvelope(to_fraction(lo), to_fraction(hi))
        return cls(env.center, ((noise_id, env.radius),))

    @classmethod
    def from_center_radius(
        cls,
        center: Fraction | int | float,
        radius: Fraction | int | float,
        noise_id: int,
    ) -> AffineForm:
        rad = to_fraction(radius)
        if rad < 0:
            raise ValueError(f"AffineForm radius must be >= 0, got {rad}")
        return cls(center, ((noise_id, rad),))

    @property
    def coeffs(self) -> dict[int, Fraction]:
        return dict(self._terms)

    @property
    def radius(self) -> Fraction:
        return sum((abs(v) for _, v in self._terms), Fraction(0, 1))

    def to_interval(self) -> IntervalEnvelope:
        r = self.radius
        return IntervalEnvelope(self.center - r, self.center + r)

    def eval(self, noise_values: Mapping[int, Fraction | int | float]) -> Fraction:
        """Evaluate `center + sum_i x_i * eps_i` for a concrete noise valuation `|eps_i| <= 1`."""
        total = self.center
        for idx, coeff in self._terms:
            eps = to_fraction(noise_values.get(idx, Fraction(0, 1)))
            if abs(eps) > 1:
                raise ValueError(f"Noise symbol eps[{idx}]={eps} violates |eps| <= 1")
            total += coeff * eps
        return total

    def attaining_noise(self, *, maximize: bool = True) -> dict[int, Fraction]:
        """Constructive noise vector in `{-1, +1}` attaining `center + radius` (or `- radius`)."""
        sign = Fraction(1, 1) if maximize else Fraction(-1, 1)
        return {
            idx: (sign if coeff >= 0 else -sign)
            for idx, coeff in self._terms
        }

    def add_noise(self, noise_id: int, radius: Fraction | int | float) -> AffineForm:
        """Inject a fresh (or additional) rounding-error term `radius * eps_{noise_id}`."""
        rf = to_fraction(radius)
        if rf == 0:
            return self
        merged = self.coeffs
        merged[noise_id] = merged.get(noise_id, Fraction(0, 1)) + rf
        return AffineForm(self.center, merged)

    def __neg__(self) -> AffineForm:
        return AffineForm(-self.center, tuple((k, -v) for k, v in self._terms))

    def __add__(self, other: AffineForm | Fraction | int | float) -> AffineForm:
        if isinstance(other, AffineForm):
            merged = self.coeffs
            for k, v in other._terms:
                merged[k] = merged.get(k, Fraction(0, 1)) + v
            return AffineForm(self.center + other.center, merged)
        return AffineForm(self.center + to_fraction(other), self._terms)

    def __radd__(self, other: Fraction | int | float) -> AffineForm:
        return self.__add__(other)

    def __sub__(self, other: AffineForm | Fraction | int | float) -> AffineForm:
        if isinstance(other, AffineForm):
            merged = self.coeffs
            for k, v in other._terms:
                merged[k] = merged.get(k, Fraction(0, 1)) - v
            return AffineForm(self.center - other.center, merged)
        return AffineForm(self.center - to_fraction(other), self._terms)

    def __rsub__(self, other: Fraction | int | float) -> AffineForm:
        return (-self).__add__(other)

    def scale(self, c: Fraction | int | float) -> AffineForm:
        cf = to_fraction(c)
        if cf == 0:
            return AffineForm.constant(Fraction(0, 1))
        return AffineForm(cf * self.center, tuple((k, cf * v) for k, v in self._terms))

    def __mul__(self, scalar: Fraction | int | float) -> AffineForm:
        if isinstance(scalar, AffineForm):
            raise TypeError(
                "AffineForm * AffineForm is nonlinear; use scalar multiplication or "
                "affine_dot_with_rounding / affine_matmul_with_rounding."
            )
        return self.scale(scalar)

    def __rmul__(self, scalar: Fraction | int | float) -> AffineForm:
        return self.scale(scalar)

    def __truediv__(self, scalar: Fraction | int | float) -> AffineForm:
        cf = to_fraction(scalar)
        if cf == 0:
            raise ZeroDivisionError("Cannot divide AffineForm by zero")
        return self.scale(Fraction(1, 1) / cf)


def affine_dot_with_rounding(
    weights: Sequence[Fraction | int | float],
    inputs: Sequence[AffineForm],
    u_accum: Fraction | int | float,
    *,
    u_in: Fraction | int | float = Fraction(0, 1),
    noise_id: int,
) -> AffineForm:
    """Compute linear dot product `sum_j w_j * x_j` in Affine Arithmetic with sound Higham roundoff.

    Preserves all correlated input noise terms across `inputs` and injects one fresh
    noise symbol `noise_id` bounding the mixed-precision forward rounding error:
      `((1 + u_in)^2 * (1 + gamma_K(u_accum)) - 1) * sum_j |w_j| * max_abs(x_j)`.
    """
    if len(weights) != len(inputs):
        raise ValueError(f"weights length ({len(weights)}) != inputs length ({len(inputs)})")
    k = len(weights)
    if k == 0:
        return AffineForm.constant(Fraction(0, 1))

    acc = AffineForm.constant(Fraction(0, 1))
    abs_dot_upper = Fraction(0, 1)
    for w, x in zip(weights, inputs):
        wf = to_fraction(w)
        acc = acc + x.scale(wf)
        abs_dot_upper += abs(wf) * x.to_interval().max_abs

    uin = to_fraction(u_in)
    gam = higham_gamma(u_accum, k)
    err_factor = ((Fraction(1, 1) + uin) ** 2) * (Fraction(1, 1) + gam) - Fraction(1, 1)
    roundoff_rad = err_factor * abs_dot_upper
    return acc.add_noise(noise_id, roundoff_rad)


def affine_matmul_with_rounding(
    weight_rows: Sequence[Sequence[Fraction | int | float]],
    inputs: Sequence[AffineForm],
    u_accum: Fraction | int | float,
    *,
    u_in: Fraction | int | float = Fraction(0, 1),
    start_noise_id: int,
) -> list[AffineForm]:
    """Apply affine matrix-vector multiply with per-row Higham roundoff symbols."""
    return [
        affine_dot_with_rounding(
            row,
            inputs,
            u_accum,
            u_in=u_in,
            noise_id=start_noise_id + idx,
        )
        for idx, row in enumerate(weight_rows)
    ]


# ============================================================================
# Hardware Rate Interoperability (Proofline GPU / Duck-Typed / Preset JSON)
# ============================================================================


@dataclass(frozen=True)
class DeviceRates:
    """Lightweight pure-Python GPU/accelerator throughput & bandwidth spec.

    Duck-type compatible with `proofline.hardware.devices.GPU`: exposes `.name`,
    `.BW`, and `.peak_flops(dtype)` with zero native or external dependencies.
    """

    name: str
    BW: float | Fraction
    F: float | Fraction
    F_fp32: float | Fraction | None = None
    F_tf32: float | Fraction | None = None
    F_fp8: float | Fraction | None = None
    F_fp4: float | Fraction | None = None
    F_int8: float | Fraction | None = None
    fp16_accum_multiplier: float = 1.0
    supports_bf16: bool = True
    supports_fp8: bool = True
    supports_fp4: bool = False
    format_rates: tuple[tuple[str, float], ...] = ()

    def peak_flops(self, dtype: str = "bf16") -> float:
        fmt = normalize_format_name(dtype)
        raw_overrides = {str(k).strip().lower(): float(v) for k, v in self.format_rates}
        if fmt in raw_overrides:
            return raw_overrides[fmt]
        if fmt in ("fp8_e4m3", "fp8_e5m2") and "fp8" in raw_overrides:
            return raw_overrides["fp8"]
        overrides = {normalize_format_name(k): float(v) for k, v in self.format_rates}
        if fmt in overrides:
            return overrides[fmt]
        f_base = float(self.F)
        f_fp32 = float(self.F_fp32) if self.F_fp32 is not None else 0.5 * f_base
        if fmt == "fp64":
            return 0.5 * f_fp32
        if fmt == "fp32":
            return f_fp32
        if fmt == "tf32":
            return float(self.F_tf32) if self.F_tf32 is not None else f_fp32
        if fmt in ("bf16", "fp16", "w4a16"):
            return f_base
        if fmt == "fp16_accum":
            return max(f_base, f_base * float(self.fp16_accum_multiplier))
        if fmt in ("fp8_e4m3", "fp8_e5m2"):
            return float(self.F_fp8) if self.F_fp8 is not None else 2.0 * f_base
        if fmt == "mxfp8":
            if self.supports_fp8:
                return float(self.F_fp8) if self.F_fp8 is not None else 2.0 * f_base
            return f_base
        if fmt == "nvfp4":
            if self.supports_fp4:
                if self.F_fp4 is not None:
                    return float(self.F_fp4)
                if self.F_fp8 is not None:
                    return 2.0 * float(self.F_fp8)
                return 4.0 * f_base
            if self.supports_fp8:
                return float(self.F_fp8) if self.F_fp8 is not None else 2.0 * f_base
            return f_base
        if fmt == "int8":
            if self.F_int8 is not None:
                return float(self.F_int8)
            if self.F_fp8 is not None:
                return float(self.F_fp8)
            return 2.0 * f_base
        return f_base


def _load_preset_from_json(preset_name: str) -> DeviceRates:
    data_path = Path(__file__).resolve().parent.parent / "config" / "data" / "devices.json"
    raw = json.loads(data_path.read_text(encoding="utf-8"))
    key = preset_name.strip().lower().replace("-", "_")
    if key not in raw:
        raise KeyError(f"Unknown GPU preset {preset_name!r}; available: {sorted(raw)[:12]}...")

    def resolve_entry(k: str) -> dict[str, Any]:
        entry = dict(raw[k])
        parent = entry.pop("extends", None)
        if parent is not None:
            merged = resolve_entry(parent)
            merged.update(entry)
            return merged
        return entry

    row = resolve_entry(key)
    return DeviceRates(
        name=str(row.get("name", key)),
        BW=float(row["BW"]),
        F=float(row["F"]),
        F_fp32=row.get("F_fp32"),
        F_tf32=row.get("F_tf32"),
        F_fp8=row.get("F_fp8"),
        F_fp4=row.get("F_fp4"),
        F_int8=row.get("F_int8"),
        fp16_accum_multiplier=float(row.get("fp16_accum_multiplier", 1.0)),
        supports_bf16=bool(row.get("supports_bf16", True)),
        supports_fp8=bool(row.get("supports_fp8", False)),
        supports_fp4=bool(row.get("supports_fp4", False)),
    )


def resolve_gpu(gpu: Any) -> Any:
    """Resolve a Proofline `GPU`, duck-typed spec, or preset name string."""
    if isinstance(gpu, str):
        try:
            from proofline.hardware.devices import GPU_PRESETS  # lazy optional import

            key = gpu.strip().lower().replace("-", "_")
            if gpu in GPU_PRESETS:
                return GPU_PRESETS[gpu]
            if key in GPU_PRESETS:
                return GPU_PRESETS[key]
        except Exception:
            pass
        return _load_preset_from_json(gpu)
    if not hasattr(gpu, "BW") or not callable(getattr(gpu, "peak_flops", None)):
        raise TypeError(
            "gpu must expose numeric `.BW` and callable `.peak_flops(fmt)` "
            "(e.g., `proofline.hardware.devices.GPU` or `DeviceRates`)"
        )
    return gpu


def _gpu_peak_flops_exact(gpu: Any, fmt: str) -> Fraction:
    canon = normalize_format_name(fmt)
    val = gpu.peak_flops(canon)
    fval = to_fraction(val)
    if fval <= 0:
        raise ValueError(f"GPU peak_flops({fmt!r}) must be > 0, got {val}")
    return fval


def _gpu_bw_exact(gpu: Any) -> Fraction:
    bw = to_fraction(gpu.BW)
    if bw <= 0:
        raise ValueError(f"GPU BW must be > 0, got {gpu.BW}")
    return bw


# ============================================================================
# 3. LayerErrorSpec & Graph Error + Latency Analysis
# ============================================================================


@dataclass(frozen=True)
class LayerErrorSpec:
    """Algorithmic, numerical, and dynamic-range specification of a single layer."""

    name: str
    flops: Fraction
    param_elements: Fraction
    act_elements: Fraction
    reduction_k: int
    lipschitz: Fraction = Fraction(1, 1)
    condition_number: Fraction = Fraction(1, 1)
    act_max_abs: Fraction = Fraction(1, 1)
    act_min_sig: Fraction = Fraction(0, 1)
    weight_max_abs: Fraction = Fraction(1, 1)
    weight_min_sig: Fraction = Fraction(0, 1)

    def __post_init__(self) -> None:
        flops_f = to_fraction(self.flops)
        param_f = to_fraction(self.param_elements)
        act_f = to_fraction(self.act_elements)
        lip_f = to_fraction(self.lipschitz)
        cond_f = to_fraction(self.condition_number)
        amax_f = to_fraction(self.act_max_abs)
        amin_f = to_fraction(self.act_min_sig)
        wmax_f = to_fraction(self.weight_max_abs)
        wmin_f = to_fraction(self.weight_min_sig)

        if flops_f < 0:
            raise ValueError(f"Layer {self.name}: flops must be >= 0, got {flops_f}")
        if param_f < 0 or act_f < 0:
            raise ValueError(f"Layer {self.name}: element counts must be >= 0")
        if self.reduction_k < 0:
            raise ValueError(f"Layer {self.name}: reduction_k must be >= 0")
        if lip_f < 0:
            raise ValueError(f"Layer {self.name}: lipschitz must be >= 0, got {lip_f}")
        if cond_f < 1:
            raise ValueError(f"Layer {self.name}: condition_number must be >= 1, got {cond_f}")
        if amax_f < 0 or amin_f < 0 or wmax_f < 0 or wmin_f < 0:
            raise ValueError(f"Layer {self.name}: dynamic-range magnitudes must be >= 0")

        object.__setattr__(self, "flops", flops_f)
        object.__setattr__(self, "param_elements", param_f)
        object.__setattr__(self, "act_elements", act_f)
        object.__setattr__(self, "lipschitz", lip_f)
        object.__setattr__(self, "condition_number", cond_f)
        object.__setattr__(self, "act_max_abs", amax_f)
        object.__setattr__(self, "act_min_sig", amin_f)
        object.__setattr__(self, "weight_max_abs", wmax_f)
        object.__setattr__(self, "weight_min_sig", wmin_f)

    def traffic_bytes(self, spec: PrecisionSpec) -> Fraction:
        """Total HBM traffic `Q(fmt) = param_elements * storage_bytes + act_elements * act_bytes`."""
        return self.param_elements * spec.storage_bytes + self.act_elements * spec.activation_bytes


@dataclass(frozen=True)
class LayerAnalysis:
    """Per-layer sound error, range-safety, and roofline latency certificate."""

    layer_name: str
    fmt: str
    compute_time_s: Fraction
    memory_time_s: Fraction
    latency_s: Fraction
    bottleneck: str
    accum_valid: bool
    gamma_k: Fraction | None
    local_error: Fraction | None
    error_weight: Fraction
    weighted_error: Fraction | None
    act_range_cert: DynamicRangeCert
    weight_range_cert: DynamicRangeCert
    range_safe: bool

    def to_dict(self) -> dict[str, Any]:
        return {
            "layer_name": self.layer_name,
            "fmt": self.fmt,
            "compute_time_s": float(self.compute_time_s),
            "memory_time_s": float(self.memory_time_s),
            "latency_s": float(self.latency_s),
            "bottleneck": self.bottleneck,
            "accum_valid": self.accum_valid,
            "gamma_k": float(self.gamma_k) if self.gamma_k is not None else None,
            "local_error": float(self.local_error) if self.local_error is not None else None,
            "error_weight": float(self.error_weight),
            "weighted_error": float(self.weighted_error) if self.weighted_error is not None else None,
            "act_range_cert": self.act_range_cert.to_dict(),
            "weight_range_cert": self.weight_range_cert.to_dict(),
            "range_safe": self.range_safe,
        }


@dataclass(frozen=True)
class GraphErrorLatencyReport:
    """Complete certified error-bound and hardware-latency report for a graph assignment."""

    gpu_name: str
    assignment: tuple[str, ...]
    recurrent_steps: int
    initial_error: Fraction
    block_lipschitz: Fraction
    recurrent_regime: str
    geom_factor: Fraction
    block_local_error: Fraction | None
    error_upper_bound: Fraction | None
    asymptotic_error_ceiling: Fraction | None
    latency_floor_s: Fraction
    fp32_latency_floor_s: Fraction
    speedup_vs_fp32: Fraction
    range_safe: bool
    accum_valid: bool
    layers: tuple[LayerAnalysis, ...]

    def to_dict(self) -> dict[str, Any]:
        return {
            "gpu_name": self.gpu_name,
            "assignment": list(self.assignment),
            "recurrent_steps": self.recurrent_steps,
            "initial_error": float(self.initial_error),
            "block_lipschitz": float(self.block_lipschitz),
            "recurrent_regime": self.recurrent_regime,
            "geom_factor": float(self.geom_factor),
            "block_local_error": (
                float(self.block_local_error) if self.block_local_error is not None else None
            ),
            "error_upper_bound": (
                float(self.error_upper_bound) if self.error_upper_bound is not None else None
            ),
            "asymptotic_error_ceiling": (
                float(self.asymptotic_error_ceiling)
                if self.asymptotic_error_ceiling is not None
                else None
            ),
            "latency_floor_s": float(self.latency_floor_s),
            "fp32_latency_floor_s": float(self.fp32_latency_floor_s),
            "speedup_vs_fp32": float(self.speedup_vs_fp32),
            "range_safe": self.range_safe,
            "accum_valid": self.accum_valid,
            "layers": [la.to_dict() for la in self.layers],
        }


def _evaluate_layer_option(
    layer: LayerErrorSpec,
    fmt: str,
    gpu_obj: Any,
    bw: Fraction,
    err_weight: Fraction,
) -> LayerAnalysis:
    spec = get_precision_spec(fmt)
    f_eff = _gpu_peak_flops_exact(gpu_obj, spec.name)
    q_bytes = layer.traffic_bytes(spec)

    t_comp = layer.flops / f_eff
    t_mem = q_bytes / bw
    if t_comp > t_mem:
        t_lat = t_comp
        bottleneck = "compute"
    elif t_mem > t_comp:
        t_lat = t_mem
        bottleneck = "memory"
    else:
        t_lat = t_comp
        bottleneck = "balanced"

    act_cert = spec.check_activation_range(layer.act_max_abs, layer.act_min_sig)
    wt_cert = spec.check_weight_range(layer.weight_max_abs, layer.weight_min_sig)

    nu = Fraction(layer.reduction_k, 1) * spec.u_accum
    if nu < 1:
        accum_valid = True
        gam = higham_gamma(spec.u_accum, layer.reduction_k)
        # Mixed-precision forward bound (Lean Theorem 1.5):
        # ((1 + u_w) * (1 + u_a) * (1 + gamma_K(u_accum)) - 1) * condition_number
        local_err: Fraction | None = (
            (Fraction(1, 1) + spec.effective_u_weight)
            * (Fraction(1, 1) + spec.effective_u_activation)
            * (Fraction(1, 1) + gam)
            - Fraction(1, 1)
        ) * layer.condition_number
        weighted_err: Fraction | None = err_weight * local_err
    else:
        accum_valid = False
        gam = None
        local_err = None
        weighted_err = None

    range_safe = accum_valid and act_cert.safe and wt_cert.safe
    return LayerAnalysis(
        layer_name=layer.name,
        fmt=spec.name,
        compute_time_s=t_comp,
        memory_time_s=t_mem,
        latency_s=t_lat,
        bottleneck=bottleneck,
        accum_valid=accum_valid,
        gamma_k=gam,
        local_error=local_err,
        error_weight=err_weight,
        weighted_error=weighted_err,
        act_range_cert=act_cert,
        weight_range_cert=wt_cert,
        range_safe=range_safe,
    )


def _compute_layer_propagation_weights(
    layers: Sequence[LayerErrorSpec],
    recurrent_steps: int,
) -> tuple[Fraction, Fraction, tuple[Fraction, ...], tuple[Fraction, ...]]:
    """Compute exact sequential suffix Lipschitz products and `K`-step recurrent weights.

    Mirrors Lean Theorems 3.8 & 3.9 (`sequential_layers_affine_decomposition` and
    `recurrent_block_error_linear_decomposition`):
      `e_K = L_blk^K * e_0 + sum_i (geomSum(L_blk, K) * suffix_i) * delta_i`.
    """
    n = len(layers)
    suffix = [Fraction(1, 1)] * n
    running = Fraction(1, 1)
    for i in range(n - 1, -1, -1):
        suffix[i] = running
        running *= layers[i].lipschitz
    block_lip = running
    g_fac = geom_sum(block_lip, recurrent_steps)
    err_weights = tuple(g_fac * s for s in suffix)
    return block_lip, g_fac, tuple(suffix), err_weights


def _normalize_assignment(
    layers: Sequence[LayerErrorSpec],
    assignment: str | Sequence[str] | Mapping[str, str],
) -> tuple[str, ...]:
    if isinstance(assignment, str):
        canon = normalize_format_name(assignment)
        return tuple(canon for _ in layers)
    if isinstance(assignment, Mapping):
        missing = [layer.name for layer in layers if layer.name not in assignment]
        if missing:
            raise KeyError(f"Assignment mapping missing layers: {missing}")
        return tuple(normalize_format_name(assignment[layer.name]) for layer in layers)
    if len(assignment) != len(layers):
        raise ValueError(
            f"Assignment length ({len(assignment)}) != number of layers ({len(layers)})"
        )
    return tuple(normalize_format_name(f) for f in assignment)


def analyze_graph_error_and_latency(
    layers: Sequence[LayerErrorSpec],
    assignment: str | Sequence[str] | Mapping[str, str],
    gpu: Any,
    *,
    recurrent_steps: int = 1,
    initial_error: Fraction | int | float = Fraction(0, 1),
) -> GraphErrorLatencyReport:
    """Compute sound end-to-end error bound, dynamic-range safety, and hardware latency floor.

    Propagates error sequentially through `layers` and across `recurrent_steps = K` passes
    via the exact Lipschitz recurrence `e_{k+1} = L * e_k + delta`.
    """
    if len(layers) == 0:
        raise ValueError("layers must be non-empty")
    if recurrent_steps < 1:
        raise ValueError(f"recurrent_steps must be >= 1, got {recurrent_steps}")
    e0 = to_fraction(initial_error)
    if e0 < 0:
        raise ValueError(f"initial_error must be >= 0, got {e0}")

    gpu_obj = resolve_gpu(gpu)
    bw = _gpu_bw_exact(gpu_obj)
    fmt_tuple = _normalize_assignment(layers, assignment)

    block_lip, g_fac, suffix_weights, err_weights = _compute_layer_propagation_weights(
        layers, recurrent_steps
    )
    if block_lip < 1:
        regime = "contractive"
    elif block_lip == 1:
        regime = "neutral"
    else:
        regime = "expansive"

    analyses: list[LayerAnalysis] = []
    single_step_lat = Fraction(0, 1)
    single_step_fp32_lat = Fraction(0, 1)
    fp32_spec = PRECISION_CATALOG["fp32"]
    f_fp32 = _gpu_peak_flops_exact(gpu_obj, "fp32")

    for layer, fmt, ew in zip(layers, fmt_tuple, err_weights):
        la = _evaluate_layer_option(layer, fmt, gpu_obj, bw, ew)
        analyses.append(la)
        single_step_lat += la.latency_s

        fp32_t = max(layer.flops / f_fp32, layer.traffic_bytes(fp32_spec) / bw)
        single_step_fp32_lat += fp32_t

    r_frac = Fraction(recurrent_steps, 1)
    total_lat = r_frac * single_step_lat
    total_fp32_lat = r_frac * single_step_fp32_lat
    speedup = (total_fp32_lat / total_lat) if total_lat > 0 else Fraction(1, 1)

    all_accum_valid = all(la.accum_valid for la in analyses)
    all_range_safe = all(la.range_safe for la in analyses)

    if all_accum_valid:
        block_local_err: Fraction | None = sum(
            (sw * la.local_error for sw, la in zip(suffix_weights, analyses) if la.local_error is not None),
            Fraction(0, 1),
        )
        total_err: Fraction | None = (block_lip ** recurrent_steps) * e0 + g_fac * block_local_err
        asym_ceil: Fraction | None = (
            block_local_err / (Fraction(1, 1) - block_lip) if block_lip < 1 else None
        )
    else:
        block_local_err = None
        total_err = None
        asym_ceil = None

    return GraphErrorLatencyReport(
        gpu_name=str(getattr(gpu_obj, "name", "custom_gpu")),
        assignment=fmt_tuple,
        recurrent_steps=recurrent_steps,
        initial_error=e0,
        block_lipschitz=block_lip,
        recurrent_regime=regime,
        geom_factor=g_fac,
        block_local_error=block_local_err,
        error_upper_bound=total_err,
        asymptotic_error_ceiling=asym_ceil,
        latency_floor_s=total_lat,
        fp32_latency_floor_s=total_fp32_lat,
        speedup_vs_fp32=speedup,
        range_safe=all_range_safe,
        accum_valid=all_accum_valid,
        layers=tuple(analyses),
    )


# ============================================================================
# 4. Certified Mixed-Precision Pareto Frontier (Exact DP with Dominance Pruning)
# ============================================================================


@dataclass(frozen=True)
class ParetoPoint:
    """Single non-dominated point on the certified precision-speedup Pareto frontier."""

    assignment: tuple[str, ...]
    latency_floor_s: Fraction
    error_upper_bound: Fraction
    range_safe: bool
    speedup_vs_fp32: Fraction
    analysis: GraphErrorLatencyReport

    def to_dict(self) -> dict[str, Any]:
        return {
            "assignment": list(self.assignment),
            "latency_floor_s": float(self.latency_floor_s),
            "error_upper_bound": float(self.error_upper_bound),
            "range_safe": self.range_safe,
            "speedup_vs_fp32": float(self.speedup_vs_fp32),
            "latency_rat": _frac_pair(self.latency_floor_s),
            "error_rat": _frac_pair(self.error_upper_bound),
        }


@dataclass(frozen=True)
class _LayerOption:
    fmt: str
    lat: Fraction  # includes recurrent_steps multiplier
    err: Fraction  # includes recurrent_steps & suffix Lipschitz multiplier
    analysis: LayerAnalysis


def _prune_dominated_layer_options(options: Sequence[_LayerOption]) -> list[_LayerOption]:
    """Keep one representative per Pareto-undominated `(lat, err)` pair (strictly sorted by `lat` asc, `err` desc)."""
    ordered = sorted(options, key=lambda o: (o.lat, o.err, o.fmt))
    kept: list[_LayerOption] = []
    best_err: Fraction | None = None
    for opt in ordered:
        if best_err is None or opt.err < best_err:
            kept.append(opt)
            best_err = opt.err
    return kept


def _build_per_layer_safe_options(
    layers: Sequence[LayerErrorSpec],
    gpu_obj: Any,
    candidate_formats: Sequence[str],
    recurrent_steps: int,
    per_layer_formats: Sequence[Sequence[str]] | None = None,
) -> tuple[list[list[_LayerOption]], list[tuple[str, list[LayerAnalysis]]], Fraction, Fraction]:
    """Build per-layer safe options, unsafe diagnostics, block Lipschitz, and FP32 baseline latency."""
    bw = _gpu_bw_exact(gpu_obj)
    block_lip, _, _, err_weights = _compute_layer_propagation_weights(layers, recurrent_steps)
    r_frac = Fraction(recurrent_steps, 1)
    fp32_spec = PRECISION_CATALOG["fp32"]
    f_fp32 = _gpu_peak_flops_exact(gpu_obj, "fp32")

    fp32_total_lat = Fraction(0, 1)
    per_layer_safe: list[list[_LayerOption]] = []
    unsafe_layers: list[tuple[str, list[LayerAnalysis]]] = []

    if per_layer_formats is not None and len(per_layer_formats) != len(layers):
        raise ValueError(
            f"per_layer_formats length ({len(per_layer_formats)}) != layers length ({len(layers)})"
        )

    for idx, (layer, ew) in enumerate(zip(layers, err_weights)):
        fp32_total_lat += r_frac * max(layer.flops / f_fp32, layer.traffic_bytes(fp32_spec) / bw)
        fmts_raw = per_layer_formats[idx] if per_layer_formats is not None else candidate_formats
        seen: set[str] = set()
        safe_opts: list[_LayerOption] = []
        rejected: list[LayerAnalysis] = []
        for raw_f in fmts_raw:
            canon = normalize_format_name(raw_f)
            if canon in seen:
                continue
            seen.add(canon)
            la = _evaluate_layer_option(layer, canon, gpu_obj, bw, ew)
            if la.range_safe and la.weighted_error is not None:
                safe_opts.append(
                    _LayerOption(
                        fmt=canon,
                        lat=r_frac * la.latency_s,
                        err=la.weighted_error,
                        analysis=la,
                    )
                )
            else:
                rejected.append(la)
        if not safe_opts:
            unsafe_layers.append((layer.name, rejected))
        per_layer_safe.append(_prune_dominated_layer_options(safe_opts))

    return per_layer_safe, unsafe_layers, block_lip, fp32_total_lat


def compute_precision_pareto_frontier(
    layers: Sequence[LayerErrorSpec],
    gpu: Any,
    *,
    candidate_formats: Sequence[str] = DEFAULT_CANDIDATE_FORMATS,
    recurrent_steps: int = 1,
    initial_error: Fraction | int | float = Fraction(0, 1),
    per_layer_formats: Sequence[Sequence[str]] | None = None,
) -> list[ParetoPoint]:
    """Compute the exact certified non-dominated mixed-precision Pareto frontier.

    Uses exact dynamic programming with per-stage Pareto dominance pruning
    (justified by Lean Theorems 3.9 and 4.8: end-to-end error and latency are
    exact additive decompositions over layers, and dominated sub-assignments
    can never contribute to a non-dominated global assignment).

    Returns points sorted by ascending `latency_floor_s` (and strictly descending
    `error_upper_bound` and `speedup_vs_fp32`).
    """
    if len(layers) == 0:
        raise ValueError("layers must be non-empty")
    if recurrent_steps < 1:
        raise ValueError(f"recurrent_steps must be >= 1, got {recurrent_steps}")
    e0 = to_fraction(initial_error)
    if e0 < 0:
        raise ValueError(f"initial_error must be >= 0, got {e0}")

    gpu_obj = resolve_gpu(gpu)
    per_layer_safe, unsafe_layers, block_lip, _ = _build_per_layer_safe_options(
        layers, gpu_obj, candidate_formats, recurrent_steps, per_layer_formats
    )
    if unsafe_layers:
        return []

    base_err = (block_lip ** recurrent_steps) * e0
    # Frontier entries: (cum_lat, cum_err, assignment_tuple)
    frontier: list[tuple[Fraction, Fraction, tuple[str, ...]]] = [
        (Fraction(0, 1), base_err, ())
    ]

    for opts in per_layer_safe:
        candidates: list[tuple[Fraction, Fraction, tuple[str, ...]]] = []
        for cur_lat, cur_err, prefix in frontier:
            for opt in opts:
                candidates.append((cur_lat + opt.lat, cur_err + opt.err, prefix + (opt.fmt,)))
        candidates.sort(key=lambda item: (item[0], item[1], item[2]))
        pruned: list[tuple[Fraction, Fraction, tuple[str, ...]]] = []
        best_err: Fraction | None = None
        for lat, err, assign in candidates:
            if best_err is None or err < best_err:
                pruned.append((lat, err, assign))
                best_err = err
        frontier = pruned

    result: list[ParetoPoint] = []
    for lat, err, assign in frontier:
        report = analyze_graph_error_and_latency(
            layers,
            assign,
            gpu_obj,
            recurrent_steps=recurrent_steps,
            initial_error=e0,
        )
        assert report.error_upper_bound == err
        assert report.latency_floor_s == lat
        assert report.range_safe
        result.append(
            ParetoPoint(
                assignment=assign,
                latency_floor_s=lat,
                error_upper_bound=err,
                range_safe=True,
                speedup_vs_fp32=report.speedup_vs_fp32,
                analysis=report,
            )
        )
    return result


# ============================================================================
# 5. Exact Inverse Solver: Pure-Python Branch-and-Bound & Lazy Z3 Rational MILP
# ============================================================================


class ErrorBudgetWitness(NamedTuple):
    """Exact rational witness tuple for Pillar 5 `emit_error_budget_cert`.

    For block-scaled formats (`nvfp4`, `mxfp8`, `int8`, `w4a16`), `effective_peak_mag`
    is the post-scaling magnitude `max_abs / chosen_scale` so `0 <= effective_peak_mag <= max_normal`
    mirrors `block_scale_no_overflow_iff` in `SoundErrorParetoBounds.lean`.
    """

    achieved_eps: Fraction
    tol_eps: Fraction
    effective_peak_mag: Fraction
    max_normal: Fraction

    def as_cert_kwargs(self) -> dict[str, Fraction]:
        return {
            "achieved_eps": self.achieved_eps,
            "tol_eps": self.tol_eps,
            "peak_mag": self.effective_peak_mag,
            "max_normal": self.max_normal,
        }


def _extract_bottleneck_range_pair(report: GraphErrorLatencyReport) -> tuple[Fraction, Fraction]:
    """Return `(effective_peak_mag, max_normal)` for the tightest range-utilization layer/tensor."""
    best_pair: tuple[Fraction, Fraction] | None = None
    best_ratio: Fraction = Fraction(-1, 1)

    for la in report.layers:
        for cert in (la.act_range_cert, la.weight_range_cert):
            cert_spec = get_precision_spec(cert.format_name)
            max_n = cert_spec.max_normal
            if cert.chosen_scale is not None and cert.chosen_scale > 0:
                eff_peak = cert.max_abs / cert.chosen_scale
            else:
                eff_peak = cert.max_abs
            ratio = eff_peak / max_n
            if (
                best_pair is None
                or ratio > best_ratio
                or (ratio == best_ratio and max_n < best_pair[1])
            ):
                best_ratio = ratio
                best_pair = (eff_peak, max_n)

    if best_pair is None:  # pragma: no cover - report always has >= 1 layer
        raise ValueError("Cannot extract dynamic-range pair from empty layer report")
    return best_pair


@dataclass(frozen=True)
class PrecisionSolveResult:
    """Result of `solve_min_latency_for_error_tol` (optimal config or UNSAT certificate)."""

    feasible: bool
    solver: str
    eps_tol: Fraction
    assignment: tuple[str, ...] | None
    latency_floor_s: Fraction | None
    error_upper_bound: Fraction | None
    speedup_vs_fp32: Fraction | None
    range_safe: bool
    analysis: GraphErrorLatencyReport | None
    infeasibility_certificate: dict[str, Any] | None = None

    def to_error_budget_witness(self) -> ErrorBudgetWitness:
        """Return exact `(achieved_eps, tol_eps, effective_peak_mag, max_normal)` for Pillar 5.

        Block-scaled formats (`nvfp4`, `mxfp8`, etc.) divide peak magnitude by `chosen_scale`
        so the returned tuple can be passed directly to `emit_error_budget_cert(*res.to_error_budget_witness())`.
        """
        if (
            not self.feasible
            or not self.range_safe
            or self.error_upper_bound is None
            or self.analysis is None
        ):
            raise ValueError(
                "Cannot construct ErrorBudgetWitness from an infeasible or range-unsafe PrecisionSolveResult"
            )
        eff_peak, max_n = _extract_bottleneck_range_pair(self.analysis)
        return ErrorBudgetWitness(
            achieved_eps=self.error_upper_bound,
            tol_eps=self.eps_tol,
            effective_peak_mag=eff_peak,
            max_normal=max_n,
        )

    def to_dict(self) -> dict[str, Any]:
        return {
            "feasible": self.feasible,
            "solver": self.solver,
            "eps_tol": float(self.eps_tol),
            "assignment": list(self.assignment) if self.assignment is not None else None,
            "latency_floor_s": float(self.latency_floor_s) if self.latency_floor_s is not None else None,
            "error_upper_bound": (
                float(self.error_upper_bound) if self.error_upper_bound is not None else None
            ),
            "speedup_vs_fp32": float(self.speedup_vs_fp32) if self.speedup_vs_fp32 is not None else None,
            "range_safe": self.range_safe,
            "infeasibility_certificate": self.infeasibility_certificate,
        }


def _make_unsat_no_safe_format(
    solver_name: str,
    eps_tol: Fraction,
    unsafe_layers: Sequence[tuple[str, list[LayerAnalysis]]],
) -> PrecisionSolveResult:
    cert = {
        "status": "UNSAT",
        "cause": "no_range_safe_format_for_layer",
        "unsafe_layers": {
            lname: [
                {
                    "fmt": la.fmt,
                    "accum_valid": la.accum_valid,
                    "act_reason": la.act_range_cert.reason,
                    "weight_reason": la.weight_range_cert.reason,
                }
                for la in rejected
            ]
            for lname, rejected in unsafe_layers
        },
    }
    return PrecisionSolveResult(
        feasible=False,
        solver=solver_name,
        eps_tol=eps_tol,
        assignment=None,
        latency_floor_s=None,
        error_upper_bound=None,
        speedup_vs_fp32=None,
        range_safe=False,
        analysis=None,
        infeasibility_certificate=cert,
    )


def _make_unsat_error_floor(
    solver_name: str,
    eps_tol: Fraction,
    min_achievable_err: Fraction,
    min_err_assignment: tuple[str, ...],
) -> PrecisionSolveResult:
    cert = {
        "status": "UNSAT",
        "cause": "error_floor_exceeds_tolerance",
        "eps_tol": float(eps_tol),
        "eps_tol_rat": _frac_pair(eps_tol),
        "min_achievable_error": float(min_achievable_err),
        "min_achievable_error_rat": _frac_pair(min_achievable_err),
        "deficit": float(min_achievable_err - eps_tol),
        "deficit_rat": _frac_pair(min_achievable_err - eps_tol),
        "min_error_safe_assignment": list(min_err_assignment),
    }
    return PrecisionSolveResult(
        feasible=False,
        solver=solver_name,
        eps_tol=eps_tol,
        assignment=None,
        latency_floor_s=None,
        error_upper_bound=None,
        speedup_vs_fp32=None,
        range_safe=False,
        analysis=None,
        infeasibility_certificate=cert,
    )


def _solve_branch_and_bound(
    per_layer_safe: Sequence[Sequence[_LayerOption]],
    base_err: Fraction,
    eps_tol: Fraction,
) -> tuple[tuple[str, ...], Fraction, Fraction]:
    """Exact lexicographic Branch-and-Bound minimizing `(latency, error)` subject to `error <= eps_tol`."""
    n = len(per_layer_safe)
    # Each layer's options are already sorted by ascending `lat`, descending `err`.
    # So opts[0] has minimum latency and opts[-1] has minimum error!
    suffix_min_lat = [Fraction(0, 1)] * (n + 1)
    suffix_min_err = [Fraction(0, 1)] * (n + 1)
    for i in range(n - 1, -1, -1):
        suffix_min_lat[i] = suffix_min_lat[i + 1] + per_layer_safe[i][0].lat
        suffix_min_err[i] = suffix_min_err[i + 1] + per_layer_safe[i][-1].err

    # Seed incumbent with the guaranteed-feasible minimum-error assignment
    best_assign = tuple(opts[-1].fmt for opts in per_layer_safe)
    best_lat = sum((opts[-1].lat for opts in per_layer_safe), Fraction(0, 1))
    best_err = base_err + suffix_min_err[0]

    # Fast greedy upper-bound tightening: try picking fastest option per layer while feasible
    greedy_assign: list[str] = []
    g_lat = Fraction(0, 1)
    g_err = base_err
    for i in range(n):
        chosen = per_layer_safe[i][-1]
        for opt in per_layer_safe[i]:
            if g_err + opt.err + suffix_min_err[i + 1] <= eps_tol:
                chosen = opt
                break
        greedy_assign.append(chosen.fmt)
        g_lat += chosen.lat
        g_err += chosen.err
    if (g_lat < best_lat) or (g_lat == best_lat and g_err < best_err):
        best_lat = g_lat
        best_err = g_err
        best_assign = tuple(greedy_assign)

    chosen_stack: list[str] = [""] * n

    def dfs(idx: int, cur_lat: Fraction, cur_err: Fraction) -> None:
        nonlocal best_lat, best_err, best_assign
        if idx == n:
            if (cur_lat < best_lat) or (cur_lat == best_lat and cur_err < best_err):
                best_lat = cur_lat
                best_err = cur_err
                best_assign = tuple(chosen_stack)
            return

        rem_min_lat = suffix_min_lat[idx + 1]
        rem_min_err = suffix_min_err[idx + 1]
        for opt in per_layer_safe[idx]:
            nxt_lat = cur_lat + opt.lat
            lb_lat = nxt_lat + rem_min_lat
            if lb_lat > best_lat:
                # Options are sorted by ascending latency; remaining options are only slower
                break
            nxt_err = cur_err + opt.err
            if nxt_err + rem_min_err > eps_tol:
                continue
            if lb_lat == best_lat and nxt_err + rem_min_err >= best_err:
                continue
            chosen_stack[idx] = opt.fmt
            dfs(idx + 1, nxt_lat, nxt_err)

    dfs(0, Fraction(0, 1), base_err)
    return best_assign, best_lat, best_err


def _solve_z3_milp(
    per_layer_safe: Sequence[Sequence[_LayerOption]],
    base_err: Fraction,
    eps_tol: Fraction,
    *,
    z3_timeout_ms: int = 5000,
) -> tuple[str, tuple[tuple[str, ...], Fraction, Fraction] | None]:
    """Exact rational MILP via lazy `z3.Optimize` over `z3.Q` minimizing `(latency, error)`.

    Returns `(status, solution)` where `status` is `"sat"`, `"unsat"`, or `"timeout"`.
    """
    if z3_timeout_ms < 0:
        raise ValueError(f"z3_timeout_ms must be >= 0, got {z3_timeout_ms}")
    z3 = _import_z3()
    opt = z3.Optimize()
    opt.set("priority", "lex")
    if z3_timeout_ms > 0:
        opt.set("timeout", int(z3_timeout_ms))

    zero_q = _z3_q(z3, Fraction(0, 1))
    x_vars: list[list[Any]] = []
    lat_terms: list[Any] = []
    err_terms: list[Any] = [_z3_q(z3, base_err)]

    for i, opts in enumerate(per_layer_safe):
        row_vars: list[Any] = []
        for j, o in enumerate(opts):
            b = z3.Bool(f"x_{i}_{j}_{o.fmt}")
            row_vars.append(b)
            lat_terms.append(z3.If(b, _z3_q(z3, o.lat), zero_q))
            err_terms.append(z3.If(b, _z3_q(z3, o.err), zero_q))
        opt.add(z3.PbEq([(b, 1) for b in row_vars], 1))
        x_vars.append(row_vars)

    total_lat_expr = z3.Sum(lat_terms) if lat_terms else zero_q
    total_err_expr = z3.Sum(err_terms)

    opt.add(total_err_expr <= _z3_q(z3, eps_tol))
    opt.minimize(total_lat_expr)
    opt.minimize(total_err_expr)

    status = opt.check()
    if status == z3.unsat:
        return "unsat", None
    if status != z3.sat:
        return "timeout", None

    model = opt.model()
    chosen: list[str] = []
    exact_lat = Fraction(0, 1)
    exact_err = base_err
    for i, opts in enumerate(per_layer_safe):
        picked: _LayerOption | None = None
        for j, o in enumerate(opts):
            if z3.is_true(model.evaluate(x_vars[i][j], model_completion=True)):
                picked = o
                break
        if picked is None:  # pragma: no cover - guarded by PbEq(..., 1)
            raise RuntimeError(f"Z3 model failed one-hot invariant at layer {i}")
        chosen.append(picked.fmt)
        exact_lat += picked.lat
        exact_err += picked.err

    return "sat", (tuple(chosen), exact_lat, exact_err)


def solve_min_latency_for_error_tol(
    layers: Sequence[LayerErrorSpec],
    gpu: Any,
    eps_tol: Fraction | int | float,
    *,
    candidate_formats: Sequence[str] = DEFAULT_CANDIDATE_FORMATS,
    recurrent_steps: int = 1,
    initial_error: Fraction | int | float = Fraction(0, 1),
    per_layer_formats: Sequence[Sequence[str]] | None = None,
    use_z3: bool = False,
    z3_timeout_ms: int = 5000,
) -> PrecisionSolveResult:
    """Find the globally fastest range-safe mixed-precision assignment with `error <= eps_tol`.

    - `use_z3=False`: exact pure-Python lexicographic Branch-and-Bound over exact `Fraction`s.
    - `use_z3=True`: exact lazy `z3.Optimize` rational MILP over `z3.Q` with `z3_timeout_ms`
      timeout (default `5000` ms) falling back cleanly to exact pure-Python Branch-and-Bound
      on pathological huge-denominator instances.
    - When infeasible (even at `fp64`/`fp32`), emits a checkable UNSAT `infeasibility_certificate`.
    """
    if len(layers) == 0:
        raise ValueError("layers must be non-empty")
    if recurrent_steps < 1:
        raise ValueError(f"recurrent_steps must be >= 1, got {recurrent_steps}")
    e0 = to_fraction(initial_error)
    tol = to_fraction(eps_tol)
    if e0 < 0:
        raise ValueError(f"initial_error must be >= 0, got {e0}")

    solver_name = "z3_optimize" if use_z3 else "branch_and_bound"
    gpu_obj = resolve_gpu(gpu)

    per_layer_safe, unsafe_layers, block_lip, _ = _build_per_layer_safe_options(
        layers, gpu_obj, candidate_formats, recurrent_steps, per_layer_formats
    )
    if unsafe_layers:
        return _make_unsat_no_safe_format(solver_name, tol, unsafe_layers)

    base_err = (block_lip ** recurrent_steps) * e0
    min_err_assign = tuple(opts[-1].fmt for opts in per_layer_safe)
    min_achievable_err = base_err + sum((opts[-1].err for opts in per_layer_safe), Fraction(0, 1))

    if tol < 0 or min_achievable_err > tol:
        if use_z3:
            # Confirm Z3 never disagrees with proven exact UNSAT lower bound
            z3_status, _ = _solve_z3_milp(
                per_layer_safe, base_err, tol, z3_timeout_ms=z3_timeout_ms
            )
            assert z3_status != "sat", "Z3 returned SAT despite proven min_achievable_error > eps_tol"
        return _make_unsat_error_floor(solver_name, tol, min_achievable_err, min_err_assign)

    if use_z3:
        z3_status, z3_sol = _solve_z3_milp(
            per_layer_safe, base_err, tol, z3_timeout_ms=z3_timeout_ms
        )
        if z3_status == "sat" and z3_sol is not None:
            best_assign, best_lat, best_err = z3_sol
        elif z3_status == "timeout":
            solver_name = "z3_timeout_fallback_branch_and_bound"
            best_assign, best_lat, best_err = _solve_branch_and_bound(
                per_layer_safe, base_err, tol
            )
        else:
            return _make_unsat_error_floor(solver_name, tol, min_achievable_err, min_err_assign)
    else:
        best_assign, best_lat, best_err = _solve_branch_and_bound(
            per_layer_safe, base_err, tol
        )

    report = analyze_graph_error_and_latency(
        layers,
        best_assign,
        gpu_obj,
        recurrent_steps=recurrent_steps,
        initial_error=e0,
    )
    assert report.range_safe
    assert report.error_upper_bound == best_err
    assert report.latency_floor_s == best_lat
    assert best_err <= tol

    return PrecisionSolveResult(
        feasible=True,
        solver=solver_name,
        eps_tol=tol,
        assignment=best_assign,
        latency_floor_s=best_lat,
        error_upper_bound=best_err,
        speedup_vs_fp32=report.speedup_vs_fp32,
        range_safe=True,
        analysis=report,
        infeasibility_certificate=None,
    )


__all__ = [
    "DEFAULT_CANDIDATE_FORMATS",
    "PRECISION_CATALOG",
    "AffineForm",
    "DeviceRates",
    "DynamicRangeCert",
    "ErrorBudgetWitness",
    "GraphErrorLatencyReport",
    "IntervalEnvelope",
    "LayerAnalysis",
    "LayerErrorSpec",
    "ParetoPoint",
    "PrecisionSolveResult",
    "PrecisionSpec",
    "affine_dot_with_rounding",
    "affine_matmul_with_rounding",
    "analyze_graph_error_and_latency",
    "ceil_log2_fraction",
    "compute_precision_pareto_frontier",
    "geom_sum",
    "get_precision_spec",
    "higham_gamma",
    "normalize_format_name",
    "pow2_fraction",
    "resolve_gpu",
    "solve_min_latency_for_error_tol",
    "to_fraction",
]
