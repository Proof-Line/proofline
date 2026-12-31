"""Unified Comparability & Certificate Ladder Contract (Proofline Track D).

Provides the pure-Python exact-rational (`Fraction`) core and optional lazy `z3.Q`
Farkas primal-dual / Pareto UNSAT verification engine mirroring
`proofs/BoundLadderComparability.lean`:

- **Pillar 1 (`BoundLadder`, `BoundTier`)**:
  4-tier monotonic bound ladder (`uncond <= alg_family <= schedule_class <= measured`),
  exact 3-part gap decomposition (`algorithmic_tax + schedule_tax + engineering_headroom`),
  soundness falsifier (`T_bound > T_measured`), and cross-tier non-mixing discipline.
- **Pillar 2 (`WallVector8`, `MakespanLP`, `FarkasSensitivity`, `solve_makespan_lp_z3`)**:
  Canonical 8-wall physical breakdown (`TC, FMA, SFU, HBM, L2_SMEM, Comm, Pipe, Launch`),
  efficiency ratio `eta = T* / T_meas`, second-wall headroom & single-wall speedup cap
  `T_1st / T_2nd`, and zero-slack rational Farkas LP duality (`T_closed == T_z3_exact`,
  complementary slackness `== 0`, inactive-wall `y_i == 0`, exact physical shadow prices
  `dT*/dB_HBM`, `dT*/dM_VRAM`, `dT*/dF_TC`, `dT*/dB_PCIe`).
- **Pillar 3 (`IntervalCert`, `MultiObjCert`, `ParetoDominanceCert`, `compare_certified`)**:
  Cross-architecture / cross-hardware interval separation (`U_A < L_B` certifies
  implementation-independent strict dominance), tri-state verdict classification
  (`STRICT_DOMINANCE_AB`, `STRICT_DOMINANCE_BA`, `ENGINEERING_DEPENDENT_OVERLAP`,
  `TIER_MISMATCH`), and multi-objective `(latency, $/1M tok, VRAM)` certified Pareto
  dominance with optional Z3 UNSAT certificates.

Zero top-level external dependencies (`z3`, `numpy`, `torch` are NEVER imported at
module import time; `z3` is imported lazily only inside Z3 certification routines).
"""

from __future__ import annotations

from collections.abc import Mapping, Sequence
from dataclasses import dataclass, field
from enum import Enum
from fractions import Fraction
from typing import Any

from proofline._rational import fraction_pair as _frac_pair
from proofline._rational import from_z3 as _z3_val_to_frac
from proofline._rational import z3_rational as _z3_q


# ============================================================================
# Exact Rational Helpers
# ============================================================================


def to_fraction(x: int | float | str | Fraction) -> Fraction:
    """Convert numeric input to exact `Fraction` without decimal string drift."""
    if isinstance(x, Fraction):
        return x
    if isinstance(x, int) and not isinstance(x, bool):
        return Fraction(x, 1)
    if isinstance(x, str):
        return Fraction(x)
    return Fraction(float(x)).limit_denominator(10**12)


def _rdot(u: Sequence[Fraction], v: Sequence[Fraction]) -> Fraction:
    return sum((a * b for a, b in zip(u, v)), Fraction(0))


def _import_z3() -> Any:
    try:
        import z3  # type: ignore
    except Exception as exc:  # pragma: no cover - optional dependency
        raise ImportError(
            'Exact Z3 Farkas/Pareto certification requires `z3-solver` (`python -m pip install "z3-solver>=4.12"`).'
        ) from exc
    return z3


# ============================================================================
# Pillar 1: 4-Tier Monotonic Bound Ladder
# ============================================================================


class BoundTier(Enum):
    """Four ordered certification tiers (`UNCOND <= ALG_FAMILY <= SCHEDULE_CLASS <= MEASURED`)."""

    UNCOND = 0
    ALG_FAMILY = 1
    SCHEDULE_CLASS = 2
    MEASURED = 3

    def __le__(self, other: BoundTier) -> bool:
        return self.value <= other.value

    def __lt__(self, other: BoundTier) -> bool:
        return self.value < other.value

    def __ge__(self, other: BoundTier) -> bool:
        return self.value >= other.value

    def __gt__(self, other: BoundTier) -> bool:
        return self.value > other.value

    @classmethod
    def parse(cls, value: BoundTier | str) -> BoundTier:
        if isinstance(value, cls):
            return value
        key = str(value).strip().lower()
        mapping = {
            "uncond": cls.UNCOND,
            "unconditional": cls.UNCOND,
            "alg_family": cls.ALG_FAMILY,
            "algfamily": cls.ALG_FAMILY,
            "equivalence_class": cls.ALG_FAMILY,
            "schedule_class": cls.SCHEDULE_CLASS,
            "scheduleclass": cls.SCHEDULE_CLASS,
            "schedule_conditioned": cls.SCHEDULE_CLASS,
            "measured": cls.MEASURED,
        }
        if key not in mapping:
            raise ValueError(f"Unknown BoundTier {value!r}")
        return mapping[key]


@dataclass(frozen=True)
class BoundLadder:
    """Three analytical tiers, optionally checked against an independent observation."""

    t_uncond: Fraction
    t_alg: Fraction
    t_sched: Fraction
    t_meas: Fraction | None = None
    unit: str = "us"
    label: str = ""

    def __post_init__(self) -> None:
        object.__setattr__(self, "t_uncond", to_fraction(self.t_uncond))
        object.__setattr__(self, "t_alg", to_fraction(self.t_alg))
        object.__setattr__(self, "t_sched", to_fraction(self.t_sched))
        if self.t_meas is not None:
            if isinstance(self.t_meas, bool):
                raise ValueError("t_meas must be a positive observation")
            try:
                measured = to_fraction(self.t_meas)
            except (OverflowError, ValueError, ZeroDivisionError) as exc:
                raise ValueError("t_meas must be finite") from exc
            if measured <= 0:
                raise ValueError("t_meas must be positive")
            object.__setattr__(self, "t_meas", measured)
        if self.t_uncond <= 0:
            raise ValueError(f"t_uncond must be > 0, got {self.t_uncond}")

    def falsification_violations(self) -> list[str]:
        """Return monotonicity or soundness falsifications (`T_bound > T_meas`)."""
        errs: list[str] = []
        if self.t_uncond > self.t_alg:
            errs.append(f"monotonicity_violation: uncond({self.t_uncond}) > alg_family({self.t_alg})")
        if self.t_alg > self.t_sched:
            errs.append(f"monotonicity_violation: alg_family({self.t_alg}) > schedule_class({self.t_sched})")
        if self.t_meas is None:
            return errs
        if self.t_sched > self.t_meas:
            errs.append(f"soundness_falsified: schedule_class({self.t_sched}) > measured({self.t_meas})")
        if self.t_alg > self.t_meas:
            errs.append(f"soundness_falsified: alg_family({self.t_alg}) > measured({self.t_meas})")
        if self.t_uncond > self.t_meas:
            errs.append(f"soundness_falsified: uncond({self.t_uncond}) > measured({self.t_meas})")
        return errs

    @property
    def is_sound(self) -> bool | None:
        if self.falsification_violations():
            return False
        return True if self.t_meas is not None else None

    def _observation(self) -> Fraction:
        if self.t_meas is None:
            raise ValueError("An independent measurement is required for this operation")
        return self.t_meas

    def at_tier(self, tier: BoundTier | str) -> Fraction:
        t = BoundTier.parse(tier)
        if t is BoundTier.UNCOND:
            return self.t_uncond
        if t is BoundTier.ALG_FAMILY:
            return self.t_alg
        if t is BoundTier.SCHEDULE_CLASS:
            return self.t_sched
        return self._observation()

    def efficiency(self, tier: BoundTier | str = BoundTier.SCHEDULE_CLASS) -> Fraction:
        """Exact efficiency ratio `eta = T*(tier) / T_meas`."""
        return self.at_tier(tier) / self._observation()

    def gap_decomposition(self) -> dict[str, Fraction]:
        """Exact 3-part gap: `algorithmic_tax + schedule_tax + engineering_headroom == total_gap`."""
        measured = self._observation()
        return {
            "total_gap": measured - self.t_uncond,
            **self._taxes(),
            "engineering_headroom": measured - self.t_sched,
        }

    def _taxes(self) -> dict[str, Fraction]:
        return {
            "algorithmic_tax": self.t_alg - self.t_uncond,
            "schedule_tax": self.t_sched - self.t_alg,
        }

    def as_interval(self, lower_tier: BoundTier | str) -> IntervalCert:
        """Promote `[at_tier(lower_tier), t_meas]` into a certified interval at `lower_tier`."""
        measured = self._observation()
        if not self.is_sound:
            raise ValueError(
                f"Cannot build certified interval from falsified ladder: {self.falsification_violations()}"
            )
        t = BoundTier.parse(lower_tier)
        return IntervalCert(tier=t, L=self.at_tier(t), U=measured, label=self.label)

    def to_dict(self) -> dict[str, Any]:
        observed = self.t_meas is not None
        gaps = self.gap_decomposition() if observed else self._taxes()
        return {
            "label": self.label,
            "unit": self.unit,
            "uncond": float(self.t_uncond),
            "alg_family": float(self.t_alg),
            "schedule_class": float(self.t_sched),
            "measured": None if self.t_meas is None else float(self.t_meas),
            "measurement_status": "provided" if observed else "not_provided",
            "exact_rat": {
                "uncond": _frac_pair(self.t_uncond),
                "alg_family": _frac_pair(self.t_alg),
                "schedule_class": _frac_pair(self.t_sched),
                "measured": None if self.t_meas is None else _frac_pair(self.t_meas),
            },
            "is_sound": self.is_sound,
            "falsification_violations": self.falsification_violations(),
            "efficiency_sched": float(self.efficiency()) if observed else None,
            "efficiency_uncond": float(self.efficiency(BoundTier.UNCOND)) if observed else None,
            "gaps": {"total_gap": None, "engineering_headroom": None, **{k: float(v) for k, v in gaps.items()}},
        }


# ============================================================================
# Pillar 2: Unified 8-Wall Vector & Exact Rational Farkas LP Duality
# ============================================================================


class WallKind(Enum):
    """Canonical 8 physical bottleneck walls across all Proofline certificates."""

    TC = "TC"
    FMA = "FMA"
    SFU = "SFU"
    HBM = "HBM"
    L2_SMEM = "L2_SMEM"
    COMM = "Comm"
    PIPE = "Pipe"
    LAUNCH = "Launch"


ALL_WALLS: tuple[WallKind, ...] = tuple(WallKind)


@dataclass(frozen=True)
class WallVector8:
    """Unified 8-wall physical bottleneck breakdown (all values exact non-negative Fractions)."""

    tc: Fraction = Fraction(0)
    fma: Fraction = Fraction(0)
    sfu: Fraction = Fraction(0)
    hbm: Fraction = Fraction(0)
    l2_smem: Fraction = Fraction(0)
    comm: Fraction = Fraction(0)
    pipe: Fraction = Fraction(0)
    launch: Fraction = Fraction(0)
    unit: str = "us"

    def __post_init__(self) -> None:
        for attr in ("tc", "fma", "sfu", "hbm", "l2_smem", "comm", "pipe", "launch"):
            val = to_fraction(getattr(self, attr))
            if val < 0:
                raise ValueError(f"Wall {attr} must be >= 0, got {val}")
            object.__setattr__(self, attr, val)

    def get(self, wall: WallKind) -> Fraction:
        return {
            WallKind.TC: self.tc,
            WallKind.FMA: self.fma,
            WallKind.SFU: self.sfu,
            WallKind.HBM: self.hbm,
            WallKind.L2_SMEM: self.l2_smem,
            WallKind.COMM: self.comm,
            WallKind.PIPE: self.pipe,
            WallKind.LAUNCH: self.launch,
        }[wall]

    def wall_max(self) -> Fraction:
        return max(self.get(k) for k in ALL_WALLS)

    def dominant_walls(self) -> list[WallKind]:
        m = self.wall_max()
        return [k for k in ALL_WALLS if self.get(k) == m]

    def other_walls_max(self, wall: WallKind) -> Fraction:
        return max(self.get(k) for k in ALL_WALLS if k is not wall)

    def with_wall(self, wall: WallKind, val: Fraction | int | float) -> WallVector8:
        d = {
            "tc": self.tc,
            "fma": self.fma,
            "sfu": self.sfu,
            "hbm": self.hbm,
            "l2_smem": self.l2_smem,
            "comm": self.comm,
            "pipe": self.pipe,
            "launch": self.launch,
            "unit": self.unit,
        }
        key = {
            WallKind.TC: "tc",
            WallKind.FMA: "fma",
            WallKind.SFU: "sfu",
            WallKind.HBM: "hbm",
            WallKind.L2_SMEM: "l2_smem",
            WallKind.COMM: "comm",
            WallKind.PIPE: "pipe",
            WallKind.LAUNCH: "launch",
        }[wall]
        d[key] = to_fraction(val)
        return WallVector8(**d)  # type: ignore[arg-type]

    def efficiency(self, t_meas: Fraction | float | int) -> Fraction:
        tm = to_fraction(t_meas)
        if tm <= 0:
            raise ValueError(f"t_meas must be > 0, got {tm}")
        return self.wall_max() / tm

    def headroom_report(self) -> dict[str, Any]:
        """Exact slack-to-second-wall & single-wall speedup cap (`T_1st / T_2nd`)."""
        t1 = self.wall_max()
        doms = self.dominant_walls()
        dom = doms[0]
        t2 = self.other_walls_max(dom)
        second_walls = [k for k in ALL_WALLS if k is not dom and self.get(k) == t2]
        max_speedup = (t1 / t2) if t2 > 0 else None
        return {
            "dominant_wall": dom.value,
            "all_dominant_walls": [k.value for k in doms],
            "T_1st": t1,
            "second_wall": second_walls[0].value,
            "T_2nd": t2,
            "slack_to_2nd": t1 - t2,
            "max_single_wall_speedup": max_speedup,
        }

    def to_makespan_lp(self) -> MakespanLP:
        """Convert 8-wall vector into a canonical `MakespanLP` (`1*T >= w_k`)."""
        rows = tuple(
            LinearRow(name=f"wall_{k.value}", a=Fraction(1), b=(), c=self.get(k))
            for k in ALL_WALLS
        )
        return MakespanLP(var_names=(), rows=rows)

    def to_dict(self) -> dict[str, Any]:
        hr = self.headroom_report()
        return {
            "unit": self.unit,
            "walls": {k.value: float(self.get(k)) for k in ALL_WALLS},
            "walls_exact_rat": {k.value: _frac_pair(self.get(k)) for k in ALL_WALLS},
            "wall_max": float(hr["T_1st"]),
            "dominant_wall": hr["dominant_wall"],
            "all_dominant_walls": hr["all_dominant_walls"],
            "second_wall": hr["second_wall"],
            "T_2nd": float(hr["T_2nd"]),
            "slack_to_2nd": float(hr["slack_to_2nd"]),
            "max_single_wall_speedup": (
                float(hr["max_single_wall_speedup"])
                if hr["max_single_wall_speedup"] is not None
                else None
            ),
        }


@dataclass(frozen=True)
class LinearRow:
    """Single linear constraint in a Proofline Makespan LP: `a * T + b · x >= c`."""

    name: str
    a: Fraction
    b: tuple[Fraction, ...]
    c: Fraction

    def __post_init__(self) -> None:
        object.__setattr__(self, "a", to_fraction(self.a))
        object.__setattr__(self, "b", tuple(to_fraction(v) for v in self.b))
        object.__setattr__(self, "c", to_fraction(self.c))


@dataclass(frozen=True)
class MakespanLP:
    """Exact rational Makespan LP mirroring `BoundLadderComparability.lean`'s `MakespanLP`."""

    var_names: tuple[str, ...]
    rows: tuple[LinearRow, ...]

    def __post_init__(self) -> None:
        n = len(self.var_names)
        for r in self.rows:
            if len(r.b) != n:
                raise ValueError(f"Row {r.name} has len(b)={len(r.b)} != nVars={n}")

    def check_primal(self, T: Fraction, x: Sequence[Fraction]) -> bool:
        if len(x) != len(self.var_names) or any(v < 0 for v in x):
            return False
        return all(r.a * T + _rdot(r.b, x) >= r.c for r in self.rows)

    def check_dual(self, y: Sequence[Fraction]) -> bool:
        if len(y) != len(self.rows) or any(v < 0 for v in y):
            return False
        if sum((yi * r.a for yi, r in zip(y, self.rows)), Fraction(0)) != Fraction(1):
            return False
        for j in range(len(self.var_names)):
            col_sum = sum((yi * r.b[j] for yi, r in zip(y, self.rows)), Fraction(0))
            if col_sum > 0:
                return False
        return True

    def dual_obj(self, y: Sequence[Fraction]) -> Fraction:
        return sum((yi * r.c for yi, r in zip(y, self.rows)), Fraction(0))

    def weighted_slack(self, T: Fraction, x: Sequence[Fraction], y: Sequence[Fraction]) -> Fraction:
        return sum(
            (yi * (r.a * T + _rdot(r.b, x) - r.c) for yi, r in zip(y, self.rows)),
            Fraction(0),
        )

    def dual_col_dot_x(self, x: Sequence[Fraction], y: Sequence[Fraction]) -> Fraction:
        total = Fraction(0)
        for j, xj in enumerate(x):
            col_sum = sum((yi * r.b[j] for yi, r in zip(y, self.rows)), Fraction(0))
            total += col_sum * xj
        return total

    def check_complementary_slackness(
        self, T: Fraction, x: Sequence[Fraction], y: Sequence[Fraction]
    ) -> bool:
        return self.weighted_slack(T, x, y) == 0 and self.dual_col_dot_x(x, y) == 0

    def perturb_rhs(self, dc: Sequence[Fraction]) -> MakespanLP:
        if len(dc) != len(self.rows):
            raise ValueError("dc length mismatch")
        new_rows = tuple(
            LinearRow(name=r.name, a=r.a, b=r.b, c=r.c + to_fraction(d))
            for r, d in zip(self.rows, dc)
        )
        return MakespanLP(var_names=self.var_names, rows=new_rows)


@dataclass(frozen=True)
class FarkasSensitivity:
    """Exact primal-dual Z3 + Farkas shadow-price certificate for a `MakespanLP`."""

    T_z3_exact: Fraction
    x_star: dict[str, Fraction]
    shadow_prices: dict[str, Fraction]
    row_slacks: dict[str, Fraction]
    dual_obj: Fraction
    z3_refutation_unsat: bool
    z3_tight_witness_sat: bool
    complementary_slackness_exact: bool
    zero_duality_gap: bool
    unsat_core: tuple[str, ...]
    closed_form_parity: bool | None = None
    T_closed_form: Fraction | None = None
    physical_sensitivities: dict[str, Fraction] = field(default_factory=dict)

    @property
    def proven(self) -> bool:
        base = (
            self.z3_refutation_unsat
            and self.z3_tight_witness_sat
            and self.complementary_slackness_exact
            and self.zero_duality_gap
        )
        if self.closed_form_parity is not None:
            return base and self.closed_form_parity
        return base

    def to_dict(self) -> dict[str, Any]:
        return {
            "T_z3_exact": float(self.T_z3_exact),
            "T_z3_exact_rat": _frac_pair(self.T_z3_exact),
            "dual_obj": float(self.dual_obj),
            "dual_obj_exact_rat": _frac_pair(self.dual_obj),
            "proven": self.proven,
            "z3_refutation_unsat": self.z3_refutation_unsat,
            "z3_tight_witness_sat": self.z3_tight_witness_sat,
            "complementary_slackness_exact": self.complementary_slackness_exact,
            "zero_duality_gap": self.zero_duality_gap,
            "closed_form_parity": self.closed_form_parity,
            "T_closed_form": float(self.T_closed_form) if self.T_closed_form is not None else None,
            "unsat_core": list(self.unsat_core),
            "x_star": {k: float(v) for k, v in self.x_star.items()},
            "shadow_prices": {k: float(v) for k, v in self.shadow_prices.items()},
            "active_shadow_prices": {
                k: float(v) for k, v in self.shadow_prices.items() if v != 0
            },
            "row_slacks": {k: float(v) for k, v in self.row_slacks.items()},
            "physical_sensitivities": {
                k: float(v) for k, v in self.physical_sensitivities.items()
            },
        }


def solve_makespan_lp_z3(
    lp: MakespanLP,
    *,
    T_closed_form: Fraction | None = None,
    rate_walls: Mapping[str, tuple[Fraction, Fraction]] | None = None,
    vram_row_name: str | None = None,
    vram_rhs_sign: Fraction = Fraction(-1),
) -> FarkasSensitivity:
    """Solve `lp` in exact `z3.Q`, prove UNSAT refutation + tight witness, and extract
    exact Farkas dual shadow prices `y*` with zero-slack complementary slackness."""
    z3_mod = _import_z3()

    opt = z3_mod.Optimize()
    T = z3_mod.Real("T_makespan")
    x_vars = [z3_mod.Real(f"x_{i}_{name}") for i, name in enumerate(lp.var_names)]
    opt.add(T >= 0)
    for xv in x_vars:
        opt.add(xv >= 0)
    for r in lp.rows:
        lhs = _z3_q(z3_mod, r.a) * T
        if x_vars:
            terms = [_z3_q(z3_mod, bi) * xv for bi, xv in zip(r.b, x_vars) if bi != 0]
            if terms:
                lhs = lhs + z3_mod.Sum(terms)
        opt.add(lhs >= _z3_q(z3_mod, r.c))
    opt.minimize(T)
    if opt.check() != z3_mod.sat:
        raise RuntimeError("Primal MakespanLP is infeasible")
    model = opt.model()
    T_star = _z3_val_to_frac(model.eval(T, model_completion=True))
    x_star_list = [_z3_val_to_frac(model.eval(xv, model_completion=True)) for xv in x_vars]

    # Exact UNSAT refutation (T < T_star)
    ref = z3_mod.Solver()
    ref.set(unsat_core=True)
    T_r = z3_mod.Real("T_ref")
    xr_vars = [z3_mod.Real(f"xr_{i}") for i in range(len(lp.var_names))]
    ref.assert_and_track(T_r >= 0, "non_neg_T")
    for i, xv in enumerate(xr_vars):
        ref.assert_and_track(xv >= 0, f"non_neg_x_{lp.var_names[i]}")
    for r in lp.rows:
        lhs = _z3_q(z3_mod, r.a) * T_r
        terms = [_z3_q(z3_mod, bi) * xv for bi, xv in zip(r.b, xr_vars) if bi != 0]
        if terms:
            lhs = lhs + z3_mod.Sum(terms)
        ref.assert_and_track(lhs >= _z3_q(z3_mod, r.c), r.name)
    if T_star > 0:
        ref.assert_and_track(T_r < _z3_q(z3_mod, T_star), "claim_beating_T_star")
        ref_res = ref.check()
        unsat_ok = ref_res == z3_mod.unsat
        core = tuple(str(c) for c in ref.unsat_core()) if unsat_ok else ()
    else:
        unsat_ok = True
        core = ("non_neg_T",)

    # Exact tight witness (T == T_star)
    wit = z3_mod.Solver()
    T_w = z3_mod.Real("T_wit")
    xw_vars = [z3_mod.Real(f"xw_{i}") for i in range(len(lp.var_names))]
    wit.add(T_w == _z3_q(z3_mod, T_star))
    for xv in xw_vars:
        wit.add(xv >= 0)
    for r in lp.rows:
        lhs = _z3_q(z3_mod, r.a) * T_w
        terms = [_z3_q(z3_mod, bi) * xv for bi, xv in zip(r.b, xw_vars) if bi != 0]
        if terms:
            lhs = lhs + z3_mod.Sum(terms)
        wit.add(lhs >= _z3_q(z3_mod, r.c))
    wit_ok = wit.check() == z3_mod.sat

    # Exact Farkas Dual LP
    dopt = z3_mod.Optimize()
    y_vars = [z3_mod.Real(f"y_{i}_{r.name}") for i, r in enumerate(lp.rows)]
    y_t0 = z3_mod.Real("y_nonneg_T")
    dopt.add(y_t0 >= 0)
    for yv in y_vars:
        dopt.add(yv >= 0)
    a_terms = [y_t0] + [_z3_q(z3_mod, r.a) * yv for yv, r in zip(y_vars, lp.rows) if r.a != 0]
    dopt.add(z3_mod.Sum(a_terms) == _z3_q(z3_mod, Fraction(1)))
    for j in range(len(lp.var_names)):
        col_terms = [_z3_q(z3_mod, r.b[j]) * yv for yv, r in zip(y_vars, lp.rows) if r.b[j] != 0]
        if col_terms:
            dopt.add(z3_mod.Sum(col_terms) <= 0)
    obj_terms = [_z3_q(z3_mod, r.c) * yv for yv, r in zip(y_vars, lp.rows) if r.c != 0]
    d_obj_expr = z3_mod.Sum(obj_terms) if obj_terms else _z3_q(z3_mod, Fraction(0))
    dopt.maximize(d_obj_expr)
    if dopt.check() != z3_mod.sat:
        raise RuntimeError("Dual Farkas LP is infeasible")
    dmodel = dopt.model()
    y_star_list = [_z3_val_to_frac(dmodel.eval(yv, model_completion=True)) for yv in y_vars]
    y_t0_val = _z3_val_to_frac(dmodel.eval(y_t0, model_completion=True))
    dual_val = lp.dual_obj(y_star_list)

    primal_ok = lp.check_primal(T_star, x_star_list) and T_star >= 0
    if y_t0_val == 0:
        dual_ok = lp.check_dual(y_star_list)
        cs_ok = lp.check_complementary_slackness(T_star, x_star_list, y_star_list)
    else:
        ext_lp = MakespanLP(
            var_names=lp.var_names,
            rows=lp.rows
            + (
                LinearRow(
                    "non_neg_T",
                    Fraction(1),
                    (Fraction(0),) * len(lp.var_names),
                    Fraction(0),
                ),
            ),
        )
        ext_y = y_star_list + [y_t0_val]
        dual_ok = ext_lp.check_dual(ext_y)
        cs_ok = ext_lp.check_complementary_slackness(T_star, x_star_list, ext_y)

    zero_gap = (dual_val == T_star) and primal_ok and dual_ok
    row_slacks = {
        r.name: r.a * T_star + _rdot(r.b, x_star_list) - r.c for r in lp.rows
    }
    shadow_map = {r.name: yi for r, yi in zip(lp.rows, y_star_list)}

    for r, yi in zip(lp.rows, y_star_list):
        if row_slacks[r.name] > 0 and yi != 0:
            raise AssertionError(
                f"Inactive-wall zero shadow-price theorem violated on {r.name}: slack={row_slacks[r.name]}, y={yi}"
            )

    phys_sens: dict[str, Fraction] = {}
    if rate_walls:
        for row_name, (work_or_bytes, rate) in rate_walls.items():
            yi = shadow_map.get(row_name, Fraction(0))
            q_val = to_fraction(work_or_bytes)
            r_val = to_fraction(rate)
            if r_val > 0:
                r_obj = next((r for r in lp.rows if r.name == row_name), None)
                if r_obj is not None and r_obj.a == r_val:
                    phys_sens[f"dT_d({row_name}_rate)"] = -yi * T_star
                else:
                    phys_sens[f"dT_d({row_name}_rate)"] = -yi * q_val / (r_val * r_val)
    if vram_row_name is not None and vram_row_name in shadow_map:
        phys_sens["dT_dM_VRAM"] = shadow_map[vram_row_name] * to_fraction(vram_rhs_sign)

    t_closed_frac = to_fraction(T_closed_form) if T_closed_form is not None else None
    parity = (t_closed_frac == T_star) if t_closed_frac is not None else None

    return FarkasSensitivity(
        T_z3_exact=T_star,
        x_star=dict(zip(lp.var_names, x_star_list)),
        shadow_prices=shadow_map,
        row_slacks=row_slacks,
        dual_obj=dual_val,
        z3_refutation_unsat=unsat_ok,
        z3_tight_witness_sat=wit_ok,
        complementary_slackness_exact=cs_ok,
        zero_duality_gap=zero_gap,
        unsat_core=core,
        closed_form_parity=parity,
        T_closed_form=t_closed_frac,
        physical_sensitivities=phys_sens,
    )


# ============================================================================
# Canonical Coupled LP Builders (Exact Closed-Form == Z3 Farkas Parity)
# ============================================================================


def build_coupled_vram_remat_lp(
    *,
    W_base: Fraction | float | int,
    Q_base: Fraction | float | int,
    F_tc: Fraction | float | int,
    B_hbm: Fraction | float | int,
    B_pcie: Fraction | float | int,
    M_free_vram: Fraction | float | int,
    layers: Sequence[tuple[Fraction | float | int, Fraction | float | int]],
    allow_pcie_spill: bool = True,
    spill_transfers: int = 2,
) -> tuple[MakespanLP, Fraction]:
    """Build Proofline's coupled `(TC, HBM, VRAM -> PCIe)` rematerialization LP
    and compute its exact analytical closed-form rational optimum `T_closed`."""
    w_base = to_fraction(W_base)
    q_base = to_fraction(Q_base)
    f_tc = to_fraction(F_tc)
    b_hbm = to_fraction(B_hbm)
    b_pcie = to_fraction(B_pcie)
    m_free = to_fraction(M_free_vram)
    s_xfer = Fraction(max(1, int(spill_transfers)))
    norm_layers = [(to_fraction(s), to_fraction(w)) for s, w in layers]

    n_layers = len(norm_layers)
    s_tot = sum((s for s, _ in norm_layers), Fraction(0))
    deficit = s_tot - m_free

    var_names = tuple(f"remat_{i}" for i in range(n_layers)) + (
        ("spill",) if allow_pcie_spill else ()
    )
    n_vars = len(var_names)
    rows: list[LinearRow] = []

    b_tc = [-w for _, w in norm_layers] + ([Fraction(0)] if allow_pcie_spill else [])
    rows.append(LinearRow("tc_compute_remat", f_tc, tuple(b_tc), w_base))

    b_hbm_row = [2 * s for s, _ in norm_layers] + ([Fraction(0)] if allow_pcie_spill else [])
    rows.append(LinearRow("hbm_act_io", b_hbm, tuple(b_hbm_row), q_base + 2 * s_tot))

    if allow_pcie_spill:
        b_pcie_row = [Fraction(0)] * n_layers + [-s_xfer]
        rows.append(LinearRow("pcie_spill_bw", b_pcie, tuple(b_pcie_row), Fraction(0)))

    b_vram = [s for s, _ in norm_layers] + ([Fraction(1)] if allow_pcie_spill else [])
    rows.append(LinearRow("vram_capacity", Fraction(0), tuple(b_vram), deficit))

    for i in range(n_layers):
        b_cap = [Fraction(0)] * n_vars
        b_cap[i] = Fraction(-1)
        rows.append(LinearRow(f"remat_le1_{i}", Fraction(0), tuple(b_cap), Fraction(-1)))

    lp = MakespanLP(var_names=var_names, rows=tuple(rows))
    t_closed = _closed_form_coupled_vram_remat(
        w_base, q_base, f_tc, b_hbm, b_pcie, m_free, norm_layers, allow_pcie_spill, s_xfer
    )
    return lp, t_closed


def _closed_form_coupled_vram_remat(
    W_base: Fraction,
    Q_base: Fraction,
    F_tc: Fraction,
    B_hbm: Fraction,
    B_pcie: Fraction,
    M_free_vram: Fraction,
    layers: Sequence[tuple[Fraction, Fraction]],
    allow_pcie_spill: bool,
    spill_transfers: Fraction,
) -> Fraction:
    zero_w_saved = sum((s for s, w in layers if w == 0), Fraction(0))
    pos_layers = sorted(
        [(s, w) for s, w in layers if w > 0 and s > 0],
        key=lambda sw: sw[0] / sw[1],
        reverse=True,
    )
    s_tot = sum((s for s, _ in layers), Fraction(0))
    deficit = s_tot - M_free_vram

    def max_saved_at(w_avail: Fraction) -> Fraction:
        if w_avail < 0:
            return Fraction(-1)
        rem = w_avail
        saved = zero_w_saved
        for s, w in pos_layers:
            if rem >= w:
                saved += s
                rem -= w
            else:
                saved += s * (rem / w)
                rem = Fraction(0)
                break
        return saved

    def req_saved_at(T: Fraction) -> Fraction:
        r_hbm = (Q_base + 2 * s_tot - B_hbm * T) / 2
        if allow_pcie_spill:
            r_vram = deficit - (B_pcie * T) / spill_transfers
        else:
            r_vram = deficit
        return max(Fraction(0), r_hbm, r_vram)

    candidates: list[Fraction] = [W_base / F_tc]
    demand_lines: list[tuple[Fraction, Fraction]] = [
        (Fraction(0), Fraction(0)),
        ((Q_base + 2 * s_tot) / 2, B_hbm / 2),
        (deficit, (B_pcie / spill_transfers) if allow_pcie_spill else Fraction(0)),
    ]

    w_prev = Fraction(0)
    s_prev = zero_w_saved
    pieces: list[tuple[Fraction, Fraction, Fraction]] = []
    for s, w in pos_layers:
        pieces.append((w_prev, s_prev, s / w))
        w_prev += w
        s_prev += s
    pieces.append((w_prev, s_prev, Fraction(0)))

    for alpha_d, beta_d in demand_lines:
        for w0, s0, slope in pieces:
            denom = slope * F_tc + beta_d
            if denom > 0:
                t_cand = (alpha_d - s0 + slope * (W_base + w0)) / denom
                if t_cand >= W_base / F_tc:
                    candidates.append(t_cand)

    feasible = [
        T
        for T in candidates
        if T >= W_base / F_tc and max_saved_at(F_tc * T - W_base) >= req_saved_at(T)
    ]
    if not feasible:
        raise ValueError(
            "Infeasible VRAM-remat problem (even 100% remat exceeds VRAM with PCIe spill disabled)"
        )
    return min(feasible)


def build_zb_pipeline_lp(
    *,
    M: int,
    P: int,
    T_F: Fraction | float | int,
    T_X: Fraction | float | int,
    T_W: Fraction | float | int,
    t_p2p: Fraction | float | int = Fraction(0),
    dualpipe: bool = False,
) -> tuple[MakespanLP, Fraction]:
    """Build exact Zero-Bubble `(T_F, T_X, T_W)` / DualPipe MakespanLP."""
    if M < 1 or P < 1:
        raise ValueError(f"M and P must be >= 1, got M={M}, P={P}")
    tf = to_fraction(T_F)
    tx = to_fraction(T_X)
    tw = to_fraction(T_W)
    tp = to_fraction(t_p2p)
    rows: list[LinearRow] = []
    if not dualpipe:
        c_work = Fraction(M) * (tf + tx + tw) + Fraction(P - 1) * (tf + tp)
        c_crit = (
            Fraction(M + P - 1) * (tf + tx)
            + max(Fraction(0), tw - tx)
            + Fraction(2 * (P - 1)) * tp
        )
        rows.append(LinearRow("zb_stage_work_and_warmup", Fraction(1), (), c_work))
        rows.append(LinearRow("zb_fx_critical_path", Fraction(1), (), c_crit))
        t_closed = max(c_work, c_crit)
    else:
        if P % 2 != 0:
            raise ValueError("DualPipe requires even P")
        half = P // 2 - 1
        c_work = Fraction(M) * (tf + tx + tw) + Fraction(half) * (tf + tp)
        c_crit = Fraction(M + half) * (tf + tx) + Fraction(2 * half) * tp
        rows.append(LinearRow("dualpipe_stage_work_and_half_warmup", Fraction(1), (), c_work))
        rows.append(LinearRow("dualpipe_fx_critical_path", Fraction(1), (), c_crit))
        t_closed = max(c_work, c_crit)
    return MakespanLP(var_names=(), rows=tuple(rows)), t_closed


# ============================================================================
# Pillar 3: Cross-Architecture / Cross-Hardware Pareto Dominance Certificate
# ============================================================================


class DominanceVerdict(Enum):
    """Tri-state (directional) certified dominance classification."""

    STRICT_DOMINANCE_AB = "STRICT_DOMINANCE_AB"
    STRICT_DOMINANCE_BA = "STRICT_DOMINANCE_BA"
    ENGINEERING_DEPENDENT_OVERLAP = "ENGINEERING_DEPENDENT_OVERLAP"
    TIER_MISMATCH = "TIER_MISMATCH"


@dataclass(frozen=True)
class IntervalCert:
    """Certified metric interval `[L, U]` at a declared `BoundTier` (`L <= U`)."""

    tier: BoundTier
    L: Fraction
    U: Fraction
    label: str = ""

    def __post_init__(self) -> None:
        object.__setattr__(self, "tier", BoundTier.parse(self.tier))
        object.__setattr__(self, "L", to_fraction(self.L))
        object.__setattr__(self, "U", to_fraction(self.U))
        if self.L > self.U:
            raise ValueError(f"Invalid interval [{self.L}, {self.U}] for {self.label}: L > U")

    def contains(self, x: Fraction | float | int) -> bool:
        v = to_fraction(x)
        return self.L <= v <= self.U

    def to_dict(self) -> dict[str, Any]:
        return {
            "label": self.label,
            "tier": self.tier.name,
            "L": float(self.L),
            "U": float(self.U),
            "L_exact_rat": _frac_pair(self.L),
            "U_exact_rat": _frac_pair(self.U),
        }


@dataclass(frozen=True)
class MultiObjCert:
    """Certified 3-objective box `(latency, cost_per_1m_tok, vram)` at a unified `BoundTier`."""

    name: str
    tier: BoundTier
    latency: IntervalCert
    cost_per_1m_tok: IntervalCert
    vram: IntervalCert

    def __post_init__(self) -> None:
        t = BoundTier.parse(self.tier)
        object.__setattr__(self, "tier", t)
        if not (
            self.latency.tier == t
            and self.cost_per_1m_tok.tier == t
            and self.vram.tier == t
        ):
            raise ValueError(
                f"All objective intervals in MultiObjCert({self.name}) must share tier {t}"
            )

    def to_dict(self) -> dict[str, Any]:
        return {
            "name": self.name,
            "tier": self.tier.name,
            "latency": self.latency.to_dict(),
            "cost_per_1m_tok": self.cost_per_1m_tok.to_dict(),
            "vram": self.vram.to_dict(),
        }


@dataclass(frozen=True)
class ParetoDominanceCert:
    """Machine-checkable verdict certifying comparison of `(S_A, Phi_A)` vs `(S_B, Phi_B)`."""

    system_a: str
    system_b: str
    verdict: DominanceVerdict
    tier_a: BoundTier
    tier_b: BoundTier
    per_objective_verdicts: dict[str, str]
    certified_margins: dict[str, Fraction]
    z3_dominance_unsat: bool | None = None
    reason: str = ""

    def to_dict(self) -> dict[str, Any]:
        return {
            "system_a": self.system_a,
            "system_b": self.system_b,
            "verdict": self.verdict.value,
            "tier_a": self.tier_a.name,
            "tier_b": self.tier_b.name,
            "per_objective_verdicts": dict(self.per_objective_verdicts),
            "certified_margins": {k: float(v) for k, v in self.certified_margins.items()},
            "certified_margins_exact_rat": {
                k: _frac_pair(v) for k, v in self.certified_margins.items()
            },
            "z3_dominance_unsat": self.z3_dominance_unsat,
            "reason": self.reason,
        }


def classify_interval_pair(A: IntervalCert, B: IntervalCert) -> tuple[DominanceVerdict, Fraction]:
    """Exact mirror of Lean's `classifyDominance`."""
    if A.tier != B.tier:
        return DominanceVerdict.TIER_MISMATCH, Fraction(0)
    if A.U < B.L:
        return DominanceVerdict.STRICT_DOMINANCE_AB, B.L - A.U
    if B.U < A.L:
        return DominanceVerdict.STRICT_DOMINANCE_BA, A.L - B.U
    overlap_width = min(A.U, B.U) - max(A.L, B.L)
    return DominanceVerdict.ENGINEERING_DEPENDENT_OVERLAP, overlap_width


def classify_pareto_pair(
    A: MultiObjCert,
    B: MultiObjCert,
    *,
    verify_z3: bool = False,
) -> ParetoDominanceCert:
    """Classify certified 3-objective interval Pareto dominance between `A` and `B`."""
    if A.tier != B.tier:
        return ParetoDominanceCert(
            system_a=A.name,
            system_b=B.name,
            verdict=DominanceVerdict.TIER_MISMATCH,
            tier_a=A.tier,
            tier_b=B.tier,
            per_objective_verdicts={},
            certified_margins={},
            z3_dominance_unsat=None,
            reason=f"Cross-tier comparison forbidden: {A.tier.name} vs {B.tier.name}",
        )

    objs = [
        ("latency", A.latency, B.latency),
        ("cost_per_1m_tok", A.cost_per_1m_tok, B.cost_per_1m_tok),
        ("vram", A.vram, B.vram),
    ]
    per_obj: dict[str, str] = {}
    margins: dict[str, Fraction] = {}
    for k, ia, ib in objs:
        v, m = classify_interval_pair(ia, ib)
        per_obj[k] = v.value
        margins[k] = m

    ab_le_all = all(ia.U <= ib.L for _, ia, ib in objs)
    ab_lt_any = any(ia.U < ib.L for _, ia, ib in objs)
    ba_le_all = all(ib.U <= ia.L for _, ia, ib in objs)
    ba_lt_any = any(ib.U < ia.L for _, ia, ib in objs)

    if ab_le_all and ab_lt_any:
        verdict = DominanceVerdict.STRICT_DOMINANCE_AB
        reason = f"{A.name} strictly Pareto-dominates {B.name} across all admissible implementations"
    elif ba_le_all and ba_lt_any:
        verdict = DominanceVerdict.STRICT_DOMINANCE_BA
        reason = f"{B.name} strictly Pareto-dominates {A.name} across all admissible implementations"
    else:
        verdict = DominanceVerdict.ENGINEERING_DEPENDENT_OVERLAP
        reason = "Tradeoff or interval overlap: dominance is engineering- or weight-dependent"

    z3_ok: bool | None = None
    if verify_z3 and verdict in (
        DominanceVerdict.STRICT_DOMINANCE_AB,
        DominanceVerdict.STRICT_DOMINANCE_BA,
    ):
        z3_mod = _import_z3()
        winner, loser = (A, B) if verdict is DominanceVerdict.STRICT_DOMINANCE_AB else (B, A)
        s = z3_mod.Solver()
        w_l, w_c, w_v = z3_mod.Reals("w_lat w_cost w_vram")
        l_l, l_c, l_v = z3_mod.Reals("l_lat l_cost l_vram")
        s.add(w_l >= _z3_q(z3_mod, winner.latency.L), w_l <= _z3_q(z3_mod, winner.latency.U))
        s.add(
            w_c >= _z3_q(z3_mod, winner.cost_per_1m_tok.L),
            w_c <= _z3_q(z3_mod, winner.cost_per_1m_tok.U),
        )
        s.add(w_v >= _z3_q(z3_mod, winner.vram.L), w_v <= _z3_q(z3_mod, winner.vram.U))
        s.add(l_l >= _z3_q(z3_mod, loser.latency.L), l_l <= _z3_q(z3_mod, loser.latency.U))
        s.add(
            l_c >= _z3_q(z3_mod, loser.cost_per_1m_tok.L),
            l_c <= _z3_q(z3_mod, loser.cost_per_1m_tok.U),
        )
        s.add(l_v >= _z3_q(z3_mod, loser.vram.L), l_v <= _z3_q(z3_mod, loser.vram.U))
        dom_formula = z3_mod.And(
            w_l <= l_l,
            w_c <= l_c,
            w_v <= l_v,
            z3_mod.Or(w_l < l_l, w_c < l_c, w_v < l_v),
        )
        s.add(z3_mod.Not(dom_formula))
        z3_ok = s.check() == z3_mod.unsat
        if not z3_ok:
            raise AssertionError(
                f"Z3 refuted claimed Pareto dominance between {winner.name} and {loser.name}"
            )

    return ParetoDominanceCert(
        system_a=A.name,
        system_b=B.name,
        verdict=verdict,
        tier_a=A.tier,
        tier_b=B.tier,
        per_objective_verdicts=per_obj,
        certified_margins=margins,
        z3_dominance_unsat=z3_ok,
        reason=reason,
    )


def compare_certified(
    a: IntervalCert | MultiObjCert,
    b: IntervalCert | MultiObjCert,
    *,
    verify_z3: bool = False,
) -> ParetoDominanceCert:
    """Compare two single-objective `IntervalCert` or 3-objective `MultiObjCert` systems.

    Rejects mismatched tiers with `DominanceVerdict.TIER_MISMATCH`.
    """
    if isinstance(a, MultiObjCert) and isinstance(b, MultiObjCert):
        return classify_pareto_pair(a, b, verify_z3=verify_z3)
    if isinstance(a, IntervalCert) and isinstance(b, IntervalCert):
        verdict, margin = classify_interval_pair(a, b)
        name_a = a.label or "A"
        name_b = b.label or "B"
        if verdict is DominanceVerdict.TIER_MISMATCH:
            reason = f"Cross-tier comparison forbidden: {a.tier.name} vs {b.tier.name}"
        elif verdict is DominanceVerdict.STRICT_DOMINANCE_AB:
            reason = f"{name_a} strictly dominates {name_b} (U_A < L_B by {float(margin):.6g})"
        elif verdict is DominanceVerdict.STRICT_DOMINANCE_BA:
            reason = f"{name_b} strictly dominates {name_a} (U_B < L_A by {float(margin):.6g})"
        else:
            reason = f"Intervals overlap by {float(margin):.6g}: engineering-dependent"

        z3_ok: bool | None = None
        if verify_z3 and verdict in (
            DominanceVerdict.STRICT_DOMINANCE_AB,
            DominanceVerdict.STRICT_DOMINANCE_BA,
        ):
            z3_mod = _import_z3()
            winner, loser = (a, b) if verdict is DominanceVerdict.STRICT_DOMINANCE_AB else (b, a)
            s = z3_mod.Solver()
            xw, xl = z3_mod.Reals("x_win x_lose")
            s.add(xw >= _z3_q(z3_mod, winner.L), xw <= _z3_q(z3_mod, winner.U))
            s.add(xl >= _z3_q(z3_mod, loser.L), xl <= _z3_q(z3_mod, loser.U))
            s.add(xw >= xl)
            z3_ok = s.check() == z3_mod.unsat
            if not z3_ok:
                raise AssertionError("Z3 refuted claimed strict interval dominance")

        return ParetoDominanceCert(
            system_a=name_a,
            system_b=name_b,
            verdict=verdict,
            tier_a=a.tier,
            tier_b=b.tier,
            per_objective_verdicts={"metric": verdict.value},
            certified_margins={"metric": margin},
            z3_dominance_unsat=z3_ok,
            reason=reason,
        )
    raise TypeError("compare_certified requires both arguments to be IntervalCert or both MultiObjCert")


def certified_pareto_frontier(
    candidates: Sequence[MultiObjCert],
    *,
    verify_z3: bool = False,
) -> dict[str, Any]:
    """Compute certified Pareto frontier over same-tier `MultiObjCert` candidates."""
    if not candidates:
        return {"tier": None, "frontier": [], "strictly_dominated": [], "pairwise": []}
    ref_tier = candidates[0].tier
    for c in candidates[1:]:
        if c.tier != ref_tier:
            raise ValueError(
                f"TIER_MISMATCH in frontier pool: {candidates[0].name}({ref_tier.name}) vs {c.name}({c.tier.name})"
            )

    dominated_by: dict[str, list[str]] = {c.name: [] for c in candidates}
    pairwise: list[ParetoDominanceCert] = []
    for i in range(len(candidates)):
        for j in range(i + 1, len(candidates)):
            cert = classify_pareto_pair(candidates[i], candidates[j], verify_z3=verify_z3)
            pairwise.append(cert)
            if cert.verdict is DominanceVerdict.STRICT_DOMINANCE_AB:
                dominated_by[candidates[j].name].append(candidates[i].name)
            elif cert.verdict is DominanceVerdict.STRICT_DOMINANCE_BA:
                dominated_by[candidates[i].name].append(candidates[j].name)

    frontier = [c.name for c in candidates if not dominated_by[c.name]]
    dominated = [
        {"system": c.name, "strictly_dominated_by": dominated_by[c.name]}
        for c in candidates
        if dominated_by[c.name]
    ]
    return {
        "tier": ref_tier.name,
        "frontier": frontier,
        "strictly_dominated": dominated,
        "pairwise": pairwise,
    }


__all__ = [
    "ALL_WALLS",
    "BoundLadder",
    "BoundTier",
    "DominanceVerdict",
    "FarkasSensitivity",
    "IntervalCert",
    "LinearRow",
    "MakespanLP",
    "MultiObjCert",
    "ParetoDominanceCert",
    "WallKind",
    "WallVector8",
    "build_coupled_vram_remat_lp",
    "build_zb_pipeline_lp",
    "certified_pareto_frontier",
    "classify_interval_pair",
    "classify_pareto_pair",
    "compare_certified",
    "solve_makespan_lp_z3",
    "to_fraction",
]
