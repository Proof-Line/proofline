"""End-to-End Proof-Carrying Performance Certificates & Zero-Trust Verifier (Pillar 5).

Provides:
1. `ProofCarryingCertificate` (`schema_version="pcc-v1"`): canonical JSON-serializable
   exact-rational (`[num, den]`) certificate envelope committed by SHA-256.
2. Emitters interoperable with `proofline.graph.comparability` covering all 6
   Proofline formal certificate families:
   - `emit_bound_ladder_cert` (`bound_ladder`)
   - `emit_farkas_wall_cert` (`farkas_wall`)
   - `emit_pareto_separation_cert` (`pareto_separation`)
   - `emit_queuing_stability_cert` (`queuing_stability`)
   - `emit_error_budget_cert` (`error_budget`)
   - `emit_schedule_gap_cert` (`schedule_gap`)
3. Zero-trust standalone Python verifier (`verify_certificate`) using ONLY exact
   `fractions.Fraction` and canonical SHA-256 verification (never trusts precomputed
   booleans or floating-point summaries).
4. Canonical Lean 4 witness serializer (`to_lean_witness_text`) and live Lean 4
   cross-verifier (`verify_certificate_lean`) executing `proofs/ProofCarryingChecker.lean`.

ZERO top-level external dependencies (`z3`, `numpy`, `torch` are NEVER imported).
"""

from __future__ import annotations

from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from fractions import Fraction
import hashlib
import hmac
import json
import math
import os
from pathlib import Path
import shutil
import subprocess
import tempfile
from typing import Any

from proofline.graph.comparability import (
    ALL_WALLS,
    BoundLadder,
    BoundTier,
    DominanceVerdict,
    FarkasSensitivity,
    IntervalCert,
    MultiObjCert,
    ParetoDominanceCert,
    WallVector8,
    to_fraction,
)

SCHEMA_VERSION = "pcc-v1"

SUPPORTED_CLAIM_KINDS: tuple[str, ...] = (
    "bound_ladder",
    "farkas_wall",
    "pareto_separation",
    "queuing_stability",
    "error_budget",
    "schedule_gap",
    "gemm_hk_floor",
    "ktier_aligned_floor",
    "revolve_remat_floor",
    "hbl_contraction_floor",
    "fft_io_floor",
)

RationalLike = int | float | str | Fraction


# ============================================================================
# Exact Rational & Canonical Digest Helpers
# ============================================================================


def _is_strict_int(val: Any) -> bool:
    return isinstance(val, int) and not isinstance(val, bool)


def _to_exact_fraction(val: RationalLike | Sequence[int]) -> Fraction:
    """Convert numeric input or `[num, den]` pair to exact `Fraction`."""
    if isinstance(val, (list, tuple)) and len(val) == 2:
        num, den = val
        if not (_is_strict_int(num) and _is_strict_int(den)):
            raise TypeError(f"Rational pair must contain strict ints, got {val!r}")
        if den <= 0:
            raise ValueError(f"Rational denominator must be > 0, got {den}")
        return Fraction(num, den)
    return to_fraction(val)  # type: ignore[arg-type]


def rat_pair(val: RationalLike | Sequence[int]) -> list[int]:
    """Encode a rational number as canonical exact `[num, den]` integer pair (`den > 0`)."""
    frac = _to_exact_fraction(val)
    return [int(frac.numerator), int(frac.denominator)]


def _parse_exact_rat(raw: Any, field_name: str, failures: list[str]) -> Fraction | None:
    """Zero-trust parser for a `[num, den]` exact rational pair with `den > 0`."""
    if not isinstance(raw, (list, tuple)) or len(raw) != 2:
        failures.append(f"{field_name}: expected [num, den] exact rational pair, got {raw!r}")
        return None
    num, den = raw[0], raw[1]
    if not _is_strict_int(num):
        failures.append(f"{field_name}: numerator must be strict int, got {num!r}")
        return None
    if not _is_strict_int(den):
        failures.append(f"{field_name}: denominator must be strict int, got {den!r}")
        return None
    if den <= 0:
        failures.append(f"{field_name}: denominator must be > 0, got {den}")
        return None
    return Fraction(num, den)


def _raw_pair_tokens(raw: Any, field_name: str) -> tuple[int, int]:
    """Extract raw `(num, den)` integers for Lean serialization (preserves invalid dens for adversarial testing)."""
    if not isinstance(raw, (list, tuple)) or len(raw) != 2:
        raise ValueError(f"{field_name}: expected [num, den] pair, got {raw!r}")
    num, den = raw[0], raw[1]
    if not (_is_strict_int(num) and _is_strict_int(den)):
        raise ValueError(f"{field_name}: pair elements must be strict ints, got {raw!r}")
    return int(num), int(den)


def _reject_nonfinite_json(token: str) -> None:
    raise ValueError(f"Non-finite JSON constant rejected: {token!r}")


def _canonical_json_bytes(obj: Mapping[str, Any]) -> bytes:
    return json.dumps(
        obj,
        sort_keys=True,
        separators=(",", ":"),
        ensure_ascii=True,
        allow_nan=False,
    ).encode("utf-8")


def compute_certificate_digest(
    *,
    schema_version: str,
    claim_kind: str,
    subject: str,
    payload: Mapping[str, Any],
    witness: Mapping[str, Any],
) -> str:
    """Compute canonical SHA-256 hex digest committing over all certificate body fields."""
    body = {
        "schema_version": schema_version,
        "claim_kind": claim_kind,
        "subject": subject,
        "payload": payload,
        "witness": witness,
    }
    return hashlib.sha256(_canonical_json_bytes(body)).hexdigest()


# ============================================================================
# Core Certificate & Verification Result Dataclasses
# ============================================================================


@dataclass(frozen=True)
class ProofCarryingCertificate:
    """Self-contained exact-rational performance certificate with SHA-256 commitment."""

    claim_kind: str
    subject: str
    payload: dict[str, Any]
    witness: dict[str, Any]
    sha256_digest: str
    schema_version: str = SCHEMA_VERSION

    @classmethod
    def create(
        cls,
        *,
        claim_kind: str,
        subject: str,
        payload: dict[str, Any],
        witness: dict[str, Any],
        schema_version: str = SCHEMA_VERSION,
    ) -> ProofCarryingCertificate:
        digest = compute_certificate_digest(
            schema_version=schema_version,
            claim_kind=claim_kind,
            subject=subject,
            payload=payload,
            witness=witness,
        )
        return cls(
            schema_version=schema_version,
            claim_kind=claim_kind,
            subject=subject,
            payload=payload,
            witness=witness,
            sha256_digest=digest,
        )

    def to_dict(self) -> dict[str, Any]:
        return {
            "schema_version": self.schema_version,
            "claim_kind": self.claim_kind,
            "subject": self.subject,
            "payload": self.payload,
            "witness": self.witness,
            "sha256_digest": self.sha256_digest,
        }

    def to_json(self, *, indent: int | None = None) -> str:
        return json.dumps(
            self.to_dict(),
            sort_keys=True,
            indent=indent,
            ensure_ascii=True,
            allow_nan=False,
        )

    @classmethod
    def from_dict(cls, data: Mapping[str, Any]) -> ProofCarryingCertificate:
        return cls(
            schema_version=str(data["schema_version"]),
            claim_kind=str(data["claim_kind"]),
            subject=str(data["subject"]),
            payload=dict(data["payload"]),
            witness=dict(data["witness"]),
            sha256_digest=str(data["sha256_digest"]),
        )

    @classmethod
    def from_json(cls, raw: str) -> ProofCarryingCertificate:
        parsed = json.loads(raw, parse_constant=_reject_nonfinite_json)
        if not isinstance(parsed, dict):
            raise ValueError("Certificate JSON root must be an object")
        return cls.from_dict(parsed)


@dataclass(frozen=True)
class VerificationResult:
    """Zero-trust standalone verification outcome."""

    verified: bool
    claim_kind: str
    checks_passed: tuple[str, ...]
    failures: tuple[str, ...]
    digest_ok: bool

    def to_dict(self) -> dict[str, Any]:
        return {
            "verified": self.verified,
            "claim_kind": self.claim_kind,
            "checks_passed": list(self.checks_passed),
            "failures": list(self.failures),
            "digest_ok": self.digest_ok,
        }


@dataclass(frozen=True)
class LeanVerificationResult:
    """Live Lean 4 (`lean --run proofs/ProofCarryingChecker.lean`) cross-verification outcome."""

    verified: bool
    claim_kind: str
    exit_code: int
    verdict_line: str
    stdout: str
    stderr: str
    python_result: VerificationResult
    python_verified: bool
    python_math_verified: bool
    agrees_with_python: bool
    lean_exe: str
    checker_path: str

    def to_dict(self) -> dict[str, Any]:
        return {
            "verified": self.verified,
            "claim_kind": self.claim_kind,
            "exit_code": self.exit_code,
            "verdict_line": self.verdict_line,
            "stdout": self.stdout,
            "stderr": self.stderr,
            "python_verified": self.python_verified,
            "python_math_verified": self.python_math_verified,
            "agrees_with_python": self.agrees_with_python,
            "lean_exe": self.lean_exe,
            "checker_path": self.checker_path,
        }


# ============================================================================
# Certificate Emitters (All 6 Families)
# ============================================================================


def emit_bound_ladder_cert(
    ladder: BoundLadder,
    subject: str = "",
) -> ProofCarryingCertificate:
    """Emit a `bound_ladder` certificate from a `BoundLadder` instance."""
    if not isinstance(ladder, BoundLadder):
        raise TypeError(f"Expected BoundLadder, got {type(ladder).__name__}")
    gaps = ladder.gap_decomposition()
    payload = {
        "unit": ladder.unit,
        "uncond": rat_pair(ladder.t_uncond),
        "alg": rat_pair(ladder.t_alg),
        "sched": rat_pair(ladder.t_sched),
        "measured": rat_pair(ladder.at_tier(BoundTier.MEASURED)),
    }
    witness = {
        "alg_tax": rat_pair(gaps["algorithmic_tax"]),
        "sched_tax": rat_pair(gaps["schedule_tax"]),
        "headroom": rat_pair(gaps["engineering_headroom"]),
        "total_gap": rat_pair(gaps["total_gap"]),
    }
    return ProofCarryingCertificate.create(
        claim_kind="bound_ladder",
        subject=subject or ladder.label or "bound_ladder",
        payload=payload,
        witness=witness,
    )


def emit_farkas_wall_cert(
    walls: WallVector8,
    farkas: FarkasSensitivity | None = None,
    subject: str = "",
) -> ProofCarryingCertificate:
    """Emit an 8-wall `farkas_wall` optimality certificate.

    If `farkas` is omitted, automatically computes an exact rational Farkas dual
    vector `y` distributed uniformly over all dominant walls attaining `T* = max_i w_i`.
    """
    if not isinstance(walls, WallVector8):
        raise TypeError(f"Expected WallVector8, got {type(walls).__name__}")

    wall_vals = [walls.get(k) for k in ALL_WALLS]
    wall_names = [k.value for k in ALL_WALLS]

    if farkas is not None:
        if not isinstance(farkas, FarkasSensitivity):
            raise TypeError(f"Expected FarkasSensitivity or None, got {type(farkas).__name__}")
        t_star = to_fraction(farkas.T_z3_exact)
        dual_vals: list[Fraction] = []
        for k in ALL_WALLS:
            prefixed = f"wall_{k.value}"
            if prefixed in farkas.shadow_prices:
                dual_vals.append(to_fraction(farkas.shadow_prices[prefixed]))
            elif k.value in farkas.shadow_prices:
                dual_vals.append(to_fraction(farkas.shadow_prices[k.value]))
            else:
                dual_vals.append(Fraction(0))
    else:
        t_star = walls.wall_max()
        dom_indices = [i for i, val in enumerate(wall_vals) if val == t_star]
        weight = Fraction(1, len(dom_indices))
        dual_vals = [weight if i in dom_indices else Fraction(0) for i in range(len(ALL_WALLS))]

    payload = {
        "unit": walls.unit,
        "wall_names": wall_names,
        "walls": [rat_pair(w) for w in wall_vals],
        "t_star": rat_pair(t_star),
    }
    witness = {
        "dual_y": [rat_pair(y) for y in dual_vals],
        "dominant_walls": [wall_names[i] for i, y in enumerate(dual_vals) if y > 0],
    }
    return ProofCarryingCertificate.create(
        claim_kind="farkas_wall",
        subject=subject or "farkas_wall_8",
        payload=payload,
        witness=witness,
    )


def _coerce_tier_rank(tier: BoundTier | int | str) -> int:
    if isinstance(tier, BoundTier):
        return int(tier.value)
    if _is_strict_int(tier):
        if int(tier) < 0:
            raise ValueError(f"Tier rank must be >= 0, got {tier}")
        return int(tier)
    return int(BoundTier.parse(str(tier)).value)


def emit_pareto_separation_cert(
    cert_or_bounds: Any,
    subject: str = "",
    *,
    interval_a: IntervalCert | None = None,
    interval_b: IntervalCert | None = None,
    objective: str | None = None,
) -> ProofCarryingCertificate:
    """Emit a `pareto_separation` strict interval dominance certificate.

    Accepts:
    - `(IntervalCert, IntervalCert)` pair `(A, B)`
    - `(MultiObjCert, MultiObjCert)` pair (auto-selects a strictly separated objective when `objective=None`)
    - `ParetoDominanceCert` (optionally paired with `interval_a`, `interval_b`; when `objective=None`,
      auto-selects the first objective with strictly positive separation margin)
    - 4-tuple `(l_a, u_a, l_b, u_b)` of exact rationals/numbers
    - Mapping containing `l_a`/`L_A`, `u_a`/`U_A`, `l_b`/`L_B`, `u_b`/`U_B` (and optional `tier_a`/`tier_b`)
    """
    tier_a = BoundTier.SCHEDULE_CLASS.value
    tier_b = BoundTier.SCHEDULE_CLASS.value
    sys_a = "A"
    sys_b = "B"
    verdict_note = ""
    selected_objective = objective or ""

    if isinstance(cert_or_bounds, ParetoDominanceCert):
        pcert = cert_or_bounds
        tier_a = pcert.tier_a.value
        tier_b = pcert.tier_b.value
        sys_a = pcert.system_a
        sys_b = pcert.system_b
        verdict_note = pcert.verdict.value
        if interval_a is not None and interval_b is not None:
            l_a, u_a = interval_a.L, interval_a.U
            l_b, u_b = interval_b.L, interval_b.U
            tier_a = interval_a.tier.value
            tier_b = interval_b.tier.value
        else:
            margins = pcert.certified_margins
            margin = Fraction(0)
            if objective is not None:
                if objective in margins:
                    margin = to_fraction(margins[objective])
                    selected_objective = objective
                elif "metric" in margins:
                    margin = to_fraction(margins["metric"])
                    selected_objective = "metric"
            else:
                ordered_keys = list(
                    dict.fromkeys(("latency", "cost_per_1m_tok", "vram", "metric", *margins.keys()))
                )
                if pcert.verdict in (
                    DominanceVerdict.STRICT_DOMINANCE_AB,
                    DominanceVerdict.STRICT_DOMINANCE_BA,
                ):
                    picked = False
                    for k in ordered_keys:
                        if k in margins:
                            m_val = to_fraction(margins[k])
                            if m_val > 0:
                                margin = m_val
                                selected_objective = k
                                picked = True
                                break
                    if not picked and margins:
                        first_k = next(k for k in ordered_keys if k in margins)
                        margin = to_fraction(margins[first_k])
                        selected_objective = first_k
                elif margins:
                    first_k = next(k for k in ordered_keys if k in margins)
                    margin = to_fraction(margins[first_k])
                    selected_objective = first_k

            if pcert.verdict is DominanceVerdict.STRICT_DOMINANCE_AB:
                l_a, u_a = Fraction(0), Fraction(0)
                l_b, u_b = margin, margin
            elif pcert.verdict is DominanceVerdict.STRICT_DOMINANCE_BA:
                sys_a, sys_b = pcert.system_b, pcert.system_a
                tier_a, tier_b = pcert.tier_b.value, pcert.tier_a.value
                l_a, u_a = Fraction(0), Fraction(0)
                l_b, u_b = margin, margin
            elif pcert.verdict is DominanceVerdict.ENGINEERING_DEPENDENT_OVERLAP:
                ov = max(Fraction(0), margin)
                l_a, u_a = Fraction(0), ov
                l_b, u_b = Fraction(0), ov
            else:
                l_a, u_a = Fraction(0), Fraction(0)
                l_b, u_b = Fraction(0), Fraction(0)
    elif isinstance(cert_or_bounds, Mapping):
        def _pick(keys: tuple[str, ...]) -> Any:
            for k in keys:
                if k in cert_or_bounds:
                    return cert_or_bounds[k]
            raise KeyError(f"Missing required bound key (tried {keys})")

        l_a = _to_exact_fraction(_pick(("l_a", "L_A", "la")))
        u_a = _to_exact_fraction(_pick(("u_a", "U_A", "ua")))
        l_b = _to_exact_fraction(_pick(("l_b", "L_B", "lb")))
        u_b = _to_exact_fraction(_pick(("u_b", "U_B", "ub")))
        common_tier = (
            _coerce_tier_rank(cert_or_bounds["tier"])
            if "tier" in cert_or_bounds
            else None
        )
        if "tier_a" in cert_or_bounds:
            tier_a = _coerce_tier_rank(cert_or_bounds["tier_a"])
        elif common_tier is not None:
            tier_a = common_tier
        if "tier_b" in cert_or_bounds:
            tier_b = _coerce_tier_rank(cert_or_bounds["tier_b"])
        elif common_tier is not None:
            tier_b = common_tier
        sys_a = str(cert_or_bounds.get("system_a", "A"))
        sys_b = str(cert_or_bounds.get("system_b", "B"))
    elif isinstance(cert_or_bounds, (tuple, list)):
        if len(cert_or_bounds) == 2 and isinstance(cert_or_bounds[0], IntervalCert) and isinstance(cert_or_bounds[1], IntervalCert):
            ia, ib = cert_or_bounds[0], cert_or_bounds[1]
            tier_a, tier_b = ia.tier.value, ib.tier.value
            l_a, u_a = ia.L, ia.U
            l_b, u_b = ib.L, ib.U
            sys_a = ia.label or "A"
            sys_b = ib.label or "B"
        elif len(cert_or_bounds) == 2 and isinstance(cert_or_bounds[0], MultiObjCert) and isinstance(cert_or_bounds[1], MultiObjCert):
            ma, mb = cert_or_bounds[0], cert_or_bounds[1]
            if objective is not None:
                if not hasattr(ma, objective) or not hasattr(mb, objective):
                    raise ValueError(f"Unknown MultiObjCert objective: {objective!r}")
                chosen_obj = objective
            else:
                chosen_obj = "latency"
                for cand_obj in ("latency", "cost_per_1m_tok", "vram"):
                    ca = getattr(ma, cand_obj)
                    cb = getattr(mb, cand_obj)
                    if ca.U < cb.L:
                        chosen_obj = cand_obj
                        break
            selected_objective = chosen_obj
            ia = getattr(ma, chosen_obj)
            ib = getattr(mb, chosen_obj)
            tier_a, tier_b = ia.tier.value, ib.tier.value
            l_a, u_a = ia.L, ia.U
            l_b, u_b = ib.L, ib.U
            sys_a = ma.name
            sys_b = mb.name
        elif len(cert_or_bounds) == 4:
            l_a = _to_exact_fraction(cert_or_bounds[0])
            u_a = _to_exact_fraction(cert_or_bounds[1])
            l_b = _to_exact_fraction(cert_or_bounds[2])
            u_b = _to_exact_fraction(cert_or_bounds[3])
        else:
            raise TypeError(
                "cert_or_bounds sequence must be (IntervalCert, IntervalCert), "
                "(MultiObjCert, MultiObjCert), or (l_a, u_a, l_b, u_b)"
            )
    else:
        raise TypeError(f"Unsupported cert_or_bounds type: {type(cert_or_bounds).__name__}")

    payload: dict[str, Any] = {
        "system_a": sys_a,
        "system_b": sys_b,
        "tier_a": int(tier_a),
        "tier_b": int(tier_b),
        "l_a": rat_pair(l_a),
        "u_a": rat_pair(u_a),
        "l_b": rat_pair(l_b),
        "u_b": rat_pair(u_b),
    }
    if selected_objective:
        payload["objective"] = selected_objective
    witness: dict[str, Any] = {
        "separation_margin": rat_pair(l_b - u_a),
    }
    if verdict_note:
        witness["source_verdict"] = verdict_note

    return ProofCarryingCertificate.create(
        claim_kind="pareto_separation",
        subject=subject or f"{sys_a}_dominates_{sys_b}",
        payload=payload,
        witness=witness,
    )


def emit_queuing_stability_cert(
    arrival_rps: RationalLike,
    service_cap_rps: RationalLike,
    snc_latency_s: RationalLike,
    snc_burst: RationalLike,
    snc_rate: RationalLike,
    slo_delay_s: RationalLike,
    subject: str = "",
    *,
    snc_arrival_rate: RationalLike | None = None,
) -> ProofCarryingCertificate:
    """Emit a `queuing_stability` certificate covering stability (`λ < μ`) and
    deterministic SNC delay bound (`T_srv + σ / R ≤ D_slo` with `0 ≤ ρ_arr ≤ R`).

    `snc_arrival_rate` (`ρ_arr`) MUST share units with `snc_burst` / `snc_rate`
    (e.g. tokens/s when `snc_burst` is in tokens and `snc_rate` is in tokens/s).
    When omitted (`None`), defaults to `arrival_rps` for request-unit SNC callers.
    """
    lam = _to_exact_fraction(arrival_rps)
    mu = _to_exact_fraction(service_cap_rps)
    rho_arr = lam if snc_arrival_rate is None else _to_exact_fraction(snc_arrival_rate)
    t_srv = _to_exact_fraction(snc_latency_s)
    sigma = _to_exact_fraction(snc_burst)
    rate = _to_exact_fraction(snc_rate)
    d_slo = _to_exact_fraction(slo_delay_s)

    payload = {
        "arrival_rps": rat_pair(lam),
        "service_cap_rps": rat_pair(mu),
        "snc_arrival_rate": rat_pair(rho_arr),
        "snc_latency_s": rat_pair(t_srv),
        "snc_burst": rat_pair(sigma),
        "snc_rate": rat_pair(rate),
        "slo_delay_s": rat_pair(d_slo),
    }
    witness: dict[str, Any] = {}
    if mu > 0:
        witness["utilization_rho"] = rat_pair(lam / mu)
    if rate > 0:
        delay_bound = t_srv + sigma / rate
        witness["snc_delay_bound_s"] = rat_pair(delay_bound)
        witness["slo_headroom_s"] = rat_pair(d_slo - delay_bound)

    return ProofCarryingCertificate.create(
        claim_kind="queuing_stability",
        subject=subject or "queuing_snc_stability",
        payload=payload,
        witness=witness,
    )


def emit_error_budget_cert(
    achieved_eps: RationalLike,
    tol_eps: RationalLike,
    peak_mag: RationalLike,
    max_normal: RationalLike,
    subject: str = "",
) -> ProofCarryingCertificate:
    """Emit an `error_budget` certificate covering `0 ≤ ε_achieved ≤ ε_tol` and
    `0 ≤ peak_mag ≤ max_normal` (`max_normal > 0`)."""
    eps_a = _to_exact_fraction(achieved_eps)
    eps_t = _to_exact_fraction(tol_eps)
    peak = _to_exact_fraction(peak_mag)
    max_n = _to_exact_fraction(max_normal)

    payload = {
        "achieved_eps": rat_pair(eps_a),
        "tol_eps": rat_pair(eps_t),
        "peak_mag": rat_pair(peak),
        "max_normal": rat_pair(max_n),
    }
    witness = {
        "eps_margin": rat_pair(eps_t - eps_a),
        "range_margin": rat_pair(max_n - peak),
    }
    return ProofCarryingCertificate.create(
        claim_kind="error_budget",
        subject=subject or "numerical_error_budget",
        payload=payload,
        witness=witness,
    )


def emit_schedule_gap_cert(
    ub_s: RationalLike,
    lb_s: RationalLike,
    max_gap_frac: RationalLike,
    subject: str = "",
) -> ProofCarryingCertificate:
    """Emit a `schedule_gap` certificate covering `0 < lb ≤ ub`, `max_gap_frac ≥ 0`,
    and `(ub - lb) / lb ≤ max_gap_frac`."""
    ub = _to_exact_fraction(ub_s)
    lb = _to_exact_fraction(lb_s)
    cap = _to_exact_fraction(max_gap_frac)

    payload = {
        "ub_s": rat_pair(ub),
        "lb_s": rat_pair(lb),
        "max_gap_frac": rat_pair(cap),
    }
    witness: dict[str, Any] = {
        "abs_gap_s": rat_pair(ub - lb),
    }
    if lb > 0:
        witness["rel_gap_frac"] = rat_pair((ub - lb) / lb)

    return ProofCarryingCertificate.create(
        claim_kind="schedule_gap",
        subject=subject or "schedule_optimality_gap",
        payload=payload,
        witness=witness,
    )


def _exact_floor_sqrt_rat(value: Fraction, scale: int = 1_000_000_000) -> Fraction:
    """Return an exact rational `r >= 0` guaranteed to satisfy `r^2 <= value`."""
    if value <= 0:
        return Fraction(0)
    scaled = (value.numerator * scale * scale) // value.denominator
    return Fraction(math.isqrt(scaled), scale)


def _exact_floor_nth_root_rat(value: Fraction, n: int, scale: int = 1_000_000) -> Fraction:
    """Return an exact rational `r >= 0` guaranteed to satisfy `r^n <= value`."""
    if value <= 0 or n < 1:
        return Fraction(0)
    if n == 1:
        return value
    if n == 2:
        return _exact_floor_sqrt_rat(value, scale=scale)
    target = (value.numerator * (scale ** n)) // value.denominator
    if target <= 0:
        return Fraction(0)
    lo = 0
    hi = 1
    while (hi ** n) <= target:
        lo = hi
        hi *= 2
    while lo + 1 < hi:
        mid = (lo + hi) // 2
        if (mid ** n) <= target:
            lo = mid
        else:
            hi = mid
    return Fraction(lo, scale)


def emit_gemm_hk_floor_cert(
    *,
    m_mem_bytes: RationalLike,
    work_macs: RationalLike,
    b_a: RationalLike,
    b_b: RationalLike,
    b_c: RationalLike,
    q_comp_bytes: RationalLike,
    bandwidth_bps: RationalLike,
    q_hk_bytes: RationalLike | None = None,
    q_claim_bytes: RationalLike | None = None,
    t_claim_s: RationalLike | None = None,
    subject: str = "",
    m: int | None = None,
    n: int | None = None,
    k: int | None = None,
    batch: int | None = None,
    a_shared_batch: bool | None = None,
    b_shared_batch: bool | None = None,
    output_materialized: bool | None = None,
    aliased_ab: bool | None = None,
    cold_start: bool | None = None,
) -> ProofCarryingCertificate:
    """Emit a zero-`sqrt` `gemm_hk_floor` certificate certifying the Lean-4-proved
    cold-start Loomis-Whitney square-law floor `M * q_hk^2 <= 4 * bA * bB * bC * W^2`.

    When contraction dimensions / applicability flags (`m`, `n`, `k`, `batch`,
    `a_shared_batch`, `b_shared_batch`, `output_materialized`, `aliased_ab`,
    `cold_start`) are supplied, they are bound in `payload["preconditions"]` and
    enforced by `verify_certificate` (rejecting e.g. double-broadcast batch GEMMs
    that violate Loomis-Whitney injectivity across `batch`)."""
    m_mem = _to_exact_fraction(m_mem_bytes)
    work = _to_exact_fraction(work_macs)
    ba = _to_exact_fraction(b_a)
    bb = _to_exact_fraction(b_b)
    bc = _to_exact_fraction(b_c)
    q_comp = _to_exact_fraction(q_comp_bytes)
    bw = _to_exact_fraction(bandwidth_bps)

    if q_hk_bytes is not None:
        q_hk = _to_exact_fraction(q_hk_bytes)
    elif m_mem > 0 and ba > 0 and bb > 0 and bc > 0 and work >= 0:
        rhs_sq = (Fraction(4) * ba * bb * bc * work * work) / m_mem
        q_hk = _exact_floor_sqrt_rat(rhs_sq)
    else:
        q_hk = Fraction(0)

    q_claim = _to_exact_fraction(q_claim_bytes) if q_claim_bytes is not None else max(q_comp, q_hk)
    if t_claim_s is not None:
        t_claim = _to_exact_fraction(t_claim_s)
    elif bw > 0:
        t_claim = q_claim / bw
    else:
        t_claim = Fraction(0)

    payload: dict[str, Any] = {
        "m_mem_bytes": rat_pair(m_mem),
        "work_macs": rat_pair(work),
        "b_a": rat_pair(ba),
        "b_b": rat_pair(bb),
        "b_c": rat_pair(bc),
        "q_comp_bytes": rat_pair(q_comp),
        "q_claim_bytes": rat_pair(q_claim),
        "bandwidth_bps": rat_pair(bw),
        "t_claim_s": rat_pair(t_claim),
    }
    precond: dict[str, Any] = {}
    if m is not None:
        precond["m"] = int(m)
    if n is not None:
        precond["n"] = int(n)
    if k is not None:
        precond["k"] = int(k)
    if batch is not None:
        precond["batch"] = int(batch)
    if a_shared_batch is not None:
        precond["a_shared_batch"] = bool(a_shared_batch)
    if b_shared_batch is not None:
        precond["b_shared_batch"] = bool(b_shared_batch)
    if output_materialized is not None:
        precond["output_materialized"] = bool(output_materialized)
    if aliased_ab is not None:
        precond["aliased_ab"] = bool(aliased_ab)
    if cold_start is not None:
        precond["cold_start"] = bool(cold_start)
    if precond:
        payload["preconditions"] = precond
    witness = {
        "q_hk_bytes": rat_pair(q_hk),
    }
    return ProofCarryingCertificate.create(
        claim_kind="gemm_hk_floor",
        subject=subject or "gemm_hk_floor",
        payload=payload,
        witness=witness,
    )


def emit_ktier_aligned_floor_cert(
    *,
    q_raw_bytes: RationalLike,
    line_bytes: RationalLike,
    bandwidth_bps: RationalLike,
    k_lines: int | None = None,
    q_aligned_bytes: RationalLike | None = None,
    t_claim_s: RationalLike | None = None,
    subject: str = "",
) -> ProofCarryingCertificate:
    """Emit a `ktier_aligned_floor` certificate certifying cache-line-aligned
    K-tier byte traffic (`KTierHierarchyBounds.lean:line_granularity_sound`)."""
    q_raw = _to_exact_fraction(q_raw_bytes)
    line = _to_exact_fraction(line_bytes)
    bw = _to_exact_fraction(bandwidth_bps)

    if k_lines is None:
        if q_raw <= 0 or line <= 0:
            k_val = 0
        else:
            ratio = q_raw / line
            k_val = (ratio.numerator + ratio.denominator - 1) // ratio.denominator
    else:
        if not _is_strict_int(k_lines) or k_lines < 0:
            raise ValueError(f"k_lines must be a non-negative int, got {k_lines!r}")
        k_val = int(k_lines)

    q_aligned = (
        _to_exact_fraction(q_aligned_bytes)
        if q_aligned_bytes is not None
        else Fraction(k_val) * line
    )
    t_claim = (
        _to_exact_fraction(t_claim_s)
        if t_claim_s is not None
        else (q_aligned / bw if bw > 0 else Fraction(0))
    )

    payload = {
        "q_raw_bytes": rat_pair(q_raw),
        "line_bytes": rat_pair(line),
        "q_aligned_bytes": rat_pair(q_aligned),
        "bandwidth_bps": rat_pair(bw),
        "t_claim_s": rat_pair(t_claim),
    }
    witness = {
        "k_lines": k_val,
    }
    return ProofCarryingCertificate.create(
        claim_kind="ktier_aligned_floor",
        subject=subject or "ktier_aligned_floor",
        payload=payload,
        witness=witness,
    )


def emit_revolve_remat_floor_cert(
    *,
    layers: int,
    slots: int,
    t_fwd_unit_s: RationalLike,
    rep_count: int | None = None,
    r_claim: int | None = None,
    t_claim_s: RationalLike | None = None,
    subject: str = "",
) -> ProofCarryingCertificate:
    """Emit a `revolve_remat_floor` certificate certifying Griewank-Walther
    binomial rematerialization (`BinomialRematerialization.lean:minRecomp`)."""
    if not (_is_strict_int(layers) and layers >= 1):
        raise ValueError(f"layers must be int >= 1, got {layers!r}")
    if not (_is_strict_int(slots) and slots >= 0):
        raise ValueError(f"slots must be int >= 0, got {slots!r}")
    t_fwd = _to_exact_fraction(t_fwd_unit_s)

    if rep_count is None:
        if layers <= 1:
            t_val = 0
        elif slots == 0:
            raise ValueError("slots must be >= 1 when layers > 1 for finite repetition count")
        else:
            t_val = 1
            while math.comb(slots + t_val, slots) < layers:
                t_val += 1
    else:
        if not (_is_strict_int(rep_count) and rep_count >= 0):
            raise ValueError(f"rep_count must be int >= 0, got {rep_count!r}")
        t_val = int(rep_count)

    r_exact = max(0, t_val * layers - math.comb(slots + t_val, slots + 1))
    r_val = r_exact if r_claim is None else int(r_claim)
    t_claim = (
        _to_exact_fraction(t_claim_s)
        if t_claim_s is not None
        else Fraction(r_val) * t_fwd
    )

    payload = {
        "layers": int(layers),
        "slots": int(slots),
        "r_claim": r_val,
        "t_fwd_unit_s": rat_pair(t_fwd),
        "t_claim_s": rat_pair(t_claim),
    }
    witness = {
        "rep_count": t_val,
    }
    return ProofCarryingCertificate.create(
        claim_kind="revolve_remat_floor",
        subject=subject or "revolve_remat_floor",
        payload=payload,
        witness=witness,
    )


_MAX_HBL_EXP = 64
_MAX_FFT_LOG2 = 256
_MAX_VERIFIER_RAT_BITS = 512


def _rat_within_bit_budget(q: Fraction, max_bits: int = _MAX_VERIFIER_RAT_BITS) -> bool:
    return q.numerator.bit_length() <= max_bits and q.denominator.bit_length() <= max_bits


def emit_hbl_contraction_floor_cert(
    *,
    m_mem_bytes: RationalLike,
    work: RationalLike,
    coeff_num: RationalLike,
    coeff_den: RationalLike = 1,
    exp_q: int = 2,
    exp_m: int = 1,
    exp_w: int = 2,
    q_comp_bytes: RationalLike,
    bandwidth_bps: RationalLike,
    q_hbl_bytes: RationalLike | None = None,
    q_claim_bytes: RationalLike | None = None,
    t_claim_s: RationalLike | None = None,
    contraction_kind: str = "custom",
    descriptor: Mapping[str, Any] | None = None,
    subject: str = "",
) -> ProofCarryingCertificate:
    """Emit a zero-float `hbl_contraction_floor` certificate certifying the exact
    integer-power HBL inequality `coeff_den * M^exp_m * q_hbl^exp_q <= coeff_num * W^exp_w`
    (covers GEMM, Conv1d/2d/3d with `coeff_den = active_kernel_vol`, and custom einsum).

    When `contraction_kind` is `"conv_nd"` or `"gemm"` with a valid physical `descriptor`,
    `assumption_tier` is `"PHYSICAL_UNCOND"`; custom user-supplied parameters are tagged
    `"CONDITIONAL_HBL"` to surface their external HBL premise explicitly."""
    for fname, val in (("exp_q", exp_q), ("exp_m", exp_m), ("exp_w", exp_w)):
        if not (_is_strict_int(val) and 1 <= val <= _MAX_HBL_EXP):
            raise ValueError(f"{fname} must be int in [1, {_MAX_HBL_EXP}], got {val!r}")
    m_mem = _to_exact_fraction(m_mem_bytes)
    w_val = _to_exact_fraction(work)
    c_num = _to_exact_fraction(coeff_num)
    c_den = _to_exact_fraction(coeff_den)
    q_comp = _to_exact_fraction(q_comp_bytes)
    bw = _to_exact_fraction(bandwidth_bps)

    if q_hbl_bytes is not None:
        q_hbl = _to_exact_fraction(q_hbl_bytes)
    elif m_mem > 0 and c_num > 0 and c_den > 0 and w_val >= 0:
        rhs = (c_num * (w_val ** exp_w)) / (c_den * (m_mem ** exp_m))
        q_hbl = _exact_floor_nth_root_rat(rhs, exp_q)
    else:
        q_hbl = Fraction(0)

    q_claim = _to_exact_fraction(q_claim_bytes) if q_claim_bytes is not None else max(q_comp, q_hbl)
    t_claim = (
        _to_exact_fraction(t_claim_s)
        if t_claim_s is not None
        else (q_claim / bw if bw > 0 else Fraction(0))
    )
    tier = "PHYSICAL_UNCOND" if (contraction_kind in ("conv_nd", "gemm") and descriptor) else "CONDITIONAL_HBL"
    payload: dict[str, Any] = {
        "m_mem_bytes": rat_pair(m_mem),
        "work": rat_pair(w_val),
        "coeff_num": rat_pair(c_num),
        "coeff_den": rat_pair(c_den),
        "exp_q": int(exp_q),
        "exp_m": int(exp_m),
        "exp_w": int(exp_w),
        "q_comp_bytes": rat_pair(q_comp),
        "q_claim_bytes": rat_pair(q_claim),
        "bandwidth_bps": rat_pair(bw),
        "t_claim_s": rat_pair(t_claim),
        "contraction_kind": str(contraction_kind),
        "assumption_tier": tier,
    }
    if descriptor is not None:
        payload["descriptor"] = dict(descriptor)
    witness = {
        "q_hbl_bytes": rat_pair(q_hbl),
    }
    return ProofCarryingCertificate.create(
        claim_kind="hbl_contraction_floor",
        subject=subject or "hbl_contraction_floor",
        payload=payload,
        witness=witness,
    )


def emit_fft_io_floor_cert(
    *,
    n_size: int,
    batch: int,
    elem_bytes: RationalLike,
    m_mem_bytes: RationalLike,
    bandwidth_bps: RationalLike,
    q_comp_bytes: RationalLike | None = None,
    q_fft_bytes: RationalLike | None = None,
    q_claim_bytes: RationalLike | None = None,
    t_claim_s: RationalLike | None = None,
    log2_n_floor: int | None = None,
    log2_2m_ceil: int | None = None,
    is_real_fft: bool = False,
    subject: str = "",
) -> ProofCarryingCertificate:
    """Emit a zero-`log2` `fft_io_floor` certificate certifying Hong-Kung (1981)
    Theorem 4.1 FFT butterfly traffic via exact power-of-2 integer brackets
    `2^log2_n_floor <= N_eff` and `2*M <= 2^log2_2m_ceil * elem_bytes`.

    Set `is_real_fft=True` for real/Hermitian transforms (`rfft`/`irfft`), which read
    `N * (elem_bytes/2)` and write `(N//2 + 1) * elem_bytes` (or vice versa) and reduce
    to a length-`N//2` complex FFT."""
    if not (_is_strict_int(n_size) and n_size >= 2):
        raise ValueError(f"n_size must be int >= 2, got {n_size!r}")
    if not (_is_strict_int(batch) and batch >= 1):
        raise ValueError(f"batch must be int >= 1, got {batch!r}")
    eb = _to_exact_fraction(elem_bytes)
    m_mem = _to_exact_fraction(m_mem_bytes)
    bw = _to_exact_fraction(bandwidth_bps)

    n_eff = (n_size // 2) if is_real_fft else n_size
    kn = max(0, int(n_eff.bit_length() - 1)) if log2_n_floor is None else int(log2_n_floor)
    if log2_2m_ceil is None:
        km = 1
        if eb > 0 and m_mem > 0:
            while km < _MAX_FFT_LOG2 and Fraction(1 << km) * eb < Fraction(2) * m_mem:
                km += 1
    else:
        km = int(log2_2m_ceil)
    if not (0 <= kn <= _MAX_FFT_LOG2 and 1 <= km <= _MAX_FFT_LOG2):
        raise ValueError(f"FFT log2 brackets must be within [0, {_MAX_FFT_LOG2}], got kn={kn}, km={km}")

    if q_comp_bytes is not None:
        q_comp = _to_exact_fraction(q_comp_bytes)
    elif is_real_fft:
        # rfft / irfft compulsory: batch * (N * (eb/2) + (N//2 + 1) * eb)
        q_comp = Fraction(batch * (n_size + 2 * (n_size // 2 + 1)), 2) * eb
    else:
        q_comp = Fraction(2 * batch * n_size) * eb
    if q_fft_bytes is not None:
        q_fft = _to_exact_fraction(q_fft_bytes)
    elif km >= 1 and kn >= 1 and eb > 0 and m_mem > 0 and n_eff >= 2:
        q_fft = max(
            Fraction(0),
            (Fraction(kn * batch * n_eff) * eb) / Fraction(2 * km) - m_mem,
        )
    else:
        q_fft = Fraction(0)

    q_claim = _to_exact_fraction(q_claim_bytes) if q_claim_bytes is not None else max(q_comp, q_fft)
    t_claim = (
        _to_exact_fraction(t_claim_s)
        if t_claim_s is not None
        else (q_claim / bw if bw > 0 else Fraction(0))
    )
    payload = {
        "n_size": int(n_size),
        "batch": int(batch),
        "elem_bytes": rat_pair(eb),
        "m_mem_bytes": rat_pair(m_mem),
        "q_comp_bytes": rat_pair(q_comp),
        "q_claim_bytes": rat_pair(q_claim),
        "bandwidth_bps": rat_pair(bw),
        "t_claim_s": rat_pair(t_claim),
        "is_real_fft": bool(is_real_fft),
    }
    witness = {
        "log2_n_floor": kn,
        "log2_2m_ceil": km,
        "q_fft_bytes": rat_pair(q_fft),
    }
    return ProofCarryingCertificate.create(
        claim_kind="fft_io_floor",
        subject=subject or "fft_io_floor",
        payload=payload,
        witness=witness,
    )


def certify_analysis_lower_bound(
    claim_kind: str,
    *,
    verify_lean: bool = False,
    lean_exe: str | Path | None = None,
    **kwargs: Any,
) -> tuple[ProofCarryingCertificate, VerificationResult, LeanVerificationResult | None]:
    """Emit and zero-trust verify a `pcc-v1` lower-bound certificate (with optional live Lean 4 check)."""
    if claim_kind == "gemm_hk_floor":
        cert = emit_gemm_hk_floor_cert(**kwargs)
    elif claim_kind == "ktier_aligned_floor":
        cert = emit_ktier_aligned_floor_cert(**kwargs)
    elif claim_kind == "revolve_remat_floor":
        cert = emit_revolve_remat_floor_cert(**kwargs)
    elif claim_kind == "hbl_contraction_floor":
        cert = emit_hbl_contraction_floor_cert(**kwargs)
    elif claim_kind == "fft_io_floor":
        cert = emit_fft_io_floor_cert(**kwargs)
    else:
        raise ValueError(
            f"Unsupported analysis lower-bound claim_kind: {claim_kind!r}; "
            "expected 'gemm_hk_floor', 'ktier_aligned_floor', 'revolve_remat_floor', "
            "'hbl_contraction_floor', or 'fft_io_floor'"
        )
    py_res = verify_certificate(cert)
    lean_res = verify_certificate_lean(cert, lean_exe=lean_exe) if verify_lean else None
    return cert, py_res, lean_res


# ============================================================================
# Zero-Trust Standalone Python Verifier
# ============================================================================


def _coerce_cert_dict(cert: ProofCarryingCertificate | Mapping[str, Any] | str) -> tuple[dict[str, Any] | None, str | None]:
    if isinstance(cert, ProofCarryingCertificate):
        return cert.to_dict(), None
    if isinstance(cert, str):
        try:
            parsed = json.loads(cert, parse_constant=_reject_nonfinite_json)
        except Exception as exc:
            return None, f"json_decode_error: {exc}"
        if not isinstance(parsed, dict):
            return None, "json_root_not_object: expected JSON object"
        return parsed, None
    if isinstance(cert, Mapping):
        return dict(cert), None
    return None, f"unsupported_cert_type: {type(cert).__name__}"


def _verify_bound_ladder(
    payload: Mapping[str, Any],
    witness: Mapping[str, Any],
    passed: list[str],
    failures: list[str],
) -> None:
    uncond = _parse_exact_rat(payload.get("uncond"), "payload.uncond", failures)
    alg = _parse_exact_rat(payload.get("alg"), "payload.alg", failures)
    sched = _parse_exact_rat(payload.get("sched"), "payload.sched", failures)
    measured = _parse_exact_rat(payload.get("measured"), "payload.measured", failures)
    alg_tax = _parse_exact_rat(witness.get("alg_tax"), "witness.alg_tax", failures)
    sched_tax = _parse_exact_rat(witness.get("sched_tax"), "witness.sched_tax", failures)
    headroom = _parse_exact_rat(witness.get("headroom"), "witness.headroom", failures)

    total_gap: Fraction | None = None
    if "total_gap" in witness:
        total_gap = _parse_exact_rat(witness.get("total_gap"), "witness.total_gap", failures)

    if None in (uncond, alg, sched, measured, alg_tax, sched_tax, headroom):
        return
    assert uncond is not None and alg is not None and sched is not None and measured is not None
    assert alg_tax is not None and sched_tax is not None and headroom is not None

    if uncond >= 0:
        passed.append("uncond_nonneg")
    else:
        failures.append(f"uncond_nonneg: expected uncond >= 0, got {uncond}")

    if uncond <= alg:
        passed.append("monotone_uncond_le_alg")
    else:
        failures.append(f"monotone_uncond_le_alg: uncond({uncond}) > alg({alg})")

    if alg <= sched:
        passed.append("monotone_alg_le_sched")
    else:
        failures.append(f"monotone_alg_le_sched: alg({alg}) > sched({sched})")

    if sched <= measured:
        passed.append("sound_sched_le_measured")
    else:
        failures.append(f"sound_sched_le_measured: sched({sched}) > measured({measured})")

    if alg_tax == alg - uncond:
        passed.append("exact_alg_tax")
    else:
        failures.append(f"exact_alg_tax: witness {alg_tax} != alg - uncond ({alg - uncond})")

    if sched_tax == sched - alg:
        passed.append("exact_sched_tax")
    else:
        failures.append(f"exact_sched_tax: witness {sched_tax} != sched - alg ({sched - alg})")

    if headroom == measured - sched:
        passed.append("exact_headroom")
    else:
        failures.append(f"exact_headroom: witness {headroom} != measured - sched ({measured - sched})")

    if alg_tax + sched_tax + headroom == measured - uncond:
        passed.append("exact_three_part_gap_identity")
    else:
        failures.append(
            f"exact_three_part_gap_identity: sum({alg_tax + sched_tax + headroom}) != measured - uncond ({measured - uncond})"
        )

    if total_gap is not None:
        if total_gap == measured - uncond:
            passed.append("exact_total_gap")
        else:
            failures.append(f"exact_total_gap: witness {total_gap} != measured - uncond ({measured - uncond})")


def _verify_farkas_wall(
    payload: Mapping[str, Any],
    witness: Mapping[str, Any],
    passed: list[str],
    failures: list[str],
) -> None:
    t_star = _parse_exact_rat(payload.get("t_star"), "payload.t_star", failures)
    raw_walls = payload.get("walls")
    raw_dual = witness.get("dual_y")

    if not isinstance(raw_walls, list) or len(raw_walls) != 8:
        failures.append(f"payload.walls: expected list of 8 exact rationals, got {raw_walls!r}")
        return
    if not isinstance(raw_dual, list) or len(raw_dual) != 8:
        failures.append(f"witness.dual_y: expected list of 8 exact rationals, got {raw_dual!r}")
        return

    walls: list[Fraction] = []
    for i, item in enumerate(raw_walls):
        val = _parse_exact_rat(item, f"payload.walls[{i}]", failures)
        if val is not None:
            walls.append(val)

    dual_y: list[Fraction] = []
    for i, item in enumerate(raw_dual):
        val = _parse_exact_rat(item, f"witness.dual_y[{i}]", failures)
        if val is not None:
            dual_y.append(val)

    if t_star is None or len(walls) != 8 or len(dual_y) != 8:
        return

    if all(w >= 0 for w in walls):
        passed.append("walls_nonneg")
    else:
        bad = [(i, str(w)) for i, w in enumerate(walls) if w < 0]
        failures.append(f"walls_nonneg: negative wall(s) {bad}")

    if all(y >= 0 for y in dual_y):
        passed.append("dual_y_nonneg")
    else:
        bad = [(i, str(y)) for i, y in enumerate(dual_y) if y < 0]
        failures.append(f"dual_y_nonneg: negative dual weight(s) {bad}")

    y_sum = sum(dual_y, Fraction(0))
    if y_sum == Fraction(1):
        passed.append("dual_simplex_sum_eq_1")
    else:
        failures.append(f"dual_simplex_sum_eq_1: sum(y) = {y_sum} != 1")

    if all(w <= t_star for w in walls):
        passed.append("all_walls_le_t_star")
    else:
        bad = [(i, str(w)) for i, w in enumerate(walls) if w > t_star]
        failures.append(f"all_walls_le_t_star: walls exceeding T*={t_star}: {bad}")

    dual_obj = sum((y * w for y, w in zip(dual_y, walls)), Fraction(0))
    if dual_obj == t_star:
        passed.append("farkas_zero_duality_gap")
    else:
        failures.append(f"farkas_zero_duality_gap: sum(y_i * w_i) = {dual_obj} != T* = {t_star}")

    if all(y * (t_star - w) == Fraction(0) for y, w in zip(dual_y, walls)):
        passed.append("complementary_slackness_exact")
    else:
        failures.append("complementary_slackness_exact: non-zero y_i * (T* - w_i) detected")


def _verify_pareto_separation(
    payload: Mapping[str, Any],
    witness: Mapping[str, Any],
    passed: list[str],
    failures: list[str],
) -> None:
    tier_a = payload.get("tier_a", 0)
    tier_b = payload.get("tier_b", 0)
    if not (_is_strict_int(tier_a) and _is_strict_int(tier_b) and tier_a >= 0 and tier_b >= 0):
        failures.append(f"tiers: expected non-negative integer tier_a/tier_b, got {tier_a!r}, {tier_b!r}")
    elif tier_a == tier_b:
        passed.append("same_bound_tier")
    else:
        failures.append(f"same_bound_tier: cross-tier comparison forbidden (tier_a={tier_a} != tier_b={tier_b})")

    l_a = _parse_exact_rat(payload.get("l_a"), "payload.l_a", failures)
    u_a = _parse_exact_rat(payload.get("u_a"), "payload.u_a", failures)
    l_b = _parse_exact_rat(payload.get("l_b"), "payload.l_b", failures)
    u_b = _parse_exact_rat(payload.get("u_b"), "payload.u_b", failures)

    margin: Fraction | None = None
    if "separation_margin" in witness:
        margin = _parse_exact_rat(witness.get("separation_margin"), "witness.separation_margin", failures)

    if None in (l_a, u_a, l_b, u_b):
        return
    assert l_a is not None and u_a is not None and l_b is not None and u_b is not None

    if l_a >= 0:
        passed.append("l_a_nonneg")
    else:
        failures.append(f"l_a_nonneg: L_A({l_a}) < 0")

    if l_a <= u_a:
        passed.append("interval_a_valid")
    else:
        failures.append(f"interval_a_valid: L_A({l_a}) > U_A({u_a})")

    if u_a < l_b:
        passed.append("strict_interval_separation")
    else:
        failures.append(f"strict_interval_separation: intervals overlap or invert (U_A={u_a} >= L_B={l_b})")

    if l_b <= u_b:
        passed.append("interval_b_valid")
    else:
        failures.append(f"interval_b_valid: L_B({l_b}) > U_B({u_b})")

    if margin is not None:
        if margin == l_b - u_a and margin > 0:
            passed.append("exact_positive_separation_margin")
        else:
            failures.append(
                f"exact_positive_separation_margin: witness margin({margin}) != L_B - U_A ({l_b - u_a}) or <= 0"
            )


def _verify_queuing_stability(
    payload: Mapping[str, Any],
    witness: Mapping[str, Any],
    passed: list[str],
    failures: list[str],
) -> None:
    lam = _parse_exact_rat(payload.get("arrival_rps"), "payload.arrival_rps", failures)
    mu = _parse_exact_rat(payload.get("service_cap_rps"), "payload.service_cap_rps", failures)
    snc_arr = (
        _parse_exact_rat(payload.get("snc_arrival_rate"), "payload.snc_arrival_rate", failures)
        if "snc_arrival_rate" in payload
        else lam
    )
    t_srv = _parse_exact_rat(payload.get("snc_latency_s"), "payload.snc_latency_s", failures)
    sigma = _parse_exact_rat(payload.get("snc_burst"), "payload.snc_burst", failures)
    rate = _parse_exact_rat(payload.get("snc_rate"), "payload.snc_rate", failures)
    d_slo = _parse_exact_rat(payload.get("slo_delay_s"), "payload.slo_delay_s", failures)

    w_rho = (
        _parse_exact_rat(witness.get("utilization_rho"), "witness.utilization_rho", failures)
        if "utilization_rho" in witness
        else None
    )
    w_delay = (
        _parse_exact_rat(witness.get("snc_delay_bound_s"), "witness.snc_delay_bound_s", failures)
        if "snc_delay_bound_s" in witness
        else None
    )
    w_head = (
        _parse_exact_rat(witness.get("slo_headroom_s"), "witness.slo_headroom_s", failures)
        if "slo_headroom_s" in witness
        else None
    )

    if None in (lam, mu, snc_arr, t_srv, sigma, rate, d_slo):
        return
    assert (
        lam is not None
        and mu is not None
        and snc_arr is not None
        and t_srv is not None
        and sigma is not None
        and rate is not None
        and d_slo is not None
    )

    if lam >= 0:
        passed.append("arrival_rate_nonneg")
    else:
        failures.append(f"arrival_rate_nonneg: lambda({lam}) < 0")

    if mu > 0:
        passed.append("service_cap_pos")
    else:
        failures.append(f"service_cap_pos: mu({mu}) <= 0")

    if mu > 0 and lam < mu:
        passed.append("queue_stable_rho_lt_1")
    else:
        failures.append(f"queue_stable_rho_lt_1: unstable lambda({lam}) >= mu({mu})")

    if snc_arr >= 0:
        passed.append("snc_arrival_rate_nonneg")
    else:
        failures.append(f"snc_arrival_rate_nonneg: snc_arrival_rate({snc_arr}) < 0")

    if t_srv >= 0:
        passed.append("snc_latency_nonneg")
    else:
        failures.append(f"snc_latency_nonneg: T_srv({t_srv}) < 0")

    if sigma >= 0:
        passed.append("snc_burst_nonneg")
    else:
        failures.append(f"snc_burst_nonneg: sigma({sigma}) < 0")

    if rate > 0:
        passed.append("snc_rate_pos")
    else:
        failures.append(f"snc_rate_pos: R({rate}) <= 0")

    if snc_arr <= rate:
        passed.append("snc_arrival_le_service_rate")
    else:
        failures.append(f"snc_arrival_le_service_rate: snc_arrival_rate({snc_arr}) > R({rate})")

    if rate > 0:
        delay_bound = t_srv + sigma / rate
        if delay_bound <= d_slo:
            passed.append("snc_delay_le_slo")
        else:
            failures.append(f"snc_delay_le_slo: T_srv + sigma/R ({delay_bound}) > D_slo ({d_slo})")

        if w_delay is not None:
            if w_delay == delay_bound:
                passed.append("exact_snc_delay_witness")
            else:
                failures.append(f"exact_snc_delay_witness: witness {w_delay} != {delay_bound}")
        if w_head is not None:
            if w_head == d_slo - delay_bound:
                passed.append("exact_slo_headroom_witness")
            else:
                failures.append(f"exact_slo_headroom_witness: witness {w_head} != {d_slo - delay_bound}")

    if mu > 0 and w_rho is not None:
        if w_rho == lam / mu:
            passed.append("exact_utilization_witness")
        else:
            failures.append(f"exact_utilization_witness: witness {w_rho} != {lam / mu}")


def _verify_error_budget(
    payload: Mapping[str, Any],
    witness: Mapping[str, Any],
    passed: list[str],
    failures: list[str],
) -> None:
    eps_a = _parse_exact_rat(payload.get("achieved_eps"), "payload.achieved_eps", failures)
    eps_t = _parse_exact_rat(payload.get("tol_eps"), "payload.tol_eps", failures)
    peak = _parse_exact_rat(payload.get("peak_mag"), "payload.peak_mag", failures)
    max_n = _parse_exact_rat(payload.get("max_normal"), "payload.max_normal", failures)

    w_eps_m = (
        _parse_exact_rat(witness.get("eps_margin"), "witness.eps_margin", failures)
        if "eps_margin" in witness
        else None
    )
    w_rng_m = (
        _parse_exact_rat(witness.get("range_margin"), "witness.range_margin", failures)
        if "range_margin" in witness
        else None
    )

    if None in (eps_a, eps_t, peak, max_n):
        return
    assert eps_a is not None and eps_t is not None and peak is not None and max_n is not None

    if eps_a >= 0:
        passed.append("achieved_eps_nonneg")
    else:
        failures.append(f"achieved_eps_nonneg: achieved_eps({eps_a}) < 0")

    if eps_a <= eps_t:
        passed.append("achieved_eps_le_tol")
    else:
        failures.append(f"achieved_eps_le_tol: achieved_eps({eps_a}) > tol_eps({eps_t})")

    if peak >= 0:
        passed.append("peak_mag_nonneg")
    else:
        failures.append(f"peak_mag_nonneg: peak_mag({peak}) < 0")

    if max_n > 0:
        passed.append("max_normal_pos")
    else:
        failures.append(f"max_normal_pos: max_normal({max_n}) <= 0")

    if peak <= max_n:
        passed.append("dynamic_range_contained")
    else:
        failures.append(f"dynamic_range_contained: peak_mag({peak}) > max_normal({max_n})")

    if w_eps_m is not None:
        if w_eps_m == eps_t - eps_a:
            passed.append("exact_eps_margin_witness")
        else:
            failures.append(f"exact_eps_margin_witness: witness {w_eps_m} != {eps_t - eps_a}")

    if w_rng_m is not None:
        if w_rng_m == max_n - peak:
            passed.append("exact_range_margin_witness")
        else:
            failures.append(f"exact_range_margin_witness: witness {w_rng_m} != {max_n - peak}")


def _verify_schedule_gap(
    payload: Mapping[str, Any],
    witness: Mapping[str, Any],
    passed: list[str],
    failures: list[str],
) -> None:
    ub = _parse_exact_rat(payload.get("ub_s"), "payload.ub_s", failures)
    lb = _parse_exact_rat(payload.get("lb_s"), "payload.lb_s", failures)
    cap = _parse_exact_rat(payload.get("max_gap_frac"), "payload.max_gap_frac", failures)

    w_abs = (
        _parse_exact_rat(witness.get("abs_gap_s"), "witness.abs_gap_s", failures)
        if "abs_gap_s" in witness
        else None
    )
    w_rel = (
        _parse_exact_rat(witness.get("rel_gap_frac"), "witness.rel_gap_frac", failures)
        if "rel_gap_frac" in witness
        else None
    )

    if None in (ub, lb, cap):
        return
    assert ub is not None and lb is not None and cap is not None

    if lb > 0:
        passed.append("lb_pos")
    else:
        failures.append(f"lb_pos: lb_s({lb}) <= 0")

    if lb <= ub:
        passed.append("sound_lb_le_ub")
    else:
        failures.append(f"sound_lb_le_ub: lb_s({lb}) > ub_s({ub})")

    if cap >= 0:
        passed.append("max_gap_frac_nonneg")
    else:
        failures.append(f"max_gap_frac_nonneg: max_gap_frac({cap}) < 0")

    if lb > 0:
        rel_gap = (ub - lb) / lb
        if rel_gap <= cap:
            passed.append("rel_gap_le_max_gap_frac")
        else:
            failures.append(f"rel_gap_le_max_gap_frac: (ub-lb)/lb ({rel_gap}) > max_gap_frac ({cap})")

        if w_rel is not None:
            if w_rel == rel_gap:
                passed.append("exact_rel_gap_witness")
            else:
                failures.append(f"exact_rel_gap_witness: witness {w_rel} != {rel_gap}")

    if w_abs is not None:
        if w_abs == ub - lb:
            passed.append("exact_abs_gap_witness")
        else:
            failures.append(f"exact_abs_gap_witness: witness {w_abs} != {ub - lb}")


def _verify_gemm_hk_floor(
    payload: Mapping[str, Any],
    witness: Mapping[str, Any],
    passed: list[str],
    failures: list[str],
) -> None:
    m_mem = _parse_exact_rat(payload.get("m_mem_bytes"), "payload.m_mem_bytes", failures)
    work = _parse_exact_rat(payload.get("work_macs"), "payload.work_macs", failures)
    ba = _parse_exact_rat(payload.get("b_a"), "payload.b_a", failures)
    bb = _parse_exact_rat(payload.get("b_b"), "payload.b_b", failures)
    bc = _parse_exact_rat(payload.get("b_c"), "payload.b_c", failures)
    q_comp = _parse_exact_rat(payload.get("q_comp_bytes"), "payload.q_comp_bytes", failures)
    q_hk = _parse_exact_rat(witness.get("q_hk_bytes"), "witness.q_hk_bytes", failures)
    q_claim = _parse_exact_rat(payload.get("q_claim_bytes"), "payload.q_claim_bytes", failures)
    bw = _parse_exact_rat(payload.get("bandwidth_bps"), "payload.bandwidth_bps", failures)
    t_claim = _parse_exact_rat(payload.get("t_claim_s"), "payload.t_claim_s", failures)
    if None in (m_mem, work, ba, bb, bc, q_comp, q_hk, q_claim, bw, t_claim):
        return
    assert (
        m_mem is not None and work is not None and ba is not None and bb is not None
        and bc is not None and q_comp is not None and q_hk is not None
        and q_claim is not None and bw is not None and t_claim is not None
    )
    if m_mem > 0 and ba > 0 and bb > 0 and bc > 0 and bw > 0:
        passed.append("positive_parameters")
    else:
        failures.append("positive_parameters: m_mem, b_a, b_b, b_c, bandwidth_bps must be > 0")
    if work >= 0 and q_comp >= 0 and q_hk >= 0 and q_claim >= 0 and t_claim >= 0:
        passed.append("nonneg_quantities")
    else:
        failures.append("nonneg_quantities: work, q_comp, q_hk, q_claim, t_claim must be >= 0")
    lhs = m_mem * q_hk * q_hk
    rhs = Fraction(4) * ba * bb * bc * work * work
    if lhs <= rhs:
        passed.append("loomis_whitney_square_law")
    else:
        failures.append(f"loomis_whitney_square_law: M*q_hk^2 ({lhs}) > 4*bA*bB*bC*W^2 ({rhs})")
    if q_claim <= q_comp or q_claim <= q_hk:
        passed.append("traffic_floor_valid")
    else:
        failures.append(f"traffic_floor_valid: q_claim ({q_claim}) > max(q_comp, q_hk)")
    if t_claim * bw <= q_claim:
        passed.append("time_floor_valid")
    else:
        failures.append(f"time_floor_valid: t_claim * bw ({t_claim * bw}) > q_claim ({q_claim})")
    precond = payload.get("preconditions")
    if precond is not None:
        if not isinstance(precond, Mapping):
            failures.append("preconditions: expected mapping")
        else:
            if precond.get("output_materialized") is False:
                failures.append("preconditions: cold square law requires output_materialized=True")
            if precond.get("aliased_ab") is True:
                failures.append("preconditions: cold square law requires aliased_ab=False")
            if precond.get("cold_start") is False:
                failures.append("preconditions: cold square law requires cold_start=True")
            b_val = precond.get("batch")
            a_sh = precond.get("a_shared_batch") is True
            b_sh = precond.get("b_shared_batch") is True
            if a_sh and b_sh and _is_strict_int(b_val) and b_val > 1:
                # Double-broadcast across batch violates Loomis-Whitney injectivity unless work <= m*n*k
                m_v, n_v, k_v = precond.get("m"), precond.get("n"), precond.get("k")
                if all(_is_strict_int(v) and v >= 0 for v in (m_v, n_v, k_v)):
                    assert isinstance(m_v, int) and isinstance(n_v, int) and isinstance(k_v, int)
                    if work > Fraction(m_v * n_v * k_v):
                        failures.append(
                            "preconditions: double-broadcast GEMM cannot count batch > 1 in HK work_macs"
                        )
                else:
                    failures.append(
                        "preconditions: double-broadcast GEMM with batch > 1 violates Loomis-Whitney injectivity"
                    )
            elif all(
                _is_strict_int(precond.get(k_dim)) and precond.get(k_dim) >= 0
                for k_dim in ("m", "n", "k")
            ):
                eff_b = int(b_val) if _is_strict_int(b_val) and b_val >= 0 else 1
                max_w = Fraction(eff_b * int(precond["m"]) * int(precond["n"]) * int(precond["k"]))
                if work > max_w:
                    failures.append(f"preconditions: work_macs ({work}) > batch*m*n*k ({max_w})")
                else:
                    passed.append("preconditions_bound_ok")


def _verify_hbl_contraction_floor(
    payload: Mapping[str, Any],
    witness: Mapping[str, Any],
    passed: list[str],
    failures: list[str],
) -> None:
    m_mem = _parse_exact_rat(payload.get("m_mem_bytes"), "payload.m_mem_bytes", failures)
    work = _parse_exact_rat(payload.get("work"), "payload.work", failures)
    c_num = _parse_exact_rat(payload.get("coeff_num"), "payload.coeff_num", failures)
    c_den = _parse_exact_rat(payload.get("coeff_den"), "payload.coeff_den", failures)
    q_comp = _parse_exact_rat(payload.get("q_comp_bytes"), "payload.q_comp_bytes", failures)
    q_hbl = _parse_exact_rat(witness.get("q_hbl_bytes"), "witness.q_hbl_bytes", failures)
    q_claim = _parse_exact_rat(payload.get("q_claim_bytes"), "payload.q_claim_bytes", failures)
    bw = _parse_exact_rat(payload.get("bandwidth_bps"), "payload.bandwidth_bps", failures)
    t_claim = _parse_exact_rat(payload.get("t_claim_s"), "payload.t_claim_s", failures)
    exp_q = payload.get("exp_q")
    exp_m = payload.get("exp_m")
    exp_w = payload.get("exp_w")
    parse_err = False
    for fname, val in (("payload.exp_q", exp_q), ("payload.exp_m", exp_m), ("payload.exp_w", exp_w)):
        if not _is_strict_int(val) or val < 1 or val > _MAX_HBL_EXP:
            failures.append(f"{fname}: expected strict int in [1, {_MAX_HBL_EXP}], got {val!r}")
            parse_err = True
    if parse_err or None in (m_mem, work, c_num, c_den, q_comp, q_hbl, q_claim, bw, t_claim):
        return
    assert (
        m_mem is not None and work is not None and c_num is not None and c_den is not None
        and q_comp is not None and q_hbl is not None and q_claim is not None
        and bw is not None and t_claim is not None
        and isinstance(exp_q, int) and isinstance(exp_m, int) and isinstance(exp_w, int)
    )
    for fname, qv in (
        ("m_mem_bytes", m_mem), ("work", work), ("coeff_num", c_num),
        ("coeff_den", c_den), ("q_hbl_bytes", q_hbl),
    ):
        if not _rat_within_bit_budget(qv):
            failures.append(f"resource_budget: {fname} exceeds {_MAX_VERIFIER_RAT_BITS}-bit verifier cap")
            return
    if m_mem > 0 and c_num > 0 and c_den > 0 and bw > 0:
        passed.append("positive_parameters")
    else:
        failures.append("positive_parameters: m_mem, coeff_num, coeff_den, bandwidth_bps must be > 0")
    if work >= 0 and q_comp >= 0 and q_hbl >= 0 and q_claim >= 0 and t_claim >= 0:
        passed.append("nonneg_quantities")
    else:
        failures.append("nonneg_quantities: work, q_comp, q_hbl, q_claim, t_claim must be >= 0")
    # If marked PHYSICAL_UNCOND, verify physical descriptor binding (e.g. ConvNd active taps).
    tier = payload.get("assumption_tier")
    ckind = payload.get("contraction_kind")
    desc = payload.get("descriptor")
    if tier == "PHYSICAL_UNCOND":
        if not isinstance(desc, Mapping) or ckind not in ("conv_nd", "gemm"):
            failures.append("descriptor_binding: PHYSICAL_UNCOND requires a valid conv_nd or gemm descriptor")
        elif ckind == "conv_nd":
            req_ints = ("batch", "c_in", "c_out", "spatial_in", "spatial_out", "kernel_vol", "groups")
            if not all(_is_strict_int(desc.get(k)) and desc[k] >= 1 for k in req_ints):
                failures.append("descriptor_binding: conv_nd descriptor missing positive integer dims")
            else:
                b_d = int(desc["batch"])
                ci = int(desc["c_in"])
                co = int(desc["c_out"])
                si = int(desc["spatial_in"])
                so = int(desc["spatial_out"])
                kv = int(desc["kernel_vol"])
                gr = int(desc["groups"])
                max_pairs = min(so * kv, si * so)
                act_p = desc.get("active_spatial_pairs", max_pairs)
                if not (_is_strict_int(act_p) and 0 <= act_p <= max_pairs):
                    failures.append(f"descriptor_binding: active_spatial_pairs ({act_p}) > max ({max_pairs})")
                else:
                    max_macs = Fraction(b_d * ci * co * act_p, gr)
                    if work > max_macs:
                        failures.append(f"descriptor_binding: work ({work}) exceeds physical conv MACs ({max_macs})")
                    else:
                        passed.append("descriptor_binding_ok")
    lhs = c_den * (m_mem ** exp_m) * (q_hbl ** exp_q)
    rhs = c_num * (work ** exp_w)
    if lhs <= rhs:
        passed.append("hbl_integer_power_law")
    else:
        failures.append(f"hbl_integer_power_law: coeff_den*M^{exp_m}*q_hbl^{exp_q} ({lhs}) > coeff_num*W^{exp_w} ({rhs})")
    if q_claim <= q_comp or q_claim <= q_hbl:
        passed.append("traffic_floor_valid")
    else:
        failures.append(f"traffic_floor_valid: q_claim ({q_claim}) > max(q_comp, q_hbl)")
    if t_claim * bw <= q_claim:
        passed.append("time_floor_valid")
    else:
        failures.append(f"time_floor_valid: t_claim * bw ({t_claim * bw}) > q_claim ({q_claim})")


def _verify_fft_io_floor(
    payload: Mapping[str, Any],
    witness: Mapping[str, Any],
    passed: list[str],
    failures: list[str],
) -> None:
    n_size = payload.get("n_size")
    batch = payload.get("batch")
    is_real_raw = payload.get("is_real_fft", False)
    kn = witness.get("log2_n_floor")
    km = witness.get("log2_2m_ceil")
    eb = _parse_exact_rat(payload.get("elem_bytes"), "payload.elem_bytes", failures)
    m_mem = _parse_exact_rat(payload.get("m_mem_bytes"), "payload.m_mem_bytes", failures)
    q_comp = _parse_exact_rat(payload.get("q_comp_bytes"), "payload.q_comp_bytes", failures)
    q_fft = _parse_exact_rat(witness.get("q_fft_bytes"), "witness.q_fft_bytes", failures)
    q_claim = _parse_exact_rat(payload.get("q_claim_bytes"), "payload.q_claim_bytes", failures)
    bw = _parse_exact_rat(payload.get("bandwidth_bps"), "payload.bandwidth_bps", failures)
    t_claim = _parse_exact_rat(payload.get("t_claim_s"), "payload.t_claim_s", failures)
    parse_err = False
    if not isinstance(is_real_raw, bool):
        failures.append(f"payload.is_real_fft: expected bool, got {is_real_raw!r}")
        parse_err = True
    for fname, val in (
        ("payload.n_size", n_size),
        ("payload.batch", batch),
        ("witness.log2_n_floor", kn),
        ("witness.log2_2m_ceil", km),
    ):
        if not _is_strict_int(val) or val < 0:
            failures.append(f"{fname}: expected non-negative strict int, got {val!r}")
            parse_err = True
    if parse_err or None in (eb, m_mem, q_comp, q_fft, q_claim, bw, t_claim):
        return
    assert (
        eb is not None and m_mem is not None and q_comp is not None and q_fft is not None
        and q_claim is not None and bw is not None and t_claim is not None
        and isinstance(n_size, int) and isinstance(batch, int)
        and isinstance(kn, int) and isinstance(km, int) and isinstance(is_real_raw, bool)
    )
    # Guard shift exponents and integer sizes BEFORE `1 << k` to prevent unbounded big-int DoS.
    if kn > _MAX_FFT_LOG2 or km > _MAX_FFT_LOG2:
        failures.append(f"resource_budget: FFT log2 brackets ({kn}, {km}) exceed {_MAX_FFT_LOG2}")
        return
    if n_size.bit_length() > _MAX_FFT_LOG2 or batch.bit_length() > _MAX_FFT_LOG2:
        failures.append(f"resource_budget: FFT n_size/batch exceeds {_MAX_FFT_LOG2}-bit verifier cap")
        return
    for fname, qv in (("elem_bytes", eb), ("m_mem_bytes", m_mem), ("q_comp_bytes", q_comp), ("q_fft_bytes", q_fft)):
        if not _rat_within_bit_budget(qv):
            failures.append(f"resource_budget: {fname} exceeds {_MAX_VERIFIER_RAT_BITS}-bit verifier cap")
            return
    if n_size >= 2 and batch >= 1 and km >= 1 and eb > 0 and m_mem > 0 and bw > 0:
        passed.append("valid_domain")
    else:
        failures.append("valid_domain: require n_size>=2, batch>=1, log2_2m_ceil>=1, elem_bytes/m_mem/bw>0")
    if q_comp >= 0 and q_fft >= 0 and q_claim >= 0 and t_claim >= 0:
        passed.append("nonneg_quantities")
    else:
        failures.append("nonneg_quantities: q_comp, q_fft, q_claim, t_claim must be >= 0")
    comp_scale = (batch * (n_size + 2 * (n_size // 2 + 1))) if is_real_raw else (4 * batch * n_size)
    if Fraction(2) * q_comp <= Fraction(comp_scale) * eb:
        passed.append("fft_compulsory_cap_valid")
    else:
        failures.append(
            f"fft_compulsory_cap_valid: q_comp ({q_comp}) exceeds transform compulsory bound "
            f"({Fraction(comp_scale, 2) * eb})"
        )
    n_eff = (n_size // 2) if is_real_raw else n_size
    if (1 << kn) <= n_eff:
        passed.append("log2_n_floor_bracket")
    else:
        failures.append(f"log2_n_floor_bracket: 2^{kn} > n_eff={n_eff}")
    if Fraction(2) * m_mem <= Fraction(1 << km) * eb:
        passed.append("log2_2m_ceil_bracket")
    else:
        failures.append(f"log2_2m_ceil_bracket: 2*m_mem ({2 * m_mem}) > 2^{km}*elem_bytes")
    if q_fft == 0 or (kn >= 1 and Fraction(2 * km) * (q_fft + m_mem) <= Fraction(kn * batch * n_eff) * eb):
        passed.append("fft_butterfly_pebble_bound")
    else:
        failures.append(
            f"fft_butterfly_pebble_bound: 2*{km}*(q_fft+M) > {kn}*{batch}*{n_eff}*elem_bytes"
        )
    if q_claim <= q_comp or q_claim <= q_fft:
        passed.append("traffic_floor_valid")
    else:
        failures.append(f"traffic_floor_valid: q_claim ({q_claim}) > max(q_comp, q_fft)")
    if t_claim * bw <= q_claim:
        passed.append("time_floor_valid")
    else:
        failures.append(f"time_floor_valid: t_claim * bw ({t_claim * bw}) > q_claim ({q_claim})")


def _verify_ktier_aligned_floor(
    payload: Mapping[str, Any],
    witness: Mapping[str, Any],
    passed: list[str],
    failures: list[str],
) -> None:
    q_raw = _parse_exact_rat(payload.get("q_raw_bytes"), "payload.q_raw_bytes", failures)
    line = _parse_exact_rat(payload.get("line_bytes"), "payload.line_bytes", failures)
    q_aligned = _parse_exact_rat(payload.get("q_aligned_bytes"), "payload.q_aligned_bytes", failures)
    bw = _parse_exact_rat(payload.get("bandwidth_bps"), "payload.bandwidth_bps", failures)
    t_claim = _parse_exact_rat(payload.get("t_claim_s"), "payload.t_claim_s", failures)
    k_lines = witness.get("k_lines")
    if not _is_strict_int(k_lines) or k_lines < 0:
        failures.append(f"witness.k_lines: expected non-negative strict int, got {k_lines!r}")
        return
    if None in (q_raw, line, q_aligned, bw, t_claim):
        return
    assert (
        q_raw is not None and line is not None and q_aligned is not None
        and bw is not None and t_claim is not None
    )
    if q_raw >= 0 and line > 0 and bw > 0 and t_claim >= 0:
        passed.append("valid_domain")
    else:
        failures.append("valid_domain: require q_raw >= 0, line > 0, bw > 0, t_claim >= 0")
    ceil_ok = (q_raw == 0 and k_lines == 0) or (
        q_raw > 0
        and k_lines > 0
        and Fraction(k_lines - 1) * line < q_raw <= Fraction(k_lines) * line
    )
    if ceil_ok:
        passed.append("exact_line_ceiling")
    else:
        failures.append(f"exact_line_ceiling: k_lines={k_lines} is not ceil({q_raw}/{line})")
    if q_aligned == Fraction(k_lines) * line:
        passed.append("exact_aligned_bytes")
    else:
        failures.append(f"exact_aligned_bytes: {q_aligned} != {k_lines} * {line}")
    if t_claim * bw <= q_aligned:
        passed.append("time_floor_valid")
    else:
        failures.append(f"time_floor_valid: t_claim * bw ({t_claim * bw}) > q_aligned ({q_aligned})")


def _verify_revolve_remat_floor(
    payload: Mapping[str, Any],
    witness: Mapping[str, Any],
    passed: list[str],
    failures: list[str],
) -> None:
    layers = payload.get("layers")
    slots = payload.get("slots")
    r_claim = payload.get("r_claim")
    rep_count = witness.get("rep_count")
    t_fwd = _parse_exact_rat(payload.get("t_fwd_unit_s"), "payload.t_fwd_unit_s", failures)
    t_claim = _parse_exact_rat(payload.get("t_claim_s"), "payload.t_claim_s", failures)
    local_parse_err = False
    for fname, val in (
        ("payload.layers", layers),
        ("payload.slots", slots),
        ("payload.r_claim", r_claim),
        ("witness.rep_count", rep_count),
    ):
        if not _is_strict_int(val) or val < 0:
            failures.append(f"{fname}: expected non-negative strict int, got {val!r}")
            local_parse_err = True
    if local_parse_err or t_fwd is None or t_claim is None:
        return
    assert (
        isinstance(layers, int) and isinstance(slots, int)
        and isinstance(r_claim, int) and isinstance(rep_count, int)
    )
    if layers >= 1 and t_fwd > 0 and t_claim >= 0:
        passed.append("valid_domain")
    else:
        failures.append("valid_domain: require layers >= 1, t_fwd > 0, t_claim >= 0")
    shell_ok = (rep_count == 0 and layers <= 1) or (
        rep_count >= 1
        and math.comb(slots + rep_count - 1, slots) < layers <= math.comb(slots + rep_count, slots)
    )
    if shell_ok:
        passed.append("binomial_shell_optimal")
    else:
        failures.append(
            f"binomial_shell_optimal: rep_count={rep_count} does not bracket layers={layers} for slots={slots}"
        )
    r_exact = max(0, rep_count * layers - math.comb(slots + rep_count, slots + 1))
    if r_claim <= r_exact:
        passed.append("griewank_walther_bound")
    else:
        failures.append(f"griewank_walther_bound: r_claim ({r_claim}) > R* ({r_exact})")
    if t_claim <= Fraction(r_claim) * t_fwd:
        passed.append("time_floor_valid")
    else:
        failures.append(f"time_floor_valid: t_claim ({t_claim}) > {r_claim} * {t_fwd}")


def verify_certificate(
    cert_dict: ProofCarryingCertificate | Mapping[str, Any] | str,
) -> VerificationResult:
    """Zero-trust standalone exact-rational verifier for any `pcc-v1` certificate.

    Independently verifies schema, canonical SHA-256 commitment, denominator
    positivity (`den > 0`), and every mathematical axiom in exact `Fraction` arithmetic.
    """
    raw, err = _coerce_cert_dict(cert_dict)
    if err is not None or raw is None:
        return VerificationResult(
            verified=False,
            claim_kind="",
            checks_passed=(),
            failures=(err or "invalid_certificate",),
            digest_ok=False,
        )

    passed: list[str] = []
    failures: list[str] = []

    schema_version = raw.get("schema_version")
    claim_kind = raw.get("claim_kind")
    subject = raw.get("subject")
    payload = raw.get("payload")
    witness = raw.get("witness")
    claimed_digest = raw.get("sha256_digest")

    kind_str = claim_kind if isinstance(claim_kind, str) else ""

    if schema_version == SCHEMA_VERSION:
        passed.append("schema_version_ok")
    else:
        failures.append(f"schema_version_mismatch: expected {SCHEMA_VERSION!r}, got {schema_version!r}")

    if not isinstance(claim_kind, str) or claim_kind not in SUPPORTED_CLAIM_KINDS:
        failures.append(f"unsupported_claim_kind: {claim_kind!r}")
    if not isinstance(subject, str):
        failures.append(f"invalid_subject: expected str, got {type(subject).__name__}")
    if not isinstance(payload, Mapping):
        failures.append(f"invalid_payload: expected mapping, got {type(payload).__name__}")
    if not isinstance(witness, Mapping):
        failures.append(f"invalid_witness: expected mapping, got {type(witness).__name__}")
    if not isinstance(claimed_digest, str) or len(claimed_digest) != 64:
        failures.append("invalid_digest_format: expected 64-char hex sha256_digest")

    digest_ok = False
    if (
        isinstance(schema_version, str)
        and isinstance(claim_kind, str)
        and isinstance(subject, str)
        and isinstance(payload, Mapping)
        and isinstance(witness, Mapping)
        and isinstance(claimed_digest, str)
    ):
        try:
            expected_digest = compute_certificate_digest(
                schema_version=schema_version,
                claim_kind=claim_kind,
                subject=subject,
                payload=payload,
                witness=witness,
            )
            digest_ok = hmac.compare_digest(expected_digest, claimed_digest)
        except Exception as exc:
            failures.append(f"canonical_serialization_error: {exc}")
            digest_ok = False

    if digest_ok:
        passed.append("sha256_digest_ok")
    else:
        failures.append("digest_mismatch: sha256_digest does not match canonical certificate body")

    if isinstance(payload, Mapping) and isinstance(witness, Mapping) and isinstance(claim_kind, str):
        math_passed: list[str] = []
        math_failures: list[str] = []
        if claim_kind == "bound_ladder":
            _verify_bound_ladder(payload, witness, math_passed, math_failures)
        elif claim_kind == "farkas_wall":
            _verify_farkas_wall(payload, witness, math_passed, math_failures)
        elif claim_kind == "pareto_separation":
            _verify_pareto_separation(payload, witness, math_passed, math_failures)
        elif claim_kind == "queuing_stability":
            _verify_queuing_stability(payload, witness, math_passed, math_failures)
        elif claim_kind == "error_budget":
            _verify_error_budget(payload, witness, math_passed, math_failures)
        elif claim_kind == "schedule_gap":
            _verify_schedule_gap(payload, witness, math_passed, math_failures)
        elif claim_kind == "gemm_hk_floor":
            _verify_gemm_hk_floor(payload, witness, math_passed, math_failures)
        elif claim_kind == "ktier_aligned_floor":
            _verify_ktier_aligned_floor(payload, witness, math_passed, math_failures)
        elif claim_kind == "revolve_remat_floor":
            _verify_revolve_remat_floor(payload, witness, math_passed, math_failures)
        elif claim_kind == "hbl_contraction_floor":
            _verify_hbl_contraction_floor(payload, witness, math_passed, math_failures)
        elif claim_kind == "fft_io_floor":
            _verify_fft_io_floor(payload, witness, math_passed, math_failures)
        passed.extend(math_passed)
        failures.extend(math_failures)

    verified = digest_ok and len(failures) == 0 and len(passed) > 0
    return VerificationResult(
        verified=verified,
        claim_kind=kind_str,
        checks_passed=tuple(passed),
        failures=tuple(failures),
        digest_ok=digest_ok,
    )


# ============================================================================
# Canonical Lean 4 Witness Serialization & Live Cross-Verification
# ============================================================================


def to_lean_witness_text(
    cert: ProofCarryingCertificate | Mapping[str, Any] | str,
) -> str:
    """Serialize any supported `ProofCarryingCertificate` into the exact canonical
    line-based witness text consumed by `proofs/ProofCarryingChecker.lean`."""
    raw, err = _coerce_cert_dict(cert)
    if err is not None or raw is None:
        raise ValueError(err or "invalid certificate")

    kind = raw.get("claim_kind")
    payload = raw.get("payload")
    witness = raw.get("witness")
    if not isinstance(kind, str) or kind not in SUPPORTED_CLAIM_KINDS:
        raise ValueError(f"Unsupported claim_kind for Lean witness export: {kind!r}")
    if not isinstance(payload, Mapping) or not isinstance(witness, Mapping):
        raise ValueError("Certificate payload and witness must be mappings")

    lines: list[str] = [
        f"# schema={json.dumps(str(raw.get('schema_version', SCHEMA_VERSION)), ensure_ascii=True)}",
        f"# subject={json.dumps(str(raw.get('subject', '')), ensure_ascii=True)}",
        f"# sha256={json.dumps(str(raw.get('sha256_digest', '')), ensure_ascii=True)}",
        f"KIND {kind}",
    ]

    if kind == "bound_ladder":
        for key, src_map, field in (
            ("UNCOND", payload, "uncond"),
            ("ALG", payload, "alg"),
            ("SCHED", payload, "sched"),
            ("MEASURED", payload, "measured"),
            ("ALG_TAX", witness, "alg_tax"),
            ("SCHED_TAX", witness, "sched_tax"),
            ("HEADROOM", witness, "headroom"),
        ):
            n, d = _raw_pair_tokens(src_map.get(field), field)
            lines.append(f"{key} {n} {d}")
        if "total_gap" in witness:
            n, d = _raw_pair_tokens(witness.get("total_gap"), "total_gap")
            lines.append(f"TOTAL_GAP {n} {d}")
    elif kind == "farkas_wall":
        tn, td = _raw_pair_tokens(payload.get("t_star"), "t_star")
        lines.append(f"T_STAR {tn} {td}")
        raw_walls = payload.get("walls")
        raw_dual = witness.get("dual_y")
        if not isinstance(raw_walls, list) or len(raw_walls) != 8:
            raise ValueError("farkas_wall payload.walls must be a list of 8 rational pairs")
        if not isinstance(raw_dual, list) or len(raw_dual) != 8:
            raise ValueError("farkas_wall witness.dual_y must be a list of 8 rational pairs")
        for i, item in enumerate(raw_walls):
            n, d = _raw_pair_tokens(item, f"walls[{i}]")
            lines.append(f"W {i} {n} {d}")
        for i, item in enumerate(raw_dual):
            n, d = _raw_pair_tokens(item, f"dual_y[{i}]")
            lines.append(f"Y {i} {n} {d}")
    elif kind == "pareto_separation":
        tier_a = payload.get("tier_a", 0)
        tier_b = payload.get("tier_b", 0)
        if not (_is_strict_int(tier_a) and _is_strict_int(tier_b)):
            raise ValueError("pareto_separation tier_a/tier_b must be ints")
        lines.append(f"TIER_A {tier_a}")
        lines.append(f"TIER_B {tier_b}")
        for key, field in (("L_A", "l_a"), ("U_A", "u_a"), ("L_B", "l_b"), ("U_B", "u_b")):
            n, d = _raw_pair_tokens(payload.get(field), field)
            lines.append(f"{key} {n} {d}")
        if "separation_margin" in witness:
            n, d = _raw_pair_tokens(witness.get("separation_margin"), "separation_margin")
            lines.append(f"SEP_MARGIN {n} {d}")
    elif kind == "queuing_stability":
        snc_arr_raw = payload.get("snc_arrival_rate") if "snc_arrival_rate" in payload else payload.get("arrival_rps")
        for key, raw_val, field in (
            ("LAMBDA", payload.get("arrival_rps"), "arrival_rps"),
            ("MU", payload.get("service_cap_rps"), "service_cap_rps"),
            ("SNC_ARRIVAL_RATE", snc_arr_raw, "snc_arrival_rate"),
            ("T_SRV", payload.get("snc_latency_s"), "snc_latency_s"),
            ("SIGMA", payload.get("snc_burst"), "snc_burst"),
            ("RATE", payload.get("snc_rate"), "snc_rate"),
            ("D_SLO", payload.get("slo_delay_s"), "slo_delay_s"),
        ):
            n, d = _raw_pair_tokens(raw_val, field)
            lines.append(f"{key} {n} {d}")
        for key, field in (
            ("UTIL_RHO", "utilization_rho"),
            ("SNC_DELAY_BOUND", "snc_delay_bound_s"),
            ("SLO_HEADROOM", "slo_headroom_s"),
        ):
            if field in witness:
                n, d = _raw_pair_tokens(witness.get(field), field)
                lines.append(f"{key} {n} {d}")
    elif kind == "error_budget":
        for key, field in (
            ("ACHIEVED_EPS", "achieved_eps"),
            ("TOL_EPS", "tol_eps"),
            ("PEAK_MAG", "peak_mag"),
            ("MAX_NORMAL", "max_normal"),
        ):
            n, d = _raw_pair_tokens(payload.get(field), field)
            lines.append(f"{key} {n} {d}")
        for key, field in (("EPS_MARGIN", "eps_margin"), ("RANGE_MARGIN", "range_margin")):
            if field in witness:
                n, d = _raw_pair_tokens(witness.get(field), field)
                lines.append(f"{key} {n} {d}")
    elif kind == "schedule_gap":
        for key, field in (("UB", "ub_s"), ("LB", "lb_s"), ("MAX_GAP_FRAC", "max_gap_frac")):
            n, d = _raw_pair_tokens(payload.get(field), field)
            lines.append(f"{key} {n} {d}")
        for key, field in (("ABS_GAP", "abs_gap_s"), ("REL_GAP_FRAC", "rel_gap_frac")):
            if field in witness:
                n, d = _raw_pair_tokens(witness.get(field), field)
                lines.append(f"{key} {n} {d}")
    elif kind == "gemm_hk_floor":
        for key, src_map, field in (
            ("M_MEM", payload, "m_mem_bytes"),
            ("WORK", payload, "work_macs"),
            ("B_A", payload, "b_a"),
            ("B_B", payload, "b_b"),
            ("B_C", payload, "b_c"),
            ("Q_COMP", payload, "q_comp_bytes"),
            ("Q_HK", witness, "q_hk_bytes"),
            ("Q_CLAIM", payload, "q_claim_bytes"),
            ("BW", payload, "bandwidth_bps"),
            ("T_CLAIM", payload, "t_claim_s"),
        ):
            n, d = _raw_pair_tokens(src_map.get(field), field)
            lines.append(f"{key} {n} {d}")
        precond = payload.get("preconditions")
        if isinstance(precond, Mapping):
            for key, field in (("DIM_M", "m"), ("DIM_N", "n"), ("DIM_K", "k"), ("BATCH", "batch")):
                if field in precond:
                    val = precond[field]
                    if not _is_strict_int(val) or val < 0:
                        raise ValueError(f"gemm_hk_floor preconditions.{field} must be non-negative int, got {val!r}")
                    lines.append(f"{key} {val}")
            for key, field in (
                ("A_SHARED_BATCH", "a_shared_batch"),
                ("B_SHARED_BATCH", "b_shared_batch"),
                ("OUTPUT_MATERIALIZED", "output_materialized"),
                ("ALIASED_AB", "aliased_ab"),
                ("COLD_START", "cold_start"),
            ):
                if field in precond:
                    bval = precond[field]
                    if not isinstance(bval, bool):
                        raise ValueError(f"gemm_hk_floor preconditions.{field} must be bool, got {bval!r}")
                    lines.append(f"{key} {1 if bval else 0}")
    elif kind == "ktier_aligned_floor":
        for key, field in (
            ("Q_RAW", "q_raw_bytes"),
            ("LINE_BYTES", "line_bytes"),
            ("Q_ALIGNED", "q_aligned_bytes"),
            ("BW", "bandwidth_bps"),
            ("T_CLAIM", "t_claim_s"),
        ):
            n, d = _raw_pair_tokens(payload.get(field), field)
            lines.append(f"{key} {n} {d}")
        k_lines = witness.get("k_lines")
        if not _is_strict_int(k_lines) or k_lines < 0:
            raise ValueError(f"ktier_aligned_floor witness.k_lines must be non-negative int, got {k_lines!r}")
        lines.append(f"K_LINES {k_lines}")
    elif kind == "revolve_remat_floor":
        for key, src_map, field in (
            ("LAYERS", payload, "layers"),
            ("SLOTS", payload, "slots"),
            ("REP_COUNT", witness, "rep_count"),
            ("R_CLAIM", payload, "r_claim"),
        ):
            val = src_map.get(field)
            if not _is_strict_int(val) or val < 0:
                raise ValueError(f"revolve_remat_floor {field} must be non-negative int, got {val!r}")
            lines.append(f"{key} {val}")
        for key, field in (("T_FWD_UNIT", "t_fwd_unit_s"), ("T_CLAIM", "t_claim_s")):
            n, d = _raw_pair_tokens(payload.get(field), field)
            lines.append(f"{key} {n} {d}")
    elif kind == "hbl_contraction_floor":
        for key, src_map, field in (
            ("M_MEM", payload, "m_mem_bytes"),
            ("WORK", payload, "work"),
            ("COEFF_NUM", payload, "coeff_num"),
            ("COEFF_DEN", payload, "coeff_den"),
            ("Q_COMP", payload, "q_comp_bytes"),
            ("Q_HBL", witness, "q_hbl_bytes"),
            ("Q_CLAIM", payload, "q_claim_bytes"),
            ("BW", payload, "bandwidth_bps"),
            ("T_CLAIM", payload, "t_claim_s"),
        ):
            n, d = _raw_pair_tokens(src_map.get(field), field)
            lines.append(f"{key} {n} {d}")
        for key, field in (("EXP_Q", "exp_q"), ("EXP_M", "exp_m"), ("EXP_W", "exp_w")):
            val = payload.get(field)
            if not _is_strict_int(val) or val < 0:
                raise ValueError(f"hbl_contraction_floor {field} must be non-negative int, got {val!r}")
            lines.append(f"{key} {val}")
    elif kind == "fft_io_floor":
        for key, src_map, field in (
            ("N_SIZE", payload, "n_size"),
            ("BATCH", payload, "batch"),
            ("LOG2_N_FLOOR", witness, "log2_n_floor"),
            ("LOG2_2M_CEIL", witness, "log2_2m_ceil"),
        ):
            val = src_map.get(field)
            if not _is_strict_int(val) or val < 0:
                raise ValueError(f"fft_io_floor {field} must be non-negative int, got {val!r}")
            lines.append(f"{key} {val}")
        for key, src_map, field in (
            ("ELEM_BYTES", payload, "elem_bytes"),
            ("M_MEM", payload, "m_mem_bytes"),
            ("Q_COMP", payload, "q_comp_bytes"),
            ("Q_FFT", witness, "q_fft_bytes"),
            ("Q_CLAIM", payload, "q_claim_bytes"),
            ("BW", payload, "bandwidth_bps"),
            ("T_CLAIM", payload, "t_claim_s"),
        ):
            n, d = _raw_pair_tokens(src_map.get(field), field)
            lines.append(f"{key} {n} {d}")
        if "is_real_fft" in payload:
            is_real_flag = payload["is_real_fft"]
            if not isinstance(is_real_flag, bool):
                raise ValueError(f"fft_io_floor is_real_fft must be bool, got {is_real_flag!r}")
            lines.append(f"IS_REAL_FFT {1 if is_real_flag else 0}")

    return "\n".join(lines) + "\n"


def _is_runnable_lean(path: Path) -> bool:
    """Confirm candidate Lean executable has a configured toolchain (`lean --version` exits 0)."""
    if not path.is_file():
        return False
    try:
        proc = subprocess.run(
            [str(path), "--version"],
            capture_output=True,
            encoding="utf-8",
            errors="replace",
            timeout=30,
            check=False,
        )
    except (OSError, subprocess.TimeoutExpired):
        return False
    return proc.returncode == 0 and "Lean" in (proc.stdout or "")


def find_lean_executable(
    lean_exe: str | Path | None = None,
    *,
    verify_runnable: bool = True,
) -> str | None:
    """Locate a working Lean 4 executable via explicit arg, `PROOFLINE_LEAN_BIN`, `PATH`, or `~/.elan/bin`."""
    candidates: list[str | Path | None] = [
        lean_exe,
        os.environ.get("PROOFLINE_LEAN_BIN"),
        shutil.which("lean"),
        Path.home() / ".elan" / "bin" / "lean.exe",
        Path.home() / ".elan" / "bin" / "lean",
    ]
    seen: set[str] = set()
    for cand in candidates:
        if not cand:
            continue
        p = Path(cand)
        key = str(p)
        if key in seen:
            continue
        seen.add(key)
        if verify_runnable:
            if _is_runnable_lean(p):
                return key
        elif p.is_file():
            return key
    return None


def default_lean_checker_path() -> Path:
    """Return the repository path to `proofs/ProofCarryingChecker.lean`."""
    return Path(__file__).resolve().parents[2] / "proofs" / "ProofCarryingChecker.lean"


def verify_certificate_lean(
    cert: ProofCarryingCertificate | Mapping[str, Any] | str,
    *,
    lean_exe: str | Path | None = None,
    checker_path: str | Path | None = None,
    timeout_s: int = 120,
) -> LeanVerificationResult:
    """Serialize `cert` to canonical Lean witness text, invoke `lean --run` on
    `proofs/ProofCarryingChecker.lean`, and cross-check agreement with Python's verifier."""
    py_res = verify_certificate(cert)
    lean_bin = find_lean_executable(lean_exe)
    if not lean_bin:
        raise FileNotFoundError(
            "Lean 4 executable not found (pass lean_exe, set PROOFLINE_LEAN_BIN, or add lean to PATH)"
        )
    checker = Path(checker_path) if checker_path is not None else default_lean_checker_path()
    if not checker.is_file():
        raise FileNotFoundError(f"Lean checker file not found: {checker}")

    witness_text = to_lean_witness_text(cert)
    claim_kind = py_res.claim_kind
    if not claim_kind:
        raw, _ = _coerce_cert_dict(cert)
        if raw and isinstance(raw.get("claim_kind"), str):
            claim_kind = raw["claim_kind"]

    with tempfile.NamedTemporaryFile(
        mode="w",
        encoding="utf-8",
        newline="\n",
        suffix=".pcc",
        delete=False,
    ) as tf:
        tf.write(witness_text)
        tmp_path = Path(tf.name)

    try:
        proc = subprocess.run(
            [lean_bin, "--run", str(checker), str(tmp_path)],
            capture_output=True,
            encoding="utf-8",
            errors="replace",
            timeout=timeout_s,
            check=False,
        )
    finally:
        try:
            tmp_path.unlink(missing_ok=True)
        except OSError:
            pass

    stdout = proc.stdout or ""
    stderr = proc.stderr or ""
    verdict_line = ""
    for line in reversed(stdout.splitlines()):
        stripped = line.strip()
        if stripped.startswith("VERIFIED:") or stripped.startswith("REJECTED:"):
            verdict_line = stripped
            break

    expected_verdict = f"VERIFIED: {claim_kind}"
    lean_verified = proc.returncode == 0 and verdict_line == expected_verdict

    math_failures = [
        f
        for f in py_res.failures
        if not f.startswith("digest_mismatch:") and not f.startswith("invalid_digest_format:")
    ]
    envelope_checks = {"schema_version_ok", "sha256_digest_ok"}
    actual_math_checks = [c for c in py_res.checks_passed if c not in envelope_checks]
    python_math_verified = len(math_failures) == 0 and len(actual_math_checks) > 0
    agrees = lean_verified == python_math_verified

    return LeanVerificationResult(
        verified=bool(lean_verified and python_math_verified),
        claim_kind=claim_kind,
        exit_code=proc.returncode,
        verdict_line=verdict_line,
        stdout=stdout,
        stderr=stderr,
        python_result=py_res,
        python_verified=py_res.verified,
        python_math_verified=python_math_verified,
        agrees_with_python=agrees,
        lean_exe=lean_bin,
        checker_path=str(checker),
    )


__all__ = [
    "SCHEMA_VERSION",
    "SUPPORTED_CLAIM_KINDS",
    "LeanVerificationResult",
    "ProofCarryingCertificate",
    "VerificationResult",
    "certify_analysis_lower_bound",
    "compute_certificate_digest",
    "default_lean_checker_path",
    "emit_bound_ladder_cert",
    "emit_error_budget_cert",
    "emit_farkas_wall_cert",
    "emit_fft_io_floor_cert",
    "emit_gemm_hk_floor_cert",
    "emit_hbl_contraction_floor_cert",
    "emit_ktier_aligned_floor_cert",
    "emit_pareto_separation_cert",
    "emit_queuing_stability_cert",
    "emit_revolve_remat_floor_cert",
    "emit_schedule_gap_cert",
    "find_lean_executable",
    "rat_pair",
    "to_lean_witness_text",
    "verify_certificate",
    "verify_certificate_lean",
]
