"""Comprehensive tests for Pillar 5: Proof-Carrying Performance Certificates & Independent Certified Checker.

Covers:
- Zero top-level external dependency hygiene (`z3`, `numpy`, `torch` not imported)
- Emit -> JSON round-trip -> zero-trust `verify_certificate` for all 6 certificate kinds
- Interoperability with `proofline.graph.comparability` (`BoundLadder`, `WallVector8`,
  `FarkasSensitivity`, `IntervalCert`, `MultiObjCert`, `ParetoDominanceCert`)
- Exhaustive adversarial tampering suite (digest corruption, forged-digest math violations,
  negative/non-unit duals, bound inversions, Pareto overlaps, tier mismatch, unstable queues,
  SNC SLO breach, error budget / dynamic range violations, schedule gap violations,
  zero/negative denominators, bool/float rational spoofing)
- Static Lean 4 kernel hygiene audit (zero `sorry`/`admit`/`axiom`/`native_decide`/`unsafe`)
- Live Lean 4 executable cross-verification via `lean --run proofs/ProofCarryingChecker.lean`
  on BOTH valid certificates (VERIFIED, exit 0) AND tampered certificates (REJECTED, exit 1)
"""

from __future__ import annotations

import copy
from fractions import Fraction
import json
import os
from pathlib import Path
import re
import subprocess
import sys

import pytest

from proofline.graph.certificates import (
    SCHEMA_VERSION,
    SUPPORTED_CLAIM_KINDS,
    ProofCarryingCertificate,
    certify_analysis_lower_bound,
    compute_certificate_digest,
    default_lean_checker_path,
    emit_bound_ladder_cert,
    emit_error_budget_cert,
    emit_farkas_wall_cert,
    emit_fft_io_floor_cert,
    emit_gemm_hk_floor_cert,
    emit_hbl_contraction_floor_cert,
    emit_ktier_aligned_floor_cert,
    emit_pareto_separation_cert,
    emit_queuing_stability_cert,
    emit_revolve_remat_floor_cert,
    emit_schedule_gap_cert,
    find_lean_executable,
    to_lean_witness_text,
    verify_certificate,
    verify_certificate_lean,
)
from proofline.graph.comparability import (
    BoundLadder,
    BoundTier,
    IntervalCert,
    MultiObjCert,
    WallVector8,
    compare_certified,
    solve_makespan_lp_z3,
)

REPO_ROOT = Path(__file__).resolve().parents[1]
LEAN_EXE = find_lean_executable()
LEAN_CHECKER = default_lean_checker_path()


def _re_sign(cert_dict: dict) -> dict:
    """Recompute SHA-256 over a mutated dict to test mathematical rejection even under forged digests."""
    mutated = copy.deepcopy(cert_dict)
    mutated["sha256_digest"] = compute_certificate_digest(
        schema_version=mutated["schema_version"],
        claim_kind=mutated["claim_kind"],
        subject=mutated["subject"],
        payload=mutated["payload"],
        witness=mutated["witness"],
    )
    return mutated


def _sample_valid_certs() -> dict[str, ProofCarryingCertificate]:
    ladder = BoundLadder(
        t_uncond=Fraction(100, 3),
        t_alg=Fraction(125, 3),
        t_sched=Fraction(160, 3),
        t_meas=Fraction(200, 3),
        unit="us",
        label="h100_gemm_bf16",
    )
    walls = WallVector8(
        tc=Fraction(17, 2),
        fma=Fraction(3, 1),
        sfu=Fraction(1, 2),
        hbm=Fraction(45, 4),
        l2_smem=Fraction(6, 1),
        comm=Fraction(2, 1),
        pipe=Fraction(0, 1),
        launch=Fraction(1, 4),
        unit="us",
    )
    ia = IntervalCert(tier=BoundTier.SCHEDULE_CLASS, L=Fraction(180), U=Fraction(260), label="MLA")
    ib = IntervalCert(tier=BoundTier.SCHEDULE_CLASS, L=Fraction(420), U=Fraction(610), label="GQA")

    return {
        "bound_ladder": emit_bound_ladder_cert(ladder, subject="h100_gemm_ladder"),
        "farkas_wall": emit_farkas_wall_cert(walls, subject="h100_decode_walls"),
        "pareto_separation": emit_pareto_separation_cert((ia, ib), subject="mla_vs_gqa_latency"),
        "queuing_stability": emit_queuing_stability_cert(
            arrival_rps=Fraction(80, 1),
            service_cap_rps=Fraction(120, 1),
            snc_latency_s=Fraction(1, 50),
            snc_burst=Fraction(12, 1),
            snc_rate=Fraction(100, 1),
            slo_delay_s=Fraction(1, 5),
            subject="serving_vllm_slo",
        ),
        "error_budget": emit_error_budget_cert(
            achieved_eps=Fraction(1, 1024),
            tol_eps=Fraction(1, 256),
            peak_mag=Fraction(312, 1),
            max_normal=Fraction(448, 1),
            subject="fp8_e4m3_attention",
        ),
        "schedule_gap": emit_schedule_gap_cert(
            ub_s=Fraction(107, 1000),
            lb_s=Fraction(100, 1000),
            max_gap_frac=Fraction(1, 10),
            subject="triton_schedule_gap",
        ),
        "gemm_hk_floor": emit_gemm_hk_floor_cert(
            m_mem_bytes=228 * 1024,
            work_macs=4096 * 4096 * 4096,
            b_a=2,
            b_b=2,
            b_c=2,
            q_comp_bytes=3 * 4096 * 4096 * 2,
            bandwidth_bps=3_350_000_000_000,
            subject="h100_gemm_4096_fp16",
        ),
        "ktier_aligned_floor": emit_ktier_aligned_floor_cert(
            q_raw_bytes=129,
            line_bytes=128,
            bandwidth_bps=12_000_000_000_000,
            subject="l2_sector_128b_alignment",
        ),
        "revolve_remat_floor": emit_revolve_remat_floor_cert(
            layers=80,
            slots=8,
            t_fwd_unit_s=Fraction(1, 1000),
            subject="llama70b_revolve_80l_8s",
        ),
        "hbl_contraction_floor": emit_hbl_contraction_floor_cert(
            m_mem_bytes=228 * 1024,
            work=16 * 56 * 56 * 256 * 256 * 9,
            coeff_num=4 * 2 * 2 * 2,
            coeff_den=9,  # 3x3 Conv2d exact Cauchy-Schwarz K_vol = 9
            exp_q=2,
            exp_m=1,
            exp_w=2,
            q_comp_bytes=16 * 256 * 56 * 56 * 4 + 256 * 256 * 9 * 2,
            bandwidth_bps=3_350_000_000_000,
            subject="resnet_conv3x3_hbl_floor",
        ),
        "fft_io_floor": emit_fft_io_floor_cert(
            n_size=1048576,
            batch=4,
            elem_bytes=8,
            m_mem_bytes=16 * 1024,
            bandwidth_bps=3_350_000_000_000,
            subject="fft_1m_complex64_floor",
        ),
    }


# ============================================================================
# 1. Dependency Hygiene & Static Lean Audit
# ============================================================================


def test_zero_top_level_external_dependencies() -> None:
    """Importing `proofline.graph.certificates` must NEVER import z3, numpy, or torch."""
    code = (
        "import sys; "
        "import proofline.graph.certificates as m; "
        "forbidden = [k for k in ('z3', 'numpy', 'torch') if k in sys.modules]; "
        "assert not forbidden, f'Forbidden top-level imports: {forbidden}'; "
        "print('CLEAN_IMPORTS')"
    )
    env = dict(os.environ)
    env["PYTHONDONTWRITEBYTECODE"] = "1"
    env["PYTHONPATH"] = str(REPO_ROOT) + (
        os.pathsep + env["PYTHONPATH"] if env.get("PYTHONPATH") else ""
    )
    proc = subprocess.run(
        [sys.executable, "-B", "-c", code],
        capture_output=True,
        encoding="utf-8",
        env=env,
        check=False,
    )
    assert proc.returncode == 0, f"Subprocess failed:\n{proc.stdout}\n{proc.stderr}"
    assert "CLEAN_IMPORTS" in proc.stdout


def test_lean_source_has_zero_escape_hatches() -> None:
    """Verify `proofs/ProofCarryingChecker.lean` uses only `import Std` and zero unsafe/sorry."""
    assert LEAN_CHECKER.is_file(), f"Missing {LEAN_CHECKER}"
    src = LEAN_CHECKER.read_text(encoding="utf-8")
    # Strip line and block comments before scanning for forbidden Lean tokens
    no_block = re.sub(r"/-.*?-/", "", src, flags=re.DOTALL)
    no_comments = re.sub(r"--.*", "", no_block)

    assert "import Std" in no_comments
    assert "Mathlib" not in no_comments
    for forbidden in (
        r"\bsorry\b",
        r"\badmit\b",
        r"\baxiom\b",
        r"\bnative_decide\b",
        r"\bunsafe\b",
        r"\bimplemented_by\b",
    ):
        assert re.search(forbidden, no_comments) is None, f"Forbidden Lean token found: {forbidden}"


# ============================================================================
# 2. Round-Trip Verification for All 6 Certificate Kinds
# ============================================================================


@pytest.mark.parametrize("kind", SUPPORTED_CLAIM_KINDS)
def test_emit_json_roundtrip_and_verify_all_six_kinds(kind: str) -> None:
    certs = _sample_valid_certs()
    cert = certs[kind]
    assert cert.schema_version == SCHEMA_VERSION
    assert cert.claim_kind == kind

    raw_json = cert.to_json(indent=2)
    parsed_dict = json.loads(raw_json)
    restored = ProofCarryingCertificate.from_json(raw_json)
    assert restored == cert

    res_dict = verify_certificate(parsed_dict)
    res_json = verify_certificate(raw_json)
    res_obj = verify_certificate(cert)

    for res in (res_dict, res_json, res_obj):
        assert res.verified is True, f"{kind} failed: {res.failures}"
        assert res.digest_ok is True
        assert res.claim_kind == kind
        assert res.failures == ()
        assert len(res.checks_passed) >= 5

    # Ensure Lean witness serialization succeeds for every kind
    lean_txt = to_lean_witness_text(parsed_dict)
    assert f"KIND {kind}\n" in lean_txt


def test_farkas_wall_tied_dominant_walls_auto_dual() -> None:
    """When two walls tie for maximum, auto-emitted exact rational dual splits 1/2 + 1/2."""
    walls = WallVector8(tc=Fraction(25, 2), hbm=Fraction(25, 2), l2_smem=Fraction(4), unit="us")
    cert = emit_farkas_wall_cert(walls, subject="balanced_tc_hbm")
    assert cert.witness["dual_y"][0] == [1, 2]
    assert cert.witness["dual_y"][3] == [1, 2]
    res = verify_certificate(cert.to_dict())
    assert res.verified is True
    assert res.digest_ok is True


def test_farkas_wall_interoperates_with_z3_farkas_sensitivity() -> None:
    """When `z3` is installed, `emit_farkas_wall_cert(walls, farkas)` integrates Z3 duals."""
    pytest.importorskip("z3")
    walls = WallVector8(
        tc=Fraction(9, 2),
        fma=Fraction(1, 1),
        hbm=Fraction(13, 2),
        comm=Fraction(3, 1),
        unit="us",
    )
    farkas = solve_makespan_lp_z3(walls.to_makespan_lp(), T_closed_form=walls.wall_max())
    assert farkas.proven is True
    cert = emit_farkas_wall_cert(walls, farkas=farkas, subject="z3_farkas_8wall")
    res = verify_certificate(cert.to_json())
    assert res.verified is True
    assert res.digest_ok is True


def test_pareto_separation_interoperates_with_comparability_types() -> None:
    """Verify emitter accepts `ParetoDominanceCert`, `(MultiObjCert, MultiObjCert)`, 4-tuple, and dict."""
    mla = MultiObjCert(
        name="MLA",
        tier=BoundTier.SCHEDULE_CLASS,
        latency=IntervalCert(BoundTier.SCHEDULE_CLASS, 180, 260, "MLA"),
        cost_per_1m_tok=IntervalCert(BoundTier.SCHEDULE_CLASS, Fraction(25, 100), Fraction(36, 100), "MLA"),
        vram=IntervalCert(BoundTier.SCHEDULE_CLASS, 4, 5, "MLA"),
    )
    gqa = MultiObjCert(
        name="GQA",
        tier=BoundTier.SCHEDULE_CLASS,
        latency=IntervalCert(BoundTier.SCHEDULE_CLASS, 420, 610, "GQA"),
        cost_per_1m_tok=IntervalCert(BoundTier.SCHEDULE_CLASS, Fraction(58, 100), Fraction(85, 100), "GQA"),
        vram=IntervalCert(BoundTier.SCHEDULE_CLASS, 16, 18, "GQA"),
    )
    dom_cert = compare_certified(mla, gqa)

    for variant in (
        emit_pareto_separation_cert(dom_cert, subject="from_pareto_dom_cert"),
        emit_pareto_separation_cert(
            dom_cert,
            interval_a=mla.latency,
            interval_b=gqa.latency,
            subject="from_dom_cert_with_intervals",
        ),
        emit_pareto_separation_cert((mla, gqa), objective="vram", subject="from_multiobj"),
        emit_pareto_separation_cert((10, 20, 25, 40), subject="from_tuple"),
        emit_pareto_separation_cert(
            {"l_a": 1, "u_a": 2, "l_b": 3, "u_b": 4, "tier": "schedule_class"},
            subject="from_dict",
        ),
    ):
        res = verify_certificate(variant.to_dict())
        assert res.verified is True, f"{variant.subject} failed: {res.failures}"

    # Overlapping ParetoDominanceCert must produce a certificate that fails verification
    h100 = IntervalCert(BoundTier.SCHEDULE_CLASS, 310, 460, "H100")
    mi300x = IntervalCert(BoundTier.SCHEDULE_CLASS, 290, 440, "MI300X")
    overlap_cert = emit_pareto_separation_cert(compare_certified(h100, mi300x))
    ov_res = verify_certificate(overlap_cert.to_dict())
    assert ov_res.verified is False
    assert ov_res.digest_ok is True


def test_pareto_separation_tied_latency_auto_selects_strict_vram_margin() -> None:
    """Bug 5A regression: equal-latency, VRAM-dominated pair must auto-select VRAM and verify cleanly."""
    recurrent = MultiObjCert(
        name="RecurrentShared",
        tier=BoundTier.SCHEDULE_CLASS,
        latency=IntervalCert(BoundTier.SCHEDULE_CLASS, 180, 180, "RecurrentShared"),
        cost_per_1m_tok=IntervalCert(BoundTier.SCHEDULE_CLASS, 1, 1, "RecurrentShared"),
        vram=IntervalCert(BoundTier.SCHEDULE_CLASS, 12, 12, "RecurrentShared"),
    )
    dense = MultiObjCert(
        name="DenseBaseline",
        tier=BoundTier.SCHEDULE_CLASS,
        latency=IntervalCert(BoundTier.SCHEDULE_CLASS, 180, 180, "DenseBaseline"),
        cost_per_1m_tok=IntervalCert(BoundTier.SCHEDULE_CLASS, 1, 1, "DenseBaseline"),
        vram=IntervalCert(BoundTier.SCHEDULE_CLASS, 24, 24, "DenseBaseline"),
    )
    dom_cert = compare_certified(recurrent, dense)

    cert_from_dom = emit_pareto_separation_cert(dom_cert, subject="tied_lat_vram_dom")
    assert cert_from_dom.payload.get("objective") == "vram"
    res_dom = verify_certificate(cert_from_dom.to_dict())
    assert res_dom.verified is True, f"Tied-latency ParetoDominanceCert failed: {res_dom.failures}"

    cert_from_pair = emit_pareto_separation_cert((recurrent, dense), subject="tied_lat_vram_pair")
    assert cert_from_pair.payload.get("objective") == "vram"
    assert cert_from_pair.payload["l_a"] == [12, 1]
    assert cert_from_pair.payload["l_b"] == [24, 1]
    res_pair = verify_certificate(cert_from_pair.to_dict())
    assert res_pair.verified is True, f"Tied-latency MultiObjCert pair failed: {res_pair.failures}"


def test_queuing_snc_token_rate_unit_mismatch_regression() -> None:
    """Bug 3B regression: req/s stable (2 < 5) but tok/s SNC unstable (8192 > 4096) MUST be rejected."""
    bad_snc = emit_queuing_stability_cert(
        arrival_rps=2,
        service_cap_rps=5,
        snc_latency_s=Fraction(1, 10),
        snc_burst=4096,
        snc_rate=4096,
        slo_delay_s=2,
        snc_arrival_rate=8192,
        subject="snc_tok_rate_exceeded",
    )
    res_bad = verify_certificate(bad_snc.to_dict())
    assert res_bad.verified is False
    assert res_bad.digest_ok is True
    assert any("snc_arrival_le_service_rate" in f for f in res_bad.failures)

    # Same request/token dimensions with stable token arrival rate (2048 <= 4096) must pass
    good_snc = emit_queuing_stability_cert(
        arrival_rps=2,
        service_cap_rps=5,
        snc_latency_s=Fraction(1, 10),
        snc_burst=4096,
        snc_rate=4096,
        slo_delay_s=2,
        snc_arrival_rate=2048,
        subject="snc_tok_rate_stable",
    )
    res_good = verify_certificate(good_snc.to_dict())
    assert res_good.verified is True, f"Valid token-unit SNC cert failed: {res_good.failures}"


def test_adversarial_tampered_witness_summary_fields_rejected() -> None:
    """Bug 5B regression: forging any derived witness summary field + re-signing digest fails Python verification."""
    certs = _sample_valid_certs()
    cases = [
        ("bound_ladder", "total_gap", [999, 1]),
        ("pareto_separation", "separation_margin", [999, 1]),
        ("queuing_stability", "utilization_rho", [999, 1]),
        ("queuing_stability", "snc_delay_bound_s", [999, 1]),
        ("queuing_stability", "slo_headroom_s", [999, 1]),
        ("error_budget", "eps_margin", [999, 1]),
        ("error_budget", "range_margin", [999, 1]),
        ("schedule_gap", "abs_gap_s", [999, 1]),
        ("schedule_gap", "rel_gap_frac", [999, 1]),
    ]
    for kind, field, forged in cases:
        mut = copy.deepcopy(certs[kind].to_dict())
        mut["witness"][field] = forged
        res = verify_certificate(_re_sign(mut))
        assert res.verified is False, f"{kind}.witness.{field} tamper was not rejected"
        assert res.digest_ok is True


# ============================================================================
# 3. Exhaustive Adversarial Tampering Suite
# ============================================================================


def test_adversarial_digest_and_envelope_tampering() -> None:
    cert_d = _sample_valid_certs()["farkas_wall"].to_dict()

    # Flip 1 hex char in digest
    bad_digest = copy.deepcopy(cert_d)
    bad_digest["sha256_digest"] = ("0" if cert_d["sha256_digest"][0] != "0" else "1") + cert_d["sha256_digest"][1:]
    res = verify_certificate(bad_digest)
    assert res.verified is False
    assert res.digest_ok is False
    assert any("digest_mismatch" in f for f in res.failures)

    # Mutate subject without updating digest
    bad_subj = copy.deepcopy(cert_d)
    bad_subj["subject"] = "forged_subject"
    res = verify_certificate(bad_subj)
    assert res.verified is False
    assert res.digest_ok is False

    # Mutate schema version even with re-signed digest
    bad_schema = copy.deepcopy(cert_d)
    bad_schema["schema_version"] = "pcc-v999"
    bad_schema = _re_sign(bad_schema)
    res = verify_certificate(bad_schema)
    assert res.verified is False
    assert res.digest_ok is True
    assert any("schema_version_mismatch" in f for f in res.failures)

    # Reject non-finite JSON
    res_nan = verify_certificate('{"schema_version":"pcc-v1","x":NaN}')
    assert res_nan.verified is False


def test_adversarial_farkas_wall_mutations() -> None:
    base = _sample_valid_certs()["farkas_wall"].to_dict()

    # 1. Negative dual weight y_i < 0 (even keeping sum(y) == 1!)
    neg_y = copy.deepcopy(base)
    neg_y["witness"]["dual_y"][0] = [-1, 2]
    neg_y["witness"]["dual_y"][3] = [3, 2]
    res = verify_certificate(_re_sign(neg_y))
    assert res.verified is False
    assert any("dual_y_nonneg" in f for f in res.failures)

    # 2. sum(y_i) != 1
    bad_sum = copy.deepcopy(base)
    bad_sum["witness"]["dual_y"][3] = [1, 2]
    res = verify_certificate(_re_sign(bad_sum))
    assert res.verified is False
    assert any("dual_simplex_sum_eq_1" in f for f in res.failures)

    # 3. Wall exceeds claimed T* (w_i > T*)
    w_gt_t = copy.deepcopy(base)
    w_gt_t["payload"]["walls"][0] = [100, 1]
    res = verify_certificate(_re_sign(w_gt_t))
    assert res.verified is False
    assert any("all_walls_le_t_star" in f for f in res.failures)

    # 4. Non-zero duality gap (valid simplex y placed on inactive wall)
    bad_gap = copy.deepcopy(base)
    bad_gap["witness"]["dual_y"] = [[0, 1]] * 8
    bad_gap["witness"]["dual_y"][1] = [1, 1]  # wall 1 is 3, T* is 45/4
    res = verify_certificate(_re_sign(bad_gap))
    assert res.verified is False
    assert any("farkas_zero_duality_gap" in f for f in res.failures)

    # 5. Negative physical wall w_i < 0
    neg_w = copy.deepcopy(base)
    neg_w["payload"]["walls"][6] = [-1, 1]
    res = verify_certificate(_re_sign(neg_w))
    assert res.verified is False
    assert any("walls_nonneg" in f for f in res.failures)


def test_adversarial_bound_ladder_mutations() -> None:
    base = _sample_valid_certs()["bound_ladder"].to_dict()

    # 1. Soundness violation: T_bound (sched) > T_measured
    bound_gt_meas = copy.deepcopy(base)
    bound_gt_meas["payload"]["sched"] = [250, 3]
    bound_gt_meas["witness"]["sched_tax"] = [125, 3]
    bound_gt_meas["witness"]["headroom"] = [-50, 3]
    res = verify_certificate(_re_sign(bound_gt_meas))
    assert res.verified is False
    assert any("sound_sched_le_measured" in f for f in res.failures)

    # 2. Monotonicity violation: uncond > alg
    inv_mono = copy.deepcopy(base)
    inv_mono["payload"]["uncond"] = [130, 3]
    inv_mono["witness"]["alg_tax"] = [-5, 3]
    inv_mono["witness"]["total_gap"] = [70, 3]
    res = verify_certificate(_re_sign(inv_mono))
    assert res.verified is False
    assert any("monotone_uncond_le_alg" in f for f in res.failures)

    # 3. Tampered 3-part gap witness
    bad_gap = copy.deepcopy(base)
    bad_gap["witness"]["headroom"] = [41, 3]
    res = verify_certificate(_re_sign(bad_gap))
    assert res.verified is False
    assert any("exact_three_part_gap_identity" in f for f in res.failures)


def test_adversarial_pareto_separation_mutations() -> None:
    base = _sample_valid_certs()["pareto_separation"].to_dict()

    # 1. Touching boundary U_A == L_B (NOT strict separation!)
    touching = copy.deepcopy(base)
    touching["payload"]["l_b"] = [260, 1]
    touching["witness"]["separation_margin"] = [0, 1]
    res = verify_certificate(_re_sign(touching))
    assert res.verified is False
    assert any("strict_interval_separation" in f for f in res.failures)

    # 2. Overlapping intervals U_A > L_B
    overlap = copy.deepcopy(base)
    overlap["payload"]["l_b"] = [200, 1]
    overlap["witness"]["separation_margin"] = [-60, 1]
    res = verify_certificate(_re_sign(overlap))
    assert res.verified is False
    assert any("strict_interval_separation" in f for f in res.failures)

    # 3. Cross-tier mismatch
    cross_tier = copy.deepcopy(base)
    cross_tier["payload"]["tier_a"] = 1
    cross_tier["payload"]["tier_b"] = 2
    res = verify_certificate(_re_sign(cross_tier))
    assert res.verified is False
    assert any("same_bound_tier" in f for f in res.failures)

    # 4. Inverted interval L_A > U_A
    inv_a = copy.deepcopy(base)
    inv_a["payload"]["l_a"] = [300, 1]
    res = verify_certificate(_re_sign(inv_a))
    assert res.verified is False
    assert any("interval_a_valid" in f for f in res.failures)


def test_adversarial_queuing_error_budget_and_schedule_gap_mutations() -> None:
    # Queuing: unstable lambda == mu and lambda > mu
    q_base = _sample_valid_certs()["queuing_stability"].to_dict()
    for bad_lam in ([120, 1], [150, 1]):
        m = copy.deepcopy(q_base)
        m["payload"]["arrival_rps"] = bad_lam
        m["witness"].pop("utilization_rho", None)
        res = verify_certificate(_re_sign(m))
        assert res.verified is False
        assert any("queue_stable_rho_lt_1" in f for f in res.failures)

    # Queuing: SNC delay > SLO (tighten D_slo below T_srv + sigma/R = 0.02 + 0.12 = 0.14)
    q_slo = copy.deepcopy(q_base)
    q_slo["payload"]["slo_delay_s"] = [1, 10]  # 0.10 < 0.14
    q_slo["witness"].pop("slo_headroom_s", None)
    res = verify_certificate(_re_sign(q_slo))
    assert res.verified is False
    assert any("snc_delay_le_slo" in f for f in res.failures)

    # Queuing: SNC arrival exceeds service curve rate (lambda > R)
    q_rate = copy.deepcopy(q_base)
    q_rate["payload"]["snc_rate"] = [70, 1]  # lambda=80 > R=70
    q_rate["witness"].pop("snc_delay_bound_s", None)
    q_rate["witness"].pop("slo_headroom_s", None)
    res = verify_certificate(_re_sign(q_rate))
    assert res.verified is False
    assert any("snc_arrival_le_service_rate" in f for f in res.failures)

    # Error budget: achieved_eps > tol_eps
    e_base = _sample_valid_certs()["error_budget"].to_dict()
    e_eps = copy.deepcopy(e_base)
    e_eps["payload"]["achieved_eps"] = [1, 128]
    e_eps["witness"].pop("eps_margin", None)
    res = verify_certificate(_re_sign(e_eps))
    assert res.verified is False
    assert any("achieved_eps_le_tol" in f for f in res.failures)

    # Error budget: dynamic range overflow peak_mag > max_normal
    e_ovf = copy.deepcopy(e_base)
    e_ovf["payload"]["peak_mag"] = [500, 1]
    e_ovf["witness"].pop("range_margin", None)
    res = verify_certificate(_re_sign(e_ovf))
    assert res.verified is False
    assert any("dynamic_range_contained" in f for f in res.failures)

    # Schedule gap: gap exceeds cap, and unsound lb > ub
    s_base = _sample_valid_certs()["schedule_gap"].to_dict()
    s_cap = copy.deepcopy(s_base)
    s_cap["payload"]["max_gap_frac"] = [1, 20]  # 0.05 < 0.07
    res = verify_certificate(_re_sign(s_cap))
    assert res.verified is False
    assert any("rel_gap_le_max_gap_frac" in f for f in res.failures)

    s_inv = copy.deepcopy(s_base)
    s_inv["payload"]["lb_s"] = [120, 1000]  # lb > ub
    s_inv["witness"].pop("abs_gap_s", None)
    s_inv["witness"].pop("rel_gap_frac", None)
    res = verify_certificate(_re_sign(s_inv))
    assert res.verified is False
    assert any("sound_lb_le_ub" in f for f in res.failures)


@pytest.mark.parametrize(
    "bad_pair",
    [
        [10, 0],       # zero denominator
        [10, -2],      # negative denominator
        [True, 1],     # bool disguised as int numerator
        [1, True],     # bool disguised as int denominator
        [1.5, 1],      # float disguised as rational
        [10],          # wrong length
        "10/1",        # string instead of [num, den]
    ],
)
def test_adversarial_invalid_rational_pairs_rejected(bad_pair: object) -> None:
    base = _sample_valid_certs()["error_budget"].to_dict()
    mutated = copy.deepcopy(base)
    mutated["payload"]["achieved_eps"] = bad_pair
    res = verify_certificate(_re_sign(mutated))
    assert res.verified is False
    assert len(res.failures) >= 1


# ============================================================================
# 4. Live Lean 4 Independent Checker Integration Tests
# ============================================================================


@pytest.mark.skipif(LEAN_EXE is None, reason="Lean 4 binary not found on this host")
@pytest.mark.parametrize("kind", SUPPORTED_CLAIM_KINDS)
def test_live_lean4_checker_verifies_all_valid_certificates(kind: str) -> None:
    """Invoke `lean --run proofs/ProofCarryingChecker.lean` on every valid certificate kind.

    Also verifies Bug 5C: clean single-line `VERIFIED: <kind>` stdout with zero axiom noise.
    """
    cert = _sample_valid_certs()[kind]
    lean_res = verify_certificate_lean(cert, lean_exe=LEAN_EXE, checker_path=LEAN_CHECKER)
    assert lean_res.exit_code == 0, f"Lean rejected valid {kind}:\n{lean_res.stdout}\n{lean_res.stderr}"
    assert lean_res.verified is True
    assert lean_res.verdict_line == f"VERIFIED: {kind}"
    assert lean_res.stdout.strip() == f"VERIFIED: {kind}"
    assert lean_res.python_verified is True
    assert lean_res.agrees_with_python is True


@pytest.mark.skipif(LEAN_EXE is None, reason="Lean 4 binary not found on this host")
def test_live_lean4_checker_rejects_tampered_certificates() -> None:
    """Invoke `lean --run proofs/ProofCarryingChecker.lean` on adversarial witnesses and confirm REJECTED (exit 1)."""
    certs = _sample_valid_certs()

    # 1. Tampered Farkas dual (sum(y) != 1 and negative y_i)
    bad_farkas = copy.deepcopy(certs["farkas_wall"].to_dict())
    bad_farkas["witness"]["dual_y"][0] = [-1, 2]
    bad_farkas["witness"]["dual_y"][3] = [3, 2]
    res1 = verify_certificate_lean(_re_sign(bad_farkas), lean_exe=LEAN_EXE, checker_path=LEAN_CHECKER)
    assert res1.exit_code == 1
    assert res1.verified is False
    assert res1.verdict_line.startswith("REJECTED:")
    assert res1.stdout.strip() == res1.verdict_line
    assert res1.agrees_with_python is True

    # 2. Tampered Bound Ladder (sched > measured)
    bad_ladder = copy.deepcopy(certs["bound_ladder"].to_dict())
    bad_ladder["payload"]["sched"] = [250, 3]
    bad_ladder["witness"]["sched_tax"] = [125, 3]
    bad_ladder["witness"]["headroom"] = [-50, 3]
    res2 = verify_certificate_lean(_re_sign(bad_ladder), lean_exe=LEAN_EXE, checker_path=LEAN_CHECKER)
    assert res2.exit_code == 1
    assert res2.verified is False
    assert res2.verdict_line.startswith("REJECTED:")
    assert res2.stdout.strip() == res2.verdict_line
    assert res2.agrees_with_python is True

    # 3. Tampered Pareto separation (U_A >= L_B overlap)
    bad_pareto = copy.deepcopy(certs["pareto_separation"].to_dict())
    bad_pareto["payload"]["l_b"] = [260, 1]
    res3 = verify_certificate_lean(_re_sign(bad_pareto), lean_exe=LEAN_EXE, checker_path=LEAN_CHECKER)
    assert res3.exit_code == 1
    assert res3.verified is False
    assert res3.verdict_line.startswith("REJECTED:")
    assert res3.stdout.strip() == res3.verdict_line
    assert res3.agrees_with_python is True

    # 3b. Tampered GEMM Hong-Kung square-law witness (overstated q_hk violating M*q_hk^2 <= 4*B*W^2)
    bad_hk = copy.deepcopy(certs["gemm_hk_floor"].to_dict())
    q_num, q_den = bad_hk["witness"]["q_hk_bytes"]
    bad_hk["witness"]["q_hk_bytes"] = [q_num * 2, q_den]
    bad_hk["payload"]["q_claim_bytes"] = [q_num * 2, q_den]
    res_hk = verify_certificate_lean(_re_sign(bad_hk), lean_exe=LEAN_EXE, checker_path=LEAN_CHECKER)
    assert res_hk.exit_code == 1
    assert res_hk.verified is False
    assert res_hk.agrees_with_python is True

    # 3c. Tampered K-tier aligned ceiling (claim k_lines = 3 for 129 B / 128 B instead of 2)
    bad_ktier = copy.deepcopy(certs["ktier_aligned_floor"].to_dict())
    bad_ktier["witness"]["k_lines"] = 3
    bad_ktier["payload"]["q_aligned_bytes"] = [384, 1]
    res_kt = verify_certificate_lean(_re_sign(bad_ktier), lean_exe=LEAN_EXE, checker_path=LEAN_CHECKER)
    assert res_kt.exit_code == 1
    assert res_kt.verified is False
    assert res_kt.agrees_with_python is True

    # 3d. Tampered Revolve remat floor (overstated r_claim > R*(80, 8))
    bad_rev = copy.deepcopy(certs["revolve_remat_floor"].to_dict())
    bad_rev["payload"]["r_claim"] = bad_rev["payload"]["r_claim"] + 1
    res_rev = verify_certificate_lean(_re_sign(bad_rev), lean_exe=LEAN_EXE, checker_path=LEAN_CHECKER)
    assert res_rev.exit_code == 1
    assert res_rev.verified is False
    assert res_rev.agrees_with_python is True

    # 3e. Tampered HBL contraction floor (overstated q_hbl violating coeff_den*M*q^2 <= coeff_num*W^2)
    bad_hbl = copy.deepcopy(certs["hbl_contraction_floor"].to_dict())
    h_num, h_den = bad_hbl["witness"]["q_hbl_bytes"]
    bad_hbl["witness"]["q_hbl_bytes"] = [h_num * 2, h_den]
    bad_hbl["payload"]["q_claim_bytes"] = [h_num * 2, h_den]
    res_hbl = verify_certificate_lean(_re_sign(bad_hbl), lean_exe=LEAN_EXE, checker_path=LEAN_CHECKER)
    assert res_hbl.exit_code == 1
    assert res_hbl.verified is False
    assert res_hbl.agrees_with_python is True

    # 3f. Tampered FFT butterfly floor (forged log2_n_floor=21 for N=2^20)
    bad_fft = copy.deepcopy(certs["fft_io_floor"].to_dict())
    bad_fft["witness"]["log2_n_floor"] = 21
    res_fft = verify_certificate_lean(_re_sign(bad_fft), lean_exe=LEAN_EXE, checker_path=LEAN_CHECKER)
    assert res_fft.exit_code == 1
    assert res_fft.verified is False
    assert res_fft.agrees_with_python is True

    # 4. Tampered Queuing stability (lambda >= mu)
    bad_queue = copy.deepcopy(certs["queuing_stability"].to_dict())
    bad_queue["payload"]["arrival_rps"] = [130, 1]
    res4 = verify_certificate_lean(_re_sign(bad_queue), lean_exe=LEAN_EXE, checker_path=LEAN_CHECKER)
    assert res4.exit_code == 1
    assert res4.verified is False
    assert res4.verdict_line.startswith("REJECTED:")
    assert res4.stdout.strip() == res4.verdict_line
    assert res4.agrees_with_python is True

    # 5. Tampered zero denominator flowing directly into Lean parser
    bad_den = copy.deepcopy(certs["error_budget"].to_dict())
    bad_den["payload"]["achieved_eps"] = [1, 0]
    res5 = verify_certificate_lean(_re_sign(bad_den), lean_exe=LEAN_EXE, checker_path=LEAN_CHECKER)
    assert res5.exit_code == 1
    assert res5.verified is False
    assert res5.verdict_line.startswith("REJECTED:")
    assert "denominator" in res5.verdict_line.lower()
    assert res5.stdout.strip() == res5.verdict_line
    assert res5.agrees_with_python is True

    # 6. Bug 3B live Lean regression: req/s stable (2 < 5) but tok/s SNC unstable (8192 > 4096)
    bad_snc_tok = emit_queuing_stability_cert(
        arrival_rps=2,
        service_cap_rps=5,
        snc_latency_s=Fraction(1, 10),
        snc_burst=4096,
        snc_rate=4096,
        slo_delay_s=2,
        snc_arrival_rate=8192,
        subject="snc_tok_rate_exceeded_lean",
    )
    res6 = verify_certificate_lean(bad_snc_tok, lean_exe=LEAN_EXE, checker_path=LEAN_CHECKER)
    assert res6.exit_code == 1
    assert res6.verified is False
    assert res6.verdict_line.startswith("REJECTED:")
    assert res6.stdout.strip() == res6.verdict_line
    assert res6.agrees_with_python is True

    # 7. Bug 5B live Lean regression: forged witness summary field (eps_margin=[999, 1]) + re-signed SHA-256
    bad_summary = copy.deepcopy(certs["error_budget"].to_dict())
    bad_summary["witness"]["eps_margin"] = [999, 1]
    res7 = verify_certificate_lean(_re_sign(bad_summary), lean_exe=LEAN_EXE, checker_path=LEAN_CHECKER)
    assert res7.exit_code == 1
    assert res7.verified is False
    assert res7.verdict_line.startswith("REJECTED:")
    assert res7.stdout.strip() == res7.verdict_line
    assert res7.python_math_verified is False
    assert res7.agrees_with_python is True


@pytest.mark.skipif(LEAN_EXE is None, reason="Lean 4 binary not found on this host")
def test_live_lean4_checker_verifies_tied_latency_pareto_and_token_snc() -> None:
    """Bug 5A + Bug 3B positive live Lean 4 regression."""
    rec = MultiObjCert(
        name="RecurrentShared",
        tier=BoundTier.SCHEDULE_CLASS,
        latency=IntervalCert(BoundTier.SCHEDULE_CLASS, 180, 180, "RecurrentShared"),
        cost_per_1m_tok=IntervalCert(BoundTier.SCHEDULE_CLASS, 1, 1, "RecurrentShared"),
        vram=IntervalCert(BoundTier.SCHEDULE_CLASS, 12, 12, "RecurrentShared"),
    )
    dense = MultiObjCert(
        name="DenseBaseline",
        tier=BoundTier.SCHEDULE_CLASS,
        latency=IntervalCert(BoundTier.SCHEDULE_CLASS, 180, 180, "DenseBaseline"),
        cost_per_1m_tok=IntervalCert(BoundTier.SCHEDULE_CLASS, 1, 1, "DenseBaseline"),
        vram=IntervalCert(BoundTier.SCHEDULE_CLASS, 24, 24, "DenseBaseline"),
    )
    pcert = emit_pareto_separation_cert(compare_certified(rec, dense), subject="tied_lat_vram_lean")
    res_p = verify_certificate_lean(pcert, lean_exe=LEAN_EXE, checker_path=LEAN_CHECKER)
    assert res_p.exit_code == 0
    assert res_p.verified is True
    assert res_p.stdout.strip() == "VERIFIED: pareto_separation"
    assert res_p.agrees_with_python is True

    qcert = emit_queuing_stability_cert(
        arrival_rps=2,
        service_cap_rps=5,
        snc_latency_s=Fraction(1, 10),
        snc_burst=4096,
        snc_rate=4096,
        slo_delay_s=2,
        snc_arrival_rate=2048,
        subject="token_snc_stable_lean",
    )
    res_q = verify_certificate_lean(qcert, lean_exe=LEAN_EXE, checker_path=LEAN_CHECKER)
    assert res_q.exit_code == 0
    assert res_q.verified is True
    assert res_q.stdout.strip() == "VERIFIED: queuing_stability"
    assert res_q.agrees_with_python is True


def test_certify_analysis_lower_bound_bridge_and_rewrite_lean_hygiene() -> None:
    cert, py_res, lean_res = certify_analysis_lower_bound(
        "gemm_hk_floor",
        verify_lean=LEAN_EXE is not None,
        lean_exe=LEAN_EXE,
        m_mem_bytes=228 * 1024,
        work_macs=2048 * 2048 * 2048,
        b_a=2,
        b_b=2,
        b_c=2,
        q_comp_bytes=3 * 2048 * 2048 * 2,
        bandwidth_bps=3_350_000_000_000,
    )
    assert cert.claim_kind == "gemm_hk_floor"
    assert py_res.verified is True
    if lean_res is not None:
        assert lean_res.verified is True
        assert lean_res.agrees_with_python is True

    for lean_name in ("RewriteAndLinkerSoundness.lean", "UnifiedTightLowerBounds.lean"):
        lean_file = REPO_ROOT / "proofs" / lean_name
        if not lean_file.is_file():
            lean_file = REPO_ROOT / "docs" / "formal_archive" / lean_name
        assert lean_file.is_file(), f"Missing {lean_file}"
        src = lean_file.read_text(encoding="utf-8")
        no_block = re.sub(r"/-.*?-/", "", src, flags=re.DOTALL)
        no_comments = re.sub(r"--.*", "", no_block)
        for forbidden in ("sorry", "admit", "native_decide", "implemented_by", "unsafe"):
            assert re.search(rf"\b{forbidden}\b", no_comments) is None, (
                f"Forbidden token {forbidden} in {lean_name}"
            )


def test_astra_c1_c2_c3_c4_certificate_soundness_regressions() -> None:
    """Regressions for Astra C1, C2, C3, C4 certificate audit findings."""
    # C1: Invalid Revolve layers=0 WITH stale digest must NOT report python_math_verified=True!
    valid_rev = emit_revolve_remat_floor_cert(layers=1, slots=1, t_fwd_unit_s=1)
    tampered_rev = copy.deepcopy(valid_rev.to_dict())
    tampered_rev["payload"]["layers"] = 0  # Keep stale digest!
    py_c1 = verify_certificate(tampered_rev)
    assert py_c1.verified is False
    assert any("valid_domain" in f for f in py_c1.failures)
    if LEAN_EXE is not None:
        lean_c1 = verify_certificate_lean(tampered_rev, lean_exe=LEAN_EXE, checker_path=LEAN_CHECKER)
        assert lean_c1.verified is False
        assert lean_c1.python_math_verified is False
        assert lean_c1.agrees_with_python is True

    # C2: Explicit tier_a=1 with shared fallback tier=2 must retain (1, 2) and fail same_bound_tier.
    c2_cert = emit_pareto_separation_cert(
        {"l_a": 1, "u_a": 1, "l_b": 2, "u_b": 2, "tier_a": 1, "tier": 2}
    )
    assert c2_cert.payload["tier_a"] == 1 and c2_cert.payload["tier_b"] == 2
    assert verify_certificate(c2_cert).verified is False

    # C3: Multiline subject must stay escaped inside a single `# subject=...` comment line.
    c3_cert = emit_ktier_aligned_floor_cert(
        q_raw_bytes=129,
        line_bytes=128,
        bandwidth_bps=1000,
        subject="baseline\nreplicate 2",
    )
    wtext = to_lean_witness_text(c3_cert)
    assert "replicate 2" not in [ln.strip() for ln in wtext.splitlines() if not ln.startswith("#")]
    assert verify_certificate(c3_cert).verified is True
    if LEAN_EXE is not None:
        lean_c3 = verify_certificate_lean(c3_cert, lean_exe=LEAN_EXE, checker_path=LEAN_CHECKER)
        assert lean_c3.verified is True
        assert lean_c3.agrees_with_python is True

    # C4: Double-broadcast GEMM preconditions reject batch=1024 HK overcount (16,384 B)
    # in BOTH Python AND Lean 4 independently, while accepting the paired 4,224 B certificate!
    c4_bad = emit_gemm_hk_floor_cert(
        m_mem_bytes=256,
        work_macs=16384,
        b_a=4,
        b_b=4,
        b_c=4,
        q_comp_bytes=4224,
        bandwidth_bps=1,
        m=1,
        n=1,
        k=16,
        batch=1024,
        a_shared_batch=True,
        b_shared_batch=True,
        output_materialized=True,
        aliased_ab=False,
        cold_start=True,
    )
    py_c4 = verify_certificate(c4_bad)
    assert py_c4.verified is False
    assert any("double-broadcast" in f for f in py_c4.failures)
    c4_ok = emit_gemm_hk_floor_cert(
        m_mem_bytes=256,
        work_macs=16,
        b_a=4,
        b_b=4,
        b_c=4,
        q_comp_bytes=4224,
        bandwidth_bps=1,
        m=1,
        n=1,
        k=16,
        batch=1024,
        a_shared_batch=True,
        b_shared_batch=True,
        output_materialized=True,
        aliased_ab=False,
        cold_start=True,
    )
    assert verify_certificate(c4_ok).verified is True
    if LEAN_EXE is not None:
        lean_c4_bad = verify_certificate_lean(c4_bad, lean_exe=LEAN_EXE, checker_path=LEAN_CHECKER)
        assert lean_c4_bad.verified is False
        assert lean_c4_bad.exit_code != 0
        assert lean_c4_bad.python_math_verified is False
        assert lean_c4_bad.agrees_with_python is True
        lean_c4_ok = verify_certificate_lean(c4_ok, lean_exe=LEAN_EXE, checker_path=LEAN_CHECKER)
        assert lean_c4_ok.verified is True
        assert lean_c4_ok.agrees_with_python is True


def test_astra_round2_rfft_hbl_tier_and_bigint_dos_guards() -> None:
    """Astra Round-2 regressions: RFFT-64 520 B vs 1024 B, HBL assumption_tier, and DoS caps."""
    import time

    # 1. RFFT-64 FP32: 520 B accepted by both checkers; 1,024 B rejected by both!
    rfft_ok = emit_fft_io_floor_cert(
        n_size=64, batch=1, elem_bytes=8, m_mem_bytes=4096, bandwidth_bps=1, is_real_fft=True
    )
    assert rfft_ok.payload["q_comp_bytes"] == [520, 1]
    assert verify_certificate(rfft_ok).verified is True
    rfft_bad = emit_fft_io_floor_cert(
        n_size=64,
        batch=1,
        elem_bytes=8,
        m_mem_bytes=4096,
        bandwidth_bps=1,
        q_comp_bytes=1024,
        is_real_fft=True,
    )
    assert verify_certificate(rfft_bad).verified is False
    if LEAN_EXE is not None:
        lr_ok = verify_certificate_lean(rfft_ok, lean_exe=LEAN_EXE, checker_path=LEAN_CHECKER)
        assert lr_ok.verified is True and lr_ok.agrees_with_python is True
        lr_bad = verify_certificate_lean(rfft_bad, lean_exe=LEAN_EXE, checker_path=LEAN_CHECKER)
        assert lr_bad.verified is False and lr_bad.exit_code != 0 and lr_bad.agrees_with_python is True

    # 2. HBL custom cert defaults to CONDITIONAL_HBL; PHYSICAL_UNCOND requires descriptor match.
    hbl_custom = emit_hbl_contraction_floor_cert(
        m_mem_bytes=256, work=4096, coeff_num=256, coeff_den=1,
        q_comp_bytes=1024, bandwidth_bps=1,
    )
    assert hbl_custom.payload["assumption_tier"] == "CONDITIONAL_HBL"
    assert verify_certificate(hbl_custom).verified is True
    hbl_forged_phys = copy.deepcopy(hbl_custom.to_dict())
    hbl_forged_phys["payload"]["assumption_tier"] = "PHYSICAL_UNCOND"
    assert verify_certificate(hbl_forged_phys).verified is False

    # 3. Unbounded big-int exponent DoS payloads rejected immediately in < 1s by BOTH Python and Lean.
    hbl_dos = copy.deepcopy(hbl_custom.to_dict())
    hbl_dos["payload"]["exp_q"] = 10**9
    t0 = time.monotonic()
    py_hbl_dos = verify_certificate(hbl_dos)
    assert py_hbl_dos.verified is False
    assert (time.monotonic() - t0) < 1.0

    fft_dos = copy.deepcopy(rfft_ok.to_dict())
    fft_dos["witness"]["log2_2m_ceil"] = 10**9
    t0 = time.monotonic()
    py_fft_dos = verify_certificate(fft_dos)
    assert py_fft_dos.verified is False
    assert (time.monotonic() - t0) < 1.0
    if LEAN_EXE is not None:
        l_hbl_dos = verify_certificate_lean(hbl_dos, lean_exe=LEAN_EXE, checker_path=LEAN_CHECKER)
        assert l_hbl_dos.verified is False and l_hbl_dos.exit_code != 0 and l_hbl_dos.agrees_with_python is True
        l_fft_dos = verify_certificate_lean(fft_dos, lean_exe=LEAN_EXE, checker_path=LEAN_CHECKER)
        assert l_fft_dos.verified is False and l_fft_dos.exit_code != 0 and l_fft_dos.agrees_with_python is True
