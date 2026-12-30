"""Tests for Pillar 2: Sound Error-Bound & Precision-Speedup Pareto Frontier.

Covers:
- Zero top-level external dependencies (`z3`, `numpy`, `torch` never imported at load)
- Exact Higham `gamma_n` identities & accumulator-width dominance matching Lean 4 theorems
- Exact rational Affine Arithmetic soundness, sharpness, cancellation, and correlated residual tightness
- Depth & recurrent-step Lipschitz propagation (contractive vs neutral vs expansive regimes)
- Block-scaled low-bit dynamic range certificates (`MXFP8`, `NVFP4`, `FP8`, `W4A16`, `FP16`)
- Exactness, monotonicity, and non-dominance of `compute_precision_pareto_frontier`
- Exact rational parity between pure-Python Branch-and-Bound and lazy Z3 `Optimize` MILP
- Interoperability with Proofline's `GPU` / `GPU_PRESETS` and duck-typed `DeviceRates`
"""

from __future__ import annotations

import itertools
import subprocess
import sys
from fractions import Fraction

import pytest

from proofline.graph.error_pareto import (
    DEFAULT_CANDIDATE_FORMATS,
    PRECISION_CATALOG,
    AffineForm,
    DeviceRates,
    IntervalEnvelope,
    LayerErrorSpec,
    affine_dot_with_rounding,
    affine_matmul_with_rounding,
    analyze_graph_error_and_latency,
    ceil_log2_fraction,
    compute_precision_pareto_frontier,
    geom_sum,
    get_precision_spec,
    higham_gamma,
    pow2_fraction,
    resolve_gpu,
    solve_min_latency_for_error_tol,
)


# ---------------------------------------------------------------------------
# Helpers / Shared Fixtures
# ---------------------------------------------------------------------------


def _h100_rates() -> DeviceRates:
    """Exact H100 SXM hardware profile matching Proofline's `h100` preset."""
    return DeviceRates(
        name="H100-SXM",
        BW=3.35e12,
        F=989.4e12,
        F_fp32=67.0e12,
        F_tf32=494.7e12,
        F_fp8=1978.9e12,
        F_fp4=1978.9e12,
        F_int8=1978.9e12,
        fp16_accum_multiplier=1.0,
        supports_bf16=True,
        supports_fp8=True,
        supports_fp4=False,
    )


def _b200_rates() -> DeviceRates:
    """Exact B200 hardware profile matching Proofline's `b200` preset (native FP4)."""
    return DeviceRates(
        name="B200",
        BW=8.0e12,
        F=2250.0e12,
        F_fp32=80.0e12,
        F_tf32=1125.0e12,
        F_fp8=4500.0e12,
        F_fp4=9000.0e12,
        F_int8=4500.0e12,
        fp16_accum_multiplier=1.0,
        supports_bf16=True,
        supports_fp8=True,
        supports_fp4=True,
    )


def _sample_transformer_block() -> list[LayerErrorSpec]:
    """4-layer heterogeneous block with distinct compute/memory balance & sensitivity."""
    return [
        LayerErrorSpec(
            name="qkv_proj",
            flops=2 * 512 * 1024 * 1024,
            param_elements=1024 * 1024,
            act_elements=512 * 1024 * 2,
            reduction_k=1024,
            lipschitz=Fraction(3, 2),
            condition_number=Fraction(2, 1),
            act_max_abs=Fraction(24, 1),
            act_min_sig=Fraction(1, 4),
            weight_max_abs=Fraction(2, 1),
            weight_min_sig=Fraction(1, 2),
        ),
        LayerErrorSpec(
            name="o_proj",
            flops=2 * 512 * 1024 * 1024,
            param_elements=1024 * 1024,
            act_elements=512 * 1024 * 2,
            reduction_k=1024,
            lipschitz=Fraction(1, 1),
            condition_number=Fraction(1, 1),
            act_max_abs=Fraction(10, 1),
            act_min_sig=Fraction(1, 2),
            weight_max_abs=Fraction(2, 1),
            weight_min_sig=Fraction(1, 2),
        ),
        LayerErrorSpec(
            name="mlp_up",
            flops=2 * 512 * 4096 * 1024,
            param_elements=4096 * 1024,
            act_elements=512 * (1024 + 4096),
            reduction_k=1024,
            lipschitz=Fraction(1, 2),
            condition_number=Fraction(1, 1),
            act_max_abs=Fraction(6, 1),
            act_min_sig=Fraction(1, 1),
            weight_max_abs=Fraction(3, 1),
            weight_min_sig=Fraction(1, 1),
        ),
        LayerErrorSpec(
            name="mlp_down",
            flops=2 * 512 * 1024 * 4096,
            param_elements=1024 * 4096,
            act_elements=512 * (4096 + 1024),
            reduction_k=2048,
            lipschitz=Fraction(1, 2),
            condition_number=Fraction(1, 1),
            act_max_abs=Fraction(500, 1),  # exceeds unscaled FP8 E4M3 max_normal=448!
            act_min_sig=Fraction(1, 1),
            weight_max_abs=Fraction(3, 1),
            weight_min_sig=Fraction(1, 1),
        ),
    ]


# ---------------------------------------------------------------------------
# 1. Import Hygiene, Format Catalog & Hardware Interop
# ---------------------------------------------------------------------------


def test_zero_top_level_external_dependencies() -> None:
    """Importing `proofline.graph.error_pareto` must never load z3, numpy, or torch."""
    code = (
        "import sys; "
        "import proofline.graph.error_pareto as ep; "
        "banned = [m for m in ('z3', 'numpy', 'torch') if m in sys.modules]; "
        "assert not banned, f'Unexpected top-level imports: {banned}'; "
        "assert len(ep.PRECISION_CATALOG) == 12"
    )
    proc = subprocess.run(
        [sys.executable, "-B", "-c", code],
        capture_output=True,
        text=True,
        check=False,
    )
    assert proc.returncode == 0, f"Subprocess failed:\nSTDOUT:{proc.stdout}\nSTDERR:{proc.stderr}"


def test_precision_catalog_completeness_and_exact_constants() -> None:
    required = {
        "fp64",
        "fp32",
        "tf32",
        "bf16",
        "fp16",
        "fp16_accum",
        "fp8_e4m3",
        "fp8_e5m2",
        "mxfp8",
        "nvfp4",
        "int8",
        "w4a16",
    }
    assert set(PRECISION_CATALOG.keys()) == required
    assert get_precision_spec("fp64").u == Fraction(1, 2**53)
    assert get_precision_spec("fp32").u == Fraction(1, 2**24)
    assert get_precision_spec("tf32").u == Fraction(1, 2**11)
    assert get_precision_spec("bf16").u == Fraction(1, 2**8)
    assert get_precision_spec("fp16").u == Fraction(1, 2**11)
    assert get_precision_spec("fp16").u_accum == Fraction(1, 2**24)
    assert get_precision_spec("fp16_accum").u_accum == Fraction(1, 2**11)
    assert get_precision_spec("fp8_e4m3").max_normal == Fraction(448, 1)
    assert get_precision_spec("fp8_e4m3").min_normal == Fraction(1, 64)
    assert get_precision_spec("fp8_e5m2").max_normal == Fraction(57344, 1)
    assert get_precision_spec("mxfp8").block_size == 32
    assert get_precision_spec("mxfp8").storage_bytes == Fraction(33, 32)
    assert get_precision_spec("nvfp4").block_size == 16
    assert get_precision_spec("nvfp4").max_normal == Fraction(6, 1)
    assert get_precision_spec("nvfp4").min_normal == Fraction(1, 1)
    assert get_precision_spec("nvfp4").storage_bytes == Fraction(9, 16)
    assert get_precision_spec("w4a16").storage_bytes == Fraction(1, 2)
    assert get_precision_spec("w4a16").activation_bytes == Fraction(2, 1)


def test_gpu_preset_resolution_and_native_interop() -> None:
    """Works with string presets on Windows (JSON fallback) AND real `GPU_PRESETS` in WSL."""
    layer = LayerErrorSpec(
        name="gemm",
        flops=2 * 1024 * 1024 * 1024,
        param_elements=1024 * 1024,
        act_elements=2 * 1024 * 1024,
        reduction_k=1024,
    )
    rep_h100_str = analyze_graph_error_and_latency([layer], "bf16", "h100")
    rep_h100_duck = analyze_graph_error_and_latency([layer], "bf16", _h100_rates())
    assert rep_h100_str.latency_floor_s == rep_h100_duck.latency_floor_s
    assert rep_h100_str.speedup_vs_fp32 > 1

    # On WSL (or wherever native extension is installed), test real proofline.hardware.devices.GPU
    try:
        from proofline.hardware.devices import GPU_PRESETS
    except Exception:
        return
    gpu_real = GPU_PRESETS["b200"]
    rep_real = analyze_graph_error_and_latency([layer], "nvfp4", gpu_real)
    rep_duck = analyze_graph_error_and_latency([layer], "nvfp4", _b200_rates())
    assert rep_real.latency_floor_s == rep_duck.latency_floor_s
    assert rep_real.speedup_vs_fp32 > 10


# ---------------------------------------------------------------------------
# 2. Higham gamma_n & Accumulator-Width Dominance (Lean Parity)
# ---------------------------------------------------------------------------


def test_higham_gamma_recurrence_pow_and_composition_vs_lean() -> None:
    """Exact verification of Lean Theorems 1.1, 1.2, 1.3 (`higham_gamma_*`)."""
    for fmt in ("fp64", "fp32", "bf16", "fp16", "fp8_e4m3"):
        u = get_precision_spec(fmt).u
        for n in (0, 1, 2, 5, 10):
            if (n + 1) * u >= 1:
                continue
            gn = higham_gamma(u, n)
            gn1 = higham_gamma(u, n + 1)
            # Lean Theorem 1.1: (1 + gamma_n)(1 + u) - 1 <= gamma_{n+1}
            assert (1 + gn) * (1 + u) - 1 <= gn1
            # Lean Corollary 1.2: (1 + u)^n - 1 <= gamma_n
            assert (1 + u) ** n - 1 <= gn
        # Lean Theorem 1.3: gamma_m + gamma_n + gamma_m * gamma_n <= gamma_{m+n}
        for m, n in ((1, 1), (2, 3), (4, 5)):
            if (m + n) * u >= 1:
                continue
            gm = higham_gamma(u, m)
            gn = higham_gamma(u, n)
            gmn = higham_gamma(u, m + n)
            assert gm + gn + gm * gn <= gmn


def test_accumulator_width_dominance_and_fp16_breakdown() -> None:
    """Exact verification of Lean Theorems 1.6, 1.7, 1.8."""
    u_fp32 = get_precision_spec("fp32").u
    u_fp16 = get_precision_spec("fp16").u
    u_bf16 = get_precision_spec("bf16").u

    # Exact 2^13 = 8192x improvement of FP32 accum over FP16 accum
    for n in (1, 16, 128, 512, 1024, 2047):
        assert 8192 * higham_gamma(u_fp32, n) <= higham_gamma(u_fp16, n)

    # Exact 2^16 = 65536x improvement of FP32 accum over BF16 accum
    for n in (1, 16, 64, 128, 255):
        assert 65536 * higham_gamma(u_fp32, n) <= higham_gamma(u_bf16, n)

    # Lean Theorem 1.7: at K = 2048, FP16 accum breaks down while FP32 accum < 1/8000
    assert Fraction(2048, 1) * u_fp16 == 1
    with pytest.raises(ValueError, match="Higham gamma condition violated"):
        higham_gamma(u_fp16, 2048)
    assert higham_gamma(u_fp32, 2048) < Fraction(1, 8000)

    # Layer-level check: fp16_accum flagged unsafe at K=2048, fp16 (fp32 accum) is safe!
    layer_2048 = LayerErrorSpec(
        name="hidden_2048",
        flops=2 * 256 * 2048 * 2048,
        param_elements=2048 * 2048,
        act_elements=2 * 256 * 2048,
        reduction_k=2048,
    )
    gpu = _h100_rates()
    rep_fp16_acc = analyze_graph_error_and_latency([layer_2048], "fp16_accum", gpu)
    rep_fp16_fp32acc = analyze_graph_error_and_latency([layer_2048], "fp16", gpu)
    assert not rep_fp16_acc.accum_valid
    assert not rep_fp16_acc.range_safe
    assert rep_fp16_acc.error_upper_bound is None
    assert rep_fp16_fp32acc.accum_valid
    assert rep_fp16_fp32acc.range_safe
    assert rep_fp16_fp32acc.error_upper_bound is not None


# ---------------------------------------------------------------------------
# 3. Affine Arithmetic Soundness, Exact Cancellation & Correlated Residuals
# ---------------------------------------------------------------------------


def test_affine_exact_cancellation_vs_naive_interval_explosion() -> None:
    """Lean Theorems 2.1, 2.5, 2.6: `x - x == 0` in Affine vs `2*r` in Interval."""
    x = AffineForm(Fraction(7, 2), {0: Fraction(3, 4), 1: Fraction(-1, 2), 2: Fraction(1, 4)})
    assert x.radius == Fraction(3, 2)
    ix = x.to_interval()
    assert ix == IntervalEnvelope(Fraction(2, 1), Fraction(5, 1))
    assert ix.radius == Fraction(3, 2)

    # Affine subtraction cancels correlated noise symbols identically to zero
    diff_affine = x - x
    assert diff_affine.center == 0
    assert diff_affine.coeffs == {}
    assert diff_affine.radius == 0
    assert diff_affine.to_interval() == IntervalEnvelope(Fraction(0, 1), Fraction(0, 1))

    # Naive interval arithmetic doubles the radius!
    diff_interval = ix - ix
    assert diff_interval.radius == 2 * ix.radius == Fraction(3, 1)
    assert diff_affine.radius < diff_interval.radius


def test_affine_soundness_sharpness_and_linear_preservation() -> None:
    """Lean Theorems 2.2, 2.3, 2.4, 2.7."""
    x = AffineForm(Fraction(5, 3), {0: Fraction(1, 2), 1: Fraction(-2, 3), 3: Fraction(1, 6)})
    y = AffineForm(Fraction(-1, 4), {0: Fraction(-1, 3), 1: Fraction(1, 2), 2: Fraction(1, 5)})

    # Sharpness: attaining noise vectors hit exact interval endpoints
    hi_eps = x.attaining_noise(maximize=True)
    lo_eps = x.attaining_noise(maximize=False)
    assert x.eval(hi_eps) == x.to_interval().hi
    assert x.eval(lo_eps) == x.to_interval().lo

    # Linear combination preservation & soundness across all corner noise valuations
    alpha, beta = Fraction(3, 2), Fraction(-2, 5)
    comb = alpha * x + beta * y
    comb_env = comb.to_interval()
    for bits in itertools.product((-1, 0, 1), repeat=4):
        eps = {i: Fraction(b, 1) for i, b in enumerate(bits)}
        val = alpha * x.eval(eps) + beta * y.eval(eps)
        assert comb.eval(eps) == val
        assert comb_env.contains(val)

    # Universal non-worsening vs naive interval arithmetic
    assert (x + y).radius <= (x.to_interval() + y.to_interval()).radius
    assert (x - y).radius <= (x.to_interval() - y.to_interval()).radius


def test_affine_correlated_residual_tightness_over_depth() -> None:
    """Lean Theorem 2.8: damped residual `x_{k+1} = x_k + (-alpha)*x_k + delta` stays tight in Affine
    while naive interval arithmetic blows up exponentially as `(1 + alpha)^K`."""
    alpha = Fraction(1, 4)  # 1 - alpha = 3/4 < 1, while 1 + alpha = 5/4 > 1
    delta = Fraction(1, 100)

    x_aff = AffineForm.from_center_radius(Fraction(1, 1), Fraction(1, 10), noise_id=0)
    x_int = x_aff.to_interval()

    # Single-step exact verification matching Lean Theorem 2.8
    step1_aff = x_aff + (-alpha) * x_aff
    step1_int = x_int + x_int.scale(-alpha)
    assert step1_aff.radius == (1 - alpha) * x_aff.radius
    assert step1_int.radius == (1 + alpha) * x_int.radius
    assert step1_aff.radius < step1_int.radius

    # Multi-step rollout: Affine contracts while Interval explodes exponentially
    cur_aff = x_aff
    cur_int = x_int
    for step in range(1, 16):
        cur_aff = (cur_aff + (-alpha) * cur_aff).add_noise(step, delta)
        cur_int = cur_int + cur_int.scale(-alpha) + IntervalEnvelope(-delta, delta)
        assert cur_aff.radius < cur_int.radius

    # At K=15: Affine radius < 0.10 + delta/alpha = 0.14; Interval radius > (5/4)^15 * 0.10 > 2.8!
    assert cur_aff.radius < Fraction(1, 5)
    assert cur_int.radius > Fraction(2, 1)


def test_affine_dot_and_matmul_with_higham_roundoff() -> None:
    u_acc = get_precision_spec("fp32").u
    u_in = get_precision_spec("bf16").u
    x0 = AffineForm.from_center_radius(Fraction(2, 1), Fraction(1, 10), noise_id=0)
    x1 = AffineForm.from_center_radius(Fraction(-1, 1), Fraction(1, 10), noise_id=1)

    y = affine_dot_with_rounding([Fraction(3, 1), Fraction(-2, 1)], [x0, x1], u_acc, u_in=u_in, noise_id=10)
    assert y.center == Fraction(8, 1)
    assert 10 in y.coeffs and y.coeffs[10] > 0

    # Two opposite rows [w, -w] preserve input correlation when summed back together!
    rows = [
        [Fraction(3, 1), Fraction(-2, 1)],
        [Fraction(-3, 1), Fraction(2, 1)],
    ]
    outs = affine_matmul_with_rounding(rows, [x0, x1], u_acc, u_in=u_in, start_noise_id=20)
    summed = outs[0] + outs[1]
    # Input noise symbols 0 and 1 cancel completely; only the two fresh roundoff symbols 20, 21 remain!
    assert 0 not in summed.coeffs and 1 not in summed.coeffs
    assert summed.center == 0
    assert summed.radius == abs(outs[0].coeffs[20]) + abs(outs[1].coeffs[21])
    assert summed.radius < (outs[0].to_interval() + outs[1].to_interval()).radius / 5


# ---------------------------------------------------------------------------
# 4. Depth & Recurrent-Step Lipschitz Propagation (Contractive vs Expansive)
# ---------------------------------------------------------------------------


def test_recurrent_contractive_neutral_and_expansive_regimes() -> None:
    """Lean Theorems 3.1–3.9: contractive bounded by delta/(1-L) vs expansive exponential blowup."""
    gpu = _h100_rates()
    base_kwargs = dict(
        name="rec_cell",
        flops=2 * 256 * 512 * 512,
        param_elements=512 * 512,
        act_elements=2 * 256 * 512,
        reduction_k=512,
    )
    l_contract = LayerErrorSpec(**base_kwargs, lipschitz=Fraction(1, 2))
    l_neutral = LayerErrorSpec(**base_kwargs, lipschitz=Fraction(1, 1))
    l_expand = LayerErrorSpec(**base_kwargs, lipschitz=Fraction(2, 1))

    # Lean Witness 3.7 check
    assert geom_sum(Fraction(1, 2), 10) < 2
    assert geom_sum(Fraction(2, 1), 10) == 1023

    # Contractive regime: uniform depth-independent ceiling delta/(1-L) even at K = 100!
    rep_c1 = analyze_graph_error_and_latency([l_contract], "bf16", gpu, recurrent_steps=1)
    rep_c10 = analyze_graph_error_and_latency([l_contract], "bf16", gpu, recurrent_steps=10)
    rep_c100 = analyze_graph_error_and_latency([l_contract], "bf16", gpu, recurrent_steps=100)
    assert rep_c100.recurrent_regime == "contractive"
    assert rep_c1.asymptotic_error_ceiling == rep_c100.asymptotic_error_ceiling
    assert rep_c1.error_upper_bound is not None
    assert rep_c10.error_upper_bound is not None
    assert rep_c100.error_upper_bound is not None
    assert rep_c100.asymptotic_error_ceiling is not None
    assert rep_c1.error_upper_bound < rep_c10.error_upper_bound < rep_c100.error_upper_bound
    assert rep_c100.error_upper_bound < rep_c100.asymptotic_error_ceiling
    assert rep_c100.asymptotic_error_ceiling == 2 * rep_c1.block_local_error

    # Neutral regime: exact linear scaling K * delta
    rep_n10 = analyze_graph_error_and_latency(
        [l_neutral], "bf16", gpu, recurrent_steps=10, initial_error=Fraction(1, 100)
    )
    assert rep_n10.recurrent_regime == "neutral"
    assert rep_n10.asymptotic_error_ceiling is None
    assert rep_n10.error_upper_bound == Fraction(1, 100) + 10 * rep_n10.block_local_error

    # Expansive regime: exact exponential blowup (1023x at K=10 for L=2)
    rep_e10 = analyze_graph_error_and_latency([l_expand], "bf16", gpu, recurrent_steps=10)
    assert rep_e10.recurrent_regime == "expansive"
    assert rep_e10.asymptotic_error_ceiling is None
    assert rep_e10.error_upper_bound == 1023 * rep_e10.block_local_error
    assert rep_e10.error_upper_bound > 500 * rep_c10.error_upper_bound


def test_multilayer_recurrent_affine_decomposition_matches_step_simulation() -> None:
    """Lean Theorem 3.9: `analyze_graph_error_and_latency` matches exact step-by-step rollout."""
    gpu = _h100_rates()
    layers = _sample_transformer_block()
    assign = ("fp32", "bf16", "fp16", "mxfp8")
    e0 = Fraction(1, 1000)
    steps = 5

    rep = analyze_graph_error_and_latency(
        layers, assign, gpu, recurrent_steps=steps, initial_error=e0
    )
    assert rep.range_safe and rep.error_upper_bound is not None

    # Exact step-by-step simulation through each layer repeated `steps` times
    err = e0
    for _ in range(steps):
        for layer, la in zip(layers, rep.layers):
            assert la.local_error is not None
            err = layer.lipschitz * err + la.local_error

    assert rep.error_upper_bound == err


# ---------------------------------------------------------------------------
# 5. Block-Scaled Low-Bit Dynamic Range Safety (MXFP8 / NVFP4 / FP8 / W4A16)
# ---------------------------------------------------------------------------


def test_ceil_log2_fraction_exactness() -> None:
    for exp in (-127, -14, -1, 0, 1, 10, 127):
        val = pow2_fraction(exp)
        assert ceil_log2_fraction(val) == exp
        # Slightly larger than 2^exp must round up to exp + 1
        assert ceil_log2_fraction(val + pow2_fraction(exp - 10)) == exp + 1
    assert ceil_log2_fraction(Fraction(3, 2)) == 1
    assert ceil_log2_fraction(Fraction(3, 4)) == 0


def test_mxfp8_nvfp4_fp8_w4a16_overflow_and_underflow_flagging() -> None:
    """Lean Theorems 4.1–4.5: exact overflow/underflow certificates across low-bit formats."""
    fp8_e4m3 = get_precision_spec("fp8_e4m3")
    mxfp8 = get_precision_spec("mxfp8")
    nvfp4 = get_precision_spec("nvfp4")
    w4a16 = get_precision_spec("w4a16")

    # Unscaled FP8 E4M3: overflow above 448 -> NaN risk; underflow below 1/64
    c_ov = fp8_e4m3.check_dynamic_range(500, 1)
    assert not c_ov.safe and c_ov.overflow_risk and c_ov.nan_risk
    c_un = fp8_e4m3.check_dynamic_range(10, Fraction(1, 128))
    assert not c_un.safe and c_un.underflow_risk and not c_un.overflow_risk
    assert fp8_e4m3.check_dynamic_range(448, Fraction(1, 64)).safe

    # Lean Witness 4.5: ratio 12 (max=12, min=1) impossible in NVFP4 ([1,6]) but safe in MXFP8
    c_nv_fail = nvfp4.check_dynamic_range(12, 1)
    assert not c_nv_fail.safe and c_nv_fail.underflow_risk and not c_nv_fail.overflow_risk
    assert c_nv_fail.reason == "block_dynamic_range_exceeds_format_ratio"
    c_mx_ok = mxfp8.check_dynamic_range(12, 1)
    assert c_mx_ok.safe and not c_mx_ok.overflow_risk and not c_mx_ok.underflow_risk

    # NVFP4 safe when ratio <= 6 and max <= 6 * 448 = 2688
    c_nv_ok = nvfp4.check_dynamic_range(12, 2)
    assert c_nv_ok.safe and c_nv_ok.chosen_scale == Fraction(2, 1)
    # NVFP4 overflows when max_abs > 6 * 448 = 2688
    c_nv_ov = nvfp4.check_dynamic_range(3000, 1000)
    assert not c_nv_ov.safe and c_nv_ov.overflow_risk and c_nv_ov.nan_risk

    # MXFP8 handles huge magnitude 1e6 safely, but flags intra-block ratio > 28672 or > 448*2^127
    assert mxfp8.check_dynamic_range(1_000_000, 100).safe
    c_mx_ratio = mxfp8.check_dynamic_range(100_000, 1)
    assert not c_mx_ratio.safe and c_mx_ratio.underflow_risk
    c_mx_ov = mxfp8.check_dynamic_range(Fraction(500, 1) * pow2_fraction(127), 1)
    assert not c_mx_ov.safe and c_mx_ov.overflow_risk

    # W4A16 checks activations against FP16 ([2^-14, 65504]) and weights against 4-bit ([1, 7] ratio)
    assert w4a16.check_activation_range(50_000, Fraction(1, 1000)).safe
    assert not w4a16.check_activation_range(70_000, 1).safe
    assert w4a16.check_weight_range(7, 1).safe
    assert not w4a16.check_weight_range(10, 1).safe


# ---------------------------------------------------------------------------
# 6. Pareto Frontier Exactness, Dominance & Monotonicity
# ---------------------------------------------------------------------------


def test_pareto_frontier_matches_bruteforce_exactly_and_is_strictly_ordered() -> None:
    """Verify DP Pareto frontier matches exhaustive enumeration over all |F|^3 assignments."""
    gpu = _b200_rates()
    layers = _sample_transformer_block()[:3]
    fmts = ("fp64", "fp32", "tf32", "bf16", "fp16", "fp8_e4m3", "mxfp8", "nvfp4", "w4a16")

    frontier = compute_precision_pareto_frontier(layers, gpu, candidate_formats=fmts)
    assert len(frontier) >= 4

    # Check strict Pareto invariants (Lean Theorem 4.9)
    for i, pt in enumerate(frontier):
        assert pt.range_safe
        if i > 0:
            prev = frontier[i - 1]
            assert prev.latency_floor_s < pt.latency_floor_s
            assert prev.error_upper_bound > pt.error_upper_bound
            assert prev.speedup_vs_fp32 > pt.speedup_vs_fp32

    # Exhaustive brute-force check over all 9^3 = 729 combinations
    all_safe: list[tuple[Fraction, Fraction]] = []
    for combo in itertools.product(fmts, repeat=len(layers)):
        rep = analyze_graph_error_and_latency(layers, combo, gpu)
        if rep.range_safe and rep.error_upper_bound is not None:
            all_safe.append((rep.latency_floor_s, rep.error_upper_bound))

    # Keep exact non-dominated (lat, err) pairs from brute force
    bf_nondom: list[tuple[Fraction, Fraction]] = []
    for lat, err in sorted(set(all_safe)):
        if not bf_nondom or err < bf_nondom[-1][1]:
            bf_nondom.append((lat, err))

    dp_pairs = [(pt.latency_floor_s, pt.error_upper_bound) for pt in frontier]
    assert dp_pairs == bf_nondom


def test_pareto_monotonicity_in_eps_tol() -> None:
    """Lean Theorem 4.6 & Corollary 4.7: optimal latency is monotone non-increasing in `eps_tol`."""
    gpu = _b200_rates()
    layers = _sample_transformer_block()
    frontier = compute_precision_pareto_frontier(layers, gpu)
    assert len(frontier) >= 5

    # Build a dense sorted grid of tolerances from tighter-than-fp64 to looser-than-fastest
    min_err = frontier[-1].error_upper_bound
    max_err = frontier[0].error_upper_bound
    tolerances = [
        min_err / 2,  # guaranteed UNSAT
        min_err,
        *[pt.error_upper_bound for pt in reversed(frontier)],
        max_err * 2,
    ]

    prev_lat: Fraction | None = None
    seen_feasible = False
    for tol in tolerances:
        res = solve_min_latency_for_error_tol(layers, gpu, tol, use_z3=False)
        if not res.feasible:
            assert not seen_feasible, "Once feasible, looser tolerances must remain feasible"
            assert res.infeasibility_certificate is not None
        else:
            seen_feasible = True
            assert res.latency_floor_s is not None
            assert res.error_upper_bound is not None
            assert res.error_upper_bound <= tol
            if prev_lat is not None:
                assert res.latency_floor_s <= prev_lat
            prev_lat = res.latency_floor_s


# ---------------------------------------------------------------------------
# 7. Exact Parity Between Pure-Python Branch-and-Bound and Z3 Optimize MILP
# ---------------------------------------------------------------------------


def test_branch_and_bound_and_z3_exact_parity_across_regimes() -> None:
    """Exact `Fraction` parity between `use_z3=False` and `use_z3=True` across tolerances & depths."""
    pytest.importorskip("z3")

    gpu = _b200_rates()
    layers = _sample_transformer_block()

    for rec_steps in (1, 3):
        frontier = compute_precision_pareto_frontier(
            layers, gpu, candidate_formats=DEFAULT_CANDIDATE_FORMATS, recurrent_steps=rec_steps
        )
        assert len(frontier) >= 4

        # Sample tight (UNSAT), boundary, intermediate mixed-precision, and loose tolerances
        probe_tols = [
            frontier[-1].error_upper_bound / 10,  # UNSAT
            frontier[-1].error_upper_bound,  # tightest feasible
            (frontier[0].error_upper_bound + frontier[-1].error_upper_bound) / 20,  # mixed-precision zone
            frontier[len(frontier) // 2].error_upper_bound,  # exact frontier midpoint
            frontier[0].error_upper_bound * 2,  # loosest / fastest safe
        ]
        for tol in probe_tols:
            res_bb = solve_min_latency_for_error_tol(
                layers, gpu, tol, recurrent_steps=rec_steps, use_z3=False
            )
            res_z3 = solve_min_latency_for_error_tol(
                layers, gpu, tol, recurrent_steps=rec_steps, use_z3=True
            )
            assert res_bb.feasible == res_z3.feasible
            if not res_bb.feasible:
                assert res_bb.infeasibility_certificate is not None
                assert res_z3.infeasibility_certificate is not None
                assert res_bb.infeasibility_certificate["cause"] == "error_floor_exceeds_tolerance"
                assert res_z3.infeasibility_certificate["cause"] == "error_floor_exceeds_tolerance"
                assert (
                    res_bb.infeasibility_certificate["min_achievable_error_rat"]
                    == res_z3.infeasibility_certificate["min_achievable_error_rat"]
                )
            else:
                # Exact rational equality on optimal latency AND lexicographic tie-broken error!
                assert res_bb.latency_floor_s == res_z3.latency_floor_s
                assert res_bb.error_upper_bound == res_z3.error_upper_bound
                assert res_bb.range_safe and res_z3.range_safe
                assert res_bb.error_upper_bound is not None and res_bb.error_upper_bound <= tol

                # Also verify optimality against the exact Pareto frontier
                feasible_pts = [p for p in frontier if p.error_upper_bound <= tol]
                assert res_bb.latency_floor_s == min(p.latency_floor_s for p in feasible_pts)


def test_mixed_precision_strictly_beats_uniform_precision_at_same_tolerance() -> None:
    """Demonstrates genuine mixed-precision advantage: low precision on heavy early layer +
    higher precision on lightweight contractive late layer is strictly faster than any uniform format."""
    gpu = _b200_rates()
    layers_flipped = [
        LayerErrorSpec(
            name="heavy_early",
            flops=2 * 1024 * 4096 * 4096,
            param_elements=4096 * 4096,
            act_elements=2 * 1024 * 4096,
            reduction_k=1024,
            lipschitz=Fraction(1, 1),
            condition_number=Fraction(1, 1),
            act_max_abs=Fraction(4, 1),
            act_min_sig=Fraction(1, 1),
        ),
        LayerErrorSpec(
            name="light_contractive_late",
            flops=2 * 64 * 512 * 512,
            param_elements=512 * 512,
            act_elements=2 * 64 * 512,
            reduction_k=512,
            lipschitz=Fraction(1, 1000),  # damps early error by 1000x!
            condition_number=Fraction(1, 1),
            act_max_abs=Fraction(4, 1),
            act_min_sig=Fraction(1, 1),
        ),
    ]
    # Pick tolerance eps_tol = 0.002:
    # - Uniform nvfp4 fails (late layer alone has error ~0.56 >> 0.002).
    # - Uniform bf16 fails (late layer error ~0.0079 > 0.002).
    # - Fastest feasible uniform format is fp16 (both layers fp16).
    # - Mixed precision puts heavy_early in nvfp4 (error 0.56 / 1000 = 0.00056) + light_late in fp16 (0.0010)!
    tol = Fraction(2, 1000)
    res_mixed = solve_min_latency_for_error_tol(layers_flipped, gpu, tol, use_z3=False)
    assert res_mixed.feasible and res_mixed.assignment is not None
    assert res_mixed.assignment[0] == "nvfp4"
    assert res_mixed.assignment[1] in ("fp16", "fp32", "tf32", "fp64")

    uniform_feasible_lats = []
    for f in DEFAULT_CANDIDATE_FORMATS:
        rep = analyze_graph_error_and_latency(layers_flipped, f, gpu)
        if rep.range_safe and rep.error_upper_bound is not None and rep.error_upper_bound <= tol:
            uniform_feasible_lats.append(rep.latency_floor_s)
    best_uniform_lat = min(uniform_feasible_lats)
    assert res_mixed.latency_floor_s is not None
    # Mixed precision is > 3x faster than the best feasible uniform precision!
    assert best_uniform_lat / res_mixed.latency_floor_s > Fraction(3, 1)


def test_unsat_certificate_when_no_format_is_range_safe() -> None:
    """UNSAT certificate fires cleanly when activation spikes exceed all allowed candidate formats."""
    gpu = _h100_rates()
    spike_layer = LayerErrorSpec(
        name="outlier_spike",
        flops=2 * 256 * 1024 * 1024,
        param_elements=1024 * 1024,
        act_elements=2 * 256 * 1024,
        reduction_k=1024,
        act_max_abs=Fraction(100_000, 1),  # overflows fp8_e4m3 (448), nvfp4 (2688), fp16 (65504)!
        act_min_sig=Fraction(1, 1),
    )
    restricted = ("fp8_e4m3", "nvfp4", "fp16")
    assert compute_precision_pareto_frontier([spike_layer], gpu, candidate_formats=restricted) == []

    res_bb = solve_min_latency_for_error_tol(
        [spike_layer], gpu, Fraction(10, 1), candidate_formats=restricted, use_z3=False
    )
    assert not res_bb.feasible
    assert res_bb.infeasibility_certificate is not None
    assert res_bb.infeasibility_certificate["cause"] == "no_range_safe_format_for_layer"
    assert "outlier_spike" in res_bb.infeasibility_certificate["unsafe_layers"]

    try:
        import z3 as _z3  # noqa: F401
    except ImportError:
        return
    res_z3 = solve_min_latency_for_error_tol(
        [spike_layer], gpu, Fraction(10, 1), candidate_formats=restricted, use_z3=True
    )
    assert not res_z3.feasible
    assert res_z3.infeasibility_certificate == res_bb.infeasibility_certificate


def test_format_rates_override_dict_assignment_zero_lipschitz_and_json_dicts() -> None:
    """Verify `format_rates` overrides, mapping assignments, `lipschitz=0`, and `to_dict()`."""
    import json

    gpu = DeviceRates(
        name="Custom-ASIC",
        BW=4.0e12,
        F=1000.0e12,
        F_fp32=100.0e12,
        format_rates=(("fp8", 3000.0e12),),
    )
    assert gpu.peak_flops("fp8_e4m3") == 3000.0e12
    assert gpu.peak_flops("fp8_e5m2") == 3000.0e12

    layers = [
        LayerErrorSpec(
            name="stage_a",
            flops=2 * 256 * 1024 * 1024,
            param_elements=1024 * 1024,
            act_elements=2 * 256 * 1024,
            reduction_k=1024,
            lipschitz=Fraction(0, 1),  # resets propagated error from earlier steps
        ),
        LayerErrorSpec(
            name="stage_b",
            flops=2 * 256 * 1024 * 1024,
            param_elements=1024 * 1024,
            act_elements=2 * 256 * 1024,
            reduction_k=1024,
            lipschitz=Fraction(1, 2),
        ),
    ]
    rep = analyze_graph_error_and_latency(
        layers,
        {"stage_a": "fp8_e4m3", "stage_b": "bf16"},
        gpu,
        recurrent_steps=4,
        initial_error=Fraction(1, 10),
    )
    assert rep.range_safe
    assert rep.block_lipschitz == 0
    assert rep.geom_factor == 1
    assert rep.recurrent_regime == "contractive"
    # Verify exact JSON serializability of report, frontier, and solve result
    frontier = compute_precision_pareto_frontier(layers, gpu, recurrent_steps=2)
    res = solve_min_latency_for_error_tol(
        layers, gpu, Fraction(1, 10), recurrent_steps=2, initial_error=Fraction(1, 100), use_z3=False
    )
    json.dumps(rep.to_dict())
    json.dumps([p.to_dict() for p in frontier])
    json.dumps(res.to_dict())

    try:
        import z3 as _z3  # noqa: F401
    except ImportError:
        return
    res_z3 = solve_min_latency_for_error_tol(
        layers, gpu, Fraction(1, 10), recurrent_steps=2, initial_error=Fraction(1, 100), use_z3=True
    )
    assert res_z3.feasible == res.feasible
    assert res_z3.latency_floor_s == res.latency_floor_s
    assert res_z3.error_upper_bound == res.error_upper_bound


def test_error_budget_witness_block_scaled_and_p5_interop() -> None:
    """Polish 2B: `to_error_budget_witness()` scales block-scaled `nvfp4`/`mxfp8` peak magnitudes
    by `chosen_scale` and passes Pillar 5 `emit_error_budget_cert` + `verify_certificate` cleanly."""
    gpu = _b200_rates()

    # Case 1: NVFP4 with act_max_abs=200 > max_normal=6, act_min_sig=40 (ratio 5 <= 6, scale=100/3)
    nv_layer = LayerErrorSpec(
        name="nvfp4_block",
        flops=2 * 512 * 1024 * 1024,
        param_elements=1024 * 1024,
        act_elements=2 * 512 * 1024,
        reduction_k=1024,
        act_max_abs=Fraction(200, 1),
        act_min_sig=Fraction(40, 1),
        weight_max_abs=Fraction(3, 1),
        weight_min_sig=Fraction(1, 1),
    )
    res_nv = solve_min_latency_for_error_tol(
        [nv_layer], gpu, Fraction(1, 1), candidate_formats=("nvfp4", "fp32"), use_z3=False
    )
    assert res_nv.feasible and res_nv.assignment == ("nvfp4",)
    w_nv = res_nv.to_error_budget_witness()
    achieved, tol, eff_peak, max_n = w_nv
    assert 0 <= achieved <= tol
    assert max_n == Fraction(6, 1)
    assert eff_peak == Fraction(6, 1)  # 200 / (100/3) == 6 <= 6!
    assert eff_peak <= max_n

    # Case 2: MXFP8 with act_max_abs=700 > max_normal=448 (E8M0 pow2 scale=2 -> eff_peak=350 <= 448)
    mx_layer = LayerErrorSpec(
        name="mxfp8_block",
        flops=2 * 512 * 1024 * 1024,
        param_elements=1024 * 1024,
        act_elements=2 * 512 * 1024,
        reduction_k=1024,
        act_max_abs=Fraction(700, 1),
        act_min_sig=Fraction(1, 1),
        weight_max_abs=Fraction(2, 1),
        weight_min_sig=Fraction(1, 1),
    )
    res_mx = solve_min_latency_for_error_tol(
        [mx_layer], gpu, Fraction(1, 2), candidate_formats=("mxfp8", "fp32"), use_z3=False
    )
    assert res_mx.feasible and res_mx.assignment == ("mxfp8",)
    assert res_mx.analysis is not None
    assert res_mx.analysis.layers[0].act_range_cert.chosen_scale == Fraction(2, 1)
    assert res_mx.analysis.layers[0].weight_range_cert.chosen_scale == Fraction(1, 128)
    w_mx = res_mx.to_error_budget_witness()
    assert w_mx.max_normal == Fraction(448, 1)
    assert w_mx.effective_peak_mag == Fraction(350, 1)  # 700 / 2 == 350 > 2/(1/128)=256, <= 448!
    assert 0 <= w_mx.achieved_eps <= w_mx.tol_eps

    # Case 3: Infeasible result raises cleanly
    res_unsat = solve_min_latency_for_error_tol(
        [nv_layer], gpu, Fraction(1, 10**20), candidate_formats=("nvfp4", "fp32"), use_z3=False
    )
    assert not res_unsat.feasible
    with pytest.raises(ValueError, match="infeasible"):
        res_unsat.to_error_budget_witness()

    # Direct Pillar 5 integration check (when certificates.py is present on branch)
    try:
        from proofline.graph.certificates import emit_error_budget_cert, verify_certificate
    except ImportError:
        return
    for w in (w_nv, w_mx):
        cert = emit_error_budget_cert(*w)
        vr = verify_certificate(cert)
        assert vr.verified, f"P5 verify_certificate rejected P2 witness: {vr}"


def test_z3_timeout_fallback_preserves_exact_optimality() -> None:
    """Polish 2A: `z3_timeout_ms` prevents Z3 hangs on huge-denominator expansive graphs
    by falling back cleanly to exact pure-Python Branch-and-Bound."""
    pytest.importorskip("z3")
    import time

    gpu = _b200_rates()
    # 6-layer expansive graph repeated K=10 steps (100+ digit exact rational coefficients)
    layers = [
        LayerErrorSpec(
            name=f"exp_layer_{i}",
            flops=2 * 256 * (512 + 128 * i) * 1024,
            param_elements=(512 + 128 * i) * 1024,
            act_elements=2 * 256 * (512 + 128 * i),
            reduction_k=1024,
            lipschitz=Fraction(13, 10),
            condition_number=Fraction(1 + (i % 3), 1),
            act_max_abs=Fraction(4, 1),
            act_min_sig=Fraction(1, 1),
        )
        for i in range(6)
    ]
    frontier = compute_precision_pareto_frontier(layers, gpu, recurrent_steps=10)
    assert len(frontier) >= 4
    tol = frontier[len(frontier) // 2].error_upper_bound

    res_bb = solve_min_latency_for_error_tol(layers, gpu, tol, recurrent_steps=10, use_z3=False)
    t0 = time.perf_counter()
    res_z3_bounded = solve_min_latency_for_error_tol(
        layers, gpu, tol, recurrent_steps=10, use_z3=True, z3_timeout_ms=50
    )
    elapsed = time.perf_counter() - t0

    assert elapsed < 3.0, f"Bounded Z3 solve took {elapsed:.2f}s (expected fast fallback)"
    assert res_z3_bounded.feasible == res_bb.feasible is True
    assert res_z3_bounded.latency_floor_s == res_bb.latency_floor_s
    assert res_z3_bounded.error_upper_bound == res_bb.error_upper_bound
    assert res_z3_bounded.solver in ("z3_optimize", "z3_timeout_fallback_branch_and_bound")


