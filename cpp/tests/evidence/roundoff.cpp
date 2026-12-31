#include "proofline/evidence/roundoff.hpp"
#include "../../src/evidence/roundoff/arithmetic.hpp"

#include <cassert>
#include <cmath>

int
main() {
    using namespace proofline::evidence::roundoff;
    constexpr double tiny = std::numeric_limits<double>::denorm_min();
    constexpr double huge = std::numeric_limits<double>::max();
    const Interval sub = multiply(tiny, .5);
    assert(sub.lo == 0. && sub.hi == tiny);
    const Interval fused = proofline::evidence::roundoff::fma(1. + 0x1p-27, 1. - 0x1p-27, -1.);
    assert(fused.lo == -0x1p-54 && fused.hi == -0x1p-54);
    const Difference residual = margin(tiny, huge, huge, 0., huge, huge);
    assert(residual.sign == 1 && residual.value == tiny);
    const Difference underflow = margin(0., 0., 0., 0., tiny, .5);
    assert(underflow.sign == -1 && underflow.value == 0. && std::signbit(underflow.value));
    assert(accumulation_factor(2, 0x1p-53) == std::nextafter(0x1p-52, 1.));

    const Format fp32 = Format::binary32();
    const Format fp16{"fp16", 11, -14, 65504.};
    const Format bf16{"bf16", 8, -126, 3.3895313892515355e38};
    const Format fp64{"fp64", 53, -1022, huge};
    const Study dot = estimate({Pattern::Gemm, fp64, fp64, 2, 1.});
    assert(dot.output.envelope()->absolute > 0x1p-51);
    assert(dot.output.envelope()->relative == 0.);
    const Study identity = estimate({Pattern::Reduction, fp32, fp32, 1, 1.});
    assert(assess(identity.output, Equal{}).verdict == Verdict::Proved);
    const Study overflow = estimate({Pattern::Gemm, fp16, fp16, 10000000000ULL, 1.});
    assert(overflow.output.failure()->may_overflow && !overflow.output.failure()->proved_invalid);
    assert(assess(overflow.output, Equal{}).verdict == Verdict::Unproved);

    // Allclose margins must be exact at both ends, including values
    // impossible to distinguish by adding a subnormal to one.
    const Bound at_one{"fp64", Envelope{1., 1., tiny, 1.}};
    const Assessment miss = assess(at_one, AllClose{0., 1.});
    assert(miss.verdict == Verdict::Unproved && miss.margin == -tiny);
    assert(assess(at_one, Scaled{tiny, 1., 1.}).verdict == Verdict::Proved);
    const Bound crossing{"fp64", Envelope{-1., 1., tiny, 0.}};
    assert(assess(crossing, AllClose{0., 1.}).verdict == Verdict::Unproved);

    const SplitAttentionBounds partials = split_attention({64, 128, 6., true, .125});
    assert(partials.score.envelope()->hi == 576.);
    assert(partials.output.dtype == "fp32" && partials.lse.dtype == "fp32");
    assert(
        partials.lse.envelope()->absolute == partials.score.envelope()->error() + 68. * fp32.unit()
    );
    assert(partials.lse.envelope()->absolute > 128. * fp32.unit() * 576.);
    const Bound merged = merge_attention(partials, 64, bf16, true);
    assert(merged.envelope() && merged.dtype == "bf16");
    assert(merged.envelope()->lo == -6. && merged.envelope()->hi == 6.);
    assert(merged.envelope()->error() >= partials.output.envelope()->error());
    const Study zero = estimate({Pattern::FlashAttention, fp32, fp32, 64, 6., false, 1, 128, 0.});
    assert(zero.trace.front().result.envelope()->hi == 0.);
    for (const Pattern kind :
         {Pattern::Rope,
          Pattern::Conv2d,
          Pattern::LayerNorm,
          Pattern::OnlineSoftmax,
          Pattern::LseReduce,
          Pattern::Elementwise}) {
        const Study result = estimate({kind, bf16, fp32, 8, .01, false, 2});
        assert(result.output.envelope() && result.output.dtype == "bf16");
        assert(result.trace.back().name == "cvt_out_bf16");
        assert(result.trace[result.trace.size() - 2].name == "atomic_add_x2");
    }

    // Regression 1: FlashAttention PV cast p.to(v.dtype) must propagate FP16 narrowing error.
    // Counterexample: n_kv=2, d_head=16, |x|<=1, scale=1 -> actual FP16 PV replay error 9.173e-5.
    const Study fa_fp16 = estimate({Pattern::FlashAttention, fp16, fp32, 2, 1., false, 1, 16, 1.});
    assert(fa_fp16.output.envelope());
    assert(fa_fp16.output.envelope()->error() > 9.1731272e-5);
    assert(assess(fa_fp16.output, AllClose{2e-5, 5e-4}).verdict == Verdict::Unproved);
    bool saw_pv_cast = false;
    for (const Step& st : fa_fp16.trace)
        if (st.name == "cvt_pv_fp16")
            saw_pv_cast = true;
    assert(saw_pv_cast);

    // Regression 2: Unscaled QK^T overflow before * scale must never certify finite.
    const Study qk_ovf =
        estimate({Pattern::FlashAttention, fp32, fp32, 2, std::ldexp(1., 62), false, 1, 32, std::ldexp(1., -125)});
    assert(qk_ovf.output.failure() && qk_ovf.output.failure()->may_overflow);
    const Study qk_ok =
        estimate({Pattern::FlashAttention, fp32, fp32, 2, std::ldexp(1., 60), false, 1, 32, std::ldexp(1., -125)});
    assert(qk_ok.output.envelope() && std::abs(qk_ok.trace.front().result.envelope()->hi - 1.) < 1e-12);

    // Regression 3: Distinct custom formats sharing a name must still apply narrowing & overflow checks.
    const Format custom_acc{"same_name", 24, -126, fp32.maximum};
    const Format custom_out{"same_name", 11, -14, 65504.};
    const Study same_name_ovf = estimate({Pattern::Reduction, custom_out, custom_acc, 1, 70000.});
    assert(same_name_ovf.output.failure() && same_name_ovf.output.failure()->may_overflow);
}
