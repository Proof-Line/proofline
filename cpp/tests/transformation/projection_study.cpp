#include "proofline/transformation/projection_study.hpp"

#include <cassert>
#include <cmath>

using namespace proofline::transformation::projection;

int
main() {
    const Target gpu{{2, 1e15, 3e12, 1e-6}, {16384, 131072, 16777216}};
    const Search policy{2000, 3, 8, 1e-6, 10};
    const Problem gemm{{"mk", "kn"}, "mn", {{'m', 4096}, {'n', 4096}, {'k', 4096}}, ""};
    const auto sized = analyze(gemm, gpu, policy);
    assert(sized.study.paths && sized.certificates.size() == 4);
    const auto& witness = sized.certificates.front();
    assert(2 * witness.objective == 3 * witness.denominator);
    assert(sized.study.levels[1].minimum_io > sized.study.compulsory);
    assert(sized.study.paths->at(1).total.work == sized.study.work);
    const std::array<double, 2> widths{2., 0.75};
    const auto packed = analyze(gemm, gpu, policy, widths);
    assert(packed.study.compulsory == 4096. * 4096 * 4.75);
    assert(packed.study.paths->at(2).total.traffic == packed.study.compulsory);
    assert(packed.study.levels[1].minimum_io < sized.study.levels[1].minimum_io);
    Problem skinny = gemm;
    skinny.dimensions['k'] = 16;
    const auto small = analyze(skinny, gpu, policy);
    assert(small.study.levels[1].minimum_io == small.study.compulsory);
    assert(small.study.levels[1].tiles[0] == small.study.levels[1].tiles[2]);
    skinny.atomic = "mkn";
    const auto indivisible = analyze(skinny, gpu, {2000, 3, 8, 1e-6, std::nullopt});
    assert(indivisible.certificates.empty() && !indivisible.study.paths);
    assert(indivisible.study.levels.front().atomic_exceeds);
    assert(indivisible.study.levels.front().minimum_io == indivisible.study.compulsory);
    const Problem repeated{{"ii", "ij"}, "j", {{'i', 8}, {'j', 4}}, "i"};
    const auto diagonal = analyze(repeated, gpu, policy);
    assert(diagonal.study.free_axes == "j");
    assert(diagonal.study.compulsory == 2 * (64 + 32 + 4));

    // Track A: Optimal segment budget S* = 2M / (alpha - 1) delivers ~1.414x lift on GEMM (alpha = 3/2)
    // vs legacy fixed S = M (LoomisWhitneyGEMM.lean `hbl_optimal_segment_lift_gemm`).
    const double words_l1 = 131072. / 2.;
    const double old_s_eq_m_io = 2. * words_l1 * (std::pow(4096., 3.) / std::pow(words_l1, 1.5) - 1.);
    assert(sized.study.levels[1].minimum_io > 1.41 * old_s_eq_m_io);
}
