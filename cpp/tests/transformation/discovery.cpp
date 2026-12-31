#include "proofline/discovery.hpp"
#include "proofline/projection_lp.hpp"

#include <stdexcept>

namespace {
void
require(bool ok, const char* message) {
    if (!ok) {
        throw std::runtime_error(message);
    }
}
} // namespace

int
main() {
    using namespace proofline::discovery;
    const auto [x, y, objective, denominator] =
        projection_lp(3, {{0, 1}, {1, 2}, {0, 2}}, {1, 1, 1}, 10);
    require(objective == 3 && denominator == 2, "wrong triangle fractional cover");
    require(x == y && x == std::vector<std::int64_t>({1, 1, 1}), "wrong triangle dual witness");
    const Machine device{2, 1e14, 1e12, 1e-6};
    const std::unordered_map<char, double> dims{{'i', 3}, {'j', 1024}, {'k', 128}, {'l', 2}};
    const auto paths = contract({"ij", "jk", "kl"}, "li", dims, device, true);
    require(paths[1].total.work < paths[0].total.work, "missed chained contraction");
    require(paths[1].steps.back().output == "li", "final axis permutation lost");
    const auto diagonal = contract({"ii", "ij", "jk"}, "k", dims, device, true);
    require(diagonal[1].steps.front().cost.work == 3, "missing diagonal cost");
    const auto hyper = contract({"i", "i", "i"}, "", dims, device, false);
    require(hyper[2].total.work == 9, "shared index reduced too early");
    const auto replay = [&](const std::vector<Join>& joins) {
        return price_joins({"ij", "jk", "kl"}, "li", dims, device, {}, joins);
    };
    const auto swapped = replay({{2, 1, "lj"}, {3, 0, "li"}});
    require(swapped.steps[0].lhs == 2 && swapped.steps[0].rhs == 1, "lost operand order");
    require(swapped.steps[0].output == "lj", "lost intermediate layout");
    require(swapped.total.work == paths[1].total.work, "explicit work differs from DP");
    require(swapped.total.traffic == paths[1].total.traffic, "explicit traffic differs from DP");
    const auto direct = replay({{0, 1, {}}, {3, 2, {}}});
    require(direct.total.wall_us == paths[0].total.wall_us, "explicit price differs from fold");
    for (const std::vector<Join>& invalid : std::vector<std::vector<Join>>{
             {{1, 2, {}}},
             {{0, 0, {}}, {3, 2, {}}},
             {{3, 2, {}}, {0, 1, {}}},
             {{0, 1, {}}, {0, 2, {}}},
             {{0, 1, "ii"}, {3, 2, {}}},
             {{0, 1, "i"}, {3, 2, {}}},
             {{0, 1, {}}, {3, 2, "il"}},
         }) {
        try {
            replay(invalid);
            require(false, "malformed contraction order accepted");
        } catch (const std::invalid_argument&) {}
    }
    const auto retained =
        price_joins({"i", "i", "i"}, "", dims, device, {4, 2, 1}, {{0, 2, "i"}, {1, 3, ""}});
    require(retained.total.work == hyper[2].total.work, "lost multiply-referenced index");
    require(retained.total.traffic == 3 * (4 + 2 + 1 + 2 * 2) + 2, "mixed element widths");
    const auto tiles = balance_tiles({5, 1}, {5, 5}, {{0, 1}}, {6}, 3, 8, 1e-6);
    require(tiles[0] == 3 && tiles[1] == 3, "asymmetric tile split");
}
