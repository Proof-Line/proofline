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

void
test_fractional_launch_floor() {
    using namespace proofline::discovery;
    const std::vector<std::string> operands{"ab", "bc", "cd", "de", "ef", "fg", "gh"};
    const std::unordered_map<char, double>
        dims{{'a', 33}, {'b', 6}, {'c', 4}, {'d', 18}, {'e', 47}, {'f', 56}, {'g', 28}, {'h', 59}};
    // Every binary tree pays at least six dispatches. Adding the same
    // delay with different parentheses must not break that tie by one ulp.
    const Machine machine{4, 67e12, 3350e9, 1.234567e-6};
    const auto paths = contract(operands, "ah", dims, machine, true);
    const auto& best = paths[2];
    require(best.total.traffic == 42892 && best.total.work == 70744, "spurious latency win");
    const auto frontier = binary_frontier(operands, "ah", dims, machine);
    require(frontier.size() == 1, "dominated tree at identical launch cost");
    const auto& point = frontier.front();
    require(point.peak_live_bytes == 1648, "wrong peak at fractional launch floor");
    require(point.total.traffic == best.total.traffic, "frontier and DP disagree");
    const double floor = (machine.step_seconds * 1e6) * 6;
    require(best.total.wall_us == floor && point.total.wall_us == floor, "inconsistent time");
}

void
test_partitioned_memory_time() {
    using namespace proofline::discovery;
    const std::vector<std::string> terms{"a", "cdi", "jbi"};
    const std::unordered_map<char, double>
        dims{{'a', 19}, {'b', 4}, {'c', 8}, {'d', 8}, {'i', 3}, {'j', 3}};
    const Machine machine{4, 275e6, 15.3e6, 3.8e-6};
    const std::vector<double> widths{2, 2, 8};
    // Both steps bind on bandwidth. 434+312 and 684+62 bytes must be
    // charged identically, even when the four individual quotients round.
    const auto price = [&](std::size_t i, std::size_t j, std::size_t k) {
        return price_joins(terms, "j", dims, machine, widths, {{i, j, {}}, {3, k, {}}}).total;
    };
    const Cost first = price(0, 1, 2);
    const Cost second = price(1, 2, 0);
    require(first.traffic == 746 && second.traffic == 746, "expected equal byte demand");
    require(first.wall_us == second.wall_us, "partition changed bandwidth price");
    const auto paths = binary_frontier(terms, "j", dims, machine, widths);
    require(paths.size() == 1 && paths.front().total.work == 4722, "lost work tie-break");
    require(paths.front().total.wall_us == 746 / machine.bandwidth * 1e6, "memory total");
}

void
test_binary_frontier(proofline::discovery::Machine eager) {
    using namespace proofline::discovery;
    // The same lowest-traffic split can fit a smaller budget by computing
    // cd,de,ef first. Operand order at the root must still be ac,cf.
    const std::vector<std::string> operands{"ab", "bc", "cd", "de", "ef"};
    const std::unordered_map<char, double>
        schedule{{'a', 16}, {'b', 16}, {'c', 2}, {'d', 9}, {'e', 64}, {'f', 32}};
    const auto fixed = contract(operands, "af", schedule, eager, true)[2];
    const auto reordered = binary_frontier(operands, "af", schedule, eager);
    require(reordered.size() == 1, "dominated execution order");
    const auto& best = reordered.front();
    require(fixed.peak_live_bytes == 896 && best.peak_live_bytes == 768, "right branch first");
    require(best.total.traffic == fixed.total.traffic, "changed materialization");
    require(best.steps.front().lhs == 2 && best.steps.back().lhs == 7, "swapped operand roles");

    // Three different optima at three storage caps, at the same launch floor.
    const std::unordered_map<char, double>
        dims{{'a', 3}, {'b', 9}, {'c', 7}, {'d', 11}, {'e', 4}, {'f', 3}};
    const auto frontier = binary_frontier(operands, "af", dims, eager);
    require(frontier.size() == 3, "lost interior trade-off");
    for (std::size_t i = 0; i < frontier.size(); ++i) {
        const auto& path = frontier[i];
        require(path.peak_live_bytes == std::array{196, 216, 244}[i], "wrong storage cap");
        require(path.total.traffic == std::array{1488, 1456, 1416}[i], "wrong traffic");
        require(path.total.work == std::array{1288, 1176, 1234}[i], "wrong work");
        require(path.total.wall_us == 40, "wrong launch floor");
    }

    // With compute instead of dispatch binding, 1234 FLOP at 244 bytes
    // is dominated by 1176 FLOP at 216 bytes, despite lower traffic.
    const Machine compute{4, 1048576, 1e12, 0};
    const auto limited = binary_frontier(operands, "af", dims, compute);
    require(limited.size() == 2 && limited.back().total.work == 1176, "ignored hardware rates");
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
    // A first-encounter tie at the launch floor used to materialize the
    // four-axis outer product despite an equally fast, smaller two-step path.
    const std::unordered_map<char, double> small{{'i', 9}, {'j', 11}, {'k', 13}, {'l', 5}};
    const Machine eager{4, 1e14, 1e12, 1e-5};
    for (const bool exact : {true, false}) {
        const auto priced = contract({"ij", "jk", "kl"}, "il", small, eager, exact);
        const auto& choice = priced[2];
        require(choice.total.wall_us == priced[0].total.wall_us, "expected a dispatch tie");
        require(choice.total.traffic == 1848, "unnecessary traffic at the launch floor");
        require(choice.total.work == 2420, "unnecessary work at the launch floor");
        require(choice.intermediate_bytes == 220, "unexpected intermediate");
    }
    // Same binary tree, same launches, two execution orders. Producing
    // ac first keeps 40 bytes live during the 220 + 260 byte right branch.
    const auto branch = [&](const std::vector<Join>& joins) {
        return price_joins(
            {"ab", "bc", "cd", "de", "ef"},
            "af",
            {{'a', 2}, {'b', 3}, {'c', 5}, {'d', 7}, {'e', 11}, {'f', 13}},
            eager,
            {},
            joins
        );
    };
    const auto left = branch({{0, 1, {}}, {2, 3, {}}, {6, 4, {}}, {5, 7, {}}});
    const auto right = branch({{2, 3, {}}, {5, 4, {}}, {0, 1, {}}, {7, 6, {}}});
    require(left.total.traffic == right.total.traffic, "evaluation order changed traffic");
    require(left.intermediate_bytes == 260 && right.intermediate_bytes == 260, "largest factor");
    require(left.peak_live_bytes == 520 && left.peak_live_step == 2, "missing live sibling");
    require(right.peak_live_bytes == 480 && right.peak_live_step == 1, "late release");
    test_binary_frontier(eager);
    test_fractional_launch_floor();
    test_partitioned_memory_time();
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
