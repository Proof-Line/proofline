#pragma once

#include <array>
#include <cstddef>
#include <optional>
#include <span>
#include <string>
#include <unordered_map>
#include <vector>

namespace proofline::discovery {
struct Machine {
    double element_bytes;
    double throughput;
    double bandwidth;
    double step_seconds;
};

struct Cost {
    double work{};
    double traffic{};
    double wall_us{};
};

// Operands have IDs [0,n); the output of step i has ID n+i.
struct Step {
    std::size_t lhs;
    std::optional<std::size_t> rhs;
    std::string output;
    Cost cost;
    double temporary_bytes{};        // Materialized factor, excluding output and its final view.
    std::size_t modeled_launches{1}; // Target demand, not a count of emitted library calls.
};

struct Path {
    std::vector<Step> steps;
    Cost total;
    double intermediate_bytes{}; // Largest single temporary (legacy metric).
    int width{};
    double peak_live_bytes{}; // Simultaneous logical temporaries, not library workspace.
    std::optional<std::size_t> peak_live_step;
};

// Returns the left fold, least arithmetic, and least latency paths. The caller
// selects exhaustive subset DP vs pairwise greedy according to its work budget.
std::array<Path, 3> contract(
    const std::vector<std::string>& operands,
    const std::string& output,
    const std::unordered_map<char, double>& dimensions,
    Machine machine,
    bool exact
);

// Stored operands can differ in width. Intermediate tensors and the
// output use Machine::element_bytes. One entry per read, even for aliases.
std::array<Path, 3> contract_with_widths(
    const std::vector<std::string>& operands,
    const std::string& output,
    const std::unordered_map<char, double>& dimensions,
    Machine machine,
    bool exact,
    std::span<const double> operand_bytes
);

// A complete binary plan over the same stable IDs. Optional output orders
// may permute live intermediate axes, never introduce or discard an axis.
struct Join {
    std::size_t lhs;
    std::size_t rhs;
    std::optional<std::string> output;
};

Path price_joins(
    const std::vector<std::string>& operands,
    const std::string& output,
    const std::unordered_map<char, double>& dimensions,
    Machine machine,
    const std::vector<double>& operand_bytes,
    const std::vector<Join>& joins
);

// Nondominated logical peak vs (time, traffic, work) in increasing peak
// order. All binary splits, both depth-first schedules, no unary preprocessing.
// As for exact contract(), callers must bound the operand count before use.
std::vector<Path> binary_frontier(
    const std::vector<std::string>& operands,
    const std::string& output,
    const std::unordered_map<char, double>& dimensions,
    Machine machine,
    std::span<const double> operand_bytes = {}
);

// Balance an optimal log-tile vector while respecting projected memory budgets.
std::vector<double> balance_tiles(
    std::vector<double> tiles,
    const std::vector<double>& limits,
    const std::vector<std::vector<std::size_t>>& projections,
    const std::vector<double>& budgets,
    std::size_t fill_rounds,
    std::size_t balance_rounds,
    double tolerance
);
} // namespace proofline::discovery
