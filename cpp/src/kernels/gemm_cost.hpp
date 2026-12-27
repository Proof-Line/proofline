#pragma once

#include <proofline/schedule.hpp>

namespace proofline::schedule::gemm {

// Keep the installed uniform Gemm contract intact. Expand to operand-level
// traffic once at entry, before applying traversal or Split-K ownership.
struct Problem : Gemm {
    GemmWidths bytes;

    explicit Problem(const Gemm& value)
        : Gemm(value),
          bytes{element_bytes, element_bytes, element_bytes} {}

    Problem(const Gemm& value, GemmWidths layout)
        : Gemm(value),
          bytes(layout) {}

    [[nodiscard]] double
    panel(Count m, Count n) const {
        return m * bytes.left + n * bytes.right;
    }
};

Reference reference(const Problem&, const Machine&, Count, Count);
Search search(const Problem&, const Machine&, const Domain&, std::size_t, WarpLimit, GemmWidths);

struct Grid {
    Count ctas;
    double tail;
    Reuse reuse;
    double reads;
    double dram;
};

// All splits of a fixed CTA launch share the same residency and issue
// model. Allocate it once; only grid utilization and fixup traffic vary.
struct Launch {
    Count registers;
    Count resident;
    Count next_cliff;
    double smem;
    double tmem;
    double occupancy;
    std::string_view limiter;
    double ratio;
    bool sufficient;
    double bandwidth;
    double compute;
    double tail;
    double sequential_loads{}; // seconds along a synchronous strip dependency chain
};

struct Winner {
    Candidate row;
    std::size_t index;
};

// A Split-K rectangle covers grid×iterations useful panel steps. Compare
// the padded size in exactly the same order used by its price.
inline double
split_cost(Count waves, Count steps) {
    return double(waves) * steps;
}

enum class WaveModel { Archived, Balanced };

Grid grid(const Problem&, const Machine&, const Domain&, const Block&);
Launch launch(
    const Problem&,
    const Machine&,
    const Domain&,
    const Block&,
    const InnerTile&,
    const Strategy&,
    const Grid&,
    Count iterations,
    const occupancy::Result&,
    double smem,
    double tmem
);
Candidate price(
    const Problem&,
    const Machine&,
    const Domain&,
    const Grid&,
    const Tile&,
    Count iterations,
    const Partitions&,
    const Launch&,
    WaveModel model = WaveModel::Balanced
);
bool better(const Candidate&, const Candidate&, const std::vector<Metric>&);
void shortlist(Search&, std::vector<Winner>&, std::size_t k, const std::vector<Metric>&);
void reject(Search&, const Domain&, const Tile&, Count regs, double smem, std::string_view bucket);

} // namespace proofline::schedule::gemm
