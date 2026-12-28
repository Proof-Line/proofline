#pragma once

#include <proofline/schedule.hpp>

namespace proofline::kernels {

// Binary index layouts grow from a lowering's smallest legal tile. Keep
// the first masked tile covering a finite demand; zero means shape-open.
[[nodiscard]] std::vector<occupancy::Count>
bounded_doublings(occupancy::Count minimum, occupancy::Count demand, occupancy::Count capacity);
[[nodiscard]] occupancy::Count dot_grain(occupancy::Count atom, occupancy::Count minimum = 16);

struct ProductLayout {
    double left_bytes;
    double right_bytes;
    schedule::RegisterCosts registers;
    occupancy::Count barrier_bytes{};
    bool tmem{};
    double tmem_per_sm{};
    // A layout exchange after the main loop can reuse the panels' storage.
    // Set to the bytes per output element moved via shared memory, or zero.
    double exchange_bytes{};
};

struct ProductPanel {
    occupancy::Count m, n, k;
    occupancy::Count padding{};
};

struct ProductWindow {
    occupancy::Count registers; // raw words/thread, before allocator rounding
    occupancy::Count register_limit;
    double stage_bytes;
    double exchange_bytes;
    double tmem_bytes;
    occupancy::Count storage_stages; // shared-memory bound alone
    occupancy::Count max_stages;     // zero if any other resource is exhausted

    [[nodiscard]] double shared_bytes(occupancy::Count stages) const noexcept;
};

// Invert one CTA's allocation. Query shape, binary vs. instruction-aligned
// axes and the number of useful pipeline steps belong to the lowering.
class ProductSpace {
public:
    ProductSpace(
        occupancy::Limits limits,
        ProductLayout layout,
        occupancy::Count resident_ctas = 1
    );

    [[nodiscard]] const occupancy::Capacity&
    capacity() const noexcept {
        return capacity_;
    }

    [[nodiscard]] occupancy::Count max_rows(occupancy::Count columns, occupancy::Count depth) const;
    [[nodiscard]] occupancy::Count max_columns(occupancy::Count rows, occupancy::Count depth) const;
    [[nodiscard]] occupancy::Count max_depth(occupancy::Count rows, occupancy::Count columns) const;
    // Largest register-admissible K for a non-specialized team. The caller
    // can reuse its raw grant across all panels; intersect with max_depth()
    // separately for staging, exchange and tensor-memory constraints.
    [[nodiscard]] occupancy::Count register_depth(
        occupancy::Count rows,
        occupancy::Count columns,
        occupancy::Count warps,
        occupancy::Count raw_grant
    ) const;
    [[nodiscard]] ProductWindow window(
        ProductPanel panel,
        occupancy::Count warps,
        bool specialized = false,
        occupancy::Count max_registers = occupancy::unbounded_registers
    ) const;

private:
    occupancy::Limits limits_;
    ProductLayout layout_;
    occupancy::Count resident_;
    occupancy::Capacity capacity_;
};

} // namespace proofline::kernels
