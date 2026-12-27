#include <proofline/kernels/product_space.hpp>

#include <algorithm>
#include <cmath>
#include <limits>
#include <stdexcept>

namespace proofline::kernels {
namespace {
using occupancy::Count;
constexpr Count largest = std::numeric_limits<Count>::max();

Count
extent(double bound, const auto& fits) {
    // Fractionally packed operands can land exactly on a byte boundary
    // even when division rounds just below it. The forward byte equation
    // decides membership on that boundary, in the same order as window().
    const Count value = bound <= 0.               ? 0
                        : bound < double(largest) ? static_cast<Count>(bound)
                                                  : largest;
    if (value < largest && fits(value + 1))
        return value + 1;
    if (value && !fits(value))
        return value - 1;
    return value;
}

Count
edge(
    double fixed_bytes,
    double variable_bytes,
    Count fixed,
    Count depth,
    double available,
    const ProductLayout& layout,
    Count resident
) {
    if (depth <= 0 || fixed <= 0)
        throw std::invalid_argument("Product panel edges must be positive");
    const double panels = (available - layout.barrier_bytes) / depth;
    double bound = (panels - fixed * fixed_bytes) / variable_bytes;
    if (layout.exchange_bytes > 0.)
        bound = std::min(bound, available / (fixed * layout.exchange_bytes));
    if (layout.tmem)
        bound = std::min(bound, layout.tmem_per_sm / (double(resident) * fixed * sizeof(float)));
    return extent(bound, [&](Count variable) {
        const double row = fixed * fixed_bytes + variable * variable_bytes;
        const double area = double(fixed) * variable;
        return row * depth + layout.barrier_bytes <= available
               && area * layout.exchange_bytes <= available
               && (!layout.tmem || area * sizeof(float) * resident <= layout.tmem_per_sm);
    });
}
} // namespace

std::vector<Count>
bounded_doublings(Count minimum, Count demand, Count capacity) {
    if (minimum <= 0 || demand < 0)
        throw std::invalid_argument("Expected a positive grain and nonnegative product demand");
    std::vector<Count> result;
    for (Count value = minimum; value <= capacity; value *= 2) {
        result.push_back(value);
        if ((demand && value >= demand) || value > capacity / 2)
            break;
    }
    return result;
}

Count
dot_grain(Count atom, Count minimum) {
    if (atom <= 0 || minimum <= 0)
        throw std::invalid_argument("Expected positive dot atom and minimum");
    while (atom < minimum) {
        if (atom > largest / 2)
            throw std::overflow_error("Dot grain exceeds the native tile size");
        atom *= 2;
    }
    return atom;
}

double
ProductWindow::shared_bytes(Count stages) const noexcept {
    return std::max(exchange_bytes, stage_bytes * stages);
}

ProductSpace::ProductSpace(occupancy::Limits limits, ProductLayout layout, Count resident_ctas)
    : limits_(limits),
      layout_(layout),
      resident_(resident_ctas),
      capacity_(occupancy::capacity(limits, resident_ctas)) {
    if (!(layout.left_bytes > 0. && layout.right_bytes > 0. && layout.exchange_bytes >= 0.)
        || layout.barrier_bytes < 0
        || layout.registers.fragment_k < 0)
        throw std::invalid_argument("Invalid product storage layout");
}

Count
ProductSpace::max_rows(Count columns, Count depth) const {
    return edge(
        layout_.right_bytes,
        layout_.left_bytes,
        columns,
        depth,
        capacity_.shared_bytes,
        layout_,
        resident_
    );
}

Count
ProductSpace::max_columns(Count rows, Count depth) const {
    return edge(
        layout_.left_bytes,
        layout_.right_bytes,
        rows,
        depth,
        capacity_.shared_bytes,
        layout_,
        resident_
    );
}

Count
ProductSpace::max_depth(Count rows, Count columns) const {
    if (rows <= 0 || columns <= 0)
        throw std::invalid_argument("Product panel edges must be positive");
    const double area = double(rows) * columns;
    if (area * layout_.exchange_bytes > capacity_.shared_bytes
        || (layout_.tmem && area * sizeof(float) * resident_ > layout_.tmem_per_sm))
        return 0;
    const double row = rows * layout_.left_bytes + columns * layout_.right_bytes;
    return extent((capacity_.shared_bytes - layout_.barrier_bytes) / row, [&](Count depth) {
        return row * depth + layout_.barrier_bytes <= capacity_.shared_bytes;
    });
}

Count
ProductSpace::register_depth(Count rows, Count columns, Count warps, Count raw_grant) const {
    if (rows <= 0 || columns <= 0 || warps <= 0)
        throw std::invalid_argument("Invalid product panel or warp team");
    const auto& costs = layout_.registers;
    if (layout_.tmem)
        return costs.tmem > 0 && costs.tmem <= raw_grant ? largest : 0;
    const double threads = double(warps) * limits_.warp_size;
    const double available = raw_grant - std::ceil(double(rows) * columns / threads) - costs.base;
    if (available < 0.)
        return 0;
    if (costs.fragment_k == 0)
        return largest;
    const double row = rows * layout_.left_bytes + columns * layout_.right_bytes;
    const double bytes_per_word = threads * sizeof(float);
    const auto fits = [&](Count k) { return std::ceil(row * k / bytes_per_word) <= available; };
    // A capped fragment that fits at saturation imposes no K ceiling.
    if (fits(costs.fragment_k))
        return largest;
    return extent(available * bytes_per_word / row, fits);
}

ProductWindow
ProductSpace::window(ProductPanel panel, Count warps, bool specialized, Count max_registers) const {
    if (panel.m <= 0 || panel.n <= 0 || panel.k <= 0 || panel.padding < 0 || warps <= 0)
        throw std::invalid_argument("Invalid product panel or warp team");
    const auto& costs = layout_.registers;
    const double area = double(panel.m) * panel.n;
    const double row = panel.m * layout_.left_bytes + panel.n * layout_.right_bytes;
    const double stage = row * (double(panel.k) + panel.padding) + layout_.barrier_bytes;
    const double exchange = area * layout_.exchange_bytes;
    const double tmem = layout_.tmem ? area * sizeof(float) : 0.;
    const Count storage =
        exchange <= capacity_.shared_bytes
            ? extent(
                  capacity_.shared_bytes / stage,
                  [&](Count stages) { return stage * stages <= capacity_.shared_bytes; }
              )
            : 0;
    const Count consumers = warps - (specialized ? costs.producer_warps : 0);
    const Count budget = occupancy::register_capacity(limits_, warps, resident_, max_registers);
    Count registers = 0;
    if (consumers > 0) {
        if (layout_.tmem) {
            registers = specialized ? costs.specialized_tmem : costs.tmem;
        } else {
            const double threads = double(consumers) * limits_.warp_size;
            const double fragment = row * std::min(panel.k, costs.fragment_k);
            const double demand = std::ceil(area / threads)
                                  + std::ceil(fragment / (threads * sizeof(float)))
                                  + (specialized ? costs.specialized : costs.base);
            if (!(demand > 0 && demand < double(largest)))
                throw std::overflow_error("Product register demand exceeds the native range");
            registers = static_cast<Count>(demand);
        }
    }
    const bool fits = registers > 0
                      && registers <= budget
                      && (!layout_.tmem || tmem * resident_ <= layout_.tmem_per_sm);
    return {registers, budget, stage, exchange, tmem, storage, fits ? storage : 0};
}
} // namespace proofline::kernels
