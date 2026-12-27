#pragma once

#include "proofline/occupancy.hpp"
#include <pybind11/pybind11.h>
#include <pybind11/stl.h>

#include <optional>

namespace proofline::bindings {

// Expose unknown separately from an empty domain. A finite caller cap is
// still usable with an unknown register model: evaluate() reports raw usage.
inline std::optional<occupancy::Count>
register_ceiling(
    const occupancy::Limits& limits,
    occupancy::Count warps,
    occupancy::Count resident_ctas,
    std::optional<occupancy::Count> max_quantized_registers
) {
    const occupancy::Count ceiling = occupancy::register_capacity(
        limits,
        warps,
        resident_ctas,
        max_quantized_registers.value_or(occupancy::unbounded_registers)
    );
    if (!limits.supported && !max_quantized_registers && ceiling == occupancy::unbounded_registers)
        return std::nullopt;
    return ceiling;
}

} // namespace proofline::bindings
