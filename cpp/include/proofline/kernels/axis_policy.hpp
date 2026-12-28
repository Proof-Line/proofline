#pragma once

namespace proofline::kernels {
// The catalogue supplies the default axis constructors. Legacy selects
// the archived explicit lists for reproducing historical comparisons.
enum class AxisPolicy { Catalog, Legacy };
} // namespace proofline::kernels
