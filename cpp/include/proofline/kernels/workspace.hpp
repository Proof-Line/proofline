#pragma once

#include <algorithm>
#include <optional>
#include <stdexcept>

namespace proofline::kernels {

// Unknown physical capacity is +infinity at this boundary. In particular
// a caller's zero-byte allowance still admits a workspace-free protocol.
[[nodiscard]] inline double
workspace_limit(double physical_bytes, std::optional<double> max_workspace_bytes) {
    if (!(physical_bytes >= 0.) || (max_workspace_bytes && !(*max_workspace_bytes >= 0.)))
        throw std::invalid_argument("Workspace limits must be nonnegative byte counts");
    return max_workspace_bytes ? std::min(physical_bytes, *max_workspace_bytes) : physical_bytes;
}

} // namespace proofline::kernels
