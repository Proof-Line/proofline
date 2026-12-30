#include <proofline/liveness.hpp>
#include <proofline/topology.hpp>

#include <algorithm>
#include <cmath>
#include <stdexcept>

namespace proofline::liveness {
namespace {
void
require_bytes(double value) {
    if (!std::isfinite(value) || value < 0.0) {
        throw std::invalid_argument("liveness requires finite nonnegative byte counts");
    }
}
} // namespace

Peak
peak_live(std::span<const Allocation> nodes, graph::Boundary boundary) {
    require_bytes(boundary.inputs);
    require_bytes(boundary.outputs);
    require_bytes(boundary.parameters);
    const topology::Order graph_order = topology::resolve(nodes);
    const std::size_t n = nodes.size();
    std::vector<std::size_t> last_use(n, n);
    std::size_t last_input_use = n;
    for (std::size_t time = 0; time < n; ++time) {
        const std::size_t node = graph_order.order[time];
        if (nodes[node].consumes_inputs) {
            last_input_use = time;
        }
        for (const std::size_t parent : graph_order.parents[node]) {
            last_use[parent] = time;
        }
    }

    // One expiration per allocation, even for repeated operands such as x*x.
    std::vector<double> expires(n, 0.0);
    if (last_input_use != n) {
        expires[last_input_use] = boundary.inputs;
    }
    for (std::size_t i = 0; i < n; ++i) {
        require_bytes(nodes[i].bytes);
        if (!nodes[i].retained && last_use[i] != n) {
            expires[last_use[i]] += nodes[i].bytes;
        }
    }
    double live = boundary.inputs;
    Peak peak{live + boundary.outputs, std::nullopt};
    for (std::size_t time = 0; time < n; ++time) {
        const Allocation& node = nodes[graph_order.order[time]];
        live += node.bytes;
        if (live > peak.bytes) {
            peak = {live, node.id};
        }
        live = std::max(0.0, live - expires[time]);
    }
    peak.bytes += boundary.parameters;
    return peak;
}

double
min_cut_liveness_lb(std::span<const Allocation> nodes, graph::Boundary boundary) {
    require_bytes(boundary.inputs);
    require_bytes(boundary.outputs);
    require_bytes(boundary.parameters);
    const topology::Order graph_order = topology::resolve(nodes);
    const std::size_t n = nodes.size();
    double lb = boundary.inputs + boundary.outputs;
    for (std::size_t i = 0; i < n; ++i) {
        require_bytes(nodes[i].bytes);
        double step_live = nodes[i].bytes + (nodes[i].consumes_inputs ? boundary.inputs : 0.0);
        // Deduplicate repeated parent edges (e.g. x * x) so each parent tensor is counted once.
        std::vector<std::size_t> unique_parents = graph_order.parents[i];
        std::ranges::sort(unique_parents);
        unique_parents.erase(std::ranges::unique(unique_parents).begin(), unique_parents.end());
        for (const std::size_t p : unique_parents) {
            step_live += nodes[p].bytes;
        }
        lb = std::max(lb, step_live);
    }
    return lb + boundary.parameters;
}
} // namespace proofline::liveness
