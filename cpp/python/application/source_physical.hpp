#pragma once

#include "application/source_report.hpp"

namespace proofline::bindings::source {

[[nodiscard]] inline std::span<const kernels::LaunchBucket>
launch_buckets(const transformation::graph_fusion::Launch& launch) {
    const auto& kernel = launch.kernel;
    if (kernel.implementation != transformation::graph_fusion::Implementation::Generated)
        return {};
    const auto& program = kernel.program;
    return program.matrix.stages ? program.matrix.buckets : program.vector_buckets;
}

[[nodiscard]] py::dict cost(const transformation::machine::Cost&);
[[nodiscard]] py::dict decision(const transformation::machine::Decision&);
[[nodiscard]] py::dict computations(const semantics::Computation&);
[[nodiscard]] py::list
standard_patterns(const std::vector<transformation::tensor_ir::StandardPattern>&);
[[nodiscard]] py::list gpu_choices(const std::vector<transformation::graph_fusion::Choice>&);
[[nodiscard]] std::string_view placement_status(transformation::deploy::PlacementResult::State);
[[nodiscard]] py::list placements(const std::vector<transformation::deploy::PlacementResult>&);
[[nodiscard]] py::list weight_choices(const transformation::deploy::frozen::Plans&);
[[nodiscard]] py::list product_plans(const transformation::products::Plans&);
[[nodiscard]] py::list row_choices(const transformation::deploy::tail::Plans&);
[[nodiscard]] py::list decode_choices(const transformation::deploy::decoding::Requests&);
[[nodiscard]] py::list training_choices(const transformation::train_memory::Plans&);
[[nodiscard]] py::list spatial_choices(const transformation::deploy::strips::Cuts&);

} // namespace proofline::bindings::source
