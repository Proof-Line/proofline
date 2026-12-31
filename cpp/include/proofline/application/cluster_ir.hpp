#pragma once

#include <proofline/application/serving_ir.hpp>
#include <proofline/fleet.hpp>

namespace proofline::application::cluster {

// Bind one semantic decoder and one device before varying rank count, network,
// workload, storage or tariff. All byte counts refer to the unsharded model.
// The physical system supplies the fabric and checkpoint tiers separately.
struct Projection {
    fleet::Model model;
    fleet::Device device;
    double backbone_bytes, expert_bytes, kv_per_token;
    std::string constraint_revision;
    double resident_extra_bytes{};

    [[nodiscard]] double
    vocabulary_delta() const {
        return backbone_bytes + expert_bytes + resident_extra_bytes
               - model.total_params * model.weight_bytes;
    }
};

[[nodiscard]] Projection project(
    const serving::Model& model,
    const resources::ConstraintIR& target,
    planning::deployment::Encoding encoding,
    double reserve_gib = 0.,
    double min_host_gbs = 0.
);
} // namespace proofline::application::cluster
