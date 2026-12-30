#pragma once

#include <proofline/planning/deployment.hpp>
#include <proofline/resources/profile.hpp>

#include <string>

namespace proofline::resources {
class ConstraintIR;
}

namespace proofline::planning {
struct DecoderIR;
}

namespace proofline::planning::deployment {
// Format conventions come from the configuration snapshot. Rate and storage
// channels belong to R; precision choices projected to them belong to D.
struct Encoding {
    std::string format;
    std::string cache_format;
    std::string capability;
    bool weight_only;
    double activation_bytes;
    double group_metadata_bytes;
    double sparse_metadata_bytes;
    double unpack_cost;
    bool sparse_capable;
    Count group_size{};
    bool sparse{};
    bool explicit_cache{};
    std::string head_format{};
    std::string embed_format{};
    std::string non_expert_format{};

    // Keep serving policy, replace the layout selected by the weight format.
    void bind_layout(const resources::ConstraintIR& target);
    [[nodiscard]] double weight_bytes(double dense_bytes) const noexcept;
    [[nodiscard]] std::string effective_cache(bool bf16) const;
    [[nodiscard]] bool software(const resources::ResourceProfile& profile) const;
    [[nodiscard]] double tensor_rate(const resources::ResourceProfile& profile) const;
    [[nodiscard]] Offer offer(
        const resources::ResourceProfile& profile,
        Count devices,
        double hourly_usd,
        double reserve_gib
    ) const;
};

// Physical layouts come exclusively from this target. The optional decoder
// supplies unquantized output/input table hints below 16-bit weight precision.
[[nodiscard]] Encoding resolve_encoding(
    const resources::ConstraintIR& target,
    Encoding encoding,
    const DecoderIR* decoder = nullptr
);

[[nodiscard]] Offer target_offer(
    const resources::ConstraintIR& target,
    Encoding encoding,
    Count devices,
    double hourly_usd,
    double reserve_gib,
    const DecoderIR* decoder = nullptr
);

// Compare one scenario across alternative formats in caller order. Explicit
// references let callers use a named BF16 baseline or a selected alternative.
struct Generation {
    inference::Estimate estimate;
    bool fits_vram;
    double decode_speedup;
    double end_to_end_speedup;
};

[[nodiscard]] std::vector<Generation> compare_encodings(
    const inference::Architecture& model,
    const inference::Coefficients& costs,
    const inference::Request& request,
    Count batch,
    std::span<const Offer> offers,
    std::size_t baseline
);
} // namespace proofline::planning::deployment
