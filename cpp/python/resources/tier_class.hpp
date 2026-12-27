#pragma once

#include <proofline/resources/memory_tier.hpp>

#include <iterator>
#include <stdexcept>
#include <string_view>

namespace proofline::bindings {
inline constexpr std::string_view
    tier_names[]{"on_chip_local", "shared_cache", "main_memory", "host_interconnect"};

[[nodiscard]] inline std::string_view
tier_name(resources::TierClass type) {
    const auto index = static_cast<std::size_t>(type);
    if (index >= std::size(tier_names))
        throw std::invalid_argument("Unknown memory tier class");
    return tier_names[index];
}

[[nodiscard]] inline resources::TierClass
tier_class(std::string_view value) {
    for (std::size_t i = 0; i < std::size(tier_names); ++i)
        if (tier_names[i] == value)
            return static_cast<resources::TierClass>(i);
    throw std::invalid_argument("Unknown memory_tiers tier_class: " + std::string(value));
}

} // namespace proofline::bindings
