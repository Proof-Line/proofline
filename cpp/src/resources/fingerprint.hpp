#pragma once

#include <bit>
#include <cstdint>
#include <string>
#include <string_view>

namespace proofline::resources::detail {

// Stable, order-independent revision tag for replay diagnostics, not a cache key.
// Encode lengths and binary64 fields explicitly to keep locale/ABI out of the ID.
class Fingerprint {
public:
    void
    append(std::string_view text) {
        word(text.size());
        for (const unsigned char c : text)
            byte(c);
    }

    void
    append(double x) {
        word(std::bit_cast<std::uint64_t>(x));
    }

    [[nodiscard]] std::string
    label(std::string_view prefix) const {
        return std::string(prefix) + std::to_string(value_);
    }

    void
    word(std::uint64_t bits) {
        for (int i = 0; i != 8; ++i) {
            byte(static_cast<std::uint8_t>(bits));
            bits >>= 8;
        }
    }

private:
    void
    byte(std::uint8_t octet) {
        value_ ^= octet;
        value_ *= 1099511628211ULL;
    }

    std::uint64_t value_{14695981039346656037ULL};
};

} // namespace proofline::resources::detail
