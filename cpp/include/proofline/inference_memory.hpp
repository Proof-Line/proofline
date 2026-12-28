#pragma once

#include "proofline/inference.hpp"

#include <algorithm>
#include <cmath>
#include <cstdint>

namespace proofline::inference {

// Correct a uniform weight budget for vocabulary precision. A tied table
// occupies one allocation at the wider requested width. A zero embed width
// inherits the head for tied tables and the weight format otherwise.
[[nodiscard]] inline double
vocabulary_delta(double elements, bool tied, const Precision& precision) {
    const double head = elements * (precision.head_bytes - precision.weight_bytes);
    if (precision.embed_bytes <= 0.)
        return head;
    const double embedding = elements * (precision.embed_bytes - precision.weight_bytes);
    return tied ? std::max(head, embedding) : head + embedding;
}

// Probability of touching an expert at least once under independent per-token routing.
[[nodiscard]] inline double
fraction_read(double fraction, double tokens) {
    return tokens == 1 ? fraction : 1 - std::pow(1 - fraction, tokens);
}

// Reads use the previous cache; attention includes the token being generated.
// The compressed stream increases traffic, not the number of attention pairs.
struct Positions {
    double global, sliding;
    std::uint64_t window, sparse_budget, stride;

    [[nodiscard]] double
    weighted(double length) const {
        return global * length + sliding * std::min(length, static_cast<double>(window));
    }

    [[nodiscard]] double
    attention(double length) const {
        return sparse_budget ? std::min(length, static_cast<double>(sparse_budget)) : length;
    }

    [[nodiscard]] double
    reads(std::uint64_t length) const {
        return sparse_budget ? attention(length) + static_cast<double>(length / stride) : length;
    }
};

} // namespace proofline::inference
