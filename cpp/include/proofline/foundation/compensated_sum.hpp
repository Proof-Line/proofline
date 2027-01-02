#pragma once

#include <cmath>

namespace proofline::foundation {
// Neumaier summation for finite terms. Merge both parts of a partial sum:
// value() may round away a correction still significant to the parent.
class CompensatedSum {
    double main{};
    double residue{};

public:
    void
    add(double x) noexcept {
        const double next = main + x;
        residue += std::abs(main) >= std::abs(x) ? (main - next) + x : (x - next) + main;
        main = next;
    }

    void
    add(CompensatedSum other) noexcept {
        add(other.main);
        add(other.residue);
    }

    [[nodiscard]] double
    value() const noexcept {
        return main + residue;
    }
};
} // namespace proofline::foundation
