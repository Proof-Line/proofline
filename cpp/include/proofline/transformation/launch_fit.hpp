#pragma once

#include "proofline/kernels/emission.hpp"
#include "proofline/transformation/machine_plan.hpp"

namespace proofline::transformation {

// Specialize a fresh emitter template before pricing. Every bucket in the
// returned program satisfies the model, including the open-shape tail.
// On failure return a diagnostic and leave the program unchanged.
[[nodiscard]] std::string fit_launch(
    kernels::KernelProgram& program,
    kernels::Backend backend,
    std::string_view dtype,
    std::string_view semantics,
    const machine::Target& target,
    bool prelude = false,
    std::string_view* adjustment = nullptr
);
} // namespace proofline::transformation
