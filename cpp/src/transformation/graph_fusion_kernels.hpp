#pragma once

#include "proofline/semantics/normalization.hpp"
#include "proofline/transformation/graph_fusion.hpp"

namespace proofline::transformation::graph_fusion {

using Terms = semantics::Definitions;

// Pick the implementation geometry before pricing. Rematerializing a
// prelude changes the resources consumed by each reduction panel.
void schedule_product(Kernel&, const Terms&, const Options&, bool prelude = false);

// Bind every generated launch before pricing a candidate. Keep a rejected
// offer in the physical report even when its shape remains symbolic.
[[nodiscard]] bool fit_candidate(Candidate&, const Terms&, const Options&);

// Specialize a single already-composed physical alternative without
// changing the shared launch cache or another use of the same product.
void apply_product_trial(
    const tensor_ir::Function&,
    const Options&,
    Choice&,
    std::string_view key,
    std::string_view trial
);

// Bind the normalized suffix and affine ports to an already chosen
// activation domain. Named patterns and direct operators share this ABI.
[[nodiscard]] bool bind_normalization(
    Kernel& kernel,
    const semantics::Normalization& norm,
    const semantics::ValueType& input,
    kernels::KernelFamily family
);

// Compile the sub-DAG reaching root. Any tensor beyond the proposed cut is
// a kernel input; repeated uses still share one slot. Constants and axis
// metadata belong to the instruction, not the tensor ABI.
[[nodiscard]] std::optional<Kernel>
lower(const Terms& terms, semantics::Id root, std::span<const semantics::Id> members);

[[nodiscard]] std::pair<std::optional<machine::Cost>, std::optional<machine::Cost>> price(
    const Terms& terms,
    const Options& options,
    const Launch& launch,
    std::span<const Id> outputs = {}
);

} // namespace proofline::transformation::graph_fusion
