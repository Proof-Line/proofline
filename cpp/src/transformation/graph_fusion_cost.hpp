#pragma once

#include "bound_types.hpp"
#include "graph_fusion_kernels.hpp"

namespace proofline::transformation::graph_fusion {

// A binding denotes host ownership extending a value's physical lifetime.
// The cost model never inspects the syntax that produced this information.
using LocalBindings = std::unordered_map<Id, std::string_view>;

[[nodiscard]] std::string
arithmetic_dtype(const Terms&, const Options&, Id result, std::span<const Id> inputs = {});
[[nodiscard]] std::string arithmetic_dtype(
    const Options&,
    const semantics::ValueType& result,
    std::span<const semantics::ValueType* const> inputs
);

[[nodiscard]] std::optional<kernels::LaunchShape> static_shape(const semantics::ValueType&);

[[nodiscard]] inline std::optional<kernels::LaunchShape>
static_shape(const semantics::Term& input) {
    return static_shape(input.type);
}

// Feasibility can use less information than timing. An empty launch shape
// requests a dynamic guard; nullopt means the known axes preclude a launch.
[[nodiscard]] std::optional<kernels::LaunchShape>
kernel_shape(const semantics::ValueType&, kernels::KernelFamily);
[[nodiscard]] std::optional<kernels::LaunchShape>
kernel_shape(const semantics::ValueType&, const kernels::KernelProgram&);

// Only data inputs and the pointwise producer are revisited on a streamed
// row. Affine parameters belong to the output pass, not to the statistics.
struct RowWork {
    std::size_t width;
    double elements, data_bytes, prefix_ops{}, prefix_sfu{};
    bool training{};
};

// One CTA owns a row. The full team limits residency; only warps
// carrying payload issue the data scans. Repeated scans can hit cache,
// but all requests still pay the local bandwidth wall.
struct RowGrid {
    double rows, payload_warps, resident_ctas, requested_bytes;
    double scan_bytes{}, reread_bytes{};
};

[[nodiscard]] machine::Cost
price_row_grid(const machine::Target&, RowGrid, machine::Cost compulsory);

[[nodiscard]] machine::Cost estimate_row(
    const machine::Target&,
    const kernels::KernelProgram&,
    kernels::Backend,
    const kernels::Guard&,
    const RowWork&,
    machine::Cost single_pass
);

[[nodiscard]] inline std::optional<kernels::LaunchShape>
kernel_shape(const semantics::Term& input, kernels::KernelFamily family) {
    return kernel_shape(input.type, family);
}

[[nodiscard]] inline std::optional<kernels::LaunchShape>
kernel_shape(const semantics::Term& input, const kernels::KernelProgram& program) {
    return kernel_shape(input.type, program);
}

// Price reference and generated schedules on the same input/output cut.
// A symbolic extent can supply a launch count, but never a timing sample.
class Pricing {
public:
    Pricing(
        const Terms& terms,
        const Options& options,
        const LocalBindings* locals = nullptr,
        const BoundTypes* bound = nullptr
    )
        : terms_(terms),
          options_(options),
          locals_(locals),
          bound_(bound),
          target_(options.target ? *options.target : machine::nominal(options.dtype)),
          storage_(machine::storage(target_, options.dtype)) {}

    [[nodiscard]] const semantics::ValueType&
    type(Id id) const {
        return bound_ ? bound_->type(id) : operand_type(terms_, id);
    }

    [[nodiscard]] std::optional<double> allocation(Id result, std::size_t element_bytes) const;
    [[nodiscard]] std::optional<double> local_peak(std::span<const Id> in_execution_order) const;
    [[nodiscard]] std::optional<machine::Cost> original(std::span<const Id>) const;
    [[nodiscard]] std::optional<machine::Cost>
    emitted(const Launch&, std::span<const Id> outputs = {}) const;
    [[nodiscard]] std::optional<machine::Cost> sequence(
        const std::vector<Launch>& launches,
        std::span<const Id> before = {},
        std::span<const Id> after = {}
    ) const;
    [[nodiscard]] std::optional<machine::Cost> mixed(const Candidate&) const;

private:
    const Terms& terms_;
    const Options& options_;
    const LocalBindings* locals_;
    const BoundTypes* bound_;
    const machine::Target& target_;
    machine::ValueWidths storage_;
    [[nodiscard]] double width(Id) const;

    struct Stage {
        Id result;
        std::span<const Id> inputs;
        double workspace{};
    };

    struct Tile {
        const kernels::Guard& guard;
        const Launch& launch;
    };

    [[nodiscard]] std::optional<double> peak(const std::vector<Stage>&) const;
    [[nodiscard]] std::optional<double> size(Id) const;
    [[nodiscard]] std::optional<machine::Cost>
    execution(const Launch&, std::span<const Id> outputs = {}) const;
    [[nodiscard]] std::optional<machine::Cost>
        prepare(machine::Cost, std::span<const Launch>) const;
    [[nodiscard]] std::optional<machine::Cost>
    product(const semantics::Term&, std::optional<Tile> = {}) const;
};

} // namespace proofline::transformation::graph_fusion
