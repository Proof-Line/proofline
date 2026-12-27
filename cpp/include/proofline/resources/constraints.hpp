#pragma once

#include <proofline/resources/architecture.hpp>

#include <memory>

namespace proofline::resources {

// Weight storage and throughput are recorded by ResourceProfile. Execution
// can use a separate activation width and arithmetic type (e.g. W4A16).
struct FormatLayout {
    double activation_bytes;
    std::string trace_dtype;
    bool packed;
    bool sparse;

    bool operator==(const FormatLayout&) const = default;
};

// One physical target, independent of the program, workload, search policy and
// prices. A copy shares the resolved facts, including the format and ISA tables;
// subsequent compiler queries never consult a catalog to interpret this value.
class ConstraintIR {
public:
    using Aliases = decltype(FormatPolicy::aliases);
    using Layouts = std::map<std::string, FormatLayout, std::less<>>;

    // Omit the ISA, aliases or layouts to use their installed SDK defaults.
    explicit ConstraintIR(ResourceProfile profile);
    ConstraintIR(ResourceProfile profile, BuiltinArchitecture architecture, Aliases aliases);
    ConstraintIR(
        ResourceProfile profile,
        BuiltinArchitecture architecture,
        Aliases aliases,
        Layouts layouts
    );

    [[nodiscard]] const ResourceProfile& profile() const noexcept;
    [[nodiscard]] const BuiltinArchitecture& architecture() const noexcept;
    [[nodiscard]] const occupancy::Limits& limits() const noexcept;
    [[nodiscard]] const Aliases& aliases() const noexcept;
    [[nodiscard]] const Layouts& layouts() const noexcept;

    // Storage formats may share a throughput channel while retaining different
    // native instructions. Preserve the requested spelling for ISA lookup.
    [[nodiscard]] std::string canonical_format(std::string_view spelling) const;
    [[nodiscard]] Instruction instruction(std::string_view spelling) const;

    // A backend with incomplete occupancy data can still reject a known
    // thread or shared-memory violation. Interpret resident_ctas and occupancy
    // only when limits().supported is true.
    [[nodiscard]] occupancy::Result evaluate_launch(const occupancy::Request& request) const;

    [[nodiscard]] occupancy::Capacity
    capacity(occupancy::Count resident_ctas = 1) const {
        return occupancy::capacity(limits(), resident_ctas);
    }

    [[nodiscard]] occupancy::Count
    register_capacity(
        occupancy::Count warps,
        occupancy::Count resident_ctas = 1,
        occupancy::Count max_quantized_registers = occupancy::unbounded_registers
    ) const {
        return occupancy::register_capacity(
            limits(),
            warps,
            resident_ctas,
            max_quantized_registers
        );
    }

    // Structural equality is authoritative. The revision is a portable label
    // for diagnostics, covering the environment rather than its provenance.
    [[nodiscard]] const std::string& revision() const noexcept;
    [[nodiscard]] bool operator==(const ConstraintIR&) const;

private:
    struct Data;
    std::shared_ptr<const Data> data_;
};

[[nodiscard]] ConstraintIR builtin_constraints(std::string_view name);
[[nodiscard]] const ConstraintIR::Layouts& builtin_layouts();

} // namespace proofline::resources
