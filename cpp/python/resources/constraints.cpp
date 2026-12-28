#include "constraint_wire.hpp"
#include "instruction.hpp"
#include "proofline/resources/residual.hpp"
#include "residency.hpp"

namespace proofline::bindings {
namespace {
using namespace proofline::resources;

ConstraintIR
resolve(
    const ResourceProfile& profile,
    const EffectiveArchitecture& effective,
    py::handle spec,
    ConstraintIR::Aliases aliases,
    const py::dict& layouts
) {
    ArchitectureFeatures features;
    resources::detail::fields<ArchitectureFeatures>([&](const char* name, auto member) {
        using Field = std::remove_cvref_t<decltype(features.*member)>;
        features.*member = spec.attr(name).cast<Field>();
    });
    ConstraintIR::Layouts canonical;
    for (const auto& [key, record] : layouts) {
        const auto [width, arithmetic, packed, sparse] =
            record.cast<std::tuple<double, std::string, bool, bool>>();
        canonical.emplace(key.cast<std::string>(), FormatLayout{width, arithmetic, packed, sparse});
    }
    return ConstraintIR(
        profile,
        {effective, std::move(features)},
        std::move(aliases),
        std::move(canonical)
    );
}

py::dict
evaluate_launch(
    const ConstraintIR& ir,
    occupancy::Count threads,
    occupancy::Count registers,
    double shared_bytes
) {
    const occupancy::Result result = ir.evaluate_launch({registers, threads, shared_bytes});
    const bool modeled = ir.limits().supported;
    py::dict answer;
    answer["threads"] = threads;
    answer["registers"] = registers;
    answer["shared_bytes"] = shared_bytes;
    answer["supported"] = modeled;
    answer["feasible"] = modeled || result.infeasible ? py::cast(!result.infeasible) : py::none();
    answer["warps_per_cta"] = result.warps_per_cta;
    answer["allocated_smem"] = result.allocated_smem;
    answer["allocated_registers_per_warp"] =
        modeled ? py::cast(result.allocated_registers_per_warp) : py::none();
    answer["resident_ctas"] = modeled ? py::cast(result.resident_ctas) : py::none();
    answer["occupancy_pct"] = modeled ? py::cast(result.occupancy_pct) : py::none();
    py::list reasons;
    for (const std::string_view reason : occupancy::limiters(ir.limits(), result)) {
        if (reason.empty())
            break;
        reasons.append(py::str(reason));
    }
    answer["limiters"] = std::move(reasons);
    return answer;
}

} // namespace

void
bind_constraints(py::module_& module) {
    py::class_<ConstraintIR>(
        module,
        "ConstraintIR",
        "Immutable physical environment for compilation."
    )
        .def(
            "residual",
            [](const ConstraintIR& base,
               double tensor,
               double scalar,
               double special,
               double memory,
               double cache,
               double host,
               double occupied_bytes,
               double minimum_bytes,
               double fallback_host_bandwidth,
               bool evict_cache) {
                return residual(
                    base,
                    {tensor,
                     scalar,
                     special,
                     memory,
                     cache,
                     host,
                     occupied_bytes,
                     minimum_bytes,
                     fallback_host_bandwidth,
                     evict_cache}
                );
            },
            py::kw_only(),
            py::arg("tensor"),
            py::arg("scalar"),
            py::arg("special"),
            py::arg("memory"),
            py::arg("cache"),
            py::arg("host"),
            py::arg("occupied_bytes"),
            py::arg("minimum_bytes"),
            py::arg("fallback_host_bandwidth"),
            py::arg("evict_cache")
        )
        .def_property_readonly("profile", &ConstraintIR::profile)
        .def_property_readonly(
            "architecture",
            [](const ConstraintIR& ir) -> const EffectiveArchitecture& { return ir.architecture(); }
        )
        .def_property_readonly("limits", &ConstraintIR::limits)
        .def_property_readonly("aliases", &ConstraintIR::aliases)
        .def_property_readonly(
            "layouts",
            [](const ConstraintIR& ir) { return wire::encode(ir.layouts()); }
        )
        .def_property_readonly(
            "arch",
            [](const ConstraintIR& ir) { return ir.architecture().arch; }
        )
        .def_property_readonly(
            "fp16_accum_peak_mult",
            [](const ConstraintIR& ir) { return ir.architecture().fp16_accum_peak_mult; }
        )
        .def_property_readonly(
            "tensor_memory_bytes",
            [](const ConstraintIR& ir) { return ir.profile().device().tensor_memory_bytes; }
        )
        .def(
            "architecture_facts",
            [](const ConstraintIR& ir) { return wire::encode(ir.architecture()); },
            "Return a detached view of the effective ISA, features and allocation rules."
        )
        .def_property_readonly(
            "format_overrides",
            [](const ConstraintIR& ir) {
                return py::tuple(py::cast(ir.profile().device().overrides));
            }
        )
        .def(
            "device_facts",
            [](const ConstraintIR& ir) { return wire::encode(ir.profile().device()); },
            "Return detached device facts with explicit tiers, in physical units."
        )
        .def(
            "memory_tiers",
            [](const ConstraintIR& ir,
               bool include_host_spill,
               double unified_spill_bps,
               double usable_fraction) {
                return wire::encode(
                    ir.profile()
                        .memory_hierarchy(include_host_spill, unified_spill_bps, usable_fraction)
                        .tiers
                );
            },
            py::arg("include_host_spill") = false,
            py::arg("unified_spill_bps") = 7e9,
            py::arg("usable_fraction") = 1.,
            "Return explicit or derived memory tiers, innermost first. An unbounded "
            "backing store has capacity_per_domain_bytes=None."
        )
        .def("canonical_format", &ConstraintIR::canonical_format)
        .def(
            "capacity",
            &ConstraintIR::capacity,
            py::arg("resident_ctas") = 1,
            "Per-block ceilings on whole warps and requested shared bytes at this residency. "
            "Zero warps means empty. With supported=False only the known limits apply."
        )
        .def(
            "register_capacity",
            [](const ConstraintIR& ir,
               occupancy::Count warps,
               occupancy::Count resident_ctas,
               std::optional<occupancy::Count> cap) {
                return register_ceiling(ir.limits(), warps, resident_ctas, cap);
            },
            py::arg("warps"),
            py::arg("resident_ctas") = 1,
            py::arg("max_quantized_registers") = py::none(),
            "Maximum raw registers/thread, or zero when no such launch fits. "
            "A caller cap limits quantized registers. None denotes an unknown register ceiling."
        )
        .def(
            "instruction",
            [](const ConstraintIR& ir, std::string_view spelling) {
                return instruction_info(ir.instruction(spelling), ir.architecture().arch);
            }
        )
        .def(
            "evaluate_launch",
            &evaluate_launch,
            py::arg("threads"),
            py::arg("registers"),
            py::arg("shared_bytes"),
            "Inspect threads per block, 32-bit registers per thread and shared bytes per block. "
            "allocated_smem includes hardware reservation and rounding. An unsupported occupancy "
            "model reports feasible=None unless a known physical limit rejects the request."
        )
        .def("revision", &ConstraintIR::revision)
        .def("to_dict", &write_constraints)
        .def_static("from_dict", &read_constraints)
        .def("__eq__", &ConstraintIR::operator==, py::is_operator())
        .def("__hash__", [](const ConstraintIR& ir) { return py::hash(py::str(ir.revision())); })
        .def(py::pickle(&write_constraints, &read_constraints));
    module.def("builtin_constraints", &builtin_constraints);
    module.def("resolve", &resolve);
}
} // namespace proofline::bindings
