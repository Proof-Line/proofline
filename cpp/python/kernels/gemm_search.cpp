#include "gemm_adapter.hpp"
#include <cmath>
#include <proofline/kernels/kernel_catalog.hpp>

namespace proofline::bindings {
namespace py = pybind11;

namespace {
using namespace proofline::kernels;
using namespace gemm_adapter;

using Widths = std::optional<std::array<double, 3>>;

std::optional<GemmWidths>
operand_widths(const Widths& widths) {
    if (!widths)
        return {};
    const auto [left, right, output] = *widths;
    return GemmWidths{left, right, output};
}

GemmBackend
backend(std::string_view name) {
    if (name == "model")
        return GemmBackend::Model;
    if (name == "triton")
        return GemmBackend::Triton;
    if (name == "cuda")
        return GemmBackend::Cuda;
    throw std::invalid_argument("GEMM backend must be 'model', 'triton' or 'cuda'");
}

GemmRequest
domain_request(
    Count m,
    Count n,
    Count k,
    Count batch,
    Count registers,
    std::string_view name,
    std::optional<double> max_workspace_bytes
) {
    GemmRequest request{m, n, k, batch, registers, 0};
    request.backend = backend(name);
    request.max_workspace_bytes = max_workspace_bytes;
    return request;
}

GemmPolicy
gemm_policy(py::handle p) {
    using Axis = GemmPolicy::Axis;
    using Pairs = GemmPolicy::Pairs;
    using Thresholds = GemmPolicy::Thresholds;
    GemmAxes derived{};
    std::vector<Kind> modes;
    for (const auto& name : field<std::vector<std::string>>(p, "modes"))
        modes.push_back(lookup<Kind>(kinds, name));
    std::vector<Metric> ranking;
    for (const auto& name : field<std::vector<std::string>>(p, "ranking"))
        ranking.push_back(lookup<Metric>(metrics, name));
    return {
        axis<Pairs>(p, "tiles", derived.tiles),
        axis<Axis>(p, "block_k", derived.block_k),
        axis<Axis>(p, "sync_stages", derived.sync_stages),
        axis<Axis>(p, "async_stages", derived.async_stages),
        axis<Axis>(p, "warps", derived.warps),
        axis<Axis>(p, "specialized_warps", derived.specialized_warps),
        axis<Axis>(p, "split_k", derived.split_k),
        std::move(modes),
        field<Count>(p, "oversize_floor"),
        field<Count>(p, "oversize_multiple"),
        field<Count>(p, "specialize_min_stages"),
        field<Count>(p, "specialize_n_cap"),
        field<Count>(p, "pipeline_min_stages"),
        field<double>(p, "async_efficiency"),
        field<double>(p, "group_mma_shallow_efficiency"),
        field<double>(p, "group_mma_deep_efficiency"),
        field<Thresholds>(p, "issue_efficiency_by_area"),
        field<Thresholds>(p, "loop_efficiency_by_row_bytes"),
        field<Pairs>(p, "reference_m"),
        field<Pairs>(p, "reference_n"),
        field<Count>(p, "reference_m_default"),
        field<Count>(p, "reference_n_default"),
        std::move(ranking),
        locality(p),
        registers(p),
        field<Count>(p, "max_split_waves"),
        field<Count>(p, "barrier_bytes"),
        field<double>(p, "bandwidth_floor"),
        field<double>(p, "l2_workspace_fraction"),
        field<std::size_t>(p, "sample_limit"),
        field<double>(p, "dominance_epsilon_us"),
        derived
    };
}

BankPolicy
bank_policy(py::handle shared) {
    BankPolicy banks{
        field<layout::Bytes>(shared, "alignment_bytes"),
        field<layout::Bytes>(shared, "max_vector_bytes"),
        field<layout::Bytes>(shared, "phase_lane_bytes"),
        {}
    };
    using NamedPermutation = std::pair<std::string, std::array<unsigned, 3>>;
    for (const auto& [name, bits] : field<std::vector<NamedPermutation>>(shared, "swizzles"))
        banks.permutations.emplace_back(name, layout::Swizzle{bits[0], bits[1], bits[2]});
    return banks;
}

GemmPlanner
from_constraints(
    const resources::ConstraintIR& constraints,
    const std::string& dtype,
    py::handle policy,
    py::handle shared
) {
    const double ratio = field<double>(policy, "fallback_l2_bw_ratio");
    GemmPolicy options = gemm_policy(policy);
    BankPolicy banks = bank_policy(shared);
    py::gil_scoped_release release;
    return GemmPlanner(gemm_target(constraints, dtype, ratio), std::move(options), banks);
}

GemmPlanner
prepare(
    py::handle machine,
    py::handle cap,
    const std::array<Count, 3>& atom,
    double element,
    double rate,
    double cache_rate,
    double cache_bytes,
    double tmem,
    py::handle policy,
    py::handle shared
) {
    const GemmTarget target{
        schedule_adapter::machine(machine),
        atom,
        element,
        rate,
        cache_rate,
        cache_bytes,
        tmem,
        field<bool>(cap, "has_tmem"),
        field<bool>(cap, "has_cp_async"),
        field<bool>(cap, "has_tma"),
        field<bool>(cap, "has_wgmma") || field<bool>(cap, "has_tcgen05"),
        field<bool>(cap, "has_setmaxnreg"),
        field<layout::Bytes>(cap, "smem_banks"),
        field<layout::Bytes>(cap, "smem_bank_width_bytes")
    };
    BankPolicy banks = bank_policy(shared);
    GemmPolicy options = gemm_policy(policy);
    py::gil_scoped_release release;
    return GemmPlanner(target, std::move(options), banks);
}

py::dict
domain_info(const GemmDomainInfo& d) {
    return py::dict(
        "grain"_a = d.grain,
        "operand_bytes"_a = d.operand_bytes,
        "workspace_capacity_bytes"_a =
            std::isfinite(d.workspace_bytes) ? py::cast(d.workspace_bytes) : py::none(),
        "warps_per_cta"_a = d.capacity.warps,
        "shared_bytes_per_cta"_a = d.capacity.shared_bytes,
        "occupancy_supported"_a = d.capacity.supported,
        "unavailable_reason"_a =
            d.unavailable_reason.empty() ? py::none() : py::cast(d.unavailable_reason),
        "priced"_a = d.priced,
        "price_bounds"_a = d.price_bounds,
        "panels"_a = d.panels,
        "windows"_a = d.windows,
        "max_stages"_a = d.max_stages,
        "max_warps"_a = d.max_warps,
        "max_split_k"_a = d.max_split_k
    );
}

py::dict
inspect_window(
    const GemmPlanner& planner,
    const GemmRequest& request,
    Count bm,
    Count bn,
    Count bk,
    Count warps,
    std::string_view mode,
    Count split_k,
    const Widths& widths
) {
    GemmSlice slice;
    {
        py::gil_scoped_release release;
        slice = planner.inspect(
            request,
            bm,
            bn,
            bk,
            warps,
            lookup<Kind>(kinds, mode),
            split_k,
            operand_widths(widths)
        );
    }
    const ProductWindow& window = slice.resources;
    return py::dict(
        "status"_a = slice.status,
        "group_m"_a = slice.traversal.group ? py::cast(slice.traversal.group) : py::none(),
        "est_l2_reuse_ratio"_a = slice.traversal.ratio,
        "padding"_a = slice.padding,
        "workspace_bytes"_a = slice.workspace_bytes,
        "max_split_k"_a = slice.max_split_k,
        "max_warps"_a = slice.max_warps,
        "useful_stages"_a = slice.useful_stages,
        "stage_bytes"_a = window.stage_bytes,
        "exchange_bytes"_a = window.exchange_bytes,
        "tmem_bytes"_a = window.tmem_bytes,
        "registers"_a = window.registers,
        "register_limit"_a = window.register_limit,
        "one_stage_shared_bytes"_a = window.shared_bytes(1),
        "storage_stages"_a = window.storage_stages,
        "resource_stages"_a = window.max_stages,
        "stages"_a = slice.stages
    );
}

py::tuple
evaluate_plan(
    const GemmPlanner& planner,
    const GemmRequest& request,
    bool explain,
    const Widths& widths = {}
) {
    GemmPlan plan;
    {
        py::gil_scoped_release release;
        plan = widths ? planner.search(request, *operand_widths(widths)) : planner.search(request);
    }
    py::dict audits;
    const auto emit_audit = [&](const BankAudit& audit) {
        audits[py::int_(audit.k)] = py::dict(
            "recommended_mode"_a = audit.mode,
            "pad_elems_per_row"_a = audit.padding,
            "simulated_vec_bytes"_a = audit.vector_bytes,
            "unswizzled_col_conflict_way"_a = audit.before,
            "repaired_col_conflict_way"_a = audit.after,
            "xor_swizzle_conflict_free"_a = audit.mode != "ROW_MAJOR" && audit.after == 1,
            "evidence"_a = "DERIVED"
        );
    };
    if (request.backend == GemmBackend::Cuda) {
        for (const auto& row : plan.ranking.candidates)
            if (!audits.contains(py::int_(row.tile.k)))
                emit_audit(planner.cuda_audit(row.tile.k));
    } else {
        for (const auto& audit : planner.audits())
            emit_audit(audit);
    }
    py::tuple result = py::make_tuple(
        report(plan.ranking, plan.reference),
        plan.reference_m,
        plan.reference_n,
        plan.dominated_split,
        audits
    );
    return explain ? result + py::make_tuple(domain_info(plan.domain)) : result;
}
} // namespace

void
bind_gemm_search(py::module_& m) {
    py::class_<GemmRequest>(m, "GemmRequest")
        .def(
            py::init([](Count m,
                        Count n,
                        Count k,
                        Count batch,
                        Count registers,
                        std::size_t top_k,
                        bool split,
                        bool stream,
                        bool specialize,
                        bool exhaustive,
                        std::string_view name,
                        std::optional<double> max_workspace_bytes) {
                return GemmRequest{
                    m,
                    n,
                    k,
                    batch,
                    registers,
                    top_k,
                    split,
                    stream,
                    specialize,
                    exhaustive,
                    backend(name),
                    max_workspace_bytes
                };
            }),
            "m"_a,
            "n"_a,
            "k"_a,
            "batch"_a,
            "max_registers"_a,
            "top_k"_a,
            "split"_a,
            "stream"_a,
            "specialize"_a,
            "exhaustive"_a,
            "backend"_a = "model",
            "max_workspace_bytes"_a = py::none()
        );
    py::class_<kernels::GemmDomain>(m, "GemmDomain")
        .def_readonly("witness", &kernels::GemmDomain::witness)
        .def(
            "__len__",
            [](const kernels::GemmDomain& domain) { return domain.enumeration.candidates.size(); }
        )
        .def_property_readonly(
            "feasible",
            [](const kernels::GemmDomain& domain) { return domain.enumeration.feasible; },
            "Number of feasible points before certificate compression."
        )
        .def_property_readonly(
            "attempted",
            [](const kernels::GemmDomain& domain) { return domain.enumeration.attempted; }
        )
        .def_property_readonly(
            "histogram",
            [](const kernels::GemmDomain& domain) { return domain.enumeration.histogram; }
        )
        .def(
            "points",
            [](const kernels::GemmDomain& domain) {
                py::list points;
                for (const auto& row : domain.enumeration.candidates)
                    points.append(
                        py::make_tuple(
                            row.latency_us,
                            row.smem_bytes / 1024.,
                            row.registers,
                            row.occupancy
                        )
                    );
                return points;
            }
        )
        .def("candidate", [](const kernels::GemmDomain& domain, std::size_t index) {
            const auto& row = domain.enumeration.candidates.at(index);
            py::dict description = tile(row.tile);
            description["group_m"] = row.group;
            description["schedule_kind"] = kinds[static_cast<std::size_t>(row.tile.strategy.kind)];
            return py::make_tuple(description, row.latency_us);
        });
    py::class_<kernels::FxGemmPlanner>(m, "FxGemmPlanner")
        .def(
            py::init([](const resources::ConstraintIR& target,
                        const std::string& dtype,
                        py::handle policy,
                        py::handle shared) {
                const double ratio = field<double>(policy, "fallback_l2_bw_ratio");
                GemmPolicy options = gemm_policy(policy);
                BankPolicy banks = bank_policy(shared);
                py::gil_scoped_release release;
                return fx_gemm(target, dtype, ratio, std::move(options), banks);
            })
        );
    py::class_<kernels::GemmPlanner>(m, "GemmPlanner")
        .def(py::init(&from_constraints))
        .def(py::init(&prepare))
        .def(
            "solve",
            [](const GemmPlanner& planner, const GemmRequest& request, const Widths& widths) {
                return evaluate_plan(planner, request, true, widths);
            },
            "request"_a,
            "operand_widths"_a = py::none()
        )
        .def(
            "inspect",
            &inspect_window,
            "request"_a,
            "bm"_a,
            "bn"_a,
            "bk"_a,
            "warps"_a,
            "mode"_a,
            "split_k"_a,
            "operand_widths"_a = py::none()
        )
        .def(
            "search",
            [](const GemmPlanner& planner,
               Count m,
               Count n,
               Count k,
               Count batch,
               Count max_registers,
               std::size_t top_k,
               bool split,
               bool stream,
               bool specialize,
               bool exhaustive) {
                return evaluate_plan(
                    planner,
                    {m, n, k, batch, max_registers, top_k, split, stream, specialize, exhaustive},
                    false
                );
            }
        )
        .def(
            "certificate",
            [](const kernels::GemmPlanner& planner,
               Count m,
               Count n,
               Count k,
               Count batch,
               Count registers,
               double minimum_occupancy,
               const std::array<double, 3>& walls_us,
               std::optional<double> target_us,
               std::string_view name,
               std::optional<double> max_workspace_bytes,
               const Widths& widths) {
                return planner.certificate(
                    domain_request(m, n, k, batch, registers, name, max_workspace_bytes),
                    {minimum_occupancy, std::ranges::max(walls_us), target_us},
                    walls_us,
                    operand_widths(widths)
                );
            },
            "Preserve the optimal point of each predicate signature over the full domain.",
            "m"_a,
            "n"_a,
            "k"_a,
            "batch"_a,
            "registers"_a,
            "minimum_occupancy"_a,
            "walls_us"_a,
            "target_us"_a,
            "backend"_a = "model",
            "max_workspace_bytes"_a = py::none(),
            "operand_widths"_a = py::none(),
            py::call_guard<py::gil_scoped_release>()
        )
        .def(
            "feasibility",
            [](const kernels::GemmPlanner& planner,
               Count m,
               Count n,
               Count k,
               Count batch,
               Count registers,
               double minimum_occupancy,
               double floor_us,
               std::optional<double> target_us,
               std::string_view name,
               std::optional<double> max_workspace_bytes) {
                return planner.feasibility(
                    domain_request(m, n, k, batch, registers, name, max_workspace_bytes),
                    {minimum_occupancy, floor_us, target_us}
                );
            },
            "m"_a,
            "n"_a,
            "k"_a,
            "batch"_a,
            "registers"_a,
            "minimum_occupancy"_a,
            "floor_us"_a,
            "target_us"_a,
            "backend"_a = "model",
            "max_workspace_bytes"_a = py::none(),
            py::call_guard<py::gil_scoped_release>()
        );
}
} // namespace proofline::bindings
