#include "proofline/application/engine.hpp"
#include "proofline/transformation/launch_fit.hpp"

#include <cmath>
#include <map>
#include <unordered_set>
#include <utility>

namespace proofline {

Engine::Engine(std::string_view target)
    : Engine(resources::builtin_constraints(target)) {}

Engine::Engine(resources::ResourceProfile target)
    : constraints_(std::move(target)) {}

Engine::Engine(resources::ConstraintIR constraints)
    : constraints_(std::move(constraints)) {}

kernels::GemmPlanner
Engine::gemm(std::string_view format) const {
    return kernels::builtin_gemm(constraints_, format);
}

performance::Analysis
Engine::analyze(
    const graph::Plan& plan,
    std::string_view format,
    graph::Phase phase,
    double sram_ratio
) const {
    return performance::analyze(plan, performance::dag_target(target(), format), phase, sram_ratio);
}

performance::TraceCheck
Engine::check(
    const stages::Trace& trace,
    std::string_view format,
    const stages::Policy& policy,
    std::optional<std::string> trace_error
) const {
    return performance::check(
        trace,
        performance::stage_target(target(), format),
        policy,
        std::move(trace_error)
    );
}

transformation::rewrites::RewritePlan
Engine::optimize(
    const semantics::Region& region,
    std::span<const transformation::rewrites::Traits> traits,
    const transformation::rewrites::RewritePolicy& policy
) {
    return transformation::rewrites::plan_rewrites(region, traits, policy);
}

Compilation
Engine::compile(const CompilationRequest& request, const Progress& progress) const {
    const std::size_t count = request.sites.size();

    struct Member {
        std::size_t site;
        std::size_t plan{};
    };

    std::vector<std::vector<Member>> cohorts(request.workloads.size());
    std::unordered_set<std::string_view> names;
    for (std::size_t i = 0; i < count; ++i) {
        const KernelSite& site = request.sites[i];
        if (!names.emplace(site.name).second)
            throw std::invalid_argument("Duplicate kernel site: " + site.name);
        const std::size_t index = site.workload;
        if (index >= cohorts.size())
            throw std::invalid_argument(
                "Kernel site " + std::to_string(i) + ": unknown workload " + std::to_string(index)
            );
        cohorts[index].push_back({i});
    }

    Compilation result{target().revision(), {}, {}, constraints_.revision()};
    result.decisions.resize(count);
    const std::string dtype = constraints_.canonical_format(request.dtype);
    const transformation::machine::Target machine =
        transformation::machine::launch_target(constraints_, dtype);
    std::size_t complete = 0;
    for (std::size_t index = 0; index < cohorts.size(); ++index) {
        std::vector<Member>& members = cohorts[index];
        if (members.empty())
            continue;
        if (progress && !progress(complete, count))
            throw Cancelled();
        const Workload& work = request.workloads[index];
        const transformation::DispatchPolicy policy{
            request.mode,
            request.dynamic,
            target().bandwidth(),
            target().eager_seconds() * 1e6,
            work.dispatch_us,
            work.setup_us,
            work.reuse,
            work.max_variants,
            work.hot_threshold
        };

        // Keep the fitted program for emission: regenerating a launch from the
        // input expression would lose the selected tile and dynamic buckets.
        struct FittedSite {
            std::size_t index;
            kernels::KernelProgram program;
        };

        std::vector<FittedSite> sites;
        std::vector<kernels::KernelSpec> specs;
        sites.reserve(members.size());
        specs.reserve(members.size());
        // Layers often repeat the same operator under the same observations.
        // Remember the latest template per family, so interleaved layers share
        // planning and launcher code while keeping per-site dispatch state.
        std::map<kernels::KernelFamily, std::size_t> latest;
        for (Member& member : members) {
            const std::size_t site = member.site;
            const kernels::KernelProgram& input = request.sites[site].program;
            if (const auto match = latest.find(input.family); match != latest.end()) {
                const FittedSite& previous = sites[match->second];
                const kernels::KernelProgram& prior = request.sites[previous.index].program;
                if (prior == input
                    && (!input.epsilon
                        || std::signbit(*prior.epsilon) == std::signbit(*input.epsilon))) {
                    member.plan = match->second;
                    continue;
                }
            }
            kernels::KernelProgram program = input;
            std::string reason = transformation::fit_launch(
                program,
                request.backend,
                dtype,
                request.semantics,
                machine
            );
            if (!reason.empty()) {
                // A hardware miss must not turn a malformed SSA input into a valid fallback.
                kernels::check_program(program);
                result.decisions[site] = {
                    .reason = std::move(reason),
                    .hot_threshold = policy.hot_threshold,
                    .adaptive = policy.mode != transformation::Specialize::Aot,
                    .max_variants = policy.max_variants
                };
                continue;
            }
            specs.push_back(
                kernels::kernel_spec(program, request.backend, dtype, request.semantics)
            );
            member.plan = sites.size();
            if (members.size() > 1)
                latest.insert_or_assign(input.family, member.plan);
            sites.emplace_back(site, std::move(program));
        }
        std::vector<transformation::Portfolio> rows;
        try {
            rows = transformation::plan_specializations(specs, work.scenarios, policy, &target());
        } catch (const std::invalid_argument& issue) {
            throw std::invalid_argument("Workload " + std::to_string(index) + ": " + issue.what());
        }
        for (const Member& member : members) {
            transformation::Portfolio& decision = result.decisions[member.site];
            if (!decision.reason.empty())
                continue;
            const FittedSite& site = sites[member.plan];
            const std::string& name = request.sites[member.site].name;
            if (member.site == site.index)
                decision = std::move(rows[member.plan]);
            else
                decision = result.decisions[site.index];
            if (decision.variants.empty())
                continue;
            if (request.autograd
                && (request.backend != kernels::Backend::Triton
                    || !kernels::supports_autograd(site.program))) {
                decision.variants.clear();
                decision.expected_us = decision.baseline_us;
                decision.reason =
                    "training mode omits forward-only kernel without analytic backward";
                continue;
            }
            const kernels::KernelArtifact fragment = transformation::bind_dispatch_site(
                site.program,
                request.backend,
                dtype,
                request.semantics,
                decision,
                request.mode,
                name,
                request.autograd,
                request.sites[site.index].name
            );
            if (!fragment.guard.supported)
                throw std::logic_error(
                    "Cannot emit selected site " + name + ": " + fragment.guard.reason
                );
            if (result.source.empty())
                result.source = kernels::kernel_preamble(request.backend);
            result.source += "\n\n";
            result.source += fragment.source;
        }
        complete += members.size();
    }
    if (progress)
        progress(count, count);
    return result;
}

kernels::KernelArtifact
Engine::compile(const kernels::KernelProgram& program, KernelOptions options) const {
    CompilationRequest request;
    request.sites.push_back({"region", program});
    request.workloads.front() = std::move(options.workload);
    request.mode = options.mode;
    request.dynamic = options.dynamic;
    request.autograd = options.autograd;
    request.backend = options.backend;
    request.dtype = std::move(options.dtype);
    request.semantics = std::move(options.semantics);
    Compilation result = compile(request);
    const transformation::Portfolio& plan = result.decisions.front();
    if (plan.variants.empty()) {
        kernels::Guard declined{};
        declined.reason = plan.reason;
        return {std::move(declined), {}};
    }
    result.source += "\nrun = dispatch_region\n";
    return {plan.variants.front().guard, std::move(result.source)};
}

planning::deployment::Fit
Engine::fit(
    const planning::ModelShape& model,
    planning::deployment::Count devices,
    std::string_view format,
    double hourly_usd,
    planning::deployment::Scenario scenario,
    std::span<const planning::deployment::Offer> comparisons
) const {
    return planning::deployment::fit(
        target(),
        model,
        devices,
        format,
        hourly_usd,
        scenario,
        comparisons
    );
}
} // namespace proofline
