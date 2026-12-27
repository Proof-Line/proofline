#include "proofline/application/engine.hpp"
#include "../transformation/launch_cache.hpp"
#include "proofline/transformation/launch_fit.hpp"

#include <algorithm>
#include <cmath>
#include <map>
#include <unordered_set>
#include <utility>

namespace proofline {
namespace {

// A caller can attach aliases to a pre-measured profile without duplicating
// its rates. Raw plans can also name an exact, profile-only measured channel.
std::string
rate_key(const resources::ConstraintIR& target, std::string_view format) {
    std::string key = target.canonical_format(format);
    if (key != format && !target.profile().rates().contains(key))
        return std::string(format);
    return key;
}

// One workload may cover both products and vector operations.
// The logical output width constrains only the product's indexing domain.
class LaunchInputs {
public:
    explicit LaunchInputs(std::span<const transformation::Scenario> scenarios)
        : scenarios_(scenarios) {}

    std::span<const transformation::LaunchSample>
    for_program(const kernels::KernelProgram& program) {
        const bool product = program.family == kernels::KernelFamily::Gemm;
        const std::size_t axes = program.normalized_shape.empty() ? program.dynamic_axes : 1;
        // A shared input may feed reductions over different live suffixes.
        // Cache each projection by rank, preserving the original dispatch key.
        auto& samples = product ? products_ : axes == 1 ? vectors_ : suffixes_[axes];
        if (!samples) {
            samples.emplace().reserve(scenarios_.size());
            for (const auto& row : scenarios_)
                if (const auto sample = row.launch_sample(product, axes))
                    samples->push_back(*sample);
        }
        return *samples;
    }

private:
    std::span<const transformation::Scenario> scenarios_;
    using Samples = std::optional<std::vector<transformation::LaunchSample>>;
    Samples products_, vectors_;
    std::map<std::size_t, Samples> suffixes_;
};

} // namespace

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
    return performance::analyze(
        plan,
        performance::tiered_target(target(), rate_key(constraints_, format)),
        phase,
        sram_ratio
    );
}

performance::Analysis
Engine::analyze(
    const application::semantic_graph::Program& program,
    std::string_view format,
    const performance::Dimensions& dimensions,
    graph::Phase phase,
    double sram_ratio
) const {
    return analyze(program.plan(constraints_, format, dimensions), format, phase, sram_ratio);
}

performance::Analysis
Engine::analyze(
    const semantics::Program& program,
    std::string_view format,
    const performance::Dimensions& dimensions,
    graph::Phase phase,
    semantics::LinkRequest link,
    double sram_ratio
) const {
    return analyze(application::semantic_graph::Program(program, std::move(link)),
                   format, dimensions, phase, sram_ratio);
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
        performance::stage_target(target(), rate_key(constraints_, format)),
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
    return compile_with_policy(request, transformation::LiveProvider::Explicit, progress);
}

Compilation
Engine::compile_with_policy(
    const CompilationRequest& request,
    transformation::LiveProvider provider,
    const Progress& progress
) const {
    using transformation::LiveProvider;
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
        transformation::machine::launch_target(constraints_, request.dtype, true);
    transformation::LaunchCache cache;
    std::size_t complete = 0;
    for (std::size_t index = 0; index < cohorts.size(); ++index) {
        std::vector<Member>& members = cohorts[index];
        if (members.empty())
            continue;
        if (progress && !progress(complete, count))
            throw Cancelled();
        const Workload& work = request.workloads[index];
        LaunchInputs samples(work.scenarios);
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
            transformation::LaunchSpace domain;
            std::string_view adjustment;
        };

        std::vector<FittedSite> sites;
        std::vector<kernels::KernelSpec> specs;
        std::vector<LiveProvider> providers;
        const bool automatic = provider == LiveProvider::LibraryFirst;
        const bool paired = automatic && std::ranges::any_of(work.scenarios, [](const auto& row) {
                                return row.weight > 0. && row.reference_us && row.kernel_us;
                            });
        if (automatic)
            providers.reserve(members.size());
        sites.reserve(members.size());
        specs.reserve(members.size());
        // Layers often repeat the same operator under the same observations.
        // A bounded slot per family and epilogue keeps alternating layer
        // activations from evicting each other. Only equal programs may
        // share launcher code. Dispatch state remains private to each site.
        using Slot = std::pair<kernels::KernelFamily, std::optional<kernels::Op>>;
        std::map<Slot, std::size_t> latest;
        for (Member& member : members) {
            const std::size_t site = member.site;
            const kernels::KernelProgram& input = request.sites[site].program;
            const Slot slot{
                input.family,
                input.program.empty() ? std::nullopt : std::optional(input.program.back().op)
            };
            if (const auto match = latest.find(slot); match != latest.end()) {
                const FittedSite& previous = sites[match->second];
                const kernels::KernelProgram& prior = request.sites[previous.index].program;
                if (prior == input
                    && (!input.epsilon
                        || std::signbit(*prior.epsilon) == std::signbit(*input.epsilon))) {
                    member.plan = match->second;
                    continue;
                }
            }
            const bool covered = automatic && transformation::framework_covered(input);
            if (covered && !paired) {
                // A library-only site needs no launch search or dispatch helper.
                // Program validation and the shared workload checks still apply.
                kernels::check_program(input);
                result.decisions[site] = {
                    .reason = "auto: retain framework implementation without paired timings",
                    .hot_threshold = policy.hot_threshold,
                    .adaptive = false,
                    .max_variants = policy.max_variants
                };
                continue;
            }
            kernels::KernelProgram program = input;
            transformation::LaunchSpace domain;
            std::string_view adjustment;
            std::string reason = transformation::fit_launch(
                program,
                request.backend,
                dtype,
                request.semantics,
                machine,
                false,
                &adjustment,
                samples.for_program(input),
                &domain,
                1,
                &cache,
                request.autograd
            );
            if (!reason.empty()) {
                // A hardware miss must not turn a malformed SSA input into a valid fallback.
                kernels::check_program(program);
                transformation::Portfolio& decision = result.decisions[site];
                decision = {
                    .reason = std::move(reason),
                    .hot_threshold = policy.hot_threshold,
                    .adaptive = policy.mode != transformation::Specialize::Aot,
                    .max_variants = policy.max_variants
                };
                if (!domain.scope.empty())
                    decision.schedule = std::make_shared<transformation::LaunchSchedule>(
                        domain,
                        kernels::MatrixSchedule{},
                        std::string(adjustment)
                    );
                continue;
            }
            specs.push_back(
                kernels::kernel_spec(program, request.backend, dtype, request.semantics)
            );
            if (automatic)
                providers.push_back(covered ? LiveProvider::LibraryFirst : LiveProvider::Explicit);
            member.plan = sites.size();
            if (members.size() > 1)
                latest.insert_or_assign(slot, member.plan);
            sites.emplace_back(site, std::move(program), domain, adjustment);
        }
        std::vector<transformation::Portfolio> rows;
        try {
            rows = transformation::plan_live_specializations(
                specs,
                work.scenarios,
                policy,
                machine,
                providers
            );
        } catch (const std::invalid_argument& issue) {
            throw std::invalid_argument("Workload " + std::to_string(index) + ": " + issue.what());
        }
        for (const Member& member : members) {
            transformation::Portfolio& decision = result.decisions[member.site];
            if (!decision.reason.empty())
                continue;
            const FittedSite& site = sites[member.plan];
            const std::string& name = request.sites[member.site].name;
            if (member.site != site.index) {
                decision = result.decisions[site.index];
                if (!decision.variants.empty())
                    result.source +=
                        kernels::emit_dispatch_alias(name, request.sites[site.index].name);
                continue;
            }
            decision = std::move(rows[member.plan]);
            if (!site.domain.scope.empty()) {
                kernels::MatrixSchedule geometry = site.program.matrix;
                if (site.program.family != kernels::KernelFamily::Gemm)
                    geometry.buckets = site.program.vector_buckets;
                decision.schedule = std::make_shared<transformation::LaunchSchedule>(
                    site.domain,
                    std::move(geometry),
                    std::string(site.adjustment)
                );
            }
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
            const kernels::KernelArtifact fragment = transformation::emit_dispatch_site(
                site.program,
                request.backend,
                dtype,
                request.semantics,
                decision,
                request.mode,
                name,
                request.autograd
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
    return planning::deployment::fit_decoder(
        constraints(),
        planning::DecoderIR{model},
        devices,
        format,
        hourly_usd,
        scenario,
        comparisons
    );
}

application::serving::Result
Engine::fit(
    const semantics::Program& program,
    planning::deployment::Count devices,
    std::string_view format,
    double hourly_usd,
    planning::deployment::Scenario scenario,
    std::span<const application::serving::Target> comparisons,
    semantics::LinkRequest link
) const {
    return application::serving::Model(program, std::move(link))
        .fit({constraints(), devices, hourly_usd}, format, scenario, comparisons);
}
} // namespace proofline
