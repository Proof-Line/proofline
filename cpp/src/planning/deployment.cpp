#include "proofline/planning/deployment.hpp"
#include "proofline/decimal.hpp"
#include "proofline/planning/tensor_study.hpp"

#include <algorithm>
#include <array>
#include <cmath>
#include <limits>
#include <stdexcept>
#include <string>
#include <tuple>
#include <utility>

namespace proofline::planning::deployment {
namespace {
using decimal::round_scaled;
using inference::BatchPoint;

// Preserve the published tie policy while evaluating deadlines and computing
// prices from raw times. Unknown prices rank behind every known positive price.
[[nodiscard]] double
display_rate(Rate rate) noexcept {
    return round_scaled(rate.tokens_per_second, 10);
}

[[nodiscard]] auto
rank(const Outcome& outcome) {
    const double raw = outcome.objective.usd_per_million;
    const double price = round_scaled(raw, 1e4);
    // Tiny programs can have genuine prices below one display quantum.
    const double known = raw < 0.0001 ? raw : price;
    return std::tuple{
        !outcome.meets_slo(),
        known > 0 ? known : std::numeric_limits<double>::infinity(),
        -display_rate(outcome.objective)
    };
}

struct Budget {
    const Scenario& scenario;
    double hourly_usd;

    [[nodiscard]] bool
    accepts(const BatchPoint& point) const noexcept {
        return point.ttft_ms <= scenario.ttft_ms
               && (!scenario.generated || point.tpot_ms <= scenario.tpot_ms);
    }

    [[nodiscard]] Rate
    charge(double throughput) const noexcept {
        return {
            throughput,
            hourly_usd > 0 && throughput > 0 ? hourly_usd / 3600 * (1e6 / throughput) : 0
        };
    }

    [[nodiscard]] Batch
    describe(const BatchPoint& point, Count replicas) const noexcept {
        double total = 0;
        if (scenario.generated) {
            total = point.throughput * (1 + double(scenario.prompt) / scenario.generated);
        } else if (point.ttft_ms > 0) {
            total = double(point.batch) * replicas * scenario.prompt * 1e3 / point.ttft_ms;
        }
        return {point, accepts(point), charge(point.throughput), charge(total)};
    }

    [[nodiscard]] Rate
    objective(const Batch& batch) const noexcept {
        return scenario.generated ? batch.output : batch.total;
    }
};

[[nodiscard]] std::vector<Count>
degrees(const Policy& policy, Count count, double required, double usable) {
    std::vector<Count> result;
    if (!policy.tp_degrees.empty()) {
        for (const Count degree : policy.tp_degrees) {
            if (count % degree == 0)
                result.push_back(degree);
        }
        if (result.empty()) {
            throw std::invalid_argument(
                "No configured tp_degrees divide the fleet of " + std::to_string(count) + " devices"
            );
        }
        return result;
    }
    for (Count degree = 1; degree < count; degree *= 2) {
        if (count % degree == 0 && required <= usable * degree)
            result.push_back(degree);
        if (degree > count / 2)
            break;
    }
    // Include the full fleet even when infeasible: capacity is useful evidence.
    result.push_back(count);
    return result;
}

[[nodiscard]] std::vector<Count>
grid(Count limit, double growth) {
    std::vector<Count> result;
    if (!limit)
        return result;
    for (Count batch = 1; batch < limit;) {
        result.push_back(batch);
        const double next = round_scaled(batch * growth, 1);
        if (next >= double(limit))
            break;
        batch = std::max(batch + 1, static_cast<Count>(next));
    }
    result.push_back(limit);
    return result;
}

[[nodiscard]] inference::Replica
replica(
    const Policy& policy,
    const Offer& offer,
    const inference::Mixer& mixer,
    Count degree,
    Count prefill_tokens
) {
    double latency = 0;
    double transfer = 0;
    if (degree > 1) {
        const double link = std::max(
            policy.min_link_gbs,
            offer.link_gbs > 0 ? offer.link_gbs : policy.fallback_link_gbs
        );
        const double startup_us =
            link >= policy.fast_link_gbs ? policy.fast_collective_us : policy.slow_collective_us;
        // Two ring collectives per decoder layer; one startup per collective.
        latency = 2. * mixer.layers * (startup_us * 1e-6);
        transfer = 2.
                   * mixer.layers
                   * (2. * (degree - 1) / degree)
                   * mixer.width
                   * offer.precision.activation_bytes
                   / (link * 1e9);
    }
    return {
        latency,
        transfer,
        double(policy.chunked_prefill),
        offer.devices / degree,
        prefill_tokens
    };
}

template <class Sweep>
[[nodiscard]] std::optional<Batch>
best_colocated(
    std::span<const Batch> batches,
    const Sweep& sweep,
    Count replicas,
    const Budget& budget,
    Count refinements
) {
    std::optional<Batch> best;
    const auto consider = [&](const Batch& candidate) {
        if (!best
            || display_rate(budget.objective(candidate)) > display_rate(budget.objective(*best))) {
            best = candidate;
        }
    };
    Count lo = 0;
    for (const Batch& batch : batches) {
        if (batch.meets_slo) {
            lo = batch.latency.batch;
            consider(batch);
        }
    }
    if (!best)
        return std::nullopt;
    const auto next =
        std::ranges::find_if(batches, [lo](const Batch& b) { return b.latency.batch > lo; });
    if (next == batches.end())
        return best;
    // Refine only the last feasible frontier; the public grid stays geometric.
    Count hi = next->latency.batch;
    for (Count i = 0; i < refinements && hi - lo > 1; ++i) {
        const Count mid = lo + (hi - lo) / 2;
        const BatchPoint point = sweep(std::array{mid}).front();
        if (budget.accepts(point)) {
            lo = mid;
            consider(budget.describe(point, replicas));
        } else {
            hi = mid;
        }
    }
    return best;
}

[[nodiscard]] std::optional<Split>
disaggregate(std::span<const Batch> grid, Count replicas, Count degree, const Budget& budget) {
    if (replicas < 2 || grid.empty() || grid.front().latency.ttft_ms > budget.scenario.ttft_ms)
        return std::nullopt;

    const auto requests = [&](const BatchPoint& point) {
        return point.batch * 1e3 / std::max(point.pure_tpot_ms, 1e-6) / budget.scenario.generated;
    };
    double peak = 0;
    for (const Batch& batch : grid) {
        if (batch.latency.pure_tpot_ms <= budget.scenario.tpot_ms)
            peak = std::max(peak, requests(batch.latency));
    }
    if (peak == 0)
        return std::nullopt;
    // Prefer the lowest latency on a compute-bound throughput plateau.
    const double ulp = std::nextafter(peak, std::numeric_limits<double>::infinity()) - peak;
    const BatchPoint* selected = nullptr;
    for (const Batch& batch : grid) {
        const BatchPoint& candidate = batch.latency;
        if (candidate.pure_tpot_ms > budget.scenario.tpot_ms
            || requests(candidate) < peak - 8 * ulp)
            continue;
        if (!selected || candidate.pure_tpot_ms < selected->pure_tpot_ms)
            selected = &candidate;
    }
    if (!selected)
        return std::nullopt;
    const double pre = grid.front().latency.batch * 1e3 / std::max(selected->ttft_ms, 1e-6);
    const double decode = requests(*selected);
    // Capacity is the minimum of two affine rates: inspect the integer neighbors
    // of their crossing, favoring fewer prefill devices on displayed ties.
    const auto rate = [&](Count n) {
        return budget.charge(
            std::min(n * pre, (replicas - n) * decode) * budget.scenario.generated
        );
    };
    const double denom = pre + decode;
    const double crossing = denom > 0.0 ? (replicas * decode / denom) : 1.0;
    const Count low =
        !std::isfinite(crossing) || crossing >= double(replicas - 1)
            ? replicas - 1
            : (crossing <= 1.0 ? Count{1} : static_cast<Count>(crossing));
    Count n = std::clamp<Count>(low, Count{1}, replicas - 1);
    if (low + 1 < replicas && display_rate(rate(low + 1)) > display_rate(rate(n)))
        n = low + 1;
    return Split{degree, n, replicas - n, *selected, rate(n)};
}

template <class Sweep>
void
select_batches(
    Outcome& layout,
    const Policy& policy,
    const Budget& budget,
    const Sweep& sweep,
    std::span<const Count> domain = {}
) {
    const Count replicas = layout.replicas;
    const std::vector<Count> sizes = domain.empty()
                                         ? grid(layout.max_batch, policy.batch_growth)
                                         : std::vector<Count>(
                                               domain.begin(),
                                               std::ranges::upper_bound(domain, layout.max_batch)
                                           );
    const std::vector<BatchPoint> points = sweep(sizes);
    layout.grid.reserve(points.size());
    for (const BatchPoint& point : points)
        layout.grid.push_back(budget.describe(point, replicas));
    layout.colocated = best_colocated(
        layout.grid,
        sweep,
        replicas,
        budget,
        domain.empty() ? policy.frontier_steps : 0
    );
    if (layout.colocated) {
        layout.objective = budget.objective(*layout.colocated);
        layout.mode = !budget.scenario.generated           ? Mode::Prefill
                      : display_rate(layout.objective) > 0 ? Mode::Colocated
                                                           : Mode::Infeasible;
    }
    if (policy.allow_pd_disagg && budget.scenario.generated) {
        layout.disaggregated = disaggregate(layout.grid, replicas, layout.degree, budget);
        if (layout.disaggregated
            && (!layout.colocated
                || display_rate(layout.disaggregated->output)
                       > display_rate(layout.objective) * policy.pd_min_speedup)) {
            layout.objective = layout.disaggregated->output;
            layout.mode =
                display_rate(layout.objective) > 0 ? Mode::Disaggregated : Mode::Infeasible;
        }
    }
}

[[nodiscard]] Outcome
evaluate_layout(
    const Offer& offer,
    const inference::Plan& base,
    const Policy& policy,
    const Budget& budget,
    Count prefill_tokens,
    Count degree,
    double usable,
    double weights,
    double cache
) {
    inference::Plan plan = base;
    plan.device.tensor_rate *= degree;
    plan.device.scalar_rate *= degree;
    plan.device.bandwidth *= degree;
    const inference::Replica fleet =
        replica(policy, offer, plan.architecture.mixer, degree, prefill_tokens);
    Outcome layout{};
    layout.degree = degree;
    layout.replicas = fleet.replicas;
    layout.weights_bytes = weights;
    layout.cache_bytes = cache;
    layout.fleet_hourly_usd = budget.hourly_usd;
    const double available = usable * degree - weights;
    layout.fits_vram = available >= cache;
    if (!layout.fits_vram)
        return layout;

    const double slots = std::floor(available / std::max(cache, 1.));
    if (slots >= double(std::numeric_limits<Count>::max()))
        throw std::overflow_error("KV batch capacity exceeds the supported count");
    layout.max_batch = static_cast<Count>(slots);
    if (policy.max_concurrency > 0) {
        const Count cap = std::max<Count>(1, policy.max_concurrency / std::max<Count>(1, layout.replicas));
        layout.max_batch = std::min(layout.max_batch, cap);
    }
    select_batches(layout, policy, budget, [&](std::span<const Count> batches) {
        return plan.sweep(fleet, batches);
    });
    return layout;
}

[[nodiscard]] std::pair<Count, Count>
prompt_split(const Scenario& scenario, Policy& policy, std::optional<Count> new_tokens) {
    if (!scenario.prompt)
        throw std::invalid_argument("prompt must be positive");
    if (!(policy.batch_growth > 1 && std::isfinite(policy.batch_growth)))
        throw std::invalid_argument("batch_growth must be finite and greater than 1");
    if (!(policy.prefix_hit_cap >= 0 && policy.prefix_hit_cap <= 1))
        throw std::invalid_argument("prefix_hit_cap must lie in [0,1]");
    auto& allowed = policy.tp_degrees;
    std::ranges::sort(allowed);
    allowed.erase(std::unique(allowed.begin(), allowed.end()), allowed.end());
    if (!allowed.empty() && !allowed.front())
        throw std::invalid_argument("tp_degrees must be positive");

    if (new_tokens) {
        if (!*new_tokens)
            throw std::invalid_argument("new_tokens must be positive");
        // Tensor programs can have more queries than keys. Only a decoder
        // requires its full context to include every new token.
        return {scenario.prompt > *new_tokens ? scenario.prompt - *new_tokens : 0, *new_tokens};
    }
    const double hit = std::max(0., std::min(policy.prefix_hit_cap, scenario.prefix_hit));
    const auto tokens = [&](double ratio) -> Count {
        const double result = round_scaled(scenario.prompt * ratio, 1);
        return result >= double(scenario.prompt) ? scenario.prompt : static_cast<Count>(result);
    };
    return {tokens(hit), std::max<Count>(1, tokens(1 - hit))};
}

} // namespace

Study::Study(
    inference::Architecture model,
    inference::Coefficients costs,
    Scenario scenario,
    Policy policy
)
    : Study(model, costs, scenario, std::move(policy), std::nullopt) {}

Study::Study(
    inference::Architecture model,
    inference::Coefficients costs,
    Scenario scenario,
    Policy policy,
    std::optional<Count> new_tokens
)
    : model_(model),
      costs_(costs),
      scenario_(scenario),
      policy_(std::move(policy)) {
    if (new_tokens && *new_tokens > scenario_.prompt)
        throw std::invalid_argument("decoder context must include all new tokens");
    const auto [cached, uncached] = prompt_split(scenario_, policy_, new_tokens);
    request_ = {scenario_.prompt, scenario_.generated, cached, 0, scenario_.routing};
    prefill_tokens_ = uncached;
}

Outcome
Study::assess(const Offer& offer) const {
    if (!offer.devices)
        throw std::invalid_argument("deployment requires at least one device");
    const inference::Plan base{model_, offer.machine, offer.precision, costs_, request_};
    const inference::Estimate probe = base.evaluate(1);
    const double weights = probe.weights_bytes;
    const double cache = probe.kv_retained + probe.state_bytes;
    const double usable = offer.usable_bytes * policy_.kv_pool_util;
    const Budget budget{scenario_, offer.hourly_usd * offer.devices};
    const auto preference = [](const Outcome& item) {
        return std::tuple{item.meets_slo(), display_rate(item.objective), item.fits_vram};
    };
    std::optional<Outcome> winner;
    std::optional<Split> alternative;
    for (const Count degree : degrees(policy_, offer.devices, weights + cache, usable)) {
        Outcome layout = evaluate_layout(
            offer,
            base,
            policy_,
            budget,
            prefill_tokens_,
            degree,
            usable,
            weights,
            cache
        );
        if (layout.disaggregated
            && (!alternative
                || display_rate(layout.disaggregated->output)
                       > display_rate(alternative->output))) {
            alternative = layout.disaggregated;
        }
        if (!winner || preference(layout) > preference(*winner))
            winner = std::move(layout);
    }
    if (!winner->disaggregated)
        winner->disaggregated = alternative;
    return std::move(*winner);
}

TensorStudy::TensorStudy(performance::TensorProgram program, Scenario scenario, Policy policy)
    : TensorStudy(std::move(program), scenario, std::move(policy), std::nullopt) {}

TensorStudy::TensorStudy(
    performance::TensorProgram program,
    Scenario scenario,
    Policy policy,
    std::optional<Count> new_tokens
)
    : program_(std::move(program)),
      scenario_(scenario),
      policy_(std::move(policy)),
      tokens_(prompt_split(scenario_, policy_, new_tokens).second),
      context_growth_(program_.decode_growth()) {
    if (scenario.generated > std::numeric_limits<Count>::max() - scenario.prompt)
        throw std::overflow_error("prompt + generated context exceeds the position range");
    for (const auto* axis : {"B", "T", "S"})
        if (program_.state_depends_on(axis))
            throw std::invalid_argument(
                std::string("tensor parameters must be independent of ") + axis
            );
    if (!policy_.tp_degrees.empty() && policy_.tp_degrees.front() != 1)
        throw std::invalid_argument(
            "Tensor program requires TP=1; provide a decoder or allow replication"
        );
    batches_ = batch_domain();
}

Outcome
TensorStudy::assess(const Offer& offer) const {
    if (!offer.devices)
        throw std::invalid_argument("deployment requires at least one device");
    const Budget budget{scenario_, offer.hourly_usd * offer.devices};
    Outcome layout{};
    layout.degree = 1;
    layout.replicas = offer.devices;
    layout.fleet_hourly_usd = budget.hourly_usd;
    const performance::TensorDemand work = prompt_demand(probe_batch());
    layout.weights_bytes = work.parameters * offer.precision.weight_bytes
                           + work.buffer_bytes(offer.precision.activation_bytes);
    layout.max_batch = capacity(offer, layout.weights_bytes);
    layout.fits_vram = layout.max_batch > 0;
    if (layout.fits_vram && policy_.max_concurrency > 0) {
        const Count cap = std::max<Count>(1, policy_.max_concurrency / std::max<Count>(1, layout.replicas));
        layout.max_batch = std::min(layout.max_batch, cap);
    }
    if (layout.fits_vram)
        select_batches(
            layout,
            policy_,
            budget,
            [&](std::span<const Count> batches) { return points(offer, batches); },
            batches_
        );
    return layout;
}

namespace {
template <class StudyType>
std::vector<Comparison>
compare_offers(const StudyType& study, std::span<const Offer> offers) {
    std::vector<Comparison> comparisons;
    comparisons.reserve(offers.size());
    for (std::size_t i = 0; i < offers.size(); ++i)
        comparisons.push_back({i, study.assess(offers[i])});
    std::stable_sort(
        comparisons.begin(),
        comparisons.end(),
        [](const Comparison& a, const Comparison& b) { return rank(a.outcome) < rank(b.outcome); }
    );
    return comparisons;
}

template <class StudyType>
std::vector<Outcome>
sweep_formats(const StudyType& study, std::span<const Offer> precisions) {
    std::vector<Outcome> results;
    results.reserve(precisions.size());
    for (const Offer& offer : precisions) {
        Outcome result = study.assess(offer);
        // Keep only the winning point and split in sweep summaries.
        result.grid = std::vector<Batch>{};
        results.push_back(std::move(result));
    }
    return results;
}

template <class StudyType>
Recommendation
recommend(
    const StudyType& study,
    bool has_experts,
    const Offer& primary,
    std::span<const Offer> precisions,
    std::span<const Offer> comparisons
) {
    for (const Offer& offer : precisions) {
        if (offer.devices != primary.devices)
            throw std::invalid_argument("precision sweep must retain primary fleet size");
    }
    Recommendation
        plan{study.assess(primary), study.sweep(precisions), study.compare(comparisons), false};
    plan.evaluate_expert_offload = has_experts && primary.devices == 1 && !plan.primary.fits_vram;
    return plan;
}
} // namespace

std::vector<Comparison>
Study::compare(std::span<const Offer> offers) const {
    return compare_offers(*this, offers);
}

std::vector<Outcome>
Study::sweep(std::span<const Offer> precisions) const {
    return sweep_formats(*this, precisions);
}

Recommendation
Study::fit(
    const Offer& primary,
    std::span<const Offer> precisions,
    std::span<const Offer> comparisons
) const {
    return recommend(*this, model_.ff.selected > 0, primary, precisions, comparisons);
}

std::vector<Comparison>
TensorStudy::compare(std::span<const Offer> offers) const {
    return compare_offers(*this, offers);
}

std::vector<Outcome>
TensorStudy::sweep(std::span<const Offer> precisions) const {
    return sweep_formats(*this, precisions);
}

Recommendation
TensorStudy::fit(
    const Offer& primary,
    std::span<const Offer> precisions,
    std::span<const Offer> comparisons
) const {
    return recommend(*this, false, primary, precisions, comparisons);
}
} // namespace proofline::planning::deployment
