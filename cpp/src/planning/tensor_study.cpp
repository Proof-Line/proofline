#include "proofline/planning/tensor_study.hpp"
#include "batch_point.hpp"
#include "proofline/roofline.hpp"
#include "proofline/semantics/dimension.hpp"

#include <algorithm>
#include <array>
#include <cmath>
#include <limits>
#include <stdexcept>

namespace proofline::planning::deployment {
namespace {
using performance::TensorWork;
using performance::TensorDemand;
using Growth = performance::TensorProgram::Growth;

using Times = std::array<double, 4>;

Times
times(const Offer& offer, const TensorDemand& work) {
    const inference::Machine& machine = offer.machine;
    const inference::Precision& precision = offer.precision;
    const double traffic = work.traffic_bytes(precision.weight_bytes, precision.activation_bytes);
    const double tensor = work.tensor_flops + work.weight_reads * precision.unpack_cost;
    const roofline::Bound floor = roofline::evaluate(
        tensor,
        traffic,
        work.stages,
        machine.tensor_rate,
        machine.bandwidth,
        machine.launch_seconds
    );
    return {floor.compute, floor.memory, floor.serial, work.scalar_flops / machine.scalar_rate};
}

double
latency_ms(const Offer& offer, const TensorDemand& work) {
    return 1e3 * std::ranges::max(times(offer, work));
}

// For context-dependent attention, tensor and scalar work can grow as
// S² while transfer time grows as S. Sum a whole interval when one resource
// dominates throughout. The arithmetic is a discrete sum, not a time sample.
template <class Sample>
double
integral(
    const Sample& sample,
    Growth growth,
    Count first,
    Count last,
    const Times& a,
    const Times& b
) {
    const std::size_t winner = std::ranges::max_element(a) - a.begin();
    if (first == last)
        return a[winner];
    if (last == first + 1)
        return a[winner] + std::ranges::max(b);
    const Count mid = first + (last - first) / 2;
    const double n = double(last - first);
    const double trapezoid = (a[winner] + b[winner]) * 0.5 * (n + 1.);
    const bool same = b[winner] == std::ranges::max(b);
    if (same && growth == Growth::Affine)
        return trapezoid;
    const Times m = sample(mid);
    if (same) {
        // A quadratic lies in the convex hull of its three Bernstein
        // coefficients. The endpoints are a and b. Recover its middle
        // control point from m even for uneven halves of an odd interval.
        const double t = double(mid - first) / n;
        Times control{};
        for (std::size_t i = 0; i < control.size(); ++i)
            control[i] = m[i] - (1. - t) * (1. - t) * a[i] - t * t * b[i];
        if (control[winner] == std::ranges::max(control)) {
            const double deviation = m[winner] - std::lerp(a[winner], b[winner], t);
            // Deviation from the chord is proportional to i*(n-i).
            return trapezoid + deviation * (n + 1.) * (n - 1.) / (6. * n * t * (1. - t));
        }
    }
    return integral(sample, growth, first, mid, a, m)
           + integral(sample, growth, mid + 1, last, sample(mid + 1), b);
}
} // namespace

std::vector<Count>
TensorStudy::batch_domain() const {
    if (!program_.depends_on("B"))
        return {1};
    std::vector<Count> domain;
    // Invert the equality and broadcasting constraints emitted by tensor
    // shape transfer. Keep all other predicates on the execution tape.
    for (const std::string& predicate : program_.predicates("B")) {
        std::string_view rhs(predicate);
        const bool broadcast = rhs.starts_with("broadcastable(");
        const bool expand_src = rhs.starts_with("expandable(B, ") && rhs.ends_with(')');
        const bool expand_dst = rhs.starts_with("expandable(") && rhs.ends_with(", B)");
        const bool allow_unit = broadcast || expand_src;
        if (rhs.starts_with("broadcastable(B, ") && rhs.ends_with(')')) {
            rhs.remove_prefix(std::string_view("broadcastable(B, ").size());
            rhs.remove_suffix(1);
        } else if (broadcast && rhs.ends_with(", B)")) {
            rhs.remove_prefix(std::string_view("broadcastable(").size());
            rhs.remove_suffix(4);
        } else if (expand_src) {
            rhs.remove_prefix(std::string_view("expandable(B, ").size());
            rhs.remove_suffix(1);
        } else if (expand_dst) {
            rhs.remove_prefix(std::string_view("expandable(").size());
            rhs.remove_suffix(4);
        } else if (rhs.starts_with("B == "))
            rhs.remove_prefix(5);
        else if (rhs.ends_with(" == B"))
            rhs.remove_suffix(5);
        else
            continue;

        const auto bound = semantics::dimension_expression(rhs);
        if (!bound || std::ranges::contains(bound->names(), "B"))
            continue;
        const auto apply = [&](Count t, Count s) {
            std::vector<double> inputs;
            for (const auto& name : bound->names()) {
                if (name != "T" && name != "S")
                    return; // Normal evaluation reports the missing binding at its source.
                inputs.push_back(double(name == "T" ? t : s));
            }
            const double n = bound->evaluate(inputs);
            if ((broadcast || expand_dst) && n == 1.)
                return;
            if (!(n >= 0. && n < double(std::numeric_limits<Count>::max()) && std::trunc(n) == n))
                throw std::invalid_argument("Invalid tensor extent in " + predicate);
            const auto allowed = [&](Count b) { return b == Count(n) || (allow_unit && b == 1); };
            if (domain.empty()) {
                if (allow_unit)
                    domain.push_back(1);
                if (n > 0. && (!allow_unit || Count(n) != 1))
                    domain.push_back(Count(n));
            } else {
                std::erase_if(domain, [&](Count b) { return !allowed(b); });
            }
            if (domain.empty())
                throw std::invalid_argument("No common positive batch size satisfies " + predicate);
        };
        apply(tokens_, scenario_.prompt);
        if (scenario_.generated) {
            const bool varies = std::ranges::contains(bound->names(), "S");
            const Count steps = varies ? scenario_.generated : 1;
            for (Count i = 0; i < steps; ++i)
                apply(1, scenario_.prompt + i + 1);
        }
    }
    return domain;
}

TensorWork
TensorStudy::prefill(Count batch) const {
    return prompt_demand(batch);
}

TensorDemand
TensorStudy::prompt_demand(Count batch) const {
    return program_.demand(
        {{"B", double(batch)}, {"T", double(tokens_)}, {"S", double(scenario_.prompt)}}
    );
}

TensorWork
TensorStudy::decode(Count batch, Count step) const {
    return decode_demand(batch, step);
}

TensorDemand
TensorStudy::decode_demand(Count batch, Count step) const {
    if (step >= scenario_.generated)
        throw std::invalid_argument("decode step outside generation interval");
    return program_.demand(
        {{"B", double(batch)}, {"T", 1.}, {"S", double(scenario_.prompt + step + 1)}}
    );
}

double
TensorStudy::peak_activations(Count batch) const {
    return peak(batch, {});
}

double
TensorStudy::peak_activation_bytes(Count batch, double activation_bytes) const {
    if (!(activation_bytes > 0. && std::isfinite(activation_bytes)))
        throw std::invalid_argument("expected a positive finite activation width");
    return peak(batch, activation_bytes);
}

double
TensorStudy::peak(Count batch, std::optional<double> activation_bytes) const {
    const auto measure = [&](const TensorDemand& demand) {
        return activation_bytes ? demand.peak_bytes(*activation_bytes) : demand.peak_activations;
    };
    double peak = measure(prompt_demand(batch));
    // Sums/products of nonnegative extents are nondecreasing. Maxima
    // over distinct live sets therefore peak at the final decode step.
    const Count steps = scenario_.generated;
    if (steps && context_growth_ != Growth::General)
        return std::max(peak, measure(decode_demand(batch, steps - 1)));
    for (Count i = 0; i < steps; ++i)
        peak = std::max(peak, measure(decode_demand(batch, i)));
    return peak;
}

Count
TensorStudy::capacity(const Offer& offer, double weights) const {
    const auto& machine = offer.machine;
    if (!(machine.tensor_rate > 0
          && machine.scalar_rate > 0
          && machine.bandwidth > 0
          && machine.launch_seconds >= 0
          && offer.precision.activation_bytes > 0))
        throw std::invalid_argument("tensor deployment needs positive rates and activation width");
    const double available = offer.usable_bytes * policy_.kv_pool_util - weights;
    const auto fits = [&](Count batch) {
        return peak(batch, offer.precision.activation_bytes) <= available;
    };
    if (!batches_.empty()) {
        for (auto it = batches_.rbegin(); it != batches_.rend(); ++it)
            if (fits(*it))
                return *it;
        return 0;
    }
    if (!fits(1))
        return 0;
    // Peak live sets can contain both fixed and batched temporaries. Invert
    // the actual footprint rather than scaling the one-request peak.
    Count lo = 1;
    Count hi = 2;
    while (fits(hi)) {
        if (hi > std::numeric_limits<Count>::max() / 2)
            throw std::overflow_error("unbounded tensor batch; bind B to a fixed invocation size");
        lo = hi;
        hi *= 2;
    }
    while (hi - lo > 1) {
        const Count mid = lo + (hi - lo) / 2;
        if (fits(mid))
            lo = mid;
        else
            hi = mid;
    }
    return lo;
}

double
TensorStudy::decode_ms(const Offer& offer, Count batch) const {
    if (context_growth_ == Growth::Constant)
        return latency_ms(offer, decode_demand(batch, 0));
    if (context_growth_ != Growth::General) {
        const auto sample = [&](Count step) { return times(offer, decode_demand(batch, step)); };
        const Count last = scenario_.generated - 1;
        return 1e3
               * integral(sample, context_growth_, 0, last, sample(0), sample(last))
               / scenario_.generated;
    }
    double total = 0;
    for (Count step = 0; step < scenario_.generated; ++step)
        total += latency_ms(offer, decode_demand(batch, step));
    return total / scenario_.generated;
}

std::vector<inference::BatchPoint>
TensorStudy::points(const Offer& offer, std::span<const Count> batches) const {
    const inference::Replica
        replica{0., 0., double(policy_.chunked_prefill), offer.devices, tokens_};
    const double ttft = latency_ms(offer, prompt_demand(probe_batch()));
    std::vector<inference::BatchPoint> result;
    result.reserve(batches.size());
    for (const Count batch : batches) {
        const double prefill = latency_ms(offer, prompt_demand(batch));
        if (scenario_.generated) {
            result.push_back(generation_point(
                replica,
                batch,
                scenario_.generated,
                ttft,
                decode_ms(offer, batch),
                prefill
            ));
        } else {
            result.push_back({batch, prefill, 0., 0., 0., prefill});
        }
    }
    return result;
}
} // namespace proofline::planning::deployment
