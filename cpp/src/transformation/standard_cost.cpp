#include "standard_cost.hpp"

#include "bound_types.hpp"
#include "demand_attention_cost.hpp"
#include "graph_fusion_cost.hpp"
#include "machine_extent.hpp"
#include "projection_cost.hpp"
#include "proofline/semantics/computation.hpp"
#include "proofline/semantics/operators.hpp"

#include <algorithm>
#include <cmath>
#include <limits>
#include <unordered_map>
#include <unordered_set>

namespace proofline::transformation::graph_fusion {
namespace standard_cost {
namespace {

using machine::Cost;
using machine::extent;
using machine::Target;
using semantics::Function;
using semantics::Term;
using tensor_ir::StandardPattern;
using Slot = std::size_t;
using Values = std::unordered_map<Id, Slot>;

double
elements(const semantics::ValueType& type) {
    if (!type.shape)
        return 0.;
    double size = 1.;
    for (const auto& dimension : *type.shape)
        size *= extent(dimension);
    return std::isfinite(size) ? size : 0.;
}

struct Buffer {
    double count, bytes;
    Slot birth{}, last{};
    bool saved{};
};

// The matched graph already identifies every tensor boundary. Replay the
// original SSA order, expanding only a recognized helper's result cone.
// Constants, axes and epsilon are host values, and a view keeps its slot.
class Schedule {
public:
    Schedule(const Invocation& invocation, const StandardPattern& op, const Options& options)
        : invocation_(invocation),
          op_(op),
          options_(options),
          target_(options.target ? *options.target : machine::nominal(options.dtype)),
          layout_(machine::storage(target_, options.dtype)) {}

    std::optional<Costs> price(const Kernel*, const kernels::Guard&);

private:
    const Invocation& invocation_;
    const StandardPattern& op_;
    const Options& options_;
    const Target& target_;
    machine::ValueWidths layout_;
    std::vector<Buffer> buffers_;
    std::vector<double> workspace_;
    Cost original_;
    std::size_t columns_{};

    std::optional<Slot> run(std::span<const Step>, Values&, Id, const Function* host);
    std::optional<Cost> attention(const Values&, double);
    void finish(Slot output);
};

std::optional<Slot>
Schedule::run(std::span<const Step> steps, Values& values, Id output, const Function* host) {
    std::unordered_map<std::string_view, Slot> locals;
    std::vector<Slot> inputs;
    for (const Step& item : steps) {
        const Term& t = item.term;
        if (values.contains(t.id))
            continue;
        const auto bind = [&](Slot slot) {
            values[t.id] = slot;
            if (!host)
                return;
            const auto local = semantics::local_binding(*host, t.id);
            if (local.empty())
                return;
            const auto [it, fresh] = locals.try_emplace(local, slot);
            if (!fresh) {
                buffers_[it->second].last = workspace_.size() - 1;
                it->second = slot;
            }
        };
        // The gradient depends on operand arity; traffic depends on storage
        // identity. For square(x) expressed as x*x the two ports read one slot.
        inputs.clear();
        std::size_t ports{};
        for (const Id id : t.inputs)
            if (const auto it = values.find(id); it != values.end()) {
                ++ports;
                if (!std::ranges::contains(inputs, it->second))
                    inputs.push_back(it->second);
            }
        if (inputs.empty())
            continue;
        const Slot first = inputs.front();
        const Buffer& x = buffers_[first];
        std::string_view op = t.op;
        if (op == "call_module" || op == "call_method" || op == "call") {
            if (const auto implementation = semantics::module_op(t.target);
                !implementation.empty()) {
                op = implementation;
            } else {
                if (!options_.modules || !std::ranges::contains(op_.absorbed_calls, t.id))
                    return {};
                const Function* helper = options_.modules->function(t.target);
                if (!helper || helper->outputs.size() != 1)
                    return {};
                const std::size_t parameter = helper->owner.empty() ? 0 : 1;
                if (parameter >= helper->parameters.size())
                    return {};
                const Id root = helper->outputs.front();
                std::unordered_set<Id> cone{root};
                Values args;
                std::vector<Step> body;
                for (auto it = helper->terms.rbegin(); it != helper->terms.rend(); ++it) {
                    if (!cone.contains(it->id))
                        continue;
                    cone.insert(it->inputs.begin(), it->inputs.end());
                    if (it->op == "argument"
                        && semantics::option(*it, "name") == helper->parameters[parameter])
                        args.emplace(it->id, first);
                }
                for (const Term& term : helper->terms)
                    if (cone.contains(term.id))
                        body.push_back({term, term.type});
                const auto result = run(body, args, root, host ? helper : nullptr);
                if (!result)
                    return {};
                bind(*result);
                continue;
            }
        }
        if (op == "view"
            || op == "transpose"
            || op == "float"
            || op == "type_as"
            || op == "attribute"
            || op == "getitem") {
            // The cast-bearing match is priced only on its fp32 fast path.
            bind(first);
            continue;
        }
        const auto step = workspace_.size();
        const bool product = op == "matmul" || op == "bmm";
        const bool reduction =
            op == "mean" || op == "var" || op == "sum" || op == "amax" || op == "max";
        double count = x.count;
        double traffic{};
        const bool save_inputs =
            product
            || op == "square"
            || op == "pow"
            || op == "relu6"
            || op == "clamp"
            || op == "clip"
            || op == "var"
            || op == "amax"
            || ((op == "mul" || op == "div" || op == "true_divide") && ports == 2);
        for (const Slot index : inputs) {
            Buffer& input = buffers_[index];
            input.last = step;
            input.saved |= save_inputs;
            traffic += input.bytes;
            count = std::max(count, input.count);
        }
        if (reduction)
            count = x.count / columns_;
        const bool saved = op == "exp"
                           || op == "rsqrt"
                           || op == "sqrt"
                           || op == "softmax"
                           || op == "sigmoid"
                           || op == "amax";
        Cost cost;
        if (product) {
            const auto& type = item.type;
            count = elements(type);
            if (!count || type.shape->size() < 2)
                return {};
            const auto n = extent(type.shape->back());
            const auto m = extent((*type.shape)[type.shape->size() - 2]);
            const auto k =
                t.id == output ? columns_ : extent(invocation_.inputs.front()->shape->back());
            cost = machine::gemm(target_, m, k, n, static_cast<std::size_t>(count / m / n));
        } else {
            double work = count;
            if (reduction)
                work = x.count * (op == "var" ? 3. : 1.);
            else if (op == "sigmoid" || op == "hardsigmoid")
                work *= 4.;
            else if (op == "softmax")
                work *= 5.;
            else if (op == "relu6" || op == "clamp" || op == "clip")
                work *= 2.;
            const double indices = op == "max" ? count * sizeof(std::int64_t) : 0.;
            cost = machine::estimate(
                target_,
                {.work = work,
                 .bytes = traffic + count * layout_.activations + indices,
                 .launches = 1}
            );
        }
        workspace_.push_back(cost.peak_bytes.value_or(0.));
        original_ = machine::sequence(original_, cost);
        bind(buffers_.size());
        buffers_.push_back({count, count * layout_.activations, step, step, saved});
        // max(dim) returns an int64 index tensor as well as the values.
        if (op == "max")
            buffers_.push_back({count, count * 8., step, step, true});
    }
    for (const auto& [name, slot] : locals)
        buffers_[slot].last = workspace_.size() - 1;
    const auto result = values.find(output);
    if (result == values.end())
        return {};
    return result->second;
}

void
Schedule::finish(Slot output) {
    // At a launch the last-use inputs coexist with the new destination.
    // Forward saves extend lifetimes, rather than counting a second copy.
    std::vector<double> events(workspace_.size() + 1);
    double tape{};
    for (Slot i = 0; i < buffers_.size(); ++i) {
        const auto& buffer = buffers_[i];
        if (!buffer.birth || i == output)
            continue;
        events[buffer.birth] += buffer.bytes;
        if (buffer.saved && options_.training)
            tape += buffer.bytes;
        else
            events[buffer.last + 1] -= buffer.bytes;
    }
    double live{}, peak{};
    for (Slot step = 1; step < workspace_.size(); ++step) {
        live += events[step];
        peak = std::max(peak, live + workspace_[step]);
    }
    original_.peak_bytes = peak;
    if (options_.training)
        original_.saved_activation_bytes = tape;
}

std::optional<Cost>
Schedule::attention(const Values& values, double output_bytes) {
    const auto& inputs = invocation_.inputs;
    const semantics::ValueType* mask_type = inputs.size() == 4 ? inputs.back() : nullptr;
    semantics::ValueType predicate;
    if (op_.invert_mask) {
        // masked_fill excludes true entries; SDPA receives the inverted
        // inclusion mask, whose storage and preparation use boolean lanes.
        predicate = *mask_type;
        predicate.dtype = "bool";
        mask_type = &predicate;
    }
    auto estimate = deploy::tail::price_sdpa(
        target_,
        *inputs[0],
        *inputs[1],
        *inputs[2],
        invocation_.steps.back().type,
        mask_type
    );
    if (!estimate)
        return {};
    Cost cost = std::move(estimate->cost);
    if (options_.training)
        cost.saved_activation_bytes = estimate->heads * estimate->query_length * sizeof(float);
    if (op_.inputs.size() == 4) {
        // Exclusion inversion before SDPA, then the all-masked NaN repair.
        const auto& mask = buffers_[values.at(op_.inputs.back())];
        const auto& dims = *invocation_.inputs.back()->shape;
        const double rows = dims.empty() ? 1. : mask.count / extent(dims.back());
        const auto stage = [&](double work, double bytes, double peak) {
            return machine::estimate(
                target_,
                {.work = work, .bytes = bytes, .launches = 1, .peak_bytes = peak}
            );
        };
        if (op_.invert_mask) {
            *cost.peak_bytes += mask.count;
            cost = machine::sequence(stage(mask.count, 2. * mask.count, mask.count), cost);
        } else {
            cost = machine::sequence(
                cost,
                stage(mask.count, mask.bytes + mask.count, output_bytes + mask.count)
            );
        }
        cost = machine::sequence(
            cost,
            stage(
                mask.count,
                mask.count + rows,
                output_bytes + rows + (op_.invert_mask ? 0. : mask.count)
            )
        );
        cost = machine::sequence(
            cost,
            stage(output_bytes / layout_.activations, 2. * output_bytes + rows, output_bytes + rows)
        );
    }
    return cost;
}

// ATen 2.11 launches one CTA per normalized suffix on CUDA. Its
// vectorized RMSNorm and LayerNorm share a fixed four-warp team. The
// width decides how many of those warps carry four-element loads, not
// how many warp slots the CTA occupies.
// https://github.com/pytorch/pytorch/blob/v2.11.0/aten/src/ATen/native/cuda/layer_norm_kernel.cu#L965-L1064
// https://github.com/pytorch/pytorch/blob/v2.11.0/aten/src/ATen/native/cuda/thread_constants.h#L16-L18
Cost
cuda_normalization(
    const Target& target,
    std::string_view format,
    std::size_t width,
    double rows,
    std::size_t affine,
    double statistics,
    bool rms,
    Cost cost
) {
    const auto& limits = target.limits;
    if (!target.constraints
        || target.constraints->profile().device().vendor != "nvidia"
        || !limits.supported
        || limits.warp_size != 32
        || (format != "fp32" && format != "fp16" && format != "bf16" && format != "fp64"))
        return machine::estimate(target, std::move(cost));

    // The register allocation of a precompiled vendor binary is opaque.
    // Use the optimistic residency ceiling from its known launch resources.
    // A profile incompatible with this particular ATen implementation
    // keeps the generic library quote rather than excluding the provider.
    using occupancy::Count;
    const auto grid = [&](Count threads,
                          Count values_per_lane,
                          double scratch,
                          double requested) -> std::optional<RowGrid> {
        const occupancy::Result allocation = occupancy::evaluate(limits, {1, threads, scratch});
        if (allocation.infeasible)
            return {};
        const double payload = std::ceil(double(width) / (values_per_lane * limits.warp_size));
        return RowGrid{
            rows,
            std::min<double>(allocation.warps_per_cta, payload),
            double(allocation.resident_ctas),
            requested
        };
    };
    const double data = rows * width * target.element_bytes;
    const double write_requests = data * (1. + affine);
    cost.sfu_ops = rows;
    constexpr Count vector = 4;
    constexpr Count warps = 4;
    // Assume aligned contiguous tensors for the fast path, as elsewhere
    // in the source model. FP32 counts must represent the entire suffix.
    if (format != "fp64"
        && width % vector == 0
        && width <= (1ULL << std::numeric_limits<float>::digits)) {
        constexpr double scratch = warps * 3 / 2 * sizeof(float);
        // compute_stats scans X, then the writeback pass reloads X and
        // reads each affine parameter once per logical row.
        std::optional<RowGrid> launch = grid(
            warps * limits.warp_size,
            vector,
            scratch,
            2. * data + write_requests + statistics
        );
        if (!launch)
            return machine::estimate(target, std::move(cost));
        launch->scan_bytes = launch->reread_bytes = data;
        cost.scratch = scratch;
        return price_row_grid(target, *launch, std::move(cost));
    }

    // The scalar fallback separates the statistics from the output pass.
    // Its reduction reserves one WelfordData<acc_t,int64_t> per warp lane.
    // https://github.com/pytorch/pytorch/blob/v2.11.0/aten/src/ATen/native/cuda/block_reduce.cuh#L5
    // https://github.com/pytorch/pytorch/blob/v2.11.0/aten/src/ATen/native/SharedReduceOps.h#L75-L81
    const double scratch = limits.warp_size * (format == "fp64" ? 32. : 24.);
    const std::optional<RowGrid> moments = grid(512, 1, scratch, data + statistics);
    const std::optional<RowGrid> apply = grid(256, 1, 0., data + write_requests + statistics);
    if (!moments || !apply)
        return machine::estimate(target, std::move(cost));
    Cost reduction{
        .work = rows * (width * (rms ? 2. : 3.) + 2.),
        .sfu_ops = rows,
        .bytes = data + statistics,
        .scratch = scratch,
        .launches = 1,
        .peak_bytes = statistics
    };
    cost.work -= reduction.work;
    cost.sfu_ops = 0.;
    return machine::sequence(
        price_row_grid(target, *moments, std::move(reduction)),
        price_row_grid(target, *apply, std::move(cost))
    );
}

std::optional<Costs>
Schedule::price(const Kernel* kernel, const kernels::Guard& guard) {
    const bool device = kernel != nullptr;
    Values inputs;
    double reads{};
    const auto& x = *invocation_.inputs.front();
    if (!x.shape || !elements(x) || !layout_.activations)
        return {};
    const bool rms = op_.op == "rms_norm", layer = op_.op == "layer_norm";
    if ((rms || layer) && x.shape->size() < op_.trailing_axes)
        return {};
    const std::span<const std::string> suffix =
        std::span(*x.shape).last(std::min(op_.trailing_axes, x.shape->size()));
    columns_ = 1;
    for (const std::string& axis : suffix) {
        const auto size = extent(axis);
        if (columns_ > std::numeric_limits<std::size_t>::max() / size)
            return {};
        columns_ *= size;
    }
    const bool sdpa = op_.op == "scaled_dot_product_attention";
    if (sdpa) {
        const auto& k = *invocation_.inputs[1];
        if (x.shape->size() < 2 || !k.shape || k.shape->size() < 2 || !elements(k))
            return {};
        columns_ = extent((*k.shape)[k.shape->size() - 2]);
    }
    const auto format = semantics::element_name(x.dtype.empty() ? options_.dtype : x.dtype);
    if (op_.fp32_only && format != "fp32")
        return {};
    inputs.reserve(op_.inputs.size() + op_.members.size());
    buffers_.reserve(op_.inputs.size() + op_.members.size());
    workspace_.reserve(1 + op_.members.size());
    workspace_.push_back(0.);
    for (std::size_t i = 0; i < op_.inputs.size(); ++i) {
        const Id id = op_.inputs[i];
        const auto& input = *invocation_.inputs[i];
        const double count = elements(input);
        if (!count)
            return {};
        // A learned affine tensor spans exactly the normalized suffix.
        // Matching element counts alone would price a different broadcast.
        if (!sdpa && i && !std::ranges::equal(*input.shape, suffix, {}, extent, extent))
            return {};
        if (!input.dtype.empty() && i != 3 && semantics::element_name(input.dtype) != format)
            return {};
        if (inputs.contains(id))
            continue;
        const bool predicate = i == 3 && op_.invert_mask;
        const bool weight =
            invocation_.definitions && machine::stored_parameter(*invocation_.definitions, id);
        const double bytes = count
                             * (predicate ? 1.
                                : weight  ? layout_.weights
                                          : layout_.activations);
        inputs.emplace(id, buffers_.size());
        buffers_.push_back({count, bytes});
        reads += bytes;
    }
    const auto result = run(invocation_.steps, inputs, op_.root, invocation_.host);
    if (!result || !original_.launches)
        return {};
    finish(*result);
    const Buffer& out = buffers_[*result];
    if (sdpa) {
        auto cost = attention(inputs, out.bytes);
        if (!cost)
            return {};
        return Costs{std::move(original_), std::move(*cost)};
    }
    // Keep useful arithmetic and physical traffic separate. Device rows
    // can reread activations; normalization parameters are consumed once.
    const double rows = out.count / columns_;
    const double work = rms || layer
                            ? out.count * ((rms ? 3. : 5.) + op_.inputs.size() - 1) + 2. * rows
                            : out.count * (op_.op == "hardsigmoid" ? 4. : 5.);
    // Native PyTorch writes the row statistics even in inference. The
    // inference-only device kernel keeps them on chip. They become private
    // forward tape only when the backward pass needs them.
    // https://github.com/pytorch/pytorch/blob/v2.11.0/aten/src/ATen/native/cuda/layer_norm_kernel.cu#L1649-L1655
    // https://github.com/pytorch/pytorch/blob/v2.11.0/aten/src/ATen/native/cuda/layer_norm_kernel.cu#L1772-L1775
    const double statistics =
        !device && (rms || layer) ? rows * (rms ? 1. : 2.) * (format == "fp64" ? 8. : 4.) : 0.;
    Cost named{
        .work = work,
        .bytes = reads + out.bytes + statistics,
        .launches = 1,
        .peak_bytes = statistics
    };
    if (kernel && guard.max_width) {
        const auto width = kernel->program.width().value_or(
            kernel->program.dynamic_axes > 1 ? columns_ : extent(x.shape->back())
        );
        named = estimate_row(
            target_,
            kernel->program,
            options_.backend,
            guard,
            {width, out.count, elements(x) * layout_.activations},
            named
        );
    } else if (rms || layer) {
        named = cuda_normalization(
            target_,
            format,
            columns_,
            rows,
            op_.inputs.size() - 1,
            statistics,
            rms,
            std::move(named)
        );
    } else
        named = machine::estimate(target_, named);
    if (options_.training)
        named.saved_activation_bytes = statistics;
    return Costs{std::move(original_), std::move(named)};
}

} // namespace

Quote
quote(
    const Invocation& invocation,
    const StandardPattern& op,
    const Options& options,
    const Kernel* kernel
) {
    if (invocation.inputs.empty())
        return Unpriced{};
    const auto& result =
        invocation.steps.empty() ? *invocation.inputs.front() : invocation.steps.back().type;
    const auto format = kernel ? std::string(kernel->effective_dtype(options.dtype))
                               : arithmetic_dtype(options, result, invocation.inputs);
    const auto query = options.for_dtype(format);
    kernels::Guard guard;
    if (kernel) {
        // The launch ABI is fixed for this cut. A visit using different
        // arithmetic can fall back; it cannot be priced as the same kernel.
        for (const auto* input : invocation.inputs)
            if (!input->dtype.empty() && semantics::element_name(input->dtype) != format)
                return Unpriced{};
        const auto shape = kernel_shape(*invocation.inputs.front(), kernel->program);
        if (!shape)
            return Unsupported{};
        guard = kernels::plan_kernel(
            kernel->program,
            options.backend,
            format,
            contract(options.numerics),
            *shape
        );
        if (!guard.supported)
            return Unsupported{};
    }
    if (invocation.steps.size() != op.members.size()
        || (!op.absorbed_calls.empty() && !options.modules))
        return Unpriced{};
    auto price = Schedule(invocation, op, query).price(kernel, guard);
    if (!price)
        return Unpriced{};
    return std::move(*price);
}

Terms
reference_terms(const tensor_ir::Function& function, const Options& options) {
    if (!options.modules || (function.edits.empty() && function.inlines.empty()))
        return {};
    const auto* original = options.modules->function(function.symbol);
    if (!original)
        return {};
    Terms reference;
    reference.reserve(original->terms.size());
    for (const semantics::Term& term : original->terms)
        reference.emplace(term.id, &term);
    return reference;
}

} // namespace standard_cost

bool
price_standard(
    const Terms& terms,
    const Terms& reference,
    const tensor_ir::StandardPattern& pattern,
    const Options& options,
    const Kernel* kernel,
    Choice& choice
) {
    // Inlining reuses the call ID for the helper's final operation, and
    // CSE can remove a member ID altogether. The reference pays for the
    // original operations while the projected inputs supply workload types.
    const auto& original = reference.empty() ? terms : reference;
    const auto region = [&](const BoundTypes* types) {
        standard_cost::Invocation invocation;
        invocation.definitions = &terms;
        invocation.inputs.reserve(pattern.inputs.size());
        invocation.steps.reserve(pattern.members.size());
        for (const Id id : pattern.inputs)
            invocation.inputs.push_back(types ? &types->type(id) : &operand_type(terms, id));
        for (const Id id : pattern.members) {
            const auto found = original.find(id);
            if (found == original.end())
                break;
            const auto& step = *found->second;
            const auto scheduled = terms.find(id);
            const auto& type = scheduled == terms.end() ? step.type
                               : types                  ? types->type(id)
                                                        : scheduled->second->type;
            invocation.steps.push_back({step, type});
        }
        return invocation;
    };
    const auto invocation = region(nullptr);
    auto estimate = standard_cost::quote(invocation, pattern, options, kernel);
    if ((options.training || std::holds_alternative<standard_cost::Unpriced>(estimate))
        && !options.visits.empty()
        && invocation.steps.size() == pattern.members.size()) {
        // An attention price also needs the shapes of the two contractions.
        // Eliminated members still belong to the baseline, not current SSA.
        auto slots = pattern.inputs;
        if (pattern.op == "scaled_dot_product_attention")
            for (const Id id : pattern.members)
                if (terms.contains(id))
                    slots.push_back(id);
        BoundTypes types(terms, slots);
        const auto bound = region(&types);
        estimate =
            standard_cost::aggregate(options.visits, [&](const semantics::Invocation& visit) {
                types.specialize(visit);
                return standard_cost::quote(bound, pattern, options, kernel);
            });
    }
    if (auto* costs = std::get_if<standard_cost::Costs>(&estimate)) {
        choice.original = std::move(costs->original);
        choice.alternatives.back().cost = std::move(costs->replacement);
    }
    return !std::holds_alternative<standard_cost::Unsupported>(estimate);
}

} // namespace proofline::transformation::graph_fusion
