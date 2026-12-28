#include "bound_types.hpp"
#include "graph_fusion_composition.hpp"
#include "graph_fusion_cost.hpp"
#include "product_inventory.hpp"
#include "projection_cost.hpp"
#include "proofline/semantics/projection.hpp"
#include "proofline/semantics/value_kind.hpp"
#include "proofline/transformation/launch_fit.hpp"

#include <algorithm>
#include <array>
#include <cmath>
#include <limits>
#include <stdexcept>
#include <tuple>
#include <unordered_set>

namespace proofline::transformation::graph_fusion {
namespace {
LaunchSample
sample(const Kernel& kernel, const Terms& terms, const BoundTypes* bound = nullptr) {
    const auto type = [&](Id id) -> const semantics::ValueType& {
        return bound ? bound->type(id) : operand_type(terms, id);
    };
    const auto& program = kernel.program;
    LaunchSample result{};
    const auto& input = type(kernel.inputs.front()).shape;
    if (input && !input->empty()) {
        result.m = 1;
        const auto axes = program.normalized_shape.empty() ? program.dynamic_axes
                                                           : program.normalized_shape.size();
        for (std::size_t i = 0; i + axes < input->size(); ++i) {
            const auto dim = machine::extent((*input)[i]);
            if (!dim || result.m > kernels::Guard::max_elements / dim) {
                result.m = 0;
                break;
            }
            result.m *= dim;
        }
        result.k = program.width().value_or(machine::extent(input->back()));
        if (program.dynamic_axes > 1) {
            if (input->size() < program.dynamic_axes)
                return {};
            for (std::size_t i = 2; i <= program.dynamic_axes; ++i) {
                const auto dim = machine::extent((*input)[input->size() - i]);
                if (!dim || result.k > kernels::Guard::max_elements / dim) {
                    result.k = 0;
                    break;
                }
                result.k *= dim;
            }
        }
    }
    if (program.family == kernels::KernelFamily::Gemm) {
        const Id right = kernel.inputs[kernel.inputs.size() - 1 - program.bias];
        const auto& weight = type(right).shape;
        if (weight && weight->size() == 2) {
            const bool transposed = program.transpose_b || kernel.prepared_weight.has_value();
            result.n = machine::extent((*weight)[transposed ? 0 : 1]);
            if (!result.k)
                result.k = machine::extent((*weight)[transposed ? 1 : 0]);
        }
    }
    return result;
}
} // namespace

bool
fit_candidate(Candidate& candidate, const Terms& terms, const Options& options) {
    if (!options.target)
        return true;
    for (auto& launch : candidate.launches) {
        Kernel& kernel = launch.kernel;
        if (kernel.implementation != Implementation::Generated)
            continue;
        const auto dtype = kernel.effective_dtype(options.dtype);
        const auto numerics = contract(options.numerics);
        const LaunchSample local = sample(kernel, terms);
        std::vector<LaunchSample> visits;
        if (!options.visits.empty()
            && (!local.m
                || !local.k
                || (kernel.program.family == kernels::KernelFamily::Gemm && !local.n))) {
            BoundTypes bound(terms, kernel.members);
            for (const auto& visit : options.visits) {
                if (!visit.count)
                    continue;
                bound.specialize(visit);
                LaunchSample& shape = visits.emplace_back(sample(kernel, terms, &bound));
                shape.weight = static_cast<double>(visit.count);
            }
        }
        const std::span<const LaunchSample> workload =
            visits.empty() ? std::span<const LaunchSample>(&local, 1) : visits;
        std::string issue = fit_launch(
            kernel.program,
            options.backend,
            dtype,
            numerics,
            *options.target,
            launch.prelude.has_value(),
            &launch.adjustment,
            workload,
            &launch.domain,
            launch.prelude ? launch.prelude->input_count : 1,
            options.launches,
            options.training
        );
        if (!issue.empty()) {
            candidate.port_issue =
                PortIssue{launch.root, PortIssue::Kind::Resource, std::move(issue)};
            return false;
        }
    }
    return true;
}

void
apply_product_trial(
    const tensor_ir::Function& function,
    const Options& options,
    Choice& choice,
    std::string_view key,
    std::string_view trial
) {
    const auto invalid = [&](std::string_view reason) {
        return std::invalid_argument(
            std::string(key) + " = " + std::string(trial) + ": " + std::string(reason)
        );
    };
    const Options local = options.for_dtype(choice.dtype);
    if (!local.target || !local.target->constraints || local.backend != kernels::Backend::Triton)
        throw invalid("expected a physical Triton target");
    Terms terms;
    for (const auto& block : function.compute_blocks())
        for (const auto& instruction : block.instructions)
            terms.emplace(instruction.term.id, &instruction.term);
    for (Candidate& candidate : choice.alternatives) {
        const auto prefix =
            "product:" + choice.id + ":" + std::string(name(candidate.strategy)) + ":";
        for (auto& launch : candidate.launches) {
            if (key != prefix + std::to_string(launch.root))
                continue;
            Kernel& kernel = launch.kernel;
            if (candidate.port_issue
                || kernel.implementation != Implementation::Generated
                || kernel.program.family != kernels::KernelFamily::Gemm)
                throw invalid("expected an admitted generated GEMM");
            LaunchSample shape = sample(kernel, terms);
            if (!shape.m || !shape.n || !shape.k) {
                BoundTypes bound(terms, kernel.members);
                bool observed = false;
                for (const auto& visit : local.visits) {
                    if (!visit.count)
                        continue;
                    bound.specialize(visit);
                    const LaunchSample next = sample(kernel, terms, &bound);
                    if (observed && shape != next)
                        throw invalid("multiple shapes share this product");
                    observed = true;
                    shape = next;
                }
            }
            const auto dtype = kernel.effective_dtype(local.dtype);
            const auto panels = launch.prelude ? launch.prelude->input_count : 1;
            if (!install_product_trial(
                    kernel.program,
                    launch.domain,
                    *local.target,
                    dtype,
                    shape,
                    panels,
                    trial
                ))
                throw invalid("trial outside this shape, operand panel count or physical domain");
            launch.adjustment = "product_trial";

            // Packed and materialized alternatives share the same logical
            // product before composition, but have different producer costs.
            // Requote only this one, preserving setup and receiver counts.
            Choice quoted = choice;
            quoted.alternatives = {candidate};
            auto& priced = quoted.alternatives.front();
            priced.cost = Pricing(terms, local).mixed(priced);
            if (priced.pack)
                price_projection_pack(terms, local, *priced.pack, quoted);
            else
                price_bound_shapes(terms, local, quoted);
            candidate = std::move(priced);
            return;
        }
    }
    throw invalid("unknown physical strategy or launch root");
}

void
schedule_product(Kernel& kernel, const Terms& terms, const Options& options, bool prelude) {
    kernels::KernelProgram& program = kernel.program;
    if (options.backend != kernels::Backend::Triton
        || program.family != kernels::KernelFamily::Gemm)
        return;
    // Portable structural queries retain their historical shape heuristic.
    // Physical queries construct the legal domain once per launch below.
    if (has_launch_limits(options.target))
        return;
    const LaunchSample shape = sample(kernel, terms);
    const auto left = machine::projection_matrix(operand_type(terms, kernel.inputs.front()));
    program.matrix = kernels::MatrixSchedule::triton(
        left ? left->rows : 0,
        shape.n,
        kernel.effective_dtype(options.dtype),
        program.transpose_b,
        prelude
    );
}

bool
bind_normalization(
    Kernel& kernel,
    const semantics::Normalization& norm,
    const semantics::ValueType& input,
    kernels::KernelFamily family
) {
    // Keep an observed suffix's rank separate from its current values.
    // A literal suffix, by contrast, constrains each individual extent.
    if (!norm.axes || (input.shape && input.shape->size() < norm.axes))
        return false;
    kernels::KernelProgram& program = kernel.program;
    program.normalized_shape = norm.shape;
    if (program.normalized_shape.empty())
        program.dynamic_axes = norm.axes;
    for (std::size_t i = 0; i < program.normalized_shape.size(); ++i) {
        if (program.normalized_shape[i])
            continue;
        if (!input.shape)
            return false;
        const auto extent = semantics::integer((*input.shape)[input.shape->size() - norm.axes + i]);
        if (!extent || *extent <= 0)
            return false;
        program.normalized_shape[i] = static_cast<std::size_t>(*extent);
    }
    kernel.rank = norm.rank;
    kernel.width = program.width();
    kernel.live_epsilon = norm.live_epsilon;
    const bool layer = family == kernels::KernelFamily::LayerNorm;
    program.family = family;
    program.weight = layer && norm.weight.has_value();
    program.bias = (layer ? norm.bias : norm.weight).has_value();
    program.epsilon = norm.epsilon;
    // PyTorch reduces FP16/BF16/FP32 RMSNorm in FP32. Resolve the
    // default on the physical program; a live epsilon has its own port.
    if (!norm.live_epsilon && !norm.epsilon)
        program.epsilon = layer ? 1e-5 : std::numeric_limits<float>::epsilon();
    return true;
}

namespace {
using kernels::KernelFamily;
using kernels::Op;
using semantics::Id;
using semantics::Term;
using Ids = std::vector<Id>;
using Name = std::string_view;
constexpr Id missing = -1;

bool
pure(const Term& term) {
    return term.effect == semantics::Effect::Pure
           && !term.alias
           && term.writes.empty()
           && term.dependencies.empty()
           && !term.attributes.contains("starred")
           && !term.attributes.contains("unbound_operands");
}

bool
concrete(Name extent) {
    return !extent.empty() && extent.find_first_not_of("0123456789") == Name::npos;
}

// The launcher indexes a peer by (offset / span) % numel. Its varying
// axes must therefore be one contiguous run, ignoring size-one output
// axes. Unknown extents remain subject to the dynamic span computation.
bool
broadcast(const semantics::Shape& output, const semantics::Shape& peer) {
    if (peer.size() > output.size())
        return false;
    bool varying = false, closed = false;
    for (std::size_t i = 0; i < peer.size(); ++i) {
        const Name extent = output[output.size() - peer.size() + i];
        const Name size = peer[i];
        if (!concrete(size))
            continue;
        if (size == "1") {
            if (varying && concrete(extent) && extent != "1")
                closed = true;
        } else {
            if (closed || (concrete(extent) && extent != size))
                return false;
            varying = true;
        }
    }
    return true;
}

// Only transform SSA result IDs into per-kernel slot numbers after all
// edges entering the cut have been assigned an operand.
struct Step {
    Op op;
    Ids operands;
    std::optional<double> literal{};
};

class Lowering {
    const Terms& terms_;
    std::unordered_set<Id> members_;
    Kernel kernel_{{KernelFamily::Pointwise, 0, {}}, {}, {}};
    std::vector<std::pair<Id, Step>> steps_;
    Id product_ = missing;
    Ids affine_;
    std::optional<Id> row_domain_;

    const Term*
    get(Id id) const {
        const auto it = terms_.find(id);
        return it == terms_.end() ? nullptr : it->second;
    }

    Id
    row(const Term& term) {
        kernels::KernelProgram& program = kernel_.program;
        if (term.op == "softmax") {
            const auto axis = semantics::last_axis(term, terms_);
            if (!axis)
                return missing;
            kernel_.rank = axis->rank;
            program.family = KernelFamily::Softmax;
            return axis->input;
        }
        const auto norm = semantics::normalization(term, terms_);
        if (!norm)
            return missing;
        if (norm->domain && norm->input != *norm->domain)
            row_domain_ = norm->domain;
        const Term* activation = get(row_domain_.value_or(norm->input));
        const KernelFamily family =
            term.op == "layer_norm" ? KernelFamily::LayerNorm : KernelFamily::RmsNorm;
        if (!bind_normalization(
                kernel_,
                *norm,
                activation ? activation->type : semantics::ValueType{},
                family
            ))
            return missing;
        if (norm->weight)
            affine_.push_back(*norm->weight);
        if (norm->bias)
            affine_.push_back(*norm->bias);
        return norm->input;
    }

    std::optional<Step>
    pointwise(const Term& term) const {
        const Name op = term.op;
        const semantics::ParameterNames formals = semantics::parameter_names(term.op);
        if (formals.size() >= 2 && formals[1] == "other") {
            const std::optional<std::array<Id, 2>> inputs =
                semantics::binary_operands(terms_, term);
            const std::optional<Op> opcode = kernels::scalar_opcode(op, 2);
            if (!inputs || !opcode)
                return {};
            return Step{*opcode, {(*inputs)[0], (*inputs)[1]}};
        }
        std::array<Id, 3> args;
        if (!semantics::bind_operands(term, args) || args[0] == missing)
            return {};
        if (op == "where") {
            if (args[1] == missing || args[2] == missing)
                return {};
            return Step{Op::Where, {args[0], args[1], args[2]}};
        }
        if (op == "pow") {
            if (semantics::number(terms_, term, args[1], "exponent") != 2.)
                return {};
            return Step{Op::Square, {args[0]}};
        }
        if (op == "gelu") {
            const auto mode = semantics::gelu_mode(term, terms_);
            if (!mode)
                return {};
            return Step{*mode == semantics::GeluMode::Tanh ? Op::GeluTanh : Op::Gelu, {args[0]}};
        }
        if (formals.size() == 2 && formals[1] == "inplace") {
            const auto inplace = semantics::operand(terms_, term, args[1], "inplace");
            if ((!inplace && args[1] != missing)
                || semantics::operator_effect({}, inplace, {}, false) != semantics::Effect::Pure)
                return {};
        } else if (args[1] != missing)
            return {};
        const std::optional<Op> opcode = kernels::scalar_opcode(op, 1);
        if (!opcode)
            return {};
        return Step{*opcode, {args[0]}};
    }

    bool
    tensor(Id id) const {
        if (id == missing)
            return false;
        const Term* term = get(id);
        if (!term)
            return true; // An enclosing scope can supply an untyped capture.
        return semantics::is_tensor_operand(*term);
    }

    bool
    product(const Term& term, Id result, Id bias = missing) {
        if (kernel_.program.family != KernelFamily::Pointwise || !kernel_.inputs.empty())
            return false;
        const std::optional<semantics::Projection> map = semantics::projection(term, terms_);
        if (!map || !tensor(map->input) || !tensor(map->weight))
            return false;
        if (map->bias) {
            if (bias != missing)
                return false;
            bias = *map->bias;
        }
        kernels::KernelProgram& program = kernel_.program;
        program.family = KernelFamily::Gemm;
        program.transpose_b = !map->transpose;
        if (map->matrix_only)
            kernel_.rank = 2;
        // The GEMM ABI consumes the original storage. Each transposed view
        // toggles the address map, including a view of another transpose.
        Id rhs = map->weight;
        while (const Term* right = get(rhs)) {
            const auto transpose = semantics::matrix_transpose(*right, terms_);
            if (!transpose)
                break;
            kernel_.members.push_back(rhs);
            rhs = transpose->input;
            program.transpose_b = !program.transpose_b;
        }
        if (const Term* b = get(rhs); b && b->type.shape && b->type.shape->size() != 2)
            return false;
        kernel_.inputs = {map->input, rhs};
        if (bias != missing) {
            const Term* b = get(bias);
            if (!tensor(bias) || (b && b->type.shape && b->type.shape->size() != 1))
                return false;
            kernel_.inputs.push_back(bias);
            program.bias = true;
        }
        product_ = result;
        kernel_.members.push_back(term.id);
        if (term.id != result)
            kernel_.members.push_back(result);
        return true;
    }

    // A matrix and its epilogue form a single accumulator stream. All other
    // tensor operands must live outside that GEMM, except a column bias.
    bool
    collect(Id root) {
        struct Frame {
            Id id;
            std::optional<Step> emit{};
        };

        std::vector<Frame> stack{{root}};
        std::unordered_set<Id> visited;
        while (!stack.empty()) {
            auto [id, emit] = std::move(stack.back());
            stack.pop_back();
            if (emit) {
                steps_.emplace_back(id, std::move(*emit));
                kernel_.members.push_back(id);
                continue;
            }
            if (!visited.insert(id).second)
                continue;
            if (const auto literal = semantics::number(terms_, id)) {
                steps_.emplace_back(id, Step{Op::Constant, {}, *literal});
                continue;
            }
            const Term* term = get(id);
            if (!tensor(id))
                return false;
            if (!term
                || !members_.contains(id)
                || term->op == "argument"
                || term->op == "parameter"
                || term->op == "member") {
                if (kernel_.program.family == KernelFamily::Gemm)
                    return false;
                kernel_.inputs.push_back(id);
                continue;
            }
            if (!pure(*term))
                return false;
            if (semantics::is_projection(*term)) {
                if (!product(*term, id))
                    return false;
                continue;
            }
            auto step = pointwise(*term);
            if (!step)
                return false;
            if (step->op == Op::Add && step->operands.size() == 2) {
                const auto& operands = step->operands;
                bool folded = false;
                for (std::size_t i : {0, 1}) {
                    const Id input = operands[i], bias = operands[1 - i];
                    const Term* child = get(input);
                    if (child
                        && semantics::is_projection(*child)
                        && members_.contains(input)
                        && tensor(bias)
                        && !members_.contains(bias)) {
                        if (!product(*child, id, bias))
                            return false;
                        folded = true;
                        break;
                    }
                }
                if (folded)
                    continue;
            }
            const auto position = stack.size();
            stack.push_back({id, std::move(step)});
            for (std::size_t index = stack[position].emit->operands.size(); index > 0; --index)
                stack.push_back({stack[position].emit->operands[index - 1]});
        }
        return true;
    }

    bool
    order_inputs(const Term& root) {
        if (kernel_.inputs.empty())
            return false;
        const auto shape = [&](Id id) -> const semantics::Shape* {
            const Term* term = get(id);
            return term && term->type.shape ? &*term->type.shape : nullptr;
        };
        // The first input defines the output iteration domain. For b + x,
        // choose x as the launch base and remap uses, preserving subtraction
        // and comparisons in their source order as well.
        auto& inputs = kernel_.inputs;
        if (kernel_.program.family != KernelFamily::Gemm) {
            const auto priority = [&](Id id) {
                const auto* dims = shape(id);
                // A learned channel vector can have a known shape even
                // when the activation's batch dimensions are still opaque.
                const Term* operand = get(id);
                const bool vector = operand
                                    && (operand->op == "parameter" || operand->op == "member")
                                    && (!dims || dims->size() <= 1);
                return std::tuple{
                    dims && root.type.shape && *dims == *root.type.shape,
                    !vector,
                    dims ? dims->size() : std::size_t{0},
                    dims ? std::ranges::count_if(*dims, [](const auto& d) { return d != "1"; }) : 0
                };
            };
            // A normalization can name a prelude operand's suffix directly.
            // Its tensor must own the launch domain in this case: a smaller
            // broadcast operand would otherwise describe a different row.
            const auto first = row_domain_ ? std::ranges::find(inputs, *row_domain_)
                                           : std::ranges::max_element(inputs, {}, priority);
            if (first == inputs.end())
                return false;
            std::iter_swap(inputs.begin(), first);
            const auto* full = shape(inputs.front());
            for (std::size_t i = 1; i < inputs.size(); ++i) {
                const auto* other = shape(inputs[i]);
                if (full && other) {
                    if (*full == *other)
                        continue;
                    if (!broadcast(*full, *other))
                        return false;
                }
                kernel_.program.broadcast_inputs.push_back(i);
            }
        }
        if (const auto* dims = shape(inputs.front())) {
            if (kernel_.rank && dims->size() != *kernel_.rank)
                return false;
            if (kernel_.program.family == KernelFamily::Gemm && dims->empty())
                return false;
            const auto& suffix = kernel_.program.normalized_shape;
            if (dims->size() < suffix.size())
                return false;
            for (std::size_t i = 0; i < suffix.size(); ++i) {
                const auto& actual = (*dims)[dims->size() - suffix.size() + i];
                if (concrete(actual) && actual != std::to_string(suffix[i]))
                    return false;
            }
        }
        return true;
    }

public:
    Lowering(const Terms& terms, std::span<const Id> members)
        : terms_(terms),
          members_(members.begin(), members.end()) {}

    std::optional<Kernel>
    lower(Id root) {
        const Term* end = get(root);
        if (!end || !pure(*end))
            return {};
        members_.insert(root);
        const bool reduction =
            end->op == "rms_norm" || end->op == "layer_norm" || end->op == "softmax";
        const Id value = reduction ? row(*end) : root;
        if (value == missing || !collect(value) || !order_inputs(*end))
            return {};
        if (reduction) {
            kernel_.members.push_back(root);
            for (const Id parameter : affine_) {
                if (!tensor(parameter))
                    return {};
                kernel_.inputs.push_back(parameter);
            }
        }
        auto& program = kernel_.program;
        program.input_count = kernel_.inputs.size();
        std::unordered_map<Id, std::size_t> slots;
        if (product_ != missing)
            slots.emplace(product_, 0);
        else
            for (std::size_t i = 0; i < kernel_.inputs.size(); ++i)
                slots.emplace(kernel_.inputs[i], i);
        for (const auto& [id, step] : steps_) {
            std::vector<std::size_t> uses;
            uses.reserve(step.operands.size());
            for (Id input : step.operands) {
                const auto slot = slots.find(input);
                if (slot == slots.end())
                    return {};
                uses.push_back(slot->second);
            }
            slots.emplace(id, program.input_count + program.program.size());
            program.program.emplace_back(step.op, std::move(uses), step.literal);
        }
        // Reuse the native emitter's operand typing (tensor/predicate/scalar,
        // reserved ports, argument count) before advertising the alternative.
        kernels::check_program(program);
        return std::move(kernel_);
    }
};
} // namespace

std::optional<Kernel>
lower(const Terms& terms, Id root, std::span<const Id> members) {
    try {
        return Lowering(terms, members).lower(root);
    } catch (const std::invalid_argument&) {
        return {};
    }
}

} // namespace proofline::transformation::graph_fusion
