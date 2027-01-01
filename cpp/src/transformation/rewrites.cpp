#include "proofline/transformation/rewrites.hpp"
#include "machine_chain.hpp"
#include "product_order.hpp"
#include "proofline/transformation/identities.hpp"
#include "proofline/transformation/machine_plan.hpp"
#include "proofline/transformation/projections.hpp"

#include <algorithm>
#include <map>
#include <stdexcept>
#include <unordered_map>
#include <unordered_set>

namespace proofline::transformation::rewrites {
namespace {
using semantics::Id;
using semantics::Operation;
using Kind = OperationKind;

AlgebraOp
algebra(Kind kind) {
    switch (kind) {
    case Kind::Add:
        return AlgebraOp::Add;
    case Kind::Subtract:
        return AlgebraOp::Subtract;
    case Kind::Multiply:
        return AlgebraOp::Multiply;
    case Kind::Divide:
        return AlgebraOp::Divide;
    case Kind::Linear:
        return AlgebraOp::Affine;
    default:
        return AlgebraOp::Other;
    }
}

bool
same_type(const Operation& a, const Operation& b) {
    return a.shape && a.shape == b.shape && !a.dtype.empty() && a.dtype == b.dtype;
}

bool
matrix(const Operation& op) {
    return op.shape && op.shape->size() == 2 && (*op.shape)[0] >= 0 && (*op.shape)[1] >= 0;
}

bool
protects_parents(const Operation& op, const Traits& traits) {
    return traits.observes_identity
           || op.effect == semantics::Effect::Opaque
           || op.effect == semantics::Effect::Write
           || op.effect == semantics::Effect::Host
           || op.effect == semantics::Effect::State;
}

bool
observes_layout_trait(const Operation& op, const Traits& traits) {
    return traits.observes_layout
           || traits.kind == Kind::ObserveLayout
           || op.effect == semantics::Effect::Opaque;
}

struct StorageGuards {
    std::unordered_set<Id> protected_storage;
    std::unordered_set<Id> observable_storage;

    [[nodiscard]] bool
    escapes(const Operation& op) const {
        return op.observable
               || observable_storage.contains(op.storage)
               || protected_storage.contains(op.storage);
    }
};

StorageGuards
compute_storage_guards(const semantics::Region& region, std::span<const Traits> traits) {
    StorageGuards guards;
    bool external_write = false;
    const auto& ops = region.operations();
    for (std::size_t i = 0; i < ops.size(); ++i) {
        const Operation& op = ops[i];
        if (op.observable)
            guards.observable_storage.insert(op.storage);
        if (op.effect == semantics::Effect::Write
            || op.effect == semantics::Effect::State
            || op.effect == semantics::Effect::Opaque)
            guards.protected_storage.insert(op.storage);
        for (const Id root : op.write_storages)
            external_write |= region.at(root).parents.empty();
        if (protects_parents(op, traits[i])) {
            for (const Id parent : op.parents) {
                const Id root = region.at(parent).storage;
                guards.protected_storage.insert(root);
                if (op.effect == semantics::Effect::Opaque)
                    external_write |= region.at(root).parents.empty();
            }
        }
    }

    // Parentless roots may come from overlapping external bindings. Do not
    // replace an allocation with a reference that could change before use.
    // This is a may-alias guard, not a reason to merge SSA storage versions.
    if (external_write) {
        for (const Operation& op : ops)
            if (op.parents.empty())
                guards.protected_storage.insert(op.storage);
    }
    return guards;
}

bool
foldable_affine_bn(
    const Operation& affine_op,
    const Traits& affine_traits,
    const Operation& norm_op,
    const Traits& norm_traits
) {
    if (norm_traits.kind != Kind::BatchNorm
        || norm_op.barrier
        || norm_op.inputs.size() != 1
        || norm_op.inputs.front() != affine_op.id
        || affine_op.barrier
        || affine_traits.out_features != norm_traits.in_features)
        return false;
    // BatchNorm1d uses axis 1; Linear uses the final dimension (match only on 2D).
    if (affine_traits.kind == Kind::Linear)
        return matrix(affine_op) && (norm_traits.spatial_dims == 0 || norm_traits.spatial_dims == 1);
    // Conv1d/2d/3d output is (N, C_out, *spatial) only when batched (rank == spatial_dims + 2).
    // Unbatched Conv1d outputs 2D (C_out, L) where channel axis is 0 while BatchNorm1d
    // normalizes axis 1; require known batched rank and matching spatial dimensionality.
    if (affine_traits.kind == Kind::Convolution) {
        if (!affine_op.shape)
            return false;
        if (affine_traits.spatial_dims > 0) {
            return (norm_traits.spatial_dims == 0
                    || norm_traits.spatial_dims == affine_traits.spatial_dims)
                   && affine_op.shape->size() == affine_traits.spatial_dims + 2;
        }
        return affine_op.shape->size() >= 3;
    }
    return false;
}

struct Value {
    const Operation& op;
    const Traits& traits;
    std::size_t epoch;
    Id result;
    std::vector<Id> inputs;
    std::size_t uses{};
    Constant constant{Constant::Unknown};
    bool consumed{};
    bool escapes{};
    bool needs_layout{};
    bool needs_identity{};
};

// This scratch state belongs to a single solve; the original region and
// its source ordinals remain immutable for materialization and diagnostics.
class Planner {
public:
    Planner(
        const semantics::Region& region,
        std::span<const Traits> traits,
        const RewritePolicy& policy,
        const ProductStudy* study = nullptr,
        std::string_view dtype = {},
        ChainQuery* chains = nullptr
    )
        : region_(region),
          traits_(traits),
          policy_(policy),
          study_(study),
          dtype_(dtype),
          chains_(chains) {
        if (traits.size() != region.operations().size())
            throw std::invalid_argument("provide one rewrite trait per region operation");
        guards_ = compute_storage_guards(region, traits);
        std::size_t index = 0, epoch = 0;
        values_.reserve(traits.size());
        for (const Operation& op : region.operations()) {
            const Traits& facts = traits[index++];
            if (op.barrier) {
                ++epoch;
                plan_.effects.push_back(op.id);
            }
            values_.emplace(op.id, Value{op, facts, epoch, op.id, op.inputs});
        }
        // Backward pass: propagate layout-observation and identity-observation
        // demands across alias/view chains so substitution and packing never
        // drop contiguity or storage distinctness required downstream.
        const auto& ops = region.operations();
        for (std::size_t i = ops.size(); i-- > 0;) {
            const Operation& op = ops[i];
            Value& value = at(op.id);
            value.escapes = guards_.escapes(op);
            if (value.escapes || protects_parents(op, value.traits))
                value.needs_identity = true;
            if (observes_layout_trait(op, value.traits)) {
                for (const Id parent : op.parents)
                    at(parent).needs_layout = true;
            }
            if (value.needs_layout) {
                for (const Id parent : op.parents)
                    if (region.at(parent).storage == op.storage)
                        at(parent).needs_layout = true;
            }
            if (value.needs_identity) {
                for (const Id parent : op.parents)
                    if (region.at(parent).storage == op.storage)
                        at(parent).needs_identity = true;
            }
        }
    }

    RewritePlan
    solve() {
        if (fold(false, policy_).apply)
            fold_pairs();
        substitute_values();
        // A guarded source plan also needs the rejection reason and its
        // original slot order. Admission still controls materialization.
        if (admit(Rule::Reassociate, policy_).apply
            || (chains_ && chains_->objective == ChainObjective::Work))
            reassociate();
        if (admit(Rule::Pack, policy_).apply)
            projections();
        const VerificationReport report = verify_rewrite_plan(region_, traits_, policy_, plan_);
        if (!report.valid) {
            const auto& issue = report.issues.front();
            throw std::logic_error(
                "rewrite translation validator rejected unsound plan ("
                + issue.invariant
                + " on op "
                + std::to_string(issue.operation)
                + ": "
                + issue.detail
                + ")"
            );
        }
        return std::move(plan_);
    }

private:
    const semantics::Region& region_;
    std::span<const Traits> traits_;
    const RewritePolicy& policy_;
    const ProductStudy* study_;
    std::string_view dtype_;
    ChainQuery* chains_;
    std::unordered_map<Id, Value> values_;
    StorageGuards guards_;
    std::unordered_map<Id, std::vector<Id>> post_users_;
    RewritePlan plan_;

    Value&
    at(Id id) {
        return values_.at(id);
    }

    void
    fold_pairs() {
        for (const Operation& op : region_.operations()) {
            Value& norm = at(op.id);
            if (norm.traits.kind != Kind::BatchNorm || op.barrier || op.inputs.size() != 1)
                continue;
            Value& affine = at(op.inputs.front());
            if (affine.op.uses != 1
                || affine.escapes
                || affine.epoch != norm.epoch
                || !foldable_affine_bn(affine.op, affine.traits, op, norm.traits))
                continue;
            norm.consumed = affine.consumed = true;
            plan_.edits.push_back({Action::Fold, {op.id, affine.op.id}, affine.inputs});
        }
    }

    bool
    simplify_value(Value& out) {
        const AlgebraOp op = algebra(out.traits.kind);
        if (op == AlgebraOp::Other
            || out.inputs.empty()
            || !out.op.shape
            || out.escapes
            || out.needs_identity)
            return false;
        Value& first = at(out.inputs[0]);
        const bool scalar = out.traits.scalar.has_value();
        const bool affine = op == AlgebraOp::Affine;
        if (out.inputs.size() != (scalar || affine ? 1 : 2))
            return false;
        Value* left = &first;
        Value* right = out.inputs.size() == 2 ? &at(out.inputs[1]) : nullptr;
        if (out.traits.scalar_first)
            std::swap(left, right);
        const auto constant = [&](const Value* operand) {
            if (operand)
                return operand->constant;
            if (out.traits.scalar == 0.)
                return Constant::Zero;
            if (out.traits.scalar == 1.)
                return Constant::One;
            return Constant::Unknown;
        };
        const auto match = [&](const Value* value) {
            return value
                   && !guards_.protected_storage.contains(value->op.storage)
                   && same_type(out.op, value->op)
                   && (!out.needs_layout || value->traits.contiguous_output);
        };
        const Identity replacement = simplify(
            {op,
             constant(left),
             constant(right),
             match(left),
             match(right),
             left == right,
             out.traits.alpha,
             out.traits.bias}
        );
        if (replacement == Identity::Left || replacement == Identity::Right) {
            Value* chosen = replacement == Identity::Left ? left : right;
            out.result = chosen->result;
            Value& root = at(out.result);
            root.needs_layout |= out.needs_layout;
            root.needs_identity |= out.needs_identity;
            plan_.edits.push_back({Action::Substitute, {out.op.id}, {out.result}});
        } else if (replacement == Identity::Zero) {
            // new_zeros materializes a contiguous tensor; if a layout observer
            // reads this value and the operand can carry non-contiguous strides
            // (e.g. a transpose), preserve the original op's stride semantics.
            if (out.needs_layout && !first.traits.contiguous_output)
                return false;
            out.constant = Constant::Zero;
            plan_.edits.push_back({Action::Zero, {out.op.id}, {first.op.id}});
        } else
            return false;
        out.consumed = true;
        return true;
    }

    void
    substitute_values() {
        using Key = std::pair<std::size_t, std::vector<Id>>;
        std::map<Key, Id> expressions;
        for (const Operation& op : region_.operations()) {
            Value& out = at(op.id);
            for (Id& input : out.inputs)
                input = at(input).result;
            if (op.barrier)
                expressions.clear();
            if (out.consumed || op.barrier)
                continue;
            if (!out.escapes) {
                if (out.traits.kind == Kind::Zeros)
                    out.constant = Constant::Zero;
                if (out.traits.kind == Kind::Ones)
                    out.constant = Constant::One;
            }
            if (admit(Rule::Identity, policy_).apply && simplify_value(out))
                continue;
            if (!reuse(
                    out.traits.signature != 0,
                    out.escapes || out.needs_identity,
                    false,
                    policy_
                )
                     .apply)
                continue;
            const auto [it, inserted] =
                expressions.emplace(Key{out.traits.signature, out.inputs}, op.id);
            if (!inserted) {
                Value& root = at(it->second);
                if (root.escapes || root.needs_identity)
                    continue;
                out.result = it->second;
                out.consumed = true;
                root.needs_layout |= out.needs_layout;
                root.needs_identity |= out.needs_identity;
                plan_.edits.push_back({Action::Reuse, {op.id}, {out.result}});
            }
        }
        // Rebuild post-rewrite consumer lists and propagate layout/identity
        // demands across the canonical graph so downstream passes (e.g. Pack)
        // never rely on stale pre-substitution op.users.
        post_users_.clear();
        for (const Operation& op : region_.operations()) {
            Value& value = at(op.id);
            if (value.result != op.id)
                continue;
            std::unordered_set<Id> seen_parents;
            for (Id input : value.inputs) {
                ++at(input).uses;
                if (seen_parents.insert(input).second)
                    post_users_[input].push_back(op.id);
            }
        }
        const auto& ops = region_.operations();
        for (std::size_t i = ops.size(); i-- > 0;) {
            const Operation& op = ops[i];
            Value& value = at(op.id);
            if (value.result != op.id)
                continue;
            if (observes_layout_trait(op, value.traits)) {
                for (const Id input : value.inputs)
                    at(input).needs_layout = true;
            }
            if (value.needs_layout) {
                for (const Id input : value.inputs)
                    if (region_.at(input).storage == op.storage)
                        at(input).needs_layout = true;
            }
            if (value.needs_identity) {
                for (const Id input : value.inputs)
                    if (region_.at(input).storage == op.storage)
                        at(input).needs_identity = true;
            }
        }
    }

    void
    reassociate() {
        std::vector<compiler::Product> products;
        std::unordered_map<Id, std::size_t> indices;
        std::vector<Id> ids;
        for (const Operation& op : region_.operations()) {
            const Value& value = at(op.id);
            if (value.consumed
                || op.barrier
                || value.traits.kind != Kind::Product
                || value.inputs.size() != 2)
                continue;
            const Value& lhs = at(value.inputs[0]);
            const Value& rhs = at(value.inputs[1]);
            const auto dense = [&](const Operation& operand) {
                if (!study_)
                    return matrix(operand);
                return operand.shape
                       && operand.shape->size() >= 2
                       && std::ranges::all_of(*operand.shape, [](auto axis) { return axis >= 0; });
            };
            if (!dense(lhs.op) || !dense(rhs.op))
                continue;
            const auto& a = *lhs.op.shape;
            const auto& b = *rhs.op.shape;
            if (a.back() != b[b.size() - 2])
                continue;
            const auto child = [&](const Value& operand) -> std::optional<std::size_t> {
                if (operand.uses != 1 || operand.escapes || operand.epoch != value.epoch)
                    return {};
                const auto it = indices.find(operand.op.id);
                if (it == indices.end())
                    return {};
                return it->second;
            };
            indices.emplace(op.id, ids.size());
            ids.push_back(op.id);
            products.push_back(
                {static_cast<std::uint64_t>(a[a.size() - 2]),
                 static_cast<std::uint64_t>(a.back()),
                 static_cast<std::uint64_t>(b.back()),
                 1,
                 child(lhs),
                 child(rhs)}
            );
        }
        const auto forest =
            study_ ? compiler::detail::product_forest(products)
                   : compiler::plan_products(products, policy_.write_cost, policy_.contraction);
        std::vector<compiler::detail::ProductSlots> slots(study_ ? products.size() : 0);
        for (const auto& tree : forest) {
            Edit edit{Action::Reassociate};
            for (std::size_t index : tree.members)
                edit.members.push_back(ids[index]);
            for (const auto& [index, side] : tree.leaves)
                edit.operands.push_back(at(ids[index]).inputs[side]);
            auto choice = study_ ? machine::price_source_chain(
                                       *study_,
                                       policy_,
                                       region_,
                                       edit.members,
                                       edit.operands,
                                       tree.dimensions,
                                       compiler::detail::source_steps(products, tree, slots),
                                       dtype_,
                                       chains_
                                   )
                                 : choose_product(tree, policy_);
            if (!choice.verdict.apply)
                continue;
            edit.steps = std::move(choice.candidate.steps);
            edit.original_work = choice.original_work;
            edit.replacement_work = choice.candidate.work;
            edit.original_elements = choice.original_elements;
            edit.replacement_elements = choice.candidate.written_elements;
            plan_.edits.push_back(std::move(edit));
        }
    }

    void
    projections() {
        ProjectionGroups<Id> groups;
        for (const Operation& op : region_.operations()) {
            const Value& v = at(op.id);
            if (v.consumed
                || op.barrier
                || v.traits.kind != Kind::Linear
                || v.inputs.size() != 1
                || guards_.protected_storage.contains(op.storage))
                continue;
            groups.append(
                {v.inputs.front(),
                 {},
                 1,
                 LinearProjection{1, v.traits.in_features},
                 v.epoch,
                 v.traits.placement},
                op.id
            );
        }
        for (const auto& ids : groups.groups()) {
            if (!pack(ids.size(), policy_).apply)
                continue;
            Edit edit{Action::Pack, ids, at(ids.front()).inputs};
            for (const Id id : ids) {
                const Value& value = at(id);
                const auto found = post_users_.find(id);
                const bool post_sensitive =
                    found != post_users_.end()
                    && std::any_of(found->second.begin(), found->second.end(), [&](Id user) {
                           const Value& use = at(user);
                           return use.op.barrier
                                  || use.op.storage == value.op.storage
                                  || observes_layout_trait(use.op, use.traits)
                                  || protects_parents(use.op, use.traits);
                       });
                if (value.escapes
                    || value.needs_layout
                    || value.needs_identity
                    || post_sensitive)
                    edit.materialized_outputs.push_back(id);
            }
            plan_.edits.push_back(std::move(edit));
        }
    }
};
} // namespace

VerificationReport
verify_rewrite_plan(
    const semantics::Region& region,
    std::span<const Traits> traits,
    const RewritePolicy& policy,
    const RewritePlan& plan
) {
    VerificationReport report;
    const auto& ops = region.operations();
    if (traits.size() != ops.size()) {
        report.valid = false;
        report.issues.push_back(
            {0, 0, "trait_cardinality", "traits size does not match region operations"}
        );
        return report;
    }

    const StorageGuards guards = compute_storage_guards(region, traits);
    std::unordered_map<Id, std::size_t> pos;
    pos.reserve(ops.size());
    std::vector<std::size_t> epoch(ops.size(), 0);
    std::unordered_set<Id> barrier_ids;
    std::size_t cur_epoch = 0;
    for (std::size_t i = 0; i < ops.size(); ++i) {
        const Operation& op = ops[i];
        pos.emplace(op.id, i);
        if (op.barrier) {
            ++cur_epoch;
            barrier_ids.insert(op.id);
        }
        epoch[i] = cur_epoch;
    }

    const auto fail = [&](std::size_t edit_idx, Id op_id, std::string inv, std::string detail) {
        report.valid = false;
        report.issues.push_back({edit_idx, op_id, std::move(inv), std::move(detail)});
    };

    // Invariant 4a: every region barrier is preserved in plan.effects.
    const std::unordered_set<Id> kept_effects(plan.effects.begin(), plan.effects.end());
    for (const Id barrier : barrier_ids) {
        if (!kept_effects.contains(barrier))
            fail(0, barrier, "barrier_preservation", "region barrier missing from plan.effects");
    }

    // Reconstruct canonical substitution map, ownership, and per-action structural arity
    // strictly BEFORE any `.front()` access.
    std::unordered_map<Id, Id> redirect;
    std::unordered_set<Id> zero_ops;
    std::unordered_set<Id> packed_unmaterialized;
    std::unordered_set<Id> owned_members;
    for (std::size_t e = 0; e < plan.edits.size(); ++e) {
        const Edit& edit = plan.edits[e];
        if (edit.members.empty()) {
            fail(e, 0, "structural_validity", "edit has no members");
            continue;
        }
        bool ids_ok = true;
        for (const Id member : edit.members) {
            if (!pos.contains(member)) {
                fail(e, member, "structural_validity", "edit member not found in region");
                ids_ok = false;
            } else if (barrier_ids.contains(member)) {
                fail(e, member, "barrier_preservation", "edit targets a region barrier");
                ids_ok = false;
            }
            if (!owned_members.insert(member).second) {
                fail(e, member, "structural_validity", "operation targeted by multiple edits");
                ids_ok = false;
            }
        }
        for (const Id operand : edit.operands) {
            if (!pos.contains(operand)) {
                fail(e, operand, "structural_validity", "edit operand not found in region");
                ids_ok = false;
            }
        }
        if (!ids_ok)
            continue;
        switch (edit.action) {
        case Action::Substitute:
        case Action::Reuse:
            if (edit.members.size() != 1 || edit.operands.size() != 1) {
                fail(e, edit.members.front(), "structural_validity", "redirect edit requires 1 member and 1 operand");
            } else {
                redirect[edit.members.front()] = edit.operands.front();
            }
            break;
        case Action::Zero:
            if (edit.members.size() != 1 || edit.operands.size() != 1) {
                fail(e, edit.members.front(), "structural_validity", "Zero edit requires 1 member and 1 operand");
            } else {
                zero_ops.insert(edit.members.front());
            }
            break;
        case Action::Fold:
            if (edit.members.size() != 2) {
                fail(e, edit.members.front(), "structural_validity", "Fold edit requires exactly 2 members");
            }
            break;
        case Action::Reassociate:
            if (edit.members.size() < 2
                || edit.operands.size() != edit.members.size() + 1
                || edit.steps.size() != edit.members.size()) {
                fail(
                    e,
                    edit.members.front(),
                    "structural_validity",
                    "Reassociate edit requires m >= 2 members, m + 1 operands, and m steps"
                );
            }
            break;
        case Action::Pack: {
            if (edit.members.size() < 2 || edit.operands.size() != 1) {
                fail(e, edit.members.front(), "structural_validity", "Pack edit requires >= 2 members and 1 shared operand");
            } else {
                const std::unordered_set<Id> mat(
                    edit.materialized_outputs.begin(), edit.materialized_outputs.end()
                );
                for (const Id member : edit.members) {
                    if (!mat.contains(member))
                        packed_unmaterialized.insert(member);
                }
            }
            break;
        }
        }
    }
    if (!report.valid)
        return report;

    const auto resolve = [&](Id id) -> std::optional<Id> {
        Id cur = id;
        for (std::size_t steps = 0; steps <= ops.size(); ++steps) {
            const auto it = redirect.find(cur);
            if (it == redirect.end() || it->second == cur)
                return cur;
            cur = it->second;
        }
        return std::nullopt;
    };

    std::unordered_map<Id, Id> canonical;
    canonical.reserve(ops.size());
    for (const Operation& op : ops) {
        const auto root = resolve(op.id);
        if (!root) {
            fail(0, op.id, "structural_validity", "cyclic substitution chain");
            return report;
        }
        canonical.emplace(op.id, *root);
    }

    // Reconstruct constant tags in region topological order for algebraic verification.
    std::vector<Constant> constants(ops.size(), Constant::Unknown);
    for (std::size_t i = 0; i < ops.size(); ++i) {
        const Operation& op = ops[i];
        if (zero_ops.contains(op.id)) {
            constants[i] = Constant::Zero;
        } else if (!guards.escapes(op)) {
            if (traits[i].kind == Kind::Zeros)
                constants[i] = Constant::Zero;
            else if (traits[i].kind == Kind::Ones)
                constants[i] = Constant::One;
        }
    }

    // Build pre-rewrite and post-rewrite layout/identity demands.
    std::vector<bool> pre_needs_layout(ops.size(), false);
    std::vector<bool> post_needs_layout(ops.size(), false);
    std::vector<bool> post_needs_identity(ops.size(), false);
    std::unordered_map<Id, std::vector<Id>> post_users;

    for (std::size_t i = ops.size(); i-- > 0;) {
        const Operation& op = ops[i];
        if (observes_layout_trait(op, traits[i])) {
            for (const Id parent : op.parents)
                pre_needs_layout[pos.at(parent)] = true;
        }
        if (pre_needs_layout[i]) {
            for (const Id parent : op.parents) {
                if (region.at(parent).storage == op.storage)
                    pre_needs_layout[pos.at(parent)] = true;
            }
        }
    }

    for (std::size_t i = 0; i < ops.size(); ++i) {
        const Operation& op = ops[i];
        if (canonical.at(op.id) != op.id)
            continue;
        std::unordered_set<Id> seen;
        for (const Id raw_in : op.inputs) {
            const Id target = canonical.at(raw_in);
            if (seen.insert(target).second)
                post_users[target].push_back(op.id);
        }
    }
    for (std::size_t i = ops.size(); i-- > 0;) {
        const Operation& op = ops[i];
        const std::size_t idx = i;
        if (guards.escapes(op) || protects_parents(op, traits[i]))
            post_needs_identity[idx] = true;
        if (canonical.at(op.id) != op.id)
            continue;
        if (observes_layout_trait(op, traits[i])) {
            for (const Id raw_in : op.inputs)
                post_needs_layout[pos.at(canonical.at(raw_in))] = true;
        }
        if (post_needs_layout[idx]) {
            for (const Id raw_in : op.inputs) {
                const Id target = canonical.at(raw_in);
                if (region.at(target).storage == op.storage)
                    post_needs_layout[pos.at(target)] = true;
            }
        }
        if (protects_parents(op, traits[i])) {
            for (const Id raw_in : op.inputs)
                post_needs_identity[pos.at(canonical.at(raw_in))] = true;
        }
        if (post_needs_identity[idx]) {
            for (const Id raw_in : op.inputs) {
                const Id target = canonical.at(raw_in);
                if (region.at(target).storage == op.storage)
                    post_needs_identity[pos.at(target)] = true;
            }
        }
    }

    const auto is_final_contiguous = [&](Id id) -> bool {
        return traits[pos.at(id)].contiguous_output && !packed_unmaterialized.contains(id);
    };

    const auto canon_inputs = [&](std::size_t op_idx) -> std::vector<Id> {
        std::vector<Id> out;
        out.reserve(ops[op_idx].inputs.size());
        for (const Id raw_in : ops[op_idx].inputs)
            out.push_back(canonical.at(raw_in));
        return out;
    };

    const auto eval_algebra_identity = [&](std::size_t di, bool check_layout) -> std::pair<Identity, std::pair<std::optional<Id>, std::optional<Id>>> {
        const Operation& op = ops[di];
        const Traits& tr = traits[di];
        const AlgebraOp aop = algebra(tr.kind);
        if (aop == AlgebraOp::Other || op.inputs.empty() || !op.shape)
            return {Identity::Keep, {std::nullopt, std::nullopt}};
        const bool scalar = tr.scalar.has_value();
        const bool affine = aop == AlgebraOp::Affine;
        if (op.inputs.size() != (scalar || affine ? 1 : 2))
            return {Identity::Keep, {std::nullopt, std::nullopt}};
        std::optional<Id> left_id = canonical.at(op.inputs[0]);
        std::optional<Id> right_id =
            op.inputs.size() == 2 ? std::optional<Id>(canonical.at(op.inputs[1])) : std::nullopt;
        if (tr.scalar_first)
            std::swap(left_id, right_id);
        const auto constant_of = [&](const std::optional<Id>& oid) {
            if (oid)
                return constants[pos.at(*oid)];
            if (tr.scalar == 0.)
                return Constant::Zero;
            if (tr.scalar == 1.)
                return Constant::One;
            return Constant::Unknown;
        };
        const auto match_of = [&](const std::optional<Id>& oid) {
            if (!oid)
                return false;
            const std::size_t oi = pos.at(*oid);
            return !guards.protected_storage.contains(ops[oi].storage)
                   && same_type(op, ops[oi])
                   && (!check_layout || !pre_needs_layout[di] || is_final_contiguous(*oid));
        };
        const Identity id_res = simplify(
            {aop,
             constant_of(left_id),
             constant_of(right_id),
             match_of(left_id),
             match_of(right_id),
             left_id.has_value() && left_id == right_id,
             tr.alpha,
             tr.bias}
        );
        return {id_res, {left_id, right_id}};
    };

    // Check Policy Admission, Value Semantics, and Safety Invariants 1-4 across all edits.
    for (std::size_t e = 0; e < plan.edits.size(); ++e) {
        const Edit& edit = plan.edits[e];
        if (edit.action == Action::Reuse) {
            const Id dst = edit.members.front();
            const Id src = edit.operands.front();
            const std::size_t di = pos.at(dst), si = pos.at(src);
            if (guards.escapes(ops[di]) || post_needs_identity[di]) {
                fail(e, dst, "identity_preservation", "CSE eliminated identity-observed or escaping value");
            }
            if (guards.escapes(ops[si]) || post_needs_identity[si]) {
                fail(e, src, "identity_preservation", "CSE reused identity-observed or escaping producer");
            }
            if (epoch[di] != epoch[si]) {
                fail(e, dst, "barrier_preservation", "CSE crossed a barrier epoch");
            }
            if (si >= di) {
                fail(e, dst, "structural_validity", "CSE source does not dominate target");
            }
            if (!reuse(traits[di].signature != 0, false, false, policy).apply) {
                fail(e, dst, "policy_admission", "CSE edit rejected by active RewritePolicy");
            }
            if (traits[di].signature == 0 || traits[di].signature != traits[si].signature) {
                fail(e, dst, "value_semantics", "CSE reused operation with mismatched expression signature");
            }
            if (canon_inputs(di) != canon_inputs(si)) {
                fail(e, dst, "value_semantics", "CSE reused operation with mismatched canonical operands");
            }
        } else if (edit.action == Action::Substitute) {
            const Id dst = edit.members.front();
            const Id src = edit.operands.front();
            const Id root = canonical.at(dst);
            const std::size_t di = pos.at(dst), si = pos.at(src);
            if (guards.escapes(ops[di]) || post_needs_identity[di]) {
                fail(e, dst, "identity_preservation", "Substitute eliminated identity-observed or escaping value");
            }
            if (guards.protected_storage.contains(ops[si].storage)) {
                fail(e, src, "identity_preservation", "Substitute redirected to protected storage");
            }
            if (pre_needs_layout[di] && !is_final_contiguous(root)) {
                fail(
                    e,
                    dst,
                    "layout_contiguity_preservation",
                    "Substitute replaced layout-observed value with potentially non-contiguous operand"
                );
            }
            if (!admit(Rule::Identity, policy).apply) {
                fail(e, dst, "policy_admission", "Substitute edit rejected by active RewritePolicy");
            }
            if (si >= di) {
                fail(e, dst, "structural_validity", "Substitute source does not dominate target");
            }
            const auto [ident, lr] = eval_algebra_identity(di, /*check_layout=*/false);
            const bool valid_subst =
                (ident == Identity::Left && lr.first && canonical.at(*lr.first) == root)
                || (ident == Identity::Right && lr.second && canonical.at(*lr.second) == root);
            if (!valid_subst) {
                fail(e, dst, "value_semantics", "Substitute edit does not satisfy a valid algebraic identity");
            }
        } else if (edit.action == Action::Zero) {
            const Id dst = edit.members.front();
            const Id src = edit.operands.front();
            const Id root = canonical.at(src);
            const std::size_t di = pos.at(dst);
            if (guards.escapes(ops[di]) || post_needs_identity[di]) {
                fail(e, dst, "identity_preservation", "Zero eliminated identity-observed or escaping value");
            }
            if (pre_needs_layout[di] && !is_final_contiguous(root)) {
                fail(
                    e,
                    dst,
                    "layout_contiguity_preservation",
                    "Zero replacement changes stride layout of non-contiguous layout-observed value"
                );
            }
            if (!admit(Rule::Identity, policy).apply) {
                fail(e, dst, "policy_admission", "Zero edit rejected by active RewritePolicy");
            }
            const auto [ident, _] = eval_algebra_identity(di, /*check_layout=*/false);
            if (ident != Identity::Zero) {
                fail(e, dst, "value_semantics", "Zero edit does not satisfy a valid zero-annihilation identity");
            }
            if (ops[di].inputs.empty() || root != canonical.at(ops[di].inputs.front())) {
                fail(e, dst, "value_semantics", "Zero operand does not match template operand of target");
            }
        } else if (edit.action == Action::Fold) {
            const Id norm_id = edit.members[0];
            const Id affine_id = edit.members[1];
            const std::size_t ni = pos.at(norm_id), ai = pos.at(affine_id);
            if (!fold(false, policy).apply) {
                fail(e, norm_id, "policy_admission", "Fold edit rejected by active RewritePolicy");
            }
            if (epoch[ai] != epoch[ni]) {
                fail(e, norm_id, "barrier_preservation", "Fold crossed a barrier epoch");
            }
            if (ops[ai].uses != 1 || guards.escapes(ops[ai])) {
                fail(e, affine_id, "identity_preservation", "Fold producer is escaping or multi-use");
            }
            if (!foldable_affine_bn(ops[ai], traits[ai], ops[ni], traits[ni])) {
                fail(
                    e,
                    norm_id,
                    "value_semantics",
                    "Fold members are not a compatible channel-aligned affine + eval BatchNorm pair"
                );
            }
            if (edit.operands != ops[ai].inputs) {
                fail(e, norm_id, "value_semantics", "Fold operands do not match affine producer inputs");
            }
        } else if (edit.action == Action::Reassociate) {
            const Id root_id = edit.members.front();
            const std::size_t root_i = pos.at(root_id);
            if (!admit(Rule::Reassociate, policy).apply) {
                fail(e, root_id, "policy_admission", "Reassociate edit rejected by active RewritePolicy");
            }
            const std::unordered_set<Id> member_set(edit.members.begin(), edit.members.end());
            bool members_ok = true;
            for (std::size_t mi_idx = 0; mi_idx < edit.members.size(); ++mi_idx) {
                const Id mid = edit.members[mi_idx];
                const std::size_t mi = pos.at(mid);
                if (traits[mi].kind != Kind::Product || ops[mi].inputs.size() != 2) {
                    fail(e, mid, "value_semantics", "Reassociate member is not a binary matrix product");
                    members_ok = false;
                }
                if (epoch[mi] != epoch[root_i]) {
                    fail(e, mid, "barrier_preservation", "Reassociate chain crossed a barrier epoch");
                    members_ok = false;
                }
                if (mi_idx > 0 && guards.escapes(ops[mi])) {
                    fail(e, mid, "identity_preservation", "Reassociate internal product escapes");
                    members_ok = false;
                }
                if (mi_idx > 0) {
                    const auto u_it = post_users.find(mid);
                    if (u_it == post_users.end()
                        || u_it->second.size() != 1
                        || !member_set.contains(u_it->second.front())) {
                        fail(e, mid, "value_semantics", "Reassociate internal product has external or multiple users");
                        members_ok = false;
                    }
                }
            }
            if (members_ok) {
                std::vector<Id> expected_leaves;
                std::unordered_set<Id> visited;
                auto collect_leaves = [&](auto&& self, Id cur) -> bool {
                    if (!member_set.contains(cur)) {
                        expected_leaves.push_back(cur);
                        return true;
                    }
                    if (!visited.insert(cur).second)
                        return false;
                    const std::size_t ci = pos.at(cur);
                    return self(self, canonical.at(ops[ci].inputs[0]))
                           && self(self, canonical.at(ops[ci].inputs[1]));
                };
                if (!collect_leaves(collect_leaves, root_id)
                    || visited.size() != member_set.size()
                    || expected_leaves != edit.operands) {
                    fail(
                        e,
                        root_id,
                        "value_semantics",
                        "Reassociate operands do not match exact left-to-right leaves of product chain"
                    );
                } else {
                    struct Slot {
                        std::vector<std::size_t> leaves;
                        std::int64_t rows{};
                        std::int64_t cols{};
                    };
                    std::vector<Slot> slots;
                    slots.reserve(edit.operands.size() + edit.steps.size());
                    bool shapes_ok = true;
                    for (std::size_t li = 0; li < edit.operands.size(); ++li) {
                        const Operation& lop = ops[pos.at(edit.operands[li])];
                        if (!lop.shape
                            || lop.shape->size() < 2
                            || !std::ranges::all_of(*lop.shape, [](auto a) { return a >= 0; })) {
                            fail(e, edit.operands[li], "value_semantics", "Reassociate leaf lacks valid >=2D shape");
                            shapes_ok = false;
                            break;
                        }
                        const auto& sh = *lop.shape;
                        slots.push_back({{li}, sh[sh.size() - 2], sh.back()});
                    }
                    if (shapes_ok) {
                        bool steps_ok = true;
                        for (const auto& [lhs_slot, rhs_slot] : edit.steps) {
                            if (lhs_slot >= slots.size() || rhs_slot >= slots.size()) {
                                fail(e, root_id, "structural_validity", "Reassociate step references out-of-range slot");
                                steps_ok = false;
                                break;
                            }
                            const Slot& ls = slots[lhs_slot];
                            const Slot& rs = slots[rhs_slot];
                            if (ls.cols != rs.rows) {
                                fail(e, root_id, "value_semantics", "Reassociate step has incompatible inner matrix dimensions");
                                steps_ok = false;
                                break;
                            }
                            std::vector<std::size_t> merged = ls.leaves;
                            merged.insert(merged.end(), rs.leaves.begin(), rs.leaves.end());
                            slots.push_back({std::move(merged), ls.rows, rs.cols});
                        }
                        if (steps_ok) {
                            std::vector<std::size_t> expected_order(edit.operands.size());
                            for (std::size_t li = 0; li < expected_order.size(); ++li)
                                expected_order[li] = li;
                            if (slots.back().leaves != expected_order) {
                                fail(
                                    e,
                                    root_id,
                                    "value_semantics",
                                    "Reassociate steps do not combine all leaves once in exact associative order"
                                );
                            }
                        }
                    }
                }
            }
        } else if (edit.action == Action::Pack) {
            if (!pack(edit.members.size(), policy).apply) {
                fail(e, edit.members.front(), "policy_admission", "Pack edit rejected by active RewritePolicy");
            }
            const Id shared_in = canonical.at(edit.operands.front());
            const std::size_t first_i = pos.at(edit.members.front());
            const std::size_t group_epoch = epoch[first_i];
            const std::size_t group_in_features = traits[first_i].in_features;
            const std::size_t group_placement = traits[first_i].placement;
            const std::unordered_set<Id> mat(
                edit.materialized_outputs.begin(), edit.materialized_outputs.end()
            );
            for (const Id member : edit.members) {
                const std::size_t mi = pos.at(member);
                const Operation& mop = ops[mi];
                if (traits[mi].kind != Kind::Linear
                    || mop.inputs.size() != 1
                    || canonical.at(mop.inputs.front()) != shared_in
                    || traits[mi].in_features != group_in_features
                    || traits[mi].placement != group_placement
                    || epoch[mi] != group_epoch) {
                    fail(
                        e,
                        member,
                        "value_semantics",
                        "Pack member is not a compatible same-input, same-placement, same-epoch Linear"
                    );
                }
                if (guards.protected_storage.contains(mop.storage)) {
                    fail(e, member, "identity_preservation", "Pack member has protected storage");
                }
                bool sensitive_user = false;
                if (const auto it = post_users.find(member); it != post_users.end()) {
                    sensitive_user = std::any_of(
                        it->second.begin(),
                        it->second.end(),
                        [&](Id user) {
                            const std::size_t ui = pos.at(user);
                            const Operation& uop = ops[ui];
                            return uop.barrier
                                   || uop.storage == mop.storage
                                   || observes_layout_trait(uop, traits[ui])
                                   || protects_parents(uop, traits[ui]);
                        }
                    );
                }
                if ((guards.escapes(mop)
                     || post_needs_layout[mi]
                     || post_needs_identity[mi]
                     || sensitive_user)
                    && !mat.contains(member)) {
                    fail(
                        e,
                        member,
                        "pack_materialization_completeness",
                        "packed branch requires contiguous materialization for post-rewrite consumer"
                    );
                }
            }
        }
    }
    return report;
}

RewritePlan
plan_rewrites(
    const semantics::Region& region,
    std::span<const Traits> traits,
    const RewritePolicy& policy
) {
    return Planner(region, traits, policy).solve();
}

RewritePlan
plan_rewrites(
    const semantics::Region& region,
    std::span<const Traits> traits,
    const RewritePolicy& policy,
    const ProductStudy& study
) {
    return Planner(region, traits, policy, &study).solve();
}

RewritePlan
plan_rewrites(
    const semantics::Region& region,
    std::span<const Traits> traits,
    const RewritePolicy& policy,
    const ProductStudy& study,
    std::string_view dtype,
    ChainQuery* chains
) {
    return Planner(region, traits, policy, &study, dtype, chains).solve();
}
} // namespace proofline::transformation::rewrites
