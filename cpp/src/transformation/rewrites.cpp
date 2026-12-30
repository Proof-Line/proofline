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
observes_layout_trait(const Traits& traits) {
    return traits.observes_layout || traits.kind == Kind::ObserveLayout;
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
        std::size_t index = 0, epoch = 0;
        values_.reserve(traits.size());
        for (const Operation& op : region.operations()) {
            const Traits& facts = traits[index++];
            if (op.barrier) {
                ++epoch;
                plan_.effects.push_back(op.id);
            }
            // Any host/state/opaque/write operation or identity observer can
            // expose storage pointers, share buffers (e.g. numpy), or mutate.
            if (protects_parents(op, facts)) {
                for (const Id parent : op.parents)
                    protected_.insert(region.at(parent).storage);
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
            value.escapes = op.observable || protected_.contains(op.storage);
            if (value.escapes || protects_parents(op, value.traits))
                value.needs_identity = true;
            if (observes_layout_trait(value.traits)) {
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
    std::unordered_set<Id> protected_;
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
            if (affine.op.barrier
                || affine.op.uses != 1
                || affine.escapes
                || affine.epoch != norm.epoch
                || affine.traits.out_features != norm.traits.in_features)
                continue;
            // BatchNorm1d uses axis 1; Linear uses the final dimension. They
            // only necessarily coincide for a matrix.
            if (!(affine.traits.kind == Kind::Convolution
                  || (affine.traits.kind == Kind::Linear && matrix(affine.op))))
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
                   && !protected_.contains(value->op.storage)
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
            if (observes_layout_trait(value.traits)) {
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
                || protected_.contains(op.storage))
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
                                  || observes_layout_trait(use.traits)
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
    const RewritePolicy&,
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

    std::unordered_map<Id, std::size_t> pos;
    pos.reserve(ops.size());
    std::vector<std::size_t> epoch(ops.size(), 0);
    std::unordered_set<Id> protected_storage;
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
        if (op.observable)
            protected_storage.insert(op.storage);
        if (protects_parents(op, traits[i])) {
            for (const Id parent : op.parents)
                protected_storage.insert(region.at(parent).storage);
        }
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

    // Reconstruct canonical substitution map and packed-branch ownership.
    std::unordered_map<Id, Id> redirect;
    std::unordered_set<Id> packed_unmaterialized;
    for (std::size_t e = 0; e < plan.edits.size(); ++e) {
        const Edit& edit = plan.edits[e];
        if (edit.members.empty()) {
            fail(e, 0, "structural_validity", "edit has no members");
            continue;
        }
        for (const Id member : edit.members) {
            if (!pos.contains(member))
                fail(e, member, "structural_validity", "edit member not found in region");
            else if (barrier_ids.contains(member))
                fail(e, member, "barrier_preservation", "edit targets a region barrier");
        }
        for (const Id operand : edit.operands) {
            if (!pos.contains(operand))
                fail(e, operand, "structural_validity", "edit operand not found in region");
        }
        if (edit.action == Action::Substitute || edit.action == Action::Reuse) {
            if (edit.operands.size() != 1) {
                fail(e, edit.members.front(), "structural_validity", "redirect edit requires 1 operand");
            } else {
                redirect[edit.members.front()] = edit.operands.front();
            }
        } else if (edit.action == Action::Pack) {
            const std::unordered_set<Id> mat(
                edit.materialized_outputs.begin(), edit.materialized_outputs.end()
            );
            for (const Id member : edit.members) {
                if (!mat.contains(member))
                    packed_unmaterialized.insert(member);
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

    // Build pre-rewrite and post-rewrite layout/identity demands.
    std::vector<bool> pre_needs_layout(ops.size(), false);
    std::vector<bool> post_needs_layout(ops.size(), false);
    std::vector<bool> post_needs_identity(ops.size(), false);
    std::unordered_map<Id, std::vector<Id>> post_users;

    for (std::size_t i = ops.size(); i-- > 0;) {
        const Operation& op = ops[i];
        if (observes_layout_trait(traits[i])) {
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
        if (op.observable || protected_storage.contains(op.storage) || protects_parents(op, traits[i]))
            post_needs_identity[idx] = true;
        if (canonical.at(op.id) != op.id)
            continue;
        if (observes_layout_trait(traits[i])) {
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

    // Check Invariants 1, 2, 3 across all edits.
    for (std::size_t e = 0; e < plan.edits.size(); ++e) {
        const Edit& edit = plan.edits[e];
        if (edit.action == Action::Reuse) {
            const Id dst = edit.members.front();
            const Id src = edit.operands.front();
            const std::size_t di = pos.at(dst), si = pos.at(src);
            if (ops[di].observable
                || protected_storage.contains(ops[di].storage)
                || post_needs_identity[di]) {
                fail(e, dst, "identity_preservation", "CSE eliminated identity-observed or escaping value");
            }
            if (ops[si].observable
                || protected_storage.contains(ops[si].storage)
                || post_needs_identity[si]) {
                fail(e, src, "identity_preservation", "CSE reused identity-observed or escaping producer");
            }
            if (epoch[di] != epoch[si]) {
                fail(e, dst, "barrier_preservation", "CSE crossed a barrier epoch");
            }
        } else if (edit.action == Action::Substitute) {
            const Id dst = edit.members.front();
            const Id src = edit.operands.front();
            const Id root = canonical.at(dst);
            const std::size_t di = pos.at(dst), ri = pos.at(root);
            if (ops[di].observable
                || protected_storage.contains(ops[di].storage)
                || post_needs_identity[di]) {
                fail(e, dst, "identity_preservation", "Substitute eliminated identity-observed or escaping value");
            }
            if (protected_storage.contains(ops[pos.at(src)].storage)) {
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
        } else if (edit.action == Action::Zero) {
            const Id dst = edit.members.front();
            const Id src = edit.operands.front();
            const Id root = canonical.at(src);
            const std::size_t di = pos.at(dst);
            if (pre_needs_layout[di] && !is_final_contiguous(root)) {
                fail(
                    e,
                    dst,
                    "layout_contiguity_preservation",
                    "Zero replacement changes stride layout of non-contiguous layout-observed value"
                );
            }
        } else if (edit.action == Action::Pack) {
            const std::unordered_set<Id> mat(
                edit.materialized_outputs.begin(), edit.materialized_outputs.end()
            );
            for (const Id member : edit.members) {
                const std::size_t mi = pos.at(member);
                const Operation& mop = ops[mi];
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
                                   || observes_layout_trait(traits[ui])
                                   || protects_parents(uop, traits[ui]);
                        }
                    );
                }
                if ((mop.observable
                     || protected_storage.contains(mop.storage)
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
