#include "proofline/transformation/rewrites.hpp"

#include <cassert>

int
main() {
    using namespace proofline::transformation::rewrites;
    using proofline::expression::Expression;
    using proofline::expression::Instruction;
    using proofline::semantics::Effect;
    using proofline::semantics::Region;
    const std::vector<Instruction> work{{"literal", 2}, {"load", 0}, {"*", 0}};
    RewritePolicy policy{Expression("2 * macs", {"macs"}, work)};
    const std::vector<Traits>
        traits{{}, {OperationKind::Other, 1}, {}, {OperationKind::Other, 1}, {}};
    const Region pure(
        {{3, "x", {}}, {4, "sin", {3}}, {5, "other", {3}}, {6, "sin", {3}}, {7, "add", {4, 6}}},
        {7}
    );
    const RewritePlan result = plan_rewrites(pure, traits, policy);
    assert(result.edits.size() == 1 && result.edits[0].action == Action::Reuse);
    assert(result.edits[0].members.at(0) == 6 && result.edits[0].operands.at(0) == 4);
    const Region mutation(
        {{3, "x", {}},
         {4, "sin", {3}},
         {5, "add_", {3}, Effect::Write, 3},
         {6, "sin", {3}},
         {7, "add", {4, 6}}},
        {7}
    );
    const RewritePlan kept = plan_rewrites(mutation, traits, policy);
    assert(kept.edits.empty() && kept.effects.size() == 1 && kept.effects.front() == 5);
    const Region observable(
        {{3, "x", {}}, {4, "sin", {3}}, {5, "other", {3}}, {6, "sin", {3}}, {7, "add", {4, 6}}},
        {6, 7}
    );
    assert(plan_rewrites(observable, traits, policy).edits.empty());

    const std::vector<proofline::semantics::Instruction> input{
        {10, "x", {}, Effect::Pure, {}, {}, "", {{256, 16}}, "float32"},
        {20, "b", {}, Effect::Pure, {}, {}, "", {{16, 256}}, "float32"},
        {30, "xb", {10, 20}, Effect::Pure, {}, {}, "", {{256, 256}}, "float32"},
        {40, "c", {}, Effect::Pure, {}, {}, "", {{256, 16}}, "float32"},
        {50, "result", {30, 40}, Effect::Pure, {}, {}, "", {{256, 16}}, "float32"},
    };
    const std::vector<Traits>
        products{{}, {}, {OperationKind::Product}, {}, {OperationKind::Product}};
    const Region chain(input, {50});
    assert(plan_rewrites(chain, products, policy).edits.empty());
    policy.numerics = Numerics::Algebraic;
    for (bool write : {false, true}) {
        const Region snapshot(
            {{1, "weight", {}, Effect::Pure, {}, {}, "", {{2, 2}}, "fp32"},
             {2, "alias", {1}, Effect::Pure, 1, {}, "", {{2, 2}}, "fp32"},
             {3, "add", {2}, Effect::Pure, {}, {}, "", {{2, 2}}, "fp32"},
             {.id = 4,
              .name = "renorm",
              .inputs = {},
              .effect = write ? Effect::State : Effect::Pure,
              .writes = write ? std::vector<proofline::semantics::Id>{1}
                              : std::vector<proofline::semantics::Id>{}},
             {5, "consume", {3, 1}}},
            {5}
        );
        const std::vector<Traits>
            identities{{}, {}, {.kind = OperationKind::Add, .scalar = 0.}, {}, {}};
        assert(snapshot.at(5).input_versions.back() == (write ? 1 : 0));
        assert(plan_rewrites(snapshot, identities, policy).edits.empty() == write);
    }
    for (int depth : {0, 1, 3}) {
        for (const bool observe : {false, true}) {
            using Kind = OperationKind;
            std::vector<proofline::semantics::Instruction> code{
                {0, "x", {}},
                {1, "a", {0}, Effect::Pure, {}, {}, "", {{2, 3}}, "fp32"},
                {2, "b", {0}, Effect::Pure, {}, {}, "", {{2, 5}}, "fp32"}
            };
            std::vector<Traits> facts{
                {},
                {.kind = Kind::Linear, .in_features = 4, .out_features = 3},
                {.kind = Kind::Linear, .in_features = 4, .out_features = 5}
            };
            int last = 1;
            for (int i = 0; i < depth; ++i) {
                code.push_back({i + 3, "add", {last}, Effect::Pure, {}, {}, "", {{2, 3}}, "fp32"});
                facts.push_back({.kind = Kind::Add, .scalar = 0.});
                last = i + 3;
            }
            code.push_back({99, "use", {last}});
            facts.push_back({observe ? Kind::ObserveLayout : Kind::Other});
            const auto plan = plan_rewrites(Region(code, {2, 99}), facts, policy);
            assert(plan.edits.size() == static_cast<std::size_t>(depth + 1));
            const Edit& pack = plan.edits.back();
            assert(pack.action == Action::Pack);
            assert(pack.materialized_outputs.size() == (observe ? 2 : 1));
            assert(pack.materialized_outputs.back() == 2);
        }
    }
    const RewritePlan optimized = plan_rewrites(chain, products, policy);
    assert(optimized.edits.size() == 1 && optimized.edits[0].action == Action::Reassociate);
    assert(optimized.edits[0].replacement_work == 262144);
    assert(optimized.edits[0].operands == std::vector<proofline::semantics::Id>({10, 20, 40}));
    assert(plan_rewrites(Region(input, {30, 50}), products, policy).edits.empty());
}
