#include <algorithm>
#include <cassert>
#include <cmath>
#include <proofline/kernels/gemm_search.hpp>
#include <proofline/kernels/kernel_catalog.hpp>
#include <set>
#include <tuple>
using namespace proofline::kernels;

namespace {
using namespace proofline::schedule;

void
verify_workspace(const GemmTarget& target) {
    const GemmPlanner planner(target, builtin_gemm_policy(), builtin_bank_policy());
    GemmRequest query{64, 128, 512, 1, 255, 1};
    query.backend = GemmBackend::Triton;
    constexpr double plane = 64 * 128 * sizeof(float);
    for (const int splits : {3, 2, 1}) {
        query.max_workspace_bytes = splits == 3 ? 3 * plane : splits == 2 ? 3 * plane - 1 : 0.;
        const auto trial = planner.inspect(query, 16, 16, 16, 2, Kind::split, 3);
        assert(trial.workspace_bytes == 3 * plane);
        assert(trial.status == (splits == 3 ? "feasible" : "workspace"));
        assert(trial.stages.empty() == (splits != 3));
        const auto plan = planner.search(query);
        assert(plan.domain.max_split_k == splits);
        const auto full = planner.feasibility(query, {0., 0.});
        assert(plan.ranking.attempted == full.enumeration.feasible);
        assert(std::ranges::all_of(full.enumeration.candidates, [&](const Candidate& candidate) {
            return candidate.workspace <= *query.max_workspace_bytes;
        }));
    }

    // The same query can tighten, but never expand, the device budget.
    GemmTarget small = target;
    small.workspace_bytes = 3 * plane - 1;
    query.max_workspace_bytes = 3 * plane;
    const GemmPlanner limited(small, builtin_gemm_policy(), builtin_bank_policy());
    assert(limited.search(query).domain.max_split_k == 2);
    assert(planner.search(query).domain.max_split_k == 3);
}

void
verify_search(const GemmTarget& target, GemmBackend backend, std::vector<Metric> ranking) {
    GemmPolicy policy = builtin_gemm_policy();
    policy.ranking = std::move(ranking);
    const GemmPlanner planner(target, policy, builtin_bank_policy());
    GemmRequest q{81, 49, 1027, 1, 142, 0};
    q.backend = backend;
    const auto full = planner.search(q);
    const auto& rows = full.ranking.candidates;
    assert(!rows.empty() && full.domain.priced == rows.size());

    // Independent exhaustive best-per-signature sort, including ties,
    // compared to the split skyline and stage interval reduction.
    const auto metric = [](const Candidate& c, Metric kind) {
        switch (kind) {
        case Metric::latency:
            return c.latency_us;
        case Metric::occupancy:
            return -c.occupancy;
        case Metric::workspace:
            return c.workspace;
        case Metric::wave:
            return -c.wave_efficiency;
        }
        return 0.;
    };
    std::vector<const Candidate*> sorted;
    for (const auto& row : rows)
        sorted.push_back(&row);
    std::stable_sort(sorted.begin(), sorted.end(), [&](const Candidate* a, const Candidate* b) {
        for (auto key : policy.ranking) {
            if (metric(*a, key) != metric(*b, key))
                return metric(*a, key) < metric(*b, key);
        }
        return false;
    });
    for (std::size_t k : {1, 3, 11}) {
        q.top_k = k;
        const auto plan = planner.search(q);
        assert(plan.ranking.feasible == rows.size());
        assert(plan.domain.windows == full.domain.windows);
        assert(plan.domain.panels == full.domain.panels);
        assert(plan.domain.priced < rows.size());
        std::set<std::tuple<Kind, Count, Count, Count>> signatures;
        std::set<Kind> represented;
        std::vector<const Candidate*> prefix;
        std::map<Kind, const Candidate*> alternatives;
        for (const Candidate* expected : sorted) {
            const auto& t = expected->tile;
            const auto kind = t.strategy.kind;
            if (!signatures.emplace(kind, t.m, t.n, t.strategy.split).second)
                continue;
            const bool new_mode = represented.emplace(kind).second;
            if (prefix.size() < k)
                prefix.push_back(expected);
            else if (new_mode && kind != Kind::specialized)
                alternatives.emplace(kind, expected);
        }
        // The SDK exposes one alternative per mode in protocol order.
        for (const auto& entry : alternatives)
            prefix.push_back(entry.second);
        std::size_t next = 0;
        for (const Candidate* expected : prefix) {
            const auto& t = expected->tile;
            const auto& actual = plan.ranking.candidates.at(next++);
            const auto& a = actual.tile;
            assert(a.m == t.m && a.n == t.n && a.k == t.k);
            assert(a.strategy.kind == t.strategy.kind && a.strategy.split == t.strategy.split);
            assert(a.strategy.stages == t.strategy.stages && a.strategy.warps == t.strategy.warps);
            assert(actual.latency_us == expected->latency_us);
        }
        assert(next == plan.ranking.candidates.size());
    }

    // The standalone API can supply a floor independent of the three
    // host walls. The best feasible witness must still survive projection.
    const double threshold = rows[rows.size() / 2].latency_us;
    const GemmConstraints req{0., threshold, threshold};
    const auto exact = planner.certificate(q, req, {.01, .02, .03});
    assert(exact.enumeration.feasible == rows.size() && exact.witness);
    assert(exact.enumeration.candidates.at(*exact.witness).latency_us == threshold);
}
} // namespace

int
main() {
    using namespace proofline::schedule;
    const Machine device{
        {32, 64, 32, 1024, 255, 65536, 65536, 4, 256, 128, 1024, 227 * 1024, 228 * 1024, true},
        132,
        3.35e12,
        285e-9,
        6.6e13,
        1e-6
    };
    const GemmTarget target{
        device,
        {16, 8, 16},
        2.,
        9e14,
        10e12,
        50e6,
        0.,
        false,
        true,
        true,
        true,
        true,
        32,
        4
    };
    const BankPolicy banks{16, 16, 4, {{"xor", {3, 4, 3}}}};
    GemmPolicy policy{
        {{16, 32}, {32, 32}},
        {8, 16, 64},
        {1},
        {1, 2},
        {4},
        {12},
        {2},
        {Kind::data, Kind::split, Kind::specialized},
        32,
        2,
        2,
        64,
        3,
        .96,
        .93,
        .97,
        {{1024, .75}},
        {{64, .91}},
        {{16, 16}, {64, 64}},
        {{2048, 64}},
        128,
        128,
        {Metric::workspace, Metric::latency},
        {{1, 2, 4, 8}, 64, 8, .75, .95, 1e-6},
        {32, 32, 36, 4, 80, 96},
        2,
        64,
        .35,
        .5,
        20,
        1e-6
    };
    const GemmPlanner planner(target, policy, banks);
    const auto& layouts = planner.audits();
    assert(layouts.size() == 2 && layouts[0].k == 16 && layouts[0].padding == 8);
    assert(layouts[1].k == 64 && layouts[1].mode == "xor" && !layouts[1].padding);
    GemmRequest q{64, 128, 512, 1, 255, 1};
    const auto top = planner.search(q);
    assert(top.reference_m == 64 && top.reference_n == 64);
    assert(top.ranking.attempted == 20 && top.ranking.selected == 1);
    assert(!top.dominated_split);
    q.top_k = 0;
    q.exhaustive = true;
    q.split = false;
    q.specialize = false;
    const auto all = planner.search(q);
    assert(all.ranking.attempted == 8);
    assert(all.ranking.candidates.size() == all.ranking.feasible);
    for (const auto& row : all.ranking.candidates)
        assert(row.tile.strategy.kind == Kind::data);
    // A single CTA reads A and B once; no traversal or wave assumptions are
    // involved. Fractional packed weights must not shrink the activations.
    GemmRequest single{16, 16, 128, 1, 255, 0};
    single.split = single.stream = single.specialize = false;
    const GemmWidths widths{2., .75, 2.};
    for (const auto& model : {policy, builtin_gemm_policy()}) {
        const GemmPlanner physical(target, model, banks);
        const auto mixed = physical.search(single, widths);
        assert(!mixed.ranking.candidates.empty());
        const auto& row = mixed.ranking.candidates.front();
        assert(row.dram_bytes == 16 * 128 * (2. + .75) + 16 * 16 * 2.);
        const auto& tile = row.tile;
        const auto window = physical.inspect(
            single,
            tile.m,
            tile.n,
            tile.k,
            tile.strategy.warps,
            Kind::data,
            1,
            widths
        );
        assert(window.resources.shared_bytes(tile.strategy.stages) == row.smem_bytes);
        const auto certified = physical.certificate(single, {0., 0.}, {}, widths);
        assert(certified.witness);
        assert(
            certified.enumeration.candidates.at(*certified.witness).dram_bytes == row.dram_bytes
        );
    }
    const auto proof = planner.feasibility(q, {0., 0.});
    assert(proof.witness && proof.enumeration.attempted == all.ranking.attempted);
    const auto latency = proof.enumeration.candidates.at(*proof.witness).latency_us;
    assert(planner.feasibility(q, {0., 0., latency}).witness == proof.witness);
    assert(!planner.feasibility(q, {0., 0., std::nextafter(latency, 0.)}).witness);
    // Scale ownership intersects the query. A pinned output width can
    // exclude this implementation even on a large machine.
    GemmTarget small = target;
    small.machine.limits.smem_per_sm = small.machine.limits.smem_per_cta = 4096;
    const GemmPlanner constrained(small, policy, banks);
    const auto one = constrained.triton_tile(q, false);
    assert(one && one->strategy.stages == 1 && one->strategy.kind == Kind::data);
    assert(!constrained.triton_tile(q, true));
    assert(!planner.triton_tile(q, true));
    GemmPolicy scaled = policy;
    scaled.tiles = {{16, 128}};
    assert(!GemmPlanner(small, scaled, banks).triton_tile(q, true));
    assert(GemmPlanner(target, scaled, banks).triton_tile(q, true)->n == 128);

    // A changed source policy does not alter a prepared search.
    policy.block_k = {8};
    assert(GemmPlanner(target, policy, banks).search(q).ranking.attempted == 0);
    assert(planner.search(q).ranking.attempted == 8);

    verify_workspace(target);
    verify_search(
        target,
        GemmBackend::Model,
        {Metric::latency, Metric::workspace, Metric::occupancy, Metric::wave}
    );
    verify_search(target, GemmBackend::Triton, {Metric::wave, Metric::occupancy});
    verify_search(target, GemmBackend::Model, {Metric::occupancy, Metric::latency});
    verify_search(target, GemmBackend::Triton, {Metric::workspace});
    GemmTarget cuda = target;
    cuda.machine.limits.smem_per_cta = 2048;
    cuda.machine.limits.max_threads = 96;
    verify_search(cuda, GemmBackend::Cuda, {Metric::latency, Metric::occupancy});
}
