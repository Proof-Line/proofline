#include <proofline/transformation/gguf_advice.hpp>

#include <algorithm>
#include <cassert>
#include <cmath>
#include <limits>
#include <stdexcept>

using namespace proofline::transformation::gguf;

int
main() {
    Study s{
        {4, 5120, 3, 48, 6144, 128, 64, 8, 1e9, 8e8, 2e8, 0, 45e6},
        {128, 1e12, 1e-6},
        {3, 2.8, 64, .6, .3, 8, .42, .78, .48, 8, .05, .085, .01},
        2,
        64,
        true,
        true,
        true,
        .01,
        1,
        Draft{12, 2, .75, 2., false},
        2.1
    };
    const std::vector<Tensor> weights{
        {"blk.1.attn_k.weight", 2, 128, 13, 3e8, true},
        {"blk.1.attn_q.weight", 2, 128, 13, 2e8, true},
        {"blk.1.attn_v.weight", 2, 128, 14, 2e8, false},
        {"blk.0.ffn_gate.weight", 2, 8192, 14, 1e8, false},
        {"blk.0.ffn_up.weight", 2, 8192, 14, 1e8, false},
        {"blk.4.nextn.attn_k.weight", 2, 128, 13, 4e8, true},
    };
    const Advice a = advise(s, weights);
    assert(a.pairs == 1 && a.siblings == 1 && a.skinny == 3);
    assert(a.blockers.size() == 1 && a.blockers[0].formats[0].first == "attn_q.weight");
    assert(a.verify_batch == 26 && a.nonlinear_share == .5);
    assert(a.sweep.size() == 10 && a.sweep.back().tokens == 12);
    assert(a.sweep[0].tokens == 0 && a.sweep[0].throughput == 2000.);
    assert(a.sweep[1].verify_batch == 4 && a.sweep[1].throughput > 0.);
    assert(std::ranges::is_sorted(a.ranked, std::greater<>{}, &Recommendation::saved_us));
    const auto lookup = std::ranges::find(a.ranked, Change::Lookup, &Recommendation::change);
    assert(lookup != a.ranked.end() && std::abs(lookup->saved_us - 48.) < 1e-9);
    s.draft->block_diffusion = true;
    s.draft->accepted = 1.;
    const auto none = advise(s, weights);
    assert(none.alpha == 0. && none.best_tokens == 0 && none.sweep.front().throughput == 2000.);
    s.draft->window_outputs.emplace(6, 7.);
    const auto overrides = advise(s, weights);
    assert(overrides.best_tokens == 6 && overrides.sweep[6].expected == 7.);
    assert(overrides.sweep[4].expected == 1. && overrides.alpha == 0.);
    s.draft->window_outputs.clear();
    s.draft->accepted = 13.;
    const auto all = advise(s, weights);
    assert(all.alpha == 1. && all.sweep.back().expected == 13.);
    s.draft->accepted = 2.3056;
    s.draft->tokens = 4;
    assert(std::abs(advise(s, weights).alpha - .6) < 1e-12);
    for (double invalid : {0.9, 5.1, std::numeric_limits<double>::quiet_NaN()}) {
        s.draft->accepted = invalid;
        bool rejected = false;
        try {
            (void)advise(s, weights);
        } catch (const std::invalid_argument&) {
            rejected = true;
        }
        assert(rejected);
    }
    s.generating = false;
    s.draft.reset();
    s.measured_ms.reset();
    s.weights.ngram_bytes = 1024;
    assert(s.needs_offload());
    const Advice prefill = advise(s, weights, proofline::routing::Placement{});
    assert(prefill.verify_batch == 128 && prefill.floor_ms == 10.);
    assert(prefill.sweep.empty() && prefill.ranked.back().change == Change::Offload);
    assert(prefill.ranked.back().saved_us == 0.);
}
