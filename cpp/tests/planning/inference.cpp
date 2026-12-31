#include "proofline/inference.hpp"

#include <algorithm>
#include <array>
#include <cassert>
#include <cmath>

namespace {
using namespace proofline::inference;

bool
close(double a, double b) {
    return std::abs(a - b) <= 1e-11 * std::max(std::abs(a), std::abs(b));
}

// Independently replay the demand stream used by the formal backend. Exercise
// sliding eviction, compressed-cache staircases, and multiple binding resources.
void
compare(const Plan& plan, Count batch) {
    const Estimate estimate = plan.evaluate(batch);
    const PhaseDemand phases = plan.demand(batch);
    assert(phases.estimate.prefill_time == estimate.prefill_time);
    assert(phases.estimate.decode_time == estimate.decode_time);
    assert(close(phases.prefill.tensor_flops + phases.prefill.scalar_flops, estimate.prefill_flops));
    assert(close(phases.prefill.traffic_bytes, estimate.prefill_bytes));
    assert(close(
        std::max({
            (phases.prefill.tensor_flops + phases.unpack_flops) / plan.device.tensor_rate,
            phases.prefill.scalar_flops / plan.device.scalar_rate,
            phases.prefill.traffic_bytes / plan.device.bandwidth,
            phases.prefill.stages * plan.device.launch_seconds
        }),
        estimate.prefill_time
    ));
    double time = 0, bytes = 0, work = 0, tensor = 0, scalar = 0, stages = 0;
    Count step = 0;
    for (const Demand& demand : plan.decode_steps(batch)) {
        const double duration = std::max({
            demand.tensor_flops / plan.device.tensor_rate,
            demand.scalar_flops / plan.device.scalar_rate,
            demand.traffic_bytes / plan.device.bandwidth,
            demand.stages * plan.device.launch_seconds,
        });
        if (step == 0) {
            assert(close(estimate.first_time, duration));
        }
        if (++step == plan.request.generated) {
            assert(close(estimate.last_time, duration));
        }
        time += duration;
        bytes += demand.traffic_bytes;
        work += demand.tensor_flops + demand.scalar_flops;
        tensor += demand.tensor_flops;
        scalar += demand.scalar_flops;
        stages += demand.stages;
    }
    assert(step == plan.request.generated);
    assert(close(time, estimate.decode_time));
    assert(close(bytes, estimate.decode_bytes));
    assert(close(work, estimate.decode_flops));
    assert(close(tensor, phases.decode.tensor_flops));
    assert(close(scalar, phases.decode.scalar_flops));
    assert(close(stages, phases.decode.stages));
    assert(close(bytes, phases.decode.traffic_bytes));
}

} // namespace

int
main() {
    using namespace proofline::inference;
    const FeedForward ff{3, 384, 256, 256, 2, 8, 2, 1};
    const Embedding embedding{1024, 0, 0, 0, false, false};
    for (const Count budget : {0, 23, 1000}) {
        const Mixer mixer{5, 1, 3, 65, budget, 128, 8, 2, 16, 16, 32, 64, 40960, 1, 64, 1024};
        const Architecture model{mixer, ff, embedding};
        for (const Count stride : {1, 7, 32, 512}) {
            const Coefficients coeff{5, 6, 6, 6, 6, 4, stride, 128};
            const Precision format{0.5625, 2, 1, 2, 1.05, false};
            // Verify unquantized embed_bytes adjusts stored VRAM without altering dense GEMM traffic.
            {
                const Precision with_embed{0.5625, 2, 1, 2, 1.05, false, 2.0};
                const Plan base_plan{model, Machine{300e12, 1e12, 800e9, 0.3e-6}, format, coeff, Request{16, 1, 0, 0, Routing::Independent}};
                const Plan emb_plan{model, Machine{300e12, 1e12, 800e9, 0.3e-6}, with_embed, coeff, Request{16, 1, 0, 0, Routing::Independent}};
                const Estimate base_est = base_plan.evaluate(1);
                const Estimate emb_est = emb_plan.evaluate(1);
                const double head_elems = static_cast<double>(embedding.vocabulary) * static_cast<double>(mixer.width);
                assert(close(emb_est.weights_bytes - base_est.weights_bytes, head_elems * (2.0 - 0.5625)));
                assert(close(emb_est.prefill_bytes, base_est.prefill_bytes));
                assert(close(emb_est.decode_bytes, base_est.decode_bytes));
                // Tied embeddings share one table: VRAM uses max(head_bytes, embed_bytes).
                const Embedding tied_emb{1024, 0, 0, 0, true, false};
                const Architecture tied_model{mixer, ff, tied_emb};
                const Plan tied_base{tied_model, Machine{300e12, 1e12, 800e9, 0.3e-6}, Precision{0.5625, 2, 1, 0.5625, 1.05, false, 0.0}, coeff, Request{16, 1, 0, 0, Routing::Independent}};
                const Plan tied_up{tied_model, Machine{300e12, 1e12, 800e9, 0.3e-6}, Precision{0.5625, 2, 1, 0.5625, 1.05, false, 2.0}, coeff, Request{16, 1, 0, 0, Routing::Independent}};
                assert(close(tied_up.evaluate(1).weights_bytes - tied_base.evaluate(1).weights_bytes, head_elems * (2.0 - 0.5625)));
            }
            for (const Count steps : {0, 1, 32, 65, 123, 4095}) {
                const Request request{16, steps, 3, 0, Routing::Independent};
                for (const Machine& machine : std::array{
                         Machine{300e12, 1e12, 800e9, 0.3e-6},
                         Machine{30e12, 15e12, 70e9, 1.0e-6},
                     }) {
                    const Plan plan{model, machine, format, coeff, request};
                    for (Count batch : {1, 17, 256}) {
                        compare(plan, batch);
                    }
                    if (steps) {
                        const std::array<Count, 3> sizes{1, 17, 256};
                        for (double chunk : {0., 1.}) {
                            const Replica replica{2e-6, 1e-8, chunk, 4, 13};
                            for (const BatchPoint& point : plan.sweep(replica, sizes)) {
                                const double pre = plan.evaluate(point.batch).prefill_time;
                                const double comm = 2e-6 + 13e-8 * point.batch;
                                assert(close(point.batch_prefill_ms, (pre + comm) * 1e3));
                                const double service =
                                    pre + comm + point.pure_tpot_ms * steps * 1e-3;
                                assert(close(point.throughput * service, 4. * point.batch * steps));
                            }
                        }
                    } else {
                        const Replica replica{2e-6, 1e-8, 1, 4, 13};
                        const std::array<Count, 3> sizes{1, 17, 256};
                        for (const BatchPoint& point : plan.sweep(replica, sizes)) {
                            const double prefill = plan.evaluate(point.batch).prefill_time;
                            const double communication = 2e-6 + 13e-8 * point.batch;
                            assert(close(point.ttft_ms, (prefill + communication) * 1e3));
                            assert(point.tpot_ms == 0 && point.pure_tpot_ms == 0);
                            assert(point.throughput == 0);
                        }
                    }
                }
            }
        }
    }

    // Track C: Speculative decoding optimal draft length, impossibility iff, and universal ceiling.
    {
        const SpeculativeBounds sb = speculative_decoding_bounds(0.8, 10.0, 1.0, 0.0);
        assert(!sb.impossible && sb.gamma_star == 6);
        assert(sb.max_gamma == 64 && !sb.search_truncated);
        assert(close(sb.expected_output_tokens, (1. - std::pow(0.8, 7)) / .2));
        const auto capped = speculative_decoding_bounds(.99, 10., .1);
        assert(capped.gamma_star == 64 && capped.search_truncated);
        const auto wide = speculative_decoding_bounds(.99, 10., .1, 0., 256);
        assert(wide.gamma_star == 113 && !wide.search_truncated);
        assert(wide.optimal_speedup > capped.optimal_speedup);
        const auto exact = speculative_decoding_bounds(.99, 10., .1, 0., 113);
        assert(!exact.search_truncated && exact.gamma_star == 113);
        const auto disabled = speculative_decoding_bounds(.8, 10., 1., 0., 0);
        assert(!disabled.impossible && disabled.search_truncated && disabled.gamma_star == 0);
        assert(close(sb.universal_speedup_ceiling, 5.0));
        assert(close(sb.universal_latency_floor, 2.0));
        assert(sb.optimal_speedup > 2.4 && sb.optimal_speedup < sb.universal_speedup_ceiling);
        // Strictly beats gamma = 5 and gamma = 7.
        const double l5 = (10.0 + 5.0) / ((1.0 - std::pow(0.8, 6.0)) / 0.2);
        const double l7 = (10.0 + 7.0) / ((1.0 - std::pow(0.8, 8.0)) / 0.2);
        assert(sb.optimal_expected_latency < l5 && sb.optimal_expected_latency < l7);

        // Impossibility boundary: alpha * t_verify_0 <= t_draft + c_verify_slope.
        const SpeculativeBounds imp = speculative_decoding_bounds(0.5, 10.0, 4.0, 1.0);
        assert(imp.impossible && imp.gamma_star == 0 && imp.optimal_speedup == 1.0);
    }
}
