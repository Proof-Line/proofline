#include "proofline/graph.hpp"

#include <array>
#include <cmath>
#include <limits>
#include <stdexcept>

namespace {
using namespace proofline::graph;
using namespace proofline::resources;

void
check_at(bool condition, int line) {
    if (!condition) {
        throw std::runtime_error("graph cost invariant failed at line " + std::to_string(line));
    }
}
#define check(cond) check_at((cond), __LINE__)

void
malformed(std::vector<Node> nodes) {
    try {
        const Plan plan(nodes, {});
    } catch (const std::invalid_argument&) {
        return;
    }
    throw std::runtime_error("malformed graph accepted");
}
} // namespace

int
main() {
    using namespace proofline::graph;
    const Machine device{1., 1., 1., 0.};
    const std::vector<Node> diamond{
        {0, {}, {}},
        {1, {.steps = 3., .gradient_steps = 1.}, {0}},
        {2, {.steps = 1., .gradient_steps = 6.}, {0}},
        {3, {}, {1, 2}},
    };
    const Plan model(diamond, {});
    const Estimate train = model.evaluate(device, Phase::TrainStore);
    check(train.forward_steps == 5. && train.backward_steps == 8. && train.steps == 13.);
    check(train.floor == 13. && train.stages == 15.);
    const std::vector<Node> reordered{
        {50, diamond[3].costs, {20, 40}},
        {10, diamond[0].costs, {}},
        {40, diamond[2].costs, {10}},
        {20, diamond[1].costs, {10}},
    };
    check(Plan(reordered, {}).evaluate(device, Phase::TrainStore).floor == train.floor);
    const std::array<Machine, 2> sweep{device, Machine{1., 1., 0.5, 0.}};
    const auto results = model.sweep(sweep, Phase::Forward);
    check(results[0].floor == 5. && results[1].floor == 2.5);
    check(model.evaluate(device, Phase::PersistentForward).floor == 1.);
    check(model.evaluate(device, Phase::PersistentTrain).floor == 2.);
    check(Plan({}, {}).evaluate(device, Phase::Forward).floor == 0.);

    const std::array<Node, 1> checkpoint{
        {{0, {.work = 4., .saved_bytes = 4., .recompute_work = 4.}, {}}}
    };
    const Plan plan(checkpoint, {});
    check(plan.evaluate(device, Phase::TrainRemat).work == 8.);
    check(plan.evaluate({1., 4., 1., 0.}, Phase::TrainRemat).work == 4.);
    // CE-10: TrainOptimal is always <= min(TrainStore, TrainRemat).
    const Estimate opt_est = plan.evaluate(device, Phase::TrainOptimal);
    check(opt_est.floor <= std::min(plan.evaluate(device, Phase::TrainStore).floor,
                                    plan.evaluate(device, Phase::TrainRemat).floor));

    // CE-1: Aliased GEMM (X @ X^T) vs distinct GEMM with exact -beta*P*M boundary.
    const GemmDesc distinct_gemm{.m = 32768., .n = 32768., .k = 32768., .batch = 1.,
                                 .b_a = 2., .b_b = 2., .b_c = 2., .aliased_ab = false};
    const GemmDesc aliased_gemm{.m = 32768., .n = 32768., .k = 32768., .batch = 1.,
                                .b_a = 2., .b_b = 2., .b_c = 2., .aliased_ab = true};
    const double q_distinct = gemm_io_exact(distinct_gemm, 96e6, 1.0, false, false);
    const double q_aliased = gemm_io_exact(aliased_gemm, 96e6, 1.0, false, false);
    check(q_aliased < 13.466e9); // Strictly below symmetric tiled actual (13.466 GB)
    check(q_distinct > 1.9 * q_aliased);

    // CE-2: Unmaterialized GEMM stream-B regime.
    const GemmDesc unmat_gemm{.m = 8860., .n = 8860., .k = 531., .batch = 1.,
                              .b_a = 2., .b_b = 2., .b_c = 2., .output_materialized = false};
    check(gemm_io_exact(unmat_gemm, 384. * 1024., 1.0, false, false) < 0.245e9);

    // CE-3 / CE-4 / CE-5 / CE-6: SDPA MLA, top-left causal, large-d unfused, and dV-only backward.
    const SdpaDesc mla{.batch = 1., .h_q = 32., .h_kv = 32., .n_q = 16384., .n_k = 16384.,
                       .d_q = 192., .d_v = 128., .b_q = 2., .b_k = 2., .b_v = 2., .b_o = 2.};
    check(sdpa_io_fwd_exact(mla, 384. * 1024., 1.0, false) < 9.395e9);
    const SdpaDesc tl_causal{.batch = 1., .h_q = 32., .h_kv = 4., .n_q = 1024., .n_k = 16384.,
                             .d_q = 128., .d_v = 128., .b_q = 2., .b_k = 2., .b_v = 2., .b_o = 2.,
                             .causal = true, .bottom_right = false};
    check(sdpa_io_fwd_exact(tl_causal, 384. * 1024., 1.0, false) < 29.58e6);
    const SdpaDesc large_d{.batch = 1., .h_q = 1., .h_kv = 1., .n_q = 4096., .n_k = 4096.,
                           .d_q = 512., .d_v = 512., .b_q = 4., .b_k = 4., .b_v = 4., .b_o = 4.};
    check(sdpa_io_fwd_exact(large_d, 100. * 1024., 1.0, false) < 1.172e9);
    const SdpaDesc dv_only{.batch = 1., .h_q = 1., .h_kv = 1., .n_q = 4096., .n_k = 4096.,
                           .d_q = 64., .d_v = 64., .b_q = 2., .b_k = 2., .b_v = 2., .b_o = 2.,
                           .g_q = false, .g_k = false, .g_v = true};
    const SdpaDesc full_bwd{.batch = 1., .h_q = 1., .h_kv = 1., .n_q = 4096., .n_k = 4096.,
                            .d_q = 64., .d_v = 64., .b_q = 2., .b_k = 2., .b_v = 2., .b_o = 2.,
                            .g_q = true, .g_k = true, .g_v = true};
    const double q_dv = sdpa_io_bwd_exact(dv_only, 256. * 1024., 1.0, false, false);
    const double q_all = sdpa_io_bwd_exact(full_bwd, 256. * 1024., 1.0, false, false);
    check(q_dv < 0.4 * q_all); // Constant 4 vs 12 => ratio ~1/3

    // The same mandatory transfers are used by live and projected paths.
    // Warm replay retains one domain from each direction, not twice the
    // budget from just the larger direction.
    const GemmDesc mixed{.m = 8, .n = 16, .k = 32, .batch = 3, .b_a = 2., .b_b = 0.75,
                         .b_c = 2., .g_a = true, .g_b = true, .b_param_fraction = 1.};
    check(gemm_compulsory_fwd(mixed) == 1536 + 384 + 768);
    check(gemm_compulsory_bwd(mixed) == 768 + 2 * (1536 + 384));
    check(gemm_io_exact(mixed, 1024., 1., true, false) == 1536 + 384 - 1024);
    for (bool saved : {false, true}) {
        for (const auto& d : {dv_only, full_bwd, tl_causal}) {
            check(sdpa_compulsory_fwd(d) == sdpa_io_fwd_exact(d, 0.));
            check(sdpa_compulsory_bwd(d, saved) == sdpa_io_bwd_exact(d, 0., 1., false, saved));
        }
    }

    // CE-7 / Unified K-tier GPU (Cold vs Warm) and CPU 3-level cache.
    const auto rtx5090_h = MemoryHierarchy::from_legacy_gpu(
        384. * 1024., 96e6, 6.5e12, 32. * 1024. * 1024. * 1024., 1.792e12, 170, 4.0, 56e9
    );
    const std::array<Node, 1> rmsnorm{
        {{0, {.work = 5. * 4096. * 1024., .traffic = 16777216., .steps = 1.}, {}}}
    };
    const Plan rms_plan(rmsnorm, {.inputs = 8388608., .parameters = 2048., .outputs = 8388608.});
    const Machine rtx_cold{209.5e12, 1.792e12, 0.93e-6, 10e-6, rtx5090_h, CacheRegime::Cold, true};
    const Machine rtx_warm{209.5e12, 1.792e12, 0.93e-6, 10e-6, rtx5090_h, CacheRegime::Warm, true};
    const Estimate e_cold = rms_plan.evaluate(rtx_cold, Phase::Forward);
    const Estimate e_warm = rms_plan.evaluate(rtx_warm, Phase::Forward);
    check(e_cold.binding_tier == "hbm" && std::abs(e_cold.floor * 1e6 - 9.363) < 0.05);
    check(e_warm.binding_tier == "l2" && std::abs(e_warm.floor * 1e6 - 2.581) < 0.05);

    const auto cpu_h = MemoryHierarchy::from_cpu_cache(
        96, 16. * 1024., 32. * 1024., 12e12, 1024. * 1024., 6e12, 32. * 1024. * 1024., 2e12, 12,
        512. * 1024. * 1024. * 1024., 460e9
    );
    const Machine epyc{5.5e12, 460e9, 2e-6, 15e-6, cpu_h, CacheRegime::Cold, true};
    const Estimate e_cpu = rms_plan.evaluate(epyc, Phase::Forward);
    check(e_cpu.tiers.size() == 4 && e_cpu.binding_tier == "dram");

    // CE-9: 6-field Boundary avoids 2*full on FrozenBackbone.
    const std::array<Node, 2> frozen_net{
        {
            {0, {.work = 1e9, .traffic = 34e6, .gradient_input = false, .gradient_parameter = false}, {}},
            {1, {.work = 1e6, .dx = 0., .dw = 1e6, .traffic = 1e6, .store_traffic = 1e6,
                 .remat_traffic = 1e6, .gradient_input = false, .gradient_parameter = true}, {0}},
        }
    };
    const Plan frozen_plan(
        frozen_net,
        {.inputs = 1e6, .parameters = 34.07e6, .outputs = 0.016e6,
         .diff_inputs = 0., .trainable_parameters = 0.52e6, .diff_outputs = 0.016e6,
         .has_grad_boundary = true}
    );
    const Estimate frozen_est = frozen_plan.evaluate(rtx_cold, Phase::TrainStore);
    check(frozen_est.compulsory < 37.6e6);

    // Track A: Sharp GEMM S=2M bound (zero -(p-1)*2M parallel cold dead zone, 0.0 for tiny GEMM,
    // exact 960^3 FP32 110,559,232 B), empty-dim guard, RMW hybrid sqrt(2).
    {
        const GemmDesc d_tiny{.m = 32., .n = 32., .k = 32., .batch = 1.,
                              .b_a = 2., .b_b = 2., .b_c = 2.};
        check(gemm_hk_exact(d_tiny, 384. * 1024., 1., false, false) == 0.);

        const GemmDesc g960{.m = 960., .n = 960., .k = 960., .batch = 1.,
                            .b_a = 4., .b_b = 4., .b_c = 4.};
        check(std::abs(gemm_hk_exact(g960, 16. * 1024., 1., false, false) - 110559232.0) < 1.0);

        const GemmDesc g4096{.m = 4096., .n = 4096., .k = 4096., .batch = 1.,
                             .b_a = 2., .b_b = 2., .b_c = 2.};
        const double m_sm = 228. * 1024.;
        const double q_cold_p1 = gemm_hk_exact(g4096, m_sm, 1., false, false);
        const double q_cold_p132 = gemm_hk_exact(g4096, m_sm, 132., false, false);
        const double expected_cold_s2m =
            2.0 * std::sqrt(8.0) * (4096. * 4096. * 4096.) / std::sqrt(m_sm) - 2.0 * m_sm;
        check(std::abs(q_cold_p132 - expected_cold_s2m) < 1e-2);
        check(std::abs(q_cold_p1 - q_cold_p132) <= 2.0 * m_sm); // Zero -(p-1)*2M parallel dead zone!
        const double q_warm_p132 = gemm_hk_exact(g4096, m_sm, 132., true, false);
        check(std::abs((q_cold_p132 - q_warm_p132) - 2.0 * 132. * m_sm) < 1e-2);

        // Empty-dim guard: m=0/n=0/batch=0 -> 0; k=0 forward keeps C write, backward -> 0.
        GemmDesc empty_m = g4096;
        empty_m.m = 0.;
        check(gemm_io_exact(empty_m, m_sm, 1., false, false) == 0.);
        GemmDesc zero_k = g4096;
        zero_k.k = 0.;
        check(gemm_io_exact(zero_k, m_sm, 1., false, false) == 4096. * 4096. * 2.);
        check(gemm_io_exact(zero_k, m_sm, 1., false, true) == 0.);

        // Zero-deadzone cold-start square bound in gemm_io_exact (`gemm_cold_zero_loss_square_bound`):
        const double expected_zero_loss =
            2.0 * std::sqrt(8.0) * (4096. * 4096. * 4096.) / std::sqrt(m_sm);
        check(gemm_io_exact(g4096, m_sm, 132., false, false) >= expected_zero_loss - 1e-2);
        check(gemm_io_exact(g4096, m_sm, 132., false, false) > q_cold_p132);

        // Cache-line granularity helper (`KTierHierarchyBounds.lean:line_granularity_sound`):
        check(proofline::resources::align_up_line_bytes(128.0, 0.0) == 0.0);
        check(proofline::resources::align_up_line_bytes(128.0, 128.0) == 128.0);
        check(proofline::resources::align_up_line_bytes(128.0, 129.0) == 256.0);
        check(proofline::resources::align_up_line_bytes(0.0, 129.0) == 129.0);

        // RMW hybrid sqrt(2) lift over write-once.
        const double w = 4096. * 4096. * 4096.;
        const double q_once = gemm_rmw_hybrid_io(w, 0., m_sm, 2., 2., 2., 1., false);
        const double q_rmw = gemm_rmw_hybrid_io(0., w, m_sm, 2., 2., 2., 1., false);
        check(std::abs(q_rmw / q_once - std::sqrt(2.0)) < 1e-12);
    }

    // Track A: Weighted mixed-precision SDPA, AM-GM d_v-slicing, MLA shared-KV overcount fix,
    // {Q}|{KV} 5-partition bwd, CE-6 7-mask constants, and allow_p_mat crossover.
    {
        // Mixed-precision BF16 Q/O + INT4 KV: weighted coeff 65536 vs collapsed b_min 16384 (4x).
        const SdpaDesc mp_sdpa{.batch = 1., .h_q = 32., .h_kv = 32., .n_q = 8192., .n_k = 8192.,
                               .d_q = 128., .d_v = 128., .b_q = 2., .b_k = 0.5, .b_v = 0.5, .b_o = 2.,
                               .allow_p_mat = false};
        const double m_sm = 228. * 1024.;
        const double q_mp = sdpa_hk_fwd_exact(mp_sdpa, m_sm, 1., false);
        const double expected_mp = 32. * 8192. * 8192. * (512. * 128.) / m_sm - m_sm;
        check(std::abs(q_mp - expected_mp) <= m_sm);

        // CE-3b & Fuzz idx=56: d_v > d_q slicing AM-GM soundness (must stay <= concrete FA2 schedule!).
        const SdpaDesc dv_wide{.batch = 1., .h_q = 4., .h_kv = 4., .n_q = 4096., .n_k = 4096.,
                               .d_q = 32., .d_v = 256., .b_q = 2., .b_k = 2., .b_v = 2., .b_o = 2.};
        check(sdpa_io_fwd_exact(dv_wide, 128. * 1024., 1., false) <= 83886080.0 * 1.0001);
        const SdpaDesc fuzz56{.batch = 1., .h_q = 8., .h_kv = 1., .n_q = 2048., .n_k = 1024.,
                              .d_q = 16., .d_v = 256., .b_q = 4., .b_k = 4., .b_v = 4., .b_o = 4.,
                              .causal = true, .bottom_right = false};
        check(sdpa_io_fwd_exact(fuzz56, 131072.0, 1., false) <= 67108864.0);

        // DeepSeek-V3 absorbed MLA: shared latent eliminates 1.889x overcount.
        const SdpaDesc mla_unshared{.batch = 1., .h_q = 128., .h_kv = 1., .n_q = 8192., .n_k = 8192.,
                                    .d_q = 576., .d_v = 512., .b_q = 2., .b_k = 2., .b_v = 2., .b_o = 2.,
                                    .mla_shared_kv = false, .allow_p_mat = false};
        SdpaDesc mla_shared = mla_unshared;
        mla_shared.mla_shared_kv = true;
        mla_shared.d_latent = 512.;
        mla_shared.d_rope = 64.;
        const double q_unsh = sdpa_hk_fwd_exact(mla_unshared, m_sm, 1., false);
        const double q_sh = sdpa_hk_fwd_exact(mla_shared, m_sm, 1., false);
        check(std::abs((q_unsh + m_sm) / (q_sh + m_sm) - (2176.0 / 1152.0)) < 1e-4);

        // Backward 5-partition: {Q}|{KV} strictly beats all other 4 partitions (26*d^2 vs 28*d^2 & 30*d^2).
        const SdpaDesc bwd_q_kv{.batch = 1., .h_q = 1., .h_kv = 1., .n_q = 4096., .n_k = 4096.,
                                .d_q = 128., .d_v = 128., .b_q = 2., .b_k = 0.5, .b_v = 0.5, .b_o = 2.,
                                .g_q = true, .g_k = true, .g_v = true, .allow_p_mat = false,
                                .b_do = 2., .b_dq = 2., .b_dk = 2., .b_dv = 2.};
        const double q_bwd_5 = sdpa_hk_bwd_exact(bwd_q_kv, m_sm, 1., false);
        const double expected_bwd_5 = 4096. * 4096. * (26. * 128. * 128.) / m_sm - m_sm;
        check(std::abs(q_bwd_5 - expected_bwd_5) <= m_sm);

        // CE-6: dV-only backward at N=8192, d=64, b=2, M=256KiB matches C=4.0 exactly with +M.
        const SdpaDesc ce6_dv{.batch = 1., .h_q = 1., .h_kv = 1., .n_q = 8192., .n_k = 8192.,
                              .d_q = 64., .d_v = 64., .b_q = 2., .b_k = 2., .b_v = 2., .b_o = 2.,
                              .g_q = false, .g_k = false, .g_v = true};
        const double ce6_mem = 256. * 1024.;
        const double ce6_base = (8192. * 8192. * 64. * 64. * 4.) / ce6_mem;
        const double ce6_ratio = (sdpa_io_bwd_exact(ce6_dv, ce6_mem, 1., false, false) + ce6_mem) / ce6_base;
        check(std::abs(ce6_ratio - 4.0) < 1e-2);

        // Unified allow_p_mat crossover at large d (hybrid sdpa_f_seg_exact is ~1.05 GB < 1.172 GB,
        // strictly below online-only ~2.75 GB while beating loose 2*b_p*N^2 = 134 MB).
        SdpaDesc large_d_online = large_d;
        large_d_online.allow_p_mat = false;
        const double q_ld_mat = sdpa_hk_fwd_exact(large_d, 100. * 1024., 1., false);
        const double q_ld_onl = sdpa_hk_fwd_exact(large_d_online, 100. * 1024., 1., false);
        check(q_ld_mat < 1.172e9 && q_ld_mat < 0.5 * q_ld_onl);
    }

    // Track A/B: K-tier Limit.top unbounded warm shelter, persistent multi-stage HK max guard,
    // and Phase::TrainOptimal coupled VRAM + PCIe spill water-filling.
    {
        MemoryHierarchy top_h;
        top_h.tiers.push_back(MemoryTier{
            .level_name = "unbounded_inner",
            .tier_class = TierClass::OnChipLocal,
            .capacity_per_domain_bytes = std::numeric_limits<double>::infinity(),
            .bandwidth_bps = 1e15,
            .num_domains = 1,
            .persists_across_launches = true,
        });
        top_h.tiers.push_back(MemoryTier{
            .level_name = "backing",
            .tier_class = TierClass::MainMemory,
            .capacity_per_domain_bytes = std::numeric_limits<double>::infinity(),
            .bandwidth_bps = 1e12,
            .num_domains = 1,
        });
        const Machine warm_top{1e15, 1e12, 0., 0., top_h, CacheRegime::Warm, true};
        const Estimate e_top = rms_plan.evaluate(warm_top, Phase::Forward);
        check(std::isfinite(e_top.floor) && e_top.tiers.size() == 1
              && e_top.tiers[0].compulsory_bytes == 0.);

        // Persistent multi-stage HK max guard (8 identical GEMMs must not sum 8x in persistent mode).
        const GemmDesc g_small{.m = 512., .n = 512., .k = 512., .batch = 1.,
                               .b_a = 2., .b_b = 2., .b_c = 2.};
        std::vector<Node> eight_gemms;
        for (int i = 0; i < 8; ++i) {
            Costs c{};
            c.work = 2. * 512. * 512. * 512.;
            c.traffic = gemm_compulsory_fwd(g_small);
            c.contraction = g_small;
            eight_gemms.push_back(Node{i, c, i > 0 ? std::vector<Id>{i - 1} : std::vector<Id>{}});
        }
        const Plan p8(eight_gemms, {.inputs = 512. * 512. * 2., .parameters = 512. * 512. * 2.,
                                    .outputs = 512. * 512. * 2.});
        const Estimate pers8 = p8.evaluate(rtx_cold, Phase::PersistentForward);
        const double single_l2_hk = gemm_hk_exact(g_small, 384. * 1024., 170., false, false);
        check(pers8.tiers[0].hk_bytes <= single_l2_hk * 1.0001);

        // TrainOptimal coupled VRAM/remat/HostInterconnect spill: tight 100 MB VRAM, 80 MB static,
        // 4 layers each saving 20 MB (total 80 MB saved -> 60 MB PCIe spill if stored!).
        const auto tight_vram_h = MemoryHierarchy::from_legacy_gpu(
            228. * 1024., 50e6, 6e12, 100e6, 2e12, 132, 4.0, 32e9
        );
        const Machine tight_gpu{500e12, 2e12, 1e-6, 5e-6, tight_vram_h, CacheRegime::Cold, true};
        std::vector<Node> remat_chain;
        for (int i = 0; i < 4; ++i) {
            Costs c{};
            c.work = 1e10;
            c.dx = 1e10;
            c.dw = 1e10;
            c.traffic = 20e6;
            c.store_traffic = 20e6;
            c.remat_traffic = 20e6;
            c.saved_bytes = 20e6;
            c.recompute_work = 1e10;
            remat_chain.push_back(Node{i, c, i > 0 ? std::vector<Id>{i - 1} : std::vector<Id>{}});
        }
        const Plan vram_plan(
            remat_chain,
            {.inputs = 20e6, .parameters = 40e6, .outputs = 20e6,
             .diff_inputs = 20e6, .trainable_parameters = 40e6, .diff_outputs = 20e6,
             .has_grad_boundary = true}
        );
        const Estimate est_store = vram_plan.evaluate(tight_gpu, Phase::TrainStore);
        const Estimate est_remat = vram_plan.evaluate(tight_gpu, Phase::TrainRemat);
        const Estimate est_opt = vram_plan.evaluate(tight_gpu, Phase::TrainOptimal);
        check(est_opt.floor <= std::min(est_store.floor, est_remat.floor) + 1e-12);
        // TrainStore spills across PCIe (HostInterconnect), so it is slower than TrainRemat/TrainOptimal!
        check(est_store.floor > est_opt.floor);
    }

    // P1 & P2 Regression: Double-broadcast GEMM (a_param=1, b_param=1, batch=1024, m=n=1, k=16,
    // b=4, M=256) has a feasible 4,224 B cold schedule; forward, warm, backward, and unmaterialized
    // bounds MUST NOT exceed feasible schedules!
    {
        const GemmDesc dbl_bcast{
            .m = 1., .n = 1., .k = 16., .batch = 1024.,
            .b_a = 4., .b_b = 4., .b_c = 4.,
            .aliased_ab = false, .output_materialized = true,
            .g_a = true, .g_b = false,
            .a_param_fraction = 1., .b_param_fraction = 1.
        };
        check(std::abs(gemm_io_exact(dbl_bcast, 256., 1., false, false) - 4224.0) < 1e-6);
        check(gemm_io_exact(dbl_bcast, 256., 1., true, false) <= 4224.0);
        check(std::abs(gemm_io_exact(dbl_bcast, 256., 1., false, true) - 4224.0) < 1e-6);
        GemmDesc dbl_unmat = dbl_bcast;
        dbl_unmat.output_materialized = false;
        check(gemm_io_exact(dbl_unmat, 256., 1., false, false) <= 132.0);
    }

    // P3 Regression: Single-sided aliased gradient (m=k=1, n=2, b=4, a=4B, b=8B, c=8B, g_a=F, g_b=T)
    // must charge 20 B (read A+dC = 12B, write dB = 8B), NOT 24 B.
    {
        const GemmDesc alias_one{
            .m = 1., .n = 2., .k = 1., .batch = 1.,
            .b_a = 4., .b_b = 4., .b_c = 4.,
            .aliased_ab = true, .output_materialized = true,
            .g_a = false, .g_b = true
        };
        check(std::abs(gemm_compulsory_bwd(alias_one) - 20.0) < 1e-6);
    }

    // P4 Regression: 64 sequential materialized 1x16 @ 16x1 FP32 dot products sharing A, B on M=256B
    // persistent cache have feasible 384 B schedule; persistent tier MUST NOT sum ratios to 512 B!
    {
        MemoryHierarchy tiny_h;
        tiny_h.tiers.push_back(MemoryTier{
            .level_name = "l2",
            .tier_class = TierClass::SharedCache,
            .capacity_per_domain_bytes = 256.0,
            .bandwidth_bps = 1e9,
            .num_domains = 1,
            .persists_across_launches = true,
        });
        tiny_h.tiers.push_back(MemoryTier{
            .level_name = "hbm",
            .tier_class = TierClass::MainMemory,
            .capacity_per_domain_bytes = 1e9,
            .bandwidth_bps = 1e9,
            .num_domains = 1,
        });
        const Machine tiny_m{1e12, 1e9, 0., 0., tiny_h, CacheRegime::Cold, true};
        const GemmDesc dot16{.m = 1., .n = 1., .k = 16., .batch = 1., .b_a = 4., .b_b = 4., .b_c = 4.};
        std::vector<Node> dots64;
        for (int i = 0; i < 64; ++i) {
            Costs c{};
            c.work = 32.;
            c.traffic = 132.;
            c.contraction = dot16;
            dots64.push_back(Node{i, c, {}});
        }
        const Plan dots_plan(dots64, {.inputs = 128., .parameters = 0., .outputs = 256.});
        const Estimate est64 = dots_plan.evaluate(tiny_m, Phase::Forward);
        check(est64.minimum_io <= 384.0 + 1e-6);

        // Module 3: When 2 stages carry distinct positive `disjoint_group_id`s (strictly disjoint
        // storage), persistent tier superadditively sums their segment ratios (> single-stage max),
        // while default group 0 keeps the sound max without overcounting shared inputs.
        const GemmDesc g2048{.m = 2048., .n = 2048., .k = 2048., .batch = 1., .b_a = 2., .b_b = 2., .b_c = 2.};
        Costs c1{}, c2{};
        c1.work = 2. * 2048. * 2048. * 2048.;
        c1.traffic = gemm_compulsory_fwd(g2048);
        c1.contraction = g2048;
        c1.disjoint_group_id = 1;
        c2 = c1;
        c2.disjoint_group_id = 2;
        const Plan single_plan(
            std::vector<Node>{{0, c1, {}}},
            {.inputs = 2048. * 2048. * 2., .parameters = 2048. * 2048. * 2.,
             .outputs = 2048. * 2048. * 2.}
        );
        const Plan disj_plan(
            std::vector<Node>{{0, c1, {}}, {1, c2, {}}},
            {.inputs = 2. * 2048. * 2048. * 2., .parameters = 2. * 2048. * 2048. * 2.,
             .outputs = 2. * 2048. * 2048. * 2.}
        );
        Costs c1_shared = c1;
        c1_shared.disjoint_group_id = 0;
        Costs c2_shared = c2;
        c2_shared.disjoint_group_id = 0;
        const Plan shared_plan(
            std::vector<Node>{{0, c1_shared, {}}, {1, c2_shared, {}}},
            {.inputs = 2048. * 2048. * 2., .parameters = 2048. * 2048. * 2.,
             .outputs = 2. * 2048. * 2048. * 2.}
        );
        const Estimate single_est = single_plan.evaluate(rtx_cold, Phase::PersistentForward);
        const Estimate disj_est = disj_plan.evaluate(rtx_cold, Phase::PersistentForward);
        const Estimate shared_est = shared_plan.evaluate(rtx_cold, Phase::PersistentForward);
        const double single_hk = single_est.tiers[0].hk_bytes;
        check(single_hk > 0.0);
        check(std::abs(shared_est.tiers[0].hk_bytes - single_hk) <= 1.0);
        check(disj_est.tiers[0].hk_bytes > 1.8 * single_hk);

        // Uncertified group 0 + certified group 1 MUST NOT sum across persistent tiers.
        Costs c_zero = c1;
        c_zero.disjoint_group_id = 0;
        const Plan mixed_gid_plan(
            std::vector<Node>{{0, c_zero, {}}, {1, c1, {}}},
            {.inputs = 2. * 2048. * 2048. * 2., .parameters = 2. * 2048. * 2048. * 2.,
             .outputs = 2. * 2048. * 2048. * 2.}
        );
        const Estimate mixed_est = mixed_gid_plan.evaluate(rtx_cold, Phase::PersistentForward);
        check(std::abs(mixed_est.tiers[0].hk_bytes - single_hk) <= 1.0);
    }

    // P5 Regression: Out-of-order `[sum(parent=outer), outer]` persistent DAG must detect `outer`
    // as an internal producer (has consumer) and apply unmaterialized bound (<= 772 B, not 3,584 B).
    {
        MemoryHierarchy tiny_h;
        tiny_h.tiers.push_back(MemoryTier{
            .level_name = "l2",
            .tier_class = TierClass::SharedCache,
            .capacity_per_domain_bytes = 256.0,
            .bandwidth_bps = 1e9,
            .num_domains = 1,
            .persists_across_launches = true,
        });
        tiny_h.tiers.push_back(MemoryTier{
            .level_name = "hbm",
            .tier_class = TierClass::MainMemory,
            .capacity_per_domain_bytes = 1e9,
            .bandwidth_bps = 1e9,
            .num_domains = 1,
        });
        const Machine tiny_m{1e12, 1e9, 0., 0., tiny_h, CacheRegime::Cold, true};
        const GemmDesc outer64{.m = 64., .n = 64., .k = 1., .batch = 1., .b_a = 4., .b_b = 4., .b_c = 4.};
        Costs c_sum{.work = 4096., .traffic = 16388.};
        Costs c_outer{.work = 8192., .traffic = 16896., .contraction = outer64};
        const std::vector<Node> out_of_order{{10, c_sum, {20}}, {20, c_outer, {}}};
        const Plan ooo_plan(out_of_order, {.inputs = 512., .parameters = 0., .outputs = 4.});
        const Estimate est_ooo = ooo_plan.evaluate(tiny_m, Phase::PersistentForward);
        check(est_ooo.minimum_io <= 772.0 + 1e-6);
    }

    // Module 1 & 2: Unified HBL (Conv1d/2d/3d), FFT, SSM/LSTM, External Sort/TopK, and SpMM.
    {
        // 1x1 pointwise Conv2d matches exact GEMM HBL bound.
        const HblContractionDesc pw = conv_hbl_desc(4., 256., 512., 56. * 56., 1., 1., 2., 2., 2.);
        const GemmDesc pw_gemm{.m = 4. * 56. * 56., .n = 512., .k = 256., .batch = 1.,
                               .b_a = 2., .b_b = 2., .b_c = 2., .b_param_fraction = 1.};
        const double m_sm = 228. * 1024.;
        check(std::abs(hbl_hk_exact(pw, m_sm, 1., false, false)
                       - gemm_hk_exact(pw_gemm, m_sm, 1., false, false)) < 1.0);

        // 3x3 ResNet Conv2d: sqrt(9) = 3x smaller per-MAC HK factor than naive im2col GEMM,
        // still strictly > compulsory for large channels.
        const HblContractionDesc c3x3 = conv_hbl_desc(16., 256., 256., 56. * 56., 9., 1., 2., 2., 2.);
        const double q_c3x3 = hbl_io_exact(c3x3, m_sm, 1., false, false);
        check(q_c3x3 > c3x3.compulsory_reads + c3x3.compulsory_writes);

        // Depthwise 3x3 Conv2d: never exceeds feasible direct-conv compulsory streaming traffic.
        const HblContractionDesc dw3x3 = conv_hbl_desc(16., 256., 256., 56. * 56., 9., 256., 2., 2., 2.);
        const double dw_comp = dw3x3.compulsory_reads + dw3x3.compulsory_writes;
        check(std::abs(hbl_io_exact(dw3x3, m_sm, 1., false, false) - dw_comp) < 1e-6);

        // FFT butterfly lower bound (N = 2^20 complex64, M = 16 KiB -> > compulsory 2*N*8).
        const FftDesc fft_big{.n = 1048576., .batch = 4., .elem_bytes = 8.};
        const double q_fft = fft_io_exact(fft_big, 16. * 1024., 1., false);
        const double q_fft_comp = 2. * 4. * 1048576. * 8.;
        check(q_fft >= q_fft_comp && q_fft <= 10.0 * q_fft_comp);

        // SSM outer-product (Mamba-2 large state) vs dense LSTM transition spill.
        const SsmScanDesc mamba_big{
            .batch = 1., .seq_len = 4096., .n_heads = 16., .d_model = 256., .d_state = 256.,
            .b_act = 2., .b_state = 4., .dense_transition = false
        };
        const double q_mamba = ssm_scan_io_exact(mamba_big, 16. * 1024., 1., false);
        check(q_mamba > 4.0 * (4096. * 16. * 256. * 2.));
        const SsmScanDesc lstm_big{
            .batch = 1., .seq_len = 512., .n_heads = 1., .d_model = 1024., .d_state = 1024.,
            .b_act = 2., .b_state = 2., .dense_transition = true
        };
        const double q_lstm = ssm_scan_io_exact(lstm_big, 256. * 1024., 1., false);
        check(q_lstm >= 512. * (1024. * 1024. * 2. - 256. * 1024.) - 1.0);

        // External sort vs TopK: large N >> M sort beats compulsory; small-k TopK stays compulsory.
        const SortTopkDesc sort_big{.n = 64. * 1024. * 1024., .batch = 1., .k = 0., .elem_bytes = 4., .line_bytes = 64.};
        check(sort_topk_io_exact(sort_big, 16. * 1024., 1., false) > 0.);
        const SortTopkDesc topk_small{.n = 1024. * 1024., .batch = 1., .k = 16., .elem_bytes = 4., .line_bytes = 64.};
        const double q_topk = sort_topk_io_exact(topk_small, 256. * 1024., 1., false);
        check(q_topk >= 1024. * 1024. * 4. && q_topk < 1024. * 1024. * 5.);

        // SpMM Astra Round-2 regression: 16 rows referencing the SAME column (m=k=nnz=16, n=1,
        // elem=idx=line=4B) has feasible schedule 196 + 4 + 64 = 264 B (never 324 B).
        const SpmmDesc spmv_same_col{
            .nnz = 16., .m = 16., .n = 1., .k = 16.,
            .elem_bytes = 4., .idx_bytes = 4., .line_bytes = 4.
        };
        check(std::abs(spmm_io_exact(spmv_same_col, 256. * 1024., 1., false) - 264.0) < 1e-6);

        // Certified distinct B cache lines capture sector amplification cleanly.
        const SpmmDesc spmv_cert{
            .nnz = 100000., .m = 10000., .n = 1., .k = 10000.,
            .elem_bytes = 4., .idx_bytes = 4., .line_bytes = 64.,
            .distinct_b_rows = 10000., .distinct_b_lines = 10000.
        };
        const SpmmDesc spmv_noline{
            .nnz = 100000., .m = 10000., .n = 1., .k = 10000.,
            .elem_bytes = 4., .idx_bytes = 4., .line_bytes = 4.,
            .distinct_b_rows = 10000., .distinct_b_lines = 10000.
        };
        check(spmm_io_exact(spmv_cert, 256. * 1024., 1., false)
              > spmm_io_exact(spmv_noline, 256. * 1024., 1., false));

        // Astra Round-2 regressions:
        // (1) Non-parameter expanded BMM double-broadcast (`a_shared_batch=b_shared_batch=true`)
        //     must stay <= 4,224 B feasible schedule even when param fractions are 0.
        const GemmDesc bmm_bcast{
            .m = 1., .n = 1., .k = 16., .batch = 1024.,
            .b_a = 4., .b_b = 4., .b_c = 4.,
            .a_param_fraction = 0., .b_param_fraction = 0.,
            .a_shared_batch = true, .b_shared_batch = true
        };
        check(std::abs(gemm_io_exact(bmm_bcast, 256., 1., false, false) - 4224.0) < 1e-6);

        // (2) FP32 RFFT length 64 reads 256 B and writes 33*8 = 264 B -> 520 B (never 1,024 B).
        const FftDesc rfft64{
            .n = 64., .batch = 1., .elem_bytes = 8.,
            .in_elems = 64., .out_elems = 33., .in_elem_bytes = 4., .out_elem_bytes = 8.,
            .is_real_fft = true
        };
        check(std::abs(fft_io_exact(rfft64, 4096., 1., false) - 520.0) < 1e-6);

        // (3) Padded 31x31 Conv2d on 1x1 input/output (padding=15): only 1 active spatial tap!
        //     HK must stay well below 33,024 B feasible traffic (never 126,464 B).
        const HblContractionDesc pad31 =
            conv_hbl_desc(1., 64., 64., 1., 961., 1., 4., 4., 4., 1., false, false, false, 1., 1.);
        check(hbl_hk_exact(pad31, 256., 1., false, false) <= 33024.0);
        // Even without explicit active_spatial_pairs, passing spatial_in=1 clamps pairs <= 1*1.
        const HblContractionDesc pad31_auto =
            conv_hbl_desc(1., 64., 64., 1., 961., 1., 4., 4., 4., 1.);
        check(hbl_hk_exact(pad31_auto, 256., 1., false, false) <= 33024.0);

        // (4) Stride-2 1x1 FP32 Conv2d (1, 32, 16, 16) -> (1, 32, 8, 8): only 64 input spatial
        //     locations are read -> 8 KiB X + 4 KiB W + 8 KiB Y = 20 KiB feasible traffic (never 44 KiB).
        const HblContractionDesc s2_auto =
            conv_hbl_desc(1., 32., 32., 64., 1., 1., 4., 4., 4., 256., false, false, false, 64., 1.);
        check(std::abs(hbl_io_exact(s2_auto, 16384., 1., false, false) - 20480.0) < 1e-6);
        const HblContractionDesc s2_exact =
            conv_hbl_desc(1., 32., 32., 64., 1., 1., 4., 4., 4., 256., false, false, false, 64., 1., 64.);
        check(std::abs(hbl_io_exact(s2_exact, 16384., 1., false, false) - 20480.0) < 1e-6);
    }

    malformed({{0, {}, {1}}, {1, {}, {0}}});
    malformed({{2, {}, {99}}});
    malformed({{1, {}, {}}, {1, {}, {}}});
    malformed({{0, {.work = -1.}, {}}});
}
