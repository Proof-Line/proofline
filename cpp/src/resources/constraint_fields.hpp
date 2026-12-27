#pragma once

#include <proofline/resources/constraints.hpp>

#include <algorithm>
#include <concepts>

namespace proofline::resources::detail {

// Keep ordered sequences (notably dequantization preferences) intact.
// Lookup tables are visited in key order on every platform.
template <class Table, class Visitor>
void
entries(const Table& table, Visitor&& visit) {
    if constexpr (requires { typename Table::hasher; }) {
        using Entry = typename Table::value_type;
        std::vector<const Entry*> ordered;
        ordered.reserve(table.size());
        for (const Entry& entry : table)
            ordered.push_back(&entry);
        std::ranges::sort(ordered, {}, &Entry::first);
        for (const Entry* entry : ordered)
            visit(entry->first, entry->second);
    } else {
        for (const auto& [key, value] : table)
            visit(key, value);
    }
}

// Physical identity and the independent wire adapter visit exactly the same
// fields. Device labels, acquisition metadata and raw overrides are separate:
// the effective rates already account for all overrides.
template <class T, class Visitor>
void
fields(Visitor&& visit) {
    if constexpr (std::same_as<T, Device>) {
        visit("architecture", &T::architecture);
        visit("vendor", &T::vendor);
        visit("channels", &T::channels);
        visit("bandwidth", &T::bandwidth);
        visit("dispatch_seconds", &T::dispatch_seconds);
        visit("graph_seconds", &T::graph_seconds);
        visit("eager_seconds", &T::eager_seconds);
        visit("cache_capacity", &T::cache_capacity);
        visit("cache_bandwidth", &T::cache_bandwidth);
        visit("vram_bytes", &T::vram_bytes);
        visit("available_bytes", &T::available_bytes);
        visit("host_bandwidth", &T::host_bandwidth);
        visit("interconnect_bandwidth", &T::interconnect_bandwidth);
        visit("unified_memory", &T::unified_memory);
        visit("sms", &T::sms);
        visit("cluster_size", &T::cluster_size);
        visit("array_width", &T::array_width);
        visit("sm_sram_bytes", &T::sm_sram_bytes);
        visit("shared_bytes", &T::shared_bytes);
        visit("register_file_bytes", &T::register_file_bytes);
        visit("tensor_memory_bytes", &T::tensor_memory_bytes);
        visit("grid_sync_seconds", &T::grid_sync_seconds);
        visit("cluster_sync_seconds", &T::cluster_sync_seconds);
        visit("unified_l1_smem_bytes", &T::unified_l1_smem_bytes);
        visit("q_half_bytes", &T::q_half_bytes);
        visit("memory_tiers", &T::memory_tiers);
    } else if constexpr (std::same_as<T, Rate>) {
        visit("dense", &T::dense);
        visit("sparse", &T::sparse);
        visit("storage_bytes", &T::storage_bytes);
    } else if constexpr (std::same_as<T, FormatLayout>) {
        visit("activation_bytes", &T::activation_bytes);
        visit("trace_dtype", &T::trace_dtype);
        visit("packed", &T::packed);
        visit("sparse", &T::sparse);
    } else if constexpr (std::same_as<T, MemoryTier>) {
        visit("level_name", &T::level_name);
        visit("tier_class", &T::tier_class);
        visit("capacity_per_domain_bytes", &T::capacity_per_domain_bytes);
        visit("bandwidth_bps", &T::bandwidth_bps);
        visit("num_domains", &T::num_domains);
        visit("inclusive_with_inner", &T::inclusive_with_inner);
        visit("peer_group_size", &T::peer_group_size);
        visit("persists_across_launches", &T::persists_across_launches);
        visit("non_inclusive_storage", &T::non_inclusive_storage);
        visit("latency_s", &T::latency_s);
        visit("q_half_bytes", &T::q_half_bytes);
        visit("sub_ports_per_domain", &T::sub_ports_per_domain);
    } else if constexpr (std::same_as<T, occupancy::Limits>) {
        visit("warp_size", &T::warp_size);
        visit("max_warps", &T::max_warps);
        visit("max_ctas", &T::max_ctas);
        visit("max_threads", &T::max_threads);
        visit("max_registers_per_thread", &T::max_registers_per_thread);
        visit("max_registers_per_cta", &T::max_registers_per_cta);
        visit("register_words", &T::register_words);
        visit("partitions", &T::partitions);
        visit("register_quantum", &T::register_quantum);
        visit("smem_quantum", &T::smem_quantum);
        visit("smem_reservation", &T::smem_reservation);
        visit("smem_per_cta", &T::smem_per_cta);
        visit("smem_per_sm", &T::smem_per_sm);
        visit("supported", &T::supported);
    } else if constexpr (std::same_as<T, InstructionSet>) {
        visit("atoms", &T::atoms);
        visit("aliases", &T::aliases);
        visit("dequant_order", &T::dequant_order);
    } else if constexpr (std::same_as<T, Atom>) {
        visit("family", &T::family);
        visit("m", &T::m);
        visit("n", &T::n);
        visit("k", &T::k);
    } else if constexpr (std::same_as<T, ArchitectureFeatures>) {
        visit("est_dram_latency_ns", &T::est_dram_latency_ns);
        visit("est_l2_latency_ns", &T::est_l2_latency_ns);
        visit("fp16_accum_peak_mult", &T::fp16_accum_peak_mult);
        visit("smem_banks", &T::smem_banks);
        visit("smem_bank_width_bytes", &T::smem_bank_width_bytes);
        visit("sector_bytes", &T::sector_bytes);
        visit("cacheline_bytes", &T::cacheline_bytes);
        visit("max_vec_load_bytes", &T::max_vec_load_bytes);
        visit("max_extended_vec_load_bytes", &T::max_extended_vec_load_bytes);
        visit("has_cp_async", &T::has_cp_async);
        visit("has_async_copy", &T::has_async_copy);
        visit("has_tma", &T::has_tma);
        visit("has_wgmma", &T::has_wgmma);
        visit("has_tcgen05", &T::has_tcgen05);
        visit("has_setmaxnreg", &T::has_setmaxnreg);
        visit("has_cluster_dsm_isa", &T::has_cluster_dsm_isa);
        visit("has_l2_persisting_policy", &T::has_l2_persisting_policy);
        visit("approximate_exp", &T::approximate_exp);
        visit("requires_arch_suffix", &T::requires_arch_suffix);
    } else if constexpr (std::same_as<T, BuiltinArchitecture>) {
        visit("arch", &T::arch);
        visit("vendor", &T::vendor);
        visit("carveout", &T::carveout);
        visit("max_regfile_kb", &T::max_regfile_kb);
        visit("has_cluster_dsm", &T::has_cluster_dsm);
        visit("has_tmem", &T::has_tmem);
        visit("sfu_fp32_ratio", &T::sfu_fp32_ratio);
        visit("isa", &T::isa);
        fields<ArchitectureFeatures>(visit);
    } else {
        static_assert(!std::same_as<T, T>, "Unregistered physical constraint record");
    }
}

} // namespace proofline::resources::detail
