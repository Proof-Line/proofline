#include "proofline/planning/encoding.hpp"
#include "proofline/planning/decoder_ir.hpp"
#include "proofline/resources/constraints.hpp"

#include <algorithm>
#include <cmath>
#include <stdexcept>
#include <utility>

namespace proofline::planning::deployment {
void
Encoding::bind_layout(const resources::ConstraintIR& target) {
    format = target.canonical_format(format);
    const auto layout = target.layouts().find(format);
    if (layout == target.layouts().end())
        throw std::invalid_argument("Constraint IR lacks a layout for " + format);
    activation_bytes = layout->second.activation_bytes;
    sparse_capable = layout->second.sparse;
}

double
Encoding::weight_bytes(double dense_bytes) const noexcept {
    const double payload =
        sparse && sparse_capable ? 0.5 * dense_bytes + sparse_metadata_bytes : dense_bytes;
    return payload + (group_size ? group_metadata_bytes / group_size : 0.);
}

std::string
Encoding::effective_cache(bool bf16) const {
    return (!explicit_cache && !bf16 && cache_format == "bf16") ? "fp16" : cache_format;
}

bool
Encoding::software(const resources::ResourceProfile& profile) const {
    return !capability.empty() && !profile.supports(capability);
}

double
Encoding::tensor_rate(const resources::ResourceProfile& profile) const {
    if (software(profile) || weight_only) {
        return profile.peak_flops(profile.supports("supports_bf16") ? "bf16" : "fp16", sparse);
    }
    return profile.peak_flops(format, sparse);
}

Offer
Encoding::offer(
    const resources::ResourceProfile& profile,
    Count devices,
    double hourly_usd,
    double reserve_gib
) const {
    if (!devices)
        throw std::invalid_argument("deployment requires at least one device");
    if (!(hourly_usd >= 0 && std::isfinite(hourly_usd * devices)))
        throw std::invalid_argument("expected a finite nonnegative hourly_usd for this fleet");
    if (!(reserve_gib >= 0 && std::isfinite(reserve_gib)))
        throw std::invalid_argument("expected a finite nonnegative reserve_gib");
    const auto& device = profile.device();
    const double weight = weight_bytes(profile.storage_bytes(format));
    const auto cache = effective_cache(profile.supports("supports_bf16"));
    const double link =
        device.interconnect_bandwidth > 0 ? device.interconnect_bandwidth : device.host_bandwidth;
    return {
        {tensor_rate(profile),
         profile.peak_flops("fp32"),
         profile.bandwidth(),
         profile.graph_seconds()},
        {weight,
         activation_bytes,
         profile.storage_bytes(cache),
         head_format.empty() ? weight : profile.storage_bytes(head_format),
         software(profile) ? unpack_cost : 0.,
         head_format.empty(),
         embed_format.empty() ? 0. : profile.storage_bytes(embed_format),
         non_expert_format.empty() ? 0. : profile.storage_bytes(non_expert_format)},
        devices,
        profile.usable_vram_bytes(reserve_gib),
        link / 1e9,
        hourly_usd
    };
}

Offer
target_offer(
    const resources::ConstraintIR& target,
    Encoding encoding,
    Count devices,
    double hourly_usd,
    double reserve_gib,
    const DecoderIR* decoder
) {
    return resolve_encoding(target, std::move(encoding), decoder)
        .offer(target.profile(), devices, hourly_usd, reserve_gib);
}

Encoding
resolve_encoding(
    const resources::ConstraintIR& target,
    Encoding encoding,
    const DecoderIR* decoder
) {
    const auto& profile = target.profile();
    encoding.bind_layout(target);
    encoding.sparse = encoding.sparse && encoding.sparse_capable;

    // Unknown table names must not silently acquire the profile's fallback
    // storage width. Only a model's advisory base dtype permits a fallback.
    const auto check_storage = [&](const std::string& name) {
        if (!profile.rates().contains(name))
            throw std::invalid_argument("Constraint IR lacks a storage rate for " + name);
    };
    const bool bf16 = profile.supports("supports_bf16");
    encoding.cache_format = target.canonical_format(encoding.cache_format);
    check_storage(encoding.effective_cache(bf16));
    if (decoder
        && (decoder->unquantized_lm_head || decoder->unquantized_embeddings)
        && encoding.weight_bytes(profile.storage_bytes(encoding.format)) < 2.) {
        std::string base = target.canonical_format(decoder->base_dtype);
        if (!target.layouts().contains(base) || (!bf16 && base == "bf16"))
            base = bf16 ? "bf16" : "fp16";
        if (decoder->unquantized_lm_head && encoding.head_format.empty())
            encoding.head_format = base;
        if (decoder->unquantized_embeddings && encoding.embed_format.empty())
            encoding.embed_format = base;
    }
    if (decoder && !decoder->non_expert_dtype.empty() && encoding.non_expert_format.empty()) {
        const std::string non_exp = target.canonical_format(decoder->non_expert_dtype);
        if (profile.rates().contains(non_exp)
            && profile.storage_bytes(non_exp)
                   > encoding.weight_bytes(profile.storage_bytes(encoding.format))) {
            encoding.non_expert_format = non_exp;
        }
    }
    for (std::string* name :
         {&encoding.head_format, &encoding.embed_format, &encoding.non_expert_format}) {
        if (!name->empty()) {
            *name = target.canonical_format(*name);
            check_storage(*name);
        }
    }
    return encoding;
}

std::vector<Generation>
compare_encodings(
    const inference::Architecture& model,
    const inference::Coefficients& costs,
    const inference::Request& request,
    Count batch,
    std::span<const Offer> offers,
    std::size_t baseline
) {
    if (offers.empty())
        return {};
    if (baseline >= offers.size())
        throw std::invalid_argument("baseline must identify a generation offer");
    std::vector<Generation> rows;
    rows.reserve(offers.size());
    for (const Offer& offer : offers) {
        const inference::Plan plan{model, offer.machine, offer.precision, costs, request};
        const inference::Estimate estimate = plan.evaluate(batch);
        const double bytes = estimate.weights_bytes + estimate.kv_retained + estimate.state_bytes;
        rows.push_back({estimate, bytes <= offer.usable_bytes, 1, 1});
    }
    const auto duration = [](double seconds) { return std::max(seconds * 1e3, 1e-12); };
    const inference::Estimate& ref = rows[baseline].estimate;
    for (Generation& row : rows) {
        row.end_to_end_speedup = duration(ref.prefill_time + ref.decode_time)
                                 / duration(row.estimate.prefill_time + row.estimate.decode_time);
        if (request.generated) {
            row.decode_speedup = duration(ref.decode_time) / duration(row.estimate.decode_time);
        }
    }
    return rows;
}
} // namespace proofline::planning::deployment
