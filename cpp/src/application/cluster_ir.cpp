#include "proofline/application/cluster_ir.hpp"
#include "proofline/inference_memory.hpp"

#include <algorithm>
#include <cmath>
#include <limits>
#include <stdexcept>
#include <utility>

namespace proofline::application::cluster {
Projection
project(
    const serving::Model& model,
    const resources::ConstraintIR& target,
    planning::deployment::Encoding encoding,
    double reserve_gib,
    double min_host_gbs
) {
    const planning::DecoderIR* decoder = model.decoder();
    if (!decoder)
        throw std::invalid_argument(
            "Cluster planning requires a decoder entry with layer and attention geometry; "
            "use fit or plan for a general tensor program"
        );
    const auto& device = target.profile().device();
    if (!(device.sms >= 0. && device.sms < double(std::numeric_limits<fleet::Count>::max())))
        throw std::invalid_argument("Invalid processor count for a cluster rank");
    if (!(min_host_gbs >= 0. && std::isfinite(min_host_gbs)))
        throw std::invalid_argument("Expected nonnegative minimum host bandwidth");
    const auto offer = model.offer(target, std::move(encoding), 1, 0., reserve_gib);
    const auto& precision = offer.precision;
    const auto& shape = decoder->shape;
    const auto architecture = shape.architecture();
    const auto& mixer = architecture.mixer;
    const auto& ff = architecture.ff;
    const double layers = mixer.layers;
    const double moe = ff.moe_layers;
    const double unit = shape.is_moe() ? architecture.routed_moe_params / ff.experts : 0.;
    const double selected = ff.selected * unit;
    const double router = mixer.width * ff.experts;
    // The distributed policy charges shared experts as expert-width units.
    // Preserve this distinction from the collapsed single-replica equation.
    const double backbone =
        (layers - moe) * (mixer.attention_params + architecture.dense_mlp_params)
        + moe * (mixer.attention_params + ff.shared * unit + router);
    const double head = architecture.embedding.vocabulary * mixer.width;
    const double tables = architecture.embedding.tied ? head : 2 * head;
    const double routed = moe * architecture.routed_moe_params;
    const double vision = architecture.embedding.vision_params;
    const double resident_aux = architecture.embedding.resident_aux_params;
    const double resident_mtp = architecture.embedding.resident_mtp_params;
    const double non_expert_width = precision.non_expert_bytes > precision.weight_bytes
                                        ? precision.non_expert_bytes
                                        : precision.weight_bytes;
    const double aux_width = precision.non_expert_bytes > 0.
                                 ? precision.non_expert_bytes
                                 : precision.weight_bytes;
    const auto full = static_cast<fleet::Count>(mixer.global_layers + mixer.sliding_layers);
    const double vocab_delta =
        inference::vocabulary_delta(head, architecture.embedding.tied, precision);
    return {
        {static_cast<fleet::Count>(mixer.layers),
         static_cast<fleet::Count>(ff.moe_layers),
         full,
         mixer.width,
         mixer.query_heads,
         mixer.kv_heads,
         mixer.key_width + mixer.value_width,
         architecture.embedding.vocabulary,
         double(ff.experts),
         double(ff.selected),
         unit,
         selected,
         backbone / layers,
         tables,
         backbone + moe * selected + head,
         backbone + routed + tables + vision + resident_aux + resident_mtp,
         precision.weight_bytes,
         precision.activation_bytes},
        {static_cast<fleet::Count>(device.sms),
         offer.machine.tensor_rate,
         offer.machine.bandwidth,
         offer.machine.launch_seconds,
         offer.usable_bytes,
         std::max(min_host_gbs, device.host_bandwidth / 1e9)},
        backbone * non_expert_width + tables * precision.weight_bytes + vocab_delta,
        routed * precision.weight_bytes,
        std::max<fleet::Count>(1, full) * mixer.kv_elements * precision.kv_bytes,
        target.revision(),
        vision * non_expert_width
            + resident_aux * aux_width
            + resident_mtp * precision.weight_bytes,
    };
}
} // namespace proofline::application::cluster
