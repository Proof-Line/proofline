#include "proofline/planning/encoding.hpp"
#include "proofline/planning/catalog.hpp"
#include "proofline/planning/decoder_ir.hpp"
#include "proofline/resources/constraints.hpp"

#include <cassert>
#include <limits>
#include <stdexcept>

int
main() {
    using namespace proofline::planning::deployment;
    Encoding q{"w4a16", "bf16", "supports_fp4", true, 2, 2, .125, 1.05, true};
    assert(q.effective_cache(false) == "fp16");
    q.explicit_cache = true;
    assert(q.effective_cache(false) == "bf16");
    q.group_size = 128;
    assert(q.weight_bytes(.5) == .515625);
    q.sparse = true;
    assert(q.weight_bytes(.5) == .390625);

    using namespace proofline::resources;
    const ConstraintIR pin = builtin_constraints("v100");
    auto layouts = pin.layouts();
    layouts.at("w4a16").activation_bytes = 4;
    layouts.at("w4a16").sparse = false;
    auto aliases = pin.aliases();
    aliases["compact"] = "w4a16";
    aliases["wide"] = "fp32";
    const ConstraintIR target(pin.profile(), pin.architecture(), aliases, layouts);
    proofline::planning::DecoderIR
        model{builtin_model("llama3-8b"), "model", "ref", "torch.BFloat16", true, true};
    Encoding format = builtin_encoding("w4a16");
    format.format = "torch.Compact";
    format.sparse = true;
    const Offer offer = target_offer(target, format, 2, 1.5, 0, &model);
    assert(offer.devices == 2 && offer.hourly_usd == 1.5);
    assert(offer.precision.activation_bytes == 4 && offer.precision.weight_bytes == .5);
    assert(offer.precision.head_bytes == 2 && offer.precision.embed_bytes == 2);
    assert(offer.precision.kv_bytes == 2 && !offer.precision.unpack_head);
    assert(offer.machine.tensor_rate == pin.profile().peak_flops("fp16"));
    // The target resolves explicit choices before applying model hints.
    format.head_format = "compact";
    format.embed_format = "wide";
    format.cache_format = "torch.float8";
    format.explicit_cache = true;
    const Offer overrides = target_offer(target, format, 1, 0, 0, &model);
    assert(overrides.precision.head_bytes == .5 && overrides.precision.embed_bytes == 4);
    assert(overrides.precision.kv_bytes == 1);
    assert(format.format == "torch.Compact" && format.activation_bytes == 2 && format.sparse);

    for (const double price : {-1., std::numeric_limits<double>::infinity()}) {
        try {
            (void)target_offer(target, format, 1, price, 0);
            assert(false);
        } catch (const std::invalid_argument&) {}
    }
}
