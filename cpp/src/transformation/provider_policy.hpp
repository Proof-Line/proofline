#pragma once

#include "proofline/transformation/machine_plan.hpp"

namespace proofline::transformation::machine {

// The caller already owns an executable framework implementation. Its
// products are library calls even when the whole expression has no named
// equivalent. Only real paired evidence, a binding requested by the caller,
// or a storage requirement can justify crossing this boundary in auto mode.
struct ProviderPolicy {
    bool named{}, retain_primitives{};

    ProviderPolicy(
        std::span<const Variant> variants,
        bool paired,
        const Variant* winner = nullptr
    ) {
        if (paired) {
            // A joint edit search must preserve the library tie-breaker
            // from the local comparison of measured alternatives.
            named = winner && winner->prefers_library();
            return;
        }
        for (const Variant& v : variants)
            if (v.legal) {
                named |= v.prefers_library();
                retain_primitives |= v.library == Library::ReplacesPrimitive;
            }
    }

    [[nodiscard]] bool
    preferred(const Variant& variant) const {
        return (!named || variant.prefers_library())
               && (!retain_primitives || variant.library != Library::ReplacesPrimitive);
    }
};
} // namespace proofline::transformation::machine
