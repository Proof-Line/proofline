#include "proofline/resources/constraints.hpp"
#include "constraint_fields.hpp"
#include "fingerprint.hpp"
#include "proofline/resources/catalog.hpp"
#include "proofline/resources/residual.hpp"

#include <algorithm>
#include <cmath>
#include <iomanip>
#include <locale>
#include <sstream>
#include <type_traits>

namespace proofline::resources {
namespace {

// Map order, negative zero and optional fields must have the same meaning on
// a machine reading an artifact as on the machine that produced it.
template <class T>
void
append(detail::Fingerprint& tag, const T& value) {
    if constexpr (std::same_as<T, std::string>) {
        tag.append(value);
    } else if constexpr (std::same_as<T, double>) {
        tag.append(value == 0. ? 0. : value);
    } else if constexpr (std::integral<T> || std::is_enum_v<T>) {
        tag.word(static_cast<std::uint64_t>(value));
    } else if constexpr (requires { value.has_value(); }) {
        tag.word(value.has_value());
        if (value)
            append(tag, *value);
    } else if constexpr (requires { typename T::mapped_type; }) {
        tag.word(value.size());
        detail::entries(value, [&](const std::string& key, const auto& item) {
            tag.append(key);
            append(tag, item);
        });
    } else if constexpr (requires { typename T::value_type; }) {
        tag.word(value.size());
        for (const auto& item : value)
            append(tag, item);
    } else {
        detail::fields<T>([&](const char* name, auto member) {
            tag.append(name);
            append(tag, value.*member);
        });
    }
}

template <class T>
bool
same_fields(const T& a, const T& b) {
    bool same = true;
    detail::fields<T>([&](const char*, auto member) { same = same && a.*member == b.*member; });
    return same;
}

std::string
normalize(std::string_view spelling) {
    constexpr std::string_view spaces = " \t\r\n";
    const auto first = spelling.find_first_not_of(spaces);
    if (first == spelling.npos)
        return {};
    spelling = spelling.substr(first, spelling.find_last_not_of(spaces) - first + 1);
    std::string value(spelling);
    for (char& ch : value)
        if (ch >= 'A' && ch <= 'Z')
            ch += 'a' - 'A';
    if (value.starts_with("torch."))
        value.erase(0, 6);
    return value;
}

const std::string&
canonical(const ConstraintIR::Aliases& aliases, const std::string& key) {
    const auto match = aliases.find(key);
    return match == aliases.end() ? key : match->second;
}

// Throughput-only profiles may omit resource measurements. A missing rate
// stays zero, and an unbounded backing store is represented by +infinity.
template <class T>
void
check_quantities(const T& values, std::string_view section) {
    detail::fields<T>([&](const char* name, auto member) {
        const auto& value = values.*member;
        using Field = std::remove_cvref_t<decltype(value)>;
        if constexpr (std::is_arithmetic_v<Field> && !std::same_as<Field, bool>) {
            if constexpr (std::same_as<T, MemoryTier> && std::same_as<Field, double>)
                if (member == &MemoryTier::capacity_per_domain_bytes && value > 0.)
                    return;
            if (value < 0 || !std::isfinite(value))
                throw std::invalid_argument(
                    std::string(section) + "." + name + ": expected a finite nonnegative quantity"
                );
        }
    });
}

void
check_physical(const ResourceProfile& profile, const BuiltinArchitecture& arch) {
    const Device& device = profile.device();
    check_quantities(device, "device");
    if (device.sms < 1 || device.sms >= 0x1p63 || std::trunc(device.sms) != device.sms)
        throw std::invalid_argument("device.sms: expected a positive whole number of processors");
    if (device.available_bytes
        && (!std::isfinite(*device.available_bytes) || *device.available_bytes < 0))
        throw std::invalid_argument("device.available_bytes: expected a finite nonnegative size");
    for (const auto& [key, rate] : device.channels)
        if (!std::isfinite(rate) || rate < 0)
            throw std::invalid_argument("device.channels." + key + ": invalid physical channel");
    for (const auto& [format, rate] : profile.rates()) {
        check_quantities(rate, "rates." + format);
        if (!(rate.storage_bytes > 0))
            throw std::invalid_argument(
                "rates." + format + ".storage_bytes: expected positive width"
            );
    }
    for (const auto& tier : device.memory_tiers) {
        check_quantities(tier, "device.memory_tiers");
        if (tier.num_domains < 1 || tier.peer_group_size <= 0. || tier.sub_ports_per_domain < 1)
            throw std::invalid_argument("Invalid memory tier topology: " + tier.level_name);
    }
    check_quantities(arch, "architecture");
    check_quantities(arch.carveout, "architecture.carveout");
    for (const auto& [format, atom] : arch.isa.atoms)
        if (atom.m <= 0 || atom.n <= 0 || atom.k <= 0)
            throw std::invalid_argument(
                "architecture.isa.atoms." + format + ": invalid dimensions"
            );
}

} // namespace

struct ConstraintIR::Data {
    ResourceProfile profile;
    BuiltinArchitecture architecture;
    Aliases aliases;
    Layouts layouts;
    std::string revision;

    Data(
        ResourceProfile p,
        std::optional<BuiltinArchitecture> arch,
        Aliases names,
        std::optional<Layouts> formats = {}
    )
        : profile(std::move(p)),
          architecture(arch ? std::move(*arch) : builtin_architecture(profile)),
          aliases(std::move(names)),
          layouts(formats ? std::move(*formats) : builtin_layouts()) {
        // A catalog can explicitly spell each canonical alias as x -> x.
        // Such entries add no information to the physical representation.
        std::erase_if(aliases, [](const auto& entry) { return entry.first == entry.second; });
        if (!formats)
            std::erase_if(layouts, [&](const auto& entry) {
                return !profile.rates().contains(entry.first);
            });
        for (const auto& [key, layout] : layouts) {
            if (!profile.rates().contains(key))
                throw std::invalid_argument("layouts." + key + ": missing storage rate");
            if (!(layout.activation_bytes > 0. && std::isfinite(layout.activation_bytes)))
                throw std::invalid_argument("layouts." + key + ".activation_bytes: invalid width");
            if (layout.trace_dtype.empty())
                throw std::invalid_argument("layouts." + key + ".trace_dtype: missing arithmetic");
        }
        check_physical(profile, architecture);
        if (profile.device().register_file_bytes > 0.)
            architecture.carveout = architecture.limits(profile);
        else if (!architecture.carveout.register_words)
            architecture.carveout.supported = false;
        detail::Fingerprint tag;
        append(tag, profile.device());
        append(tag, profile.rates());
        append(tag, architecture);
        append(tag, aliases);
        append(tag, layouts);
        revision = tag.label("constraints-v1:");
    }
};

ConstraintIR
residual(const ConstraintIR& base, const Residual& share) {
    for (double fraction :
         {share.tensor, share.scalar, share.special, share.memory, share.cache, share.host})
        if (!(fraction >= 0. && fraction <= 1.))
            throw std::invalid_argument("Residual fractions must be in [0, 1]");
    for (double amount : {share.occupied_bytes, share.minimum_bytes, share.fallback_host_bandwidth})
        if (!(amount >= 0. && std::isfinite(amount)))
            throw std::invalid_argument(
                "Residual resource quantities must be finite and nonnegative"
            );

    const auto& profile = base.profile();
    Device device = profile.device();
    auto rates = profile.rates();
    // Scale resolved channels rather than evaluating a potentially unrelated
    // policy on the replay worker. Sparse/dense ratios and storage survive.
    const auto compute_share = [&](const std::string& spelling) {
        const auto& key = canonical(base.aliases(), spelling);
        const auto it = base.layouts().find(key);
        if (key == "fp32"
            || key == "fp64"
            || (it != base.layouts().end()
                && !it->second.packed
                && key != "tf32"
                && (it->second.trace_dtype == "fp32" || it->second.trace_dtype == "fp64")))
            return share.scalar;
        return share.tensor;
    };
    for (auto& [key, rate] : rates) {
        const double scale = compute_share(key);
        rate.dense *= scale;
        rate.sparse *= scale;
    }
    for (auto& [key, value] : device.overrides)
        value *= compute_share(key);
    for (auto& [key, value] : device.channels)
        if (key == "F" || key == "F_fp8" || key == "F_int8" || key == "F_fp4" || key == "F_tf32")
            value *= share.tensor;
    // Materialize a missing channel only when its fallback would inherit a
    // different load. Idle projections keep the original physical identity.
    if (device.channels.contains("F_fp32"))
        device.channels["F_fp32"] *= share.scalar;
    else if (share.scalar != share.tensor)
        device.channels["F_fp32"] = profile.peak_flops("fp32") * share.scalar;
    if (device.channels.contains("F_sfu") || share.special != share.scalar)
        device.channels["F_sfu"] =
            profile.sfu_flops(base.architecture().sfu_fp32_ratio) * share.special;

    const auto remaining = [&](double bytes) {
        return std::min(bytes, std::max(share.minimum_bytes, bytes - share.occupied_bytes));
    };
    device.vram_bytes = remaining(device.vram_bytes);
    if (device.available_bytes)
        device.available_bytes = remaining(*device.available_bytes);
    std::ostringstream name;
    name.imbue(std::locale::classic());
    name
        << device.name
        << "-residual("
        << std::fixed
        << std::setprecision(1)
        << device.vram_bytes / 0x1p30
        << "GB)";
    device.name = name.str();
    device.bandwidth *= share.memory;
    if (share.host != 1.)
        device.host_bandwidth =
            (device.host_bandwidth > 0. ? device.host_bandwidth : share.fallback_host_bandwidth)
            * share.host;
    if (share.evict_cache) {
        device.cache_capacity = 0.;
        device.cache_bandwidth = device.bandwidth;
        // Zero capacity denotes unbounded storage in the tier contract.
        // Remove the unavailable cache level rather than setting it to zero.
        std::erase_if(device.memory_tiers, [](const MemoryTier& tier) {
            return tier.tier_class == TierClass::SharedCache;
        });
    } else if (device.cache_bandwidth > 0. || share.cache != share.memory) {
        device.cache_bandwidth =
            (device.cache_bandwidth > 0. ? device.cache_bandwidth : profile.bandwidth())
            * share.cache;
    }
    for (auto& tier : device.memory_tiers) {
        if (tier.tier_class == TierClass::SharedCache)
            tier.bandwidth_bps *= share.cache;
        if (tier.tier_class == TierClass::HostInterconnect)
            tier.bandwidth_bps *= share.host;
        if (tier.tier_class == TierClass::MainMemory) {
            tier.bandwidth_bps *= share.memory;
            if (share.occupied_bytes > 0.
                && tier.capacity_per_domain_bytes > 0.
                && std::isfinite(tier.capacity_per_domain_bytes))
                tier.capacity_per_domain_bytes =
                    remaining(tier.capacity_per_domain_bytes * tier.num_domains) / tier.num_domains;
        }
    }
    return ConstraintIR(
        ResourceProfile::from_rates(std::move(device), std::move(rates)),
        base.architecture(),
        base.aliases(),
        base.layouts()
    );
}

ConstraintIR::ConstraintIR(ResourceProfile profile)
    : data_(std::make_shared<Data>(std::move(profile), std::nullopt, builtin_formats().aliases)) {}

ConstraintIR::ConstraintIR(
    ResourceProfile profile,
    BuiltinArchitecture architecture,
    Aliases aliases
)
    : data_(
          std::make_shared<Data>(std::move(profile), std::move(architecture), std::move(aliases))
      ) {}

ConstraintIR::ConstraintIR(
    ResourceProfile profile,
    BuiltinArchitecture architecture,
    Aliases aliases,
    Layouts layouts
)
    : data_(
          std::make_shared<Data>(
              std::move(profile),
              std::move(architecture),
              std::move(aliases),
              std::move(layouts)
          )
      ) {}

const ResourceProfile&
ConstraintIR::profile() const noexcept {
    return data_->profile;
}

const BuiltinArchitecture&
ConstraintIR::architecture() const noexcept {
    return data_->architecture;
}

const occupancy::Limits&
ConstraintIR::limits() const noexcept {
    return architecture().carveout;
}

const ConstraintIR::Aliases&
ConstraintIR::aliases() const noexcept {
    return data_->aliases;
}

const ConstraintIR::Layouts&
ConstraintIR::layouts() const noexcept {
    return data_->layouts;
}

std::string
ConstraintIR::canonical_format(std::string_view spelling) const {
    return canonical(aliases(), normalize(spelling));
}

Instruction
ConstraintIR::instruction(std::string_view spelling) const {
    const std::string key = normalize(spelling);
    return architecture().isa.lookup(key, canonical(aliases(), key));
}

occupancy::Result
ConstraintIR::evaluate_launch(const occupancy::Request& request) const {
    return occupancy::evaluate(limits(), request);
}

const std::string&
ConstraintIR::revision() const noexcept {
    return data_->revision;
}

bool
ConstraintIR::operator==(const ConstraintIR& other) const {
    return data_ == other.data_
           || (revision() == other.revision()
               && same_fields(profile().device(), other.profile().device())
               && profile().rates() == other.profile().rates()
               && same_fields(architecture(), other.architecture())
               && aliases() == other.aliases()
               && layouts() == other.layouts());
}

} // namespace proofline::resources
