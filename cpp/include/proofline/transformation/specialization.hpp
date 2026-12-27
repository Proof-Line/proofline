#pragma once

#include "proofline/transformation/launch_fit.hpp"

#include <cstddef>
#include <cstdint>
#include <memory>
#include <optional>
#include <span>
#include <string>
#include <vector>

namespace proofline::transformation {

using InputShape = std::vector<std::int64_t>;

struct Scenario {
    InputShape shape;
    double weight{1};
    std::optional<double> reference_us;
    std::optional<double> kernel_us;
    // The logical N of a matrix product. A zero value keeps legacy left-only
    // samples open. A shape observation prices a launch, never narrows its ABI.
    std::size_t output_columns{};

    [[nodiscard]] std::optional<LaunchSample> launch_sample(bool product) const;
    [[nodiscard]] std::optional<LaunchSample>
    launch_sample(bool product, std::size_t dynamic_axes) const;
};

enum class Specialize { Aot, Jit, Hybrid };

// The backend names an emitter; this policy decides whether modeled gains
// alone may displace a framework implementation at a live source site.
enum class LiveProvider { Explicit, LibraryFirst };

struct DispatchPolicy {
    Specialize mode;
    bool dynamic;
    double bandwidth; // bytes/s
    double launch_us;
    double dispatch_us{};
    double setup_us{}; // Incremental preparation cost per selected shape.
    std::size_t reuse{1};
    std::size_t max_variants{8};
    std::size_t hot_threshold{4};
};

struct Variant {
    InputShape shape; // The empty key denotes the generic implementation.
    kernels::Guard guard;
};

struct LaunchSchedule {
    LaunchSpace domain;
    kernels::MatrixSchedule geometry;
    std::string adjustment;
};

struct Portfolio {
    std::vector<Variant> variants;
    std::vector<InputShape> excluded_shapes;
    std::string reason;
    std::optional<double> baseline_us;
    std::optional<double> expected_us;
    std::size_t hot_threshold;
    bool adaptive;
    std::size_t max_variants;
    // Occurrences can share the physical solution but have distinct dispatchers.
    std::shared_ptr<const LaunchSchedule> schedule{};
};

// One portfolio per region, in request order. Each shape keys a mutually
// exclusive path; repeated observations of that shape share one setup cost.
// A target-independent study leaves ISA checks to the generated guard. A
// pinned study excludes implementations already known to be inapplicable.
[[nodiscard]] std::vector<Portfolio> plan_specializations(
    std::span<const kernels::KernelSpec> kernels,
    std::span<const Scenario> scenarios,
    const DispatchPolicy& policy,
    const resources::ResourceProfile* target = nullptr
);

// Price the geometry selected by fit_launch against the same physical
// snapshot. Standalone price-only clients can still pass a rate profile.
[[nodiscard]] std::vector<Portfolio> plan_fitted_specializations(
    std::span<const kernels::KernelSpec> kernels,
    std::span<const Scenario> scenarios,
    const DispatchPolicy& policy,
    const machine::Target& target
);

// A vanilla call already has a framework implementation. Fused pointwise
// programs and row inputs may still need a generated implementation.
[[nodiscard]] bool framework_covered(const kernels::KernelProgram&) noexcept;

[[nodiscard]] std::vector<Portfolio> plan_live_specializations(
    std::span<const kernels::KernelSpec> kernels,
    std::span<const Scenario> scenarios,
    const DispatchPolicy& policy,
    const machine::Target& target,
    std::span<const LiveProvider> providers
);

} // namespace proofline::transformation
