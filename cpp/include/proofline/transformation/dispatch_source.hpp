#pragma once

#include <proofline/kernels/emission.hpp>
#include <proofline/transformation/specialization.hpp>

namespace proofline::transformation {
// Return an independent module with a public run(reference, *inputs).
// A declined portfolio has no source; guard.reason explains the decision.
[[nodiscard]] kernels::KernelArtifact emit_dispatch(
    const kernels::KernelProgram& program,
    kernels::Backend backend,
    std::string_view dtype,
    std::string_view semantics,
    const Portfolio& portfolio,
    Specialize mode,
    const std::string& name = "region",
    bool autograd = false
);

// Prefix once with kernels::kernel_preamble(backend) when composing sites.
[[nodiscard]] kernels::KernelArtifact emit_dispatch_site(
    const kernels::KernelProgram& program,
    kernels::Backend backend,
    std::string_view dtype,
    std::string_view semantics,
    const Portfolio& portfolio,
    Specialize mode,
    const std::string& name,
    bool autograd = false
);

// A consumer can bind several independent dispatch sites to one previously
// emitted implementation. The owning site names itself as the launcher.
[[nodiscard]] kernels::KernelArtifact bind_dispatch_site(
    const kernels::KernelProgram& program,
    kernels::Backend backend,
    std::string_view dtype,
    std::string_view semantics,
    const Portfolio& portfolio,
    Specialize mode,
    const std::string& name,
    bool autograd,
    const std::string& launcher
);
} // namespace proofline::transformation
