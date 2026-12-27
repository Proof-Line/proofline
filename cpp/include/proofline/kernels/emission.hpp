#pragma once

#include <proofline/kernels/codegen.hpp>

#include <cmath>
#include <cstddef>
#include <optional>
#include <span>
#include <string>
#include <string_view>
#include <vector>

namespace proofline::kernels {
enum class KernelFamily { Pointwise, Softmax, RmsNorm, Gemm, LayerNorm };

[[nodiscard]] constexpr std::size_t
cuda_row_shared_bytes(KernelFamily family, std::size_t width) {
    // emit_cuda uses a distinct partial[32] array per reduction pass.
    return sizeof(float) * (width + (family == KernelFamily::RmsNorm ? 32 : 64));
}

[[nodiscard]] constexpr std::size_t
triton_row_shared_bytes(occupancy::Count warps) {
    return warps > 1 ? sizeof(float) * warps : 0;
}

enum class Backend { Triton, Cuda };

struct RowResources {
    std::size_t shared_bytes, chunks, input_passes;
    bool streaming;
};

// Bound launches key the table by logical width. The physical block is
// the resident tile or the update chunk used on each streaming pass.
// Shared storage is reused across sequential reductions in the same CTA.
[[nodiscard]] constexpr RowResources
row_resources(Backend backend, KernelFamily family, std::size_t width, int block, int warps) {
    const bool cuda = backend == Backend::Cuda;
    const bool streaming = width > std::size_t(block);
    const std::size_t chunks = streaming ? 1 + (width - 1) / std::size_t(block) : 1;
    const std::size_t row = cuda && !streaming && width > 32 ? width * sizeof(float) : 0;
    const std::size_t passes = cuda && family != KernelFamily::RmsNorm ? 3 : 2;
    return {row + triton_row_shared_bytes(warps), chunks, streaming ? passes : 1, streaming};
}

enum class Op {
    Constant,
    Add,
    Sub,
    Mul,
    Div,
    Neg,
    Abs,
    Square,
    Sqrt,
    Rsqrt,
    Relu,
    Silu,
    Gelu,
    Sigmoid,
    Tanh,
    Exp,
    Log,
    Sin,
    Cos,
    Maximum,
    Minimum,
    Gt,
    Ge,
    Lt,
    Le,
    Eq,
    Ne,
    Where,
    // Keep existing opcode identities stable in saved implementations. A
    // compound activation has one eager-visible result and rounding point.
    GeluTanh,
    Hardswish,
    Hardsigmoid,
    Relu6
};

struct Instruction {
    Op op;
    std::vector<std::size_t> inputs;
    std::optional<double> literal{};

    [[nodiscard]] bool
    operator==(const Instruction& other) const {
        // Rendering a literal must preserve the sign of IEEE zero.
        return op == other.op
               && inputs == other.inputs
               && literal == other.literal
               && (!literal || std::signbit(*literal) == std::signbit(*other.literal));
    }
};

// Slots 0..input_count-1 are external tensors. Instruction i defines slot
// input_count+i. A GEMM epilogue may read only slot 0 (product plus optional
// bias) and computed slots. Row kernels reduce the last pointwise result.
struct KernelProgram {
    KernelFamily family;
    std::size_t input_count;
    std::vector<Instruction> program;
    std::optional<double> epsilon{};
    bool transpose_b{};
    bool bias{}; // GEMM / LayerNorm bias, or the pre-existing RMSNorm scale flag
    // Optional contiguous blocks repeated over outer and inner tensor axes.
    std::vector<std::size_t> broadcast_inputs{};
    std::vector<std::size_t> normalized_shape{};
    bool weight{}; // LayerNorm scale; affine ports follow data in scale, shift order.
    MatrixSchedule matrix{};
    // Explicit opt-in (Semantics::Numerical only) to lower supported SFU
    // activations to zero-SFU Estrin FP32 FMA polynomials (<= 1e-3 abs err).
    bool approx_sfu{};
    // Physical pointwise/reduction launches. Products carry their geometry
    // in matrix. Empty tables select the target-independent defaults.
    std::vector<LaunchBucket> vector_buckets{};
    // Explicit NVIDIA register ceilings are backend directives; ordinary
    // targets leave allocation decisions with the compiler.
    int register_limit{};
    std::vector<std::pair<int, int>> register_limits_by_warps{};
    // When normalized_shape is empty, the operation observes this many
    // trailing dimensions of the activation or affine parameter.
    std::size_t dynamic_axes{1};

    bool operator==(const KernelProgram&) const = default;

    [[nodiscard]] bool
    weighted() const {
        return family == KernelFamily::RmsNorm ? bias : family == KernelFamily::LayerNorm && weight;
    }

    [[nodiscard]] bool
    shifted() const {
        return family == KernelFamily::LayerNorm && bias;
    }

    [[nodiscard]] std::size_t
    affine_inputs() const {
        return static_cast<std::size_t>(weighted()) + static_cast<std::size_t>(shifted());
    }

    [[nodiscard]] std::optional<std::size_t>
    width() const {
        return normalized_width(normalized_shape);
    }
};

struct KernelArtifact {
    Guard guard;
    // Standalone Python source. run(reference, *inputs) calls the reference
    // thunk outside the guarded domain and the generated kernel otherwise.
    std::string source;
};

[[nodiscard]] bool supports_library_epilogue(const KernelProgram& program, std::string_view dtype);
[[nodiscard]] std::string_view library_epilogue_symbol(const KernelProgram& program);

[[nodiscard]] constexpr bool
supports_sfu_approx(Op op) noexcept {
    return op == Op::Sigmoid
           || op == Op::Tanh
           || op == Op::Silu
           || op == Op::Gelu
           || op == Op::GeluTanh;
}

[[nodiscard]] inline bool
has_sfu_approx_ops(const KernelProgram& program) noexcept {
    for (const Instruction& ins : program.program)
        if (supports_sfu_approx(ins.op))
            return true;
    return false;
}

[[nodiscard]] Backend parse_backend(std::string_view name);
[[nodiscard]] Op parse_opcode(std::string_view name);
[[nodiscard]] std::optional<Op> scalar_opcode(std::string_view name, std::size_t arity);
[[nodiscard]] KernelFamily parse_family(std::string_view name);
// Check tensor, predicate, scalar and reserved ports when forming an SSA
// program. These slot types do not depend on a particular GPU or dtype.
void check_program(const KernelProgram& program);
// Target policy on a typed program. Planning does not need to serialize the
// instructions as KernelSpec strings and reparse them for each shape.
// Check the emitter and arithmetic contract before deriving a physical
// launch. Geometry belongs to the target, not to this eligibility check.
[[nodiscard]] Guard kernel_requirements(
    const KernelProgram& program,
    Backend backend,
    std::string_view dtype,
    std::string_view semantics,
    std::span<const std::int64_t> shape = {}
);
[[nodiscard]] Guard plan_kernel(
    const KernelProgram& program,
    Backend backend,
    std::string_view dtype,
    std::string_view semantics,
    std::span<const std::int64_t> shape
);
[[nodiscard]] KernelSpec kernel_spec(
    const KernelProgram& program,
    Backend backend,
    std::string_view dtype,
    std::string_view semantics
);
// A multi-site module can share one runtime and a launcher per program.
[[nodiscard]] std::string kernel_preamble(Backend backend);
[[nodiscard]] std::string
emit_launcher(const KernelProgram& program, Backend backend, const std::string& key);

// Triton specializes on K and rematerializes an optional pointwise left
// operand inside each GEMM tile, before the product's own epilogue. Its
// launcher consumes equal, contiguous [...,K] inputs, [K,N] (or [N,K] when
// transposed) weights and an optional [N] linear bias. Packed inputs share a
// contiguous [...,P*K] tensor for P branches in prefix argument order. The
// calling planner checks both pointwise and GEMM numerical contracts.
[[nodiscard]] std::string emit_tiled_gemm(
    const KernelProgram& product,
    const std::string& key,
    const KernelProgram* prefix = nullptr
);
[[nodiscard]] std::string emit_tiled_gemm(
    const KernelProgram& product,
    const std::string& key,
    const KernelProgram* prefix,
    bool packed
);

[[nodiscard]] bool supports_autograd(const KernelProgram& program) noexcept;
[[nodiscard]] std::string emit_autograd_launcher(
    const KernelProgram& program,
    const std::string& key,
    bool dynamic_epsilon = false
);

// Triton RMSNorm with a live epsilon instead of a baked-in literal. The
// launcher takes one extra float after the program's tensor arguments.
[[nodiscard]] std::string emit_dynamic_norm(const KernelProgram& kernel, const std::string& key);

// A backend consumes a finite launch domain, independent of how the
// application selected or priced each shape.
using LaunchShape = std::vector<std::int64_t>;

enum class Admission { Fixed, OnDemand, Hybrid };

struct LaunchDomain {
    std::vector<LaunchShape> shapes;
    std::vector<LaunchShape> excluded;
    bool masked_tails{};
    std::size_t hot_threshold{1};
    std::size_t capacity{};
    Admission admission{};
    bool autograd{};
};

// Bind a site's own shape table and counters to an existing launcher. A
// collection of compatible sites can share its compiled kernel definition.
[[nodiscard]] KernelArtifact emit_binding(
    const KernelProgram& program,
    Backend backend,
    std::string_view dtype,
    std::string_view semantics,
    const LaunchDomain& domain,
    const std::string& key,
    const std::string& launcher_key
);

// An identical fitted program and portfolio may reuse the emitted
// configuration. The new site still owns its runtime admission state.
[[nodiscard]] std::string emit_dispatch_alias(const std::string& key, const std::string& owner);

[[nodiscard]] KernelArtifact emit_site(
    const KernelProgram& program,
    Backend backend,
    std::string_view dtype,
    std::string_view semantics,
    const LaunchDomain& domain,
    const std::string& key
);

[[nodiscard]] KernelArtifact emit_kernel(
    const KernelProgram& program,
    Backend backend,
    std::string_view dtype,
    std::string_view semantics,
    std::span<const std::int64_t> shape = {}
);
} // namespace proofline::kernels
