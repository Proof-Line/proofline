#pragma once

#include <proofline/kernels/emission.hpp>

namespace proofline::kernels::emission {
enum class TritonForm { Standard, TiledGemm, PackedGemm, DynamicNorm };
enum class LaunchMode { Legacy, Dispatched, Direct, Prepared };

// K is the logical reduction width of one panel, not the packed row pitch.
struct FixedProduct {
    std::optional<std::size_t> k, n;
    // Folding a strided operand can introduce extra transposed panel
    // stores. Only pad them while they still fit the admitted launch.
    unsigned padded_panels{2};
};

// Logical output axes, with each input's element strides aligned to them.
// GEMM uses each operand's own axes, before any transpose in the product.
// The live pointer includes the storage offset. A zero stride broadcasts
// that axis; an empty shape retains the port's ordinary indexing rule.
struct InputMap {
    std::vector<std::int64_t> shape, strides;

    // A broadcast with separated runs of live axes needs the varying
    // strides, not a single flattened (span, period) pair.
    struct Axis {
        std::size_t extent; // zero denotes a live output dimension
        bool repeated;
    };

    std::vector<Axis> broadcast{};

    // One dense [..., P*K] projection supplies P logical [..., K]
    // inputs to a pointwise program. Width remains a runtime shape fact.
    std::size_t packed_panels{1};
};

[[nodiscard]] inline std::string
row_width_expression(const KernelProgram& kernel, const std::string& shape) {
    if (kernel.dynamic_axes == 1)
        return shape + "[-1]";
    if (kernel.dynamic_axes == 2)
        return "(" + shape + "[-2] * " + shape + "[-1])";
    return "torch.Size(" + shape + "[-" + std::to_string(kernel.dynamic_axes) + ":]).numel()";
}

struct Addressing {
    std::span<const InputMap> ports;
    InputMap output;
    std::string shape;
    std::string strides;
    std::size_t elements{};
    std::size_t width{};
    std::vector<std::pair<std::string, std::string>> broadcast_parameters;

    explicit Addressing(std::span<const InputMap> inputs, const InputMap& result = {});

    [[nodiscard]] std::size_t
    panels() const {
        return ports.empty() ? 1 : ports.front().packed_panels;
    }

    [[nodiscard]] bool
    mapped(std::size_t port) const {
        return port < ports.size()
               && (!ports[port].shape.empty() || !ports[port].broadcast.empty());
    }

    // A folded index map can bind a dynamic suffix. The activation and
    // every broadcast map share the same logical output dimensions.
    [[nodiscard]] std::optional<std::size_t>
    row_width(const KernelProgram& kernel, std::optional<std::size_t> specialized) const {
        if (const std::optional<std::size_t> suffix = kernel.width())
            return suffix;
        if (specialized || !width)
            return specialized;
        if (kernel.dynamic_axes > 1) {
            if (!output.shape.empty())
                return normalized_width(output.shape, kernel.dynamic_axes);
            for (const auto& map : ports)
                if (!map.shape.empty())
                    return normalized_width(map.shape, kernel.dynamic_axes);
        }
        return width;
    }

    [[nodiscard]] std::string
    offset(std::size_t port, Backend backend, std::string_view linear) const;
    [[nodiscard]] std::string store_offset(Backend backend, std::string_view linear) const;
    [[nodiscard]] std::string
    matrix(std::size_t port, Backend backend, std::string_view row, std::string_view column) const;
};

[[nodiscard]] std::string scalar(double value);
[[nodiscard]] bool comparison(Op op);

// Team geometry can vary at one dynamic site. The same warp count used
// for the actual launch must select its compiler-visible register grant.
[[nodiscard]] inline std::string
register_option(const KernelProgram& kernel, Backend backend) {
    const auto value = [backend](int cap) -> std::string {
        if (backend == Backend::Triton)
            return cap ? std::to_string(cap) : "None";
        return cap ? "'__maxnreg__(" + std::to_string(cap) + ") '" : "''";
    };
    if (kernel.register_limits_by_warps.empty())
        return value(kernel.register_limit);
    std::string table = "{";
    for (const auto& [warps, cap] : kernel.register_limits_by_warps) {
        if (table.size() > 1)
            table += ", ";
        table += std::to_string(warps) + ": " + value(cap);
    }
    return table + "}.get(warps, " + value(kernel.register_limit) + ")";
}

[[nodiscard]] inline std::string
triton_team(const KernelProgram& kernel) {
    std::string option = "num_warps=warps";
    if (kernel.register_limit || !kernel.register_limits_by_warps.empty())
        option += ", maxnreg=" + register_option(kernel, Backend::Triton);
    return option;
}

[[nodiscard]] inline std::string
cuda_entry(const KernelProgram& kernel) {
    std::string signature = "\nextern \"C\" __global__ void ";
    if (!kernel.register_limits_by_warps.empty())
        signature += "REGISTER_LIMIT";
    else if (kernel.register_limit)
        signature += "__maxnreg__(" + std::to_string(kernel.register_limit) + ") ";
    return signature + "region(";
}

[[nodiscard]] inline std::string
bind_cuda_registers(const KernelProgram& kernel) {
    if (kernel.register_limits_by_warps.empty())
        return {};
    return "    source = source.replace('REGISTER_LIMIT', "
           + register_option(kernel, Backend::Cuda)
           + ")\n";
}

// A row launch can carry one live scalar after its tensor slots. Keep
// the cold launcher and the cached callable on the same portable ABI.
[[nodiscard]] inline std::string
launch_arguments(std::size_t tensors, bool scalar) {
    if (!scalar)
        return "tuple[torch.Tensor, ...]";
    std::string result = "tuple[";
    for (std::size_t i = 0; i < tensors; ++i)
        result += "torch.Tensor, ";
    return result + "float]";
}

[[nodiscard]] std::string triton(
    const KernelProgram& kernel,
    const std::string& key,
    TritonForm form = TritonForm::Standard,
    const KernelProgram* prefix = nullptr,
    LaunchMode mode = LaunchMode::Legacy
);
[[nodiscard]] std::string triton_autograd(
    const KernelProgram& kernel,
    const std::string& key,
    bool dynamic_epsilon = false,
    LaunchMode mode = LaunchMode::Legacy,
    std::optional<std::size_t> fixed_width = {},
    std::span<const LaunchBucket> tiles = {}
);
[[nodiscard]] std::string cuda(const KernelProgram& kernel, const std::string& key);
[[nodiscard]] std::string cuda_prelude(bool reductions = true);
// Direct graph sites return the result. A specializing region uses the
// first result and retains the bound executable for subsequent inputs.
// A fixed output map describes a compact permutation of the logical domain.
// For dynamic Triton pointwise output order, preserve_output adds a final
// layout entry for the store and an out_strides tuple for host allocation.
[[nodiscard]] std::string triton_graph_imports(bool direct = false);
// The interpreter stores BF16 in uint16 arrays and truncates ordinary
// casts. Keep conversion points explicit, including in multi-output code.
enum class TritonCast { Load, Round, Store };
[[nodiscard]] std::string
triton_cast(const std::string& value, TritonCast cast, std::string_view output = "out");
[[nodiscard]] std::string
launch_tile(std::span<const LaunchBucket> tiles, const std::string& extent);
[[nodiscard]] std::string
triton_definition(
    std::string code,
    LaunchMode mode,
    const std::string& key,
    const std::string& forward,
    const std::string& backward = {}
);
[[nodiscard]] std::string triton_graph_runtime();
// A direct site has one implementation. Its grid still depends on the
// live shape, and Triton specializes pointer types and alignment.
[[nodiscard]] std::string
triton_direct_lookup(const std::string& key, std::size_t inputs, const std::string& geometry);
[[nodiscard]] std::string triton_offset(const std::string& index, const std::string& indent);
[[nodiscard]] std::string triton_graph_launcher(
    const KernelProgram& kernel,
    const std::string& key,
    TritonForm form = TritonForm::Standard,
    const KernelProgram* prefix = nullptr,
    bool direct = false,
    bool strided = true,
    std::optional<std::size_t> fixed_width = {},
    std::span<const InputMap> addressing = {},
    const InputMap& output = {},
    bool preserve_output = false,
    FixedProduct product = {},
    std::span<const LaunchBucket> tiles = {}
);
[[nodiscard]] std::string cuda_graph_preamble(bool reductions = false);
[[nodiscard]] std::string cuda_graph_reduction();
[[nodiscard]] std::string cuda_graph_runtime();
[[nodiscard]] std::string cuda_graph_launcher(
    const KernelProgram& kernel,
    const std::string& key,
    bool direct = false,
    std::optional<std::size_t> fixed_width = {},
    std::span<const InputMap> addressing = {},
    const InputMap& output = {},
    FixedProduct product = {},
    bool dynamic_epsilon = false,
    std::span<const LaunchBucket> tiles = {}
);
} // namespace proofline::kernels::emission
