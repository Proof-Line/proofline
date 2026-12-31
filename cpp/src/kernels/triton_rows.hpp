#pragma once

#include "proofline/kernels/emission.hpp"

namespace proofline::kernels::emission {

// A known normalized suffix can discard the unused body before emitting
// Python. Symbolic widths select a JIT specialization at the dispatch site.
enum class RowBody { Resident, Stream, Dynamic };

// An aligned affine vector can be wider than a row with an unaligned
// pitch. Matching pointer validity to the output mask lets Triton keep
// the same lane mapping, rather than allocate a BLOCK-sized shared
// layout conversion. A folded all-valid mask still permits vector loads.
[[nodiscard]] inline std::string
triton_row_column(const KernelProgram& kernel, const std::string& address) {
    return kernel.vector_buckets.empty() ? address : "tl.where(mask, " + address + ", 0)";
}

[[nodiscard]] inline std::string
triton_affine_column(const KernelProgram& kernel) {
    return triton_row_column(kernel, "col");
}

[[nodiscard]] inline RowBody
row_body(const KernelProgram& kernel, std::optional<std::size_t> width) {
    if (kernel.family == KernelFamily::Pointwise)
        return RowBody::Resident;
    for (const auto& [limit, block, warps] : kernel.vector_buckets) {
        if (width) {
            if (*width <= static_cast<std::size_t>(limit))
                return *width > static_cast<std::size_t>(block) ? RowBody::Stream
                                                                : RowBody::Resident;
        } else if (limit > block)
            return RowBody::Dynamic;
    }
    return RowBody::Resident;
}

[[nodiscard]] inline std::string
indent_triton(std::string_view code) {
    std::string nested;
    while (!code.empty()) {
        const auto end = code.find('\n');
        if (end != 0)
            nested += "    ";
        nested.append(code.substr(0, end)).push_back('\n');
        if (end == code.npos)
            break;
        code.remove_prefix(end + 1);
    }
    return nested;
}

[[nodiscard]] inline std::string
select_row(RowBody body, const std::string& resident, const std::string& stream) {
    if (body == RowBody::Dynamic)
        return "        if STREAM:\n"
               + indent_triton(stream)
               + "        else:\n"
               + indent_triton(resident);
    return body == RowBody::Stream ? stream : resident;
}

// Each program owns one logical row. The launch block is its resident
// chunk, independent of row length. Replay the same typed prefix, including
// its rounding points, for the statistics and output passes. Only affine
// parameters and the final stores belong to the latter.
[[nodiscard]] inline std::string
triton_stream_row(
    KernelFamily family,
    const std::string& width,
    const std::string& load,
    const std::string& result,
    const std::string& store,
    const std::string& save_stats = {}
) {
    // The last masked chunk may cross 2^31 even though its valid offsets
    // are representable. Count tiles without an overflowing width + BLOCK.
    std::string code = "        pid_row = tl.program_id(0).to(tl.int64)\n"
                       "        lane = tl.arange(0, BLOCK).to(tl.int64)\n";
    const std::string visit = "        for part in range(1 + ("
                              + width
                              + " - 1) // BLOCK):\n"
                                "            base = part * BLOCK\n"
                                "            col = base + lane\n"
                                "            offsets = pid_row * "
                              + width
                              + " + col\n"
                                "            mask = col < "
                              + width
                              + "\n"
                              + indent_triton(load);
    std::string output;
    if (family == KernelFamily::Softmax) {
        // Online normalizer (Milakov & Gimelshein). An initial chunk can
        // consist entirely of -inf, but later chunks can still be finite.
        code += "        peak = tl.full((), -float('inf'), tl.float32)\n"
                "        mass = tl.full((), 0.0, tl.float32)\n"
                + visit
                + "            row = tl.where(mask, "
                + result
                + ", -float('inf'))\n"
                  "            next_peak = tl.maximum(peak, tl.max(row, axis=0))\n"
                  "            pivot = tl.where(next_peak == -float('inf'), 0.0, next_peak)\n"
                  "            mass = mass * tl.exp(peak - pivot) + tl.sum(tl.exp(row - pivot), "
                  "axis=0)\n"
                  "            peak = next_peak\n";
        output = "tl.exp(" + result + " - peak) / mass";
    } else {
        if (family == KernelFamily::LayerNorm) {
            // Merge translated central moments, not E[x²] - E[x]².
            // Keep the first element as the common origin for backward.
            // Assign the remaining extent before tl.minimum: the Triton 3.8
            // interpreter unwraps constexpr(width) - tensor(base) on assignment.
            code += "        anchor = tl.full((), 0.0, tl.float32)\n"
                    "        mean_shifted = tl.full((), 0.0, tl.float32)\n"
                    "        m2 = tl.full((), 0.0, tl.float32)\n"
                    + visit
                    + "            if part == 0:\n"
                      "                anchor = tl.sum(tl.where(col == 0, "
                    + result
                    + ", 0.0), axis=0)\n"
                      "            row = tl.where(mask, "
                    + result
                    + " - anchor, 0.0)\n"
                      "            remaining = "
                    + width
                    + " - base\n"
                      "            count = tl.minimum(BLOCK, remaining).to(tl.float32)\n"
                      "            local_mean = tl.sum(row, axis=0) / count\n"
                      "            centered = tl.where(mask, row - local_mean, 0.0)\n"
                      "            delta = local_mean - mean_shifted\n"
                      "            share = count / (base + count)\n"
                      "            m2 += tl.sum(centered * centered, axis=0) + delta * delta * "
                      "(base * share)\n"
                      "            mean_shifted += delta * share\n";
            output = "(" + result + " - anchor - mean_shifted) * rstd";
        } else {
            // Lane-local accumulation needs one cross-warp reduction for
            // the entire row, independent of the number of chunks.
            code += "        squares = tl.full((BLOCK,), 0.0, tl.float32)\n"
                    + visit
                    + "            row = tl.where(mask, "
                    + result
                    + ", 0.0)\n"
                      "            squares += row * row\n"
                      "        m2 = tl.sum(squares, axis=0)\n";
            output = result + " * rstd";
        }
        code += "        rstd = tl.rsqrt(m2 / " + width + " + epsilon)\n" + save_stats;
    }
    return code + visit + "            normalized = " + output + "\n" + indent_triton(store);
}
} // namespace proofline::kernels::emission
