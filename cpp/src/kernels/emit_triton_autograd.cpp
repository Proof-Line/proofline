#include "emission_internal.hpp"
#include "opcodes.hpp"
#include "scalar_expression.hpp"
#include "triton_rows.hpp"

#include <algorithm>
#include <optional>
#include <stdexcept>
#include <string>
#include <vector>

namespace proofline::kernels {

bool
supports_autograd(const KernelProgram& program) noexcept {
    using enum KernelFamily;
    if (program.family != Pointwise
        && program.family != Softmax
        && program.family != RmsNorm
        && program.family != LayerNorm)
        return false;
    if (program.approx_sfu || program.transpose_b)
        return false;
    if (!program.input_count || (program.family == Pointwise && program.program.empty()))
        return false;
    if (program.affine_inputs() >= program.input_count)
        return false;
    if (program.width() == 0)
        return false;
    return true;
}

namespace emission {
namespace {

constexpr std::string_view legacy_autograd_imports = R"(import torch
try:
    import triton
    import triton.language as tl
except ImportError:
    triton = None

)";

constexpr std::string_view legacy_span_helper = R"PY(
def _span(x: torch.Tensor, value: torch.Tensor) -> int:
    if value.ndim > x.ndim:
        return 0
    span: int = 1
    varying: bool = False
    closed: bool = False
    for inner, extent in zip(reversed(value.shape), reversed(x.shape), strict=False):
        if inner == 1:
            if not varying:
                span *= extent
            elif extent != 1:
                closed = True
        elif closed or inner != extent:
            return 0
        else:
            varying = True
    return span
)PY";

constexpr std::string_view legacy_autograd_precision = R"PY(    import os
    _runtime_knobs = getattr(getattr(triton, "knobs", None), "runtime", None)
    _triton_interpret = tl.constexpr(
        getattr(_runtime_knobs, "interpret", os.getenv("TRITON_INTERPRET") == "1")
    )
    if _triton_interpret:
        from threading import RLock
        _simulation_lock = vars(triton).setdefault("_proofline_simulation_lock", RLock())

        class _SimulatedGrid:
            def __init__(self, kernel):
                self.kernel = kernel

            def __getattr__(self, name):
                return getattr(self.kernel, name)

            def __getitem__(self, grid):
                def invoke(*args, **kwargs):
                    with _simulation_lock:
                        return self.kernel[grid](*args, **kwargs)
                return invoke

        def _bf16_read(value):
            bits = value.to(tl.uint16, bitcast=True).to(tl.uint32)
            return (bits << 16).to(tl.float32, bitcast=True)

        def _bf16_write(value):
            bits = value.to(tl.uint32, bitcast=True)
            high = (bits + 32767 + ((bits >> 16) & 1)) >> 16
            high = tl.where(value != value, 0x7fc0, high)
            return high.to(tl.uint16).to(tl.bfloat16, bitcast=True)

        def _bf16_round(value):
            return _bf16_read(_bf16_write(value))

)PY";

std::string
dedent_four(std::string_view lines) {
    std::string result;
    result.reserve(lines.size());
    while (!lines.empty()) {
        if (lines.starts_with("    "))
            lines.remove_prefix(4);
        const auto end = lines.find('\n');
        if (end == lines.npos) {
            result += lines;
            break;
        }
        result += lines.substr(0, end + 1);
        lines.remove_prefix(end + 1);
    }
    return result;
}

std::string
emit_tanh_into(
    std::string& body,
    std::string_view indent,
    const std::string& target,
    const std::string& argument
) {
    const auto line = [&](std::string_view text) {
        body.append(indent).append(text).push_back('\n');
    };
    line("if _triton_interpret:");
    line("    _targ = " + argument);
    line("    _tsmall = tl.abs(_targ) < 0.25");
    line("    _tz = tl.where(_tsmall, _targ, 0.0)");
    line("    _ts = _tz * _tz");
    line("    _tnear = _tz * (105.0 + 10.0 * _ts) / (105.0 + (45.0 + _ts) * _ts)");
    line("    _te = tl.exp(-2.0 * tl.abs(_targ))");
    line("    _ttail = (1.0 - _te) / (1.0 + _te)");
    line("    " + target + " = tl.where(_tsmall, _tnear, tl.where(_targ < 0.0, -_ttail, _ttail))");
    line("else:");
    line("    " + target + " = " + native_tanh<Backend::Triton>(argument));
    return target;
}

enum class SlotKind { Tensor, Predicate, Scalar, Reserved };

struct AdjointPlan {
    std::vector<SlotKind> kinds;
    std::vector<bool> needs_grad;
    std::vector<std::size_t> diff_inputs;
    std::vector<bool> is_broadcast;
    std::vector<std::size_t> equiv;
    std::vector<bool> identity_input;
    std::vector<bool> identity_broadcast;
    std::vector<std::optional<std::size_t>> group_leader;
    std::vector<std::vector<std::size_t>> group_members;
    std::vector<std::size_t> kernel_outputs;
    std::vector<bool> feeds_kernel_output;
    std::vector<bool> slot_read_by_bwd;
    std::size_t data_inputs{};
    std::size_t out_slot{};
    bool kernel_bwd_needed{};
};

AdjointPlan
analyze_adjoints(const KernelProgram& kernel) {
    AdjointPlan plan;
    const bool is_pointwise = kernel.family == KernelFamily::Pointwise;
    const bool is_norm =
        kernel.family == KernelFamily::RmsNorm || kernel.family == KernelFamily::LayerNorm;
    const bool has_affine = kernel.weighted() || kernel.shifted();

    plan.data_inputs = kernel.input_count - kernel.affine_inputs();
    const std::size_t total = kernel.input_count + kernel.program.size();
    plan.kinds.assign(total, SlotKind::Tensor);
    for (std::size_t i = plan.data_inputs; i < kernel.input_count; ++i)
        plan.kinds[i] = SlotKind::Reserved;
    for (std::size_t i = 0; i < kernel.program.size(); ++i) {
        const Op op = kernel.program[i].op;
        const std::size_t idx = kernel.input_count + i;
        if (op == Op::Constant)
            plan.kinds[idx] = SlotKind::Scalar;
        else if (comparison(op))
            plan.kinds[idx] = SlotKind::Predicate;
        else
            plan.kinds[idx] = SlotKind::Tensor;
    }

    plan.is_broadcast.assign(plan.data_inputs, false);
    for (const std::size_t idx : kernel.broadcast_inputs)
        if (idx < plan.data_inputs)
            plan.is_broadcast[idx] = true;

    plan.out_slot = kernel.program.empty() ? 0 : total - 1;
    plan.needs_grad.assign(total, false);
    plan.needs_grad[plan.out_slot] = true;
    for (std::size_t rev = kernel.program.size(); rev-- > 0;) {
        const std::size_t idx = kernel.input_count + rev;
        if (!plan.needs_grad[idx] || plan.kinds[idx] != SlotKind::Tensor)
            continue;
        const Instruction& ins = kernel.program[rev];
        if (ins.op == Op::Constant || comparison(ins.op))
            continue;
        if (ins.op == Op::Where) {
            if (plan.kinds[ins.inputs.at(1)] == SlotKind::Tensor)
                plan.needs_grad[ins.inputs.at(1)] = true;
            if (plan.kinds[ins.inputs.at(2)] == SlotKind::Tensor)
                plan.needs_grad[ins.inputs.at(2)] = true;
            continue;
        }
        for (const std::size_t inp : ins.inputs)
            if (plan.kinds[inp] == SlotKind::Tensor)
                plan.needs_grad[inp] = true;
    }
    for (std::size_t i = 0; i < plan.data_inputs; ++i)
        if (plan.needs_grad[i])
            plan.diff_inputs.push_back(i);

    // Count differentiable uses so we can safely propagate exact adjoint
    // equivalence through single-use Add / Sub (left operand) chains.
    std::vector<std::size_t> diff_use_count(total, 0);
    for (std::size_t rev = kernel.program.size(); rev-- > 0;) {
        const std::size_t idx = kernel.input_count + rev;
        if (!plan.needs_grad[idx] || plan.kinds[idx] != SlotKind::Tensor)
            continue;
        const Instruction& ins = kernel.program[rev];
        if (ins.op == Op::Constant || comparison(ins.op))
            continue;
        if (ins.op == Op::Where) {
            if (plan.kinds[ins.inputs.at(1)] == SlotKind::Tensor)
                ++diff_use_count[ins.inputs.at(1)];
            if (plan.kinds[ins.inputs.at(2)] == SlotKind::Tensor)
                ++diff_use_count[ins.inputs.at(2)];
            continue;
        }
        for (const std::size_t inp : ins.inputs)
            if (plan.kinds[inp] == SlotKind::Tensor)
                ++diff_use_count[inp];
    }

    plan.equiv.resize(total);
    for (std::size_t s = 0; s < total; ++s)
        plan.equiv[s] = s;
    for (std::size_t rev = kernel.program.size(); rev-- > 0;) {
        const std::size_t idx = kernel.input_count + rev;
        if (!plan.needs_grad[idx] || plan.kinds[idx] != SlotKind::Tensor)
            continue;
        const Instruction& ins = kernel.program[rev];
        if (ins.op == Op::Add) {
            const std::size_t a = ins.inputs.at(0);
            const std::size_t b = ins.inputs.at(1);
            if (plan.kinds[a] == SlotKind::Tensor && diff_use_count[a] == 1)
                plan.equiv[a] = plan.equiv[idx];
            if (plan.kinds[b] == SlotKind::Tensor && diff_use_count[b] == 1)
                plan.equiv[b] = plan.equiv[idx];
        } else if (ins.op == Op::Sub) {
            const std::size_t a = ins.inputs.at(0);
            if (plan.kinds[a] == SlotKind::Tensor && diff_use_count[a] == 1)
                plan.equiv[a] = plan.equiv[idx];
        }
    }

    plan.identity_input.assign(plan.data_inputs, false);
    plan.identity_broadcast.assign(plan.data_inputs, false);
    plan.group_leader.assign(plan.data_inputs, std::nullopt);
    plan.group_members.resize(plan.data_inputs);

    // Classify every differentiable input:
    // 1. Pointwise identity non-broadcast -> zero-copy dy passthrough.
    // 2. Pointwise identity broadcast -> direct host reduction of dy (no kernel store).
    // 3. Remaining non-broadcast -> deduplicated by exact symbolic equiv[i].
    // 4. Remaining broadcast -> dedicated FP32 kernel store + host reduction.
    std::vector<std::optional<std::size_t>> equiv_leader(total, std::nullopt);
    for (const std::size_t i : plan.diff_inputs) {
        if (is_pointwise && plan.equiv[i] == plan.out_slot) {
            if (plan.is_broadcast[i])
                plan.identity_broadcast[i] = true;
            else
                plan.identity_input[i] = true;
            continue;
        }
        if (plan.is_broadcast[i]) {
            plan.group_leader[i] = i;
            plan.group_members[i].push_back(i);
            plan.kernel_outputs.push_back(i);
            continue;
        }
        const std::size_t eq = plan.equiv[i];
        if (!equiv_leader[eq].has_value()) {
            equiv_leader[eq] = i;
            plan.kernel_outputs.push_back(i);
        }
        const std::size_t leader = *equiv_leader[eq];
        plan.group_leader[i] = leader;
        plan.group_members[leader].push_back(i);
    }

    plan.kernel_bwd_needed = !plan.kernel_outputs.empty() || has_affine;

    // Determine which SSA slots feed at least one kernel-computed output.
    plan.feeds_kernel_output.assign(total, false);
    for (const std::size_t leader : plan.kernel_outputs)
        plan.feeds_kernel_output[leader] = true;
    for (std::size_t step = 0; step < kernel.program.size(); ++step) {
        const std::size_t idx = kernel.input_count + step;
        if (!plan.needs_grad[idx] || plan.kinds[idx] != SlotKind::Tensor)
            continue;
        const Instruction& ins = kernel.program[step];
        if (ins.op == Op::Constant || comparison(ins.op))
            continue;
        bool feeds = false;
        if (ins.op == Op::Where) {
            feeds = plan.feeds_kernel_output[ins.inputs.at(1)]
                    || plan.feeds_kernel_output[ins.inputs.at(2)];
        } else {
            for (const std::size_t inp : ins.inputs)
                feeds |= plan.feeds_kernel_output[inp];
        }
        plan.feeds_kernel_output[idx] = feeds;
    }

    // Determine exact forward slots read by the backward kernel so unused
    // inputs (e.g. residual x0 in `x0 + f(...)` or inputs of `softmax(a + b)`)
    // are neither saved in ctx nor loaded in `_bwd_kernel`.
    plan.slot_read_by_bwd.assign(total, false);
    if (plan.kernel_bwd_needed) {
        if (is_norm)
            plan.slot_read_by_bwd[plan.out_slot] = true;
        for (std::size_t rev = kernel.program.size(); rev-- > 0;) {
            const std::size_t idx = kernel.input_count + rev;
            if (!plan.feeds_kernel_output[idx] || plan.kinds[idx] != SlotKind::Tensor)
                continue;
            const Instruction& ins = kernel.program[rev];
            switch (ins.op) {
            case Op::Constant:
            case Op::Gt:
            case Op::Ge:
            case Op::Lt:
            case Op::Le:
            case Op::Eq:
            case Op::Ne:
            case Op::Add:
            case Op::Sub:
            case Op::Neg:
                break;
            case Op::Mul:
                if (plan.feeds_kernel_output[ins.inputs.at(0)])
                    plan.slot_read_by_bwd[ins.inputs.at(1)] = true;
                if (plan.feeds_kernel_output[ins.inputs.at(1)])
                    plan.slot_read_by_bwd[ins.inputs.at(0)] = true;
                break;
            case Op::Div:
                if (plan.feeds_kernel_output[ins.inputs.at(0)])
                    plan.slot_read_by_bwd[ins.inputs.at(1)] = true;
                if (plan.feeds_kernel_output[ins.inputs.at(1)]) {
                    plan.slot_read_by_bwd[ins.inputs.at(0)] = true;
                    plan.slot_read_by_bwd[ins.inputs.at(1)] = true;
                }
                break;
            case Op::Abs:
            case Op::Square:
            case Op::Relu:
            case Op::Relu6:
            case Op::Hardsigmoid:
            case Op::Hardswish:
            case Op::Log:
            case Op::Sin:
            case Op::Cos:
                if (plan.feeds_kernel_output[ins.inputs.at(0)])
                    plan.slot_read_by_bwd[ins.inputs.at(0)] = true;
                break;
            case Op::Sqrt:
            case Op::Rsqrt:
            case Op::Sigmoid:
            case Op::Tanh:
            case Op::Exp:
                if (plan.feeds_kernel_output[ins.inputs.at(0)])
                    plan.slot_read_by_bwd[idx] = true;
                break;
            case Op::Silu:
            case Op::Gelu:
            case Op::GeluTanh:
                if (plan.feeds_kernel_output[ins.inputs.at(0)]) {
                    plan.slot_read_by_bwd[idx] = true;
                    plan.slot_read_by_bwd[ins.inputs.at(0)] = true;
                }
                break;
            case Op::Maximum:
            case Op::Minimum:
                if (plan.feeds_kernel_output[ins.inputs.at(0)]
                    || plan.feeds_kernel_output[ins.inputs.at(1)]) {
                    plan.slot_read_by_bwd[ins.inputs.at(0)] = true;
                    plan.slot_read_by_bwd[ins.inputs.at(1)] = true;
                }
                break;
            case Op::Where:
                if (plan.feeds_kernel_output[ins.inputs.at(1)]
                    || plan.feeds_kernel_output[ins.inputs.at(2)])
                    plan.slot_read_by_bwd[ins.inputs.at(0)] = true;
                break;
            }
        }
        // Propagate forward-value liveness backward to data inputs.
        for (std::size_t rev = kernel.program.size(); rev-- > 0;) {
            const std::size_t idx = kernel.input_count + rev;
            if (!plan.slot_read_by_bwd[idx])
                continue;
            for (const std::size_t inp : kernel.program[rev].inputs)
                plan.slot_read_by_bwd[inp] = true;
        }
    }

    return plan;
}

std::string
emit_forward_ssa(
    const KernelProgram& kernel,
    std::string& body,
    std::string_view indent,
    std::string_view round_ptr,
    bool cache_aux,
    const std::vector<bool>* needed = nullptr
) {
    const auto line = [&](std::string_view text) {
        body.append(indent).append(text).push_back('\n');
    };
    const auto tanh = [&](const std::string& argument) -> std::string {
        return emit_tanh_into(body, indent, "_t", argument);
    };
    std::size_t next = kernel.input_count;
    std::string result = "v0";
    for (const Instruction& ins : kernel.program) {
        const std::size_t idx = next++;
        if (needed && !(*needed)[idx])
            continue;
        const std::string idx_s = std::to_string(idx);
        result = slot(idx);
        if (cache_aux && ins.op == Op::Silu) {
            const std::string x = slot(ins.inputs.at(0));
            line("_sig_" + idx_s + " = tl.sigmoid(" + x + ")");
            line(result + " = (" + x + " * _sig_" + idx_s + ")");
            line(result + " = " + triton_cast(result, TritonCast::Round, round_ptr));
            continue;
        }
        if (cache_aux && ins.op == Op::Gelu) {
            const std::string x = slot(ins.inputs.at(0));
            line("_erf_" + idx_s + " = tl.erf(" + x + " * 0.7071067811865476)");
            line(result + " = (0.5 * " + x + " * (1.0 + _erf_" + idx_s + "))");
            line(result + " = " + triton_cast(result, TritonCast::Round, round_ptr));
            continue;
        }
        if (cache_aux && ins.op == Op::GeluTanh) {
            const std::string x = slot(ins.inputs.at(0));
            line(
                "_gt_in_" + idx_s + " = 0.7978845608028654 * (" + x + " + 0.044715 * (" + x + " * "
                + x + " * " + x + "))"
            );
            const std::string th = "_th_" + idx_s;
            emit_tanh_into(body, indent, th, "_gt_in_" + idx_s);
            line(result + " = (0.5 * " + x + " * (1.0 + " + th + "))");
            line(result + " = " + triton_cast(result, TritonCast::Round, round_ptr));
            continue;
        }
        const std::string code = scalar_expression<Backend::Triton>(ins, tanh);
        if (comparison(ins.op)) {
            line(result + " = " + code);
        } else {
            line(result + " = (" + code + ")");
            line(result + " = " + triton_cast(result, TritonCast::Round, round_ptr));
        }
    }
    return result;
}

void
emit_reverse_vjp(
    const KernelProgram& kernel,
    const AdjointPlan& plan,
    std::string& body,
    std::string_view indent
) {
    const auto line = [&](std::string_view text) {
        body.append(indent).append(text).push_back('\n');
    };
    const std::size_t total = kernel.input_count + kernel.program.size();
    std::vector<bool> initialized(total, false);
    if (plan.feeds_kernel_output[plan.out_slot])
        initialized[plan.out_slot] = true;

    const auto accum = [&](std::size_t dst, const std::string& expr) {
        if (plan.kinds[dst] != SlotKind::Tensor || !plan.feeds_kernel_output[dst])
            return;
        const std::string g_dst = "g" + std::to_string(dst);
        if (!initialized[dst]) {
            line(g_dst + " = " + expr);
            initialized[dst] = true;
        } else {
            line(g_dst + " = " + g_dst + " + (" + expr + ")");
        }
    };

    for (std::size_t rev = kernel.program.size(); rev-- > 0;) {
        const std::size_t idx = kernel.input_count + rev;
        if (!initialized[idx] || plan.kinds[idx] != SlotKind::Tensor)
            continue;
        const Instruction& ins = kernel.program[rev];
        const std::string idx_s = std::to_string(idx);
        const std::string g = "g" + idx_s;
        const std::string out = slot(idx);

        switch (ins.op) {
        case Op::Constant:
        case Op::Gt:
        case Op::Ge:
        case Op::Lt:
        case Op::Le:
        case Op::Eq:
        case Op::Ne:
            break;
        case Op::Add:
            accum(ins.inputs.at(0), g);
            accum(ins.inputs.at(1), g);
            break;
        case Op::Sub:
            accum(ins.inputs.at(0), g);
            accum(ins.inputs.at(1), "-1.0 * " + g);
            break;
        case Op::Mul: {
            const std::size_t a = ins.inputs.at(0);
            const std::size_t b = ins.inputs.at(1);
            accum(a, g + " * " + slot(b));
            accum(b, g + " * " + slot(a));
            break;
        }
        case Op::Div: {
            const std::size_t a = ins.inputs.at(0);
            const std::size_t b = ins.inputs.at(1);
            accum(a, g + " / " + slot(b));
            accum(b, "-1.0 * " + g + " * " + slot(a) + " / (" + slot(b) + " * " + slot(b) + ")");
            break;
        }
        case Op::Neg:
            accum(ins.inputs.at(0), "-1.0 * " + g);
            break;
        case Op::Abs: {
            const std::size_t a = ins.inputs.at(0);
            const std::string sa = slot(a);
            accum(a, g + " * tl.where(" + sa + " > 0.0, 1.0, tl.where(" + sa + " < 0.0, -1.0, 0.0))");
            break;
        }
        case Op::Square: {
            const std::size_t a = ins.inputs.at(0);
            accum(a, g + " * (2.0 * " + slot(a) + ")");
            break;
        }
        case Op::Sqrt:
            accum(ins.inputs.at(0), "0.5 * " + g + " / " + out);
            break;
        case Op::Rsqrt:
            accum(ins.inputs.at(0), "-0.5 * " + g + " * (" + out + " * " + out + " * " + out + ")");
            break;
        case Op::Relu: {
            const std::size_t a = ins.inputs.at(0);
            accum(a, "tl.where(" + slot(a) + " <= 0.0, 0.0, " + g + ")");
            break;
        }
        case Op::Relu6: {
            const std::size_t a = ins.inputs.at(0);
            const std::string sa = slot(a);
            accum(a, "tl.where((" + sa + " <= 0.0) | (" + sa + " >= 6.0), 0.0, " + g + ")");
            break;
        }
        case Op::Hardsigmoid: {
            const std::size_t a = ins.inputs.at(0);
            const std::string sa = slot(a);
            accum(
                a,
                "tl.where((" + sa + " > -3.0) & (" + sa + " < 3.0), " + g
                    + " * 0.16666666666666666, 0.0)"
            );
            break;
        }
        case Op::Hardswish: {
            const std::size_t a = ins.inputs.at(0);
            const std::string sa = slot(a);
            accum(
                a,
                "tl.where(" + sa + " <= -3.0, 0.0, tl.where(" + sa + " >= 3.0, " + g + ", " + g
                    + " * (" + sa + " * 0.3333333333333333 + 0.5)))"
            );
            break;
        }
        case Op::Sigmoid:
            accum(ins.inputs.at(0), g + " * " + out + " * (1.0 - " + out + ")");
            break;
        case Op::Tanh:
            accum(ins.inputs.at(0), g + " * (1.0 - " + out + " * " + out + ")");
            break;
        case Op::Silu: {
            const std::size_t a = ins.inputs.at(0);
            const std::string sig = "_sig_" + idx_s;
            accum(a, g + " * (" + sig + " * (1.0 + " + slot(a) + " * (1.0 - " + sig + ")))");
            break;
        }
        case Op::Gelu: {
            const std::size_t a = ins.inputs.at(0);
            const std::string sa = slot(a);
            const std::string erf = "_erf_" + idx_s;
            accum(
                a,
                g + " * (0.5 * (1.0 + " + erf + ") + " + sa
                    + " * 0.3989422804014327 * tl.exp(-0.5 * " + sa + " * " + sa + "))"
            );
            break;
        }
        case Op::GeluTanh: {
            const std::size_t a = ins.inputs.at(0);
            const std::string sa = slot(a);
            const std::string th = "_th_" + idx_s;
            accum(
                a,
                g + " * (0.5 * (1.0 + " + th + ") + 0.5 * " + sa + " * (1.0 - " + th + " * " + th
                    + ") * 0.7978845608028654 * (1.0 + 0.134145 * " + sa + " * " + sa + "))"
            );
            break;
        }
        case Op::Exp:
            accum(ins.inputs.at(0), g + " * " + out);
            break;
        case Op::Log:
            accum(ins.inputs.at(0), g + " / " + slot(ins.inputs.at(0)));
            break;
        case Op::Sin:
            accum(ins.inputs.at(0), g + " * tl.cos(" + slot(ins.inputs.at(0)) + ")");
            break;
        case Op::Cos:
            accum(ins.inputs.at(0), "-1.0 * " + g + " * tl.sin(" + slot(ins.inputs.at(0)) + ")");
            break;
        case Op::Maximum: {
            const std::size_t a = ins.inputs.at(0);
            const std::size_t b = ins.inputs.at(1);
            const std::string sa = slot(a);
            const std::string sb = slot(b);
            accum(
                a,
                "tl.where(" + sa + " == " + sb + ", 0.5 * " + g + ", tl.where(" + sa + " > " + sb
                    + ", " + g + ", 0.0))"
            );
            accum(
                b,
                "tl.where(" + sa + " == " + sb + ", 0.5 * " + g + ", tl.where(" + sb + " > " + sa
                    + ", " + g + ", 0.0))"
            );
            break;
        }
        case Op::Minimum: {
            const std::size_t a = ins.inputs.at(0);
            const std::size_t b = ins.inputs.at(1);
            const std::string sa = slot(a);
            const std::string sb = slot(b);
            accum(
                a,
                "tl.where(" + sa + " == " + sb + ", 0.5 * " + g + ", tl.where(" + sa + " < " + sb
                    + ", " + g + ", 0.0))"
            );
            accum(
                b,
                "tl.where(" + sa + " == " + sb + ", 0.5 * " + g + ", tl.where(" + sb + " < " + sa
                    + ", " + g + ", 0.0))"
            );
            break;
        }
        case Op::Where: {
            const std::string cond = slot(ins.inputs.at(0));
            accum(ins.inputs.at(1), "tl.where(" + cond + ", " + g + ", 0.0)");
            accum(ins.inputs.at(2), "tl.where(" + cond + ", 0.0, " + g + ")");
            break;
        }
        }
    }
}

std::string
primals(
    const KernelProgram& kernel,
    const AdjointPlan& plan,
    std::string_view ptr,
    std::string_view mask,
    bool cache_aux,
    const std::vector<bool>* live = nullptr
) {
    std::string code;
    for (std::size_t i = 0; i < plan.data_inputs; ++i) {
        if (live && !(*live)[i])
            continue;
        const std::string idx = std::to_string(i);
        const std::string addr =
            plan.is_broadcast[i] ? "((offsets // span_" + idx + ") % n_" + idx + ")" : "offsets";
        code += "        "
                + slot(i)
                + " = tl.load(x"
                + idx
                + " + " + addr + ", mask="
                + std::string(mask)
                + ", other=0.0)\n";
        code += "        " + slot(i) + " = " + triton_cast(slot(i), TritonCast::Load, ptr) + "\n";
    }
    emit_forward_ssa(kernel, code, "        ", ptr, cache_aux, live);
    return code;
}

std::string
vjp_stores(const KernelProgram& kernel, const AdjointPlan& plan, std::string_view mask) {
    std::string code;
    emit_reverse_vjp(kernel, plan, code, "        ");
    for (const std::size_t i : plan.kernel_outputs) {
        const std::string idx = std::to_string(i);
        code += "        if NEED_"
                + idx
                + ":\n"
                  "            tl.store(dx"
                + idx
                + " + offsets, "
                + (plan.is_broadcast[i] ? "g" + idx : triton_cast("g" + idx, TritonCast::Store, "dy_ptr"))
                + ", mask="
                + std::string(mask)
                + ")\n";
    }
    return code;
}

// The row VJP is a projection. Its coefficients need a single dot for
// softmax/RMSNorm and a dot plus a sum for LayerNorm. Accumulate by lane,
// reduce once per row, then replay each prefix for the pointwise adjoint.
// For affine gradients each CTA owns its entire stripe. Persist partials
// between rows of that stripe rather than keeping a width-sized live tile.
std::string
stream_backward(const KernelProgram& kernel, const AdjointPlan& plan, const std::string& width) {
    const bool softmax = kernel.family == KernelFamily::Softmax;
    const bool centered = kernel.family == KernelFamily::LayerNorm;
    const bool affine = kernel.weighted() || kernel.shifted();
    const std::string column = affine ? triton_affine_column(kernel) : "col";
    const auto value = slot(plan.out_slot);
    const auto gradient = "g" + std::to_string(plan.out_slot);
    std::string code;
    if (!softmax)
        code += "        rstd_val = tl.load(rstd_ptr + row_id)\n";
    if (centered)
        code += "        mean_shifted = tl.load(mean_ptr + row_id)\n"
                "        anchor = tl.full((), 0.0, tl.float32)\n"
                "        sum_grad = tl.full((BLOCK,), 0.0, tl.float32)\n";
    code += "        sum_dot = tl.full((BLOCK,), 0.0, tl.float32)\n";
    const auto chunk = [&](bool first) {
        std::string load = "        col = part * BLOCK + lane\n"
                           "        mask = col < "
                           + width
                           + "\n"
                             "        offsets = row_id * "
                           + width
                           + " + "
                           + column
                           + "\n"
                             "        dy = tl.load(dy_ptr + offsets, mask=mask, other=0.0)\n"
                             "        dy = "
                           + triton_cast("dy", TritonCast::Load, "dy_ptr")
                           + "\n";
        if (!softmax || (!first && !kernel.program.empty()))
            load += primals(kernel, plan, "dy_ptr", "mask", !first, &plan.slot_read_by_bwd);
        if (softmax) {
            load += "        y_sm = tl.load(out_ptr + offsets, mask=mask, other=0.0)\n"
                    "        y_sm = "
                    + triton_cast("y_sm", TritonCast::Load, "dy_ptr")
                    + "\n";
            return load;
        }
        if (centered && first)
            load += "        if part == 0:\n"
                    "            anchor = tl.sum(tl.where(col == 0, "
                    + value
                    + ", 0.0), axis=0)\n";
        const std::string translated = centered ? "(" + value + " - anchor - mean_shifted)" : value;
        load += "        xhat = tl.where(mask, " + translated + " * rstd_val, 0.0)\n";
        if (kernel.weighted())
            load += "        w_val = tl.load(w_ptr + "
                    + column
                    + ", mask=mask, other=0.0)\n"
                      "        w_val = "
                    + triton_cast("w_val", TritonCast::Load, "dy_ptr")
                    + "\n"
                      "        dy_w = dy * w_val\n";
        else
            load += "        dy_w = dy\n";
        return load;
    };
    const std::string visit = "        for part in range(1 + (" + width + " - 1) // BLOCK):\n";
    std::string stats = chunk(true);
    stats += softmax ? "        sum_dot += dy * y_sm\n" : "        sum_dot += dy_w * xhat\n";
    if (centered)
        stats += "        sum_grad += dy_w\n";
    const auto partial =
        [&](const std::string& pointer, const std::string& flag, const std::string& contribution) {
            stats += "        if "
                     + flag
                     + ":\n"
                       "            dst = "
                     + pointer
                     + " + pid * "
                     + width
                     + " + "
                     + column
                     + "\n"
                       "            prior = tl.load(dst, mask=mask & (step != 0), other=0.0)\n"
                       "            tl.store(dst, prior + "
                     + contribution
                     + ", mask=mask)\n";
        };
    if (kernel.weighted())
        partial("partial_dw", "NEED_WEIGHT", "dy * xhat");
    if (kernel.shifted())
        partial("partial_db", "NEED_BIAS", "dy");
    code += visit + indent_triton(stats);
    code += "        dot = tl.sum(sum_dot, axis=0)" + (softmax ? "" : " / " + width) + "\n";
    if (centered)
        code += "        avg = tl.sum(sum_grad, axis=0) / " + width + "\n";
    std::string reverse = chunk(false);
    const std::string derivative = softmax    ? "y_sm * (dy - dot)"
                                   : centered ? "rstd_val * (dy_w - avg - xhat * dot)"
                                              : "rstd_val * (dy_w - xhat * dot)";
    reverse += "        " + gradient + " = tl.where(mask, " + derivative + ", 0.0)\n";
    reverse += vjp_stores(kernel, plan, "mask");
    code += visit + indent_triton(reverse);

    const std::string lanes = "        lane = tl.arange(0, BLOCK).to(tl.int64)\n";
    if (!affine)
        return lanes + "        row_id = tl.program_id(0).to(tl.int64)\n" + code;
    return lanes
           + "        pid = tl.program_id(0).to(tl.int64)\n"
             "        stride = tl.num_programs(0).to(tl.int64)\n"
             "        for step in range(n_iters):\n"
             "            row_id = pid + step * stride\n"
             "            if row_id < rows:\n"
           + indent_triton(indent_triton(code));
}

std::string
wrap_autograd_definitions(
    std::string code,
    LaunchMode mode,
    const std::string& key,
    bool has_bwd_kernel
) {
    code += "\n    if _triton_interpret:\n"
            "        _fwd_kernel_" + key + " = _SimulatedGrid(_fwd_kernel_" + key + ")\n";
    if (has_bwd_kernel)
        code += "        _bwd_kernel_" + key + " = _SimulatedGrid(_bwd_kernel_" + key + ")\n";
    if (mode == LaunchMode::Legacy)
        return std::string(legacy_autograd_imports) + "if triton is not None:\n"
               + std::string(legacy_autograd_precision) + code;
    if (mode == LaunchMode::Prepared || mode == LaunchMode::Dispatched) {
        std::string globals = "    global _fwd_kernel_" + key;
        if (has_bwd_kernel)
            globals += ", _bwd_kernel_" + key;
        return "@_triton_definitions.append\ndef _define_" + key + "() -> None:\n" + globals
               + "\n" + code;
    }
    return dedent_four(code);
}

} // namespace

std::string
triton_autograd(
    const KernelProgram& kernel,
    const std::string& key,
    bool dynamic_epsilon,
    LaunchMode mode,
    std::optional<std::size_t> fixed_width,
    std::span<const LaunchBucket> tiles
) {
    if (!supports_autograd(kernel))
        throw std::invalid_argument("Kernel program does not support fused Triton autograd");
    const bool is_pointwise = kernel.family == KernelFamily::Pointwise;
    const bool is_softmax = kernel.family == KernelFamily::Softmax;
    const bool is_rmsnorm = kernel.family == KernelFamily::RmsNorm;
    const bool is_layernorm = kernel.family == KernelFamily::LayerNorm;
    const bool is_norm = is_rmsnorm || is_layernorm;
    const bool has_weight = kernel.weighted();
    const bool has_bias = kernel.shifted();
    const bool has_affine = has_weight || has_bias;
    const bool pure_softmax = is_softmax && kernel.program.empty();
    const bool has_broadcast = !kernel.broadcast_inputs.empty();

    if (dynamic_epsilon && (!is_norm || kernel.epsilon.has_value()))
        throw std::invalid_argument("Dynamic epsilon requires a normalization kernel without literal epsilon");

    const AdjointPlan plan = analyze_adjoints(kernel);
    const std::size_t data_inputs = plan.data_inputs;
    const std::size_t weight_port = data_inputs;
    const std::size_t bias_port = kernel.input_count - 1;

    if (!fixed_width)
        fixed_width = kernel.width();
    const std::string width_expr = fixed_width ? std::to_string(*fixed_width) : "width";

    const RowBody body = row_body(kernel, fixed_width);
    const std::string column = triton_affine_column(kernel);
    const bool dynamic_stream = body == RowBody::Dynamic;
    const std::string stream_arg = dynamic_stream ? ", STREAM=width > block" : "";
    const std::string width_arg =
        dynamic_stream ? "tl.constexpr(width) if _triton_interpret else width" : "width";

    // ---------------- 1. Emit _fwd_kernel_<key> ----------------
    std::string kernels_code = "    @triton.jit\n    def _fwd_kernel_" + key + "(";
    for (std::size_t i = 0; i < kernel.input_count; ++i)
        kernels_code += "x" + std::to_string(i) + ", ";
    kernels_code += "out";
    if (is_rmsnorm)
        kernels_code += ", rstd_ptr";
    else if (is_layernorm)
        kernels_code += ", mean_ptr, rstd_ptr";
    if (is_pointwise)
        kernels_code += ", size";
    else if (!fixed_width)
        kernels_code += ", width";
    for (const std::size_t i : kernel.broadcast_inputs) {
        const std::string idx = std::to_string(i);
        kernels_code += ", span_" + idx + ", n_" + idx;
    }
    if (is_norm)
        kernels_code += ", epsilon, SAVE_STATS: tl.constexpr";
    if (dynamic_stream)
        kernels_code += ", STREAM: tl.constexpr";
    kernels_code += ", BLOCK: tl.constexpr):\n";
    kernels_code +=
        "        simulate_bf16: tl.constexpr = _triton_interpret and out.dtype.element_ty == tl.bfloat16\n";
    std::string resident_fwd, save_stats, store;
    if (is_pointwise) {
        resident_fwd +=
            "        offsets = tl.program_id(0).to(tl.int64) * BLOCK + tl.arange(0, BLOCK)\n"
            "        mask = offsets < size\n";
    } else {
        resident_fwd += "        pid_row = tl.program_id(0).to(tl.int64)\n"
                        "        col = tl.arange(0, BLOCK)\n"
                        "        offsets = pid_row * "
                        + width_expr
                        + " + col\n"
                          "        mask = col < "
                        + width_expr
                        + "\n";
    }
    const auto load = primals(kernel, plan, "out", "mask", false);
    resident_fwd += load;
    std::string fwd_result = slot(plan.out_slot);
    if (is_softmax) {
        resident_fwd += "        row = tl.where(mask, "
                        + fwd_result
                        + ", -float('inf'))\n"
                          "        numerator = tl.exp(row - tl.max(row, axis=0))\n"
                          "        normalized = numerator / tl.sum(numerator, axis=0)\n";
        fwd_result = "normalized";
    } else if (is_norm) {
        std::string value = fwd_result;
        if (is_layernorm) {
            if (kernel.program.empty()) {
                resident_fwd += "        first = tl.load(x0 + pid_row * "
                                + width_expr
                                + ")\n"
                                  "        anchor = "
                                + triton_cast("first", TritonCast::Load)
                                + "\n";
            } else {
                resident_fwd += "        anchor = tl.sum(tl.where(col == 0, "
                                + fwd_result
                                + ", 0.0), axis=0)\n";
            }
            value += " - anchor";
        }
        resident_fwd += "        row = tl.where(mask, " + value + ", 0.0)\n";
        if (is_layernorm) {
            resident_fwd += "        mean_shifted = tl.sum(row, axis=0) / "
                            + width_expr
                            + "\n"
                              "        row = tl.where(mask, row - mean_shifted, 0.0)\n";
        }
        resident_fwd += "        variance = tl.sum(row * row, axis=0) / "
                        + width_expr
                        + "\n"
                          "        rstd = tl.rsqrt(variance + epsilon)\n";
        save_stats = "        if SAVE_STATS:\n";
        if (is_layernorm)
            save_stats += "            tl.store(mean_ptr + pid_row, mean_shifted)\n";
        save_stats += "            tl.store(rstd_ptr + pid_row, rstd)\n";
        resident_fwd += save_stats + "        normalized = row * rstd\n";
        fwd_result = "normalized";
        if (has_weight) {
            store += "        w_val = tl.load(x"
                     + std::to_string(weight_port)
                     + " + "
                     + column
                     + ", mask=mask, other=0.0)\n"
                       "        w_val = "
                     + triton_cast("w_val", TritonCast::Load)
                     + "\n";
            fwd_result += " * w_val";
        }
        if (has_bias) {
            store += "        b_val = tl.load(x"
                     + std::to_string(bias_port)
                     + " + "
                     + column
                     + ", mask=mask, other=0.0)\n"
                       "        b_val = "
                     + triton_cast("b_val", TritonCast::Load)
                     + "\n";
            fwd_result += " + b_val";
        }
    }
    store += "        tl.store(out + offsets, "
             + triton_cast(fwd_result, TritonCast::Store)
             + ", mask=mask)\n\n";

    std::string stream_fwd;
    if (body != RowBody::Resident)
        stream_fwd = triton_stream_row(
            kernel.family,
            width_expr,
            load,
            slot(plan.out_slot),
            store,
            save_stats
        );
    kernels_code += select_row(body, resident_fwd + store, stream_fwd);
    // ---------------- 2. Emit _bwd_kernel_<key> (only when needed) ----------------
    std::vector<std::size_t> bwd_data_inputs;
    for (std::size_t i = 0; i < data_inputs; ++i)
        if (plan.slot_read_by_bwd[i])
            bwd_data_inputs.push_back(i);

    if (plan.kernel_bwd_needed) {
        kernels_code += "\n    @triton.jit\n    def _bwd_kernel_" + key + "(";
        for (const std::size_t i : bwd_data_inputs)
            kernels_code += "x" + std::to_string(i) + ", ";
        if (has_weight)
            kernels_code += "w_ptr, ";
        if (is_softmax)
            kernels_code += "out_ptr, ";
        if (is_layernorm)
            kernels_code += "mean_ptr, ";
        if (is_norm)
            kernels_code += "rstd_ptr, ";
        kernels_code += "dy_ptr";
        for (const std::size_t i : plan.kernel_outputs)
            kernels_code += ", dx" + std::to_string(i);
        if (has_weight)
            kernels_code += ", partial_dw";
        if (has_bias)
            kernels_code += ", partial_db";
        if (is_pointwise) {
            kernels_code += ", size";
        } else {
            if (has_affine)
                kernels_code += ", rows";
            if (!fixed_width)
                kernels_code += ", width";
            if (has_affine)
                kernels_code += ", n_iters";
        }
        for (const std::size_t i : bwd_data_inputs) {
            if (plan.is_broadcast[i]) {
                const std::string idx = std::to_string(i);
                kernels_code += ", span_" + idx + ", n_" + idx;
            }
        }
        for (const std::size_t i : plan.kernel_outputs)
            kernels_code += ", NEED_" + std::to_string(i) + ": tl.constexpr";
        if (has_weight)
            kernels_code += ", NEED_WEIGHT: tl.constexpr";
        if (has_bias)
            kernels_code += ", NEED_BIAS: tl.constexpr";
        if (dynamic_stream)
            kernels_code += ", STREAM: tl.constexpr";
        kernels_code += ", BLOCK: tl.constexpr):\n";
        kernels_code +=
            "        simulate_bf16: tl.constexpr = _triton_interpret and dy_ptr.dtype.element_ty == tl.bfloat16\n";

        std::string resident_bwd;
        std::string bwd_indent = "        ";
        std::string bwd_mask = "mask";

        if (is_pointwise) {
            resident_bwd +=
                "        offsets = tl.program_id(0).to(tl.int64) * BLOCK + tl.arange(0, BLOCK)\n"
                "        mask = offsets < size\n";
        } else if (!has_affine) {
            resident_bwd += "        row_id = tl.program_id(0).to(tl.int64)\n"
                            "        col = tl.arange(0, BLOCK)\n"
                            "        offsets = row_id * "
                            + width_expr
                            + " + col\n"
                              "        mask = col < "
                            + width_expr
                            + "\n";
        } else {
            resident_bwd += "        pid = tl.program_id(0).to(tl.int64)\n"
                            "        stride = tl.num_programs(0).to(tl.int64)\n"
                            "        col = tl.arange(0, BLOCK)\n"
                            "        mask = col < "
                            + width_expr
                            + "\n";
            if (has_weight) {
                resident_bwd += "        w_val = tl.load(w_ptr + "
                                + column
                                + ", mask=mask, other=0.0)\n"
                                  "        w_val = "
                                + triton_cast("w_val", TritonCast::Load, "dy_ptr")
                                + "\n"
                                  "        if NEED_WEIGHT:\n"
                                  "            acc_dw = tl.full((BLOCK,), 0.0, tl.float32)\n";
            }
            if (has_bias) {
                resident_bwd += "        if NEED_BIAS:\n"
                                "            acc_db = tl.full((BLOCK,), 0.0, tl.float32)\n";
            }
            resident_bwd += "        for step in range(n_iters):\n"
                            "            row_id = pid + step * stride\n"
                            "            row_valid = row_id < rows\n"
                            "            safe_row = tl.where(row_valid, row_id, 0)\n"
                            "            row_mask = tl.where(row_valid, mask, False)\n"
                            "            offsets = row_id * "
                            + width_expr
                            + " + "
                            + column
                            + "\n";
            bwd_indent = "            ";
            bwd_mask = "row_mask";
        }

        const auto bline = [&](std::string_view text) {
            resident_bwd.append(bwd_indent).append(text).push_back('\n');
        };
        bline("dy = tl.load(dy_ptr + offsets, mask=" + bwd_mask + ", other=0.0)");
        bline("dy = " + triton_cast("dy", TritonCast::Load, "dy_ptr"));
        if (!pure_softmax) {
            const auto values = primals(kernel, plan, "dy_ptr", bwd_mask, true, &plan.slot_read_by_bwd);
            resident_bwd += has_affine ? indent_triton(values) : values;
        }

        const std::string g_out = "g" + std::to_string(plan.out_slot);
        if (is_pointwise) {
            if (plan.feeds_kernel_output[plan.out_slot])
                bline(g_out + " = dy");
        } else if (is_softmax) {
            bline("y_sm = tl.load(out_ptr + offsets, mask=" + bwd_mask + ", other=0.0)");
            bline("y_sm = " + triton_cast("y_sm", TritonCast::Load, "dy_ptr"));
            bline("dot_sm = tl.sum(tl.where(" + bwd_mask + ", dy * y_sm, 0.0), axis=0)");
            bline(g_out + " = tl.where(" + bwd_mask + ", y_sm * (dy - dot_sm), 0.0)");
        } else if (is_rmsnorm) {
            if (has_affine)
                bline("rstd_val = tl.load(rstd_ptr + safe_row)");
            else
                bline("rstd_val = tl.load(rstd_ptr + row_id)");
            bline("u_row = tl.where(" + bwd_mask + ", " + slot(plan.out_slot) + ", 0.0)");
            bline("xhat = u_row * rstd_val");
            if (has_weight) {
                bline("dy_w = tl.where(" + bwd_mask + ", dy * w_val, 0.0)");
                bline("if NEED_WEIGHT:");
                bline("    acc_dw = acc_dw + tl.where(" + bwd_mask + ", dy * xhat, 0.0)");
            } else {
                bline("dy_w = tl.where(" + bwd_mask + ", dy, 0.0)");
            }
            bline("mean_dot = tl.sum(dy_w * xhat, axis=0) / " + width_expr);
            bline(g_out + " = tl.where(" + bwd_mask + ", rstd_val * (dy_w - xhat * mean_dot), 0.0)");
        } else if (is_layernorm) {
            if (has_affine) {
                bline("mean_shifted = tl.load(mean_ptr + safe_row)");
                bline("rstd_val = tl.load(rstd_ptr + safe_row)");
            } else {
                bline("mean_shifted = tl.load(mean_ptr + row_id)");
                bline("rstd_val = tl.load(rstd_ptr + row_id)");
            }
            if (kernel.program.empty()) {
                if (has_affine)
                    bline("first = tl.load(x0 + safe_row * " + width_expr + ")");
                else
                    bline("first = tl.load(x0 + row_id * " + width_expr + ")");
                bline("anchor = " + triton_cast("first", TritonCast::Load, "dy_ptr"));
            } else {
                bline("anchor = tl.sum(tl.where(" + bwd_mask + " & (col == 0), " + slot(plan.out_slot) + ", 0.0), axis=0)");
            }
            bline("xhat = tl.where(" + bwd_mask + ", ((" + slot(plan.out_slot) + " - anchor) - mean_shifted) * rstd_val, 0.0)");
            if (has_weight) {
                bline("dy_w = tl.where(" + bwd_mask + ", dy * w_val, 0.0)");
                bline("if NEED_WEIGHT:");
                bline("    acc_dw = acc_dw + tl.where(" + bwd_mask + ", dy * xhat, 0.0)");
            } else {
                bline("dy_w = tl.where(" + bwd_mask + ", dy, 0.0)");
            }
            if (has_bias) {
                bline("if NEED_BIAS:");
                bline("    acc_db = acc_db + tl.where(" + bwd_mask + ", dy, 0.0)");
            }
            bline("c1 = tl.sum(dy_w, axis=0) / " + width_expr);
            bline("c2 = tl.sum(dy_w * xhat, axis=0) / " + width_expr);
            bline(g_out + " = tl.where(" + bwd_mask + ", rstd_val * (dy_w - c1 - xhat * c2), 0.0)");
        }

        const auto writes = vjp_stores(kernel, plan, bwd_mask);
        resident_bwd += has_affine ? indent_triton(writes) : writes;

        if (has_weight) {
            resident_bwd += "        if NEED_WEIGHT:\n"
                            "            tl.store(partial_dw + pid * "
                            + width_expr
                            + " + "
                            + column
                            + ", acc_dw, mask=mask)\n";
        }
        if (has_bias) {
            resident_bwd += "        if NEED_BIAS:\n"
                            "            tl.store(partial_db + pid * "
                            + width_expr
                            + " + "
                            + column
                            + ", acc_db, mask=mask)\n";
        }

        std::string stream_bwd;
        if (body != RowBody::Resident)
            stream_bwd = stream_backward(kernel, plan, width_expr);
        kernels_code += select_row(body, resident_bwd, stream_bwd);
    }

    std::string source =
        wrap_autograd_definitions(std::move(kernels_code), mode, key, plan.kernel_bwd_needed);
    if (mode == LaunchMode::Legacy && has_broadcast)
        source += legacy_span_helper;

    // ---------------- 3. Emit _fwd_launch_<key>, _Autograd_<key>, _launch_<key> ----------------
    const std::string eps_expr = !is_norm          ? ""
                                 : dynamic_epsilon ? "eps"
                                 : kernel.epsilon  ? scalar(*kernel.epsilon)
                                 : is_layernorm    ? "1e-5"
                                                   : "torch.finfo(x0.dtype).eps";
    const std::string args_type = launch_arguments(kernel.input_count, dynamic_epsilon);

    std::string x_params;
    for (std::size_t i = 0; i < kernel.input_count; ++i) {
        if (i)
            x_params += ", ";
        x_params += "x" + std::to_string(i);
    }

    // Forward-only launcher for eval / no_grad fast path (no stats allocated).
    source += "\n\ndef _fwd_launch_" + key + "(args: " + args_type + ", block: int, warps: int) -> torch.Tensor:\n";
    source += "    x0: torch.Tensor = args[0]\n"
              "    out: torch.Tensor = torch.empty_like(x0)\n";
    if (is_pointwise) {
        source += "    size: int = x0.numel()\n"
                  "    grid: tuple[int] = (triton.cdiv(size, block),)\n";
    } else {
        if (!fixed_width)
            source += "    width: int = " + row_width_expression(kernel, "x0.shape") + "\n";
        source += "    rows: int = x0.numel() // " + width_expr + "\n"
                  "    grid: tuple[int] = (rows,)\n";
    }
    for (const std::size_t i : kernel.broadcast_inputs) {
        const std::string idx = std::to_string(i);
        source += "    span_" + idx + ": int = _span(x0, args[" + idx + "])\n"
                  "    n_" + idx + ": int = args[" + idx + "].numel()\n";
    }
    if (is_norm) {
        if (dynamic_epsilon)
            source += "    eps: float = float(args[-1])\n";
        else
            source += "    eps: float = " + eps_expr + "\n";
    }
    source += "    _fwd_kernel_" + key + "[grid](";
    source += dynamic_epsilon ? "*args[:-1], out" : "*args, out";
    if (is_rmsnorm)
        source += ", out";
    else if (is_layernorm)
        source += ", out, out";
    if (is_pointwise)
        source += ", size";
    else if (!fixed_width)
        source += ", " + width_arg;
    for (const std::size_t i : kernel.broadcast_inputs) {
        const std::string idx = std::to_string(i);
        source += ", span_" + idx + ", n_" + idx;
    }
    if (is_norm)
        source += ", eps, SAVE_STATS=False";
    source += stream_arg + ", BLOCK=block, " + triton_team(kernel) + ", enable_fp_fusion=False)\n"
              "    return out\n";

    // torch.autograd.Function subclass
    source += "\n\nclass _Autograd_" + key + "(torch.autograd.Function):\n"
              "    @staticmethod\n"
              "    def forward(ctx, " + x_params + ", block: int, warps: int"
              + (dynamic_epsilon ? ", eps: float" : "") + "):\n"
              "        out: torch.Tensor = torch.empty_like(x0)\n";
    if (is_pointwise) {
        source += "        size: int = x0.numel()\n"
                  "        grid: tuple[int] = (triton.cdiv(size, block),)\n";
    } else {
        if (!fixed_width)
            source += "        width: int = " + row_width_expression(kernel, "x0.shape") + "\n";
        source += "        rows: int = x0.numel() // " + width_expr + "\n"
                  "        grid: tuple[int] = (rows,)\n";
    }
    for (const std::size_t i : kernel.broadcast_inputs) {
        const std::string idx = std::to_string(i);
        source += "        span_" + idx + ": int = _span(x0, x" + idx + ")\n"
                  "        n_" + idx + ": int = x" + idx + ".numel()\n";
    }
    if (is_rmsnorm) {
        source += "        rstd: torch.Tensor = torch.empty((rows,), device=x0.device, dtype=torch.float32)\n";
    } else if (is_layernorm) {
        source += "        mean: torch.Tensor = torch.empty((rows,), device=x0.device, dtype=torch.float32)\n"
                  "        rstd: torch.Tensor = torch.empty((rows,), device=x0.device, dtype=torch.float32)\n";
    }
    if (is_norm && !dynamic_epsilon)
        source += "        eps: float = " + eps_expr + "\n";
    source += "        _fwd_kernel_" + key + "[grid](" + x_params + ", out";
    if (is_rmsnorm)
        source += ", rstd";
    else if (is_layernorm)
        source += ", mean, rstd";
    if (is_pointwise)
        source += ", size";
    else if (!fixed_width)
        source += ", " + width_arg;
    for (const std::size_t i : kernel.broadcast_inputs) {
        const std::string idx = std::to_string(i);
        source += ", span_" + idx + ", n_" + idx;
    }
    if (is_norm)
        source += ", eps, SAVE_STATS=True";
    source += stream_arg + ", BLOCK=block, " + triton_team(kernel) + ", enable_fp_fusion=False)\n";

    // Minimal saved tensors (only live inputs/stats actually read in backward)
    std::string saved_list;
    std::size_t saved_count = 0;
    const auto push_saved = [&](const std::string& name) {
        if (!saved_list.empty())
            saved_list += ", ";
        saved_list += name;
        ++saved_count;
    };
    for (const std::size_t i : bwd_data_inputs)
        push_saved("x" + std::to_string(i));
    if (has_weight)
        push_saved("x" + std::to_string(weight_port));
    if (is_softmax)
        push_saved("out");
    if (is_layernorm)
        push_saved("mean");
    if (is_norm)
        push_saved("rstd");
    if (saved_count > 0)
        source += "        ctx.save_for_backward(" + saved_list + ")\n";
    source += "        ctx.out_dtype = x0.dtype\n";
    if (is_norm && dynamic_epsilon)
        source += "        ctx.eps = eps\n";
    if (plan.kernel_bwd_needed) {
        source += "        ctx.block = block\n"
                  "        ctx.warps = warps\n";
    }
    for (const std::size_t i : kernel.broadcast_inputs) {
        const bool need_meta =
            plan.slot_read_by_bwd[i]
            || std::ranges::find(plan.diff_inputs, i) != plan.diff_inputs.end();
        if (!need_meta)
            continue;
        const std::string idx = std::to_string(i);
        source += "        ctx.bcast_" + idx + " = (span_" + idx + ", n_" + idx + ", x" + idx
                  + ".shape, x" + idx + ".dtype)\n";
    }
    if (has_bias) {
        source += "        ctx.bias_shape = x" + std::to_string(bias_port) + ".shape\n"
                  "        ctx.bias_dtype = x" + std::to_string(bias_port) + ".dtype\n";
    }
    source += "        return out\n\n";

    // backward
    const std::size_t total_ret = kernel.input_count + 2 + (dynamic_epsilon ? 1 : 0);
    source += "    @staticmethod\n"
              "    def backward(ctx, grad_out):\n"
              "        needs = ctx.needs_input_grad\n"
              "        if grad_out is None or not any(needs[:" + std::to_string(kernel.input_count) + "]):\n"
              "            return (";
    for (std::size_t i = 0; i < total_ret; ++i) {
        if (i)
            source += ", ";
        source += "None";
    }
    source += ")\n";
    if (saved_count > 0) {
        source += "        saved = ctx.saved_tensors\n";
        std::size_t sidx = 0;
        for (const std::size_t i : bwd_data_inputs)
            source += "        x" + std::to_string(i) + " = saved[" + std::to_string(sidx++)
                      + "].contiguous()\n";
        if (has_weight)
            source += "        w_t = saved[" + std::to_string(sidx++) + "].contiguous()\n";
        if (is_softmax)
            source += "        out_t = saved[" + std::to_string(sidx++) + "].contiguous()\n";
        if (is_layernorm)
            source += "        mean_t = saved[" + std::to_string(sidx++) + "].contiguous()\n";
        if (is_norm)
            source += "        rstd_t = saved[" + std::to_string(sidx++) + "].contiguous()\n";
    }

    const bool has_identity_bcast = std::ranges::any_of(
        plan.identity_broadcast, [](bool v) { return v; }
    );
    if (plan.kernel_bwd_needed || has_identity_bcast) {
        source += "        dy = grad_out.contiguous()\n"
                  "        if dy.dtype != ctx.out_dtype:\n"
                  "            dy = dy.to(ctx.out_dtype)\n";
    } else {
        source += "        dy = grad_out if grad_out.dtype == ctx.out_dtype else grad_out.to(ctx.out_dtype)\n";
    }
    if (plan.kernel_bwd_needed) {
        source += "        block: int = ctx.block\n"
                  "        warps: int = ctx.warps\n";
    }

    // Unpack broadcast metadata once
    bool needs_size = is_pointwise && plan.kernel_bwd_needed;
    for (const std::size_t i : kernel.broadcast_inputs) {
        const bool need_meta =
            plan.slot_read_by_bwd[i]
            || std::ranges::find(plan.diff_inputs, i) != plan.diff_inputs.end();
        if (!need_meta)
            continue;
        const std::string idx = std::to_string(i);
        source += "        span_" + idx + ", n_" + idx + ", shape_" + idx + ", dtype_" + idx
                  + " = ctx.bcast_" + idx + "\n";
        if (std::ranges::find(plan.diff_inputs, i) != plan.diff_inputs.end())
            needs_size = true;
    }
    if (needs_size)
        source += "        size: int = dy.numel()\n";

    // Track per-input demand
    for (const std::size_t i : plan.diff_inputs) {
        const std::string idx = std::to_string(i);
        source += "        need_" + idx + ": bool = bool(needs[" + idx + "])\n";
    }
    if (has_weight)
        source += "        need_weight: bool = bool(needs[" + std::to_string(weight_port) + "])\n";
    if (has_bias)
        source += "        need_bias: bool = bool(needs[" + std::to_string(bias_port) + "])\n";

    // Preserve higher-order autograd graphs (create_graph=True) with zero overhead on 1st-order training.
    if (plan.kernel_bwd_needed) {
        const std::size_t norm_axes =
            kernel.normalized_shape.empty() ? kernel.dynamic_axes : kernel.normalized_shape.size();
        const std::string norm_dims = "tuple(range(-" + std::to_string(norm_axes) + ", 0))";
        source += "        if torch.is_grad_enabled():\n";
        for (std::size_t i = 0; i < data_inputs; ++i) {
            const std::string idx = std::to_string(i);
            const bool diff = std::ranges::find(plan.diff_inputs, i) != plan.diff_inputs.end();
            if (plan.slot_read_by_bwd[i]) {
                source += "            _v" + idx + " = x" + idx + "\n";
            } else if (diff && !plan.identity_input[i] && !plan.identity_broadcast[i]) {
                if (plan.is_broadcast[i]) {
                    source += "            _v" + idx + " = torch.zeros(shape_" + idx
                              + ", device=dy.device, dtype=dtype_" + idx + ", requires_grad=True)\n";
                } else {
                    source += "            _v" + idx
                              + " = torch.zeros(dy.shape, device=dy.device, dtype=dy.dtype, requires_grad=True)\n";
                }
            } else {
                source += "            _v" + idx + " = torch.zeros((), device=dy.device, dtype=dy.dtype)\n";
            }
        }
        for (std::size_t p = 0; p < kernel.program.size(); ++p) {
            source += "            _v" + std::to_string(kernel.input_count + p) + " = "
                      + torch_expression(kernel.program[p], "dy.device", "dy.dtype") + "\n";
        }
        const std::string ho_u = "_v" + std::to_string(plan.out_slot);
        if (is_softmax) {
            source += "            _ho_nd = " + norm_dims + "\n"
                      "            _ho_ysm = out_t.float()\n"
                      "            _ho_dy32 = dy.float()\n"
                      "            _ho_g_in = (_ho_ysm * (_ho_dy32 - (_ho_dy32 * _ho_ysm).sum(dim=_ho_nd, keepdim=True))).to(dy.dtype)\n";
            if (!kernel.program.empty())
                source += "            _ho_y = " + ho_u + "\n";
        } else if (is_rmsnorm) {
            const std::string ho_eps =
                dynamic_epsilon ? "ctx.eps"
                : kernel.epsilon ? scalar(*kernel.epsilon)
                                 : "torch.finfo(dy.dtype).eps";
            source += "            _ho_nd = " + norm_dims + "\n"
                      "            _ho_u32 = " + ho_u + ".float()\n"
                      "            _ho_y = (_ho_u32 * torch.rsqrt(_ho_u32.pow(2).mean(dim=_ho_nd, keepdim=True) + "
                      + ho_eps + ")).to(dy.dtype)\n";
            if (has_weight)
                source += "            _ho_y = _ho_y * w_t\n";
            source += "            _ho_g_in = dy\n";
        } else if (is_layernorm) {
            const std::string ho_eps =
                dynamic_epsilon ? "ctx.eps"
                : kernel.epsilon ? scalar(*kernel.epsilon)
                                 : "1e-5";
            source += "            _ho_nd = " + norm_dims + "\n"
                      "            _ho_u32 = " + ho_u + ".float()\n"
                      "            _ho_m = _ho_u32.mean(dim=_ho_nd, keepdim=True)\n"
                      "            _ho_var = (_ho_u32 - _ho_m).pow(2).mean(dim=_ho_nd, keepdim=True)\n"
                      "            _ho_y = ((_ho_u32 - _ho_m) * torch.rsqrt(_ho_var + "
                      + ho_eps + ")).to(dy.dtype)\n";
            if (has_weight)
                source += "            _ho_y = _ho_y * w_t\n";
            source += "            _ho_g_in = dy\n";
        } else {
            source += "            _ho_y = " + ho_u + "\n"
                      "            _ho_g_in = dy\n";
        }
        if (is_softmax && kernel.program.empty()) {
            source += "            _ho_dx0 = _ho_g_in if need_0 else None\n"
                      "            return (_ho_dx0, None, None)\n";
        } else {
            source += "            _ho_targets = []\n"
                      "            _ho_keys = []\n";
            for (const std::size_t i : plan.diff_inputs) {
                if (plan.identity_input[i] || plan.identity_broadcast[i])
                    continue;
                const std::string idx = std::to_string(i);
                source += "            if need_" + idx + ":\n"
                          "                _ho_targets.append(_v" + idx + ")\n"
                          "                _ho_keys.append(" + idx + ")\n";
            }
            if (has_weight) {
                source += "            if need_weight:\n"
                          "                _ho_targets.append(w_t)\n"
                          "                _ho_keys.append(-1)\n";
            }
            source += "            _ho_map = dict(zip(_ho_keys, torch.autograd.grad(_ho_y, _ho_targets, _ho_g_in, create_graph=True, allow_unused=True))) if _ho_targets else {}\n";
            for (std::size_t i = 0; i < data_inputs; ++i) {
                const std::string idx = std::to_string(i);
                const bool diff = std::ranges::find(plan.diff_inputs, i) != plan.diff_inputs.end();
                if (!diff) {
                    source += "            _ho_dx" + idx + " = None\n";
                } else if (plan.identity_input[i]) {
                    source += "            _ho_dx" + idx + " = dy if need_" + idx + " else None\n";
                } else if (plan.identity_broadcast[i]) {
                    source += "            if need_" + idx + ":\n"
                              "                if span_" + idx + " == 1 and n_" + idx + " == size:\n"
                              "                    _ho_dx" + idx + " = dy.reshape(shape_" + idx + ").to(dtype_" + idx + ")\n"
                              "                else:\n"
                              "                    _ho_dx" + idx + " = dy.reshape(size // (n_" + idx + " * span_" + idx
                              + "), n_" + idx + ", span_" + idx
                              + ").sum(dim=(0, 2), dtype=torch.float32).reshape(shape_" + idx + ").to(dtype_"
                              + idx + ")\n"
                              "            else:\n"
                              "                _ho_dx" + idx + " = None\n";
                } else {
                    source += "            _ho_dx" + idx + " = _ho_map.get(" + idx + ")\n";
                }
            }
            if (has_weight)
                source += "            _ho_dw = _ho_map.get(-1)\n";
            if (has_bias)
                source += "            _ho_db = dy.reshape(-1, *ctx.bias_shape).sum(dim=0, dtype=torch.float32).to(ctx.bias_dtype) if need_bias else None\n";
            source += "            return (";
            for (std::size_t i = 0; i < data_inputs; ++i)
                source += "_ho_dx" + std::to_string(i) + ", ";
            if (has_weight)
                source += "_ho_dw, ";
            if (has_bias)
                source += "_ho_db, ";
            source += dynamic_epsilon ? "None, None, None)\n" : "None, None)\n";
        }
    }

    // Allocate deduplicated buffers for kernel-computed outputs
    for (const std::size_t leader : plan.kernel_outputs) {
        const std::string idx = std::to_string(leader);
        const auto& members = plan.group_members[leader];
        if (members.size() > 1) {
            std::string expr;
            for (std::size_t m = 0; m < members.size(); ++m) {
                if (m)
                    expr += " or ";
                expr += "need_" + std::to_string(members[m]);
            }
            source += "        need_grp_" + idx + ": bool = " + expr + "\n";
        }
        const std::string need_var =
            members.size() > 1 ? "need_grp_" + idx : "need_" + idx;
        if (plan.is_broadcast[leader]) {
            source += "        dx" + idx
                      + "_full = torch.empty((size,), device=dy.device, dtype=torch.float32) if "
                      + need_var + " else None\n";
        } else {
            source += "        dx_buf_" + idx + " = torch.empty_like(dy) if " + need_var
                      + " else None\n";
        }
    }

    // Launch backward kernel only if needed
    if (plan.kernel_bwd_needed) {
        if (is_pointwise) {
            source += "        grid: tuple[int] = (triton.cdiv(size, block),)\n";
        } else {
            if (!fixed_width)
                source += "        width: int = " + row_width_expression(kernel, "dy.shape") + "\n";
            source += "        rows: int = dy.numel() // " + width_expr + "\n";
            if (has_affine) {
                std::string affine_need;
                if (has_weight && has_bias)
                    affine_need = "need_weight or need_bias";
                else if (has_weight)
                    affine_need = "need_weight";
                else
                    affine_need = "need_bias";
                source += "        grid_rows: int = min(rows, 128) if (" + affine_need
                          + ") else rows\n"
                            "        n_iters = (rows + grid_rows - 1) // grid_rows\n"
                            "        if _triton_interpret:\n"
                            "            n_iters = tl.constexpr(n_iters)\n"
                            "        grid: tuple[int] = (grid_rows,)\n";
                if (has_weight) {
                    source += "        partial_dw = torch.empty((grid_rows, " + width_expr
                              + "), device=dy.device, dtype=torch.float32) if need_weight else None\n";
                }
                if (has_bias) {
                    source += "        partial_db = torch.empty((grid_rows, " + width_expr
                              + "), device=dy.device, dtype=torch.float32) if need_bias else None\n";
                }
            } else {
                source += "        grid: tuple[int] = (rows,)\n";
            }
        }

        std::string any_kernel_need;
        const auto push_need = [&](const std::string& cond) {
            if (!any_kernel_need.empty())
                any_kernel_need += " or ";
            any_kernel_need += cond;
        };
        for (const std::size_t leader : plan.kernel_outputs) {
            const std::string idx = std::to_string(leader);
            push_need(plan.group_members[leader].size() > 1 ? "need_grp_" + idx : "need_" + idx);
        }
        if (has_weight)
            push_need("need_weight");
        if (has_bias)
            push_need("need_bias");

        if (!any_kernel_need.empty()) {
            std::string bwd_call = "_bwd_kernel_" + key + "[grid](";
            bool first_arg = true;
            const auto add_arg = [&](const std::string& a) {
                if (!first_arg)
                    bwd_call += ", ";
                first_arg = false;
                bwd_call += a;
            };
            for (const std::size_t i : bwd_data_inputs)
                add_arg("x" + std::to_string(i));
            if (has_weight)
                add_arg("w_t");
            if (is_softmax)
                add_arg("out_t");
            if (is_layernorm)
                add_arg("mean_t");
            if (is_norm)
                add_arg("rstd_t");
            add_arg("dy");
            for (const std::size_t leader : plan.kernel_outputs) {
                const std::string idx = std::to_string(leader);
                const std::string need_var =
                    plan.group_members[leader].size() > 1 ? "need_grp_" + idx : "need_" + idx;
                const std::string buf_var =
                    plan.is_broadcast[leader] ? "dx" + idx + "_full" : "dx_buf_" + idx;
                add_arg(buf_var + " if " + need_var + " else dy");
            }
            if (has_weight)
                add_arg("partial_dw if need_weight else dy");
            if (has_bias)
                add_arg("partial_db if need_bias else dy");
            if (is_pointwise) {
                add_arg("size");
            } else {
                if (has_affine)
                    add_arg("rows");
                if (!fixed_width)
                    add_arg(width_arg);
                if (has_affine)
                    add_arg("n_iters");
            }
            for (const std::size_t i : bwd_data_inputs) {
                if (plan.is_broadcast[i]) {
                    const std::string idx = std::to_string(i);
                    add_arg("span_" + idx);
                    add_arg("n_" + idx);
                }
            }
            for (const std::size_t leader : plan.kernel_outputs) {
                const std::string idx = std::to_string(leader);
                const std::string need_var =
                    plan.group_members[leader].size() > 1 ? "need_grp_" + idx : "need_" + idx;
                add_arg("NEED_" + idx + "=" + need_var);
            }
            if (has_weight)
                add_arg("NEED_WEIGHT=need_weight");
            if (has_bias)
                add_arg("NEED_BIAS=need_bias");
            if (dynamic_stream)
                add_arg("STREAM=width > block");
            add_arg("BLOCK=block");
            add_arg(triton_team(kernel));
            add_arg("enable_fp_fusion=False");
            bwd_call += ")";

            source += "        if " + any_kernel_need + ":\n"
                      "            if dy.is_cuda:\n"
                      "                with torch.cuda.device(dy.device):\n"
                      "                    " + bwd_call + "\n"
                      "            else:\n"
                      "                " + bwd_call + "\n";
        }
    }

    // Assemble final per-input gradients (identity passthrough, host broadcast reduction, shared buffers)
    for (std::size_t i = 0; i < data_inputs; ++i) {
        const std::string idx = std::to_string(i);
        const bool diff = std::ranges::find(plan.diff_inputs, i) != plan.diff_inputs.end();
        if (!diff) {
            source += "        dx" + idx + " = None\n";
        } else if (plan.identity_input[i]) {
            source += "        dx" + idx + " = dy if need_" + idx + " else None\n";
        } else if (plan.identity_broadcast[i]) {
            source += "        if need_" + idx + ":\n"
                      "            if span_" + idx + " == 1 and n_" + idx + " == size:\n"
                      "                dx" + idx + " = dy.reshape(shape_" + idx + ").to(dtype_" + idx + ")\n"
                      "            else:\n"
                      "                dx" + idx + " = dy.reshape(size // (n_" + idx + " * span_" + idx
                      + "), n_" + idx + ", span_" + idx
                      + ").sum(dim=(0, 2), dtype=torch.float32).reshape(shape_" + idx + ").to(dtype_"
                      + idx + ")\n"
                      "        else:\n"
                      "            dx" + idx + " = None\n";
        } else if (plan.is_broadcast[i]) {
            source += "        if need_" + idx + ":\n"
                      "            if span_" + idx + " == 1 and n_" + idx + " == size:\n"
                      "                dx" + idx + " = dx" + idx + "_full.reshape(shape_" + idx
                      + ").to(dtype_" + idx + ")\n"
                      "            else:\n"
                      "                dx" + idx + " = dx" + idx + "_full.view(size // (n_" + idx
                      + " * span_" + idx + "), n_" + idx + ", span_" + idx
                      + ").sum(dim=(0, 2)).reshape(shape_" + idx + ").to(dtype_" + idx + ")\n"
                      "        else:\n"
                      "            dx" + idx + " = None\n";
        } else {
            const std::size_t leader = *plan.group_leader[i];
            const std::string lidx = std::to_string(leader);
            source += "        dx" + idx + " = dx_buf_" + lidx + " if need_" + idx + " else None\n";
        }
    }

    if (has_weight)
        source += "        dw = partial_dw.sum(dim=0).reshape(w_t.shape).to(w_t.dtype) if need_weight else None\n";
    if (has_bias)
        source += "        db = partial_db.sum(dim=0).reshape(ctx.bias_shape).to(ctx.bias_dtype) if need_bias else None\n";

    source += "        return (";
    for (std::size_t i = 0; i < data_inputs; ++i)
        source += "dx" + std::to_string(i) + ", ";
    if (has_weight)
        source += "dw, ";
    if (has_bias)
        source += "db, ";
    source += dynamic_epsilon ? "None, None, None)\n" : "None, None)\n";

    // Runtime entry _run_<key> and ABI launcher _launch_<key>
    const std::string tensor_slice = dynamic_epsilon ? "args[:-1]" : "args";
    source += "\n\ndef _run_" + key + "(args: " + args_type + ", block: int, warps: int) -> torch.Tensor:\n"
              "    if torch.is_grad_enabled() and any(t.requires_grad for t in " + tensor_slice + "):\n"
              "        return _Autograd_" + key + ".apply(*" + tensor_slice + ", block, warps"
              + (dynamic_epsilon ? ", float(args[-1])" : "") + ")\n"
              "    return _fwd_launch_" + key + "(args, block, warps)\n";

    if (mode == LaunchMode::Prepared) {
        source += "\n\ndef _launch_" + key + "(args: " + args_type
                  + ", block: int, warps: int) -> tuple[torch.Tensor, Callable[[" + args_type
                  + "], torch.Tensor]]:\n"
                    "    out: torch.Tensor = _run_" + key + "(args, block, warps)\n"
                    "    return out, lambda values: _run_" + key + "(values, block, warps)\n";
    } else {
        source += "\n\ndef _launch_" + key + "(args: " + args_type;
        if (tiles.empty())
            source += ", block: int, warps: int";
        source += ") -> torch.Tensor:\n";
        if (!tiles.empty()) {
            const std::string extent = is_pointwise ? "args[0].numel()"
                                       : fixed_width
                                           ? width_expr
                                           : row_width_expression(kernel, "args[0].shape");
            source += "    size: int = "
                      + extent
                      + "\n    block, warps = "
                      + launch_tile(tiles, "size")
                      + "\n";
        }
        source += "    return _run_" + key + "(args, block, warps)\n";
    }
    return source;
}

} // namespace emission
} // namespace proofline::kernels
