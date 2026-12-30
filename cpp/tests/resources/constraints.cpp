#include <proofline/resources/catalog.hpp>
#include <proofline/resources/constraints.hpp>
#include <proofline/resources/residual.hpp>

#include <cassert>

int
main() {
    using namespace proofline::resources;
    for (const std::string_view key : builtin_targets()) {
        const ConstraintIR target = builtin_constraints(key);
        const ResourceProfile& profile = builtin_target(key);
        const ConstraintIR snapshot(
            ResourceProfile::from_rates(profile.device(), profile.rates()),
            builtin_architecture(profile),
            builtin_formats().aliases
        );
        assert(snapshot == target);
        assert(snapshot.profile().revision() == profile.revision());
        assert(snapshot.revision() == target.revision());
        assert(snapshot.limits() == snapshot.architecture().limits(profile));
        const auto idle = residual(target, {1., 1., 1., 1., 1., 1., 0., 0x1p27, 1e9, false});
        assert(idle == target && idle.revision() == target.revision());
    }

    const ResourceProfile& dv2 = builtin_target("rtx5090dv2");
    const ResourceProfile& measured_dv2 = builtin_target("rtx5090dv2_measured");
    assert(dv2.peak_flops("fp16") == dv2.peak_flops("bf16"));
    assert(measured_dv2.peak_flops("bf16") == 226.30e12);
    assert(measured_dv2.peak_flops("fp16") == 213.77e12);
    assert(measured_dv2.peak_flops("mxfp8") == 554.51e12);
    assert(measured_dv2.peak_flops("fp8") == dv2.peak_flops("fp8"));

    const ConstraintIR hopper = builtin_constraints("h100");
    const ConstraintIR pin = hopper;
    assert(&pin.profile() == &hopper.profile());
    assert(pin.canonical_format("  torch.Half ") == "fp16");
    assert(pin.instruction("bfloat16").atom == pin.instruction("bf16").atom);
    // Both storage formats price as fp8. Hardware selects their own instruction.
    assert(pin.canonical_format("float8_e4m3fn") == "fp8");
    assert(pin.instruction("float8_e4m3fn").atom != pin.instruction("fp8").atom);
    assert(pin.instruction("w4a16").eligibility == Eligibility::Dequantize);
    assert(pin.profile().storage_bytes("w4a16") == .5);
    const FormatLayout& w4a16 = pin.layouts().at(pin.canonical_format("awq"));
    assert(w4a16.packed && w4a16.trace_dtype == "fp16" && w4a16.activation_bytes == 2.);
    ConstraintIR::Layouts custom = pin.layouts();
    custom.at("w4a16").trace_dtype = "bf16";
    const ConstraintIR widened(pin.profile(), pin.architecture(), pin.aliases(), std::move(custom));
    assert(widened.profile().revision() == pin.profile().revision());
    assert(widened != pin && widened.revision() != pin.revision());

    Device clone = hopper.profile().device();
    Device tiny = clone;
    tiny.vram_bytes = 0x1p26;
    tiny.available_bytes = 0.;
    const ConstraintIR small(ResourceProfile(tiny, builtin_formats()));
    const auto full = residual(small, {1., 1., 1., 1., 1., 1., 0x1p26, 0x1p27, 0., false});
    assert(full.profile().device().vram_bytes == tiny.vram_bytes);
    assert(full.profile().device().available_bytes == 0.);
    clone.name = "renamed";
    clone.source = "another frontend";
    assert(ConstraintIR(ResourceProfile(clone, builtin_formats())) == hopper);
    clone.q_half_bytes += 1.;
    const ConstraintIR shifted(ResourceProfile(clone, builtin_formats()));
    assert(shifted.profile().revision() == hopper.profile().revision());
    assert(shifted != hopper && shifted.revision() != hopper.revision());

    // Charge hardware-reserved bytes and per-block rounding. The same
    // allocation occupies 17 KiB of a restricted SM and leaves no spare byte.
    BuiltinArchitecture narrow = hopper.architecture();
    narrow.carveout.smem_per_cta = narrow.carveout.smem_per_sm = 17 * 1024;
    const ConstraintIR constrained(hopper.profile(), narrow, hopper.aliases());
    assert(constrained != hopper);
    assert(constrained.profile().revision() == hopper.profile().revision());
    assert(constrained.capacity().shared_bytes == 16 * 1024);
    assert(constrained.capacity(3).shared_bytes == 4736);
    assert(constrained.register_capacity(4, 3) == 168);
    const auto fit = constrained.evaluate_launch({32, 128, 16 * 1024});
    assert(!fit.infeasible && fit.resident_ctas == 1 && fit.allocated_smem == 17 * 1024);
    const auto miss = constrained.evaluate_launch({32, 128, 16 * 1024 + 1});
    assert(miss.infeasible && !miss.smem_exceeded && miss.allocated_smem > 17 * 1024);
    assert(!hopper.evaluate_launch({32, 128, 16 * 1024 + 1}).infeasible);
    narrow.isa.atoms.at("fp16").family = "alternate";
    const ConstraintIR changed(hopper.profile(), narrow, hopper.aliases());
    assert(changed != constrained && changed.revision() != constrained.revision());
    assert(changed.instruction("fp16").atom.family == "alternate");
    assert(constrained.instruction("fp16").atom.family != "alternate");
    const auto busy = residual(changed, {.5, .25, .75, .5, .875, 1., 0x1p30, 0., 0., false});
    assert(busy.revision() != changed.revision());
    assert(busy.profile().vram_bytes() + 0x1p30 == changed.profile().vram_bytes());
    assert(busy.profile().peak_flops("bf16") == changed.profile().peak_flops("bf16") * .5);
    assert(busy.profile().peak_flops("fp32") == changed.profile().peak_flops("fp32") * .25);
    assert(busy.profile().peak_flops("float32") == changed.profile().peak_flops("fp32") * .25);
    assert(busy.profile().storage_bytes("w4a16") == changed.profile().storage_bytes("w4a16"));
    assert(busy.instruction("fp16").atom.family == "alternate");
    assert(busy.layouts() == changed.layouts() && busy.aliases() == changed.aliases());
}
