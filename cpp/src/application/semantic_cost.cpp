#include "proofline/application/semantic_cost.hpp"
#include "proofline/formula.hpp"

#include <algorithm>
#include <array>
#include <cmath>
#include <stdexcept>
#include <unordered_set>

namespace proofline::application::semantic_cost {
namespace {
using expression::Formula;
using expression::input;
using namespace performance;
namespace d = planning::deployment;

Workload
checked(Workload workload) {
    if (!workload.batch || !workload.prompt || !workload.context.value_or(workload.prompt))
        throw std::invalid_argument("semantic cost requires positive batch, prompt and context");
    return workload;
}

std::string
stage(std::size_t id) {
    return "ir_" + std::to_string(id);
}

Formula
traffic(const TensorDemand& work) {
    return work.traffic_bytes(input("ir_weight_bytes"), input("activation_bytes"));
}

Formula
peak(const TensorDemand& work) {
    const Formula width = input("activation_bytes");
    if (work.live_sets.empty())
        return work.peak_activations * width;
    // The largest live set can differ across formats. Link all candidates
    // once and let each machine row select its own peak.
    std::vector<Formula> sizes;
    sizes.reserve(work.live_sets.size());
    for (const auto& [elements, bytes] : work.live_sets)
        sizes.push_back(elements * width + bytes);
    return Formula::call("max", std::move(sizes));
}

void
phase(Fields& fields, const std::string& label, const inference::Demand& demand) {
    fields.emplace(label + "_tensor", demand.tensor_flops);
    fields.emplace(label + "_scalar", demand.scalar_flops);
    fields.emplace(label + "_traffic", demand.traffic_bytes);
    fields.emplace(label + "_launches", demand.stages);
}
} // namespace

Fields
machine_fields(const serving::Target& target, std::string_view format) {
    if (!target.devices || !(target.hourly_usd >= 0. && std::isfinite(target.hourly_usd)))
        throw std::invalid_argument("expected positive device count and nonnegative hourly_usd");
    const auto& ir = target.constraints;
    const auto& profile = ir.profile();
    const auto& device = profile.device();
    const std::string key = ir.canonical_format(format);
    const auto layout = ir.layouts().find(key);
    if (layout == ir.layouts().end())
        throw std::invalid_argument("Constraint IR lacks a layout for " + key);
    // Per-device supplies. Scaling across the fleet belongs to the query.
    return {
        {"devices", double(target.devices)},
        {"hourly_usd", target.hourly_usd},
        {"peak_flops", profile.peak_flops(key)},
        {"bandwidth", profile.bandwidth()},
        {"tau_graph", profile.graph_seconds()},
        {"tau_eager", profile.eager_seconds()},
        {"element_bytes", profile.storage_bytes(key)},
        {"activation_bytes", layout->second.activation_bytes},
        {"vram_bytes", profile.vram_bytes()},
        {"usable_vram_bytes", profile.usable_vram_bytes()},
        {"sram_bytes", profile.cache_capacity()},
        {"sm_sram_bytes", device.sm_sram_bytes},
        {"sm_count", device.sms},
        {"host_bandwidth", device.host_bandwidth},
        {"interconnect_bandwidth", device.interconnect_bandwidth}
    };
}

Projection::Projection(const semantic_graph::Program& graph, Workload workload)
    : workload_(checked(workload)) {
    if (workload.generated)
        throw std::invalid_argument(
            "gen_len needs a decoder; use context_len for a tensor invocation"
        );
    if (!graph.error().empty())
        throw std::invalid_argument("Incomplete semantic graph: " + graph.error());
    fragment_.name = graph.name();
    const TensorInvocation invocation = graph.evaluate(
        {{"B", double(workload.batch)},
         {"T", double(workload.prompt)},
         {"S", double(workload.context.value_or(workload.prompt))}}
    );
    for (const TensorSite& site : invocation.sites) {
        StudyStage operation;
        operation.name = stage(site.id);
        for (const auto parent : site.parents)
            operation.after.push_back(stage(parent));
        operation.demand = {
            {"compute", Formula(site.work.tensor_flops).compile()},
            {"scalar", Formula(site.work.scalar_flops).compile()},
            {"memory", traffic(site.work).compile()},
            {"dispatch", Formula(site.visits).compile()}
        };
        origins_.emplace(operation.name, site.name());
        fragment_.stages.push_back(std::move(operation));
    }
    const auto& work = invocation.work;
    const Formula state =
        work.parameters * input("ir_weight_bytes") + work.buffer_bytes(input("activation_bytes"));
    fragment_.metrics = {
        {"ir_flops", Formula(work.tensor_flops + work.scalar_flops).compile()},
        {"ir_traffic_bytes", traffic(work).compile()},
        {"ir_resident_bytes", state.compile()},
        {"ir_peak_bytes", (input("ir_resident_bytes") + peak(work)).compile()}
    };
    finish();
}

Projection::Projection(const serving::Model& model, Workload workload)
    : workload_(checked(workload)) {
    if (!model.decoder())
        throw std::invalid_argument("Use the semantic graph projection for tensor invocations");
    if (workload.context && *workload.context < workload.prompt)
        throw std::invalid_argument("decoder context_len includes all new prompt tokens");
    decoder_ = *model.decoder();
    fragment_.name = model.name();
    for (const std::string name : {"ir_prefill", "ir_decode"}) {
        const bool decode = name == "ir_decode";
        if (decode && !workload.generated)
            break;
        // A whole decode phase may change limiting resource as KV grows.
        // Keep the integrated time as a floor; max(sum) can understate sum(max).
        const Formula floor = decode ? input("ir_decode_seconds")
                                     : (input("ir_prefill_tensor") + input("ir_unpack_flops"))
                                           / input("ir_tensor_rate");
        fragment_.stages.push_back(
            {name,
             decode ? StudyNames{"ir_prefill"} : StudyNames{},
             {{"compute", input(name + "_tensor").compile()},
              {"scalar", input(name + "_scalar").compile()},
              {"memory", input(name + "_traffic").compile()},
              {"dispatch", input(name + "_launches").compile()}},
             floor.compile()}
        );
        origins_.emplace(name, name.substr(3));
    }
    fragment_.metrics = {
        {"ir_flops",
         (input("ir_prefill_tensor")
          + input("ir_prefill_scalar")
          + input("ir_decode_tensor")
          + input("ir_decode_scalar"))
             .compile()},
        {"ir_traffic_bytes", (input("ir_prefill_traffic") + input("ir_decode_traffic")).compile()},
        {"ir_resident_bytes", input("ir_weights").compile()},
        {"ir_peak_bytes", (input("ir_weights") + input("ir_cache")).compile()},
        {"ir_cache_bytes", input("ir_cache").compile()},
        {"ir_unpack_equivalent_flops", input("ir_unpack_flops").compile()}
    };
    finish();
}

void
Projection::finish() {
    // On equal completion times the interpreter reports the first parent.
    // Preserve semantic order (ir_2 precedes ir_10) when joining branches.
    std::unordered_set<std::string_view> parents;
    for (const StudyStage& operation : fragment_.stages)
        parents.insert(operation.after.begin(), operation.after.end());
    StudyNames leaves;
    for (const StudyStage& operation : fragment_.stages)
        if (!parents.contains(operation.name))
            leaves.push_back(operation.name);
    fragment_.stages.push_back({"ir_done", std::move(leaves), {}, Formula(0.).compile()});
    fragment_.resources = {
        {"compute", input("ir_tensor_rate").compile()},
        {"scalar", input("ir_scalar_rate").compile()},
        {"memory", input("bandwidth").compile()},
        {"dispatch", input("tau_graph").compile(), program::Unit::SecondsPerUnit}
    };
    fragment_.constraints = {
        {"ir_capacity", (input("ir_peak_bytes") <= input("usable_vram_bytes")).compile()}
    };
    fragment_.objectives = {{"latency_s", Goal::Minimize}};
}

Fields
Projection::fields(
    const serving::Target& target,
    d::Encoding encoding,
    inference::Coefficients costs,
    inference::Routing routing
) const {
    Fields result = machine_fields(target, encoding.format);
    const d::Offer offer = d::target_offer(
        target.constraints,
        std::move(encoding),
        target.devices,
        target.hourly_usd,
        0.,
        decoder_ ? &*decoder_ : nullptr
    );
    const Count prompt = workload_.context.value_or(workload_.prompt);
    result.insert(
        {{"ir_tensor_rate", offer.machine.tensor_rate},
         {"ir_scalar_rate", offer.machine.scalar_rate},
         {"ir_weight_bytes", offer.precision.weight_bytes},
         {"ir_batch_size", double(workload_.batch)},
         {"ir_prompt_len", double(workload_.prompt)},
         {"ir_gen_len", double(workload_.generated)},
         {"ir_context_len", double(prompt)}}
    );
    if (decoder_) {
        const inference::Plan plan{
            decoder_->shape.architecture(),
            offer.machine,
            offer.precision,
            costs,
            {prompt, workload_.generated, prompt - workload_.prompt, 0, routing}
        };
        const auto phases = plan.demand(workload_.batch);
        const auto& estimate = phases.estimate;
        result.insert(
            {{"ir_weights", estimate.weights_bytes},
             {"ir_cache", estimate.kv_retained + estimate.state_bytes},
             {"ir_unpack_flops", phases.unpack_flops},
             {"ir_decode_seconds", estimate.decode_time}}
        );
        phase(result, "ir_prefill", phases.prefill);
        phase(result, "ir_decode", phases.decode);
    }
    return result;
}

inference::Coefficients
Projection::builtin_costs() const {
    return decoder_ ? d::builtin_costs(decoder_->shape) : inference::Coefficients{};
}

namespace {
void
prepend(ResourceProgram& body, const ResourceProgram& prefix) {
    if (body.name.empty())
        body.name = prefix.name;
    if (body.objectives.empty())
        body.objectives = prefix.objectives;
    body.resources.insert(body.resources.begin(), prefix.resources.begin(), prefix.resources.end());
    body.stages.insert(body.stages.begin(), prefix.stages.begin(), prefix.stages.end());
    body.metrics.insert(body.metrics.begin(), prefix.metrics.begin(), prefix.metrics.end());
    body.constraints
        .insert(body.constraints.begin(), prefix.constraints.begin(), prefix.constraints.end());
}

void
sample(ResourceProgram& program, const Offer& offer, const Projection* invocation) {
    const auto& target = offer.target;
    const auto* policy = std::get_if<Pricing>(&offer.precision);
    const auto& spelling =
        policy ? policy->encoding.format : std::get<std::string>(offer.precision);
    Fields fields;
    std::string format;
    if (invocation) {
        auto encoding =
            policy ? policy->encoding : d::builtin_encoding(target.constraints, spelling);
        format = target.constraints.canonical_format(encoding.format);
        fields = invocation->fields(
            target,
            std::move(encoding),
            policy ? policy->costs : invocation->builtin_costs(),
            policy ? policy->routing : d::builtin_scenario().routing
        );
    } else {
        format = target.constraints.canonical_format(spelling);
        fields = machine_fields(target, format);
    }
    MachineSample row{
        offer.label.empty() ? target.constraints.profile().device().name : offer.label,
        std::move(format)
    };
    row.values.reserve(fields.size());
    // Ordered names come from a single projection for the entire grid.
    const bool first = program.machines.empty();
    for (const auto& [key, value] : fields) {
        if (first) {
            if (std::ranges::find(program.case_fields, key) != program.case_fields.end())
                throw std::invalid_argument(
                    "program.cases: device already supplies ['" + key + "']"
                );
            program.machine_fields.push_back(key);
        }
        row.values.push_back(value);
    }
    program.machines.push_back(std::move(row));
}
} // namespace

ResourceProgram
bind(ResourceProgram body, std::span<const Offer> offers, const Projection* invocation) {
    if (!body.machine_fields.empty() || !body.machines.empty())
        throw std::invalid_argument("expected an unbound resource program");
    if (invocation) {
        if (offers.empty())
            throw std::invalid_argument("a model invocation requires a physical target");
        prepend(body, invocation->fragment());
    }
    body.machines.reserve(offers.size());
    for (const auto& offer : offers) {
        try {
            sample(body, offer, invocation);
        } catch (const std::invalid_argument& error) {
            if (offer.label.empty())
                throw;
            throw std::invalid_argument("program.device '" + offer.label + "': " + error.what());
        }
    }
    for (const auto& [key, axis] : body.inputs)
        if (std::ranges::find(body.machine_fields, key) != body.machine_fields.end()
            || std::ranges::find(body.case_fields, key) != body.case_fields.end())
            throw std::invalid_argument(
                "inputs." + key + ": already supplied by the device or case"
            );
    return body;
}

ResourceProgram
Projection::program(const serving::Target& target, std::string_view format) const {
    const std::array offers{Offer{target, {}, std::string(format)}};
    return semantic_cost::bind({}, offers, this);
}
} // namespace proofline::application::semantic_cost
