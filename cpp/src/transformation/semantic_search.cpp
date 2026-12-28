#include <proofline/transformation/semantic_search.hpp>

#include <algorithm>
#include <stdexcept>
#include <utility>

namespace proofline::transformation::semantic_search {
namespace {
using namespace equality;
using Site = performance::TensorSite;
using Port = performance::TensorValue;

const Port&
operand(const Site& site, std::string_view role, std::size_t fallback) {
    for (const Port& input : site.inputs)
        if (input.role == role)
            return input;
    return site.inputs.at(fallback);
}

bool
product(const Site& site) {
    return site.op == "matmul" || site.op == "mm" || site.op == "bmm" || site.op == "linear";
}

bool
scalar(const Shape& shape) {
    return shape.empty() || (shape.size() == 1 && shape.front() == 1);
}

bool
supported(const Site& site) {
    const std::string& op = site.op;
    const Shape& out = site.output.shape;
    const std::size_t count = site.inputs.size();
    if (out.empty() || !count)
        return false;
    const Shape& x = operand(site, "input", 0).shape;
    if (product(site)) {
        const bool linear = op == "linear";
        if (count < 2 || count > (linear ? 3 : 2) || x.size() < 2 || out.size() < 2)
            return false;
        const Shape& y = operand(site, linear ? "weight" : "other", 1).shape;
        if (y.size() < 2 || x.back() != (linear ? y.back() : y[y.size() - 2]))
            return false;
        if (linear
            && (y.size() != 2
                || (count == 3 && operand(site, "bias", 2).shape != Shape{out.back()})))
            return false;
        // E-graph reassociation supports a common batch prefix or an
        // unbatched matrix. Keep other broadcasting outside the region.
        return x.size() == 2
               || y.size() == 2
               || (x.size() == y.size() && std::equal(x.begin(), x.end() - 2, y.begin()));
    }
    if (op == "add" && count == 2) {
        const auto alpha = site.attributes.find("alpha");
        if (alpha != site.attributes.end() && alpha->second != "1" && alpha->second != "1.0")
            return false;
        const Shape& y = operand(site, "other", 1).shape;
        return (x == out && (y == out || y == Shape{out.back()}))
               || (y == out && x == Shape{out.back()});
    }
    if (op == "mul") {
        if (count == 1)
            return site.attributes.contains("other") || site.attributes.contains("input");
        return count == 2 && (scalar(site.inputs[0].shape) || scalar(site.inputs[1].shape));
    }
    if (op == "softmax" && count == 1) {
        const auto axis = site.attributes.find("dim");
        return axis == site.attributes.end()
               || axis->second == "-1"
               || axis->second == std::to_string(x.size() - 1);
    }
    if ((op == "rms_norm" || op == "layer_norm") && x.size() >= 2 && x == out) {
        const auto axes = site.attributes.find("normalized_shape");
        if (axes != site.attributes.end()) {
            const std::string width = std::to_string(x.back());
            const std::string& dims = axes->second;
            if (dims != width && dims != "[" + width + "]" && dims != "(" + width + ",)")
                return false;
        }
        return count == 1
               || (count == (op == "rms_norm" ? 2 : 3)
                   && operand(site, "weight", 1).shape == Shape{x.back()}
                   && (count != 3 || operand(site, "bias", 2).shape == Shape{x.back()}));
    }
    return false;
}

class Lower {
public:
    Projection result;
    std::map<Id, Id> producers;

    void
    emit(const Site& site) {
        std::string op = site.op;
        const Shape& out = site.output.shape;
        std::vector<Id> args;
        if (product(site)) {
            const bool linear = op == "linear";
            const Id x = read(operand(site, "input", 0));
            Id w = read(operand(site, linear ? "weight" : "other", 1));
            if (linear) {
                Shape shape = value(w).shape;
                std::swap(shape[0], shape[1]);
                w = apply({"transpose", {w}}, shape);
            }
            Term term{"matmul", {x, w}};
            if (value(x).shape.size() == 2 && value(w).shape.size() == 2)
                term.attributes["allow_strassen"] = 1;
            Id id = apply(std::move(term), out);
            if (linear && site.inputs.size() == 3)
                id = apply({"bias_add", {id, read(operand(site, "bias", 2))}}, out);
            producers.emplace(site.id, id);
        } else {
            if (op == "mul") {
                op = "scale";
                if (site.inputs.size() == 1) {
                    const auto& attrs = site.attributes;
                    const std::string& literal =
                        attrs.at(attrs.contains("other") ? "other" : "input");
                    args = {leaf(literal, {1}, true), read(site.inputs.front())};
                } else {
                    const auto first = scalar(site.inputs[0].shape) ? 0u : 1u;
                    args = {read(site.inputs[first]), read(site.inputs[1 - first])};
                }
            } else if (op == "add") {
                args = {read(site.inputs[0]), read(site.inputs[1])};
                if (value(args[0]).shape != out)
                    std::swap(args[0], args[1]);
                if (value(args[1]).shape != out)
                    op = "bias_add";
            } else {
                if (op == "rms_norm" || op == "layer_norm")
                    op = op == "rms_norm" ? "rmsnorm" : "layernorm";
                args.push_back(read(operand(site, "input", 0)));
                if (site.inputs.size() > 1)
                    args.push_back(read(operand(site, "weight", 1)));
                if (site.inputs.size() > 2)
                    args.push_back(read(operand(site, "bias", 2)));
            }
            producers.emplace(site.id, apply({std::move(op), std::move(args)}, out));
        }
        result.sites.push_back(site.id);
    }

private:
    std::map<Id, Id> storage;

    const Value&
    value(Id id) const {
        return result.expression.values.at(id);
    }

    Id
    apply(Term term, Shape shape) {
        const bool constant =
            std::ranges::all_of(term.inputs, [&](Id id) { return value(id).constant; });
        auto& dag = result.expression.values;
        dag.push_back({std::move(term), std::move(shape), constant});
        return dag.size() - 1;
    }

    Id
    leaf(const std::string& label, Shape shape, bool constant) {
        if (shape.empty())
            shape.push_back(1);
        auto& dag = result.expression.values;
        const std::string symbol = "v" + std::to_string(dag.size());
        result.labels[symbol] = label.empty() ? symbol : label;
        dag.push_back(
            {{scalar(shape) ? "scalar" : (constant ? "param" : "var"), {}, symbol},
             std::move(shape),
             constant}
        );
        return dag.size() - 1;
    }

    Id
    read(const Port& input) {
        if (input.views.empty()) {
            if (input.producer && producers.contains(*input.producer))
                return producers.at(*input.producer);
            if (storage.contains(input.storage))
                return storage.at(input.storage);
        }
        std::string label = input.name;
        if (input.producer) {
            result.boundaries.insert(*input.producer);
            label = "site[" + std::to_string(*input.producer) + "]";
        }
        for (const auto& view : input.views)
            label = view.op + "(" + label + ")";
        const Id id = leaf(label, input.shape, input.kind == "parameter" || input.kind == "buffer");
        if (input.views.empty())
            storage.emplace(input.storage, id);
        return id;
    }
};
} // namespace

Space::Space(performance::TensorInvocation graph)
    : graph_(std::move(graph)) {}

std::vector<std::size_t>
Space::candidates(bool products, bool maximal) const {
    std::set<Id> roots;
    for (const Site& site : graph_.sites) {
        if (!supported(site) || (products && !product(site)))
            continue;
        if (maximal)
            for (const Port& input : site.inputs)
                if (input.producer && input.views.empty())
                    roots.erase(*input.producer);
        roots.insert(site.id);
    }
    return {roots.begin(), roots.end()};
}

Projection
Space::project(std::size_t root) const {
    if (root >= graph_.sites.size() || !supported(graph_.sites[root]))
        throw std::invalid_argument("Expected a supported tensor expression root");
    // Follow only tensor operands: ordering dependencies preserve effects but
    // are not arithmetic arguments. Emit each shared producer exactly once.
    std::set<Id> used{root};
    for (auto it = graph_.sites.rbegin(); it != graph_.sites.rend(); ++it)
        if (used.contains(it->id))
            for (const Port& input : it->inputs)
                if (input.producer
                    && input.views.empty()
                    && supported(graph_.sites.at(*input.producer)))
                    used.insert(*input.producer);
    Lower lower;
    for (Id id : used)
        lower.emit(graph_.sites.at(id));
    lower.result.expression.root = lower.producers.at(root);
    return std::move(lower.result);
}

Contraction
contract(const Projection& region) {
    const auto& expression = region.expression;
    const auto& dag = expression.values;
    Id root = expression.root;
    Contraction result;
    if (dag.at(root).term.op == "bias_add") {
        root = dag[root].term.inputs.at(0);
        result.bias_epilogue = true;
    }
    if (dag.at(root).term.op != "matmul")
        throw std::invalid_argument("Contraction requires a matrix product");
    std::vector<std::size_t> uses(dag.size());
    for (const auto& item : dag)
        for (Id child : item.term.inputs)
            ++uses.at(child);
    std::vector<Id> pending{root};
    while (!pending.empty()) {
        const Id id = pending.back();
        pending.pop_back();
        const Term& term = dag.at(id).term;
        if (term.op == "matmul" && uses[id] <= 1) {
            pending.push_back(term.inputs.at(1));
            pending.push_back(term.inputs.at(0));
        } else {
            result.operands.push_back(id);
        }
    }

    const Shape& out = dag[root].shape;
    const std::size_t batches = out.size() - 2;
    constexpr std::string_view axes = "klijhgfedcazyxwvutsrqpoABCDEFGHIJKLMNOPQRSTUVWXYZ";
    if (batches + result.operands.size() > axes.size() + 1)
        throw std::invalid_argument(
            "Contraction exceeds 52 named axes; choose an inner product region"
        );
    const std::string batch =
        batches ? "b" + std::string(axes.substr(axes.size() - batches + 1)) : "";
    for (std::size_t i = 0; i < batches; ++i)
        result.dimensions[batch.substr(i, 1)] = out[i];
    std::string left = "m";
    for (std::size_t i = 0; i < result.operands.size(); ++i) {
        const Shape& shape = dag[result.operands[i]].shape;
        const std::string right =
            i + 1 == result.operands.size() ? "n" : std::string(axes.substr(i, 1));
        if (i)
            result.equation += ",";
        result.equation += (shape.size() > 2 ? batch : "") + left + right;
        result.dimensions[left] = shape[shape.size() - 2];
        result.dimensions[right] = shape.back();
        left = right;
    }
    result.equation += "->" + batch + "mn";
    return result;
}
} // namespace proofline::transformation::semantic_search
