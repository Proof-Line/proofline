#pragma once

#include "application/source_report.hpp"

#include <set>

namespace proofline::bindings::source {

// Keep Python objects at the adapter. The whole request, including the
// measurement table, can cross the GIL release as ordinary native values.
struct Options {
    app::Request request;
    app::ChainQuery products;
    std::string stage;
    bool text{}, diagnostics{}, library{};
    std::filesystem::path emit_source, emit_patch, project_root, root, output;
    // The label and overlay spellings are provenance. Two frontends
    // binding identical physical facts can share a session answer.
    std::string target_label;
    std::set<std::string> physical_overrides;

    explicit Options(const py::dict& args, const app::Image* image = nullptr);
};

} // namespace proofline::bindings::source
