#pragma once

#include "proofline/application/source.hpp"

#include <pybind11/pybind11.h>

namespace proofline::bindings::source {

namespace app = application::source;
namespace py = pybind11;

struct Options;

[[nodiscard]] app::Image read_image(const py::dict& document);
[[nodiscard]] py::dict
report(const app::Study& result, const Options& options, const app::ChainQuery& products = {});
[[nodiscard]] std::string render(const app::Study& result, const Options& options);

} // namespace proofline::bindings::source
