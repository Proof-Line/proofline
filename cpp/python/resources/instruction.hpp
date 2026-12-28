#pragma once

#include <proofline/resources/capability.hpp>
#include <pybind11/pybind11.h>

namespace proofline::bindings {
namespace py = pybind11;

inline py::dict
instruction_info(const resources::Instruction& match, const std::string& arch) {
    using resources::Eligibility;
    py::dict info;
    info["dtype"] = match.dtype;
    info["atom"] = py::make_tuple(match.atom.m, match.atom.n, match.atom.k);
    info["instruction_family"] = match.atom.family;
    switch (match.eligibility) {
    case Eligibility::Native:
        info["status"] = "native";
        break;
    case Eligibility::Scalar:
        info["status"] = "native_scalar";
        break;
    case Eligibility::Dequantize:
        info["status"] = "emulated_dequant";
        break;
    case Eligibility::Unknown:
        info["status"] = "unknown";
        info["instruction_family"] = "unknown_backend_mma";
        break;
    case Eligibility::Unsupported:
        info["status"] = "unsupported";
        info["instruction_family"] = "unsupported_native_mma(" + arch + ":" + match.dtype + ")";
        break;
    }
    return info;
}
} // namespace proofline::bindings
