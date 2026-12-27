#pragma once

#include "../../src/resources/constraint_fields.hpp"
#include "tier_class.hpp"
#include <proofline/resources/constraints.hpp>

#include <pybind11/pybind11.h>
#include <pybind11/stl.h>

#include <algorithm>
#include <cmath>
#include <limits>
#include <stdexcept>
#include <type_traits>

namespace proofline::bindings {
namespace py = pybind11;

namespace wire {
using namespace proofline::resources;
inline constexpr std::string_view schema = "proofline.constraints.v1";

template <class T>
py::object
encode(const T& value) {
    if constexpr (std::is_same_v<T, TierClass>) {
        return py::str(tier_name(value));
    } else if constexpr (std::is_arithmetic_v<T> || std::is_same_v<T, std::string>) {
        return py::cast(value);
    } else if constexpr (requires { value.has_value(); }) {
        return value ? encode(*value) : py::none();
    } else if constexpr (requires { typename T::mapped_type; }) {
        py::dict result;
        resources::detail::entries(value, [&](const std::string& key, const auto& item) {
            result[py::str(key)] = encode(item);
        });
        return result;
    } else if constexpr (requires { typename T::value_type; }) {
        py::list result;
        for (const auto& item : value)
            result.append(encode(item));
        return result;
    } else if constexpr (std::is_same_v<T, std::pair<std::string, double>>) {
        py::list pair;
        pair.append(value.first);
        pair.append(value.second);
        return pair;
    } else {
        py::dict result;
        resources::detail::fields<T>([&](const char* name, auto member) {
            result[name] = encode(value.*member);
        });
        if constexpr (std::is_same_v<T, MemoryTier>) {
            // JSON has no infinity. Only a tier's capacity can be unbounded.
            if (std::isinf(value.capacity_per_domain_bytes))
                result["capacity_per_domain_bytes"] = py::none();
        }
        return result;
    }
}

template <class T>
T decode(py::handle value, const std::string& path);

// Read the complete, resolved snapshot. A missing field must never fall back
// to the importing worker's catalog, even if it recognizes the device name.
class Record {
public:
    Record(py::handle value, const std::string& path)
        : value_(value),
          path_(path) {
        if (!PyDict_Check(value.ptr()))
            throw std::invalid_argument(path + ": expected an object");
    }

    template <class T>
    T
    take(const char* name) {
        const std::string key = path_ + "." + name;
        if (!value_.contains(name))
            throw std::invalid_argument(key + ": missing field");
        keys_.emplace_back(name);
        return decode<T>(value_[name], key);
    }

    void
    finish() const {
        if (keys_.size() == py::len(value_))
            return;
        for (const py::handle key : value_) {
            const std::string name = py::str(key);
            if (std::ranges::find(keys_, name) == keys_.end())
                throw std::invalid_argument(path_ + "." + name + ": unknown field");
        }
    }

private:
    py::handle value_;
    const std::string path_;
    std::vector<std::string_view> keys_;
};

template <class T>
T
decode(py::handle value, const std::string& path) {
    if constexpr (std::is_same_v<T, TierClass>) {
        const auto text = decode<std::string>(value, path);
        try {
            return tier_class(text);
        } catch (const std::invalid_argument& error) {
            throw std::invalid_argument(path + ": " + error.what());
        }
    } else if constexpr (std::is_same_v<T, std::string>) {
        if (!PyUnicode_Check(value.ptr()))
            throw std::invalid_argument(path + ": expected a string");
        return value.cast<T>();
    } else if constexpr (std::is_same_v<T, bool>) {
        if (!PyBool_Check(value.ptr()))
            throw std::invalid_argument(path + ": expected a boolean");
        return value.ptr() == Py_True;
    } else if constexpr (std::is_integral_v<T>) {
        if (PyLong_Check(value.ptr()) && !PyBool_Check(value.ptr())) {
            try {
                return value.cast<T>();
            } catch (const py::cast_error&) {
                throw std::invalid_argument(path + ": integer out of range");
            }
        }
        if (PyFloat_Check(value.ptr())) {
            const double n = PyFloat_AsDouble(value.ptr());
            if (std::floor(n) == n
                && n >= std::numeric_limits<T>::lowest()
                && n < std::ldexp(1., std::numeric_limits<T>::digits))
                return static_cast<T>(n);
        }
        throw std::invalid_argument(path + ": expected an integer");
    } else if constexpr (std::is_same_v<T, double>) {
        if (PyFloat_Check(value.ptr())
            || (PyLong_Check(value.ptr()) && !PyBool_Check(value.ptr()))) {
            const double n = PyFloat_AsDouble(value.ptr());
            if (PyErr_Occurred()) {
                if (!PyErr_ExceptionMatches(PyExc_OverflowError))
                    throw py::error_already_set();
                PyErr_Clear();
            } else if (std::isfinite(n))
                return n;
        }
        throw std::invalid_argument(path + ": expected a finite number");
    } else if constexpr (requires(T item) { item.has_value(); }) {
        if (value.is_none())
            return {};
        return decode<typename T::value_type>(value, path);
    } else if constexpr (requires { typename T::mapped_type; }) {
        if (!PyDict_Check(value.ptr()))
            throw std::invalid_argument(path + ": expected an object");
        T result;
        for (const auto& [key, item] : py::reinterpret_borrow<py::dict>(value)) {
            const auto name = decode<std::string>(key, path);
            result.emplace(name, decode<typename T::mapped_type>(item, path + "." + name));
        }
        return result;
    } else if constexpr (requires { typename T::value_type; }) {
        if (!PyList_Check(value.ptr()))
            throw std::invalid_argument(path + ": expected an array");
        T result;
        result.reserve(py::len(value));
        for (const py::handle item : value)
            result.push_back(
                decode<typename T::value_type>(
                    item,
                    path + "[" + std::to_string(result.size()) + "]"
                )
            );
        return result;
    } else if constexpr (std::is_same_v<T, std::pair<std::string, double>>) {
        if (!PyList_Check(value.ptr()) || py::len(value) != 2)
            throw std::invalid_argument(path + ": expected [format, rate]");
        const py::list pair = py::reinterpret_borrow<py::list>(value);
        return {decode<std::string>(pair[0], path + "[0]"), decode<double>(pair[1], path + "[1]")};
    } else {
        T result{};
        Record record(value, path);
        resources::detail::fields<T>([&](const char* name, auto member) {
            using Field = std::remove_cvref_t<decltype(result.*member)>;
            if constexpr (std::is_same_v<T, MemoryTier> && std::is_same_v<Field, double>) {
                if (member == &MemoryTier::capacity_per_domain_bytes) {
                    result.*member = record.take<std::optional<double>>(name).value_or(
                        std::numeric_limits<double>::infinity()
                    );
                    return;
                }
            }
            result.*member = record.take<Field>(name);
        });
        record.finish();
        return result;
    }
}
} // namespace wire

inline py::dict
write_constraints(const resources::ConstraintIR& ir) {
    const resources::Device& device = ir.profile().device();
    py::dict doc;
    doc["schema"] = py::str(wire::schema);
    doc["revision"] = ir.revision();
    doc["name"] = device.name;
    doc["source"] = device.source;
    doc["overrides"] = wire::encode(device.overrides);
    doc["device"] = wire::encode(device);
    doc["rates"] = wire::encode(ir.profile().rates());
    doc["architecture"] = wire::encode(ir.architecture());
    doc["aliases"] = wire::encode(ir.aliases());
    doc["layouts"] = wire::encode(ir.layouts());
    return doc;
}

inline resources::ConstraintIR
read_constraints(const py::dict& doc) {
    using namespace proofline::resources;
    wire::Record record(doc, "constraints");
    if (record.take<std::string>("schema") != wire::schema)
        throw std::invalid_argument("constraints.schema: expected proofline.constraints.v1");
    const auto revision = record.take<std::string>("revision");
    Device device = record.take<Device>("device");
    device.name = record.take<std::string>("name");
    device.source = record.take<std::string>("source");
    device.overrides = record.take<decltype(Device::overrides)>("overrides");
    auto rates = record.take<ResourceProfile::Rates>("rates");
    auto architecture = record.take<BuiltinArchitecture>("architecture");
    const occupancy::Limits limits = architecture.carveout;
    auto aliases = record.take<ConstraintIR::Aliases>("aliases");
    auto layouts = record.take<ConstraintIR::Layouts>("layouts");
    record.finish();
    ConstraintIR ir(
        ResourceProfile::from_rates(std::move(device), std::move(rates)),
        std::move(architecture),
        std::move(aliases),
        std::move(layouts)
    );
    if (ir.limits() != limits)
        throw std::invalid_argument(
            "constraints.architecture.carveout.register_words: inconsistent resolved allocation"
        );
    if (ir.revision() != revision)
        throw std::invalid_argument(
            "constraints.revision: resolved physical facts differ from stored revision"
        );
    return ir;
}
} // namespace proofline::bindings
