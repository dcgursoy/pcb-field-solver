// Python module pcbfield._cuda.
#include <pybind11/numpy.h>
#include <pybind11/pybind11.h>

#include <stdexcept>

#include "smoke.h"

namespace py = pybind11;

PYBIND11_MODULE(_cuda, m) {
    m.doc() = "CUDA kernels of pcbfield";

    m.def(
        "device_status",
        [] {
            const pcbfield::DeviceStatus status = pcbfield::device_status();
            return py::make_tuple(status.count, status.message);
        },
        "Return (number of usable GPUs, message from the CUDA runtime). Works without a GPU.");

    m.def(
        "device_info",
        [] {
            const pcbfield::DeviceInfo info = pcbfield::device_info();
            py::dict result;
            result["name"] = info.name;
            result["compute_capability"] = py::make_tuple(info.compute_major, info.compute_minor);
            result["memory_bytes"] = info.memory_bytes;
            result["driver_version"] = info.driver_version;
            result["runtime_version"] = info.runtime_version;
            return result;
        },
        "Describe GPU 0.");

    m.def("run_empty_kernel", &pcbfield::run_empty_kernel,
          "Launch a kernel with an empty body and wait for it.");

    m.def(
        "fill_index",
        [](int n) {
            if (n < 1) {  // checked before NumPy is asked for an array of that size
                throw std::invalid_argument("n must be at least 1");
            }
            py::array_t<std::int32_t> out(n);
            pcbfield::fill_index(out.mutable_data(), n);
            return out;
        },
        py::arg("n"), "Return [0, 1, ..., n-1] as int32, written by a kernel on the GPU.");
}
