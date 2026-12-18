// Python module pcbfield._cuda.
#include <pybind11/numpy.h>
#include <pybind11/pybind11.h>
#include <pybind11/stl.h>

#include <stdexcept>
#include <string>

#include "fdtd.h"
#include "smoke.h"

namespace py = pybind11;

namespace {

template <typename T>
using Array = py::array_t<T, py::array::c_style | py::array::forcecast>;

template <typename T>
std::vector<T> to_vector(const Array<T>& array) {
    return std::vector<T>(array.data(), array.data() + array.size());
}

// Classes for one precision. Their names end in "32" or "64".
template <typename Real>
void bind_fdtd(py::module_& m, const std::string& suffix) {
    using pcbfield::AxisTable;
    using pcbfield::Fdtd;
    using pcbfield::Problem;

    py::class_<Problem<Real>>(m, ("Problem" + suffix).c_str())
        .def(py::init([](std::array<int, 3> size, std::array<int, 3> pml_cells, Real c_dt) {
            Problem<Real> problem;
            problem.size = size;
            problem.pml_cells = pml_cells;
            problem.c_dt = c_dt;
            return problem;
        }))
        .def("set_coefficients",
             [](Problem<Real>& p, int component, const Array<Real>& ca, const Array<Real>& cb) {
                 p.ca.at(component) = to_vector(ca);
                 p.cb.at(component) = to_vector(cb);
             })
        .def("coefficients",
             [](const Problem<Real>& p, int component) {
                 const std::vector<Real>& ca = p.ca.at(component);
                 const std::vector<Real>& cb = p.cb.at(component);
                 return py::make_tuple(py::array_t<Real>(ca.size(), ca.data()),
                                       py::array_t<Real>(cb.size(), cb.data()));
             })
        .def("set_material_table",
             [](Problem<Real>& p, const Array<Real>& ca, const Array<Real>& cb,
                const std::array<Array<std::uint8_t>, 3>& numbers) {
                 p.materials.clear();
                 for (py::ssize_t m = 0; m < ca.size(); ++m) {
                     p.materials.push_back({ca.at(m), cb.at(m)});
                 }
                 for (int a = 0; a < 3; ++a) {
                     p.material_numbers[a] = to_vector(numbers[a]);
                 }
             })
        .def("set_axis",
             [](Problem<Real>& p, const std::string& derivative_of, int axis,
                const Array<Real>& factor, const Array<Real>& b, const Array<Real>& c) {
                 auto& tables = derivative_of == "E" ? p.e_axis : p.h_axis;
                 tables.at(axis) = {to_vector(factor), to_vector(b), to_vector(c)};
             })
        .def("add_source",
             [](Problem<Real>& p, int component, const Array<int>& index, const Array<Real>& weights,
                const Array<Real>& waveform) {
                 p.sources.push_back(
                     {component, to_vector(index), to_vector(weights), to_vector(waveform)});
             })
        .def("add_probe", [](Problem<Real>& p, int field, const Array<int>& index) {
            p.probes.push_back({field, to_vector(index)});
        });

    py::class_<Fdtd<Real>>(m, ("Fdtd" + suffix).c_str())
        .def("run", &Fdtd<Real>::run, py::call_guard<py::gil_scoped_release>())
        .def("field",
             [](const Fdtd<Real>& f, int field) {
                 const std::vector<Real> values = f.field(field);
                 return py::array_t<Real>(values.size(), values.data());
             })
        .def("set_field", [](Fdtd<Real>& f, int field,
                             const Array<Real>& values) { f.set_field(field, to_vector(values)); })
        .def("samples",
             [](const Fdtd<Real>& f, int probe) {
                 const std::vector<Real> values = f.samples(probe);
                 return py::array_t<Real>(values.size(), values.data());
             })
        .def("launches", &Fdtd<Real>::launches)
        .def("probe_launches", &Fdtd<Real>::probe_launches)
        .def("materials", &Fdtd<Real>::materials)
        .def("mixed_precision", &Fdtd<Real>::mixed_precision)
        .def("shared_memory", &Fdtd<Real>::shared_memory)
        .def("pad_rows", &Fdtd<Real>::pad_rows)
        .def("one_kernel", &Fdtd<Real>::one_kernel)
        .def("device_bytes", [](const Fdtd<Real>& f) {
            const pcbfield::DeviceBytes bytes = f.device_bytes();
            py::dict result;
            result["fields"] = bytes.fields;
            result["coefficients"] = bytes.coefficients;
            result["psi"] = bytes.psi;
            result["sources"] = bytes.sources;
            result["probes"] = bytes.probes;
            result["records"] = bytes.records;
            return result;
        });

    m.def("make_cpu_fdtd", &pcbfield::make_cpu_fdtd<Real>, py::arg("problem"),
          py::arg("material_table") = false, py::arg("mixed_precision") = false,
          py::arg("pad_rows") = false, py::arg("one_kernel") = false);
    m.def("make_cuda_fdtd", &pcbfield::make_cuda_fdtd<Real>);
}

}  // namespace

PYBIND11_MODULE(_cuda, m) {
    m.doc() = "CUDA kernels of pcbfield, and the same solver for the CPU";
    // How the module was compiled, see CMakeLists.txt: the kernels with fused multiply-adds, and the C++
    // solver with -march=x86-64-v3 -ffp-contract=off.
    m.attr("fused_multiply_adds") = py::bool_(PCBFIELD_FMAD);
    m.attr("x86_64_v3") = py::bool_(PCBFIELD_X86_64_V3);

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

    m.def("write_past_the_end", &pcbfield::write_past_the_end,
          "Make a memory error on purpose, to check that compute-sanitizer finds it.");

    py::class_<pcbfield::Triad>(m, "Triad", "See cuda/smoke.h.")
        .def("run", &pcbfield::Triad::run, py::call_guard<py::gil_scoped_release>())
        .def("values", [](const pcbfield::Triad& triad) {
            const std::vector<float> values = triad.values();
            return py::array_t<float>(values.size(), values.data());
        });
    m.def(
        "make_triad",
        [](const Array<float>& b, const Array<float>& c, float s) {
            return pcbfield::make_triad(to_vector(b), to_vector(c), s);
        },
        py::arg("b"), py::arg("c"), py::arg("s"),
        "Put b and c on the GPU for the kernel a[i] = b[i] + s * c[i].");

    m.def("free_device_bytes", &pcbfield::free_device_bytes,
          "Memory of GPU 0 that nobody has allocated.");

    py::class_<pcbfield::CudaOptions>(m, "CudaOptions", "See cuda/fdtd.h.")
        .def(py::init<>())
        .def_readwrite("block_z", &pcbfield::CudaOptions::block_z)
        .def_readwrite("block_y", &pcbfield::CudaOptions::block_y)
        .def_readwrite("slab", &pcbfield::CudaOptions::slab)
        .def_readwrite("join_probes", &pcbfield::CudaOptions::join_probes)
        .def_readwrite("material_table", &pcbfield::CudaOptions::material_table)
        .def_readwrite("mixed_precision", &pcbfield::CudaOptions::mixed_precision)
        .def_readwrite("shared_memory", &pcbfield::CudaOptions::shared_memory)
        .def_readwrite("pad_rows", &pcbfield::CudaOptions::pad_rows)
        .def_readwrite("one_kernel", &pcbfield::CudaOptions::one_kernel);
    py::class_<pcbfield::Launch>(m, "Launch", "See cuda/fdtd.h.")
        .def_readonly("first", &pcbfield::Launch::first)
        .def_readonly("grid", &pcbfield::Launch::grid)
        .def_readonly("block", &pcbfield::Launch::block);
    m.def("make_launches", &pcbfield::make_launches,
          "Launches of one time step for a grid of this size. Works without a GPU.");

    bind_fdtd<float>(m, "32");
    bind_fdtd<double>(m, "64");
}
