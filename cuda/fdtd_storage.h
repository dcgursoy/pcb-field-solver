// Owns the arrays of an FDTD solver and hands out a View of them. Used with std::vector on the CPU and
// with DeviceArray on the GPU.
#pragma once

#include <vector>

#include "fdtd.h"
#include "fdtd_update.h"

namespace pcbfield {

// Works for std::vector and DeviceArray.
template <typename Array>
std::size_t bytes_of(const Array& array) {
    return array.size() * sizeof(*array.data());
}

// Array<T> has to have a constructor from std::vector<T> that copies, data() and size().
template <typename Real, template <typename> class Array>
class Storage {
public:
    explicit Storage(const Problem<Real>& problem) {
        const std::array<int, 3>& size = problem.size;
        const int stride[3] = {size[1] * size[2], size[2], 1};
        points_ = size[0] * stride[0];
        view_.c_dt = problem.c_dt;
        for (int a = 0; a < 3; ++a) {
            view_.size[a] = size[a];
            view_.stride[a] = stride[a];
            view_.e[a] = zeros(points_, bytes_.fields);
            view_.h[a] = zeros(points_, bytes_.fields);
            view_.ca[a] = copy(problem.ca[a], bytes_.coefficients);
            view_.cb[a] = copy(problem.cb[a], bytes_.coefficients);
            view_.e_axis[a] = copy(problem.e_axis[a], problem.pml_cells[a]);
            view_.h_axis[a] = copy(problem.h_axis[a], problem.pml_cells[a]);
            for (int f = 0; f < 3; ++f) {
                const int layers = f == a ? 0 : 2 * problem.pml_cells[a];
                const int count = points_ / size[a] * layers;
                view_.psi_e[f][a] = count > 0 ? zeros(count, bytes_.psi) : nullptr;
                view_.psi_h[f][a] = count > 0 ? zeros(count, bytes_.psi) : nullptr;
            }
        }
    }

    const View<Real>& view() const { return view_; }
    int points() const { return points_; }
    Real* field(int number) const { return number < 3 ? view_.e[number] : view_.h[number - 3]; }
    // Only the arrays in here. A solver adds its sources and probes.
    const DeviceBytes& bytes() const { return bytes_; }

private:
    // Adds the size of the new array to `bytes`.
    Real* copy(const std::vector<Real>& values, std::size_t& bytes) {
        arrays_.push_back(std::make_unique<Array<Real>>(values));
        bytes += bytes_of(*arrays_.back());
        return arrays_.back()->data();
    }
    Real* zeros(int count, std::size_t& bytes) {
        return copy(std::vector<Real>(count, Real(0)), bytes);
    }
    AxisView<Real> copy(const AxisTable<Real>& table, int layer) {
        const int points = static_cast<int>(table.factor.size());
        std::size_t& bytes = bytes_.coefficients;
        return {points, layer, copy(table.factor, bytes), copy(table.b, bytes),
                copy(table.c, bytes)};
    }

    View<Real> view_;
    int points_;
    DeviceBytes bytes_;
    std::vector<std::unique_ptr<Array<Real>>> arrays_;
};

}  // namespace pcbfield
