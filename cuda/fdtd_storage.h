// Owns the arrays of an FDTD solver and hands out a View of them. Used with std::vector on the CPU and
// with DeviceArray on the GPU.
#pragma once

#include <vector>

#include "fdtd.h"
#include "fdtd_update.h"

namespace pcbfield {

// Array<T> has to have a constructor from std::vector<T> that copies, and data().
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
            view_.e[a] = zeros(points_);
            view_.h[a] = zeros(points_);
            view_.ca[a] = copy(problem.ca[a]);
            view_.cb[a] = copy(problem.cb[a]);
            view_.e_axis[a] = copy(problem.e_axis[a], problem.pml_cells[a]);
            view_.h_axis[a] = copy(problem.h_axis[a], problem.pml_cells[a]);
            for (int f = 0; f < 3; ++f) {
                const int layers = f == a ? 0 : 2 * problem.pml_cells[a];
                const int count = points_ / size[a] * layers;
                view_.psi_e[f][a] = count > 0 ? zeros(count) : nullptr;
                view_.psi_h[f][a] = count > 0 ? zeros(count) : nullptr;
            }
        }
    }

    const View<Real>& view() const { return view_; }
    int points() const { return points_; }
    Real* field(int number) const { return number < 3 ? view_.e[number] : view_.h[number - 3]; }

private:
    Real* copy(const std::vector<Real>& values) {
        arrays_.push_back(std::make_unique<Array<Real>>(values));
        return arrays_.back()->data();
    }
    Real* zeros(int count) { return copy(std::vector<Real>(count, Real(0))); }
    AxisView<Real> copy(const AxisTable<Real>& table, int layer) {
        const int points = static_cast<int>(table.factor.size());
        return {points, layer, copy(table.factor), copy(table.b), copy(table.c)};
    }

    View<Real> view_;
    int points_;
    std::vector<std::unique_ptr<Array<Real>>> arrays_;
};

}  // namespace pcbfield
