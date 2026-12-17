// Owns the arrays of an FDTD solver and hands out a View of them. Used with std::vector on the CPU and
// with DeviceArray on the GPU.
#pragma once

#include <stdexcept>
#include <type_traits>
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
    // With material_table, the table takes the place of the arrays ca and cb. With mixed_precision,
    // copies of them in single do.
    Storage(const Problem<Real>& problem, bool material_table, bool mixed_precision) {
        if (mixed_precision && std::is_same_v<Real, float>) {
            throw std::invalid_argument(
                "mixed_precision needs fields in double: in single, ca and cb are in single anyway");
        }
        if (mixed_precision && material_table) {
            throw std::invalid_argument(
                "mixed_precision and material_table exclude each other: with the table there are no "
                "arrays ca and cb to shrink");
        }
        if (material_table && problem.materials.empty()) {
            throw std::invalid_argument("the problem has no material table");
        }
        const bool plain = !material_table && !mixed_precision;
        const std::array<int, 3>& size = problem.size;
        const int stride[3] = {size[1] * size[2], size[2], 1};
        points_ = size[0] * stride[0];
        view_.c_dt = problem.c_dt;
        for (int a = 0; a < 3; ++a) {
            view_.size[a] = size[a];
            view_.stride[a] = stride[a];
            view_.e[a] = zeros(points_, bytes_.fields);
            view_.h[a] = zeros(points_, bytes_.fields);
            view_.ca[a] = plain ? copy(problem.ca[a], bytes_.coefficients) : nullptr;
            view_.cb[a] = plain ? copy(problem.cb[a], bytes_.coefficients) : nullptr;
            if (mixed_precision) {
                single_.ca[a] = copy_in_single(problem.ca[a]);
                single_.cb[a] = copy_in_single(problem.cb[a]);
            }
            view_.e_axis[a] = copy(problem.e_axis[a], problem.pml_cells[a]);
            view_.h_axis[a] = copy(problem.h_axis[a], problem.pml_cells[a]);
            for (int f = 0; f < 3; ++f) {
                const int layers = f == a ? 0 : 2 * problem.pml_cells[a];
                const int count = points_ / size[a] * layers;
                view_.psi_e[f][a] = count > 0 ? zeros(count, bytes_.psi) : nullptr;
                view_.psi_h[f][a] = count > 0 ? zeros(count, bytes_.psi) : nullptr;
            }
        }
        if (material_table) {
            materials_ = std::make_unique<Array<Material<Real>>>(problem.materials);
            bytes_.coefficients += bytes_of(*materials_);
            table_.materials = materials_->data();
            for (int a = 0; a < 3; ++a) {
                const std::vector<std::uint8_t>& numbers = problem.material_numbers[a];
                numbers_[a] = std::make_unique<Array<std::uint8_t>>(numbers);
                bytes_.coefficients += bytes_of(*numbers_[a]);
                table_.numbers[a] = numbers_[a]->data();
            }
        }
    }

    const View<Real>& view() const { return view_; }
    const MaterialView<Real>& table() const { return table_; }  // only if materials() is not 0
    std::size_t materials() const { return materials_ ? materials_->size() : 0; }
    const SingleCoefficients& single() const { return single_; }  // only if mixed_precision()
    bool mixed_precision() const { return !single_arrays_.empty(); }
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
    const float* copy_in_single(const std::vector<Real>& values) {
        const std::vector<float> rounded(values.begin(), values.end());
        single_arrays_.push_back(std::make_unique<Array<float>>(rounded));
        bytes_.coefficients += bytes_of(*single_arrays_.back());
        return single_arrays_.back()->data();
    }
    AxisView<Real> copy(const AxisTable<Real>& table, int layer) {
        const int points = static_cast<int>(table.factor.size());
        std::size_t& bytes = bytes_.coefficients;
        return {points, layer, copy(table.factor, bytes), copy(table.b, bytes),
                copy(table.c, bytes)};
    }

    View<Real> view_;
    MaterialView<Real> table_{};
    SingleCoefficients single_{};
    int points_;
    DeviceBytes bytes_;
    std::vector<std::unique_ptr<Array<Real>>> arrays_;
    std::unique_ptr<Array<Material<Real>>> materials_;  // null without the material table
    std::unique_ptr<Array<std::uint8_t>> numbers_[3];
    std::vector<std::unique_ptr<Array<float>>> single_arrays_;  // empty without mixed precision
};

}  // namespace pcbfield
