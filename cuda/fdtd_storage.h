// Owns the arrays of an FDTD solver and hands out a View of them. Used with std::vector on the CPU and
// with DeviceArray on the GPU.
#pragma once

#include <algorithm>
#include <stdexcept>
#include <type_traits>
#include <utility>
#include <vector>

#include "fdtd.h"
#include "fdtd_update.h"

namespace pcbfield {

// Works for std::vector and DeviceArray.
template <typename Array>
std::size_t bytes_of(const Array& array) {
    return array.size() * sizeof(*array.data());
}

// Copies the rows of a grid, `length` values each, from an array whose rows start every `from` values
// to one whose rows start every `to` values. What lies between the rows becomes 0.
template <typename T>
std::vector<T> copy_rows(const std::vector<T>& values, int length, int from, int to) {
    const std::size_t rows = values.size() / from;
    std::vector<T> result(rows * to, T(0));
    for (std::size_t row = 0; row < rows; ++row) {
        std::copy_n(values.begin() + row * from, length, result.begin() + row * to);
    }
    return result;
}

// Array<T> has to have a constructor from std::vector<T> that copies, data() and size().
template <typename Real, template <typename> class Array>
class Storage {
public:
    // Reads only the options that change the arrays. With material_table, the table takes the place of
    // the arrays ca and cb. With mixed_precision, copies of them in single do. With pad_rows, all
    // arrays of the grid have longer rows. With one_kernel, there is a second copy of E, h and the psi
    // of E.
    Storage(const Problem<Real>& problem, const CudaOptions& options) {
        const bool material_table = options.material_table;
        const bool mixed_precision = options.mixed_precision;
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
        if (options.one_kernel && mixed_precision) {
            throw std::invalid_argument(
                "one_kernel and mixed_precision exclude each other: there is no such kernel");
        }
        const bool plain = !material_table && !mixed_precision;
        const std::array<int, 3>& size = problem.size;
        pad_rows_ = options.pad_rows;
        length_ = size[2];
        row_ = size[2];
        if (pad_rows_) {
            row_ = (size[2] + ROW_MULTIPLE - 1) / ROW_MULTIPLE * ROW_MULTIPLE;  // rounded up
        }
        const int stride[3] = {size[1] * row_, row_, 1};
        int psi_e_count[3][3];  // values in each array of psi of E
        points_ = size[0] * size[1] * size[2];
        values_ = size[0] * stride[0];
        view_.c_dt = problem.c_dt;
        for (int a = 0; a < 3; ++a) {
            view_.size[a] = size[a];
            view_.stride[a] = stride[a];
            view_.e[a] = zeros(values_, bytes_.fields);
            view_.h[a] = zeros(values_, bytes_.fields);
            view_.ca[a] = plain ? copy_grid(problem.ca[a], bytes_.coefficients) : nullptr;
            view_.cb[a] = plain ? copy_grid(problem.cb[a], bytes_.coefficients) : nullptr;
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
                psi_e_count[f][a] = count;
            }
        }
        next_ = view_;  // shares everything but the second copy
        one_kernel_ = options.one_kernel;
        if (one_kernel_) {
            for (int a = 0; a < 3; ++a) {
                next_.e[a] = zeros(values_, bytes_.fields);
                next_.h[a] = zeros(values_, bytes_.fields);
                for (int f = 0; f < 3; ++f) {
                    const int count = psi_e_count[f][a];
                    next_.psi_e[f][a] = count > 0 ? zeros(count, bytes_.psi) : nullptr;
                }
            }
        }
        if (material_table) {
            materials_ = std::make_unique<Array<Material<Real>>>(problem.materials);
            bytes_.coefficients += bytes_of(*materials_);
            table_.materials = materials_->data();
            for (int a = 0; a < 3; ++a) {
                const std::vector<std::uint8_t> numbers = padded(problem.material_numbers[a]);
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
    bool pad_rows() const { return pad_rows_; }
    bool one_kernel() const { return one_kernel_; }
    // With one_kernel: the fields and psi of E that the next step writes. ca, cb, the tables of the axes
    // and the psi of h are those of view().
    const View<Real>& next() const { return next_; }
    // After that step: what it wrote becomes the current fields.
    void swap() { std::swap(view_, next_); }
    int values() const { return values_; }  // in each array of the grid, with the padding
    Real* field(int number) const { return number < 3 ? view_.e[number] : view_.h[number - 3]; }
    // Only the arrays in here. A solver adds its sources and probes.
    const DeviceBytes& bytes() const { return bytes_; }

    // Arrays of a Problem have rows of size[2] values. These give them the rows of the arrays here,
    // and take them away again.
    template <typename T>
    std::vector<T> padded(const std::vector<T>& values) const {
        return copy_rows(values, length_, length_, row_);
    }
    std::vector<Real> unpadded(const std::vector<Real>& values) const {
        return copy_rows(values, length_, row_, length_);
    }
    // The entries of points in the arrays here, from those in the arrays of a Problem.
    std::vector<int> indices(const std::vector<int>& in_problem) const {
        std::vector<int> result;
        for (int n : in_problem) {
            result.push_back(n / length_ * row_ + n % length_);  // row, and point in the row
        }
        return result;
    }

private:
    // Adds the size of the new array to `bytes`.
    Real* copy(const std::vector<Real>& values, std::size_t& bytes) {
        arrays_.push_back(std::make_unique<Array<Real>>(values));
        bytes += bytes_of(*arrays_.back());
        return arrays_.back()->data();
    }
    // The same for an array of the grid. Without padding it is not copied twice.
    Real* copy_grid(const std::vector<Real>& values, std::size_t& bytes) {
        return pad_rows_ ? copy(padded(values), bytes) : copy(values, bytes);
    }
    Real* zeros(int count, std::size_t& bytes) {
        return copy(std::vector<Real>(count, Real(0)), bytes);
    }
    const float* copy_in_single(const std::vector<Real>& values) {
        const std::vector<float> rounded(values.begin(), values.end());
        single_arrays_.push_back(std::make_unique<Array<float>>(padded(rounded)));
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
    View<Real> next_;
    MaterialView<Real> table_{};
    SingleCoefficients single_{};
    bool pad_rows_;
    bool one_kernel_;
    int length_;  // of a row along z: the points of the grid
    int row_;     // distance in memory from one row along z to the next
    int points_;  // of the grid
    int values_;  // in an array of the grid
    DeviceBytes bytes_;
    std::vector<std::unique_ptr<Array<Real>>> arrays_;
    std::unique_ptr<Array<Material<Real>>> materials_;  // null without the material table
    std::unique_ptr<Array<std::uint8_t>> numbers_[3];
    std::vector<std::unique_ptr<Array<float>>> single_arrays_;  // empty without mixed precision
};

}  // namespace pcbfield
