// FDTD solvers in C++: one on the CPU, one on the GPU. Both take the same description of the problem,
// which Python computes (src/pcbfield/fdtd_model.py), and use the same update equations
// (fdtd_update.h). Plain C++, so the Python bindings do not need nvcc.
//
// Components and axes are numbered x = 0, y = 1, z = 2. Grid point (i, j, k) is entry
// (i * ny + j) * nz + k of every field array, so neighbors along z are next to each other in memory.
#pragma once

#include <array>
#include <memory>
#include <vector>

namespace pcbfield {

// Factors for the derivative along one axis, one entry per point on the axis.
template <typename Real>
struct AxisTable {
    std::vector<Real> factor;  // 1 / distance
    std::vector<Real> b;       // in the absorbing layers: psi = b * psi + c * difference
    std::vector<Real> c;
};

// Adds weights[p] * waveform[n] to an E component at the points p at the end of time step n.
template <typename Real>
struct PointSource {
    int component;
    std::vector<int> index;  // entries of the field array; no entry may occur twice
    std::vector<Real> weights;
    std::vector<Real> waveform;
};

struct Probe {
    int field;  // 0, 1, 2 for Ex, Ey, Ez and 3, 4, 5 for hx, hy, hz
    std::vector<int> index;
};

template <typename Real>
struct Problem {
    std::array<int, 3> size;       // grid points per axis
    std::array<int, 3> pml_cells;  // thickness of the absorbing layers at the ends of each axis
    Real c_dt;                     // speed of light times the time step
    std::array<std::vector<Real>, 3> ca, cb;  // E = ca * E + cb * curl h
    std::array<AxisTable<Real>, 3> e_axis;    // derivatives of E, between the grid lines
    std::array<AxisTable<Real>, 3> h_axis;    // derivatives of h, on the grid lines
    std::vector<PointSource<Real>> sources;
    std::vector<Probe> probes;
};

template <typename Real>
class Fdtd {
public:
    virtual ~Fdtd() = default;
    virtual void run(int steps) = 0;
    virtual std::vector<Real> field(int field) const = 0;
    virtual void set_field(int field, const std::vector<Real>& values) = 0;
    // Values at the points of a probe during the last run, one row of points per time step.
    virtual std::vector<Real> samples(int probe) const = 0;
};

// Real is float or double. The CUDA version throws std::runtime_error if a CUDA call fails.
template <typename Real>
std::unique_ptr<Fdtd<Real>> make_cpu_fdtd(const Problem<Real>& problem);
template <typename Real>
std::unique_ptr<Fdtd<Real>> make_cuda_fdtd(const Problem<Real>& problem);

}  // namespace pcbfield
