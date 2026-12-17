// The FDTD update equations for a single grid point.
//
// Compiled twice: by g++ for the CPU solver and by nvcc for the GPU kernels. So the arithmetic that runs
// on the GPU can be tested on a machine without one. It mirrors src/pcbfield/fdtd_numpy.py.
#pragma once

#include <cstdint>

#include "fdtd.h"

#ifdef __CUDACC__
#define HOST_DEVICE __host__ __device__
#else
#define HOST_DEVICE
#endif

namespace pcbfield {

// Pointers to an AxisTable, see fdtd.h.
template <typename Real>
struct AxisView {
    int points;  // number of differences along the axis
    int layer;   // thickness of the absorbing layer at each end, 0 if there is none
    const Real* factor;
    const Real* b;
    const Real* c;
};

// Everything the update equations read or write. It holds only numbers and pointers, so that it can be
// passed to a kernel by value.
template <typename Real>
struct View {
    int size[3];
    int stride[3];  // distance in memory between neighbors along each axis
    Real c_dt;
    Real* e[3];
    Real* h[3];
    const Real* ca[3];
    const Real* cb[3];
    AxisView<Real> e_axis[3];
    AxisView<Real> h_axis[3];
    // psi_e[f][a] belongs to the derivative of E component f along axis a. Along a, the array holds only
    // the points in the two absorbing layers. It is not used for f == a.
    Real* psi_e[3][3];
    Real* psi_h[3][3];
};

// Pointers to the material table of a Problem. They are not in View, because the plain kernels do not
// need them and would then get more parameters than before.
template <typename Real>
struct MaterialView {
    const Material<Real>* materials;
    const std::uint8_t* numbers[3];  // per E component: the entry of materials for each grid point
};

// Pointers to ca and cb in single, for fields in double. Not in View for the same reason.
struct SingleCoefficients {
    const float* ca[3];
    const float* cb[3];
};

// Turns a difference between neighbors into a derivative, modified in the absorbing layers.
template <typename Real>
HOST_DEVICE inline Real to_derivative(Real difference, const View<Real>& v,
                                      const AxisView<Real>& table, Real* psi, int axis,
                                      const int (&at)[3]) {
    const int q = at[axis];
    Real result = difference * table.factor[q];

    const int upper_layer = table.points - table.layer;  // its first point
    if (q < table.layer || q >= upper_layer) {
        int size[3] = {v.size[0], v.size[1], v.size[2]};
        int p[3] = {at[0], at[1], at[2]};
        size[axis] = 2 * table.layer;
        p[axis] = q < table.layer ? q : q - upper_layer + table.layer;
        Real& stored = psi[(p[0] * size[1] + p[1]) * size[2] + p[2]];
        stored = table.b[q] * stored + table.c[q] * difference;
        result += stored;
    }
    return result;
}

// Derivative of an E component, halfway between this grid point and the next one along the axis.
template <typename Real>
HOST_DEVICE inline Real derivative_of_e(const View<Real>& v, int component, int axis, int n,
                                        const int (&at)[3]) {
    if (at[axis] == v.size[axis] - 1) {
        return 0;  // there is no next point
    }
    const Real* e = v.e[component];
    const Real difference = e[n + v.stride[axis]] - e[n];
    return to_derivative(difference, v, v.e_axis[axis], v.psi_e[component][axis], axis, at);
}

// Derivative of an h component at this grid point, from the values half a cell before and after it.
// Beyond both ends of the axis h counts as zero. At the upper end, h[n] itself is that zero.
template <typename Real>
HOST_DEVICE inline Real derivative_of_h(const View<Real>& v, int component, int axis, int n,
                                        const int (&at)[3]) {
    const Real* h = v.h[component];
    const Real before = at[axis] > 0 ? h[n - v.stride[axis]] : Real(0);
    return to_derivative(h[n] - before, v, v.h_axis[axis], v.psi_h[component][axis], axis, at);
}

// h = h - c dt * curl E
template <typename Real>
HOST_DEVICE inline void update_h(const View<Real>& v, int i, int j, int k) {
    const int at[3] = {i, j, k};
    const int n = i * v.stride[0] + j * v.stride[1] + k;
    for (int a = 0; a < 3; ++a) {
        const int b = (a + 1) % 3;
        const int c = (a + 2) % 3;
        const Real curl = derivative_of_e(v, c, b, n, at) - derivative_of_e(v, b, c, n, at);
        v.h[a][n] -= v.c_dt * curl;
    }
}

// Component a of curl h, where E component a of this grid point sits.
template <typename Real>
HOST_DEVICE inline Real curl_of_h(const View<Real>& v, int a, int n, const int (&at)[3]) {
    const int b = (a + 1) % 3;
    const int c = (a + 2) % 3;
    return derivative_of_h(v, c, b, n, at) - derivative_of_h(v, b, c, n, at);
}

// E = ca * E + cb * curl h
template <typename Real>
HOST_DEVICE inline void update_e(const View<Real>& v, int i, int j, int k) {
    const int at[3] = {i, j, k};
    const int n = i * v.stride[0] + j * v.stride[1] + k;
    for (int a = 0; a < 3; ++a) {
        const Real curl = curl_of_h(v, a, n, at);
        v.e[a][n] = v.ca[a][n] * v.e[a][n] + v.cb[a][n] * curl;
    }
}

// The same, with ca and cb from the material table.
template <typename Real>
HOST_DEVICE inline void update_e(const View<Real>& v, const MaterialView<Real>& table, int i, int j,
                                 int k) {
    const int at[3] = {i, j, k};
    const int n = i * v.stride[0] + j * v.stride[1] + k;
    for (int a = 0; a < 3; ++a) {
        const Real curl = curl_of_h(v, a, n, at);
        const Material<Real> material = table.materials[table.numbers[a][n]];
        v.e[a][n] = material.ca * v.e[a][n] + material.cb * curl;
    }
}

// The same, with ca and cb in single. With fields in double, C++ converts both to double before it
// multiplies. That is exact, so nothing is rounded to single except ca and cb themselves.
template <typename Real>
HOST_DEVICE inline void update_e(const View<Real>& v, const SingleCoefficients& coefficients, int i,
                                 int j, int k) {
    const int at[3] = {i, j, k};
    const int n = i * v.stride[0] + j * v.stride[1] + k;
    for (int a = 0; a < 3; ++a) {
        const Real curl = curl_of_h(v, a, n, at);
        v.e[a][n] = coefficients.ca[a][n] * v.e[a][n] + coefficients.cb[a][n] * curl;
    }
}

}  // namespace pcbfield
