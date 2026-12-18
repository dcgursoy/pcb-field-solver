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

// Loops over the three components are unrolled on the GPU, so that small arrays indexed by them stay in
// registers. Without it nvcc keeps them in local memory, which is slow.
#ifdef __CUDACC__
#define UNROLL _Pragma("unroll")
#else
#define UNROLL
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

// ---- h and E of a point in one kernel, out of place (option one_kernel) ----------------------------
//
// The plain version updates h at all points and then E. Here one thread does both for its point. It
// reads E, h and psi of E from `old` and writes them to `out`, a second copy, so that it never finds a
// value that another thread has updated already. The E of a point needs h at the point and at the
// points before it along y and z, or x and z, or x and y. The thread computes those six values of h
// again, from `old`, in the same way as their own threads do. psi of h belongs to this point alone and
// is updated in place: `old` and `out` share it, and ca, cb and the tables of the axes.

// The same as to_derivative, with psi read from `psi` and the new value written to `new_psi`, unless
// that is null: the psi of another point is written by the thread of that point.
template <typename Real>
HOST_DEVICE inline Real to_derivative_out_of_place(Real difference, const View<Real>& v,
                                                   const AxisView<Real>& table, const Real* psi,
                                                   Real* new_psi, int axis, const int (&at)[3]) {
    const int q = at[axis];
    Real result = difference * table.factor[q];

    const int upper_layer = table.points - table.layer;  // its first point
    if (q < table.layer || q >= upper_layer) {
        int size[3] = {v.size[0], v.size[1], v.size[2]};
        int p[3] = {at[0], at[1], at[2]};
        size[axis] = 2 * table.layer;
        p[axis] = q < table.layer ? q : q - upper_layer + table.layer;
        const int index = (p[0] * size[1] + p[1]) * size[2] + p[2];
        const Real updated = table.b[q] * psi[index] + table.c[q] * difference;
        if (new_psi != nullptr) {
            new_psi[index] = updated;
        }
        result += updated;
    }
    return result;
}

// The same as derivative_of_e, from E and psi of `old`.
template <typename Real>
HOST_DEVICE inline Real derivative_of_old_e(const View<Real>& old, Real* new_psi, int component,
                                            int axis, int n, const int (&at)[3]) {
    if (at[axis] == old.size[axis] - 1) {
        return 0;  // there is no next point
    }
    const Real* e = old.e[component];
    const Real difference = e[n + old.stride[axis]] - e[n];
    return to_derivative_out_of_place(difference, old, old.e_axis[axis], old.psi_e[component][axis],
                                      new_psi, axis, at);
}

// The new h component a at a point, as update_h computes it. Its new psi go to `out` only if the
// point is the thread's own.
template <typename Real>
HOST_DEVICE inline Real new_h(const View<Real>& old, const View<Real>& out, bool own_point, int a,
                              int n, const int (&at)[3]) {
    const int b = (a + 1) % 3;
    const int c = (a + 2) % 3;
    Real* psi_cb = own_point ? out.psi_e[c][b] : nullptr;
    Real* psi_bc = own_point ? out.psi_e[b][c] : nullptr;
    const Real curl = derivative_of_old_e(old, psi_cb, c, b, n, at) -
                      derivative_of_old_e(old, psi_bc, b, c, n, at);
    return old.h[a][n] - old.c_dt * curl;
}

// The same as derivative_of_h, for the new h: `here` at this point, and the h at the point before it
// computed again.
template <typename Real>
HOST_DEVICE inline Real derivative_of_new_h(const View<Real>& old, const View<Real>& out, Real here,
                                            int component, int axis, int n, const int (&at)[3]) {
    Real before = 0;
    if (at[axis] > 0) {
        int there[3] = {at[0], at[1], at[2]};
        there[axis] -= 1;
        before = new_h(old, out, false, component, n - old.stride[axis], there);
    }
    return to_derivative(here - before, out, out.h_axis[axis], out.psi_h[component][axis], axis, at);
}

// The new h of the thread's own point. It is stored, and kept for the E of the point.
template <typename Real>
HOST_DEVICE inline void new_h_of_point(const View<Real>& old, const View<Real>& out, int n,
                                       const int (&at)[3], Real (&h)[3]) {
    UNROLL
    for (int a = 0; a < 3; ++a) {
        h[a] = new_h(old, out, true, a, n, at);
        out.h[a][n] = h[a];
    }
}

// The same as curl_of_h, for the new h.
template <typename Real>
HOST_DEVICE inline Real curl_of_new_h(const View<Real>& old, const View<Real>& out,
                                      const Real (&h)[3], int a, int n, const int (&at)[3]) {
    const int b = (a + 1) % 3;
    const int c = (a + 2) % 3;
    return derivative_of_new_h(old, out, h[c], c, b, n, at) -
           derivative_of_new_h(old, out, h[b], b, c, n, at);
}

// h = h - c dt * curl E and then E = ca * E + cb * curl h, at one point.
template <typename Real>
HOST_DEVICE inline void update_h_and_e(const View<Real>& old, const View<Real>& out, int i, int j,
                                       int k) {
    const int at[3] = {i, j, k};
    const int n = i * old.stride[0] + j * old.stride[1] + k;
    Real h[3];
    new_h_of_point(old, out, n, at, h);
    UNROLL
    for (int a = 0; a < 3; ++a) {
        const Real curl = curl_of_new_h(old, out, h, a, n, at);
        out.e[a][n] = old.ca[a][n] * old.e[a][n] + old.cb[a][n] * curl;
    }
}

// The same, with ca and cb from the material table.
template <typename Real>
HOST_DEVICE inline void update_h_and_e(const View<Real>& old, const View<Real>& out,
                                       const MaterialView<Real>& table, int i, int j, int k) {
    const int at[3] = {i, j, k};
    const int n = i * old.stride[0] + j * old.stride[1] + k;
    Real h[3];
    new_h_of_point(old, out, n, at, h);
    UNROLL
    for (int a = 0; a < 3; ++a) {
        const Real curl = curl_of_new_h(old, out, h, a, n, at);
        const Material<Real> material = table.materials[table.numbers[a][n]];
        out.e[a][n] = material.ca * old.e[a][n] + material.cb * curl;
    }
}

}  // namespace pcbfield
