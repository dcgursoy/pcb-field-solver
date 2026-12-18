// FDTD solvers in C++: one on the CPU, one on the GPU. Both take the same description of the problem,
// which Python computes (src/pcbfield/fdtd_model.py), and use the same update equations
// (fdtd_update.h). Plain C++, so the Python bindings do not need nvcc.
//
// Components and axes are numbered x = 0, y = 1, z = 2. Grid point (i, j, k) is entry
// (i * ny + j) * nz + k of every field array, so neighbors along z are next to each other in memory.
// That is the layout of a Problem and of what a solver hands back. With the option pad_rows, the
// solver itself keeps rows that are longer than nz.
#pragma once

#include <array>
#include <cstddef>
#include <cstdint>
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

// One of the different pairs (ca, cb) that occur in a problem. There are more of them than real
// materials: edges between two materials have an average of both, and in double the averages of equal
// materials can differ in their last bits.
template <typename Real>
struct Material {
    Real ca;
    Real cb;
};

template <typename Real>
struct Problem {
    std::array<int, 3> size;       // grid points per axis
    std::array<int, 3> pml_cells;  // thickness of the absorbing layers at the ends of each axis
    Real c_dt;                     // speed of light times the time step
    std::array<std::vector<Real>, 3> ca, cb;  // E = ca * E + cb * curl h
    // The same once more, for solvers with the option material_table: all different pairs, and for each
    // E component which of them every grid point has. Empty until it is needed.
    std::vector<Material<Real>> materials;
    std::array<std::vector<std::uint8_t>, 3> material_numbers;
    std::array<AxisTable<Real>, 3> e_axis;    // derivatives of E, between the grid lines
    std::array<AxisTable<Real>, 3> h_axis;    // derivatives of h, on the grid lines
    std::vector<PointSource<Real>> sources;
    std::vector<Probe> probes;
};

// Memory that the arrays of a solver take, by what they hold.
struct DeviceBytes {
    std::size_t fields = 0;        // E and h
    std::size_t coefficients = 0;  // ca, cb or the material table, and the tables of the axes
    std::size_t psi = 0;           // E and h in the absorbing layers
    std::size_t sources = 0;       // points and weights; the GPU never holds the waveform
    std::size_t probes = 0;        // points
    std::size_t records = 0;       // values at the probes during the last run
};

// Variants of the GPU solver. The defaults are the plain version, which the others are measured
// against. The first four only choose how the kernels are launched. They do not change the results, not
// even in the last bit.
struct CudaOptions {
    // Points along z and y that one block of threads updates. Along x it is always one point.
    int block_z = 32;
    int block_y = 4;
    // Update h and then E on this many planes along x at a time, so that the kernel for E can find its
    // inputs in the cache. 0 means all planes at once.
    int slab = 0;
    // Record all probes with one launch per time step instead of one launch per probe.
    bool join_probes = false;
    // Take ca and cb from the material table in place of six arrays. The kernel for E then reads 3 in
    // place of 24 bytes per point in single. It is another kernel, in which nvcc fuses other
    // multiplications and additions, so the last bits may differ.
    bool material_table = false;
    // Keep the six arrays ca and cb in single, the fields and the arithmetic in double. The kernel for
    // E then reads 24 in place of 48 bytes of them per point. Rounding ca and cb changes the results far
    // more than the rounding of double does. Only for problems in double and without the material table.
    bool mixed_precision = false;
    // Copy E of each block into shared memory before the differences for h are taken. Only for blocks of
    // 32 x 8 points, and to be compared with the plain version on such blocks. Again another kernel, so
    // the last bits may differ. No other option changes what it does.
    bool shared_memory = false;
    // Leave room at the end of each row along z, so that every row starts on a multiple of
    // ROW_MULTIPLE points in memory. The kernels are the same, and so are the results. Only the arrays
    // of the grid are padded, not those of psi, which the kernels index without the strides.
    bool pad_rows = false;
    // Update h and then E of a point in one kernel, out of place: it reads the fields and the psi of E
    // of one copy and writes another. Each thread computes again the six values of h before its point
    // that its E needs. The kernel reads 18 in place of 24 values per point and takes twice the memory
    // for E, h and the psi of E. Another kernel again, so the last bits may differ. Not with
    // mixed_precision, shared_memory or slab.
    bool one_kernel = false;
};

constexpr int ROW_MULTIPLE = 32;  // points: one warp, and 128 B in single

// One launch of the kernel for h and then of the one for E, on some planes along x.
struct Launch {
    int first;                 // the first plane
    std::array<int, 3> grid;   // blocks along z, y and x; a block has one plane, so grid[2] planes
    std::array<int, 3> block;  // points of a block along z, y and x
};

// The launches of one time step, in order, for a grid with this many points per axis. Needs no GPU.
// Throws std::invalid_argument if an option has an impossible value.
std::vector<Launch> make_launches(const std::array<int, 3>& size, const CudaOptions& options);

template <typename Real>
class Fdtd {
public:
    virtual ~Fdtd() = default;
    virtual void run(int steps) = 0;
    virtual std::vector<Real> field(int field) const = 0;
    virtual void set_field(int field, const std::vector<Real>& values) = 0;
    // Values at the points of a probe during the last run, one row of points per time step.
    virtual std::vector<Real> samples(int probe) const = 0;
    // Counted from the lengths of the arrays, in the memory of the CPU or the GPU.
    virtual DeviceBytes device_bytes() const = 0;
    // What the solver launches in every step to update the fields, so that a test or a benchmark can
    // check that it got the options it asked for. Their results are the same. The CPU solver has no
    // launches.
    virtual std::vector<Launch> launches() const { return {}; }
    // How many launches recorded the probes during the last run, for the same reason.
    virtual std::size_t probe_launches() const { return 0; }
    // How many pairs the material table of the solver has, 0 if it uses the arrays ca and cb.
    virtual std::size_t materials() const = 0;
    // Whether the solver keeps ca and cb in single.
    virtual bool mixed_precision() const = 0;
    // Whether the solver uses shared memory to update h. The CPU has none.
    virtual bool shared_memory() const { return false; }
    // Whether the rows of its arrays are padded, see CudaOptions.
    virtual bool pad_rows() const = 0;
    // Whether it updates h and E in one kernel, see CudaOptions.
    virtual bool one_kernel() const = 0;
};

// The solver copies what it needs, so one problem can be used for several solvers. Real is float or
// double. Both throw std::invalid_argument if the material table is asked for and the problem has none,
// and if mixed precision is asked for together with the table or for a problem in single. The CUDA
// version also throws it if an option has an impossible value, and std::runtime_error if a CUDA call
// fails. The CPU solver has those options of CudaOptions that change the arrays, not the launches.
template <typename Real>
std::unique_ptr<Fdtd<Real>> make_cpu_fdtd(const Problem<Real>& problem, bool material_table,
                                          bool mixed_precision, bool pad_rows, bool one_kernel);
template <typename Real>
std::unique_ptr<Fdtd<Real>> make_cuda_fdtd(const Problem<Real>& problem, const CudaOptions& options);

// Memory of the GPU that nobody has allocated. Its change when a solver is made is what the solver
// really takes. That may be more than device_bytes if the driver hands out memory in larger pieces.
std::size_t free_device_bytes();

}  // namespace pcbfield
