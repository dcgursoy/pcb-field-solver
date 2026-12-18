// FDTD on the GPU: one kernel per field update, one thread per grid point. CudaOptions choose how the
// work is split into launches and blocks, where the kernel for E finds ca and cb, where the kernel for
// h finds E, how the arrays are laid out, and whether one kernel updates both. The defaults are the
// plain version.
#include <algorithm>
#include <stdexcept>

#include "device.h"
#include "fdtd.h"
#include "fdtd_storage.h"
#include "fdtd_update.h"

namespace pcbfield {
namespace {

int blocks(int points, int per_block) {
    return (points + per_block - 1) / per_block;  // rounded up
}

dim3 to_dim3(const std::array<int, 3>& n) { return dim3(n[0], n[1], n[2]); }

// The points of all probes, one probe after the other.
struct JoinedPoints {
    std::vector<int> field;  // of each point
    std::vector<int> index;
    std::vector<std::size_t> first;  // the first point of each probe, then the number of all points
};

JoinedPoints join(const std::vector<Probe>& probes) {
    JoinedPoints points;
    for (const Probe& probe : probes) {
        points.first.push_back(points.index.size());
        points.index.insert(points.index.end(), probe.index.begin(), probe.index.end());
        points.field.resize(points.index.size(), probe.field);
    }
    points.first.push_back(points.index.size());
    return points;
}

}  // namespace

// All update kernels start at the plane `first` and go on for as many planes as there are blocks along
// x. The x of a thread is z of the grid: by default the 32 threads that run together are neighbors along
// z, so the values they load are neighbors in memory.
template <typename Real>
__global__ void update_h_kernel(View<Real> v, int first) {
    const int k = blockIdx.x * blockDim.x + threadIdx.x;
    const int j = blockIdx.y * blockDim.y + threadIdx.y;
    const int i = first + blockIdx.z * blockDim.z + threadIdx.z;
    if (i < v.size[0] && j < v.size[1] && k < v.size[2]) {
        update_h(v, i, j, k);
    }
}

// The blocks of update_h_shared_kernel. The compiler has to know the size of an array in shared memory.
constexpr int SHARED_BLOCK_Z = 32;
constexpr int SHARED_BLOCK_Y = 8;

// Ex, Ey and Ez at the points of a block, then one more row and column: the next points along y and z,
// which belong to other blocks.
template <typename Real>
using Tile = Real[3][SHARED_BLOCK_Y + 1][SHARED_BLOCK_Z + 1];

// The same as derivative_of_e in fdtd_update.h, but with E from the tile. Only the next point along x
// is not in there, because a block has one plane.
template <typename Real>
__device__ Real derivative_of_tile(const View<Real>& v, const Tile<Real>& tile, int component,
                                   int axis, int n, const int (&at)[3]) {
    if (at[axis] == v.size[axis] - 1) {
        return 0;  // there is no next point
    }
    const int y = threadIdx.y;
    const int z = threadIdx.x;
    Real next;
    if (axis == 0) {
        next = v.e[component][n + v.stride[0]];
    } else if (axis == 1) {
        next = tile[component][y + 1][z];
    } else {
        next = tile[component][y][z + 1];
    }
    const Real difference = next - tile[component][y][z];
    return to_derivative(difference, v, v.e_axis[axis], v.psi_e[component][axis], axis, at);
}

// Takes the place of update_h_kernel with the option shared_memory. There, up to three threads load the
// same value of E: the one at its point and those at the points before it. Here the threads of a block
// first copy E into shared memory, which all of them can read, and wait for each other. So most values
// are loaded once per block.
template <typename Real>
__global__ void update_h_shared_kernel(View<Real> v, int first) {
    __shared__ Tile<Real> tile;
    const int y = threadIdx.y;
    const int z = threadIdx.x;
    const int k = blockIdx.x * blockDim.x + z;
    const int j = blockIdx.y * blockDim.y + y;
    const int i = first + blockIdx.z * blockDim.z + threadIdx.z;
    const int n = i * v.stride[0] + j * v.stride[1] + k;
    const bool inside = i < v.size[0] && j < v.size[1] && k < v.size[2];
    if (inside) {
        // The last threads along y and z also copy the points after the block, if the grid has any. No
        // equation has the derivative of Ey along y or of Ez along z, so these are left out.
        const bool copy_next_y = y == SHARED_BLOCK_Y - 1 && j + 1 < v.size[1];
        const bool copy_next_z = z == SHARED_BLOCK_Z - 1 && k + 1 < v.size[2];
        for (int f = 0; f < 3; ++f) {
            tile[f][y][z] = v.e[f][n];
            if (copy_next_y && f != 1) {
                tile[f][y + 1][z] = v.e[f][n + v.stride[1]];
            }
            if (copy_next_z && f != 2) {
                tile[f][y][z + 1] = v.e[f][n + 1];
            }
        }
    }
    __syncthreads();  // all threads of the block get here, also those outside of the grid
    if (inside) {
        const int at[3] = {i, j, k};
        for (int a = 0; a < 3; ++a) {  // as in update_h
            const int b = (a + 1) % 3;
            const int c = (a + 2) % 3;
            const Real curl = derivative_of_tile(v, tile, c, b, n, at) -
                              derivative_of_tile(v, tile, b, c, n, at);
            v.h[a][n] -= v.c_dt * curl;
        }
    }
}

template <typename Real>
__global__ void update_e_kernel(View<Real> v, int first) {
    const int k = blockIdx.x * blockDim.x + threadIdx.x;
    const int j = blockIdx.y * blockDim.y + threadIdx.y;
    const int i = first + blockIdx.z * blockDim.z + threadIdx.z;
    if (i < v.size[0] && j < v.size[1] && k < v.size[2]) {
        update_e(v, i, j, k);
    }
}

// Takes the place of update_e_kernel if ca and cb come from the material table. It is a kernel of its
// own and not a branch in the plain one, so that the plain one stays the baseline that it was.
template <typename Real>
__global__ void update_e_table_kernel(View<Real> v, MaterialView<Real> table, int first) {
    const int k = blockIdx.x * blockDim.x + threadIdx.x;
    const int j = blockIdx.y * blockDim.y + threadIdx.y;
    const int i = first + blockIdx.z * blockDim.z + threadIdx.z;
    if (i < v.size[0] && j < v.size[1] && k < v.size[2]) {
        update_e(v, table, i, j, k);
    }
}

// Takes the place of update_e_kernel if ca and cb are in single and the fields in double. Again a kernel
// of its own, and its name tells the profiler which one ran. A template only because CudaFdtd is one:
// with fields in single it is compiled but never launched.
template <typename Real>
__global__ void update_e_mixed_kernel(View<Real> v, SingleCoefficients coefficients, int first) {
    const int k = blockIdx.x * blockDim.x + threadIdx.x;
    const int j = blockIdx.y * blockDim.y + threadIdx.y;
    const int i = first + blockIdx.z * blockDim.z + threadIdx.z;
    if (i < v.size[0] && j < v.size[1] && k < v.size[2]) {
        update_e(v, coefficients, i, j, k);
    }
}

// Takes the place of update_h_kernel and update_e_kernel with the option one_kernel. It reads the
// fields of `old` and writes those of `out`, so its threads never wait for each other.
template <typename Real>
__global__ void update_h_and_e_kernel(View<Real> old, View<Real> out, int first) {
    const int k = blockIdx.x * blockDim.x + threadIdx.x;
    const int j = blockIdx.y * blockDim.y + threadIdx.y;
    const int i = first + blockIdx.z * blockDim.z + threadIdx.z;
    if (i < old.size[0] && j < old.size[1] && k < old.size[2]) {
        update_h_and_e(old, out, i, j, k);
    }
}

// The same with ca and cb from the material table.
template <typename Real>
__global__ void update_h_and_e_table_kernel(View<Real> old, View<Real> out, MaterialView<Real> table,
                                            int first) {
    const int k = blockIdx.x * blockDim.x + threadIdx.x;
    const int j = blockIdx.y * blockDim.y + threadIdx.y;
    const int i = first + blockIdx.z * blockDim.z + threadIdx.z;
    if (i < old.size[0] && j < old.size[1] && k < old.size[2]) {
        update_h_and_e(old, out, table, i, j, k);
    }
}

template <typename Real>
__global__ void add_source_kernel(Real* e, const int* index, const Real* weights, int count,
                                  Real amplitude) {
    const int p = blockIdx.x * blockDim.x + threadIdx.x;
    if (p < count) {
        e[index[p]] += weights[p] * amplitude;
    }
}

template <typename Real>
__global__ void record_kernel(const Real* field, const int* index, int count, Real* samples) {
    const int p = blockIdx.x * blockDim.x + threadIdx.x;
    if (p < count) {
        samples[p] = field[index[p]];
    }
}

// Pointers to E and h, numbered as in Probe.
template <typename Real>
struct FieldPointers {
    const Real* numbered[6];
};

// Does the same for points of different fields: field[p] is the number of the field of point p.
template <typename Real>
__global__ void record_joined_kernel(FieldPointers<Real> fields, const int* field, const int* index,
                                     int count, Real* samples) {
    const int p = blockIdx.x * blockDim.x + threadIdx.x;
    if (p < count) {
        samples[p] = fields.numbered[field[p]][index[p]];
    }
}

namespace {

template <typename Real>
class CudaFdtd : public Fdtd<Real> {
public:
    CudaFdtd(const Problem<Real>& problem, const CudaOptions& options)
        : launches_(make_launches(problem.size, options)),
          shared_memory_(options.shared_memory),
          storage_(problem, options) {
        // The points of sources and probes, in the arrays of the storage.
        for (PointSource<Real> s : problem.sources) {
            s.index = storage_.indices(s.index);
            sources_.push_back(std::make_unique<DeviceSource>(s));
        }
        std::vector<Probe> probes = problem.probes;
        for (Probe& p : probes) {
            p.index = storage_.indices(p.index);
        }
        if (options.join_probes && !probes.empty()) {
            joined_ = std::make_unique<JoinedProbes>(join(probes));
        } else {
            for (const Probe& p : probes) {
                probes_.push_back(std::make_unique<DeviceProbe>(p));
            }
        }
    }

    void run(int steps) override {
        for (auto& probe : probes_) {
            const std::size_t count = probe->index.size() * static_cast<std::size_t>(steps);
            probe->samples = std::make_unique<DeviceArray<Real>>(count);
        }
        if (joined_) {
            const std::size_t count = joined_->index.size() * static_cast<std::size_t>(steps);
            joined_->samples = std::make_unique<DeviceArray<Real>>(count);
            joined_->downloaded.clear();
        }
        probe_launches_ = 0;
        // Launches only queue a kernel; the GPU runs them one after another, in this order.
        for (int s = 0; s < steps; ++s) {
            update_fields();
            apply_sources();
            if (joined_) {
                record_joined_probes(s);
            } else {
                record_probes(s);
            }
            ++step_;
        }
        check(cudaDeviceSynchronize(), "running the FDTD kernels");
    }

    std::vector<Real> field(int field) const override {
        return storage_.unpadded(download(storage_.field(field), storage_.values()));
    }

    void set_field(int field, const std::vector<Real>& values) override {
        const std::vector<Real> padded = storage_.padded(values);
        check(cudaMemcpy(storage_.field(field), padded.data(), padded.size() * sizeof(Real),
                         cudaMemcpyHostToDevice),
              "copying a field to the GPU");
    }

    std::vector<Real> samples(int probe) const override {
        if (joined_) {
            return joined_samples(probe);
        }
        const auto& samples = probes_.at(probe)->samples;
        return samples ? download(samples->data(), samples->size()) : std::vector<Real>();
    }

    DeviceBytes device_bytes() const override {
        DeviceBytes bytes = storage_.bytes();
        for (const auto& source : sources_) {
            bytes.sources += bytes_of(source->index) + bytes_of(source->weights);
        }
        for (const auto& probe : probes_) {
            bytes.probes += bytes_of(probe->index);
            if (probe->samples) {  // there are none before the first run
                bytes.records += bytes_of(*probe->samples);
            }
        }
        if (joined_) {
            bytes.probes += bytes_of(joined_->field) + bytes_of(joined_->index);
            if (joined_->samples) {
                bytes.records += bytes_of(*joined_->samples);
            }
        }
        return bytes;
    }

    std::vector<Launch> launches() const override { return launches_; }
    std::size_t probe_launches() const override { return probe_launches_; }
    std::size_t materials() const override { return storage_.materials(); }
    bool mixed_precision() const override { return storage_.mixed_precision(); }
    bool shared_memory() const override { return shared_memory_; }
    bool pad_rows() const override { return storage_.pad_rows(); }
    bool one_kernel() const override { return storage_.one_kernel(); }

private:
    struct DeviceSource {
        explicit DeviceSource(const PointSource<Real>& s)
            : component(s.component), index(s.index), weights(s.weights), waveform(s.waveform) {}
        int component;
        DeviceArray<int> index;
        DeviceArray<Real> weights;
        std::vector<Real> waveform;  // stays on the CPU, which passes one value per launch
    };
    struct DeviceProbe {
        explicit DeviceProbe(const Probe& p) : field(p.field), index(p.index) {}
        int field;
        DeviceArray<int> index;
        std::unique_ptr<DeviceArray<Real>> samples;
    };
    struct JoinedProbes {
        explicit JoinedProbes(const JoinedPoints& points)
            : first(points.first), field(points.field), index(points.index) {}
        std::vector<std::size_t> first;
        DeviceArray<int> field;
        DeviceArray<int> index;
        std::unique_ptr<DeviceArray<Real>> samples;  // one row with all points per time step
        std::vector<Real> downloaded;  // copy of the samples on the CPU, empty until it is needed
    };

    void update_fields() {
        if (storage_.one_kernel()) {
            update_in_one_kernel();
            return;
        }
        const View<Real> v = storage_.view();
        for (const Launch& launch : launches_) {
            const dim3 grid = to_dim3(launch.grid);
            const dim3 block = to_dim3(launch.block);
            if (shared_memory_) {
                update_h_shared_kernel<<<grid, block>>>(v, launch.first);
            } else {
                update_h_kernel<<<grid, block>>>(v, launch.first);
            }
            check(cudaGetLastError(), "launching the kernel for h");
            if (storage_.materials() > 0) {
                update_e_table_kernel<<<grid, block>>>(v, storage_.table(), launch.first);
            } else if (storage_.mixed_precision()) {
                update_e_mixed_kernel<<<grid, block>>>(v, storage_.single(), launch.first);
            } else {
                update_e_kernel<<<grid, block>>>(v, launch.first);
            }
            check(cudaGetLastError(), "launching the kernel for E");
        }
    }

    void update_in_one_kernel() {
        const View<Real> old = storage_.view();
        const View<Real> out = storage_.next();
        for (const Launch& launch : launches_) {  // one, since slabs are refused
            const dim3 grid = to_dim3(launch.grid);
            const dim3 block = to_dim3(launch.block);
            if (storage_.materials() > 0) {
                update_h_and_e_table_kernel<<<grid, block>>>(old, out, storage_.table(), launch.first);
            } else {
                update_h_and_e_kernel<<<grid, block>>>(old, out, launch.first);
            }
            check(cudaGetLastError(), "launching the kernel for h and E");
        }
        storage_.swap();  // for the sources, the probes and the next step
    }

    void apply_sources() {
        for (const auto& s : sources_) {
            if (step_ < s->waveform.size()) {
                const int count = static_cast<int>(s->index.size());
                add_source_kernel<<<blocks(count, 128), 128>>>(
                    storage_.field(s->component), s->index.data(), s->weights.data(), count,
                    s->waveform[step_]);
                check(cudaGetLastError(), "launching add_source_kernel");
            }
        }
    }

    void record_probes(int step_of_run) {
        for (const auto& p : probes_) {
            const int count = static_cast<int>(p->index.size());
            Real* row = p->samples->data() + static_cast<std::size_t>(step_of_run) * count;
            record_kernel<<<blocks(count, 128), 128>>>(
                static_cast<const Real*>(storage_.field(p->field)), p->index.data(), count, row);
            check(cudaGetLastError(), "launching record_kernel");
            ++probe_launches_;
        }
    }

    void record_joined_probes(int step_of_run) {
        FieldPointers<Real> fields;
        for (int number = 0; number < 6; ++number) {
            fields.numbered[number] = storage_.field(number);
        }
        const int count = static_cast<int>(joined_->index.size());
        Real* row = joined_->samples->data() + static_cast<std::size_t>(step_of_run) * count;
        record_joined_kernel<<<blocks(count, 128), 128>>>(fields, joined_->field.data(),
                                                          joined_->index.data(), count, row);
        check(cudaGetLastError(), "launching record_joined_kernel");
        ++probe_launches_;
    }

    // Picks the columns of one probe. Python asks for one probe after the other, so the samples are
    // copied from the GPU only for the first one.
    std::vector<Real> joined_samples(int probe) const {
        const std::size_t begin = joined_->first.at(probe);
        const std::size_t end = joined_->first.at(probe + 1);
        std::vector<Real>& all = joined_->downloaded;
        if (joined_->samples && all.empty()) {
            all = download(joined_->samples->data(), joined_->samples->size());
        }
        std::vector<Real> values;
        for (std::size_t row = 0; row < all.size(); row += joined_->index.size()) {
            values.insert(values.end(), all.begin() + row + begin, all.begin() + row + end);
        }
        return values;
    }

    static std::vector<Real> download(const Real* data, std::size_t count) {
        std::vector<Real> values(count);
        check(cudaMemcpy(values.data(), data, count * sizeof(Real), cudaMemcpyDeviceToHost),
              "copying from the GPU");
        return values;
    }

    std::vector<Launch> launches_;  // before the storage, so that a wrong option costs no memory
    const bool shared_memory_;
    Storage<Real, DeviceArray> storage_;
    std::vector<std::unique_ptr<DeviceSource>> sources_;
    std::vector<std::unique_ptr<DeviceProbe>> probes_;  // empty if they are joined
    std::unique_ptr<JoinedProbes> joined_;              // null if they are not
    std::size_t probe_launches_ = 0;
    std::size_t step_ = 0;
};

}  // namespace

std::vector<Launch> make_launches(const std::array<int, 3>& size, const CudaOptions& options) {
    // CUDA allows 1024 threads per block. Looking at z and y alone first keeps the product small.
    const int z = options.block_z;
    const int y = options.block_y;
    if (z < 1 || y < 1 || z > 1024 || y > 1024 || z * y > 1024) {
        throw std::invalid_argument("a block must have 1 to 1024 points");
    }
    if (options.shared_memory && (z != SHARED_BLOCK_Z || y != SHARED_BLOCK_Y)) {
        throw std::invalid_argument("shared_memory needs block_z=32 and block_y=8");
    }
    if (options.slab < 0) {
        throw std::invalid_argument("slab must not be negative");
    }
    if (options.one_kernel && options.shared_memory) {
        throw std::invalid_argument(
            "one_kernel and shared_memory exclude each other: both replace the kernel for h");
    }
    if (options.one_kernel && options.slab > 0) {
        throw std::invalid_argument(
            "one_kernel takes no slabs: there is no second kernel that could find its inputs in the "
            "cache");
    }
    // One slab after the other, in the direction of x. The new h of a point needs the old E there and
    // at the next points, the new E needs the new h there and at the points before. So in this order,
    // and with h before E, each update finds the same values as if all planes were updated at once.
    const int nx = size[0];
    const int slab = options.slab > 0 ? options.slab : nx;
    std::vector<Launch> launches;
    for (int first = 0; first < nx; first += slab) {
        const int planes = std::min(slab, nx - first);
        launches.push_back({first, {blocks(size[2], z), blocks(size[1], y), planes}, {z, y, 1}});
    }
    return launches;
}

template <typename Real>
std::unique_ptr<Fdtd<Real>> make_cuda_fdtd(const Problem<Real>& problem,
                                           const CudaOptions& options) {
    return std::make_unique<CudaFdtd<Real>>(problem, options);
}
template std::unique_ptr<Fdtd<float>> make_cuda_fdtd(const Problem<float>&, const CudaOptions&);
template std::unique_ptr<Fdtd<double>> make_cuda_fdtd(const Problem<double>&, const CudaOptions&);

std::size_t free_device_bytes() {
    std::size_t free_bytes = 0;
    std::size_t total_bytes = 0;
    check(cudaMemGetInfo(&free_bytes, &total_bytes), "cudaMemGetInfo");
    return free_bytes;
}

}  // namespace pcbfield
