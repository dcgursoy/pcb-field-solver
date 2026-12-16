// FDTD on the GPU. This is the plain version: one kernel per field update, one thread per grid point.
#include <algorithm>

#include "device.h"
#include "fdtd.h"
#include "fdtd_storage.h"
#include "fdtd_update.h"

namespace pcbfield {
namespace {

// Threads of a block are neighbors along z, the axis along which grid points are neighbors in memory.
const dim3 kBlock(32, 4, 1);  // points along z, y, x

int blocks(int points, unsigned per_block) {
    return (points + static_cast<int>(per_block) - 1) / static_cast<int>(per_block);  // rounded up
}

}  // namespace

template <typename Real>
__global__ void update_h_kernel(View<Real> v) {
    const int k = blockIdx.x * blockDim.x + threadIdx.x;
    const int j = blockIdx.y * blockDim.y + threadIdx.y;
    const int i = blockIdx.z * blockDim.z + threadIdx.z;
    if (i < v.size[0] && j < v.size[1] && k < v.size[2]) {
        update_h(v, i, j, k);
    }
}

template <typename Real>
__global__ void update_e_kernel(View<Real> v) {
    const int k = blockIdx.x * blockDim.x + threadIdx.x;
    const int j = blockIdx.y * blockDim.y + threadIdx.y;
    const int i = blockIdx.z * blockDim.z + threadIdx.z;
    if (i < v.size[0] && j < v.size[1] && k < v.size[2]) {
        update_e(v, i, j, k);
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

namespace {

template <typename Real>
class CudaFdtd : public Fdtd<Real> {
public:
    explicit CudaFdtd(const Problem<Real>& problem) : storage_(problem) {
        for (const PointSource<Real>& s : problem.sources) {
            sources_.push_back(std::make_unique<DeviceSource>(s));
        }
        for (const Probe& p : problem.probes) {
            probes_.push_back(std::make_unique<DeviceProbe>(p));
        }
    }

    void run(int steps) override {
        for (auto& probe : probes_) {
            const std::size_t count = probe->index.size() * static_cast<std::size_t>(steps);
            probe->samples = std::make_unique<DeviceArray<Real>>(count);
        }
        // Launches only queue a kernel; the GPU runs them one after another, in this order.
        const View<Real> v = storage_.view();
        const dim3 grid(blocks(v.size[2], kBlock.x), blocks(v.size[1], kBlock.y),
                        blocks(v.size[0], kBlock.z));
        for (int s = 0; s < steps; ++s) {
            update_h_kernel<<<grid, kBlock>>>(v);
            check(cudaGetLastError(), "launching update_h_kernel");
            update_e_kernel<<<grid, kBlock>>>(v);
            check(cudaGetLastError(), "launching update_e_kernel");
            apply_sources();
            record_probes(s);
            ++step_;
        }
        check(cudaDeviceSynchronize(), "running the FDTD kernels");
    }

    std::vector<Real> field(int field) const override {
        return download(storage_.field(field), storage_.points());
    }

    void set_field(int field, const std::vector<Real>& values) override {
        check(cudaMemcpy(storage_.field(field), values.data(), values.size() * sizeof(Real),
                         cudaMemcpyHostToDevice),
              "copying a field to the GPU");
    }

    std::vector<Real> samples(int probe) const override {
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
        return bytes;
    }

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
        }
    }

    static std::vector<Real> download(const Real* data, std::size_t count) {
        std::vector<Real> values(count);
        check(cudaMemcpy(values.data(), data, count * sizeof(Real), cudaMemcpyDeviceToHost),
              "copying from the GPU");
        return values;
    }

    Storage<Real, DeviceArray> storage_;
    std::vector<std::unique_ptr<DeviceSource>> sources_;
    std::vector<std::unique_ptr<DeviceProbe>> probes_;
    std::size_t step_ = 0;
};

}  // namespace

template <typename Real>
std::unique_ptr<Fdtd<Real>> make_cuda_fdtd(const Problem<Real>& problem) {
    return std::make_unique<CudaFdtd<Real>>(problem);
}
template std::unique_ptr<Fdtd<float>> make_cuda_fdtd(const Problem<float>&);
template std::unique_ptr<Fdtd<double>> make_cuda_fdtd(const Problem<double>&);

std::size_t free_device_bytes() {
    std::size_t free_bytes = 0;
    std::size_t total_bytes = 0;
    check(cudaMemGetInfo(&free_bytes, &total_bytes), "cudaMemGetInfo");
    return free_bytes;
}

}  // namespace pcbfield
