#include "smoke.h"

#include <utility>

#include "device.h"

namespace pcbfield {

__global__ void empty_kernel() {}

__global__ void fill_index_kernel(std::int32_t* out, unsigned n) {
    const unsigned i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i < n) {  // the last block usually has threads past the end of the array
        out[i] = static_cast<std::int32_t>(i);
    }
}

__global__ void write_past_the_end_kernel(std::int32_t* out, int n) { out[n] = 1; }

__global__ void triad_kernel(float* a, const float* b, const float* c, float s, unsigned n) {
    const unsigned i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i < n) {
        a[i] = b[i] + s * c[i];
    }
}

namespace {

class CudaTriad : public Triad {
public:
    CudaTriad(const std::vector<float>& b, const std::vector<float>& c, float s)
        : a_(std::make_unique<DeviceArray<float>>(c.size())),
          b_(b),
          c_(std::make_unique<DeviceArray<float>>(c)),
          s_(s) {}

    void run(int launches) override {
        const unsigned n = static_cast<unsigned>(b_.size());
        const unsigned threads_per_block = 256;
        const unsigned blocks = (n + threads_per_block - 1) / threads_per_block;  // rounded up
        for (int launch = 0; launch < launches; ++launch) {
            triad_kernel<<<blocks, threads_per_block>>>(a_->data(), b_.data(), c_->data(), s_, n);
            check(cudaGetLastError(), "launching triad_kernel");
            std::swap(a_, c_);  // swaps the pointers, copies nothing
        }
        check(cudaDeviceSynchronize(), "running triad_kernel");
    }

    std::vector<float> values() const override {
        std::vector<float> result(c_->size());
        check(cudaMemcpy(result.data(), c_->data(), result.size() * sizeof(float),
                         cudaMemcpyDeviceToHost),
              "copying from the GPU");
        return result;
    }

private:
    std::unique_ptr<DeviceArray<float>> a_;
    DeviceArray<float> b_;
    std::unique_ptr<DeviceArray<float>> c_;
    float s_;
};

}  // namespace

DeviceStatus device_status() {
    int count = 0;
    const cudaError_t status = cudaGetDeviceCount(&count);
    if (status != cudaSuccess) {
        count = 0;
    }
    return {count, std::string(cudaGetErrorName(status)) + ": " + cudaGetErrorString(status)};
}

DeviceInfo device_info() {
    cudaDeviceProp prop;
    check(cudaGetDeviceProperties(&prop, 0), "cudaGetDeviceProperties");
    DeviceInfo info;
    info.name = prop.name;
    info.compute_major = prop.major;
    info.compute_minor = prop.minor;
    info.memory_bytes = static_cast<std::int64_t>(prop.totalGlobalMem);
    check(cudaDriverGetVersion(&info.driver_version), "cudaDriverGetVersion");
    check(cudaRuntimeGetVersion(&info.runtime_version), "cudaRuntimeGetVersion");
    return info;
}

// A launch only queues the kernel. cudaGetLastError reports a launch that was refused;
// cudaDeviceSynchronize waits, and reports a kernel that failed while it ran.
void run_empty_kernel() {
    empty_kernel<<<1, 1>>>();
    check(cudaGetLastError(), "launching empty_kernel");
    check(cudaDeviceSynchronize(), "running empty_kernel");
}

void fill_index(std::int32_t* host_out, int n) {
    if (n < 1) {
        throw std::invalid_argument("n must be at least 1");
    }
    const unsigned size = static_cast<unsigned>(n);
    const unsigned threads_per_block = 256;
    const unsigned blocks = (size + threads_per_block - 1) / threads_per_block;  // rounded up

    DeviceArray<std::int32_t> device(size);
    fill_index_kernel<<<blocks, threads_per_block>>>(device.data(), size);
    check(cudaGetLastError(), "launching fill_index_kernel");
    check(cudaDeviceSynchronize(), "running fill_index_kernel");
    check(cudaMemcpy(host_out, device.data(), size * sizeof(std::int32_t), cudaMemcpyDeviceToHost),
          "cudaMemcpy");
}

void write_past_the_end() {
    DeviceArray<std::int32_t> device(100);
    write_past_the_end_kernel<<<1, 1>>>(device.data(), 100);
    check(cudaGetLastError(), "launching write_past_the_end_kernel");
    check(cudaDeviceSynchronize(), "running write_past_the_end_kernel");
}

std::unique_ptr<Triad> make_triad(const std::vector<float>& b, const std::vector<float>& c,
                                  float s) {
    if (b.empty() || b.size() != c.size()) {
        throw std::invalid_argument("b and c must have the same length, at least 1");
    }
    return std::make_unique<CudaTriad>(b, c, s);
}

}  // namespace pcbfield
