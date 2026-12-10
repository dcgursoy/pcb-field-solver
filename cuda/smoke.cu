#include "smoke.h"

#include <cuda_runtime.h>

#include <stdexcept>

namespace pcbfield {
namespace {

void check(cudaError_t status, const char* what) {
    if (status != cudaSuccess) {
        cudaGetLastError();  // clear the stored error, or the next launch would report it again
        throw std::runtime_error(std::string(what) + ": " + cudaGetErrorName(status) + " (" +
                                 cudaGetErrorString(status) + ")");
    }
}

// Device memory that is freed when it goes out of scope, also when check() throws.
class DeviceArray {
public:
    explicit DeviceArray(std::size_t bytes) { check(cudaMalloc(&data_, bytes), "cudaMalloc"); }
    ~DeviceArray() { cudaFree(data_); }
    DeviceArray(const DeviceArray&) = delete;
    DeviceArray& operator=(const DeviceArray&) = delete;

    std::int32_t* get() const { return static_cast<std::int32_t*>(data_); }

private:
    void* data_ = nullptr;
};

}  // namespace

__global__ void empty_kernel() {}

__global__ void fill_index_kernel(std::int32_t* out, unsigned n) {
    const unsigned i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i < n) {  // the last block usually has threads past the end of the array
        out[i] = static_cast<std::int32_t>(i);
    }
}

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
    const std::size_t bytes = size * sizeof(std::int32_t);

    DeviceArray device(bytes);
    fill_index_kernel<<<blocks, threads_per_block>>>(device.get(), size);
    check(cudaGetLastError(), "launching fill_index_kernel");
    check(cudaDeviceSynchronize(), "running fill_index_kernel");
    check(cudaMemcpy(host_out, device.get(), bytes, cudaMemcpyDeviceToHost), "cudaMemcpy");
}

}  // namespace pcbfield
