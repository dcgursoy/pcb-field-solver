// Helpers for code compiled by nvcc: error checks and device memory.
#pragma once

#include <cuda_runtime.h>

#include <stdexcept>
#include <string>
#include <vector>

namespace pcbfield {

inline void check(cudaError_t status, const char* what) {
    if (status != cudaSuccess) {
        cudaGetLastError();  // clear the stored error, or the next launch would report it again
        throw std::runtime_error(std::string(what) + ": " + cudaGetErrorName(status) + " (" +
                                 cudaGetErrorString(status) + ")");
    }
}

// An array in the memory of the GPU, freed when it goes out of scope, also when check() throws.
template <typename T>
class DeviceArray {
public:
    explicit DeviceArray(std::size_t size) : size_(size) {
        check(cudaMalloc(&data_, size * sizeof(T)), "cudaMalloc");
    }
    explicit DeviceArray(const std::vector<T>& values) : DeviceArray(values.size()) {
        copy_from(values);
    }
    ~DeviceArray() { cudaFree(data_); }
    DeviceArray(const DeviceArray&) = delete;
    DeviceArray& operator=(const DeviceArray&) = delete;

    T* data() const { return data_; }
    std::size_t size() const { return size_; }

    void copy_from(const std::vector<T>& values) {
        const std::size_t bytes = size_ * sizeof(T);
        check(cudaMemcpy(data_, values.data(), bytes, cudaMemcpyHostToDevice), "copy to the GPU");
    }

private:
    T* data_ = nullptr;
    std::size_t size_;
};

}  // namespace pcbfield
