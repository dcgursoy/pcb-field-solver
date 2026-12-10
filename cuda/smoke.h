// Smoke test for the CUDA toolchain: the smallest calls that show a kernel can be launched and
// that data comes back from the GPU. Plain C++, so the bindings do not need nvcc.
#pragma once

#include <cstdint>
#include <string>

namespace pcbfield {

struct DeviceStatus {
    int count;            // number of usable GPUs, 0 if there are none
    std::string message;  // what the CUDA runtime said, e.g. why the count is 0
};

struct DeviceInfo {
    std::string name;
    int compute_major;  // compute capability, e.g. 7.5 for a Tesla T4
    int compute_minor;
    std::int64_t memory_bytes;
    int driver_version;   // newest CUDA version the driver supports, e.g. 13000 for 13.0
    int runtime_version;  // CUDA version this module was built with, in the same form
};

// Never throws because of a missing GPU or driver.
DeviceStatus device_status();

// The functions below use device 0 and throw std::runtime_error if any CUDA call fails.
DeviceInfo device_info();

// Launches a kernel with an empty body and waits for it.
void run_empty_kernel();

// On the GPU, sets element i of an n-element array to i; then copies the array to host_out.
void fill_index(std::int32_t* host_out, int n);

// Deliberately writes one element past the end of an array. Only for checking that compute-sanitizer
// would find such a mistake in the other kernels; nothing else calls it.
void write_past_the_end();

}  // namespace pcbfield
