// Smoke test for the CUDA toolchain: the smallest calls that show a kernel can be launched and
// that data comes back from the GPU. Also the triad, a kernel for measuring the bandwidth of the
// memory. Plain C++, so the bindings do not need nvcc.
#pragma once

#include <cstdint>
#include <memory>
#include <string>
#include <vector>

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

// The kernel a[i] = b[i] + s * c[i] on arrays of n floats. Each launch has to read 8 n bytes and
// write 4 n bytes, and computes almost nothing. So on arrays much larger than the caches its time
// gives the bandwidth that a simple kernel reaches, and its known bytes show how far the counters
// of the profiler can be trusted.
class Triad {
public:
    virtual ~Triad() = default;
    // Launches the kernel this many times and waits for the last one. After each launch a and c
    // change places. The next one then reads the result as its c, so values() shows how often the
    // kernel ran.
    virtual void run(int launches) = 0;
    // The result of the last launch, or the c it was made with if there was none.
    virtual std::vector<float> values() const = 0;
};

// Copies b and c to the GPU. Throws std::invalid_argument if they are empty or differ in length.
// For many launches s should lie between -1 and 1, or the values grow without limit.
std::unique_ptr<Triad> make_triad(const std::vector<float>& b, const std::vector<float>& c, float s);

}  // namespace pcbfield
