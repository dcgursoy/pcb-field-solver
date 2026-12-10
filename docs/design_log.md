# Design log

Decisions (D), validation results (V) and bugs (B), each numbered in the order they came up.

## Phase 0: setup

### D-001: CUDA code is compiled on the laptop and run on Google Colab (2026-12-09)

The development laptop has an Intel Arc 140V and no NVIDIA GPU, so it can compile CUDA code but not
run it. Considered:

- **Google Colab, free Tesla T4 (chosen).** Its image includes the CUDA toolkit and Nsight Compute.
  The costs: each run is started by hand in a notebook, sessions are limited, and a GPU is not always
  available.
- **A rented GPU machine.** More convenient, but paid by the hour. Remains the fallback for the
  profiling in Phase 5 if Colab does not allow it.
- **SYCL on the Arc GPU.** Runs locally. Rejected because the project is meant to be a CUDA project,
  and because an integrated GPU shares its memory with the CPU, which is expected to limit the speedup
  of a solver that is bound by memory bandwidth.

Open question: can Nsight Compute read the hardware counters on Colab? One public project reports that
it could on 2026-12-02 ([gpu-kernels](https://github.com/aryansahrawat16/gpu-kernels)).
`scripts/gpu_check.py` tests it for this project.

### D-002: the local toolchain copies Colab's versions (2026-12-09)

Google publishes the package list of the Colab image
([googlecolab/backend-info](https://github.com/googlecolab/backend-info)). On 2026-12-09 it showed
Ubuntu 24.04, Python 3.13.18, nvcc 13.0.88 and Nsight Compute 2025.3.1. The laptop (WSL, Ubuntu 24.04)
and CI use CUDA 13.0 and Python 3.13 as well, so that code which compiles locally should compile there.

The compiler and the runtime library are an 87 MB download, so the full toolkit is not installed. The
laptop also has Nsight Compute: it lists the metrics of a T4 without needing one.

### D-003: the CUDA module is optional, and a required test cannot be skipped (2026-12-09)

The NumPy reference has to work on a machine without nvcc, so the CUDA module is built only when asked
for with `PCBFIELD_CUDA=ON`. Tests that need the module or a GPU are skipped where these are missing.
That makes it possible to pass by skipping, so two variables turn the skips into failures:
`PCBFIELD_CUDA=ON` for the module and `PCBFIELD_REQUIRE_GPU=1` for the GPU. `scripts/check.sh` sets the
first, `scripts/gpu_check.sh` sets both.

### D-004: kernels and Python bindings are compiled separately (2026-12-09)

nvcc compiles the `.cu` files and g++ compiles the pybind11 bindings; they share only plain C++ headers.
nvcc never has to parse pybind11, and the kernels can be called from C++ without Python.

### D-005: the smoke test also moves data (2026-12-09)

An empty kernel shows that a launch works. It does not show that a kernel computes anything or that
results come back. A second kernel writes each element's index into an array, which is copied back and
compared. The array lengths lie around the block size of 256, where too few blocks or a wrong index
would show.

What it does not catch is a kernel that writes past the end of its array: only the array itself is
copied back, and the GPU usually reports no error for a few extra elements. NVIDIA's compute-sanitizer
is made for that. It should be added in Phase 2, when the kernels have boundaries to get wrong.

### B-001: the CUDA module stayed missing after nvcc was installed (2026-12-09)

- **Symptom:** the build first had a third mode, `AUTO`, which built the CUDA module if nvcc was found.
  After a build without nvcc, `uv sync` with nvcc on the `PATH` still gave a package without the module.
- **Cause:** uv reuses a built package until one of the files or variables in `cache-keys` changes.
  Installing a compiler changes none of them, so uv saw nothing to rebuild.
- **Found by:** running all build modes one after another in a copy of the repository.
- **Fix:** `AUTO` was removed. The mode is now always explicit and is itself one of the `cache-keys`.

### B-002: the last cell of the Colab notebook would not have run (2026-12-09)

- **Symptom:** `commit = !git rev-parse --short HEAD` is a `SyntaxError` with IPython 7.34.0 on Python
  3.13, which is what Colab lists. The cell that downloads the results would have failed as a whole.
- **Cause:** that IPython version recognises `name = !command` by how Python's tokenizer reports the
  `!`, and Python 3.12 changed that. A plain `!command` line still works.
- **Found by:** a review before the first Colab run that ran the cells through Colab's IPython version.
- **Fix:** the cell calls git through `subprocess`.

### B-003: one CUDA error would have been reported twice (2026-12-09)

- **Symptom:** after a failed `cudaMalloc`, the next kernel launch would be reported as failed as well,
  even if it was fine.
- **Cause:** the CUDA runtime keeps the last error until `cudaGetLastError` is called. `check()` threw an
  exception for the failed call without clearing it, so the check after the next launch found it.
- **Found by:** the same review, from the CUDA documentation. It has not been reproduced on a GPU.
- **Fix:** `check()` clears the stored error before it throws.

### V-001: checks on the laptop, without a GPU (2026-12-09)

`scripts/check.sh`: the CUDA module compiles for the T4 (sm_75) and loads. 9 tests pass. 7 are skipped,
all because they need a GPU. `scripts/gpu_check.sh` fails on the same machine, as it should.

### V-002: smoke test and profiler on a Colab Tesla T4 (2026-12-09)

`notebooks/colab_gpu_check.ipynb` at commit 74c5174; the output is in `results/phase0_colab_t4/`.

- **Tests:** 15 of 16 pass, among them the 7 that need a GPU. The one skipped test checks the error
  message on a machine without a GPU.
- **Profiler:** Nsight Compute can read the hardware counters on Colab. This settles the open question
  in D-001: Phase 5 needs no rented machine, as long as Colab stays this way.
- **Are the counters believable?** The profiled kernel writes 16,777,216 integers of 4 bytes with 65,536
  blocks of 256 threads, which is 524,288 warps of 32 threads.
  - Instructions: 5,242,880 counted, exactly 10 per warp, as expected of a kernel in which every warp
    does the same work.
  - Bytes written to memory: 74,287,680 counted, against 67,108,864 written by the kernel. The counter is
    10.7 % higher. The cause has not been investigated; it has to be understood before Phase 5 uses this
    counter for conclusions about memory bandwidth.

Phase 0 is complete.
