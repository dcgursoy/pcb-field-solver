cmake_minimum_required(VERSION 3.28)
project(pcbfield LANGUAGES NONE)

option(PCBFIELD_CUDA "Build the CUDA module (needs nvcc, but no GPU)" OFF)
option(PCBFIELD_FMAD "Let nvcc fuse a multiplication and an addition into one operation" ON)
option(PCBFIELD_X86_64_V3 "Compile the C++ solver for CPUs with AVX2" OFF)
if(NOT PCBFIELD_CUDA)
  message(STATUS "pcbfield: building without the CUDA module")
  return()
endif()

# sm_75 is the Tesla T4 that Colab provides. It has to be named: the machines that only compile
# have no GPU to detect. Newer GPUs can run the same module, because nvcc also embeds PTX that the
# driver translates when the module is loaded.
if(NOT DEFINED CMAKE_CUDA_ARCHITECTURES)
  set(CMAKE_CUDA_ARCHITECTURES 75)
endif()
enable_language(CXX)
enable_language(CUDA) # stops with an error if there is no working nvcc

set(CMAKE_CXX_STANDARD 17)
set(CMAKE_CXX_STANDARD_REQUIRED ON)
set(CMAKE_CUDA_STANDARD 17)
set(CMAKE_CUDA_STANDARD_REQUIRED ON)

# nvcc compiles the kernels; the host compiler alone compiles the Python bindings. The two meet
# only in plain C++ headers, so nvcc never has to parse pybind11.
add_library(pcbfield_kernels STATIC cuda/smoke.cu cuda/fdtd_cuda.cu)
set_target_properties(pcbfield_kernels PROPERTIES POSITION_INDEPENDENT_CODE ON)
target_compile_options(pcbfield_kernels PRIVATE -Xcompiler=-Wall,-Wextra)
# A fused multiply-add rounds once. Without it the GPU rounds after every operation, as NumPy does, so
# the two should give identical numbers (design log, T31 in D-036).
if(NOT PCBFIELD_FMAD)
  target_compile_options(pcbfield_kernels PRIVATE --fmad=false)
endif()

find_package(OpenMP REQUIRED)
find_package(pybind11 CONFIG REQUIRED)
pybind11_add_module(_cuda cuda/bindings.cpp cuda/fdtd_cpu.cpp)
target_compile_options(_cuda PRIVATE -Wall -Wextra)
# For a trial of these flags (design log, D-036). x86-64-v3 stands for AVX2 and what came with it,
# which includes fused multiply-adds. They are forbidden, or the solver would differ from NumPy.
if(PCBFIELD_X86_64_V3)
  target_compile_options(_cuda PRIVATE -march=x86-64-v3 -ffp-contract=off)
endif()
target_compile_definitions(_cuda PRIVATE # each is 0 or 1
  PCBFIELD_FMAD=$<BOOL:${PCBFIELD_FMAD}>
  PCBFIELD_X86_64_V3=$<BOOL:${PCBFIELD_X86_64_V3}>)
target_link_libraries(_cuda PRIVATE pcbfield_kernels OpenMP::OpenMP_CXX)
install(TARGETS _cuda LIBRARY DESTINATION pcbfield)
