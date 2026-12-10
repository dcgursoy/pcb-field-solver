"""The program that gpu_check.py runs under the profiler: one kernel that writes 64 MiB."""

from pcbfield import _cuda

ELEMENTS = 16 * 1024 * 1024  # int32, so 64 MiB: well above the 4 MiB L2 cache of a T4

if __name__ == "__main__":
    _cuda.fill_index(ELEMENTS)
