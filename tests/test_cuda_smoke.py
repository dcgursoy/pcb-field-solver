"""Smoke test: the CUDA code compiles, loads, launches kernels and returns data. And the triad."""

import os

import numpy as np
import pytest


def test_module_loads_and_reports_device_status(cuda_module):
    count, message = cuda_module.device_status()
    assert count >= 0
    assert (count > 0) == message.startswith("cudaSuccess")


def test_kernels_were_compiled_as_the_environment_asks(cuda_module):
    """The same variable steers the build. A reused build with the other setting must be noticed."""
    wanted = os.environ.get("PCBFIELD_FMAD", "ON")
    assert cuda_module.fused_multiply_adds == (wanted == "ON")


def test_kernel_launch_without_a_gpu_raises(cuda_module):
    """A failed launch must be an error, never a silent success."""
    if cuda_module.device_status()[0] > 0:
        pytest.skip("this machine has a GPU")
    with pytest.raises(RuntimeError, match="empty_kernel"):
        cuda_module.run_empty_kernel()
    with pytest.raises(RuntimeError, match="cudaMalloc"):
        cuda_module.fill_index(4)
    with pytest.raises(RuntimeError, match="cudaMemGetInfo"):
        cuda_module.free_device_bytes()


@pytest.mark.parametrize("n", [0, -1])
def test_fill_index_rejects_an_empty_array(cuda_module, n):
    with pytest.raises(ValueError, match="at least 1"):
        cuda_module.fill_index(n)


@pytest.mark.parametrize("sizes", [(0, 0), (4, 3), (3, 4)])
def test_triad_rejects_empty_and_unequal_arrays(cuda_module, sizes):
    with pytest.raises(ValueError, match="same length"):
        cuda_module.make_triad(np.ones(sizes[0]), np.ones(sizes[1]), 0.5)


@pytest.mark.cuda
def test_empty_kernel_runs(gpu):
    gpu.run_empty_kernel()


@pytest.mark.cuda
@pytest.mark.parametrize("n", [1, 255, 256, 257, 1_000_003])  # around the block size of 256
def test_kernel_writes_every_element(gpu, n):
    result = gpu.fill_index(n)
    assert result.dtype == np.int32
    np.testing.assert_array_equal(result, np.arange(n, dtype=np.int32))


@pytest.mark.cuda
@pytest.mark.parametrize("n", [1, 255, 256, 257, 1_000_003])  # around the block size of 256
def test_triad_values_after_one_and_three_launches(gpu, n):
    """A wrong number of launches would give a wrong bandwidth, so the values have to show it.

    b and c are small integers and s is 1/2, so no operation rounds and the values are exact.
    """
    b = np.arange(n, dtype=np.float32) % 1000 + 1
    expected = np.arange(n, dtype=np.float32) % 7 + 3  # the first c
    triad = gpu.make_triad(b, expected, 0.5)
    for launches in (1, 2):
        triad.run(launches)
        for _ in range(launches):
            expected = b + 0.5 * expected
        result = triad.values()
        assert result.dtype == np.float32
        np.testing.assert_array_equal(result, expected)


@pytest.mark.cuda
def test_device_info_is_plausible(gpu):
    info = gpu.device_info()
    assert info["name"]
    assert info["compute_capability"] >= (7, 5)  # the oldest GPU the module is built for
    assert info["memory_bytes"] > 0
    assert info["driver_version"] >= info["runtime_version"] // 1000 * 1000
