"""Fixtures that decide what happens when the CUDA module or the GPU is missing.

By default the tests that need them are skipped. Two environment variables turn a skip into a
failure, so that a machine meant to run these tests cannot pass by skipping them:

PCBFIELD_CUDA=ON          the CUDA module has to be there (the same variable steers the build)
PCBFIELD_REQUIRE_GPU=1    a usable GPU has to be there
"""

import importlib
import os

import pytest


def skip_or_fail(reason, required):
    if required:
        pytest.fail(reason)
    pytest.skip(reason)


@pytest.fixture
def cuda_module():
    """The compiled module. It can be imported on a machine without a GPU."""
    gpu_required = os.environ.get("PCBFIELD_REQUIRE_GPU") == "1"
    try:
        return importlib.import_module("pcbfield._cuda")
    except ModuleNotFoundError as error:
        required = gpu_required or os.environ.get("PCBFIELD_CUDA") == "ON"
        skip_or_fail(f"CUDA module not built: {error}", required)


@pytest.fixture
def gpu(cuda_module):
    """The compiled module, on a machine where it can run kernels."""
    count, message = cuda_module.device_status()
    if count == 0:
        skip_or_fail(f"no usable GPU: {message}", os.environ.get("PCBFIELD_REQUIRE_GPU") == "1")
    return cuda_module
