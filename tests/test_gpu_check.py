"""Tests of scripts/gpu_check.py that need no GPU.

The profiler text below is written by hand after the documented column names. It is not a recording:
there was no GPU to record one on. Replace it with real output after the first run on Colab.
"""

import importlib.util
from pathlib import Path

import pytest

SCRIPT = Path(__file__).resolve().parent.parent / "scripts" / "gpu_check.py"

HEADER = '"ID","Kernel Name","Section Name","Metric Name","Metric Unit","Metric Value"\n'
ROW = '"0","fill_index_kernel","Command line profiler metrics",'


@pytest.fixture
def gpu_check():
    spec = importlib.util.spec_from_file_location("gpu_check", SCRIPT)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def test_metrics_are_read_from_between_the_messages(gpu_check):
    text = (
        "==PROF== Connected to process 1, with a comma\n"
        + HEADER
        + ROW
        + '"dram__bytes_write.sum","byte","67,108,864"\n'
        + ROW
        + '"gpu__time_duration.sum","ns","1234.5"\n'
    )
    assert gpu_check.read_metrics(text) == {
        "dram__bytes_write.sum": 67108864.0,
        "gpu__time_duration.sum": 1234.5,
    }


def test_missing_values_are_not_counted_as_measurements(gpu_check):
    text = HEADER + ROW + '"dram__bytes_write.sum","","n/a"\n'
    assert gpu_check.read_metrics(text) == {}


def test_permission_error_gives_no_metrics(gpu_check):
    assert gpu_check.read_metrics("==ERROR== ERR_NVGPUCTRPERM: no permission, see URL\n") == {}


def test_missing_program_is_reported_as_a_failure(gpu_check):
    status, text = gpu_check.run(["no-such-program-here"])
    assert status == 127
    assert "not found" in text
