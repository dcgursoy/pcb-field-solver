"""Tests of scripts/gpu_check.py that need no GPU."""

import importlib.util
import os
import subprocess
import sys
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parent.parent
SCRIPT = ROOT / "scripts" / "gpu_check.py"
RECORDED = ROOT / "results" / "phase0_colab_t4" / "profiler.txt"  # ncu 2025.3.1 on a Tesla T4


@pytest.fixture
def gpu_check():
    spec = importlib.util.spec_from_file_location("gpu_check", SCRIPT)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def test_metrics_are_read_from_recorded_output(gpu_check):
    assert gpu_check.read_metrics(RECORDED.read_text()) == {
        "dram__bytes_write.sum": 74287680.0,
        "gpu__time_duration.sum": 287552.0,
        "smsp__inst_executed.sum": 5242880.0,
    }


def test_missing_values_are_not_counted_as_measurements(gpu_check):
    text = RECORDED.read_text().replace('"74,287,680"', '"n/a"')
    assert "dram__bytes_write.sum" not in gpu_check.read_metrics(text)


def test_permission_error_gives_no_metrics(gpu_check):
    assert gpu_check.read_metrics("==ERROR== ERR_NVGPUCTRPERM: no permission, see URL\n") == {}


def test_missing_program_is_reported_as_a_failure(gpu_check):
    status, text = gpu_check.run(["no-such-program-here"])
    assert status == 127
    assert "not found" in text


def test_comparison_runs_with_the_environment_of_a_notebook(cuda_module, tmp_path):
    """Colab selects a matplotlib backend that is not installed in this project (B-013)."""
    command = [sys.executable, "analysis/phase2_cuda_vs_numpy.py", "cpu", str(tmp_path)]
    notebook = os.environ | {"MPLBACKEND": "module://matplotlib_inline.backend_inline"}
    done = subprocess.run(command, cwd=ROOT, env=notebook, capture_output=True, text=True)
    assert done.returncode == 0, done.stderr
    assert len((tmp_path / "cuda_vs_numpy.csv").read_text().splitlines()) == 1 + 4 * 2 * 3
