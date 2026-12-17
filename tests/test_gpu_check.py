"""Tests of scripts/gpu_check.py that need no GPU."""

import importlib.util
import os
import subprocess
import sys
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parent.parent
SCRIPT = ROOT / "scripts" / "gpu_check.py"
# Real output of ncu 2025.3.1 on a Tesla T4. It holds one launch of one kernel.
RECORDED = ROOT / "results" / "phase0_colab_t4" / "profiler.txt"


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


def test_probe_profiles_the_kernel_that_writes(gpu_check, monkeypatch):
    commands = []

    def run(command, log=None):
        commands.append(command)
        return 0, RECORDED.read_text()

    monkeypatch.setattr(gpu_check, "run", run)
    assert gpu_check.probe_profiler()["counters_readable"]
    assert commands[0][:4] == ["ncu", "--csv", "--print-units", "base"]
    assert commands[0][-2:] == ["scripts/profile_target.py", "fill_index"]


# ---- launches ------------------------------------------------------------------------------------


def test_launch_is_read_from_recorded_output(gpu_check):
    (launch,) = gpu_check.read_launches(RECORDED.read_text())
    assert (launch.kernel, launch.grid, launch.block) == (
        "fill_index_kernel",
        (65536, 1, 1),
        (256, 1, 1),
    )
    assert launch.metrics == {
        "dram__bytes_write.sum": (74287680.0, "byte"),
        "gpu__time_duration.sum": (287552.0, "ns"),
        "smsp__inst_executed.sum": (5242880.0, "inst"),
    }


@pytest.mark.parametrize(
    "column",
    ["ID", "Kernel Name", "Block Size", "Grid Size", "Metric Name", "Metric Unit", "Metric Value"],
)
def test_missing_column_is_an_error(gpu_check, column):
    text = RECORDED.read_text()
    assert text.count(f'"{column}"') == 1
    with pytest.raises(ValueError, match=f"no column {column}"):
        gpu_check.read_launches(text.replace(f'"{column}"', '"Something Else"'))


@pytest.mark.parametrize(
    ("old", "new", "message"),
    [
        ('"byte"', '"Mbyte"', "unknown unit 'Mbyte'"),
        ('"ns"', '"us"', "unknown unit 'us'"),
        ('"byte"', '"byte/us"', "unknown unit 'byte/us'"),
        ('"(65536, 1, 1)"', '"65536"', "not three numbers"),
        ('"(256, 1, 1)"', '"n/a"', "invalid literal"),
        (',"inst"', "", "14 columns in place of 15"),
        ('"', "'", "no table"),
    ],
)
def test_unexpected_table_is_an_error(gpu_check, old, new, message):
    text = RECORDED.read_text()
    assert old in text
    with pytest.raises(ValueError, match=message):
        gpu_check.read_launches(text.replace(old, new))


def test_several_launches_among_messages(gpu_check):
    """Written by hand after the recorded output, which has only one launch.

    The column "Body Item Label" is there if ncu is asked for all details of a section.
    """
    header = next(line for line in RECORDED.read_text().splitlines() if line.startswith('"ID"'))
    header = header.replace('"Section Name",', '"Section Name","Body Item Label",')
    row = '"{}","9","python","host","{}","1","7","{}","{}","0","7.5","Section","","{}","{}","{}"'
    h = "void pcbfield::update_h_kernel<float>(pcbfield::View<float>, int)", "(32, 4, 1)"
    e = "void update_e_kernel<double>(View<T1>, int)", "(1, 128, 1)"
    lines = [
        "==PROF== Connected to process 9, a message with commas, as many, as, it, likes",
        "the program itself, too",
        header,
        row.format(4, *h, "(8, 64, 256)", "reads.sum", "byte", "1,234,567"),
        row.format(4, *h, "(8, 64, 256)", "rate.pct", "%", "81.25"),
        "==WARNING== something, else",
        row.format(5, *e, "(256, 2, 1)", "reads.sum", "byte", "8"),
        row.format(5, *e, "(256, 2, 1)", "rate.pct", "%", "nan"),
        row.format(5, *e, "(256, 2, 1)", "bandwidth", "byte/s", "2.5"),
        row.format(6, *h, "(8, 64, 256)", "reads.sum", "byte", "n/a"),
    ]
    launches = gpu_check.read_launches("\n".join(lines))
    found = [(launch.kernel, launch.grid, launch.block, launch.metrics) for launch in launches]
    plain = "update_h_kernel", (8, 64, 256), (32, 4, 1)
    assert found == [
        (*plain, {"reads.sum": (1234567.0, "byte"), "rate.pct": (81.25, "%")}),
        (
            "update_e_kernel",
            (256, 2, 1),
            (1, 128, 1),
            {"reads.sum": (8.0, "byte"), "bandwidth": (2.5, "byte/s")},
        ),
        (*plain, {}),
    ]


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
