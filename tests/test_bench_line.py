"""Tests of scripts/bench_line.py, on grids small enough to take a fraction of a second."""

import csv
import importlib.util
import subprocess
import sys
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parent.parent
SCRIPT = ROOT / "scripts" / "bench_line.py"


@pytest.fixture
def bench_line():
    spec = importlib.util.spec_from_file_location("bench_line", SCRIPT)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def test_grids_are_read_in_groups_of_three(bench_line):
    assert bench_line.parse([]).cells == bench_line.CELLS
    assert bench_line.parse(["--cells", "4", "3", "30", "5", "4", "40"]).cells == [
        (4, 3, 30),
        (5, 4, 40),
    ]
    with pytest.raises(SystemExit):
        bench_line.parse(["--cells", "4", "3"])


def test_model_is_shaped_like_a_line(bench_line):
    model = bench_line.line_model((4, 3, 30))
    assert model.shape == (5, 4, 31)
    assert model.pml_cells == (0, 0, 10)
    assert model.eps_r[:, 0].min() == 4.2 and model.eps_r[:, -1].max() == 1.0


def test_every_thread_count_gives_a_row(cuda_module, tmp_path):
    output = tmp_path / "bench.csv"
    command = [sys.executable, str(SCRIPT), "--threads", "1", "2", "--seconds", "0.01"]
    command += ["--repeats", "2", "--cells", "4", "3", "30", "--csv", str(output)]
    done = subprocess.run(command, cwd=ROOT, capture_output=True, text=True)
    assert done.returncode == 0, done.stderr
    with output.open() as file:
        rows = list(csv.DictReader(file))
    assert [(row["threads"], row["precision"]) for row in rows] == [
        ("1", "float64"),
        ("1", "float32"),
        ("2", "float64"),
        ("2", "float32"),
    ]
    for row in rows:
        assert int(row["points"]) == 5 * 4 * 31
        assert int(row["steps"]) >= 10
        assert 0 < float(row["median_mcell_s"]) <= float(row["best_mcell_s"])
