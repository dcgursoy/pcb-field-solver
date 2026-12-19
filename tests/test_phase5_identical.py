"""Tests of analysis/phase5_identical.py (T31), with the C++ solver in place of the CUDA kernels."""

import csv
import importlib.util
from pathlib import Path

import numpy as np
import pytest

from pcbfield import fdtd_cases
from pcbfield.fdtd_compiled import CompiledFdtd
from pcbfield.fdtd_numpy import FIELDS

ANALYSIS = Path(__file__).resolve().parent.parent / "analysis"


@pytest.fixture
def phase5_identical(cuda_module, monkeypatch):
    monkeypatch.syspath_prepend(ANALYSIS)  # the script imports its neighbor output.py
    spec = importlib.util.spec_from_file_location(
        "phase5_identical", ANALYSIS / "phase5_identical.py"
    )
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def test_cpu_solver_is_identical_to_numpy(phase5_identical, tmp_path):
    """The pulse of the sources ends after 60 steps, which is in the second run."""
    assert phase5_identical.main(["cpu", str(tmp_path), "--steps", "40", "60"]) == 0
    with (tmp_path / "identical.csv").open() as file:
        rows = list(csv.DictReader(file))
    cases = {(row["boundaries"], row["precision"], row["variant"]) for row in rows}
    assert len(rows) == len(cases) == 4 * 2 * 5
    variants = {"plain", "material_table=True", "pad_rows=True", "one_kernel=True"}
    variants.add("material_table=True pad_rows=True one_kernel=True")
    assert {row["variant"] for row in rows} == variants
    for row in rows:
        assert (row["steps"], row["identical"]) == ("100", "True")
        assert float(row["field_difference"]) == float(row["probe_difference"]) == 0


def test_all_cases_of_t31_are_run_and_compared(phase5_identical, cuda_module, monkeypatch):
    """A script that leaves out cases would still say "identical".

    So a stand-in for the CUDA solver notes what it is asked to do, and lets the C++ solver do it.
    """
    solvers = []

    class Recorder(CompiledFdtd):
        def __init__(self, model, device, dtype, problem, **options):
            super().__init__(model, "cpu", dtype, problem)
            self.device = device
            self.case = (model.boundaries, dtype, str(options))
            self.runs, self.fields_read, self.probes_read = [], set(), set()
            solvers.append(self)

        def run(self, steps):
            self.runs.append(steps)
            super().run(steps)

        def field(self, name):
            self.fields_read.add(name)
            return super().field(name)

        def probe(self, name):
            self.probes_read.add(name)
            return super().probe(name)

    monkeypatch.setattr(cuda_module, "fused_multiply_adds", False)
    monkeypatch.setattr(phase5_identical, "CompiledFdtd", Recorder)
    assert phase5_identical.main(["cuda", "--steps", "2", "1"]) == 0

    variants = 1 + len(fdtd_cases.LAUNCH_OPTIONS) + len(fdtd_cases.TABLE_OPTIONS)
    variants += len(fdtd_cases.SHARED_OPTIONS) + len(fdtd_cases.ONE_KERNEL_OPTIONS)
    variants += len(fdtd_cases.COMBINED_OPTIONS)
    assert len(solvers) == len({solver.case for solver in solvers}) == 4 * 2 * variants
    for solver in solvers:
        assert solver.device == "cuda"
        assert solver.runs == [2, 1]
        assert solver.fields_read == set(FIELDS)
        assert solver.probes_read == set(solver.probes) > {"shared points", "plane"}

    assert len(phase5_identical.RUNS) == 2 and sum(phase5_identical.RUNS) == 1000


@pytest.mark.parametrize("method", ["field", "probe"])
def test_smallest_possible_difference_is_found(phase5_identical, monkeypatch, method):
    """The last value of a field is 0. The next number is so small that a ratio would become 0."""

    class SlightlyOff(CompiledFdtd):
        pass

    def slightly_off(self, name):
        values = getattr(CompiledFdtd, method)(self, name)
        values.flat[-1] = np.nextafter(values.flat[-1], values.dtype.type(np.inf))
        return values

    setattr(SlightlyOff, method, slightly_off)
    monkeypatch.setattr(phase5_identical, "CompiledFdtd", SlightlyOff)
    assert phase5_identical.main(["cpu", "--steps", "2", "1"]) == 1


def test_build_with_fused_multiply_adds_is_refused(phase5_identical, cuda_module, monkeypatch):
    monkeypatch.setattr(cuda_module, "fused_multiply_adds", True)
    with pytest.raises(SystemExit, match="PCBFIELD_FMAD=OFF"):
        phase5_identical.main(["cuda"])
