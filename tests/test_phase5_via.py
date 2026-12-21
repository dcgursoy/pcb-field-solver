"""Tests of analysis/phase5_via.py (T32) without its long runs: the comparison, on the published
files of Phase 4, and what the script asks the solver to do."""

import csv
import importlib.util
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pytest

from pcbfield.fdtd_model import FdtdModel

ROOT = Path(__file__).resolve().parent.parent
PHASE4 = ROOT / "results" / "phase4"
# Where D-036 says that the published S is: file and ending of the columns.
SAVED_S = {
    "via80": ("via_frequencies.csv", "_80.0um"),
    "via20": ("via_converge_return_frequencies.csv", ""),
}
STEPS = {"via80": [14000, 14000], "via20": [32000, 32000]}
POINTS = {"via80": 731320, "via20": 3031950}
SINGLE = ["--precisions", "float32"]


@pytest.fixture
def phase5_via(cuda_module, monkeypatch):
    monkeypatch.syspath_prepend(ROOT / "analysis")  # the script imports its neighbors
    spec = importlib.util.spec_from_file_location("phase5_via", ROOT / "analysis" / "phase5_via.py")
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def saved_s(name):
    """The published S, read without the functions of the analysis scripts."""
    file, ending = SAVED_S[name]
    with (PHASE4 / file).open() as stream:
        rows = list(csv.DictReader(stream))
    return np.array(
        [
            [
                [
                    complex(
                        *(float(row[f"return_s{i}{j}_{part}{ending}"]) for part in ("re", "im"))
                    )
                    for j in (1, 2)
                ]
                for i in (1, 2)
            ]
            for row in rows
        ]
    )


@pytest.mark.parametrize("name", ["via80", "via20"])
def test_the_published_s_and_steps_are_those_of_d036(phase5_via, name):
    s, steps = phase5_via.published(phase5_via.VIAS[name])
    assert s.shape == (396, 2, 2)
    np.testing.assert_array_equal(s, saved_s(name))
    assert steps == STEPS[name]


@pytest.mark.parametrize(
    ("name", "precision", "test", "limit"),
    [
        ("via80", "float64", "T32", 1e-8),
        ("via80", "float32", "T32", 3e-4),
        ("via20", "float64", "T32b", 1e-8),
        ("via20", "float32", "", None),  # a report
    ],
)
def test_a_change_of_one_entry_is_found_and_judged(phase5_via, name, precision, test, limit):
    """Only one entry at one frequency changes, by just less and by just more than the limit."""
    reference = saved_s(name)
    steps = STEPS[name]
    for factor, expected in ((0.99, "pass"), (1.01, "FAIL")):
        s = reference.copy()
        size = factor * (limit or 1.0)
        s[123, 1, 0] += size * np.exp(2.5j)  # S21, neither real nor imaginary
        change, n, entry = phase5_via.largest_change(s, reference)
        assert change == pytest.approx(size, rel=1e-6)
        assert (n, entry) == (123, "S21")
        judged = phase5_via.judge(name, precision, change, steps, steps, True)
        assert judged == ((test, limit, expected) if limit else ("", "", "report"))


def test_what_else_fails_a_test(phase5_via):
    """Other steps fail in double only, a run that was cut off and a NaN always."""

    def result(precision, change=0.0, steps=(14000, 14000), quiet=True):
        return phase5_via.judge("via80", precision, change, list(steps), [14000] * 2, quiet)[2]

    assert result("float64") == result("float32") == "pass"
    for steps in ((14000, 16000), (12000, 14000)):
        assert result("float64", steps=steps) == "FAIL"
        assert result("float32", steps=steps) == "pass"
    reference = saved_s("via80")
    s = reference.copy()
    s[7, 0, 1] = np.nan
    nan = phase5_via.largest_change(s, reference)[0]
    assert np.isnan(nan)
    for precision in ("float64", "float32"):
        assert result(precision, quiet=False) == "FAIL"
        assert result(precision, change=nan) == "FAIL"


@pytest.fixture(scope="module")
def models():
    """The models that the tests have built. The stand-ins do not change them."""
    return {}


@pytest.fixture
def stand_in(phase5_via, models, monkeypatch):
    """The script with its real models, but without steps and fits. They are noted instead.

    stand_in.s is the S that the two runs give. The runs whose source is on a layer in
    stand_in.loud stop at their cap. stand_in.error is raised by the run from L6.
    """
    note = SimpleNamespace(runs=[], s={}, loud=(), error=None)
    build = phase5_via.via3d.via_case_model

    def via_case_model(*arguments, finest, excite, **options):
        """Each model is built once, which saves seconds."""
        key = (finest, excite, str(options))
        if key not in models:
            models[key] = build(*arguments, finest=finest, excite=excite, **options)
        return models[key]

    class Solver:
        seconds = 1.5
        last_steps = 4

        def materials(self):
            return 5 if self.device == "cuda" else 0

        def probe_launches(self):
            return 4 if self.device == "cuda" else 0  # joined, one per step

        def __init__(self, model, device, precision):
            self.model, self.device, self.precision = model, device, precision

    def run_until_quiet(solver, line_model, *, cap, quiet, min_steps):
        assert solver.model is line_model.model
        x, y, z = solver.model.lines
        (source,) = {int(k) for s in solver.model.sources for k in s.points.k}
        side = "L1" if z[source] < 0 else "L6"
        # The return via runs through the middle of the board at x = 1 mm.
        middle = np.argmin(abs(x - 1e-3)), np.argmin(abs(y)), np.argmin(abs(z))
        assert solver.model.is_pec["Ey"][middle]
        points = int(np.prod(solver.model.shape))
        note.runs.append((solver.device, solver.precision, points, side, cap, quiet))
        assert min_steps == phase5_via.line_cases.echo_steps(line_model)
        if side in note.loud:
            raise phase5_via.line3d.NotQuiet("not quiet")
        if side == "L6" and note.error:
            raise note.error
        return cap // 2

    def two_port_fits(solver, line_model, ports, faces, frequencies, *, min_beta_spacing):
        assert [port.name for port in ports] == ["F.top", "F.bottom", "N.top", "N.bottom"]
        assert solver.model.lines[2][faces[0]] == solver.model.lines[2][faces[1]] == 0
        assert min_beta_spacing == 0.02
        note.frequencies = frequencies
        return (solver,)

    def two_port_s(runs, faces):
        (first,), (second,) = (run.fits for run in runs)
        assert first is not second
        return SimpleNamespace(runs=runs, s=note.s[int(np.prod(first.model.shape))])

    monkeypatch.setattr(phase5_via.via3d, "via_case_model", via_case_model)
    monkeypatch.setattr(phase5_via, "TimedFdtd", Solver)
    monkeypatch.setattr(phase5_via.line3d, "run_until_quiet", run_until_quiet)
    monkeypatch.setattr(phase5_via.line_cases, "two_port_fits", two_port_fits)
    monkeypatch.setattr(phase5_via.line_cases, "two_port_s", two_port_s)
    return note


def read(path):
    with path.open() as file:
        return list(csv.DictReader(file))


def test_both_vias_are_run_as_published_and_written(phase5_via, stand_in, tmp_path):
    """Both ports, the published grids, quiet to 1e-6 (B-019), the cap at twice the steps."""
    stand_in.s = {points: saved_s(name) for name, points in POINTS.items()}
    stand_in.s[POINTS["via20"]][395, 0, 0] += 1e-4
    assert phase5_via.main(["cuda", str(tmp_path)]) == 1  # via20 fails in double

    cases = [(p, name) for p in ("float64", "float32") for name in ("via80", "via20")]
    assert stand_in.runs == [
        ("cuda", precision, POINTS[name], side, 2 * STEPS[name][0], 1e-6)
        for precision, name in cases
        for side in ("L1", "L6")
    ]
    np.testing.assert_allclose(stand_in.frequencies, np.arange(5, 401) * 0.05e9, rtol=1e-12)
    rows = read(tmp_path / "via.csv")
    assert [(row["precision"], row["via"]) for row in rows] == cases
    assert [row["test"] for row in rows] == ["T32", "T32b", "T32", ""]
    assert [row["result"] for row in rows] == ["pass", "FAIL", "pass", "report"]
    assert [float(row["change"]) for row in rows] == pytest.approx([0, 1e-4, 0, 1e-4])
    assert (rows[1]["at_ghz"], rows[1]["entry"]) == ("20", "S11")
    assert {(row["quiet"], row["run_seconds"]) for row in rows} == {("True", "3.0")}
    assert (rows[1]["steps_l1"], rows[1]["steps_l6"]) == ("32000", "32000")
    # Which kernels ran: the defaults of the GPU solver, the table and joined probes (D-048).
    kernels = {(row["materials"], row["probe_launches_per_step"]) for row in rows}
    assert kernels == {("5", "1")}

    # The file of S has all digits, so the comparison can be repeated from it.
    s = read(tmp_path / "via20_cuda_float64_s.csv")
    assert len(s) == 396 and float(s[-1]["frequency_ghz"]) == 20
    assert (
        complex(float(s[-1]["return_s11_re"]), float(s[-1]["return_s11_im"]))
        == (stand_in.s[POINTS["via20"]][395, 0, 0])
    )

    # On the CPU the same is no T32, and the row joins those that are there.
    arguments = ["cpu", str(tmp_path), "--vias", "via80", "--precisions", "float64"]
    assert phase5_via.main(arguments) == 0
    rows = read(tmp_path / "via.csv")
    assert len(rows) == 5
    assert (rows[4]["device"], rows[4]["test"], rows[4]["result"]) == ("cpu", "T32 (cpu)", "pass")
    files = {path.name for path in tmp_path.glob("via80_*_float64_s.csv")}
    assert files == {"via80_cuda_float64_s.csv", "via80_cpu_float64_s.csv"}


@pytest.mark.parametrize(
    ("side", "steps"), [("L1", ("28000", "14000")), ("L6", ("14000", "28000"))]
)
def test_one_run_that_is_cut_off_fails(phase5_via, stand_in, tmp_path, side, steps):
    """In single the steps are not judged, so only the mark that a run was not quiet fails it."""
    stand_in.s = {POINTS["via80"]: saved_s("via80")}
    stand_in.loud = (side,)
    assert phase5_via.main(["cuda", str(tmp_path), "--vias", "via80", *SINGLE]) == 1
    (row,) = read(tmp_path / "via.csv")
    assert (row["steps_l1"], row["steps_l6"]) == steps
    assert (row["quiet"], row["change"], row["result"]) == ("False", "0", "FAIL")


def test_an_error_of_the_gpu_is_not_a_run_that_is_cut_off(phase5_via, stand_in, tmp_path):
    """A failed CUDA call is a RuntimeError as well. It must end the script, without a row."""
    stand_in.s = {POINTS["via80"]: saved_s("via80")}
    stand_in.error = RuntimeError("running the FDTD kernels: cudaErrorECCUncorrectable")
    with pytest.raises(RuntimeError, match="ECC"):
        phase5_via.main(["cuda", str(tmp_path), "--vias", "via80", *SINGLE])
    assert not (tmp_path / "via.csv").exists()


def test_the_seconds_are_those_of_all_chunks(phase5_via, monkeypatch):
    """Two chunks on a clock that gives 1, 4, 9 and 16 s: they take 3 s and 7 s."""
    model = FdtdModel(*[np.arange(4) * 1e-3] * 3, boundaries="pec")
    model.add_probe("p", "Ez", (1, 1, 1))
    solver = phase5_via.TimedFdtd(model, "cpu", "float32")
    clock = iter([1.0, 4.0, 9.0, 16.0])
    monkeypatch.setattr(phase5_via.time, "perf_counter", lambda: next(clock))
    solver.run(3)
    solver.run(2)
    assert solver.seconds == 10.0
    assert len(solver.probe("p")) == 5
    # The C++ solver uses the arrays ca and cb and launches no kernel.
    assert phase5_via.kernels(solver) == {"materials": 0, "probe_launches_per_step": "0"}


def test_a_rehearsal_is_not_judged(phase5_via, stand_in, tmp_path):
    """The small model has other points. Its band starts at 4 GHz, and S is compared there."""
    stand_in.loud = ("L1", "L6")
    stand_in.s = {152889: saved_s("via80")[75:] + 0.25}
    arguments = ["cpu", str(tmp_path), "--quick", "--vias", "via80", "--precisions", "float32"]
    assert phase5_via.main(arguments) == 0
    assert [run[4] for run in stand_in.runs] == [3000, 3000]
    assert stand_in.frequencies[0] == 4e9 and len(stand_in.frequencies) == 321
    (row,) = read(tmp_path / "via.csv")
    assert (row["via"], row["test"], row["result"]) == ("via80_quick", "", "not judged")
    assert float(row["change"]) == pytest.approx(0.25)
