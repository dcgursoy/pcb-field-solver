"""Tests of scripts/bench_fdtd.py.

Most of them let a stand-in take the place of the CUDA solver. It notes what it is asked to do and
has a clock of its own, so a test can say how fast each variant is and what has to follow from it.
"""

import csv
import importlib.util
import subprocess
import sys
from dataclasses import replace
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pytest

from pcbfield import via3d
from pcbfield.fdtd_compiled import PLAIN
from pcbfield.fdtd_model import FdtdModel
from pcbfield.stackup import load_stackup

ROOT = Path(__file__).resolve().parent.parent
SCRIPT = ROOT / "scripts" / "bench_fdtd.py"
STATE = ("sm_mhz", "memory_mhz", "temperature_c", "power_w", "throttle_reasons", "ecc")

# The cases and changes of D-036, written out here rather than taken from the script.
BOXES = {f"box-cpml-{n}": (n, n, n) for n in (64, 128, 192, 256, 320)}
BOXES |= {f"box-pec-{n}": (n, n, n) for n in (64, 128, 256)}
BOXES |= {f"rows-{n}": (128, 128, n) for n in (255, 256, 257)}
VIAS = {"via80": 731320, "via80-no-probes": 731320, "via20": 3031950, "via20-no-probes": 3031950}
JOIN = ["join_probes=True"]
BLOCKS = ["block_z=64 block_y=4", "block_z=128 block_y=1", "block_z=1 block_y=128"]
TABLE = ["material_table=True"]
CHANGES = {
    ("via80", "float32"): JOIN + TABLE,
    ("via80", "float64"): JOIN + TABLE,
    ("via20", "float32"): JOIN + BLOCKS + TABLE,
    ("via20", "float64"): JOIN + TABLE,
    ("box-cpml-256", "float32"): JOIN + BLOCKS + TABLE,
    ("box-cpml-256", "float64"): JOIN + TABLE,
}


@pytest.fixture
def bench_fdtd(cuda_module, monkeypatch):
    monkeypatch.syspath_prepend(SCRIPT.parent)  # the script imports its neighbor gpu_check.py
    spec = importlib.util.spec_from_file_location("bench_fdtd", SCRIPT)
    module = importlib.util.module_from_spec(spec)
    monkeypatch.setitem(sys.modules, "bench_fdtd", module)  # its dataclasses look themselves up
    spec.loader.exec_module(module)
    # Not the laptop, so that no test asks Windows.
    monkeypatch.setattr(module.platform, "release", lambda: "6.8.0-generic")
    return module


def read(path):
    with path.open(newline="") as file:
        return list(csv.DictReader(file))


def tiny_model(probes):
    model = FdtdModel(*[np.arange(4) * 1e-3] * 3, boundaries="pec")
    if probes:
        model.add_probe("a", "Hy", (1, 1, slice(0, 2)))
    return model


class StandIn:
    """Takes the place of the CUDA solvers, the GPU's memory and the clock."""

    def __init__(self, cuda_module):
        self.module = cuda_module
        self.device = "cuda"
        self.now = 0.0
        self.free = 10**9
        self.events = []  # ("free",), ("make", solver) or ("run", solver, steps)
        self.solvers = []
        self.run_seconds = lambda solver, steps: 1e-3 * steps
        self.extra_bytes = 0  # what the GPU takes beyond the counted bytes
        self.extra_final = 0  # what the final solver takes beyond that
        self.wrong = {}  # label of a variant: the field or probe in which it is wrong
        self.error = 0  # by how much, 0 for the next number

    def free_device_bytes(self):
        self.events.append(("free",))
        return self.free

    def make_solver_class(stand_in):
        class Solver:
            def __init__(self, model, device, dtype, problem, **options):
                assert (
                    device == stand_in.device and problem.model is model and problem.dtype == dtype
                )
                # The defaults of the CUDA solver are not the plain version (D-048).
                assert device == "cpu" or options.keys() >= PLAIN.keys()
                self.model, self.dtype, self.options = model, dtype, options
                changed = {k: v for k, v in options.items() if PLAIN.get(k) != v}
                self.label = " ".join(f"{k}={v}" for k, v in changed.items()) or "plain"
                self.probes = problem.probes
                self.start, self.runs = {}, []
                cuda_options = stand_in.module.CudaOptions()
                for name, value in options.items():
                    setattr(cuda_options, name, value)
                self.launched = stand_in.module.make_launch(model.shape, cuda_options)
                stand_in.free -= 1000 + stand_in.extra_bytes
                if options == {"join_probes": True, "material_table": True}:
                    stand_in.free -= stand_in.extra_final
                stand_in.solvers.append(self)
                stand_in.events.append(("make", self))

            def set_field(self, name, values):
                assert sum(self.runs) <= 1  # one step may come first, for the memory of the host
                self.start[name] = values

            def run(self, steps):
                self.runs.append(steps)
                stand_in.events.append(("run", self, steps))
                stand_in.now += stand_in.run_seconds(self, steps)

            def _values(self, name, shape):
                values = np.ones(shape, self.dtype)
                if stand_in.wrong.get(self.label) == name:
                    values.flat[-1] = np.nextafter(values.flat[-1], values.dtype.type(2))
                    values.flat[-1] += stand_in.error
                return values

            def field(self, name):
                return self._values(name, self.model.shape)

            def probe(self, name):
                return self._values(name, sum(self.runs))

            def launch(self):
                return self.launched

            def probe_launches(self):
                return 7 * self.runs[-1]

            def materials(self):
                return 5 if self.options.get("material_table") else 0

            def device_bytes(self):
                return {"fields": 600, "coefficients": 300, "psi": 60, "sources": 0} | {
                    "probes": 40,
                    "records": 12345,
                }

        return Solver


@pytest.fixture
def stand_in(bench_fdtd, cuda_module, monkeypatch):
    """Every case is there with its name, but its grid is tiny."""
    stand_in = StandIn(cuda_module)
    monkeypatch.setattr(bench_fdtd, "CompiledFdtd", stand_in.make_solver_class())
    monkeypatch.setattr(bench_fdtd, "perf_counter", lambda: stand_in.now)
    monkeypatch.setattr(bench_fdtd, "describe_machine", dict)
    monkeypatch.setattr(bench_fdtd, "gpu_state", lambda: dict.fromkeys(STATE, stand_in.now))
    monkeypatch.setattr(cuda_module, "device_info", lambda: {"name": "stand-in"})
    monkeypatch.setattr(cuda_module, "free_device_bytes", stand_in.free_device_bytes)
    for name, case in bench_fdtd.CASES.items():

        def build(name=name):
            stand_in.events.append(("build", name))
            return tiny_model(probes=name in ("via80", "via20"))

        monkeypatch.setitem(bench_fdtd.CASES, name, replace(case, points=64, build=build))
    return stand_in


# ---- verdicts ------------------------------------------------------------------------------------

NOISE = [0.99, 1.0, 1.02]


@pytest.mark.parametrize(
    ("ratios", "expected"),
    [
        ([1.03, 1.04, 1.021, 1.03, 1.1], "helped"),
        ([1.3, 1.3, 1.02, 1.3, 1.3], "no measurable effect"),  # one ratio inside the band
        ([1.021, 1.029, 1.029, 1.029, 1.1], "no measurable effect"),  # above it, but too little
        ([0.97, 0.96, 0.98, 0.97, 0.9], "hurt"),
        ([0.7, 0.7, 0.99, 0.7, 0.7], "no measurable effect"),
        ([0.971, 0.98, 0.971, 0.971, 0.9], "no measurable effect"),
        ([1.0] * 5, "no measurable effect"),
    ],
)
def test_verdict(bench_fdtd, ratios, expected):
    assert bench_fdtd.verdict(ratios, NOISE) == expected


# ---- changes -------------------------------------------------------------------------------------


def test_all_changes_are_compared_with_plain(bench_fdtd, stand_in, tmp_path):
    """What ran, in which order and for how many steps, and what the script concludes from it."""
    speed = {"join_probes=True": 1.25, "block_z=1 block_y=128": 0.25, "material_table=True": 1.02}

    def seconds(solver, steps):
        # Plain in double is slower, so it gets fewer steps.
        plain = 2e-3 if solver.dtype == "float32" else 4e-3
        return plain * steps / speed.get(solver.label, 1)

    stand_in.run_seconds = seconds
    assert bench_fdtd.main(["changes", "--device", "cuda", "--output", str(tmp_path)]) == 0

    rows, verdicts = read(tmp_path / "pairs.csv"), read(tmp_path / "verdicts.csv")
    solvers = iter(stand_in.solvers)
    for (case, precision), changes in CHANGES.items():
        steps = {"float32": 500, "float64": 250}[precision]  # 1 s of plain
        plain = next(solvers)
        assert (plain.label, plain.dtype) == ("plain", precision)
        for change in ["plain again", *changes]:
            variant = next(solvers)
            assert variant.label == change.replace("plain again", "plain")
            assert variant.dtype == precision and variant.model is plain.model
            # Each timed run follows a tenth of its steps that are not timed.
            assert variant.runs == [200, 50] + [steps // 10, steps] * 5
            assert plain.start.keys() == variant.start.keys() == {"Ex", "Ey", "Ez"}
            assert all(plain.start[name] is variant.start[name] for name in plain.start)

            # Five rounds next to each other in time, the order swapped from one to the next.
            runs = [event[1:] for event in stand_in.events if event[0] == "run"]
            last = max(n for n, (solver, _) in enumerate(runs) if solver is variant)
            timed = [plain, variant, variant, plain] * 2 + [plain, variant]
            assert runs[last - 19 : last + 1] == [
                (solver, n) for solver in timed for n in (steps // 10, steps)
            ]
            pair, rows = rows[:10], rows[10:]
            for n, (row, solver) in enumerate(zip(pair, timed, strict=True)):
                name = "plain" if solver is plain else change
                assert (row["case"], row["precision"]) == (case, precision)
                assert (row["change"], row["variant"]) == (change, name)
                assert (row["round"], row["order"]) == (str(n // 2 + 1), str(n % 2 + 1))
                assert int(row["steps"]) == steps
                assert float(row["seconds"]) == pytest.approx(seconds(solver, steps))
                # What the solver itself says it launched.
                block = solver.launched.block
                assert row["block"] == f"{block[0]}x{block[1]}"
                assert int(row["probe_launches"]) == 7 * steps
                assert int(row["materials"]) == (5 if solver.label == TABLE[0] else 0)
                # The state of the GPU right before and right after this run, not of another one.
                assert float(row["sm_mhz_after"]) - float(row["sm_mhz_before"]) == pytest.approx(
                    1.1 * float(row["seconds"])
                )

            found, verdicts = verdicts[0], verdicts[1:]
            assert (found["case"], found["precision"], found["change"]) == (case, precision, change)
            assert found["against"] == "plain"
            assert float(found["median"]) == pytest.approx(speed.get(variant.label, 1))
            expected = {
                "plain again": "noise band",
                "join_probes=True": "helped",
                "block_z=1 block_y=128": "hurt",
            }
            assert found["verdict"] == expected.get(change, "no measurable effect")
    assert next(solvers, None) is None and not rows and not verdicts
    tests = read(tmp_path / "correctness.csv")
    assert {row["result"] for row in tests} == {"pass"}
    assert len([row for row in tests if row["test"] == "T33"]) == sum(
        1 + len(changes) for changes in CHANGES.values()
    )


@pytest.mark.parametrize("where", ["Hz", "a"])  # a field, and the probe of the via
def test_wrong_variant_is_not_timed(
    bench_fdtd, stand_in, tmp_path, cuda_module, monkeypatch, where
):
    """T33: one number that is wrong in its last bit is enough, also if operations are fused."""
    monkeypatch.setattr(cuda_module, "fused_multiply_adds", True)
    stand_in.wrong = {"join_probes=True": where}
    command = ["changes", "--device", "cuda", "--cases", "via20", "--output", str(tmp_path)]
    assert bench_fdtd.main([*command, "--precisions", "float32"]) == 1
    results = {row["variant"]: row["result"] for row in read(tmp_path / "correctness.csv")}
    assert results.pop("join_probes=True") == "FAIL"
    assert list(results) == ["plain again", *BLOCKS, *TABLE]
    assert set(results.values()) == {"pass"}
    timed = {row["change"] for row in read(tmp_path / "pairs.csv")}
    assert timed == {row["change"] for row in read(tmp_path / "verdicts.csv")} == set(results)


@pytest.mark.parametrize(
    ("precision", "fused", "error", "passes"),
    [
        ("float32", True, 1.9e-5, True),
        ("float32", True, 2.1e-5, False),
        ("float32", True, np.nan, False),
        ("float64", True, 4.9e-14, True),
        ("float64", True, 5.1e-14, False),
        ("float32", False, 0, False),
    ],
)
def test_limit_of_t33_for_the_material_table(
    bench_fdtd, stand_in, tmp_path, cuda_module, monkeypatch, precision, fused, error, passes
):
    """It is another kernel, so the GPU may round differently, but only if it fuses operations."""
    monkeypatch.setattr(cuda_module, "fused_multiply_adds", fused)
    stand_in.wrong, stand_in.error = {"material_table=True": "Hz"}, error
    command = ["changes", "--device", "cuda", "--cases", "via80", "--output", str(tmp_path)]
    assert bench_fdtd.main([*command, "--precisions", precision]) == (0 if passes else 1)
    row = read(tmp_path / "correctness.csv")[-1]
    limit = {"float32": "2e-05", "float64": "5e-14"}[precision] if fused else "identical"
    assert (row["variant"], row["limit"]) == ("material_table=True", limit)
    assert row["result"] == ("pass" if passes else "FAIL")
    timed = {row["change"] for row in read(tmp_path / "pairs.csv")}
    assert timed == {"plain again", *JOIN, *(TABLE if passes else [])}


def test_nothing_is_compared_with_a_plain_solver_that_does_not_repeat(
    bench_fdtd, stand_in, tmp_path, monkeypatch
):
    values = iter(range(1000))
    solver_class = bench_fdtd.CompiledFdtd
    monkeypatch.setattr(solver_class, "field", lambda self, name: np.full(3, next(values) + 1.0))
    command = ["changes", "--device", "cuda", "--cases", "via80", "--output", str(tmp_path)]
    assert bench_fdtd.main([*command, "--precisions", "float32"]) == 1
    assert [solver.label for solver in stand_in.solvers] == ["plain", "plain"]
    assert not (tmp_path / "pairs.csv").exists()


def test_rehearsal_of_the_changes_says_that_plain_ran(bench_fdtd, tmp_path, capsys):
    """Only the material table is an option of the C++ solver too, and has to run."""
    command = ["changes", "--device", "cpu", "--quick", "--cases", "box-cpml-256"]
    command += ["--precisions", "float64"]
    assert bench_fdtd.main([*command, "--output", str(tmp_path)]) == 0
    assert "Plain runs in place of each change" in capsys.readouterr().out
    labels = ["plain again", *(f"plain instead of {change}" for change in JOIN), *TABLE]
    rows = read(tmp_path / "pairs.csv")
    assert [row["change"] for row in rows] == [name for name in labels for _ in range(10)]
    assert {row["variant"] for row in rows} == {"plain", *labels}
    for row in rows:
        assert (int(row["materials"]) > 0) == (row["variant"] in TABLE)
    assert {row["limit"] for row in read(tmp_path / "correctness.csv")} == {"identical"}
    assert {row["case"] for row in rows} == {"box-cpml-256 (quick)"}
    assert {row["session"] for row in rows} == {"trial (quick)"}


# ---- curves --------------------------------------------------------------------------------------


def test_all_curves_of_the_gpu(bench_fdtd, stand_in, tmp_path, capsys):
    """Which cases run, plain and final, and that the memory is read right around making one."""
    assert bench_fdtd.main(["curves", "--device", "cuda", "--output", str(tmp_path)]) == 0
    assert set(bench_fdtd.CASES) == {*BOXES, *VIAS}
    expected = [
        (name, precision)
        for name in bench_fdtd.CASES
        for precision in ("float32", "float64")
        if precision == "float32" or not name.startswith("rows")
    ]
    rows = read(tmp_path / "throughput.csv")
    assert len(rows) == 2 * 5 * len(expected)
    # The tiny grids have 64 points.
    assert capsys.readouterr().out.count("median 0.064 Mpt/s") == 2 * len(expected)
    assert [(row["case"], row["precision"], row["variant"]) for row in rows[::5]] == [
        (*where, variant) for where in expected for variant in ("plain", "final")
    ]
    assert [event[1] for event in stand_in.events if event[0] == "build"] == list(bench_fdtd.CASES)
    solvers = stand_in.solvers
    assert len(solvers) == 2 * len(expected)
    for plain, final in zip(solvers[::2], solvers[1::2], strict=True):
        assert plain.options == PLAIN
        assert final.options == {"join_probes": True, "material_table": True}  # D-048
        assert (final.model, final.dtype) == (plain.model, plain.dtype)
        for solver in (plain, final):
            assert len(solver.start) == 3
            # T33 after 200 steps, then the warm-up, then 1 s at 1 ms per step
            assert solver.runs[:2] == [200, 50] and solver.runs[-9::2] == [1000] * 5
            made = stand_in.events.index(("make", solver))
            kinds = [event[0] for event in stand_in.events[made - 1 : made + 3]]
            assert kinds == ["free", "make", "free", "run"]
        # Both have their first steps behind them before either is timed, plain first.
        runs = [event[1:] for event in stand_in.events if event[0] == "run"]
        mine = [(solver, steps) for solver, steps in runs if solver in (plain, final)]
        assert mine[:3] == [(plain, 200), (final, 200), (plain, 50)]
        assert mine[-11] == (final, 50)
    for n, row in enumerate(rows):
        assert (row["steps"], row["round"]) == ("1000", str(n % 5 + 1))
        assert float(row["seconds"]) == pytest.approx(1)
        assert int(row["materials"]) == (5 if row["variant"] == "final" else 0)

    memory = read(tmp_path / "memory.csv")
    assert [(row["case"], row["precision"], row["variant"]) for row in memory] == [
        (*where, variant) for where in expected for variant in ("plain", "final")
    ]
    for row in memory:
        assert (row["counted"], row["measured"], row["measured_of"]) == ("1000", "1000", "solver")
    tests = read(tmp_path / "correctness.csv")
    t35 = [
        (r["case"], r["precision"], r["variant"], r["result"]) for r in tests if r["test"] == "T35"
    ]
    # The final solver has its row in memory.csv, but only plain is held to T35 (D-049).
    assert t35 == [("box-cpml-256", p, "plain", "pass") for p in ("float32", "float64")]
    t33 = [
        (r["case"], r["precision"], r["variant"], r["result"]) for r in tests if r["test"] == "T33"
    ]
    assert t33 == [(*where, "final", "pass") for where in expected]


@pytest.mark.parametrize(
    ("fused", "error", "passes"),
    [(True, 1.9e-5, True), (True, 2.1e-5, False), (False, 0, False)],
)
def test_final_solver_that_fails_t33_is_not_timed(
    bench_fdtd, stand_in, tmp_path, cuda_module, monkeypatch, fused, error, passes
):
    """It has the kernel of the table, so it may round differently if operations are fused."""
    monkeypatch.setattr(cuda_module, "fused_multiply_adds", fused)
    stand_in.wrong, stand_in.error = {"join_probes=True material_table=True": "a"}, error
    command = ["curves", "--device", "cuda", "--cases", "via80", "--precisions", "float32"]
    assert bench_fdtd.main([*command, "--output", str(tmp_path)]) == (0 if passes else 1)
    (row,) = [row for row in read(tmp_path / "correctness.csv") if row["test"] == "T33"]
    limit = "2e-05" if fused else "identical"
    result = "pass" if passes else "FAIL"
    assert (row["variant"], row["limit"], row["result"]) == ("final", limit, result)
    timed = [row["variant"] for row in read(tmp_path / "throughput.csv")]
    assert timed == ["plain"] * 5 + (["final"] * 5 if passes else [])


@pytest.mark.parametrize(("extra", "status"), [(20, 0), (21, 1), (-21, 1)])
def test_t35(bench_fdtd, stand_in, tmp_path, extra, status):
    """The solver of the stand-in counts 1000 bytes without its probe records."""
    stand_in.extra_bytes = extra
    command = ["curves", "--device", "cuda", "--cases", "box-cpml-256", "--output", str(tmp_path)]
    assert bench_fdtd.main(command) == status
    rows = [row for row in read(tmp_path / "correctness.csv") if row["test"] == "T35"]
    assert {row["value"] for row in rows} == {str(extra / 1000)}
    assert [row["variant"] for row in rows] == ["plain"] * 2


def test_final_solver_is_not_held_to_t35(bench_fdtd, stand_in, tmp_path):
    """Only its counted and measured bytes are written (D-049)."""
    stand_in.extra_final = 30  # 3 %, more than the limit of T35
    command = ["curves", "--device", "cuda", "--cases", "box-cpml-256", "--output", str(tmp_path)]
    assert bench_fdtd.main(command) == 0
    memory = [(r["variant"], r["counted"], r["measured"]) for r in read(tmp_path / "memory.csv")]
    assert memory == [("plain", "1000", "1000"), ("final", "1000", "1030")] * 2
    tests = read(tmp_path / "correctness.csv")
    assert [row["variant"] for row in tests if row["test"] == "T35"] == ["plain"] * 2


def test_session_2_measured_the_final_solver_above_t35(bench_fdtd):
    """Why only plain is held to T35 in session 3: the numbers of D-049.

    On box-cpml-256 the T4 took 12 to 14 MiB more than counted, whichever the solver. The final one
    has no arrays ca and cb, so in single this is more than 2 % of its count. Padded rows change
    nothing on these aligned rows, so the rows with them count as the final solver too.
    """
    path = ROOT / "results" / "phase5" / "colab_s2" / "memory.csv"
    final = {"join_probes=True material_table=True"}
    final.add("join_probes=True material_table=True pad_rows=True")
    above = {}  # (variant, precision): measured over counted, in percent
    mebibytes = set()  # measured less counted, in single
    for row in read(path):
        if row["case"] != "box-cpml-256" or row["variant"] not in final | {"plain"}:
            continue
        variant = "plain" if row["variant"] == "plain" else "final"
        excess = int(row["measured"]) - int(row["counted"])
        percent = round(100 * excess / int(row["counted"]), 2)
        above.setdefault((variant, row["precision"]), set()).add(percent)
        if row["precision"] == "float32":
            mebibytes.add((variant, round(excess / 2**20)))
    assert mebibytes == {(variant, n) for variant in ("plain", "final") for n in (12, 14)}
    assert above == {
        ("plain", "float32"): {1.45, 1.69},
        ("plain", "float64"): {0.0, 0.12},
        ("final", "float32"): {2.44, 2.84},
        ("final", "float64"): {0.0, 0.21},
    }
    limit = 100 * bench_fdtd.T35_LIMIT
    assert max(above["plain", "float32"]) < limit < min(above["final", "float32"])


# What the host holds while the final solver of a curve is made in double: the model, the noise,
# and the problem with its material table, which takes temporary copies of ca and cb.
HOST_PEAK = """
import sys

sys.path.insert(0, "scripts")
import bench_fdtd
from pcbfield.fdtd_compiled import CompiledProblem

before = bench_fdtd.kilobytes("/proc/self/status", "VmRSS")
model = bench_fdtd.CASES["box-cpml-128"].build()
noise = bench_fdtd.Noise(model)
bench_fdtd.fdtd_cases.start_from_noise(noise, model)
problem = CompiledProblem(model, "float64")
problem.add_material_table()
print(bench_fdtd.kilobytes("/proc/self/status", "VmHWM") - before)
"""


@pytest.mark.skipif(not Path("/proc/self/status").exists(), reason="needs Linux")
def test_host_memory_of_the_final_solver_in_double(bench_fdtd):
    """It stays below what fits_in_host_memory asks for, also with the table (D-049).

    In a process of its own, whose peak belongs to this alone. Fixed costs make a small box look
    worse per point than a large one.
    """
    done = subprocess.run(
        [sys.executable, "-c", HOST_PEAK], cwd=ROOT, capture_output=True, text=True, check=True
    )
    per_point = int(done.stdout) / 128**3
    assert per_point < bench_fdtd.HOST_BYTES_PER_POINT


def test_fmad_stage_runs_its_two_cases(bench_fdtd, stand_in, tmp_path, cuda_module, monkeypatch):
    for build in (True, False):
        monkeypatch.setattr(cuda_module, "fused_multiply_adds", build)
        assert bench_fdtd.main(["fmad", "--device", "cuda", "--output", str(tmp_path)]) == 0
    rows = read(tmp_path / "throughput.csv")[::5]
    assert [(row["fused_multiply_adds"], row["case"], row["precision"]) for row in rows] == [
        (build, case, precision)
        for build in ("True", "False")
        for case in ("box-cpml-192", "via20")
        for precision in ("float32", "float64")
    ]
    assert {row["stage"] for row in rows} == {"fmad"}


@pytest.mark.parametrize(
    ("times", "median", "verdict", "status"),
    [
        ((1, 1.02, 1.02, 1), 0.980, "loses less than 3 %", 0),
        ((1, 1.04, 1.04, 1), 0.962, "loses 3 % or more", 0),
        # Each run is compared with its neighbor, so a GPU that gets slower does not decide.
        ((1, 1.01, 1.03, 1.02), 0.990, "loses less than 3 %", 0),
        ((1, 0.8, 0.8, 1), 1.25, "loses less than 3 %", 0),
        ((1, 1.1, 1.1, 1.04), 0.927, "the two normal runs differ", 1),
        ((1, 1.1, 1.1, 0.96), 0.891, "the two normal runs differ", 1),
    ],
)
def test_builds_are_compared_by_the_last_of_four_processes(
    bench_fdtd, stand_in, tmp_path, cuda_module, monkeypatch, times, median, verdict, status
):
    monkeypatch.setattr(bench_fdtd, "run", lambda command: (0, "the commit"))  # git takes a while

    def run_fmad(build, time, *more):
        # A step is short, so that rounding the number of steps changes nothing.
        stand_in.run_seconds = lambda solver, steps: 1e-5 * time * steps
        monkeypatch.setattr(cuda_module, "fused_multiply_adds", build)
        return bench_fdtd.main(["fmad", "--device", "cuda", "--output", str(tmp_path), *more])

    assert run_fmad(False, 9, "--session", "another") == 0  # not one of the four
    found = []
    for build, time in zip((True, False, False, True), times, strict=True):
        assert not (tmp_path / "verdicts.csv").exists()
        found.append(run_fmad(build, time))
    assert found == [0, 0, 0, status]
    rows = read(tmp_path / "verdicts.csv")
    assert [(row["case"], row["precision"]) for row in rows] == [
        (case, precision)
        for case in ("box-cpml-192", "via20")
        for precision in ("float32", "float64")
    ]
    for row in rows:
        assert (row["change"], row["verdict"]) == ("PCBFIELD_FMAD=OFF", verdict)
        assert float(row["median"]) == pytest.approx(median, abs=1e-3)
        pairs = sorted([times[0] / times[1], times[3] / times[2]])
        found = [float(row["smallest"]), float(row["largest"])]
        assert found == pytest.approx(pairs, abs=1e-3)
    tests = [row for row in read(tmp_path / "correctness.csv") if row["test"] != "T35"]
    assert {row["result"] for row in tests} == {"FAIL" if status else "pass"}


def test_builds_are_not_compared_if_a_process_stopped_early(
    bench_fdtd, stand_in, tmp_path, cuda_module, monkeypatch, capsys
):
    path = tmp_path / "throughput.csv"
    for n, build in enumerate((True, False, False, True)):
        monkeypatch.setattr(cuda_module, "fused_multiply_adds", build)
        status = bench_fdtd.main(["fmad", "--device", "cuda", "--output", str(tmp_path)])
        if n == 1:  # its last run is missing: via20 in double
            path.write_text("".join(path.read_text().splitlines(keepends=True)[:-1]))
    assert status == 1
    assert "via20 float64: a process did not finish" in capsys.readouterr().out
    assert len(read(tmp_path / "verdicts.csv")) == 3


def test_cpu_curves_run_in_processes_of_their_own(bench_fdtd, tmp_path, cuda_module):
    command = [sys.executable, str(SCRIPT), "curves", "--device", "cpu", "--quick"]
    command += ["--threads", "1", "2", "--cases", "box-cpml-64", "--precisions", "float64"]
    command += ["--output", str(tmp_path)]
    done = subprocess.run(command, cwd=ROOT, capture_output=True, text=True)
    assert done.returncode == 0, done.stderr
    rows = read(tmp_path / "throughput.csv")
    processes = [("1", "1"), ("2", "1"), ("1", "1 again"), ("2", "1 again")]
    assert [(row["threads"], row["attempt"]) for row in rows] == [
        p for p in processes for _ in "12345"
    ]
    assert len({row["started"] for row in rows}) == 4
    assert all(float(row["seconds"]) > 0 and int(row["points"]) == 24**3 for row in rows)
    assert {row["x86_64_v3"] for row in rows} == {str(cuda_module.x86_64_v3)}
    memory = read(tmp_path / "memory.csv")
    assert [(row["threads"], row["attempt"]) for row in memory] == processes
    assert {row["measured_of"] for row in memory} == {"model and solver"}
    for row in memory:
        assert int(row["counted"]) >= 12 * 24**3 * 8  # six fields, ca and cb
        assert int(row["measured"]) >= int(row["counted"])
    tests = read(tmp_path / "correctness.csv")
    assert [(row["threads"], row["result"]) for row in tests] == [
        ("1", "not judged"),  # the times of a rehearsal mean nothing
        ("2", "not judged"),
    ]


def test_cpu_curve(bench_fdtd, stand_in, tmp_path, monkeypatch):
    """The length of a timed run on a CPU, and that the peak of the memory counts."""
    stand_in.device = "cpu"
    sizes = {"MemAvailable": 1e12, "VmRSS": 1000, "VmHWM": 5000}
    monkeypatch.setattr(bench_fdtd, "kilobytes", lambda path, name: sizes[name])
    monkeypatch.setattr(bench_fdtd.os, "getloadavg", lambda: (0.25, 8, 9))
    monkeypatch.setattr(bench_fdtd, "power_source", lambda: "battery")
    command = ["curves", "--child", "2", "--device", "cpu", "--cases", "box-cpml-64"]
    command += ["--precisions", "float32", "--output", str(tmp_path)]
    assert bench_fdtd.main(command) == 0
    (solver,) = stand_in.solvers
    assert solver.runs[:2] == [1, 50]  # one step for the memory, then the warm-up
    rows = read(tmp_path / "throughput.csv")
    assert [row["steps"] for row in rows] == ["2000"] * 5  # 2 s at 1 ms per step
    assert {(row["load_before"], row["load_after"]) for row in rows} == {("0.25", "0.25")}
    assert {row["power_source_before"] + row["power_source_after"] for row in rows} == {
        "batterybattery"
    }
    assert {row["attempt"] for row in rows} == {"2"}
    (memory,) = read(tmp_path / "memory.csv")
    assert (memory["counted"], memory["measured"]) == ("1000", "4000")


class Processes:
    """Takes the place of the processes of the CPU curves. Each writes its five rows."""

    def __init__(self, module):
        self.module = module
        self.started = []  # (python, options)
        self.no_rows = lambda options: None  # or the exit status of a process that writes none
        self.seconds_per_step = lambda python, options: 1e-3
        self.identical = 0  # exit status of analysis/phase5_identical.py

    def run(self, command, env=None):
        if command[1].endswith("phase5_identical.py"):
            self.started.append((command[0], "identical"))
            return SimpleNamespace(returncode=self.identical)
        python, script, *arguments = command
        assert script == str(SCRIPT)
        options = self.module.parse(arguments)
        options.n = int(env["OMP_NUM_THREADS"])
        self.started.append((python, options))
        if (status := self.no_rows(options)) is not None:
            return SimpleNamespace(returncode=status)
        for factor in (1, 1, 1, 2, 3):  # the median is 1
            seconds = 10 * factor * self.seconds_per_step(python, options)
            with (options.output / "throughput.csv").open("a", newline="") as file:
                writer = csv.DictWriter(file, self.module.TIMED)
                if file.tell() == 0:
                    writer.writeheader()
                writer.writerow({"steps": 10, "seconds": seconds, "attempt": options.child})
        return SimpleNamespace(returncode=0)


@pytest.fixture
def processes(bench_fdtd, monkeypatch):
    processes = Processes(bench_fdtd)
    git = SimpleNamespace(returncode=0, stdout="abc")

    def run(command, **options):
        return git if command[0] == "git" else processes.run(command, **options)

    monkeypatch.setattr(bench_fdtd, "describe_machine", dict)
    monkeypatch.setattr(bench_fdtd.os, "cpu_count", lambda: 6)
    monkeypatch.setattr(bench_fdtd.subprocess, "run", run)
    return processes


def test_default_curves_of_the_cpu_solvers(bench_fdtd, processes, tmp_path):
    """The processes that are started, without starting them."""
    both = ("float32", "float64")
    # Every second one fails. The others still run.
    processes.no_rows = lambda options: None if len(processes.started) % 2 else 1
    for device, threads, cases in (
        ("cpu", (1, 6), [*(f"box-cpml-{n}" for n in (64, 128, 192, 256)), "via80"]),
        ("numpy", (1,), ["box-cpml-64", "box-cpml-128"]),
    ):
        processes.started.clear()
        command = ["curves", "--device", device, "--output", str(tmp_path), "--session", "s"]
        assert bench_fdtd.main(command) == 1
        # At the end the first case once more.
        order = [("1", case) for case in cases] + [("1 again", cases[0])]
        assert [(o.child, *o.cases, o.n, *o.precisions) for _, o in processes.started] == [
            (*which, n, precision) for which in order for n in threads for precision in both
        ]
        for python, o in processes.started:
            assert (o.stage, o.device, o.quick, o.any_load) == ("curves", device, False, False)
            assert (python, o.output, o.session) == (sys.executable, tmp_path.resolve(), "s")


# ---- an idle laptop ------------------------------------------------------------------------------


@pytest.mark.parametrize(
    ("power", "wsl", "windows", "reasons"),
    [
        ("AC", 0.49, [9, 0, 9], 0),
        ("battery", 0.49, [9, 0, 9], 1),
        ("unknown", 0.49, [9, 0, 9], 1),
        ("AC", 0.5, [9, 0, 9], 1),
        ("AC", 0.49, [10, 0, 0], 1),  # one sample is enough, wherever it is
        ("AC", 0.49, [0, 0, 10], 1),
        ("AC", 0.49, [0, 0], 1),
        ("AC", 0.49, [], 1),
        ("battery", 3.0, [28, 54, 40], 3),
    ],
)
def test_when_the_laptop_is_idle(bench_fdtd, power, wsl, windows, reasons):
    assert len(bench_fdtd.why_not_idle(power, wsl, windows)) == reasons


@pytest.fixture
def laptop(bench_fdtd, processes, monkeypatch):
    """A laptop with made-up loads. Its answers are used up one by one, the last one stays."""
    laptop = SimpleNamespace(power="AC", loads=[0.1], windows=[[1, 2, 3]], slept=[])

    def next_of(values):
        return values.pop(0) if len(values) > 1 else values[0]

    release = "6.6.87.2-microsoft-standard-WSL2"  # what this laptop says
    monkeypatch.setattr(bench_fdtd.platform, "release", lambda: release)
    monkeypatch.setattr(bench_fdtd, "power_source", lambda: laptop.power)
    monkeypatch.setattr(bench_fdtd.os, "getloadavg", lambda: (next_of(laptop.loads), 8, 9))
    monkeypatch.setattr(bench_fdtd, "ask_windows", lambda: (next_of(laptop.windows), "Balanced"))
    monkeypatch.setattr(
        bench_fdtd, "sleep", lambda s: laptop.slept.append((s, len(processes.started)))
    )
    return laptop


CURVE = ["curves", "--device", "cpu", "--threads", "8", "--cases", "box-cpml-64", "via80"]
CURVE += ["--precisions", "float32", "--output"]


def test_curves_wait_until_the_laptop_is_idle(bench_fdtd, processes, laptop, tmp_path):
    laptop.loads = [3.0, 0.2, 0.1]
    laptop.windows = [[1, 1, 1], [1, 30, 1], [4, 5, 6]]
    assert bench_fdtd.main([*CURVE, str(tmp_path)]) == 0
    assert laptop.slept == [(30, 0)] * 2 and len(processes.started) == 3
    rows = read(tmp_path / "gate.csv")
    assert [(row["load"], row["windows_loads"]) for row in rows] == [
        ("3.0", "1 1 1"),
        ("0.2", "1 30 1"),
        ("0.1", "4 5 6"),
    ]
    assert [row["result"] == "idle" for row in rows] == [False, False, True]
    assert {(row["power_source"], row["power_plan"]) for row in rows} == {("AC", "Balanced")}


def test_curves_are_refused_if_the_laptop_stays_busy(bench_fdtd, processes, laptop, tmp_path):
    laptop.windows = [[1, 28, 1]]
    assert bench_fdtd.main([*CURVE, str(tmp_path)]) == 1
    assert processes.started == [] and not (tmp_path / "throughput.csv").exists()
    assert len(read(tmp_path / "gate.csv")) == 15
    # Not asked: rehearsals, and trials, which say in every row what they are.
    assert bench_fdtd.main([*CURVE, str(tmp_path), "--quick"]) == 0
    assert bench_fdtd.main([*CURVE, str(tmp_path), "--any-load"]) == 0
    assert len(read(tmp_path / "gate.csv")) == 15
    assert [options.any_load for _, options in processes.started] == [False] * 3 + [True] * 3
    columns = bench_fdtd.Bench(bench_fdtd.parse([*CURVE, str(tmp_path), "--any-load"])).columns
    assert columns["session"] == "trial (machine not steady)"


@pytest.mark.parametrize("device", ["cpu", "numpy"])
def test_curves_are_refused_on_battery(bench_fdtd, processes, laptop, tmp_path, device):
    laptop.power = "battery"
    command = ["curves", "--device", device, "--output", str(tmp_path)]
    assert bench_fdtd.main(command) == 1
    assert processes.started == []
    assert {row["power_source"] for row in read(tmp_path / "gate.csv")} == {"battery"}


@pytest.mark.parametrize(
    ("moved", "results"),
    [
        ([1.09], ["steady"]),
        ([0.91], ["steady"]),
        ([1.11, 1], ["machine not steady", "steady"]),
        ([0.89, 1.2], ["machine not steady"] * 2),  # only repeated once
    ],
)
def test_machine_that_was_not_steady(bench_fdtd, processes, laptop, tmp_path, moved, results):
    """The time of the first case moves by this factor from the beginning to the end."""

    def seconds_per_step(python, options):
        attempt, *again = options.child.split()
        if options.cases != ["box-cpml-64"]:
            return 5e-3
        return 1e-3 * (moved[int(attempt) - 1] if again else 1)

    processes.seconds_per_step = seconds_per_step
    assert bench_fdtd.main([*CURVE, str(tmp_path)]) == 0
    attempts = [str(n) for n in range(1, len(moved) + 1)]
    assert [(o.child, *o.cases) for _, o in processes.started] == [
        row
        for n in attempts
        for row in ((n, "box-cpml-64"), (n, "via80"), (f"{n} again", "box-cpml-64"))
    ]
    rows = read(tmp_path / "correctness.csv")
    assert [(row["attempt"], row["result"]) for row in rows] == list(
        zip(attempts, results, strict=True)
    )
    assert [float(row["value"]) for row in rows] == pytest.approx(moved)
    assert {(row["case"], row["threads"], row["precision"]) for row in rows} == {
        ("box-cpml-64", "8", "float32")
    }
    # The laptop has to be idle before each attempt.
    assert [row["attempt"] for row in read(tmp_path / "gate.csv")] == attempts


@pytest.mark.parametrize("threads", [1, 8])
@pytest.mark.parametrize("precision", ["float32", "float64"])
def test_one_curve_that_moved_is_enough(
    bench_fdtd, processes, laptop, tmp_path, threads, precision
):
    """Only one of the four curves of the first case gets 11 % slower, in the first attempt."""
    moved = ("1 again", threads, [precision])
    processes.seconds_per_step = lambda python, options: (
        1.11e-3 if (options.child, options.n, options.precisions) == moved else 1e-3
    )
    command = ["curves", "--device", "cpu", "--threads", "1", "8", "--cases", "box-cpml-64"]
    assert bench_fdtd.main([*command, "--output", str(tmp_path)]) == 0
    rows = read(tmp_path / "correctness.csv")
    assert [row["attempt"] for row in rows] == ["1"] * 4 + ["2"] * 4
    assert [
        (row["attempt"], row["threads"], row["precision"])
        for row in rows
        if row["result"] == "machine not steady"
    ] == [("1", str(threads), precision)]


@pytest.mark.parametrize("status", [0, 1])  # skipped for lack of memory, or died
def test_missing_time_is_no_reason_to_measure_again(
    bench_fdtd, processes, laptop, tmp_path, status
):
    processes.no_rows = lambda options: status if options.child == "1 again" else None
    assert bench_fdtd.main([*CURVE, str(tmp_path)]) == status
    assert [row["attempt"] for row in read(tmp_path / "gate.csv")] == ["1"]
    assert not (tmp_path / "correctness.csv").exists()


def test_other_machines_run_the_curves_only_once(bench_fdtd, processes, tmp_path):
    """On Colab there is no Windows to ask and no time for a second attempt."""
    processes.seconds_per_step = lambda python, options: 2e-3 if "again" in options.child else 1e-3
    assert bench_fdtd.main([*CURVE, str(tmp_path)]) == 0
    assert len(processes.started) == 3 and not (tmp_path / "gate.csv").exists()
    assert [row["result"] for row in read(tmp_path / "correctness.csv")] == ["machine not steady"]


def test_what_windows_answers(bench_fdtd, monkeypatch, capsys):
    """The text is the one of this laptop, with other loads."""
    text = (
        b"3\r\n6\r\n13\r\nPower Scheme GUID: 381b4222-f694-41f0-9685-ff5bb260df2e  (Balanced)\r\n"
    )

    def answer(command, **options):
        assert command[0] == "powershell.exe" and "$samples -lt 3" in command[-1]
        return SimpleNamespace(stdout=text)

    monkeypatch.setattr(bench_fdtd.subprocess, "run", answer)
    plan = "381b4222-f694-41f0-9685-ff5bb260df2e  (Balanced)"
    assert bench_fdtd.ask_windows() == ([3, 6, 13], plan)

    def hang(command, timeout, **options):
        raise subprocess.TimeoutExpired(command, timeout)

    monkeypatch.setattr(bench_fdtd.subprocess, "run", hang)
    assert bench_fdtd.ask_windows() == ([], "unknown")
    assert "Windows did not answer" in capsys.readouterr().out


# ---- the trial of compiler flags -----------------------------------------------------------------


@pytest.fixture
def flags_trial(bench_fdtd, processes, laptop, tmp_path, monkeypatch):
    """Runs the stage with /new/python as the other build."""
    builds = {sys.executable: (0, "False\n"), "/new/python": (0, "True\n")}
    real_run = bench_fdtd.run
    monkeypatch.setattr(
        bench_fdtd, "run", lambda c: builds[c[0]] if c[0] in builds else real_run(c)
    )
    command = ["flags", "--device", "cpu", "--flags-python", "/new/python"]
    command += ["--output", str(tmp_path)]
    trial = SimpleNamespace(builds=builds)
    trial.run = lambda *more: bench_fdtd.main([*command, *more])
    return trial


def test_flags_trial(flags_trial, processes, tmp_path, capsys):
    """What runs, in which order, and the gain of each case."""
    gains = {("box-cpml-128", "float32"): 1.19, ("box-cpml-128", "float64"): 1.21}
    gains |= {("via80", "float32"): 1.5, ("via80", "float64"): 0.8}

    def seconds_per_step(python, options):
        case = (*options.cases, *options.precisions)
        return 1e-3 / (gains[case] if python == "/new/python" else 1)

    processes.seconds_per_step = seconds_per_step
    assert flags_trial.run() == 0
    assert processes.started[0] == ("/new/python", "identical")
    old, new = sys.executable, "/new/python"
    assert [(p, o.child, *o.cases, *o.precisions) for p, o in processes.started[1:]] == [
        (python, attempt, *case)
        for case in gains
        for python, attempt in ((old, "1"), (new, "1"), (new, "1 again"), (old, "1 again"))
    ]
    assert {(o.stage, o.n) for _, o in processes.started[1:]} == {("flags", 6)}
    rows = read(tmp_path / "verdicts.csv")
    assert {(row["case"], row["precision"]): float(row["median"]) for row in rows} == pytest.approx(
        gains
    )
    assert [row["verdict"] for row in rows] == [
        "less than 20 %",
        "at least 20 %",
        "at least 20 %",
        "less than 20 %",
    ]
    assert "Smallest gain 0.800" in capsys.readouterr().out


@pytest.mark.parametrize("slower", [sys.executable, "/new/python"])
def test_flags_trial_on_a_machine_that_is_not_steady(flags_trial, processes, tmp_path, slower):
    """One of the builds gets 11 % slower until its second process, only in the first curve."""
    moved = (slower, "1 again", ["box-cpml-128"], ["float32"])

    def seconds_per_step(python, options):
        new = 1e-3 / (2 if python == "/new/python" else 1)
        this = (python, options.child, options.cases, options.precisions)
        return new * (1.11 if this == moved else 1)

    processes.seconds_per_step = seconds_per_step
    assert flags_trial.run() == 0
    assert [(row["attempt"], row["verdict"]) for row in read(tmp_path / "verdicts.csv")] == [
        ("1", "machine not steady"),
        *[("1", "at least 20 %")] * 3,
        *[("2", "at least 20 %")] * 4,
    ]


@pytest.mark.parametrize("status", [0, 1])
def test_flags_trial_fails_if_a_process_gives_no_rows(flags_trial, processes, tmp_path, status):
    processes.no_rows = lambda options: status if options.child == "1 again" else None
    assert flags_trial.run() == 1
    assert [row["attempt"] for row in read(tmp_path / "gate.csv")] == ["1"]
    assert not (tmp_path / "verdicts.csv").exists()


def test_flags_trial_at_any_load_has_no_verdict(flags_trial, tmp_path):
    assert flags_trial.run("--any-load") == 0
    assert {row["verdict"] for row in read(tmp_path / "verdicts.csv")} == {"not judged"}


def test_flags_that_change_the_numbers_are_not_timed(flags_trial, processes, tmp_path):
    processes.identical = 1
    assert flags_trial.run() == 1
    assert processes.started == [("/new/python", "identical")]
    (row,) = read(tmp_path / "correctness.csv")
    assert (row["test"], row["result"]) == ("identical to NumPy", "FAIL")


@pytest.mark.parametrize("python", [sys.executable, "/new/python"])
def test_flags_trial_refuses_the_wrong_builds(flags_trial, processes, python):
    old, new = (0, "False\n"), (0, "True\n")
    flags_trial.builds[python] = new if python == sys.executable else old
    with pytest.raises(SystemExit, match="PCBFIELD_X86_64_V3"):
        flags_trial.run()
    assert processes.started == []


# ---- the machine ---------------------------------------------------------------------------------


def test_steady_stage(bench_fdtd, stand_in, tmp_path, cuda_module, monkeypatch):
    """T34, with a clock that first is right, then is slower, then has a fixed cost per run."""

    def results(factor, *more, fixed=0.0):
        """Exit status and what T34 found in this call. Double takes three times as long."""

        def seconds(solver, steps):
            return fixed + factor * {"float32": 1e-3, "float64": 3e-3}[solver.dtype] * steps

        stand_in.run_seconds = seconds
        stand_in.events.clear()
        path = tmp_path / "correctness.csv"
        old = len(read(path)) if path.exists() else 0
        status = bench_fdtd.main(["steady", "--device", "cuda", "--output", str(tmp_path), *more])
        found = {"float32": {}, "float64": {}}
        for row in read(path)[old:]:
            if row["test"] != "T35":
                found[row["precision"]][row["test"]] = round(float(row["value"]), 3), row["result"]
        return status, found

    def in_both(found):
        return {"float32": found, "float64": found}

    twice, drift = "T34 2N over N", "T34 end over start"
    assert results(1) == (0, in_both({twice: (2, "pass")}))
    # What ran: the box with 256 points per edge, from noise, with the warm-up.
    assert [event[1] for event in stand_in.events if event[0] == "build"] == ["box-cpml-256"]
    for solver, steps in zip(stand_in.solvers, (1000, 333), strict=True):  # 1 s each
        assert solver.options == PLAIN and solver.start.keys() == {"Ex", "Ey", "Ez"}
        assert solver.runs[0] == 50
        assert solver.runs[-20:] == [steps // 10, steps, 2 * steps // 10, 2 * steps] * 5

    assert results(1.04) == (0, in_both({twice: (2, "pass"), drift: (1.04, "pass")}))
    # Compared with the first one, not with the one before.
    assert results(1.06) == (1, in_both({twice: (2, "pass"), drift: (1.06, "FAIL")}))
    # Another session or another build has nothing to be compared with yet.
    assert results(1.06, "--session", "other") == (0, in_both({twice: (2, "pass")}))
    other_build = not cuda_module.fused_multiply_adds
    monkeypatch.setattr(cuda_module, "fused_multiply_adds", other_build)
    assert results(1.06) == (0, in_both({twice: (2, "pass")}))

    status, found = results(1, fixed=0.07)
    assert status == 1 and {tests[twice][1] for tests in found.values()} == {"FAIL"}
    # The runs of a rehearsal are too short to judge the clock.
    status, found = results(1, "--quick", fixed=0.07)
    assert status == 0 and {tests[twice][1] for tests in found.values()} == {"not judged"}


@pytest.mark.parametrize(("result", "status"), [(2, 0), (1.9999999, 1)])
def test_triad(bench_fdtd, stand_in, tmp_path, cuda_module, monkeypatch, capsys, result, status):
    runs = []

    def run(launches):
        runs.append(launches)
        stand_in.now += 5e-3 * launches

    def make_triad(b, c, s):
        assert b.shape == c.shape == (64 * 1024 * 1024,)  # 256 MiB each
        assert b.dtype == c.dtype == np.float32
        assert (b[0], c[0], s) == (1, 0, 0.5)
        return SimpleNamespace(run=run, values=lambda: np.array([result], np.float32))

    monkeypatch.setattr(cuda_module, "make_triad", make_triad)
    command = ["triad", "--device", "cuda", "--output", str(tmp_path)]
    assert bench_fdtd.main(command) == status
    assert runs[0] == 50 and runs[-10:] == [20, 200] * 5
    # 200 launches in 1 s, each with 2^26 points that read 8 bytes and write 4.
    assert "161.1 GB/s" in capsys.readouterr().out
    rows = read(tmp_path / "throughput.csv")
    assert [(row["case"], row["points"], row["steps"]) for row in rows] == [
        ("triad", str(64 * 1024 * 1024), "200")
    ] * 5


def test_state_of_the_gpu(bench_fdtd, monkeypatch, capsys):
    """The text is made up in the form that --format=csv,noheader,nounits gives."""
    answer = 0, "1590, 5000, 54, 67.31, 0x0000000000000004, Enabled\n"
    monkeypatch.setattr(bench_fdtd, "run", lambda command: answer)
    values = ("1590", "5000", "54", "67.31", "0x0000000000000004", "Enabled")
    assert bench_fdtd.gpu_state() == dict(zip(STATE, values, strict=True))
    answer = 2, 'Field "clocks.x" is not a valid field to query.\n'
    assert set(bench_fdtd.gpu_state().values()) == {"unknown"}
    assert "not a valid field" in capsys.readouterr().out


def test_case_that_does_not_fit_is_skipped(bench_fdtd, stand_in, tmp_path, monkeypatch, capsys):
    """320 points per edge at 220 bytes each are 7.2 GB."""
    sizes = {"MemAvailable": 7.0e9, "VmRSS": 0}
    monkeypatch.setattr(bench_fdtd, "kilobytes", lambda path, name: sizes[name])
    case = replace(bench_fdtd.CASES["box-cpml-320"], points=320**3)
    monkeypatch.setitem(bench_fdtd.CASES, "box-cpml-320", case)
    command = ["curves", "--device", "cuda", "--output", str(tmp_path), "--cases"]
    assert bench_fdtd.main([*command, "box-cpml-320", "box-cpml-64"]) == 0
    assert "SKIPPED box-cpml-320" in capsys.readouterr().out
    assert {row["case"] for row in read(tmp_path / "throughput.csv")} == {"box-cpml-64"}


# ---- cases and arguments -------------------------------------------------------------------------


def test_cases_are_those_of_the_design_log(bench_fdtd):
    cases = bench_fdtd.CASES
    six_layer = load_stackup(ROOT / "examples" / "stackups" / "six_layer.yaml")
    points = {name: int(np.prod(shape)) for name, shape in BOXES.items()} | VIAS
    assert {name: case.points for name, case in cases.items()} == points
    for name, shape in BOXES.items():  # what is built, as building the large ones takes too long
        build = cases[name].build
        assert (build.func, build.args, build.keywords) == (
            bench_fdtd.box_model,
            (shape, "cpml" if "cpml" in name else "pec"),
            {},
        )
    for name in ("box-cpml-64", "box-pec-64", "rows-255"):
        model = cases[name].build()
        assert model.shape == BOXES[name]
        assert model.pml_cells == ((10,) * 3 if "cpml" in name else (0,) * 3)
        half = BOXES[name][1] // 2
        assert np.all(model.eps_r[:, :half] == 4.2) and np.all(model.eps_r[:, half:] == 1)
    band = np.arange(5, 401) * 0.05e9  # that of analysis/phase4_via.py
    for name, finest, probes, recorded in (
        ("via80", 80e-6, 60, 180),
        ("via20", 20e-6, 60, 380),
        ("via80-no-probes", 80e-6, 0, 0),
        ("via20-no-probes", 20e-6, 0, 0),
    ):
        model = cases[name].build()
        # The number of points is the same without return vias or with the source on the other line.
        via, _, _ = via3d.via_case_model(
            six_layer, "se50_L1", band, finest=finest, return_vias=True, gap=1e-3, excite=0
        )
        for axis in range(3):
            assert np.array_equal(model.lines[axis], via.model.lines[axis])
        assert np.array_equal(model.eps_r, via.model.eps_r)
        for field, conducting in via.model.is_pec.items():
            assert np.array_equal(model.is_pec[field], conducting)
        for source, expected in zip(model.sources, via.model.sources, strict=True):
            assert source.points.field == expected.points.field
            assert np.array_equal(source.points.k, expected.points.k)
            assert np.array_equal(source.waveform, expected.waveform[:50])
        assert np.prod(model.shape) == VIAS[name]
        assert len(model.probes) == probes
        assert sum(len(points.i) for points in model.probes.values()) == recorded
        # They end within the 50 steps before the first timed run.
        assert [len(source.waveform) for source in model.sources] == [50, 50]


def test_another_model_under_the_name_of_a_case_is_refused(bench_fdtd, stand_in, tmp_path):
    bench_fdtd.CASES["via80"] = replace(bench_fdtd.CASES["via80"], points=731320)
    with pytest.raises(ValueError, match="via80"):
        bench_fdtd.main(
            ["curves", "--device", "cuda", "--cases", "via80", "--output", str(tmp_path)]
        )


@pytest.mark.parametrize(
    "arguments",
    [
        ["changes", "--device", "cpu"],  # only as a rehearsal
        ["fmad", "--device", "cpu"],
        ["triad", "--device", "cpu"],
        ["changes", "--device", "numpy", "--quick"],
        ["changes", "--device", "cuda", "--cases", "box-cpml-64"],  # no change is about it
        ["changes", "--device", "cuda", "--changes", "no_such_change"],
        ["curves", "--device", "cuda", "--changes", "material_table"],
        ["changes", "--device", "cuda", "--changes", "slabs"],  # no longer there (D-048)
        ["curves", "--device", "cuda", "--cases", "box-cpml-65"],
        ["curves", "--device", "cuda", "--threads", "1"],  # they would be ignored
        ["curves", "--device", "numpy", "--threads", "2"],
        ["steady", "--device", "cpu"],
        ["flags", "--device", "cpu"],  # where is the other build?
        ["flags", "--device", "cuda", "--flags-python", "python"],
        ["curves", "--device", "cuda", "--any-load"],
    ],
)
def test_arguments_that_make_no_sense_are_refused(bench_fdtd, tmp_path, arguments):
    with pytest.raises(SystemExit):
        bench_fdtd.parse([*arguments, "--output", str(tmp_path)])


def test_trial_cannot_write_into_the_results(bench_fdtd):
    command = ["curves", "--device", "cpu", "--output", str(ROOT / "results" / "phase5" / "laptop")]
    assert bench_fdtd.parse(command).output.name == "laptop"
    with pytest.raises(SystemExit):
        bench_fdtd.parse([*command, "--any-load"])
