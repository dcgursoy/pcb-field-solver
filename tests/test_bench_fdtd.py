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
SLABS = ["slab=1", "slab=2", "slab=4", "slab=16"]
CHANGES = {
    ("via80", "float32"): JOIN,
    ("via80", "float64"): JOIN,
    ("via20", "float32"): JOIN + BLOCKS + SLABS,
    ("via20", "float64"): JOIN + SLABS,
    ("box-cpml-256", "float32"): JOIN + BLOCKS + SLABS,
    ("box-cpml-256", "float64"): JOIN + SLABS,
    ("box-cpml-192", "float32"): SLABS,
    ("box-cpml-192", "float64"): SLABS,
}


@pytest.fixture
def bench_fdtd(cuda_module, monkeypatch):
    monkeypatch.syspath_prepend(SCRIPT.parent)  # the script imports its neighbor gpu_check.py
    spec = importlib.util.spec_from_file_location("bench_fdtd", SCRIPT)
    module = importlib.util.module_from_spec(spec)
    monkeypatch.setitem(sys.modules, "bench_fdtd", module)  # its dataclasses look themselves up
    spec.loader.exec_module(module)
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
        self.wrong = {}  # label of a variant: the field or probe in which it is wrong

    def free_device_bytes(self):
        self.events.append(("free",))
        return self.free

    def make_solver_class(stand_in):
        class Solver:
            def __init__(self, model, device, dtype, problem, **options):
                assert (
                    device == stand_in.device and problem.model is model and problem.dtype == dtype
                )
                self.model, self.dtype, self.options = model, dtype, options
                self.label = " ".join(f"{k}={v}" for k, v in options.items()) or "plain"
                self.probes = problem.probes
                self.start, self.runs = {}, []
                cuda_options = stand_in.module.CudaOptions()
                for name, value in options.items():
                    setattr(cuda_options, name, value)
                self.launched = stand_in.module.make_launches(model.shape, cuda_options)
                stand_in.free -= 1000 + stand_in.extra_bytes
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
                return values

            def field(self, name):
                return self._values(name, self.model.shape)

            def probe(self, name):
                return self._values(name, sum(self.runs))

            def launches(self):
                return self.launched

            def probe_launches(self):
                return 7 * self.runs[-1]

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
    speed = {"join_probes=True": 1.25, "block_z=1 block_y=128": 0.25, "slab=4": 1.02}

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
                block = solver.launched[0].block
                assert row["block"] == f"{block[0]}x{block[1]}"
                assert int(row["planes"]) == solver.launched[0].grid[2]
                assert int(row["update_launches"]) == len(solver.launched)
                assert int(row["probe_launches"]) == 7 * steps
                # The state of the GPU right before and right after this run, not of another one.
                assert float(row["sm_mhz_after"]) - float(row["sm_mhz_before"]) == pytest.approx(
                    1.1 * float(row["seconds"])
                )

            found, verdicts = verdicts[0], verdicts[1:]
            assert (found["case"], found["precision"], found["change"]) == (case, precision, change)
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
    assert (
        len([row for row in tests if row["test"] == "T33"]) == sum(map(len, CHANGES.values())) + 8
    )


@pytest.mark.parametrize("where", ["Hz", "a"])  # a field, and the probe of the via
def test_wrong_variant_is_not_timed(bench_fdtd, stand_in, tmp_path, where):
    """T33: one number that is wrong in its last bit is enough."""
    stand_in.wrong = {"join_probes=True": where}
    command = ["changes", "--device", "cuda", "--cases", "via20", "--output", str(tmp_path)]
    assert bench_fdtd.main([*command, "--precisions", "float32"]) == 1
    results = {row["variant"]: row["result"] for row in read(tmp_path / "correctness.csv")}
    assert results.pop("join_probes=True") == "FAIL"
    assert list(results) == ["plain again", *BLOCKS, *SLABS] and set(results.values()) == {"pass"}
    timed = {row["change"] for row in read(tmp_path / "pairs.csv")}
    assert timed == {row["change"] for row in read(tmp_path / "verdicts.csv")} == set(results)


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
    command = ["changes", "--device", "cpu", "--quick", "--cases", "box-cpml-192"]
    command += ["--precisions", "float32"]
    assert bench_fdtd.main([*command, "--output", str(tmp_path)]) == 0
    assert "Plain runs in place of each change" in capsys.readouterr().out
    labels = ["plain again", *(f"plain instead of {change}" for change in SLABS)]
    rows = read(tmp_path / "pairs.csv")
    assert [row["change"] for row in rows] == [name for name in labels for _ in range(10)]
    assert {row["variant"] for row in rows} == {"plain", *labels}
    assert {row["case"] for row in rows} == {"box-cpml-192 (quick)"}
    assert {row["session"] for row in rows} == {"trial (quick)"}


# ---- curves --------------------------------------------------------------------------------------


def test_all_curves_of_the_gpu(bench_fdtd, stand_in, tmp_path, capsys):
    """Which cases run, and that the memory is read right before and after a solver is made."""
    assert bench_fdtd.main(["curves", "--device", "cuda", "--output", str(tmp_path)]) == 0
    expected = [
        (name, precision)
        for name in [*BOXES, *VIAS]
        for precision in ("float32", "float64")
        if precision == "float32" or not name.startswith("rows")
    ]
    rows = read(tmp_path / "throughput.csv")
    assert len(rows) == 5 * len(expected)
    # The tiny grids have 64 points.
    assert capsys.readouterr().out.count("median 0.064 Mpt/s") == len(expected)
    assert {(row["case"], row["precision"]) for row in rows} == set(expected)
    assert [event[1] for event in stand_in.events if event[0] == "build"] == list(bench_fdtd.CASES)
    for solver in stand_in.solvers:
        assert solver.options == {} and len(solver.start) == 3
        assert solver.runs[0] == 50 and solver.runs[-9::2] == [1000] * 5  # 1 s at 1 ms per step
        made = stand_in.events.index(("make", solver))
        kinds = [event[0] for event in stand_in.events[made - 1 : made + 3]]
        assert kinds == ["free", "make", "free", "run"]
    for n, row in enumerate(rows):
        assert (row["variant"], row["steps"], row["round"]) == ("plain", "1000", str(n % 5 + 1))
        assert float(row["seconds"]) == pytest.approx(1)

    memory = read(tmp_path / "memory.csv")
    assert {(row["case"], row["precision"]) for row in memory} == set(expected)
    for row in memory:
        assert (row["counted"], row["measured"], row["measured_of"]) == ("1000", "1000", "solver")
    tests = read(tmp_path / "correctness.csv")
    assert [(row["test"], row["case"], row["precision"], row["result"]) for row in tests] == [
        ("T35", "box-cpml-256", precision, "pass") for precision in ("float32", "float64")
    ]


@pytest.mark.parametrize(("extra", "status"), [(20, 0), (21, 1), (-21, 1)])
def test_t35(bench_fdtd, stand_in, tmp_path, extra, status):
    """The solver of the stand-in counts 1000 bytes without its probe records."""
    stand_in.extra_bytes = extra
    command = ["curves", "--device", "cuda", "--cases", "box-cpml-256", "--output", str(tmp_path)]
    assert bench_fdtd.main(command) == status
    assert {row["value"] for row in read(tmp_path / "correctness.csv")} == {str(extra / 1000)}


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


def test_cpu_curves_run_in_processes_of_their_own(bench_fdtd, tmp_path):
    command = [sys.executable, str(SCRIPT), "curves", "--device", "cpu", "--quick"]
    command += ["--threads", "1", "2", "--cases", "box-cpml-64", "--precisions", "float64"]
    command += ["--output", str(tmp_path)]
    done = subprocess.run(command, cwd=ROOT, capture_output=True, text=True)
    assert done.returncode == 0, done.stderr
    rows = read(tmp_path / "throughput.csv")
    assert [row["threads"] for row in rows] == ["1"] * 5 + ["2"] * 5
    assert len({row["started"] for row in rows}) == 2
    assert all(float(row["seconds"]) > 0 and int(row["points"]) == 24**3 for row in rows)
    memory = read(tmp_path / "memory.csv")
    assert [(row["threads"], row["measured_of"]) for row in memory] == [
        ("1", "model and solver"),
        ("2", "model and solver"),
    ]
    for row in memory:
        assert int(row["counted"]) >= 12 * 24**3 * 8  # six fields, ca and cb
        assert int(row["measured"]) >= int(row["counted"])


def test_cpu_curve(bench_fdtd, stand_in, tmp_path, monkeypatch):
    """The length of a timed run on a CPU, and that the peak of the memory counts."""
    stand_in.device = "cpu"
    sizes = {"MemAvailable": 1e12, "VmRSS": 1000, "VmHWM": 5000}
    monkeypatch.setattr(bench_fdtd, "kilobytes", lambda path, name: sizes[name])
    monkeypatch.setattr(bench_fdtd.os, "getloadavg", lambda: (0.25, 8, 9))
    command = ["curves", "--child", "--device", "cpu", "--cases", "box-cpml-64"]
    command += ["--precisions", "float32", "--output", str(tmp_path)]
    assert bench_fdtd.main(command) == 0
    (solver,) = stand_in.solvers
    assert solver.runs[:2] == [1, 50]  # one step for the memory, then the warm-up
    rows = read(tmp_path / "throughput.csv")
    assert [row["steps"] for row in rows] == ["2000"] * 5  # 2 s at 1 ms per step
    assert {(row["load_before"], row["load_after"]) for row in rows} == {("0.25", "0.25")}
    (memory,) = read(tmp_path / "memory.csv")
    assert (memory["counted"], memory["measured"]) == ("1000", "4000")


def test_default_curves_of_the_cpu_solvers(bench_fdtd, tmp_path, monkeypatch):
    """The processes that are started, without starting them."""
    started = []

    def note(command, env):
        started.append((command, env["OMP_NUM_THREADS"]))
        return SimpleNamespace(returncode=len(started) % 2)  # some fail, the others still run

    monkeypatch.setattr(bench_fdtd, "describe_machine", dict)
    monkeypatch.setattr(bench_fdtd.os, "cpu_count", lambda: 6)
    monkeypatch.setattr(bench_fdtd.subprocess, "run", note)
    both = ("float32", "float64")
    for device, threads, cases in (
        ("cpu", "16", [*(f"box-cpml-{n}" for n in (64, 128, 192, 256)), "via80"]),
        ("numpy", "1", ["box-cpml-64", "box-cpml-128"]),
    ):
        started.clear()
        command = ["curves", "--device", device, "--output", str(tmp_path), "--session", "s"]
        assert bench_fdtd.main(command) == 1
        children = [(bench_fdtd.parse(command[2:]), n) for command, n in started]
        assert [(n, *o.cases, *o.precisions) for o, n in children] == [
            (n, case, precision) for n in threads for case in cases for precision in both
        ]
        for o, _ in children:
            assert (o.stage, o.device, o.child, o.quick) == ("curves", device, True, False)
            assert (o.output, o.session) == (tmp_path.resolve(), "s")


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
        assert solver.options == {} and solver.start.keys() == {"Ex", "Ey", "Ez"}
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
        ["curves", "--device", "cuda", "--cases", "box-cpml-65"],
        ["curves", "--device", "cuda", "--threads", "1"],  # they would be ignored
        ["curves", "--device", "numpy", "--threads", "2"],
        ["steady", "--device", "cpu", "--threads", "1"],
    ],
)
def test_arguments_that_make_no_sense_are_refused(bench_fdtd, tmp_path, arguments):
    with pytest.raises(SystemExit):
        bench_fdtd.parse([*arguments, "--output", str(tmp_path)])
