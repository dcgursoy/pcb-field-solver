"""Tests of scripts/phase5_session.py and of the notebook that calls it.

The stages themselves are rehearsed by scripts/phase5_session.sh N --device cpu --quick, also in CI.
Here small shell commands take their place, to see what becomes of stages that go wrong.
"""

import ast
import csv
import importlib.util
import json
import os
import re
import subprocess
import sys
import time
from pathlib import Path

import pytest

from pcbfield import fdtd_cases

ROOT = Path(__file__).resolve().parent.parent
SCRIPTS = ROOT / "scripts"
NOTEBOOK = ROOT / "notebooks" / "colab_benchmark.ipynb"
SESSION_1 = ROOT / "results" / "phase5" / "colab_s1"
SESSION_2 = ROOT / "results" / "phase5" / "colab_s2"


def load(name, monkeypatch):
    monkeypatch.syspath_prepend(SCRIPTS)  # the scripts import their neighbors
    spec = importlib.util.spec_from_file_location(name, SCRIPTS / f"{name}.py")
    module = importlib.util.module_from_spec(spec)
    monkeypatch.setitem(sys.modules, name, module)  # its dataclasses look themselves up
    spec.loader.exec_module(module)
    return module


@pytest.fixture
def phase5_session(monkeypatch):
    return load("phase5_session", monkeypatch)


@pytest.fixture
def run_stages(phase5_session, monkeypatch, tmp_path):
    """Run these stages as a session and return (exit status, status.json)."""

    def run_stages(stages, *arguments):
        monkeypatch.setattr(phase5_session, "SESSIONS", {1: lambda *_: stages})
        status = phase5_session.main(["1", "--output", str(tmp_path), *arguments])
        return status, json.loads((tmp_path / "status.json").read_text())

    return run_stages


def shell(phase5_session, name, command, group="checks", minutes=1, **options):
    return phase5_session.Stage(name, group, minutes, ["sh", "-c", command], **options)


def states(status):
    return {name: stage["state"] for name, stage in status["stages"].items()}


# ---- stages that go wrong ------------------------------------------------------------------------


def test_session_goes_on_after_every_kind_of_failure(phase5_session, run_stages, tmp_path):
    slow = "import time; print('first words'); time.sleep(60)"
    stages = [
        shell(phase5_session, "fails", "echo some output; echo SKIPPED via20; exit 1"),
        shell(phase5_session, "is killed", "kill -9 $$"),
        phase5_session.Stage("no such program", "checks", 1, ["no-such-program-here"]),
        phase5_session.Stage("too slow", "checks", 2 / 60, [sys.executable, "-c", slow]),
        phase5_session.Stage("only on a GPU", "checks", 1, None),
        shell(phase5_session, "good", "echo well"),
    ]
    exit_status, status = run_stages(stages)
    assert exit_status == 1
    assert states(status) == {
        "fails": "failed",
        "is killed": "failed",
        "no such program": "failed",
        "too slow": "not finished",
        "only on a GPU": "needs a GPU",
        "good": "passed",
    }
    found = {name: stage.get("exit_status") for name, stage in status["stages"].items()}
    assert list(found.values()) == [1, -9, 127, None, None, 0]
    assert status["stages"]["fails"]["skipped"] == ["SKIPPED via20"]
    assert (tmp_path / "logs" / "fails.txt").read_text() == "some output\nSKIPPED via20\n"
    # What a stage printed before it was stopped tells how far it came.
    assert (tmp_path / "logs" / "too slow.txt").read_text() == "first words\n"


def test_nothing_of_a_stopped_stage_runs_on(phase5_session, tmp_path):
    """uv starts python, and python may start more. They would disturb the next measurement."""
    beat = tmp_path / "beat"
    command = f"(while true; do echo x >> '{beat}'; sleep 0.02; done) & wait"
    log = tmp_path / "log.txt"
    assert phase5_session.run_command(["sh", "-c", command], os.environ, log, 0.5) is None
    size = beat.stat().st_size
    assert size > 0
    time.sleep(0.2)
    assert beat.stat().st_size == size


def test_nothing_of_a_finished_stage_runs_on(phase5_session, tmp_path):
    """A stage that ends in time may also leave a process behind, for example one that crashed."""
    beat = tmp_path / "beat"
    loop = f"(while true; do echo x >> '{beat}'; sleep 0.02; done) &"
    command = f"{loop} while [ ! -s '{beat}' ]; do sleep 0.01; done; exit 3"
    log = tmp_path / "log.txt"
    assert phase5_session.run_command(["sh", "-c", command], os.environ, log, 10) == 3
    size = beat.stat().st_size
    time.sleep(0.2)
    assert beat.stat().st_size == size


@pytest.mark.parametrize(
    ("text", "exit_status", "state"),
    [
        ("cuda, cpml, True\nIDENTICAL TO NUMPY\n", 0, "passed"),
        ("cuda, cpml, False\nNOT IDENTICAL TO NUMPY\n", 1, "failed"),
        ("T31 needs a build without fused multiply-adds: PCBFIELD_FMAD=OFF\n", 1, "no result"),
        ("Traceback\nRuntimeError: cudaMalloc\n", 1, "no result"),
        ("cuda, cpml, True\n", 0, "no result"),
        ("IDENTICAL TO NUMPY\n", 1, "failed"),
        ("cuda, cpml, True\n", None, "not finished"),
    ],
)
def test_verdict_of_t31(phase5_session, tmp_path, text, exit_status, state):
    """Exit status 1 alone would not tell a wrong number from a crash."""
    (t31,) = [s for s in session_3(phase5_session, tmp_path) if s.name == "T31"]
    assert phase5_session.judge(t31, exit_status, text) == state


@pytest.mark.parametrize(
    ("text", "exit_status", "state"),
    [
        ("========= Invalid __global__ write of size 4 bytes", 86, "passed"),
        ("========= Invalid __global__ write of size 4 bytes", 0, "failed"),
        ("========= ERROR SUMMARY: 0 errors", 86, "failed"),
    ],
)
def test_sanitizer_has_to_find_the_mistake(phase5_session, tmp_path, text, exit_status, state):
    stages = session_3(phase5_session, tmp_path)
    (mistake,) = [s for s in stages if s.name == "sanitizer-finds-mistake"]
    assert phase5_session.judge(mistake, exit_status, text) == state


@pytest.mark.parametrize("broken", ["build", "build-unfused"])
def test_only_stages_of_a_failed_build_are_left_out(phase5_session, run_stages, broken):
    def build(name, **options):
        return shell(phase5_session, name, "exit 1" if name == broken else "true", **options)

    stages = [
        shell(phase5_session, "gpu", "true"),
        build("build"),
        shell(phase5_session, "tests", "true"),
        build("build-unfused", unfused=True),
        shell(phase5_session, "T31", "true", unfused=True),
        shell(phase5_session, "speed", "true"),
    ]
    _, status = run_stages(stages)
    lost = {"build": ["tests", "speed"], "build-unfused": ["T31"]}[broken]
    expected = dict.fromkeys(("gpu", "build", "tests", "build-unfused", "T31", "speed"), "passed")
    expected |= {broken: "failed"} | dict.fromkeys(lost, "not started")
    assert states(status) == expected
    assert status["stages"][lost[0]]["reason"] == f"{broken} did not pass"


# ---- one clock for all groups --------------------------------------------------------------------


def test_groups_share_the_clock_and_nothing_runs_twice(phase5_session, run_stages, monkeypatch):
    now = [1000.0]
    monkeypatch.setattr(phase5_session.time, "time", lambda: now[0])
    stages = [
        shell(phase5_session, "a", "echo a"),
        shell(phase5_session, "b", "echo b", group="speeds"),
        shell(phase5_session, "c", "echo c", group="cpu"),
    ]
    exit_status, status = run_stages(stages, "--group", "checks")
    assert (exit_status, states(status)) == (0, {"a": "passed"})
    now[0] += 44.9 * 60
    exit_status, status = run_stages(stages, "--group", "speeds")
    assert (exit_status, states(status)) == (0, {"a": "passed", "b": "passed"})
    assert status["stages"]["b"]["started_minute"] == 44.9
    now[0] += 0.1 * 60
    before = status["stages"]["a"]
    exit_status, status = run_stages(stages)
    assert (exit_status, states(status)) == (1, {"a": "passed", "b": "passed", "c": "not started"})
    assert status["stages"]["c"]["reason"] == "45 minutes after the first stage"
    assert status["stages"]["a"] == before


@pytest.mark.parametrize(("stopped", "next_state"), [("a", "passed"), ("build", "not started")])
def test_stopped_cell_goes_on_with_the_next_stage(
    phase5_session, run_stages, monkeypatch, stopped, next_state
):
    """After a build that was stopped halfway, nothing may run in it."""
    stages = [shell(phase5_session, stopped, "true"), shell(phase5_session, "b", "true")]

    def interrupt(*_):
        raise KeyboardInterrupt

    with monkeypatch.context() as patch:
        patch.setattr(phase5_session, "run_command", interrupt)
        with pytest.raises(KeyboardInterrupt):
            run_stages(stages)
    assert states(run_stages(stages)[1]) == {stopped: "interrupted", "b": next_state}


def test_directory_of_another_session_is_refused(phase5_session, run_stages):
    stages = [shell(phase5_session, "a", "true")]
    run_stages(stages)
    with pytest.raises(SystemExit, match="another session"):
        run_stages(stages, "--quick")


def test_rehearsal_without_a_gpu_has_to_be_quick(phase5_session):
    with pytest.raises(SystemExit):
        phase5_session.main(["3", "--device", "cpu"])


# ---- session 3 -----------------------------------------------------------------------------------


def session_3(phase5_session, output, device="cuda", quick=False):
    return phase5_session.stages_of_session_3(device, quick, output)


def test_environments_of_the_two_builds(phase5_session, tmp_path, monkeypatch):
    """Two builds in one directory would replace each other."""
    monkeypatch.setenv("UV_PROJECT_ENVIRONMENT", "/some/where")
    monkeypatch.setenv("PCBFIELD_FMAD", "OFF")  # left over in the shell
    monkeypatch.setenv("PCBFIELD_X86_64_V3", "ON")
    monkeypatch.delenv("PCBFIELD_REQUIRE_GPU", raising=False)
    unfused = []
    for stage in session_3(phase5_session, tmp_path):
        environment = phase5_session.environment_of(stage, "cuda")
        assert environment["PCBFIELD_CUDA"] == "ON"
        assert environment["PCBFIELD_REQUIRE_GPU"] == "1"
        assert "PCBFIELD_X86_64_V3" not in environment
        if stage.unfused:
            unfused.append(stage.name)
            assert environment["PCBFIELD_FMAD"] == "OFF"
            assert environment["UV_PROJECT_ENVIRONMENT"] == "/some/where-unfused"
        else:
            assert "PCBFIELD_FMAD" not in environment
            assert environment["UV_PROJECT_ENVIRONMENT"] == "/some/where"
    assert unfused == ["build-unfused", "smoke-unfused", "T31"]
    rehearsal = phase5_session.environment_of(stage, "cpu")
    assert "PCBFIELD_REQUIRE_GPU" not in rehearsal  # or the GPU tests would fail there


ORDER_3 = {  # D-049
    "checks": ["gpu", "build", "smoke", "tests", "sanitizer-finds-mistake", "sanitizer"]
    + ["build-unfused", "smoke-unfused", "T31", "T30b-full"],
    "speeds": ["steady-start", "triad", "curves", "steady-end"],
    "more": ["T32", "T32b", "via20-single"],
    "profile": ["ncu-triad", "ncu-limits", "ncu-bytes"],
    "cpu": ["numpy", "cpu"],
}


def test_order_and_limits_of_session_3(phase5_session, tmp_path):
    """Every kernel passes its tests before it is timed. T34 encloses the curves."""
    stages = session_3(phase5_session, tmp_path)
    assert [(stage.group, stage.name) for stage in stages] == [
        (group, name) for group, names in ORDER_3.items() for name in names
    ]
    assert list(ORDER_3) == list(phase5_session.GROUPS)
    # What the notebook promises.
    assert phase5_session.LAST_START + max(stage.minutes for stage in stages) <= 60


def test_selected_tests_of_session_3(phase5_session, tmp_path):
    """The sanitizer slows every launch down, and the long tests have a limit of their own."""
    commands = {s.name: s.command for s in session_3(phase5_session, tmp_path)}
    short = "cuda and not many_launches"
    assert commands["tests"][-2:] == commands["sanitizer"][-2:] == ["-m", short]
    assert "compute-sanitizer" in commands["sanitizer"]
    assert commands["T30b-full"][-2:] == ["-m", "cuda and many_launches"]


def test_comparisons_of_session_3_are_the_full_ones_on_the_gpu(phase5_session, tmp_path):
    """T31 and T32 also pass with the C++ solver, with few steps or on tiny grids.

    Such a pass would say nothing about the kernels, and the rehearsal cannot notice it. The vias
    run with the defaults of the solver, which are the final kernels (D-048).
    """
    commands = {s.name: s.command for s in session_3(phase5_session, tmp_path)}
    python = ["uv", "run", "--no-sync", "python"]
    where = ["cuda", str(tmp_path)]
    assert commands["T31"] == [*python, "analysis/phase5_identical.py", *where]
    via = [*python, "analysis/phase5_via.py", *where]
    assert commands["T32"] == [*via, "--vias", "via80"]  # both precisions, double first
    assert commands["T32b"] == [*via, "--vias", "via20", "--precisions", "float64"]
    assert commands["via20-single"] == [*via, "--vias", "via20", "--precisions", "float32"]
    # Without this option compute-sanitizer ends with the status of the tests.
    for name in ("sanitizer-finds-mistake", "sanitizer"):
        sanitizer = ["uv", "run", "--no-sync", "compute-sanitizer", "--error-exitcode", "86"]
        assert commands[name][: len(sanitizer)] == sanitizer


def test_rehearsal_of_the_vias(phase5_session, tmp_path):
    """--quick runs one small via in place of any, so via20 in single would repeat T32."""
    commands = {s.name: s.command for s in session_3(phase5_session, tmp_path, "cpu", True)}
    via = ["uv", "run", "--no-sync", "python", "analysis/phase5_via.py", "cpu", str(tmp_path)]
    assert commands["T32"] == [*via, "--quick", "--vias", "via80", "--precisions", "float32"]
    assert commands["T32b"] == [*via, "--quick", "--vias", "via20", "--precisions", "float64"]
    assert commands["via20-single"] is None


# (script, stage) of each benchmark and profile
RAN = [("bench_fdtd", stage) for stage in ("steady", "triad", "curves", "steady")]
RAN += [("profile_fdtd", stage) for stage in ("triad", "limits", "bytes")]


@pytest.mark.parametrize(("device", "quick"), [("cuda", False), ("cuda", True), ("cpu", True)])
def test_benchmarks_accept_their_arguments(
    phase5_session, cuda_module, monkeypatch, tmp_path, device, quick
):
    """The rehearsal runs other arguments than the session, so a typo could hide in the latter."""
    scripts = {name: load(name, monkeypatch) for name in ("bench_fdtd", "profile_fdtd")}
    ran = []
    for stage in session_3(phase5_session, tmp_path, device, quick):
        path = Path(next((p for p in stage.command or [] if p.startswith("scripts/")), ""))
        if path.stem not in scripts:
            continue
        options = scripts[path.stem].parse(stage.command[stage.command.index(str(path)) + 1 :])
        assert options.output == tmp_path
        assert (options.session, options.quick) == (tmp_path.name, quick)
        ran.append((path.stem, options.stage, options.device))
        if (device, options.device) == ("cuda", "cpu"):
            assert options.cases == ["box-cpml-64", "box-cpml-128", "via80"]
        if device == "cuda" and options.device == "cuda":  # everything that D-036 asks for
            assert options.precisions == ["float32", "float64"]
            if path.stem == "bench_fdtd" and options.stage == "curves":
                assert set(options.cases) == set(scripts["bench_fdtd"].CASES)
            elif path.stem == "bench_fdtd":
                assert options.cases == scripts["bench_fdtd"].STAGE_CASES[options.stage]
            else:
                assert options.cases == scripts["profile_fdtd"].STAGES[options.stage].cases

    expected = [(script, stage, device) for script, stage in RAN]
    expected += [("bench_fdtd", "curves", "numpy"), ("bench_fdtd", "curves", "cpu")]
    assert ran == expected


def collected(marks):
    """How many tests have these marks."""
    command = [sys.executable, "-m", "pytest", "--collect-only", "-q", "-p", "no:cacheprovider"]
    text = subprocess.run([*command, "-m", marks], cwd=ROOT, capture_output=True, text=True).stdout
    return int(re.search(r"^(\d+)/\d+ tests collected", text, re.MULTILINE)[1])


def seconds_of(session):
    """How long each stage of a session on Colab took."""
    status = json.loads((session / "status.json").read_text())["stages"]
    return {name: stage["seconds"] for name, stage in status.items()}


def passed(session, stage):
    """How many tests a stage of a session ran."""
    text = (session / "logs" / f"{stage}.txt").read_text()
    return int(re.search(r"(\d+) passed", text)[1])


def rows(path):
    with path.open(newline="") as file:
        return list(csv.DictReader(file))


def test_session_3_fits_in_its_time(phase5_session, cuda_module, monkeypatch, tmp_path):
    """The limits of session 3 from the durations of sessions 1 and 2 (D-049).

    A stage takes as long as in session 2, or as in session 1 if session 2 did not have it. A stage
    of tests takes as long per test as in session 2, and T31 per variant. A curve takes twice as
    long as in session 1, for the plain and the final solver. A profile takes as long as one of the
    same stage in session 1. A via takes as long per point update as via80 in the same precision in
    session 1, and as long besides per point; via20 in double for its published steps, in single for
    as many as its cap allows.
    """
    bench, profile = (load(name, monkeypatch) for name in ("bench_fdtd", "profile_fdtd"))
    seconds_1, seconds_2 = seconds_of(SESSION_1), seconds_of(SESSION_2)

    short, long = collected("cuda and not many_launches"), collected("cuda and many_launches")
    lists = (fdtd_cases.LAUNCH_OPTIONS, fdtd_cases.TABLE_OPTIONS)
    variants = 8 * (1 + sum(len(options) for options in lists))  # 4 boundaries, 2 precisions
    variants_2 = len(rows(SESSION_2 / "identical.csv"))
    curves_1 = [r for r in rows(SESSION_1 / "throughput.csv") if r["stage"] == "curves"]
    curves_1 = {(r["case"], r["precision"]) for r in curves_1}
    curves = {(name, p) for name, case in bench.CASES.items() for p in case.precisions}
    assert curves == curves_1  # so twice the time of session 1

    def profiles(stage, session=None):
        """How many profiles a stage makes now, or made in a session."""
        if session:
            return len(list((session / "ncu").glob(f"{stage}_*.json")))
        found = profile.STAGES[stage]
        return sum(
            len(profile.variants(found, case, precision))
            for case in found.cases
            for precision in ("float32", "float64")
        )

    published = rows(ROOT / "results" / "phase4" / "via_converge_return_runs.csv")
    published = [r for r in published if r["run"].startswith("via with return vias")]
    via20_steps = sum(int(r["steps"]) for r in published)  # the two runs, in double
    via20_points = bench.CASES["via20"].points
    vias_1 = {r["precision"]: r for r in rows(SESSION_1 / "via.csv")}  # via80

    def via20(precision, steps):
        row = vias_1[precision]
        updates = int(row["points"]) * (int(row["steps_l1"]) + int(row["steps_l6"]))
        per_update = float(row["run_seconds"]) / updates
        besides = float(row["model_to_s_seconds"]) - float(row["run_seconds"])
        return per_update * via20_points * steps + besides * via20_points / int(row["points"])

    planned = (
        seconds_1
        | seconds_2
        | {
            "tests": seconds_2["tests"] * short / passed(SESSION_2, "tests"),
            "sanitizer": seconds_2["sanitizer"] * short / passed(SESSION_2, "sanitizer"),
            "T30b-full": seconds_2["T30b-full"] * long / passed(SESSION_2, "T30b-full"),
            "T31": seconds_2["T31"] * variants / variants_2,
            "curves": 2 * seconds_1["curves"],
            "T32b": via20("float64", via20_steps),
            "via20-single": via20("float32", 2 * via20_steps),  # its cap (D-040)
        }
    )
    for stage in ("limits", "bytes"):
        per_profile = seconds_1[f"ncu-{stage}"] / profiles(stage, SESSION_1)
        planned[f"ncu-{stage}"] = per_profile * profiles(stage)
    stages = session_3(phase5_session, tmp_path)
    for stage in stages:
        assert 1.3 * planned[stage.name] <= 60 * stage.minutes, stage.name
    minutes = {stage.name: planned[stage.name] / 60 for stage in stages}
    new = {"tests": 7, "sanitizer": 111, "T31": 9, "T30b-full": 27, "curves": 556}
    new |= {"T32b": 324, "via20-single": 381, "ncu-limits": 140, "ncu-bytes": 273}  # seconds
    assert {name: round(planned[name]) for name in new} == new

    assert (short, long, variants, variants_2) == (53, 16, 72, 200)
    assert (profiles("limits"), profiles("bytes"), len(published), via20_steps) == (8, 12, 2, 64000)
    assert round(sum(minutes.values()), 1) == 42.0
    assert 35 <= sum(minutes.values()) <= 45  # the target of the plan (D-036)
    # Even if curves took all its time, steady-end would start long before minute 45.
    before = list(minutes)[: list(minutes).index("curves")]
    assert sum(minutes[name] for name in before) + 15 < phase5_session.LAST_START
    # As planned, the last stage starts before minute 45.
    assert sum(minutes.values()) - minutes["cpu"] < phase5_session.LAST_START


# ---- the notebook --------------------------------------------------------------------------------


def test_notebook_runs_all_groups_of_the_session(phase5_session):
    notebook = json.loads(NOTEBOOK.read_text())
    cells = ["".join(c["source"]) for c in notebook["cells"] if c["cell_type"] == "code"]
    text = "\n".join(cells)
    commands = re.findall(r"^!bash scripts/phase5_session.sh (.*)$", text, re.MULTILINE)
    assert commands == [f"{{SESSION}} --group {group}" for group in phase5_session.GROUPS]
    assert re.findall(r'^save\("(.*)"\)$', text, re.MULTILINE) == [
        f"{number}_{group}" for number, group in enumerate(phase5_session.GROUPS, 1)
    ]
    for cell in cells:  # IPython turns the lines with ! and % into calls
        ast.parse(re.sub(r"^[!%].*$", "pass", cell, flags=re.MULTILINE))
    for stages_of in phase5_session.SESSIONS.values():  # a group without a cell would not run
        assert {stage.group for stage in stages_of("cuda", False, ROOT)} <= set(
            phase5_session.GROUPS
        )

    # It measures one fixed commit, not whatever main holds on that day.
    assert re.findall(r'^COMMIT = "([0-9a-f]{40})"', text, re.MULTILINE)
    assert "!git checkout --quiet --detach {COMMIT}" in text

    # The notebook zips the directory that the script writes to.
    (session,) = re.findall(r"^SESSION = (\d)$", text, re.MULTILINE)
    (directory,) = re.findall(r'^OUTPUT = f"(.*)"$', text, re.MULTILINE)
    # The session that the notebook names may be older than the lists here (D-048).
    output = phase5_session.default_output(int(session), quick=False)
    assert ROOT / directory.replace("{SESSION}", session) == output
