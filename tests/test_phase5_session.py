"""Tests of scripts/phase5_session.py and of the notebook that calls it.

The stages themselves are rehearsed by scripts/phase5_session.sh N --device cpu --quick, also in CI.
Here small shell commands take their place, to see what becomes of stages that go wrong.
"""

import ast
import importlib.util
import json
import os
import re
import sys
import time
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parent.parent
SCRIPTS = ROOT / "scripts"
NOTEBOOK = ROOT / "notebooks" / "colab_benchmark.ipynb"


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
    (t31,) = [s for s in session_1(phase5_session, tmp_path) if s.name == "T31"]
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
    stages = session_1(phase5_session, tmp_path)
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
        phase5_session.main(["1", "--device", "cpu"])


# ---- session 1 -----------------------------------------------------------------------------------


def session_1(phase5_session, output, device="cuda", quick=False):
    return phase5_session.stages_of_session_1(device, quick, output)


UNFUSED = {
    1: ["build-unfused", "smoke-unfused", "T31", "fmad-2-off", "fmad-3-off"],
}


@pytest.mark.parametrize("session", [1])
def test_environments_of_the_two_builds(phase5_session, tmp_path, monkeypatch, session):
    """Two builds in one directory would replace each other."""
    monkeypatch.setenv("UV_PROJECT_ENVIRONMENT", "/some/where")
    monkeypatch.setenv("PCBFIELD_FMAD", "OFF")  # left over in the shell
    monkeypatch.setenv("PCBFIELD_X86_64_V3", "ON")
    monkeypatch.delenv("PCBFIELD_REQUIRE_GPU", raising=False)
    unfused = []
    for stage in phase5_session.SESSIONS[session]("cuda", False, tmp_path):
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
    assert unfused == UNFUSED[session]
    rehearsal = phase5_session.environment_of(stage, "cpu")
    assert "PCBFIELD_REQUIRE_GPU" not in rehearsal  # or the GPU tests would fail there


def test_order_and_limits_of_session_1(phase5_session, tmp_path):
    stages = session_1(phase5_session, tmp_path)
    names = [stage.name for stage in stages]
    assert len(set(names)) == len(names)
    groups = list(dict.fromkeys(stage.group for stage in stages))
    assert groups == list(phase5_session.GROUPS)
    assert [s.group for s in stages] == sorted((s.group for s in stages), key=groups.index)

    # Correctness first, then the speeds between the two stages of T34, ncu after all of them.
    order = ["build", "tests", "T31", "steady-start", "curves", "changes", "steady-end", "T32"]
    order += ["fmad-1-on", "fmad-2-off", "fmad-3-off", "fmad-4-on", "ncu-triad", "ncu-changes"]
    order += ["T30b-full", "cpu"]  # the duration of T30b-full is not known
    assert [name for name in names if name in order] == order
    # What the notebook promises.
    assert phase5_session.LAST_START + max(stage.minutes for stage in stages) <= 60


def test_selected_tests_of_session_1(phase5_session, tmp_path):
    """The sanitizer slows every launch down, and the long tests have a limit of their own."""
    commands = {s.name: s.command for s in session_1(phase5_session, tmp_path)}
    short = "cuda and not many_launches"
    assert commands["tests"][-2:] == commands["sanitizer"][-2:] == ["-m", short]
    assert "compute-sanitizer" in commands["sanitizer"]
    assert commands["T30b-full"][-2:] == ["-m", "cuda and many_launches"]


def test_comparisons_of_session_1_are_the_full_ones_on_the_gpu(phase5_session, tmp_path):
    """T31 and T32 also pass with the C++ solver, with few steps or on tiny grids.

    Such a pass would say nothing about the kernels, and the rehearsal cannot notice it.
    """
    commands = {s.name: s.command for s in session_1(phase5_session, tmp_path)}
    python = ["uv", "run", "--no-sync", "python"]
    where = ["cuda", str(tmp_path)]
    assert commands["T31"] == [*python, "analysis/phase5_identical.py", *where]
    assert commands["T32"] == [*python, "analysis/phase5_via.py", *where, "--vias", "via80"]
    # Without this option compute-sanitizer ends with the status of the tests.
    for name in ("sanitizer-finds-mistake", "sanitizer"):
        sanitizer = ["uv", "run", "--no-sync", "compute-sanitizer", "--error-exitcode", "86"]
        assert commands[name][: len(sanitizer)] == sanitizer


RAN = {  # (script, stage) of each benchmark and profile
    1: [("bench_fdtd", stage) for stage in ("steady", "triad", "curves", "changes", "steady")]
    + [("bench_fdtd", "fmad")] * 4
    + [("profile_fdtd", stage) for stage in ("triad", "limits", "bytes", "reuse", "changes")],
}


@pytest.mark.parametrize("session", [1])
@pytest.mark.parametrize(("device", "quick"), [("cuda", False), ("cuda", True), ("cpu", True)])
def test_benchmarks_accept_their_arguments(
    phase5_session, cuda_module, monkeypatch, tmp_path, device, quick, session
):
    """The rehearsal runs other arguments than the session, so a typo could hide in the latter."""
    scripts = {name: load(name, monkeypatch) for name in ("bench_fdtd", "profile_fdtd")}
    ran = []
    for stage in phase5_session.SESSIONS[session](device, quick, tmp_path):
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
        if options.stage == "changes":
            assert list(options.changes) == list(scripts["bench_fdtd"].NAMES)

    expected = [(script, stage, device) for script, stage in RAN[session]]
    if session == 1:
        expected += [("bench_fdtd", "curves", "numpy"), ("bench_fdtd", "curves", "cpu")]
    assert ran == expected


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
