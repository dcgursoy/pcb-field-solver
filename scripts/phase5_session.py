"""One session of Phase 5 on a GPU: its stages, the most important ones first (D-036, D-041, D-047).

Run it through scripts/phase5_session.sh SESSION [--group GROUP] [--output DIRECTORY]
           [--device cpu] [--quick]

A stage is one command with a time limit. After a stage that fails, crashes or takes too long the
next one runs, so that one session tells as much as possible. Only the stages that need a build
which failed are left out. No stage starts later than 45 minutes after the first one.

--group runs the stages of one group only. The notebook calls the groups one after the other and
downloads the files in between. All calls with the same directory are one session with one clock.
A stage runs only once in it, also after an interruption.

The directory (phase5_output/colab_s1, or _s2, by default) holds the files of bench_fdtd.py,
profile_fdtd.py, phase5_identical.py and phase5_via.py, and
    status.json     state, exit status and time of each stage
    logs/NAME.txt   everything that a stage printed

The states are
    passed        the exit status and the output are as they should be
    failed        they are not: a test failed, or the program crashed. Its log tells
    no result     only for T31: the script ended without its verdict
    not finished  stopped at its time limit. This is never a pass
    not started   the 45 minutes were over, or a build that it needs is missing
    interrupted   the session was stopped while it ran
    needs a GPU   left out of a rehearsal

--device cpu --quick is the rehearsal without a GPU: the same stages on tiny grids with the C++
solver. The GPU tests are skipped there, and the profiler and the sanitizer are not started.

Exit status 0 means that every stage of this call passed or was left out of a rehearsal.

This script runs before the project is built, so it uses only Python's standard library.
"""

import argparse
import json
import os
import re
import signal
import subprocess
import sys
import time
from contextlib import suppress
from dataclasses import dataclass
from pathlib import Path

from gpu_check import DELIBERATE_MISTAKE, run

ROOT = Path(__file__).resolve().parent.parent
LAST_START = 45  # minutes after the first stage

UV_RUN = ["uv", "run", "--no-sync"]
SANITIZER = [*UV_RUN, "compute-sanitizer", "--error-exitcode", "86"]
PYTEST = ["python", "-m", "pytest", "-v"]
SMOKE_TEST = "tests/test_cuda_smoke.py"


@dataclass(frozen=True)
class Stage:
    name: str
    group: str
    minutes: float  # time limit
    command: list | None  # None: not part of this rehearsal
    unfused: bool = False  # runs in the build without fused multiply-adds
    status: int = 0  # the exit status of a pass
    # Regular expressions for a line of the output. A pass needs the first one. If there is a second
    # one, an output with neither of the two is no result.
    passed: str = ""
    failed: str = ""


@dataclass(frozen=True)
class Commands:
    """The commands of the stages, for one device and one directory."""

    device: str
    quick: bool
    output: Path

    @property
    def rehearsal(self):
        return self.device == "cpu"

    def bench(self, stage, *arguments, device=None):
        script = [
            *UV_RUN,
            "python",
            "scripts/bench_fdtd.py",
            stage,
            "--device",
            device or self.device,
        ]
        return [*script, *self.files(), *self.tiny(), *arguments]

    def profile(self, stage, *arguments, case=None):
        """A rehearsal takes one case, in single precision."""
        script = [*UV_RUN, "python", "scripts/profile_fdtd.py", stage, "--device", self.device]
        less = ["--precisions", "float32", *(["--cases", case] if case else [])]
        return [*script, *self.files(), *self.tiny(), *(less if self.rehearsal else []), *arguments]

    def files(self):
        return ["--output", str(self.output), "--session", self.output.name]

    def tiny(self):
        return ["--quick"] if self.quick else []

    def rehearse(self, *arguments):
        """Arguments for a rehearsal only."""
        return arguments if self.rehearsal else ()

    def on_gpu(self, *command):
        """A command that a rehearsal leaves out."""
        return None if self.rehearsal else list(command)


def checks(c):
    """Both builds, the GPU tests with and without the sanitizer, and T31."""
    few_steps = ["--steps", "2", "1"] if c.quick else []
    t31 = [*UV_RUN, "python", "analysis/phase5_identical.py", c.device, str(c.output), *few_steps]
    short_tests = [*PYTEST, "-m", "cuda and not many_launches"]
    mistake = [*SANITIZER, "--destroy-on-device-error", "kernel", "python", "-c"]
    return [
        Stage("gpu", "checks", 1, c.on_gpu("nvidia-smi", "-q")),
        Stage("build", "checks", 10, ["uv", "sync", "--locked"]),
        Stage("smoke", "checks", 3, [*UV_RUN, *PYTEST, SMOKE_TEST]),
        Stage("tests", "checks", 5, [*UV_RUN, *short_tests]),
        # The sanitizer has to find a deliberate mistake first. Otherwise its silence would mean
        # nothing. gpu_check.py explains the exit status and the option.
        Stage(
            "sanitizer-finds-mistake",
            "checks",
            2,
            c.on_gpu(*mistake, DELIBERATE_MISTAKE),
            status=86,
            passed="Invalid __global__ write",
        ),
        Stage("sanitizer", "checks", 5, c.on_gpu(*SANITIZER, *short_tests)),
        Stage("build-unfused", "checks", 10, ["uv", "sync", "--locked"], unfused=True),
        # This test also compares the build with the environment, see unfused_environment.
        Stage("smoke-unfused", "checks", 3, [*UV_RUN, *PYTEST, SMOKE_TEST], unfused=True),
        Stage(
            "T31",
            "checks",
            6,
            t31,
            unfused=True,
            passed="^IDENTICAL TO NUMPY$",
            failed="^NOT IDENTICAL TO NUMPY$",
        ),
    ]


# The tests of 1000 steps: eight of the options that move launches or data, with about 240,000
# launches each; eight of the material table, four of mixed precision and eight of shared memory
# with about 35,000 each; eight of one kernel with about 22,000; and eight of the largest
# combinations with 5,000 to 8,000 (counted from make_launches, D-047). Session 1 had the first
# eight, which took 16 s.
T30B_FULL = [*UV_RUN, *PYTEST, "-m", "cuda and many_launches"]


def stages_of_session_1(device, quick, output):
    """The plain kernels with their profile, and the changes against them.

    It was planned for commit 7844b40, where no change needs a new kernel. The stages take all
    changes that the scripts and the tests know, so from D-042 on also the material table, from
    D-043 on mixed precision, from D-044 on the kernel with shared memory, from D-045 on padded
    rows, and from D-046 on one kernel for h and E.
    """
    c = Commands(device, quick, output)
    one_curve = c.rehearse("--cases", "box-cpml-64", "--precisions", "float32", "--threads", "1")
    one_numpy_curve = one_curve[:4]
    one_build = c.rehearse("--cases", "box-cpml-192", "--precisions", "float32")
    one_via = c.rehearse("--precisions", "float32")
    t32 = [*UV_RUN, "python", "analysis/phase5_via.py", device, str(output), "--vias", "via80"]
    on_colab = ("--cases", "box-cpml-64", "box-cpml-128", "via80")

    return [
        *checks(c),
        # The two steady stages are T34, so they enclose all other speeds of the plain solver.
        Stage("steady-start", "speeds", 4, c.bench("steady")),
        Stage("triad", "speeds", 2, c.bench("triad")),
        Stage("curves", "speeds", 15, c.bench("curves", *one_curve)),
        Stage("changes", "speeds", 15, c.bench("changes", *c.rehearse("--cases", "via80"))),
        Stage("steady-end", "speeds", 4, c.bench("steady")),
        Stage("T32", "more", 8, [*t32, *c.tiny(), *one_via]),
        Stage("fmad-1-on", "more", 3, c.bench("fmad", *one_build)),
        Stage("fmad-2-off", "more", 3, c.bench("fmad", *one_build), unfused=True),
        Stage("fmad-3-off", "more", 3, c.bench("fmad", *one_build), unfused=True),
        Stage("fmad-4-on", "more", 3, c.bench("fmad", *one_build)),
        Stage("ncu-triad", "profile", 3, c.profile("triad")),
        Stage("ncu-limits", "profile", 8, c.profile("limits", case="via20")),
        Stage("ncu-bytes", "profile", 8, c.profile("bytes", case="box-cpml-192")),
        Stage("ncu-reuse", "profile", 10, c.profile("reuse")),
        Stage("ncu-changes", "profile", 8, c.profile("changes")),
        # How long a T4 takes for these was not known, so they come after everything that only this
        # session can tell.
        Stage("T30b-full", "profile", 6, T30B_FULL),
        Stage("numpy", "cpu", 5, c.bench("curves", *one_numpy_curve, device="numpy")),
        Stage("cpu", "cpu", 10, c.bench("curves", *(one_curve or on_colab), device="cpu")),
    ]


# The changes of D-042 to D-046, which session 1 did not measure. Blocks, slabs and joined probes
# have their verdicts from V-015.
NEW_CHANGES = ("material_table", "mixed_precision", "shared_memory", "pad_rows", "one_kernel")


def stages_of_session_2(device, quick, output):
    """The changes of D-042 to D-046 against the plain kernels, and their combination (D-047).

    The combination chooses its changes from the rows that the stage changes wrote, and joined
    probes, which helped in session 1. The groups more and cpu have no stages here.
    """
    c = Commands(device, quick, output)
    via80 = c.rehearse("--cases", "via80")
    return [
        *checks(c),
        # In session 1 the eight of them took 16 s. They come before the speeds now, so that no
        # kernel is timed before it has passed them.
        Stage("T30b-full", "checks", 6, T30B_FULL),
        # The two steady stages are T34, so they enclose all other speeds of the plain solver.
        Stage("steady-start", "speeds", 4, c.bench("steady")),
        # The limits of changes and combination follow from session 1 (D-047).
        Stage("changes", "speeds", 15, c.bench("changes", "--changes", *NEW_CHANGES, *via80)),
        Stage("combination", "speeds", 15, c.bench("combination", *via80)),
        Stage("steady-end", "speeds", 4, c.bench("steady")),
        Stage("ncu-changes", "profile", 8, c.profile("changes", "--changes", *NEW_CHANGES)),
    ]


SESSIONS = {1: stages_of_session_1, 2: stages_of_session_2}
GROUPS = ("checks", "speeds", "more", "profile", "cpu")
ALL_IS_WELL = ("passed", "needs a GPU")


# ---- one stage -----------------------------------------------------------------------------------


def environment_of(stage, device):
    """The variables that choose the build (pyproject.toml), and those that forbid skipped tests."""
    environment = os.environ | {"PCBFIELD_CUDA": "ON"}
    # An output that waits in a buffer would be lost when a stage is stopped.
    environment["PYTHONUNBUFFERED"] = "1"
    if device == "cuda":
        environment["PCBFIELD_REQUIRE_GPU"] = "1"
    # Removed and not set to its default: for uv that would be another build.
    for name in ("PCBFIELD_FMAD", "PCBFIELD_X86_64_V3"):
        environment.pop(name, None)
    if stage.unfused:
        normal = environment.get("UV_PROJECT_ENVIRONMENT", str(ROOT / ".venv"))
        environment |= {"PCBFIELD_FMAD": "OFF", "UV_PROJECT_ENVIRONMENT": normal + "-unfused"}
    return environment


def run_command(command, environment, log, seconds):
    """Run a command with all its output in a file. Returns its exit status, None at the limit."""
    with log.open("w") as file:
        try:
            process = subprocess.Popen(
                command,
                cwd=ROOT,
                env=environment,
                stdin=subprocess.DEVNULL,
                stdout=file,
                stderr=subprocess.STDOUT,
                start_new_session=True,
            )
        except OSError as error:
            file.write(f"{error}\n")
            return 127
        try:
            return process.wait(timeout=seconds)
        except subprocess.TimeoutExpired:
            return None
        finally:
            # uv, ncu and bench_fdtd.py start processes of their own. What is left of them would
            # disturb the stages after this one.
            with suppress(ProcessLookupError):
                os.killpg(process.pid, signal.SIGKILL)
            process.wait()


def judge(stage, status, text):
    """The state of a stage that has run."""
    if status is None:
        return "not finished"
    passed = re.search(stage.passed, text, re.MULTILINE)
    failed = stage.failed and re.search(stage.failed, text, re.MULTILINE)
    if stage.failed and not passed and not failed:
        return "no result"
    return "passed" if status == stage.status and passed and not failed else "failed"


def why_not_started(stage, minutes, states):
    build = "build-unfused" if stage.unfused else "build"
    # Without a state the build has not come yet: this stage is the build, or is before it.
    if states.get(build, "passed") != "passed":
        return f"{build} did not pass"
    if minutes >= LAST_START:
        return f"{minutes:.0f} minutes after the first stage"
    return None


# ---- the session ---------------------------------------------------------------------------------


class Session:
    """status.json, which is written before and after every stage."""

    def __init__(self, options):
        self.output = options.output
        self.path = options.output / "status.json"
        (options.output / "logs").mkdir(parents=True, exist_ok=True)
        about = {
            "session": options.session,
            "commit": run(["git", "rev-parse", "HEAD"])[1].strip(),
            "device": options.device,
            "quick": options.quick,
        }
        if self.path.exists():
            self.status = json.loads(self.path.read_text())
            if any(self.status[name] != value for name, value in about.items()):
                sys.exit(f"{self.path} is from another session. Choose another --output.")
        else:
            self.status = about | {"started": time.time(), "stages": {}}

    def record(self, stage, state, **values):
        entry = self.status["stages"].setdefault(stage.name, {"group": stage.group})
        entry |= {"state": state} | values
        self.path.write_text(json.dumps(self.status, indent=2) + "\n")

    def states(self):
        return {name: entry["state"] for name, entry in self.status["stages"].items()}

    def run(self, stage):
        if stage.name in self.status["stages"]:
            return
        if stage.command is None:
            self.record(stage, "needs a GPU")
            return
        minutes = (time.time() - self.status["started"]) / 60
        if reason := why_not_started(stage, minutes, self.states()):
            self.record(stage, "not started", reason=reason)
            print(f"\n==== {stage.name}: not started, {reason}", flush=True)
            return

        limit = f"limit {stage.minutes} min"
        print(f"\n==== {stage.name}: started in minute {minutes:.0f}, {limit}", flush=True)
        self.record(
            stage,
            "interrupted",  # unless it is recorded again below
            started_minute=round(minutes, 2),
            limit_minutes=stage.minutes,
            command=stage.command,
        )
        log = self.output / "logs" / f"{stage.name}.txt"
        start = time.perf_counter()
        environment = environment_of(stage, self.status["device"])
        status = run_command(stage.command, environment, log, 60 * stage.minutes)
        seconds = time.perf_counter() - start
        text = log.read_text(errors="replace")
        lines = text.splitlines()
        state = judge(stage, status, text)
        # bench_fdtd.py leaves out a case for which the machine has too little memory, and passes.
        skipped = [line for line in lines if line.startswith("SKIPPED")]
        self.record(stage, state, exit_status=status, seconds=round(seconds, 1), skipped=skipped)
        print(*lines[-12 if state == "passed" else -50 :], sep="\n")
        print(f"==== {stage.name}: {state} after {seconds:.0f} s", flush=True)


def parse(argv):
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("session", type=int, choices=SESSIONS)
    parser.add_argument("--group", choices=GROUPS, help="only these stages")
    parser.add_argument("--device", choices=("cuda", "cpu"), default="cuda")
    parser.add_argument("--quick", action="store_true", help="tiny grids")
    parser.add_argument("--output", type=Path, help="directory of this session")
    options = parser.parse_args(argv)
    if options.device == "cpu" and not options.quick:
        parser.error("without a GPU there is only a rehearsal: add --quick")
    name = ("rehearsal" if options.quick else "colab") + f"_s{options.session}"
    options.output = (options.output or ROOT / "phase5_output" / name).resolve()
    return options


def main(argv):
    options = parse(argv)
    session = Session(options)
    stages = SESSIONS[options.session](options.device, options.quick, options.output)
    stages = [stage for stage in stages if options.group in (None, stage.group)]
    for stage in stages:
        session.run(stage)

    states = session.states()
    print(f"\n{options.output}" + " (rehearsal on tiny grids)" * options.quick)
    for stage in stages:
        entry = session.status["stages"][stage.name]
        note = "parts were SKIPPED, see status.json" if entry.get("skipped") else ""
        line = f"    {stage.name:24}{entry['state']:14}{entry.get('seconds', ''):>8}  {note}"
        print(line.rstrip())
    return 0 if all(states[stage.name] in ALL_IS_WELL for stage in stages) else 1


if __name__ == "__main__":
    sys.exit(main(sys.argv[1:]))
