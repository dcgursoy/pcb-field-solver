"""Speed and memory of the NumPy, C++ and CUDA solvers (design log, D-036 to D-038, D-041 to D-047).

Usage: uv run --no-sync python scripts/bench_fdtd.py STAGE --device DEVICE --output DIRECTORY
           [--session NAME] [--cases NAME ...] [--precisions float32 float64] [--threads N ...]
           [--changes NAME ...] [--flags-python PATH] [--quick] [--any-load]

STAGE is one of
    triad    a[i] = b[i] + s * c[i], for the bandwidth that a simple kernel reaches
    steady   T34: does the time grow with the number of steps, and is the plain solver as fast as in
             the first steady stage that wrote to this directory?
    curves   speed and memory of the plain solver on each case
    changes  each change of the CUDA solver against the plain one, in pairs. The kernel with shared
             memory is compared with the plain one on blocks of the same shape. --changes chooses
             changes by their names in CHANGES, all of them by default
    combination
             which changes may stay, by the rows that the stage changes wrote to this directory; all
             of them together against plain, and together against together without one of them;
             then which of them stay (D-036, D-047)
    fmad     curves on the two cases that compare the builds with and without fused multiply-adds.
             It runs in four processes: normal, without, without, normal. The last one compares them
    flags    is the C++ solver faster with -march=x86-64-v3 -ffp-contract=off? Such a build needs an
             environment of its own, and --flags-python is the python in it, /some/where/bin/python:
                 export PCBFIELD_CUDA=ON PCBFIELD_X86_64_V3=ON UV_PROJECT_ENVIRONMENT=/some/where
                 uv sync --locked

DEVICE is cuda, cpu (the C++ solver) or numpy. On cpu and numpy every curve gets a process of its
own: OpenMP reads OMP_NUM_THREADS only once, and the peak memory belongs to the whole process.

Before these start, the laptop (WSL) must be on AC and idle. The script waits about ten minutes for
that and then refuses. At the end the first case runs again. If its time moved by more than 10 %,
the machine was not steady, and on the laptop everything is run once more. --any-load is for trials:
it runs at once and only once, and labels every row "machine not steady".

--quick is a rehearsal on tiny grids. It runs the same code, but its times mean nothing. Only a
rehearsal may run steady, changes, combination, fmad or triad without a GPU. There combination takes
every change that was measured, because times cannot decide, and only those of the C++ solver.

Every run is a row, written at once. The files are
    throughput.csv   triad, steady, curves, fmad and flags
    pairs.csv        changes and combination: which solver ran when, and how long
    verdicts.csv     the ratios of each pair and what D-036 calls them, also for fmad and flags
    combination.json the changes that the stage combination put together in each precision
    choice.csv       which changes stay, and why
    memory.csv       counted and measured bytes of each solver
    correctness.csv  T33 to T35, and whether the machine of the CPU curves was steady
    gate.csv         each look at the laptop before CPU curves: power source, power plan and load
    machine.json     what it ran on

Exit status 1 means that a test failed, a process died or the laptop did not become idle. What was
written before that stays.
"""

import argparse
import csv
import json
import math
import os
import platform
import subprocess
import sys
from collections.abc import Callable
from dataclasses import dataclass, field, replace
from datetime import UTC, datetime
from functools import partial
from itertools import groupby
from pathlib import Path
from statistics import median
from time import perf_counter, sleep

import numpy as np
from gpu_check import describe_machine, run

from pcbfield import fdtd_cases, via3d
from pcbfield.fdtd_compiled import CPU_OPTIONS, CompiledFdtd, CompiledProblem
from pcbfield.fdtd_model import FdtdModel
from pcbfield.fdtd_numpy import FIELDS, NumpyFdtd
from pcbfield.stackup import load_stackup

sys.path.append(str(Path(__file__).resolve().parent.parent / "analysis"))
from output import RESULTS, power_source

ROOT = Path(__file__).resolve().parent.parent
MM = 1e-3
SINGLE, DOUBLE = "float32", "float64"

# ---- how a number is made (D-036) ----------------------------------------------------------------


@dataclass(frozen=True)
class Protocol:
    check_steps: int  # from the noise to the comparison with the plain solver (T33)
    warmup_steps: int  # not timed
    seconds: float  # length of a timed run of the plain solver
    rounds: int = 5


GPU = Protocol(check_steps=200, warmup_steps=50, seconds=1.0)
HOST = replace(GPU, seconds=2.0)
QUICK = Protocol(check_steps=20, warmup_steps=5, seconds=0.01)

HELPED, HURT = 1.03, 0.97  # median ratio, plain over variant
T34_TWICE, T34_DRIFT = 0.03, 0.05
T35_LIMIT = 0.02
FMAD_AGREE = 0.03  # how far the two processes of the normal build may differ


# T33 for a kernel that may round differently.
T33_LIMIT = {SINGLE: 2e-5, DOUBLE: 5e-14}
# T33 for mixed precision, the one change that is allowed to change the results.
T33_MIXED = 2e-5


def t33_limit(options, precision, fused_multiply_adds):
    """How far a variant may be off after the first steps, "identical" if it may not be off at all.

    Options that only move launches or data change no operation. The material table, shared memory
    and one kernel for h and E need other kernels. In these the compiler may fuse other
    multiplications and additions, if it fuses any. Mixed precision rounds ca and cb to single in
    every build.
    """
    if options.get("mixed_precision"):
        return T33_MIXED
    other_kernel = any(
        options.get(name) for name in ("material_table", "shared_memory", "one_kernel")
    )
    if other_kernel and fused_multiply_adds:
        return T33_LIMIT[precision]
    return "identical"


def verdict(ratios, noise):
    """Whether a change helped. noise holds the ratios of the plain solver against itself."""
    if median(ratios) >= HELPED and min(ratios) > max(noise):
        return "helped"
    if median(ratios) <= HURT and max(ratios) < min(noise):
        return "hurt"
    return "no measurable effect"


# ---- an idle laptop (D-036) ----------------------------------------------------------------------

WSL_LOAD, WINDOWS_LOAD = 0.5, 10  # both must be below: processes on average, and percent
WINDOWS_SAMPLES = 3
STEADY = 0.10  # how far the time of the first case may move until the end
IDLE_CHECKS, IDLE_WAIT = 15, 30  # seconds between two checks. A check takes about ten itself.
FLAGS = "-march=x86-64-v3 -ffp-contract=off"
FLAGS_GAIN = 1.20  # what the trial asks for, in every case

# LoadPercentage is sometimes empty. The first sample waits until the start of PowerShell is over.
ASK_WINDOWS = f"""
$samples = 0
while ($samples -lt {WINDOWS_SAMPLES}) {{
    Start-Sleep 2
    $load = (Get-CimInstance Win32_Processor).LoadPercentage
    if ($load -ne $null) {{ $load; $samples++ }}
}}
powercfg /getactivescheme
"""


def in_wsl():
    return "microsoft" in platform.release().lower()


def ask_windows():
    """(loads in percent, power plan). The load in WSL does not include the programs of Windows."""
    command = ["powershell.exe", "-NoProfile", "-Command", ASK_WINDOWS]
    options = {"stdin": subprocess.DEVNULL, "capture_output": True, "timeout": 60}
    try:
        text = subprocess.run(command, **options).stdout.decode(errors="replace")
    except (OSError, subprocess.TimeoutExpired) as error:
        # It also hangs if the terminal in which this script was started has been closed (D-038).
        print(f"Windows did not answer: {error}")
        return [], "unknown"
    lines = [line.strip() for line in text.splitlines()]
    plan = next((line.partition(":")[2].strip() for line in lines if "GUID" in line), "unknown")
    return [int(line) for line in lines if line.isdecimal()], plan


def why_not_idle(power, wsl_load, windows_loads):
    """What speaks against measuring now, by the limits of D-036. Empty if nothing does."""
    reasons = []
    if power != "AC":
        reasons.append(f"the power source is {power}, not AC")
    if wsl_load >= WSL_LOAD:
        reasons.append(f"the load in WSL is {wsl_load:.2f}")
    if len(windows_loads) != WINDOWS_SAMPLES:
        reasons.append("Windows did not tell its load")
    elif max(windows_loads) >= WINDOWS_LOAD:
        reasons.append(f"the load of Windows is {windows_loads} %")
    return reasons


# ---- cases ---------------------------------------------------------------------------------------


def box_model(shape, boundaries):
    """A box with this many points per axis, the lower half filled with a dielectric."""
    x, y, z = (np.arange(n) * MM for n in shape)
    model = FdtdModel(x, y, z, boundaries=boundaries)
    everywhere = (-np.inf, np.inf)
    model.add_dielectric(everywhere, (-np.inf, y[len(y) // 2]), everywhere, 4.2)
    return model


BAND = np.arange(5, 401) * 0.05e9  # Hz, as in analysis/phase4_via.py
PUBLISHED_LAYOUT = {"gap": 1 * MM}  # T23a in results/phase4/via_lines.csv
# As short as a via model can be. The spacing of the planes of a port would not do for a result.
QUICK_LAYOUT = {"near": 1.1 * MM, "shift": 0.1 * MM, "spacing": 0.1 * MM, "gap": 0.1 * MM}


def via_model(finest, probes=True, layout=PUBLISHED_LAYOUT):
    """The via with return vias of Phase 4, with or without its 60 probes.

    In a real run the two sources act during about the first fifth of the steps. Here they stop
    before the timing starts. Otherwise the older of two solvers would have passed the end of the
    pulse first and would then launch fewer kernels than the other (D-037).
    """
    board = load_stackup(ROOT / "examples" / "stackups" / "six_layer.yaml")
    via, _, _ = via3d.via_case_model(
        board, "se50_L1", BAND, finest=finest, return_vias=True, excite=0, **layout
    )
    model = via.model
    if not probes:
        model.probes.clear()
    end = GPU.warmup_steps
    model.sources = [replace(s, waveform=s.waveform[:end]) for s in model.sources]
    return model


@dataclass(frozen=True)
class Case:
    name: str
    points: int
    build: Callable[[], FdtdModel]
    quick_build: Callable[[], FdtdModel]
    precisions: tuple = (SINGLE, DOUBLE)


def box(name, shape, boundaries, **options):
    quick = partial(box_model, (24, 24, 24), boundaries)  # the layers of 10 cells need 21 cells
    return Case(name, int(np.prod(shape)), partial(box_model, shape, boundaries), quick, **options)


def via(name, points, finest, probes=True):
    quick = partial(via_model, 0.08 * MM, probes, QUICK_LAYOUT)
    return Case(name, points, partial(via_model, finest, probes), quick)


# The points of the via are those of the published runs, so that another model would be noticed.
CASES = {
    case.name: case
    for case in (
        *(box(f"box-cpml-{n}", (n, n, n), "cpml") for n in (64, 128, 192, 256, 320)),
        via("via80", 731320, 0.08 * MM),
        via("via80-no-probes", 731320, 0.08 * MM, probes=False),
        via("via20", 3031950, 0.02 * MM),
        via("via20-no-probes", 3031950, 0.02 * MM, probes=False),
        *(box(f"box-pec-{n}", (n, n, n), "pec") for n in (64, 128, 256)),
        # Without layers, so that only the length of the rows along z differs.
        *(box(f"rows-{n}", (128, 128, n), "pec", precisions=(SINGLE,)) for n in (255, 256, 257)),
    )
}


@dataclass(frozen=True)
class Change:
    name: str  # for --changes. Variants of one change, such as blocks of other shapes, share it
    options: dict  # of CudaOptions in cuda/fdtd.h
    cases: tuple
    precisions: tuple = (SINGLE, DOUBLE)
    # The options of the solver it is compared with, if that is not the plain one. For a change that
    # needs several options when only one of them is to be measured.
    against: dict = field(default_factory=dict)


CHANGES = (
    Change("join_probes", {"join_probes": True}, ("via80", "via20", "box-cpml-256")),
    *(
        Change("blocks", {"block_z": z, "block_y": y}, ("via20", "box-cpml-256"), (SINGLE,))
        for z, y in ((64, 4), (128, 1), (1, 128))
    ),
    *(
        Change("slabs", {"slab": n}, ("via20", "box-cpml-256", "box-cpml-192"))
        for n in (1, 2, 4, 16)
    ),
    Change("material_table", {"material_table": True}, ("via80", "via20", "box-cpml-256")),
    Change(
        "mixed_precision", {"mixed_precision": True}, ("via80", "via20", "box-cpml-256"), (DOUBLE,)
    ),
    # Where the rows are not a multiple of 32 points already. On box-cpml-256 it changes nothing.
    Change("pad_rows", {"pad_rows": True}, ("via80", "via20", "rows-255", "rows-257")),
    Change("one_kernel", {"one_kernel": True}, ("via80", "via20", "box-cpml-256")),
    Change(
        "shared_memory",
        {**fdtd_cases.SHARED_BLOCK, "shared_memory": True},
        ("via80", "via20", "box-cpml-256"),
        against=fdtd_cases.SHARED_BLOCK,
    ),
)
NAMES = tuple(dict.fromkeys(change.name for change in CHANGES))


def groups_of_changes(names, case, precision):
    """(against, list of options) for each plain solver of a case and the changes compared with it.

    A group has one pair more than it has changes: the plain solver against a second one.
    """
    here = [
        change
        for change in CHANGES
        if change.name in names and case in change.cases and precision in change.precisions
    ]
    return [
        (against, [change.options for change in group])
        for against, group in groupby(here, key=lambda change: change.against)
    ]


STAGE_CASES = {
    "steady": ("box-cpml-256",),
    "changes": ("via80", "via20", "box-cpml-256", "box-cpml-192", "rows-255", "rows-257"),
    "combination": ("via80", "via20", "box-cpml-256"),
    "fmad": ("box-cpml-192", "via20"),
    "flags": ("box-cpml-128", "via80"),
    "triad": (),
}
CURVE_CASES = {
    "cuda": tuple(CASES),
    "cpu": ("box-cpml-64", "box-cpml-128", "box-cpml-192", "box-cpml-256", "via80"),
    "numpy": ("box-cpml-64", "box-cpml-128"),
}


def label(options):
    return " ".join(f"{name}={value}" for name, value in options.items()) or "plain"


# ---- what is recorded ----------------------------------------------------------------------------

GPU_STATE = {  # column: what nvidia-smi calls it
    "sm_mhz": "clocks.sm",
    "memory_mhz": "clocks.mem",
    "temperature_c": "temperature.gpu",
    "power_w": "power.draw",
    "throttle_reasons": "clocks_throttle_reasons.active",
    "ecc": "ecc.mode.current",
}
STATE = [*GPU_STATE, "load", "power_source"]
RUN = ["commit", "session", "started", "stage", "machine", "device", "threads"]
# attempt is for CPU curves: 1, or 2 if the machine was not steady. "again" marks the repeated case.
RUN += ["attempt", "fused_multiply_adds", "x86_64_v3", "case", "points", "precision"]
TIMED = [*RUN, "variant", "steps", "round", "order", "seconds"]
# What the solver says about itself: the pairs in its material table (0 without one), whether it has
# ca and cb in single and the fields in double, whether it uses shared memory, whether its rows are
# padded, whether one kernel updates h and E, the launches of each update kernel per step, the
# planes and the block of the first one, and the launches for the probes during the whole run.
TIMED += ["materials", "mixed_precision", "shared_memory", "pad_rows", "one_kernel"]
TIMED += ["update_launches", "planes", "block", "probe_launches"]
TIMED += [f"{name}_{when}" for when in ("before", "after") for name in STATE]
COLUMNS = {
    "throughput.csv": TIMED,
    "pairs.csv": [*TIMED, "change"],
    # against: the variant that a change was compared with, in the stages changes and combination.
    # In combination it is plain or all changes together, which tells the two kinds of pairs apart
    "verdicts.csv": [*RUN, "change", "against", "median", "smallest", "largest"]
    + ["noise_smallest", "noise_largest", "verdict"],
    "memory.csv": [*RUN, "variant", "fields", "coefficients", "psi", "sources", "probes"]
    + ["counted", "measured", "measured_of"],
    "correctness.csv": [*RUN, "test", "variant", "value", "limit", "result"],
    # Written by profile_fdtd.py.
    "profile.csv": [*RUN, "variant", "ecc", "caches", "kernel", "launches"]
    + ["metric", "unit", "value"],
    "gate.csv": [*RUN, "checked", "power_source", "power_plan", "load", "windows_loads", "result"],
    # lines: of the change's code; best_alone: its largest ratio of the stage changes; gains: time
    # of the combination without it over the time of the combination
    "choice.csv": [*RUN, "change", "lines", "gain_needed", "best_alone", "combined_in"]
    + ["smallest_gain", "largest_gain", "kept", "reason"],
}


def gpu_state():
    query = "--query-gpu=" + ",".join(GPU_STATE.values())
    status, text = run(["nvidia-smi", "--id=0", query, "--format=csv,noheader,nounits"])
    values = [value.strip() for value in text.split(",")]
    if status != 0 or len(values) != len(GPU_STATE):
        print(f"nvidia-smi gave no state of the GPU: {text.strip()}")
        values = ["unknown"] * len(GPU_STATE)
    return dict(zip(GPU_STATE, values, strict=True))


def cpu_name():
    lines = Path("/proc/cpuinfo").read_text().splitlines()
    return next((line.split(":")[1].strip() for line in lines if "model name" in line), "unknown")


def kilobytes(path, name):
    """A value of /proc/meminfo or /proc/self/status, in bytes."""
    lines = Path(path).read_text().splitlines()
    return next(int(line.split()[1]) * 1024 for line in lines if line.startswith(name + ":"))


# Peak of model, solver, noise and conversions, in double (trial in D-036: 218).
HOST_BYTES_PER_POINT = 220


def fits_in_host_memory(case):
    return case.points * HOST_BYTES_PER_POINT <= kilobytes("/proc/meminfo", "MemAvailable")


# ---- runs ----------------------------------------------------------------------------------------


class Noise:
    """The E of fdtd_cases.start_from_noise, kept because on a large grid it takes seconds."""

    def __init__(self, model):
        self.model = model
        self.fields = {}

    def set_field(self, name, values):  # called by start_from_noise as if this were a solver
        self.fields[name] = values

    def put_into(self, solver):
        if not self.fields:
            fdtd_cases.start_from_noise(self, self.model)
        for name, values in self.fields.items():
            solver.set_field(name, values)


@dataclass(frozen=True)
class TimedRun:
    solver: object
    variant: str
    steps: int
    round: int
    order: int = 1  # within the round


class Bench:
    """One call of this script: what to run, and the files for the rows."""

    def __init__(self, options):
        from pcbfield import _cuda

        self.module = _cuda
        self.options = options
        self.device = options.device
        self.protocol = QUICK if options.quick else GPU if self.device == "cuda" else HOST
        self.failed = False
        on_gpu = self.device == "cuda"
        self.needs_idle_laptop = in_wsl() and not (on_gpu or options.quick or options.any_load)
        self.judges_speed = not (options.quick or options.any_load)
        label = " (quick)" * options.quick + " (machine not steady)" * options.any_load
        describe = ["git", "describe", "--always", "--dirty", "--exclude=*", "--abbrev=12"]
        self.columns = {
            "commit": run(describe)[1].strip(),
            "session": options.session + label,
            "started": datetime.now(UTC).isoformat(),
            "stage": options.stage,
            "machine": _cuda.device_info()["name"] if on_gpu else cpu_name(),
            "device": self.device,
            "threads": "" if on_gpu else os.environ.get("OMP_NUM_THREADS", os.cpu_count()),
            "attempt": options.child,
            "fused_multiply_adds": _cuda.fused_multiply_adds if on_gpu else "",
            "x86_64_v3": _cuda.x86_64_v3 if self.device == "cpu" else "",
        }

    def cases(self):
        """(case, precisions) of this stage, less what --cases and --precisions leave out."""
        for name in self.options.cases:
            case = CASES[name]
            precisions = [p for p in case.precisions if p in self.options.precisions]
            if not self.options.quick and not fits_in_host_memory(case):
                print(f"SKIPPED {name}: this machine has too little free memory for it")
            elif precisions:
                yield case, precisions

    def build(self, case):
        """The model, and the columns that name it in every row."""
        if self.options.quick:
            model = case.quick_build()
        else:
            model = case.build()
            if np.prod(model.shape) != case.points:
                raise ValueError(f"{case.name} has {model.shape} points, not {case.points}")
        return model, {"case": self.name(case.name), "points": int(np.prod(model.shape))}

    def name(self, case):
        return case + " (quick)" * self.options.quick

    def write(self, file, **values):
        path = self.options.output / file
        new = not path.exists()
        with path.open("a", newline="") as stream:  # closed, and so flushed, after every row
            writer = csv.DictWriter(stream, COLUMNS[file], lineterminator="\n")
            if new:
                writer.writeheader()
            writer.writerow(self.columns | values)

    def check(self, test, where, variant, value, limit, passed):
        """Record a test. The times of a rehearsal are too short to judge them."""
        result = "pass" if passed else "FAIL"
        if test.startswith(("T34", "fmad")) and self.options.quick:
            result = "not judged"
        self.failed |= result == "FAIL"
        values = {"test": test, "variant": variant, "value": value, "limit": limit}
        self.write("correctness.csv", **where, **values, result=result)
        print(f"{test} {where['case']} {where['precision']} {variant}: {value:.4g}, {result}")
        return passed

    def make_solver(self, model, problem, where, options):
        """A solver and its row in memory.csv. Its memory is read before anything has run."""
        precision = where["precision"]
        if self.device == "numpy":
            return NumpyFdtd(model, precision)
        free = self.module.free_device_bytes() if self.device == "cuda" else 0
        solver = CompiledFdtd(model, self.device, precision, problem=problem, **options)
        if self.device == "cuda":
            measured = free - self.module.free_device_bytes()
            self.write_memory(where, label(options), solver, measured, "solver")
        return solver

    def write_memory(self, where, variant, solver, measured, measured_of):
        counted = {}
        if self.device != "numpy":
            counted = solver.device_bytes()
            del counted["records"]  # they depend on the length of the run
            counted["counted"] = sum(counted.values())
            if where["case"] == "box-cpml-256" and self.device == "cuda" and variant == "plain":
                difference = measured - counted["counted"]
                passed = abs(difference) <= T35_LIMIT * counted["counted"]
                relative = difference / counted["counted"]
                self.check("T35", where, variant, relative, T35_LIMIT, passed)
        values = {"measured": measured, "measured_of": measured_of}
        self.write("memory.csv", **where, variant=variant, **counted, **values)

    def state(self):
        if self.device == "cuda":
            return gpu_state()
        return {"load": os.getloadavg()[0], "power_source": power_source()}

    def steps_for_a_run(self, solver):
        """How many steps take about as long as a timed run should."""
        steps = 1
        while (elapsed := seconds_of(solver, steps)) < self.protocol.seconds / 10:
            steps *= 2
        return max(1, round(steps * self.protocol.seconds / elapsed))

    def time(self, file, where, runs, **columns):
        """Time the runs one after the other and return their seconds."""
        result = []
        before = self.state()
        for r in runs:
            # nvidia-smi has just run, and the GPU had nothing to do meanwhile. So some steps come
            # first that are not timed.
            r.solver.run(max(1, r.steps // 10))
            seconds = seconds_of(r.solver, r.steps)
            after = self.state()
            values = {"variant": r.variant, "steps": r.steps, "round": r.round, "order": r.order}
            values |= variant_columns(r.solver)
            values |= {f"{name}_before": value for name, value in before.items()}
            values |= {f"{name}_after": value for name, value in after.items()}
            self.write(file, **where, **values, seconds=seconds, **columns)
            before = after
            result.append(seconds)
        return result


def seconds_of(solver, steps):
    """run() returns when the results are there: it waits for the GPU and fetches the probes."""
    start = perf_counter()
    solver.run(steps)
    return perf_counter() - start


def variant_columns(solver):
    if not isinstance(solver, CompiledFdtd):  # NumPy or the triad
        return {}
    columns = {"materials": solver.materials(), "mixed_precision": solver.mixed_precision()}
    columns |= {"shared_memory": solver.shared_memory(), "pad_rows": solver.pad_rows()}
    columns |= {"one_kernel": solver.one_kernel()}
    launches = solver.launches()
    if not launches:  # not on the GPU
        return columns
    return columns | {
        "update_launches": len(launches),
        "planes": launches[0].grid[2],
        "block": f"{launches[0].block[0]}x{launches[0].block[1]}",
        "probe_launches": solver.probe_launches(),
    }


def print_speed(where, steps, seconds):
    speeds = [where["points"] * steps / s / 1e6 for s in seconds]
    print(
        f"{where['case']} {where['precision']}: median {median(speeds):.4g} Mpt/s, "
        f"{min(speeds):.4g} to {max(speeds):.4g}, {steps} steps",
        flush=True,
    )


# ---- stages --------------------------------------------------------------------------------------


def curves(bench):
    """Speed and memory of the plain solver."""
    for case, precisions in bench.cases():
        memory_before = kilobytes("/proc/self/status", "VmRSS")
        model, names = bench.build(case)
        noise = Noise(model)
        for precision in precisions:
            curve(bench, model, noise, names | {"precision": precision}, memory_before)
        del model, noise  # or they would still take memory while the next model is built


def curve(bench, model, noise, where, memory_before):
    problem = None if bench.device == "numpy" else CompiledProblem(model, where["precision"])
    solver = bench.make_solver(model, problem, where, {})
    if bench.options.child:
        # The peak of this process, which makes nothing else (run_processes). One step touches all
        # arrays. getrusage would not do: it starts with the peak of the parent.
        solver.run(1)
        measured = kilobytes("/proc/self/status", "VmHWM") - memory_before
        bench.write_memory(where, "plain", solver, measured, "model and solver")
    noise.put_into(solver)
    solver.run(bench.protocol.warmup_steps)
    steps = bench.steps_for_a_run(solver)
    rounds = range(1, bench.protocol.rounds + 1)
    runs = [TimedRun(solver, "plain", steps, n) for n in rounds]
    seconds = bench.time("throughput.csv", where, runs)
    print_speed(where, steps, seconds)


def read_rows(path):
    if not path.exists():
        return []
    with path.open(newline="") as file:
        return list(csv.DictReader(file))


def curve_in_process(bench, attempt, threads, case, precision, python=sys.executable):
    """Median seconds per step of a curve in a process of its own, None if it gave no rows."""
    options = bench.options
    command = [python, __file__, options.stage, "--child", attempt]
    command += ["--device", options.device, "--output", str(options.output)]
    command += ["--session", options.session, "--cases", case, "--precisions", precision]
    command += ["--quick"] * options.quick + ["--any-load"] * options.any_load
    print(f"attempt {attempt}, threads {threads}: ", end="", flush=True)
    path = options.output / "throughput.csv"
    old = len(read_rows(path))
    environment = os.environ | {"OMP_NUM_THREADS": str(threads)}
    if subprocess.run(command, env=environment).returncode != 0:
        bench.failed = True
        return None
    rows = read_rows(path)[old:]
    return median(float(r["seconds"]) / int(r["steps"]) for r in rows) if rows else None


def wait_until_idle(bench, attempt):
    """Whether the laptop is ready. Waits, because the load of WSL is an average over a minute."""
    for check in range(IDLE_CHECKS):
        if check > 0:
            sleep(IDLE_WAIT)
        power, load = power_source(), os.getloadavg()[0]
        windows_loads, plan = ask_windows()
        reasons = why_not_idle(power, load, windows_loads)
        values = {"power_source": power, "power_plan": plan, "load": load}
        values |= {"windows_loads": " ".join(str(value) for value in windows_loads)}
        values |= {"checked": datetime.now(UTC).isoformat(), "threads": "", "attempt": attempt}
        bench.write("gate.csv", **values, result="; ".join(reasons) or "idle")
        if not reasons:
            return True
        print(f"The laptop is not idle: {'; '.join(reasons)}", flush=True)
    return False


def measure_until_steady(bench, measure):
    """Call measure(attempt), which tells if the machine was steady. If not, once more (D-036)."""
    for attempt in ("1", "2") if bench.needs_idle_laptop else ("1",):
        if bench.needs_idle_laptop and not wait_until_idle(bench, attempt):
            print(f"REFUSED attempt {attempt}: the laptop has to be on AC and idle")
            bench.failed = True
            return
        if measure(attempt):
            return
        print(f"MACHINE NOT STEADY in attempt {attempt}", flush=True)


def check_steady(bench, attempt, curve, variant, first, again):
    """Whether two equal processes were equally fast. Without one of the times nobody can tell."""
    if first is None or again is None:
        return True
    threads, case, precision = curve
    moved = again / first
    steady = abs(moved - 1) <= STEADY or not bench.judges_speed
    result = "steady" if steady else "machine not steady"
    if not bench.judges_speed:
        result = "not judged"
    values = {"threads": threads, "case": bench.name(case), "precision": precision}
    values |= {"test": "first case again", "variant": variant, "value": moved, "limit": STEADY}
    bench.write("correctness.csv", **values, attempt=attempt, result=result)
    print(f"{case} {precision}, threads {threads}, {variant}: {moved:.3f} of the time, {result}")
    return steady


def cpu_curves(bench):
    """The curves of a CPU solver: all of them, then those of the first case again."""
    options = bench.options
    curves = [
        (threads, name, precision)
        for name in options.cases
        for threads in options.threads
        for precision in options.precisions
        if precision in CASES[name].precisions
    ]

    def measure(attempt):
        seconds = {c: curve_in_process(bench, attempt, *c) for c in curves}
        first_case = [c for c in curves if c[1] == curves[0][1]]
        again = {c: curve_in_process(bench, f"{attempt} again", *c) for c in first_case}
        return all(
            [check_steady(bench, attempt, c, "plain", seconds[c], again[c]) for c in first_case]
        )

    measure_until_steady(bench, measure)


def flags(bench):
    """Trial of compiler flags: is the build with -march=x86-64-v3 -ffp-contract=off worth it?"""
    options = bench.options
    ask = ["-c", "from pcbfield import _cuda; print(_cuda.x86_64_v3)"]
    here, other = sys.executable, str(options.flags_python)
    if (run([here, *ask]), run([other, *ask])) != ((0, "False\n"), (0, "True\n")):
        sys.exit("flags needs PCBFIELD_X86_64_V3=OFF here and ON for the python of --flags-python")
    command = [other, str(ROOT / "analysis" / "phase5_identical.py"), "cpu"]
    status = subprocess.run(command + ["--steps", "2", "1"] * options.quick).returncode
    where = {"case": "busy_model", "precision": "both"}
    if not bench.check("identical to NumPy", where, FLAGS, status, 0, status == 0):
        return
    threads = os.cpu_count()  # the number with which the GPU is compared

    def measure(attempt):
        gains, all_steady = [], True
        for name in options.cases:
            for precision in options.precisions:
                curve = (threads, name, precision)
                again = f"{attempt} again"
                # As for the pairs of the GPU, the order is swapped in the second round.
                plain = [curve_in_process(bench, attempt, *curve, here)]
                new = [curve_in_process(bench, attempt, *curve, other)]
                new.append(curve_in_process(bench, again, *curve, other))
                plain.append(curve_in_process(bench, again, *curve, here))
                if None in plain + new:
                    bench.failed = True
                    return True  # no reason to measure again
                same = [
                    check_steady(bench, attempt, curve, variant, *times)
                    for variant, times in (("plain", plain), (FLAGS, new))
                ]
                all_steady &= all(same)
                ratios = [p / n for p, n in zip(plain, new, strict=True)]
                gains.append(median(ratios))
                write_gain(bench, attempt, curve, ratios, all(same))
        if all_steady and bench.judges_speed:
            print(f"Smallest gain {min(gains):.3f}. D-036 asks for {FLAGS_GAIN} in every case.")
        return all_steady

    measure_until_steady(bench, measure)


def write_gain(bench, attempt, curve, ratios, steady):
    threads, case, precision = curve
    text = "at least 20 %" if median(ratios) >= FLAGS_GAIN else "less than 20 %"
    if not steady:
        text = "machine not steady"
    if not bench.judges_speed:
        text = "not judged"
    values = {"threads": threads, "case": bench.name(case), "precision": precision}
    values |= {"median": median(ratios), "smallest": min(ratios), "largest": max(ratios)}
    bench.write("verdicts.csv", **values, attempt=attempt, change=FLAGS, verdict=text)
    print(f"{case} {precision} {FLAGS}: gain {median(ratios):.3f}, {text}", flush=True)


def steady(bench):
    """T34: do 2 N steps take twice as long as N, and is the machine as fast as at the beginning?"""
    for case, precisions in bench.cases():
        model, names = bench.build(case)
        noise = Noise(model)
        for precision in precisions:
            where = names | {"precision": precision}
            solver = bench.make_solver(model, CompiledProblem(model, precision), where, {})
            noise.put_into(solver)
            solver.run(bench.protocol.warmup_steps)
            steps = bench.steps_for_a_run(solver)
            runs = [
                TimedRun(solver, "plain", order * steps, n, order)
                for n in range(1, bench.protocol.rounds + 1)
                for order in (1, 2)
            ]
            seconds = bench.time("throughput.csv", where, runs)
            once, twice = seconds[0::2], seconds[1::2]
            print_speed(where, steps, once)
            ratio = median(twice) / median(once)
            passed = abs(ratio / 2 - 1) <= T34_TWICE
            bench.check("T34 2N over N", where, "plain", ratio, T34_TWICE, passed)
            first = first_steady_seconds_per_step(bench, where)
            if first is None:
                print("This is the first steady stage in this directory, so there is no drift yet.")
                continue
            drift = median(once) / steps / first
            passed = abs(drift - 1) <= T34_DRIFT
            bench.check("T34 end over start", where, "plain", drift, T34_DRIFT, passed)


def first_steady_seconds_per_step(bench, where):
    """Median of the first process that ran this stage in this session, None if it is this one."""
    wanted = {n: str(v) for n, v in bench.columns.items() if n not in ("commit", "started")}
    wanted |= {"case": where["case"], "precision": where["precision"], "order": "1"}
    rows = read_rows(bench.options.output / "throughput.csv")
    rows = [row for row in rows if wanted.items() <= row.items()]
    started = min(row["started"] for row in rows)
    if started == bench.columns["started"]:
        return None
    return median(
        float(row["seconds"]) / int(row["steps"]) for row in rows if row["started"] == started
    )


def changes(bench):
    """Pairs of the plain solver and one variant, made from the same arrays.

    After them come the changes that are compared with plain kernels on blocks of another shape.
    """
    if bench.device == "cpu":
        print(
            "REHEARSAL: the C++ solver has no launches. Plain runs in place of each change of them."
        )
    for case, precisions in bench.cases():
        model, names = bench.build(case)
        noise = Noise(model)
        for precision in precisions:
            where = names | {"precision": precision}
            problem = CompiledProblem(model, precision)
            groups = groups_of_changes(bench.options.changes, case.name, precision)
            for against, variants in groups:
                compare_with_plain(bench, model, problem, noise, where, against, variants)
            del problem  # or it would still take memory while the next one is made
        del model, noise


def what_runs(bench, options):
    """The name and the options of a variant. In a rehearsal plain may have to take its place."""
    if bench.device == "cpu" and options.keys() - CPU_OPTIONS:
        return f"plain instead of {label(options)}", {}
    return label(options), options


def compare_with_plain(bench, model, problem, noise, where, against, list_of_options):
    """First plain against a second plain solver, which gives the noise band. Then each variant.

    against has the options of both plain solvers: none, another shape of the blocks, or in the
    stage combination all changes together. T33 holds a variant to the limit of the two together.
    Returns for each variant True if it passed T33 and was timed, False if it failed T33, and None
    if it was not made because plain does not repeat its own result.
    """
    plain_name, against = what_runs(bench, against)
    plain = bench.make_solver(model, problem, where, against)
    noise.put_into(plain)
    plain.run(bench.protocol.check_steps)
    expected = results_of(plain)
    plain.run(bench.protocol.warmup_steps)
    steps = bench.steps_for_a_run(plain)

    band, timed = None, []
    for options in (None, *list_of_options):
        again = options is None
        if again:
            name, options = f"{plain_name} again", against
        else:
            name, options = what_runs(bench, options)
        variant = bench.make_solver(model, problem, where, options)
        noise.put_into(variant)
        variant.run(bench.protocol.check_steps)
        difference, identical = compare(variant, expected)
        fused = bench.columns["fused_multiply_adds"]
        limit = t33_limit(against | options, where["precision"], fused)
        passed = identical if limit == "identical" else difference <= limit
        if bench.check("T33", where, name, difference, limit, passed):  # or it is not timed
            variant.run(bench.protocol.warmup_steps)
            ratios = time_pair(bench, where, plain, plain_name, variant, name, steps)
            band = band or ratios
            write_verdict(bench, where, name, plain_name, ratios, band)
        if band is None:
            print(f"{plain_name} does not repeat its own result, so nothing is compared with it.")
            return [None] * len(list_of_options)
        if not again:
            timed.append(passed)
        del variant  # gives its memory back before the next one is made
    return timed


def results_of(solver):
    """Copies of all fields and probe records."""
    fields = {name: solver.field(name) for name in FIELDS}
    return fields | {f"probe {name}": solver.probe(name) for name in solver.probes}


def compare(solver, expected):
    """The largest difference relative to the largest field value, and if all numbers are equal."""
    scale = max(np.abs(expected[name]).max() for name in FIELDS)
    largest, identical = 0.0, True
    for name, values in expected.items():  # one at a time, to save memory
        is_probe = name.startswith("probe ")
        found = solver.probe(name.removeprefix("probe ")) if is_probe else solver.field(name)
        largest = np.maximum(largest, np.abs(found - values).max() / scale)  # keeps a NaN
        identical &= np.array_equal(found, values)
    return float(largest), identical


def time_pair(bench, where, plain, plain_name, variant, name, steps):
    """The ratios t(plain) / t(variant) of all rounds. The order is swapped from round to round."""
    runs = []
    for n in range(1, bench.protocol.rounds + 1):
        pair = [(plain, plain_name), (variant, name)]
        if n % 2 == 0:
            pair.reverse()
        runs += [TimedRun(s, text, steps, n, order) for order, (s, text) in enumerate(pair, 1)]
    seconds = bench.time("pairs.csv", where, runs, change=name)
    of_plain = [s for s, r in zip(seconds, runs, strict=True) if r.solver is plain]
    of_variant = [s for s, r in zip(seconds, runs, strict=True) if r.solver is variant]
    return [p / v for p, v in zip(of_plain, of_variant, strict=True)]


def write_verdict(bench, where, name, plain_name, ratios, band):
    text = "noise band" if ratios is band else verdict(ratios, band)
    values = {"median": median(ratios), "smallest": min(ratios), "largest": max(ratios)}
    values |= {"noise_smallest": min(band), "noise_largest": max(band), "verdict": text}
    bench.write("verdicts.csv", **where, change=name, against=plain_name, **values)
    print(
        f"{where['case']} {where['precision']} {name}: {plain_name} takes {median(ratios):.3f} "
        f"times as long, {min(ratios):.3f} to {max(ratios):.3f}: {text}",
        flush=True,
    )


# ---- the combination (D-036, D-047) -------------------------------------------------------------

RULE_CASES = ("via80", "via20", "box-cpml-256")  # where a change has to gain, and must not lose
GAIN, LONG_GAIN, LONG = 1.10, 1.15, 30  # what a change has to gain, and one of more than LONG lines
LOSS = HURT  # a change may lose no more than 3 %: plain over it at least 0.97
# Lines of solver code that each change added: in cuda/ and src/pcbfield/fdtd_compiled.py, without
# empty lines, comments and docstrings, after the commit that added the change less before it
# (D-047). All of them have more than LONG.
LINES = {
    "join_probes": 95,  # 1b268d5
    "material_table": 117,  # 594b6e1
    "mixed_precision": 69,  # 1203209
    "shared_memory": 74,  # 86d6061
    "pad_rows": 68,  # f48c953
    "one_kernel": 205,  # 7977d14
}
# It helped in session 1 (V-015) and is not measured alone again.
FROM_SESSION_1 = ("join_probes",)
# The solvers refuse these pairs (Storage in cuda/fdtd_storage.h, make_launches in fdtd_cuda.cu).
EXCLUDED = (
    {"material_table", "mixed_precision"},
    {"one_kernel", "mixed_precision"},
    {"one_kernel", "shared_memory"},
)


def change_named(name):
    (change,) = [change for change in CHANGES if change.name == name]
    return change


def options_of(names):
    """The options of a solver with all these changes, always in the same order."""
    together = {}
    for name in LINES:
        if name in names:
            together |= change_named(name).options
    return together


def needed_gain(name):
    return LONG_GAIN if LINES[name] > LONG else GAIN


def percent(ratio):
    return round(100 * (ratio - 1))


def rows_of(rows, change, against):
    """The rows of verdicts.csv of a comparison, on the cases of the rule, by (case, precision)."""
    found = {}
    for row in rows:
        case = row["case"].removesuffix(" (quick)")
        if (row["change"], row["against"]) == (change, against) and case in RULE_CASES:
            found[case, row["precision"]] = row
    return found


def alone(rows, name):
    """The rows of a change in the stage changes, by case and precision."""
    change = change_named(name)
    return rows_of(rows, label(change.options), label(change.against))


def why_not_combined(name, rows, judged=True):
    """Why a change does not enter the combination, None if it does.

    rows are those of the stage changes. Alone, a change has to help measurably on one case of the
    rule and lose no more than 3 % on any of them. How much it has to gain is asked only of the gain
    in the combination (D-036). The material table also enters without a gain, because it saves
    memory. Times of a rehearsal cannot decide, so there every change that was measured enters.
    """
    if name in FROM_SESSION_1:
        return None
    found = alone(rows, name)
    if not judged:
        return None if found else "not measured alone"
    change = change_named(name)
    asked = {(case, p) for case in change.cases if case in RULE_CASES for p in change.precisions}
    if missing := sorted(asked - found.keys()):
        return "not measured alone on " + ", ".join(" ".join(where) for where in missing)
    ratios = {where: float(row["median"]) for where, row in found.items()}
    worst = min(ratios, key=ratios.get)
    if ratios[worst] < LOSS:
        return f"loses more than 3 % alone: {ratios[worst]:.3f} on {' '.join(worst)}"
    if name == "material_table":
        return None
    if not any(row["verdict"] == "helped" for row in found.values()):
        return "did not help alone on any case of the rule"
    return None


def combine(rows, names, precision):
    """The changes of names that go together in one precision, and why the others do not.

    The change that gained most alone comes first. A change that the solver cannot combine with one
    taken before is left out. rows are those of the stage changes.
    """

    def best(name):
        if name in FROM_SESSION_1:
            return math.inf
        ratios = [float(r["median"]) for (_, p), r in alone(rows, name).items() if p == precision]
        return max(ratios, default=0)

    chosen, left_out = [], {}
    here = [name for name in names if precision in change_named(name).precisions]
    for name in sorted(here, key=best, reverse=True):
        if clash := [other for other in chosen if {name, other} in EXCLUDED]:
            left_out[name] = f"cannot be combined with {clash[0]}, which gained more alone"
        else:
            chosen.append(name)
    return chosen, left_out


def decide(rows, chosen, failed=None, failed_without=None):
    """Whether each change of the combination stays: kept is "yes" or "no", and the reason.

    rows are those of the stage combination, chosen has the changes of each precision. The gain of a
    change is the time of the combination without it over the time of the combination (D-036). It
    counts if the solver without the change was slower by the verdict "hurt". It has to be measured
    on every case of the rule, in every precision in which the change was combined. failed has the
    cases of each precision in which the combination failed T33: no change of it stays.
    failed_without has, for a change, the cases ("via80 float32") in which the combination without
    it failed T33. It was not timed there, so the change does not stay, and that is the reason.
    """
    decisions = {}
    for name in dict.fromkeys(name for names in chosen.values() for name in names):
        wrong = [
            f"{case} {precision}"
            for precision, names in chosen.items()
            if name in names
            for case in (failed or {}).get(precision, [])
        ]
        if wrong:
            reason = "the combination failed T33 on " + ", ".join(wrong)
            decisions[name] = {"gains": {}, "kept": "no", "reason": reason}
            continue
        gains, counted, missing = {}, [], []
        for precision, names in chosen.items():
            if name not in names:
                continue
            without = options_of([other for other in names if other != name])
            found = rows_of(rows, label(without), label(options_of(names)))
            for case in RULE_CASES:
                if (row := found.get((case, precision))) is None:
                    missing.append(f"{case} {precision}")
                    continue
                gains[case, precision] = 1 / float(row["median"])
                if row["verdict"] == "hurt":
                    counted.append(gains[case, precision])
        decisions[name] = {"gains": gains} | judge_gains(name, gains, counted, missing)
        if cases := (failed_without or {}).get(name):
            reason = "the combination without it failed T33 on " + ", ".join(cases)
            decisions[name] |= {"kept": "no", "reason": reason}
    return decisions


def judge_gains(name, gains, counted, missing):
    if missing:
        return {"kept": "no", "reason": "not measured together on " + ", ".join(missing)}
    worst = min(gains, key=gains.get)
    if gains[worst] < LOSS:
        reason = f"loses more than 3 % together: {gains[worst]:.3f} on {' '.join(worst)}"
        return {"kept": "no", "reason": reason}
    if max(counted, default=0) >= needed_gain(name):
        return {"kept": "yes", "reason": f"gains {max(counted):.3f} together"}
    if name == "material_table":
        return {"kept": "yes", "reason": "loses no more than 3 % together, and saves memory"}
    return {"kept": "no", "reason": f"gains less than {percent(needed_gain(name))} % together"}


def combination(bench):
    """All changes that may stay, together against plain and together against all but one.

    In a rehearsal on the CPU only the changes of the C++ solver can be combined.
    """
    output, session = bench.options.output, bench.columns["session"]
    rows = read_rows(output / "verdicts.csv")
    measured = [row for row in rows if (row["stage"], row["session"]) == ("changes", session)]
    names = list(LINES)
    if bench.device == "cpu":
        names = [name for name in names if change_named(name).options.keys() <= CPU_OPTIONS]
        print(f"REHEARSAL: only the changes of the C++ solver are combined: {', '.join(names)}")
    reasons = {name: why_not_combined(name, measured, bench.judges_speed) for name in names}
    candidates = [name for name in names if reasons[name] is None]
    chosen, notes = {}, {name: [] for name in names}
    for precision in bench.options.precisions:
        chosen[precision], left_out = combine(measured, candidates, precision)
        for name, reason in left_out.items():
            notes[name].append(f"{precision}: {reason}")
        print(f"{precision}: {', '.join(chosen[precision]) or 'nothing'} together", flush=True)
    combined = {p: {"changes": n, "options": options_of(n)} for p, n in chosen.items()}
    (output / "combination.json").write_text(json.dumps(combined, indent=2) + "\n")

    failed = {precision: [] for precision in chosen}  # where all together failed T33
    failed_without = {}  # for a change, where all together without it failed T33
    for case, precisions in bench.cases():
        model, names_of_case = bench.build(case)
        noise = Noise(model)
        for precision in precisions:
            if not chosen[precision]:
                continue
            where = names_of_case | {"precision": precision}
            problem = CompiledProblem(model, precision)
            together = options_of(chosen[precision])
            (passed,) = compare_with_plain(bench, model, problem, noise, where, {}, [together])
            if passed:
                but_one = [
                    options_of([other for other in chosen[precision] if other != name])
                    for name in chosen[precision]
                ]
                timed = compare_with_plain(bench, model, problem, noise, where, together, but_one)
                for name, passed in zip(chosen[precision], timed, strict=True):
                    if passed is False:  # None: nothing was compared, for another reason
                        failed_without.setdefault(name, []).append(f"{where['case']} {precision}")
            elif passed is False:  # a wrong solver is the reference of nothing (D-036: not timed)
                failed[precision].append(where["case"])
            # None: plain does not repeat its own result, and the combination was not even made
            del problem
        del model, noise

    rows = read_rows(output / "verdicts.csv")
    now = [r for r in rows if r["started"] == bench.columns["started"]]
    decisions = decide(now, chosen, failed, failed_without)
    for name in names:
        decision = decisions.get(name)
        if not bench.judges_speed:
            decision = (decision or {}) | {"kept": "not judged", "reason": "a rehearsal"}
        elif decision is None:  # it was not combined
            decision = {"kept": "no", "reason": reasons[name] or "not combined"}
        write_choice(bench, name, measured, chosen, decision, notes[name])


def write_choice(bench, name, measured, chosen, decision, notes):
    ratios = [float(row["median"]) for row in alone(measured, name).values()]
    gains = decision.get("gains", {}).values()
    reason = "; ".join([decision["reason"], *notes])
    values = {"change": name, "lines": LINES[name], "gain_needed": needed_gain(name)}
    values |= {"best_alone": max(ratios, default="")}
    values |= {"combined_in": " ".join(p for p, names in chosen.items() if name in names)}
    values |= {"smallest_gain": min(gains, default=""), "largest_gain": max(gains, default="")}
    bench.write("choice.csv", **values, kept=decision["kept"], reason=reason)
    print(f"{name}: kept {decision['kept']}, {reason}", flush=True)


def fmad(bench):
    """Curves of this build, and the comparison if it is the last of the four processes."""
    curves(bench)
    if bench.device == "cpu":
        print("REHEARSAL: the C++ solver is the same in both builds. Nothing is compared.")
        return
    rows = read_rows(bench.options.output / "throughput.csv")
    wanted = {"stage": "fmad", "session": bench.columns["session"]}
    rows = [row for row in rows if wanted.items() <= row.items()]
    processes = sorted({(row["started"], row["fused_multiply_adds"]) for row in rows})
    if [fused for _, fused in processes] != ["True", "False", "False", "True"]:
        print(f"Not compared yet: {len(processes)} of the runs normal, without, without, normal")
        return
    for case, precision in dict.fromkeys((row["case"], row["precision"]) for row in rows):
        curve = [row for row in rows if (row["case"], row["precision"]) == (case, precision)]
        compare_builds(bench, curve, [started for started, _ in processes])


def compare_builds(bench, rows, processes):
    """D-036: do the two normal runs agree, and does the other build lose 3 % or more?"""
    where = {name: rows[0][name] for name in ("case", "points", "precision")}
    times = []  # seconds per step of each process, which chose its number of steps itself
    for started in processes:
        mine = [float(r["seconds"]) / int(r["steps"]) for r in rows if r["started"] == started]
        if len(mine) != bench.protocol.rounds:
            print(f"{where['case']} {where['precision']}: a process did not finish its runs")
            bench.failed = True
            return
        times.append(median(mine))
    normal, without, without_again, normal_again = times
    moved = normal_again / normal
    agree = bench.check(
        "fmad normal again", where, "plain", moved, FMAD_AGREE, abs(moved - 1) <= FMAD_AGREE
    )
    ratios = [normal / without, normal_again / without_again]
    text = "loses 3 % or more" if median(ratios) <= HURT else "loses less than 3 %"
    if not agree:
        text = "the two normal runs differ"
    if bench.options.quick:
        text = "not judged"
    change = "PCBFIELD_FMAD=OFF"
    values = {"median": median(ratios), "smallest": min(ratios), "largest": max(ratios)}
    bench.write("verdicts.csv", **where, change=change, **values, verdict=text)
    print(f"{where['case']} {where['precision']} {change}: {median(ratios):.3f}, {text}")


TRIAD_POINTS = 64 * 1024 * 1024
TRIAD_BYTES = 12  # per point: reads b and c, writes a


def make_triad(points):
    """The kernel a[i] = b[i] + 0.5 * c[i]. From c = 0 the values go to 2."""
    from pcbfield import _cuda

    return _cuda.make_triad(np.ones(points, np.float32), np.zeros(points, np.float32), 0.5)


def triad(bench):
    """256 MiB per array. The values at the end show that the kernel has run."""
    if bench.device != "cuda":
        print("SKIPPED triad: it is a kernel and needs a GPU")
        return
    n = 1024 if bench.options.quick else TRIAD_POINTS
    where = {"case": "triad", "points": n, "precision": SINGLE}
    arrays = make_triad(n)
    arrays.run(bench.protocol.warmup_steps)
    steps = bench.steps_for_a_run(arrays)
    runs = [TimedRun(arrays, "", steps, r) for r in range(1, bench.protocol.rounds + 1)]
    seconds = bench.time("throughput.csv", where, runs)
    print(f"triad: median {TRIAD_BYTES * n * steps / median(seconds) / 1e9:.4g} GB/s")
    error = float(np.abs(arrays.values() - 2).max())
    bench.check("triad values", where, "", error, 0, error == 0)


STAGES = {
    "triad": triad,
    "steady": steady,
    "curves": curves,
    "changes": changes,
    "combination": combination,
    "fmad": fmad,
    "flags": flags,
}


def parse(argv):
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("stage", choices=STAGES)
    parser.add_argument("--device", choices=CURVE_CASES, required=True)
    parser.add_argument("--output", type=Path, required=True, help="directory for the CSV files")
    parser.add_argument("--session", default="trial", help="written into every row")
    parser.add_argument("--cases", nargs="+", choices=CASES, metavar="NAME")
    parser.add_argument("--precisions", nargs="+", choices=(SINGLE, DOUBLE))
    parser.add_argument("--threads", type=int, nargs="+", help="for the curves of the C++ solver")
    parser.add_argument("--changes", nargs="+", choices=NAMES, metavar="NAME", help="for changes")
    parser.add_argument("--flags-python", type=Path, help="python of the build for flags")
    parser.add_argument("--quick", action="store_true", help="rehearse on tiny grids")
    parser.add_argument("--any-load", action="store_true", help="a trial on a busy laptop")
    # Set by curve_in_process: this process makes one curve, for this attempt.
    parser.add_argument("--child", default="", metavar="ATTEMPT", help=argparse.SUPPRESS)
    options = parser.parse_args(argv)
    if options.device == "numpy" and options.stage != "curves":
        parser.error("the NumPy solver only has curves")
    rehearsal_only = ("steady", "changes", "combination", "fmad", "triad")
    if options.device == "cpu" and options.stage in rehearsal_only:
        if not options.quick:
            parser.error(f"{options.stage} without a GPU is only a rehearsal: add --quick")
    if options.stage == "flags" and not options.child:
        if options.device != "cpu" or not options.flags_python:
            parser.error("flags is for the C++ solver and needs --flags-python")
        # Not resolve(): it would follow the link and leave the environment.
        options.flags_python = options.flags_python.absolute()
    if options.stage == "curves":
        allowed, default = CASES, CURVE_CASES[options.device]
    else:
        allowed = default = STAGE_CASES[options.stage]
    options.cases = options.cases or default
    if unknown := [name for name in options.cases if name not in allowed]:
        parser.error(f"{options.stage} has no case {', '.join(unknown)}")
    options.precisions = options.precisions or [SINGLE, DOUBLE]
    if options.changes and options.stage != "changes":
        parser.error("--changes is only for the stage changes")
    options.changes = options.changes or NAMES
    if options.threads and (options.stage, options.device) != ("curves", "cpu"):
        parser.error("--threads is only for the curves of the C++ solver")
    if options.device == "numpy":
        options.threads = [1]
    options.threads = options.threads or sorted({1, os.cpu_count()})
    options.output = options.output.resolve()
    if options.any_load and options.device == "cuda":
        parser.error("--any-load is for the CPU solvers, the GPU has no such check")
    if options.any_load and options.output.is_relative_to(RESULTS):
        parser.error("a trial does not belong in results/")
    return options


def prepare_output(directory):
    directory.mkdir(parents=True, exist_ok=True)
    machine = directory / "machine.json"
    if not machine.exists():
        description = describe_machine() | {"cpu": cpu_name(), "processors": os.cpu_count()}
        machine.write_text(json.dumps(description, indent=2) + "\n")


def main(argv):
    options = parse(argv)
    prepare_output(options.output)
    stage = STAGES[options.stage]
    if options.child:
        stage = curves
    elif options.stage == "curves" and options.device != "cuda":
        stage = cpu_curves
    bench = Bench(options)
    stage(bench)
    return 1 if bench.failed else 0


if __name__ == "__main__":
    sys.exit(main(sys.argv[1:]))
