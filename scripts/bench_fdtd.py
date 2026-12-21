"""Speed and memory of the NumPy, C++ and CUDA solvers (D-036 to D-038, D-041, D-048, D-049).

Usage: uv run --no-sync python scripts/bench_fdtd.py STAGE --device DEVICE --output DIRECTORY
           [--session NAME] [--cases NAME ...] [--precisions float32 float64] [--threads N ...]
           [--changes NAME ...] [--flags-python PATH] [--quick] [--any-load]

STAGE is one of
    triad    a[i] = b[i] + s * c[i], for the bandwidth that a simple kernel reaches
    steady   T34: does the time grow with the number of steps, and is the plain solver as fast as in
             the first steady stage that wrote to this directory?
    curves   speed and memory of the plain solver on each case. On the GPU also of the final one,
             with the changes that were kept (D-048), after T33 against plain
    changes  each change of the CUDA solver against the plain one, in pairs. --changes chooses
             changes by their names in CHANGES, all of them by default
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
rehearsal may run steady, changes, fmad or triad without a GPU.

Every run is a row, written at once. The files are
    throughput.csv   triad, steady, curves, fmad and flags
    pairs.csv        changes: which solver ran when, and how long
    verdicts.csv     the ratios of each pair and what D-036 calls them, also for fmad and flags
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
import os
import platform
import subprocess
import sys
from collections.abc import Callable
from dataclasses import dataclass, replace
from datetime import UTC, datetime
from functools import partial
from pathlib import Path
from statistics import median
from time import perf_counter, sleep

import numpy as np
from gpu_check import describe_machine, run

from pcbfield import fdtd_cases, via3d
from pcbfield.fdtd_compiled import CPU_OPTIONS, PLAIN, CompiledFdtd, CompiledProblem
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


def t33_limit(options, precision, fused_multiply_adds):
    """How far a variant may be off after the first steps, "identical" if it may not be off at all.

    Options that only move launches change no operation. The material table needs another kernel for
    E. In it the compiler may fuse other multiplications and additions, if it fuses any.
    """
    if options.get("material_table") and fused_multiply_adds:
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


# Measured in sessions 1 and 2 (V-015, V-016). The changes that lost are no longer in the solver
# (D-048).
CHANGES = (
    Change("join_probes", {"join_probes": True}, ("via80", "via20", "box-cpml-256")),
    *(
        Change("blocks", {"block_z": z, "block_y": y}, ("via20", "box-cpml-256"), (SINGLE,))
        for z, y in ((64, 4), (128, 1), (1, 128))
    ),
    Change("material_table", {"material_table": True}, ("via80", "via20", "box-cpml-256")),
)
NAMES = tuple(dict.fromkeys(change.name for change in CHANGES))


def changes_of(names, case, precision):
    """The options of each change in names that is measured on this case in this precision."""
    return [
        change.options
        for change in CHANGES
        if change.name in names and case in change.cases and precision in change.precisions
    ]


STAGE_CASES = {
    "steady": ("box-cpml-256",),
    "changes": ("via80", "via20", "box-cpml-256"),
    "fmad": ("box-cpml-192", "via20"),
    "flags": ("box-cpml-128", "via80"),
    "triad": (),
}
CURVE_CASES = {
    "cuda": tuple(CASES),
    "cpu": ("box-cpml-64", "box-cpml-128", "box-cpml-192", "box-cpml-256", "via80"),
    "numpy": ("box-cpml-64", "box-cpml-128"),
}


# The changes that Phase 5 kept, which are the defaults of the CUDA solver (D-048).
FINAL = {"join_probes": True, "material_table": True}


def label(options):
    if options == FINAL:
        return "final"
    return " ".join(f"{name}={value}" for name, value in options.items()) or "plain"


def solver_options(options, device):
    """The options of CompiledFdtd for a variant, which is the plain solver with these options.

    The defaults of the CUDA solver are the changes that Phase 5 kept (D-048), so every solver of
    the GPU is asked for the plain version first. That of the CPU is the plain one by default.
    """
    return PLAIN | options if device == "cuda" else options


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
# What the solver says about itself: the pairs in its material table (0 without one), the block of
# its update kernels, and the launches for the probes during the whole run.
TIMED += ["materials", "block", "probe_launches"]
TIMED += [f"{name}_{when}" for when in ("before", "after") for name in STATE]
COLUMNS = {
    "throughput.csv": TIMED,
    "pairs.csv": [*TIMED, "change"],
    # against: the variant that a change was compared with
    "verdicts.csv": [*RUN, "change", "against", "median", "smallest", "largest"]
    + ["noise_smallest", "noise_largest", "verdict"],
    "memory.csv": [*RUN, "variant", "fields", "coefficients", "psi", "sources", "probes"]
    + ["counted", "measured", "measured_of"],
    "correctness.csv": [*RUN, "test", "variant", "value", "limit", "result"],
    # Written by profile_fdtd.py.
    "profile.csv": [*RUN, "variant", "ecc", "caches", "kernel", "launches"]
    + ["metric", "unit", "value"],
    "gate.csv": [*RUN, "checked", "power_source", "power_plan", "load", "windows_loads", "result"],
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
        arguments = solver_options(options, self.device)
        solver = CompiledFdtd(model, self.device, precision, problem=problem, **arguments)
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
            # Only plain is held to T35, as in sessions 1 and 2. The final solver has no arrays ca
            # and cb, so the rounding of the driver is a larger part of its count (D-049). Its row
            # in memory.csv still has both numbers.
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
    columns = {"materials": solver.materials()}
    launch = solver.launch()
    if launch is None:  # not on the GPU
        return columns
    block = f"{launch.block[0]}x{launch.block[1]}"
    return columns | {"block": block, "probe_launches": solver.probe_launches()}


def print_speed(where, steps, seconds):
    speeds = [where["points"] * steps / s / 1e6 for s in seconds]
    variant = f" {where['variant']}" if "variant" in where else ""
    print(
        f"{where['case']} {where['precision']}{variant}: median {median(speeds):.4g} Mpt/s, "
        f"{min(speeds):.4g} to {max(speeds):.4g}, {steps} steps",
        flush=True,
    )


# ---- stages --------------------------------------------------------------------------------------


def curves(bench, final=True):
    """Speed and memory of the plain solver, and on the GPU also of the final one, if final."""
    with_final = final and bench.device == "cuda"
    for case, precisions in bench.cases():
        memory_before = kilobytes("/proc/self/status", "VmRSS")
        model, names = bench.build(case)
        noise = Noise(model)
        for precision in precisions:
            where = names | {"precision": precision}
            curve(bench, model, noise, where, memory_before, with_final)
        del model, noise  # or they would still take memory while the next model is built


def curve(bench, model, noise, where, memory_before, with_final):
    """The plain solver, and if with_final after it the final one (D-049).

    The final solver is compared with plain after the same first steps (T33). Both stay on the GPU
    until both are timed, and are compared one field at a time, so that the host never holds all
    fields of one of them. The number of steps of a timed run comes from plain.
    """
    problem = None if bench.device == "numpy" else CompiledProblem(model, where["precision"])
    plain = bench.make_solver(model, problem, where, {})
    if bench.options.child:
        # The peak of this process, which makes nothing else (run_processes). One step touches all
        # arrays. getrusage would not do: it starts with the peak of the parent.
        plain.run(1)
        measured = kilobytes("/proc/self/status", "VmHWM") - memory_before
        bench.write_memory(where, "plain", plain, measured, "model and solver")
    noise.put_into(plain)
    timed = [("plain", plain)]
    if with_final:
        plain.run(bench.protocol.check_steps)
        final = bench.make_solver(model, problem, where, FINAL)
        noise.put_into(final)
        final.run(bench.protocol.check_steps)
        if passes_t33(bench, where, "final", final, partial(result_of, plain), FINAL):
            timed.append(("final", final))  # or it is not timed
    steps = None
    for name, solver in timed:
        solver.run(bench.protocol.warmup_steps)
        steps = steps or bench.steps_for_a_run(solver)  # plain comes first
        rounds = range(1, bench.protocol.rounds + 1)
        runs = [TimedRun(solver, name, steps, n) for n in rounds]
        seconds = bench.time("throughput.csv", where, runs)
        print_speed(where | {"variant": name}, steps, seconds)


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
    """Pairs of the plain solver and one variant, made from the same arrays."""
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
            variants = changes_of(bench.options.changes, case.name, precision)
            compare_with_plain(bench, model, problem, noise, where, variants)
            del problem  # or it would still take memory while the next one is made
        del model, noise


def what_runs(bench, options):
    """The name and the options of a variant. In a rehearsal plain may have to take its place."""
    if bench.device == "cpu" and options.keys() - CPU_OPTIONS:
        return f"plain instead of {label(options)}", {}
    return label(options), options


def compare_with_plain(bench, model, problem, noise, where, list_of_options):
    """First plain against a second plain solver, which gives the noise band. Then each variant."""
    plain_name = "plain"
    plain = bench.make_solver(model, problem, where, {})
    noise.put_into(plain)
    plain.run(bench.protocol.check_steps)
    expected = results_of(plain)
    plain.run(bench.protocol.warmup_steps)
    steps = bench.steps_for_a_run(plain)

    band = None
    for options in (None, *list_of_options):
        if options is None:
            name, options = f"{plain_name} again", {}
        else:
            name, options = what_runs(bench, options)
        variant = bench.make_solver(model, problem, where, options)
        noise.put_into(variant)
        variant.run(bench.protocol.check_steps)
        if passes_t33(bench, where, name, variant, expected.__getitem__, options):  # or not timed
            variant.run(bench.protocol.warmup_steps)
            ratios = time_pair(bench, where, plain, plain_name, variant, name, steps)
            band = band or ratios
            write_verdict(bench, where, name, plain_name, ratios, band)
        if band is None:
            print(f"{plain_name} does not repeat its own result, so nothing is compared with it.")
            return
        del variant  # gives its memory back before the next one is made


def names_of_results(solver):
    """The fields, and the records of the probes as "probe NAME"."""
    return [*FIELDS, *(f"probe {name}" for name in solver.probes)]


def result_of(solver, name):
    """A copy of one of the names_of_results."""
    if name.startswith("probe "):
        return solver.probe(name.removeprefix("probe "))
    return solver.field(name)


def results_of(solver):
    """Copies of all fields and probe records."""
    return {name: result_of(solver, name) for name in names_of_results(solver)}


def compare(solver, expected):
    """The largest difference relative to the largest field value, and if all numbers are equal.

    expected(name) gives what the solver should have, by the names of names_of_results.
    """
    scale = max(np.abs(expected(name)).max() for name in FIELDS)
    largest, identical = 0.0, True
    for name in names_of_results(solver):  # one at a time, to save memory
        found, values = result_of(solver, name), expected(name)
        largest = np.maximum(largest, np.abs(found - values).max() / scale)  # keeps a NaN
        identical &= np.array_equal(found, values)
    return float(largest), identical


def passes_t33(bench, where, name, solver, expected, options):
    """T33: whether a solver after the first steps is as close to plain as its options allow."""
    difference, identical = compare(solver, expected)
    limit = t33_limit(options, where["precision"], bench.columns["fused_multiply_adds"])
    passed = identical if limit == "identical" else difference <= limit
    return bench.check("T33", where, name, difference, limit, passed)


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


def fmad(bench):
    """Curves of this build, and the comparison if it is the last of the four processes.

    The builds are compared on the plain kernels, as in session 1 (V-015).
    """
    curves(bench, final=False)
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
    rehearsal_only = ("steady", "changes", "fmad", "triad")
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
