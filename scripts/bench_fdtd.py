"""Speed and memory of the NumPy, C++ and CUDA solvers (design log, D-036 and D-037).

Usage: uv run --no-sync python scripts/bench_fdtd.py STAGE --device DEVICE --output DIRECTORY
           [--session NAME] [--cases NAME ...] [--precisions float32 float64] [--threads N ...]
           [--quick]

STAGE is one of
    triad    a[i] = b[i] + s * c[i], for the bandwidth that a simple kernel reaches
    steady   T34: does the time grow with the number of steps, and is the plain solver as fast as in
             the first steady stage that wrote to this directory?
    curves   speed and memory of the plain solver on each case
    changes  each change of the CUDA solver against the plain one, in pairs
    fmad     curves on the two cases that compare the builds with and without fused multiply-adds

DEVICE is cuda, cpu (the C++ solver) or numpy. On cpu and numpy every curve gets a process of its
own: OpenMP reads OMP_NUM_THREADS only once, and the peak memory belongs to the whole process.

--quick is a rehearsal on tiny grids. It runs the same code, but its times mean nothing. Only a
rehearsal may run changes, fmad or triad without a GPU.

Every run is a row, written at once. The files are
    throughput.csv   triad, steady, curves and fmad
    pairs.csv        changes: which solver ran when, and how long
    verdicts.csv     the ratios of each pair and what D-036 calls them
    memory.csv       counted and measured bytes of each solver
    correctness.csv  T33 to T35
    machine.json     what it ran on

Exit status 1 means that a test failed or a process died. What was written before that stays.
"""

import argparse
import csv
import json
import os
import subprocess
import sys
from collections.abc import Callable
from dataclasses import dataclass, replace
from datetime import UTC, datetime
from functools import partial
from pathlib import Path
from statistics import median
from time import perf_counter

import numpy as np
from gpu_check import describe_machine, run

from pcbfield import fdtd_cases, via3d
from pcbfield.fdtd_compiled import CompiledFdtd, CompiledProblem
from pcbfield.fdtd_model import FdtdModel
from pcbfield.fdtd_numpy import FIELDS, NumpyFdtd
from pcbfield.stackup import load_stackup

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


def verdict(ratios, noise):
    """Whether a change helped. noise holds the ratios of the plain solver against itself."""
    if median(ratios) >= HELPED and min(ratios) > max(noise):
        return "helped"
    if median(ratios) <= HURT and max(ratios) < min(noise):
        return "hurt"
    return "no measurable effect"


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
    options: dict  # of CudaOptions in cuda/fdtd.h
    cases: tuple
    precisions: tuple = (SINGLE, DOUBLE)


CHANGES = (
    Change({"join_probes": True}, ("via80", "via20", "box-cpml-256")),
    *(
        Change({"block_z": z, "block_y": y}, ("via20", "box-cpml-256"), (SINGLE,))
        for z, y in ((64, 4), (128, 1), (1, 128))
    ),
    *(Change({"slab": n}, ("via20", "box-cpml-256", "box-cpml-192")) for n in (1, 2, 4, 16)),
)

STAGE_CASES = {
    "steady": ("box-cpml-256",),
    "changes": ("via80", "via20", "box-cpml-256", "box-cpml-192"),
    "fmad": ("box-cpml-192", "via20"),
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
STATE = [*GPU_STATE, "load"]
RUN = ["commit", "session", "started", "stage", "machine", "device", "threads"]
RUN += ["fused_multiply_adds", "case", "points", "precision"]
TIMED = [*RUN, "variant", "steps", "round", "order", "seconds"]
# How the solver says it launched its kernels: the launches of each update kernel per step, the
# planes and the block of the first one, and the launches for the probes during the whole run.
TIMED += ["update_launches", "planes", "block", "probe_launches"]
TIMED += [f"{name}_{when}" for when in ("before", "after") for name in STATE]
COLUMNS = {
    "throughput.csv": TIMED,
    "pairs.csv": [*TIMED, "change"],
    "verdicts.csv": [*RUN, "change", "median", "smallest", "largest"]
    + ["noise_smallest", "noise_largest", "verdict"],
    "memory.csv": [*RUN, "variant", "fields", "coefficients", "psi", "sources", "probes"]
    + ["counted", "measured", "measured_of"],
    "correctness.csv": [*RUN, "test", "variant", "value", "limit", "result"],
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
        describe = ["git", "describe", "--always", "--dirty", "--exclude=*", "--abbrev=12"]
        self.columns = {
            "commit": run(describe)[1].strip(),
            "session": options.session + (" (quick)" if options.quick else ""),
            "started": datetime.now(UTC).isoformat(),
            "stage": options.stage,
            "machine": _cuda.device_info()["name"] if on_gpu else cpu_name(),
            "device": self.device,
            "threads": "" if on_gpu else os.environ.get("OMP_NUM_THREADS", os.cpu_count()),
            "fused_multiply_adds": _cuda.fused_multiply_adds if on_gpu else "",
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
        name = case.name + (" (quick)" if self.options.quick else "")
        return model, {"case": name, "points": int(np.prod(model.shape))}

    def write(self, file, **values):
        path = self.options.output / file
        new = not path.exists()
        with path.open("a", newline="") as stream:  # closed, and so flushed, after every row
            writer = csv.DictWriter(stream, COLUMNS[file], lineterminator="\n")
            if new:
                writer.writeheader()
            writer.writerow(self.columns | values)

    def check(self, test, where, variant, value, limit, passed):
        """Record a test. The times of a rehearsal are too short to judge them, so T34 is not."""
        result = "pass" if passed else "FAIL"
        if test.startswith("T34") and self.options.quick:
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
        return gpu_state() if self.device == "cuda" else {"load": os.getloadavg()[0]}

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
            values |= launch_columns(r.solver)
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


def launch_columns(solver):
    launches = solver.launches() if isinstance(solver, CompiledFdtd) else []
    if not launches:  # not on the GPU, or the triad
        return {}
    return {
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


def run_processes(options):
    """The curves of the CPU solvers, each in a process of its own. Whether all succeeded."""
    succeeded = True
    for threads in options.threads:
        for name in options.cases:
            for precision in options.precisions:
                if precision not in CASES[name].precisions:
                    continue
                command = [sys.executable, __file__, options.stage, "--child"]
                command += ["--device", options.device, "--output", str(options.output)]
                command += ["--session", options.session, "--cases", name]
                command += ["--precisions", precision] + ["--quick"] * options.quick
                print(f"threads {threads}: ", end="", flush=True)
                environment = os.environ | {"OMP_NUM_THREADS": str(threads)}
                succeeded &= subprocess.run(command, env=environment).returncode == 0
    return succeeded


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
    with (bench.options.output / "throughput.csv").open(newline="") as file:
        rows = [row for row in csv.DictReader(file) if wanted.items() <= row.items()]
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
            "REHEARSAL: the C++ solver has no launch options. Plain runs in place of each change."
        )
    for case, precisions in bench.cases():
        model, names = bench.build(case)
        noise = Noise(model)
        for precision in precisions:
            here = [
                c.options for c in CHANGES if case.name in c.cases and precision in c.precisions
            ]
            compare_with_plain(bench, model, noise, names | {"precision": precision}, here)
        del model, noise


def compare_with_plain(bench, model, noise, where, list_of_options):
    """First plain against a second plain solver, which gives the noise band. Then each variant."""
    problem = CompiledProblem(model, where["precision"])
    plain = bench.make_solver(model, problem, where, {})
    noise.put_into(plain)
    plain.run(bench.protocol.check_steps)
    expected = results_of(plain)
    plain.run(bench.protocol.warmup_steps)
    steps = bench.steps_for_a_run(plain)

    band = None
    for options in ({}, *list_of_options):
        name = label(options) if options else "plain again"
        if bench.device == "cpu" and options:
            name, options = f"plain instead of {name}", {}
        variant = bench.make_solver(model, problem, where, options)
        noise.put_into(variant)
        variant.run(bench.protocol.check_steps)
        difference, identical = compare(variant, expected)
        # T33. All options so far only move launches, so nothing may differ. A wrong variant is not
        # timed.
        if bench.check("T33", where, name, difference, "identical", identical):
            variant.run(bench.protocol.warmup_steps)
            ratios = time_pair(bench, where, plain, variant, name, steps)
            band = band or ratios
            write_verdict(bench, where, name, ratios, band)
        if band is None:
            print("The plain solver does not repeat its own result, so no change is compared.")
            return
        del variant  # gives its memory back before the next one is made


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


def time_pair(bench, where, plain, variant, name, steps):
    """The ratios t(plain) / t(variant) of all rounds. The order is swapped from round to round."""
    runs = []
    for n in range(1, bench.protocol.rounds + 1):
        pair = [(plain, "plain"), (variant, name)]
        if n % 2 == 0:
            pair.reverse()
        runs += [TimedRun(s, text, steps, n, order) for order, (s, text) in enumerate(pair, 1)]
    seconds = bench.time("pairs.csv", where, runs, change=name)
    of_plain = [s for s, r in zip(seconds, runs, strict=True) if r.solver is plain]
    of_variant = [s for s, r in zip(seconds, runs, strict=True) if r.solver is variant]
    return [p / v for p, v in zip(of_plain, of_variant, strict=True)]


def write_verdict(bench, where, name, ratios, band):
    text = "noise band" if ratios is band else verdict(ratios, band)
    values = {"median": median(ratios), "smallest": min(ratios), "largest": max(ratios)}
    values |= {"noise_smallest": min(band), "noise_largest": max(band), "verdict": text}
    bench.write("verdicts.csv", **where, change=name, **values)
    print(
        f"{where['case']} {where['precision']} {name}: plain takes {median(ratios):.3f} times as "
        f"long, {min(ratios):.3f} to {max(ratios):.3f}: {text}",
        flush=True,
    )


def triad(bench):
    """256 MiB per array. From c = 0 the values go to 2, which shows that the kernel has run."""
    if bench.device != "cuda":
        print("SKIPPED triad: it is a kernel and needs a GPU")
        return
    n = 1024 if bench.options.quick else 64 * 1024 * 1024
    where = {"case": "triad", "points": n, "precision": SINGLE}
    arrays = bench.module.make_triad(np.ones(n, np.float32), np.zeros(n, np.float32), 0.5)
    arrays.run(bench.protocol.warmup_steps)
    steps = bench.steps_for_a_run(arrays)
    runs = [TimedRun(arrays, "", steps, r) for r in range(1, bench.protocol.rounds + 1)]
    seconds = bench.time("throughput.csv", where, runs)
    print(f"triad: median {12 * n * steps / median(seconds) / 1e9:.4g} GB/s")  # reads 8, writes 4 B
    error = float(np.abs(arrays.values() - 2).max())
    bench.check("triad values", where, "", error, 0, error == 0)


STAGES = {"triad": triad, "steady": steady, "curves": curves, "changes": changes, "fmad": curves}


def parse(argv):
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("stage", choices=STAGES)
    parser.add_argument("--device", choices=CURVE_CASES, required=True)
    parser.add_argument("--output", type=Path, required=True, help="directory for the CSV files")
    parser.add_argument("--session", default="trial", help="written into every row")
    parser.add_argument("--cases", nargs="+", choices=CASES, metavar="NAME")
    parser.add_argument("--precisions", nargs="+", choices=(SINGLE, DOUBLE))
    parser.add_argument("--threads", type=int, nargs="+", help="for the curves of the C++ solver")
    parser.add_argument("--quick", action="store_true", help="rehearse on tiny grids")
    parser.add_argument("--child", action="store_true", help=argparse.SUPPRESS)
    options = parser.parse_args(argv)
    if options.device == "numpy" and options.stage != "curves":
        parser.error("the NumPy solver only has curves")
    if options.device == "cpu" and options.stage in ("changes", "fmad", "triad"):
        if not options.quick:
            parser.error(f"{options.stage} without a GPU is only a rehearsal: add --quick")
    if options.stage == "curves":
        allowed, default = CASES, CURVE_CASES[options.device]
    else:
        allowed = default = STAGE_CASES[options.stage]
    options.cases = options.cases or default
    if unknown := [name for name in options.cases if name not in allowed]:
        parser.error(f"{options.stage} has no case {', '.join(unknown)}")
    options.precisions = options.precisions or [SINGLE, DOUBLE]
    if options.threads and (options.stage, options.device) != ("curves", "cpu"):
        parser.error("--threads is only for the curves of the C++ solver")
    if options.device == "numpy":
        options.threads = [1]
    options.threads = options.threads or sorted({1, os.cpu_count()})
    options.output = options.output.resolve()
    return options


def main(argv):
    options = parse(argv)
    options.output.mkdir(parents=True, exist_ok=True)
    machine = options.output / "machine.json"
    if not machine.exists():
        description = describe_machine() | {"cpu": cpu_name(), "processors": os.cpu_count()}
        machine.write_text(json.dumps(description, indent=2) + "\n")
    if options.stage == "curves" and options.device != "cuda" and not options.child:
        return 0 if run_processes(options) else 1
    bench = Bench(options)
    STAGES[options.stage](bench)
    return 1 if bench.failed else 0


if __name__ == "__main__":
    sys.exit(main(sys.argv[1:]))
