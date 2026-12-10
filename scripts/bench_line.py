"""Speed of the C++ CPU solver on grids shaped like the transmission line models of Phase 3.

A line model has few cells across and many along the line. This script measures how many million
grid points the solver updates per second (Mcell/s) on such grids, for several numbers of threads
and both precisions. Phase 3 uses the result to plan how long its runs take.

Usage: uv run --no-sync python scripts/bench_line.py [--threads 1 4 8] [--seconds 2] [--repeats 3]
                                                      [--cells NX NY NZ ...] [--csv FILE]

OpenMP reads OMP_NUM_THREADS only once, when the compiled module is loaded. So every number of
threads runs in a process of its own: the script starts itself again with --child.

What is measured: the updates of E and h, with the absorbing layers at both ends of z. The model has
no sources or probes. A Phase 3 run records about a thousand points per step (16 planes of about
50 points), which is little next to the 10^5 to 10^6 points that it updates. The solver splits
only the loop over x between its threads (cuda/fdtd_cpu.cpp), so a grid with few cells across x
gives each thread only a few planes.
"""

import argparse
import csv
import json
import os
import platform
import subprocess
import sys
import time

import numpy as np

# Cells across x, across y and along z. A half model of a stripline or microstrip with 20 um cells
# has a few dozen cells across; 400 cells of 0.1 mm is a line of 40 mm.
CELLS = ((40, 30, 400), (80, 60, 400))
CELL_ACROSS = 20e-6
CELL_ALONG = 0.1e-3
WARMUP_STEPS = 10
HEADER = [
    "threads",
    "precision",
    "cells_x",
    "cells_y",
    "cells_z",
    "points",
    "steps",
    "median_mcell_s",
    "best_mcell_s",
]


def line_model(cells):
    """A box like a half model of a microstrip: symmetry plane at x = 0, dielectric below."""
    from pcbfield.fdtd_model import FdtdModel

    nx, ny, nz = cells
    x = np.arange(nx + 1) * CELL_ACROSS
    y = np.arange(ny + 1) * CELL_ACROSS
    z = np.arange(nz + 1) * CELL_ALONG
    boundaries = (("pmc", "pec"), ("pec", "pmc"), ("cpml", "cpml"))
    model = FdtdModel(x, y, z, boundaries=boundaries)
    model.add_dielectric((-np.inf, np.inf), (-np.inf, y[ny // 3]), (-np.inf, np.inf), 4.2)
    return model


def measure(cells, precision, seconds, repeats):
    """Run the solver `repeats` times for about `seconds` each; return the steps and the Mcell/s."""
    from pcbfield import fdtd_cases
    from pcbfield.fdtd_compiled import CompiledFdtd

    model = line_model(cells)
    solver = CompiledFdtd(model, "cpu", precision)
    fdtd_cases.start_from_noise(solver, model)  # every point busy from the first step on
    start = time.perf_counter()
    solver.run(WARMUP_STEPS)  # also touches all memory once
    per_step = (time.perf_counter() - start) / WARMUP_STEPS
    steps = max(WARMUP_STEPS, round(seconds / per_step))
    rates = []
    for _ in range(repeats):
        start = time.perf_counter()
        solver.run(steps)
        rates.append(np.prod(model.shape) * steps / (time.perf_counter() - start) / 1e6)
    return int(np.prod(model.shape)), steps, rates


def child(arguments):
    """Measure every grid and precision with the threads this process was started with."""
    rows = []
    for cells in arguments.cells:
        for precision in ("float64", "float32"):
            points, steps, rates = measure(cells, precision, arguments.seconds, arguments.repeats)
            threads = int(os.environ["OMP_NUM_THREADS"])
            rows.append([threads, precision, *cells, points, steps, np.median(rates), max(rates)])
    print(json.dumps(rows, default=float))


def main(arguments):
    print(f"{platform.platform()}, {os.cpu_count()} logical processors")
    print(", ".join(HEADER))
    rows = []
    for threads in arguments.threads:
        command = [sys.executable, __file__, "--child", "--seconds", str(arguments.seconds)]
        command += ["--repeats", str(arguments.repeats), "--cells"]
        command += [str(n) for cells in arguments.cells for n in cells]
        environment = os.environ | {"OMP_NUM_THREADS": str(threads)}
        done = subprocess.run(
            command, env=environment, stdout=subprocess.PIPE, text=True, check=True
        )
        for row in json.loads(done.stdout):
            rows.append(row)
            print(*row[:7], f"{row[7]:.1f}", f"{row[8]:.1f}", sep=", ")
    if arguments.csv:
        with open(arguments.csv, "w", newline="") as file:
            writer = csv.writer(file, lineterminator="\n")
            writer.writerow(HEADER)
            writer.writerows(rows)


def parse(argv):
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--threads", type=int, nargs="+", default=[1, 4, 8])
    parser.add_argument("--seconds", type=float, default=2.0, help="length of one timed run")
    parser.add_argument("--repeats", type=int, default=3)
    parser.add_argument("--cells", type=int, nargs="+", help="NX NY NZ, repeated for more grids")
    parser.add_argument("--csv", help="also write the results to this file")
    parser.add_argument("--child", action="store_true", help=argparse.SUPPRESS)
    arguments = parser.parse_args(argv)
    if arguments.cells is None:
        arguments.cells = CELLS
    elif len(arguments.cells) % 3:
        parser.error("--cells takes three numbers per grid")
    else:
        flat = arguments.cells
        arguments.cells = [tuple(flat[n : n + 3]) for n in range(0, len(flat), 3)]
    return arguments


if __name__ == "__main__":
    arguments = parse(sys.argv[1:])
    if arguments.child:
        child(arguments)
    else:
        main(arguments)
