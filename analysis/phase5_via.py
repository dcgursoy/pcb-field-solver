"""T32: S of the Phase 4 via, computed again on the GPU, against the published S. via.csv

Usage: phase5_via.py DEVICE OUTPUT_DIRECTORY [--vias via80 via20] [--precisions float64 float32]
           [--quick], where DEVICE is cuda or cpu.

The via with return vias goes from the model to S as in phase4_via.py: the same model, ports and
band, two runs with the source on L1 and then on L6, until the probes are quiet. Its S is compared
with the S that the C++ solver gave in double precision (results/phase4):

    via80  cells of 80 um: T32 in both precisions
    via20  cells of 20 um: T32b in double. Single has no limit, it is a report.

In double both runs also have to take as many steps as the published ones. The limits were fixed
before any run on a GPU (design log, D-036). A run that is not quiet after twice the published
number of steps is stopped. Its S is still compared, but it cannot pass a test (D-040).

Each via and precision adds a row to via.csv as soon as it is done, and writes its S per frequency
to a file of its own, which a repeated run replaces. The seconds in via.csv tell how long this took
from the model to S. They are from a single run, so they are no benchmark: speeds come from
scripts/bench_fdtd.py.

With cpu the script checks itself with the C++ solver. This says nothing about the GPU, so the rows
do not count as T32. --quick runs a smaller via on cells of 80 um for 3000 steps, whatever via is
asked for. Its S belongs to another model, so the difference from the published S is written but
not judged.

Exit status 1 means that a test failed or that the script crashed.
"""

import argparse
import csv
import sys
import time
from dataclasses import dataclass
from pathlib import Path

import numpy as np
from output import write_csv
from phase3_validation import read_csv
from phase4_via import (
    BAND,
    BOARD,
    G20,
    G80,
    LINE,
    MM,
    OUT,
    case_name,
    grid_name,
    measured_gap,
    read_columns,
    read_s,
    s_columns,
)

from pcbfield import line3d, line_cases, via3d
from pcbfield.fdtd_compiled import CompiledFdtd
from pcbfield.stackup import load_stackup


@dataclass(frozen=True)
class Via:
    finest: float  # m, the finest cells
    file: str  # in results/phase4, the published S per frequency
    grid: str  # ending of the columns, empty if the file only holds one grid
    runs_file: str  # in results/phase4, with the steps of the published runs


VIAS = {
    "via80": Via(G80, "via_frequencies.csv", "80.0um", "via_runs.csv"),
    "via20": Via(G20, "via_converge_return_frequencies.csv", "", "via_converge_return_runs.csv"),
}
# (test, largest allowed change of an S entry), fixed in D-036.
TESTS = {
    ("via80", "float64"): ("T32", 1e-8),
    ("via80", "float32"): ("T32", 3e-4),
    ("via20", "float64"): ("T32b", 1e-8),
}
CAP = 2  # times the published steps
# A via that is small and whose ports are short, as in the tests of via3d. Its ports do not reach
# below 4 GHz. After QUICK_STEPS most of the pulse has passed all ports, so that S can be fitted.
QUICK_LAYOUT = {"near": 1.1 * MM, "shift": 0.1 * MM, "spacing": 0.5 * MM, "gap": 0.1 * MM}
QUICK_LAYOUT |= {"air_heights": 5, "x_core": 1.5 * MM}
QUICK_FROM = 4e9  # Hz
QUICK_STEPS = 3000

HEADER = ["device", "fused_multiply_adds", "via", "precision", "points"]
HEADER += ["materials", "probe_launches_per_step"]  # which kernels ran (D-048)
HEADER += ["steps_l1", "steps_l6", "published_steps_l1", "published_steps_l6", "quiet"]
HEADER += ["change", "at_ghz", "entry", "limit", "run_seconds", "model_to_s_seconds"]
HEADER += ["test", "result"]


class TimedFdtd(CompiledFdtd):
    """A compiled solver that adds up the time of its runs, with fetching the probe records."""

    seconds = 0.0
    last_steps = 0  # of the last run, for probe_launches

    def run(self, steps):
        start = time.perf_counter()
        super().run(steps)
        self.seconds += time.perf_counter() - start
        self.last_steps = steps


def kernels(solver):
    """The columns that tell which kernels ran: the solver's defaults are those of session 3.

    materials is 0 without the material table. Joined probes take one launch per step, the plain
    kernels one per probe. The C++ solver launches nothing.
    """
    per_step = solver.probe_launches() / solver.last_steps
    return {"materials": solver.materials(), "probe_launches_per_step": f"{per_step:g}"}


def published(via):
    """The S of the C++ solver in double, and the steps of its two runs."""
    columns = read_columns(via.file)
    if not np.allclose(columns["frequency_ghz"], BAND / 1e9, rtol=0, atol=1e-9):
        sys.exit(f"STOP: {via.file} has other frequencies")
    header, rows = read_csv(OUT / via.runs_file)
    name = f"via {case_name(True)}, {grid_name(via.finest)}"
    steps = [int(row[header.index("steps")]) for row in rows if row[0] == name]
    if len(steps) != 2:
        sys.exit(f"STOP: {via.runs_file} does not have two runs of the {name}")
    return read_s(columns, "return", via.grid), steps


def solve(device, precision, finest, frequencies, layout, cap):
    """The two runs of the via (a TwoPortRun), and whether the probes of both became quiet.

    This is via3d.via_case, except that S is also fitted if a run reaches its cap.
    """
    board = load_stackup(BOARD)
    runs, quiet = [], True
    for excite in (0, 1):
        via, ports, faces = via3d.via_case_model(
            board, LINE, frequencies, finest=finest, return_vias=True, excite=excite, **layout
        )
        solver = TimedFdtd(via.model, device, precision)
        min_steps = line_cases.echo_steps(via.top)
        try:
            steps = line3d.run_until_quiet(
                solver, via.top, cap=cap, quiet=via3d.QUIET, min_steps=min_steps
            )
        except line3d.NotQuiet as error:
            print(f"source {excite + 1}: {error}")
            steps, quiet = cap, False
        fits = line_cases.two_port_fits(
            solver, via.top, ports, faces, frequencies, min_beta_spacing=via3d.MIN_BETA_SPACING
        )
        runs.append(line_cases.LineRun(via.top, ports, solver, fits, steps))
    return line_cases.two_port_s(runs, faces), quiet


def largest_change(s, reference):
    """The largest |change| of an entry of S, the index of its frequency, and its name."""
    change = abs(s - reference)
    n, i, j = np.unravel_index(np.argmax(change), change.shape)  # finds a NaN first
    return change[n, i, j], n, f"S{i + 1}{j + 1}"


def judge(name, precision, change, steps, published_steps, quiet):
    """(test, limit, result) of a via; a via without a limit is a report."""
    if (name, precision) not in TESTS:
        return "", "", "report"
    test, limit = TESTS[name, precision]
    passed = quiet and change <= limit
    if precision == "float64":
        passed = passed and steps == published_steps
    return test, limit, "pass" if passed else "FAIL"


def append_row(path, row):
    new = not path.exists()
    with path.open("a", newline="") as file:
        writer = csv.DictWriter(file, HEADER, lineterminator="\n")
        if new:
            writer.writeheader()
        writer.writerow(row)


def run_via(options, name, precision):
    """One via in one precision, from the model to its row. Returns the row."""
    from pcbfield import _cuda

    via = VIAS[name]
    reference, published_steps = published(via)
    band = BAND >= QUICK_FROM if options.quick else np.ones(len(BAND), dtype=bool)
    layout = QUICK_LAYOUT if options.quick else {"gap": measured_gap()}
    finest = G80 if options.quick else via.finest
    cap = QUICK_STEPS if options.quick else CAP * max(published_steps)

    start = time.perf_counter()
    two, quiet = solve(options.device, precision, finest, BAND[band], layout, cap)
    seconds = time.perf_counter() - start

    steps = [run.steps for run in two.runs]
    change, n, entry = largest_change(two.s, reference[band])
    test, limit, result = judge(name, precision, change, steps, published_steps, quiet)
    if options.quick:
        test, limit, result = "", "", "not judged"
    elif options.device == "cpu" and test:
        test = f"{test} (cpu)"
    label = name + "_quick" * options.quick
    row = {
        "device": options.device,
        "fused_multiply_adds": _cuda.fused_multiply_adds if options.device == "cuda" else "",
        "via": label,
        "precision": precision,
        "points": int(np.prod(two.runs[0].line_model.model.shape)),
        **kernels(two.runs[0].solver),
        "steps_l1": steps[0],
        "steps_l6": steps[1],
        "published_steps_l1": published_steps[0],
        "published_steps_l6": published_steps[1],
        "quiet": quiet,
        "change": f"{change:.4g}",
        "at_ghz": f"{BAND[band][n] / 1e9:g}",
        "entry": entry,
        "limit": limit,
        "run_seconds": f"{sum(run.solver.seconds for run in two.runs):.1f}",
        "model_to_s_seconds": f"{seconds:.1f}",
        "test": test,
        "result": result,
    }
    columns = {"frequency_ghz": BAND[band] / 1e9} | s_columns("return", two.s)
    write_csv(
        options.output_directory / f"{label}_{options.device}_{precision}_s.csv",
        list(columns),
        np.column_stack(list(columns.values())).tolist(),
    )
    append_row(options.output_directory / "via.csv", row)
    print(", ".join(f"{key} {value}" for key, value in row.items()), flush=True)
    return row


def main(arguments):
    parser = argparse.ArgumentParser()
    parser.add_argument("device", choices=("cuda", "cpu"))
    parser.add_argument("output_directory", type=lambda text: Path(text).resolve())
    parser.add_argument("--vias", nargs="+", choices=VIAS, default=list(VIAS))
    parser.add_argument(
        "--precisions",
        nargs="+",
        choices=("float64", "float32"),
        default=["float64", "float32"],
    )
    parser.add_argument("--quick", action="store_true")
    options = parser.parse_args(arguments)
    rows = [run_via(options, name, p) for p in options.precisions for name in options.vias]
    return 1 if any(row["result"] == "FAIL" for row in rows) else 0


if __name__ == "__main__":
    sys.exit(main(sys.argv[1:]))
