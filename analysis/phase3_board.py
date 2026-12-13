"""Results for the lines of the example board: impedance, eps_eff and S against frequency (Phase 3).

The two lines of examples/stackups/six_layer.yaml, each as 25 mm of plain line between two ports,
run once per port on the C++ CPU solver in double precision (line_cases.line_two_port):

- l1: the 50 ohm microstrip on L1, a half model in a box with electric walls 15 heights away, the
  smallest box for the board's microstrips (design log, D-025), cells of 0.02 mm as in the
  validation. The planes start 12 mm from the source (line_cases.REFERENCE_GAP), the reference of
  the gap rule, instead of the rule's 2 mm, which allows the ports to differ by up to 3e-4.
- l3: the 100 ohm pair on L3, the odd mode in a half model, cells of a third of its copper with the
  grid growth of the validation (D-024). Its S in 50 ohm per trace is Sdd in 100 ohm.

From the four port fits of each line (two ports, two runs) it takes the mean gamma, Zc and
corrected eps_eff (line_cases.mean_of_fits). The published values carry the static correction of
D-023: Phase 1's extrapolated value times the run's ratio to Laplace on the same grid and in the
same box. The FDTD values on their grid are written next to them, labelled as such.

S is given twice, both in the reference impedance R (50 ohm, or 100 ohm differential):

- FDTD: S of the two runs (S = B A^-1, referred to Zc), renormalized to R. It is checked against
  line_abcd of the mean gamma and Zc over the same 25 mm (limit 1e-4, plan of Phase 3, section 10).
- published: line_cases.line_s_parameters of the published Z0(f) and eps_eff(f).

For each line it writes results/phase3/board_<line>.csv (a row per measure), board_<line>_
frequencies.csv and board_<line>_runs.csv.

Usage: uv run --no-sync python analysis/phase3_board.py [l1] [l3] [--summary]

Without lines it runs both. With --summary it runs nothing and writes results/phase3/board.md and
figures/phase3_board.png from the files of the lines.
"""

import sys
import time

import numpy as np
from output import BLUE, GRAY, ORANGE, RESULTS, ROOT, plt, save_figure, write_csv
from phase3_validation import TimedSolver, read_csv, table_row

from pcbfield import line_cases, stackup
from pcbfield.formulas import microstrip_hammerstad_jensen
from pcbfield.impedance import line_from_capacitance, mode_capacitances, solve_line, solve_pair
from pcbfield.transmission import abcd_to_s, line_abcd, renormalize

MM = 1e-3
OUT = RESULTS / "phase3"
FREQUENCIES = np.arange(1, 20.001, 0.25) * 1e9  # the band of Phase 3
CAP = 400000  # steps; a run that is not quiet by then raises (line3d.run_until_quiet)
BOARD = ROOT / "examples" / "stackups" / "six_layer.yaml"
LENGTH = 25 * MM  # of the plain line between the reference planes
REFERENCE = 50.0  # ohm; for the odd half model of the pair, 100 ohm differential
G = 0.02 * MM  # the finest cell across the microstrip, as in the validation
MS_MARGIN = 15  # heights, the smallest box for the board's microstrips (D-025)
MS_GAP = line_cases.REFERENCE_GAP
FINE_GROWTH = 1.08  # for the pair on L3, as in the validation (D-024)
S_LIMIT = 1e-4  # S of the runs against line_abcd of the measured gamma and Zc
TEST_HEADER = ["test", "case", "measure", "measured", "limit", "result"]
RUN_HEADER = ["run", "precision", "cells", "points", "steps", "solver_s", "mcell_s"]


class Record:
    """The rows of one line: measures, values per frequency and runs."""

    def __init__(self, name):
        self.name = name
        self.tests, self.runs = [], []
        self.columns = {"frequency_ghz": FREQUENCIES / 1e9}
        self.start = time.perf_counter()

    def solver(self, run):
        def make(model):
            timed = TimedSolver(model, np.float64)
            self.runs.append((run, timed))
            return timed

        return make

    def row(self, case, measure, measured, limit=None):
        """A row with a measure; with a limit it passes if measured <= limit."""
        result = "report" if limit is None else "pass" if measured <= limit else "FAIL"
        shown = [m if isinstance(m, str) else f"{m:.6g}" for m in (measured, limit or "")]
        test = "board" if limit is None else "S check"
        self.tests.append([test, case, measure, *shown, result])
        print(" | ".join(self.tests[-1]), flush=True)

    def write(self):
        write_csv(OUT / f"board_{self.name}.csv", TEST_HEADER, self.tests)
        names = list(self.columns)
        rows = np.column_stack([self.columns[n] for n in names])
        write_csv(
            OUT / f"board_{self.name}_frequencies.csv",
            names,
            [[f"{v:.9g}" for v in row] for row in rows],
        )
        rows = []
        for run, timed in self.runs:
            speed = timed.points * timed.steps / timed.seconds / 1e6
            cells = "x".join(str(c) for c in timed.cells)
            seconds = f"{timed.seconds:.1f}"
            rows.append([run, "float64", cells, timed.points, timed.steps, seconds, f"{speed:.0f}"])
        wall = time.perf_counter() - self.start
        rows.append(
            ["all runs, with setup and fits (wall time)", "", "", "", "", f"{wall:.0f}", ""]
        )
        write_csv(OUT / f"board_{self.name}_runs.csv", RUN_HEADER, rows)


def db(values):
    return 20 * np.log10(abs(values))


def evaluate(record, case, two, same_grid, phase1, factor, quantity):
    """Rows and columns of one line from its two runs.

    same_grid and phase1 are impedance.Line of the measured mode; factor turns its Z into the
    quantity published (1 for Z0, 2 for Zdiff = 2 Z_odd).
    """
    fits = [fit for run in two.runs for fit in run.fits]
    gamma, zc, eps_eff, spread = line_cases.mean_of_fits(fits)
    eps_eff_raw = np.mean([fit.eps_eff_raw for fit in fits], axis=0)
    residual = np.max([np.maximum(fit.residual_v, fit.residual_i) for fit in fits], axis=0)
    z_pub, eps_pub = line_cases.static_correction(zc, eps_eff, same_grid, phase1)

    s_fdtd = renormalize(two.s, zc, REFERENCE)
    s_line = abcd_to_s(line_abcd(gamma, zc, LENGTH), REFERENCE)
    s_pub = line_cases.line_s_parameters(FREQUENCIES, z_pub, eps_pub, LENGTH, REFERENCE)
    reference = factor * REFERENCE

    record.row(case, f"{quantity} of Phase 1, extrapolated, ohm", factor * phase1.z0)
    record.row(case, "eps_eff of Phase 1, extrapolated", phase1.eps_eff)
    record.row(
        case, f"{quantity} of Laplace on the grid of the run (Z_G), ohm", factor * same_grid.z0
    )
    record.row(case, "eps_eff of Laplace on the grid of the run", same_grid.eps_eff)
    for n, label in ((0, "1 GHz"), (-1, "20 GHz")):
        record.row(case, f"{quantity}, FDTD on its grid, {label}, ohm", factor * zc[n].real)
        record.row(case, f"{quantity}, published (corrected), {label}, ohm", factor * z_pub[n].real)
        record.row(case, f"eps_eff, FDTD on its grid, {label}", eps_eff[n].real)
        record.row(case, f"eps_eff, published (corrected), {label}", eps_pub[n].real)
        record.row(case, f"eps_eff with the grid's dispersion (raw), {label}", eps_eff_raw[n].real)
    record.row(case, "largest |Im Zc / Re Zc|", np.max(abs(zc.imag / zc.real)))
    record.row(case, "largest spread of the four port fits", np.max(spread))
    record.row(case, "largest residual of the four port fits", np.max(residual))
    record.row(case, "largest |S11| of the runs, referred to Zc", np.max(abs(two.s[:, 0, 0])))
    record.row(
        case,
        f"max |S - S of line_abcd|, FDTD in {reference:g} ohm",
        np.max(abs(s_fdtd - s_line)),
        S_LIMIT,
    )
    record.row(
        case, f"largest |S11|, published, in {reference:g} ohm, dB", np.max(db(s_pub[:, 0, 0]))
    )
    record.row(case, f"largest |S11|, FDTD, in {reference:g} ohm, dB", np.max(db(s_fdtd[:, 0, 0])))
    record.row(
        case,
        "largest ||S11|^2 + |S21|^2 - 1|, FDTD",
        np.max(abs(abs(s_fdtd[:, 0, 0]) ** 2 + abs(s_fdtd[:, 1, 0]) ** 2 - 1)),
    )
    record.row(
        case,
        "angle of S21 at 20 GHz, published and FDTD, degrees",
        f"{np.angle(s_pub[-1, 1, 0], deg=True):.2f}, {np.angle(s_fdtd[-1, 1, 0], deg=True):.2f}",
    )
    for name, values in (
        ("z_fdtd", factor * zc.real),
        ("z_published", factor * z_pub.real),
        ("eps_eff_fdtd", eps_eff.real),
        ("eps_eff_published", eps_pub.real),
        ("eps_eff_raw", eps_eff_raw.real),
        ("spread", spread),
        ("residual", residual),
        ("s11_db_published", db(s_pub[:, 0, 0])),
        ("s21_db_published", db(s_pub[:, 1, 0])),
        ("s21_deg_published", np.angle(s_pub[:, 1, 0], deg=True)),
        ("s11_db_fdtd", db(s_fdtd[:, 0, 0])),
        ("s21_db_fdtd", db(s_fdtd[:, 1, 0])),
        ("s21_deg_fdtd", np.angle(s_fdtd[:, 1, 0], deg=True)),
        ("s_check", np.max(abs(s_fdtd - s_line), axis=(1, 2))),
    ):
        record.columns[name] = values


def microstrip_line():
    record = Record("l1")
    case = f"L1, 50 ohm microstrip, box at {MS_MARGIN} h"
    board = stackup.load_stackup(BOARD)
    section = stackup.line_section(board, "se50_L1", margin=MS_MARGIN)
    phase1 = solve_line(stackup.line_section(board, "se50_L1"))  # the box 300 h away
    two = line_cases.line_two_port(
        record.solver("L1"), section, FREQUENCIES, length=LENGTH, finest=G, cap=CAP, gap=MS_GAP
    )
    (capacitances,) = mode_capacitances(section, two.runs[0].line_model.full_grid)
    (trace,) = section.signals
    height = trace.y0
    z0, eps_eff = microstrip_hammerstad_jensen(
        (trace.x1 - trace.x0) / height, (trace.y1 - trace.y0) / height, section.layers[0].eps_r
    )
    record.row(case, "Z0 of Hammerstad and Jensen 1980 (thick), static, ohm", z0)
    record.row(case, "eps_eff of Hammerstad and Jensen 1980 (thick), static", eps_eff)
    evaluate(record, case, two, line_from_capacitance(*capacitances), phase1, 1, "Z0")
    return record


def pair_line():
    record = Record("l3")
    case = "L3, 100 ohm pair, odd mode"
    board = stackup.load_stackup(BOARD)
    section = stackup.line_section(board, "diff100_L3")
    copper = section.signals[0].y1 - section.signals[0].y0
    phase1 = solve_pair(section).odd
    two = line_cases.line_two_port(
        record.solver("L3 odd"),
        section,
        FREQUENCIES,
        length=LENGTH,
        finest=copper / 3,
        cap=CAP,
        symmetry="odd",
        growth=FINE_GROWTH,
    )
    _, odd = mode_capacitances(section, two.runs[0].line_model.full_grid)
    evaluate(record, case, two, line_from_capacitance(*odd), phase1, 2, "Zdiff")
    return record


LINES = {"l1": microstrip_line, "l3": pair_line}


# ---- summary ------------------------------------------------------------------------------------


def columns(name):
    header, rows = read_csv(OUT / f"board_{name}_frequencies.csv")
    values = np.array(rows, dtype=float)
    return {h: values[:, n] for n, h in enumerate(header)}


def summary():
    lines = ["Written by `analysis/phase3_board.py`.", ""]
    lines += ["| Test | Case | Measure | Measured | Limit | Result |", "|---|---|---|---|---|---|"]
    runs = ["", "| Run | Precision | Cells | Points | Steps | Solver time (s) | Mcell/s |"]
    runs += ["|---|---|---|---|---|---|---|"]
    for name in LINES:
        _, rows = read_csv(OUT / f"board_{name}.csv")
        lines += [table_row(row) for row in rows]
        _, rows = read_csv(OUT / f"board_{name}_runs.csv")
        runs += [table_row(row) for row in rows]
    path = OUT / "board.md"
    path.write_text("\n".join(lines + runs) + "\n")
    print(f"wrote {path.relative_to(ROOT)}")
    plot()


def plot():
    l1, l3 = columns("l1"), columns("l3")
    f = l1["frequency_ghz"]
    figure, ((a, b), (c, d)) = plt.subplots(2, 2, figsize=(10, 7))

    for axes, data, title, label in (
        (a, l1, "L1 microstrip: Z0", "Z0 in ohm"),
        (b, l3, "L3 pair: differential impedance", "Zdiff in ohm"),
    ):
        axes.plot(f, data["z_published"], color=BLUE, label="published (static correction)")
        axes.plot(f, data["z_fdtd"], color=ORANGE, linestyle="--", label="FDTD on its grid")
        axes.set_title(title)
        axes.set_xlabel("frequency in GHz")
        axes.set_ylabel(label)
        axes.legend(fontsize=8)

    c.plot(f, l1["eps_eff_published"], color=BLUE, label="published (static correction)")
    c.plot(f, l1["eps_eff_fdtd"], color=ORANGE, linestyle="--", label="FDTD on its grid")
    c.plot(f, l1["eps_eff_raw"], color=GRAY, linestyle=":", label="FDTD with the grid's dispersion")
    c.set_title("L1 microstrip: eps_eff")
    c.set_xlabel("frequency in GHz")
    c.set_ylabel("eps_eff")
    c.legend(fontsize=8)

    d.plot(f, l1["s11_db_published"], color=BLUE, label="L1, |S11| in 50 ohm")
    d.plot(f, l3["s11_db_published"], color=ORANGE, label="L3, |Sdd11| in 100 ohm")
    d.set_title(f"{LENGTH / MM:g} mm of line, published values")
    d.set_xlabel("frequency in GHz")
    d.set_ylabel("dB")
    d.legend(fontsize=8)
    save_figure(figure, "phase3_board.png")


def main():
    names = [a for a in sys.argv[1:] if not a.startswith("--")]
    if "--summary" in sys.argv[1:]:
        summary()
        return
    for name in names or LINES:
        if name not in LINES:
            sys.exit(f"unknown line {name}; the lines are {', '.join(LINES)}")
        LINES[name]().write()


if __name__ == "__main__":
    main()
