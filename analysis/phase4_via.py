"""The through via from the L1 microstrip to the L6 microstrip (Phase 4): first the board's lines.

The via model (design log, D-032) holds the L1 trace above L2 and its mirror image on L6 below L5,
between infinite plane pairs. Its runs (via3d.via_case, D-033) measure S from 0.25 to 20 GHz with
ports on both lines, which need the gap from the source to the planes. With --lines the script
measures it and checks the lines and the length of the records, on the C++ CPU solver in double
precision:

- T23: the board without the via (via3d.board_lines), cells of 0.04 mm, a source on each line in one
  run, a set of planes on each line at every gap of line_cases.CANDIDATE_GAPS and at 12 mm, 0.25 to
  20 GHz in steps of 0.05 GHz, the planes spaced for that band (via3d.MIN_BETA_SPACING), and the
  run quiet to 1e-5 and at least 2 ns long (B-019).
  - (a) the gap rule of D-025 (line_cases.rule_gap) must find a gap of at most 8 mm: the gap g of
    the via runs;
  - (b) the L6 line's fits against the L1 line's, Zc and gamma at every gap, to 1e-9: the lines are
    mirror images;
  - (c) the L1 line's Zc and corrected eps_eff at 0.25 to 1 GHz, planes at 12 mm, against the fit
    a + b f^2 over 1 to 4 GHz extended down (line_cases.static_fit), to 2e-4.
  The run is then continued to twice its length and fitted again (B-014).
- The length of the via records: both via cases, with and without the return vias, at the
  coarsest grid of the plan (cells of 0.08 mm) and the layout of the production runs with the gap
  g. Each run is continued to twice its length and S fitted again. Small T17 showed a part at low
  frequencies that grows with the length of the record (D-029); this measures it on the via, at
  0.25 GHz and over the band. The change at 0.25 GHz must be at most 1e-3, the limit of the fix
  of B-019. Reciprocity and passivity of these runs are reported, not tested: the tests T24 and
  T25 belong to the grids of the production runs.

It writes results/phase4/via_lines.csv (a row per measure, with its limit), via_lines_runs.csv
(cells, steps, time and speed of each run) and via_lines.md.

The limits were fixed before the runs (plan of Phase 4, section 5); a miss is reported as FAIL,
never passed with a wider limit.

Usage: uv run --no-sync python analysis/phase4_via.py --lines
"""

import sys
import time

import numpy as np
from output import RESULTS, ROOT, write_csv
from phase3_openems import power_source
from phase3_validation import TimedSolver, table_row
from phase4_crosstalk import RUN_HEADER, TEST_HEADER, Rows

from pcbfield import line_cases, stackup, via3d

MM = 1e-3
OUT = RESULTS / "phase4"
BOARD = ROOT / "examples" / "stackups" / "six_layer.yaml"
LINE = "se50_L1"
# 0.25 to 20 GHz in steps of 0.05 GHz (D-029); 0.05e9 is a whole number, so 20 steps are 1 GHz.
BAND = np.arange(5, 401) * 0.05e9
LOW = BAND <= 1e9  # T23c
FIT_BAND = BAND >= 1e9  # the fit a + b f^2 of T23c, 1 to 4 GHz (line_cases.STATIC_FIT_TOP)
CAP = 400000  # steps; a run that is not quiet by then raises (line3d.run_until_quiet)
LINES_FINEST = 0.04 * MM
LINES_QUIET = 1e-5  # ten times below the tightest limit that the run feeds, T23c (B-015)
# The run of the lines lasts at least this, in s. Quiet to 1e-5 it stopped after 10000 steps,
# 0.53 ns at 0.04 mm, while the field from the x absorbing layer was still arriving; after 1.6 ns
# the values at 0.25 GHz changed by less than 3e-5 (B-019).
LINES_MIN_TIME = 2e-9
VIA_FINEST = 0.08 * MM
GAPS = (*line_cases.CANDIDATE_GAPS, line_cases.REFERENCE_GAP)
LIMITS = {  # fixed before the runs (plan of Phase 4, section 5)
    "T23 gap": 8 * MM,
    "T23a": line_cases.T8_LIMIT,
    "T23b": 1e-9,
    "T23c": 2e-4,
    "B-019": 1e-3,  # largest |change of S| at 0.25 GHz when a via record is doubled
}


class Record(Rows):
    """The rows of --lines: tests and runs."""

    def __init__(self):
        super().__init__()
        self.runs = []
        self.start = time.perf_counter()
        self.power = power_source()

    def solver(self, run):
        """A make_solver for via3d that records the run under this name."""

        def make(model):
            timed = TimedSolver(model, np.float64)
            self.runs.append((run, timed))
            return timed

        return make

    def write(self):
        write_csv(OUT / "via_lines.csv", TEST_HEADER, self.tests)
        runs = []
        for run, timed in self.runs:
            speed = timed.points * timed.steps / timed.seconds / 1e6
            cells = "x".join(str(c) for c in timed.cells)
            seconds = f"{timed.seconds:.1f}"
            runs.append([run, "float64", cells, timed.points, timed.steps, seconds, f"{speed:.0f}"])
        power = power_source()
        power = self.power if power == self.power else f"{self.power}, then {power}"
        wall = time.perf_counter() - self.start
        label = f"all runs, with setup and fits (wall time), on {power}"
        runs.append([label, "", "", "", "", f"{wall:.0f}", ""])
        write_csv(OUT / "via_lines_runs.csv", RUN_HEADER, runs)

        lines = ["Written by `analysis/phase4_via.py --lines`.", ""] + self.table()
        lines += ["", "| " + " | ".join(RUN_HEADER) + " |", "|" + "---|" * len(RUN_HEADER)]
        lines += [table_row([str(cell) for cell in row]) for row in runs]
        path = OUT / "via_lines.md"
        path.write_text("\n".join(lines) + "\n")
        print(f"wrote {path.relative_to(ROOT)}")


def largest(values):
    return np.max(np.abs(values))


def residual(fit):
    return np.maximum(fit.residual_v, fit.residual_i)


def at(frequency):
    """The index of a frequency of BAND."""
    return int(np.argmin(abs(BAND - frequency)))


# ---- T23: the board's lines without the via ------------------------------------------------------


def gap_rule(record, case, run):
    """T23a: the gap rule of D-025, each set of candidate planes against the planes at 12 mm."""
    far = run.fits[-1]
    differences = []
    for gap, fit in zip(line_cases.CANDIDATE_GAPS, run.fits[:-1], strict=True):
        difference = np.max(line_cases.plane_position_error(fit, far))
        measure = f"planes from {gap / MM:g} mm against {GAPS[-1] / MM:g} mm, 0.25 to 20 GHz"
        record.check("T23a", case, measure, difference)
        differences.append(difference)
    gap = line_cases.rule_gap(line_cases.CANDIDATE_GAPS, differences, LIMITS["T23a"])
    measure = f"smallest gap of 1 to 8 mm within {LIMITS['T23a']:g} at every frequency, mm"
    limit = LIMITS["T23 gap"] / MM
    if gap is None:
        record.check("T23a", case, measure, "none", limit, False)
    else:
        record.check("T23a", case, measure, gap / MM, limit)
    return gap


def mirror_rows(record, top, bottom):
    """T23b: the L6 line's fits against the L1 line's, at every set of planes."""
    zc = max(largest(b.zc / t.zc - 1) for t, b in zip(top.fits, bottom.fits, strict=True))
    gamma = max(largest(b.gamma / t.gamma - 1) for t, b in zip(top.fits, bottom.fits, strict=True))
    case = "L6 against L1, every set of planes, 0.25 to 20 GHz"
    record.check("T23b", case, "largest |Zc(L6) / Zc(L1) - 1|", zc, LIMITS["T23b"])
    record.check("T23b", case, "largest |gamma(L6) / gamma(L1) - 1|", gamma, LIMITS["T23b"])


def low_band_rows(record, case, fit):
    """T23c: Zc and eps_eff at 0.25 to 1 GHz against a + b f^2 fitted over 1 to 4 GHz."""
    for name, values in (("Zc", fit.zc), ("corrected eps_eff", fit.eps_eff_corrected)):
        extended = line_cases.static_fit(BAND[FIT_BAND], values[FIT_BAND], BAND[LOW])
        difference = largest(values[LOW] / extended - 1)
        measure = f"{name} at 0.25 to 1 GHz against a + b f^2 of 1 to 4 GHz"
        record.check("T23c", case, measure, difference, LIMITS["T23c"])


def line_rows(record, case, run, spacing):
    """Report rows of the planes at 12 mm of one line."""
    far = run.fits[-1]
    beta_spacing = far.gamma.imag * spacing
    record.check("lines", case, "beta spacing at 0.25 GHz (fit_port: >= 0.02)", beta_spacing[0])
    record.check("lines", case, "beta spacing at 20 GHz (fit_port: <= 2.51)", beta_spacing[-1])
    record.check("lines", case, f"valid frequencies, of {len(BAND)}", str(int(np.sum(far.valid))))
    record.check("lines", case, "largest residual, planes at 12 mm", residual(far).max())
    record.check("lines", case, "residual at 0.25 GHz, planes at 12 mm", residual(far)[0])
    record.check(
        "lines", case, "|B/A| in dB, planes at 12 mm", 20 * np.log10(largest(far.reflection))
    )
    record.check("lines", case, "largest |Im Zc / Re Zc|", largest(far.zc.imag / far.zc.real))
    for f in (0.25e9, 1e9, 20e9):
        n = at(f)
        label = f"{f / 1e9:g} GHz"
        record.check("lines", case, f"Zc, FDTD on its grid, {label}, ohm", far.zc[n].real)
        record.check(
            "lines",
            case,
            f"corrected eps_eff, FDTD on its grid, {label}",
            far.eps_eff_corrected[n].real,
        )


def lines_twice_as_long(record, case, run):
    """Continue the run to twice its length and fit the planes at 12 mm again (B-014, D-029)."""
    far = run.fits[-1]
    run.solver.run(run.steps)
    longer = line_cases.fit_line(
        run.solver, run.line_model, run.ports[-1], BAND, min_beta_spacing=via3d.MIN_BETA_SPACING
    )
    change = line_cases.plane_position_error(longer, far)
    measure = "change of Zc, eps_eff with a record twice as long"
    record.check("record", case, f"{measure}, 0.25 GHz", change[0])
    record.check("record", case, f"{measure}, 1 GHz", change[at(1e9)])
    record.check("record", case, f"{measure}, largest over 0.25 to 20 GHz", change.max())


def board_lines(record, board):
    """T23 and the report rows of the lines; returns the gap g for the via runs, or None."""
    top, bottom = via3d.board_lines(
        record.solver(f"board lines, {LINES_FINEST / MM:g} mm"),
        board,
        LINE,
        BAND,
        finest=LINES_FINEST,
        gaps=GAPS,
        cap=CAP,
        quiet=LINES_QUIET,
        min_time=LINES_MIN_TIME,
    )
    spacing = top.ports[0].voltage_z[1] - top.ports[0].voltage_z[0]
    case = f"L1 line of the board without the via, cells of {LINES_FINEST / MM:g} mm"
    record.check("lines", case, "spacing of the planes, mm", spacing / MM)
    record.check("lines", case, "steps of the run", top.steps)
    record.check("lines", case, "time step dt, s", top.line_model.model.dt)
    gap = gap_rule(record, case, top)
    bottom_gap = gap_rule(record, case.replace("L1", "L6"), bottom)
    mirror_rows(record, top, bottom)
    low_band_rows(record, case, top.fits[-1])
    line_rows(record, case, top, spacing)
    lines_twice_as_long(record, case, top)
    if gap != bottom_gap:
        return None
    return gap


# ---- the length of the via records ---------------------------------------------------------------


def via_rows(record, case, two):
    """Report rows of a via run: steps, reciprocity, passivity and the sets of planes."""
    record.check(
        "via", case, "steps of the runs (L1 source, L6 source)", str([r.steps for r in two.runs])
    )
    for name, s in zip(via3d.PORT_SETS, two.groups, strict=True):
        record.check("via", case, f"|S12 - S21|, set {name}", largest(s[:, 0, 1] - s[:, 1, 0]))
        singular = np.max(np.linalg.svd(s, compute_uv=False))
        record.check("via", case, f"largest singular value of S - 1, set {name}", singular - 1)
    record.check("via", case, "largest |S(N) - S(F)|", largest(two.groups[1] - two.groups[0]))
    residuals = max(residual(fit).max() for run in two.runs for fit in run.fits)
    record.check("via", case, "largest residual of the fits", residuals)
    s = two.s
    for f in (0.25e9, 1e9, 20e9):
        n = at(f)
        label = f"{f / 1e9:g} GHz"
        record.check("via", case, f"|S21| at {label}, set F", abs(s[n, 1, 0]))
        record.check("via", case, f"|S11| at {label}, set F", abs(s[n, 0, 0]))


def via_twice_as_long(record, case, two):
    """Continue both runs to twice their length, fit again and compare S (D-029, B-014)."""
    runs = []
    for run in two.runs:
        run.solver.run(run.steps)
        fits = line_cases.two_port_fits(
            run.solver,
            run.line_model,
            run.ports,
            two.faces,
            BAND,
            min_beta_spacing=via3d.MIN_BETA_SPACING,
        )
        runs.append(line_cases.LineRun(run.line_model, run.ports, run.solver, fits, 2 * run.steps))
    longer = line_cases.two_port_s(runs, two.faces)
    for name, s, s_longer in zip(via3d.PORT_SETS, two.groups, longer.groups, strict=True):
        change = np.max(abs(s_longer - s), axis=(1, 2))
        measure = f"largest |change of S| with records twice as long, set {name}"
        record.check("B-019", case, f"{measure}, 0.25 GHz", change[0], LIMITS["B-019"])
        record.check("record", case, f"{measure}, 1 GHz", change[at(1e9)])
        record.check("record", case, f"{measure}, over 0.25 to 20 GHz", change.max())
        worst = BAND[np.argmax(change)] / 1e9
        record.check("record", case, f"frequency of the largest change, set {name}, GHz", worst)


def via_records(record, board, gap):
    """Both via cases at the coarsest grid, the production layout, run twice as long."""
    for return_vias in (True, False):
        label = "with return vias" if return_vias else "without return vias"
        case = f"via {label}, cells of {VIA_FINEST / MM:g} mm, gap {gap / MM:g} mm"
        two = via3d.via_case(
            record.solver(f"via {label}, {VIA_FINEST / MM:g} mm"),
            board,
            LINE,
            BAND,
            finest=VIA_FINEST,
            return_vias=return_vias,
            gap=gap,
            cap=CAP,
        )
        record.check("via", case, "echo_steps", line_cases.echo_steps(two.runs[0].line_model))
        via_rows(record, case, two)
        via_twice_as_long(record, case, two)


def lines():
    record = Record()
    board = stackup.load_stackup(BOARD)
    gap = board_lines(record, board)
    if gap is None:
        print("STOP: no gap of the rule, or different gaps on L1 and L6; no via runs")
    else:
        via_records(record, board, gap)
    record.write()
    print(f"failed: {sum(row[-1] == 'FAIL' for row in record.tests)}")


def main():
    if sys.argv[1:] == ["--lines"]:
        lines()
    else:
        sys.exit(__doc__.split("Usage: ")[1].strip())


if __name__ == "__main__":
    main()
