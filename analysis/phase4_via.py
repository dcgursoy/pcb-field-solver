"""The through via from the L1 microstrip to the L6 microstrip (Phase 4): the board's lines, then S.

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
  coarsest grid of D-032 (cells of 0.08 mm) and the layout of the production runs with the gap
  g. Each run is continued to twice its length and S fitted again. Small T17 showed a part at low
  frequencies that grows with the length of the record (D-029); this measures it on the via, at
  0.25 GHz and over the band. The change at 0.25 GHz must be at most 1e-3, the limit of the fix
  of B-019. Reciprocity and passivity of these runs are reported, not tested: the tests T24 and
  T25 belong to the grids of the production runs.

It writes results/phase4/via_lines.csv (a row per measure, with its limit), via_lines_runs.csv
(cells, steps, time and speed of each run) and via_lines.md.

With --via the script makes the production runs of both via cases, with the gap g that --lines
wrote to via_lines.csv (V-012):

- The grid rule, fixed before the runs (design log, V-012): both cases at 56.6 um first. From
  their steps and rates the runs at 40 and 28.3 um are projected (cells x steps x dt ratio / rate).
  Production is at 28.3 um, with grids 56.6, 40 and 28.3 um, if no run there projects above 15 min
  and all of them together not above 90 min; otherwise at 40 um, with grids 80, 56.6 and 40 um with
  return vias and 56.6 and 40 um without. If a run at 40 um projects above 15 min, the script stops.
- On every grid: T24, largest |S12 - S21| <= 1e-3; T25, largest singular value of S <= 1 + 1e-3;
  T26, largest |S(N) - S(F)| <= 2e-3; with return vias T27, S at DC from a + b f + c f^2 over 0.25
  to 2 GHz within 5e-3 of [[0, 1], [1, 0]] (reported without them).
- T28 on the grids of a case: d2 = largest |S(middle) - S(fine)| <= 1e-2 and below d1, the same
  between the coarse and the middle grid (d2 only with two grids).
- The results of the production grid, set F: S, the power into the plane pairs, the excess delay,
  the TDR from L1 for an 80 ps edge (Z0 = Phase 3's published Z0 of L1 at 1 GHz, the fill below
  0.25 GHz against the lowest value held to DC), the L1 line in the model against Phase 3's L1,
  the pi network C/2 - L - C/2 fitted over 0.25 to 5 GHz with return vias and Johnson and Graham's
  estimates of L and C. The runs without return vias are then continued to twice their length and
  S fitted again.

It writes results/phase4/via.csv, via_frequencies.csv (S and the results per frequency),
via_tdr.csv (Z(t)), via_runs.csv and via.md.

T28's grids do not refine all axes in every step: near the via, 80 to 56.6 um refines x and z, and
56.6 to 40 um refines y (B-020). With --refine the script runs the via from the 56.6 um grid with
only y, or only x and z, refined: y as at 40 and at 20 um, x and z as at 20 um, which about halves
the cells at the copper. The rows of T24 to T26 apply to these runs too. It writes
results/phase4/via_refine.csv, via_refine_frequencies.csv (S), via_refine_runs.csv and
via_refine.md.

With --converge the script runs both cases at 20 um and applies T28 again, on 80, 40 and 20 um with
return vias and on 40 and 20 um without. This second set was chosen after the first one missed the
limit, and before its runs; the limits of T28 are the same. From 40 to 20 um every interval next to
the copper gets more cells in x, y and z (D-035, which names the two kinds that 80 to 40 um leaves
alone). S at 80 and 40 um is read from via_frequencies.csv. The layout, the gap, the end of the runs
and the rows are those of --via, without the rule for the grids and the runs of twice the length. It
writes results/phase4/via_converge_return.csv and via_converge_none.csv, each with its
_frequencies.csv, _tdr.csv, _runs.csv and .md, a case at a time.

With --repeat80 the script runs the via with return vias at 80 um once more. --via kept S of that
grid but not the Zc of its line, which the comparison of S with one fixed reference needs (B-020).
It also compares S with the saved S, to show that later code gives the same S. It writes
results/phase4/via_repeat80.csv, via_repeat80_runs.csv and via_repeat80.md.

analysis/phase4_via_uncertainty.py makes the stated uncertainty and the figure from the files of
--via, --refine, --converge and --repeat80, without a run.

The limits were fixed before the runs (design log, D-033 for T23, V-012 for T24 to T28); a miss is
reported as FAIL, never passed with a wider limit.

Usage: uv run --no-sync python analysis/phase4_via.py MODE, with MODE one of
--lines, --via, --refine, --converge, --repeat80
"""

import sys
import time

import numpy as np
from output import RESULTS, ROOT, power_source, write_csv
from phase3_validation import TimedSolver, read_csv, table_row
from phase4_crosstalk import RUN_HEADER, TEST_HEADER, Rows

from pcbfield import line_cases, stackup, time_domain, via3d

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
LIMITS = {  # fixed before the runs (design log, D-033 and V-012)
    "T23 gap": 8 * MM,
    "T23a": line_cases.T8_LIMIT,
    "T23b": 1e-9,
    "T23c": 2e-4,
    "B-019": 1e-3,  # largest |change of S| at 0.25 GHz when a via record is doubled
    "T24": 1e-3,
    "T25": 1e-3,
    "T26": 2e-3,
    "T27": 5e-3,
    "T28": 1e-2,
}
# The grids of the via runs, by their finest cell (D-032), and the grid rule (V-012):
# the via runs at 56.6 um first; from these runs the times at 40 and 28.3 um are projected.
G80, G56, G40, G28 = (g * MM for g in (0.08, 0.0566, 0.04, 0.0283))
GRIDS_28 = (G56, G40, G28)  # rule 1, both cases
GRIDS_40_RETURN = (G80, G56, G40)  # rule 2
GRIDS_40_NONE = (G56, G40)  # rule 2: T28 then has d2 only
RULE_RUN = 15 * 60  # s, the longest projected run of a production grid
RULE_SET = 90 * 60  # s, all via runs of rule 1, measured and projected
# The runs of --refine: {case: {name of the grid: finest cells in x, y and z}}, all from the 56.6 um
# grid (B-020). Without return vias a run is more than twice as long, so it has only the one that
# the uncertainty needs.
G20 = 0.02 * MM
REFINED = {
    True: {
        "y40": (G56, G40, G56),
        "y20": (G56, G20, G56),
        "xz20": (G20, G56, G20),
    },
    False: {"xz20": (G20, G56, G20)},
}
# The grids of --converge, the second set of T28 (D-035). Without return vias 80 um was not run.
GRIDS_20 = {True: (G80, G40, G20), False: (G40, G20)}
DOUBLED = (False,)  # the case whose production runs are continued to twice their length (V-012)
T27_TOP = 2e9  # Hz, the top of the fit a + b f + c f^2 of T27
PI_TOP = 5e9  # Hz, the top of the fit of the pi network
# The equivalent radius of a square conductor of side a is 0.5902 a, so its round diameter is
# 2 x 0.5902 a (design log, V-012).
ROUND = 2 * 0.5902
TDR_BEFORE, TDR_AFTER = 0.1e-9, 0.6e-9  # s, the part of Z(t) that is shown and reported


class Record(Rows):
    """The rows of a part of the script: tests, runs, and for --via values per frequency and time.

    name is that of its files in results/phase4, flag the option that runs it.
    """

    def __init__(self, name, flag):
        super().__init__()
        self.name, self.flag = name, flag
        self.runs = []
        self.columns, self.waveforms = {}, {}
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
        write_csv(OUT / f"{self.name}.csv", TEST_HEADER, self.tests)
        for suffix, columns in (("frequencies", self.columns), ("tdr", self.waveforms)):
            if columns:
                names = list(columns)
                rows = np.column_stack([columns[n] for n in names])
                write_csv(
                    OUT / f"{self.name}_{suffix}.csv",
                    names,
                    [[f"{v:.9g}" for v in row] for row in rows],
                )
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
        write_csv(OUT / f"{self.name}_runs.csv", RUN_HEADER, runs)

        lines = [f"Written by `analysis/phase4_via.py {self.flag}`.", ""] + self.table()
        lines += ["", "| " + " | ".join(RUN_HEADER) + " |", "|" + "---|" * len(RUN_HEADER)]
        lines += [table_row([str(cell) for cell in row]) for row in runs]
        path = OUT / f"{self.name}.md"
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
    record = Record("via_lines", "--lines")
    board = stackup.load_stackup(BOARD)
    gap = board_lines(record, board)
    if gap is None:
        print("STOP: no gap of the rule, or different gaps on L1 and L6; no via runs")
    else:
        via_records(record, board, gap)
    record.write()
    print(f"failed: {sum(row[-1] == 'FAIL' for row in record.tests)}")


# ---- the production runs of the via (--via) -----------------------------------------------------


def measured_gap():
    """The gap g that --lines found on L1 (T23a), in m; SystemExit if it found none."""
    _, rows = read_csv(OUT / "via_lines.csv")
    for test, case, measure, measured, _, result in rows:
        if test == "T23a" and case.startswith("L1") and measure.startswith("smallest gap"):
            if result != "pass":
                sys.exit("STOP: --lines found no gap (T23a); run it first")
            return float(measured) * MM
    sys.exit("STOP: no gap in results/phase4/via_lines.csv; run --lines first")


def case_name(return_vias):
    return "with return vias" if return_vias else "without return vias"


def grid_name(finest):
    """The finest cell in mm, or the three of x, y and z."""
    if np.ndim(finest) == 0:
        return f"{finest / MM:g} mm"
    return ", ".join(f"{axis} {g / MM:g}" for axis, g in zip("xyz", finest, strict=True)) + " mm"


def run_via(record, board, gap, return_vias, finest):
    """Both runs of one via case on one grid (via3d.via_case), with its rows of T24 to T26."""
    label = f"via {case_name(return_vias)}, {grid_name(finest)}"
    two = via3d.via_case(
        record.solver(label),
        board,
        LINE,
        BAND,
        finest=finest,
        return_vias=return_vias,
        gap=gap,
        cap=CAP,
    )
    record.check("via", label, "steps of the runs (L1 source, L6 source)", str(run_steps(two)))
    record.check("via", label, "echo_steps", line_cases.echo_steps(two.runs[0].line_model))
    record.check("via", label, "time step dt, s", two.runs[0].line_model.model.dt)
    for name, s in zip(via3d.PORT_SETS, two.groups, strict=True):
        record.check(
            "T24", label, f"largest |S12 - S21|, set {name}", reciprocity(s), LIMITS["T24"]
        )
        record.check(
            "T25", label, f"largest singular value of S - 1, set {name}", gain(s), LIMITS["T25"]
        )
    difference = largest(two.groups[1] - two.groups[0])
    record.check("T26", label, "largest |S(N) - S(F)|", difference, LIMITS["T26"])
    record.check("via", label, "largest residual of the fits", fit_residual(two))
    return two


def run_steps(two):
    return [run.steps for run in two.runs]


def reciprocity(s):
    return largest(s[:, 0, 1] - s[:, 1, 0])


def gain(s):
    return np.max(np.linalg.svd(s, compute_uv=False)) - 1


def fit_residual(two):
    return max(residual(fit).max() for run in two.runs for fit in run.fits)


def projected_seconds(board, gap, finest, run):
    """Projected solver time of a run on the grid `finest`, from a measured run (grid rule, V-012).

    The run lasts as long in time as the measured one, so its steps scale with 1 / dt (but are at
    least echo_steps), and it runs at the measured rate in cells per second: cells x steps / rate.
    """
    via, _, _ = via3d.via_case_model(
        board, LINE, BAND, finest=finest, return_vias=True, gap=gap, excite=0
    )
    size = via3d.run_size(via)
    steps = max(run.steps * run.line_model.model.dt / size.dt, size.echo_steps)
    timed = run.solver
    rate = np.prod(timed.cells) * timed.steps / timed.seconds
    return size.cells * steps / rate


def production_grids(record, board, gap, first):
    """The grids of the via runs by the grid rule (V-012), from the runs at 56.6 um.

    first[return_vias] is the TwoPortRun of a case at 56.6 um. Returns {return_vias: grids,
    coarse to fine}, or None if a run at 40 um projects above 15 min (rule 3: stop and ask).
    """
    projected = {}
    for finest in (G40, G28):
        for return_vias, two in first.items():
            seconds = [projected_seconds(board, gap, finest, run) for run in two.runs]
            projected[return_vias, finest] = seconds
            label = f"via {case_name(return_vias)}, {finest / MM:g} mm"
            record.check(
                "rule", label, "projected solver time of the longer run, min", max(seconds) / 60
            )
    measured = sum(run.solver.seconds for two in first.values() for run in two.runs)
    whole = measured + sum(sum(seconds) for seconds in projected.values())
    record.check(
        "rule",
        "via, both cases at 56.6, 40 and 28.3 um",
        "solver time of all runs, measured and projected, min",
        whole / 60,
    )
    longest = {finest: max(max(projected[r, finest]) for r in first) for finest in (G40, G28)}
    if longest[G28] <= RULE_RUN and whole <= RULE_SET:
        grids, rule = {True: GRIDS_28, False: GRIDS_28}, "1: production at 28.3 um"
    elif longest[G40] <= RULE_RUN:
        grids, rule = {True: GRIDS_40_RETURN, False: GRIDS_40_NONE}, "2: production at 40 um"
    else:
        grids, rule = None, "3: a run at 40 um projects above 15 min; stop"
    record.check("rule", "via", "rule of the plan's section 6", rule)
    return grids


def dc_rows(record, return_vias, finest, s):
    """T27 (with return vias) or a report: S at DC from a + b f + c f^2 over 0.25 to 2 GHz."""
    label = f"via {case_name(return_vias)}, {finest / MM:g} mm"
    intercept = via3d.dc_intercepts(BAND, s, T27_TOP)
    wire = np.array([[0, 1], [1, 0]])
    measure = "largest |S(0) - [[0, 1], [1, 0]]|, fit a + b f + c f^2 over 0.25 to 2 GHz"
    if return_vias:
        record.check("T27", label, measure, largest(intercept - wire), LIMITS["T27"])
    else:
        record.check("via", label, measure, largest(intercept - wire))


def convergence_rows(record, return_vias, grids, s):
    """T28: d1 between the coarse and the middle grid, d2 between the middle and the fine one.

    s holds S on each of the grids. Returns d2 at each frequency, the largest |change| over the
    entries of S, from which the uncertainty of the published S is made (phase4_via_uncertainty.py).
    Where d2 comes from is reported too: its frequency and entry, and the change of |S21| in dB and
    of its angle there.
    """
    label = f"via {case_name(return_vias)}, grids {', '.join(f'{g / MM:g}' for g in grids)} mm"
    change = abs(s[-1] - s[-2])
    d2 = largest(change)
    record.check("T28", label, "d2 = largest |S(middle) - S(fine)|", d2, LIMITS["T28"])
    if len(grids) == 3:
        d1 = largest(s[1] - s[0])
        record.check("T28", label, "d1 = largest |S(coarse) - S(middle)|", d1)
        record.check("T28", label, "d2 < d1", "yes" if d2 < d1 else "no", "", d2 < d1)
    else:
        record.check("T28", label, "d1", "not run: two grids only (plan, section 6, rule 2)")
    n, i, j = np.unravel_index(np.argmax(change), change.shape)
    record.check("T28", label, "d2: frequency, GHz; entry", f"{BAND[n] / 1e9:g}; S{i + 1}{j + 1}")
    per_frequency = np.max(change, axis=(1, 2))
    for f in (0.25e9, 1e9, 5e9, 10e9):
        record.check("T28", label, f"d2 at {f / 1e9:g} GHz", per_frequency[at(f)])
    middle, fine = s[-2][n, 1, 0], s[-1][n, 1, 0]
    record.check(
        "T28",
        label,
        "there: change of |S21| in dB; of its angle in degrees",
        f"{20 * np.log10(abs(fine) / abs(middle)):.4g}; {np.degrees(np.angle(fine / middle)):.4g}",
    )
    return per_frequency


def published_rows(record, return_vias, finest, two):
    """Report rows of the published S of a case: S, delay, power into the plane pairs."""
    label = f"via {case_name(return_vias)}, {finest / MM:g} mm, set F"
    s = two.s
    power = via3d.plane_pair_power(s)
    delay = via3d.excess_delay(BAND, s[:, 1, 0])
    for f in (0.25e9, 1e9, 5e9, 10e9, 20e9):
        n = at(f)
        ghz = f"{f / 1e9:g} GHz"
        record.check("result", label, f"|S21| in dB, {ghz}", 20 * np.log10(abs(s[n, 1, 0])))
        record.check("result", label, f"|S11| in dB, {ghz}", 20 * np.log10(abs(s[n, 0, 0])))
        record.check("result", label, f"power into the plane pairs / incident, {ghz}", power[n])
        record.check(
            "result", label, f"excess delay -angle(S21) / omega, {ghz}, ps", delay[n] / 1e-12
        )
    record.check("result", label, "largest power into the plane pairs / incident", power.max())
    record.check("result", label, "frequency of that, GHz", BAND[np.argmax(power)] / 1e9)
    run = two.runs[0]
    far = run.fits[1]  # the L6 port of set F, run with the source on L1
    reflection = 20 * np.log10(largest(far.forward / far.backward))
    record.check(
        "result",
        label,
        "largest |A/B| of the L6 port, source on L1, dB "
        "(the wave back from the +z absorbing layer)",
        reflection,
    )
    return power, delay


def line_rows_of_via(record, finest, two, phase3):
    """The L1 line in the via model against Phase 3's L1 on its own grid, at 1 GHz (a report)."""
    fit = two.runs[0].fits[0]
    n = at(1e9)
    label = f"L1 line in the via model, {finest / MM:g} mm, set F"
    record.check("line", label, "Zc at 1 GHz, ohm", fit.zc[n].real)
    record.check("line", label, "corrected eps_eff at 1 GHz", fit.eps_eff_corrected[n].real)
    zc, eps = phase3
    record.check(
        "line", label, "Zc / Zc of Phase 3 (15 h box, 0.02 mm) - 1", fit.zc[n].real / zc - 1
    )
    record.check(
        "line", label, "eps_eff / eps_eff of Phase 3 - 1", fit.eps_eff_corrected[n].real / eps - 1
    )


def phase3_l1():
    """Phase 3's L1 on its own grid at 1 GHz: (Zc, corrected eps_eff), from its results."""
    header, rows = read_csv(RESULTS / "phase3" / "board_l1_frequencies.csv")
    values = dict(zip(header, next(row for row in rows if float(row[0]) == 1.0), strict=True))
    return float(values["z_fdtd"]), float(values["eps_eff_fdtd"])


def z0_published():
    """Phase 3's published Z0 of L1 at 1 GHz (V-010), the Z0 of the TDR."""
    header, rows = read_csv(RESULTS / "phase3" / "board_l1_frequencies.csv")
    values = dict(zip(header, next(row for row in rows if float(row[0]) == 1.0), strict=True))
    return float(values["z_published"])


def lc_rows(record, finest, two, board):
    """Report rows: the pi network fitted to the via with return vias, and Johnson and Graham."""
    label = f"via with return vias, {finest / MM:g} mm, set F, 0.25 to 5 GHz"
    low = BAND <= PI_TOP
    zc = two.runs[0].fits[0].zc[low]
    network = via3d.pi_network(BAND[low], two.s[low], zc)
    record.check("LC", label, "pi network C/2 - L - C/2: C, pF", network.capacitance / 1e-12)
    record.check("LC", label, "pi network: L, nH", network.inductance / 1e-9)
    record.check("LC", label, "pi network: largest |S - S of the network|", network.residual)
    # Johnson and Graham (1993), with round sizes of the same equivalent radius as the squares.
    inch = 25.4 * MM
    height = board.total_thickness  # m, the length of the barrel
    eps_r = 4.2  # all dielectrics of the example board
    barrel, pad, antipad = (ROUND * side for side in (via3d.BARREL, via3d.PAD, via3d.ANTIPAD))
    h, d = height / inch, barrel / inch
    inductance = 5.08 * h * (np.log(4 * h / d) + 1)  # nH
    capacitance = 1.41 * eps_r * h * pad / (antipad - pad)  # pF
    case = "Johnson and Graham, round barrel, pad and antipad of the squares' equivalent radius"
    record.check(
        "LC",
        case,
        "round diameters of barrel, pad, antipad, mm",
        f"{barrel / MM:.3f}, {pad / MM:.3f}, {antipad / MM:.3f}",
    )
    record.check("LC", case, "L = 5.08 h (ln(4 h / d) + 1), nH", inductance)
    record.check("LC", case, "C = 1.41 eps_r T D1 / (D2 - D1), pF", capacitance)


def tdr(s, z0):
    """Z(t) from S11 for an 80 ps step, filled below 0.25 GHz from DC, and with the lowest value
    held down to DC instead (the fill's effect, D-029). Returns (t, z, z_held)."""
    wire = np.array([[0, 1], [1, 0]], dtype=complex)
    rows = []
    for s_dc in (wire, s[0]):
        frequencies, filled = time_domain.fill_low_band(BAND, s, s_dc)
        t, response = time_domain.step_response(frequencies, filled)
        rows.append(time_domain.tdr_impedance(response[:, 0, 0].real, z0))
    return t, rows[0], rows[1]


def tdr_rows(record, return_vias, finest, t, z, z_held):
    label = f"via {case_name(return_vias)}, {finest / MM:g} mm, set F, 80 ps edge"
    after = (t >= 0) & (t < TDR_AFTER)
    for name, pick in (("highest", np.argmax), ("lowest", np.argmin)):
        k = pick(z[after])
        record.check(
            "TDR",
            label,
            f"{name} Z(t) from the edge's middle to {TDR_AFTER / 1e-9:g} ns, ohm; its time, ps",
            f"{z[after][k]:.6g}; {t[after][k] / 1e-12:.4g}",
        )
    record.check(
        "TDR", label, f"Z at {TDR_AFTER / 1e-9:g} ns, ohm", z[np.argmin(abs(t - TDR_AFTER))]
    )
    record.check(
        "TDR", label, "largest |Z(t) - Z(t) with the lowest S held to DC|, ohm", largest(z - z_held)
    )


def doubled_rows(record, return_vias, finest, two):
    """The production runs of a case continued to twice their length, S fitted again (V-012)."""
    label = f"via {case_name(return_vias)}, {finest / MM:g} mm"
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
        record.check("record", label, f"{measure}, 0.25 GHz", change[0])
        record.check("record", label, f"{measure}, 1 GHz", change[at(1e9)])
        record.check("record", label, f"{measure}, over 0.25 to 20 GHz", change.max())


def s_columns(name, s, grid=""):
    """S of a run as columns of a results file: name_s11_re, name_s11_im and so on, + _grid."""
    suffix = f"_{grid}" if grid else ""
    columns = {}
    for i, j in ((0, 0), (1, 0), (0, 1), (1, 1)):
        columns[f"{name}_s{i + 1}{j + 1}_re{suffix}"] = s[:, i, j].real
        columns[f"{name}_s{i + 1}{j + 1}_im{suffix}"] = s[:, i, j].imag
    return columns


def read_columns(name):
    """The columns of a results file of this script, by their names."""
    header, rows = read_csv(OUT / name)
    return dict(zip(header, np.array(rows, dtype=float).T, strict=True))


def read_s(columns, name, grid=""):
    """S of a run from the columns that s_columns wrote; grid "" is the published one."""
    suffix = f"_{grid}" if grid else ""
    s = np.empty((len(BAND), 2, 2), dtype=complex)
    for i in (0, 1):
        for j in (0, 1):
            entry = f"{name}_s{i + 1}{j + 1}"
            s[:, i, j] = columns[f"{entry}_re{suffix}"] + 1j * columns[f"{entry}_im{suffix}"]
    return s


def short_name(return_vias):
    return "return" if return_vias else "none"


def refine():
    """The via from the 56.6 um grid with y alone, or x and z alone, refined (B-020)."""
    record = Record("via_refine", "--refine")
    board = stackup.load_stackup(BOARD)
    gap = measured_gap()
    record.columns = {"frequency_ghz": BAND / 1e9}
    for return_vias, grids in REFINED.items():
        for grid, finest in grids.items():
            two = run_via(record, board, gap, return_vias, finest)
            record.columns |= s_columns(short_name(return_vias), two.s, grid)
            record.write()  # after every case: the next one may take 40 min
    print(f"failed: {sum(row[-1] == 'FAIL' for row in record.tests)}")


def publish(record, return_vias, finest, two, d2, z0):
    """The results of a case on its published grid: rows, S per frequency with d2 of T28, Z(t)."""
    power, delay = published_rows(record, return_vias, finest, two)
    name = short_name(return_vias)
    record.columns |= s_columns(name, two.s)
    record.columns[f"{name}_s11_db"] = 20 * np.log10(abs(two.s[:, 0, 0]))
    record.columns[f"{name}_s21_db"] = 20 * np.log10(abs(two.s[:, 1, 0]))
    record.columns[f"{name}_power_pp"] = power
    record.columns[f"{name}_delay_ps"] = delay / 1e-12
    record.columns[f"{name}_d2"] = d2  # the change of S of T28
    t, z, z_held = tdr(two.s, z0)
    tdr_rows(record, return_vias, finest, t, z, z_held)
    record.waveforms["time_ns"] = t / 1e-9
    record.waveforms[f"{name}_z"] = z
    record.waveforms[f"{name}_z_held"] = z_held


def converge():
    """Both cases at 20 um and T28 on GRIDS_20 (D-035), each case with its own files."""
    board = stackup.load_stackup(BOARD)
    gap = measured_gap()
    saved = read_columns("via_frequencies.csv")
    if not np.allclose(saved["frequency_ghz"], BAND / 1e9, rtol=0, atol=1e-9):
        sys.exit("STOP: via_frequencies.csv has other frequencies")
    failed = 0
    for return_vias, grids in GRIDS_20.items():
        name, finest = short_name(return_vias), grids[-1]
        record = Record(f"via_converge_{name}", "--converge")
        two = run_via(record, board, gap, return_vias, finest)
        record.columns = {"frequency_ghz": BAND / 1e9} | s_columns(name, two.s)
        record.write()  # the runs take long: keep S before anything else is computed from it
        dc_rows(record, return_vias, finest, two.s)
        # --via published 40 um, so its columns there carry no name of the grid.
        s = [read_s(saved, name, "80.0um")] if len(grids) == 3 else []
        s += [read_s(saved, name), two.s]
        d2 = convergence_rows(record, return_vias, grids, s)
        if len(grids) == 3:
            ratio = d2.max() / largest(s[1] - s[0])
            label = f"via {case_name(return_vias)}, grids 0.08, 0.04, 0.02 mm"
            record.check("T28", label, "d2 / d1", ratio)
        publish(record, return_vias, finest, two, d2, z0_published())
        if return_vias:
            line_rows_of_via(record, finest, two, phase3_l1())
            lc_rows(record, finest, two, board)
        record.write()
        failed += sum(row[-1] == "FAIL" for row in record.tests)
    print(f"failed: {failed}")


def repeat80():
    """The via with return vias at 80 um again, for the Zc of its line; S against the saved S."""
    board = stackup.load_stackup(BOARD)
    record = Record("via_repeat80", "--repeat80")
    two = run_via(record, board, measured_gap(), True, G80)
    line_rows_of_via(record, G80, two, phase3_l1())
    saved = read_s(read_columns("via_frequencies.csv"), short_name(True), "80.0um")
    label = f"via {case_name(True)}, {grid_name(G80)}"
    # The file holds 9 digits, so a run that repeats exactly differs by less than 1e-9.
    record.check("repeat", label, "largest |S - saved S| of --via", largest(two.s - saved))
    record.write()


def via():
    record = Record("via", "--via")
    board = stackup.load_stackup(BOARD)
    gap = measured_gap()
    record.check("via", "gap g from --lines (T23a)", "mm", gap / MM)
    runs = {}
    for return_vias in (True, False):
        runs[return_vias, G56] = run_via(record, board, gap, return_vias, G56)
    grids = production_grids(record, board, gap, {r: runs[r, G56] for r in (True, False)})
    if grids is None:
        record.write()
        sys.exit("STOP: a run at 40 um projects above 15 min (V-012); the lead must decide")
    for return_vias, case_grids in grids.items():
        for finest in case_grids:
            if (return_vias, finest) not in runs:
                runs[return_vias, finest] = run_via(record, board, gap, return_vias, finest)
    for return_vias, case_grids in grids.items():
        for finest in case_grids:
            dc_rows(record, return_vias, finest, runs[return_vias, finest].s)
    d2 = {
        r: convergence_rows(record, r, grids[r], [runs[r, finest].s for finest in grids[r]])
        for r in grids
    }

    z0 = z0_published()
    record.columns = {"frequency_ghz": BAND / 1e9}
    for return_vias, case_grids in grids.items():
        finest = case_grids[-1]
        publish(record, return_vias, finest, runs[return_vias, finest], d2[return_vias], z0)
        for coarser in case_grids[:-1]:
            s = runs[return_vias, coarser].s
            record.columns |= s_columns(short_name(return_vias), s, f"{coarser / MM * 1000:.1f}um")
    finest = grids[True][-1]
    line_rows_of_via(record, finest, runs[True, finest], phase3_l1())
    lc_rows(record, finest, runs[True, finest], board)
    for return_vias in DOUBLED:
        finest = grids[return_vias][-1]
        doubled_rows(record, return_vias, finest, runs[return_vias, finest])
    record.write()
    print(f"failed: {sum(row[-1] == 'FAIL' for row in record.tests)}")


def main():
    if sys.argv[1:] == ["--lines"]:
        lines()
    elif sys.argv[1:] == ["--via"]:
        via()
    elif sys.argv[1:] == ["--refine"]:
        refine()
    elif sys.argv[1:] == ["--converge"]:
        converge()
    elif sys.argv[1:] == ["--repeat80"]:
        repeat80()
    else:
        sys.exit(__doc__.split("Usage: ")[1].strip())


if __name__ == "__main__":
    main()
