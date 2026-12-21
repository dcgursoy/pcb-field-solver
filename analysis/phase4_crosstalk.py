"""Crosstalk between two of the board's 50 ohm traces (Phase 4): the modes, then the crosstalk.

The crosstalk of a pair is composed from its even and its odd mode (design log, D-030), so the modes
come first. With --modes the script measures them for single 50 ohm traces of the example board made
into pairs at the edge-to-edge spacings s = w, 2 w and 3 w (D-031):

- L1, the microstrip pair (w = 0.144 mm), on the C++ CPU solver in double precision. One run per
  mode and spacing, each mode in its half model (line_cases.pair_mode), in a box with electric walls
  15 heights from the outer edges of the traces (D-025), cells of 0.02 mm across the line, 1 to 20
  GHz in steps of 0.05 GHz. Every run has a set of planes at each gap of line_cases.CANDIDATE_GAPS
  and at 12 mm (REFERENCE_GAP), spaced by the rule of D-031 (line_cases.smallest_plane_spacing).
  - T18: the fit a + b f^2 over 1 to 4 GHz at f = 0, planes at 12 mm, against Laplace on the grid
    of the run (line_cases.static_limit).
  - T19: the gap rule of D-025 (line_cases.rule_gap) must find a gap of at most 8 mm in every run.
  - T20: s = w, both modes, with cells of 0.04 mm against 0.02 mm, statically corrected (D-023).
- L3, the stripline pair (w = 0.302 mm, analysis/example_board.py): Phase 1's values, no run
  (D-031).

The published values of L1 come from the planes at 12 mm, with the static correction of D-023 and
Phase 1's values in the box 300 h away (impedance.solve_pair). Below 1 GHz they are the fit
a + b f^2 over 1 to 4 GHz (line_cases.static_fit). The values are published from 0.05 to 20 GHz in
steps of 0.05 GHz, the frequencies of the time responses (D-029).

It writes results/phase4/crosstalk_modes.csv (a row per measure, with its limit),
crosstalk_modes_frequencies.csv (the published Z0 of one trace and eps_eff of every line, spacing
and mode), crosstalk_modes_runs.csv (cells, steps, time and speed of each run) and
crosstalk_modes.md.

With --crosstalk it runs nothing: it reads the published modes from crosstalk_modes_frequencies.csv
and composes the four-port of every pair from them (coupled_lines, D-030), with an ideal resistor at
each port: 50 ohm, and sqrt(Ze Zo) at 1 GHz for comparison. Lengths from 1 to 100 mm follow from the
formula. NEXT = S31 and FEXT = S41 in the frequency domain, and the victim's near and far end for a
step with an edge of 80 ps (coupled_lines.crosstalk_steps, D-029).
  - T21a: on the L3 pairs, 50 mm in 50 ohm, NEXT on its plateau against (rho_e - rho_o) / 2.
  - T21b: on the L1 pair at s = w in sqrt(Ze Zo), peak FEXT at 10 mm over that at 5 mm is 2 +- 0.1,
    and both are negative.
  - Report rows: the weak-coupling Kb and Kf from Phase 1's modes, the first-order FEXT of the L1
    pairs, their FEXT with Phase 1's static modes instead of the published ones, and the FEXT of
    the L3 pairs in 50 ohm.
It writes results/phase4/crosstalk.csv (T21 and the report rows), crosstalk_lengths.csv (peak NEXT
and FEXT at every mm of length, in both resistors), crosstalk_frequencies.csv (|S31| and |S41| in dB
at 10, 50 and 100 mm), crosstalk_waveforms.csv (NEXT(t) and FEXT(t) at the same lengths, to 1.6 ns),
crosstalk.md and figures/phase4_crosstalk.png.

The limits were fixed before the runs (design log, V-011); a miss is reported as FAIL,
never passed with a wider limit.

Usage: uv run --no-sync python analysis/phase4_crosstalk.py --modes | --crosstalk
"""

import sys
import time

import numpy as np
from example_board import BOARD, SE50_L3, board_stackup, se50_l3_width
from output import (
    AQUA,
    BLUE,
    GRAY,
    ORANGE,
    RESULTS,
    ROOT,
    plt,
    power_source,
    save_figure,
    write_csv,
)
from phase3_validation import TimedSolver, read_csv, table_row

from pcbfield import line_cases, stackup
from pcbfield.coupled_lines import (
    Mode,
    coupled_line_s,
    crosstalk_steps,
    next_plateau,
    weak_coupling,
)
from pcbfield.fdtd_model import C0
from pcbfield.impedance import line_from_capacitance, mode_capacitances, solve_pair
from pcbfield.time_domain import EDGE_SIGMA

MM = 1e-3
OUT = RESULTS / "phase4"
# The frequencies of the time responses (D-029) without DC: 0.05 to 20 GHz in steps of 0.05 GHz.
# 0.05e9 is a whole number, so 20 steps are exactly 1 GHz.
BAND = np.arange(1, 401) * 0.05e9
MEASURED = BAND[BAND >= 1e9]  # the band of the runs, 1 to 20 GHz
CAP = 400000  # steps; a run that is not quiet by then raises (line3d.run_until_quiet)
L1 = "se50_L1"
G = 0.02 * MM  # the finest cell across the microstrip, as in Phase 3
COARSE = 2 * G  # T20
MARGIN = 15  # heights, the smallest box for the board's microstrips (D-025)
SPACINGS = (1, 2, 3)  # edge to edge, in widths of the trace
MODE_ROWS = {"even": 0, "odd": 1}  # the rows of impedance.mode_capacitances
MODES = tuple(MODE_ROWS)
GAPS = (*line_cases.CANDIDATE_GAPS, line_cases.REFERENCE_GAP)
LIMITS = {  # fixed before the runs (design log, V-011)
    "T18": 2e-4,
    "T19 gap": 8 * MM,
    "T19": line_cases.T8_LIMIT,
    "T20": 5e-4,
}
TEST_HEADER = ["test", "case", "measure", "measured", "limit", "result"]
RUN_HEADER = ["run", "precision", "cells", "points", "steps", "solver_s", "mcell_s"]


class Rows:
    """Rows of tests and reports, each with its limit."""

    def __init__(self):
        self.tests = []

    def check(self, test, case, measure, measured, limit=None, passed=None):
        """A row with a measure. With a limit it passes if measured <= limit, or if `passed`."""
        if limit is None:
            result = "report"
        else:
            result = "pass" if (measured <= limit if passed is None else passed) else "FAIL"
        shown = [
            "" if m is None else m if isinstance(m, str) else f"{m:.6g}" for m in (measured, limit)
        ]
        self.tests.append([test, case, measure, *shown, result])
        print(" | ".join(self.tests[-1]), flush=True)

    def table(self):
        """The rows as a Markdown table."""
        lines = ["| " + " | ".join(TEST_HEADER) + " |", "|" + "---|" * len(TEST_HEADER)]
        return lines + [table_row(row) for row in self.tests]


class Record(Rows):
    """The rows of --modes: tests, published values per frequency and runs."""

    def __init__(self):
        super().__init__()
        self.runs = []
        self.columns = {
            "frequency_ghz": BAND / 1e9,
            "from_run": (BAND >= MEASURED[0]).astype(float),  # 0: the fit a + b f^2
        }
        self.start = time.perf_counter()
        self.power = power_source()

    def solver(self, run):
        """A make_solver for line_cases that records the run under this name."""

        def make(model):
            timed = TimedSolver(model, np.float64)
            self.runs.append((run, timed))
            return timed

        return make

    def write(self):
        write_csv(OUT / "crosstalk_modes.csv", TEST_HEADER, self.tests)
        names = list(self.columns)
        rows = np.column_stack([self.columns[n] for n in names])
        write_csv(
            OUT / "crosstalk_modes_frequencies.csv",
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
        write_csv(OUT / "crosstalk_modes_runs.csv", RUN_HEADER, runs)

        lines = ["Written by `analysis/phase4_crosstalk.py --modes`.", ""] + self.table()
        lines += ["", "| " + " | ".join(RUN_HEADER) + " |", "|" + "---|" * len(RUN_HEADER)]
        lines += [table_row([str(cell) for cell in row]) for row in runs]
        path = OUT / "crosstalk_modes.md"
        path.write_text("\n".join(lines) + "\n")
        print(f"wrote {path.relative_to(ROOT)}")


def largest(values):
    return np.max(np.abs(values))


def residual(fit):
    return np.maximum(fit.residual_v, fit.residual_i)


def same_grid_mode(section, run, mode):
    """Z0 and eps_eff of the mode from Laplace on the grid of its run (the full, mirrored grid)."""
    capacitances = mode_capacitances(section, run.line_model.full_grid)
    return line_from_capacitance(*capacitances[MODE_ROWS[mode]])


def microstrip_pair(board, k):
    """The L1 trace as a pair at s = k w in the box of the runs."""
    width = board.line(L1).width
    return stackup.line_section(board, L1, spacing=k * width, margin=MARGIN)


def mode_run(record, section, mode, finest, name):
    """One mode of the pair, with a set of planes at every gap of GAPS."""
    spacing = line_cases.smallest_plane_spacing(section, MEASURED, finest=finest)
    run = line_cases.pair_mode(
        record.solver(name),
        section,
        MEASURED,
        finest=finest,
        cap=CAP,
        mode=mode,
        gaps=GAPS,
        spacing=spacing,
    )
    return run, spacing


def gap_rule(record, case, run):
    """T19: the gap rule of D-025, each set of candidate planes against the planes at 12 mm."""
    far = run.fits[-1]
    differences = []
    for gap, fit in zip(line_cases.CANDIDATE_GAPS, run.fits[:-1], strict=True):
        difference = np.max(line_cases.plane_position_error(fit, far))
        measure = f"planes from {gap / MM:g} mm against {GAPS[-1] / MM:g} mm, 1 to 20 GHz"
        record.check("T19", case, measure, difference)
        differences.append(difference)
    gap = line_cases.rule_gap(line_cases.CANDIDATE_GAPS, differences)
    measure = f"smallest gap of 1 to 8 mm within {LIMITS['T19']:g} at every frequency, mm"
    limit = LIMITS["T19 gap"] / MM
    if gap is None:
        record.check("T19", case, measure, "none", limit, False)
        return None
    record.check("T19", case, measure, gap / MM, limit)
    return run.fits[GAPS.index(gap)]


def static_rows(record, case, fit, line, test, planes):
    """T18: a + b f^2 at f = 0 against Laplace on the same grid; with a limit only if `test`."""
    limit = LIMITS["T18"] if test else None
    zc = line_cases.static_limit(MEASURED, fit.zc)
    eps_eff = line_cases.static_limit(MEASURED, fit.eps_eff_corrected)
    record.check("T18", case, f"Zc at f = 0 against Z_G, {planes}", abs(zc / line.z0 - 1), limit)
    record.check(
        "T18",
        case,
        f"eps_eff at f = 0 against eps_eff_G, {planes}",
        abs(eps_eff / line.eps_eff - 1),
        limit,
    )


def published(fit, same_grid, phase1):
    """Z0 and eps_eff of the mode from 0.05 to 20 GHz: D-023, and the fit a + b f^2 below 1 GHz."""
    z0, eps_eff = line_cases.static_correction(fit.zc, fit.eps_eff_corrected, same_grid, phase1)
    below = BAND[BAND < MEASURED[0]]
    return (
        np.concatenate([line_cases.static_fit(MEASURED, z0, below), z0]).real,
        np.concatenate([line_cases.static_fit(MEASURED, eps_eff, below), eps_eff]).real,
    )


def twice_as_long(record, case, run):
    """Continue a run to twice its length and fit again: the change must be tiny (B-014)."""
    far = run.fits[-1]
    run.solver.run(run.steps)
    longer = line_cases.fit_pair(run.solver, run.line_model, run.ports[-1:], MEASURED)
    change = np.max(line_cases.plane_position_error(longer, far))
    record.check("B-014", case, "change of Zc, eps_eff with a record twice as long", change)


def microstrip_pairs(record):
    """L1: T18, T19 and the published values at each spacing, then T20 at s = w."""
    board = stackup.load_stackup(BOARD)
    width = board.line(L1).width
    fine_runs = {}
    for k in SPACINGS:
        section = microstrip_pair(board, k)
        # Phase 1's values: the box 300 h away, the default of line_section.
        phase1 = solve_pair(stackup.line_section(board, L1, spacing=k * width))
        pair_case = f"L1 pair, s = {k} w"
        record.check("modes", pair_case, "spacing s, mm", k * width / MM)
        values = {}
        for mode in MODES:
            case = f"{pair_case}, {mode} mode"
            run, spacing = mode_run(record, section, mode, G, f"L1 s = {k} w {mode}")
            fine_runs[k, mode] = (run, section)
            line = same_grid_mode(section, run, mode)
            phase1_mode = getattr(phase1, mode)
            far = run.fits[-1]
            record.check("modes", case, "spacing of the planes, mm", spacing / MM)
            record.check("modes", case, "steps of the run", run.steps)
            beta_spacing = far.gamma.imag * spacing
            record.check("modes", case, "beta spacing at 1 GHz (fit_port: >= 0.1)", beta_spacing[0])
            record.check(
                "modes", case, "beta spacing at 20 GHz (fit_port: <= 2.51)", beta_spacing[-1]
            )
            at_gap = gap_rule(record, case, run)
            static_rows(record, case, far, line, True, "planes at 12 mm")
            if at_gap is not None:
                static_rows(record, case, at_gap, line, False, "planes at the gap (report)")
            valid = int(np.sum(far.valid))
            record.check("modes", case, f"valid frequencies, of {len(MEASURED)}", str(valid))
            record.check("modes", case, "largest residual, planes at 12 mm", residual(far).max())
            reflection = 20 * np.log10(largest(far.reflection))
            record.check("modes", case, "|B/A| in dB, planes at 12 mm", reflection)
            record.check(
                "modes", case, "largest |Im Zc / Re Zc|", largest(far.zc.imag / far.zc.real)
            )
            record.check("modes", case, "Z0 of Phase 1, extrapolated, ohm", phase1_mode.z0)
            record.check("modes", case, "eps_eff of Phase 1, extrapolated", phase1_mode.eps_eff)
            record.check("modes", case, "Z0 of Laplace on the grid of the run (Z_G), ohm", line.z0)
            record.check("modes", case, "eps_eff of Laplace on the grid of the run", line.eps_eff)
            z0, eps_eff = published(far, line, phase1_mode)
            values[mode] = z0, eps_eff
            for n, label in ((0, "1 GHz"), (-1, "20 GHz")):
                record.check("modes", case, f"Z0, FDTD on its grid, {label}, ohm", far.zc[n].real)
                record.check(
                    "modes",
                    case,
                    f"eps_eff, FDTD on its grid, {label}",
                    far.eps_eff_corrected[n].real,
                )
            for f in (0.05e9, 1e9, 20e9):
                n = int(np.argmin(abs(BAND - f)))
                label = f"{f / 1e9:g} GHz" + (" (fit a + b f^2)" if f < MEASURED[0] else "")
                record.check("modes", case, f"Z0, published, {label}, ohm", z0[n])
                record.check("modes", case, f"eps_eff, published, {label}", eps_eff[n])
            name = f"l1_{k}w_{mode}"
            record.columns[f"{name}_z0"] = z0
            record.columns[f"{name}_eps_eff"] = eps_eff
            if k == SPACINGS[0] and mode == MODES[0]:
                twice_as_long(record, case, run)
        (z_even, eps_even), (z_odd, eps_odd) = values["even"], values["odd"]
        for n, label in (
            (0, "0.05 GHz"),
            (int(np.argmin(abs(BAND - 1e9))), "1 GHz"),
            (-1, "20 GHz"),
        ):
            record.check(
                "modes",
                pair_case,
                f"eps_even - eps_odd, published, {label}",
                eps_even[n] - eps_odd[n],
            )
            record.check(
                "modes", pair_case, f"Z_even / Z_odd, published, {label}", z_even[n] / z_odd[n]
            )

    # T20: s = w on a grid twice as coarse, each run against Laplace on its own grid (D-023).
    k = SPACINGS[0]
    section = microstrip_pair(board, k)
    for mode in MODES:
        case = f"L1 pair, s = {k} w, {mode} mode, cells of {COARSE / MM:g} mm against {G / MM:g} mm"
        coarse, _ = mode_run(
            record, section, mode, COARSE, f"L1 s = {k} w {mode}, {COARSE / MM:g} mm"
        )
        fine, fine_section = fine_runs[k, mode]
        zc, eps_eff = line_cases.static_correction_difference(
            coarse.fits[-1],
            same_grid_mode(section, coarse, mode),
            fine.fits[-1],
            same_grid_mode(fine_section, fine, mode),
        )
        record.check("T20", case, "corrected Zc, 1 to 20 GHz", zc.max(), LIMITS["T20"])
        record.check("T20", case, "corrected eps_eff, 1 to 20 GHz", eps_eff.max(), LIMITS["T20"])
        record.check("T20", case, "steps of the coarse run", coarse.steps)


def stripline_pairs(record):
    """L3: Phase 1's values of each mode, the same at every frequency (D-031)."""
    board = board_stackup()
    width = se50_l3_width(board)
    record.check("modes", "L3 pair", "width w of se50_L3, mm", width / MM)
    for k in SPACINGS:
        section = stackup.line_section(board, SE50_L3, width=width, spacing=k * width)
        eps_r = section.layers[0].eps_r
        pair = solve_pair(section)
        for mode in MODES:
            case = f"L3 pair, s = {k} w, {mode} mode"
            line = getattr(pair, mode)
            record.check("modes", case, "Z0 of Phase 1, extrapolated, ohm", line.z0)
            record.check("modes", case, "eps_eff of Phase 1, extrapolated", line.eps_eff)
            record.check("modes", case, "|eps_eff / eps_r - 1|", abs(line.eps_eff / eps_r - 1))
            name = f"l3_{k}w_{mode}"
            record.columns[f"{name}_z0"] = np.full(len(BAND), line.z0)
            record.columns[f"{name}_eps_eff"] = np.full(len(BAND), line.eps_eff)


# ---- the crosstalk (--crosstalk) ----------------------------------------------------------------

LINE_NAMES = {"l1": "L1 microstrip", "l3": "L3 stripline"}
REFERENCE = 50.0  # ohm, at all four ports
TABLE_LENGTHS = (1, 2, 5, 10, 20, 50, 100)  # mm
SAVED_LENGTHS = (10, 50, 100)  # mm, whose spectra and waveforms are written out
LENGTHS = np.arange(1, 101) * MM  # the curves against length, in steps of 1 mm
# The part of the step responses that is written out, every second sample (4.9 ps apart).
WAVEFORMS = (-0.2e-9, 1.6e-9)  # s
# The largest slope of the edge, 1 / (sigma sqrt(2 pi)): the edge's derivative at its middle.
SLOPE = 1 / (EDGE_SIGMA * np.sqrt(2 * np.pi))
CROSSTALK_LIMITS = {  # fixed before the results (design log, V-011)
    "T21a": 1e-4,
    "T21b": 0.1,
}


def published_modes():
    """The published modes of every pair, written by --modes: {(line, k): (even, odd)}."""
    header, rows = read_csv(OUT / "crosstalk_modes_frequencies.csv")
    values = np.array(rows, dtype=float)
    columns = {h: values[:, n] for n, h in enumerate(header)}
    if not np.allclose(columns["frequency_ghz"] * 1e9, BAND, rtol=1e-12, atol=0):
        raise ValueError("crosstalk_modes_frequencies.csv is not on the band of the time responses")
    modes = {}
    for line in LINE_NAMES:
        for k in SPACINGS:
            name = f"{line}_{k}w"
            modes[line, k] = tuple(
                Mode(z0=columns[f"{name}_{mode}_z0"], eps_eff=columns[f"{name}_{mode}_eps_eff"])
                for mode in MODES
            )
    return modes


def phase1_modes(spacings=SPACINGS, solve=solve_pair):
    """Phase 1's static modes of every pair at s = k w, in the box 300 h away.

    `solve` can put another grid into solve_pair. Returns {(line, k): (even, odd)}.
    """
    board = stackup.load_stackup(BOARD)
    l1_width = board.line(L1).width
    l3_board = board_stackup()
    l3_width = se50_l3_width(l3_board)
    modes = {}
    for k in spacings:
        for line, section in (
            ("l1", stackup.line_section(board, L1, spacing=k * l1_width)),
            ("l3", stackup.line_section(l3_board, SE50_L3, width=l3_width, spacing=k * l3_width)),
        ):
            pair = solve(section)
            modes[line, k] = tuple(Mode(z0=m.z0, eps_eff=m.eps_eff) for m in (pair.even, pair.odd))
    return modes


def at_1_ghz(values):
    return values[int(np.argmin(abs(BAND - 1e9)))]


def matched(even, odd):
    """sqrt(Ze Zo) at 1 GHz, the resistor in which the step-like part of FEXT nearly vanishes."""
    return np.sqrt(at_1_ghz(even.z0) * at_1_ghz(odd.z0))


def peak(values):
    """The value of the largest magnitude, with its sign."""
    return values[np.argmax(abs(values))]


def at_length(values, length_mm):
    """The value of a curve over LENGTHS at length_mm."""
    return values[int(np.argmin(abs(LENGTHS - length_mm * MM)))]


def waveform(t, values):
    """The part of a step response within WAVEFORMS, every second sample."""
    return values[(t >= WAVEFORMS[0]) & (t <= WAVEFORMS[1])][::2]


class Crosstalk(Rows):
    """The rows and columns of --crosstalk."""

    def __init__(self):
        super().__init__()
        self.frequencies = {"frequency_ghz": BAND / 1e9}
        self.lengths = {"length_mm": LENGTHS / MM}
        self.waveforms = {}
        self.peak_rows, self.spectrum_rows = [], []

    def write(self):
        write_csv(OUT / "crosstalk.csv", TEST_HEADER, self.tests)
        for name, columns in (
            ("crosstalk_frequencies.csv", self.frequencies),
            ("crosstalk_lengths.csv", self.lengths),
            ("crosstalk_waveforms.csv", self.waveforms),
        ):
            names = list(columns)
            rows = np.column_stack([columns[n] for n in names])
            write_csv(OUT / name, names, [[f"{v:.7g}" for v in row] for row in rows])

        lines = [
            "Written by `analysis/phase4_crosstalk.py --crosstalk` from the published modes of",
            "`--modes` (`crosstalk_modes_frequencies.csv`): ideal resistors at the four ports,",
            "and a step with an edge of 80 ps from 10 % to 90 %. Crosstalk in the rows is a",
            "fraction of the incident step.",
            "",
            *self.table(),
            "",
            "Peak crosstalk of the step, in % of the incident step, with its sign.",
            "",
        ]
        header = ["pair", "length, mm", "NEXT, 50 ohm", "FEXT, 50 ohm", "sqrt(Ze Zo), ohm"]
        header += ["NEXT, sqrt(Ze Zo)", "FEXT, sqrt(Ze Zo)"]
        lines += ["| " + " | ".join(header) + " |", "|" + "---|" * len(header)]
        lines += [table_row(row) for row in self.peak_rows]
        lines += ["", "NEXT = |S31| and FEXT = |S41| in 50 ohm, in dB, 0.05 to 20 GHz.", ""]
        header = ["pair", "length, mm", "|S31| at 1 GHz", "largest |S31|", "|S41| at 1 GHz"]
        header += ["|S41| at 20 GHz"]
        lines += [table_row(header), "|" + "---|" * len(header)]
        lines += [table_row(row) for row in self.spectrum_rows]
        path = OUT / "crosstalk.md"
        path.write_text("\n".join(lines) + "\n")
        print(f"wrote {path.relative_to(ROOT)}")


def next_plateau_test(record, k, even, odd):
    """T21a: NEXT of 50 mm of the L3 pair in 50 ohm, on its plateau, against (rho_e - rho_o) / 2.

    The plateau lasts from 4 sigma after the middle of the edge to 4 sigma before the faster
    mode's round trip 2 T. Exact for Z0 that do not change with frequency, as Phase 1's.
    """
    if np.ptp(even.z0) or np.ptp(odd.z0):
        raise ValueError("the plateau is exact only for Z0 that do not change with frequency")
    length = 50 * MM
    t, next_, _ = crosstalk_steps(BAND, even, odd, length, REFERENCE)
    faster = min(even.eps_eff.min(), odd.eps_eff.min())
    round_trip = 2 * length * np.sqrt(faster) / C0
    plateau = (t >= 4 * EDGE_SIGMA) & (t <= round_trip - 4 * EDGE_SIGMA)
    expected = next_plateau(even.z0[0], odd.z0[0], REFERENCE)
    case = f"{LINE_NAMES['l3']}, s = {k} w, 50 mm, 50 ohm"
    record.check("T21", case, "(rho_e - rho_o) / 2, the plateau of NEXT", expected)
    record.check(
        "T21",
        case,
        "largest |NEXT(t) - (rho_e - rho_o) / 2|, 4 sigma after the edge to 4 sigma before 2 T",
        np.max(abs(next_[plateau] - expected)),
        CROSSTALK_LIMITS["T21a"],
    )


def fext_growth_test(record, even, odd):
    """T21b: on the L1 pair at s = w in sqrt(Ze Zo), peak FEXT at 10 mm is twice that at 5 mm, < 0.

    In sqrt(Ze Zo) the step-like part of FEXT, (rho_o^2 - rho_e^2) / 2, nearly vanishes, and FEXT
    is about (1 - rho^2) / 2 [edge(t - T_e) - edge(t - T_o)]: while T_e - T_o is much shorter than
    the edge, its peak grows in proportion to the length, and it is negative, since T_e > T_o.
    """
    reference = matched(even, odd)
    case = f"{LINE_NAMES['l1']}, s = 1 w, R = sqrt(Ze Zo) at 1 GHz = {reference:.4f} ohm"
    five, ten = (peak(crosstalk_steps(BAND, even, odd, n * MM, reference)[2]) for n in (5, 10))
    record.check(
        "T21",
        case,
        "peak FEXT at 5 mm; at 10 mm",
        f"{five:.6g}; {ten:.6g}",
        "both < 0",
        passed=five < 0 and ten < 0,
    )
    record.check("T21", case, "peak FEXT at 10 mm / at 5 mm", ten / five)
    record.check(
        "T21",
        case,
        "|peak FEXT at 10 mm / at 5 mm - 2|",
        abs(ten / five - 2),
        CROSSTALK_LIMITS["T21b"],
    )


def pair_results(record, line, k, even, odd):
    """Peaks against length in 50 ohm and in sqrt(Ze Zo); spectra and waveforms in 50 ohm.

    Returns the peaks: {"50ohm": (next, fext), "matched": (next, fext)}, each over LENGTHS.
    """
    name, pair = f"{line}_{k}w", f"{LINE_NAMES[line]}, s = {k} w"
    r_matched = matched(even, odd)
    peaks = {}
    for reference, label in ((REFERENCE, "50ohm"), (r_matched, "matched")):
        steps = [crosstalk_steps(BAND, even, odd, length, reference) for length in LENGTHS]
        next_ = np.array([peak(step[1]) for step in steps])
        fext = np.array([peak(step[2]) for step in steps])
        peaks[label] = next_, fext
        record.lengths[f"{name}_{label}_next_peak_percent"] = 100 * next_
        record.lengths[f"{name}_{label}_fext_peak_percent"] = 100 * fext
    for length_mm in TABLE_LENGTHS:
        shown = [
            f"{100 * at_length(v, length_mm):.4g}" for v in (*peaks["50ohm"], *peaks["matched"])
        ]
        record.peak_rows.append([pair, str(length_mm), *shown[:2], f"{r_matched:.4f}", *shown[2:]])

        length = length_mm * MM
        s = coupled_line_s(BAND, even, odd, length, REFERENCE)
        next_db, fext_db = 20 * np.log10(abs(s[:, 2, 0])), 20 * np.log10(abs(s[:, 3, 0]))
        values = (at_1_ghz(next_db), next_db.max(), at_1_ghz(fext_db), fext_db[-1])
        record.spectrum_rows.append([pair, str(length_mm), *(f"{v:.2f}" for v in values)])
        if length_mm not in SAVED_LENGTHS:
            continue
        record.frequencies[f"{name}_{length_mm}mm_next_db"] = next_db
        record.frequencies[f"{name}_{length_mm}mm_fext_db"] = fext_db
        t, next_, fext = crosstalk_steps(BAND, even, odd, length, REFERENCE)
        record.waveforms.setdefault("time_ns", waveform(t, t) / 1e-9)
        record.waveforms[f"{name}_{length_mm}mm_next"] = waveform(t, next_)
        record.waveforms[f"{name}_{length_mm}mm_fext"] = waveform(t, fext)
    return peaks


def report_rows(record, line, k, published, static, peaks):
    """Weak coupling, first-order FEXT, Phase 1's static modes, the stripline's FEXT in 50 ohm.

    published and static are the (even, odd) Modes of the pair: the published values and Phase 1's
    static values without dispersion. peaks are those of pair_results.
    """
    pair = f"{LINE_NAMES[line]}, s = {k} w"
    (next_50, fext_50), (next_matched, fext_matched) = peaks["50ohm"], peaks["matched"]

    inductive, capacitive, delay = weak_coupling(*static)
    record.check("report", pair, "Lm / L; Cm / C, Phase 1", f"{inductive:.6g}; {capacitive:.6g}")
    record.check(
        "report", pair, "Kb = (Lm / L + Cm / C) / 4, Phase 1", (inductive + capacitive) / 4
    )
    record.check("report", pair, "peak NEXT at 100 mm, sqrt(Ze Zo)", at_length(next_matched, 100))
    record.check("report", pair, "peak NEXT at 100 mm, 50 ohm", at_length(next_50, 100))
    record.check(
        "report",
        pair,
        "Kf = (Cm / C - Lm / L) / 2 T_d / t_r at 10 mm, Phase 1, T_d = l sqrt(L C), "
        "1 / t_r the edge's largest slope",
        (capacitive - inductive) / 2 * 10 * MM * delay * SLOPE,
    )
    record.check("report", pair, "peak FEXT at 10 mm, sqrt(Ze Zo)", at_length(fext_matched, 10))

    if line == "l3":
        rho_even, rho_odd = ((m.z0[0] - REFERENCE) / (m.z0[0] + REFERENCE) for m in published)
        step = (rho_odd**2 - rho_even**2) / 2
        record.check("report", pair, "(rho_o^2 - rho_e^2) / 2, FEXT in 50 ohm, first arrival", step)
        record.check("report", pair, "peak FEXT at 100 mm, 50 ohm", at_length(fext_50, 100))
        return

    sqrt_even, sqrt_odd = (np.sqrt(at_1_ghz(m.eps_eff)) for m in published)
    record.check(
        "report",
        pair,
        "first-order FEXT at 10 mm, -l (sqrt(eps_e) - sqrt(eps_o)) / (2 c) / (sigma sqrt(2 pi)), "
        "eps_eff at 1 GHz",
        -10 * MM * (sqrt_even - sqrt_odd) / (2 * C0) * SLOPE,
    )
    record.check(
        "report",
        pair,
        "delay of the even mode minus the odd mode, 100 mm, eps_eff at 1 GHz, ps",
        100 * MM * (sqrt_even - sqrt_odd) / C0 / 1e-12,
    )
    for length_mm in (10, 100):
        t, _, fext = crosstalk_steps(BAND, *published, length_mm * MM, REFERENCE)
        _, _, fext_static = crosstalk_steps(BAND, *static, length_mm * MM, REFERENCE)
        record.check(
            "report",
            pair,
            f"peak FEXT at {length_mm} mm, 50 ohm, published; Phase 1's static modes",
            f"{peak(fext):.6g}; {peak(fext_static):.6g}",
        )
        record.check(
            "report",
            pair,
            f"largest |FEXT(t), published - Phase 1's static modes|, {length_mm} mm, 50 ohm",
            np.max(abs(fext - fext_static)),
        )
        name = f"l1_{k}w_{length_mm}mm_fext_minus_static"
        record.waveforms[name] = waveform(t, fext - fext_static)


def plot(record):
    """figures/phase4_crosstalk.png: spectra at 10 mm, peaks against length, waveforms."""
    frequencies, lengths, waveforms = record.frequencies, record.lengths, record.waveforms
    colors = dict(zip(SPACINGS, (BLUE, ORANGE, AQUA), strict=True))
    figure, axes = plt.subplots(3, 2, figsize=(10, 10.5))

    for a, line in zip(axes[0], LINE_NAMES, strict=True):
        for k in SPACINGS:
            for kind, style in (("next", "-"), ("fext", "--")):
                a.plot(
                    frequencies["frequency_ghz"],
                    frequencies[f"{line}_{k}w_10mm_{kind}_db"],
                    color=colors[k],
                    linestyle=style,
                    label=f"{kind.upper()}, s = {k} w",
                )
        a.set_title(f"{LINE_NAMES[line]} pair, 10 mm, 50 ohm")
        a.set_xlabel("frequency in GHz")
        a.set_ylabel("|S31|, |S41| in dB")
        if line == "l3":
            a.set_ylim(bottom=-235)  # room for the legend below the dips
        a.legend(fontsize=7, ncol=2, loc="lower right")

    for a, kind in zip(axes[1], ("next", "fext"), strict=True):
        for k in SPACINGS:
            for line, style in (("l1", "-"), ("l3", ":")):
                a.plot(
                    lengths["length_mm"],
                    lengths[f"{line}_{k}w_50ohm_{kind}_peak_percent"],
                    color=colors[k],
                    linestyle=style,
                    label=f"{line.upper()}, s = {k} w",
                )
        a.set_title(f"Peak {kind.upper()} of an 80 ps step, 50 ohm")
        a.set_xlabel("coupled length in mm")
        a.set_ylabel("% of the incident step")
        if kind == "next":  # in the empty band between the curves
            a.legend(fontsize=7, ncol=2, loc="center right", bbox_to_anchor=(1, 0.6))
        else:
            a.legend(fontsize=7, ncol=2, loc="lower left")

    a, b = axes[2]
    t = waveforms["time_ns"]
    for line, style in (("l1", "-"), ("l3", ":")):
        a.plot(
            t,
            100 * waveforms[f"{line}_1w_50mm_next"],
            color=BLUE,
            linestyle=style,
            label=f"NEXT, {line.upper()}",
        )
        a.plot(
            t,
            100 * waveforms[f"{line}_1w_50mm_fext"],
            color=ORANGE,
            linestyle=style,
            label=f"FEXT, {line.upper()}",
        )
    a.set_title("Victim's ends, s = w, 50 mm, 50 ohm")
    a.set_xlabel("time after the middle of the edge in ns")
    a.set_ylabel("% of the incident step")
    a.legend(fontsize=7)
    for length_mm, color in ((10, GRAY), (100, BLUE)):
        b.plot(
            t,
            100 * waveforms[f"l1_1w_{length_mm}mm_fext_minus_static"],
            color=color,
            label=f"{length_mm} mm",
        )
    b.set_title("L1 FEXT, s = w, 50 ohm: published - static modes")
    b.set_xlabel("time after the middle of the edge in ns")
    b.set_ylabel("% of the incident step")
    b.legend(fontsize=7)
    save_figure(figure, "phase4_crosstalk.png")


def crosstalk():
    """The four-port of every pair from its published modes: T21, the results and the report."""
    record = Crosstalk()
    published, static = published_modes(), phase1_modes()
    for k in SPACINGS:
        next_plateau_test(record, k, *published["l3", k])
    fext_growth_test(record, *published["l1", 1])
    for (line, k), modes in published.items():
        peaks = pair_results(record, line, k, *modes)
        report_rows(record, line, k, modes, static[line, k], peaks)
    record.write()
    plot(record)
    print(f"failed: {sum(row[-1] == 'FAIL' for row in record.tests)}")


def main():
    if sys.argv[1:] == ["--modes"]:
        record = Record()
        stripline_pairs(record)
        microstrip_pairs(record)
        record.write()
        print(f"failed: {sum(row[-1] == 'FAIL' for row in record.tests)}")
    elif sys.argv[1:] == ["--crosstalk"]:
        crosstalk()
    else:
        sys.exit(__doc__.split("Usage: ")[1].strip())


if __name__ == "__main__":
    main()
