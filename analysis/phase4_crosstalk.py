"""Crosstalk between two of the board's 50 ohm traces (Phase 4): the modes of the pairs.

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
crosstalk_modes.md. The limits were fixed before the runs (plan of Phase 4, section 5); a miss is
reported as FAIL, never passed with a wider limit.

Usage: uv run --no-sync python analysis/phase4_crosstalk.py --modes
"""

import sys
import time

import numpy as np
from example_board import BOARD, SE50_L3, board_stackup, se50_l3_width
from output import RESULTS, ROOT, write_csv
from phase3_openems import power_source
from phase3_validation import TimedSolver, table_row

from pcbfield import line_cases, stackup
from pcbfield.impedance import line_from_capacitance, mode_capacitances, solve_pair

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
LIMITS = {  # fixed before the runs (plan of Phase 4, section 5)
    "T18": 2e-4,
    "T19 gap": 8 * MM,
    "T19": line_cases.T8_LIMIT,
    "T20": 5e-4,
}
TEST_HEADER = ["test", "case", "measure", "measured", "limit", "result"]
RUN_HEADER = ["run", "precision", "cells", "points", "steps", "solver_s", "mcell_s"]


class Record:
    """The rows of the script: tests, published values per frequency and runs."""

    def __init__(self):
        self.tests, self.runs = [], []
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

        lines = ["Written by `analysis/phase4_crosstalk.py --modes`.", ""]
        lines += ["| " + " | ".join(TEST_HEADER) + " |", "|" + "---|" * len(TEST_HEADER)]
        lines += [table_row(row) for row in self.tests]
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


def main():
    if sys.argv[1:] != ["--modes"]:
        sys.exit(__doc__.split("Usage: ")[1].strip())
    record = Record()
    stripline_pairs(record)
    microstrip_pairs(record)
    record.write()
    print(f"failed: {sum(row[-1] == 'FAIL' for row in record.tests)}")


if __name__ == "__main__":
    main()
