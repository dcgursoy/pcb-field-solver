"""Validate the lines and ports of Phase 3 at full size: tests T1 to T12 of the validation plan.

The cases run on the C++ CPU solver, in double precision except T2, and need a build with
PCBFIELD_CUDA=ON. They are split into four groups, which can run apart:

- sl: the stripline SL (w 0.20, b 0.60, t 0.035 mm, eps_r 4.2, sides 3 b from the trace), a half
  model with cells of 0.02 mm: T1 uniform, T2 the same in single precision, T4 a short, T5 a
  section of eps_r 2.2, T6 a lossy dielectric, T9 the uniform line again with cells of 0.01 mm.
- ms: the microstrip on L1 of the example board (examples/stackups/six_layer.yaml) in a box with
  electric walls 10 heights away, cells of 0.02 mm: T7 and T8, T9 with cells of 0.01 mm; T10
  between boxes 15 and 20 heights away, with 10 against 15 heights reported (design log, D-025).
- md: the microstrip MD (eps_r 10.2, h 0.254 mm, w = h, no thickness) in boxes 5 and 10 heights
  away, cells of h / 10: the gap from the source to the planes by the rule of D-017 and D-025,
  then T11 against Kirschning and Jansen in the box at 10 h, with the box at 5 h reported.
- pr: the pair on L3 of the example board, cells of a third of its copper: T12.

T3 is not a run: it is tests/test_transmission.py.

For each group it writes results/phase3/validation_<group>.csv (a row per measure, with its limit),
validation_<group>_frequencies.csv (the measures per frequency) and validation_<group>_runs.csv
(cells, steps, time and speed of each run). The limits were fixed before the runs (design log,
V-008); a miss is reported as FAIL, never passed with a wider limit.

Usage: uv run --no-sync python analysis/phase3_validation.py [sl] [ms] [md] [pr] [--summary]

Without groups it runs all four. With --summary it runs nothing and writes
results/phase3/validation.md and figures/phase3_validation.png from the files of the groups.
"""

import csv
import sys
import time

import numpy as np
from output import AQUA, BLUE, GRAY, ORANGE, RESULTS, ROOT, plt, save_figure, write_csv

from pcbfield import line3d, line_cases, stackup
from pcbfield.cross_section import microstrip, stripline
from pcbfield.fdtd_compiled import CompiledFdtd
from pcbfield.fdtd_model import C0
from pcbfield.impedance import line_from_capacitance, mode_capacitances
from pcbfield.transmission import MIN_BETA_SPACING

MM = 1e-3
OUT = RESULTS / "phase3"
FREQUENCIES = np.arange(1, 20.001, 0.25) * 1e9  # the band of Phase 3
CAP = 200000  # steps; a run that is not quiet by then raises (line3d.run_until_quiet)
BOARD = ROOT / "examples" / "stackups" / "six_layer.yaml"

EPS_SL = 4.2
SL = stripline(0.20 * MM, 0.60 * MM, 0.035 * MM, EPS_SL, margin=3)
G = 0.02 * MM  # the finest cell across SL and MS; G / 2 for T9
SECTION_EPS, SECTION_LENGTH = 2.2, 10 * MM  # T5
SIGMA = 0.0467  # S/m, tan delta 0.02 at 10 GHz with eps_r 4.2 (T6)

FAR = line_cases.REFERENCE_GAP  # planes this far from the source are the reference of T8
MD_HEIGHT, MD_EPS = 0.254 * MM, 10.2
MD_GAPS = line_cases.CANDIDATE_GAPS  # the gaps of the rule (D-017, D-025)
MD_T11_BOX = 10  # T11 is judged in the box at 10 h; the box at 5 h is reported (D-025)
# Grid growth for MD and PR. make_grid's 1.2 leaves cells longer than a twentieth of a wavelength
# in the outer parts of these boxes, which line3d.extrude refuses (tests/test_line_cases.py); with
# 1.08 the box at 10 h of MD and the pair are accepted (design log, D-024).
FINE_GROWTH = 1.08
KJ_TOP = 15e9  # T11: the valid frequencies must cover 1 GHz to this

LIMITS = {  # fixed before the runs (design log, V-008)
    "T1": 1e-4,
    "T1 residual": 1e-5,
    "T1 reflection dB": -60.0,
    "T2": 3e-4,
    "T4 magnitude": 1e-3,
    "T4 degrees": 0.1,
    "T5": 1e-4,
    "T5b": 2e-3,
    "T5c": 1e-4,
    "T6": 1e-8,  # D-018: 1e-4 of the plan, tightened because 1e-4 would not see a missing cosine
    "T7": 2e-4,
    "T8": line_cases.T8_LIMIT,
    "T9": 5e-4,
    "T10": 5e-4,
    "T11": 7e-3,
    "T11 boxes": 2e-3,
    "T11 rise": 0.02,
    "T12": 1e-4,
    "T12 differential": 1e-6,
}
TEST_HEADER = ["test", "case", "measure", "measured", "limit", "result"]
RUN_HEADER = ["run", "precision", "cells", "points", "steps", "solver_s", "mcell_s"]


class TimedSolver:
    """The C++ CPU solver, with the time and the number of steps of its runs."""

    def __init__(self, model, dtype):
        self.solver = CompiledFdtd(model, "cpu", dtype)
        self.cells = model.cells
        self.points = int(np.prod(model.shape))  # what bench_line.py counts per Mcell
        self.seconds, self.steps = 0.0, 0

    def run(self, steps):
        start = time.perf_counter()
        self.solver.run(steps)
        self.seconds += time.perf_counter() - start
        self.steps += steps

    def probe(self, name):
        return self.solver.probe(name)


class Group:
    """The rows of one group: tests, measures per frequency and runs."""

    def __init__(self, name):
        self.name = name
        self.tests, self.runs = [], []
        self.columns = {"frequency_ghz": FREQUENCIES / 1e9}
        self.start = time.perf_counter()

    def solver(self, run, dtype=np.float64):
        """A make_solver for line_cases that records the run under this name."""

        def make(model):
            timed = TimedSolver(model, dtype)
            self.runs.append((run, np.dtype(dtype).name, timed))
            return timed

        return make

    def check(self, test, case, measure, measured, limit=None, passed=None):
        """A row with a measure. With a limit it passes if measured <= limit, or if `passed`."""
        if limit is None:
            result = "report"
        else:
            result = "pass" if (measured <= limit if passed is None else passed) else "FAIL"
        shown = [
            "" if m is None else m if isinstance(m, str) else f"{m:.3g}" for m in (measured, limit)
        ]
        self.tests.append([test, case, measure, *shown, result])
        print(" | ".join(self.tests[-1]), flush=True)

    def per_frequency(self, name, values):
        self.columns[name] = np.asarray(values)

    def write(self):
        write_csv(OUT / f"validation_{self.name}.csv", TEST_HEADER, self.tests)
        names = list(self.columns)
        rows = np.column_stack([np.real(self.columns[n]) for n in names])
        write_csv(
            OUT / f"validation_{self.name}_frequencies.csv",
            names,
            [[f"{v:.9g}" for v in row] for row in rows],
        )
        rows = []
        for run, precision, timed in self.runs:
            speed = timed.points * timed.steps / timed.seconds / 1e6
            cells = "x".join(str(c) for c in timed.cells)
            rows.append(
                [
                    run,
                    precision,
                    cells,
                    timed.points,
                    timed.steps,
                    f"{timed.seconds:.1f}",
                    f"{speed:.0f}",
                ]
            )
        wall = time.perf_counter() - self.start
        rows.append(
            ["all runs, with setup and fits (wall time)", "", "", "", "", f"{wall:.0f}", ""]
        )
        write_csv(OUT / f"validation_{self.name}_runs.csv", RUN_HEADER, rows)


def same_grid_line(section, line_model):
    """Z0 and eps_eff of the single trace of the section, from Laplace on the model's grid."""
    (c, c_air), *_ = mode_capacitances(section, line_model.full_grid)
    return line_from_capacitance(c, c_air)


def largest(values, where=None):
    values = np.abs(values)
    return np.max(values if where is None else values[where])


def reflection_db(fit):
    return 20 * np.log10(np.max(abs(fit.reflection)))


def residual(fit):
    return np.maximum(fit.residual_v, fit.residual_i)


def twice_as_long(group, case, run):
    """Continue a run to twice its length and fit again: the change must be tiny (B-014)."""
    run.solver.run(run.steps)
    longer = line_cases.fit_line(run.solver, run.line_model, run.ports[0], FREQUENCIES)
    change = line_cases.plane_position_error(longer, run.fits[0])
    group.check("B-014", case, "change of Zc, eps_eff with a record twice as long", change.max())


# ---- sl: the stripline -----------------------------------------------------------------------


def stripline_group():
    group = Group("sl")
    case = "SL"
    t1 = line_cases.uniform_line(group.solver("T1 SL"), SL, FREQUENCIES, finest=G, cap=CAP)
    (fit,) = t1.fits
    line = same_grid_line(SL, t1.line_model)
    zc_error = abs(fit.zc / line.z0 - 1)
    eps_error = abs(fit.eps_eff_corrected / EPS_SL - 1)
    group.check("T1", case, "|Zc / Z_G - 1|", zc_error.max(), LIMITS["T1"])
    group.check("T1", case, "|Im Zc / Re Zc|", largest(fit.zc.imag / fit.zc.real), LIMITS["T1"])
    group.check("T1", case, "|eps_eff_corr / eps_r - 1|", eps_error.max(), LIMITS["T1"])
    group.check("T1", case, "largest residual r_V, r_I", residual(fit).max(), LIMITS["T1 residual"])
    group.check("T1", case, "|B/A| in dB", reflection_db(fit), LIMITS["T1 reflection dB"])
    group.per_frequency("t1_zc_error", zc_error)
    group.per_frequency("t1_eps_eff_error", eps_error)
    group.per_frequency("t1_reflection_db", 20 * np.log10(abs(fit.reflection)))
    twice_as_long(group, case, t1)

    t2 = line_cases.uniform_line(
        group.solver("T2 SL", np.float32), SL, FREQUENCIES, finest=G, cap=CAP
    )
    (single,) = t2.fits
    group.check(
        "T2", case, "float32 against float64, Zc", largest(single.zc / fit.zc - 1), LIMITS["T2"]
    )
    group.check(
        "T2",
        case,
        "float32 against float64, eps_eff_corr",
        largest(single.eps_eff_corrected / fit.eps_eff_corrected - 1),
        LIMITS["T2"],
    )

    short = line_cases.shorted_line(group.solver("T4 SL short"), SL, FREQUENCIES, finest=G, cap=CAP)
    reflection = short.fits[0].reflection
    group.check("T4", case, "||Gamma| - 1|", largest(abs(reflection) - 1), LIMITS["T4 magnitude"])
    group.check(
        "T4",
        case,
        "angle of Gamma from 180 degrees",
        largest(np.degrees(np.angle(-reflection))),
        LIMITS["T4 degrees"],
    )

    two = line_cases.dielectric_section(
        group.solver("T5 SL section"),
        SL,
        FREQUENCIES,
        eps_r=SECTION_EPS,
        length=SECTION_LENGTH,
        finest=G,
        cap=CAP,
    )
    line_model, ports = two.runs[0].line_model, two.runs[0].ports
    chain = line_cases.chain_s_parameters(line_model, ports, two.faces, FREQUENCIES)
    junctions = line_cases.junction_s_parameters(line_model, two.faces, SECTION_EPS, FREQUENCIES)
    s = two.s
    group.check("T5", case, "max |S - S of the chain|", largest(s - chain), LIMITS["T5"])
    group.check(
        "T5b", case, "max |S - S of ideal junctions|", largest(s - junctions), LIMITS["T5b"]
    )
    group.check("T5c", case, "|S12 - S21|", largest(s[:, 0, 1] - s[:, 1, 0]), LIMITS["T5c"])
    power = abs(s[:, 0, 0]) ** 2 + abs(s[:, 1, 0]) ** 2 - 1
    group.check("T5c", case, "||S11|^2 + |S21|^2 - 1|", largest(power), LIMITS["T5c"])
    group.check("T5", case, "largest |S11| (the section reflects)", largest(s[:, 0, 0]))
    largest_residual = max(residual(f).max() for run in two.runs for f in run.fits)
    group.check("T5", case, "largest residual of the four fits", largest_residual)
    group.per_frequency("t5_s11", abs(s[:, 0, 0]))
    group.per_frequency("t5_s21", abs(s[:, 1, 0]))
    group.per_frequency("t5_chain_s11", abs(chain[:, 0, 0]))
    group.per_frequency("t5_chain_s21", abs(chain[:, 1, 0]))

    lossy = line_cases.uniform_line(
        group.solver("T6 SL lossy"),
        SL,
        FREQUENCIES,
        finest=G,
        cap=CAP,
        conductivity=SIGMA,
        # The record is cut when every probe is below `quiet` of its peak. The default of 1e-6 is
        # ten times below the other limits; T6's 1e-8 needs a tenth of its own (B-015).
        quiet=LIMITS["T6"] / 10,
    )
    gamma, zc = line_cases.lossy_line_reference(lossy.line_model, FREQUENCIES)
    (lossy_fit,) = lossy.fits
    group.check(
        "T6", case, "|gamma / gamma_ref - 1|", largest(lossy_fit.gamma / gamma - 1), LIMITS["T6"]
    )
    group.check("T6", case, "|Zc / Zc_ref - 1|", largest(lossy_fit.zc / zc - 1), LIMITS["T6"])
    group.check("T6", case, "steps of the run, quiet at a tenth of the limit", lossy.steps)

    fine = line_cases.uniform_line(
        group.solver("T9 SL G/2"), SL, FREQUENCIES, finest=G / 2, cap=CAP
    )
    fine_line = same_grid_line(SL, fine.line_model)
    zc_diff, eps_diff = line_cases.static_correction_difference(fit, line, fine.fits[0], fine_line)
    group.check("T9", case, "corrected Zc, G against G/2", zc_diff.max(), LIMITS["T9"])
    group.check("T9", case, "corrected eps_eff, G against G/2", eps_diff.max(), LIMITS["T9"])
    group.check(
        "T9", case, "Z_G against Z_G/2 of Laplace (report)", abs(line.z0 / fine_line.z0 - 1)
    )
    return group


# ---- ms: the microstrip on L1 of the board -------------------------------------------------


def board_microstrip(margin):
    return stackup.line_section(stackup.load_stackup(BOARD), "se50_L1", margin=margin)


def box_run(group, margin):
    """The board's microstrip in a box `margin` heights away, at its source gap and at FAR.

    Returns (run, Laplace line on the same grid, gaps). The gap is line_cases.source_gap, which
    must have been measured for a box this large (MEASURED_SOURCE_GAPS, D-025).
    """
    section = board_microstrip(margin)
    short = line3d.extrude(section, 21, finest=G, f_max=FREQUENCIES[-1], symmetry="even")
    gaps = (line_cases.source_gap(short), FAR)
    run = line_cases.uniform_line(
        group.solver(f"T10 MS {margin} h"), section, FREQUENCIES, finest=G, cap=CAP, gaps=gaps
    )
    return run, same_grid_line(section, run.line_model), gaps


def microstrip_group():
    group = Group("ms")
    case = "MS, box at 10 h"
    section = board_microstrip(10)
    short = line3d.extrude(section, 21, finest=G, f_max=FREQUENCIES[-1], symmetry="even")
    gap = line_cases.source_gap(short)
    gaps = (gap, 2 * MM, FAR) if gap < 2 * MM else (gap, FAR)
    run = line_cases.uniform_line(
        group.solver("T7 T8 MS"), section, FREQUENCIES, finest=G, cap=CAP, gaps=gaps
    )
    near, far = run.fits[0], run.fits[-1]
    line = same_grid_line(section, run.line_model)
    zc_static = line_cases.static_limit(FREQUENCIES, near.zc)
    eps_static = line_cases.static_limit(FREQUENCIES, near.eps_eff_corrected)
    group.check("T7", case, "Zc at f = 0 against Z_G", abs(zc_static / line.z0 - 1), LIMITS["T7"])
    group.check(
        "T7",
        case,
        "eps_eff at f = 0 against eps_eff_G",
        abs(eps_static / line.eps_eff - 1),
        LIMITS["T7"],
    )
    for g, fit in zip(gaps[:-1], run.fits[:-1], strict=True):
        difference = line_cases.plane_position_error(fit, far)
        measure = f"planes from {g / MM:g} mm against {FAR / MM:g} mm, 1 to 20 GHz"
        group.check("T8", case, measure, difference.max(), LIMITS["T8"])
        group.per_frequency(f"t8_{g / MM:g}mm", difference)
    group.check("T7", case, "largest residual, planes at the gap", residual(near).max())
    group.check("T7", case, "|B/A| in dB, planes at the gap", reflection_db(near))
    group.per_frequency("zc", near.zc.real)
    group.per_frequency("eps_eff_corrected", near.eps_eff_corrected.real)
    group.per_frequency("eps_eff_raw", near.eps_eff_raw.real)
    group.per_frequency("reflection_db", 20 * np.log10(abs(near.reflection)))
    twice_as_long(group, case, run)

    fine = line_cases.uniform_line(
        group.solver("T9 MS G/2"), section, FREQUENCIES, finest=G / 2, cap=CAP
    )
    fine_line = same_grid_line(section, fine.line_model)
    zc_diff, eps_diff = line_cases.static_correction_difference(near, line, fine.fits[0], fine_line)
    group.check("T9", case, "corrected Zc, G against G/2", zc_diff.max(), LIMITS["T9"])
    group.check("T9", case, "corrected eps_eff, G against G/2", eps_diff.max(), LIMITS["T9"])

    box15, line15, gaps15 = box_run(group, 15)
    box20, line20, gaps20 = box_run(group, 20)
    group.check("T10", case, "source gap in the box at 15 h, mm", gaps15[0] / MM)
    group.check("T10", case, "source gap in the box at 20 h, mm", gaps20[0] / MM)
    case_t10 = "MS, boxes at 15 h and 20 h"
    zc_diff, eps_diff = line_cases.static_correction_difference(
        box15.fits[0], line15, box20.fits[0], line20
    )
    group.check("T10", case_t10, "corrected Zc, 15 h against 20 h", zc_diff.max(), LIMITS["T10"])
    group.check(
        "T10", case_t10, "corrected eps_eff, 15 h against 20 h", eps_diff.max(), LIMITS["T10"]
    )
    group.per_frequency("t10_zc", zc_diff)
    group.per_frequency("t10_eps_eff", eps_diff)
    # Report only: the box at 10 h against 15 h, the effect of the box at 10 h (B-016), and both
    # comparisons with other planes in each box, which T8 allows to differ by up to 3e-4.
    zc_diff, eps_diff = line_cases.static_correction_difference(near, line, box15.fits[0], line15)
    group.check("T10", case, "corrected Zc, 10 h against 15 h (report, B-016)", zc_diff.max())
    group.check("T10", case, "corrected eps_eff, 10 h against 15 h (report, B-016)", eps_diff.max())
    group.per_frequency("t10_10h_zc", zc_diff)
    group.per_frequency("t10_10h_eps_eff", eps_diff)
    pairs = [
        (case, (10, gaps, run.fits, line), (15, gaps15, box15.fits, line15)),
        (case_t10, (15, gaps15, box15.fits, line15), (20, gaps20, box20.fits, line20)),
    ]
    for pair_case, (m1, gaps1, fits1, line1), (m2, gaps2, fits2, line2) in pairs:
        for g1, fit1 in zip(gaps1, fits1, strict=True):
            for g2, fit2 in zip(gaps2, fits2, strict=True):
                zc_diff, eps_diff = line_cases.static_correction_difference(
                    fit1, line1, fit2, line2
                )
                planes = f"planes from {g1 / MM:g} mm in {m1} h, {g2 / MM:g} mm in {m2} h"
                group.check("T10", pair_case, f"corrected Zc, {planes}", zc_diff.max())
                group.check("T10", pair_case, f"corrected eps_eff, {planes}", eps_diff.max())
    return group


# ---- md: the microstrip of eps_r 10.2, against Kirschning and Jansen ------------------------


def md_section(margin):
    return microstrip(MD_HEIGHT, MD_HEIGHT, 0.0, MD_EPS, margin=margin, walls="ground")


def md_spacing(section):
    """Spacing of the planes on MD: the smallest multiple of dz with beta spacing 0.1 at 1 GHz.

    line_cases would take beta at 20 GHz from eps_r 10.2, and no multiple of dz then meets both
    limits of fit_port over 1 to 20 GHz. The true beta at 20 GHz is lower (eps_eff about 7), so
    the smallest spacing that meets the lower limit keeps beta spacing at 20 GHz well below the
    upper one; fit_port checks both at every frequency and raises otherwise.
    """
    short = line3d.extrude(
        section,
        21,
        finest=MD_HEIGHT / 10,
        f_max=FREQUENCIES[-1],
        symmetry="even",
        growth=FINE_GROWTH,
    )
    beta_low = 2 * np.pi * FREQUENCIES[0] * np.sqrt(same_grid_line(section, short).eps_eff) / C0
    return np.ceil(MIN_BETA_SPACING / (beta_low * line3d.DZ)) * line3d.DZ


def md_group():
    """The gap of each box by the rule (D-017, D-025), then T11 with the planes at that gap.

    T11 is judged in the box at 10 h. The box at 5 h changes eps_eff itself (B-017), so its rows
    and the comparison of the two boxes are reported without a limit (D-025).
    """
    group = Group("md")
    chosen = {}
    for margin in (5, 10):
        case = f"MD, box at {margin} h"
        judged = margin == MD_T11_BOX  # otherwise the rows of T11 are reported without a limit
        section = md_section(margin)
        spacing = md_spacing(section)
        run = line_cases.uniform_line(
            group.solver(f"T11 MD {margin} h"),
            section,
            FREQUENCIES,
            finest=MD_HEIGHT / 10,
            cap=CAP,
            gaps=(*MD_GAPS, FAR),
            growth=FINE_GROWTH,
            spacing=spacing,
        )
        group.check("T11", case, "spacing of the planes, mm", spacing / MM)
        beta_spacing = run.fits[-1].gamma.imag * spacing
        group.check("T11", case, "beta spacing at 1 GHz (fit_port: >= 0.1)", beta_spacing[0])
        group.check("T11", case, "beta spacing at 20 GHz (fit_port: <= 2.51)", beta_spacing[-1])
        largest_differences = []
        for g, fit in zip(MD_GAPS, run.fits[:-1], strict=True):
            difference = line_cases.plane_position_error(fit, run.fits[-1])
            measure = f"planes from {g / MM:g} mm against {FAR / MM:g} mm"
            group.check("T8", case, measure, difference.max())
            group.per_frequency(f"t8_{margin}h_{g / MM:g}mm", difference)
            largest_differences.append(difference.max())
        gap = line_cases.rule_gap(MD_GAPS, largest_differences)
        if gap is None:
            group.check(
                "T8", case, "smallest gap of 1 to 8 mm that meets T8", "none", "a gap", False
            )
            continue
        fit_at_gap = run.fits[MD_GAPS.index(gap)]
        group.check("T8", case, "smallest gap of 1 to 8 mm that meets T8, mm", gap / MM)
        line = same_grid_line(section, run.line_model)
        chosen[margin] = (fit_at_gap, line)

        eps_eff_0, formula, error = line_cases.kirschning_jansen_error(
            fit_at_gap, FREQUENCIES, width=MD_HEIGHT, height=MD_HEIGHT, eps_r=MD_EPS
        )
        valid = fit_at_gap.valid
        covered = bool(np.all(valid[FREQUENCIES <= KJ_TOP]))
        rise = formula[-1] / eps_eff_0 - 1
        group.check("T11", case, "eps_eff_0 (static limit of the run)", eps_eff_0)
        group.check("T11", case, "eps_eff_0 against eps_eff_G", abs(eps_eff_0 / line.eps_eff - 1))
        group.check(
            "T11",
            case,
            "rise of the formula to 20 GHz (at least the limit)",
            rise,
            LIMITS["T11 rise"] if judged else None,
            rise >= LIMITS["T11 rise"],
        )
        group.check(
            "T11",
            case,
            "valid frequencies cover 1 to 15 GHz",
            str(covered),
            "True" if judged else None,
            covered,
        )
        group.check("T11", case, "valid frequencies, of 77", str(int(valid.sum())))
        group.check(
            "T11",
            case,
            "max |eps_eff / eps_eff_KJ - 1|, valid" + ("" if judged else " (report, B-017)"),
            largest(error, valid),
            LIMITS["T11"] if judged else None,
        )
        group.per_frequency(f"md{margin}_eps_eff", fit_at_gap.eps_eff_corrected.real)
        group.per_frequency(f"md{margin}_kj", formula)
        group.per_frequency(f"md{margin}_valid", valid.astype(float))

    if len(chosen) == 2:
        (fit5, line5), (fit10, line10) = chosen[5], chosen[10]
        _, eps_diff = line_cases.static_correction_difference(fit5, line5, fit10, line10)
        both = fit5.valid & fit10.valid
        agree = largest(eps_diff, both)
        within = "within" if agree <= LIMITS["T11 boxes"] else "not within"
        group.check(
            "T11",
            "MD",
            f"corrected eps_eff, 5 h against 10 h (report, {within} 2e-3)",
            agree,
        )
        raw = largest(fit5.eps_eff_corrected / fit10.eps_eff_corrected - 1, both)
        group.check("T11", "MD", "raw eps_eff, 5 h against 10 h (report)", raw)
    return group


# ---- pr: the pair on L3 of the board ----------------------------------------------------------


def pair_group():
    group = Group("pr")
    case = "PR, pair on L3"
    section = stackup.line_section(stackup.load_stackup(BOARD), "diff100_L3")
    copper = section.signals[0].y1 - section.signals[0].y0
    runs = {
        mode: line_cases.pair_mode(
            group.solver(f"T12 PR {mode}"),
            section,
            FREQUENCIES,
            finest=copper / 3,
            cap=CAP,
            mode=mode,
            growth=FINE_GROWTH,
        )
        for mode in line_cases.PAIR_MODES
    }
    fits = {mode: run.fits[0] for mode, run in runs.items()}
    even, odd = mode_capacitances(section, runs["odd"].line_model.full_grid)
    for mode, capacitances in (("even", even), ("odd", odd)):
        line = line_from_capacitance(*capacitances)
        fit = fits[mode]
        group.check(
            "T12", case, f"|Zc / Z_{mode} - 1|", largest(fit.zc / line.z0 - 1), LIMITS["T12"]
        )
        group.check(
            "T12",
            case,
            f"|eps_eff_corr / eps_eff_G - 1|, {mode}",
            largest(fit.eps_eff_corrected / line.eps_eff - 1),
            LIMITS["T12"],
        )
        group.check("T12", case, f"Z_{mode} of Laplace on the same grid, ohm", line.z0)
    differential = fits["differential"]
    group.check(
        "T12",
        case,
        "|Zdiff / (2 Zc of the odd half model) - 1|",
        largest(differential.zc / (2 * fits["odd"].zc) - 1),
        LIMITS["T12 differential"],
    )
    largest_residual = max(residual(fit).max() for fit in fits.values())
    group.check("T12", case, "largest residual of the three fits", largest_residual)
    group.per_frequency("z_differential", differential.zc.real)
    return group


# ---- summary ------------------------------------------------------------------------------------

GROUPS = {"sl": stripline_group, "ms": microstrip_group, "md": md_group, "pr": pair_group}


def read_csv(path):
    with path.open(newline="") as f:
        header, *rows = list(csv.reader(f))
    return header, rows


def columns(name):
    header, rows = read_csv(OUT / f"validation_{name}_frequencies.csv")
    values = np.array(rows, dtype=float)
    return {h: values[:, n] for n, h in enumerate(header)}


def table_row(cells):
    """A row of a Markdown table; a | inside a cell, as in |Zc / Z_G - 1|, is escaped."""
    return "| " + " | ".join(cell.replace("|", "\\|") for cell in cells) + " |"


def summary():
    lines = ["Written by `analysis/phase3_validation.py`.", ""]
    lines += ["| Test | Case | Measure | Measured | Limit | Result |", "|---|---|---|---|---|---|"]
    runs = ["", "| Run | Precision | Cells | Points | Steps | Solver time (s) | Mcell/s |"]
    runs += ["|---|---|---|---|---|---|---|"]
    for name in GROUPS:
        _, rows = read_csv(OUT / f"validation_{name}.csv")
        lines += [table_row(row) for row in rows]
        _, rows = read_csv(OUT / f"validation_{name}_runs.csv")
        runs += [table_row(row) for row in rows]
    lines.append(
        "| T3 | synthetic | four mistakes in the measurement chain | tests/test_transmission.py "
        "| each > 1e-3, correct chain < 1e-10 | test |"
    )
    path = OUT / "validation.md"
    path.write_text("\n".join(lines + runs) + "\n")
    print(f"wrote {path.relative_to(ROOT)}")
    plot()


def plot():
    sl, ms, md = columns("sl"), columns("ms"), columns("md")
    f = sl["frequency_ghz"]
    figure, ((a, b), (c, d)) = plt.subplots(2, 2, figsize=(10, 7))

    a.semilogy(f, sl["t1_zc_error"], color=BLUE, label="|Zc / Z_G - 1|")
    a.semilogy(f, sl["t1_eps_eff_error"], color=ORANGE, label="|eps_eff / eps_r - 1|")
    a.axhline(LIMITS["T1"], color=GRAY, linewidth=1, linestyle=":")
    a.set_title("T1: stripline against Laplace on the same grid")
    a.set_xlabel("frequency in GHz")
    a.set_ylabel("relative error")
    a.legend(fontsize=8)

    for key, color in (("t8_1mm", BLUE), ("t8_2mm", ORANGE)):
        if key in ms:
            b.semilogy(f, ms[key], color=color, label=f"MS, planes from {key[3:-2]} mm")
    for key in md:
        if key.startswith("t8_10h_"):
            b.semilogy(f, md[key], color=AQUA, linewidth=1, label=None)
    b.plot([], [], color=AQUA, linewidth=1, label="MD at 10 h, planes from 1 to 8 mm")
    b.axhline(LIMITS["T8"], color=GRAY, linewidth=1, linestyle=":")
    b.set_title(f"T8: against planes {FAR / MM:g} mm from the source")
    b.set_xlabel("frequency in GHz")
    b.set_ylabel("larger difference of Zc and eps_eff")
    b.legend(fontsize=8)

    for margin, color in ((5, BLUE), (10, ORANGE)):
        if f"md{margin}_eps_eff" in md:
            valid = md[f"md{margin}_valid"] > 0
            c.plot(
                f[valid],
                md[f"md{margin}_eps_eff"][valid],
                "o",
                color=color,
                markersize=3,
                label=f"FDTD, box at {margin} h",
            )
            c.plot(f, md[f"md{margin}_kj"], color=color, linewidth=1, label="Kirschning-Jansen")
    c.set_title("T11: microstrip on eps_r 10.2, h 0.254 mm")
    c.set_xlabel("frequency in GHz")
    c.set_ylabel("eps_eff")
    c.legend(fontsize=8)

    d.plot(f, sl["t5_s11"], "o", color=BLUE, markersize=3, label="|S11|, FDTD")
    d.plot(f, sl["t5_chain_s11"], color=BLUE, linewidth=1, label="|S11|, exact chain")
    d.plot(f, sl["t5_s21"], "o", color=ORANGE, markersize=3, label="|S21|, FDTD")
    d.plot(f, sl["t5_chain_s21"], color=ORANGE, linewidth=1, label="|S21|, exact chain")
    d.set_title("T5: 10 mm of eps_r 2.2 in the stripline")
    d.set_xlabel("frequency in GHz")
    d.legend(fontsize=8)
    save_figure(figure, "phase3_validation.png")


def main():
    names = [a for a in sys.argv[1:] if not a.startswith("--")]
    if "--summary" in sys.argv[1:]:
        summary()
        return
    for name in names or GROUPS:
        if name not in GROUPS:
            sys.exit(f"unknown group {name}; the groups are {', '.join(GROUPS)}")
        group = GROUPS[name]()
        group.write()


if __name__ == "__main__":
    main()
