"""Choose the weights of the mode source and the gap to the planes, on a microstrip.

On a microstrip the two weightings of line3d.add_mode_source differ: "current" (E_air / eps_r of
the edge) and "field" (E with the dielectrics). Each run has ports whose planes start 1, 2, 3, 4,
6, 8 and 12 mm after the source. On a uniform line all ports see the same line, so the difference
of Zc and of the corrected eps_eff between a port and the 12 mm port (test T8,
line_cases.plane_position_error) shows how much of the field near the source is still there.

The rule, fixed before the runs (design log, D-017), with the gaps and the reference planes that
the user chose after the first validation run (D-025):

- take the weighting with the smaller largest T8 difference over 1 to 20 GHz between the ports at
  2 mm and at 12 mm, on the small microstrip (cells of 0.04 mm, box at 10 h);
- take as gap the smallest of 1, 2, 3, 4, 6 and 8 mm whose largest difference is at most 3e-4, the
  limit of T8 (line_cases.rule_gap);
- stop if no gap reaches 3e-4, or if the chosen weighting needs more than 3 times the steps of the
  other.

The same runs on the grid of the validation (0.02 mm) and in boxes at 15 h and 20 h are reported. A
larger
box needs a longer gap, because its modes have lower cutoffs and die out more slowly
(line_cases.box_mode_decay). So the gap is found in each box by the same rule, and it must be the
gap that line_cases.source_gap gives a model in that box (line_cases.MEASURED_SOURCE_GAPS). Each
run is then continued to twice its length and fitted again: the result must not depend on where
the run stopped (B-014). Writes results/phase3/source_weights.csv, a row per port.

Runs in double precision on the C++ CPU solver, which needs a build with PCBFIELD_CUDA=ON. The run
time of each run is printed. With --check it runs nothing: it applies the rule and the
check of the gap to the recorded CSV and prints the decay rates and falls that D-017 quotes.
"""

import csv
import sys
import time

import numpy as np
from output import RESULTS, write_csv

from pcbfield import line3d, line_cases
from pcbfield.cross_section import microstrip
from pcbfield.fdtd_compiled import CompiledFdtd
from pcbfield.impedance import line_from_capacitance, mode_capacitances

MM = 1e-3
FREQUENCIES = np.arange(1, 20.001, 0.25) * 1e9  # the band of Phase 3
GAPS_MM = tuple(g / MM for g in line_cases.CANDIDATE_GAPS)  # the gaps of the rule
REFERENCE_MM = line_cases.REFERENCE_GAP / MM  # the planes the others are compared with
STEP_RATIO_LIMIT = 3
CAP = 100000  # steps; a run that is not quiet by then raises
LAST_CHUNK = 2000  # steps, line3d.run_until_quiet's chunk

# The microstrip of the README example, the outer layer of the board of Phase 3: 0.070 mm of
# copper on 0.092 mm of eps_r 4.2. 0.15 mm was chosen before the 50 ohm width was designed
# (0.144 mm, D-022); the recorded results of this script use 0.15 mm.
WIDTH, HEIGHT, THICKNESS, EPS_R = 0.15 * MM, 0.092 * MM, 0.070 * MM, 4.2
CASES = [  # name, finest cell across the line, box margin in heights; the first one decides
    ("small", 0.04 * MM, 10),
    ("validation grid", 0.02 * MM, 10),
    ("box at 15 h", 0.04 * MM, 15),
    ("box at 20 h", 0.04 * MM, 20),
]
WEIGHTS = ("current", "field")


def cpu_float64(model):
    return CompiledFdtd(model, "cpu", np.float64)


def section(margin):
    return microstrip(WIDTH, HEIGHT, THICKNESS, EPS_R, margin=margin, walls="ground")


def tail(run):
    """Largest |value| of any probe in the last chunk, relative to that probe's peak."""
    records = [run.solver.probe(name) for name in run.line_model.model.probes]
    return max(np.max(abs(r[-LAST_CHUNK:])) / np.max(abs(r)) for r in records)


def measure(name, finest, margin, weights):
    """One run: a row per port, with the T8 difference against the last port and the T7 errors."""
    gaps_mm = [*GAPS_MM, REFERENCE_MM]
    start = time.perf_counter()
    run = line_cases.uniform_line(
        cpu_float64,
        section(margin),
        FREQUENCIES,
        finest=finest,
        cap=CAP,
        gaps=np.array(gaps_mm) * MM,
        weights=weights,
    )
    seconds = time.perf_counter() - start
    quiet_tail = tail(run)
    (c, c_air), *_ = mode_capacitances(section(margin), run.line_model.full_grid)
    same_grid = line_from_capacitance(c, c_air)

    run.solver.run(run.steps)  # twice as long
    longer = [
        line_cases.fit_line(run.solver, run.line_model, port, FREQUENCIES) for port in run.ports
    ]
    print(f"{name}, {weights}: {run.steps} steps in {seconds:.0f} s")

    rows = []
    for gap, fit, fit_longer in zip(gaps_mm, run.fits, longer, strict=True):
        difference = line_cases.plane_position_error(fit, run.fits[-1])
        zc_static = line_cases.static_limit(FREQUENCIES, fit.zc)
        eps_static = line_cases.static_limit(FREQUENCIES, fit.eps_eff_corrected)
        rows.append(
            [
                name,
                finest / MM,
                margin,
                weights,
                gap,
                run.steps,
                f"{quiet_tail:.3g}",
                f"{difference.max():.3g}",
                FREQUENCIES[np.argmax(difference)] / 1e9,
                f"{difference[0]:.3g}",
                f"{np.max(np.maximum(fit.residual_v, fit.residual_i)):.3g}",
                f"{20 * np.log10(np.max(abs(fit.reflection))):.1f}",
                f"{abs(zc_static / same_grid.z0 - 1):.3g}",
                f"{abs(eps_static / same_grid.eps_eff - 1):.3g}",
                f"{line_cases.plane_position_error(fit_longer, fit).max():.3g}",
            ]
        )
    return rows


HEADER = [
    "case",
    "finest_mm",
    "box_margin_heights",
    "weights",
    "gap_mm",
    "steps_until_quiet",
    "last_chunk_over_peak",
    "t8_max_vs_12mm",
    "t8_max_at_ghz",
    "t8_at_1ghz",
    "max_residual",
    "max_reflection_db",
    "t7_zc_vs_same_grid_laplace",
    "t7_eps_eff_vs_same_grid_laplace",
    "change_with_twice_the_record",
]


def value(rows, case, weights, gap, column):
    """The entry of a column in the row of a case, weighting and gap in mm."""
    (row,) = [r for r in rows if r[0] == case and r[3] == weights and float(r[4]) == gap]
    return float(row[HEADER.index(column)])


def smallest_gap(rows, case, weights):
    """The gap in mm of the rule (line_cases.rule_gap) in a case, or None if no gap meets it."""
    differences = [value(rows, case, weights, gap, "t8_max_vs_12mm") for gap in GAPS_MM]
    return line_cases.rule_gap(GAPS_MM, differences)


def decide(rows):
    """Apply the rule to the rows of the first case; return (weights, gap in mm) or exit."""
    first = CASES[0][0]
    t8 = {w: value(rows, first, w, 2.0, "t8_max_vs_12mm") for w in WEIGHTS}
    chosen = min(WEIGHTS, key=t8.get)
    other = [w for w in WEIGHTS if w != chosen][0]
    print(f"largest T8 difference, planes at 2 mm against 12 mm: {t8}; chosen: {chosen}")

    steps = {w: value(rows, first, w, 2.0, "steps_until_quiet") for w in WEIGHTS}
    if steps[chosen] > STEP_RATIO_LIMIT * steps[other]:
        sys.exit(f"STOP: {chosen} needs {steps[chosen]:.0f} steps, {other} {steps[other]:.0f}")
    gap = smallest_gap(rows, first, chosen)
    if gap is None:
        sys.exit(f"STOP: with {chosen} weights no gap up to 8 mm reaches {line_cases.T8_LIMIT}")
    print(f"gap: {gap:.0f} mm")
    return chosen, gap


def check_source_gap(rows, chosen):
    """In every case the gap of line_cases.source_gap must be the one the rule finds there."""
    for case, finest, margin in CASES:
        gap = smallest_gap(rows, case, chosen)
        short = line3d.extrude(
            section(margin), 21, finest=finest, f_max=FREQUENCIES[-1], symmetry="even"
        )
        default = line_cases.source_gap(short) / MM
        steps = {w: value(rows, case, w, REFERENCE_MM, "steps_until_quiet") for w in WEIGHTS}
        decay = line_cases.box_mode_decay(short)
        t8 = [value(rows, case, chosen, g, "t8_max_vs_12mm") for g in (1.0, 2.0)]
        print(
            f"{case}: box modes decay at {decay:.1f} /m, a fall of {np.exp(decay * MM):.2f} per mm;"
            f" T8 falls {t8[0] / t8[1]:.2f} times from 1 to 2 mm; smallest gap {gap} mm,"
            f" source_gap {default:g} mm; steps current / field"
            f" {steps['current'] / steps['field']:.2f}"
        )
        if gap is None or not np.isclose(default, gap):
            sys.exit(f"STOP: in the case {case} source_gap gives {default:g} mm, the rule {gap}")


def recorded_rows(path):
    """The rows of a CSV this script wrote, checked to have its columns and cases."""
    with open(path, newline="") as f:
        header, *rows = list(csv.reader(f))
    if header != HEADER or {r[0] for r in rows} != {c[0] for c in CASES}:
        sys.exit(f"STOP: {path} was not written by this version of the script")
    return rows


def main():
    """Measure and write the CSV; with --check, apply the rule to the recorded CSV instead."""
    path = RESULTS / "phase3" / "source_weights.csv"
    if "--check" in sys.argv[1:]:
        rows = recorded_rows(path)
    else:
        rows = []
        for name, finest, margin in CASES:
            for weights in WEIGHTS:
                rows += measure(name, finest, margin, weights)
        write_csv(path, HEADER, rows)
    chosen, _ = decide(rows)
    check_source_gap(rows, chosen)


if __name__ == "__main__":
    main()
