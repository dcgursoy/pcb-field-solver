"""Peak crosstalk against the gap between two 50 ohm traces of the example board (Phase 6).

Phase 4 has the crosstalk at three gaps, s = w, 2 w and 3 w. This script draws the curve through
them, from s = 0.5 w to 6 w, for the microstrip on L1 and the stripline on L3.

- Lines: the even and the odd mode from the 2D solver, extrapolated to cells of size zero. They are
  static: Z0 and eps_eff do not change with frequency. Everything after the modes is the code of
  Phase 4: the four-port of the pair, 50 ohm at all ends, and a step with an edge of 80 ps.
- Points: the published values of Phase 4 (results/phase4/crosstalk_lengths.csv). On L1 their modes
  include the change with frequency from the 3D solver, so points and lines are not the same
  calculation. On L3 the published modes are the static ones (D-031), so there the points only
  check that this script repeats Phase 4.

The gaps are in trace widths, and the L3 trace is 2.1 times as wide as the L1 trace. Equal s / w is
therefore not an equal distance; the CSV has the gap in mm too.

Lengths: 100 mm and 10 mm, those of the README's table. NEXT no longer grows beyond about 20 mm, so
the figure shows it at 100 mm only. FEXT of the microstrip keeps growing, so it is shown at both.

FEXT of the stripline comes only from the mismatch: both modes have the same speed, and

    FEXT = -NEXT (rho_e + rho_o),    rho = (Z - 50 ohm) / (Z + 50 ohm),

until the reflections return. If the solver's Z of both modes is wrong by a small factor 1 + e,
rho_e + rho_o is wrong by about e, and so FEXT by e NEXT. The largest error of the 2D solver against
an exact stripline pair, with infinitely thin traces, is e = 0.0028 % (V-003). The figure leaves out
every FEXT of the stripline smaller than ten times e NEXT. That happens near s = 3 w, where the sum
passes through zero, and beyond, where what is left is the 0.012 % by which the trace, with its
width rounded to 1 um, misses 50 ohm. The estimate does not hold for the microstrip: its FEXT comes
from the different speeds of the two modes. It is far larger, and all of it is drawn.

Two tables stand next to the figure (design log, D-053):

- crosstalk_equal_gaps.csv: both pairs at the same gaps in mm, from which one sees where the
  stripline starts to have less NEXT (its FEXT of the stripline beyond about 0.8 mm is below the
  limit above and means nothing);
- crosstalk_finer_grid.csv: how much Z0, NEXT and FEXT change if every solve starts from a grid with
  cells of half the size.

It writes figures/phase6_crosstalk_vs_spacing.png and three CSV files in results/phase6.

Usage: uv run --no-sync python analysis/phase6_crosstalk_vs_spacing.py
"""

import numpy as np
from example_board import board_stackup, se50_l3_width
from output import BLUE, GRAY, ORANGE, RESULTS, plt, save_figure, write_csv
from phase3_validation import read_csv
from phase4_crosstalk import BAND, L1, MM, REFERENCE, SPACINGS, peak, phase1_modes

from pcbfield.coupled_lines import crosstalk_steps
from pcbfield.grid import make_grid
from pcbfield.impedance import solve_pair

GAPS = np.arange(2, 25) / 4  # s / w: 0.5 to 6 in steps of 0.25
EQUAL_GAPS = (0.302, 0.6, 0.864, 0.88, 0.9, 1.0, 1.8)  # mm, both pairs at 100 mm
FINER_GAPS = (0.5, 1, 1.5, 2, 3, 4, 5, 6)  # s / w, solved again on finer grids
LENGTHS = (10, 100)  # mm
LINES = ("l1", "l3")
SOLVER_ERROR = 2.8e-5  # of Z0 of a stripline pair against Cohn's exact result (V-003)
RESOLVED = 10  # a FEXT of the stripline is drawn if it is at least this many times its resolution
HEADER = [
    "pair",
    "gap_over_width",
    "gap_mm",
    "length_mm",
    "next_percent",
    "fext_percent",
    "fext_resolution_percent",
    "next_published_percent",
    "fext_published_percent",
]

EQUAL_GAPS_HEADER = [
    "pair",
    "gap_mm",
    "gap_over_width",
    "length_mm",
    "next_percent",
    "fext_percent",
]
# Changes of Z0 are in % of Z0. NEXT and FEXT are in % of the step, as everywhere, and their changes
# are given once in % of the step and once relative to the value itself.
FINER_GRID_HEADER = [
    "pair",
    "gap_over_width",
    "z_even_change_percent",
    "z_odd_change_percent",
    "next_change_percent_of_step",
    "next_change_relative_percent",
    "fext_change_percent_of_step",
    "fext_change_relative_percent",
]


def trace_widths():
    """The widths of the board's 50 ohm traces in mm: {line: width}."""
    board = board_stackup()
    return {"l1": board.line(L1).width / MM, "l3": se50_l3_width(board) / MM}


def static_peaks(modes, length_mm):
    """Peak NEXT and FEXT of the pair, in % of the step, with their signs."""
    _, next_, fext = crosstalk_steps(BAND, *modes, length_mm * MM, REFERENCE)
    return 100 * peak(next_), 100 * peak(fext)


def published_peaks():
    """Phase 4's peak NEXT and FEXT in %, in 50 ohm: {(line, gap, length_mm): (next, fext)}."""
    header, rows = read_csv(RESULTS / "phase4" / "crosstalk_lengths.csv")
    table = {float(row[0]): dict(zip(header, map(float, row), strict=True)) for row in rows}
    return {
        (line, k, length): tuple(
            table[length][f"{line}_{k}w_50ohm_{kind}_peak_percent"] for kind in ("next", "fext")
        )
        for line in LINES
        for k in SPACINGS
        for length in LENGTHS
    }


def fext_resolution(next_):
    """The error of the stripline's FEXT, in %, from the solver's error of Z0.

    Only for a pair in one dielectric, whose modes have the same speed (see the top of this file).
    """
    return SOLVER_ERROR * abs(next_)


def is_resolved(next_, fext):
    return abs(fext) >= RESOLVED * fext_resolution(next_)


def write_results(static, published, widths):
    rows = []
    for (line, gap, length), (next_, fext) in static.items():
        numbers = [f"{v:.6g}" for v in (gap, gap * widths[line], length, next_, fext)]
        resolution = f"{fext_resolution(next_):.6g}" if line == "l3" else ""
        points = published.get((line, gap, length), ("", ""))
        rows.append([line.upper(), *numbers, resolution, *points])
    write_csv(RESULTS / "phase6" / "crosstalk_vs_spacing.csv", HEADER, rows)


def write_equal_gaps(widths):
    """NEXT and FEXT of both pairs at the same gaps in mm."""
    rows = []
    for gap in EQUAL_GAPS:
        for line in LINES:
            k = gap / widths[line]
            next_, fext = static_peaks(phase1_modes((k,))[line, k], 100)
            rows.append([line.upper(), *(f"{v:.6g}" for v in (gap, k, 100, next_, fext))])
    write_csv(RESULTS / "phase6" / "crosstalk_equal_gaps.csv", EQUAL_GAPS_HEADER, rows)


def solve_on_finer_grids(section):
    """solve_pair from the usual grid with every cell halved, and its two refinements."""
    return solve_pair(section, make_grid(section).refined())


def write_finer_grid(modes):
    """What changes, at 100 mm, if the modes come from finer grids: finer minus usual."""
    finer_modes = phase1_modes(FINER_GAPS, solve_on_finer_grids)
    rows = []
    for line in LINES:
        for gap in FINER_GAPS:
            usual, finer = modes[line, gap], finer_modes[line, gap]
            z0 = [100 * (b.z0 / a.z0 - 1) for a, b in zip(usual, finer, strict=True)]
            (next_, fext), (finer_next, finer_fext) = (
                static_peaks(pair, 100) for pair in (usual, finer)
            )
            changes = [
                *z0,
                finer_next - next_,
                100 * (finer_next / next_ - 1),
                finer_fext - fext,
                100 * (finer_fext / fext - 1),
            ]
            rows.append([line.upper(), gap, *(f"{v:.2g}" for v in changes)])
    write_csv(RESULTS / "phase6" / "crosstalk_finer_grid.csv", FINER_GRID_HEADER, rows)


def report(static, published):
    """Print how far the static values are from the published ones."""
    for key, points in published.items():
        line, gap, length = key
        for kind, value, point in zip(("NEXT", "FEXT"), static[key], points, strict=True):
            print(
                f"{line.upper()}, s = {gap} w, {length} mm, {kind}: static {value:.5g} %, "
                f"published {point:.5g} %, difference {value - point:.2g} %"
            )


def draw(axes, static, published, line, kind, length, color, style="-"):
    """One curve of the size of the crosstalk, with Phase 4's points.

    FEXT of the stripline is left out where it is not resolved.
    """
    n = ("next", "fext").index(kind)
    all_drawn = kind == "next" or line == "l1"

    def shown(values, gaps):
        pairs = [values[line, gap, length] for gap in gaps]
        return [abs(pair[n]) if all_drawn or is_resolved(*pair) else np.nan for pair in pairs]

    axes.plot(GAPS, shown(static, GAPS), color=color, linestyle=style)
    axes.plot(SPACINGS, shown(published, SPACINGS), "o", color=color)


def plot(static, published, widths):
    figure, (left, right) = plt.subplots(1, 2, figsize=(9, 4.4), sharey=True)
    draw(left, static, published, "l1", "next", 100, BLUE)
    draw(left, static, published, "l3", "next", 100, ORANGE)
    left.set_title("Near end (NEXT), 100 mm")
    left.set_ylabel("peak in % of the step")
    left.text(2.9, 2.6, f"L1 microstrip, w = {widths['l1']:.3f} mm", color=BLUE)
    left.text(2.9, 0.012, f"L3 stripline,\nw = {widths['l3']:.3f} mm", color=ORANGE)
    left.plot([], [], color="black", label="static, from the 2D solver")
    left.plot([], [], "o", color="black", label="published in Phase 4")
    left.legend(loc="lower left")

    draw(right, static, published, "l1", "fext", 100, BLUE)
    draw(right, static, published, "l1", "fext", 10, BLUE, "--")
    draw(right, static, published, "l3", "fext", 100, ORANGE)
    right.set_title("Far end (FEXT), without its sign")
    right.text(2.3, 28, "L1 microstrip, 100 mm (negative)", color=BLUE)
    right.text(2.3, 3, "L1 microstrip, 10 mm (negative)", color=BLUE)
    right.text(1.45, 0.03, "L3 stripline, 100 mm (positive)", color=ORANGE)
    right.text(2.4, 0.0006, "smaller values are not drawn", color=GRAY)

    for axes in (left, right):
        axes.set_yscale("log")
        axes.set_ylim(4e-4, 100)
        axes.yaxis.set_major_formatter(lambda value, _: f"{value:g}")
        axes.set_xlabel("gap s between the traces, in trace widths w")
        axes.set_xticks(range(7))
        axes.set_xlim(0, 6.2)
    save_figure(figure, "phase6_crosstalk_vs_spacing.png")


def main():
    modes = phase1_modes(GAPS)
    static = {
        (line, gap, length): static_peaks(modes[line, gap], length)
        for line in LINES
        for gap in GAPS
        for length in LENGTHS
    }
    published = published_peaks()
    widths = trace_widths()
    write_results(static, published, widths)
    report(static, published)
    plot(static, published, widths)
    write_equal_gaps(widths)
    write_finer_grid(modes)


if __name__ == "__main__":
    main()
