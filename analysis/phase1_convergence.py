"""How the error of the 2D solver depends on the cell size and on the size of the box.

Writes figures/phase1_convergence.png and, in results/phase1/, convergence.csv, extrapolation.csv,
box.csv and rounding.csv
"""

import numpy as np
from output import AQUA, BLUE, GRAY, ORANGE, RESULTS, plt, save_figure, write_csv

from pcbfield import formulas
from pcbfield.cross_section import microstrip, stripline
from pcbfield.grid import make_grid
from pcbfield.impedance import error_order, extrapolate, mode_capacitances, solve_line
from pcbfield.laplace import EPS0

LEVELS = 7


def grid_study():
    """Error of the capacitance on ever finer grids, for two cases with an exact solution."""
    thin, thick = stripline(0.5, 1, 0, 1), stripline(2, 1, 0.2, 1)
    cases = [
        ("thin strip", thin, formulas.stripline_exact(0.5, 1), BLUE, "o"),
        ("thick strip", thick, formulas.stripline_wide_thick(2, 0.2, 1), ORANGE, "s"),
    ]
    rows, curves = [], []
    for name, section, z0, color, marker in cases:
        exact = EPS0 * formulas.ETA0 / z0  # C of a line in air
        order = error_order(section)
        grid = make_grid(section, finest=0.1)
        cells, results = [], []
        for level in range(LEVELS):
            cells.append(min(np.diff(grid.x).min(), np.diff(grid.y).min()))
            results.append(mode_capacitances(section, grid)[0, 1])
            error = results[-1] / exact - 1
            measured_order = extrapolated_error = ""
            if level >= 1:
                measured_order = np.log2((results[-2] / exact - 1) / error)
            if level >= 2:
                extrapolated_error = extrapolate(*results[-3:], order) / exact - 1
            points = len(grid.x) * len(grid.y)
            rows.append([name, points, cells[-1], error, measured_order, order, extrapolated_error])
            print(*rows[-1], sep=", ")
            grid = grid.refined()
        errors = np.abs([row[3] for row in rows if row[0] == name])
        extrapolated = np.abs([row[6] for row in rows if row[0] == name and row[6] != ""])
        curves.append((name, np.array(cells), errors, extrapolated, order, color, marker))
    header = ["case", "grid_points", "finest_cell", "relative_error_of_c", "measured_order"]
    header += ["expected_order", "relative_error_extrapolated"]
    write_csv(RESULTS / "phase1" / "convergence.csv", header, rows)
    return curves


def extrapolate_with_fitted_order(coarse, medium, fine):
    """The alternative to `extrapolate`: one error term, with its order taken from the results."""
    ratio = (fine - medium) / (medium - coarse)
    return fine + (fine - medium) * ratio / (1 - ratio)


def extrapolation_study():
    """Error of the capacitance from the solver's default grids, for three ways to extrapolate."""
    thin = [(w, stripline(w, 1, 0, 1), formulas.stripline_exact(w, 1)) for w in (0.1, 0.5, 2)]
    thick = [
        (t, stripline(2, 1, t, 1), formulas.stripline_wide_thick(2, t, 1)) for t in (0.05, 0.2)
    ]
    cases = [(f"thin stripline w={w}", s, EPS0 * formulas.ETA0 / z0) for w, s, z0 in thin]
    cases += [(f"thick stripline w=2 t={t}", s, EPS0 * formulas.ETA0 / z0) for t, s, z0 in thick]
    for w, t, eps_r in [(1, 0.1, 4.2), (1.5, 0.75, 4.2), (1.5, 0.75, 10.2)]:
        # No exact result exists for these. The same method on finer grids takes its place (None).
        name = f"thick microstrip w={w} t={t} er={eps_r}"
        cases.append((name, microstrip(w, 1, t, eps_r), None))

    rows = []
    for name, section, reference in cases:
        grid = make_grid(section)
        column = 1 if reference else 0  # striplines in air, microstrips with their dielectric
        results = []
        for _ in range(3 if reference else 5):
            results.append(mode_capacitances(section, grid)[0, column])
            grid = grid.refined()
        order = error_order(section)
        if reference is None:
            reference = extrapolate(*results[-3:], order)
        estimates = [
            results[2],
            extrapolate_with_fitted_order(*results[:3]),
            extrapolate(*results[:3], 1 if "thin" in name else 4 / 3),
            extrapolate(*results[:3], order),
        ]
        rows.append([name, order, *(100 * (c / reference - 1) for c in estimates)])
        print(*rows[-1], sep=", ")
    header = ["case", "order", "percent_error_finest_grid", "percent_error_fitted_order"]
    header += ["percent_error_order_for_one_dielectric", "percent_error_order_from_theory"]
    write_csv(RESULTS / "phase1" / "extrapolation.csv", header, rows)


def box_study():
    """Microstrip in a box whose artificial walls are grounded or open, for growing boxes.

    Grounded walls attract field lines and make the capacitance too large; open walls repel them and
    make it too small. The result for an unlimited space lies in between.
    """
    margins = np.array([3, 10, 30, 100, 300, 1000])
    rows, curves = [], []
    for width in (1, 20):
        spread = []
        for margin in margins:
            grounded, open_walls = (
                solve_line(microstrip(width, 1, 0, 4.2, margin=margin, walls=walls)).z0
                for walls in ("ground", "open")
            )
            spread.append(open_walls / grounded - 1)
            rows.append([width, margin, grounded, open_walls, spread[-1]])
            print(*rows[-1], sep=", ")
        curves.append((width, margins, np.array(spread)))
    header = ["width_over_height", "margin_over_height", "z0_grounded_walls", "z0_open_walls"]
    write_csv(RESULTS / "phase1" / "box.csv", [*header, "relative_spread"], rows)
    return curves


def rounding_study():
    """What rounding the dimensions of a real trace to a uniform grid does to the impedance."""
    dimensions = {"width": 0.137, "height": 0.092, "thickness": 0.070}  # mm
    exact_dimensions = solve_line(microstrip(**dimensions, eps_r=4.2)).z0
    rows = []
    for cell in (0.020, 0.010, 0.005, 0.002):
        rounded = {name: round(value / cell) * cell for name, value in dimensions.items()}
        z0 = solve_line(microstrip(**rounded, eps_r=4.2)).z0
        rows.append([cell, *rounded.values(), z0, z0 / exact_dimensions - 1])
        print(*rows[-1], sep=", ")
    header = ["cell_mm", "width_mm", "height_mm", "thickness_mm", "z0", "relative_change"]
    write_csv(RESULTS / "phase1" / "rounding.csv", header, rows)


def plot(curves, box):
    figure, (left, right) = plt.subplots(1, 2, figsize=(10, 4.2))
    for name, cells, errors, extrapolated, order, color, marker in curves:
        left.loglog(cells, errors, marker, color=color, label=f"{name}, one grid")
        slope = errors[-1] * (cells / cells[-1]) ** order
        label = "slope expected from theory" if name == "thick strip" else None
        left.loglog(cells, slope, "--", color=GRAY, linewidth=1, zorder=1, label=label)
        left.loglog(
            cells[2:],
            extrapolated,
            marker,
            color=color,
            markerfacecolor="white",
            label=f"{name}, extrapolated from three",
        )
    left.set_xlabel("smallest cell / distance between planes")
    left.set_ylabel("relative error of the capacitance")
    left.set_title("Stripline: error against cell size")
    left.legend(fontsize=8)

    for (width, margins, spread), color, marker in zip(box, (AQUA, GRAY), "o^", strict=True):
        right.loglog(margins, spread, marker, color=color, label=f"trace width = {width} × height")
        slope = spread[-1] * (margins / margins[-1]) ** -2.0
        label = "1 / distance²" if width == 1 else None
        right.loglog(margins, slope, "--", color=GRAY, linewidth=1, zorder=1, label=label)
    right.set_xlabel("distance from trace to wall / dielectric height")
    right.set_ylabel("relative difference in $Z_0$")
    right.set_title("Microstrip: open against grounded walls")
    right.legend(fontsize=8)
    save_figure(figure, "phase1_convergence.png")


if __name__ == "__main__":
    curves = grid_study()
    extrapolation_study()
    box = box_study()
    rounding_study()
    plot(curves, box)
